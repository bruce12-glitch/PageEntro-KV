#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Page-EntroKV  --  CODE SET 1: Phase-1 Go/No-Go gate  (Llama-3.1-8B-Instruct, r = 4)
=================================================================================

What this file does (all numbers are MEASURED from real forward passes; nothing is simulated)
  E1  Head census (S2/S3):  per (layer, head)  sink mass, raw / sink-isolated Renyi entropy, needle mass,
                            Boltzmann weights, head class;  per (layer, group)  1-eps, DeltaH, c_j, w_h*.
  E2  Needle retention:     does the needle's page survive eviction?  Page-EntroKV vs arithmetic-mean pooling,
                            max-over-heads pooling, StreamingLLM; head-independent SnapKV / last-row / H2O unions.
                            Criteria: strict all-layer (per-group and per-layer-union), premise-group retention,
                            any-layer (pooled-selection style).
  E3  Needle generation:    real greedy decoding from a PHYSICALLY compressed KV cache (pages gathered per
                            group), Full cache vs Page-EntroKV vs Mean vs Max vs StreamingLLM.
  E4  Structural replay:    UOR / Jaccard / Bonferroni + sandwich certificates (Cor.1, Thm.1) for head-independent
                            top-k, pooled UOR (Thm.3), page-union ratios (Prop.4) per layer AND engine-wide.
  Gate verdict (G1..G5) written to gate_summary.json.

Outputs (in --out):  experiment_log.csv (paper's long schema), group_rows.csv, head_rows.csv, prompt_rows.csv,
                     gate_summary.json

Usage
  pip install "torch" "transformers>=4.48" accelerate         # tested with transformers 5.19, torch 2.14
  export HF_TOKEN=...                                          # Llama-3.1 is a gated repo
  python page_entrokv_phase1.py selftest                       # CPU, ~1 min, no weights needed
  python page_entrokv_phase1.py run --model meta-llama/Llama-3.1-8B-Instruct \
        --contexts 2048,4096 --out runs/phase1_8b                # 2xT4 (Kaggle) or 1xA100/4090

Design notes
  * Attention is RECOMPUTED inside a pre-hook on every self_attn from the layer's own hidden states and the
    model's own RoPE tables, only for the last W query rows -> memory O(H_Q * W * T); works with sdpa/flash
    attention and never materialises [T x T] maps.  Verified against HF eager `output_attentions` in selftest.
  * P = T_total - 1 is the evictable prefill (divisible by the page size B).  The last prompt token (index P) is the
    FIRST DECODE step: it is fed through the COMPRESSED cache, so the first generated token gets no free full-cache
    look.  Scoring uses that same query (capture runs over P+1 tokens; its self-key is dropped and A renormalised
    over the P prefill keys), so the evictor sees exactly the attention the first decode step will issue.
  * Quotas follow Prop. 3 / Algorithm 1:  K_l = floor(B_l / (H_KV * B)), B_total = budget * P * L * H_KV.
  * Deterministic tie-breaking (stable sort) so |TopK| is exactly K on every input (Thm. 3).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import torch

EPS = 1e-12
LN_EPS = math.log(EPS)
SUPPORTED_TYPES = {"llama", "qwen2", "mistral"}


# =====================================================================================================
# 1. CORE MATH  (paper Sections 3-4; every function here is unit-tested in `selftest`)
# =====================================================================================================
def renyi_entropy(p: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    """Discrete Renyi entropy (nats) over the last dim, float64, computed in log-space (Def. 3).
    Unlike the eps-in-power-sum form of Listing 1, this stays exact for alpha=999 (no underflow); the eps guard is
    applied only to an EMPTY power sum (degenerate all-sink head -> -ln(eps) = 27.63, Appendix C.11)."""
    p = p.to(torch.float64)
    if alpha == 1.0:
        return (-torch.special.xlogy(p, p).sum(-1)).clamp_min(0.0)
    if math.isinf(alpha):
        return -torch.log(p.max(-1).values.clamp_min(EPS))
    lse = torch.logsumexp(alpha * torch.log(p), dim=-1)          # log(0) = -inf is handled by logsumexp
    lse = torch.where(torch.isfinite(lse), lse, torch.full_like(lse, LN_EPS))
    return (lse / (1.0 - alpha)).clamp_min(0.0)


def sink_isolate(A: torch.Tensor, n_sink: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    """Def. 4: drop the first n_sink positions and renormalise (denominator clamped, Listing 1)."""
    A = A.to(torch.float64)
    sink_mass = A[..., :n_sink].sum(-1)
    rest = A[..., n_sink:]
    return rest / rest.sum(-1, keepdim=True).clamp_min(EPS), sink_mass


def sink_isolated_entropy(A: torch.Tensor, n_sink: int = 4, alpha: float = 2.0):
    at, sm = sink_isolate(A, n_sink)
    return renyi_entropy(at, alpha), sm


def group_softmax_weights(H: torch.Tensor, r: int, tau: float) -> torch.Tensor:
    """Eq. (20): within-group Boltzmann weights.  H: [H_Q] -> [H_KV, r]."""
    return torch.softmax(-H.reshape(-1, r) / tau, dim=-1)


def pool_group(A: torch.Tensor, r: int, mode: str, w: Optional[torch.Tensor] = None) -> torch.Tensor:
    """A: [H_Q, T] -> [H_KV, T].  mode in {entropy, mean, max}."""
    Ag = A.reshape(-1, r, A.shape[-1])
    if mode == "entropy":
        return (w.unsqueeze(-1) * Ag).sum(1)                       # Eq. (21): convex combination
    if mode == "mean":
        return Ag.mean(1)
    if mode == "max":
        return Ag.max(1).values
    raise ValueError(mode)


def block_max(scores: torch.Tensor, B: int) -> torch.Tensor:
    """Eq. (22): I(P_b) = max_{t in P_b} score(t).  Zero padding is safe: scores are >= 0."""
    pad = (-scores.shape[-1]) % B
    if pad:
        scores = torch.nn.functional.pad(scores, (0, pad), value=0.0)
    return scores.reshape(*scores.shape[:-1], -1, B).max(-1).values


def stable_topk(scores: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact-cardinality top-k with deterministic tie-break by index (Thm. 3).  Returns (bool mask, rank)."""
    n = scores.shape[-1]
    k = max(0, min(int(k), n))
    order = torch.sort(scores, dim=-1, descending=True, stable=True).indices
    rank = torch.argsort(order, dim=-1)
    return rank < k, rank


def quotas_from_total(B_total: int, L: int, H_KV: int, B: int, hamilton: bool) -> List[int]:
    """Prop. 3.  Align B_total down to a multiple of H_KV*B, floor-split over layers, optional largest-remainder
    (uniform remainders => ties broken by canonical layer index, Appendix C.5 step 5)."""
    x = int(B_total // (H_KV * B))
    base = x // L
    K = [base] * L
    if hamilton:
        for l in range(x - base * L):
            K[l] += 1
    return K


def page_quotas(T: int, frac: float, L: int, H_KV: int, B: int, hamilton: bool = False) -> List[int]:
    f = Fraction(frac).limit_denominator(10 ** 6)                  # exact arithmetic: 0.2*T has no float noise
    return quotas_from_total(int(f * T * L * H_KV), L, H_KV, B, hamilton)


def union_stats(masks: torch.Tensor) -> Dict[str, torch.Tensor]:
    """masks: [G, r, T] bool (each head's retained token set).  Returns UOR, J-bar and the certificates of
    Corollary 1 (Bonferroni) and Theorem 1 (sandwich), all per group [G]."""
    G, r, T = masks.shape
    mf = masks.to(torch.float64)
    inter = torch.einsum("grt,gst->grs", mf, mf)
    sizes = inter.diagonal(dim1=-2, dim2=-1)
    k = sizes.mean(-1).clamp_min(1.0)
    uor = masks.any(1).sum(-1).to(torch.float64) / k
    iu = torch.triu_indices(r, r, 1)
    I = inter[:, iu[0], iu[1]]
    J = I / (sizes[:, iu[0]] + sizes[:, iu[1]] - I).clamp_min(1.0)  # Jaccard SIMILARITY J_ij
    Jbar, Jmax = J.mean(-1), J.max(-1).values
    lb_bonf = torch.clamp(r - r * (r - 1) * Jbar, min=1.0)           # Eq. (9)
    lb_sand = r / (1.0 + 2.0 * (r - 1) * Jbar / (1.0 + Jbar))        # Eq. (10) left
    ub_sand = torch.clamp(r - 2.0 * Jmax / (1.0 + Jmax), max=float(r))  # Eq. (10) right
    tol = 1e-9
    ok = (uor >= lb_bonf - tol) & (uor >= lb_sand - tol) & (uor <= ub_sand + tol) & (uor >= 1 - tol) & (uor <= r + tol)
    return dict(uor=uor, jbar=Jbar, d_mean=1.0 - Jbar, lb_bonf=lb_bonf, lb_sand=lb_sand, ub_sand=ub_sand,
                cert1=(lb_bonf >= 2.0).to(torch.float64), certT=(lb_sand >= 2.0).to(torch.float64),
                bounds_ok=ok.to(torch.float64))


# =====================================================================================================
# 2. ATTENTION CAPTURE  (pre-hook on self_attn; recompute last-W-row attention; optional full H2O accumulation)
# =====================================================================================================
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


class AttnCapture:
    def __init__(self, model, windows: Sequence[int] = (1, 32), want_h2o: bool = False, h2o_max_T: int = 8192,
                 h2o_chunk: int = 256, keep_kv: bool = False):
        cfg = model.config
        mt = getattr(cfg, "model_type", "")
        if mt not in SUPPORTED_TYPES:
            raise NotImplementedError(f"model_type={mt!r}: only {sorted(SUPPORTED_TYPES)} (no q/k-norm, std. scaling).")
        self.layers = model.model.layers
        self.H_Q, self.H_KV = cfg.num_attention_heads, cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H_Q
        self.r = self.H_Q // self.H_KV
        self.windows, self.want_h2o, self.h2o_max_T, self.h2o_chunk = tuple(windows), want_h2o, h2o_max_T, h2o_chunk
        self.keep_kv, self.active = keep_kv, False
        self.reset()
        self.handles = [lyr.self_attn.register_forward_pre_hook(self._mk(i), with_kwargs=True)
                        for i, lyr in enumerate(self.layers)]

    def reset(self):
        self.A: Dict[int, Dict] = {}
        self.K: Dict[int, torch.Tensor] = {}
        self.V: Dict[int, torch.Tensor] = {}

    def remove(self):
        for h in self.handles:
            h.remove()

    def _mk(self, l):
        def hook(module, args, kwargs):
            if not self.active:
                return None
            hs = args[0] if args else kwargs["hidden_states"]
            pe = kwargs.get("position_embeddings")
            if pe is None:
                raise RuntimeError("self_attn received no `position_embeddings`; need transformers >= 4.48.")
            if hs.shape[0] != 1:
                raise RuntimeError("capture supports batch size 1 only")
            with torch.no_grad():
                self._capture(l, module, hs, pe[0], pe[1])
            return None
        return hook

    @torch.no_grad()
    def _capture(self, l, attn, hs, cos, sin):
        T, dev = hs.shape[1], hs.device
        q = attn.q_proj(hs).view(1, T, self.H_Q, self.D).transpose(1, 2)
        k = attn.k_proj(hs).view(1, T, self.H_KV, self.D).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)       # k is exactly what the KV cache stores
        if self.keep_kv:
            self.K[l] = k
            self.V[l] = attn.v_proj(hs).view(1, T, self.H_KV, self.D).transpose(1, 2)
        kx = k.repeat_interleave(self.r, dim=1).float()               # GQA: head h uses KV group h // r
        scale, kj = self.D ** -0.5, torch.arange(T, device=dev)[None, :]
        out: Dict = {}
        for w in self.windows:
            W = min(w, T)
            s = torch.matmul(q[:, :, T - W:, :].float(), kx.transpose(-1, -2)) * scale
            qi = torch.arange(T - W, T, device=dev)[:, None]
            out[w] = torch.softmax(s.masked_fill(kj > qi, float("-inf")), dim=-1).mean(2)[0]   # [H_Q, T]
        if self.want_h2o and T <= self.h2o_max_T + 1:
            acc = torch.zeros(self.H_Q, T, device=dev, dtype=torch.float32)
            for c0 in range(0, T, self.h2o_chunk):
                c1 = min(T, c0 + self.h2o_chunk)
                s = torch.matmul(q[:, :, c0:c1, :].float(), kx.transpose(-1, -2)) * scale
                qi = torch.arange(c0, c1, device=dev)[:, None]
                acc += torch.softmax(s.masked_fill(kj > qi, float("-inf")), dim=-1)[0].sum(1)
            out["h2o"] = acc / T
        self.A[l] = out


# =====================================================================================================
# 3. TOKENISER ADAPTERS + NEEDLE PROMPT BUILDER
# =====================================================================================================
QUESTION = "What is the secret passcode for the vault? Reply with only the passcode."
_S = ["The old lighthouse keeper", "A travelling merchant", "The village council", "Her youngest brother", "An aging cartographer",
      "The river pilot", "A quiet librarian", "The harbour master", "Two visiting botanists", "The night watchman",
      "A retired schoolteacher", "The regional archivist", "Our neighbour's daughter", "The mountain guide", "A young apprentice",
      "The ferry operator", "The orchard owner", "A curious journalist", "The town clockmaker", "The visiting inspector"]
_V = ["carefully recorded", "slowly repaired", "quietly described", "eagerly collected", "briefly mentioned", "patiently measured",
      "proudly displayed", "reluctantly sold", "thoroughly cleaned", "secretly copied", "gently carried", "loudly announced",
      "often forgot", "rarely questioned", "finally delivered", "sometimes borrowed"]
_O = ["the weathered brass compass", "a bundle of faded letters", "the oldest map of the valley", "three crates of winter apples",
      "a notebook full of tide tables", "the broken weather vane", "a basket of smooth river stones", "the long wooden bridge",
      "an unfinished model of the harbour", "several jars of wild honey", "the cracked stone fountain", "a pocket watch without hands",
      "the quarterly rainfall figures", "a collection of pressed ferns", "the narrow staircase", "an enormous ledger of debts"]
_T = ["before the market opened", "during the long autumn rains", "while the bells were ringing", "after the evening train left",
      "near the edge of the orchard", "beside the frozen pond", "just as the fog lifted", "throughout the quiet afternoon",
      "on the road to the coast", "under a pale morning sky", "in the corner of the workshop", "long after supper was served"]


class HaystackSource:
    """Seeded stream of filler units (leading space each).  Optionally cycles through real text from a file."""
    def __init__(self, path: Optional[str] = None):
        self.sents = None
        if path:
            txt = re.sub(r"\s+", " ", open(path, encoding="utf-8", errors="ignore").read())
            self.sents = [s for s in re.split(r"(?<=[.!?])\s+", txt) if 20 <= len(s) <= 400]
            if len(self.sents) < 50:
                raise ValueError("haystack_file too small (<50 sentences)")
        self.i = 0

    def start(self, rng: random.Random):
        self.i = rng.randrange(len(self.sents)) if self.sents else 0

    def next(self, rng: random.Random) -> str:
        if self.sents:
            s = self.sents[self.i % len(self.sents)]
            self.i += 1
            return " " + s
        return f" {rng.choice(_S)} {rng.choice(_V)} {rng.choice(_O)} {rng.choice(_T)}."


class HFAdapter:
    def __init__(self, tok):
        self.tok = tok
        ids = {tok.eos_token_id}
        for name in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>"):
            try:
                i = tok.convert_tokens_to_ids(name)
                if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
                    ids.add(i)
            except Exception:
                pass
        self.eos_ids = {i for i in ids if i is not None}

    def encode(self, text: str) -> List[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=True)

    def wrap(self) -> Tuple[List[int], List[int]]:
        ph = "XQPLACEHOLDERQX"
        try:
            s = self.tok.apply_chat_template([{"role": "user", "content": ph}], tokenize=False, add_generation_prompt=True)
            pre, post = s.split(ph)
        except Exception:
            pre, post = (self.tok.bos_token or ""), "\nAnswer:"
        return self.encode(pre), self.encode(post)


@dataclass
class Prompt:
    ids: List[int]
    P: int                      # prefill length (multiple of B); ids[P] is the first decode input
    span: Tuple[int, int]       # needle VALUE tokens [s, e) inside the prefill
    code: str
    depth_req: float
    depth_eff: float


def build_prompt(adapter, src: HaystackSource, rng: random.Random, T_target: int, depth: float, B: int) -> Prompt:
    prefix, suffix = adapter.wrap()
    code = str(rng.randrange(100000, 1000000))
    n_a, n_sp, n_v, n_z = (adapter.encode(" The secret passcode for the vault is"), adapter.encode(" "),
                           adapter.encode(code), adapter.encode("."))
    needle = n_a + n_sp + n_v + n_z
    q = adapter.encode("\n\n" + QUESTION)
    P = (T_target // B) * B
    H = (P + 1) - (len(prefix) + len(needle) + len(q) + len(suffix))
    if H < 8 * B:
        raise ValueError(f"context {T_target} too small for the fixed prompt parts ({H} haystack tokens left)")
    src.start(rng)
    units, cum = [], [0]
    while cum[-1] < H + 64:
        u = adapter.encode(src.next(rng))
        units.append(u)
        cum.append(cum[-1] + len(u))
    j = min((j for j in range(len(cum)) if cum[j] <= H), key=lambda j: abs(cum[j] - depth * H))
    before = [t for u in units[:j] for t in u]
    after = [t for u in units[j:] for t in u][: H - len(before)]
    ids = prefix + before + needle + after + q + suffix
    assert len(ids) == P + 1, (len(ids), P)
    s = len(prefix) + len(before) + len(n_a) + len(n_sp)
    e = s + len(n_v)
    assert e < P
    return Prompt(ids, P, (s, e), code, depth, s / P)


# =====================================================================================================
# 4. PER-LAYER ANALYSIS
# =====================================================================================================
@dataclass
class Cfg:
    model: str = "meta-llama/Llama-3.1-8B-Instruct"
    contexts: Tuple[int, ...] = (2048, 4096)
    depths: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    seeds: Tuple[int, ...] = (0, 1, 2)
    budget: float = 0.20
    B: int = 16
    tau: float = 0.5
    alpha: float = 2.0
    n_sink: int = 4
    windows: Tuple[int, ...] = (1, 32)
    pe_window: int = 1            # attention rows averaged to form A_{l,h}; 1 = last row (Eq. 4 decode-step form)
    snap_window: int = 32
    hamilton: bool = False
    h2o: bool = True
    h2o_max_T: int = 8192
    gen: bool = True
    max_new: int = 16
    sink_thr: float = 0.5         # head class thresholds (ASSUMPTIONS: not defined in the paper)
    ret_thr: float = 0.1
    premise_thr: float = 0.5      # Thm. 4 needs 1-eps > 1/2
    g1_min: float = 0.8
    g2_min: float = 0.9
    g3_min: float = 0.8
    g4_min: float = 0.8
    g4_full_min: float = 0.9
    haystack_file: Optional[str] = None


METHODS = ("pageentro", "mean", "max", "streaming")


def _method_of(key: str) -> str:
    for sc in ("lastrow", "snapkv", "h2o"):
        if sc in key:
            return sc + "_head_independent"
    if key.startswith("uor_pooled"):
        return "pageentro"
    for m in METHODS + ("full",):
        if key.endswith("_" + m):
            return m
    return "-"


def _drop_last_key(A: torch.Tensor) -> torch.Tensor:
    """Capture runs over P+1 tokens so the scoring query IS the first decode query (token P).  Its own key (P) is not
    part of the evictable prefill, so drop it and renormalise: A is then a distribution over the P prefill keys."""
    A = A[:, :-1].double()
    return A / A.sum(-1, keepdim=True).clamp_min(EPS)


def _cpu(x):
    return x.detach().cpu()


def analyze_layer(l: int, Ad: Dict, prompt: Prompt, cfg: Cfg, K: int, r: int, H_KV: int) -> Dict:
    B, (s, e) = cfg.B, prompt.span
    A = Ad[cfg.pe_window].double()
    if not bool(torch.isfinite(A).all()):                                  # policy: exclude + count, NEVER zero-fill
        raise ValueError("non-finite attention reached analyze_layer; the driver must exclude such prompts")
    dev, (H_Q, T) = A.device, A.shape
    n_pages = math.ceil(T / B)
    npg = torch.arange(s // B, (e - 1) // B + 1, device=dev)

    Hraw = renyi_entropy(A, cfg.alpha)
    Hiso, sink_mass = sink_isolated_entropy(A, cfg.n_sink, cfg.alpha)
    w_iso, w_raw = group_softmax_weights(Hiso, r, cfg.tau), group_softmax_weights(Hraw, r, cfg.tau)
    pooled = {"pageentro": pool_group(A, r, "entropy", w_iso), "mean": pool_group(A, r, "mean"),
              "max": pool_group(A, r, "max")}

    masks, ranks = {}, {}
    for name, pv in pooled.items():
        masks[name], ranks[name] = stable_topk(block_max(pv, B), K)
    sm = torch.zeros(H_KV, n_pages, dtype=torch.bool, device=dev)           # StreamingLLM at page granularity
    if K >= n_pages:
        sm[:] = True
    elif K > 0:
        sm[:, 0] = True
        if K > 1:
            sm[:, n_pages - (K - 1):] = True
    masks["streaming"] = sm

    # ---- needle quantities (Theorem 4 / Corollary 2 premises) -----------------------------------
    m_head, am = A[:, s:e].max(-1)
    t_head = am + s
    mg = m_head.view(H_KV, r)
    hstar = mg.argmax(-1)[:, None]
    one_minus_eps = mg.max(-1).values
    Hg = Hiso.view(H_KV, r)
    H_star = Hg.gather(1, hstar).squeeze(1)
    dH = (Hg.sum(1) - H_star) / (r - 1) - H_star                              # mean sibling H - retrieval H
    lnN = math.log(T - cfg.n_sink)
    c = lnN - Hg
    c = c.scatter(1, hstar, float("-inf"))                                     # siblings only
    c_max = c.max(1).values
    c_mean = (lnN - Hg).sum(1) - (lnN - H_star)
    c_mean = c_mean / (r - 1)
    w_star = w_iso.gather(1, hstar).squeeze(1)
    tstar = t_head.view(H_KV, r).gather(1, hstar).squeeze(1)
    pooled_at = pooled["pageentro"].gather(1, tstar[:, None]).squeeze(1)
    mean_at = pooled["mean"].gather(1, tstar[:, None]).squeeze(1)
    bound = w_star * one_minus_eps                                             # A_pooled(t*) >= w* (1-eps)
    bound_ok = pooled_at >= bound - 1e-9

    ret = {}
    for name in METHODS:
        sel = masks[name][:, npg]
        rk = ranks[name][:, npg].min(-1).values if name in ranks else torch.full((H_KV,), -1, device=dev)
        ret[name] = dict(all=_cpu(sel.all(-1)), any=_cpu(sel.any(-1)), union_all=bool(sel.any(0).all().item()),
                         rank=_cpu(rk))

    # ---- head-independent token-level replay (E4) -------------------------------------------------
    k_tok = min(K * B, T)
    scorers = [("lastrow", Ad[1]), ("snapkv", Ad[cfg.snap_window])]
    if "h2o" in Ad:
        scorers.append(("h2o", Ad["h2o"]))
    tok = {}
    for name, S in scorers:
        mk, _ = stable_topk(S.double(), k_tok)
        mk3 = mk.view(H_KV, r, T)
        tok[name] = dict(st={k_: _cpu(v) for k_, v in union_stats(mk3).items()}, ret=_cpu(mk3.any(1)[:, s:e].all(-1)))
    mkp, _ = stable_topk(pooled["pageentro"], k_tok)
    uor_pooled = _cpu(mkp.sum(-1).double() / max(k_tok, 1))

    rows = []
    for g in range(H_KV):
        row = dict(layer=l, group=g, K=K, T=T, one_minus_eps=one_minus_eps[g].item(),
                   hstar=int(hstar[g, 0].item()), dH=dH[g].item(), c_max=c_max[g].item(), c_mean=c_mean[g].item(),
                   w_star=w_star[g].item(), pooled_at=pooled_at[g].item(), mean_at=mean_at[g].item(),
                   pooled_over_mean=(pooled_at[g] / mean_at[g].clamp_min(1e-30)).item(), bound=bound[g].item(),
                   bound_ok=int(bound_ok[g].item()), premise=int(one_minus_eps[g].item() >= cfg.premise_thr),
                   uor_pooled=uor_pooled[g].item())
        for name in METHODS:
            row[f"ret_all_{name}"] = int(ret[name]["all"][g].item())
            row[f"ret_any_{name}"] = int(ret[name]["any"][g].item())
            row[f"rank_{name}"] = int(ret[name]["rank"][g].item())
        for name, d in tok.items():
            row[f"uor_{name}"] = d["st"]["uor"][g].item()
            row[f"dmean_{name}"] = d["st"]["d_mean"][g].item()
            row[f"cert1_{name}"] = int(d["st"]["cert1"][g].item())
            row[f"certT_{name}"] = int(d["st"]["certT"][g].item())
            row[f"boundsok_{name}"] = int(d["st"]["bounds_ok"][g].item())
            row[f"rettok_{name}"] = int(d["ret"][g].item())
        rows.append(row)

    heads = []
    hs_ = Hiso.cpu(); hr_ = Hraw.cpu(); sm_ = sink_mass.cpu(); mh_ = m_head.cpu(); wi_ = w_iso.reshape(-1).cpu(); wr_ = w_raw.reshape(-1).cpu()
    for h in range(H_Q):
        cls = "sink" if sm_[h] >= cfg.sink_thr else ("retrieval" if mh_[h] >= cfg.ret_thr else "contextual")
        heads.append(dict(layer=l, head=h, group=h // r, sink_mass=sm_[h].item(), H_raw=hr_[h].item(), H_iso=hs_[h].item(),
                          needle_mass=mh_[h].item(), w_raw=wr_[h].item(), w_iso=wi_[h].item(), cls=cls))

    return dict(rows=rows, heads=heads, masks={k_: _cpu(v) for k_, v in masks.items()},
                union_all={n: ret[n]["union_all"] for n in METHODS},
                pur_layer={n: masks[n].any(0).sum().item() / max(K, 1) for n in METHODS})


# =====================================================================================================
# 5. PHYSICALLY COMPRESSED-CACHE DECODING
# =====================================================================================================
def _new_cache(model):
    from transformers import DynamicCache
    try:
        return DynamicCache(config=model.config)
    except Exception:
        return DynamicCache()


@torch.no_grad()
def compressed_decode(model, cap: AttnCapture, ids: List[int], P: int, layer_masks: Optional[List[torch.Tensor]],
                      B: int, max_new: int, eos_ids: set):
    """Gather the retained pages of every (layer, group) into a rectangular cache (all groups keep exactly K pages
    -- this is Theorem 3 made physical), then greedy-decode.  RoPE is already baked into the cached keys, so the
    positions of new tokens are passed explicitly (P, P+1, ...).  layer_masks=None -> full cache."""
    dev0 = next(model.parameters()).device
    cache = _new_cache(model)
    for l in range(len(cap.layers)):
        Kf, Vf = cap.K[l][:, :, :P], cap.V[l][:, :, :P]                     # cache = the P prefill tokens only
        if layer_masks is not None:
            m = layer_masks[l].to(Kf.device)
            cnt = m.sum(-1)
            assert bool((cnt == cnt[0]).all()), "groups retain different page counts (violates Thm. 3)"
            Kq = int(cnt[0].item())
            pid = torch.nonzero(m)[:, 1].view(m.shape[0], Kq)                   # ascending page ids per group
            tok = (pid.unsqueeze(-1) * B + torch.arange(B, device=m.device)).view(m.shape[0], Kq * B)
            gi = tok.unsqueeze(-1).expand(-1, -1, Kf.shape[-1])
            Kf = torch.gather(Kf[0], 1, gi).unsqueeze(0)
            Vf = torch.gather(Vf[0], 1, gi).unsqueeze(0)
        cache.update(Kf, Vf, l)
    cur_len, pos = cache.get_seq_length(), P
    inp = torch.tensor([[ids[P]]], device=dev0)
    out_tokens, first_logits = [], None
    for step in range(max_new):
        out = model(input_ids=inp, past_key_values=cache, position_ids=torch.tensor([[pos]], device=dev0),
                    cache_position=torch.tensor([cur_len], device=dev0), use_cache=True)
        lg = out.logits[0, -1].float()
        if first_logits is None:
            first_logits = lg.cpu()
        nxt = int(lg.argmax().item())
        out_tokens.append(nxt)
        if nxt in eos_ids:
            break
        inp, pos, cur_len = torch.tensor([[nxt]], device=dev0), pos + 1, cur_len + 1
    return out_tokens, first_logits


# =====================================================================================================
# 6. LOGGING
# =====================================================================================================
class RunLog:
    FIELDS = ["experiment", "model", "method", "budget", "context", "subset", "metric", "value", "unit", "hardware",
              "seed", "timestamp"]

    def __init__(self, path, model, hardware):
        new = not os.path.exists(path)
        self.f = open(path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        if new:
            self.w.writeheader()
        self.model, self.hardware, self.n = model, hardware, 0

    def add(self, experiment, method, budget, context, subset, metric, value, unit="", seed=-1):
        if isinstance(value, bool):
            value = int(value)
        self.w.writerow(dict(experiment=experiment, model=self.model, method=method, budget=budget, context=context,
                             subset=subset, metric=metric, value=value, unit=unit, hardware=self.hardware, seed=seed,
                             timestamp=time.strftime("%Y-%m-%dT%H:%M:%S")))
        self.n += 1

    def flush(self):
        self.f.flush()


class WideCsv:
    def __init__(self, path):
        self.path, self.f, self.w = path, None, None

    def write(self, row):
        if self.w is None:
            self.f = open(self.path, "w", newline="")
            self.w = csv.DictWriter(self.f, fieldnames=list(row.keys()))
            self.w.writeheader()
        self.w.writerow(row)

    def flush(self):
        if self.f:
            self.f.flush()


def _mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def _median(xs):
    xs = sorted(x for x in xs if x == x)
    if not xs:
        return float("nan")
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else 0.5 * (xs[m - 1] + xs[m])


def _frac(xs):
    xs = [bool(x) for x in xs]
    return sum(xs) / len(xs) if xs else float("nan")


# =====================================================================================================
# 7. EXPERIMENT DRIVER
# =====================================================================================================
def run_phase1(model, adapter, cfg: Cfg, out_dir: str, hardware: str = "cpu", say=print) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    if cfg.pe_window not in cfg.windows or 1 not in cfg.windows or cfg.snap_window not in cfg.windows:
        raise ValueError("windows must contain 1, pe_window and snap_window")
    cap = AttnCapture(model, windows=cfg.windows, want_h2o=cfg.h2o, h2o_max_T=cfg.h2o_max_T, keep_kv=cfg.gen)
    r, H_KV, L = cap.r, cap.H_KV, len(cap.layers)
    dev0 = next(model.parameters()).device
    log = RunLog(os.path.join(out_dir, "experiment_log.csv"), cfg.model, hardware)
    wg, wh, wp = (WideCsv(os.path.join(out_dir, n)) for n in ("group_rows.csv", "head_rows.csv", "prompt_rows.csv"))
    src = HaystackSource(cfg.haystack_file)
    group_rows, head_rows, prompt_rows, excluded = [], [], [], []
    gen_ok = cfg.gen
    t_start = time.time()

    try:
        for T_target in cfg.contexts:
            for depth in cfg.depths:
                for seed in cfg.seeds:
                    t0 = time.time()
                    rng = random.Random(f"{seed}-{T_target}-{depth}")
                    pr = build_prompt(adapter, src, rng, T_target, depth, cfg.B)
                    P = pr.P
                    quotas = page_quotas(P, cfg.budget, L, H_KV, cfg.B, cfg.hamilton)
                    if min(quotas) < 1:
                        raise ValueError(f"budget {cfg.budget} at P={P}, B={cfg.B} gives a page quota of {min(quotas)} "
                                         f"(< 1 page): need budget*P/B >= 1, i.e. budget >= {cfg.B / P:.4f}")
                    uniform = len(set(quotas)) == 1
                    do_gen = gen_ok and uniform
                    cap.keep_kv = do_gen
                    cap.reset()
                    cap.active = True
                    try:
                        with torch.no_grad():
                            model.model(input_ids=torch.tensor([pr.ids[:P + 1]], device=dev0), use_cache=False)
                    finally:
                        cap.active = False
                    bad = [l for l in range(L) if not all(bool(torch.isfinite(v).all()) for v in cap.A[l].values())]
                    if bad:                                                    # exclusion policy (paper Sec. 6.1, corrected)
                        excluded.append(dict(ctx=P, depth=depth, seed=seed, nonfinite_layers=bad))
                        log.add("p1_prompt", "-", cfg.budget, P, f"depth={depth}", "excluded_nonfinite_layers", len(bad), "layers", seed)
                        log.flush()
                        cap.reset()
                        say(f"[EXCLUDED] T={P} depth={depth} seed={seed}: non-finite attention in layers {bad[:8]} "
                            f"-> prompt excluded from all aggregates (rerun in bf16/fp32)")
                        continue
                    tag = dict(ctx=P, depth=depth, seed=seed)
                    n_pages = math.ceil(P / cfg.B)
                    layer_res = []
                    for l in range(L):
                        res = analyze_layer(l, {k_: _drop_last_key(v) for k_, v in cap.A[l].items()}, pr, cfg, quotas[l], r, H_KV)
                        layer_res.append(res)
                        for row in res["rows"]:
                            row.update(tag)
                            group_rows.append(row)
                            wg.write(row)
                        for hrow in res["heads"]:
                            hrow.update(tag)
                            head_rows.append(hrow)
                            wh.write(hrow)

                    # ---- prompt-level aggregation ---------------------------------------------------
                    cur = [g for g in group_rows if g["ctx"] == P and g["depth"] == depth and g["seed"] == seed]
                    prow = dict(ctx=P, depth=depth, depth_eff=round(pr.depth_eff, 4), seed=seed,
                                needle_s=pr.span[0], needle_e=pr.span[1], code=pr.code, K=quotas[0], n_pages=n_pages,
                                max_one_minus_eps=max(g["one_minus_eps"] for g in cur),
                                n_premise_groups=sum(g["premise"] for g in cur),
                                frac_dH_pos=_frac(g["dH"] > 0 for g in cur),
                                frac_dH_pos_premise=_frac(g["dH"] > 0 for g in cur if g["premise"]),
                                bound_ok_all=int(all(g["bound_ok"] for g in cur)),
                                uor_pooled_min=min(g["uor_pooled"] for g in cur), uor_pooled_max=max(g["uor_pooled"] for g in cur))
                    for m in METHODS:
                        prow[f"strict_group_all_{m}"] = int(all(g[f"ret_all_{m}"] for g in cur))
                        prow[f"strict_union_all_{m}"] = int(all(x["union_all"][m] for x in layer_res))
                        prow[f"any_layer_{m}"] = int(any(g[f"ret_all_{m}"] for g in cur))
                        prow[f"frac_groups_{m}"] = _frac(g[f"ret_all_{m}"] for g in cur)
                        prow[f"premise_ret_{m}"] = _frac(g[f"ret_all_{m}"] for g in cur if g["premise"])
                        union = torch.stack([x["masks"][m] for x in layer_res]).any(0).any(0)
                        prow[f"engine_frac_{m}"] = union.sum().item() / n_pages        # vLLM: block table shared by all layers/groups
                        prow[f"pur_engine_{m}"] = union.sum().item() / max(quotas[0], 1)
                        prow[f"pur_layer_{m}"] = _mean(x["pur_layer"][m] for x in layer_res)
                    for sc in ("lastrow", "snapkv", "h2o"):
                        if f"uor_{sc}" in cur[0]:
                            prow[f"uor_{sc}_mean"] = _mean(g[f"uor_{sc}"] for g in cur)
                            prow[f"uor_{sc}_max"] = max(g[f"uor_{sc}"] for g in cur)
                            prow[f"frac_uor_ge2_{sc}"] = _frac(g[f"uor_{sc}"] >= 2 for g in cur)
                            prow[f"cert1_{sc}"] = sum(g[f"cert1_{sc}"] for g in cur)
                            prow[f"certT_{sc}"] = sum(g[f"certT_{sc}"] for g in cur)
                            prow[f"boundsok_{sc}_all"] = int(all(g[f"boundsok_{sc}"] for g in cur))
                            prow[f"rettok_{sc}"] = _frac(g[f"rettok_{sc}"] for g in cur)

                    # ---- E3: real generation from the compressed cache ------------------------------
                    if do_gen:
                        eos = adapter.eos_ids
                        plans = [("full", None)] + [(m, [x["masks"][m] for x in layer_res]) for m in METHODS]
                        for name, lm in plans:
                            toks, _ = compressed_decode(model, cap, pr.ids, P, lm, cfg.B, cfg.max_new, eos)
                            txt = adapter.decode(toks)
                            ok = pr.code in re.sub(r"[\s,]", "", txt)
                            prow[f"gen_ok_{name}"] = int(ok)
                            if name in ("full", "pageentro"):
                                prow[f"gen_text_{name}"] = txt.strip().replace("\n", " ")[:60]
                    cap.reset()

                    for k_, v in prow.items():
                        if isinstance(v, (int, float)) and k_ not in ("ctx", "depth", "seed", "needle_s", "needle_e"):
                            log.add("p1_prompt", _method_of(k_), cfg.budget, P, f"depth={depth}", k_, v, "", seed)
                    prompt_rows.append(prow)
                    wp.write(prow)
                    for w_ in (wg, wh, wp):
                        w_.flush()
                    log.flush()
                    say(f"[{time.time() - t0:5.1f}s] T={P:6d} depth={depth:4.2f} seed={seed} needle@{pr.depth_eff:.2f} "
                        f"max(1-eps)={prow['max_one_minus_eps']:.3f} premise_groups={prow['n_premise_groups']:3d} "
                        f"strict_union[PE/mean]={prow['strict_union_all_pageentro']}/{prow['strict_union_all_mean']} "
                        + (f"gen[full/PE/mean/stream]={prow['gen_ok_full']}/{prow['gen_ok_pageentro']}/"
                           f"{prow['gen_ok_mean']}/{prow['gen_ok_streaming']}" if do_gen else "gen=off"))
    finally:
        cap.remove()

    summary = summarize(cfg, group_rows, head_rows, prompt_rows, excluded, dict(
        model=cfg.model, r=r, H_Q=cap.H_Q, H_KV=H_KV, L=L, hardware=hardware, torch=torch.__version__,
        python=platform.python_version(), wall_s=round(time.time() - t_start, 1)))
    with open(os.path.join(out_dir, "gate_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def summarize(cfg: Cfg, G, Hrows, Prows, excluded, meta) -> Dict:
    if not Prows:
        return dict(meta=meta, verdict=f"INVALID (all {len(excluded)} prompts excluded for non-finite attention; "
                                       f"rerun in bf16/fp32)", excluded_prompts=len(excluded), excluded=excluded,
                    criteria=[], consistency={}, n_prompts=0, n_gate_prompts=0)
    gp = [p for p in Prows if 0.25 <= p["depth"] <= 0.75]
    gkeys = {(p["ctx"], p["depth"], p["seed"]) for p in gp}
    gg = [g for g in G if (g["ctx"], g["depth"], g["seed"]) in gkeys]
    has_gen = "gen_ok_full" in (Prows[0] if Prows else {})

    def crit(name, desc, value, thr, passed, extra=None):
        d = dict(name=name, description=desc, value=value, threshold=thr, passed=bool(passed))
        if extra:
            d.update(extra)
        return d

    g1v = _frac(p["max_one_minus_eps"] >= cfg.premise_thr for p in gp)
    prem = [g for g in gg if g["premise"]]
    g2v = _frac(g["dH"] > 0 for g in prem)
    g3pe, g3mean = _mean(p["strict_union_all_pageentro"] for p in gp), _mean(p["strict_union_all_mean"] for p in gp)
    crits = [
        crit("G1", "retrieval heads sharpen: fraction of depth 25-75% prompts with max_(l,g)(1-eps) >= premise_thr",
             g1v, cfg.g1_min, g1v >= cfg.g1_min, dict(median_max_one_minus_eps=_median([p["max_one_minus_eps"] for p in gp]))),
        crit("G2", "entropy gap: fraction of premise groups (1-eps>=thr) with DeltaH > 0", g2v, cfg.g2_min,
             prem and g2v >= cfg.g2_min, dict(n_premise_groups=len(prem), frac_dH_pos_all_groups=_frac(g["dH"] > 0 for g in gg))),
        crit("G3", "strict all-layer needle retention (layer-union) of Page-EntroKV, depth 25-75%", g3pe, cfg.g3_min,
             g3pe >= cfg.g3_min, dict(mean_pooling=g3mean,
                                     strict_group_all_pageentro=_mean(p["strict_group_all_pageentro"] for p in gp),
                                     premise_group_retention_pageentro=_mean(p["premise_ret_pageentro"] for p in gp),
                                     premise_group_retention_mean=_mean(p["premise_ret_mean"] for p in gp))),
    ]
    if has_gen:
        rf, rp, rm = (_mean(p[f"gen_ok_{m}"] for p in gp) for m in ("full", "pageentro", "mean"))
        valid = rf >= cfg.g4_full_min
        crits.append(crit("G4", "functional recall from the physically compressed cache (depth 25-75%)", rp, cfg.g4_min,
                          valid and rp >= cfg.g4_min and rp >= rm,
                          dict(full_cache=rf, mean_pooling=rm, max_pooling=_mean(p["gen_ok_max"] for p in gp),
                               streaming=_mean(p["gen_ok_streaming"] for p in gp), harness_valid=valid)))
    consistency = dict(
        thm3_uor_pooled_exactly_1=all(abs(g["uor_pooled"] - 1.0) < 1e-12 for g in G),
        cor2_weight_floor_bound_holds=all(g["bound_ok"] for g in G),
        thm1_cor1_bounds_hold={sc: all(g[f"boundsok_{sc}"] for g in G) for sc in ("lastrow", "snapkv", "h2o") if f"boundsok_{sc}" in G[0]},
        prop4_pur_layer_within_1_HKV=all(1.0 - 1e-9 <= p[f"pur_layer_{m}"] <= meta["H_KV"] + 1e-9 for p in Prows for m in METHODS if p["K"] > 0),
        excluded_prompts=len(excluded))
    bug = not (consistency["thm3_uor_pooled_exactly_1"] and consistency["cor2_weight_floor_bound_holds"]
               and all(consistency["thm1_cor1_bounds_hold"].values()) and consistency["prop4_pur_layer_within_1_HKV"])
    failed = [c["name"] for c in crits if not c["passed"]]
    excl_note = f" [WARNING: {len(excluded)} prompt(s) excluded for non-finite attention]" if excluded else ""
    verdict = "INVALID (harness/theory consistency check failed -- see `consistency`)" if bug else \
              ("INVALID (full-cache recall too low: model/prompt cannot do the task)" if has_gen and not crits[-1]["harness_valid"] else
               ("GO" if not failed else f"NO-GO / PARTIAL (failed: {', '.join(failed)})")) + excl_note

    # census (Fig. 7/8 analogue) -------------------------------------------------------------------
    cen = {}
    for c in ("sink", "retrieval", "contextual"):
        hs = [h for h in Hrows if h["cls"] == c]
        cen[c] = dict(n=len(hs), mean_w_raw=_mean(h["w_raw"] for h in hs), mean_w_iso=_mean(h["w_iso"] for h in hs),
                      mean_H_raw=_mean(h["H_raw"] for h in hs), mean_H_iso=_mean(h["H_iso"] for h in hs))
    ratio = lambda k: (cen["sink"][k] / cen["contextual"][k]) if cen["contextual"][k] == cen["contextual"][k] and cen["contextual"][k] > 0 else float("nan")
    cen["sink_to_context_weight_ratio_raw"], cen["sink_to_context_weight_ratio_iso"] = ratio("mean_w_raw"), ratio("mean_w_iso")

    by_depth = {}
    for d in sorted({p["depth"] for p in Prows}):
        ps = [p for p in Prows if p["depth"] == d]
        e = dict(n=len(ps), max_one_minus_eps=_mean(p["max_one_minus_eps"] for p in ps))
        for m in METHODS:
            e[f"strict_union_{m}"] = _mean(p[f"strict_union_all_{m}"] for p in ps)
            e[f"any_layer_{m}"] = _mean(p[f"any_layer_{m}"] for p in ps)
            if has_gen:
                e[f"gen_{m}"] = _mean(p[f"gen_ok_{m}"] for p in ps)
        if has_gen:
            e["gen_full"] = _mean(p["gen_ok_full"] for p in ps)
        by_depth[str(d)] = e

    replay = {}
    for sc in ("lastrow", "snapkv", "h2o"):
        if f"uor_{sc}" in G[0]:
            replay[sc] = dict(mean_uor=_mean(g[f"uor_{sc}"] for g in G), max_uor=max(g[f"uor_{sc}"] for g in G),
                              frac_uor_ge2=_frac(g[f"uor_{sc}"] >= 2 for g in G), cert1=sum(g[f"cert1_{sc}"] for g in G),
                              certT=sum(g[f"certT_{sc}"] for g in G), mean_D=_mean(g[f"dmean_{sc}"] for g in G), n_cells=len(G))
    engine = {m: dict(pur_layer_mean=_mean(p[f"pur_layer_{m}"] for p in Prows), pur_engine_mean=_mean(p[f"pur_engine_{m}"] for p in Prows),
                      retained_fraction_if_block_table_shared_by_all_layers=_mean(p[f"engine_frac_{m}"] for p in Prows))
              for m in METHODS}
    return dict(meta=meta, config={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
                verdict=verdict, criteria=crits, consistency=consistency, census=cen, by_depth=by_depth,
                structural_replay=replay, page_union=engine, n_prompts=len(Prows), n_gate_prompts=len(gp),
                excluded_prompts=len(excluded), excluded=excluded)


def print_summary(S: Dict, say=print):
    say("\n" + "=" * 100 + f"\nVERDICT: {S['verdict']}\n" + "=" * 100)
    for c in S["criteria"]:
        say(f"  {c['name']} [{'PASS' if c['passed'] else 'FAIL'}] value={c['value']:.3f} (threshold {c['threshold']})  {c['description']}")
    say(f"  consistency: {S['consistency']}")
    cen = S["census"]
    say("  census: " + "; ".join(f"{k}: n={cen[k]['n']} w_raw={cen[k]['mean_w_raw']:.3f} w_iso={cen[k]['mean_w_iso']:.3f}" for k in ("sink", "retrieval", "contextual")))
    say(f"  sink/context weight ratio: raw={cen['sink_to_context_weight_ratio_raw']:.2f}x -> isolated={cen['sink_to_context_weight_ratio_iso']:.2f}x")
    for sc, d in S["structural_replay"].items():
        say(f"  replay[{sc}]: mean UOR={d['mean_uor']:.2f} max={d['max_uor']:.2f} frac>=2={d['frac_uor_ge2']:.2f} cert1={d['cert1']} certT={d['certT']} / {d['n_cells']} cells")
    for m, d in S["page_union"].items():
        say(f"  page-union[{m}]: per-layer PUR={d['pur_layer_mean']:.2f}  engine-wide retained fraction={d['retained_fraction_if_block_table_shared_by_all_layers']:.2f}")


# =====================================================================================================
# 8. MODEL LOADING (real run)
# =====================================================================================================
def load_hf(cfg: Cfg, dtype_arg: str, model_path: Optional[str] = None, hf_config=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    source = model_path or cfg.model
    local_kw = {"local_files_only": True} if model_path else {}
    tok = AutoTokenizer.from_pretrained(source, **local_kw)
    cuda = torch.cuda.is_available()
    if dtype_arg == "auto":
        dtype = torch.bfloat16 if cuda and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = dict(fp16=torch.float16, bf16=torch.bfloat16, fp32=torch.float32)[dtype_arg]
    kw = dict(attn_implementation="sdpa")
    if hf_config is not None:
        kw["config"] = hf_config
    if cuda:
        kw["device_map"] = "auto"
        kw["max_memory"] = {i: f"{int(torch.cuda.get_device_properties(i).total_memory * 0.85 / 2**30)}GiB"
                            for i in range(torch.cuda.device_count())}
    try:
        model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, **kw, **local_kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype, **kw, **local_kw)
    model.eval()
    hw = ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())) if cuda else "cpu"
    return model, HFAdapter(tok), f"{hw} [{str(dtype).split('.')[-1]}]"


# =====================================================================================================
# 9. SELF-TESTS  (CPU, no weights): math identities + capture/decode equivalence on a tiny GQA Llama
# =====================================================================================================
class ByteAdapter:
    """Byte-level toy tokenizer so the full pipeline runs offline in the self-test."""
    eos_ids = {257}

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="ignore")

    def wrap(self):
        return [256] + self.encode("<user>"), self.encode("</user><assistant>")


def tiny_model(seed=0, layers=4, attn="eager", qk_scale=12.0):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    c = LlamaConfig(vocab_size=260, hidden_size=128, intermediate_size=256, num_hidden_layers=layers,
                    num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096)
    c._attn_implementation = attn
    m = LlamaForCausalLM(c).eval()
    with torch.no_grad():
        for lyr in m.model.layers:                 # larger q/k scale -> peaky, heterogeneous heads
            lyr.self_attn.q_proj.weight.mul_(qk_scale)
            lyr.self_attn.k_proj.weight.mul_(qk_scale)
    return m


def run_selftests() -> bool:
    results: List[Tuple[str, bool, str]] = []

    def check(name, fn):
        try:
            msg = fn()
            results.append((name, True, msg or ""))
        except Exception as ex:                                            # noqa: BLE001
            results.append((name, False, f"{type(ex).__name__}: {ex}"))

    g = torch.Generator().manual_seed(0)

    def t_renyi():
        p = torch.softmax(torch.randn(5, 300, generator=g, dtype=torch.float64) * 2, -1)
        assert torch.allclose(renyi_entropy(p, 2.0), -torch.log((p ** 2).sum(-1)), atol=1e-12)
        assert torch.allclose(renyi_entropy(p, 1.0), -(p * p.log()).sum(-1), atol=1e-12)
        assert torch.allclose(renyi_entropy(p, 1.0 + 1e-6), renyi_entropy(p, 1.0), atol=1e-4)      # Shannon limit
        assert torch.allclose(renyi_entropy(p, float("inf")), -torch.log(p.max(-1).values))
        h999 = renyi_entropy(p, 999.0)
        assert torch.all(h999 > 0) and torch.allclose(h999, -torch.log(p.max(-1).values), rtol=0.03)   # no underflow
        u = torch.full((1, 1000), 1e-3, dtype=torch.float64)
        assert abs(renyi_entropy(u, 2.0).item() - math.log(1000)) < 1e-9
        oh = torch.zeros(1, 1000, dtype=torch.float64); oh[0, 7] = 1.0
        assert renyi_entropy(oh, 2.0).item() == 0.0
        for a in (0.5, 1.0, 2.0, 999.0):
            h = renyi_entropy(p, a)
            assert torch.all(h >= 0) and torch.all(h <= math.log(300) + 1e-9), a
        hs = [renyi_entropy(p, a) for a in (0.5, 1.0, 2.0, 999.0)]
        assert all(torch.all(hs[i] >= hs[i + 1] - 1e-12) for i in range(3)), "Renyi must be non-increasing in alpha"
        # agreement with Listing-1 formula (eps inside the log) to 1e-6 for alpha=2
        l1 = (1.0 / (1.0 - 2.0)) * torch.log((p ** 2).sum(-1) + 1e-12)
        assert torch.allclose(renyi_entropy(p, 2.0), l1, atol=1e-6)
        return "alpha in {0.5,1,2,999,inf}; ordering; [0,ln T]; matches Listing 1 to 1e-6"

    def t_sink():
        T, ns, delta, tau = 4096, 4, 0.05, 0.5
        N = T - ns
        a = torch.full((T,), delta / N, dtype=torch.float64); a[0] = 1 - delta                # pure sink head, one BOS-like sink
        h_iso, _ = sink_isolated_entropy(a, ns, 2.0)
        assert abs(h_iso.item() - math.log(N)) < 1e-9                                          # isolation -> ln N exactly
        assert renyi_entropy(a, 2.0).item() < -2 * math.log(1 - delta) + 0.01                  # raw looks "sharp" (Remark 2)
        a4 = torch.full((T,), delta / N, dtype=torch.float64); a4[:ns] = (1 - delta) / ns       # mass spread over 4 sink tokens
        assert 1.0 < renyi_entropy(a4, 2.0).item() < 2.0                                       # still O(1): ~ln 4, NOT ~0
        assert abs(sink_isolated_entropy(a4, ns, 2.0)[0].item() - math.log(N)) < 1e-9
        r_ = torch.full((T,), 0.05 / (N - 1), dtype=torch.float64); r_[:ns] = 0; r_[100] = 0.95
        h_ret, _ = sink_isolated_entropy(r_, ns, 2.0)
        assert h_ret.item() <= -2 * math.log(0.95) + 1e-9                                      # Thm. 2 is an upper bound
        w = group_softmax_weights(torch.stack([h_iso, h_ret]).reshape(-1), 2, tau)
        assert w[0, 0] < 1e-3 and w[0, 1] > 0.999
        deg = torch.zeros(T, dtype=torch.float64); deg[:ns] = 0.25                              # all-sink degenerate head
        assert abs(sink_isolated_entropy(deg, ns, 2.0)[0].item() - 27.631) < 1e-3
        return f"sink H_iso=ln N exact; degenerate head H=27.63; sink weight {w[0,0].item():.2e}"

    def t_prop2():
        H = torch.tensor([0.3, 1.0, 2.5, 4.0], dtype=torch.float64)
        assert torch.allclose(group_softmax_weights(H, 4, 1e9), torch.full((1, 4), 0.25, dtype=torch.float64), atol=1e-6)
        assert group_softmax_weights(H, 4, 1e-3)[0, 0] > 1 - 1e-9
        prev = None
        for tau in (0.1, 0.2, 0.5, 1, 2, 5, 10, 25, 50):
            w = group_softmax_weights(H, 4, tau)[0]
            assert bool(torch.all(w[:-1] >= w[1:])), "weights non-increasing in entropy"
            if prev is not None:
                assert w.max() <= prev + 1e-12, "max weight monotone in tau"
            prev = w.max()
        return "tau->inf = 1/r, tau->0 = one-hot, monotone"

    def t_prop1_thm1():
        gens = torch.Generator().manual_seed(1)
        n_checked = 0
        for r_ in (2, 3, 4, 6, 8):
            for T_, k_ in ((120, 10), (300, 30), (200, 100)):
                for mix in (0.0, 0.2, 0.5, 0.8, 1.0, 3.0):
                    shared = torch.randn(1, 1, T_, generator=gens, dtype=torch.float64)
                    sc = mix * shared + torch.randn(6, r_, T_, generator=gens, dtype=torch.float64)
                    mk, _ = stable_topk(sc, k_)
                    st = union_stats(mk)
                    assert bool(st["bounds_ok"].all()), (r_, T_, k_, mix)
                    if r_ == 2:
                        assert torch.allclose(st["uor"], 2.0 / (2.0 - (1.0 - st["jbar"])), atol=1e-12)   # Prop. 1 exact
                    n_checked += mk.shape[0]
        dis = torch.zeros(1, 4, 40, dtype=torch.bool)
        for i in range(4):
            dis[0, i, i * 10:(i + 1) * 10] = True
        st = union_stats(dis)
        assert abs(st["uor"].item() - 4.0) < 1e-12 and abs(st["lb_sand"].item() - 4.0) < 1e-12
        idn = torch.zeros(1, 4, 40, dtype=torch.bool); idn[..., :10] = True
        st = union_stats(idn)
        assert abs(st["uor"].item() - 1.0) < 1e-12 and abs(st["lb_sand"].item() - 1.0) < 1e-12
        for r_, ex1, exT in ((4, 1 / 6, 1 / 5), (8, 3 / 28, 3 / 11)):                            # Table 2 thresholds
            Jb = ex1
            assert abs(max(1.0, r_ - r_ * (r_ - 1) * Jb) - 2.0) < 1e-12
            f = exT / (1 + exT)
            assert abs(r_ / (1 + 2 * (r_ - 1) * f) - 2.0) < 1e-12
        return f"{n_checked} random groups: Cor.1 and Thm.1 bounds hold; Prop.1 exact; tight at disjoint/identical; Table 2 thresholds"

    def t_thm3():
        base = torch.randn(7, 200, generator=g, dtype=torch.float64)
        for sc in (base, torch.zeros(7, 200, dtype=torch.float64), (base * 3).round() / 3):      # incl. massive ties
            for k_ in (0, 1, 17, 200, 500):
                m, _ = stable_topk(sc, k_)
                assert bool((m.sum(-1) == min(k_, 200)).all())
        z = torch.zeros(1, 50, dtype=torch.float64)
        m, _ = stable_topk(z, 5)
        assert m[0, :5].all() and not m[0, 5:].any()                                             # tie -> lowest index
        return "exact |TopK| under ties; deterministic tie-break"

    def t_quota():
        K = quotas_from_total(32768, 32, 8, 16, True)                                              # Appendix C.5 case A
        assert set(K) == {8} and sum(K) * 128 == 32768
        K = quotas_from_total(35000, 32, 8, 16, True)                                              # case B
        assert K[:17] == [9] * 17 and K[17:] == [8] * 15 and sum(K) * 128 == 34944
        assert page_quotas(4096, 0.2, 32, 8, 16) == [51] * 32 and page_quotas(2500, 0.2, 32, 8, 16)[0] == 31
        assert sum(page_quotas(4096, 0.2, 32, 8, 16, hamilton=True)) == int(4096 * 32 * 8 * 0.2 // 128)
        return "Appendix C.5 cases A/B reproduced; K=51 at T=4096, 20%"

    def t_bounds_table():
        rows = {}
        for T_ in (4096, 8192, 16384, 32768, 65536, 131072):
            N = T_ - 4
            D = 7 * N ** (-2.0)
            C = math.exp(-math.log(2) / 0.5)
            rows[T_] = (D, 0.95 * D / (C + D))
        table = {4096: 1.59e-6, 8192: 3.97e-7, 16384: 9.92e-8, 32768: 2.48e-8, 65536: 6.20e-9}
        for T_, v in table.items():
            assert abs(rows[T_][1] - v) / v < 0.01, (T_, rows[T_][1], v)
        assert abs(rows[131072][0] - 4.08e-10) / 4.08e-10 < 0.01
        d128 = rows[131072][1]
        assert abs(d128 - 1.55e-9) < 0.02e-9
        # engine-path check at T=4096, r=8 with a premise-satisfying synthetic group (Fig. C.9a analogue)
        T_, ns, r_, tau = 4096, 4, 8, 0.5
        N = T_ - ns
        A = torch.zeros(r_, T_, dtype=torch.float64)
        A[1:, :] = 1.0 / T_                                                                        # uniform siblings
        A[0, ns:] = 0.05 / (N - 1); A[0, 1000] = 0.95
        H, _ = sink_isolated_entropy(A, ns, 2.0)
        w = group_softmax_weights(H, r_, tau)
        pooled = pool_group(A, r_, "entropy", w)[0]
        C_ret = math.exp(-H[0].item() / tau)
        D = (torch.exp(-H[1:] / tau)).sum().item()
        Delta = 0.95 * D / (C_ret + D)
        assert pooled[1000].item() >= 0.95 - Delta - 1e-12 and abs(pooled[1000].item() - 0.95) < 1e-4
        mean_mass = pool_group(A, r_, "mean")[0, 1000].item()
        assert abs(mean_mass - (0.95 + 7 / T_) / 8) < 1e-9 and pooled[1000].item() / mean_mass > 7.9
        return (f"Table C.10 rows 4k-64k reproduced; Delta(128k)=0.95*4D={d128:.3e} (the pre-correction table printed 1.63e-9 = "
                f"4D without the (1-eps) factor); synthetic r=8 pooled/mean = {pooled[1000].item()/mean_mass:.2f}x")

    def t_blockmax():
        s = torch.zeros(1, 32, dtype=torch.float64); s[0, 5] = 0.95; s[0, 16:32] = 0.06
        bm, bmean = block_max(s, 16), s.reshape(1, 2, 16).mean(-1)
        assert abs(bm[0, 0].item() - 0.95) < 1e-12 and bmean[0, 1].item() > bmean[0, 0].item()   # mean would evict needle page
        _, rk = stable_topk(bm, 1)
        assert rk[0, 0].item() == 0                                                              # Lemma 1
        s2 = torch.rand(3, 37, dtype=torch.float64)
        assert block_max(s2, 16).shape == (3, 3)
        return "block-max keeps needle page; block-mean would not (paper's 0.0594 vs 0.06)"

    def t_capture():
        m = tiny_model()
        cap = AttnCapture(m, windows=(1, 32), want_h2o=True, h2o_chunk=17)
        ids = torch.randint(0, 256, (1, 80), generator=g)
        cap.active = True
        with torch.no_grad():
            out = m(ids, output_attentions=True, use_cache=False)
        cap.active = False
        err = 0.0
        for l in range(len(m.model.layers)):
            att = out.attentions[l][0].double()
            err = max(err, (cap.A[l][1].double() - att[:, -1, :]).abs().max().item(),
                      (cap.A[l][32].double() - att[:, -32:, :].mean(1)).abs().max().item(),
                      (cap.A[l]["h2o"].double() - att.sum(1) / 80).abs().max().item())
        cap.remove()
        assert err < 1e-5, err
        return f"recomputed attention (last row, 32-row mean, chunked H2O) == HF eager, max|diff|={err:.1e}"

    def _setup_decode():
        m = tiny_model(seed=3)
        cap = AttnCapture(m, windows=(1,), keep_kv=True)
        P, B = 64, 16
        ids = torch.randint(0, 256, (1, P + 1), generator=g)
        cap.active = True
        with torch.no_grad():
            m.model(input_ids=ids[:, :P], use_cache=False)
        cap.active = False
        return m, cap, ids, P, B

    def t_decode_full():
        m, cap, ids, P, B = _setup_decode()
        _, lg = compressed_decode(m, cap, ids[0].tolist(), P, None, B, 1, set())
        with torch.no_grad():
            ref = m(ids, use_cache=False).logits[0, -1].float()
        err = (lg - ref).abs().max().item()
        assert err < 1e-4, err
        # all pages retained through the gather path must also match
        full = [torch.ones(2, P // B, dtype=torch.bool)] * len(m.model.layers)
        _, lg2 = compressed_decode(m, cap, ids[0].tolist(), P, full, B, 1, set())
        assert (lg2 - ref).abs().max().item() < 1e-4
        cap.remove()
        return f"decode from cache == full forward (positions/RoPE/GQA correct), max|diff|={err:.1e}"

    def t_decode_partial():
        m, cap, ids, P, B = _setup_decode()
        H_Q, H_KV, r_ = 8, 2, 4
        mk = torch.zeros(H_KV, P // B, dtype=torch.bool)
        mk[0, [0, 2]] = True; mk[1, [1, 3]] = True                                               # different pages per group
        lm = [mk] * len(m.model.layers)
        _, lg = compressed_decode(m, cap, ids[0].tolist(), P, lm, B, 1, set())
        keep = torch.zeros(H_KV, P + 1, dtype=torch.bool)
        for gi in range(H_KV):
            for p in mk[gi].nonzero().flatten().tolist():
                keep[gi, p * B:(p + 1) * B] = True
        keep[:, P] = True
        mask = torch.triu(torch.full((P + 1, P + 1), float("-inf")), 1)[None, None].repeat(1, H_Q, 1, 1)
        for h in range(H_Q):
            mask[0, h, -1, ~keep[h // r_]] = float("-inf")
        with torch.no_grad():
            ref = m(ids, attention_mask=mask, use_cache=False).logits[0, -1].float()
        err = (lg - ref).abs().max().item()
        assert err < 1e-4, err
        full_lg = m(ids, use_cache=False).logits[0, -1].float()
        assert (full_lg - ref).abs().max().item() > 1e-3, "eviction should change the logits (test would be vacuous)"
        cap.remove()
        return f"physically gathered per-group pages == 4D-masked reference, max|diff|={err:.1e}"


    def t_planted():
        """Plant known head types and check every per-layer quantity (premise path never fires on random weights)."""
        T, B, r_, H_KV_, K = 512, 16, 4, 2, 1
        ns = 4
        def diffuse():
            v = torch.full((T,), 1.0 / (T - ns), dtype=torch.float64); v[:ns] = 0; return v / v.sum()
        A = torch.stack([diffuse() for _ in range(8)])
        v = diffuse() * 0.1; v[200] = 0.9; A[1] = v                       # group 0: retrieval head (index 1), needle value @200
        v = torch.zeros(T, dtype=torch.float64); v[0] = 0.9; v[ns:] = 0.1 / (T - ns); A[2] = v      # sink head
        for h in (0, 3):                                                   # siblings: 50% on an attractor token 300
            v = diffuse() * 0.5; v[300] += 0.5; A[h] = v
        v = diffuse() * 0.3; v[201] = 0.7; A[6] = v                       # group 1: weaker retrieval head (index 2)
        Ad = {1: A.float(), 32: A.float(), "h2o": A.float()}
        pr = Prompt(list(range(T + 1)), T, (200, 202), "000000", 0.4, 0.4)
        cfg = Cfg(B=B, snap_window=32, sink_thr=0.5, ret_thr=0.1, tau=0.5)
        res = analyze_layer(0, Ad, pr, cfg, K, r_, H_KV_)
        r0, r1 = res["rows"]
        assert r0["hstar"] == 1 and abs(r0["one_minus_eps"] - 0.9) < 1e-6 and r0["premise"] == 1 and r0["dH"] > 0
        assert r1["hstar"] == 2 and abs(r1["one_minus_eps"] - 0.7) < 1e-6 and r1["premise"] == 1 and r1["dH"] > 0
        assert r0["bound_ok"] == 1 and r1["bound_ok"] == 1
        assert r0["ret_all_pageentro"] == 1 and r0["ret_all_mean"] == 0, "K=1: entropy pooling keeps needle page, mean keeps the attractor"
        assert res["masks"]["mean"][0, 300 // B] and res["masks"]["pageentro"][0, 200 // B]
        assert r0["pooled_over_mean"] > 2.0 and r0["uor_pooled"] == 1.0
        cls = {h["head"]: h["cls"] for h in res["heads"]}
        assert cls[2] == "sink" and cls[1] == "retrieval" and cls[0] == "contextual"
        hd = {h["head"]: h for h in res["heads"]}
        assert hd[2]["w_raw"] > hd[2]["w_iso"] and hd[1]["w_iso"] > hd[1]["w_raw"], "isolation lowers sink weight, raises retrieval"
        return (f"planted heads recovered; K=1 dilution reproduced: entropy-pooling keeps needle page, mean-pooling keeps attractor "
                f"(pooled/mean needle mass {r0['pooled_over_mean']:.1f}x); sink w {hd[2]['w_raw']:.3f}->{hd[2]['w_iso']:.3f}")

    def t_dtype_sdpa():
        """Real runs use sdpa + fp16/bf16.  fp32 sdpa must match eager; bf16 is checked on a moderately peaked model
        (a 12x-scaled random model has ~1.0 attention on one key, where bf16 rounding legitimately flips near-ties)."""
        ref = tiny_model(seed=7, attn="eager", qk_scale=3.0)
        out = {}
        for tag, attn, dt in (("eager32", "eager", torch.float32), ("sdpa32", "sdpa", torch.float32), ("sdpa-bf16", "sdpa", torch.bfloat16)):
            m = tiny_model(seed=7, attn=attn, qk_scale=3.0)
            m.load_state_dict(ref.state_dict())
            m = m.to(dt)
            cap = AttnCapture(m, windows=(1, 32))
            ids = torch.randint(0, 256, (1, 96), generator=torch.Generator().manual_seed(2))
            cap.active = True
            with torch.no_grad():
                m.model(input_ids=ids, use_cache=False)
            out[tag] = [cap.A[l][1].double() for l in range(4)]
            cap.remove()
        e_sdpa = max((a - b).abs().max().item() for a, b in zip(out["eager32"], out["sdpa32"]))
        e_bf = max((a - b).abs().max().item() for a, b in zip(out["eager32"], out["sdpa-bf16"]))
        assert e_sdpa < 1e-4, e_sdpa
        assert e_bf < 0.05, e_bf
        for a in out["sdpa-bf16"]:
            assert torch.isfinite(a).all() and torch.allclose(a.sum(-1), torch.ones(8, dtype=torch.float64), atol=1e-4)
        return f"capture matches under sdpa fp32 (max|diff|={e_sdpa:.1e}); bf16 weights: finite, normalised, max|diff|={e_bf:.1e}"


    def t_nan_exclusion():
        """Non-finite attention must be EXCLUDED and COUNTED -- never zero-filled (corrected Sec. 6.1 policy)."""
        m = tiny_model(seed=9)
        with torch.no_grad():
            m.model.layers[1].self_attn.q_proj.weight[0, 0] = float("nan")
        cfg = Cfg(model="tiny-poisoned", contexts=(512,), depths=(0.25, 0.75), seeds=(0,), budget=0.25,
                  windows=(1, 8, 32), snap_window=8, max_new=2)
        with tempfile.TemporaryDirectory() as d:
            S = run_phase1(m, ByteAdapter(), cfg, d, "cpu", say=lambda *_: None)
            assert not os.path.exists(os.path.join(d, "group_rows.csv")), "no group rows may be written for excluded prompts"
        assert S["excluded_prompts"] == 2 and S["n_prompts"] == 0 and S["verdict"].startswith("INVALID (all 2 prompts excluded")
        # an unpoisoned model with the SAME config must produce rows (the exclusion is data-dependent, not unconditional)
        with tempfile.TemporaryDirectory() as d:
            S2 = run_phase1(tiny_model(seed=9), ByteAdapter(), cfg, d, "cpu", say=lambda *_: None)
        assert S2["excluded_prompts"] == 0 and S2["n_prompts"] == 2
        # analyze_layer refuses non-finite input instead of silently repairing it
        try:
            analyze_layer(0, {1: torch.full((8, 512), float("nan")), 8: torch.full((8, 512), float("nan"))},
                          Prompt(list(range(513)), 512, (100, 102), "0", 0.2, 0.2), cfg, 8, 4, 2)
            raise AssertionError("analyze_layer accepted NaN")
        except ValueError:
            pass
        return "poisoned layer -> prompts excluded+counted, verdict INVALID, no zero-filled rows; clean model unaffected"

    def t_e2e():
        m = tiny_model(seed=5)
        cfg = Cfg(model="tiny-random-llama", contexts=(512,), depths=(0.0, 0.5, 1.0), seeds=(0,), budget=0.25,
                  windows=(1, 8, 32), snap_window=8, max_new=3, h2o_max_T=1024)
        with tempfile.TemporaryDirectory() as d:
            S = run_phase1(m, ByteAdapter(), cfg, d, "cpu", say=lambda *_: None)
            for f in ("experiment_log.csv", "group_rows.csv", "head_rows.csv", "prompt_rows.csv", "gate_summary.json"):
                assert os.path.getsize(os.path.join(d, f)) > 0, f
        c = S["consistency"]
        assert c["thm3_uor_pooled_exactly_1"] and c["cor2_weight_floor_bound_holds"] and c["prop4_pur_layer_within_1_HKV"], c
        assert all(c["thm1_cor1_bounds_hold"].values()) and c["excluded_prompts"] == 0, c
        return f"3 prompts end-to-end; consistency={c['thm1_cor1_bounds_hold']}; verdict on random weights = {S['verdict'][:40]}"

    for name, fn in (("Renyi family (Def.3, Table 5b)", t_renyi), ("Sink isolation / Thm.2 / C.11", t_sink),
                     ("Prop.2 temperature limits", t_prop2), ("Prop.1 + Cor.1 + Thm.1 certificates", t_prop1_thm1),
                     ("Thm.3 exact cardinality", t_thm3), ("Prop.3 quotas (App. C.5)", t_quota),
                     ("Cor.2 / Table C.10 / Remark 4 numerics", t_bounds_table), ("Block-max + Lemma 1", t_blockmax),
                     ("Capture == HF eager attention", t_capture), ("Compressed decode == full forward", t_decode_full),
                     ("Compressed decode == masked reference", t_decode_partial),
                     ("Planted retrieval/sink heads + K=1 dilution", t_planted), ("sdpa + bf16 capture path", t_dtype_sdpa),
                     ("NaN exclusion policy (not zero-fill)", t_nan_exclusion),
                     ("End-to-end pipeline (tiny GQA Llama)", t_e2e)):
        check(name, fn)
    ok = True
    print("\nSELF-TEST RESULTS")
    for n, p, msg in results:
        ok &= p
        print(f"  [{'PASS' if p else 'FAIL'}] {n}" + (f"  -- {msg}" if msg else ""))
    print("ALL PASSED" if ok else "SOME FAILED")
    return ok


# =====================================================================================================
# 10. CLI
# =====================================================================================================
def _list(s, typ):
    return tuple(typ(x) for x in s.split(",") if x != "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    r_ = sp.add_parser("run")
    d = Cfg()
    r_.add_argument("--model", default=d.model)
    r_.add_argument("--model-path", default=None, help="Local HF snapshot; preserve --model as the result label")
    r_.add_argument("--contexts", default="2048,4096")
    r_.add_argument("--depths", default="0,0.25,0.5,0.75,1.0")
    r_.add_argument("--seeds", default="0,1,2")
    r_.add_argument("--budget", type=float, default=d.budget)
    r_.add_argument("--block", type=int, default=d.B)
    r_.add_argument("--tau", type=float, default=d.tau)
    r_.add_argument("--alpha", type=float, default=d.alpha)
    r_.add_argument("--windows", default="1,32")
    r_.add_argument("--pe_window", type=int, default=d.pe_window)
    r_.add_argument("--hamilton", action="store_true", help="largest-remainder quotas (disables generation: ragged layers)")
    r_.add_argument("--no_h2o", action="store_true")
    r_.add_argument("--no_gen", action="store_true")
    r_.add_argument("--max_new", type=int, default=d.max_new)
    r_.add_argument("--haystack_file", default=None, help="plain-text file for REAL filler text (recommended)")
    r_.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    r_.add_argument("--out", default="runs/phase1")
    for k in ("g1_min", "g2_min", "g3_min", "g4_min"):
        r_.add_argument(f"--{k}", type=float, default=getattr(d, k))
    a = ap.parse_args(argv)

    if a.cmd == "selftest":
        sys.exit(0 if run_selftests() else 1)

    cfg = Cfg(model=a.model, contexts=_list(a.contexts, int), depths=_list(a.depths, float), seeds=_list(a.seeds, int),
              budget=a.budget, B=a.block, tau=a.tau, alpha=a.alpha, windows=_list(a.windows, int), pe_window=a.pe_window,
              hamilton=a.hamilton, h2o=not a.no_h2o, gen=not a.no_gen, max_new=a.max_new, haystack_file=a.haystack_file,
              g1_min=a.g1_min, g2_min=a.g2_min, g3_min=a.g3_min, g4_min=a.g4_min)
    model, adapter, hw = load_hf(cfg, a.dtype, a.model_path)
    S = run_phase1(model, adapter, cfg, a.out, hw)
    print_summary(S)
    print(f"\nWrote {a.out}/gate_summary.json (+ experiment_log.csv, group_rows.csv, head_rows.csv, prompt_rows.csv)")


if __name__ == "__main__":
    main()


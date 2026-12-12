#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LongBench evaluator for Page-EntroKV.

This script reuses the validated attention capture, entropy pooling, page
selection, and compressed-cache decode functions from page_entrokv_phase1.py.
It is designed for the immediate Table-3 repair: same model, same prompt
template, same truncation rule, same greedy decoding, and side-by-side columns
for Full, Page-EntroKV, mean pooling, max pooling, StreamingLLM, and a
SnapKV-style shared-page diagnostic.

Typical Kaggle usage:

  pip install -q "transformers>=4.48" accelerate datasets
  python longbench_page_entrokv.py \
    --phase1_py page_entrokv_phase1.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --tasks qasper,multifieldqa_en,lcc,repobench-p \
    --samples 20 \
    --budget 0.20 \
    --max_context 8192 \
    --out runs/longbench_qwen15b_table3

If the HuggingFace dataset is unavailable, place LongBench json/jsonl files in
--data_dir named qasper.jsonl, multifieldqa_en.jsonl, lcc.jsonl, repobench-p.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import importlib.util
import json
import math
import os
import platform
import random
import re
import string
import sys
import time
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

# Some hosted notebook images lazily expose this private-but-longstanding
# submodule.  Recent Transformers imports TorchDynamo during model-class
# discovery and accesses ``torch._utils`` directly, so load it explicitly
# before any Transformers import.  If this import itself fails, the PyTorch
# installation is incomplete and the notebook runtime must be reset/repaired.
_torch_utils = importlib.import_module("torch._utils")
if not hasattr(torch, "_utils"):
    torch._utils = _torch_utils


DEFAULT_TASKS = ("qasper", "multifieldqa_en", "lcc", "repobench-p")
METHODS = ("full", "pageentro", "mean", "max", "streaming", "snapkv_shared")
QA_TASKS = {"qasper", "multifieldqa_en"}
CODE_TASKS = {"lcc", "repobench-p"}


PROMPTS = {
    "qasper": (
        "You are given a scientific article and a question. Answer the question "
        "as concisely as possible using only the article.\n\n"
        "Article:\n{context}\n\nQuestion: {input}\n\nAnswer:"
    ),
    "multifieldqa_en": (
        "Read the following text and answer the question briefly.\n\n"
        "{context}\n\nQuestion: {input}\n\nAnswer:"
    ),
    "lcc": "Please complete the code given below.\n\n{context}",
    "repobench-p": "Please complete the code given below.\n\n{context}",
}


@dataclass
class Example:
    task: str
    idx: int
    prompt: str
    answers: List[str]
    raw: Dict


def load_phase1(path: str):
    spec = importlib.util.spec_from_file_location("page_entrokv_phase1_local", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import phase1 module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        table = str.maketrans("", "", string.punctuation)
        return text.translate(table)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def qa_f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return float(pred_tokens == gold_tokens)
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def code_sim_score(prediction: str, ground_truth: str) -> float:
    candidate = ""
    for line in prediction.lstrip("\n").splitlines():
        stripped = line.strip()
        if stripped and "`" not in stripped and not stripped.startswith(("#", "//")):
            candidate = stripped
            break
    if not candidate:
        candidate = prediction.strip().splitlines()[0] if prediction.strip() else ""
    return SequenceMatcher(None, candidate, ground_truth.strip()).ratio()


def score_prediction(task: str, prediction: str, answers: Sequence[str]) -> float:
    if not answers:
        return float("nan")
    if task in QA_TASKS:
        return 100.0 * max(qa_f1_score(prediction, a) for a in answers)
    if task in CODE_TASKS:
        return 100.0 * max(code_sim_score(prediction, a) for a in answers)
    raise ValueError(f"No metric registered for task={task!r}")


def build_prompt(task: str, row: Dict) -> str:
    if task not in PROMPTS:
        raise ValueError(f"No prompt template registered for task={task!r}")
    return PROMPTS[task].format(context=row.get("context", ""), input=row.get("input", ""))


def row_answers(row: Dict) -> List[str]:
    ans = row.get("answers", row.get("answer", []))
    if isinstance(ans, str):
        return [ans]
    return [str(x) for x in ans]


def iter_json_records(path: Path) -> Iterable[Dict]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return
    if text[0] == "[":
        for row in json.loads(text):
            yield row
    else:
        for line in text.splitlines():
            line = line.strip()
            if line:
                yield json.loads(line)


def load_task_examples(task: str, data_dir: Optional[str], split: str, samples: int, seed: int) -> List[Example]:
    rows: List[Dict] = []
    if data_dir:
        candidates = [
            Path(data_dir) / f"{task}.jsonl",
            Path(data_dir) / f"{task}.json",
            Path(data_dir) / task / f"{split}.jsonl",
            Path(data_dir) / task / f"{split}.json",
        ]
        for p in candidates:
            if p.exists():
                rows = list(iter_json_records(p))
                break
        if not rows:
            raise FileNotFoundError(f"No local LongBench file found for {task} under {data_dir}")
    else:
        try:
            from datasets import load_dataset
        except Exception as ex:  # noqa: BLE001
            raise RuntimeError("Install `datasets` or pass --data_dir with local LongBench files") from ex
        rows = list(load_dataset("THUDM/LongBench", task, split=split))

    rng = random.Random(f"{task}-{seed}")
    chosen = list(range(len(rows)))
    if samples > 0 and samples < len(chosen):
        chosen = sorted(rng.sample(chosen, samples))
    out = []
    for j, i in enumerate(chosen):
        row = dict(rows[i])
        out.append(Example(task=task, idx=i, prompt=build_prompt(task, row), answers=row_answers(row), raw=row))
    return out


def token_count(adapter, text: str) -> int:
    return len(adapter.encode(text))


def trim_token_ids(ids: List[int], max_prefill: int, B: int) -> Tuple[List[int], int, int]:
    """Return ids of length P+1, where P is B-aligned and both ends survive."""
    if len(ids) < B + 1:
        raise ValueError(f"prompt too short after tokenization: {len(ids)} tokens")
    max_total = max_prefill + 1
    if len(ids) > max_total:
        left = max_total // 2
        right = max_total - left
        ids = ids[:left] + ids[-right:]
    P = ((len(ids) - 1) // B) * B
    total = P + 1
    if total < len(ids):
        left = total // 2
        right = total - left
        ids = ids[:left] + ids[-right:]
    assert len(ids) == P + 1
    return ids, P, total


def make_streaming_mask(H_KV: int, n_pages: int, K: int, dev) -> torch.Tensor:
    m = torch.zeros(H_KV, n_pages, dtype=torch.bool, device=dev)
    if K >= n_pages:
        m[:] = True
    elif K > 0:
        m[:, 0] = True
        if K > 1:
            m[:, n_pages - (K - 1):] = True
    return m


def method_masks(phase1, cap, cfg, P: int, quotas: Sequence[int], r: int, H_KV: int) -> Tuple[Dict[str, List[torch.Tensor]], Dict]:
    B = cfg.B
    masks: Dict[str, List[torch.Tensor]] = {m: [] for m in METHODS if m != "full"}
    snap_layer_shared: List[torch.Tensor] = []
    diagnostics = {
        "engine_frac": {m: [] for m in masks},
        "layer_retained_pages": {m: [] for m in masks},
        "snapkv_uor_layer": [],
    }

    for l in range(len(cap.layers)):
        A = phase1._drop_last_key(cap.A[l][cfg.pe_window]).double()
        if not bool(torch.isfinite(A).all()):
            raise ValueError(f"non-finite attention at layer {l}")
        Hiso, _ = phase1.sink_isolated_entropy(A, cfg.n_sink, cfg.alpha)
        w_iso = phase1.group_softmax_weights(Hiso, r, cfg.tau)
        pooled = {
            "pageentro": phase1.pool_group(A, r, "entropy", w_iso),
            "mean": phase1.pool_group(A, r, "mean"),
            "max": phase1.pool_group(A, r, "max"),
        }
        K = quotas[l]
        n_pages = math.ceil(P / B)
        for name, scores in pooled.items():
            mask, _ = phase1.stable_topk(phase1.block_max(scores, B), K)
            masks[name].append(mask.detach().cpu())
        masks["streaming"].append(make_streaming_mask(H_KV, n_pages, K, A.device).detach().cpu())

        snap = cap.A[l][cfg.snap_window].double()
        snap = phase1._drop_last_key(snap)
        tok_mask, _ = phase1.stable_topk(snap, min(K * B, P))
        tok_mask = tok_mask.reshape(H_KV, r, P)
        page_mask = tok_mask.reshape(H_KV, r, n_pages, B).any(-1).any(1)
        layer_shared = page_mask.any(0, keepdim=True).expand(H_KV, -1)
        snap_layer_shared.append(layer_shared.detach().cpu())
        per_group_pages = page_mask.sum(-1).double()
        diagnostics["snapkv_uor_layer"].append((per_group_pages / max(K, 1)).mean().item())

    if snap_layer_shared:
        # Vanilla HF DynamicCache cannot represent different cache lengths per
        # layer during generation. For this diagnostic, use the physical
        # engine-level shared block table: any page requested by any layer is
        # kept in every layer. The retained fraction reports the memory bloat.
        engine_snap = torch.stack(snap_layer_shared).any(0)
        masks["snapkv_shared"] = [engine_snap.clone() for _ in range(len(cap.layers))]

    for name, layer_masks in masks.items():
        stacked = torch.stack(layer_masks)  # [L, H_KV, n_pages]
        for lm in layer_masks:
            diagnostics["layer_retained_pages"][name].append(float(lm.any(0).sum().item()))
        diagnostics["engine_frac"][name].append(float(stacked.any(0).any(0).sum().item() / stacked.shape[-1]))
    return masks, diagnostics


def decode_text(phase1, model, adapter, cap, ids: List[int], P: int, masks, B: int, max_new: int) -> Tuple[str, float]:
    t0 = time.time()
    toks, _ = phase1.compressed_decode(model, cap, ids, P, masks, B, max_new, adapter.eos_ids)
    dt = time.time() - t0
    return adapter.decode(toks).strip(), dt


def load_hf_model(model_name: str, dtype_arg: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    cuda = torch.cuda.is_available()
    if dtype_arg == "auto":
        dtype = torch.bfloat16 if cuda and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_arg]
    kw = {"attn_implementation": "sdpa", "trust_remote_code": True}
    if cuda:
        kw["device_map"] = "auto"
        kw["max_memory"] = {
            i: f"{int(torch.cuda.get_device_properties(i).total_memory * 0.85 / 2**30)}GiB"
            for i in range(torch.cuda.device_count())
        }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, **kw)
    model.eval()
    return model, tok


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        return
    fields = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def summarize(rows: List[Dict]) -> List[Dict]:
    out = []
    keys = sorted({(r["task"], r["method"]) for r in rows if r.get("status") == "ok"})
    for task, method in keys:
        xs = [r for r in rows if r["task"] == task and r["method"] == method and r.get("status") == "ok"]
        scores = [float(r["score"]) for r in xs if str(r["score"]) != "nan"]
        if not scores:
            continue
        out.append({
            "task": task,
            "method": method,
            "n": len(scores),
            "score_mean": sum(scores) / len(scores),
            "prefill_tokens_mean": sum(float(r["prefill_tokens"]) for r in xs) / len(xs),
            "decode_s_mean": sum(float(r["decode_s"]) for r in xs) / len(xs),
            "engine_frac_mean": _mean_float(r.get("engine_frac", "nan") for r in xs),
        })
    return out


def _mean_float(xs: Iterable) -> float:
    vals = []
    for x in xs:
        try:
            v = float(x)
        except Exception:  # noqa: BLE001
            continue
        if v == v:
            vals.append(v)
    return sum(vals) / len(vals) if vals else float("nan")


def run(args):
    phase1 = load_phase1(args.phase1_py)
    os.makedirs(args.out, exist_ok=True)
    out_dir = Path(args.out)
    model, tok = load_hf_model(args.model, args.dtype)
    adapter = phase1.HFAdapter(tok)
    cfg = phase1.Cfg(
        model=args.model,
        budget=args.budget,
        B=args.block,
        tau=args.tau,
        alpha=args.alpha,
        n_sink=args.n_sink,
        windows=tuple(sorted({args.pe_window, args.snap_window})),
        pe_window=args.pe_window,
        snap_window=args.snap_window,
        h2o=False,
        gen=True,
        max_new=args.max_new,
    )
    cap = phase1.AttnCapture(model, windows=cfg.windows, want_h2o=False, keep_kv=True)
    dev0 = next(model.parameters()).device
    L, H_KV, r = len(cap.layers), cap.H_KV, cap.r
    rows: List[Dict] = []
    tasks = tuple(x.strip() for x in args.tasks.split(",") if x.strip())
    meta = {
        "model": args.model,
        "tasks": tasks,
        "budget": args.budget,
        "block": args.block,
        "tau": args.tau,
        "alpha": args.alpha,
        "max_context": args.max_context,
        "max_new": args.max_new,
        "dtype": args.dtype,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "phase1_py": os.path.abspath(args.phase1_py),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    try:
        for task in tasks:
            examples = load_task_examples(task, args.data_dir, args.split, args.samples, args.seed)
            for ex in examples:
                base = {
                    "task": task,
                    "sample_id": ex.idx,
                    "answers": json.dumps(ex.answers, ensure_ascii=False),
                    "prompt_chars": len(ex.prompt),
                    "prompt_tokens_raw": token_count(adapter, ex.prompt),
                }
                try:
                    ids0 = adapter.encode(ex.prompt)
                    ids, P, used_total = trim_token_ids(ids0, args.max_context, args.block)
                    quotas = phase1.page_quotas(P, args.budget, L, H_KV, args.block, hamilton=False)
                    if min(quotas) < 1:
                        raise ValueError(f"quota below one page at P={P}; increase --max_context or --budget")
                    cap.reset()
                    cap.active = True
                    t_capture = time.time()
                    with torch.no_grad():
                        model.model(input_ids=torch.tensor([ids], device=dev0), use_cache=False)
                    capture_s = time.time() - t_capture
                    cap.active = False
                    masks, diag = method_masks(phase1, cap, cfg, P, quotas, r, H_KV)

                    for method in METHODS:
                        lm = None if method == "full" else masks[method]
                        pred, decode_s = decode_text(phase1, model, adapter, cap, ids, P, lm, args.block, args.max_new)
                        score = score_prediction(task, pred, ex.answers)
                        rows.append({
                            **base,
                            "method": method,
                            "status": "ok",
                            "score": score,
                            "prediction": pred.replace("\n", "\\n")[:1000],
                            "prefill_tokens": P,
                            "used_total_tokens": used_total,
                            "quota_pages_per_layer": quotas[0],
                            "capture_s": capture_s,
                            "decode_s": decode_s,
                            "engine_frac": 1.0 if method == "full" else diag["engine_frac"][method][0],
                            "snapkv_uor_layer_mean": float("nan") if method != "snapkv_shared" else sum(diag["snapkv_uor_layer"]) / len(diag["snapkv_uor_layer"]),
                        })
                    cap.reset()
                    print(f"[OK] {task}#{ex.idx} P={P} " + " ".join(
                        f"{m}={next(rw['score'] for rw in reversed(rows) if rw['task'] == task and rw['sample_id'] == ex.idx and rw['method'] == m):.2f}"
                        for m in METHODS
                    ), flush=True)
                except Exception as exn:  # noqa: BLE001
                    cap.active = False
                    cap.reset()
                    rows.append({**base, "method": "-", "status": "error", "error": f"{type(exn).__name__}: {exn}"})
                    print(f"[ERROR] {task}#{ex.idx}: {type(exn).__name__}: {exn}", flush=True)
                write_csv(out_dir / "longbench_predictions.csv", rows)
                write_csv(out_dir / "longbench_summary.csv", summarize(rows))
    finally:
        cap.remove()

    summary = summarize(rows)
    write_csv(out_dir / "longbench_predictions.csv", rows)
    write_csv(out_dir / "longbench_summary.csv", summary)
    (out_dir / "longbench_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {out_dir / 'longbench_predictions.csv'}")
    print(f"Wrote {out_dir / 'longbench_summary.csv'}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase1_py", default="page_entrokv_phase1.py")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--data_dir", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--samples", type=int, default=20, help="0 means all examples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=float, default=0.20)
    p.add_argument("--block", type=int, default=16)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=2.0)
    p.add_argument("--n_sink", type=int, default=4)
    p.add_argument("--pe_window", type=int, default=1)
    p.add_argument("--snap_window", type=int, default=32)
    p.add_argument("--max_context", type=int, default=8192)
    p.add_argument("--max_new", type=int, default=64)
    p.add_argument("--dtype", default="auto", choices=("auto", "fp16", "bf16", "fp32"))
    p.add_argument("--out", default="runs/longbench_page_entrokv")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())

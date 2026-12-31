"""
Stage 2 Pilot: Independent vs. max_g Shared vs. Frequency-Optimal (Theorem 2) Shared Selection
Reuses src/pooler.py and src/longbench_eval.py directly to match Page-EntroKV's exact pipeline.

Example run on free campus A100 DGX (zero Modal/paid spend):
    python runners/run_stage2_freq_pilot.py --tasks hotpotqa qasper narrativeqa --n-per-task 15

Outputs (resumable):
    paper_artifacts/stage2_freq_pilot/stage2_pilot_results.jsonl
    paper_artifacts/stage2_freq_pilot/stage2_pilot_page_ids.jsonl
    paper_artifacts/stage2_freq_pilot/stage2_pilot_summary.json
"""

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import zipfile
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.longbench_eval import LONGBENCH_PROMPTS, score_longbench_sample
from src.pooler import PrefillQueryObserver, _compute_obs_attention, _pool_from_attn, is_global_attention_layer


METHODS = [
    "indep_mean",
    "cons_mean_maxg",
    "cons_mean_freq",
    "indep_pageentro",
    "cons_pageentro_maxg",
    "cons_pageentro_freq",
]


def _topk_mask_from_scores(scores_2d: torch.Tensor, k_blocks: int, rem: int) -> torch.Tensor:
    """scores_2d: [H_KV, n_blocks] -> bool keep mask [H_KV, n_blocks], locking partial tail block if rem > 0."""
    H_KV, n_blocks = scores_2d.shape
    mask = torch.zeros((H_KV, n_blocks), dtype=torch.bool, device=scores_2d.device)
    if k_blocks >= n_blocks:
        mask.fill_(True)
    elif rem > 0:
        mask[:, -1] = True
        if k_blocks > 1:
            idx = torch.topk(scores_2d[:, :-1], k=k_blocks - 1, dim=-1, sorted=False).indices
            mask[:, :-1].scatter_(-1, idx, True)
    else:
        idx = torch.topk(scores_2d, k=k_blocks, dim=-1, sorted=False).indices
        mask.scatter_(-1, idx, True)
    return mask


def _freq_optimal_mask(indep_mask: torch.Tensor, page_scores: torch.Tensor, k_blocks: int, rem: int) -> torch.Tensor:
    """
    Theorem 2 count-optimal shared selector:
    Picks the K pages requested by the most KV groups (c_p = sum_g 1[p in P_g]).
    Breaks ties deterministically using max_g page_scores[g, p] (strictly scaled below 1.0).
    """
    H_KV, n_blocks = indep_mask.shape
    counts = indep_mask.to(torch.float32).sum(dim=0)  # [n_blocks], values in [0, H_KV]
    tie_break = page_scores.max(dim=0).values.to(torch.float32)
    t_min, t_max = tie_break.min(), tie_break.max()
    if (t_max - t_min) > 0:
        tie_scaled = 0.5 * (tie_break - t_min) / (t_max - t_min)
    else:
        tie_scaled = torch.zeros_like(tie_break)
    combined = (counts + tie_scaled).unsqueeze(0).expand(H_KV, -1)
    return _topk_mask_from_scores(combined, k_blocks, rem)


def compute_layer_masks_and_omissions(
    attn_layer: torch.Tensor,  # [1, H_KV, r, T]
    T: int,
    keep_ratio: float,
    block_size: int,
    tau_g: float,
    sink_size: int,
    var_eps: float,
):
    """Computes masks for all 6 methods plus exact page IDs and omission counts for one layer."""
    _, H_KV, r, _ = attn_layer.shape
    n_blocks = math.ceil(T / block_size)
    rem = T % block_size
    pad = (block_size - rem) % block_size
    k_blocks = max(1, min(n_blocks, int(math.floor(keep_ratio * n_blocks))))

    masks = {}
    layer_stats = {}
    layer_page_ids = {}

    for base_key, pooler_name in [("mean", "mean"), ("pageentro", "page_entrokv")]:
        pooled, h2 = _pool_from_attn(
            attn_layer,
            method=pooler_name,
            tau_g=tau_g,
            sink_size=sink_size,
            var_eps=var_eps,
        )
        used_fallback = False
        if pooler_name == "page_entrokv" and r > 1:
            used_fallback = bool((h2.var(dim=-1, unbiased=False) < var_eps).any().item())

        p = pooled[0]  # [H_KV, T]
        if pad > 0:
            p = torch.nn.functional.pad(p, (0, pad), value=0.0)
        page_scores = p.view(H_KV, n_blocks, block_size).max(dim=-1).values  # [H_KV, n_blocks]

        # 1. Independent per-group top-K
        m_indep = _topk_mask_from_scores(page_scores, k_blocks, rem)
        # 2. Forced-shared maximum-score selector (max_g)
        shared_max_scores = page_scores.max(dim=0, keepdim=True).values.expand(H_KV, -1)
        m_maxg = _topk_mask_from_scores(shared_max_scores, k_blocks, rem)
        # 3. Forced-shared frequency-optimal selector (Theorem 2)
        m_freq = _freq_optimal_mask(m_indep, page_scores, k_blocks, rem)

        masks[f"indep_{base_key}"] = m_indep
        masks[f"cons_{base_key}_maxg"] = m_maxg
        masks[f"cons_{base_key}_freq"] = m_freq

        # Exact request & omission accounting
        total_requests = int(m_indep.sum().item())  # H_KV * k_blocks
        # Omission = group g wanted page p (m_indep[g, p]), shared selector dropped page p (~m_shared[g, p])
        omit_maxg = int((m_indep & ~m_maxg).sum().item())
        omit_freq = int((m_indep & ~m_freq).sum().item())

        # Theoretical union ratio (PUR_l) and Eq. (6) count-optimal floor
        union_pages = int(m_indep.any(dim=0).sum().item())
        pur_l = union_pages / float(k_blocks)
        eq6_floor_pct = 100.0 * (pur_l - 1.0) / float(H_KV)

        layer_stats[base_key] = {
            "total_requests": total_requests,
            "k_blocks": k_blocks,
            "n_blocks": n_blocks,
            "union_pages": union_pages,
            "pur_l": pur_l,
            "eq6_floor_pct": eq6_floor_pct,
            "omit_maxg": omit_maxg,
            "omit_maxg_pct": 100.0 * omit_maxg / max(1, total_requests),
            "omit_freq": omit_freq,
            "omit_freq_pct": 100.0 * omit_freq / max(1, total_requests),
            "used_fallback": used_fallback,
        }
        layer_page_ids[base_key] = {
            "indep_by_group": [torch.nonzero(m_indep[g], as_tuple=False).squeeze(-1).tolist() for g in range(H_KV)],
            "maxg_shared": torch.nonzero(m_maxg[0], as_tuple=False).squeeze(-1).tolist(),
            "freq_shared": torch.nonzero(m_freq[0], as_tuple=False).squeeze(-1).tolist(),
        }

    return masks, layer_stats, layer_page_ids


def build_batched_compacted_cache(base_kv_layers, masks_by_method, block_size: int, seq_len: int):
    """Packs all M methods into one DynamicCache of batch size M with identical kept token counts."""
    cache = DynamicCache()
    k_kept_ref = None
    for l_idx, (k_base, v_base) in enumerate(base_kv_layers):
        _, H_KV, _, D = k_base.shape
        k_list, v_list = [], []
        for m in METHODS:
            pmask = masks_by_method[m][l_idx]  # [H_KV, n_blocks]
            tok_mask = pmask.repeat_interleave(block_size, dim=-1)[..., :seq_len]
            counts = tok_mask.sum(dim=-1)
            k_kept = int(counts[0].item())
            assert int(counts.min().item()) == k_kept and int(counts.max().item()) == k_kept
            if k_kept_ref is None:
                k_kept_ref = k_kept
            else:
                assert k_kept == k_kept_ref
            idx = torch.nonzero(tok_mask, as_tuple=False)[:, 1].view(1, H_KV, k_kept)
            idx_exp = idx.unsqueeze(-1).expand(1, H_KV, k_kept, D)
            k_list.append(torch.gather(k_base, 2, idx_exp))
            v_list.append(torch.gather(v_base, 2, idx_exp))
        cache.update(torch.cat(k_list, dim=0), torch.cat(v_list, dim=0), l_idx)
    return cache, k_kept_ref


@torch.inference_mode()
def greedy_decode_batch(model, first_tok_id: int, cache: DynamicCache, start_pos: int, max_new_tokens: int, eos_ids: set):
    """Greedy decode M methods in parallel using exact original RoPE position_ids."""
    device = next(model.parameters()).device
    bsz = cache.key_cache[0].shape[0]
    generated = [[first_tok_id] for _ in range(bsz)]
    finished = [first_tok_id in eos_ids for _ in range(bsz)]
    cur_tok = torch.full((bsz, 1), first_tok_id, dtype=torch.long, device=device)

    for step in range(1, max_new_tokens):
        if all(finished):
            break
        pos = torch.full((bsz, 1), start_pos + step - 1, dtype=torch.long, device=device)
        out = model(input_ids=cur_tok, past_key_values=cache, position_ids=pos, use_cache=True)
        cache = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)
        for i in range(bsz):
            if not finished[i]:
                tid = int(next_tok[i].item())
                generated[i].append(tid)
                if tid in eos_ids:
                    finished[i] = True
        cur_tok = next_tok.unsqueeze(1)
    return generated


def truncate_prompt(tokenizer, prompt_text: str, max_len: int) -> torch.Tensor:
    ids = tokenizer.encode(prompt_text, add_special_tokens=True)
    if len(ids) > max_len:
        half = max_len // 2
        ids = ids[:half] + ids[-(max_len - half):]
    return torch.tensor([ids], dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=["hotpotqa", "qasper", "narrativeqa"])
    ap.add_argument("--n-per-task", type=int, default=15, help="Examples per task (default 15 -> 45 total)")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--keep-ratio", type=float, default=0.20)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--w-obs", type=int, default=64)
    ap.add_argument("--tau-g", type=float, default=0.5)
    ap.add_argument("--sink-size", type=int, default=4)
    ap.add_argument("--var-eps", type=float, default=1e-4)
    ap.add_argument("--out-dir", default=str(ROOT / "paper_artifacts" / "stage2_freq_pilot"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "stage2_pilot_results.jsonl"
    page_ids_path = out_dir / "stage2_pilot_page_ids.jsonl"
    summary_path = out_dir / "stage2_pilot_summary.json"

    # Resume support
    done_keys = set()
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_keys.add((rec["subset"], rec["sample_id"], rec["method"]))
    print(f"Resuming: {len(done_keys)} method-rows already logged.")

    print(f"Loading {args.model} in bfloat16...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    eos_ids = {tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()
    if hasattr(model.generation_config, "eos_token_id"):
        gc_eos = model.generation_config.eos_token_id
        if isinstance(gc_eos, list):
            eos_ids.update(gc_eos)
        elif gc_eos is not None:
            eos_ids.add(gc_eos)

    lb_zip_path = hf_hub_download(repo_id="THUDM/LongBench", filename="data.zip", repo_type="dataset")
    t0_all = time.perf_counter()
    with zipfile.ZipFile(lb_zip_path, "r") as zf, open(results_path, "a", encoding="utf-8") as f_res, open(page_ids_path, "a", encoding="utf-8") as f_pid:
        for task in args.tasks:
            prompt_tmpl, max_new_tokens = LONGBENCH_PROMPTS[task]
            raw_lines = zf.read(f"data/{task}.jsonl").decode("utf-8").splitlines()
            ds = [json.loads(ln) for ln in raw_lines if ln.strip()]
            print(f"\n=== Task: {task} (first {args.n_per_task}, max_new={max_new_tokens}) ===")

            for idx in range(min(args.n_per_task, len(ds))):
                sample = ds[idx]
                sample_id = str(sample.get("_id", f"{task}_{idx}"))
                if all((task, sample_id, m) in done_keys for m in METHODS):
                    continue

                prompt_text = prompt_tmpl.format(context=sample["context"], input=sample.get("input", ""))
                input_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16]
                input_ids = truncate_prompt(tokenizer, prompt_text, args.max_len).to(next(model.parameters()).device)
                seq_len = int(input_ids.shape[1])

                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    with PrefillQueryObserver(model, w_obs=args.w_obs) as obs:
                        out = model(input_ids=input_ids, use_cache=True)
                    first_tok_id = int(out.logits[0, -1, :].argmax(dim=-1).item())
                    past_kv = out.past_key_values

                    masks_by_method = {m: [] for m in METHODS}
                    base_kv_layers = []
                    agg_stats = {
                        b: {"total_req": 0, "omit_maxg": 0, "omit_freq": 0, "pur_sum": 0.0, "floor_sum": 0.0, "fallbacks": 0, "n_layers": 0}
                        for b in ["mean", "pageentro"]
                    }
                    sample_page_ids = {"subset": task, "sample_id": sample_id, "seq_len": seq_len, "layers": {}}

                    for l_idx in range(len(model.model.layers)):
                        if not is_global_attention_layer(model.config, l_idx):
                            continue
                        k_l = past_kv.key_cache[l_idx]
                        v_l = past_kv.value_cache[l_idx]
                        base_kv_layers.append((k_l, v_l))
                        q_obs = obs.q_obs_by_layer[l_idx]
                        attn_l = _compute_obs_attention(q_obs, k_l, chunk_q=64)
                        m_l, st_l, pid_l = compute_layer_masks_and_omissions(
                            attn_l, seq_len, args.keep_ratio, args.block_size,
                            args.tau_g, args.sink_size, args.var_eps,
                        )
                        for m in METHODS:
                            masks_by_method[m].append(m_l[m])
                        for b in ["mean", "pageentro"]:
                            agg_stats[b]["total_req"] += st_l[b]["total_requests"]
                            agg_stats[b]["omit_maxg"] += st_l[b]["omit_maxg"]
                            agg_stats[b]["omit_freq"] += st_l[b]["omit_freq"]
                            agg_stats[b]["pur_sum"] += st_l[b]["pur_l"]
                            agg_stats[b]["floor_sum"] += st_l[b]["eq6_floor_pct"]
                            agg_stats[b]["fallbacks"] += int(st_l[b]["used_fallback"])
                            agg_stats[b]["n_layers"] += 1
                        sample_page_ids["layers"][str(l_idx)] = pid_l

                    cache_m, k_kept = build_batched_compacted_cache(base_kv_layers, masks_by_method, args.block_size, seq_len)
                    del out, past_kv
                    gen_ids = greedy_decode_batch(model, first_tok_id, cache_m, seq_len, max_new_tokens, eos_ids)
                    del cache_m, base_kv_layers

                elapsed_s = time.perf_counter() - t0
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                ret_frac = k_kept / float(seq_len)

                f_pid.write(json.dumps(sample_page_ids) + "\n")
                f_pid.flush()

                row_scores = {}
                for m_idx, m in enumerate(METHODS):
                    pred = tokenizer.decode(gen_ids[m_idx], skip_special_tokens=True).strip()
                    score = score_longbench_sample(task, pred, sample)
                    row_scores[m] = score
                    base_k = "mean" if "mean" in m else "pageentro"
                    st = agg_stats[base_k]
                    if m.startswith("indep_"):
                        omit_cnt, omit_pct = 0, 0.0
                    elif m.endswith("_maxg"):
                        omit_cnt = st["omit_maxg"]
                        omit_pct = 100.0 * omit_cnt / max(1, st["total_req"])
                    else:
                        omit_cnt = st["omit_freq"]
                        omit_pct = 100.0 * omit_cnt / max(1, st["total_req"])

                    rec = {
                        "subset": task,
                        "sample_id": sample_id,
                        "input_hash": input_hash,
                        "seq_len": seq_len,
                        "kept_tokens": k_kept,
                        "retained_fraction": round(ret_frac, 6),
                        "method": m,
                        "score": score,
                        "prediction": pred,
                        "total_group_requests": st["total_req"],
                        "omitted_requests": omit_cnt,
                        "omitted_pct": round(omit_pct, 4),
                        "mean_pur_l": round(st["pur_sum"] / max(1, st["n_layers"]), 4),
                        "eq6_floor_pct": round(st["floor_sum"] / max(1, st["n_layers"]), 4),
                        "fallback_layers": st["fallbacks"],
                        "elapsed_s": round(elapsed_s, 3),
                        "peak_vram_gb": round(peak_gb, 2),
                    }
                    f_res.write(json.dumps(rec) + "\n")
                f_res.flush()
                print(
                    f"  [{idx+1}/{args.n_per_task}] {sample_id[:8]} T={seq_len} ret={ret_frac*100:.2f}% "
                    f"t={elapsed_s:.1f}s vram={peak_gb:.1f}GB | "
                    f"mean(i/m/f)={row_scores['indep_mean']:.1f}/{row_scores['cons_mean_maxg']:.1f}/{row_scores['cons_mean_freq']:.1f} | "
                    f"ent(i/m/f)={row_scores['indep_pageentro']:.1f}/{row_scores['cons_pageentro_maxg']:.1f}/{row_scores['cons_pageentro_freq']:.1f} | "
                    f"omit_ent(m/f)={100*agg_stats['pageentro']['omit_maxg']/max(1,agg_stats['pageentro']['total_req']):.1f}%/"
                    f"{100*agg_stats['pageentro']['omit_freq']/max(1,agg_stats['pageentro']['total_req']):.1f}%"
                )

    # Summarize results
    rows = [json.loads(ln) for ln in results_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_task = defaultdict(lambda: defaultdict(dict))
    omits = defaultdict(list)
    floors = defaultdict(list)
    for r in rows:
        by_task[r["subset"]][r["sample_id"]][r["method"]] = r["score"]
        omits[r["method"]].append(r["omitted_pct"])
        if r["method"].endswith("_freq"):
            floors[r["method"]].append(r["eq6_floor_pct"])

    macro_means = {}
    for m in METHODS:
        macro_means[m] = round(float(np.mean([np.mean([v[m] for v in mp.values() if m in v]) for mp in by_task.values()])), 3)

    summary = {
        "model": args.model,
        "tasks": args.tasks,
        "n_per_task": args.n_per_task,
        "total_rows": len(rows),
        "wall_seconds": round(time.perf_counter() - t0_all, 1),
        "macro_means": macro_means,
        "mean_omitted_pct": {m: round(float(np.mean(omits[m])), 2) for m in METHODS if omits[m]},
        "mean_eq6_floor_pct": {m: round(float(np.mean(floors[m])), 2) for m in floors},
        "paired_diffs": {
            "mean_freq_minus_maxg": round(macro_means["cons_mean_freq"] - macro_means["cons_mean_maxg"], 3),
            "mean_freq_minus_indep": round(macro_means["cons_mean_freq"] - macro_means["indep_mean"], 3),
            "mean_maxg_minus_indep": round(macro_means["cons_mean_maxg"] - macro_means["indep_mean"], 3),
            "ent_freq_minus_maxg": round(macro_means["cons_pageentro_freq"] - macro_means["cons_pageentro_maxg"], 3),
            "ent_freq_minus_indep": round(macro_means["cons_pageentro_freq"] - macro_means["indep_pageentro"], 3),
            "ent_maxg_minus_indep": round(macro_means["cons_pageentro_maxg"] - macro_means["indep_pageentro"], 3),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 2 PILOT SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

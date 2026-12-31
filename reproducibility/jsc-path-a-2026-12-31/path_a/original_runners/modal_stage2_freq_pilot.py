r"""
Modal Stage 2 Pilot: Independent vs. max_g Shared vs. Frequency-Optimal (Theorem 2) Shared Selection
Matches modal_journal_upgrades.py exactly (L40S, w_obs=32, block_size=16, keep_ratio=0.20, max_len=8192).

Run from C:\Users\iambr\PageEntro-KV:
    modal run runners/modal_stage2_freq_pilot.py
"""

import gzip
import hashlib
import json
import math
import os
import re
import string
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import modal

app = modal.App("page-entrokv-stage2-freq-pilot")
vol = modal.Volume.from_name("page-entrokv-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.49.0",
        "accelerate>=1.0.0",
        "huggingface_hub>=0.26.0",
        "numpy",
        "rouge",
        "fuzzywuzzy",
        "python-Levenshtein",
    )
)

METHODS = [
    "indep_mean",
    "cons_mean_maxg",
    "cons_mean_freq",
    "indep_pageentro",
    "cons_pageentro_maxg",
    "cons_pageentro_freq",
]

LONGBENCH_PROMPTS = {
    "narrativeqa": (
        "You are given a story, which can be either a novel or a movie script, and a question. "
        "Answer the question asconcisely as you can, using a single phrase if possible. "
        "Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story "
        "asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\n"
        "Question: {input}\n\nAnswer:",
        128,
    ),
    "qasper": (
        "You are given a scientific article and a question. Answer the question as concisely as you can, "
        "using a single phrase or sentence if possible. If the question cannot be answered based on the information "
        "in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", "
        "or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n"
        "Answer the question based on the above article as concisely as you can, using a single phrase or sentence "
        "if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". "
        "If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\n"
        "Question: {input}\n\nAnswer:",
        128,
    ),
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "The following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "Question: {input}\nAnswer:",
        32,
    ),
}


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return (2 * precision * recall) / (precision + recall)


def score_sample(prediction: str, sample: dict) -> float:
    best = max(qa_f1_score(prediction, ans) for ans in sample["answers"])
    return round(best * 100.0, 4)


def _topk_mask_from_scores(scores_2d, k_blocks: int, rem: int):
    import torch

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


def _freq_optimal_mask(indep_mask, page_scores, k_blocks: int, rem: int):
    """Theorem 2 count-optimal shared selector with deterministic max_g tie-breaking."""
    import torch

    H_KV, _ = indep_mask.shape
    counts = indep_mask.to(torch.float32).sum(dim=0)
    tie_break = page_scores.max(dim=0).values.to(torch.float32)
    t_min, t_max = tie_break.min(), tie_break.max()
    tie_scaled = 0.5 * (tie_break - t_min) / (t_max - t_min) if (t_max - t_min) > 0 else torch.zeros_like(tie_break)
    combined = (counts + tie_scaled).unsqueeze(0).expand(H_KV, -1)
    return _topk_mask_from_scores(combined, k_blocks, rem)


def compute_layer_masks_and_omissions(
    attn_f,  # [H_Q, T] FP32 mean attention over w_obs queries
    num_kv_heads: int,
    group_size: int,
    block_size: int,
    keep_ratio: float,
    tau_g: float = 0.5,
    sink_size: int = 4,
    var_eps: float = 1e-4,
):
    import torch
    import torch.nn.functional as F

    _, T = attn_f.shape
    grouped = attn_f.view(num_kv_heads, group_size, T)
    n_blocks = math.ceil(T / block_size)
    rem = T % block_size
    pad = (block_size - rem) % block_size
    k_blocks = max(1, min(n_blocks, int(math.floor(keep_ratio * n_blocks))))

    masks = {}
    layer_stats = {}
    layer_page_ids = {}

    for base_key in ("mean", "pageentro"):
        used_fallback = False
        if base_key == "mean":
            pooled = grouped.mean(dim=1)
        else:
            attn_ent = grouped.clone()
            if sink_size > 0:
                attn_ent[..., :min(sink_size, T)] = 0.0
                denom = attn_ent.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                attn_ent = attn_ent / denom
            h2 = -torch.log((attn_ent * attn_ent).sum(dim=-1) + 1e-12)
            weights = F.softmax(-h2 / tau_g, dim=-1).unsqueeze(-1)
            pooled = (weights * grouped).sum(dim=1)
            if group_size > 1 and var_eps > 0:
                low_var = h2.var(dim=-1, unbiased=False) < var_eps
                if low_var.any():
                    used_fallback = True
                    max_pooled = grouped.max(dim=1).values
                    pooled = torch.where(low_var.unsqueeze(-1), max_pooled, pooled)

        if pad > 0:
            pooled = F.pad(pooled, (0, pad), value=0.0)
        page_scores = pooled.view(num_kv_heads, n_blocks, block_size).max(dim=-1).values

        m_indep = _topk_mask_from_scores(page_scores, k_blocks, rem)
        shared_max = page_scores.max(dim=0, keepdim=True).values.expand(num_kv_heads, -1)
        m_maxg = _topk_mask_from_scores(shared_max, k_blocks, rem)
        m_freq = _freq_optimal_mask(m_indep, page_scores, k_blocks, rem)

        masks[f"indep_{base_key}"] = m_indep
        masks[f"cons_{base_key}_maxg"] = m_maxg
        masks[f"cons_{base_key}_freq"] = m_freq

        total_req = int(m_indep.sum().item())
        omit_maxg = int((m_indep & ~m_maxg).sum().item())
        omit_freq = int((m_indep & ~m_freq).sum().item())
        union_pages = int(m_indep.any(dim=0).sum().item())
        pur_l = union_pages / float(k_blocks)
        eq6_floor_pct = 100.0 * (pur_l - 1.0) / float(num_kv_heads)

        layer_stats[base_key] = {
            "total_requests": total_req,
            "omit_maxg": omit_maxg,
            "omit_freq": omit_freq,
            "pur_l": pur_l,
            "eq6_floor_pct": eq6_floor_pct,
            "used_fallback": used_fallback,
        }
        layer_page_ids[base_key] = {
            "indep_by_group": [torch.nonzero(m_indep[g], as_tuple=False).squeeze(-1).tolist() for g in range(num_kv_heads)],
            "maxg_shared": torch.nonzero(m_maxg[0], as_tuple=False).squeeze(-1).tolist(),
            "freq_shared": torch.nonzero(m_freq[0], as_tuple=False).squeeze(-1).tolist(),
        }

    return masks, layer_stats, layer_page_ids


def build_batched_compacted_cache(base_kv_layers, masks_by_method, block_size: int, seq_len: int):
    import torch
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    k_kept_ref = None
    for l_idx, (k_base, v_base) in enumerate(base_kv_layers):
        _, H_KV, _, D = k_base.shape
        k_list, v_list = [], []
        for m in METHODS:
            pmask = masks_by_method[m][l_idx]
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


def greedy_decode_batch(model, first_tok_id: int, cache, start_pos: int, max_new_tokens: int, eos_ids: set):
    import torch

    bs = cache.key_cache[0].shape[0]
    generated = [[first_tok_id] for _ in range(bs)]
    finished = [first_tok_id in eos_ids for _ in range(bs)]
    if all(finished) or max_new_tokens <= 1:
        return generated

    next_input = torch.full((bs, 1), first_tok_id, device="cuda", dtype=torch.long)
    cur_pos = start_pos
    model.config._attn_implementation = "sdpa"
    with torch.inference_mode():
        for _ in range(max_new_tokens - 1):
            pos_ids = torch.full((bs, 1), cur_pos, device="cuda", dtype=torch.long)
            out = model(input_ids=next_input, past_key_values=cache, position_ids=pos_ids, use_cache=True)
            next_tok = out.logits[:, -1, :].argmax(dim=-1)
            for i, tid in enumerate(next_tok.tolist()):
                if not finished[i]:
                    generated[i].append(tid)
                    if tid in eos_ids:
                        finished[i] = True
            if all(finished):
                break
            next_input = next_tok.unsqueeze(-1)
            cur_pos += 1
    return generated


@app.function(
    gpu="L40S",
    image=image,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/results": vol},
    timeout=3600,
)
def run_stage2_pilot(
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    tasks: tuple = ("hotpotqa", "qasper", "narrativeqa"),
    n_per_task: int = 15,
    max_len: int = 8192,
    keep_ratio: float = 0.20,
    block_size: int = 16,
    w_obs: int = 32,
):
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/results/hf_cache"
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    out_dir = Path("/results/stage2_freq_pilot_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "stage2_pilot_results.jsonl"
    page_ids_path = out_dir / "stage2_pilot_page_ids.jsonl"
    summary_path = out_dir / "stage2_pilot_summary.json"

    done_keys = set()
    if results_path.exists():
        for ln in results_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_keys.add((r["subset"], r["sample_id"], r["method"]))
    print(f"Resuming: {len(done_keys)} method-rows already logged.")

    tok = AutoTokenizer.from_pretrained(model_id, token=token)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        token=token,
    )
    model.eval()

    cfg = model.config
    L = cfg.num_hidden_layers
    H_Q = cfg.num_attention_heads
    H_KV = cfg.num_key_value_heads
    r = H_Q // H_KV
    eos_ids = {tok.eos_token_id}
    if isinstance(cfg.eos_token_id, list):
        eos_ids.update(cfg.eos_token_id)
    elif cfg.eos_token_id is not None:
        eos_ids.add(cfg.eos_token_id)

    lb_zip_path = hf_hub_download(repo_id="THUDM/LongBench", filename="data.zip", repo_type="dataset")
    t0_all = time.perf_counter()

    with zipfile.ZipFile(lb_zip_path, "r") as zf, open(results_path, "a", encoding="utf-8") as f_res, open(page_ids_path, "a", encoding="utf-8") as f_pid:
        for task in tasks:
            prompt_tmpl, max_new_tokens = LONGBENCH_PROMPTS[task]
            ds = [json.loads(ln) for ln in zf.read(f"data/{task}.jsonl").decode("utf-8").splitlines() if ln.strip()]
            print(f"\n=== Task: {task} (first {n_per_task}, max_new={max_new_tokens}) ===")

            for idx in range(min(n_per_task, len(ds))):
                sample = ds[idx]
                sample_id = str(sample.get("_id", f"{task}_{idx}"))
                if all((task, sample_id, m) in done_keys for m in METHODS):
                    continue

                prompt_text = prompt_tmpl.format(context=sample["context"], input=sample.get("input", ""))
                prompt_text = tok.apply_chat_template(
                    [{"role": "user", "content": prompt_text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                input_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16]
                ids = tok.encode(prompt_text, add_special_tokens=False)
                if len(ids) > max_len:
                    half = max_len // 2
                    ids = ids[:half] + ids[-(max_len - half):]
                input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
                T = int(input_ids.shape[1])
                w_eff = min(w_obs, max(1, T - 1))

                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    model.config._attn_implementation = "sdpa"
                    pref = model(input_ids[:, :-w_eff], use_cache=True)
                    model.config._attn_implementation = "eager"
                    obs = model(
                        input_ids[:, -w_eff:],
                        past_key_values=pref.past_key_values,
                        use_cache=True,
                        output_attentions=True,
                    )
                    first_tok_id = int(obs.logits[0, -1, :].argmax(dim=-1).item())
                    past_kv = obs.past_key_values
                    attns = obs.attentions

                    masks_by_method = {m: [] for m in METHODS}
                    base_kv_layers = []
                    agg = {
                        b: {"total_req": 0, "omit_maxg": 0, "omit_freq": 0, "pur_sum": 0.0, "floor_sum": 0.0, "fallbacks": 0}
                        for b in ("mean", "pageentro")
                    }
                    sample_pids = {"subset": task, "sample_id": sample_id, "seq_len": T, "layers": {}}

                    for l_idx in range(L):
                        base_kv_layers.append((past_kv.key_cache[l_idx], past_kv.value_cache[l_idx]))
                        attn_f = attns[l_idx][0].float().mean(dim=1)  # [H_Q, T]
                        m_l, st_l, pid_l = compute_layer_masks_and_omissions(
                            attn_f, H_KV, r, block_size, keep_ratio
                        )
                        for m in METHODS:
                            masks_by_method[m].append(m_l[m])
                        for b in ("mean", "pageentro"):
                            agg[b]["total_req"] += st_l[b]["total_requests"]
                            agg[b]["omit_maxg"] += st_l[b]["omit_maxg"]
                            agg[b]["omit_freq"] += st_l[b]["omit_freq"]
                            agg[b]["pur_sum"] += st_l[b]["pur_l"]
                            agg[b]["floor_sum"] += st_l[b]["eq6_floor_pct"]
                            agg[b]["fallbacks"] += int(st_l[b]["used_fallback"])
                        sample_pids["layers"][str(l_idx)] = pid_l

                    del attns, pref, obs
                    cache_m, k_kept = build_batched_compacted_cache(base_kv_layers, masks_by_method, block_size, T)
                    del past_kv, base_kv_layers
                    gen_ids = greedy_decode_batch(model, first_tok_id, cache_m, T, max_new_tokens, eos_ids)
                    del cache_m

                elapsed_s = time.perf_counter() - t0
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                ret_frac = k_kept / float(T)

                f_pid.write(json.dumps(sample_pids) + "\n")
                f_pid.flush()

                row_scores = {}
                for m_idx, m in enumerate(METHODS):
                    pred = tok.decode(gen_ids[m_idx], skip_special_tokens=True).strip()
                    sc = score_sample(pred, sample)
                    row_scores[m] = sc
                    bk = "mean" if "mean" in m else "pageentro"
                    st = agg[bk]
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
                        "seq_len": T,
                        "kept_tokens": k_kept,
                        "retained_fraction": round(ret_frac, 6),
                        "method": m,
                        "score": sc,
                        "prediction": pred,
                        "total_group_requests": st["total_req"],
                        "omitted_requests": omit_cnt,
                        "omitted_pct": round(omit_pct, 4),
                        "mean_pur_l": round(st["pur_sum"] / L, 4),
                        "eq6_floor_pct": round(st["floor_sum"] / L, 4),
                        "fallback_layers": st["fallbacks"],
                        "elapsed_s": round(elapsed_s, 3),
                        "peak_vram_gb": round(peak_gb, 2),
                    }
                    f_res.write(json.dumps(rec) + "\n")
                f_res.flush()
                print(
                    f"  [{idx+1}/{n_per_task}] {sample_id[:8]} T={T} ret={ret_frac*100:.2f}% t={elapsed_s:.1f}s "
                    f"| mean(i/m/f)={row_scores['indep_mean']:.1f}/{row_scores['cons_mean_maxg']:.1f}/{row_scores['cons_mean_freq']:.1f} "
                    f"| ent(i/m/f)={row_scores['indep_pageentro']:.1f}/{row_scores['cons_pageentro_maxg']:.1f}/{row_scores['cons_pageentro_freq']:.1f} "
                    f"| omit_ent(m/f)={100*agg['pageentro']['omit_maxg']/max(1,agg['pageentro']['total_req']):.1f}%/"
                    f"{100*agg['pageentro']['omit_freq']/max(1,agg['pageentro']['total_req']):.1f}%"
                )

    rows = [json.loads(ln) for ln in results_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_task = defaultdict(lambda: defaultdict(dict))
    omits = defaultdict(list)
    floors = defaultdict(list)
    for rec in rows:
        by_task[rec["subset"]][rec["sample_id"]][rec["method"]] = rec["score"]
        omits[rec["method"]].append(rec["omitted_pct"])
        if rec["method"].endswith("_freq"):
            floors[rec["method"]].append(rec["eq6_floor_pct"])

    macro_means = {
        m: round(float(np.mean([np.mean([v[m] for v in mp.values() if m in v]) for mp in by_task.values()])), 3)
        for m in METHODS
    }
    summary = {
        "model": model_id,
        "tasks": list(tasks),
        "n_per_task": n_per_task,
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
    vol.commit()

    return {
        "summary": summary,
        "files_gz": {
            "stage2_pilot_results.jsonl": gzip.compress(results_path.read_bytes()),
            "stage2_pilot_page_ids.jsonl": gzip.compress(page_ids_path.read_bytes()),
            "stage2_pilot_summary.json": gzip.compress(summary_path.read_bytes()),
        },
    }


@app.local_entrypoint()
def main():
    dest = Path(r"C:\Users\iambr\PageEntro-KV\paper_artifacts\stage2_freq_pilot")
    dest.mkdir(parents=True, exist_ok=True)
    res = run_stage2_pilot.remote()
    for fname, blob in res["files_gz"].items():
        raw = gzip.decompress(blob)
        (dest / fname).write_bytes(raw)
        print(f"Saved {dest / fname} ({len(raw):,} bytes)")
    print("\n=== STAGE 2 PILOT SUMMARY ===")
    print(json.dumps(res["summary"], indent=2))

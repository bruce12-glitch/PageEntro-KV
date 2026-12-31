import io
import json
import math
import os
import re
import string
import time
import zipfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

import modal

app = modal.App("page-entrokv-journal-upgrades")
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

# ============================================================
# SHARED POOLING, CONSENSUS & COMPACT CACHE HELPERS
# ============================================================
def pool_and_mask(attn_f, num_kv_heads, group_size, block_size, keep_ratio, method, tau_g=0.5, sink_size=4, var_eps=1e-4):
    """
    attn_f: [H_Q, T] FP32 probability tensor
    method: 'indep_mean', 'indep_pageentro', 'indep_max', 'fixed_positions',
            'cons_mean_maxg', 'cons_pageentro_maxg'
    Returns:
      mask: [H_KV, n_blocks] bool
      page_scores: [H_KV, n_blocks] float32
      used_fallback: bool (whether low-variance max fallback triggered in any group)
    """
    import torch
    import torch.nn.functional as F

    H_Q, T = attn_f.shape
    grouped = attn_f.view(num_kv_heads, group_size, T)
    n_blocks = math.ceil(T / block_size)
    rem = T % block_size
    pad = (block_size - rem) % block_size
    k_blocks = max(1, min(n_blocks, int(math.floor(keep_ratio * n_blocks))))
    used_fallback = False

    if method == "fixed_positions":
        mask = torch.zeros((num_kv_heads, n_blocks), dtype=torch.bool, device=attn_f.device)
        mask[:, 0] = True
        if k_blocks > 1:
            mask[:, -(k_blocks - 1):] = True
        return mask, mask.float(), False

    base = method
    consensus = False
    if method.startswith("cons_"):
        consensus = True
        base = "indep_mean" if "mean" in method else "indep_pageentro"

    if base == "indep_mean":
        pooled = grouped.mean(dim=1)
    elif base == "indep_max":
        pooled = grouped.max(dim=1).values
    else:
        # Sink-isolated Renyi-2 collision entropy in FP32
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

    if consensus:
        # Force all H_KV groups in this layer to share the exact same top-K pages via max_g
        shared_scores = page_scores.max(dim=0, keepdim=True).values  # [1, n_blocks]
        sel_scores = shared_scores.expand(num_kv_heads, -1)
    else:
        sel_scores = page_scores

    mask = torch.zeros((num_kv_heads, n_blocks), dtype=torch.bool, device=attn_f.device)
    if k_blocks >= n_blocks:
        mask.fill_(True)
    elif rem > 0:
        mask[:, -1] = True
        if k_blocks > 1:
            idx = torch.topk(sel_scores[:, :-1], k=k_blocks - 1, dim=-1).indices
            mask[:, :-1].scatter_(-1, idx, True)
    else:
        idx = torch.topk(sel_scores, k=k_blocks, dim=-1).indices
        mask.scatter_(-1, idx, True)

    return mask, page_scores, used_fallback


def build_batched_compacted_cache(base_kv_layers, masks_per_method_per_layer, block_size, seq_len):
    """
    base_kv_layers: list of L tuples (k, v), each [1, H_KV, T, D]
    masks_per_method_per_layer: list of M methods -> list of L tensors [H_KV, n_blocks] bool
    Returns: (DynamicCache of batch M, k_kept int)
    """
    import torch
    from transformers.cache_utils import DynamicCache

    M_methods = len(masks_per_method_per_layer)
    L = len(base_kv_layers)
    cache = DynamicCache()
    k_kept_ref = None

    for l in range(L):
        k_base, v_base = base_kv_layers[l]  # [1, H_KV, T, D]
        _, H_KV, T, D = k_base.shape
        k_list, v_list = [], []
        for m_idx in range(M_methods):
            pmask = masks_per_method_per_layer[m_idx][l]  # [H_KV, n_blocks]
            tok_mask = pmask.repeat_interleave(block_size, dim=-1)[..., :seq_len]  # [H_KV, T]
            counts = tok_mask.sum(dim=-1)
            k_kept = int(counts[0].item())
            assert int(counts.min().item()) == k_kept and int(counts.max().item()) == k_kept, (
                f"Unequal token count across KV groups: {counts.tolist()}"
            )
            if k_kept_ref is None:
                k_kept_ref = k_kept
            else:
                assert k_kept == k_kept_ref, f"Unequal token count across methods: {k_kept} vs {k_kept_ref}"

            idx = torch.nonzero(tok_mask, as_tuple=False)[:, 1].view(1, H_KV, k_kept)
            idx_exp = idx.unsqueeze(-1).expand(1, H_KV, k_kept, D)
            k_list.append(torch.gather(k_base, 2, idx_exp))
            v_list.append(torch.gather(v_base, 2, idx_exp))

        cache.update(torch.cat(k_list, dim=0), torch.cat(v_list, dim=0), l)

    return cache, k_kept_ref


def greedy_decode_from_cache(model, first_tok_id, cache, start_pos, max_new_tokens, eos_ids):
    """
    Batch-M greedy decode from compacted DynamicCache using exact original rotary position_ids.
    first_tok_id: int (token predicted from full prefill logits[:, -1, :])
    Returns: list of M generated token-id lists (starting with first_tok_id)
    """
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
            out = model(
                input_ids=next_input,
                past_key_values=cache,
                position_ids=pos_ids,
                use_cache=True,
            )
            next_tok = out.logits[:, -1, :].argmax(dim=-1)  # [bs]
            toks = next_tok.tolist()
            for i, tid in enumerate(toks):
                if not finished[i]:
                    generated[i].append(tid)
                    if tid in eos_ids:
                        finished[i] = True
            if all(finished):
                break
            next_input = next_tok.unsqueeze(-1)
            cur_pos += 1

    return generated


# ============================================================
# UPGRADE #1: Llama-3.1-8B (r=4, H_KV=8) Two-Level Layout Replay
# ============================================================
@app.function(
    gpu="L40S",
    image=image,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/results": vol},
    timeout=3600,
)
def run_llama8b_layout_replay(
    model_id: str = "meta-llama/Llama-3.1-8B-Instruct",
    keep_ratio: float = 0.20,
    block_size: int = 16,
    w_obs: int = 32,
):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/results/hf_cache"
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_dir = Path("/results/journal_upgrades")
    out_dir.mkdir(parents=True, exist_ok=True)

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
    print(f"Loaded {model_id}: L={L}, H_Q={H_Q}, H_KV={H_KV}, r={r}")

    # Exact 20-prompt grid matching Qwen2.5-7B: 2 lengths x 5 depths x 2 seeds
    grid = [
        (ctx, depth, seed)
        for ctx in [4096, 8192]
        for depth in [0.0, 0.25, 0.50, 0.75, 1.0]
        for seed in [0, 1]
    ]
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    filler_ids = tok.encode(filler, add_special_tokens=False)
    methods = ["indep_pageentro", "indep_mean", "indep_max", "fixed_positions"]

    prompt_rows = []
    group_rows = []

    for p_idx, (target_len, depth, seed) in enumerate(grid):
        code = f"{100000 + ((p_idx + 1) * 7919 + seed * 104729) % 899999}"
        needle_ids = tok.encode(f" The secret pass key is {code}. Remember it. ", add_special_tokens=False)
        q_ids = tok.encode(" What is the secret pass key? The pass key is", add_special_tokens=False)

        body_len = target_len - len(needle_ids) - len(q_ids) - 1
        reps = (body_len // len(filler_ids)) + 3
        body = (filler_ids * reps)[:body_len]
        ins = int(len(body) * depth)
        ids = [tok.bos_token_id] + body[:ins] + needle_ids + body[ins:] + q_ids
        ids = ids[:target_len]
        needle_s = 1 + ins
        needle_e = needle_s + len(needle_ids)

        input_ids = torch.tensor([ids], device="cuda", dtype=torch.long)
        T = input_ids.shape[1]
        M = math.ceil(T / block_size)
        K = max(1, int(math.floor(keep_ratio * M)))
        k_tok = K * block_size

        with torch.inference_mode():
            model.config._attn_implementation = "sdpa"
            pref = model(input_ids[:, :-w_obs], use_cache=True)
            model.config._attn_implementation = "eager"
            obs = model(
                input_ids[:, -w_obs:],
                past_key_values=pref.past_key_values,
                use_cache=True,
                output_attentions=True,
            )
            first_tok = int(obs.logits[0, -1, :].argmax().item())

        attns = obs.attentions  # L tensors of [1, H_Q, w_obs, T]
        base_kv = [(obs.past_key_values.key_cache[l], obs.past_key_values.value_cache[l]) for l in range(L)]

        # Level-1 UOR (both last-row and 32-row) across L x H_KV cells
        uor_last_list, uor_32_list = [], []
        for l in range(L):
            a_last = attns[l][0, :, -1, :].float()          # [H_Q, T]
            a_32 = attns[l][0, :, :, :].float().mean(dim=1) # [H_Q, T]
            top_last = torch.topk(a_last, k=k_tok, dim=-1).indices
            top_32 = torch.topk(a_32, k=k_tok, dim=-1).indices
            for g in range(H_KV):
                u_l = torch.unique(top_last[g * r : (g + 1) * r]).numel() / k_tok
                u_32 = torch.unique(top_32[g * r : (g + 1) * r]).numel() / k_tok
                uor_last_list.append(u_l)
                uor_32_list.append(u_32)
                group_rows.append({
                    "prompt_idx": p_idx, "ctx": T, "depth": depth, "seed": seed,
                    "layer": l, "group": g, "K": K, "T": T,
                    "uor_lastrow": round(u_l, 6), "uor_32row": round(u_32, 6),
                })

        # Level-2 Layout Sharing & Forced-Consensus Drop Rate (using last-row, matching Qwen7B Table 5)
        needle_pages = set(range(needle_s // block_size, (needle_e - 1) // block_size + 1))
        masks_all_methods = []
        pol_metrics = {}

        for m in methods:
            layer_masks = []
            layer_purs = []
            consensus_drops = []
            global_union = torch.zeros(M, dtype=torch.bool, device="cuda")
            strict_layers_hit = 0
            fb_layers = 0

            for l in range(L):
                a_last = attns[l][0, :, -1, :].float()
                mask, pscores, used_fb = pool_and_mask(a_last, H_KV, r, block_size, keep_ratio, m)
                if used_fb:
                    fb_layers += 1
                layer_masks.append(mask)
                lu = mask.any(dim=0)  # [M]
                layer_purs.append(float(lu.sum().item()) / K)
                global_union |= lu

                # Strict union check on passcode pages
                if all(bool(lu[p].item()) for p in needle_pages):
                    strict_layers_hit += 1

                # Forced layer consensus via max_g
                shared_score = pscores.max(dim=0).values
                c_idx = torch.topk(shared_score, k=K).indices
                c_mask = torch.zeros(M, dtype=torch.bool, device="cuda")
                c_mask[c_idx] = True
                kept_frac = (mask & c_mask.unsqueeze(0)).sum(dim=-1).float() / K
                consensus_drops.append(float((1.0 - kept_frac).mean().item()))

            masks_all_methods.append(layer_masks)
            pol_metrics[m] = {
                "indep_pct": round(100.0 * K / M, 4),
                "layer_shared_pct": round(100.0 * (K / M) * float(np.mean(layer_purs)), 4),
                "pur_layer": round(float(np.mean(layer_purs)), 4),
                "global_shared_pct": round(100.0 * float(global_union.sum().item()) / M, 4),
                "forced_consensus_drop_pct": round(100.0 * float(np.mean(consensus_drops)), 4),
                "strict_union_all": int(strict_layers_hit == L),
                "fallback_layers": fb_layers,
            }

        # Functional 6-digit normalized substring recall (batched across all 4 policies!)
        cache_4, k_kept = build_batched_compacted_cache(base_kv, masks_all_methods, block_size, T)
        gen_ids_4 = greedy_decode_from_cache(model, first_tok, cache_4, T, max_new_tokens=16, eos_ids=eos_ids)
        for m, gids in zip(methods, gen_ids_4):
            txt = tok.decode(gids, skip_special_tokens=True)
            norm = re.sub(r"[\s,]+", "", txt)
            pol_metrics[m]["gen_ok"] = int(code in norm)
            pol_metrics[m]["gen_text"] = txt[:60]

        # Also check uncompressed full-KV recall
        full_ids = greedy_decode_from_cache(model, first_tok, obs.past_key_values, T, max_new_tokens=16, eos_ids=eos_ids)[0]
        full_txt = tok.decode(full_ids, skip_special_tokens=True)
        gen_ok_full = int(code in re.sub(r"[\s,]+", "", full_txt))

        del obs, pref, cache_4, base_kv
        torch.cuda.empty_cache()

        prow = {
            "prompt_idx": p_idx, "ctx": T, "depth": depth, "seed": seed,
            "K": K, "M": M, "k_kept": k_kept, "code": code,
            "uor_lastrow_mean": round(float(np.mean(uor_last_list)), 4),
            "uor_32row_mean": round(float(np.mean(uor_32_list)), 4),
            "frac_uor_ge2": round(float(np.mean([u >= 2.0 for u in uor_last_list])), 4),
            "omission_lb_pct": round(float(np.mean([1.0 - 1.0 / u for u in uor_last_list]) * 100.0), 4),
            "gen_ok_full": gen_ok_full,
            "policies": pol_metrics,
        }
        prompt_rows.append(prow)
        print(
            f"[Llama-3.1-8B {p_idx+1:2d}/20 T={T} d={depth:.2f}] "
            f"UOR={prow['uor_lastrow_mean']:.3f} | "
            f"LayerPUR(PE)={pol_metrics['indep_pageentro']['pur_layer']:.3f} | "
            f"Global(PE)={pol_metrics['indep_pageentro']['global_shared_pct']:.2f}% | "
            f"Drop(PE)={pol_metrics['indep_pageentro']['forced_consensus_drop_pct']:.2f}% | "
            f"gen(Full/PE/Mean/Fix)={gen_ok_full}/{pol_metrics['indep_pageentro']['gen_ok']}/{pol_metrics['indep_mean']['gen_ok']}/{pol_metrics['fixed_positions']['gen_ok']}"
        )

    # Aggregate summary
    all_u = [x["uor_lastrow"] for x in group_rows]
    all_u32 = [x["uor_32row"] for x in group_rows]
    summary = {
        "model": model_id, "L": L, "H_Q": H_Q, "H_KV": H_KV, "r": r,
        "n_prompts": len(prompt_rows), "n_cells": len(group_rows),
        "first_token_path": "from_prefill_then_compact",
        "mean_uor_lastrow": round(float(np.mean(all_u)), 4),
        "mean_uor_32row": round(float(np.mean(all_u32)), 4),
        "ge2_count": int(sum(u >= 2.0 for u in all_u)),
        "gt2_count": int(sum(u > 2.0 for u in all_u)),
        "mean_omission_lb_pct": round(float(np.mean([1.0 - 1.0 / u for u in all_u]) * 100.0), 2),
        "gen_ok_full_total": int(sum(x["gen_ok_full"] for x in prompt_rows)),
        "policies": {},
        "prompts": prompt_rows,
    }
    for m in methods:
        central = [x for x in prompt_rows if x["depth"] in (0.25, 0.50, 0.75)]
        summary["policies"][m] = {
            "indep_pct": round(float(np.mean([x["policies"][m]["indep_pct"] for x in prompt_rows])), 2),
            "layer_shared_pct": round(float(np.mean([x["policies"][m]["layer_shared_pct"] for x in prompt_rows])), 2),
            "pur_layer": round(float(np.mean([x["policies"][m]["pur_layer"] for x in prompt_rows])), 3),
            "global_shared_pct": round(float(np.mean([x["policies"][m]["global_shared_pct"] for x in prompt_rows])), 2),
            "forced_consensus_drop_pct": round(float(np.mean([x["policies"][m]["forced_consensus_drop_pct"] for x in prompt_rows])), 2),
            "strict_union_all": f"{sum(x['policies'][m]['strict_union_all'] for x in prompt_rows)}/{len(prompt_rows)}",
            "gen_ok_all": f"{sum(x['policies'][m]['gen_ok'] for x in prompt_rows)}/{len(prompt_rows)}",
            "gen_ok_central": f"{sum(x['policies'][m]['gen_ok'] for x in central)}/{len(central)}",
            "fallback_layers_total": int(sum(x["policies"][m]["fallback_layers"] for x in prompt_rows)),
        }

    (out_dir / "llama31_8b_layout_replay.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Save CSV of group rows for layer-wise profile plot
    import csv
    with (out_dir / "llama31_8b_group_rows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()))
        w.writeheader()
        w.writerows(group_rows)
    vol.commit()

    print("\n=== LLAMA-3.1-8B LAYOUT SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "prompts"}, indent=2))
    return {k: v for k, v in summary.items() if k != "prompts"}


# ============================================================
# UPGRADE #2: Qwen2.5-7B Independent vs. Layer-Shared Forced Consensus
# ============================================================
DATASET2PROMPT = {
    "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "qasper": "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
    "qmsum": "You are given a meeting transcript and a query containing a question or instruction. Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}\nAnswer:",
    "multi_news": "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:",
    "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}",
    "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
    "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
}

DATASET2MAXLEN = {
    "narrativeqa": 128, "qasper": 128, "multifieldqa_en": 64, "hotpotqa": 32,
    "2wikimqa": 32, "musique": 32, "gov_report": 512, "qmsum": 512,
    "multi_news": 512, "trec": 64, "triviaqa": 32, "samsum": 128,
    "passage_count": 32, "passage_retrieval_en": 32, "lcc": 64,
}


def score_longbench_prediction(task, pred, answers):
    from rouge import Rouge
    from fuzzywuzzy import fuzz

    if task in ("trec", "triviaqa", "samsum"):
        pred = pred.lstrip("\n").split("\n")[0]

    def normalize(s):
        s = s.lower()
        s = "".join(ch for ch in s if ch not in set(string.punctuation))
        s = re.sub(r"\b(a|an|the)\b", " ", s)
        return " ".join(s.split())

    def qa_f1(p, g):
        pt, gt = normalize(p).split(), normalize(g).split()
        common = Counter(pt) & Counter(gt)
        num_same = sum(common.values())
        if num_same == 0:
            return 0.0
        prec, rec = num_same / len(pt), num_same / len(gt)
        return 2 * prec * rec / (prec + rec)

    def rouge_l(p, g):
        try:
            r = Rouge()
            return r.get_scores([p], [g], avg=True)["rouge-l"]["f"]
        except Exception:
            return 0.0

    def cls_score(p, g, all_classes=None):
        matches = [c for c in (all_classes or [g]) if c in p]
        if not matches:
            return 0.0
        return 1.0 / len(matches) if g in matches else 0.0

    def count_score(p, g):
        nums = re.findall(r"\d+", p)
        return float(nums.count(str(g)) / len(nums)) if nums else 0.0

    def retr_score(p, g):
        m = re.findall(r"Paragraph (\d+)", g)
        if not m:
            return 0.0
        target = m[0]
        nums = re.findall(r"\d+", p)
        return float(nums.count(target) / len(nums)) if nums else 0.0

    def code_sim(p, g):
        lines = [ln for ln in p.lstrip("\n").split("\n") if not ln.lstrip().startswith(("`", "#"))]
        first = lines[0] if lines else ""
        return fuzz.ratio(first, g) / 100.0

    best = 0.0
    for ans in answers:
        if task in ("narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", "triviaqa"):
            sc = qa_f1(pred, ans)
        elif task in ("gov_report", "qmsum", "multi_news", "samsum"):
            sc = rouge_l(pred, ans)
        elif task == "trec":
            sc = cls_score(pred, ans)
        elif task == "passage_count":
            sc = count_score(pred, ans)
        elif task == "passage_retrieval_en":
            sc = retr_score(pred, ans)
        elif task == "lcc":
            sc = code_sim(pred, ans)
        else:
            sc = 0.0
        if sc > best:
            best = sc
    return 100.0 * best


@app.function(
    gpu="L40S",
    image=image,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/results": vol},
    timeout=7200,
)
def run_qwen7b_consensus_ablation(
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    n_per_task: int = 20,
    max_len: int = 8192,
    keep_ratio: float = 0.20,
    block_size: int = 16,
    w_obs: int = 32,
):
    import random
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/results/hf_cache"
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_dir = Path("/results/journal_upgrades")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"qwen7b_consensus_vs_indep_{max_len}.jsonl"

    # Resume support if partially completed
    done_keys = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["subset"], r["sample_id"], r["method"]))
        print(f"Resuming: found {len(done_keys)} existing rows")

    # Download official LongBench data.zip directly (immune to HF dataset script deprecations)
    zip_path = hf_hub_download(repo_id="THUDM/LongBench", filename="data.zip", repo_type="dataset", token=token)
    zf = zipfile.ZipFile(zip_path, "r")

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
    L, H_Q, H_KV = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
    r = H_Q // H_KV
    eos_ids = {tok.eos_token_id}
    if isinstance(cfg.eos_token_id, list):
        eos_ids.update(cfg.eos_token_id)

    tasks = list(DATASET2PROMPT.keys())
    methods = ["indep_mean", "indep_pageentro", "cons_mean_maxg", "cons_pageentro_maxg"]
    no_chat = {"trec", "triviaqa", "samsum", "lcc"}

    for t_idx, task in enumerate(tasks):
        member = f"data/{task}.jsonl"
        with zf.open(member) as f:
            examples = [json.loads(line.decode("utf-8")) for line in f][:n_per_task]

        t0_task = time.perf_counter()
        new_rows = []
        for ex_idx, ex in enumerate(examples):
            sid = str(ex.get("_id", ex_idx))
            if all((task, sid, m) in done_keys for m in methods):
                continue

            prompt = DATASET2PROMPT[task].format(**ex)
            if task not in no_chat:
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )

            ids = tok.encode(prompt, add_special_tokens=False)
            if len(ids) > max_len:
                half = max_len // 2
                ids = ids[:half] + ids[-(max_len - half):]

            ihash = sha256(bytes(str(ids), "utf-8")).hexdigest()[:16]
            input_ids = torch.tensor([ids], device="cuda", dtype=torch.long)
            T = input_ids.shape[1]
            w_eff = min(w_obs, max(1, T - 1))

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
                first_tok = int(obs.logits[0, -1, :].argmax().item())

            attns = obs.attentions
            base_kv = [(obs.past_key_values.key_cache[l], obs.past_key_values.value_cache[l]) for l in range(L)]

            masks_4 = []
            fb_counts = []
            for m in methods:
                m_layers = []
                fb_c = 0
                for l in range(L):
                    a_win = attns[l][0, :, :, :].float().mean(dim=1)  # [H_Q, T]
                    pm, _, used_fb = pool_and_mask(a_win, H_KV, r, block_size, keep_ratio, m)
                    if used_fb:
                        fb_c += 1
                    m_layers.append(pm)
                masks_4.append(m_layers)
                fb_counts.append(fb_c)

            cache_4, k_kept = build_batched_compacted_cache(base_kv, masks_4, block_size, T)
            gen_4 = greedy_decode_from_cache(
                model, first_tok, cache_4, T, max_new_tokens=DATASET2MAXLEN[task], eos_ids=eos_ids
            )
            elapsed = round(time.perf_counter() - t0, 3)

            del obs, pref, cache_4, base_kv
            torch.cuda.empty_cache()

            for m, gids, fb_c in zip(methods, gen_4, fb_counts):
                pred = tok.decode(gids, skip_special_tokens=True)
                sc = score_longbench_prediction(task, pred, ex["answers"])
                new_rows.append({
                    "model": model_id,
                    "method": m,
                    "budget": keep_ratio,
                    "subset": task,
                    "sample_id": sid,
                    "score": round(sc, 4),
                    "actual_retention": round(k_kept / T, 6),
                    "seq_len": T,
                    "input_hash": ihash,
                    "w_obs": w_eff,
                    "fallback_layers": fb_c,
                    "first_token_path": "from_prefill_then_compact",
                    "shared_batch4_s": elapsed,
                })

        if new_rows:
            with jsonl_path.open("a", encoding="utf-8") as f:
                for row in new_rows:
                    f.write(json.dumps(row) + "\n")
            vol.commit()

        print(f"[{t_idx+1:2d}/{len(tasks)}] {task:20s} done in {time.perf_counter()-t0_task:.1f}s (+{len(new_rows)} rows)")

    # Final summary + paired within-task bootstrap CIs (10,000 draws, seed 42)
    all_rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_task = {t: {} for t in tasks}
    for row in all_rows:
        by_task[row["subset"]].setdefault(row["sample_id"], {})[row["method"]] = row["score"]

    macro = {}
    for m in methods:
        tmeans = [
            sum(v[m] for v in by_task[t].values() if m in v) / len(by_task[t])
            for t in tasks
        ]
        macro[m] = round(sum(tmeans) / len(tmeans), 3)

    rng = random.Random(42)
    contrasts = {}
    pairs = [
        ("cons_mean_maxg", "indep_mean"),
        ("cons_pageentro_maxg", "indep_pageentro"),
        ("indep_pageentro", "indep_mean"),
        ("cons_pageentro_maxg", "cons_mean_maxg"),
    ]
    for pa, pb in pairs:
        per_task_d = [[v[pa] - v[pb] for v in by_task[t].values() if pa in v and pb in v] for t in tasks]
        obs_diff = sum(sum(d) / len(d) for d in per_task_d) / len(per_task_d)
        boots = []
        for _ in range(10000):
            s = 0.0
            for d in per_task_d:
                nd = len(d)
                s += sum(d[rng.randrange(nd)] for _ in range(nd)) / nd
            boots.append(s / len(per_task_d))
        boots.sort()
        contrasts[f"{pa} - {pb}"] = {
            "diff": round(obs_diff, 3),
            "ci95": [round(boots[250], 3), round(boots[9750], 3)],
        }

    fb_total = {
        m: int(sum(r["fallback_layers"] for r in all_rows if r["method"] == m))
        for m in methods
    }
    summary = {
        "model": model_id, "max_len": max_len, "rows": len(all_rows),
        "macro_means": macro, "paired_contrasts": contrasts, "fallback_layers_total": fb_total,
    }
    (out_dir / f"qwen7b_consensus_summary_{max_len}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    print("\n=== QWEN2.5-7B CONSENSUS VS INDEPENDENT SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


@app.local_entrypoint()
def main(task: str = "all", max_len: int = 8192):
    handles = []
    if task in ("llama", "all"):
        handles.append(("llama", run_llama8b_layout_replay.spawn()))
    if task in ("consensus", "all"):
        handles.append(("consensus", run_qwen7b_consensus_ablation.spawn(max_len=max_len)))
    for name, h in handles:
        print(f"Waiting on {name} ...")
        res = h.get()
        print(f"Finished {name}: {res}")


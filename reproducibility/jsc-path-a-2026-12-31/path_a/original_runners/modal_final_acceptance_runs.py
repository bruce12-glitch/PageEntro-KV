import json
import math
import os
import random
import re
import string
import time
import zipfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

import modal

app = modal.App("page-entrokv-final-acceptance")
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


def pool_and_mask(attn_f, num_kv_heads, group_size, block_size, keep_ratio, method, tau_g=0.5, sink_size=4, var_eps=1e-4):
    import torch
    import torch.nn.functional as F

    H_Q, T = attn_f.shape
    grouped = attn_f.view(num_kv_heads, group_size, T)
    n_blocks = math.ceil(T / block_size)
    rem = T % block_size
    pad = (block_size - rem) % block_size
    k_blocks = max(1, min(n_blocks, int(math.floor(keep_ratio * n_blocks))))
    used_fallback = False

    consensus = method.startswith("cons_")
    if method in ("indep_mean", "cons_mean_maxg"):
        pooled = grouped.mean(dim=1)
    elif method == "indep_max":
        pooled = grouped.max(dim=1).values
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
    sel_scores = page_scores.max(dim=0, keepdim=True).values.expand(num_kv_heads, -1) if consensus else page_scores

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

    return mask, used_fallback


def build_batched_compacted_cache(base_kv_layers, masks_per_method_per_layer, block_size, seq_len):
    import torch
    from transformers.cache_utils import DynamicCache

    M_methods = len(masks_per_method_per_layer)
    L = len(base_kv_layers)
    cache = DynamicCache()
    k_kept_ref = None

    for l in range(L):
        k_base, v_base = base_kv_layers[l]
        _, H_KV, T, D = k_base.shape
        k_list, v_list = [], []
        for m_idx in range(M_methods):
            pmask = masks_per_method_per_layer[m_idx][l]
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
        cache.update(torch.cat(k_list, dim=0), torch.cat(v_list, dim=0), l)

    return cache, k_kept_ref


def greedy_decode_from_cache(model, first_tok_id, cache, start_pos, max_new_tokens, eos_ids):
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
            next_tok = out.logits[:, -1, :].argmax(dim=-1)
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

    def cls_score(p, g):
        return 1.0 if g in p else 0.0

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


# ============================================================
# EXPERIMENT A: Llama-3.1-8B (r=4, H_KV=8) Consensus vs. Independent
# ============================================================
@app.function(
    gpu="L40S",
    image=image,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/results": vol},
    timeout=7200,
)
def run_llama8b_consensus_ablation(
    model_id: str = "meta-llama/Llama-3.1-8B-Instruct",
    n_per_task: int = 20,
    max_len: int = 8192,
    keep_ratio: float = 0.20,
    block_size: int = 16,
    w_obs: int = 32,
):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/results/hf_cache"
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_dir = Path("/results/journal_upgrades")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"llama31_8b_consensus_vs_indep_{max_len}.jsonl"

    done_keys = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["subset"], r["sample_id"], r["method"]))
        print(f"Resuming Llama-3.1-8B consensus: {len(done_keys)} existing rows")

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
        with zf.open(f"data/{task}.jsonl") as f:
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

            masks_4, fb_counts = [], []
            for m in methods:
                m_layers, fb_c = [], 0
                for l in range(L):
                    a_win = attns[l][0, :, :, :].float().mean(dim=1)
                    pm, used_fb = pool_and_mask(a_win, H_KV, r, block_size, keep_ratio, m)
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

        print(f"[Llama-3.1-8B {t_idx+1:2d}/{len(tasks)}] {task:20s} done in {time.perf_counter()-t0_task:.1f}s (+{len(new_rows)} rows)")

    all_rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_task = {t: {} for t in tasks}
    for row in all_rows:
        by_task[row["subset"]].setdefault(row["sample_id"], {})[row["method"]] = row["score"]

    macro = {}
    per_task = {t: {} for t in tasks}
    for m in methods:
        tmeans = []
        for t in tasks:
            tm = sum(v[m] for v in by_task[t].values() if m in v) / len(by_task[t])
            per_task[t][m] = round(tm, 2)
            tmeans.append(tm)
        macro[m] = round(sum(tmeans) / len(tmeans), 3)

    rng = random.Random(42)
    contrasts = {}
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            pa, pb = methods[i], methods[j]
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

    fb_total = {m: int(sum(r["fallback_layers"] for r in all_rows if r["method"] == m)) for m in methods}
    mean_ret = round(100.0 * sum(r["actual_retention"] for r in all_rows) / len(all_rows), 4)
    summary = {
        "model": model_id, "L": L, "H_Q": H_Q, "H_KV": H_KV, "r": r,
        "max_len": max_len, "rows": len(all_rows), "mean_retention_pct": mean_ret,
        "macro_means": macro, "all_6_paired_contrasts": contrasts,
        "fallback_layers_total": fb_total, "per_task": per_task,
    }
    (out_dir / f"llama31_8b_consensus_summary_{max_len}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    print("\n=== LLAMA-3.1-8B CONSENSUS VS INDEPENDENT SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}, indent=2))
    return {k: v for k, v in summary.items() if k != "per_task"}


# ============================================================
# EXPERIMENT B: Batch-4 vs. Batch-1 Decoder Parity Verification
# ============================================================
@app.function(
    gpu="L40S",
    image=image,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/results": vol},
    timeout=1800,
)
def run_batch4_vs_batch1_parity(
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    max_len: int = 8192,
    keep_ratio: float = 0.20,
    block_size: int = 16,
    w_obs: int = 32,
):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/results/hf_cache"
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_dir = Path("/results/journal_upgrades")
    out_dir.mkdir(parents=True, exist_ok=True)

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

    methods = ["indep_mean", "indep_pageentro", "cons_mean_maxg", "cons_pageentro_maxg"]
    check_tasks = [("hotpotqa", 10), ("qasper", 10)]
    records = []

    for task, n_ex in check_tasks:
        with zf.open(f"data/{task}.jsonl") as f:
            examples = [json.loads(line.decode("utf-8")) for line in f][:n_ex]

        for ex_idx, ex in enumerate(examples):
            sid = str(ex.get("_id", ex_idx))
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": DATASET2PROMPT[task].format(**ex)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = tok.encode(prompt, add_special_tokens=False)
            if len(ids) > max_len:
                half = max_len // 2
                ids = ids[:half] + ids[-(max_len - half):]

            input_ids = torch.tensor([ids], device="cuda", dtype=torch.long)
            T = input_ids.shape[1]
            w_eff = min(w_obs, max(1, T - 1))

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
            for m in methods:
                m_layers = []
                for l in range(L):
                    a_win = attns[l][0, :, :, :].float().mean(dim=1)
                    pm, _ = pool_and_mask(a_win, H_KV, r, block_size, keep_ratio, m)
                    m_layers.append(pm)
                masks_4.append(m_layers)

            # Path 1: Batched-4 shared decode
            cache_b4, _ = build_batched_compacted_cache(base_kv, masks_4, block_size, T)
            gen_b4 = greedy_decode_from_cache(model, first_tok, cache_b4, T, DATASET2MAXLEN[task], eos_ids)
            del cache_b4

            # Path 2: Four separate Batch-1 decodes
            gen_b1 = []
            for m_idx in range(len(methods)):
                cache_b1, _ = build_batched_compacted_cache(base_kv, [masks_4[m_idx]], block_size, T)
                g1 = greedy_decode_from_cache(model, first_tok, cache_b1, T, DATASET2MAXLEN[task], eos_ids)[0]
                gen_b1.append(g1)
                del cache_b1

            del obs, pref, base_kv
            torch.cuda.empty_cache()

            for m, g4, g1 in zip(methods, gen_b4, gen_b1):
                p4 = tok.decode(g4, skip_special_tokens=True)
                p1 = tok.decode(g1, skip_special_tokens=True)
                s4 = score_longbench_prediction(task, p4, ex["answers"])
                s1 = score_longbench_prediction(task, p1, ex["answers"])
                records.append({
                    "task": task, "sample_id": sid, "method": m,
                    "exact_token_match": int(g4 == g1),
                    "exact_text_match": int(p4 == p1),
                    "score_b4": round(s4, 4), "score_b1": round(s1, 4),
                    "score_diff": round(s4 - s1, 4),
                })

    n_tot = len(records)
    tok_match = sum(x["exact_token_match"] for x in records)
    txt_match = sum(x["exact_text_match"] for x in records)
    mean_abs_diff = sum(abs(x["score_diff"]) for x in records) / n_tot
    mean_signed_diff = sum(x["score_diff"] for x in records) / n_tot

    by_method = {}
    for m in methods:
        sub = [x for x in records if x["method"] == m]
        by_method[m] = {
            "exact_token_match": f"{sum(x['exact_token_match'] for x in sub)}/{len(sub)}",
            "exact_text_match": f"{sum(x['exact_text_match'] for x in sub)}/{len(sub)}",
            "mean_b4": round(sum(x["score_b4"] for x in sub) / len(sub), 3),
            "mean_b1": round(sum(x["score_b1"] for x in sub) / len(sub), 3),
            "mean_signed_diff": round(sum(x["score_diff"] for x in sub) / len(sub), 4),
        }

    summary = {
        "model": model_id,
        "prompts_tested": 20,
        "total_method_pairs": n_tot,
        "exact_token_match": f"{tok_match}/{n_tot} ({100*tok_match/n_tot:.1f}%)",
        "exact_text_match": f"{txt_match}/{n_tot} ({100*txt_match/n_tot:.1f}%)",
        "mean_signed_score_diff": round(mean_signed_diff, 4),
        "mean_abs_score_diff": round(mean_abs_diff, 4),
        "by_method": by_method,
        "records": records,
    }
    (out_dir / "batch4_vs_batch1_parity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    print("\n=== BATCH-4 VS BATCH-1 PARITY SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    return {k: v for k, v in summary.items() if k != "records"}


@app.local_entrypoint()
def main():
    h_parity = run_batch4_vs_batch1_parity.spawn()
    h_llama = run_llama8b_consensus_ablation.spawn()
    print("Waiting on Batch-4 vs Batch-1 parity check (~2 min) ...")
    print(h_parity.get())
    print("Waiting on Llama-3.1-8B consensus ablation (~15-20 min) ...")
    print(h_llama.get())

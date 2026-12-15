import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ["WANDB_MODE"] = "disabled"
os.environ["VLLM_NO_USAGE_STATS"] = "1"
os.environ["DO_NOT_TRACK"] = "1"

import argparse
import time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.checkpoint import ResumableLogger
from src.longbench_eval import build_longbench_prompt, score_longbench_sample
from src.pooler import PrefillQueryObserver, chunked_page_entrokv_score

@torch.inference_mode()
def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int, method: str, keep_ratio: float, w_obs: int = 64) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    T = inputs.input_ids.shape[1]

    if method == "full_kv":
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return tokenizer.decode(out[0][T:], skip_special_tokens=True)

    with PrefillQueryObserver(model, w_obs=min(T, w_obs)) as obs:
        out = model(**inputs, use_cache=True)

    past_kv = out.past_key_values
    next_token = out.logits[:, -1:, :].argmax(dim=-1)

    for layer_idx, q_obs in obs.q_obs_by_layer.items():
        k_cache = past_kv.key_cache[layer_idx]
        v_cache = past_kv.value_cache[layer_idx]
        keep_mask, _ = chunked_page_entrokv_score(q_obs=q_obs, k_cache=k_cache, keep_ratio=keep_ratio)
        tok_mask = keep_mask.repeat_interleave(16, dim=-1)[..., :T]
        past_kv.key_cache[layer_idx] = torch.stack([k_cache[0, g, tok_mask[0, g]] for g in range(k_cache.shape[1])], dim=0).unsqueeze(0)
        past_kv.value_cache[layer_idx] = torch.stack([v_cache[0, g, tok_mask[0, g]] for g in range(v_cache.shape[1])], dim=0).unsqueeze(0)

    generated = [next_token]
    for step in range(max_new_tokens - 1):
        cache_pos = torch.tensor([T + step], device=model.device)
        out = model(input_ids=next_token, past_key_values=past_kv, cache_position=cache_pos, use_cache=True)
        next_token = out.logits[:, -1:, :].argmax(dim=-1)
        generated.append(next_token)
        if next_token.item() == tokenizer.eos_token_id:
            break

    gen_ids = torch.cat(generated, dim=-1)[0]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--budgets", default="0.1,0.2")
    p.add_argument("--max-samples", type=int, default=0)
    args = p.parse_args()

    dtype = getattr(torch, args.dtype)
    attn_impl = "sdpa" if torch.cuda.is_available() else "eager"
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, attn_implementation=attn_impl, device_map="auto", local_files_only=True
    ).eval()

    logger = ResumableLogger(args.out)
    budgets = [float(b) for b in args.budgets.split(",")]
    runs = [("full_kv", 1.0)] + [("page_entrokv", b) for b in budgets]

    for subset in args.tasks.split(","):
        ds = load_dataset("THUDM/LongBench", subset, split="test", trust_remote_code=True)
        if args.max_samples > 0:
            ds = ds.select(range(min(args.max_samples, len(ds))))
        for idx, sample in enumerate(ds):
            sid = str(sample.get("_id", idx))
            prompt, max_toks = build_longbench_prompt(subset, sample, tokenizer)
            for method, budget in runs:
                if logger.is_done(args.model, method, budget, subset, sid):
                    continue
                t0 = time.perf_counter()
                pred = generate_answer(model, tokenizer, prompt, max_toks, method, budget)
                score = score_longbench_sample(subset, pred, sample)
                logger.log({
                    "model": args.model, "method": method, "budget": budget,
                    "subset": subset, "sample_id": sid, "score": score,
                    "latency_s": round(time.perf_counter() - t0, 3),
                })

if __name__ == "__main__":
    main()

import argparse
import hashlib
import inspect
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.checkpoint import ResumableLogger
from src.longbench_eval import build_longbench_prompt, score_longbench_sample
from src.pooler import PrefillQueryObserver, chunked_multi_method_masks

os.environ["WANDB_MODE"] = "disabled"
os.environ["VLLM_NO_USAGE_STATS"] = "1"
os.environ["DO_NOT_TRACK"] = "1"


def truncate_ids(input_ids: torch.Tensor, max_input_tokens: int) -> torch.Tensor:
    if max_input_tokens <= 0 or input_ids.shape[1] <= max_input_tokens:
        return input_ids
    half = max_input_tokens // 2
    return torch.cat([input_ids[:, :half], input_ids[:, -(max_input_tokens - half):]], dim=1)


def get_logits_keep_kwarg(model) -> dict:
    params = inspect.signature(model.forward).parameters
    if "logits_to_keep" in params:
        return {"logits_to_keep": 1}
    if "num_logits_to_keep" in params:
        return {"num_logits_to_keep": 1}
    return {}


@torch.inference_mode()
def generate_full_kv(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> str:
    T = input_ids.shape[1]
    attn_mask = torch.ones_like(input_ids)
    out = model.generate(
        input_ids=input_ids,
        attention_mask=attn_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    return tokenizer.decode(out[0][T:], skip_special_tokens=True)


@torch.inference_mode()
def generate_batched_methods(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    methods: list[str],
    keep_ratio: float,
    w_obs: int = 32,
    logits_kwarg: dict | None = None,
) -> tuple[dict[str, str], dict[str, float]]:
    """Runs ONE shared prefill and decodes all compressed methods simultaneously in batch=len(methods)."""
    logits_kwarg = logits_kwarg or {}
    T = input_ids.shape[1]
    M = len(methods)

    with PrefillQueryObserver(model, w_obs=min(T, w_obs)) as obs:
        out = model(input_ids=input_ids, use_cache=True, **logits_kwarg)

    past_kv = out.past_key_values
    first_tok = out.logits[:, -1:, :].argmax(dim=-1)  # [1, 1]
    del out

    kept_ratios_by_method = {m: [] for m in methods}
    num_layers = len(past_kv.key_cache)

    for layer_idx in range(num_layers):
        k_cache = past_kv.key_cache[layer_idx]
        v_cache = past_kv.value_cache[layer_idx]
        if layer_idx not in obs.q_obs_by_layer:
            past_kv.key_cache[layer_idx] = k_cache.expand(M, -1, -1, -1).contiguous()
            past_kv.value_cache[layer_idx] = v_cache.expand(M, -1, -1, -1).contiguous()
            continue

        q_obs = obs.q_obs_by_layer.pop(layer_idx)
        masks = chunked_multi_method_masks(
            q_obs=q_obs,
            k_cache=k_cache,
            keep_ratio=keep_ratio,
            methods=methods,
        )
        H_KV = k_cache.shape[1]
        k_list, v_list = [], []
        for m in methods:
            tok_mask = masks[m].repeat_interleave(16, dim=-1)[..., :T]
            kept_ratios_by_method[m].append(tok_mask.float().mean().item())
            k_m = torch.stack([k_cache[0, g, tok_mask[0, g]] for g in range(H_KV)], dim=0)
            v_m = torch.stack([v_cache[0, g, tok_mask[0, g]] for g in range(H_KV)], dim=0)
            k_list.append(k_m)
            v_list.append(v_m)

        past_kv.key_cache[layer_idx] = torch.stack(k_list, dim=0)
        past_kv.value_cache[layer_idx] = torch.stack(v_list, dim=0)
        del k_cache, v_cache, q_obs, masks

    eos_id = tokenizer.eos_token_id
    next_token = first_tok.expand(M, 1).clone()
    finished = next_token[:, 0] == eos_id
    gen_cols = [next_token[:, 0].clone()]

    for step in range(max_new_tokens - 1):
        if finished.all():
            break
        cache_pos = torch.tensor([T + step], device=model.device)
        out = model(
            input_ids=next_token,
            past_key_values=past_kv,
            cache_position=cache_pos,
            use_cache=True,
            **logits_kwarg,
        )
        next_token = out.logits[:, -1:, :].argmax(dim=-1)
        if eos_id is not None:
            next_token = torch.where(finished.unsqueeze(1), torch.full_like(next_token, eos_id), next_token)
            finished = finished | (next_token[:, 0] == eos_id)
        gen_cols.append(next_token[:, 0].clone())

    gen_mat = torch.stack(gen_cols, dim=1).cpu()
    preds, actual_rets = {}, {}
    for i, m in enumerate(methods):
        row = gen_mat[i].tolist()
        if eos_id is not None and eos_id in row:
            row = row[: row.index(eos_id)]
        preds[m] = tokenizer.decode(row, skip_special_tokens=True)
        rs = kept_ratios_by_method[m]
        actual_rets[m] = round(sum(rs) / max(len(rs), 1), 6)

    del past_kv
    return preds, actual_rets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--methods", default="raw_entrokv,page_entrokv,mean,max")
    p.add_argument("--budgets", default="0.2")
    p.add_argument("--w-obs", type=int, default=32)
    p.add_argument("--max-input-tokens", type=int, default=16384)
    p.add_argument("--max-samples", type=int, default=20)
    p.add_argument("--online", action="store_true")
    args = p.parse_args()

    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    dtype = getattr(torch, args.dtype)
    attn_impl = "sdpa" if torch.cuda.is_available() else "eager"
    local_only = not args.online
    device_map = {"": 0} if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
        device_map=device_map,
        low_cpu_mem_usage=True,
        local_files_only=local_only,
    ).eval()
    logits_kwarg = get_logits_keep_kwarg(model)

    logger = ResumableLogger(args.out)
    budgets = [float(b) for b in args.budgets.split(",")]
    method_list = [m.strip() for m in args.methods.split(",") if m.strip()]
    run_full = "full_kv" in method_list
    comp_methods = [m for m in method_list if m != "full_kv"]

    for subset in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        ds = load_dataset("THUDM/LongBench", subset, split="test", trust_remote_code=True)
        if args.max_samples > 0:
            ds = ds.select(range(min(args.max_samples, len(ds))))

        for idx, sample in enumerate(ds):
            sid = str(sample.get("_id", idx))
            prompt, max_toks = build_longbench_prompt(subset, sample, tokenizer)
            inputs = tokenizer(prompt, return_tensors="pt")
            input_ids = truncate_ids(inputs.input_ids, args.max_input_tokens).to(model.device)
            input_hash = hashlib.sha256(input_ids[0].cpu().numpy().tobytes()).hexdigest()[:16]

            if run_full and not logger.is_done(args.model, "full_kv", 1.0, subset, sid):
                t0 = time.perf_counter()
                pred = generate_full_kv(model, tokenizer, input_ids, max_toks)
                score = score_longbench_sample(subset, pred, sample)
                logger.log({
                    "model": args.model, "method": "full_kv", "budget": 1.0,
                    "subset": subset, "sample_id": sid, "score": score,
                    "actual_retention": 1.0, "input_hash": input_hash,
                    "w_obs": args.w_obs, "latency_s": round(time.perf_counter() - t0, 3),
                })

            for budget in budgets:
                pending = [m for m in comp_methods if not logger.is_done(args.model, m, budget, subset, sid)]
                if not pending:
                    continue
                t0 = time.perf_counter()
                preds, actual_rets = generate_batched_methods(
                    model, tokenizer, input_ids, max_toks, pending, budget,
                    w_obs=args.w_obs, logits_kwarg=logits_kwarg,
                )
                dt = round((time.perf_counter() - t0) / len(pending), 3)
                for m in pending:
                    score = score_longbench_sample(subset, preds[m], sample)
                    logger.log({
                        "model": args.model, "method": m, "budget": budget,
                        "subset": subset, "sample_id": sid, "score": score,
                        "actual_retention": actual_rets[m], "input_hash": input_hash,
                        "w_obs": args.w_obs, "latency_s": dt,
                    })


if __name__ == "__main__":
    main()
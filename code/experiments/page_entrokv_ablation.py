"""Matched-budget NIAH ablation: one prefill and one full decode per prompt."""
import argparse
import csv
import json
import math
import random
import re
import time
from collections import defaultdict
from types import SimpleNamespace
from fractions import Fraction
from pathlib import Path

import torch
import page_entrokv_phase1 as pe

BUDGETS = ("0.10", "0.20", "0.30", "0.50")
METHODS = ("pageentro", "mean", "max", "raw_entropy", "block_mean", "streaming")


def build_hard_prompt(adapter, src, rng, T, depth, mode):
    """Insert labeled target and distractor codes at sentence boundaries."""
    targets = ("Amber",) if mode == "single_distractors" else ("Amber", "Cobalt")
    specs = [(targets[0], depth)]
    if len(targets) == 2:
        specs.append((targets[1], 1-depth))
    specs += [("Bronze", .14), ("Silver", .48), ("Jade", .86)]
    codes = dict(zip([name for name, _ in specs], map(str, rng.sample(range(100000, 1000000), len(specs)))))
    prefix, suffix = adapter.wrap()
    question = "\n\nWhat are the exact passcodes of the following named vaults, in this order: " + ", ".join(targets) + ". Return only the six-digit codes, separated by commas. Ignore other vaults."
    q = adapter.encode(question)
    events = []
    for name, pos in specs:
        before = adapter.encode(f" The official passcode for vault {name} is ")
        val = adapter.encode(codes[name])
        after = adapter.encode(". This is the verified vault record.")
        events.append((pos,name,before,val,after))
    P = T//16*16
    H = P+1-len(prefix)-len(q)-len(suffix)-sum(len(a)+len(b)+len(c) for _,_,a,b,c in events)
    assert H > 128
    src.start(rng)
    filler, boundaries = [], [0]
    while len(filler) < H:
        filler.extend(adapter.encode(src.next(rng)))
        boundaries.append(len(filler))
    filler = filler[:H]
    boundaries = [x for x in boundaries if x <= H]
    ids, spans, cursor = list(prefix), {}, 0
    for pos,name,before,val,after in sorted(events):
        at = min(boundaries,key=lambda x:abs(x-pos*H))
        ids.extend(filler[cursor:at]); ids.extend(before)
        start = len(ids); ids.extend(val); spans[name]=(start,len(ids))
        ids.extend(after); cursor=at
    ids.extend(filler[cursor:]); ids.extend(q); ids.extend(suffix)
    assert len(ids)==P+1 and all(0<=s<e<P for s,e in spans.values())
    target_spans = [spans[x] for x in targets]
    return SimpleNamespace(ids=ids,P=P,spans=target_spans,span=target_spans[0],
                           codes=[codes[x] for x in targets],code=",".join(codes[x] for x in targets),
                           depth_eff=target_spans[0][0]/P)


def layer_ranks(A, r, B, tau=.5, alpha=2., n_sink=4):
    Hiso, _ = pe.sink_isolated_entropy(A, n_sink, alpha)
    Hraw = pe.renyi_entropy(A, alpha)
    pooled = pe.pool_group(A, r, "entropy", pe.group_softmax_weights(Hiso, r, tau))
    scores = {
        "pageentro": pe.block_max(pooled, B),
        "mean": pe.block_max(pe.pool_group(A, r, "mean"), B),
        "max": pe.block_max(pe.pool_group(A, r, "max"), B),
        "raw_entropy": pe.block_max(pe.pool_group(A, r, "entropy", pe.group_softmax_weights(Hraw, r, tau)), B),
        "block_mean": pooled.reshape(pooled.shape[0], -1, B).mean(-1),
    }
    return {name: pe.stable_topk(score, 0)[1].cpu() for name, score in scores.items()}


def evaluate(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = pe.Cfg(model=args.model, B=16, tau=.5, alpha=2., n_sink=4,
                 windows=(1,), pe_window=1, h2o=False, gen=True, max_new=16,
                 haystack_file=args.haystack_file)
    model, adapter, hardware = pe.load_hf(cfg, "bf16", args.model_path)
    cap = pe.AttnCapture(model, windows=(1,), want_h2o=False, keep_kv=True)
    L, G, r = len(cap.layers), cap.H_KV, cap.r
    dev0 = next(model.parameters()).device
    src = pe.HaystackSource(args.haystack_file)
    contexts = tuple(map(int, args.contexts.split(",")))
    seeds = tuple(map(int, args.seeds.split(",")))
    depths = (.25, .75) if args.hard else (.25, .5, .75)
    modes = ("single_distractors", "multi_distractors") if args.hard else ("single",)
    budgets = ("0.02", "0.05", "0.10", "0.20") if args.hard else BUDGETS
    max_new = 24 if args.hard else 16
    expected = len(contexts)*len(seeds)*len(depths)*len(modes)
    # Keep hard prompts below the model's configured context limit, including decode.
    if args.hard and max(contexts)+max_new+1 > model.config.max_position_embeddings:
        raise ValueError("Requested context plus generation exceeds model config")
    started = time.monotonic()
    records, excluded = [], []
    fields = ["model", "ctx", "depth", "depth_eff", "seed", "mode", "method", "budget", "K", "n_pages",
              "needle_s", "needle_e", "answer", "prediction", "recall", "strict_layer_union",
              "layer_coverage", "any_layer_union", "group_coverage", "group_payload_fraction",
              "per_layer_shared_fraction", "engine_shared_fraction", "prefill_payload_bytes", "decode_seconds",
              "needle_spans", "target_recall"]
    (out/"config.json").write_text(json.dumps(dict(model=args.model, snapshot=args.model_path,
        hardware=hardware, contexts=contexts, seeds=seeds, depths=depths, budgets=budgets, modes=modes,
        methods=METHODS, B=16, tau=.5, alpha=2, sink_tokens=4, max_new=max_new, expected_prompts=expected),
        indent=2), encoding="utf-8")

    with (out/"ablation_rows.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        try:
            for T in contexts:
                for depth in depths:
                    for seed, mode in ((s,m) for s in seeds for m in modes):
                        rng = random.Random(f"{seed}-{T}-{depth}-{mode}" if args.hard else f"{seed}-{T}-{depth}")
                        pr = build_hard_prompt(adapter,src,rng,T,depth,mode) if args.hard else pe.build_prompt(adapter,src,rng,T,depth,16)
                        P = pr.P
                        assert P % 16 == 0
                        n = P//16
                        s, e = pr.span
                        spans = getattr(pr,"spans",[pr.span])
                        needle = sorted({p for a,b in spans for p in range(a//16,(b-1)//16+1)})
                        cap.reset()
                        cap.active = True
                        try:
                            with torch.no_grad():
                                model.model(input_ids=torch.tensor([pr.ids[:P+1]], device=dev0), use_cache=False)
                        finally:
                            cap.active = False
                        if any(not bool(torch.isfinite(cap.A[l][1]).all()) for l in range(L)):
                            excluded.append(dict(ctx=P, depth=depth, seed=seed, mode=mode, reason="nonfinite attention"))
                            cap.reset()
                            continue
                        ranks = [layer_ranks(pe._drop_last_key(cap.A[l][1]), r, 16) for l in range(L)]
                        ranks = {m: torch.stack([x[m] for x in ranks]) for m in METHODS if m != "streaming"}
                        # Count original KV payload bytes, not peak GPU allocation.
                        full_bytes = sum((cap.K[l][:,:,:P].numel()*cap.K[l].element_size() +
                                          cap.V[l][:,:,:P].numel()*cap.V[l].element_size()) for l in range(L))
                        base = dict(model=args.model, ctx=P, depth=depth, depth_eff=pr.depth_eff, seed=seed, mode=mode,
                                    n_pages=n, needle_s=s, needle_e=e, answer=pr.code, needle_spans=json.dumps(spans))
                        def run(method, budget, K, masks):
                            if masks is not None:
                                assert masks.shape == (L,G,n) and bool((masks.sum(-1) == K).all())
                                selected = masks[:,:,needle]
                                lu = selected.any(1).all(-1)
                                metrics = dict(strict_layer_union=int(lu.all()), layer_coverage=lu.float().mean().item(),
                                    any_layer_union=int(lu.any()), group_coverage=selected.all(-1).float().mean().item(),
                                    group_payload_fraction=K/n, per_layer_shared_fraction=masks.any(1).float().mean().item(),
                                    engine_shared_fraction=masks.any(0).any(0).float().mean().item(),
                                    prefill_payload_bytes=full_bytes*K//n)
                            else:
                                metrics = dict(strict_layer_union=1, layer_coverage=1., any_layer_union=1,
                                    group_coverage=1., group_payload_fraction=1., per_layer_shared_fraction=1.,
                                    engine_shared_fraction=1., prefill_payload_bytes=full_bytes)
                            t0 = time.monotonic()
                            tokens, _ = pe.compressed_decode(model, cap, pr.ids, P, masks, 16, max_new, adapter.eos_ids)
                            text = adapter.decode(tokens)
                            if args.hard:
                                found = re.findall(r"(?<!\d)\d{6}(?!\d)", text)
                                recall = int(found==pr.codes)
                                target_recall = sum(c in found for c in pr.codes)/len(pr.codes)
                            else:
                                recall = int(pr.code in re.sub(r"[\s,]", "", text))
                                target_recall = recall
                            row = dict(base, method=method, budget=budget, K=K, prediction=text,
                                       recall=recall, target_recall=target_recall,
                                       decode_seconds=time.monotonic()-t0, **metrics)
                            writer.writerow(row)
                            f.flush()
                            records.append(row)
                            return row["recall"]
                        full = run("full", "1.00", n, None)
                        pe_recall = []
                        for budget in budgets:
                            K = int(Fraction(budget)*n)
                            for method in METHODS:
                                if method == "streaming":
                                    masks = torch.zeros((L,G,n), dtype=torch.bool)
                                    masks[:,:,0] = True
                                    if K > 1:
                                        masks[:,:,-(K-1):] = True
                                else:
                                    masks = ranks[method] < K
                                got = run(method, budget, K, masks)
                                if method == "pageentro":
                                    pe_recall.append(got)
                        cap.reset()
                        print(f"PROMPT_DONE {args.model} T={P} depth={depth} seed={seed} mode={mode} full={full} PE={pe_recall}", flush=True)
        finally:
            cap.remove()
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["ctx"], row["mode"], row["budget"], row["method"])].append(row)
    scores = []
    for (ctx,mode,budget,method), rows in sorted(grouped.items()):
        scores.append(dict(ctx=ctx, mode=mode, budget=budget, method=method, n=len(rows),
                           correct=sum(x["recall"] for x in rows),
                           **{k:sum(x[k] for x in rows)/len(rows) for k in
                              ("recall", "target_recall", "strict_layer_union", "layer_coverage", "group_payload_fraction", "engine_shared_fraction")}))
    summary = dict(model=args.model, expected_prompts=expected, completed_prompts=sum(x["method"]=="full" for x in records),
                   excluded=excluded, records=len(records), seconds=time.monotonic()-started, scores=scores)
    (out/"ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "model-path", "haystack-file", "out"):
        p.add_argument("--"+field, required=True)
    p.add_argument("--contexts", default="4096,8192")
    p.add_argument("--seeds", default="2,3,4")
    p.add_argument("--hard",action="store_true")
    evaluate(p.parse_args())

"""Qwen long-context needle retrieval; native or explicitly configured static YaRN."""
import argparse
import csv
import json
from pathlib import Path

import page_entrokv_phase1 as pe


def configured_model(snapshot, yarn):
    from transformers import AutoConfig
    from transformers.modeling_rope_utils import rope_config_validation
    c = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    if c.model_type != "qwen2" or c.max_position_embeddings != 32768 or c.rope_scaling is not None:
        raise ValueError("Expected the pinned, unmodified 32k Qwen2.5-7B config")
    if yarn:
        c.rope_scaling = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
        c.max_position_embeddings = 131072
        rope_config_validation(c)
    return c


def run(args):
    contexts = tuple(map(int, args.contexts.split(",")))
    seeds = (0, 1)
    depths = (0., .25, .5, .75, 1.)
    c = configured_model(args.snapshot, args.yarn)
    if max(contexts) + 17 > c.max_position_embeddings:
        raise ValueError("Context plus decode exceeds configured limit")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = pe.Cfg(model="Qwen/Qwen2.5-7B-Instruct", contexts=contexts, seeds=seeds, depths=depths,
                 B=16, budget=.2, tau=.5, alpha=2., n_sink=4, windows=(1,32), pe_window=1,
                 h2o=False, gen=True, max_new=16, haystack_file=args.haystack)
    (out/"model_config.json").write_text(json.dumps(dict(snapshot=args.snapshot,
        max_position_embeddings=c.max_position_embeddings, rope_scaling=c.rope_scaling,
        attention="sdpa", configuration="static-yarn-4" if args.yarn else "native"), indent=2), encoding="utf-8")
    model, adapter, hardware = pe.load_hf(cfg,"bf16",args.snapshot,hf_config=c)
    assert model.config.max_position_embeddings == c.max_position_embeddings
    if args.yarn:
        assert model.model.rotary_emb.rope_type == "yarn"
    print("CONTEXT_MODEL_READY", hardware, c.max_position_embeddings, c.rope_scaling, flush=True)
    summary=pe.run_phase1(model,adapter,cfg,str(out),hardware)
    with (out/"prompt_rows.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    results=[]
    for T in contexts:
        ps=[r for r in rows if int(r["ctx"])==T]
        for depth in depths:
            subset=[r for r in ps if float(r["depth"])==depth]
            def avg(key):
                vals=[float(r[key]) for r in subset]
                return sum(vals)/len(vals) if vals else None
            results.append(dict(context=T,depth=depth,n=len(subset),
                recall={m:avg(f"gen_ok_{m}") for m in ("full",)+pe.METHODS},
                strict_layer_union={m:avg(f"strict_union_all_{m}") for m in pe.METHODS},
                strict_all_groups={m:avg(f"strict_group_all_{m}") for m in pe.METHODS},
                shared_page_fraction={m:avg(f"engine_frac_{m}") for m in pe.METHODS}))
    result=dict(hardware=hardware,configuration="static-yarn-4" if args.yarn else "native",
        expected_prompts=len(contexts)*len(depths)*len(seeds),completed_prompts=len(rows),
        excluded=summary["excluded"],criteria=summary["criteria"],consistency=summary["consistency"],
        verdict=summary["verdict"],by_context_depth=results)
    (out/"context_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("CONTEXT_SUMMARY",json.dumps(result),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("snapshot","haystack","contexts","out"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--yarn",action="store_true")
    run(p.parse_args())

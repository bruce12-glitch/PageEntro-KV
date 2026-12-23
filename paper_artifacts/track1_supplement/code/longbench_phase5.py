"""LongBench-v1 matched-payload pilot using cached Page-EntroKV prototype."""
import argparse
import hashlib
import json
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import torch
import page_entrokv_phase1 as pe
import longbench_official_metrics as metrics

HERE=Path(__file__).resolve().parent
METHODS=("full","pageentro","mean","max")
METRICS={
    **{t:metrics.qa_f1_score for t in ("narrativeqa","qasper","multifieldqa_en","hotpotqa","musique","triviaqa")},
    **{t:metrics.rouge_score for t in ("gov_report","qmsum","multi_news","samsum")},
    "trec":metrics.classification_score,"passage_count":metrics.count_score,
    "passage_retrieval_en":metrics.retrieval_score,"lcc":metrics.code_sim_score,
    "repobench-p":metrics.code_sim_score,
}
RAW={"trec","triviaqa","samsum","lcc","repobench-p"}
FIRST_LINE={"trec","triviaqa","samsum"}


def score(task,pred,row):
    if task in FIRST_LINE:
        pred=pred.lstrip("\n").split("\n")[0]
    answers=row["answers"]
    if not answers:
        raise ValueError("Missing reference answers")
    return 100*max(METRICS[task](pred,str(a),all_classes=row.get("all_classes") or []) for a in answers)


def prompt_ids(task,row,templates,adapter,max_context):
    text=templates[task].format(**row)
    raw=adapter.encode(text)
    prefix,suffix=([],[]) if task in RAW else adapter.wrap()
    ids=prefix+raw+suffix
    original=len(ids)
    P=(min(original-1,max_context)//16)*16
    if P<16:
        raise ValueError("Prompt too short for one page")
    length=P+1
    if length<original:
        left=length//2
        ids=ids[:left]+ids[-(length-left):]
    assert len(ids)==P+1
    return ids,P,original


def run(args):
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    templates=json.loads((HERE/"longbench_prompts.json").read_text(encoding="utf-8"))
    limits=json.loads((HERE/"longbench_maxlen.json").read_text(encoding="utf-8"))
    tasks=args.tasks.split(",")
    cfg=pe.Cfg(model=args.model,B=16,tau=.5,alpha=2.,n_sink=4,windows=(1,),pe_window=1,h2o=False,gen=True)
    model,adapter,hardware=pe.load_hf(cfg,"bf16",args.model_path)
    if args.max_context+max(limits[t] for t in tasks)+1>model.config.max_position_embeddings:
        raise ValueError("Prompt plus generation exceeds model context limit")
    cap=pe.AttnCapture(model,windows=(1,),want_h2o=False,keep_kv=True)
    dev=next(model.parameters()).device
    L,G,r=len(cap.layers),cap.H_KV,cap.r
    count_expected=0; errors=[]; all_rows=[]; start=time.monotonic()
    with (out/"predictions.jsonl").open("w",encoding="utf-8") as f, (out/"errors.jsonl").open("w",encoding="utf-8") as err:
        try:
            for task in tasks:
                records=[json.loads(line) for line in (Path(args.data_dir)/f"{task}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
                count_expected+=len(records)
                for item in records:
                    item_id=item["_sample_index"]
                    per_sample=[]; cap.reset()
                    try:
                        ids,P,original=prompt_ids(task,item,templates,adapter,args.max_context)
                        n=P//16; K=max(1,int(Fraction(args.budget)*n))
                        cap.active=True
                        try:
                            with torch.no_grad():
                                model.model(input_ids=torch.tensor([ids],device=dev),use_cache=False)
                        finally:
                            cap.active=False
                        masks={m:[] for m in METHODS if m!="full"}
                        for l in range(L):
                            A=pe._drop_last_key(cap.A[l][1]); assert bool(torch.isfinite(A).all())
                            H,_=pe.sink_isolated_entropy(A,4,2.)
                            v={"pageentro":pe.pool_group(A,r,"entropy",pe.group_softmax_weights(H,r,.5)),
                               "mean":pe.pool_group(A,r,"mean"),"max":pe.pool_group(A,r,"max")}
                            for m,p in v.items():
                                mask,_=pe.stable_topk(pe.block_max(p,16),K)
                                assert bool((mask.sum(-1)==K).all())
                                masks[m].append(mask.cpu())
                        eos=set(adapter.eos_ids)
                        if task=="samsum":
                            newline=adapter.encode("\n")
                            if newline: eos.add(newline[-1])
                        for method in METHODS:
                            lm=None if method=="full" else torch.stack(masks[method])
                            t0=time.monotonic()
                            tokens,_=pe.compressed_decode(model,cap,ids,P,lm,16,limits[task],eos)
                            pred=adapter.decode(tokens)
                            per_sample.append(dict(task=task,sample_index=item_id,dataset_id=item.get("_id"),method=method,
                                model=args.model,budget=1. if lm is None else float(args.budget),
                                actual_payload_fraction=1. if lm is None else K/n,
                                engine_shared_fraction=1. if lm is None else lm.any(0).any(0).float().mean().item(),
                                original_tokens=original,prefill_tokens=P,dropped_tokens=original-(P+1),generated_tokens=len(tokens),
                                input_sha256=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest(),
                                prediction=pred,answers=item["answers"],all_classes=item.get("all_classes"),
                                score=score(task,pred,item),decode_seconds=time.monotonic()-t0))
                        # Commit scores only once all methods were evaluated on the same input.
                        for row in per_sample:
                            f.write(json.dumps(row,ensure_ascii=False)+"\n")
                        f.flush(); all_rows.extend(per_sample)
                        print("LONGBENCH_DONE",task,item_id,"P",P,"scores",[(x["method"],round(x["score"],2)) for x in per_sample],flush=True)
                    except Exception as exc:
                        error=dict(task=task,sample_index=item_id,error=repr(exc),methods_completed=[x["method"] for x in per_sample])
                        errors.append(error); err.write(json.dumps(error)+"\n"); err.flush()
                        print("LONGBENCH_ERROR",error,flush=True)
                        if isinstance(exc,torch.cuda.OutOfMemoryError):
                            cap.reset(); torch.cuda.empty_cache()
                    finally:
                        cap.reset()
        finally:
            cap.remove()
    groups=defaultdict(list)
    for row in all_rows: groups[(row["task"],row["method"])].append(row)
    scores=[dict(task=t,method=m,n=len(xs),score=sum(x["score"] for x in xs)/len(xs),
                 payload_fraction=sum(x["actual_payload_fraction"] for x in xs)/len(xs),
                 engine_shared_fraction=sum(x["engine_shared_fraction"] for x in xs)/len(xs))
            for (t,m),xs in sorted(groups.items())]
    summary=dict(model=args.model,snapshot=args.model_path,hardware=hardware,tasks=tasks,budget=args.budget,
        max_context=args.max_context,expected_examples=count_expected,completed_examples=len(all_rows)//len(METHODS),
        records=len(all_rows),errors=errors,seconds=time.monotonic()-start,scores=scores,
        metric_source="LongBench v1 commit 2e00731f8d0bff23dc4325161044d0ed8af94c1e",
        protocol="Qwen chat template except raw few-shot/code tasks; aligned middle truncation; matched group payload")
    (out/"longbench_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","model-path","data-dir","tasks","out"): p.add_argument("--"+name,required=True)
    p.add_argument("--budget",default="0.20")
    p.add_argument("--max-context",type=int,default=8192)
    run(p.parse_args())

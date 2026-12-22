"""Matched-payload page/entropy ablation and paired LongBench sink-isolation replay."""
import argparse
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import torch
import page_entrokv_phase1 as pe
from page_entrokv_ablation import build_hard_prompt
import longbench_phase5 as lb

HERE=Path(__file__).resolve().parent
# name, block, sink isolation, entropy order, temperature, aggregation
VARIANTS=(('pe_b8',8,True,2.,.5,'max'),('pe_b16',16,True,2.,.5,'max'),
          ('pe_b32',32,True,2.,.5,'max'),('pe_b64',64,True,2.,.5,'max'),
          ('raw_b16',16,False,2.,.5,'max'),('block_mean_b16',16,True,2.,.5,'mean'),
          ('mean_b16',16,True,2.,.5,'head_mean'),('max_b16',16,True,2.,.5,'head_max'),
          ('tau025_b16',16,True,2.,.25,'max'),('tau1_b16',16,True,2.,1.,'max'),
          ('shannon_b16',16,True,1.,.5,'max'),('renyi4_b16',16,True,4.,.5,'max'))
TASKS=('qasper','multifieldqa_en','hotpotqa')


def input_hash(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()


def capture(model,cap,dev,ids):
    cap.reset(); cap.active=True
    try:
        with torch.no_grad(): model.model(input_ids=torch.tensor([ids],device=dev),use_cache=False)
    finally: cap.active=False


def sink_census(A,r):
    H,sink=pe.sink_isolated_entropy(A,4,2.)
    raw=pe.group_softmax_weights(pe.renyi_entropy(A,2.),r,.5).flatten()
    iso=pe.group_softmax_weights(H,r,.5).flatten()
    sel=sink>=.5
    return dict(n_sink=int(sel.sum()),n_other=int((~sel).sum()),
                sink_raw_sum=float(raw[sel].sum()),sink_iso_sum=float(iso[sel].sum()),
                other_raw_sum=float(raw[~sel].sum()),other_iso_sum=float(iso[~sel].sum()))


def masks_for_layer(A,r,tokens):
    assert bool(torch.isfinite(A).all())
    ent={}
    pooled={}
    masks={}
    for name,B,isolated,alpha,tau,agg in VARIANTS:
        if agg in ('head_mean','head_max'):
            v=pe.pool_group(A,r,'mean' if agg=='head_mean' else 'max')
        else:
            if (isolated,alpha) not in ent:
                ent[isolated,alpha]=pe.sink_isolated_entropy(A,4,alpha)[0] if isolated else pe.renyi_entropy(A,alpha)
            key=(isolated,alpha,tau)
            if key not in pooled:
                pooled[key]=pe.pool_group(A,r,'entropy',pe.group_softmax_weights(ent[isolated,alpha],r,tau))
            v=pooled[key]
        score=v.reshape(v.shape[0],-1,B).mean(-1) if agg=='mean' else pe.block_max(v,B)
        mask,_=pe.stable_topk(score,tokens//B)
        assert bool((mask.sum(-1)*B==tokens).all())
        masks[name]=mask.cpu()
    return masks


def needle(model,adapter,cap,dev,args,emit):
    src=pe.HaystackSource(args.haystack)
    for T in (8192,16384):
        for depth in (.25,.5,.75):
            for seed in (7,8):
                pr=build_hard_prompt(adapter,src,random.Random(f'{seed}-{T}-{depth}-single_distractors'),T,depth,'single_distractors')
                P=pr.P; tokens=(P//5//64)*64
                assert P%64==tokens%64==0 and tokens>0
                capture(model,cap,dev,pr.ids)
                layer_masks=defaultdict(list)
                for l in range(len(cap.layers)):
                    A=pe._drop_last_key(cap.A[l][1])
                    for name,mask in masks_for_layer(A,cap.r,tokens).items(): layer_masks[name].append(mask)
                rows=[]
                for name,B in [('full',16)]+[(v[0],v[1]) for v in VARIANTS]:
                    mask=None if name=='full' else torch.stack(layer_masks[name])
                    t0=time.monotonic()
                    toks,_=pe.compressed_decode(model,cap,pr.ids,P,mask,B,24,adapter.eos_ids)
                    pred=adapter.decode(toks)
                    found=re.findall(r'(?<!\d)\d{6}(?!\d)',pred)
                    if mask is None:
                        strict=group_cov=layer_cov=shared=1.
                    else:
                        target=sorted({p for a,b in pr.spans for p in range(a//B,(b-1)//B+1)})
                        sel=mask[:,:,target]; lu=sel.any(1).all(-1)
                        strict=int(lu.all()); layer_cov=float(lu.float().mean()); group_cov=float(sel.all(-1).float().mean())
                        shared=float(mask.any(0).any(0).float().mean())
                    rows.append(dict(task='needle',context=P,depth=depth,seed=seed,method=name,block=B,
                        retained_tokens=P if mask is None else tokens,payload_fraction=1. if mask is None else tokens/P,
                        answer=pr.codes,prediction=pred,score=100.*int(found==pr.codes),input_sha256=input_hash(pr.ids),
                        strict_layer_union=strict,layer_coverage=layer_cov,group_coverage=group_cov,
                        engine_shared_fraction=shared,decode_seconds=time.monotonic()-t0))
                emit(rows); cap.reset()
                print('MECHANISM_NEEDLE_DONE',T,depth,seed,[(r['method'],r['score']) for r in rows],flush=True)


def downstream(model,adapter,cap,dev,args,emit):
    templates=json.loads((HERE/'longbench_prompts.json').read_text(encoding='utf-8'))
    limits=json.loads((HERE/'longbench_maxlen.json').read_text(encoding='utf-8'))
    records=[json.loads(line) for line in Path(args.data).read_text(encoding='utf-8').splitlines()]
    for record in records:
        task=record['task']; item=record['item']; prior=record['prior']; idx=item['_sample_index']
        ids,P,original=lb.prompt_ids(task,item,templates,adapter,8192)
        assert all(x['input_sha256']==input_hash(ids) and x['answers']==item['answers'] and x['prefill_tokens']==P for x in prior.values())
        n=P//16; K=max(1,int(Fraction('0.20')*n))
        assert abs(prior['pageentro']['actual_payload_fraction']-K/n)<1e-12
        capture(model,cap,dev,ids)
        raw_masks=[]; iso_masks=[]; census=defaultdict(float)
        for l in range(len(cap.layers)):
            A=pe._drop_last_key(cap.A[l][1]); assert bool(torch.isfinite(A).all())
            for k,v in sink_census(A,cap.r).items(): census[k]+=v
            for isolated,ms in [(False,raw_masks),(True,iso_masks)]:
                H=pe.sink_isolated_entropy(A,4,2.)[0] if isolated else pe.renyi_entropy(A,2.)
                pool=pe.pool_group(A,cap.r,'entropy',pe.group_softmax_weights(H,cap.r,.5))
                mask,_=pe.stable_topk(pe.block_max(pool,16),K); assert bool((mask.sum(-1)==K).all())
                ms.append(mask.cpu())
        masks=torch.stack(raw_masks); iso=torch.stack(iso_masks)
        overlap=float(((masks&iso).sum(-1)/(masks|iso).sum(-1)).float().mean())
        t0=time.monotonic()
        toks,_=pe.compressed_decode(model,cap,ids,P,masks,16,limits[task],set(adapter.eos_ids))
        pred=adapter.decode(toks)
        raw=dict(task=task,sample_index=idx,method='raw_entropy',score=lb.score(task,pred,item),prediction=pred,
                 input_sha256=input_hash(ids),retained_tokens=K*16,payload_fraction=K/n,
                 engine_shared_fraction=float(masks.any(0).any(0).float().mean()),decode_seconds=time.monotonic()-t0,
                 sink_census=dict(census),raw_iso_mask_jaccard=overlap,reused=False)
        # Recompute isolated variant on the same H200 to avoid cross-GPU numerical confounding.
        t0=time.monotonic()
        toks,_=pe.compressed_decode(model,cap,ids,P,iso,16,limits[task],set(adapter.eos_ids))
        pred=adapter.decode(toks)
        isolated=dict(task=task,sample_index=idx,method='pageentro',score=lb.score(task,pred,item),prediction=pred,
                      input_sha256=input_hash(ids),retained_tokens=K*16,payload_fraction=K/n,
                      engine_shared_fraction=float(iso.any(0).any(0).float().mean()),decode_seconds=time.monotonic()-t0,
                      phase5_pageentro_score=prior['pageentro']['score'],reused=False)
        rows=[dict(task=task,sample_index=idx,method=m,score=x['score'],prediction=x['prediction'],
                   input_sha256=x['input_sha256'],payload_fraction=x['actual_payload_fraction'],
                   engine_shared_fraction=x['engine_shared_fraction'],reused=True,hardware='L40S (Phase 5B reference)')
              for m,x in prior.items() if m!='pageentro']+[isolated,raw]
        emit(rows); cap.reset()
        print('MECHANISM_SINK_DONE',task,idx,[(r['method'],round(r['score'],2)) for r in rows],flush=True)


def run(args):
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    cfg=pe.Cfg(model='Qwen/Qwen2.5-7B-Instruct',B=16,windows=(1,),pe_window=1,h2o=False)
    model,adapter,hardware=pe.load_hf(cfg,'bf16',args.snapshot)
    cap=pe.AttnCapture(model,windows=(1,),want_h2o=False,keep_kv=True)
    dev=next(model.parameters()).device; records=[]
    started=time.monotonic()
    with (out/'predictions.jsonl').open('w',encoding='utf-8') as f:
        def emit(rows):
            f.write(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)); f.flush(); records.extend(rows)
        try:
            (needle if args.mode=='needle' else downstream)(model,adapter,cap,dev,args,emit)
        finally: cap.remove()
    groups=defaultdict(list)
    for r in records: groups[(r['task'],r.get('context',0),r['method'])].append(r)
    scores=[dict(task=t,context=c,method=m,n=len(xs),score=sum(x['score'] for x in xs)/len(xs),
                 **{k:sum(x[k] for x in xs)/len(xs) for k in ('payload_fraction','engine_shared_fraction','strict_layer_union','layer_coverage','group_coverage') if k in xs[0]})
            for (t,c,m),xs in sorted(groups.items())]
    census=defaultdict(float)
    for row in records:
        for k,v in row.get('sink_census',{}).items(): census[k]+=v
    expected=12*(len(VARIANTS)+1) if args.mode=='needle' else 60*5
    assert len(records)==expected, (len(records),expected)
    result=dict(mode=args.mode,hardware=hardware,records=len(records),new_decodes=sum(not r.get('reused',False) for r in records),
                scores=scores,sink_census=dict(census),seconds=time.monotonic()-started)
    (out/'mechanism_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('MECHANISM_SUMMARY',json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('snapshot','haystack','data','out'): p.add_argument('--'+k,required=True)
    p.add_argument('--mode',choices=['needle','sink'],required=True)
    run(p.parse_args())

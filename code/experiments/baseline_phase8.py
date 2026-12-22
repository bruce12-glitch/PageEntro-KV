"""Matched KV-payload quality comparison; reference policies, not official serving kernels."""
import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
import page_entrokv_phase1 as pe
import longbench_phase5 as lb
from mechanism_phase7 import input_hash

HERE=Path(__file__).resolve().parent
TASKS=('qasper','multifieldqa_en','hotpotqa','trec','lcc','passage_retrieval_en')
METHODS=('full','pageentro','snapkv_gqa','ada_snapkv_gqa','streaming_static')


def adaptive_quotas(scores,k,alpha=.2):
    G,N=scores.shape
    _,ranks=pe.stable_topk(scores.flatten(),G*k)
    counts=(ranks.reshape(G,N)<G*k).sum(-1).cpu().tolist()
    target=[alpha*v+(1-alpha)*k for v in counts]
    q=[math.floor(v) for v in target]
    remain=G*k-sum(q)
    order=sorted(range(G),key=lambda g:(-(target[g]-q[g]),g))
    for g in order[:remain]: q[g]+=1
    assert sum(q)==G*k and all(0<=v<=N for v in q)
    return q


def policies(cap,P,K):
    G,r=cap.H_KV,cap.r; k=K*16; W=32
    assert k>=W and P>W
    out={m:[] for m in METHODS if m!='full'}
    for l in range(len(cap.layers)):
        A=pe._drop_last_key(cap.A[l][1]); assert bool(torch.isfinite(A).all())
        H=pe.sink_isolated_entropy(A,4,2.)[0]
        weights=pe.group_softmax_weights(H,r,.5)
        pv=pe.pool_group(A,r,'entropy',weights)
        page,_=pe.stable_topk(pe.block_max(pv,16),K)
        out['pageentro'].append(page.repeat_interleave(16,dim=-1).cpu())
        # Capture contains the final decode query and its 32 preceding causal rows.
        # Subtract the final row to recover the actual prefill observation mean.
        obs=((33*cap.A[l][33].double()-cap.A[l][1].double())/32).clamp_min(0)[...,:P-W]
        # Follow the Ada-KV paper's 32-query / max-pool-7 evaluation setup.
        score=pe.pool_group(obs,r,'mean')
        score=F.max_pool1d(score.unsqueeze(0),kernel_size=7,stride=1,padding=3)[0]
        _,rank=pe.stable_topk(score,k-W)
        for name,qs in [('snapkv_gqa',[k-W]*G),('ada_snapkv_gqa',adaptive_quotas(score,k-W))]:
            hist=rank<torch.tensor(qs,device=rank.device)[:,None]
            mask=torch.cat([hist,torch.ones((G,W),device=rank.device,dtype=torch.bool)],-1).cpu()
            assert int(mask.sum())==G*k
            out[name].append(mask)
        stream=torch.zeros((G,P),dtype=torch.bool); stream[:,:4]=True; stream[:,-(k-4):]=True
        assert int(stream.sum())==G*k
        out['streaming_static'].append(stream)
    for name,ms in out.items():
        assert len(ms)==len(cap.layers) and all(int(m.sum())==G*k for m in ms),name
    return out


@torch.no_grad()
def ragged_decode(model,cap,ids,P,masks,max_new,eos):
    """Qwen2 reference: independent KV-group tensors, exact RoPE positions, append new tokens.
    For quality only: Python loops and concatenations do not represent Ada-KV kernel performance.
    """
    assert model.config.model_type=='qwen2'
    G,r,D=cap.H_KV,cap.r,cap.D; dev=next(model.parameters()).device
    originals=[]; states=[]
    try:
        for l,lyr in enumerate(cap.layers):
            a=lyr.self_attn
            if a.sliding_window is not None: raise ValueError('Sliding attention not supported')
            state=[]
            for g in range(G):
                idx=masks[l][g].nonzero().flatten().to(dev)
                state.append([cap.K[l][:,g:g+1,:P].index_select(2,idx),cap.V[l][:,g:g+1,:P].index_select(2,idx)])
            states.append(state)
            def make_forward(state):
                def forward(self,hidden_states,position_embeddings,attention_mask=None,**kwargs):
                    assert hidden_states.shape[:2]==(1,1)
                    cos,sin=position_embeddings
                    q=pe.apply_rope(self.q_proj(hidden_states).view(1,1,G*r,D).transpose(1,2),cos,sin)
                    k=pe.apply_rope(self.k_proj(hidden_states).view(1,1,G,D).transpose(1,2),cos,sin)
                    v=self.v_proj(hidden_states).view(1,1,G,D).transpose(1,2)
                    outputs=[]
                    for g in range(G):
                        kg,vg=state[g]
                        kg=torch.cat([kg,k[:,g:g+1]],dim=2); vg=torch.cat([vg,v[:,g:g+1]],dim=2)
                        state[g]=[kg,vg]
                        qg=q[:,g*r:(g+1)*r]
                        # All selected positions plus current token precede or equal the one query.
                        outputs.append(F.scaled_dot_product_attention(qg,kg.expand(-1,r,-1,-1),vg.expand(-1,r,-1,-1),
                                                                      dropout_p=0.,is_causal=False,scale=self.scaling))
                    h=torch.cat(outputs,dim=1).transpose(1,2).reshape(1,1,G*r*D).contiguous()
                    return self.o_proj(h),None
                return forward
            originals.append((a,a.forward)); a.forward=MethodType(make_forward(state),a)
        inp=torch.tensor([[ids[P]]],device=dev); toks=[]; first=None
        for step in range(max_new):
            p=torch.tensor([[P+step]],device=dev)
            # The ragged history lives in the attention overrides. Transformers
            # sees just one local token, so let it build a zero-based mask.
            # RoPE still uses the absolute position in the original sequence.
            o=model(input_ids=inp,position_ids=p,use_cache=False)
            logits=o.logits[0,-1].float()
            if first is None: first=logits.cpu()
            nxt=int(logits.argmax()); toks.append(nxt)
            if nxt in eos: break
            inp=torch.tensor([[nxt]],device=dev)
        return toks,first
    finally:
        for a,f in originals: a.forward=f


def check_decoder(model,cap,ids,P,mask,eos):
    # Equal groups must agree with the already used rectangular decoder.
    ref,lr=pe.compressed_decode(model,cap,ids,P,mask,1,1,eos)
    got,lg=ragged_decode(model,cap,ids,P,mask,1,eos)
    cosine=float(F.cosine_similarity(lr[None,:],lg[None,:]).item())
    delta=float((lr-lg).abs().max())
    assert ref==got and cosine>.999, dict(ref=ref,got=got,cosine=cosine,max_abs=delta)
    return dict(cosine=cosine,max_abs=delta,first_token_match=True)


def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    templates=json.loads((HERE/'longbench_prompts.json').read_text(encoding='utf-8'))
    limits=json.loads((HERE/'longbench_maxlen.json').read_text(encoding='utf-8'))
    cases=[json.loads(s) for s in Path(args.data).read_text(encoding='utf-8').splitlines()]
    cfg=pe.Cfg(model='Qwen/Qwen2.5-7B-Instruct',windows=(1,33),h2o=False)
    model,adapter,hardware=pe.load_hf(cfg,'bf16',args.snapshot)
    cap=pe.AttnCapture(model,windows=(1,33),want_h2o=False,keep_kv=True)
    dev=next(model.parameters()).device; rows=[]; checked=None; start=time.monotonic()
    with (out/'predictions.jsonl').open('w',encoding='utf-8') as f:
        try:
            for record in cases:
                task,item,prior=record['task'],record['item'],record['prior']; idx=item['_sample_index']
                ids,P,_=lb.prompt_ids(task,item,templates,adapter,8192)
                assert all(x['input_sha256']==input_hash(ids) for x in prior.values())
                K=(P//16)//5
                if K*16<32: raise ValueError('Budget too small for observation window')
                cap.reset(); cap.active=True
                try:
                    with torch.no_grad():model.model(input_ids=torch.tensor([ids],device=dev),use_cache=False)
                finally:cap.active=False
                masks=policies(cap,P,K); eos=set(adapter.eos_ids)
                if checked is None:
                    checked=check_decoder(model,cap,ids,P,masks['snapkv_gqa'],eos)
                    print('RAGGED_DECODER_CHECK_OK',json.dumps(checked),flush=True)
                sample=[]
                for method in METHODS:
                    ms=masks.get(method); t0=time.monotonic()
                    if method=='ada_snapkv_gqa': toks,_=ragged_decode(model,cap,ids,P,ms,limits[task],eos)
                    else:toks,_=pe.compressed_decode(model,cap,ids,P,ms,1,limits[task],eos)
                    pred=adapter.decode(toks)
                    count=P if ms is None else K*16
                    sample.append(dict(task=task,sample_index=idx,method=method,input_sha256=input_hash(ids),
                        answer=item['answers'],prediction=pred,score=lb.score(task,pred,item),payload_fraction=count/P,
                        shared_page_fraction=1. if ms is None else float(torch.stack(ms).reshape(len(cap.layers),cap.H_KV,-1,16).any(-1).any(0).any(0).float().mean()),
                        group_tokens=None if ms is None else torch.stack(ms).sum(-1).tolist(),decode_seconds=time.monotonic()-t0))
                f.write(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in sample)); f.flush();rows.extend(sample)
                print('BASELINE_DONE',task,idx,[(x['method'],round(x['score'],2)) for x in sample],flush=True)
                cap.reset()
        finally:cap.remove()
    grouped=defaultdict(list)
    for x in rows:grouped[x['task'],x['method']].append(x)
    scores=[dict(task=t,method=m,n=len(xs),score=sum(x['score'] for x in xs)/len(xs),
                payload_fraction=sum(x['payload_fraction'] for x in xs)/len(xs),shared_page_fraction=sum(x['shared_page_fraction'] for x in xs)/len(xs)) for (t,m),xs in sorted(grouped.items())]
    assert len(rows)==len(cases)*len(METHODS)
    result=dict(hardware=hardware,examples=len(cases),records=len(rows),decoder_check=checked,scores=scores,seconds=time.monotonic()-start)
    (out/'baseline_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('BASELINE_SUMMARY',json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('snapshot','data','out'):p.add_argument('--'+k,required=True)
    run(p.parse_args())

"""Phase 11 matched budget sweep."""
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parent
app=modal.App("page-entrokv-budget")
volume=modal.Volume.from_name("page-entrokv-experiments",create_if_missing=False)
image=(modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch==2.8.0","transformers==4.57.3","accelerate==1.12.0",
                    "rouge==1.0.1","fuzzywuzzy==0.18.0","jieba==0.42.1")
       .env({"HF_HOME":"/cache/hf","HF_HUB_OFFLINE":"1","PYTHONUNBUFFERED":"1"}))
for name in ("page_entrokv_phase1.py","longbench_phase5.py","longbench_official_metrics.py",
             "longbench_prompts.json","longbench_maxlen.json","longbench_LICENSE.txt"):
    image=image.add_local_file(HERE/name,"/opt/"+name)
import json, hashlib, sys, time
from collections import defaultdict
source="longbench-phase5-1797852811790621300"
base=Path("/cache/runs")
methods=("pageentro","mean","max")
budgets=(5,10,40)
opts=dict(image=image,cpu=2,volumes={"/cache":volume},scaledown_window=2,retries=0)

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def lines(p):
    return [json.loads(x) for x in p.read_text(encoding="utf8").splitlines() if x.strip()]

def inputs(folder):
    src=folder/source
    meta=read(src/"manifest.json")
    old=lines(src/"combined_predictions.jsonl")
    ref=defaultdict(dict)
    for x in old:
        ref[x["task"],x["sample_index"]][x["method"]]=x
    assert len(old)==1200 and len(ref)==300 and len(meta["samples"])==15
    jobs=[]
    for task in sorted(meta["samples"]):
        rows={}
        for parent in (folder/meta["resume_id"],src):
            p=parent/"data"/(task+".jsonl")
            assert hashlib.sha256(p.read_bytes()).hexdigest()==read(parent/"manifest.json")["samples"][task]["sha256"]
            for item in lines(p):
                rows[item["_sample_index"]]=item
        assert len(rows)==20
        for i,item in sorted(rows.items()):
            group=ref[task,i]
            assert set(group)==set(methods+("full",))
            x=group["pageentro"]
            assert all(y["input_sha256"]==x["input_sha256"] and y["answers"]==item["answers"]
                       and y["budget"]==(1 if m=="full" else .2) for m,y in group.items())
            jobs.append((task,item,x["input_sha256"],sum(y["generated_tokens"] for y in group.values())))
    return meta["model"],jobs,old

@app.function(**opts,timeout=600,memory=8192)
def prepare():
    volume.reload()
    sys.path.insert(0,"/opt")
    import longbench_phase5 as lb
    from transformers import AutoTokenizer
    model,jobs,_=inputs(base)
    path=Path(model["snapshot"])
    assert model["model"]=="Qwen/Qwen2.5-7B-Instruct"
    for s in set(read(path/"model.safetensors.index.json")["weight_map"].values()):
        assert (path/s).stat().st_size>0
    adapter=lb.pe.HFAdapter(AutoTokenizer.from_pretrained(str(path),local_files_only=True))
    templates=read(Path("/opt/longbench_prompts.json"))
    for task,item,key,_ in jobs:
        ids,_,_=lb.prompt_ids(task,item,templates,adapter,8192)
        assert hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()==key
    print("PREFLIGHT_OK",len(jobs),flush=True)

def decode(pe,torch,model,cap,ids,P,masks,limit,eos):
    cache=pe._new_cache(model)
    device=next(model.parameters()).device
    for l,mask in enumerate(masks):
        b,g,n=mask.shape
        idx=mask.nonzero()[:,2].reshape(b,g,-1)
        tok=(idx[...,None]*16+torch.arange(16,device=device)).flatten(2)
        ix=tok[...,None].expand(-1,-1,-1,cap.D)
        cache.update(*(v[l].expand(b,-1,-1,-1).gather(2,ix) for v in (cap.K,cap.V)),l)
    length=cache.get_seq_length()
    inp=torch.full((b,1),ids[P],device=device,dtype=torch.long)
    seq=[[] for _ in range(b)]
    for j in range(limit):
        out=model(input_ids=inp,past_key_values=cache,use_cache=True,
                  position_ids=torch.tensor([[P+j]],device=device),
                  cache_position=torch.tensor([length+j],device=device))
        logits=out.logits[:,-1].float()
        if j==0: first=logits.cpu()
        inp=logits.argmax(-1,keepdim=True)
        for a,t in zip(seq,inp.flatten().tolist()):
            if not a or a[-1] not in eos: a.append(t)
        if all(a[-1] in eos for a in seq): break
    return seq,first

@app.function(**opts,gpu="H200",max_containers=2,memory=16384,timeout=3600)
def worker(w,pilot=False):
    volume.reload()
    sys.path.insert(0,"/opt")
    import torch,longbench_phase5 as lb
    pe=lb.pe
    rec,jobs,_=inputs(base)
    jobs=sorted(jobs,key=lambda j:-j[-1])
    jobs=jobs[:2] if pilot else jobs[w::2]
    root=base/"budget-phase11-reference-v2"/str(w)
    root.mkdir(parents=True,exist_ok=True)
    todo=[(i,j) for i,j in enumerate(jobs) if pilot or not (root/f"{i}.json").exists()]
    if not todo: return
    cfg=pe.Cfg(model=rec["model"],B=16,tau=.5,alpha=2.,n_sink=4,windows=(1,),pe_window=1,h2o=False,gen=True)
    model,adapter,hw=pe.load_hf(cfg,"bf16",rec["snapshot"])
    cap=pe.AttnCapture(model,windows=(1,),want_h2o=False,keep_kv=True)
    dev=next(model.parameters()).device
    templates=read(Path("/opt/longbench_prompts.json"))
    limits=read(Path("/opt/longbench_maxlen.json"))
    with torch.no_grad():
        for i,(task,item,key,_) in todo:
            ids,P,_=lb.prompt_ids(task,item,templates,adapter,8192)
            assert hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()==key
            cap.reset()
            cap.active=True
            model.model(input_ids=torch.tensor([ids],device=dev),use_cache=False)
            cap.active=False
            pages=[]
            for l in range(len(cap.layers)):
                A=pe._drop_last_key(cap.A[l][1])
                assert torch.isfinite(A).all()
                H,_=pe.sink_isolated_entropy(A,4,2.)
                weights=pe.group_softmax_weights(H,cap.r,.5)
                pages.append(torch.cat([pe.block_max(pe.pool_group(A,cap.r,"entropy",weights),16),
                    pe.block_max(pe.pool_group(A,cap.r,"mean"),16),pe.block_max(pe.pool_group(A,cap.r,"max"),16)]))
            eos=set(adapter.eos_ids)
            if task=="samsum" and adapter.encode("\n"): eos.add(adapter.encode("\n")[-1])
            rows=[]
            n=P//16
            for pct in budgets:
                k=max(1,pct*n//100)
                masks=[pe.stable_topk(p,k)[0].reshape(3,cap.H_KV,n) for p in pages]
                assert (torch.stack(masks).sum(-1)==k).all()
                if pilot:
                    seq,first=decode(pe,torch,model,cap,ids,P,masks,1,eos)
                for a,m in enumerate(methods):
                    selected=torch.stack([mask[a] for mask in masks])
                    tok,lg=pe.compressed_decode(model,cap,ids,P,selected,16,
                        min(8,limits[task]) if pilot else limits[task],eos)
                    if not tok or not torch.isfinite(lg).all() or tok[0]!=lg.argmax().item():
                        raise ValueError(f"Invalid reference logits {task} {pct} {m}")
                    if pilot:
                        sim=torch.cosine_similarity(first[a],lg,dim=0).item()
                        print("COMPARE",i,pct,m,"batch",seq[a][0],"reference",tok[0],"cosine",sim,flush=True)
                        again,check=pe.compressed_decode(model,cap,ids,P,selected,16,min(8,limits[task]),eos)
                        if again!=tok or not torch.cosine_similarity(check,lg,dim=0).item()>.999:
                            raise RuntimeError("Reference repeatability failed")
                        continue
                    pred=adapter.decode(tok)
                    rows.append(dict(task=task,sample_index=item["_sample_index"],input_sha256=key,
                        hardware=hw,model=rec["model"],method=m,budget=pct/100,actual_payload_fraction=k/n,
                        prediction=pred,generated_tokens=len(tok),score=lb.score(task,pred,item)))
            if pilot: continue
            tmp=root/f"{i}.tmp"
            tmp.write_text(json.dumps(rows))
            tmp.replace(root/f"{i}.json")
            if i%5==0 or i==149:
                volume.commit()
                print("BUDGET_PROGRESS",w,i+1,150,flush=True)
    cap.remove()
    if pilot: return True
    volume.commit()

def summarize(old,new):
    ref={(x["task"],x["sample_index"],x["input_sha256"]) for x in old}
    expected={(*key,m,p/100) for key in ref for m in methods for p in budgets}
    assert len(new)==2700 and expected=={(x["task"],x["sample_index"],x["input_sha256"],x["method"],x["budget"]) for x in new}
    scores=defaultdict(list)
    for x in old+new:
        scores[str(x["budget"])+" "+x["method"]].append(x["score"])
    assert all(len(v)==300 for v in scores.values())
    return {k:sum(v)/len(v) for k,v in sorted(scores.items())}

@app.function(**opts,timeout=300,memory=4096)
def finish():
    volume.reload()
    root=base/"budget-phase11-reference-v2"
    _,_,old=inputs(base)
    new=[x for w in range(2) for i in range(150) for x in read(root/str(w)/f"{i}.json")]
    result=summarize(old,new)
    (root/"combined_predictions.jsonl").write_text("".join(json.dumps(x)+"\n" for x in old+new))
    (root/"summary.json").write_text(json.dumps(dict(source=source,macro=result),indent=2))
    volume.commit()
    return result

@app.local_entrypoint()
def main(full: bool=False):
    prepare.remote()
    if not worker.with_options(timeout=180).remote(0,True):
        raise RuntimeError("Pilot incomplete")
    print("REFERENCE_PILOT_OK",flush=True)
    if not full: return
    calls=[worker.spawn(i) for i in range(2)]
    for c in calls: c.get()
    print("BUDGET_COMPLETE",finish.remote())

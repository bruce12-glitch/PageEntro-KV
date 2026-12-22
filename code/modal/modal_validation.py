"""Matched follow-up experiments."""
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parent
app=modal.App("page-entrokv-validation")
volume=modal.Volume.from_name("page-entrokv-experiments",create_if_missing=False)
image=(modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch==2.8.0","transformers==4.57.3","accelerate==1.12.0",
                    "rouge==1.0.1","fuzzywuzzy==0.18.0","jieba==0.42.1")
       .env({"HF_HOME":"/cache/hf","PYTHONUNBUFFERED":"1"}))
for name in ("page_entrokv_phase1.py","longbench_phase5.py","longbench_official_metrics.py",
             "longbench_prompts.json","longbench_maxlen.json","longbench_LICENSE.txt"):
    image=image.add_local_file(HERE/name,"/opt/"+name)
import json, hashlib, sys, time
from collections import defaultdict
for name in ("baseline_phase8.py","mechanism_phase7.py","page_entrokv_ablation.py"):
    image=image.add_local_file(HERE/name,"/opt/"+name)
base=Path("/cache/runs")
opts=dict(image=image,volumes={"/cache":volume},retries=0,scaledown_window=2)
tasks=("qasper","hotpotqa","multifieldqa_en","passage_retrieval_en","trec","lcc")
def read(p): return json.loads(p.read_text())
def masks(pe,torch,cap,P,k):
    groups=defaultdict(list)
    for layer in range(len(cap.layers)):
        a=cap.A[layer]
        for w in (1,32):
            x=pe._drop_last_key(a[w])
            assert torch.isfinite(x).all()
            h=pe.sink_isolated_entropy(x,4,2.)[0]
            for m in ("entropy","mean"):
                weights=pe.group_softmax_weights(h,cap.r,.5) if m=="entropy" else None
                v=pe.block_max(pe.pool_group(x,cap.r,m,weights),16)
                for tail in (0,2):
                    scores=v.clone()
                    if tail: scores[:,-tail:]=float("inf")
                    keep=pe.stable_topk(scores,k)[0]
                    assert (keep.sum(-1)==k).all()
                    if tail: assert keep[:,-tail:].all()
                    groups[f"{m}_w{w}_tail{tail}"].append(keep.repeat_interleave(16,-1).cpu())
    return {m:torch.stack(v) for m,v in groups.items()}

@app.function(**opts,timeout=1200,memory=8192)
def prepare(label,n):
    import os,random,zipfile
    volume.reload()
    sys.path.insert(0,"/opt")
    from huggingface_hub import hf_hub_download,snapshot_download
    from transformers import AutoTokenizer,AutoConfig
    import longbench_phase5 as lb
    meta=read(base/"longbench-phase5-1797852811790621300"/"manifest.json")
    archive=hf_hub_download("zai-org/LongBench","data.zip",repo_type="dataset",revision=meta["dataset_revision"],local_files_only=True)
    rec=meta["model"]
    if label=="llama":
        name="meta-llama/Llama-3.1-8B-Instruct"
        from huggingface_hub import constants
        constants.HF_HUB_OFFLINE=False
        path=snapshot_download(name,token=os.environ["HF_TOKEN"],allow_patterns=["*.json","*.safetensors","*.jinja"],ignore_patterns=["original/*"])
        rec=dict(model=name,snapshot=path,revision=Path(path).name)
    path=Path(rec["snapshot"])
    for shard in set(read(path/"model.safetensors.index.json")["weight_map"].values()):
        assert (path/shard).stat().st_size>0
    assert AutoConfig.from_pretrained(str(path)).max_position_embeddings>=8705
    adapter=lb.pe.HFAdapter(AutoTokenizer.from_pretrained(str(path)))
    rows=[]
    with zipfile.ZipFile(archive) as z:
        for task in tasks:
            data=[json.loads(s) for s in z.read(next(x for x in z.namelist() if x.endswith("/"+task+".jsonl") or x==task+".jsonl")).splitlines() if s.strip()]
            pilot=read(base/"followup-v1-qwen-2-a09a3545"/"plan.json")
            excluded={x["index"] for x in pilot["rows"] if x["task"]==task}
            indices=sorted(set(range(len(data)))-set(meta["samples"][task]["indices"])-excluded)
            random.Random("independent-validation-v1-"+task).shuffle(indices)
            selected=[]
            for idx in indices:
                item=data[idx]
                ids,P,_=lb.prompt_ids(task,item,read(Path("/opt/longbench_prompts.json")),adapter,8192)
                if P<960 or not item.get("answers"): continue
                selected.append(dict(task=task,index=idx,ids=ids,answers=item["answers"],all_classes=item.get("all_classes")))
                if len(selected)==n: break
            assert len(selected)==n,task
            for i,x in enumerate(selected): x["split"]="validation"
            rows.extend(selected)
    rows.sort(key=lambda x:x["split"])
    root=base/f"validation-v1-{label}-{n}-{rec['revision'][:8]}"
    root.mkdir(exist_ok=True)
    plan=dict(model=rec,rows=rows,revision=meta["dataset_revision"])
    if (root/"plan.json").exists(): assert read(root/"plan.json")==plan
    else: (root/"plan.json").write_text(json.dumps(plan))
    volume.commit()
    pending=[i for i in range(len(rows)) if not (root/f"{i}.json").exists()]
    print("CPU_READY",root,len(pending),flush=True)
    return str(root),pending

@app.function(**opts,gpu="H200",memory=16384,timeout=1800,max_containers=2)
def run(path,indices,seconds):
    start=time.monotonic()
    volume.reload()
    sys.path.insert(0,"/opt")
    import torch,baseline_phase8 as bb
    pe,lb=bb.pe,bb.lb
    root=Path(path)
    plan=read(root/"plan.json")
    rec=plan["model"]
    model,adapter,hw=pe.load_hf(pe.Cfg(model=rec["model"]),"bf16",rec["snapshot"])
    assert all(p.is_cuda for p in model.parameters())
    cap=pe.AttnCapture(model,windows=(1,32,33),keep_kv=True)
    limits=read(Path("/opt/longbench_maxlen.json"))
    eos=set(adapter.eos_ids)
    stop=model.generation_config.eos_token_id
    if stop is not None: eos.update(stop if isinstance(stop,list) else [stop])
    with torch.no_grad():
        for j,i in enumerate(indices):
            x=plan["rows"][i]
            ids=x["ids"]; P=len(ids)-1
            task=x["task"]
            cap.reset();cap.active=True
            model.model(input_ids=torch.tensor([ids],device="cuda"),use_cache=False)
            cap.active=False
            results=[]
            def record(method,pct,tokens):
                pred=adapter.decode(tokens)
                results.append(dict(method=method,pct=pct,prediction=pred,score=lb.score(task,pred,x)))
            def decode(mask):
                return pe.compressed_decode(model,cap,ids,P,mask,1,limits[task],eos)[0]
            record("full",100,decode(None))
            for pct in (5,20):
                k=P//16*pct//100
                policies=bb.policies(cap,P,k)
                variants=masks(pe,torch,cap,P,k)
                assert torch.equal(variants["entropy_w1_tail0"],torch.stack(policies["pageentro"]))
                if j==0 and model.config.model_type=="qwen2":
                    print("CHECK",bb.check_decoder(model,cap,ids,P,policies["pageentro"],eos),flush=True)
                variants["snapkv_gqa"]=torch.stack(policies["snapkv_gqa"])
                for name in ("entropy_w1_tail0","entropy_w32_tail0","mean_w32_tail0","snapkv_gqa"):
                    mask=variants[name]
                    if time.monotonic()-start>seconds-25: return "TIME_LIMIT"
                    record(name,pct,decode(mask))
                if model.config.model_type=="qwen2":
                    if time.monotonic()-start>seconds-25: return "TIME_LIMIT"
                    record("ada_snapkv_gqa",pct,bb.ragged_decode(model,cap,ids,P,policies["ada_snapkv_gqa"],limits[task],eos)[0])
            tmp=root/f"{i}.tmp"
            tmp.write_text(json.dumps(dict(task=task,index=x["index"],split=x["split"],hardware=hw,P=P,results=results)))
            tmp.replace(root/f"{i}.json")
            volume.commit()
            print("SAVED",i,task,x["split"],j+1,len(indices),flush=True)
            if time.monotonic()-start>seconds-25: return "TIME_LIMIT"
    return "DONE"

@app.function(**opts,timeout=180)
def report(path):
    volume.reload()
    root=Path(path)
    rows=read(root/"plan.json")["rows"]
    scores=defaultdict(list)
    for i,x in enumerate(rows):
        if not (root/f"{i}.json").exists(): return "PARTIAL: rerun only if credit permits"
        data=read(root/f"{i}.json")
        assert data["index"]==x["index"] and data["task"]==x["task"]
        for y in data["results"]:
            scores[f"{x['split']} {y['pct']} {y['method']}"].append(y["score"])
    result={k:dict(n=len(v),score=sum(v)/len(v)) for k,v in scores.items()}
    (root/"summary.json").write_text(json.dumps(result,indent=2))
    volume.commit()
    return result

@app.local_entrypoint()
def main(model:str="qwen",samples:int=2,gpu_seconds:int=0,workers:int=1,prompt_token:bool=False):
    assert model in ("qwen","llama") and 1<=samples<=10 and workers in (1,2)
    assert gpu_seconds==0 or 90*workers<=gpu_seconds<=1800*workers
    fn=prepare
    if model=="llama":
        if prompt_token:
            import getpass, warnings
            with warnings.catch_warnings():
                warnings.simplefilter("error",getpass.GetPassWarning)
                token=getpass.getpass("Hugging Face token (hidden): ").strip()
            if not token:
                raise ValueError("Missing Hugging Face token")
            secret=modal.Secret.from_dict({"HF_TOKEN":token})
        else:
            secret=modal.Secret.from_name("huggingface-secret")
        fn=prepare.with_options(secrets=[secret])
    path,pending=fn.remote(model,samples)
    if pending and not gpu_seconds: return
    if pending:
        limit=gpu_seconds//workers
        calls=[run.with_options(timeout=limit).spawn(path,pending[i::workers],limit) for i in range(min(workers,len(pending)))]
        for call in calls: print(call.get())
    print("FOLLOWUP",report.remote(path))

"""Phase 10: batched Transformers measurements, no vLLM or serving claims."""
import json
import time
from pathlib import Path
import modal

app=modal.App("page-entrokv-scaling")
vol=modal.Volume.from_name("page-entrokv-experiments",create_if_missing=False)
image=(modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch==2.8.0","transformers==4.57.3","accelerate==1.12.0")
       .env({"HF_HOME":"/cache/hf","HF_HUB_OFFLINE":"1","PYTHONUNBUFFERED":"1"})
       .add_local_file(Path(__file__).resolve().with_name("page_entrokv_phase1.py"),"/opt/page_entrokv_phase1.py"))
source=Path("/cache/runs/parallel-phase1-1797850200652620900")
contexts=(16384,32160)
batches=(1,2,4)
checkpoints=(64,128,256,512)


@app.function(image=image,cpu=2,memory=4096,timeout=180,retries=0,volumes={"/cache":vol})
def prepare(run):
    import hashlib,sys,random
    sys.path.insert(0,"/opt")
    import page_entrokv_phase1 as pe
    from transformers import AutoConfig,AutoTokenizer
    meta=json.loads((source/"manifest.json").read_text())
    rec=meta["models"]["qwen7b"]
    path=Path(rec["snapshot"])
    assert rec["model"]=="Qwen/Qwen2.5-7B-Instruct"
    shards=json.loads((path/"model.safetensors.index.json").read_text())["weight_map"]
    assert all((path/s).stat().st_size>0 for s in set(shards.values()))
    cfg=AutoConfig.from_pretrained(str(path),local_files_only=True)
    assert max(contexts)+513<=cfg.max_position_embeddings and not cfg.use_sliding_window
    hay=source/"haystack.txt"
    assert hashlib.sha256(hay.read_bytes()).hexdigest()==meta["haystack_sha256"]
    adapter=pe.HFAdapter(AutoTokenizer.from_pretrained(str(path),local_files_only=True))
    src=pe.HaystackSource(str(hay))
    root=Path("/cache/runs")/run
    root.mkdir(exist_ok=False)
    for T in contexts:
        ids=[pe.build_prompt(adapter,src,random.Random(42+i),T,.5,16).ids for i in range(max(batches))]
        assert all(len(row)==T+1 for row in ids)
        (root/f"{T}.json").write_text(json.dumps(ids))
    (root/"manifest.json").write_text(json.dumps(dict(model=rec,contexts=contexts,seed=42,
        source=str(source),batches=batches,repeats=3,decode_steps=checkpoints,block=16,budget=.2,
        protocol="Native full prefill incl final query. Compress prior P, keep query, then fixed-length greedy decode ignoring EOS.")))
    vol.commit()
    print("SYSTEMS_PREFLIGHT_OK",run,flush=True)
    return str(path)


@app.function(image=image,gpu="H200",cpu=2,memory=16384,timeout=900,retries=0,
              max_containers=2,scaledown_window=2,volumes={"/cache":vol})
def measure(run,snapshot,T):
    import sys,gc,statistics,torch,transformers
    sys.path.insert(0,"/opt")
    import page_entrokv_phase1 as pe
    vol.reload()
    root=Path("/cache/runs")/run
    root=root/str(T)
    root.mkdir(exist_ok=False)
    model,_,hw=pe.load_hf(pe.Cfg(model="Qwen/Qwen2.5-7B-Instruct"),"bf16",snapshot)
    assert all(p.is_cuda for p in model.parameters())
    cuda=torch.cuda
    def now():
        cuda.synchronize()
        return time.perf_counter()

    class BatchCapture(pe.AttnCapture):
        def _mk(self,l):
            def hook(module,args,kwargs):
                if not self.active: return
                hs=args[0] if args else kwargs["hidden_states"]
                cos,sin=kwargs["position_embeddings"]
                # Run the Phase 9 scoring hook independently for each sequence.
                parts=[]
                for i in range(hs.shape[0]):
                    j=0 if cos.shape[0]==1 else i
                    self._capture(l,module,hs[i:i+1],cos[j:j+1],sin[j:j+1])
                    parts.append(self.A[l][1])
                self.A[l]={1:torch.cat(parts,dim=0)}
            return hook

    def compact(cache,cap,P):
        K=P//16//5
        for i,layer in enumerate(cache.layers):
            A=pe._drop_last_key(cap.A[i][1])
            if not torch.isfinite(A).all(): raise ValueError("Nonfinite attention")
            H,_=pe.sink_isolated_entropy(A,4,2.)
            v=pe.pool_group(A,cap.r,"entropy",pe.group_softmax_weights(H,cap.r,.5))
            mask,_=pe.stable_topk(pe.block_max(v,16),K)
            batch=layer.keys.shape[0]
            pages=mask.nonzero()[:,1].view(batch*cap.H_KV,K)
            idx=(pages[:,:,None]*16+torch.arange(16,device=A.device)).flatten(1)
            idx=torch.cat((idx,idx.new_full((batch*cap.H_KV,1),P)),dim=1)
            ix=idx.view(batch,cap.H_KV,-1,1).expand(-1,-1,-1,cap.D)
            layer.keys=layer.keys.gather(2,ix)
            layer.values=layer.values.gather(2,ix)
        assert cache.get_seq_length()==K*16+1

    @torch.inference_mode()
    def trial(ids,method,rep,steps):
        gc.collect()
        P=ids.shape[1]-1
        cap=BatchCapture(model,windows=(1,),keep_kv=False) if method=="pageentro" else None
        if cap: cap.active=True
        cuda.synchronize()
        base=cuda.memory_allocated()
        cuda.reset_peak_memory_stats()
        start=now()
        try:
            out=model(input_ids=ids,use_cache=True,logits_to_keep=1)
        finally:
            if cap: cap.remove()
        cache=out.past_key_values
        token=out.logits[:,-1].argmax(-1,keepdim=True)
        del out
        first=now()
        if cap:
            compact(cache,cap,P)
            cap.reset()
        ready=now()
        live=cuda.memory_allocated()
        peak=cuda.max_memory_allocated()
        def kvbytes():
            return sum(t.untyped_storage().nbytes() for layer in cache.layers for t in (layer.keys,layer.values))
        kv=kvbytes()
        length=cache.get_seq_length()
        assert length==(P+1 if cap is None else P//16//5*16+1)
        first_id=token.flatten().tolist()
        metrics=[]
        cuda.reset_peak_memory_stats()
        start_dec=now()
        for j in range(steps):
            out=model(input_ids=token,past_key_values=cache,use_cache=True,
                      position_ids=torch.tensor([[P+1+j]],device=ids.device),
                      cache_position=torch.tensor([length+j],device=ids.device),logits_to_keep=1)
            token=out.logits[:,-1].argmax(-1,keepdim=True)
            del out
            if j+1 in checkpoints:
                elapsed=now()-start_dec
                metrics.append(dict(context=P,batch=len(ids),steps=j+1,method=method,rep=rep,
                    kv_mib=kv/2**20,live_gib=live/2**30,peak_gib=max(peak,cuda.max_memory_allocated())/2**30,
                    first_token_ms=(first-start)*1000,selection_copy_ms=(ready-first)*1000,
                    ready_ms=(ready-start)*1000,decode_ms_per_token=elapsed*1000/(j+1),
                    decode_tps=len(ids)*(j+1)/elapsed,total_ms=(ready-start+elapsed)*1000))
        assert cache.get_seq_length()==length+steps
        return first_id,metrics

    rows=[]
    summary=[]
    methods=("full","pageentro")
    inputs=json.loads((root.parent/f"{T}.json").read_text())
    for b in batches:
        ids=torch.tensor(inputs[:b],device="cuda")
        for m in methods: trial(ids,m,-1,4)
        for rep in range(3):
            pair=[trial(ids,m,rep,512) for m in (methods if rep%2==0 else methods[::-1])]
            assert pair[0][0]==pair[1][0]
            for _,metrics in pair: rows.extend(metrics)
            (root/"trials.json").write_text(json.dumps(rows,indent=2))
            vol.commit()
            print("SCALING_PAIR_DONE",T,b,rep,flush=True)
        for step in checkpoints:
            for m in methods:
                xs=[x for x in rows if x["batch"]==b and x["method"]==m and x["steps"]==step]
                assert len(xs)==3
                med={k:statistics.median(x[k] for x in xs) for k in xs[0] if k not in ("method","rep")}
                summary.append(dict(method=m,**med))
        result=dict(context=T,hardware=hw,torch=torch.__version__,transformers=transformers.__version__,
                    measurements=len(rows),medians=summary,complete=len(rows)==72)
        (root/"scaling_summary.json").write_text(json.dumps(result,indent=2))
        vol.commit()
        print("SCALING_BATCH",T,b,json.dumps(summary[-8:]),flush=True)
    return result


@app.local_entrypoint()
def main():
    run=f"scaling-phase10-{time.time_ns()}"
    print("RUN_ID",run,flush=True)
    snapshot=prepare.remote(run)
    calls=[measure.spawn(run,snapshot,T) for T in contexts]
    results=[]
    for T,call in zip(contexts,calls):
        try: results.append(call.get())
        except Exception as exc: results.append(dict(context=T,complete=False,error=str(exc)))
    print("SCALING_RESULTS",json.dumps(results),flush=True)
    if not all(x["complete"] for x in results): raise RuntimeError("Incomplete scaling run")


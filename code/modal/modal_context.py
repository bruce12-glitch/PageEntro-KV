"""Bounded parallel 16k–128k needle experiment using cached Qwen 7B."""
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parent
app=modal.App("page-entrokv-context-phase6")
volume=modal.Volume.from_name("page-entrokv-experiments",create_if_missing=False)
image=(modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch==2.8.0","transformers==4.57.3","accelerate==1.12.0")
       .env({"HF_HOME":"/cache/hf","HF_HUB_OFFLINE":"1","PYTHONUNBUFFERED":"1"})
       .add_local_file(HERE/"page_entrokv_phase1.py","/opt/page_entrokv_phase1.py")
       .add_local_file(HERE/"needle_phase6.py","/opt/needle_phase6.py"))

# All contexts leave room for the first decode query and generated tokens.
JOBS=(("native-16k-32k","16384,32736",False),
      ("yarn-64k","65536",True),
      ("yarn-128k","131040",True))


@app.function(image=image,cpu=2,memory=4096,timeout=180,retries=0,scaledown_window=2,volumes={"/cache":volume})
def prepare(source_id,run_id):
    import hashlib
    import json
    import re
    import sys
    from transformers import AutoTokenizer
    sys.path.insert(0,"/opt")
    from needle_phase6 import configured_model
    volume.reload()
    if not re.fullmatch(r"parallel-phase1-\d+",source_id):
        raise ValueError("Expected a successful cache/real-text manifest")
    source=Path("/cache/runs")/source_id
    manifest=json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    haystack=source/"haystack.txt"
    assert hashlib.sha256(haystack.read_bytes()).hexdigest()==manifest["haystack_sha256"]
    record=manifest["models"]["qwen7b"]
    assert record["model"]=="Qwen/Qwen2.5-7B-Instruct"
    snapshot=Path(record["snapshot"])
    index=snapshot/"model.safetensors.index.json"
    shards=set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    assert all((snapshot/s).is_file() and (snapshot/s).stat().st_size>0 for s in shards)
    AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True)
    for label,ctx,yarn in JOBS:
        cfg=configured_model(str(snapshot),yarn)
        assert max(map(int,ctx.split(",")))+17<=cfg.max_position_embeddings
        print("CONTEXT_CPU_PREFLIGHT_OK",label,ctx,cfg.rope_scaling,flush=True)
    root=Path("/cache/runs")/run_id
    root.mkdir(parents=True,exist_ok=False)
    (root/"manifest.json").write_text(json.dumps(dict(source_id=source_id,model=record,
        dataset_revision=manifest["dataset_revision"],haystack_sha256=manifest["haystack_sha256"],
        jobs=JOBS,depths=[0,.25,.5,.75,1],seeds=[0,1],budget=.2,page_size=16,
        tau=.5,alpha=2,methods=["full","pageentro","mean","max","streaming"],
        gpu="H200",timeout_seconds_per_worker=900),indent=2),encoding="utf-8")
    volume.commit()
    return str(snapshot),str(haystack)


@app.function(image=image,gpu="H200",cpu=2,memory=16384,timeout=900,retries=0,
              max_containers=3,scaledown_window=2,volumes={"/cache":volume})
def worker(job,run_id,snapshot,haystack):
    import json
    import subprocess
    import time
    volume.reload()
    label,contexts,yarn=job
    out=Path("/cache/runs")/run_id/label
    out.mkdir(parents=True,exist_ok=False)
    cmd=["python","/opt/needle_phase6.py","--snapshot",snapshot,"--haystack",haystack,
         "--contexts",contexts,"--out",str(out)]
    if yarn: cmd.append("--yarn")
    (out/"command.json").write_text(json.dumps(cmd,indent=2),encoding="utf-8")
    start=time.monotonic()
    result=dict(worker=label,status="incomplete",path=str(out))
    try:
        subprocess.run(cmd,check=True,timeout=810)
        s=json.loads((out/"context_summary.json").read_text(encoding="utf-8"))
        result.update(status="completed" if s["completed_prompts"]==s["expected_prompts"] else "partial",**s)
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
        result["error"]=str(exc)
    finally:
        result["seconds"]=round(time.monotonic()-start,2)
        (out/"worker_status.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        volume.commit()
    print("CONTEXT_WORKER_RESULT",json.dumps(result),flush=True)
    return result


@app.local_entrypoint()
def main(source_id:str="parallel-phase1-1797850200652620900"):
    import json
    import time
    run_id=f"context-phase6-{time.time_ns()}"
    print("RUN_ID",run_id,flush=True)
    snapshot,haystack=prepare.remote(source_id,run_id)
    calls=[worker.spawn(job,run_id,snapshot,haystack) for job in JOBS]
    results=[]
    for job,call in zip(JOBS,calls):
        try: results.append(call.get())
        except Exception as exc: results.append(dict(worker=job[0],status="failed",error=str(exc)))
    print("CONTEXT_RESULTS",json.dumps(dict(run_id=run_id,workers=results)),flush=True)

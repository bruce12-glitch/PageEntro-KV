"""Run paired compression/entropy/page-pooling ablations on two L40S GPUs."""
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent
app = modal.App("page-entrokv-ablation")
volume = modal.Volume.from_name("page-entrokv-experiments", create_if_missing=False)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "transformers==4.57.3", "accelerate==1.12.0")
    .env({"HF_HOME":"/cache/hf", "HF_HUB_OFFLINE":"1", "PYTHONUNBUFFERED":"1"})
    .add_local_file(HERE/"page_entrokv_phase1.py", "/opt/page_entrokv_phase1.py")
    .add_local_file(HERE/"page_entrokv_ablation.py", "/opt/page_entrokv_ablation.py")
)


@app.function(image=image, cpu=2, memory=4096, timeout=180, retries=0,
              volumes={"/cache":volume}, scaledown_window=2)
def prepare(source_id, run_id, hard=False):
    import hashlib
    import json
    import re
    from transformers import AutoTokenizer, AutoConfig
    if not re.fullmatch(r"parallel-phase1-\d+", source_id):
        raise ValueError("Expected a successful Phase-1 run ID")
    source = Path("/cache/runs")/source_id
    manifest = json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    haystack = source/"haystack.txt"
    assert hashlib.sha256(haystack.read_bytes()).hexdigest() == manifest["haystack_sha256"]
    jobs = []
    for label, model in manifest["models"].items():
        path = Path(model["snapshot"])
        index = path/"model.safetensors.index.json"
        shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        if not all((path/s).is_file() and (path/s).stat().st_size>0 for s in shards):
            raise FileNotFoundError(f"Incomplete model snapshot {path}")
        cfg = AutoConfig.from_pretrained(str(path), local_files_only=True)
        AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        contexts = ([16384,32736] if label=="qwen15b-long" else [8192,16384,32736]) if hard else [4096,8192]
        if max(contexts)+(25 if hard else 17)>cfg.max_position_embeddings:
            raise ValueError(f"Context limit exceeded for {label}")
        jobs.append(dict(label=label, contexts=contexts, **model))
        print("CPU_PREFLIGHT_OK", label, flush=True)
    if len(jobs)!=2:
        raise ValueError("Expected exactly two cached models")
    root = Path("/cache/runs")/run_id
    root.mkdir(parents=True, exist_ok=False)
    (root/"manifest.json").write_text(json.dumps(dict(source_id=source_id, source_manifest=manifest, jobs=jobs,
        hard=hard, depths=[.25,.75] if hard else [.25,.5,.75], seeds=[5,6] if hard else [2,3,4],
        budgets=[.02,.05,.1,.2] if hard else [.1,.2,.3,.5]), indent=2), encoding="utf-8")
    volume.commit()
    return jobs, str(haystack)


@app.function(image=image, gpu="L40S", cpu=2, memory=16384, timeout=900,
              retries=0, max_containers=2, scaledown_window=2, volumes={"/cache":volume})
def worker(job, haystack, run_id, hard=False):
    import json
    import subprocess
    import time
    volume.reload()
    out = Path("/cache/runs")/run_id/job["label"]
    out.mkdir(parents=True, exist_ok=False)
    cmd = ["python", "/opt/page_entrokv_ablation.py", "--model",job["model"], "--model-path",job["snapshot"],
           "--haystack-file",haystack,"--out",str(out),"--contexts",",".join(map(str,job["contexts"])),"--seeds","5,6" if hard else "2,3,4"]
    if hard:
        cmd.append("--hard")
    expected=len(job["contexts"])*(8 if hard else 9)
    (out/"command.json").write_text(json.dumps(cmd, indent=2),encoding="utf-8")
    start = time.monotonic()
    result = dict(worker=job["label"], path=str(out), status="incomplete")
    try:
        subprocess.run(cmd, check=True, timeout=810)
        s = json.loads((out/"ablation_summary.json").read_text(encoding="utf-8"))
        result.update(status="completed" if s["completed_prompts"]==expected and s["records"]==expected*25 else "partial",
                      prompts=s["completed_prompts"], records=s["records"], excluded=s["excluded"], scores=s["scores"])
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        result["error"] = str(exc)
    finally:
        result["seconds"] = time.monotonic()-start
        (out/"worker_status.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        volume.commit()
    print("ABLATION_WORKER_RESULT", json.dumps(result), flush=True)
    return result


@app.local_entrypoint()
def main(source_id: str="parallel-phase1-1797850200652620900", hard: bool=False):
    import json
    import time
    run_id=f"{'hard-phase4' if hard else 'ablation-phase3'}-{time.time_ns()}"
    print("RUN_ID",run_id,flush=True)
    jobs, haystack=prepare.remote(source_id,run_id,hard)
    calls=[worker.spawn(j,haystack,run_id,hard) for j in jobs]
    results=[]
    for job,call in zip(jobs,calls):
        try:
            results.append(call.get())
        except Exception as exc:
            results.append(dict(worker=job["label"],status="failed",error=str(exc)))
    print("ABLATION_RESULTS",json.dumps(dict(run_id=run_id,workers=results)),flush=True)

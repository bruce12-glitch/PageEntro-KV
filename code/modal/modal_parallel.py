"""Bounded parallel Phase-1 calibration; real-text haystack and cached weights."""
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent
app = modal.App("page-entrokv-parallel-phase1")
volume = modal.Volume.from_name("page-entrokv-experiments", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "transformers==4.57.3", "accelerate==1.12.0")
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_file(HERE / "page_entrokv_phase1.py", "/opt/page_entrokv_phase1.py")
)
JOBS = (
    ("qwen15b-long", "Qwen/Qwen2.5-1.5B-Instruct", "8192,16384"),
    ("qwen7b", "Qwen/Qwen2.5-7B-Instruct", "4096,8192"),
)


@app.function(image=image, cpu=2, memory=4096, timeout=900, retries=0,
              volumes={"/cache": volume}, scaledown_window=2, max_containers=1)
def prepare(jobs, run_id, reuse_id=""):
    import hashlib
    import json
    import zipfile
    import re
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoConfig, AutoTokenizer

    root = Path("/cache/runs") / run_id
    root.mkdir(parents=True, exist_ok=False)
    haystack = root / "haystack.txt"
    previous = None
    if reuse_id:
        if not re.fullmatch(r"parallel-phase1-\d+", reuse_id):
            raise ValueError("Invalid prior run ID")
        source = Path("/cache/runs") / reuse_id
        previous = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        data = (source / "haystack.txt").read_bytes()
        if hashlib.sha256(data).hexdigest() != previous["haystack_sha256"]:
            raise ValueError("Previous haystack hash mismatch")
        haystack.write_bytes(data)
        dataset_revision = previous["dataset_revision"]
    else:
        archive = hf_hub_download(repo_id="zai-org/LongBench", repo_type="dataset", filename="data.zip")
        with zipfile.ZipFile(archive) as z:
            member = next(n for n in z.namelist() if n.rsplit("/", 1)[-1] == "gov_report.jsonl")
            with z.open(member) as stream:
                texts = [json.loads(line)["context"] for _, line in zip(range(12), stream)]
        haystack.write_text("\n\n".join(texts), encoding="utf-8")
        dataset_revision = Path(archive).parent.name
    models = {}
    for label, model, _ in jobs:
        # CPU caches the weights before GPU allocation. Keep only HF safetensors
        # and tokenizer/config files; no duplicate PyTorch .bin downloads.
        if previous:
            record = previous["models"][label]
            if record["model"] != model:
                raise ValueError(f"Cached model mismatch for {label}")
            local = snapshot_download(model, revision=record["revision"], local_files_only=True)
        else:
            local = snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        # Validate the exact path that the GPU loader will use, without loading
        # tens of GB of weights into CPU RAM or allocating a GPU.
        snapshot = Path(local)
        index = snapshot / "model.safetensors.index.json"
        shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        if not all((snapshot / shard).is_file() and (snapshot / shard).stat().st_size > 0 for shard in shards):
            raise FileNotFoundError(f"Incomplete cached weights: {snapshot}")
        AutoConfig.from_pretrained(local, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
        assert tokenizer.encode("Page-EntroKV", add_special_tokens=False)
        models[label] = {"model": model, "revision": snapshot.name, "snapshot": str(snapshot)}
        print("CPU_PREFLIGHT_OK", label, snapshot.name, "shards", len(shards), flush=True)
    manifest = {"models": models, "haystack_source": "zai-org/LongBench:gov_report:first12",
                "dataset_revision": dataset_revision, "reused_from": reuse_id or None,
                "haystack_sha256": hashlib.sha256(haystack.read_bytes()).hexdigest(), "jobs": jobs}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    volume.commit()
    print("PREPARED", run_id, json.dumps(manifest), flush=True)
    return str(haystack), models


@app.function(image=image, gpu="L40S", cpu=2, memory=16384,
              timeout=1200, retries=0, max_containers=2, scaledown_window=2,
              volumes={"/cache": volume})
def worker(job, run_id, haystack, snapshot):
    import json
    import os
    import subprocess
    import time

    label, model, contexts = job
    volume.reload()
    out = Path("/cache/runs") / run_id / label
    out.mkdir(parents=True, exist_ok=False)
    # 2 contexts x 5 depths x 2 seeds = 20 prompts per GPU. The harness
    # performs a single capture per prompt and reuses it for all five decodes.
    cmd = ["python", "/opt/page_entrokv_phase1.py", "run", "--model", model, "--model-path", snapshot,
           "--contexts", contexts, "--depths", "0,0.25,0.5,0.75,1", "--seeds", "0,1",
           "--budget", "0.2", "--block", "16", "--tau", "0.5", "--alpha", "2",
           "--dtype", "bf16", "--no_h2o", "--max_new", "16", "--haystack_file", haystack,
           "--out", str(out)]
    (out / "command.json").write_text(json.dumps(cmd, indent=2), encoding="utf-8")
    started = time.monotonic()
    meta = {"worker": label, "path": str(out), "status": "incomplete"}
    try:
        subprocess.run(cmd, check=True, timeout=1110, env={**os.environ, "HF_HUB_OFFLINE": "1"})
        summary = json.loads((out / "gate_summary.json").read_text(encoding="utf-8"))
        meta.update(status="completed", prompts=summary["n_prompts"], expected_prompts=20,
                    excluded=summary.get("excluded_prompts"), criteria=summary["criteria"],
                    verdict=summary["verdict"])
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        meta.update(error=str(exc))
    finally:
        meta["seconds"] = time.monotonic() - started
        (out / "worker_status.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        volume.commit()
    print("WORKER_RESULT", json.dumps(meta), flush=True)
    return meta


@app.local_entrypoint()
def main(reuse_id: str = ""):
    import json
    import time
    run_id = f"parallel-phase1-{time.time_ns()}"
    print("RUN_ID", run_id, flush=True)
    haystack, models = prepare.remote(JOBS, run_id, reuse_id)
    # Submit BOTH workers before waiting on either. Each handles its own model
    # with separate files and no automatic retries.
    calls = [worker.spawn(job, run_id, haystack, models[job[0]]["snapshot"]) for job in JOBS]
    results = []
    for job, call in zip(JOBS, calls):
        try:
            results.append(call.get())
        except Exception as exc:
            results.append({"worker": job[0], "status": "failed", "error": str(exc)})
    print("PARALLEL_RESULTS", json.dumps({"run_id": run_id, "workers": results}), flush=True)

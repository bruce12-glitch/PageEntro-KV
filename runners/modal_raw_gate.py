import os
import subprocess
import time
import modal

app = modal.App("page-entrokv-raw-gate")
vol = modal.Volume.from_name("page-entrokv-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.49.0",
        "accelerate>=1.0.0",
        "datasets==2.21.0",
        "huggingface_hub<1.0",
        "fuzzywuzzy",
        "python-Levenshtein",
        "rouge",
        "pandas",
    )
    .env({
        "HF_HOME": "/vol/hf_cache",
        "HF_DATASETS_CACHE": "/vol/hf_cache/datasets",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["__pycache__", "*.pyc", "*.bak"])
    .add_local_dir("runners", remote_path="/root/repo/runners", ignore=["__pycache__", "*.pyc", "*.bak"])
)

# Heaviest decode tasks first so round-robin sharding balances runtime across workers
TASK_WEIGHT = {
    "gov_report": 512, "qmsum": 512, "multi_news": 512,
    "narrativeqa": 128, "qasper": 128, "samsum": 128,
    "multifieldqa_en": 64, "trec": 64, "lcc": 64, "repobench-p": 64,
    "hotpotqa": 32, "2wikimqa": 32, "musique": 32,
    "triviaqa": 32, "passage_count": 32, "passage_retrieval_en": 32,
}

def _run_packed(
    model: str,
    tasks: str,
    methods: str,
    budgets: str,
    w_obs: int,
    max_input_tokens: int,
    max_samples: int,
    out_name: str,
    workers: int,
):
    os.makedirs("/vol/results", exist_ok=True)
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    task_list.sort(key=lambda t: TASK_WEIGHT.get(t, 64), reverse=True)

    num_workers = max(1, min(workers, len(task_list)))
    shards = [[] for _ in range(num_workers)]
    for i, t in enumerate(task_list):
        shards[i % num_workers].append(t)

    base = out_name.removesuffix(".jsonl")
    shard_paths = []
    procs = []
    t_start = time.perf_counter()

    try:
        for i, shard_tasks in enumerate(shards):
            shard_out = f"/vol/results/{base}_w{i}.jsonl"
            shard_paths.append(shard_out)
            cmd = [
                "python", "runners/run_longbench.py",
                "--model", model,
                "--dtype", "bfloat16",
                "--methods", methods,
                "--budgets", budgets,
                "--w-obs", str(w_obs),
                "--max-input-tokens", str(max_input_tokens),
                "--max-samples", str(max_samples),
                "--tasks", ",".join(shard_tasks),
                "--out", shard_out,
                "--online",
            ]
            print(f"[Worker {i}] tasks={shard_tasks}", flush=True)
            procs.append((i, subprocess.Popen(cmd, cwd="/root/repo")))
            time.sleep(2.5)  # Stagger weight load from cache to keep host RAM flat

        failed = []
        for i, proc in procs:
            rc = proc.wait()
            print(f"[Worker {i}] finished rc={rc} at {time.perf_counter() - t_start:.1f}s", flush=True)
            if rc != 0:
                failed.append((i, rc))
        if failed:
            raise RuntimeError(f"Workers failed: {failed}")

        merged_path = f"/vol/results/{out_name}"
        total_rows = 0
        with open(merged_path, "w", encoding="utf-8") as fout:
            for sp in shard_paths:
                if os.path.exists(sp):
                    with open(sp, "r", encoding="utf-8") as fin:
                        for line in fin:
                            if line.strip():
                                fout.write(line)
                                total_rows += 1
        elapsed = time.perf_counter() - t_start
        print(f"DONE: merged {total_rows} rows into {merged_path} in {elapsed:.1f}s", flush=True)
        return f"Merged {total_rows} rows in {elapsed:.1f}s -> {merged_path}"
    finally:
        vol.commit()

@app.function(
    image=image,
    gpu="H200",
    cpu=8.0,
    memory=32768,
    timeout=7200,
    scaledown_window=2,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("huggingface")],
)
def run_h200(
    model: str, tasks: str, methods: str, budgets: str,
    w_obs: int, max_input_tokens: int, max_samples: int, out_name: str, workers: int = 5,
):
    return _run_packed(model, tasks, methods, budgets, w_obs, max_input_tokens, max_samples, out_name, workers)

@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=6.0,
    memory=24576,
    timeout=7200,
    scaledown_window=2,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("huggingface")],
)
def run_a100(
    model: str, tasks: str, methods: str, budgets: str,
    w_obs: int, max_input_tokens: int, max_samples: int, out_name: str, workers: int = 3,
):
    return _run_packed(model, tasks, methods, budgets, w_obs, max_input_tokens, max_samples, out_name, workers)

@app.local_entrypoint()
def main(
    gpu: str = "H200",
    workers: int = 0,
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    tasks: str = "narrativeqa,qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,passage_retrieval_en,lcc",
    methods: str = "raw_entrokv,page_entrokv,mean,max",
    budgets: str = "0.2",
    w_obs: int = 32,
    max_input_tokens: int = 16384,
    max_samples: int = 20,
    out_name: str = "qwen7b_paired20_300ex.jsonl",
):
    if gpu.upper() == "H200":
        w = workers if workers > 0 else 5
        res = run_h200.remote(model, tasks, methods, budgets, w_obs, max_input_tokens, max_samples, out_name, w)
    else:
        w = workers if workers > 0 else 3
        res = run_a100.remote(model, tasks, methods, budgets, w_obs, max_input_tokens, max_samples, out_name, w)
    print(res)
"""Parallel LongBench v1 evaluation over the paper's 15 existing task rows."""
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parent
app=modal.App("page-entrokv-longbench")
volume=modal.Volume.from_name("page-entrokv-experiments",create_if_missing=False)
image=(modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch==2.8.0","transformers==4.57.3","accelerate==1.12.0",
                    "rouge==1.0.1","fuzzywuzzy==0.18.0","jieba==0.42.1")
       .env({"HF_HOME":"/cache/hf","HF_HUB_OFFLINE":"1","PYTHONUNBUFFERED":"1"}))
for name in ("page_entrokv_phase1.py","longbench_phase5.py","longbench_official_metrics.py",
             "longbench_prompts.json","longbench_maxlen.json","longbench_LICENSE.txt"):
    image=image.add_local_file(HERE/name,"/opt/"+name)

# Divide longer generation tasks across GPUs. Both workers use the SAME 7B model.
TASKS_A=("gov_report","multi_news","hotpotqa","musique","trec","passage_count","passage_retrieval_en")
TASKS_B=("qmsum","samsum","narrativeqa","qasper","multifieldqa_en","triviaqa","lcc","repobench-p")


@app.function(image=image,cpu=2,memory=4096,timeout=300,retries=0,scaledown_window=2,volumes={"/cache":volume})
def prepare(source_id,run_id,samples,resume_id=""):
    import sys
    import hashlib
    import json
    import random
    import re
    import zipfile
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoTokenizer
    sys.path.insert(0,"/opt")
    from longbench_phase5 import METRICS, score
    if not re.fullmatch(r"parallel-phase1-\d+",source_id): raise ValueError("Invalid source run ID")
    if not 1<=samples<=20: raise ValueError("Use 1–20 samples per task for this bounded run")
    source=Path("/cache/runs")/source_id
    source_manifest=json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    model=source_manifest["models"]["qwen7b"]
    snapshot=Path(model["snapshot"])
    index=snapshot/"model.safetensors.index.json"
    shards=set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    assert all((snapshot/s).is_file() and (snapshot/s).stat().st_size>0 for s in shards)
    cfg=AutoConfig.from_pretrained(str(snapshot),local_files_only=True)
    AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True)
    assert cfg.max_position_embeddings>=8192+513
    archive=hf_hub_download(repo_id="zai-org/LongBench",repo_type="dataset",filename="data.zip",
                            revision=source_manifest["dataset_revision"],local_files_only=True)
    root=Path("/cache/runs")/run_id
    data=root/"data"
    data.mkdir(parents=True,exist_ok=False)
    sample_manifest={}
    previous=None
    if resume_id:
        if not re.fullmatch(r"longbench-phase5-\d+",resume_id): raise ValueError("Invalid pilot run ID")
        prior=Path("/cache/runs")/resume_id
        previous=json.loads((prior/"manifest.json").read_text(encoding="utf-8"))
        assert previous["model"]==model and previous["dataset_revision"]==source_manifest["dataset_revision"]
        assert previous["samples_per_task"]==5 and previous["budget"]==.2 and previous["max_context"]==8192
        assert previous["selection_seed"]==42 and previous["official_config_commit"]=="2e00731f8d0bff23dc4325161044d0ed8af94c1e"
        validate_predictions(prior, {t:set(v["indices"]) for t,v in previous["samples"].items()})
        assert samples>5
    with zipfile.ZipFile(archive) as z:
        for task in TASKS_A+TASKS_B:
            assert task in METRICS
            member=next(n for n in z.namelist() if n.rsplit("/",1)[-1]==task+".jsonl")
            with z.open(member) as f: rows=[json.loads(line) for line in f if line.strip()]
            indices=list(range(len(rows)))
            random.Random(f"page-entrokv-longbench-v1-42-{task}").shuffle(indices)
            all_selected=sorted(indices[:samples])
            if previous:
                old=set(previous["samples"][task]["indices"])
                assert old==set(indices[:5]), f"Pilot indices differ: {task}"
            else: old=set()
            selected=sorted(set(all_selected)-old)
            payload=[]
            for idx in selected:
                row=dict(rows[idx],_sample_index=idx)
                if not row.get("answers"): raise ValueError(f"Missing answers: {task} {idx}")
                # Check metric inputs and official scorer imports before GPU allocation.
                score(task,str(row["answers"][0]),row)
                payload.append(json.dumps(row,ensure_ascii=False))
            dest=data/(task+".jsonl")
            dest.write_text("\n".join(payload)+"\n",encoding="utf-8")
            sample_manifest[task]=dict(indices=all_selected,new_indices=selected,available=len(rows),sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
            print("TASK_PREFLIGHT_OK",task,len(selected),flush=True)
    manifest=dict(source_id=source_id,model=model,dataset_revision=source_manifest["dataset_revision"],
        official_config_commit="2e00731f8d0bff23dc4325161044d0ed8af94c1e",samples_per_task=samples,
        selection_seed=42,budget=.2,max_context=8192,methods=["full","pageentro","mean","max"],samples=sample_manifest,resume_id=resume_id)
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    volume.commit()
    return model,str(data)


@app.function(image=image,gpu="L40S",cpu=2,memory=16384,timeout=1500,retries=0,max_containers=4,
              scaledown_window=2,volumes={"/cache":volume})
def worker(label,tasks,model,data,run_id,samples):
    import json
    import subprocess
    import time
    volume.reload()
    out=Path("/cache/runs")/run_id/label
    out.mkdir(parents=True,exist_ok=False)
    cmd=["python","/opt/longbench_phase5.py","--model",model["model"],"--model-path",model["snapshot"],
         "--data-dir",data,"--tasks",",".join(tasks),"--out",str(out),"--budget","0.20","--max-context","8192"]
    (out/"command.json").write_text(json.dumps(cmd,indent=2),encoding="utf-8")
    since=time.monotonic(); result=dict(worker=label,tasks=tasks,status="incomplete",path=str(out))
    try:
        subprocess.run(cmd,check=True,timeout=1410)
        s=json.loads((out/"longbench_summary.json").read_text(encoding="utf-8"))
        result.update(status="completed" if s["completed_examples"]==len(tasks)*samples else "partial",
                      examples=s["completed_examples"],expected_examples=len(tasks)*samples,
                      records=s["records"],errors=s["errors"],scores=s["scores"])
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
        result["error"]=str(exc)
    finally:
        result["seconds"]=time.monotonic()-since
        (out/"worker_status.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        volume.commit()
    print("LONGBENCH_WORKER_RESULT",json.dumps(result),flush=True)
    return result


def validate_predictions(root,expected):
    import json
    import math
    from collections import defaultdict
    methods={"full","pageentro","mean","max"}
    pairs=defaultdict(dict)
    for p in sorted(root.glob("worker-*/predictions.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            row=json.loads(line)
            t,i,m=row["task"],row["sample_index"],row["method"]
            assert t in expected and i in expected[t] and m in methods, (t,i,m)
            assert m not in pairs[t,i], f"Duplicate: {t} {i} {m}"
            assert 0<=row["score"]<=100 and math.isfinite(row["score"])
            pairs[t,i][m]=row
    assert set(pairs)=={(t,i) for t,ids in expected.items() for i in ids}, "Missing or unexpected examples"
    for key,rs in pairs.items():
        assert set(rs)==methods, f"Incomplete method pair: {key}"
        assert len({r["input_sha256"] for r in rs.values()})==1, f"Unmatched prompt: {key}"
    return [r for key in sorted(pairs) for r in pairs[key].values()]


@app.function(image=image,cpu=2,memory=4096,timeout=180,retries=0,scaledown_window=2,volumes={"/cache":volume})
def merge(run_id):
    import json
    from collections import defaultdict
    volume.reload()
    root=Path("/cache/runs")/run_id
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    expected={t:set(v["new_indices"]) for t,v in manifest["samples"].items()}
    rows=validate_predictions(root,expected)
    if manifest["resume_id"]:
        old={t:set(v["indices"])-expected[t] for t,v in manifest["samples"].items()}
        rows+=validate_predictions(root.parent/manifest["resume_id"],old)
    groups=defaultdict(list)
    for r in rows: groups[r["task"],r["method"]].append(r)
    assert len(rows)==len(manifest["samples"])*manifest["samples_per_task"]*4
    assert all(len(v)==manifest["samples_per_task"] for v in groups.values())
    scores=[dict(task=t,method=m,n=len(xs),score=sum(x["score"] for x in xs)/len(xs),
                 payload_fraction=sum(x["actual_payload_fraction"] for x in xs)/len(xs),
                 engine_shared_fraction=sum(x["engine_shared_fraction"] for x in xs)/len(xs))
            for (t,m),xs in sorted(groups.items())]
    macro={m:sum(x["score"] for x in scores if x["method"]==m)/len(manifest["samples"]) for m in manifest["methods"]}
    summary=dict(run_id=run_id,resume_id=manifest["resume_id"],examples=len(rows)//4,records=len(rows),scores=scores,macro=macro)
    (root/"combined_predictions.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
    (root/"combined_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    volume.commit()
    print("LONGBENCH_COMBINED",json.dumps(summary),flush=True)
    return macro


@app.local_entrypoint()
def main(samples:int=5,source_id:str="parallel-phase1-1797850200652620900",resume_id:str=""):
    import json
    import time
    run_id=f"longbench-phase5-{time.time_ns()}"
    print("RUN_ID",run_id,flush=True)
    model,data=prepare.remote(source_id,run_id,samples,resume_id)
    jobs=(("worker-a",TASKS_A),("worker-b",TASKS_B)) if not resume_id else (
        ("worker-a",("gov_report",)),
        ("worker-b",("multi_news","passage_count","trec","passage_retrieval_en")),
        ("worker-c",("qmsum","hotpotqa","musique","qasper","narrativeqa")),
        ("worker-d",("samsum","multifieldqa_en","triviaqa","lcc","repobench-p")))
    assert sorted(t for _,ts in jobs for t in ts)==sorted(TASKS_A+TASKS_B)
    calls=[worker.spawn(label,tasks,model,data,run_id,samples-(5 if resume_id else 0)) for label,tasks in jobs]
    results=[]
    for (label,_),call in zip(jobs,calls):
        try: results.append(call.get())
        except Exception as exc: results.append(dict(worker=label,status="failed",error=str(exc)))
    print("LONGBENCH_RESULTS",json.dumps(dict(run_id=run_id,workers=results)),flush=True)
    if all(r["status"]=="completed" for r in results):
        print("COMBINED_MACRO",json.dumps(merge.remote(run_id)),flush=True)
    else:
        print("INCOMPLETE: results saved; do not report as full evaluation",flush=True)

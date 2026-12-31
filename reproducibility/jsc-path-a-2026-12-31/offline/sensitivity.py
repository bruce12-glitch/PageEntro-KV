"""Reproduce a paired sensitivity analysis of Table 3. Python 3 and NumPy."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
SEED, DRAWS = 20261228, 50000
FILES = {"Qwen2.5-7B": "qwen7b_consensus_vs_indep_8192.jsonl",
         "Llama-3.1-8B": "llama31_8b_consensus_vs_indep_8192.jsonl"}
METHODS = ["indep_mean", "cons_mean_maxg", "indep_pageentro", "cons_pageentro_maxg"]
EXCLUDE = {"lcc", "trec"}

def write_csv(name, fields, rows):
    with (BASE / name).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)

def extract(root):
    data = []
    for model, name in FILES.items():
        by_prompt = defaultdict(dict)
        for line in (root/name).read_text(encoding="utf8").splitlines():
            a = json.loads(line)
            key = (a["subset"], a["sample_id"])
            m = a["method"]
            assert m in METHODS and m not in by_prompt[key]
            by_prompt[key][m] = a
        assert len(by_prompt) == 300
        for (task, sid), item in sorted(by_prompt.items()):
            assert set(item) == set(METHODS)
            assert len({x["input_hash"] for x in item.values()}) == 1
            assert len({x["seq_len"] for x in item.values()}) == 1
            first = item[METHODS[0]]
            data.append([model, task, sid, first["input_hash"], first["seq_len"]] +
                        [item[m]["score"] for m in METHODS])
    write_csv("paired_scores.csv", ["model","task","sample_id","input_hash","seq_len"]+METHODS, data)

def paired_bootstrap(delta):
    # delta shape: task, prompt, contrast. Resample the same prompt for every contrast.
    rng = np.random.default_rng(SEED)
    nt, n, nc = delta.shape
    draws = np.empty((DRAWS, nc))
    for start in range(0, DRAWS, 500):
        size = min(500, DRAWS - start)
        idx = rng.integers(0, n, (size, nt, n))
        draws[start:start+size] = delta[np.arange(nt)[None,:,None],idx,:].mean(axis=(1,2))
    return np.quantile(draws, [0.025,0.975],axis=0).T

def audit_overlap(rows, source):
    key = lambda r: (r["task"],r["sample_id"])
    if source:
        hashes = defaultdict(set)
        for line in source.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            hashes[(r["subset"],r["sample_id"])].add(r["input_hash"])
        assert len(hashes)==300 and all(len(v)==1 for v in hashes.values())
        write_csv("qwen_16384_hashes.csv", ["task","sample_id","input_hash"],
                  [(t,sid,next(iter(v))) for (t,sid),v in sorted(hashes.items())])
    with (BASE/"qwen_16384_hashes.csv").open(encoding="utf8", newline="") as f:
        long = {key(r):r["input_hash"] for r in csv.DictReader(f)}
    assert len(long)==300
    checks = []
    for model in FILES:
        short = {key(r): r["input_hash"] for r in rows if r["model"] == model}
        assert long.keys() == short.keys()
        checks.append([model,len(short),len(set(short.values())),len(set(long.values())),
                       sum(long[k]==short[k] for k in long)])
    write_csv("overlap.csv",["model_8192","common_ids_with_qwen_16384","unique_hashes_8192",
                             "unique_hashes_qwen_16384","same_recorded_hash_by_id"],checks)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs",type=Path,help="Optional directory with both original JSONL files")
    parser.add_argument("--pooling",type=Path,help="Optional path to Qwen 16,384 pooling JSONL")
    args = parser.parse_args()
    if args.logs:
        extract(args.logs)
    with (BASE/"paired_scores.csv").open(encoding="utf8", newline="") as f:
        data = list(csv.DictReader(f))
    assert len(data) == 600
    audit_overlap(data,args.pooling)
    results, tasks = [], []
    for model in FILES:
        rows = sorted([r for r in data if r["model"] == model],key=lambda r:(r["task"],r["sample_id"]))
        assert len({(r["task"],r["sample_id"]) for r in rows}) == len(rows) == 300
        counts = Counter(r["task"] for r in rows)
        assert set(counts.values()) == {20} and len(counts) == 15 and EXCLUDE <= set(counts)
        labels = sorted(counts)
        scores = np.array([[float(r[m]) for m in METHODS] for r in rows]).reshape(15,20,4)
        assert np.isfinite(scores).all()
        mean, ent = scores[:,:,1]-scores[:,:,0], scores[:,:,3]-scores[:,:,2]
        effects = np.stack([mean,ent,ent-mean], axis=2)
        print(model, "unique saved hashes",len({r["input_hash"] for r in rows}))
        for task, eff in zip(labels,effects.mean(axis=1)):
            tasks.append([model,task,task not in EXCLUDE,*[f"{v:.6f}" for v in eff]])
        for sample,inc in [("All 15", [True]*15), ("Without TREC and LCC", [t not in EXCLUDE for t in labels])]:
            sub = effects[inc]
            ci = paired_bootstrap(sub)
            for name, diff, (low, high) in zip(["Mean","Entropy","Interaction"], sub.mean(axis=(0,1)), ci):
                row = [model, sample, len(sub)*20, name, *[f"{v:.6f}" for v in (diff,low,high)]]
                print(*row)
                results.append(row)
    write_csv("summary.csv",["model","sample","items","contrast","difference","lower_95","upper_95"],results)
    write_csv("by_task.csv",["model","task","in_13","mean_sharing","entropy_sharing","interaction"],tasks)

if __name__ == "__main__":
    main()

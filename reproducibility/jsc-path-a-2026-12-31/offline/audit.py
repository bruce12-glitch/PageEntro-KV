"""Verify the exact input identities, cap counts, and frozen scorer files."""
from pathlib import Path
from collections import defaultdict,Counter
import sys, csv, json
BASE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(BASE/"path_a"))
from replay import key,read_jsonl,git_blob,helpers,MODELS
logs=[r for f in (BASE/"path_a/logs").glob("*.jsonl") for r in read_jsonl(f)]
manifest=read_jsonl(BASE/"path_a/manifest_320.jsonl")
assert len(logs)==2400 and len(set(map(key,logs)))==2400
assert len(manifest)==320 and len(set(map(key,manifest)))==320
assert {key(r) for r in manifest}=={key(r) for r in logs if r["subset"] in ("trec","lcc")}
for name,(model,_) in MODELS.items():
    prompt={}
    for r in logs:
        if r["model"]!=model:continue
        k=(r["subset"],r["sample_id"]); pair=(r["input_hash"],r["seq_len"])
        assert k not in prompt or prompt[k]==pair
        prompt[k]=pair
    assert len(prompt)==300
    hashes=defaultdict(list)
    for k,(h,n) in prompt.items():hashes[h].append(k)
    assert len(hashes)==299
    print(model,"distinct hashes",len(hashes),"cap counts",sum(n==8192 for _,n in prompt.values()),"duplicate",[(h,v) for h,v in hashes.items() if len(v)>1])
    assert helpers(name)["DATASET2MAXLEN"]["lcc"]==64
assert git_blob(BASE/"path_a/official/metrics.py")=="657cf773dcca6ef2aaeae96353055f208e95b35f"
assert git_blob(BASE/"path_a/official/eval.py")=="0a1d559c48eccfaf6f814f54866840a1735e712a"
print("Identity, manifests and official scorer bytes verified.")

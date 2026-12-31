"""Synthetic schema tests only. No synthetic numeric outputs are written."""
from merge import merge
from replay import BASE,read_jsonl,key
from copy import deepcopy
old=[r for f in (BASE/"logs").glob("*.jsonl") for r in read_jsonl(f)]
affected=[r for r in old if r["subset"] in ("trec","lcc")]
# Intentional synthetic placeholders strictly for gate testing.
new=[dict(r,legacy_score=r["score"],replay_legacy_score=r["score"],official_score=0,
          prediction="TEST ONLY",generated_ids=[1],provenance={"scorer_commit":"2e00731f8d0bff23dc4325161044d0ed8af94c1e",
          "torch":"2.5.1","transformers":"4.49.0","dataset_sha256":"TEST ONLY"}) for r in affected]
_,_,merged=merge(old,new)
assert len(merged)==2400
assert all(merged[key(r)]==r["score"] for r in old if r["subset"] not in ("trec","lcc"))
def rejected(rows):
    try:merge(old,rows)
    except (AssertionError,ValueError):return True
    return False
assert rejected(new[:-1])
assert rejected(new+[new[0]])
corrupt=deepcopy(new);corrupt[0]["input_hash"]="bad";assert rejected(corrupt)
corrupt=deepcopy(new);corrupt[0]["official_score"]=101;assert rejected(corrupt)
print("Synthetic merge guard tests passed (missing, duplicate, incorrect hash, invalid score). No scores written.")

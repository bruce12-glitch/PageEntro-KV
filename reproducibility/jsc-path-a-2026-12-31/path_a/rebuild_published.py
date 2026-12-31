"""Rebuild corrected results using published score-only data, without raw predictions."""
from argparse import ArgumentParser
from pathlib import Path
import json,math,csv
import numpy as np
from replay import BASE,key,read_jsonl,MODELS,git_blob
from merge import M,NAMES,unique,write,paired_bootstrap
import sys
sys.path.insert(0,str(BASE.parent))
from revise_proof import plot

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    old=unique(r for f in (BASE/"logs").glob("*.jsonl") for r in read_jsonl(f))
    corrected=unique(read_jsonl(BASE/"clean_candidate/corrected_scores_320.jsonl"))
    manifest=unique(read_jsonl(BASE/"manifest_320.jsonl"))
    affected={k for k in old if k[1] in {"trec","lcc"}}
    assert len(old)==2400 and len(affected)==320 and set(corrected)==set(manifest)==affected
    assert git_blob(BASE/"official/metrics.py")=="657cf773dcca6ef2aaeae96353055f208e95b35f"
    assert git_blob(BASE/"official/eval.py")=="0a1d559c48eccfaf6f814f54866840a1735e712a"
    for k,r in corrected.items():
        o=old[k]
        for field in ("input_hash","seq_len","w_obs","actual_retention","fallback_layers"):
            assert r[field]==o[field]==manifest[k][field],(k,field)
        assert r["legacy_score"]==o["score"]==manifest[k]["score"]
        assert abs(r["replay_legacy_score"]-o["score"])<=0.0001
        assert math.isfinite(r["official_score"]) and 0<=r["official_score"]<=100
        assert r["provenance"]["scorer_commit"]=="2e00731f8d0bff23dc4325161044d0ed8af94c1e"
        assert r["provenance"]["dataset_sha256"]=="cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
    assert sum(abs(r["official_score"]-r["replay_legacy_score"])>.0001 for r in corrected.values())==12
    scores={k:(corrected[k]["official_score"] if k in affected else r["score"]) for k,r in old.items()}
    a.out.mkdir(parents=True,exist_ok=False)
    summary=[];t4=[];t12=[]
    for model,short in NAMES.items():
        tasks=sorted({k[1] for k in old if k[0]==model})
        ids={t:sorted({k[2] for k in old if k[0]==model and k[1]==t}) for t in tasks}
        assert len(tasks)==15 and set(map(len,ids.values()))=={20}
        arr=np.array([[[scores[(model,t,s,m)] for m in M] for s in ids[t]] for t in tasks])
        keep=[t not in {"trec","lcc"} for t in tasks]
        for task,v in zip(tasks,arr.mean(axis=1)):t12.append([short,task,*v])
        for label,vals in [("Without TREC and LCC",arr[keep]),("Corrected 15",arr)]:
            mean,ent=vals[:,:,1]-vals[:,:,0],vals[:,:,3]-vals[:,:,2]
            effects=np.stack([mean,ent,ent-mean],axis=2)
            ci=paired_bootstrap(effects);avg=vals.mean(axis=(0,1));diff=effects.mean(axis=(0,1))
            for j,c in enumerate(["Mean","Entropy","Interaction"]):
                summary.append([short,label,len(vals)*20,c,diff[j],*ci[j]])
                t4.append([short,label,c,avg[j*2] if j<2 else "",avg[j*2+1] if j<2 else "",diff[j],*ci[j]])
            t12.append([short,label,*avg])
    write(a.out/"summary.csv",["model","sample","items","contrast","difference","lower_95","upper_95"],summary)
    write(a.out/"table4.csv",["model","sample","contrast","independent","shared","difference","lower_95","upper_95"],t4)
    write(a.out/"table12.csv",["model","task",*M],t12)
    plot(a.out/"summary.csv",a.out/"fig3_corrected.pdf",corrected=True)
    for name in ("summary.csv","table4.csv","table12.csv"):
        with (a.out/name).open(newline="") as f, (BASE/"clean_candidate"/name).open(newline="") as g:
            output=list(csv.reader(f));expected=list(csv.reader(g))
        assert len(output)==len(expected)
        for actual,ref in zip(output,expected):
            assert len(actual)==len(ref)
            for x,y in zip(actual,ref):
                try: assert math.isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-10)
                except ValueError: assert x==y
    print("320/320 score records validated; zero historical-score drift; 12 official score changes. Published tables reproduced.")
if __name__=="__main__":main()

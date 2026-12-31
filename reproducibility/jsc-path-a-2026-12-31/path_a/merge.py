"""Fail closed unless a complete identity-matched 320-output rerun exists."""
from argparse import ArgumentParser
from collections import defaultdict, Counter
from pathlib import Path
import csv,json,math
import numpy as np
from replay import BASE, key, read_jsonl, MODELS
import sys
sys.path.insert(0,str(BASE.parent/"offline"))
from sensitivity import paired_bootstrap
M=("indep_mean","cons_mean_maxg","indep_pageentro","cons_pageentro_maxg")
NAMES={MODELS["qwen"][0]:"Qwen2.5-7B",MODELS["llama"][0]:"Llama-3.1-8B"}
def unique(rows):
    values={}
    for r in rows:
        k=key(r)
        if k in values:raise ValueError("duplicate "+str(k))
        values[k]=r
    return values
def write(path,fields,rows):
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(rows)
def merge(original,replayed):
    old=unique(original); new=unique(replayed)
    affected={k for k in old if k[1] in ("trec","lcc")}
    assert len(old)==2400 and len(affected)==320 and set(new)==affected,"missing, extra, or duplicate records"
    for k,r in new.items():
        o=old[k]
        for f in ("input_hash","seq_len","w_obs","actual_retention","fallback_layers","budget","first_token_path","legacy_score"):
            assert r[f]==(o["score"] if f=="legacy_score" else o[f]),(k,f)
        assert isinstance(r["prediction"],str) and isinstance(r["generated_ids"],list) and r["generated_ids"]
        assert isinstance(r["official_score"],(float,int)) and math.isfinite(r["official_score"]) and 0<=r["official_score"]<=100
        assert r["provenance"]["scorer_commit"]=="2e00731f8d0bff23dc4325161044d0ed8af94c1e"
        assert r["provenance"]["torch"].split("+")[0]=="2.5.1" and r["provenance"]["transformers"]=="4.49.0"
    for model in NAMES:
        pp=[r["provenance"] for r in new.values() if r["model"]==model]
        assert len({json.dumps(p,sort_keys=True) for p in pp})==1,"inconsistent model provenance"
    assert len({r["provenance"]["dataset_sha256"] for r in new.values()})==1
    corr={k:(new[k]["official_score"] if k in new else r["score"]) for k,r in old.items()}
    return old,new,corr
def main():
    p=ArgumentParser(description=__doc__);p.add_argument("--qwen",required=True,type=Path);p.add_argument("--llama",required=True,type=Path);p.add_argument("--out",required=True,type=Path);a=p.parse_args()
    orig=[r for f in (BASE/"logs").glob("*.jsonl") for r in read_jsonl(f)]
    old,new,corr=merge(orig,read_jsonl(a.qwen)+read_jsonl(a.llama))
    a.out.mkdir(parents=True,exist_ok=False)
    summary=[]; table4=[]; table12=[]; drift=[]
    for model,short in NAMES.items():
        tasks=sorted({k[1] for k in old if k[0]==model}); assert len(tasks)==15
        ids={t:sorted({k[2] for k in old if k[0]==model and k[1]==t}) for t in tasks}
        assert set(map(len,ids.values()))=={20}
        arr=np.array([[[corr[(model,t,s,m)] for m in M] for s in ids[t]] for t in tasks])
        keep=[t not in ("trec","lcc") for t in tasks]
        for t,vals in zip(tasks,arr.mean(axis=1)):table12.append([short,t,*vals])
        for label,vals in [("Without TREC and LCC",arr[keep]),("Corrected 15",arr)]:
            mean,ent=vals[:,:,1]-vals[:,:,0],vals[:,:,3]-vals[:,:,2]
            effects=np.stack([mean,ent,ent-mean],axis=2)
            ci=paired_bootstrap(effects)
            avg=vals.mean(axis=(0,1));diff=effects.mean(axis=(0,1))
            for j,c in enumerate(["Mean","Entropy","Interaction"]):
                summary.append([short,label,len(vals)*20,c,diff[j],*ci[j]])
                table4.append([short,label,c,avg[j*2] if j<2 else "",avg[j*2+1] if j<2 else "",diff[j],*ci[j]])
            table12.append([short,label,*avg])
        for k,r in new.items():
            if k[0]==model:drift.append([*k,old[k]["score"],r["replay_legacy_score"],r["official_score"]])
    write(a.out/"summary.csv",["model","sample","items","contrast","difference","lower_95","upper_95"],summary)
    write(a.out/"table4.csv",["model","sample","contrast","independent","shared","difference","lower_95","upper_95"],table4)
    write(a.out/"table12.csv",["model","task",*M],table12)
    write(a.out/"scoring_and_generation_drift.csv",["model","task","sample_id","method","legacy","replay_legacy","official"],drift)
    sys.path.insert(0,str(BASE.parent))
    from revise_proof import plot
    plot(a.out/"summary.csv",a.out/"fig3_corrected.pdf",corrected=True)
    print("Generated candidate Table 4, Table 12 and Figure 3; inspect drift before final claims.")
if __name__=="__main__":main()

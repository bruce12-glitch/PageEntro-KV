"""Targeted 320-output replay, preserving both original runners' generation rules.
Never provisions a GPU or makes remote calls. Supply local frozen model/data snapshots.
"""
import argparse, ast, hashlib, json, math, time, zipfile
from pathlib import Path
from collections import defaultdict
METHODS=("indep_mean","indep_pageentro","cons_mean_maxg","cons_pageentro_maxg")
TASKS=("trec","lcc")
BASE=Path(__file__).resolve().parent
MODELS={"qwen":("Qwen/Qwen2.5-7B-Instruct","modal_journal_upgrades.py"),
        "llama":("meta-llama/Llama-3.1-8B-Instruct","modal_final_acceptance_runs.py")}
def key(r): return (r["model"],r["subset"],str(r["sample_id"]),r["method"])
def read_jsonl(p): return [json.loads(x) for x in Path(p).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
def sha_file(p):
    with open(p,"rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def git_blob(p):
    b=p.read_bytes()
    return hashlib.sha1(("blob "+str(len(b))+"\0").encode()+b).hexdigest()
def official_score(task,pred,answers,classes):
    from official.metrics import classification_score, code_sim_score
    if not answers: raise ValueError("missing reference answer")
    if task=="trec":
        if not classes: raise ValueError("missing all_classes")
        pred=pred.lstrip("\n").split("\n")[0]
        metric=classification_score
    elif task=="lcc": metric=code_sim_score
    else: raise ValueError(task)
    return 100*max(metric(pred,gt,all_classes=classes) for gt in answers)
def helpers(model):
    # Execute only named functions and prompt/length literals from immutable originals;
    # do not import Modal or trigger cloud provisioning.
    source=(BASE/"original_runners"/MODELS[model][1]).read_text(encoding="utf-8-sig")
    tree=ast.parse(source)
    wanted={"pool_and_mask","build_batched_compacted_cache","greedy_decode_from_cache","score_longbench_prediction"}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted or
           isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {"DATASET2PROMPT","DATASET2MAXLEN"} for t in n.targets)]
    import re,string
    from collections import Counter
    scope={"math":math,"re":re,"string":string,"Counter":Counter}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),MODELS[model][1],"exec"),scope)
    assert wanted<=scope.keys()
    return scope
def prompt_plan(zf,tok,h,rows):
    by_sample=defaultdict(list)
    for r in rows: by_sample[(r["subset"],str(r["sample_id"]))].append(r)
    plan=[]
    for task in TASKS:
        with zf.open("data/"+task+".jsonl") as f:
            examples=[json.loads(x) for x in f][:20]
        assert len(examples)==20
        for i,ex in enumerate(examples):
            sid=str(ex.get("_id",i)); legacy=by_sample[(task,sid)]
            assert len(legacy)==4 and set(x["method"] for x in legacy)==set(METHODS)
            ids=tok.encode(h["DATASET2PROMPT"][task].format(**ex),add_special_tokens=False)
            if len(ids)>8192: ids=ids[:4096]+ids[-4096:]
            ih=hashlib.sha256(str(ids).encode()).hexdigest()[:16]
            assert all(x["input_hash"]==ih and x["seq_len"]==len(ids) and x["w_obs"]==min(32,max(1,len(ids)-1)) for x in legacy), ("prompt identity mismatch",task,sid)
            plan.append((task,sid,ids,ex,{x["method"]:x for x in legacy}))
    assert len(plan)==40 and len(by_sample)==40
    return plan
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,choices=MODELS)
    p.add_argument("--model-snapshot",required=True,type=Path)
    p.add_argument("--data-zip",required=True,type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--validate-only",action="store_true")
    a=p.parse_args()
    assert git_blob(BASE/"official/metrics.py")=="657cf773dcca6ef2aaeae96353055f208e95b35f"
    assert git_blob(BASE/"official/eval.py")=="0a1d559c48eccfaf6f814f54866840a1735e712a"
    import re
    assert re.fullmatch(r"[0-9a-f]{40}",a.model_snapshot.name),"use immutable Hugging Face snapshot path ending in commit SHA"
    assert a.model_snapshot.is_dir() and a.data_zip.is_file()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers,torch
    assert torch.__version__.split("+")[0]=="2.5.1" and transformers.__version__=="4.49.0","match original Track 2 environment"
    model_id,_=MODELS[a.model]
    manifest=read_jsonl(BASE/"manifest_320.jsonl")
    rows=[r for r in manifest if r["model"]==model_id]
    assert len(rows)==160
    h=helpers(a.model)
    tok=AutoTokenizer.from_pretrained(a.model_snapshot,local_files_only=True)
    with zipfile.ZipFile(a.data_zip) as zf: plan=prompt_plan(zf,tok,h,rows)
    print("Validated all 40 prompt identities for",model_id,flush=True)
    if a.validate_only:return
    if not a.output or a.output.exists():p.error("--output must be a new local JSONL file")
    if not torch.cuda.is_available():p.error("CUDA GPU required; no remote launch performed")
    from importlib.metadata import version
    for lib in ("fuzzywuzzy","python-Levenshtein","jieba","rouge"):
        print(lib,version(lib),flush=True)
    model=AutoModelForCausalLM.from_pretrained(a.model_snapshot,torch_dtype=torch.bfloat16,device_map="cuda",attn_implementation="sdpa",local_files_only=True).eval()
    cfg=model.config
    L,HQ,HKV=cfg.num_hidden_layers,cfg.num_attention_heads,cfg.num_key_value_heads
    r=HQ//HKV
    eos={tok.eos_token_id}
    if isinstance(cfg.eos_token_id,list):eos.update(cfg.eos_token_id)
    provenance={"dataset_sha256":sha_file(a.data_zip),"model_snapshot_sha":a.model_snapshot.name,"gpu":torch.cuda.get_device_name(),
                "torch":torch.__version__,"transformers":transformers.__version__,"scorer_commit":"2e00731f8d0bff23dc4325161044d0ed8af94c1e",
                "versions":{lib:version(lib) for lib in ("fuzzywuzzy","python-Levenshtein","jieba","rouge")}}
    with a.output.open("x",encoding="utf8") as f:
        for task,sid,ids,ex,legacy in plan:
            T=len(ids); w=min(32,max(1,T-1)); t0=time.perf_counter()
            inputs=torch.tensor([ids],device="cuda",dtype=torch.long)
            with torch.inference_mode():
                model.config._attn_implementation="sdpa"
                pref=model(inputs[:,:-w],use_cache=True)
                model.config._attn_implementation="eager"
                obs=model(inputs[:,-w:],past_key_values=pref.past_key_values,use_cache=True,output_attentions=True)
                first=int(obs.logits[0,-1,:].argmax().item())
            kv=[(obs.past_key_values.key_cache[l],obs.past_key_values.value_cache[l]) for l in range(L)]
            masks=[]; fallback=[]
            for m in METHODS:
                layers=[]; count=0
                for l in range(L):
                    a_win=obs.attentions[l][0,:,:,:].float().mean(dim=1)
                    out=h["pool_and_mask"](a_win,HKV,r,16,.20,m)
                    pm,fb=out[0],out[-1]
                    layers.append(pm);count+=int(fb)
                masks.append(layers);fallback.append(count)
            cache,kept=h["build_batched_compacted_cache"](kv,masks,16,T)
            generations=h["greedy_decode_from_cache"](model,first,cache,T,h["DATASET2MAXLEN"][task],eos)
            elapsed=round(time.perf_counter()-t0,3)
            for m,gids,fb in zip(METHODS,generations,fallback):
                old=legacy[m]; pred=tok.decode(gids,skip_special_tokens=True)
                retention=round(kept/T,6)
                assert retention==old["actual_retention"] and fb==old["fallback_layers"],("generation protocol mismatch",key(old))
                score=official_score(task,pred,ex["answers"],ex.get("all_classes"))
                out=dict(old,legacy_score=old["score"],official_score=score,
                         replay_legacy_score=round(h["score_longbench_prediction"](task,pred,ex["answers"]),4),
                         prediction=pred,generated_ids=gids,shared_batch4_s=elapsed,provenance=provenance)
                f.write(json.dumps(out)+"\n")
            f.flush()
            del obs,pref,cache,kv,masks
            torch.cuda.empty_cache()
            print(task,sid,"4 outputs saved",flush=True)
    print("160 outputs complete",a.output)
if __name__=="__main__":main()

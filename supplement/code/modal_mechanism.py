"""Parallel bounded mechanism ablations using the cached Phase-1 and Phase-5 artifacts."""
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parent
app=modal.App('page-entrokv-mechanism-phase7')
volume=modal.Volume.from_name('page-entrokv-experiments',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('torch==2.8.0','transformers==4.57.3','accelerate==1.12.0',
                    'rouge==1.0.1','fuzzywuzzy==0.18.0','jieba==0.42.1')
       .env({'HF_HOME':'/cache/hf','HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1'}))
for name in ('page_entrokv_phase1.py','page_entrokv_ablation.py','mechanism_phase7.py','longbench_phase5.py',
             'longbench_official_metrics.py','longbench_prompts.json','longbench_maxlen.json','longbench_LICENSE.txt'):
    image=image.add_local_file(HERE/name,'/opt/'+name)


@app.function(image=image,cpu=2,memory=4096,timeout=180,retries=0,scaledown_window=2,volumes={'/cache':volume})
def prepare(source_id,bench_id,run_id):
    import hashlib
    import json
    import re
    import sys
    from transformers import AutoTokenizer,AutoConfig
    sys.path.insert(0,'/opt')
    from mechanism_phase7 import TASKS,VARIANTS
    volume.reload()
    assert re.fullmatch(r'parallel-phase1-\d+',source_id) and re.fullmatch(r'longbench-phase5-\d+',bench_id)
    base=Path('/cache/runs'); source=base/source_id; bench=base/bench_id
    sm=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    bm=json.loads((bench/'manifest.json').read_text(encoding='utf-8'))
    assert bm['source_id']==source_id and bm['samples_per_task']==20 and bm['budget']==.2 and bm['max_context']==8192
    model=sm['models']['qwen7b']; assert bm['model']==model
    snapshot=Path(model['snapshot']); assert model['model']=='Qwen/Qwen2.5-7B-Instruct'
    index=snapshot/'model.safetensors.index.json'
    shards=set(json.loads(index.read_text())['weight_map'].values()) if index.exists() else {'model.safetensors'}
    assert all((snapshot/s).is_file() and (snapshot/s).stat().st_size>0 for s in shards)
    AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True)
    assert AutoConfig.from_pretrained(str(snapshot),local_files_only=True).max_position_embeddings>=16409
    haystack=source/'haystack.txt'; assert hashlib.sha256(haystack.read_bytes()).hexdigest()==sm['haystack_sha256']
    pilot=base/bm['resume_id']; pm=json.loads((pilot/'manifest.json').read_text(encoding='utf-8'))
    assert pm['model']==model and pm['dataset_revision']==bm['dataset_revision']
    predictions={}
    for line in (bench/'combined_predictions.jsonl').read_text(encoding='utf-8').splitlines():
        x=json.loads(line)
        if x['task'] not in TASKS: continue
        key=(x['task'],x['sample_index']); m=x['method']
        d=predictions.setdefault(key,{})
        assert m not in d; d[m]=x
    selected=[]
    for t in TASKS:
        items={}
        for root,man in [(pilot,pm),(bench,bm)]:
            path=root/'data'/f'{t}.jsonl'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==man['samples'][t]['sha256']
            for line in path.read_text(encoding='utf-8').splitlines():
                row=json.loads(line); i=row['_sample_index']; assert i not in items; items[i]=row
        assert set(items)==set(bm['samples'][t]['indices']) and len(items)==20
        for i,item in sorted(items.items()):
            prior=predictions[t,i]; assert set(prior)=={'full','pageentro','mean','max'}
            assert all(x['answers']==item['answers'] for x in prior.values())
            assert len({x['input_sha256'] for x in prior.values()})==1
            selected.append(dict(task=t,item=item,prior=prior))
    root=base/run_id; root.mkdir(parents=True,exist_ok=False)
    data=root/'paired_data.jsonl'; data.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf-8')
    (root/'manifest.json').write_text(json.dumps(dict(source_id=source_id,bench_id=bench_id,model=model,
        needle_variants=VARIANTS,needle_prompts=12,sink_tasks=TASKS,sink_prompts=len(selected),
        gpu='H200',sink_primary_comparison='fresh PageEntro vs fresh raw entropy, same hardware; other methods reused references',
        dataset_revision=bm['dataset_revision'],paired_sha256=hashlib.sha256(data.read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    volume.commit()
    print('MECHANISM_CPU_PREFLIGHT_OK',len(selected),'paired tasks',flush=True)
    return str(snapshot),str(haystack),str(data)


@app.function(image=image,gpu='H200',cpu=2,memory=16384,timeout=600,retries=0,max_containers=2,
              scaledown_window=2,volumes={'/cache':volume})
def worker(mode,run_id,snapshot,haystack,data):
    import json
    import subprocess
    import time
    volume.reload()
    out=Path('/cache/runs')/run_id/mode; out.mkdir(parents=True,exist_ok=False)
    cmd=['python','/opt/mechanism_phase7.py','--snapshot',snapshot,'--haystack',haystack,'--data',data,'--out',str(out),'--mode',mode]
    (out/'command.json').write_text(json.dumps(cmd,indent=2),encoding='utf-8')
    start=time.monotonic(); result=dict(worker=mode,status='incomplete',path=str(out))
    try:
        subprocess.run(cmd,check=True,timeout=540)
        s=json.loads((out/'mechanism_summary.json').read_text(encoding='utf-8'))
        result.update(status='completed',**s)
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
        result['error']=str(exc)
    finally:
        result['worker_seconds']=round(time.monotonic()-start,2)
        (out/'worker_status.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        volume.commit()
    print('MECHANISM_WORKER_RESULT',json.dumps(result),flush=True)
    return result


@app.local_entrypoint()
def main(source_id:str='parallel-phase1-1797850200652620900',bench_id:str='longbench-phase5-1797852811790621300'):
    import json
    import time
    run_id=f'mechanism-phase7-{time.time_ns()}'
    print('RUN_ID',run_id,flush=True)
    snapshot,haystack,data=prepare.remote(source_id,bench_id,run_id)
    jobs=('needle','sink'); calls=[worker.spawn(j,run_id,snapshot,haystack,data) for j in jobs]
    results=[]
    for j,c in zip(jobs,calls):
        try: results.append(c.get())
        except Exception as exc: results.append(dict(worker=j,status='failed',error=str(exc)))
    print('MECHANISM_RESULTS',json.dumps(dict(run_id=run_id,workers=results)),flush=True)

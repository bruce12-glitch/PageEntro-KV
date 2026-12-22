"""Paired sampled LongBench baseline run, two parallel H200 workers."""
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parent
app=modal.App('page-entrokv-baselines-phase8')
volume=modal.Volume.from_name('page-entrokv-experiments',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('torch==2.8.0','transformers==4.57.3','accelerate==1.12.0','rouge==1.0.1','fuzzywuzzy==0.18.0','jieba==0.42.1')
       .env({'HF_HOME':'/cache/hf','HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1'}))
for name in ('baseline_phase8.py','mechanism_phase7.py','page_entrokv_ablation.py','page_entrokv_phase1.py','longbench_phase5.py',
             'longbench_official_metrics.py','longbench_prompts.json','longbench_maxlen.json','longbench_LICENSE.txt'):
    image=image.add_local_file(HERE/name,'/opt/'+name)
JOBS=(('worker-a',('qasper','hotpotqa','trec')),('worker-b',('multifieldqa_en','lcc','passage_retrieval_en')))


@app.function(image=image,cpu=2,memory=4096,timeout=180,retries=0,scaledown_window=2,volumes={'/cache':volume})
def prepare(bench_id,run_id):
    import hashlib
    import json
    import random
    import re
    import sys
    from transformers import AutoTokenizer,AutoConfig
    sys.path.insert(0,'/opt')
    from baseline_phase8 import input_hash,TASKS
    from longbench_phase5 import prompt_ids
    from page_entrokv_phase1 import HFAdapter
    volume.reload(); assert re.fullmatch(r'longbench-phase5-\d+',bench_id)
    base=Path('/cache/runs'); bench=base/bench_id
    bm=json.loads((bench/'manifest.json').read_text(encoding='utf-8'))
    assert bm['samples_per_task']==20 and bm['budget']==.2 and bm['max_context']==8192
    pilot=base/bm['resume_id']; pm=json.loads((pilot/'manifest.json').read_text(encoding='utf-8'))
    record=bm['model']; assert record==pm['model'] and record['model']=='Qwen/Qwen2.5-7B-Instruct'
    snapshot=Path(record['snapshot']); index=snapshot/'model.safetensors.index.json'
    shards=set(json.loads(index.read_text())['weight_map'].values()) if index.exists() else {'model.safetensors'}
    assert all((snapshot/s).is_file() and (snapshot/s).stat().st_size>0 for s in shards)
    cfg=AutoConfig.from_pretrained(str(snapshot),local_files_only=True); assert cfg.model_type=='qwen2'
    adapter=HFAdapter(AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True))
    templates=json.loads(Path('/opt/longbench_prompts.json').read_text(encoding='utf-8'))
    root=base/run_id;root.mkdir(parents=True,exist_ok=False)
    predictions={}
    for line in (bench/'combined_predictions.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        if row['task'] in TASKS:
            p=predictions.setdefault((row['task'],row['sample_index']),{}); assert row['method'] not in p;p[row['method']]=row
    selected={}; cases={}
    for task in TASKS:
        items={}
        for loc,man in [(pilot,pm),(bench,bm)]:
            p=loc/'data'/f'{task}.jsonl'; assert hashlib.sha256(p.read_bytes()).hexdigest()==man['samples'][task]['sha256']
            for line in p.read_text(encoding='utf-8').splitlines():
                row=json.loads(line);i=row['_sample_index'];assert i not in items;items[i]=row
        assert len(items)==20 and set(items)==set(bm['samples'][task]['indices'])
        ids=sorted(random.Random(f'phase8-fixed-42-{task}').sample(sorted(items),10)); selected[task]=ids; cases[task]=[]
        for i in ids:
            item=items[i]; prior=predictions[task,i]
            assert set(prior)=={'full','pageentro','mean','max'}
            tok,P,_=prompt_ids(task,item,templates,adapter,8192)
            assert (P//16)//5*16>=32
            assert all(x['input_sha256']==input_hash(tok) and x['answers']==item['answers'] for x in prior.values())
            cases[task].append(dict(task=task,item=item,prior=prior))
        print('BASELINE_CPU_PREFLIGHT_OK',task,len(ids),flush=True)
    paths={}
    for label,tasks in JOBS:
        p=root/(label+'.jsonl');p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for t in tasks for x in cases[t]),encoding='utf-8');paths[label]=str(p)
    (root/'manifest.json').write_text(json.dumps(dict(bench_id=bench_id,model=record,dataset_revision=bm['dataset_revision'],sample_ids=selected,
        budget=.2,block_size_pageentro=16,window=32,pool='max7',adaptive_alpha=.2,seed=42,
        protocol='Fresh same-prompt quality comparison; GQA mean SnapKV/Ada reference; algorithm 2 safeguard and exact rounding; static StreamingLLM selection; no official kernels'),indent=2),encoding='utf-8')
    volume.commit();return str(snapshot),paths


@app.function(image=image,gpu='H200',cpu=2,memory=16384,timeout=900,retries=0,max_containers=2,scaledown_window=2,volumes={'/cache':volume})
def worker(label,run_id,snapshot,data):
    import json
    import subprocess
    import time
    volume.reload();out=Path('/cache/runs')/run_id/label;out.mkdir(parents=True,exist_ok=False)
    cmd=['python','/opt/baseline_phase8.py','--snapshot',snapshot,'--data',data,'--out',str(out)]
    (out/'command.json').write_text(json.dumps(cmd,indent=2),encoding='utf-8')
    start=time.monotonic();result=dict(worker=label,path=str(out),status='incomplete')
    try:
        subprocess.run(cmd,check=True,timeout=810)
        s=json.loads((out/'baseline_summary.json').read_text(encoding='utf-8'))
        result.update(status='completed' if s['examples']==30 and s['records']==150 else 'partial',**s)
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:result['error']=str(exc)
    finally:
        result['worker_seconds']=round(time.monotonic()-start,2)
        (out/'worker_status.json').write_text(json.dumps(result,indent=2),encoding='utf-8');volume.commit()
    print('BASELINE_WORKER_RESULT',json.dumps(result),flush=True);return result


@app.local_entrypoint()
def main(bench_id:str='longbench-phase5-1797852811790621300'):
    import json
    import time
    run_id=f'baselines-phase8-{time.time_ns()}';print('RUN_ID',run_id,flush=True)
    snapshot,paths=prepare.remote(bench_id,run_id)
    calls=[worker.spawn(label,run_id,snapshot,paths[label]) for label,_ in JOBS]
    results=[]
    for (label,_),call in zip(JOBS,calls):
        try:results.append(call.get())
        except Exception as exc:results.append(dict(worker=label,status='failed',error=str(exc)))
    print('BASELINE_RESULTS',json.dumps(dict(run_id=run_id,workers=results)),flush=True)
    if any(r['status']!='completed' for r in results):
        raise RuntimeError('Phase 8 incomplete. Inspect the worker errors before reporting scores.')

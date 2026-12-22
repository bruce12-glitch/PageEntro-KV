"""Run from this directory with Python 3.11, NumPy and Matplotlib."""
import csv,json,statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / 'logs'
FIGURES = ROOT / 'figures'
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
D=defaultdict(dict)
for x in csv.DictReader(open(LOGS / 'longbench' / 'scores.csv')):
 t=x['task'],int(x['index'])
 d=D[x['study'],int(x['pct']),x['method']]
 assert t not in d
 d[t]=float(x['score'])
for key,d in D.items():print(key,len(d),round(st.mean(d.values()),4))
def diff(study,b,m,n,nb=None):
 a=D[study,b,m];c=D[study,nb or b,n]
 assert a.keys()==c.keys() and a
 tasks=sorted({k[0] for k in a})
 g=np.array([[a[k]-c[k] for k in sorted(a) if k[0]==t] for t in tasks])
 rng=np.random.default_rng(42)
 s=sum(v[rng.integers(len(v),size=(20000,len(v)))].mean(1) for v in g)/len(tasks)
 return [g.mean(),*np.percentile(s,[2.5,97.5])]
with open(LOGS / 'longbench' / 'contrasts.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['study','retention','method','control','difference','lower','upper'])
 for b in [5,10,20,40]:
  for m in ['mean','max','full']: w.writerow(['budget',b,'pageentro',m,*diff('budget',b,'pageentro',m,100 if m=='full' else b)])
 for model in ['llama','qwen']:
  for b in [5,20]:
   for m in ['entropy_w32_tail0','mean_w32_tail0','snapkv_gqa','full']:
    w.writerow([model,b,'entropy_w1_tail0',m,*diff(model,b,'entropy_w1_tail0',m,100 if m=='full' else b)])
 for m in ['snapkv_gqa','ada_snapkv_gqa','streaming_static']:
  w.writerow(['baseline',20,'pageentro',m,*diff('baseline',20,'pageentro',m)])
 w.writerow(['sink',20,'pageentro','raw_entropy',*diff('sink',20,'pageentro','raw_entropy')])
for f in sorted((LOGS / 'structural').glob('*-group_rows.csv')):
 a=list(csv.DictReader(f.open()))
 print(f,len(a),*[st.mean(float(x[k]) for x in a) for k in ['uor_lastrow','uor_snapkv','uor_pooled']])
for f in sorted((LOGS / 'structural').glob('*-prompt_rows.csv')):
 a=list(csv.DictReader(f.open()))
 if 'qwen' in f.name:print(f,*[st.mean(float(x[k]) for x in a) for k in ['pur_layer_pageentro','engine_frac_pageentro']])
 else:
  a=[x for x in a if .25<=float(x['depth'])<=.75]
  print(f,len(a),*[sum(int(x[k]) for x in a) for k in ['strict_union_all_pageentro','gen_ok_full','gen_ok_pageentro','gen_ok_mean','gen_ok_max']])
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.3,2.88),layout='constrained')
colors=['#006666','#a94718','#444679']
for j,m in enumerate(['pageentro','mean','max']):
 ax.plot(range(4),[st.mean(D['budget',b,m].values()) for b in (5,10,20,40)],marker='os^'[j],ms=4,color=colors[j],ls=['-','--',':'][j],label=['Page-EntroKV','Mean','Max'][j])
ax.axhline(st.mean(D['budget',100,'full'].values()),color='.35',ls='--',lw=1)
ax.text(.03,47.78,'Full cache',fontsize=8)
ax.set(xticks=range(4),xticklabels=['5','10','20','40'],ylabel='Mean score',xlabel='Target retention (%)',ylim=(38.8,48.8))
ax.legend(fontsize=7,loc='lower right',frameon=False)
ax.set_title('A   LongBench subset',loc='left',fontsize=10)
for f in sorted((LOGS / 'timing').glob('timing-*.json')):
 a=json.loads(f.read_text())
 for j,b in enumerate([1,2,4]):
  def pair(k,s):
   return [st.median(x[k] for x in a if x['batch']==b and x['steps']==s and x['method']==m) for m in ('full','pageentro')]
  y=[]
  for s in (64,128,256,512):
   u,v=pair('total_ms',s);y.append(100*(1-v/u))
  print(f,b,pair('decode_tps',512),pair('total_ms',512),y)
  if '32160' in f.name:bx.plot(range(4),y,color=colors[j],marker='os^'[j],ms=4,label='Batch '+str(b))
bx.axhline(0,color='.4',lw=.8);bx.set(xticks=range(4),xticklabels=['64','128','256','512'],xlabel='Decode steps',ylabel='Total time saved (%)')
bx.legend(fontsize=7,loc='upper left',frameon=False);bx.set_title('B   H200, 32,160 positions',loc='left',fontsize=10)
for a in (ax,bx):
 a.spines[['right','top']].set_visible(False);a.tick_params(labelsize=8)
 a.grid(axis='y',alpha=.2)
fig.savefig(FIGURES / 'tradeoffs.pdf',metadata={'Creator':'Matplotlib','CreationDate':None})

# Controls and additional reported quantities
aux=list(csv.DictReader(open(LOGS / 'longbench' / 'controls.csv')))
assert len(aux)==4200
q={(x['task'],int(x['index']),int(x['pct']),x['method']):x for x in aux if x['study']=='budget'}
assert len(q)==3900
for b in [5,10,20,40]:
 print('Realized %',b,100*st.mean(float(x['fraction']) for (t,i,p,m),x in q.items() if p==b and m=='pageentro'))
print('Dropped > 15',sum(int(x['dropped'])>15 for (t,i,p,m),x in q.items() if m=='full'))
for m,p in [('full',100),('pageentro',20)]:
 v=[x for x in aux if x['study']=='baseline' and x['method']==m]
 a=D['budget',p,m];c=D['baseline',p,m]
 assert len(v)==len(c)==60
 def ref(x):return q[x['task'],int(x['index']),p,m]
 assert all(x['input_hash']==ref(x)['input_hash'] for x in v)
 print('Repeat',m,'different outputs / different scores / shift',sum(x['output_hash']!=ref(x)['output_hash'] for x in v),sum(a[k]!=c[k] for k in c),st.mean(a[k]-c[k] for k in c))
a=D['budget',5,'pageentro'];b=D['budget',5,'mean']
print('5% PE wins / ties / losses',sum(a[k]>b[k] for k in a),sum(a[k]==b[k] for k in a),sum(a[k]<b[k] for k in a))
a=D['baseline',20,'pageentro'];b=D['baseline',20,'snapkv_gqa']
print('Qasper difference',st.mean(a[k]-b[k] for k in a if k[0]=='qasper'))
pilot=list(csv.DictReader(open(LOGS / 'longbench' / 'pilot.csv')))
assert len(pilot)==24
print('Pilot E32 - E1',sum(float(x['score'])*(1 if 'w32' in x['method'] else -1) for x in pilot)/12)
assert D['llama',100,'full'].keys()==D['qwen',100,'full'].keys()
assert not set(D['llama',100,'full']).intersection(D['budget',100,'full'])
for f in sorted((LOGS / 'ablations').glob('ablation-*.json')):
 rows=json.loads(f.read_text())['scores']
 for budget in sorted({x['budget'] for x in rows}):
  print(f,budget,{m:sum(x['correct'] for x in rows if x['budget']==budget and x['method']==m) for m in sorted({x['method'] for x in rows if x['budget']==budget})})


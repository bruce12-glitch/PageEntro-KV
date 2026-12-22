"""Finite consistency checks for the paper. No model or network needed."""
from itertools import combinations, combinations_with_replacement
from math import exp,log,isclose
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / 'logs'

def check_union(sets,T,k):
    r=len(sets)
    u=len(frozenset.union(*sets))/k
    edges=[(len(sets[i]&sets[j])/k,i,j) for i,j in combinations(range(r),2)]
    jbar=sum(w/(2-w) for w,i,j in edges)/len(edges)
    lo1=r*(1+jbar)/(1+(2*r-1)*jbar)
    lo2=r*r/(r+2*sum(w for w,i,j in edges))
    seen={0}
    tree=0
    while len(seen)<r:
        w,i,j=max(e for e in edges if (e[1] in seen)!=(e[2] in seen))
        seen.update((i,j))
        tree+=w
    hi=min(T/k,r-tree)
    assert lo1<=lo2+1e-10 and lo2<=u+1e-10 and u<=hi+1e-10
    if r==2: assert isclose(u,2/(1+jbar)) and isclose(u,hi)

n=0
for T in range(1,7):
    for k in range(1,T+1):
        pool=list(map(frozenset,combinations(range(T),k)))
        for r in range(2,5):
            for sets in combinations_with_replacement(pool,r):
                check_union(sets,T,k)
                n+=1
print("Theorem 1, exhaustive unordered set families with repetition:",n)
for f in sorted((LOGS / 'structural').glob('*-group_rows.csv')):
    rows=list(csv.DictReader(f.open()))
    for x in rows:
        for m in ('lastrow','snapkv'):
            r=7 if '7b' in f.name else 6
            j=1-float(x['dmean_'+m])
            assert r*(1+j)/(1+(2*r-1)*j)<=float(x['uor_'+m])+1e-9
            assert int(x['boundsok_'+m])==1
        assert float(x['uor_pooled'])==1
    print(f,len(rows),'stored checks passed, last-row fraction >= 2:',sum(float(x['uor_lastrow'])>=2 for x in rows)/len(rows))
for N in (2,8,128,4096):
    for delta in (0.001,0.1,0.9):
        p=[(1-delta)*v for v in (.1,.2,.3,.4)]+[delta/N]*N
        for a in (0.5,1,2,4):
            if a==1:
                assert isclose(-sum(v*log(v) for v in p),-sum(v*log(v) for v in p[:4])+delta*log(N/delta))
            else:
                H=log(sum(v**a for v in p))/(1-a)
                if a>1: assert H<=log(4)-a/(a-1)*log(1-delta)+1e-9
                else: assert H>=log(N)+a/(1-a)*log(delta)-1e-9
    for r in (2,7):
        for u in (.51,.9,1):
            for tau in (.5,1,2):
                h=-log(u*u+(1-u)**2/(N-1))
                factor=exp(-h/tau)
                D=(r-1)*N**(-1/tau)
                C=u**(2/tau)
                pooled=(u*factor+D/N)/(factor+D)
                mean=(u+(r-1)/N)/r
                assert u*C/(C+D)<=pooled+1e-12 and pooled<=u+(1-u)*D/(C+D)+1e-12
                assert u/r<=mean+1e-12 and mean<=u/r+(r-1)/(r*N**.5)+1e-12
print('Theorems 2 and 3, finite numerical examples passed')
# All histograms of 8 units on 6 positions, with 3 disjoint two-position pages.
def hist(n,t):
    if t==1:
        yield (n,)
    else:
        for i in range(n+1):
            for rest in hist(n-i,t-1): yield (i,)+rest
for p in hist(8,6):
    order=sorted(range(3),key=lambda b:-max(p[2*b:2*b+2]))
    for k in (1,2,3):
        for i,x in enumerate(p):
            if x*(k+1)>8: assert i//2 in order[:k]
print('Page survival checked on all six-position histograms of eight mass units')


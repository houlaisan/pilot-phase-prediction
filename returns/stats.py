"""Paired resampling sensitivities and old/new record diagnostics."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import wilcoxon
D=Path(__file__).resolve().parent
rng=np.random.default_rng(1712026)
def loss(a):return 2-2*np.cos(np.deg2rad(a))
def stats(a,b):
    return [len(a),np.mean(a),np.mean(b),100*(1-np.mean(b)/np.mean(a)),np.median(a-b),np.sum(a>b),wilcoxon(a-b,alternative='two-sided').pvalue]
def ratio(x):
    return 100*(1-x[...,1]/x[...,0])
t=pd.read_csv(D/'events.csv')
t=t[(t.n==4)&(t.group=='H')].copy()
t['lx']=loss(t.short);t['ly']=loss(t.triple)
r=t.groupby(['cohort','batch','record'])[['lx','ly']].mean().reset_index()
r['gain']=ratio(r[['lx','ly']].values)
r.to_csv(D/'records.csv',index=False)
s=[]
for cohort,x in t.groupby('cohort'):
    for batch,u in x.groupby('batch'):
        s.append([cohort,batch,'event',*stats(u.lx,u.ly)])
    a=r[r.cohort==cohort]
    s.append([cohort,'all','record',*stats(a.lx,a.ly)])
    if cohort!='new':continue
    g=a.groupby('batch')[['lx','ly']].mean()
    s.append([cohort,'all','batch',*stats(g.lx,g.ly)])
    means=g.values;assert len(means)==4
    print('omit one reload:',ratio((means.sum(axis=0)-means)/3))
    rec=a[['lx','ly']].values.reshape(4,8,2)
    bound=[]
    for rep in range(25):
        idx=rng.integers(4,size=(2000,4,1));sel=rng.integers(8,size=(2000,4,8))
        bound.extend(ratio(rec[idx,sel].mean(axis=(1,2))))
    print('two-level descriptive bootstrap',np.percentile(bound,[2.5,97.5]))
    pd.DataFrame({'omit_reload':g.index,'gain_pct':ratio((means.sum(axis=0)-means)/3)}).to_csv(D/'omit.csv',index=False)
    np.savetxt(D/'hierarchical_ci.txt',np.percentile(bound,[2.5,97.5]))
res=pd.DataFrame(s,columns='cohort batch unit N risk_pair risk_triple gain_pct median_delta wins p_value'.split())
res.to_csv(D/'inference.csv',index=False)
print(res.to_string(index=False))

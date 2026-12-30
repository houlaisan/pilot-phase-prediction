"""Frozen 62-layout ranking question and descriptive branch matches."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
p=pd.read_csv('predictions.csv').set_index('j').sort_index()
f=pd.read_csv('forecast.csv').set_index('j').sort_index()
np.testing.assert_allclose(f.peak,p.peak_rad,rtol=0,atol=1e-6)
np.testing.assert_allclose(f[['height','total']],p[['height','total']],rtol=1e-6,atol=1e-9)
ks=np.arange(1,33)
for j,r in p.iterrows():
    d=5*np.sin(ks*np.pi/64)**2+np.sin(ks*j*np.pi/64)**2
    assert d[int(r.kd)-1]<=d.min()+1e-12
    assert r.k==round(f.loc[j,'peak']*32/np.pi)
x=pd.concat([pd.read_csv(a) for a in sorted(Path('results').glob('b??.csv'))],ignore_index=True)
q=x.query("att==65 and variant=='center' and mode=='round' and kind=='scan'").copy()
assert len(q)==5952 and q.groupby('j').size().eq(96).all()
def rank(y,b):
    z=y.groupby('j').loss.mean().reindex(p.index)
    a=spearmanr(z,p.total).statistic
    h=spearmanr(z,p.height).statistic
    order=p.total.sort_values().index
    return dict(excluded=b,total=a,height=h,difference=a-h,low10=z.loc[order[:10]].mean(),
                high10=z.loc[order[-10:]].mean(),recall10=len(set(z.nsmallest(10).index)&set(order[:10]))/10)
r=pd.DataFrame([rank(q,'none')]+[rank(q[q.block!=b],b)for b in sorted(q.block.unique())])
print(r.to_string(index=False))
r.to_csv('rank.csv',index=False)
q.groupby('j').loss.mean().to_csv('loss_by_layout.csv')
t=q[q.dw.abs()>.05].join(p,on='j')
for k in ('kd','k'):
    t['hit_'+k]=(t.dw.abs()-t[k]*np.pi/32).abs()<=.025
t['continuous']=(t.dw.abs()-t.peak_rad).abs()<=.025
t.to_csv('off.csv',index=False)
print(len(t),'off-peak combinations, fixed, refit, continuous',t[['hit_kd','hit_k','continuous']].sum().tolist())
assert len(t)==333 and t[['hit_kd','hit_k','continuous']].sum().tolist()==[324,330,330]
assert r.iloc[0].difference<0

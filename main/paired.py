"""Equal retained sample budget, paired by reload. Run in a scratch copy."""
from metrics29 import read, stable, allocation, loss, here
from scipy.stats import t
import json, hashlib
import numpy as np
import pandas as pd

pairs, alloc = [], []
runs=sorted((here/'raw').glob('b??'))
assert len(runs)==12
for b in runs:
    ctx=json.loads((b/'test_context.json').read_text())
    meta=[json.loads(l) for l in (b/'frames.jsonl').read_text().splitlines()]
    assert [s['att'] for s in meta]==ctx['order']
    assert sorted(ctx['order'])==[55,55,65,65,75,75]
    for j,s in enumerate(meta):
        p=b/f'ddc{j}.bin'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==s['hash']
        raw=read(p)
        for code,z in [('raw',raw),('center',raw+.5+.5j)]:
            key=dict(block=b.name,slot=j,att=s['att'],code=code)
            for h in ([4,60,240] if s['att']==65 else [4]):
                for budget,errors in stable(z,s['att'],h):
                    if h!=4 and budget!=16:continue
                    for method,err in errors.items():
                        assert len(err)==58
                        pairs.append(dict(**key,h=h,budget=budget,method=method,risk=loss(err).mean()))
            for scheme,mode,fc,resid,vec in allocation(z,s['att'],True):
                assert len(vec)==8
                for win,v in enumerate(vec):
                    alloc.append(dict(**key,scheme=scheme,mode=mode,win=win,risk=v))
def stats(x,y):
    delta=x-y
    assert len(delta)==12 and np.isfinite(delta).all()
    r=t.ppf(.975,11)*np.std(delta,ddof=1)/np.sqrt(12)
    return dict(baseline=np.mean(x),candidate=np.mean(y),reduction_pct=100*(1-np.mean(y)/np.mean(x)),
                wins=int(np.sum(delta>0)),delta=np.mean(delta),lo=np.mean(delta)-r,hi=np.mean(delta)+r)

choices,rows=[],[]
pd.DataFrame(pairs).to_csv('risks.csv',index=False)
for (code,att,budget,h),g in pd.DataFrame(pairs).groupby(['code','att','budget','h']):
    v=g.pivot_table(index='block',columns='method',values='risk')
    ref=v.pop('triple').to_numpy()
    # With a one-step gap and one-step prediction, both lifts differ by
    # integer turns. Collapse this exact tie before comparing floating scores.
    for k in list(v):
        if k.startswith('slope_1_'):
            np.testing.assert_allclose(v[k],v[k.replace('slope','plain')],rtol=0,atol=1e-12)
            v.pop(k)
    a=v.to_numpy()
    # Each fold chooses ONE gap, split and slope option on the other 11 reloads.
    ix=np.array([np.delete(a,i,axis=0).mean(axis=0).argmin() for i in range(12)])
    pair=a[np.arange(12),ix]
    key=dict(code=code,att=att,budget=budget,h=h)
    rows.append(dict(**key,**stats(pair,ref)))
    for b,m,x,y in zip(v.index,v.columns[ix],pair,ref):
        choices.append(dict(**key,block=b,selected=m,pair=x,triple=y))
s=pd.DataFrame(rows)
s.to_csv('history_summary.csv',index=False)
pd.DataFrame(choices).to_csv('folds.csv',index=False)
print(s.query('att==65 and budget==16').to_string(index=False))
q=pd.DataFrame(alloc)
q.to_csv('allocation_windows.csv',index=False)
rows=[]
for (code,att,mode),g in q.groupby(['code','att','mode']):
    v=g.pivot_table(index='block',columns='scheme',values='risk')
    for scheme in ['theory','ladder']:
        rows.append(dict(code=code,att=att,mode=mode,scheme=scheme,**stats(v.equal.values,v[scheme].values)))
a=pd.DataFrame(rows)
a.to_csv('allocation_summary.csv',index=False)
print(a.query("code=='raw' and mode=='primary' and scheme=='theory'").to_string(index=False))

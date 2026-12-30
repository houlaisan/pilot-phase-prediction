"""Sensitivity only. The projection uses the whole frame, including future samples."""
from metrics29 import here, stable, read, clean, loss
import json, numpy as np, pandas as pd
rows=[]
for b in sorted((here/'raw').glob('b??')):
    for j,item in enumerate(map(json.loads,(b/'frames.jsonl').read_text().splitlines())):
        if item['att']!=65:continue
        z=clean(read(b/f'ddc{j}.bin'))
        budget,errors=next(stable(z,65,4))
        assert budget==16
        rows.append({'block':b.name,**{k:loss(e).mean() for k,e in errors.items()}})
q=pd.DataFrame(rows).groupby('block').mean()
t=q.pop('triple')
a=q.to_numpy()
ids=np.array([np.delete(a,i,axis=0).mean(axis=0).argmin() for i in range(len(t))])
pair=a[np.arange(len(t)),ids]
res=pd.DataFrame(dict(pair=pair,triple=t,selected=q.columns[ids]))
res.to_csv('line_check.csv')
change=100*(1-t.mean()/pair.mean())
print('40 kHz sensitivity, relative reduction (%)',change)
assert len(t)==12 and abs(change-70.3803212)<1e-5

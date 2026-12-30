"""Independent reference comparisons with keyed file layouts; exclude timing only."""
from pathlib import Path
import numpy as np,pandas as pd,sys,zipfile,io
R=Path(__file__).resolve().parent
from importlib.metadata import version
import platform
print(platform.platform(),platform.processor(),sys.version)
print({k:version(k) for k in ('numpy','pandas','scipy','python-flint','matplotlib')})
np.show_runtime()
rows=[]
def test(x,y,name,k):
 a=x.dtype.kind;b=y.dtype.kind
 assert x.shape==y.shape
 if a in 'iuf' and b in 'iuf':
  assert np.array_equal(np.isfinite(x),np.isfinite(y)) and np.array_equal(np.isnan(x),np.isnan(y))
  assert np.array_equal(np.isneginf(x),np.isneginf(y)) and np.array_equal(np.isposinf(x),np.isposinf(y))
  r=np.isfinite(x);p=x[r].astype(float);q=y[r].astype(float)
  delta=np.max(abs(p-q)/(1+abs(p)),initial=0)
  if a in 'iu':assert np.array_equal(x,y)
 else:delta=0. if np.array_equal(x.astype(str),y.astype(str)) else 1.
 rows.append([name,k,x.size,delta,int(delta>1e-9)])
with zipfile.ZipFile(R/'reference.zip') as z:
 for name in z.namelist():
  data=io.BytesIO(z.read(name));p=R/'code'/name
  if name.endswith('.npz'):
   with np.load(data) as x,np.load(p) as y:
    assert set(x.files)==set(y.files)
    for k in x.files:test(x[k],y[k],name,k)
  else:
   x=pd.read_csv(data,compression='gzip' if name.endswith('.gz') else None,low_memory=False)
   y=pd.read_csv(p,low_memory=False)
   assert x.columns.equals(y.columns) and x.shape==y.shape
   for k in x.columns:
    # Ball strings enclose the computed quantity. Verification is by the inequalities in the scripts.
    if x[k].dtype.kind=='O' and x[k].astype(str).str.startswith('[').all() and x[k].astype(str).str.contains(' +/- ',regex=False).all():
     for df in [x,y]:df[k]=df[k].map(lambda v:float(v.split()[0][1:]))
    if k not in ('sec','elapsed','seconds'):test(x[k].values,y[k].values,name,k)
t=pd.DataFrame(rows,columns='file field size max_scaled flag'.split())
t.to_csv(R/'comparison.csv',index=False)
print('files',t.file.nunique(),'fields',len(t),'values',t['size'].sum(),'max scaled',t.max_scaled.max(),'flagged',t.flag.sum())
print(t[t.flag>0].head(20))
assert not t.flag.sum()

"""Select and test across a prespecified 3 x 8 x 31 family. Bootstrap independent group vectors."""
import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import t
D=Path(__file__).parent
x=np.load(D/'pool.npz')['risk']
fit=x[:,:,0,...,:8].argmin(-1)
y=x[:,:,1]
diff=np.take_along_axis(y[...,:8],fit[...,None],axis=-1)[...,0]-y[...,8]
assert diff.shape==(32,3,4,2,8,31)
def intervals(v,seed):
 m=v.mean(0);se=v.std(0,ddof=1)/len(v)**.5
 assert se.min()>0
 u=(v-m)/se/len(v)
 rng=np.random.default_rng(seed)
 maxima=[]
 for _ in range(100):
  w=rng.multinomial(len(v),[1/len(v)]*len(v),size=500)
  maxima.append(np.max(np.abs(w@u),axis=1))
 c=np.quantile(np.concatenate(maxima),.95,method='higher')
 return m,se,c
rows=[]
for j,step in enumerate([1/32,1/4]):
 v=diff[:,:,:,j].reshape(32,-1)
 keys=list(__import__('itertools').product(['AWGN','5dB','10dB'],[1,2,4,8],range(20,56,5),range(31)))
 for seed in [112005,112006]:
  m,se,c=intervals(v,seed)
  q=pd.DataFrame(keys,columns='model block W fee'.split())
  q['step']=step;q['seed']=seed;q['c']=c
  q['mean']=m;q['sd']=se*32**.5;q['se']=se
  q['low']=m-c*se;q['high']=m+c*se
  w=t.ppf(1-.025/len(m),31)
  q['bon_lo']=m-w*se;q['bon_hi']=m+w*se
  q['wins']=(v>0).sum(0)
  rows.append(q)
  if seed==112005:
   print('step',step,'c',c)
   for k,z in q.groupby('block'):print(k,sum(z.low>0),sum(z.high<0),sum(z.bon_lo>0),sum(z.bon_hi<0))
   print(q[(q.model=='10dB')&(q.W==40)&(q.fee==18)][['block','mean','low','high','wins']]*[1,1e4,1e4,1e4,1])
pd.concat(rows).to_csv(D/'pooled.csv',index=False)
np.savez_compressed(D/'pool_delta',delta=diff,pair=fit+1)

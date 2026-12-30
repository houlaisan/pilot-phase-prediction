# Check Python estimates and intervals, without asserting any C++ comparison.
"""Audit the two independent RNG families, batch influence, and envelope decay."""
import csv,math,itertools,sys
import numpy as np
from pathlib import Path
from scipy.stats import t
from scipy.special import erfcx
if not __debug__:raise RuntimeError("do not use -O")
P=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve()if len(sys.argv)>1 else P.parent/'result'
def read(f):
 with f.open(encoding='utf-8-sig')as fp:return list(csv.DictReader(fp))
def save(name,x):
 with (P/name).open('w',encoding='utf-8-sig',newline='')as fp:csv.writer(fp).writerows(x)
def key(r):return int(r['h']),int(r['split_source']),float(r['gain'])
truth={key(r):float(r['delta'])for r in read(P/'quadrature.csv')}
data=[['rng','h','source','gain','quadrature','mean','SD','SE','lower','upper','lower_B28','upper_B28','z_mc','point_miss','B28_miss','opposite_means','positive_seeds','holm_signed_rank']]
for pref,rng,n in [('','PCG64DXSM',32),('repeat_','Philox',64)]:
 records=read(P/(pref+'paths.csv'))
 results={(int(r['seed']),int(r['h']),int(r['split_source']),float(r['multiplier']),int(r['site'])):float(r['python'])for r in records}
 assert len(results)==n*56
 seeds=sorted({k[0] for k in results})
 assert len(seeds)==n
 tmp=[]
 for r in read(P/(pref+'gains.csv')):
  a=key(r);x=truth[a]
  v=np.array([results[(s,)+a+(11,)]-results[(s,)+a+(10,)]for s in seeds])
  mu=v.mean();sd=v.std(ddof=1);se=sd/np.sqrt(n)
  assert abs(float(r['mean_11_minus_10'])-mu)<1e-14 and abs(float(r['sd'])-sd)<1e-14
  l,u=mu+se*t.ppf([.025,.975],n-1);d=se*t.ppf(1-.025/28,n-1)
  tmp.append([rng,*a,x,mu,sd,se,l,u,mu-d,mu+d,(mu-x)/se,int(x<l or x>u),int(abs(x-mu)>d),int(mu*x<0),int((v>0).sum()),r['holm']])
  if a[1]==11 and a[2]in (1,.25):print(rng,a,np.round(1e6*np.array([x,mu,sd,l,u,mu-d,mu+d]),3),int((v>0).sum()),'holm',r['holm'])
  if a[1:]==(11,1.):print('positive seeds',np.array(seeds)[v>0])
 print(rng,'miss, B28 miss, opposite',np.array([r[13:16] for r in tmp]).sum(axis=0))
 assert len(tmp)==28
 data.extend(tmp)
save('comparison.csv',data)
r=[r for r in read(D/'input/events.csv')if r['cohort']=='new' and r['group']=='H' and r['n']=='4']
b=np.array([x['batch']for x in r]);ids=sorted(set(b))
assert len(r)==320 and len(ids)==4 and all(sum(b==i)==80 for i in ids)
loss=4*np.sin(np.deg2rad(np.array([[float(x[k])for x in r]for k in ('short','triple')]))/2)**2
j=np.argmax(loss[0])
print('max event',b[j],r[j]['event'],loss[:,j])
out=[['batches','cap','exclude_global_max','n','sum_short','sum_triple','pooled_pct','mean_batch_pct','short_minus_triple','n_positive']]
for k in range(1,5):
 for grp in itertools.combinations(ids,k):
  for cap,drop in itertools.product([4.,.01],[0,1]):
   sel=np.isin(b,grp);sel[j]&=not drop
   x,y=np.minimum(loss[:,sel],cap)
   vals=[100*(1-y[b[sel]==i].sum()/x[b[sel]==i].sum())for i in grp]
   row=['+'.join(grp),cap,drop,len(x),x.sum(),y.sum(),100*(1-y.sum()/x.sum()),np.mean(vals),(x-y).mean(),(x>y).sum()]
   out.append(row)
   if (k==1 and (cap==4 and not drop or drop))or k==4:print(*row)
assert len(out)==61
save('subsets.csv',out)
bound=[['log_rho','eta','log10_mills_bound','leading_envelope','normalized_tail']]
for ell in (8,16,32,64,128,256,512,1024,2048,4096):
 for eta in (1+1/ell,1.1,1.5,2):
  bnd=ell**1.5*math.exp(-(eta-1)*ell)
  v=math.sqrt(math.pi*eta*ell)*erfcx(math.sqrt(eta*ell))
  assert 0<v<=1
  bound.append([ell,eta,(-eta*ell-.5*math.log(math.pi*eta*ell))/math.log(10),bnd,v])
save('envelope.csv',bound)
print('subsets and log-domain envelope tests',len(out)-1,len(bound)-1)

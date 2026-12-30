"""Recompute from the decoded tables in the R9 base, without assuming independent events."""
import pandas as pd,numpy as np,sys,itertools
from scipy.stats import wilcoxon
from pathlib import Path
D=Path(__file__).parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else D/'input'
ev=pd.read_csv(root/'events.csv')
h=pd.read_csv(root/'horizon_events.csv')
ch=lambda r:4*np.sin(np.radians(r)/2)**2
assert ((h.turns*h.h%h.d!=0)==h.changes_target).all()
v=h[(h.d==8)&(h.h==4)]
assert len(v)==320 and sum(v.turns!=0)==134 and v.changes_target.sum()==125
out=[]
for (cohort,n),a in ev[ev.group=='H'].groupby(['cohort','n']):
 x=ch(a.short);y=ch(a.triple)
 for cap in [4,1,.1,.01,.001]:
  b=pd.DataFrame(dict(x=x.clip(upper=cap),y=y.clip(upper=cap),id=(a.record if cohort=='original' else a.batch)))
  z=b.groupby('id')[['x','y']].mean();d=z.x-z.y
  changes=100*(b.x-b.y).mean()/b.x.mean()
  p=np.mean([abs(d@f)>=abs(d.sum())-1e-16 for f in itertools.product([-1,1],repeat=len(z))])
  out.append([cohort,n,cap,len(b),len(z),d.mean(),d.std(),int(sum(d>0)),p,changes,int(sum(x>cap)),int(sum(y>cap))])
  if cap==4 and cohort=='new' and n==4:
   assert len(b)==320 and sum(b.x>b.y)==179 and abs(d.max()/d.sum()-.9971)<5e-5 and p==.125
   keep=b.drop(b.x.idxmax())
   print('omission',100*(1-keep.y.mean()/keep.x.mean()),'max share',x.max()/x.sum(),'batch effect',d.values)
t=pd.DataFrame(out,columns='series n cap events units delta sd positive p_signflip saving pair_clipped triple_clipped'.split())
print(t[t.n==4].to_string(index=False));t.to_csv(D/'caps.csv',index=False)
v=pd.read_csv(root/'budget_by_record.csv')
v=v[(v.group=='H')&(v.spacing=='risk_d2')&(v.history==8)]
out=[]
for c,x in v.groupby('cost'):
 b=x.groupby('batch')[['pair','triple']].mean()
 p=32+2*c;s=[4,6,22-c]
 assert sum(s)+3*c==p and min(s)>0 and np.max(abs(x.alpha-c/p))<1e-12
 vals=[100*(1-y.triple.mean()/y.pair.mean()) for y in [b]+[b.drop(j) for j in b.index]]
 out.append([c,*s,p,c/p,*vals])
 if c in [12,14]:assert min(vals)<0<max(vals) and abs(vals[0]-{12:.89,14:-4.77}[c])<.005
pd.DataFrame(out,columns='c n1 n2 n3 total alpha gain drop1 drop2 drop3 drop4'.split()).to_csv(D/'charges.csv',index=False)
out=[]

from scipy.stats import t
f=ev.query('cohort=="new" and group=="H" and n==4')
a,b=ch(f.short).values,ch(f.triple).values
idx=f.batch.values
p=np.unique(idx)
out=[]
for k in [1,2,3,4]:
 for pick in itertools.combinations(p,k):
  i=np.isin(idx,pick)
  x,y=a[i],b[i]
  cap=np.unique(np.r_[0,x,y,4])
  vals=np.minimum(x[:,None],cap).sum(0)-np.minimum(y[:,None],cap).sum(0)
  j=np.flatnonzero(vals<=0)[-1]
  cut=cap[j]+(cap[j+1]-cap[j])*(-vals[j])/(vals[j+1]-vals[j])
  m=np.minimum(x,.01);n=np.minimum(y,.01)
  out.append(['+'.join(map(str,pick)),k,len(x),100*(1-y.sum()/x.sum()),100*(1-n.sum()/m.sum()),cut,len(cap)])
d=pd.DataFrame(out,columns='kept batches n benefit capped last_cross knots'.split())
d.to_csv(D/'clip.csv',index=False)
print(d.groupby('batches')[['benefit','capped','last_cross']].agg(['min','max']).to_string())
print(d.iloc[-1])
v=np.load(D/'pool_delta.npz')['delta']
orig=pd.read_csv(D/'pooled.csv')
out=[]
for step,h in zip([1/32,1/4],[0,1]):
 z=orig[(orig.step==step)&(orig.seed==112005)].copy()
 x=v[:,:,:,h].reshape(32,-1)
 n,d=x.shape
 y=x.mean(0);s=x.std(0,ddof=1)/n**.5
 assert np.max(abs(z['mean']-y))<1e-15
 u=t.ppf(1-.025/d,n-1)
 assert np.max(abs(z.bon_lo-y+u*s))<1e-15
 jack=(x.sum(0)-x)/31
 z['om_min']=jack.min(0);z['om_max']=jack.max(0)
 z['agree']=np.where(z.low>0,1,np.where(z.high<0,-1,0))
 z['strict']=np.where(y-u*s>0,1,np.where(y+u*s<0,-1,0))
 z['stable']=np.where(z.om_min>0,1,np.where(z.om_max<0,-1,0))
 out.append(z)
 if not h:
  for j,m in z.groupby('block'):
   print(j,[(sum(m[w]>0),sum(m[w]<0)) for w in ['agree','strict','stable']])
  print(z.query('W==40 and fee==18 and model=="10dB"')[['block','strict','om_min','om_max']])
pd.concat(out).to_csv(D/'jack.csv',index=False)
w=np.array([[1.,1.],[3.,3.]])
L=lambda phi:1-abs((w*np.exp(1j*phi)).sum(1)/w.sum(1))**2
one=L(np.array([[0.,0.],[0.,np.pi]]))
grid=np.arange(1,100)/100
arr=[]
for c in grid:
 two=L(np.array([[0.,2*np.arcsin(c**.5)]]*2))
 avg=(one-two).mean();ratio=np.average(one-two,weights=w.sum(1)**2)
 assert abs(avg-(.5-c))+abs(ratio-(.9-c))<1e-14
 arr.append([c,avg,ratio])
pd.DataFrame(arr,columns=['competitor','mean_gap','weighted_gap']).to_csv(D/'weight.csv',index=False)

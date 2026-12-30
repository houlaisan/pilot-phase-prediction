"""Paired ablation of (19). python -B ablate19.py"""
from pathlib import Path
from time import perf_counter
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.stats import t,wilcoxon
p=Path(__file__).parent;N=64;S=1+2/N;tau=2*np.pi
n=32768;out=[];fail=[];err=0.
def loss(a):return 4*np.sin(a/2)**2
for m in [14,8]:
 u=np.array([1,m])/N;v=2*u-1;c=1-v*v;k=np.arange(64)
 A=np.sin(np.pi*np.outer(k[1:],u))**2
 res=linprog(c,-A,-np.ones(63),method='highs')
 assert res.success and np.min(A@res.x)>1-1e-9
 y=res.x;rot=np.exp(-1j*tau*np.outer(u,k))
 for P in [420,900,4200,42000]:
  L=2*np.log(P)-.5*np.log(np.log(P));pi=L*y
  p0=(P-pi.sum())/66;pn=65*p0
  assert p0>0 and abs(pn+p0+pi.sum()-P)<1e-9
  for seed in range(52001,52017):
   now=perf_counter();rng=np.random.default_rng(seed)
   theta,omega=rng.uniform(-np.pi,np.pi,(2,n))
   z=(rng.normal(size=(n,4))+1j*rng.normal(size=(n,4)))/np.sqrt(2)
   mu=theta[:,None]+omega[:,None]*np.array([0,1,m,64])
   Y=np.exp(1j*mu)*(np.sqrt(np.r_[p0,pi,pn])+z)
   a,b=np.angle(Y[:,0]),np.angle(Y[:,3])
   gap=np.angle(np.exp(1j*(b-a)));target=theta+65*omega;e=b+gap/N-target
   obs=Y[:,1:3]*np.exp(-1j*(a[:,None]+gap[:,None]*u))*np.sqrt(pi)
   h=(obs.real@rot.real-obs.imag@rot.imag).argmax(1)
   def corr(j):return S/P*((obs*rot[:,j].T).imag@v)
   principal=loss(e);adjust=loss(e+corr(np.zeros(n,dtype=int)))
   raw=loss(e+tau*h/N);joint=loss(e+tau*h/N+corr(h))
   oracle=(np.rint((N*omega+np.angle(np.sqrt(pn)+z[:,3])-np.angle(np.sqrt(p0)+z[:,0])-gap)/tau).astype(int)%64)
   o=loss(e+tau*oracle/N);oc=loss(e+tau*oracle/N+corr(oracle))
   ix=np.arange(128);pred=a[ix,None,None]+(gap[ix,None,None]+tau*k[:,None])*u
   j2=(abs(Y[ix,1:3][:,None,:]-np.sqrt(pi)*np.exp(1j*pred))**2).sum(2).argmin(1)
   assert np.array_equal(j2,h[ix])
   t2=pred[ix,j2,:]
   correction=S/P*np.sum(np.sqrt(pi)*v*abs(Y[ix,1:3])*np.sin(np.angle(Y[ix,1:3])-t2),axis=1)
   alt=abs(np.exp(1j*(b[ix]+(gap[ix]+tau*j2)/N+correction))-np.exp(1j*target[ix]))**2
   err=max(err,np.max(abs(alt-joint[ix])))
   slip=(h!=oracle)
   for j in np.where(slip)[0][:12]:fail.append([m,P,seed,j,h[j],oracle[j],raw[j],joint[j]])
   out.append([m,P,seed,n,p0,*pi,pn,*y,c@y,slip.sum(),principal.mean(),adjust.mean(),raw.mean(),joint.mean(),o.mean(),oc.mean(),np.mean(raw-joint),np.mean(raw-joint,where=~slip),perf_counter()-now])
df=pd.DataFrame(out,columns='m P seed n p0 p1 pm p64 y1 ym C wrong principal correction_only lift_only both true_lift_no_corr true_lift_corr delta delta_on_true_lift elapsed'.split())
assert len(df)==128 and err<3e-12
df.to_csv(p/'R11_19_seeds.csv',index=False)
pd.DataFrame(fail,columns='m P seed index lift oracle raw corrected'.split()).to_csv(p/'R11_19_failed_examples.csv',index=False)
rows=[]
for (m,P),g in df.groupby(['m','P']):
 for i,j in [('principal','correction_only'),('principal','lift_only'),('principal','both'),('lift_only','both'),('correction_only','both'),('true_lift_no_corr','true_lift_corr')]:
  a=g[i].values;b=g[j].values;d=a-b;h=t.ppf(.975,15)*np.std(d,ddof=1)/4
  rows.append([m,P,i,j,n,len(g),g.wrong.sum(),a.mean(),b.mean(),d.mean(),d.std(ddof=1),d.mean()-h,d.mean()+h,wilcoxon(d).pvalue,int(sum(d>0)),100*(1-b.mean()/a.mean())])
tab=pd.DataFrame(rows,columns='m P first second n seeds wrong first_mean second_mean delta_mean sd lo hi p n_positive reduction_pct'.split())
tab.to_csv(p/'R11_19_contrasts.csv',index=False)
print('independent max absolute difference',err,'cases',128*len(df),'rows',len(df),len(tab))
print(tab.query('first=="lift_only"').to_string(index=False))
print(df.groupby(['m','P'])[['p0','C','delta_on_true_lift']].mean())
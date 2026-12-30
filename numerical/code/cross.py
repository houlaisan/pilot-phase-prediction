"""Independent check. Direct sector enumeration and polar quadrature, including both displaced-energy counterfactuals."""
from pathlib import Path
import numpy as np,pandas as pd
import math,time,os,concurrent.futures as ft
from scipy.special import ndtr,ive,roots_legendre
from scipy.stats import t,wilcoxon
D=Path(__file__).parent
def angle_fft(p):
 th=np.arange(4096)*2*np.pi/4096
 b=np.sqrt(p)*np.cos(th)
 z=np.exp(-p)+2*np.sqrt(np.pi)*b*np.exp(-p*np.sin(th)**2)*ndtr(np.sqrt(2)*b)
 out=np.fft.rfft(z).real/4096
 assert abs(out[0]-1)<5e-13
 return out
def polar(P,h,m,q,p0):
 r=h/12;S=1+2*r;u=m/12;M=12//math.gcd(m,12)
 a=angle_fft(p0);b=angle_fft(P-q-p0)
 n=np.arange(-1100,1101);n=n[(n*m-h)%12==0]
 k=(m*n-h)//12
 A=a[abs(n-k)]*b[abs(1-k)]
 t,w=roots_legendre(128);lb=max(0,np.sqrt(q)-9);ub=np.sqrt(q)+9
 R=lb+(ub-lb)*(t+1)/2
 v,w1=roots_legendre(400);v*=np.pi/M
 # theta sector and radius are integrated directly, with no Taylor series.
 B=ive(abs(n)[:,None],2*R[None,:]*np.sqrt(q))
 C=(np.exp(1j*S*(2*u-1)*np.sqrt(q)/P*R[:,None]*np.sin(v))*w1/2)@np.exp(-1j*v[:,None]*n)
 g=(A[:,None]*B*C.T.real).sum(0)
 return 2-2*np.sum(g*R*(ub-lb)*w*np.exp(-(R-np.sqrt(q))**2))
def sim(seed):
 start=time.perf_counter();n=131072
 rng=np.random.default_rng(seed)
 a0,om=rng.uniform(-np.pi,np.pi,size=(2,n))
 z=(rng.normal(size=(3,n))+1j*rng.normal(size=(3,n)))/np.sqrt(2)
 records=[]
 for h in [2,10]:
  r=h/12;S=1+2*r
  for q,p0 in powers[h]:
   a=np.angle(np.sqrt(p0)*np.exp(1j*a0)+z[0])
   b=np.angle(np.sqrt(480-q-p0)*np.exp(1j*(a0+12*om))+z[2])
   v=b-a;ref=a0+(12+h)*om
   for m in [10,11]:
    u=m/12
    obs=np.sqrt(q)*np.exp(1j*(a0+m*om))+z[1]
    # enumerate physical candidate distances from the noisy phasor
    slopes=(v[:,None]+2*np.pi*np.arange(12//math.gcd(12,m)))/12
    ix=np.argmin(abs(obs[:,None]-np.sqrt(q)*np.exp(1j*(a[:,None]+m*slopes))),axis=1)
    w=(v+2*np.pi*ix)/12
    e=b+h*w-ref
    y=e+S*(2*u-1)*np.sqrt(q)/480*(obs*np.exp(-1j*(a+m*w))).imag
    records.append([seed,h,m,q,np.mean(2-2*np.cos(e)),np.mean(2-2*np.cos(y)),time.perf_counter()-start])
 return records
sites=pd.read_csv(D/'free.csv')
powers={h:[(v.pm,v.p0) for v in sites.query('h==@h and m in [11,10]').itertuples()][::-1] for h in (2,10)}
env=pd.read_csv(D/'free_effect.csv')
if __name__=='__main__':
 z=[]
 for p in sites.itertuples():
  b=polar(480,p.h,p.m,p.pm,p.p0)
  z.append([480,p.h,p.m,p.pm,p.loss,b,b-p.loss])
 d=pd.DataFrame(z,columns='P h m energy envelope polar diff'.split())
 d.to_csv(D/'polar.csv',index=False)
 print('12 polar integrals max discrepancy',d['diff'].abs().max(),flush=True)
 assert len(z)==12 and d['diff'].abs().max()<5e-11
 with ft.ProcessPoolExecutor(int(os.environ.get('TSP_JOBS','3'))) as pool:
  data=sum(pool.map(sim,range(124001,124033)),[])
 a=pd.DataFrame(data,columns='seed h m q lift correct sec'.split())
 a.to_csv(D/'paired_paths.csv',index=False)
 stats=[]
 for row in env.itertuples():
  def pick(m,q):return a[(a.h==row.h)&(a.m==m)&(abs(a.q-q)<1e-7)]
  i,j={'tuned':(0,1),'full':(0,0),'target':(1,1),'exchange':(1,0)}[row.split]
  u,v=pick(11,powers[row.h][i][0]),pick(10,powers[row.h][j][0])
  assert (u.seed.values==v.seed.values).all() and len(u)==32
  for key in ['lift','correct']:
   s=u[key].values;tgt=v[key].values;diff=s-tgt
   mu=diff.mean();sd=diff.std(ddof=1);wd=t.ppf(.975,31)*sd/np.sqrt(32)
   stats.append([row.h,row.split,key,mu,sd,mu-wd,mu+wd,100*mu/s.mean(),int(sum(diff>0)),wilcoxon(diff).pvalue,row.full-row.target])
 b=pd.DataFrame(stats,columns='h design stage mean sd lo hi pct wins p theory_correct'.split())
 print(b.to_string(index=False))
 b.to_csv(D/'mc.csv',index=False)

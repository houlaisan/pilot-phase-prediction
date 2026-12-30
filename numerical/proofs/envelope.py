"""Phase harmonics, radial recurrence, continuous energy search. See envelope.md."""
import math,time,os,itertools
import numpy as np,pandas as pd
from scipy.special import ive
from scipy.fft import dct
from numpy.polynomial import chebyshev as ch
from pathlib import Path
import concurrent.futures as ft
D=Path(__file__).parent
def moment(p,n):
 p=np.atleast_1d(p).reshape(-1,1);n=np.abs(np.atleast_1d(n)).reshape(1,-1)
 v=np.sqrt(np.pi*p)/2*(ive((n-1)/2,p/2)+ive((n+1)/2,p/2))
 v[:,(n==0).ravel()]=1.
 assert np.isfinite(v).all()
 return v
def harmonics(P,h,m,t=15):
 N=math.ceil(t*np.sqrt(P));n=np.arange(-N,N+1)
 n=n[(m*n-h)%12==0]
 return n,(m*n-h)//12
def risk(P,h,m,x,order=20,cut=15):
 x=np.atleast_1d(x)
 assert ((x>0)&(x<np.pi/2)).all()
 n,k=harmonics(P,h,m,cut);M=12//math.gcd(12,m)
 q=P*np.sin(x)**2;r=h/12.;S=1+2*r
 A=moment((P-q)*r/S,k-n)*moment((P-q)*(1+r)/S,1-k)
 t=np.sqrt(q)[:,None];beta=S*(2*m/12-1)*t/P
 loc=np.abs(n);z=np.arange(max(loc)+order+2)
 v=moment(q,z)
 v1=t*.5*((z[1:-1]+1)*v[:,:-2]+(z[1:-1]-1)*v[:,2:])/z[1:-1]
 w=np.sinc(n/M)[None,:]*v[:,loc]
 v=v[:,1:];fac=np.ones_like(beta)
 for j in range(1,order+1):
  cj=sum((-1)**l*math.comb(j,l)*np.sinc((n-j+2*l)/M) for l in range(j+1))/2**j
  fac=fac*beta/j
  w+=fac*v1[:,loc-1]*cj[None,:]
  if j<order:v,v1=v1,t*v1[:,1:]+.5*(z[1:v1.shape[1]]+j+1)*v[:,:v1.shape[1]-1]
 return 2-2*(w*A).sum(1)
def panel_min(c):
 xx=ch.chebroots(ch.chebder(c))
 y=np.r_[-1.,1.,xx.real[(abs(xx.imag)<1e-8)&(abs(xx.real)<1.)]]
 yy=ch.chebval(y,c);j=yy.argmin()
 r=np.arange(len(c));H=sum(abs(c)*r**2*(r**2-1)/3)
 stack=[(-1.,1.)];leaves=0;slack=np.inf
 while stack:
  p,q=stack.pop()
  lb=min(ch.chebval(p,c),ch.chebval(q,c))-H*(q-p)**2/8
  if lb<yy[j]-1e-11:
   assert q-p>1e-12
   mid=(p+q)/2;stack.extend([(p,mid),(mid,q)])
  else:leaves+=1;slack=min(slack,lb)
 return y[j],yy[j],leaves,slack
def fit(tup):
 P,h,m=tup;st=time.perf_counter()
 count=math.ceil(np.pi*np.sqrt(P)/4)
 pieces=np.linspace(0,np.pi/2,count+1)
 out=[];errors=[]
 for j,(l,u) in enumerate(zip(pieces,pieces[1:])):
  z=.5*(l+u);r=.5*(u-l);n=25
  x=z+r*np.cos(np.pi*(np.arange(n)+.5)/n)
  f=risk(P,h,m,x)
  c=dct(f,type=2)/n;c[0]/=2
  arg,y,leaves,lo=panel_min(c)
  tests=np.array([-.77,.062,.84])
  err=max(abs(ch.chebval(tests,c)-risk(P,h,m,z+r*tests,24,17)))
  errors.append(err)
  out.append([P,h,m,j,l,u,z+r*arg,y,lo,leaves,err,*c])
 best=min(out,key=lambda z:z[7])
 x=best[6]
 return out,[P,h,m,math.gcd(m,12),count,x,P*math.sin(x)**2,best[7],min(v[8] for v in out),max(errors),time.perf_counter()-st]
if __name__=='__main__':
 jobs=list(itertools.product([240,480,960,1920,3840],[2,10],[1,2,5,7,10,11]))
 start=time.perf_counter();p=[];g=[]
 with ft.ProcessPoolExecutor(int(os.environ.get('TSP_JOBS','3'))) as ex:
  for a,b in ex.map(fit,jobs):
   p+=a;g.append(b)
   if len(g)%6==0:print('sites',len(g),'elapsed',time.perf_counter()-start,'error',max(r[-2] for r in g),flush=True)
 a=pd.DataFrame(p,columns='P h m panel left right argmin value lower leaves error'.split()+['c'+str(i) for i in range(25)])
 b=pd.DataFrame(g,columns='P h m gcd panels x energy value lower error sec'.split())
 assert len(g)==60 and b.error.max()<1e-10 and min(b.value)>0
 a.to_csv(D/'pieces.csv.gz',index=False)
 b.to_csv(D/'minima.csv',index=False)
 c=[]
 for (P,h),q in b.groupby(['P','h']):
  w,z=[r.iloc[r.value.argmin()] for _,r in q.groupby('gcd')]
  for name,x,y in [('tuned',w.x,z.x),('full_power',w.x,w.x),('target_power',z.x,z.x),('exchanged',z.x,w.x)]:
   a1,a2=[risk(P,h,int(y1.m),x1,24,17)[0] for y1,x1 in ((w,x),(z,y))]
   c.append([P,h,name,int(w.m),int(z.m),P*np.sin(x)**2,P*np.sin(y)**2,a1,a2,(1-a2/a1)*100])
 z=pd.DataFrame(c,columns='P h design mf mt pf pt full target pct'.split())
 z.to_csv(D/'continuous.csv',index=False)
 print('panels',len(a),'max node check',b.error.max(),'max polynomial gap',max(b.value-b.lower))
 print(z[z.design.isin(['tuned','full_power'])].to_string(index=False))

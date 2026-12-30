"""Joint continuous search at 480. See free.md."""
import math,time,os,itertools
import numpy as np,pandas as pd
from scipy.special import ive
from scipy.fft import dctn
from scipy.optimize import minimize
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
def surface(h,m,x,y,order=20,cut=15):
 P=480
 x=np.atleast_1d(x);y=np.atleast_1d(y)
 n,k=harmonics(P,h,m,cut);M=12//math.gcd(12,m)
 q=P*np.sin(x)**2;r=h/12.;S=1+2*r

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

 p=(P*np.cos(x)**2)[:,None]
 first=p*np.sin(y)**2;last=p*np.cos(y)**2
 def fac(p,t):
  ids,ind=np.unique(abs(t),return_inverse=True)
  return moment(p.ravel(),ids).reshape(*p.shape,-1),ind
 a,i=fac(first,k-n);b,j=fac(last,1-k)
 out=np.zeros_like(first)
 for z in range(len(n)):out+=w[:,z,None]*a[:,:,i[z]]*b[:,:,j[z]]
 return 2-2*out
def solve(arg):
 h,m=arg
 l=math.ceil(np.pi*np.sqrt(480)/4);n=25
 edge=np.linspace(0,np.pi/2,l+1);s=edge[1]/2
 nodes=(edge[:-1]+s)[:,None]+s*np.cos(np.pi*(np.arange(n)+.5)/n)
 x=nodes.flatten()
 r=surface(h,m,x,x)
 i,j=np.unravel_index(r.argmin(),r.shape)
 res=minimize(lambda u:surface(h,m,*u,24,17).item(),[x[i],x[j]],method='Nelder-Mead',bounds=((1e-8,np.pi/2-1e-8),)*2,options=dict(xatol=2e-8,fatol=1e-14))
 assert res.success
 X,Y=res.x;val=res.fun
 q=480*np.sin(X)**2;p=(480-q)*np.sin(Y)**2
 co=dctn(r.reshape(l,n,l,n).transpose(0,2,1,3),type=2,axes=(-2,-1))/n**2
 co[:,:,0,:]*=.5;co[:,:,:,0]*=.5
 v=np.arange(n)**2;sec=v*(v-1)/3
 panels=[]
 for a in range(l):
  for b in range(l):
   c=co[a,b];hx,hy=np.sum(abs(c)*sec[:,None]),np.sum(abs(c)*sec[None,:])
   rough=c[0,0]*2-np.sum(abs(c));lb=1e20
   if rough>val:panels.append([h,m,a,b,0,rough,hx,hy]);continue
   stack=[(-1.,1.,-1.,1.)];leaves=0
   def point(x,y):
    return np.cos(np.arange(n)*math.acos(x))@c@np.cos(np.arange(n)*math.acos(y))
   while stack:
    x0,x1,y0,y1=stack.pop()
    l1=hx*(x1-x0)**2;l2=hy*(y1-y0)**2
    w=min(point(i,j) for i in (x0,x1) for j in (y0,y1))-(l1+l2)/8
    if w<val-1e-9:
     assert x1-x0>1e-11 and y1-y0>1e-11,(h,m,w,val)
     if l1>=l2:
      mid=(x1+x0)*.5;stack.extend([(x0,mid,y0,y1),(mid,x1,y0,y1)])
     else:
      mid=(y1+y0)*.5;stack.extend([(x0,x1,y0,mid),(x0,x1,mid,y1)])
    else:lb=min(lb,w);leaves+=1
   panels.append([h,m,a,b,leaves,lb,hx,hy])
 a,b=min(l-1,int(X/(2*s))),min(l-1,int(Y/(2*s)))
 err=abs(ch.chebval2d((X-edge[a])/s-1,(Y-edge[b])/s-1,co[a,b])-val)
 assert err<1e-10 and min(v[-3] for v in panels)>=val-1.0001e-9
 return [h,m,math.gcd(12,m),X,Y,p,q,480-p-q,val,err,min(v[-3] for v in panels)],panels
def evaluate(h,m,p,q):
 return surface(h,m,math.asin(np.sqrt(q/480)),math.asin(np.sqrt(p/(480-q))),24,17).item()
if __name__=='__main__':
 jobs=list(itertools.product([2,10],[1,2,5,7,10,11]))
 data=[];panels=[]
 with ft.ProcessPoolExecutor(int(os.environ.get('FREE_JOBS','3'))) as ex:
  for row,part in ex.map(solve,jobs):
   print(row,flush=True);data.append(row);panels+=part
 q=pd.DataFrame(data,columns='h m gcd x y p0 pm p12 loss check lower'.split())
 q.to_csv(D/'free.csv',index=False)
 pd.DataFrame(panels,columns='h m i j leaves lower xx yy'.split()).to_csv(D/'free_panels.csv',index=False)
 trials=[]
 for h,g in q.groupby('h'):
  f,t=[a.iloc[a.loss.argmin()] for _,a in g.groupby('gcd')]
  for tag,u,v in [('tuned',f,t),('full',f,f),('target',t,t),('exchange',t,f)]:
   l1=evaluate(h,int(f.m),u.p0,u.pm);l2=evaluate(h,int(t.m),v.p0,v.pm)
   trials.append([h,tag,int(f.m),int(t.m),l1,l2,100*(1-l2/l1)])
 v=pd.DataFrame(trials,columns='h split fullsite targetsite full target saving'.split())
 print(v);v.to_csv(D/'free_effect.csv',index=False)

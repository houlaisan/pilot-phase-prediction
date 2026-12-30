"""Fixed-design target action. Use Python 3.11+, the archive requirements, no -O."""
import csv,sys,math,os,time,platform,itertools,hashlib,json,zipfile
from pathlib import Path
import numpy as np
from scipy.special import ive,i0e,i1e,roots_hermite
from scipy.stats import t
if not __debug__:raise RuntimeError('Run without -O')
P=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else P.parent/'result'
def load(path):
 with path.open('r',encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def save(name,data):
 with (P/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:csv.writer(f).writerows(data)
def powers():
 return {(int(r['h']),int(r['m'])):np.array([float(r[k]) for k in ('p0','pm','p12')]) for r in load(D/'free.csv') if int(r['m']) in (10,11)}
arms=list(itertools.product((2,10),(10,11),(10,11)))
def harmonics(h,m,cut):
 M=12//math.gcd(m,12)
 n=np.arange(-cut,cut+1)
 n=n[(m*n-h)%12==0]
 k=(m*n-h)//12
 assert len(n)>0 and np.all(np.diff(n)==M)
 return M,n,np.abs(np.array([k-n,n,1-k]))
def weights(z,o):
 # each column is a separate radius; scale cancels in each ratio
 return (ive(o[None,:],z[:,None])/i0e(z)[:,None])
def coeffs(p,h,m,cut,R,axes):
 M,n,order=harmonics(h,m,cut)
 V=[weights(2*np.sqrt(p[i])*R[i],order[i])for i in range(3)]
 if axes:
  a=np.einsum('in,jn,kn->ijkn',*V).reshape(-1,len(n))
  rm=np.broadcast_to(R[1][None,:,None],(len(R[0]),len(R[1]),len(R[2]))).ravel()
 else:
  a=V[0]*V[1]*V[2];rm=R[1]
 return a,n,M,rm
def conditional(p,h,m,cs,L):
 a,n,M,rad=cs
 assert len(n)<L
 step=2*np.pi/(M*L)
 v=(np.arange(L)+.5-L/2)*step
 # G(v) = first target numerator in the rotated frame relative to independent
 # uniform angles given the radii. Its integral requires no data normalizer.
 shift=np.exp(1j*n*v[0]);rot=np.exp(1j*n[0]*step*np.arange(L))
 phase=(1+h/6)*(m/6-1)*np.sqrt(p[1])/480*np.sin(v)
 out=np.empty((len(rad),3))
 for start in range(0,len(rad),256):
  k=slice(start,start+256)
  y=np.fft.ifft(a[k]*shift,n=L,axis=1)*L*rot
  q=rad[k,None]*phase
  out[k,0]=2-2*abs(y).mean(axis=1)
  out[k,1]=2-2*(np.cos(q)*y.real+np.sin(q)*y.imag).mean(axis=1)
  out[k,2]=2-2*y.real.mean(axis=1)
 assert np.all(out[:,0]>=-1e-9) and np.all(out[:,1:]>=out[:,0,None]-1e-10)
 return out
def integrate(p,h,m,degree,cut,L):
 x,w=roots_hermite(degree);r=np.sqrt(p[:,None])+x
 # Rice(r)=2r exp(-(r-sqrt(p))^2) i0e(2r sqrt(p))
 wt=2*np.maximum(0,r)*i0e(2*r*np.sqrt(p[:,None]))*w
 r=np.maximum(0,r)
 mass=abs(np.prod(wt.sum(axis=1))-1)
 assert mass<1e-10
 W=np.einsum('i,j,k->ijk',*wt).ravel()
 return W@conditional(p,h,m,coeffs(p,h,m,cut,r,True),L),mass
def direct(p,h,m):
 # Independent one-dimensional slope integration after analytic intercept removal
 out=[]
 w=2*np.pi*(np.arange(4096)+.163)/4096
 design=np.exp(-1j*np.outer([0,m,12],w));target=np.exp(1j*(12+h)*w)
 for delta in [(-1.,0.,.75),(0.,0.,0.),(.25,.5,-.75)]:
  R=(np.sqrt(p)+np.array(delta))[:,None];z=2*np.sqrt(p)*R.ravel()
  a,n,M,rad=coeffs(p,h,m,320,R,False)
  for frac in [-.99,-.61,-.25,0.,.17,.91,1.]:
   v=frac*np.pi/M
   Q=(z*np.exp(1j*np.array([0,v,0])))@design
   az=abs(Q)
   truth=(target*Q/np.maximum(az,1e-200)*i1e(az)*np.exp(az-z.sum())).mean()/np.prod(i0e(z))
   pred=a[0]@np.exp(1j*n*v)
   out.append([*delta,frac,pred.real,pred.imag,truth.real,truth.imag,abs(pred-truth)])
 return out
def quad():
 pp=powers()
 qs=[['h','source','m','order','cut','angles','target','corrected','lift','mass_error','seconds']]
 check=[['h','source','m','dr0','drm','drN','fraction','series_re','series_im','direct_re','direct_im','diff']]
 for h,b,m in arms:
  p=pp[h,b]
  assert abs(p.sum()-480)<1e-9 and p.min()>0
  check.extend([h,b,m,*r]for r in direct(p,h,m))
  for cfg in [(14,200,256),(22,320,512),(22,320,1024)]:
   start=time.perf_counter()
   x,err=integrate(p,h,m,*cfg)
   qs.append([h,b,m,*cfg,*x,err,time.perf_counter()-start])
  print(h,b,m,np.round(x*1e6,5),'max gap',np.max(abs(np.array(qs[-3][6:9])-x)),flush=True)
 save('fixed',qs);save('direct',check)
 print('complex check',len(check)-1,max(x[-1] for x in check[1:]))
 assert max(x[-1]for x in check[1:])<1e-8
if __name__=='__main__':quad()

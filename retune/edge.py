"""Post-search diagnostic. Shift the interior floor near h=10,m=10.
Use Gauss-Laguerre in squared interior radius for the weak pilot."""
from grid import *
from scipy.special import roots_laguerre,i0e
def weak(p,n,b,L):
 x,w=f.roots_hermite(n);r=np.sqrt(p[[0,2],None])+x
 wt=2*r*i0e(2*r*np.sqrt(p[[0,2],None]))*w
 z,u=roots_laguerre(b)
 wt1=u*np.exp(-p[1]+2*np.sqrt(p[1]*z))*i0e(2*np.sqrt(p[1]*z))
 W=np.einsum('i,j,k->ijk',wt[0],wt1,wt[1]).ravel()
 mass=abs(W.sum()-1);assert mass<1e-10
 cs=f.coeffs(p,10,10,206,[r[0],np.sqrt(z),r[1]],True)
 return W@f.conditional(p,10,10,cs,L),mass
def run():
 out=[['p0','pm','p12','order','nodes','angles',*tags,'norm_err','seconds']]
 for a,b in itertools.product(range(128,169,8),[8,16,24,32]):
  p=np.array([a,b,480-a-b])
  for k in [(7,52,128),(9,76,256)]:
   start=time.perf_counter();v,y=weak(p,*k)
   out.append([*p,*k,*v,y,time.perf_counter()-start])
 f.save('edge',out)
 tab=np.array(out[1:]);print('Haar difference',abs(tab[::2,6]-tab[1::2,6]).max())
 for b in [8,16,24,32]:
  print('pm',b,min((a[6],a[0])for a in out[1:] if a[1]==b and a[3]==9))
def crossing():
 out=[['N','h','fraction','alpha','root','brent','absolute','left','right','seconds']]
 from scipy.optimize import brentq
 for N in [2,3,4,8,12,16,32,64]:
  for h in range(1,N):
   r=h/N;B=1+r;u=(N+1)/(N-1);a0=B/(3+4*r)
   for rel in [.01,.1,.25,.5,.75,.95,.99,.9999]:
    start=time.perf_counter();a=a0*rel;z=(1-2*a)*r/(1+2*r);F=1-2*a-z;H=1-3*a-z
    A=B*B*u*u*H/F;L=2*r*B*u+B*B*a/F
    s=2*r*r/(L+math.sqrt(L*L-4*A*r*r))
    c=r/(B*u)
    def delta(t):return r*r/t+B*B*H/F-(B+r*u)**2/(t*u*u+1)
    alt=brentq(delta,c*1e-6,c,xtol=1e-16)
    left=delta(s/2);right=delta((s+c)/2)
    assert left>0>right and 0<s<c and abs(alt-s)<1e-11
    out.append([N,h,rel,a,H*s,H*alt,H*abs(s-alt),left,right,time.perf_counter()-start])
 f.save('roots',out);print('roots',len(out)-1,max(x[6] for x in out[1:]))
if __name__=='__main__':crossing();run()

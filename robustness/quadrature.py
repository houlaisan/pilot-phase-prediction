"""Gain contrasts via endpoint moments and the Fourier series of exp(i z sin t)."""
from pathlib import Path
import sys,csv,math,itertools,numpy as np
from scipy.special import ive,jv,roots_legendre
from scipy.optimize import brentq
if not __debug__:raise RuntimeError('Do not use -O')
P=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve()if len(sys.argv)>1 else P.parent/'result'
def read(f):
 with f.open(encoding='utf-8-sig')as fp:return list(csv.DictReader(fp))
def save(name,x):
 with (P/name).open('w',encoding='utf-8-sig',newline='')as fp:csv.writer(fp).writerows(x)
def moment(p,n):
 # m=0 is one, including when scipy represents the negative half-integer
 u=np.abs(n)*.5
 y=np.sqrt(np.pi*p)*.5*(ive(u-.5,p/2)+ive(u+.5,p/2))
 return np.where(n==0,1.,y)
def prepare(h,m,pp,cuts):
 p,q,r=pp;N,B,J=cuts
 M=12//math.gcd(m,12);n=np.arange(-N,N+1);n=n[(m*n-h)%12==0]
 k=(m*n-h)//12
 x,w=roots_legendre(B);ub=np.sqrt(q)+12;rad=ub*(x+1)/2
 ef=moment(p,k-n)*moment(r,1-k)
 mix=ive(abs(n[:,None]),2*np.sqrt(q)*rad[None,:])*ef[:,None]
 ell=np.arange(-J,J+1)
 sinc=np.sinc((ell[:,None]-n[None,:])/M)
 proj=(sinc@mix)*(w*ub*rad*np.exp(-(rad-np.sqrt(q))**2))
 scale=(1+h/6)*(m/6-1)*np.sqrt(q)*rad/480
 def risk(t):
  return 2-2*np.sum(proj*jv(ell[:,None],scale[None,:]*t))
 return risk
free=read(D/'free.csv')
powers={(int(a['h']),int(a['m'])):tuple(float(a[k])for k in ('p0','pm','p12'))for a in free}
mc={(int(r['h']),int(r['split_source']),float(r['gain'])):r for r in read(P/'gains.csv')}
cuts=[(540,112,14),(960,176,22)]
rows=[['h','split_source','gain','risk11','risk10','delta','delta_coarse','resolution_gap','sample_delta','signed_se','inside_pointwise_95']]
cross=[['h','source','left','right','coarse_zero','fine_zero','residual']]
for h,src in itertools.product((2,10),(10,11)):
 fs=[[prepare(h,m,powers[h,src],cfg)for m in (11,10)]for cfg in cuts]
 def f(t,i):return fs[i][0](t)-fs[i][1](t)
 grid=[-.5,0.,.25,.5,.75,1.,1.5]
 for a in grid:
  d=f(a,1);e=f(a,0)
  est=mc[h,src,a]
  z=(float(est['mean_11_minus_10'])-d)*np.sqrt(32)/float(est['sd'])
  rows.append([h,src,a,fs[1][0](a),fs[1][1](a),d,e,abs(d-e),est['mean_11_minus_10'],z,int(float(est['lower95'])<=d<=float(est['upper95']))])
  if a==1:
   j=int(src==10)
   b=next(float(x['loss'])for x in free if int(x['m'])==src and int(x['h'])==h)
   assert abs(fs[1][j](1)-b)<1e-10
 for t,v in zip(grid,grid[1:]):
  if f(t,1)*f(v,1)<0:
   z=[brentq(lambda a:f(a,i),t,v)for i in range(2)]
   cross.append([h,src,t,v,*z,f(z[1],1)])
save('quadrature.csv',rows);save('brackets.csv',cross)
print('quadrature contrasts',len(rows)-1,'max refinement gap',max(r[7]for r in rows[1:]),'max abs SE',max(abs(r[9])for r in rows[1:]),'outside',sum(1-r[10]for r in rows[1:]))
print('sign-change brackets only',cross[1:])
for row in rows[1:]:
 if row[1]==11:print(*row[:3],row[5],row[9],row[10])
assert len(rows)==29 and max(x[7]for x in rows[1:])<1e-9 and max(abs(x[9])for x in rows[1:])<5

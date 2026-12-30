"""Exact finite-energy benchmark, independent checks, Monte Carlo and TV."""
from pathlib import Path
import os,sys,math,itertools,csv,hashlib,subprocess,time,json,platform,shutil
import numpy as np
import scipy
from scipy.special import hyp1f1,ive
from scipy.integrate import quad
from scipy.stats import t as student
from scipy.optimize import linprog
P=Path(__file__).resolve().parent
G=list(itertools.product([.1,1.,10.,100.,1050.],[.2,1/3,.5,2/3,.8],[1,2,3,5]))
def save(n,t):
 with (P/n).open('w',encoding='utf8',newline='')as f:csv.writer(f).writerows(t)
def moment(n,p):
 return math.gamma(1+n/2)*p**(n/2)/math.factorial(n)*hyp1f1(n/2,n+1,-p)
def radial(n,p):
 s=math.sqrt(p)
 return quad(lambda u:2*(s+u)*math.exp(-u*u)*ive(n,2*s*(s+u)),-min(12.,s),12.,epsabs=2e-14,epsrel=2e-13)[0]
def analytic():
 z=np.loadtxt(P/'midpoint.csv',delimiter=',',skiprows=1)
 assert z.shape==(200,8)
 a=[['P','f','r','left','right','risk','radial','radial_error','midpoint_error','seconds']]
 for i,(w,f,r)in enumerate(G):
  t=time.perf_counter()
  x=moment(r,w*f);y=moment(r+1,w*(1-f));v=2*(1-x*y)
  b=radial(r,w*f);c=radial(r+1,w*(1-f));u=2*(1-b*c)
  row=z[[i,i+100]]
  assert np.array_equal(row[:,0],[4096,8192]) and np.max(abs(row[:,1:4]-[w,f,r]))<1e-13
  d=max(abs(x-b),abs(y-c),abs(v-u));e=np.max(abs(row[:,4:7]-[x,y,v]))
  assert max(d,e)<2e-10 and x>0 and y>0
  a.append([w,f,r,x,y,v,u,d,e,time.perf_counter()-t])
 save('finite.csv',a)
 print('analytic',len(a)-1,*[max(r[j]for r in a[1:])for j in [7,8]],flush=True)
 return np.array([x[5]for x in a[1:]])
def ranks(d):
 assert min(abs(d))>0 and len(set(abs(d)))==24
 s=sum(i for i,j in enumerate(np.argsort(abs(d)),1) if d[j]>0)
 v=[1]
 for r in range(1,25):v=[a+b for a,b in zip(v+[0]*r,[0]*r+v)]
 return min(1.,sum(v[:1+min(s,300-s)])*2.**-23)
def simulate(risk):
 raw=[['seed','P','f','r','risk','digest','seconds']]
 obs=[]
 for seed in range(720001,720025):
  g=np.random.Generator(np.random.Philox(seed))
  z=(g.standard_normal((2,32768))+1j*g.standard_normal((2,32768)))/math.sqrt(2)
  digest=hashlib.sha256(z.astype('<c16').tobytes()).hexdigest()
  v=[]
  for w,f,r in G:
   t=time.perf_counter()
   y=z+np.sqrt([[w*f],[w*(1-f)]])
   u=y/abs(y);act=u[1]**(r+1)*np.conjugate(u[0])**r
   v.append(np.mean(abs(act-1)**2));raw.append([seed,w,f,r,v[-1],digest,time.perf_counter()-t])
  obs.append(v)
 save('draws.csv',raw);x=np.array(obs)
 assert x.shape==(24,100)
 summary=[['P','f','r','exact','mean','sd','se','lo','hi','lo100','hi100','z']]
 contrast=[['P','f','r','exact_gap','mean','sd','lo','hi','lo75','hi75','positive','p','holm']]
 for i,(w,f,r)in enumerate(G):
  a=x[:,i];m=a.mean();s=a.std(ddof=1);e=s/math.sqrt(24)
  l,u=student.ppf([.975,1-.025/100],23)*e
  summary.append([w,f,r,risk[i],m,s,e,m-l,m+l,m-u,m+u,(m-risk[i])/e])
  if r!=1:
   k=i-i%4;b=a-x[:,k];v=b.mean();sd=b.std(ddof=1);l,u=student.ppf([.975,1-.025/75],23)*sd/math.sqrt(24)
   assert risk[i]>risk[k]
   contrast.append([w,f,r,risk[i]-risk[k],v,sd,v-l,v+l,v-u,v+u,int((b>0).sum()),ranks(b)])
 h=0
 for i,t in enumerate(sorted(contrast[1:],key=lambda t:t[-1])):
  h=max(h,min(1.,(75-i)*t[-1]));t.append(h)
 save('summary.csv',summary);save('contrasts.csv',contrast)
 peak=max(abs(t[-1])for t in summary[1:]);print('MC',len(raw)-1,peak,'reversals',sum(t[4]<0 for t in contrast[1:]),flush=True)
 assert len(contrast)==76 and len(raw)==2401 and peak<5
def aliases():
 rows=[['N','h','count','layouts','positive','zero','seconds']]
 for n in range(2,17):
  for h in range(1,n):
   for k in (2,3):
    t=time.perf_counter();a=b=0
    for sites in itertools.combinations(range(n+1),k):
     # The longest gap indexes the entire noiseless orbit. Do not use the gcd to construct it.
     i=sites[0];d=sites[-1]-i
     ks=[l for l in range(d)if all((j-i)*l%d==0 for j in sites)]
     v=abs(sum(complex(math.cos(2*math.pi*l*(n+h-i)/d),math.sin(2*math.pi*l*(n+h-i)/d))for l in ks)/len(ks))
     ok=(n+h-i)%math.gcd(*(j-i for j in sites))==0
     assert abs(v-int(ok))<1e-11
     a+=int(ok);b+=int(not ok)
    rows.append([n,h,k,a+b,a,b,time.perf_counter()-t])
 assert len(rows)==241
 save('orbit.csv',rows);print('orbit',sum(r[3]for r in rows[1:]),sum(r[4]for r in rows[1:]),flush=True)
def tv(src):
 with src.open(encoding='utf-8-sig')as f:data=list(csv.DictReader(f))
 out=[['n','omit','d1','d2','d3','d4','min_gap','max_gap','radius','lp','w1','w2','w3','w4','seconds']]
 for n in (4,8,240):
  g=[x for x in data if x['group']=='H'and x['cohort']=='new'and int(x['n'])==n]
  assert len(g)==320
  a=np.array([[2-2*math.cos(math.radians(float(x[q])))for q in ['short','triple']] for x in g])
  b=np.array([int(x['batch'][-1])for x in g]);j=a[:,0].argmax()
  for omit in (0,1):
   t=time.perf_counter()
   d=np.array([math.fsum(a[i,0]-a[i,1]for i in range(320)if b[i]==k and (not omit or i!=j)) for k in range(1,5)])
   w=np.full(4,.25);s=d@w;i=d.argmin();assert s>0
   M=np.eye(4);u=np.zeros(4)
   # x = four batch weights and four upper bounds on |w-1/4|.
   sol=linprog(np.r_[u,np.ones(4)/2],A_ub=np.vstack([np.c_[M,-M],np.c_[-M,-M],np.r_[d/max(abs(d)),u]]),b_ub=np.r_[w,-w,0.],A_eq=[np.r_[np.ones(4),u]],b_eq=[1.],method='highs')
   if d[i]>0:
    assert sol.status==2
    r=q='none'
   else:
    for k in np.argsort(-d):
     if s<=1e-16:break
     y=min(w[k],s/(d[k]-d[i]));s-=y*(d[k]-d[i]);w[k]-=y;w[i]+=y
    r=abs(w-.25).sum()/2;q=sol.fun
    assert sol.success and abs(q-r)<1e-10 and abs(w@d)<1e-12
   out.append([n,omit,*d,min(d),max(d),r,q,*w,time.perf_counter()-t])
   print('TV',n,omit,r,q,w)
 save('weight.csv',out)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 src=Path(sys.argv[1])if len(sys.argv)>1 else P.parent/'result/input/events.csv'
 # Explicit midpoint quadrature, equivalent grid to angles.m. No Octave invoked.
 from scipy.special import erfc
 rows=[['nodes','P','f','r','first','second','risk','seconds']]
 for count in (4096,8192):
  u=(np.arange(count)+.5)*2*np.pi/count
  def trig(p,j):
   c=np.sqrt(p)*np.cos(u)
   pdf=np.exp(-p)/(2*np.pi)+c*np.exp(-p*np.sin(u)**2)*erfc(-c)/(2*np.sqrt(np.pi))
   assert abs(2*np.pi*np.mean(pdf)-1)<1e-11
   return 2*np.pi*np.mean(pdf*np.cos(j*u))
  for w,f,rr in G:
   x,y=trig(w*f,rr),trig(w*(1-f),rr+1)
   rows.append([count,w,f,rr,x,y,2*(1-x*y),0])
 save('midpoint.csv',rows)
 analytical=analytic();aliases();tv(src);simulate(analytical)

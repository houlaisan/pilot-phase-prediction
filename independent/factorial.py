"""Modular sector rule and a split-power factorial. See factorial_plan.md."""
from pathlib import Path
import csv,sys,itertools,time,math
import numpy as np
from scipy.stats import t,wilcoxon
if not __debug__:raise RuntimeError('Assertions required')
P=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else P.parent/'result'
def save(name,rows):
 with (P/('factorial_'+name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:csv.writer(f).writerows(rows)
with (D/'free.csv').open(encoding='utf-8-sig')as f:
 power={(int(a['h']),int(a['m'])):tuple(float(a[k])for k in ['p0','pm','p12','loss'])for a in csv.DictReader(f)}
n=2**18
configs=list(itertools.product([2,10],[10,11],[10,11],[10,11]))
seeds=range(361001,361033);A={(*u,c):[] for u in configs for c in [0,1]}
raw=[['seed','h','site','interior_source','ratio_source','p0','pm','p12','lift','correct','both_stages_seconds','max_nearest_gap']]
for seed in seeds:
 rng=np.random.Generator(np.random.Philox(seed))
 z=(rng.standard_normal((3,n))+1j*rng.standard_normal((3,n)))/np.sqrt(2)
 for h,m,u,v in configs:
  start=time.perf_counter()
  q=power[h,u][1];p,_,r,_=power[h,v];f=p/(p+r);p=(480-q)*f;r=(480-q)*(1-f)
  a=np.angle(z[0]+np.sqrt(p));b=np.angle(z[2]+np.sqrt(r))
  y=z[1]+np.sqrt(q)
  g=math.gcd(m,12);M=12//g;assert h%g==0
  base=a+(b-a)*m/12
  k=np.rint(M*(np.angle(y)-base)/(2*np.pi)).astype(np.int64)
  j=(k*pow(m//g,-1,M))%M
  residual=y*np.exp(-1j*(base+2*np.pi*k/M))
  alt=y[:512,None]-np.sqrt(q)*np.exp(1j*(base[:512,None]+np.arange(M)*m*np.pi/6))
  gap=np.abs(np.abs(residual[:512]-np.sqrt(q))-np.abs(alt).min(axis=1)).max()
  assert gap<1e-11
  phi=b+h*((b-a)/12+j*np.pi/6)
  update=(1+h/6)*(m/6-1)*np.sqrt(q)*residual.imag/480
  losses=[4*np.mean(np.sin(x/2)**2)for x in [phi,phi+update]]
  for c,l in enumerate(losses):A[h,m,u,v,c].append(l)
  raw.append([seed,h,m,u,v,p,q,r,*losses,time.perf_counter()-start,gap])
assert len(raw)==513 and all(len(v)==32 for v in A.values())
save('draws',raw)
def stats(a):
 mu=np.mean(a);sd=np.std(a,ddof=1);b=t.ppf(.975,31)*sd/np.sqrt(32)
 return [mu,sd,mu-b,mu+b]
vals=[['h','m','q_source','ratio_source','correction','mean','sd','lo95','hi95','quadrature','z']]
for key,x in A.items():
 h,m,u,v,c=key
 r=stats(x);z=target=''
 if m==u==v and c==1:
  target=power[h,m][-1];z=(r[0]-target)*np.sqrt(32)/r[1]
 vals.append([*key,*r,target,z])
save('means',vals)
out=[['contrast','left_h_m_q_f_c','right_h_m_q_f_c','mean','sd','lo95','hi95','positive','p','adjusted']]
def delta(name,x,y):
 a=np.array(A[x])-A[y]
 out.append([name,str(x),str(y),*stats(a),int((a>0).sum()),wilcoxon(a,method='exact').pvalue])
for ix,name in enumerate(['site','interior','ratio','update'],1):
 for x in A:
  y=list(x);y[ix]=0 if ix==4 else 10
  if x[ix]!=y[ix]:delta(name,x,tuple(y))
for h,c in itertools.product([2,10],[0,1]):
 delta('jointly tuned',(h,11,11,11,c),(h,10,10,10,c))
 delta('swapped',(h,11,10,10,c),(h,10,11,11,c))
assert len(out)==73
a=0
for i,row in enumerate(sorted(out[1:],key=lambda r:r[-1])):
 a=max(a,min(1.,(72-i)*row[-1]));row.append(a)
save('contrasts',out)
print('cells',len(vals)-1,'paired contrasts',len(out)-1,'max sector gap',max(x[-1] for x in raw[1:]),'max abs z',max(abs(x[-1])for x in vals[1:]if x[-1]!=''))
for x in out[1:]:
 if x[0]=='site' and any(x[1].endswith(str((11,11,j))[1:])for j in (0,1)):
  print('transfer',x)
  assert (x[3]<0)==x[1].endswith('1)')
assert all(abs(x[-1])<5 for x in vals[1:]if x[-1]!='')
print('PASS')

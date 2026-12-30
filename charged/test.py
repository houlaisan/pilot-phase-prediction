"""Independent check of the charged three-pilot certificate. Requires Python 3.11+."""
from pathlib import Path
import io,sys,json,csv,hashlib,zipfile,time,platform,math,itertools
import numpy as np
import scipy,flint
from scipy.special import i0e,i1e,hyp1f1
from scipy.optimize import brentq,minimize_scalar
from scipy.stats import t
from flint import arb as F,ctx
if not __debug__:raise SystemExit("Use normal Python, without -O")
P=Path(__file__).resolve().parent
ctx.prec=180
H=range(2,12,2)
p=[152,32,296];z=[16,12,18]
def ball(h):
 d=[(F(y)/x).sqrt().asin()**2 for x,y in zip(p,z)]
 b=[1/(2*F(x))+3*(a-F(y)/x)/(4*y*y) for x,y,a in zip(p,z,d)]
 s=[a/(2*y) for a,y in zip(d,z)]
 V0,V1,V2=[sum(F(j+h)**i/y for j,y in zip([12,2,0],b))for i in range(3)]
 fit=V2/(V2*V0-V1*V1)
 tail=4*sum(F(y).sqrt().erfc() for y in z)
 slips=4*(F.pi()/(2*(s[0]+36*s[1]+25*s[2])).sqrt()).erfc()
 total=fit+tail+slips
 lb=F(9)/1069
 assert total<F(8401)/10**6<lb and lb>F(8419)/10**6
 return [str(x) for x in (fit,tail,slips,total,lb,lb-total)],float(total)
def weights(h):
 y=np.array(z);x=np.array(p)
 d=np.arcsin(np.sqrt(y/x))**2
 b=1/(2*x)+.75*(d-y/x)/y**2
 s=d/(2*y)
 M=np.array([[1.,q+h] for q in [12,2,0]])
 W=np.linalg.solve(M.T@(M/b[:,None]),M.T/b)[0]
 assert np.max(abs(W@M-[1,0]))<1e-12
 value=b@(W*W)+4*sum(math.erfc(math.sqrt(a))for a in z)+4*math.erfc(math.pi/math.sqrt(2*(s@[1,36,25])))
 return W,value
def risk(P0,x):
 a,b=x,P0-x
 return 2-math.sqrt(math.pi*a)*(i0e(a/2)+i1e(a/2))*(1+math.expm1(-b)/b)
def split(B):
 def score(a):
  b=B-a
  return (i0e(a/2)-i1e(a/2))/(2*a*(i0e(a/2)+i1e(a/2)))-(1-(1+b)*math.exp(-b))/(b*(b+math.expm1(-b)))
 x=brentq(score,.01*B,.99*B,xtol=1e-14)
 def alt(f):
  a=f*B;b=B-a
  return 2-2*(math.sqrt(math.pi*a)/2*hyp1f1(.5,2,-a))*(b/2*hyp1f1(1.,3,-b))
 ref=minimize_scalar(alt,method='bounded',bounds=(0,1),options={'xatol':1e-13})
 r=risk(B,x)
 assert ref.success and abs(ref.fun-r)<2e-12 and abs(ref.x-x/B)<3e-6
 return [B,x,x/B,r,risk(B,B/3),ref.x,ref.fun,abs(ref.fun-r)]
def signed(a):
 assert len(set(abs(a)))==len(a) and min(abs(a))>0
 v=[1];k=0
 for j,i in enumerate(np.argsort(abs(a)),1):
  if a[i]>0:k+=j
  v=[x+y for x,y in zip(v+[0]*j,[0]*j+v)]
 return min(1.,2*sum(v[:1+min(k,len(v)-1-k)])/2**len(a))
def run():
 start=time.perf_counter()
 vals=[['h','fit','cut','slips','certified_upper','pair_lower','margin']]
 ws={};mx=0
 for h in H:
  z1,g=ball(h);vals.append([h,*z1]);ws[h],w=weights(h);mx=max(mx,abs(w-g))
 assert mx<1e-13
 pars=[['B','first','f','risk','risk_third','f_hyp','risk_hyp','diff']]+[split(b) for b in [.1,1,10,100,480,520,530,1050]]
 x=pars[-2][1]
 raw=[['seed','h','WLS','oracle','principal','best_pair','misses','digest','seconds']]
 odd=[['seed','h','max_orbit_error']]
 ell=lambda e:4*np.sin(e/2)**2
 wrap=lambda a:(a+np.pi)%(2*np.pi)-np.pi
 for seed in range(820001,820025):
  rng=np.random.Generator(np.random.Philox(seed));n=65536
  phase,slope=rng.uniform(-np.pi,np.pi,(2,n))
  zc=(rng.normal(size=(3,n))+1j*rng.normal(size=(3,n)))/np.sqrt(2)
  sha=hashlib.sha256(np.array([phase,slope],'<f8').tobytes()+zc.astype('<c16').tobytes()).hexdigest()
  true=phase+slope*np.array([0,10,12])[:,None]
  Y=np.sqrt(np.array(p))[:,None]*np.exp(1j*true)+zc
  a=np.angle(Y);e=wrap(a-true)
  # Lift at time zero using the unprocessed principal angles at 10 and 12.
  jump=np.rint((6*a[1]-5*a[2]-a[0])/(2*np.pi))
  lifted=a.copy();lifted[0]+=2*np.pi*jump
  bad=abs(e[0]-6*e[1]+5*e[2])>=np.pi
  for h in range(1,12,2):
   est=a[2]+h*(a[2]-a[1])/2
   delta=est-(phase+(12+h)*slope)
   worst=np.max(abs((ell(delta)+ell(delta-h*np.pi))/2-2))
   assert worst<2e-13
   odd.append([seed,h,worst])
  for h in H:
   T=time.perf_counter();u=phase+(12+h)*slope
   # Matched noise coupling. For the pair use times 12-h and 12.
   ai=np.angle(math.sqrt(x)*np.exp(1j*(phase+(12-h)*slope))+zc[1])
   aj=np.angle(math.sqrt(530-x)*np.exp(1j*true[2])+zc[2])
   target=ws[h]@lifted-u;oracle=ws[h]@e
   assert max(abs(wrap(target[~bad]-oracle[~bad])))<1e-11
   raw.append([seed,h,*[np.mean(ell(v)) for v in (target,oracle,ws[h]@a-u,2*aj-ai-u)],int(sum(bad)),sha,time.perf_counter()-T])
 summary=[['h','contrast','WLS','alternative','delta','sd','lo','hi','lo15','hi15','positive','signed_p','holm']]
 for h in H:
  v=np.array([row[2:6] for row in raw[1:] if row[1]==h])
  assert v.shape==(24,4)
  for k,key in enumerate(['oracle','principal','pair'],1):
   a=v[:,k]-v[:,0];m=a.mean();sd=a.std(ddof=1)
   d=t.ppf([.975,1-.025/15],23)*sd/math.sqrt(24)
   summary.append([h,key,v[:,0].mean(),v[:,k].mean(),m,sd,m-d[0],m+d[0],m-d[1],m+d[1],sum(a>0),signed(a)])
 level=0.
 for i,row in enumerate(sorted(summary[1:],key=lambda r:r[-1])):
  level=max(level,min(1.,(15-i)*row[-1]));row.append(level)
 assert len(odd)==145 and len(summary)==16 and len(raw)==121
 assert max(y[2] for y in odd[1:])<2e-13
 assert all(y[8]>0 for y in summary[1:] if y[1]=='pair')
 # Independent whole-batch check of the archive. Use sine-squared, not cos subtraction.
 import statistics
 with (P.parent/'code/input/events.csv').open(encoding='utf-8-sig') as f:
  events=[r for r in csv.DictReader(f) if r['cohort']=='new' and r['group']=='H']
 batch=[['n','excluded','N','wins','median','pooled_pct','mean_batch_delta','SD','lo','hi','D1','D2','D3','D4','min_TV','gap_check']]
 for n in (4,8,240):
  v=[r for r in events if int(r['n'])==n]
  assert len(v)==320
  a=np.array([[4*math.sin(math.radians(float(r[k]))/2)**2 for k in ('short','triple')] for r in v])
  for out in (0,1):
   keep=np.ones(len(a),dtype=bool)
   if out:keep[a[:,0].argmax()]=False
   diff=a[:,0]-a[:,1]
   groups=[diff[keep & np.array([r['batch']==f'batch{k}'for r in v])] for k in range(1,5)]
   d=np.array([math.fsum(y) for y in groups])
   means=np.array([statistics.fmean(y)for y in groups])
   m=means.mean();s=means.std(ddof=1);w=t.ppf(.975,3)*s/2
   # On the tie plane of the 4-simplex, enumerate L1 region vertices.
   pool=[]
   for i,j in itertools.combinations(range(4),2):
    k,l=[q for q in range(4) if q not in (i,j)]
    for r,t0 in itertools.product([0.,.25],repeat=2):
     wt=np.zeros(4);wt[k]=r;wt[l]=t0
     wt[i]=(-wt@d-d[j]*(1-r-t0))/(d[i]-d[j]);wt[j]=1-wt.sum()
     if min(wt)>=-1.e-12:pool.append((sum(abs(wt-.25))/2,abs(wt@d)))
   if pool:rad,err=min(pool)
   else:assert min(d)>0;rad,err='none',0.
   if n==4 and out:assert abs(rad-.30022216004)<1e-10
   batch.append([n,out,int(sum(keep)),int(sum(diff[keep]>0)),np.median(diff[keep]),100*sum(diff[keep])/sum(a[keep,0]),m,s,m-w,m+w,*d,rad,err])
 names=['bounds','power','draws','odd','comparisons','batches']
 data=dict(zip(names,[vals,pars,raw,odd,summary,batch]))
 env=dict(version=1,python=sys.version,os=platform.system(),cpu=platform.processor(),numpy=np.__version__,scipy=scipy.__version__,flint=flint.__version__,seconds=time.perf_counter()-start,float_vs_ball=mx)
 s=io.BytesIO()
 with zipfile.ZipFile(s,'w',compression=8) as f:
  for name,table in data.items():
   a=io.StringIO(newline='');csv.writer(a,lineterminator='\n').writerows(table);f.writestr(name+'.csv',a.getvalue())
  f.writestr('status.json',json.dumps(env,indent=2))
 (P/'charged.zip').write_bytes(s.getvalue())
 print('Verified bounds',len(vals)-1,'even,',len(odd)-1,'odd checks. Seeds 24 x 65536.')
 print('Minimum paired lower endpoint',min(y[8]for y in summary[1:]if y[1]=='pair'))
if __name__=='__main__':run()

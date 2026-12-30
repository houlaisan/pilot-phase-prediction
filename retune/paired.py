"""Direct Fourier matrices, using endpoint order to enumerate terms."""
from grid import *
from scipy.stats import t as student
from scipy.special import ive
import hashlib
def estimate(h,m,p,G):
 k=np.arange(-201,202);w=12*k+h
 ok=(w%m==0)&(abs(w)<=200*m);j=w[ok]//m;k=k[ok]
 z=2*np.sqrt(p[:,None])*abs(np.sqrt(p[:,None])+G)
 coeff=1.
 for a,b in zip(z,[k-j,j,1-k]):
  q,inv=np.unique(abs(b),return_inverse=True)
  coeff=coeff*(ive(q[:,None],a[None,:])/ive(0,a))[inv]
 v=(2*math.pi*math.gcd(m,12)/12)*((np.arange(256)+.5)/256-.5)
 return 2-2*np.mean(abs(coeff.T@np.exp(1j*j[:,None]*v)))
def contrasts(vals):
 out={}
 for h in (2,10):
  a,b,c,d=[vals[h,i,j]for i,j in itertools.product([10,11],repeat=2)]
  for key,v in [('fixed10',b-a),('fixed11',d-c),('own',d-a),('transfer10',c-a),('transfer11',b-d)]:out[h,key]=v
 return out
def exact(v):
 assert len(set(abs(v)))==len(v) and min(abs(v))>0
 s=sum(i for i,j in enumerate(np.argsort(abs(v)),1)if v[j]>0)
 a=[1]
 for r in range(1,len(v)+1):a=[x+y for x,y in zip(a+[0]*r,[0]*r+a)]
 return min(1.,sum(a[:min(s,len(a)-1-s)+1])*2**(1-len(v)))
def simulate():
 rr=[r for r in f.load(P/'transfer.csv') if r['rule']=='Haar']
 def key(r):return tuple(int(r[j])for j in ['h','source','m'])
 power={key(r):np.array([int(r[k])for k in ['p0','pm','p12']])for r in rr}
 ref=contrasts({key(r):float(r['Haar']) for r in rr});dist={k:[]for k in ref}
 raw=[['seed','h','source','m','p0','pm','p12','loss','seconds','gaussian_sha256']]
 for seed in range(610001,610025):
  rng=np.random.Generator(np.random.Philox(seed))
  G=(rng.normal(size=(3,2048))+1j*rng.normal(size=(3,2048)))/np.sqrt(2)
  digest=hashlib.sha256(G.astype('<c16').tobytes()).hexdigest();v={}
  for a,p in power.items():
   h,b,m=a;start=time.perf_counter();v[a]=estimate(h,m,p,G)
   raw.append([seed,*a,*p,v[a],time.perf_counter()-start,digest])
  for a,d in contrasts(v).items():dist[a].append(d)
 f.save('paired',raw)
 rows=[['h','type','integral','mean','sd','se','lo','hi','lo_B10','hi_B10','positive','z','p_raw','holm']]
 for a,v in dist.items():
  x=np.array(v);avg=x.mean();sd=x.std(ddof=1);se=sd/math.sqrt(24);l,u=student.ppf([.975,.9975],23)*se
  rows.append([*a,ref[a],avg,sd,se,avg-l,avg+l,avg-u,avg+u,int(sum(x>0)),(avg-ref[a])/se,exact(x)])
 adj=0.
 for j,r in enumerate(sorted(rows[1:],key=lambda x:x[12])):
  adj=max(adj,min(1.,(10-j)*r[12]));r.append(adj)
 f.save('tests',rows)
 assert len(rows)==11 and len(raw)==193
 print('max |z|',max(abs(r[11]) for r in rows[1:]),flush=True)
 for r in rows[1:]:print(r[0],r[1],np.round(np.array(r[2:9])*1e6,3),r[10])
 assert max(abs(r[11])for r in rows[1:])<5
if __name__=='__main__':simulate()

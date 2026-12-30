"""Run after posterior.py. Conditional angular integration, sampled Rice radii."""
from posterior import *
from scipy.interpolate import CubicSpline
def prob(v):
 assert len(set(abs(v)))==len(v) and np.all(v!=0)
 w=sum(k for k,j in enumerate(np.argsort(abs(v)),1)if v[j]>0)
 w=min(w,len(v)*(len(v)+1)//2-w)
 c=[1]+[0]*w
 for j in range(1,len(v)+1):
  for i in range(w,j-1,-1):c[i]+=c[i-j]
 return min(1,2*sum(c)/2**len(v))
def grid(p,h,m):
 M,n,o=harmonics(h,m,200);r=np.linspace(.05,np.sqrt(480)+9,1201)
 return M,n,[CubicSpline(r,weights(2*np.sqrt(p[i])*r,o[i]),axis=0,extrapolate=False) for i in range(3)]
def contrasts(values):
 z={}
 for h in [2,10]:
  for b in [10,11]:
   z[h,'site',b,0]=values[h,b,11][0]-values[h,b,10][0]
  z[h,'joint',0,0]=values[h,11,11][0]-values[h,10,10][0]
  for b,m in itertools.product([10,11],repeat=2):
   a=values[h,b,m];z[h,'receiver',b,m]=a[1]-a[0]
 return z
def run():
 pp=powers()
 raw=load(P/'fixed.csv')
 q={(int(x['h']),int(x['source']),int(x['m']),int(x['angles'])):np.array([float(x[k])for k in ['target','corrected','lift']])for x in raw}
 # sector endpoints cause second-order midpoint error for the two lift rules
 def extrap(a,L):return (4*q[a+(L,)]-q[a+(L//2,)])/3
 val={a:extrap(a,1024)for a in arms}
 ref=contrasts(val)
 err=[['h','source','m','target','corrected','lift','target_change','corr_extrap_change','lift_extrap_change','vs_corr','vs_lift']]
 with zipfile.ZipFile(P.parent/'robustness/expected.zip')as f:
  import io
  refs={(int(t['h']),int(t['split_source']),float(t['gain'])):t for t in csv.DictReader(io.StringIO(f.read('quadrature.csv').decode('utf-8-sig')))}
 for h,b,m in arms:
  a=h,b,m
  dv=abs(val[a]-extrap(a,512));tr=val[a]
  external=[abs(tr[j]-float(refs[h,b,g]['risk'+str(m)]))for j,g in [(1,1.),(2,0.)]]
  err.append([h,b,m,*tr,*dv,*external])
  assert np.max(dv)<1e-8 and max(external)<1e-8 and tr[0]<min(tr[1:])
 save('resolution',err)
 print('resolution and external differences',np.max([x[6:]for x in err[1:]],axis=0),flush=True)
 pre={a:grid(pp[a[:2]],a[0],a[2])for a in arms}
 sim=[['seed','h','source','m','p0','pm','p12','target','corrected','lift','spline_check','seconds','gaussian_sha256']]
 cum={k:[]for k in ref}
 for seed in range(510001,510025):
  rng=np.random.Generator(np.random.PCG64DXSM(seed));G=(rng.normal(size=(3,4096))+1j*rng.normal(size=(3,4096)))/np.sqrt(2)
  sv={};digest=hashlib.sha256(G.astype('<c16').tobytes()).hexdigest()
  for h,b,m in arms:
   start=time.perf_counter()
   a=h,b,m;p=pp[h,b]
   R=abs(np.sqrt(p[:,None])+G);M,n,fun=pre[a]
   U=fun[0](R[0])*fun[1](R[1])*fun[2](R[2])
   if not np.isfinite(U).all():U=coeffs(p,h,m,200,R,False)[0]
   se=np.max(abs(U[:24]-coeffs(p,h,m,200,R[:,:24],False)[0]))
   assert se<2e-8,se
   resp=conditional(p,h,m,(U,n,M,R[1]),512)
   alt=conditional(p,h,m,(U,n,M,R[1]),256)
   sv[a]=(4*resp.mean(0)-alt.mean(0))/3
   sim.append([seed,h,b,m,*p,*sv[a],se,time.perf_counter()-start,digest])
  for k,x in contrasts(sv).items():cum[k].append(x)
  if seed%4==0:print('seed',seed,flush=True)
 save('draws',sim)
 stat=[['h','type','source','m','quadrature','mean','sd','se','lower95','upper95','positive','p_raw','z','miss','lower_B14','upper_B14','holm']]
 for key,xx in cum.items():
  x=np.array(xx);mu=x.mean();sd=x.std(ddof=1);s=sd/math.sqrt(len(x));d=t.ppf(.975,len(x)-1)*s;dd=t.ppf(1-.025/14,len(x)-1)*s
  z=(mu-ref[key])/s
  stat.append([*key,ref[key],mu,sd,s,mu-d,mu+d,int(sum(x>0)),prob(x),z,int(abs(mu-ref[key])>d),mu-dd,mu+dd])
 holm=0.
 for j,x in enumerate(sorted(stat[1:],key=lambda z:z[11])):
  holm=max(holm,min(1,x[11]*(14-j)));x.append(holm)
 save('contrasts',stat)
 print('max spline discrepancy',max(r[10] for r in sim[1:]))
 print('max z',max(abs(r[12])for r in stat[1:]),'point misses',sum(r[13]for r in stat[1:]))
 for x in stat[1:]:
  if x[1]!='receiver':print(x[:4],np.round(np.array(x[4:10])*1e6,4),x[10],x[-1])
 assert len(stat)==15 and len(sim)==193 and max(abs(r[12])for r in stat[1:])<5
if __name__=='__main__':run()

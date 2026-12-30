"""Run from a fresh extraction after verify.py. No input files leave the host."""
import csv,os,sys,math,platform,subprocess,tempfile,time,hashlib,itertools
from pathlib import Path
import numpy as np
from scipy.stats import t
def exact_signed_rank(u):
 # No ties or zero differences here. Count sign assignments in integer arithmetic
 # before converting the two-sided probability to binary64.
 n=len(u)
 a=sum(i for i,j in enumerate(np.argsort(abs(u)),1) if u[j]>0)
 w=min(a,n*(n+1)//2-a)
 counts=[1]+[0]*w
 for k in range(1,n+1):
  for s in range(w,k-1,-1):counts[s]+=counts[s-k]
 return min(1.,2*sum(counts)/2**n)
if not __debug__: raise RuntimeError('do not use -O')
P=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve()if len(sys.argv)>1 else P.parent/'result'
def table(name):
 with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def output(name,rows):
 with (P/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:csv.writer(f).writerows(rows)
def gain_check(repeat=False):
 prefix="repeat_" if repeat else ""
 seeds=range(480001,480065) if repeat else range(470001,470033)
 powers={(int(r['h']),int(r['m'])):tuple(float(r[k])for k in ('p0','pm','p12'))for r in table('free')}
 labels=list(itertools.product([2,10],[10,11],[10,11]))
 n=2**16
 gains=[-.5,0.,.25,.5,.75,1.,1.5]
 raw=[['seed','h','split_source','site','p0','pm','p12','multiplier','python','cpp','abs_diff']]
 timings=[['seed','input_digest','python_seconds','pipe_cpp_seconds','pairs']]
 diffs={(h,b,g):[]for h,b,g in itertools.product([2,10],[10,11],gains)}
 cxx=os.environ.get('CXX','g++')
 print(sys.version,platform.platform(),np.__version__,subprocess.check_output([cxx,'--version']).decode(errors='replace').splitlines()[0])
 with tempfile.TemporaryDirectory(dir=P)as tmp:
  exe=Path(tmp)/('receiver.exe' if os.name=='nt' else 'receiver')
  subprocess.run([cxx,'-O2','-ffp-contract=off','-std=c++17',str(P/'receiver.cpp'),'-o',str(exe)],check=True)
  neg=subprocess.run([exe],input=b'',capture_output=True)
  assert neg.returncode==3
  print('empty input correctly rejected (3)',flush=True)
  for seed in seeds:
   start=time.perf_counter()
   rnd=np.random.Generator(np.random.Philox(seed) if repeat else np.random.PCG64DXSM(seed))
   th,w=rnd.uniform(-np.pi,np.pi,(2,n))
   noise=(rnd.normal(size=(3,n))+1j*rnd.normal(size=(3,n)))/np.sqrt(2)
   results={};stream=bytearray()
   for h,b,m in labels:
    p,q,r=powers[h,b]
    assert abs(p+q+r-480)<1e-9
    sig=np.array([np.sqrt(p)*np.exp(1j*th),np.sqrt(q)*np.exp(1j*(th+m*w)),np.sqrt(r)*np.exp(1j*(th+12*w))])+noise
    ref=th+(12+h)*w
    stream.extend(np.array([h,m,q,n],dtype='<f8').tobytes())
    stream.extend(np.column_stack((sig[0].real,sig[0].imag,sig[1].real,sig[1].imag,sig[2].real,sig[2].imag,ref)).astype('<f8',copy=False).tobytes())
    a,c,z=np.angle(sig);g=math.gcd(m,12);M=12//g
    assert h%g==0
    base=a+(z-a)*(m/12)
    sector=np.rint((c-base)*M/(2*np.pi)).astype('int64')
    lift=sector*pow(m//g,-1,M)%M
    e=z+h*(z-a+2*np.pi*lift)/12-ref
    residual=np.abs(sig[1])*np.sin(c-base-sector*(2*np.pi/M))
    correction=(1+h/6)*(m/6-1)*np.sqrt(q)/480*residual
    results[h,b,m]=np.array([4*np.mean(np.square(np.sin(.5*(e+x*correction))))for x in gains])
   dt=time.perf_counter()-start;start=time.perf_counter()
   cp=subprocess.run([exe],input=stream,capture_output=True,check=True)
   cdata=np.fromstring(cp.stdout.decode('ascii'),sep=' ').reshape(8,7)
   timings.append([seed,hashlib.sha256(stream).hexdigest(),dt,time.perf_counter()-start,28])
   for i,(h,b,m) in enumerate(labels):
    for j,gain in enumerate(gains):
     x=results[h,b,m][j];y=cdata[i,j]
     assert abs(x-y)<1e-10,(seed,h,b,m,gain,x,y)
     raw.append([seed,h,b,m,*powers[h,b],gain,x,y,abs(x-y)])
     if m==11:diffs[h,b,gain].append(x-results[h,b,10][j])
   if seed%8==0:print(seed,len(raw)-1,flush=True)
 out=[['h','split_source','gain','n_seeds','mean_11_minus_10','sd','lower95','upper95','positive','two_sided_p','holm']]
 for (h,b,k),u in diffs.items():
  u=np.array(u);mu=u.mean();sd=u.std(ddof=1);d=sd*t.ppf(.975,len(u)-1)/np.sqrt(len(u))
  assert len(u)==len(seeds) and not (u==0).any() and len(set(abs(u)))==len(u)
  out.append([h,b,k,len(u),mu,sd,mu-d,mu+d,int((u>0).sum()),exact_signed_rank(u)])
 holm=0
 for j,r in enumerate(sorted(out[1:],key=lambda r:r[-1])):
  holm=max(holm,min(1.,r[-1]*(28-j)));r.append(holm)
 assert len(out)==29 and len(raw)==1+56*len(seeds)
 output(prefix+'gains',out);output(prefix+'paths',raw);output(prefix+'timing',timings)
 print('max abs difference',max(r[-1]for r in raw[1:]))
 for r in out[1:]:
  if r[1]==11:
   print('fixed 11',r[0],r[2],r[4],r[6],r[7],r[8],r[-1])
   if r[2] in (0.,1.):assert (r[6]>0 if r[2]==0. else r[7]<0)
if __name__=='__main__':gain_check(os.environ.get('GAIN_REPEAT','0')=='1')

"""Offline extraction: 62 locations + controls on identical IQ, with independent local frequency diagnostics."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path as P
import numpy as np, pandas as pd, sys, json, hashlib, ast, itertools
from scipy.optimize import minimize_scalar
here=P(__file__).resolve().parent
fs=120000; tau=96; W=84; starts=1120+8000*np.arange(8)
def wrap(x):return np.angle(np.exp(1j*x))
def read(f):
 v=np.fromfile(f,'<u4')
 assert len(v)==65536 and np.all(v>>28==np.arange(len(v))%16)
 m=ast.literal_eval(f.with_suffix('.txt').read_text())
 assert m[0]==126 and m[-1]==m[-2] and not any(m[1:-2])
 s=lambda x: ((x&16383).astype(int)^8192)-8192
 return s(v>>14)+1j*s(v)
def truth(z):
 # Only diagnostics. Exclude all candidate centers and guard samples around them.
 n=np.arange(6240); mask=np.ones(len(n),bool)
 for j in range(66):mask[abs(n-96*j)<=(42 if j in [0,1,64,65] else 10)]=False
 u=np.flatnonzero(mask[:-1152]&mask[1152:])
 res=[]
 for t in starts:
  y=z[t+n]*mask
  f0=np.fft.fftfreq(32768,1/fs)[np.argmax(abs(np.fft.fft(y,32768)))]
  a=minimize_scalar(lambda f:-abs(y@np.exp(-2j*np.pi*f*n/fs)),bounds=(f0-5,f0+5),method='bounded').x
  b=f0+np.angle(np.vdot(y[u],y[u+1152])*np.exp(-2j*np.pi*1152*f0/fs))*fs/(2*np.pi*1152)
  res.append([a,b])
 return np.array(res).T
def maximize(y,t,M=8192,K=5):
 # FFT, top K distinct local maxima, then refine each; retain best two.
 t=np.asarray(t,dtype=float)
 z=np.zeros((len(y),65),complex);z[:,t.astype(int)]=y
 p=abs(np.fft.fft(z,M,axis=1)); p[(p<np.roll(p,1,1))|(p<=np.roll(p,-1,1))]=-1
 ii=np.argpartition(p,-K,axis=1)[:,-K:]
 x=ii*(2*np.pi/M);w=x.copy()
 for _ in range(5):
  a=y[:,None,:]*np.exp(-1j*w[:,:,None]*t)
  v=a.sum(-1);d=a@(-1j*t);h=a@(-t*t)
  w=np.clip(w-(v.conj()*d).real/((v.conj()*h).real+abs(d)**2),x-2*np.pi/M,x+2*np.pi/M)
 v=(y[:,None,:]*np.exp(-1j*w[:,:,None]*t)).sum(-1)
 jj=np.argsort(-abs(v),axis=1)
 k=np.arange(len(y)),jj[:,0]
 return wrap(np.angle(v[k])+65*w[k]),wrap(w[k]),abs(v[np.arange(len(y)),jj[:,1]])/abs(v[k])
designs=[('scan',j,(1,5,1,77)) for j in range(2,64)]+[('equal',14,(21,21,21,21)),('ladder',8,(1,3,1,79)),('equal',8,(21,21,21,21)),('old75',14,(1,39,5,39))]
def sweep(z,att,variant,mode,truths,block,slot):
 f=np.fft.fftfreq(8192,1/fs)[np.argmax(abs(np.fft.fft(z[:1024],8192)))]
 f1=1250*np.rint(f/1250)
 fp=f1 if mode=='round' else f
 def obs(i,m,h):
  k=np.arange(-(m//2),m//2+1)
  return (z[starts[:,None]+i*96+k]*np.exp(-2j*np.pi*h/fs*k)).sum(1)
 ref=np.angle(obs(65,31,f1))
 for kind,j,n in designs:
  t=np.array([0,1,j,64])
  y=np.stack([obs(i,m,fp)for i,m in zip(t,n)],1)
  phi,w,rel=maximize(y,t)
  err=wrap(phi-ref)
  dw=wrap(w-2*np.pi*truths[0]/1250);alt=wrap(w-2*np.pi*truths[1]/1250)
  for i in range(8):
   yield [block,slot,i,att,variant,mode,kind,j,f,f-f1,truths[0,i],truths[1,i],w[i],dw[i],alt[i],rel[i],err[i],2-2*np.cos(err[i])]
def blockdata(d):
 assert (d/'qc.pass').exists() != (d/'qc.flag').exists()
 fw=(d/'firmware_log.txt').read_text()
 assert 'TONE_END' in fw and 'stage=6 guard=4' in fw and 'spi_errors=0' in fw and '53437901' in (d/'receiver.txt').read_text()
 meta=list(map(json.loads,(d/'frames.jsonl').read_text().splitlines()))
 assert len(meta)==6 and [v['att'] for v in meta]==json.loads((d/'test_context.json').read_text())['order']
 for i,v in enumerate(meta):
  p=d/f'ddc{i}.bin'
  assert hashlib.sha256(p.read_bytes()).hexdigest()==v['hash'] and f"SLOT {i} tx1={v['att']}000 tx2=89750" in fw
  assert abs(v['start']-5.8-i*7)<.4
  yield i,v['att'],read(p)
def run(source,out):
 out.mkdir(exist_ok=True)
 for d in sorted(source.glob('b??')):
  rows=[]
  for slot,att,z in blockdata(d):
   truth2=truth(z+.5+.5j)
   for s,y in [('center',z+.5+.5j),('raw',z)]:
    for mode in ['round','fine']:
     rows.extend(sweep(y,att,s,mode,truth2,d.name,slot))
  a=pd.DataFrame(rows,columns='block slot win att variant mode kind j f delta local lag w dw alt ratio err loss'.split())
  assert np.isfinite(a.loss).all()
  a.to_csv(out/(d.name+'.csv'),index=False)
  print(d.name,len(a),flush=True)
if __name__=='__main__':run(here/'raw',here/'results')



"""Offline, four historical samples, stable IQ. No hardware access."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path as P
import numpy as np
import pandas as pd
from scipy.stats import t as student
import hashlib, json, itertools, sys, ast, time
from functools import lru_cache
here=P(__file__).resolve().parent
fs=120000
k=np.arange(65536)
starts=1120+8000*np.arange(8)
window=np.arange(260,len(k)-1100+1,1120)
assert len(window)==58
trilens={16:(2,4,10),24:(4,4,16),32:(4,6,22)}
fixed={16:{55:(5,2),65:(1,6),75:(1,2)},24:{55:(7,4),65:(2,4),75:(1,20)},32:{55:(7,6),65:(3,6),75:(1,24)}}
weighted={55:[1,1,1,81],65:[1,5,1,77],75:[1,39,5,39]}
ladder={55:[1,1,1,81],65:[1,3,1,79],75:[1,15,15,53]}
def read(p):
 w=np.fromfile(p,'<u4');assert w.size==65536 and np.all((w>>28)==k%16)
 def q(x):return ((x.astype('i4')+8192)%16384)-8192
 return q(w>>14)+1j*q(w)
def line(z):
 x=np.arange(z.shape[-1],dtype=float);x-=x.mean()
 return np.unwrap(np.angle(z),axis=-1)@x/(x@x)
def wrap(x):return np.angle(np.exp(1j*x))
def loss(x):return 2-2*np.cos(x)
spur=np.exp(2j*np.pi*k/3)
def clean(z):
 return z-spur*np.vdot(spur,z)/len(z)
def tr(z):
 y=z[4800+6000*np.arange(10)[:,None]+np.arange(240)]
 x=np.arange(240)-119.5
 freq=np.fft.fftfreq(2048)[np.argmax(abs(np.fft.fft(y,2048,axis=1)),axis=1)]*2*np.pi
 for _ in range(4):
  b=y*np.exp(-1j*freq[:,None]*x)
  t=b.mean(1)
  d=(-1j*b*x).mean(1)
  e=(-x*x*b).mean(1)
  freq-=(d*t.conj()).real/((e*t.conj()).real+abs(d)**2)
 b=y*np.exp(-1j*freq[:,None]*x);c=b.mean(1)
 ratio=10*np.log10(np.mean(abs(c)**2)/np.mean(abs(b-c[:,None])**2))
 return dict(tr=ratio,amp=np.median(abs(c)),freq=np.median(freq)*fs/(2*np.pi),spanHz=np.ptp(freq)*fs/(2*np.pi))
def quality(z):
 S=abs(np.fft.fft((z-z.mean())*np.hanning(len(z))))*2/(len(z)-1)
 freq=np.fft.fftfreq(len(z),1/fs)
 f=freq[S.argmax()]
 chunk=z.reshape(-1,128)
 cv=chunk.std(1)
 c=np.mean(np.conj(chunk[:,:-1])*chunk[:,1:],1)
 return dict(rms=z.std(),pmax=abs(z).max(),dc=abs(z.mean()),spur40=abs(np.vdot(spur,z))/len(z),minus40=abs(spur@z)/len(z),within10k=S[abs(freq)<1e4].max(),peak=f,
  peakamp=S.max(),short_max_med=np.max(cv)/np.median(cv),short_min_med=np.min(cv)/np.median(cv),maxstd=cv.max(),mincoh=np.min(abs(c)/np.mean(abs(chunk)**2,1)),zeros=sum(z==0),**tr(z))
def stable(z,att,hist=4):
 rate=line(z[window[:,None]-20+np.arange(-hist,0)])
 @lru_cache(None)
 def win(i,m):
  idx=i*120+np.arange(-m//2,m//2)
  return z[window[:,None]+idx]*np.exp(-1j*(idx+.5)*rate[:,None])
 @lru_cache(None)
 def phase(i,m):return np.angle(win(i,m).mean(1))
 target=phase(9,24)
 for B,lengths in trilens.items():
  ob=np.stack([phase(i,j) for i,j in zip([0,7,8],lengths)],1)
  inc=wrap(ob[:,2]-ob[:,0])
  a=inc[:,None]+2*np.pi*np.arange(8)
  mid=ob[:,0,None]+a*7/8
  dev=wrap(ob[:,1,None]-mid)
  ix=(np.arange(len(target)),abs(dev).argmin(1))
  pp=np.stack([ob[:,0],mid[ix]+dev[ix],ob[:,0]+a[ix]],1)
  X=np.array([[1.,0],[1.,7],[1.,8]]);W=np.diag(lengths)
  fit=np.linalg.solve(X.T@W@X,X.T@W)
  tri=wrap(pp@fit.T@np.array([1,9])-target)
  errors={'triple':tri}
  for m in range(2,B,2):
   b=phase(8,B-m)
   slope=line(win(8,B-m))*120
   for gap in range(1,9):
    e=phase(8-gap,m)
    errors[f'plain_{gap}_{m}']=wrap(b+wrap(b-e)/gap-target)
    guess=b-slope*gap
    errors[f'slope_{gap}_{m}']=wrap(b+(b-guess-wrap(e-guess))/gap-target)
  yield B,errors
def profile(z,t,nfft=8192,return_frequency=False):
 v=np.zeros((len(z),65),complex);v[:,t]=z
 a=abs(np.fft.fft(v,nfft,axis=1));ii,j=np.where((a>=np.roll(a,1,axis=1))&(a>np.roll(a,-1,axis=1)))
 w=2*np.pi*j/nfft
 for _ in range(6):
  v=z[ii]*np.exp(-1j*w[:,None]*t)
  p=v.sum(1); q=v@(-1j*t);u=v@(-t*t)
  w-=np.clip((q*p.conj()).real/((u*p.conj()).real+abs(q)**2),-2*np.pi/nfft,2*np.pi/nfft)
 v=(z[ii]*np.exp(-1j*w[:,None]*t)).sum(1)
 order=np.lexsort((-abs(v),ii));win=order[np.r_[True,np.diff(ii[order])!=0]]
 assert len(win)==len(z)
 phi=np.angle(v[win])+65*w[win]
 return (phi,w[win]) if return_frequency else phi
def allocation(z,att,tests):
 fc=np.fft.fftfreq(8192,1/fs)[np.argmax(abs(np.fft.fft(z[:1024],8192)))]
 raw=fc*2*np.pi/fs;coarse=2*np.pi*np.rint(fc/1250)/96
 def get(i,m,r):
  idx=np.arange(-(m//2),m//2+1)
  return (z[starts[:,None]+i*96+idx]*np.exp(-1j*r*idx)).sum(1)
 for label,points,n in [('equal',[0,1,14,64],[21]*4),('theory',[0,1,14,64],weighted[att]),('ladder',[0,1,8,64],ladder[att])]:
  assert sum(n)==84
  for hi,h in enumerate([coarse,raw]):
   if hi and not tests:continue
   obs=np.stack([get(i,j,h) for i,j in zip(points,n)],1)
   phi=profile(obs,np.array(points))
   for ri,ref in enumerate([coarse,raw]):
    if ri and not tests:continue
    trial=('primary' if ri==0 else 'reference') if hi==0 else ('pilots' if ri==0 else 'both')
    yield label,trial,fc,fc-1250*np.rint(fc/1250),loss(phi-np.angle(get(65,31,ref)))


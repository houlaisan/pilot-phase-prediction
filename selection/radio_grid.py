"""Wireless holdout across all 24 channel-width settings. Units are degrees and normalized chord loss."""
from pathlib import Path
import numpy as np,pandas as pd, time
from scipy.stats import t
D=Path(__file__).resolve().parent
tau=2*np.pi
omega=np.deg2rad(np.arange(-55,55.001,1/32))
def worst(v,e,d):
    # Angular loss E[2-2cos(e-2pi k/d)], k=floor((d*omega+v+pi)/2pi)
    # sorted prefix sums integrate independent trials at every grid point
    a=np.argsort(v);s=v[a];prefix=np.r_[0j,np.cumsum(np.exp(1j*e[a]))]
    y=np.zeros(len(omega))
    lo=int(np.floor((s[0]+omega[0]*d+np.pi)/tau))
    hi=int(np.floor((s[-1]+omega[-1]*d+np.pi)/tau))
    for k in range(lo,hi+1):
        i,j=np.searchsorted(s,[(k-.5)*tau-omega*d,(k+.5)*tau-omega*d])
        y+=((prefix[j]-prefix[i])*np.exp(-1j*tau*k/d)).real
    z=2-2*y/len(e)
    return z
def bounded(v,e,residual):
    # Additional fixed decoder: constrain all lifted slopes to +/-60 deg/step.
    # Between adjacent thresholds the admissible integers are constant.
    ix=v.argsort();v=v[ix]/8;e=e[ix];residual=residual[ix]
    L=np.deg2rad(60);gap=tau/8
    l=v[0]+omega[0];h=v[-1]+omega[-1]
    knots=sorted([l-1,h+1]+[j*gap+x for j in range(-8,9) for x in [-L,L] if l<j*gap+x<h])
    values=np.zeros(len(omega))
    for left,right in zip(knots,knots[1:]):
        mid=(max(l,left)+min(h,right))/2
        ks=np.arange(np.ceil((-L-mid)/gap),np.floor((L-mid)/gap)+1)
        j=ks[np.argmax(np.cos(residual[:,None]-3*gap*ks),1)]
        pref=np.r_[0,np.cumsum(2-2*np.cos(e+gap*j))]
        i,k=np.searchsorted(v,[left-omega,right-omega])
        values+=pref[k]-pref[i]
    return values/len(e)

import concurrent.futures as ft,os
n=16384

widths=np.arange(20,56,5)
def one(job):
 seed,ch=job;check=0.
 rng=np.random.default_rng(seed)
 def cn():return (rng.standard_normal(n)+1j*rng.standard_normal(n))/np.sqrt(2.)
 zz,z0,z8,z3=cn(),cn(),cn(),cn()
 K=10**(ch/10.)
 g=1. if ch==0 else abs(np.sqrt(K)+zz)/np.sqrt(K+1)
 out=np.empty((2,8,31,9))
 for ia in range(31):
  B=(1-ia/50)*1000;C=(1-3*ia/100)*1000;P=min(.18*C,12*np.log(C))
  data=[]
  for d in range(1,9):
   a=np.angle(np.sqrt(B/(d+2))*g+z0);b=np.angle(np.sqrt(B*(1+d)/(d+2))*g+z8)
   v=b-a
   data.append(worst(v,b+v/d,d))
  a=np.angle(np.sqrt(.1*(C-P))*g+z0);b=np.angle(np.sqrt(.9*(C-P))*g+z8);c=np.angle(np.sqrt(P)*g+z3)
  v=b-a;res=c-a-3*v/8;data.append(bounded(v,b+v/8,res));data=np.array(data)
  if ia in [0,17,18,19,30] and seed in (111001,111052,111396):
   for i in (0,480,1760,3040,3520,data[8].argmax()):
    om=omega[i];steps=np.arange(-4,5)
    slope=om+(v[:,None]+tau*steps)/8
    ix=np.argmax(np.where(abs(slope)<=np.pi/3,np.cos(c[:,None]-a[:,None]+3*om-3*slope),-3),1)
    check=max(check,abs(np.mean(2-2*np.cos(b+(v+tau*steps[ix])/8))-data[8,i]))
    for d in range(1,9):
     x=np.angle(np.sqrt(B*(1+d)/(d+2))*g+z8);y=np.angle(np.sqrt(B/(d+2))*g+z0)
     check=max(check,abs(np.mean(abs(np.exp(1j*(x+np.angle(np.exp(1j*(x-y+d*om)))/d-om))-1)**2)-data[d-1,i]))
  for j,stride in enumerate((1,8)):
   x=data[:,::stride];mid=x.shape[1]//2
   y=np.maximum.accumulate(np.maximum(x[:,mid:],x[:,mid::-1]),axis=1)
   out[j,:,ia]=y[:,widths*(32//stride)].T
 return out,check
if __name__=='__main__':
 t=time.perf_counter()
 jobs=[(seed,k) for seed in range(111001,111513) for k in (0,5,10)]
 results=[];check=0
 with ft.ProcessPoolExecutor(int(os.environ.get('TSP_JOBS', '4'))) as pool:
  for j,(r,v) in enumerate(pool.map(one,jobs),1):
   results.append(r);check=max(check,v)
   if j%192==0:print(j,'of',len(jobs),'max diff',check,'s',time.perf_counter()-t,flush=True)
 assert check<3e-12
 data=np.asarray(results).reshape(512,3,2,8,31,9)
 assert (np.diff(data,axis=3)>=0).all() and (data[:,:,0]+1e-14>=data[:,:,1]).all()
 np.savez_compressed(D/'wireless.npz',risk=data,seeds=np.arange(111001,111513),K=np.array([0,5,10]),widths=widths)
 print('raw',data.shape,data.size,check)

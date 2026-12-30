"""P4. Fixed receivers under a bounded slope; worst over a 0.25 deg grid.
Conditional on a unit block gain or a static Rician gain, Gaussian observation
noise can be rotated into each instantaneous signal's frame by circular symmetry.
Variance q is per-step *relative* oscillator phase noise (radians squared).
"""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd
from time import time
D=Path(__file__).resolve().parent
tau=2*np.pi
W=np.arange(20,56)
omega=np.deg2rad(np.arange(-55,55.01,.25))
def worst(v,e,d,curve=False):
    # Angular loss E[2-2cos(e-2pi k/d)], k=floor((d*omega+v+pi)/2pi)
    # sorted prefix sums integrate independent trials at every grid point
    a=np.argsort(v);s=v[a];prefix=np.r_[0j,np.cumsum(np.exp(1j*e[a]))]
    y=np.zeros(len(omega))
    lo=int(np.floor((s[0]+omega[0]*d+np.pi)/tau))
    hi=int(np.floor((s[-1]+omega[-1]*d+np.pi)/tau))
    for k in range(lo,hi+1):
        i,j=np.searchsorted(s,[(k-.5)*tau-omega*d,(k+.5)*tau-omega*d])
        y+=((prefix[j]-prefix[i])*np.exp(-1j*tau*k/d)).real
    z=2-2*y/len(e);m=len(z)//2
    if curve:return z
    return np.maximum.accumulate(np.maximum(z[m:],z[m::-1]))[W*4]
def bounded(v,e,residual,curve=False):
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
    m=len(omega)//2
    if curve:return values/len(e)
    return np.maximum.accumulate(np.maximum(values[m:],values[m::-1]))[W*4]/len(e)
def theory(w):
    d=max(i for i in range(1,9) if i*w<180)
    g=((1+2/d)/1.25)**2
    return (g-1)/(3*g-2)
def sample(seed,n,rho,K,q):
    r=np.random.default_rng(seed)
    def cn():return (r.normal(size=n)+1j*r.normal(size=n))/np.sqrt(2)
    gain=1 if K<0 else abs(np.sqrt(10**(K/10))+cn())/np.sqrt(1+10**(K/10))
    z0,z8,z3=cn(),cn(),cn()
    phi=np.vstack((np.zeros(n),np.cumsum(r.normal(size=(9,n))*np.sqrt(q),axis=0)))
    future=phi[9]-phi[8]
    rows=[]
    for ia in range(31):
        alpha=ia/100;B=(1-2*alpha)*rho;C=(1-3*alpha)*rho
        risks=[]
        for d in range(1,9):
            a=np.angle(np.sqrt(B/(2+d))*gain+z0)
            b=np.angle(np.sqrt(B*(1+d)/(2+d))*gain+z8)
            v=b-a+phi[8]-phi[8-d]
            risks.append(worst(v,b+v/d-future,d))
        # Fixed (0,3,8); nearest of eight lifts, unbounded decoding.
        # 3 is its own inverse modulo 8. No oracle phase or slope is used.
        P=min(.18*C,12*np.log(C))
        a=np.angle(np.sqrt(.1*(C-P))*gain+z0)
        b=np.angle(np.sqrt(.9*(C-P))*gain+z8)
        c=np.angle(np.sqrt(P)*gain+z3)
        v=b-a+phi[8]
        residual=c-a+phi[3]-3*v/8
        k=3*np.rint(8*residual/tau)
        full=np.mean(2-2*np.cos(b+(v+tau*k)/8-future))
        bounded_risk=bounded(v,b+v/8-future,residual)
        for w,col,triple in zip(W,np.array(risks).T,bounded_risk):
            rows.append([seed,n,rho,K,q,w,alpha,np.argmin(col)+1,min(col),triple,theory(w),full,*col])
    return rows
if __name__=='__main__':
    t=time()
    rng=np.random.default_rng(23);v,e=rng.normal(size=(2,512))
    for d in (1,4,8):
        y=np.array([np.mean(2-2*np.cos(e-tau*np.floor((v+d*x+np.pi)/tau)/d)) for x in omega])
        assert np.allclose(worst(v,e,d),[y[np.abs(omega)<=np.deg2rad(w)+1e-10].max() for w in W])
    rows=[]
    for rho,K,q in [(rho,K,q) for rho in (200,1000) for K in (-1,5,10) for q in (0.,1e-5,1e-4,1e-3)]+[(100000,-1,0.)]:
        for seed in (12171,12172,12173,12174):
            rows.extend(sample(seed,8192,rho,K,q))
        print(rho,K,q,round(time()-t,1),flush=True)
    table=pd.DataFrame(rows,columns='seed trials rho K q W alpha d best_pair triple theory unrestricted d1 d2 d3 d4 d5 d6 d7 d8'.split())
    table.to_csv(D/'wireless_trials.csv.gz',index=False)
    keys=['rho','K','q','W','alpha'];cols=['d'+str(i+1) for i in range(8)]
    avg=table.groupby(keys)[cols+['triple','theory','unrestricted']].mean().reset_index()
    avg['pair']=avg[cols].min(axis=1);avg['spacing']=avg[cols].idxmin(axis=1)
    avg['gain']=100*(1-avg.triple/avg.pair)
    avg.to_csv(D/'wireless.csv',index=False)
    res=[]
    for key,g in avg.groupby(keys[:-1]):
        a=g.alpha.to_numpy();y=g.gain.to_numpy();idx=np.where(np.diff(y>0))[0]
        switches=[a[i]-.01*y[i]/(y[i+1]-y[i]) for i in idx]
        res.append([*key,g.theory.iloc[0],y[0],y[15],len(idx),switches[0] if len(idx)==1 and y[0]>0 else np.nan])
    pd.DataFrame(res,columns='rho K q W theory gain0 gain15 crossings crossing'.split()).to_csv(D/'switches.csv',index=False)

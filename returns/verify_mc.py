"""Independent higher-count replication of the bounded receiver, W=40 deg/step.
Repeat the same 8 pair designs; one common draw per seed and configuration.
Use the identical endpoint rule with a finer frequency grid and distinct seeds."""
import wireless as w
import numpy as np,pandas as pd
from pathlib import Path
import inspect
from types import FunctionType
# Reuse the original simulation code with fewer cost points, never re-fit the design.
def check(seed,rho,K,q,n=65536):
    r=np.random.default_rng(seed)
    def cn():return (r.normal(size=n)+1j*r.normal(size=n))/np.sqrt(2)
    gain=1 if K<0 else abs(np.sqrt(10**(K/10))+cn())/np.sqrt(1+10**(K/10))
    z0,z8,z3=cn(),cn(),cn()
    phi=np.vstack((np.zeros(n),np.cumsum(r.normal(size=(9,n))*np.sqrt(q),axis=0)))
    future=phi[9]-phi[8]
    rows=[]
    for alpha in [0.,.10,.13,.14,.15,.16,.17,.18,.19,.20,.22,.25,.30]:
        B=(1-2*alpha)*rho;C=(1-3*alpha)*rho;risks=[]
        for d in range(1,9):
            a=np.angle(np.sqrt(B/(2+d))*gain+z0)
            b=np.angle(np.sqrt(B*(1+d)/(2+d))*gain+z8)
            v=b-a+phi[8]-phi[8-d]
            risks.append(w.worst(v,b+v/d-future,d)[0])
        P=min(.18*C,12*np.log(C))
        a=np.angle(np.sqrt(.1*(C-P))*gain+z0)
        b=np.angle(np.sqrt(.9*(C-P))*gain+z8)
        c=np.angle(np.sqrt(P)*gain+z3)
        v=b-a+phi[8];res=c-a+phi[3]-3*v/8
        risk=w.bounded(v,b+v/8-future,res)[0]
        rows.append([seed,rho,K,q,alpha,risk,*risks])
    return rows
if __name__=='__main__':
    # Index W*4 selects the same number of grid intervals with an 8x finer step.
    w.W=np.array([320]);w.omega=np.deg2rad(np.arange(-40,40.001,1/32))
    x=[]
    for rho,K,q in [(200,-1,0),(1000,-1,0),(1000,5,0),(1000,10,0),(1000,-1,.001),(100000,-1,0)]:
        for seed in range(901,909):x+=check(seed,rho,K,q)
    t=pd.DataFrame(x,columns='seed rho K q alpha triple d1 d2 d3 d4 d5 d6 d7 d8'.split())
    t.to_csv(w.D/'mc_check_raw.csv',index=False)
    a=t.groupby(['rho','K','q','alpha']).mean().drop(columns='seed').reset_index()
    a['pair']=a.filter(regex='^d[1-8]').min(axis=1);a['gain']=100*(1-a.triple/a.pair)
    print(a[a.alpha==.15][['rho','K','q','gain']])
    a.to_csv(w.D/'mc_check.csv',index=False)

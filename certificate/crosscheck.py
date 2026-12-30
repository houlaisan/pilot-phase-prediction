"""Second implementation, for diagnostics. Neither floating point nor MC decides the certificate."""
from itertools import combinations
import numpy as np
from scipy.special import ndtr
import math
from pathlib import Path
import csv
root=Path(__file__).resolve().parent
def check(P,cut):
    lowest=1.;ix=None;crossed=0
    # Absolute pilot times, endpoints of independent width-five bins
    # and a complex-vector implementation of the projected separation.
    for i,j,l in combinations(range(65),3):
        u=(j-i)/(l-i)
        grad=2*(65-i)/(l-i)-1
        bound=1/(1+2*P/grad**2)
        if bound>cut:continue
        idx=[k for k in range(1,l-i) if (65-i)*k%(l-i)]
        k=min(idx,key=lambda k:abs(math.remainder(k*(j-i),l-i)))
        ang=2*math.pi*k/(l-i)
        m=np.exp(1j*ang*(j-i));y=np.exp(1j*ang*(65-i))
        w=2*u-1
        xx=np.arange(0,P,5)
        t=1/(1+2*((P-xx)+xx*w*w)/grad**2)
        V=(1-t)*(1-y)
        B=1j*t*w*m.imag*(1+y)/grad
        d=abs(V+(xx+2.5)*B)-2.5*abs(B)
        lbd=t+.5*ndtr(-abs(m-1)*np.sqrt((xx+5)/2))*np.maximum(d,0)**2
        crossed+=1
        if min(lbd)<lowest:
            lowest=min(lbd);ix=i,j,l,k,xx[lbd.argmin()]
    print('comparison at',P,crossed,lowest,ix)
    assert lowest>cut
def replay():
    rng=np.random.default_rng(7271)
    for P,d,p,z,upper in [(420,9,[179,143,79,19],[14,14,13,13],.001489),(900,9,[653,141,80,26],[19,17,15,16],.000629),(4200,14,[3709,374,42,75],[25,20,18,21],.0001284),(42000,14,[40850,448,53,649],[33,25,22,29],.00001269)]:
        p,z=np.array(p),np.array(z)
        b=1/(2*p)+.75*((np.arcsin(np.sqrt(z/p)))**2-z/p)/z**2
        M=np.c_[np.ones(4),[64,63,64-d,0]]
        W=M.T/b
        weights=np.array([1,65])@np.linalg.solve(W@M,W)
        assert np.allclose(weights@M,[1,65])
        losses=[]
        for rep in range(25):
            a,t=rng.uniform(-np.pi,np.pi,(2,40000))
            mu=np.exp(1j*(a[:,None]+M[:,1]*t[:,None]))
            y=mu*np.sqrt(p)+(rng.normal(size=mu.shape)+1j*rng.normal(size=mu.shape))/np.sqrt(2)
            e=np.angle(y)
            lift=lambda x,r:x+2*np.pi*np.rint((r-x)/(2*np.pi))
            e[:,2]=lift(e[:,2],e[:,0]+d*(e[:,1]-e[:,0]))
            e[:,3]=lift(e[:,3],e[:,0]+64/d*(e[:,2]-e[:,0]))
            losses.extend(abs(np.exp(1j*(e@weights-a-65*t))-1)**2)
        print('MC check',P,'mean',np.mean(losses),'se',np.std(losses)/1000,'cap',upper)
        assert np.mean(losses)<upper+6*np.std(losses)/1000
if __name__=='__main__':
    check(420,.00161)
    check(975,.000635)
    replay()


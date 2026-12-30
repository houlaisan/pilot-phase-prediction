"""Alternate SciPy implementation and operating rule for amplitude.py.
This floating-point check does not supply the interval proof."""
import csv,itertools,math
import numpy as np
from pathlib import Path
from scipy.special import roots_legendre,ive,erfc
from flint import arb
root=Path(__file__).resolve().parent
rev=np.array([0,1,10,64])
tim=64-rev
w0=np.array([2,-1,0,0])
wA=np.array([9,-10,1,0])
wD=np.array([9,-4,-6,1])
thresholds=[np.array([-.45,.45])]*3+[np.array([0.])]
def parse(f):
    with (root/f).open(encoding='utf-8-sig') as file:return list(csv.DictReader(file))
def mid(a):return float(arb(a).mid())
def arrive(p,ell,m):
    # Direct integration in the shifted radius up to a negligible Gaussian tail.
    z,w=roots_legendre(m)
    tables=[]
    for a,k,cuts in zip(p,ell,thresholds):
        edges=np.r_[-np.sqrt(a),cuts,10.]
        vals=[]
        for lo,hi in zip(edges,edges[1:]):
            lo=max(lo,-10.)
            u=(lo+hi)/2+(hi-lo)/2*z
            r=u+np.sqrt(a)
            a0=np.arange(np.max(abs(k))+1)
            f=ive(a0[:,None],2*np.sqrt(a)*r)
            vals.append(f@((hi-lo)*w*r*np.exp(-u*u)))
        tables.append(np.asarray(vals))
    return tables
def compute(p,alpha,beta,M=21,L=128,m=96,keep=False):
    i,j=np.meshgrid(np.arange(-M,M+1),np.arange(-M,M+1),indexing='ij')
    ell=w0[:,None,None]+wA[:,None,None]*i+wD[:,None,None]*j
    assert np.all(ell.sum(axis=0)==1) and np.all((ell*tim[:,None,None]).sum(axis=0)==65)
    B=arrive(p,ell,m)
    sinc=np.sinc((i-alpha)/L)*np.sinc((j-beta)/L)
    D={};stats={}
    nom=np.zeros_like(sinc)
    for key in itertools.product(*(range(len(b)) for b in B)):
        C=math.prod(b[idx][abs(k)] for b,idx,k in zip(B,key,ell))
        nom+=C
        g=np.zeros((L,L));g[i,j]=C*sinc
        f=np.fft.fft2(g)
        if keep:
            # Offset is referred to the residual cell center. The unknown true phases cancel.
            D[key]=np.exp(-1j*np.angle(f))
        stats[key]=[math.prod(b[idx,0] for b,idx in zip(B,key)),np.abs(f).mean()]
    g=np.zeros((L,L));g[i,j]=nom*sinc
    return stats,D,2-2*np.abs(np.fft.fft2(g)).mean()

def receiver(y,p,alpha,beta,D):
    """Single record of complex samples in reverse-time order. D is from compute(...,keep=True)."""
    L=next(iter(D.values())).shape[0]
    key=tuple(np.searchsorted(t,abs(z)-np.sqrt(v),side='right') for t,z,v in zip(thresholds,y,p))
    a=np.angle(y)
    residual=np.array([wA@a,wD@a])
    cell=np.floor(residual*L/(2*np.pi)+.5).astype(int)
    offset=residual-2*np.pi*cell/L
    return np.exp(1j*(w0@a+offset@np.array([alpha,beta])))*D[key][tuple(cell%L)]
def verify():
    allcells=parse('boxes.csv')
    output=[['P','nodes','L','risk','angle_risk','max_abs_bin_mass_discrepancy','max_abs_bin_gain_discrepancy','equivariance_max_error']]
    rng=np.random.default_rng(441306)
    for row in parse('amplitude.csv'):
        p=np.array([int(row['p'+str(k)]) for k in rev])
        P=int(row['P'])
        alpha=float(row['alpha']);beta=float(row['beta'])
        ref=[r for r in allcells if r['P']==str(P)]
        for n,L in [(64,128),(96,128),(96,256)]:
            stats,D,R0=compute(p,alpha,beta,m=n,L=L,keep=L==128)
            mass,gain=np.sum(list(stats.values()),axis=0)
            U=2-2*gain
            dm=max(abs(mid(z['bin_mass'])-u[0]) for u,z in zip(stats.values(),ref))
            assert dm<3e-14 and abs(mass-1)<1.e-13
            if L==128:
                dg=max(abs(mid(z['integrated_abs_truncated'])-u[1]) for u,z in zip(stats.values(),ref))
                assert dg<3e-14
                assert abs(U+2*mid(row['Fourier_tail'])-mid(row['risk_upper']))<1.e-13
                assert abs(R0+2*mid(row['Fourier_tail'])-mid(row['angle_only_risk_upper']))<1.e-13
                errs=[]
                for _ in range(2048):
                    az,sl=rng.uniform(-np.pi,np.pi,2)
                    y=np.sqrt(p)+(rng.normal(size=4)+1j*rng.normal(size=4))/np.sqrt(2)
                    t=receiver(y*np.exp(1j*(az+tim*sl)),p,alpha,beta,D)
                    errs.append(abs(t-np.exp(1j*(az+65*sl))*receiver(y,p,alpha,beta,D)))
                eq=max(errs)
                assert eq<1e-12
            else:dg=eq=''
            print(P,n,L,'risk, no radii, max discrepancies',U,R0,dm,dg,eq)
            output.append([P,n,L,U,R0,dm,dg,eq])
    with (root/'check.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(output)
if __name__=='__main__':verify()

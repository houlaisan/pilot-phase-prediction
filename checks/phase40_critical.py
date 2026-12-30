"""Independent polar integration of fixed endpoint circular Bayes risk.
No hardware. rho is total budget. Print and save convergence diagnostics.
"""
import numpy as np, csv
from scipy.special import ive
from scipy.optimize import brentq
from pathlib import Path
def pair(p,q,r,g,n=14,L=512):
    # R=sqrt(p)+t, integrate radial excess with Hermite weights
    t,w=np.polynomial.hermite.hermgauss(n)
    M=int(np.ceil(2+np.sqrt(4*g*43)))
    m=np.arange(-M,M+1)
    def kernel(p,j):
        R=np.sqrt(p)+t
        X=2*np.sqrt(p)*R[:,None]
        A=ive(abs(j),X)
        A[R<=0]=0
        return 2*w[:,None]*R[:,None]*A
    a=kernel(p,1-m)
    b=kernel(q,m)
    weights=a[:,m==1].sum()*b[:,m==0].sum()
    V=a[:,None,:]*b[None,:,:]*np.exp(-(m-1-r)**2/(4*g))
    assert L>2*M+1
    return 2*(1-np.abs(np.fft.fft(V,n=L,axis=-1)).sum()/L/weights)
def test(N,h,rho,beta,n,L):
    r=h/N
    alpha=(1+r)/(3+4*r)
    B=(1-2*alpha)*rho
    p0=B*r/(1+2*r)
    g=np.log(rho)/(np.pi*beta)**2
    def slope(z):
        p=p0-z*g
        d=.002*p
        v=lambda u: pair(p+u,B-p-u,r,g,n,L)
        return ((v(-2*d)-v(2*d))+8*(v(d)-v(-d)))/(12*d)*rho**3/g
    z=brentq(slope,-1,3,xtol=1e-6)
    return dict(N=N,h=h,rho=rho,Nc_over_pi=beta,n=n,grid=L,g=g,shift_over_g=z,limit=2/(1+2*r),gradient_left=slope(z+.05),gradient_right=slope(z-.05))
if __name__=='__main__':
    rows=[]
    for N,h in [(8,1),(4,2),(8,7)]:
        for beta in [.55,.97]:
            for rho in [2000,20000,100000]:
                for n,L in [(10,256),(18,1024)]:
                    row=test(N,h,rho,beta,n,L)
                    assert row['gradient_left']<0<row['gradient_right']
                    rows.append(row)
                print(N,h,beta,rho,*(round(a['shift_over_g'],6) for a in rows[-2:]),round(row['limit'],5),flush=True)
    for L in [2048,4096,8192,16384]:
        row=test(4,2,100000,.97,12,L)
        assert row['gradient_left']<0<row['gradient_right'] and row['shift_over_g']<0
        rows.append(row)
        print(L,row['shift_over_g'],flush=True)
    with Path(__file__).with_suffix('.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,rows[0]);out.writeheader();out.writerows(rows)


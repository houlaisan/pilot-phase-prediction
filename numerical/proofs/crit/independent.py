"""Independent floating-point comparison with centered radial score, no claim of rigor.
Different rule, angle construction, parameter differentiation at centered radii.
"""
from pathlib import Path
import numpy as np
from scipy.special import roots_hermite,roots_legendre
from scipy.optimize import brentq
import csv,sys
from math import sqrt,pi,log
dest=Path(__file__).resolve().parent
def direction(rho,dp=0,m=16,order=42,panels=1):
    x,w=roots_hermite(m)
    def moments(p,order):
        z=2*(p+x*sqrt(p))
        h=x[None,:]/np.sqrt(2*z[:,None])
        dv=-2*h*h
        A=2*np.arcsin(h)
        ww=w[None,:]/np.sqrt(1-h*h)
        ir=ww.sum(axis=1)/(pi*np.sqrt(2*z))
        f=2*(sqrt(p)+x)*ir*w
        ww/=ww.sum(axis=1,keepdims=True)
        delta=(ww*dv).sum(axis=1)
        dif=-2*np.sin(A[:,:,None]*order/2)**2
        mean=1+np.einsum('ij,ijk->ik',ww,dif)
        dz=2+x/sqrt(p)
        score=1/z+dz*delta
        deriv=dz[:,None]*np.einsum('ij,ijk->ik',ww*(dv-delta[:,None]),dif)
        return mean,deriv,f,score
    n=np.arange(-17,21)
    g=log(rho)/(.95*pi)**2
    a,b,c,d=moments(rho/10+dp,n-1)
    e,f,h,i=moments(.3*rho-dp,n)
    u,v=roots_legendre(order)
    u=np.concatenate([(u+1+2*j)/panels-1 for j in range(panels)]) if panels>1 else u
    v=np.tile(v/panels,panels)
    # y=pi(1-t^4), t in [0,1]
    t=(u+1)/2
    y=pi*(1-t**4); w=4*t**3*v
    E=np.exp(1j*n[:,None]*y-(n[:,None]-1.5)**2/(4*g))
    P=(a[:,None]*e)@E;D=(b[:,None]*e-a[:,None]*f)@E
    G=np.abs(P);S=d[:,None]+(-i)
    return np.sum((c[:,None]*h)*((2-G@w)*S-(np.real(D*np.conj(P))/G)@w))
def main():
    # The direct centered-radii calculation never uses the fixed-concentration score.
    with (dest/'coefficients.csv').open(encoding='utf-8-sig') as f:
        X=list(csv.reader(f))[1:]
    from flint import arb,ctx
    ctx.prec=90
    def midpoint(x):
        return float(arb(x).mid())
    coeff=np.array([[midpoint(v) for v in row[1:]] for row in X])
    rho_list=[5800.,5900.,5927.,5927.6891,5927.6893,5928.,6000.,6100.]
    rng=np.random.default_rng(525011)
    rho_list+=list(rng.uniform(5800.,6100.,8))
    results=[['rho','interpolant_slope','independent_coarse','independent_fine','difference','Jpp_interval_mid','Jpp_centered_FD','dH_interval_mid','dH_centered_FD','offset_root','tube_negative','tube_positive']]
    for x in rho_list:
        eta=(x-5950)/150
        H,B=np.polynomial.chebyshev.chebval(eta,coeff[:,:2])
        D=np.polynomial.chebyshev.chebval(eta,np.polynomial.chebyshev.chebder(coeff[:,0]))/150
        def a(u,v=0):return direction(u,v,22,135,2)
        eps=.01
        coarse=direction(x,0,16,80,2);fine=a(x)
        ll=a(x,-eps);rr=a(x,eps)
        dp=(rr-ll)/(2*eps)
        dr=(a(x+.5)-a(x-.5))
        rt=brentq(lambda s:direction(x,s,16,80,2),-eps,eps)
        results.append([x,H,coarse,fine,H-fine,B,dp,D,dr,rt,ll,rr])
        print(*results[-1])
        assert ll<0<rr and np.sign(H)==np.sign(fine)==-np.sign(rt)
        assert abs(H-fine)<1.e-18
        assert abs(dp/B-1)<1.e-5 and abs(dr/D-1)<.002
    with (dest/'cross.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(results)
    A=np.array(results[1:])
    print('max difference slope, max rel curvature, max rel derivative',max(abs(A[:,4])),max(abs(A[:,6]/A[:,5]-1)),max(abs(A[:,8]/A[:,7]-1)))
if __name__=='__main__':main()

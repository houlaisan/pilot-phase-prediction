"""Interval certificate for a unique crossing on the continuous budget interval.
Run python -B integrate.py then python -B prove.py. See local_proof.md."""
from flint import arb as A,arb_mat as MAT,ctx
import numpy as np
from pathlib import Path
import sys,math,time,csv,io
from functools import lru_cache
out=Path(__file__).resolve().parent
ctx.prec=112
T=A(8)
center=A(5950);width=A(150); RB=A('4');Rg=A('2.15')
NT=43;NY=31;Nnodes=48
pr=A('.95')**2*A.pi()**2
J=10;K=16;D=17
pi=A.pi()
@lru_cache(None)
def radial(n,Tnum):
    """Truncated exp(-x^2)/sqrt(pi) Gaussian rule. Verified via moments."""
    ctx.prec=3072
    mu=[T.erf()]; h=(-T*T).exp()/A.pi().sqrt()
    for i in range(1,n+1):
        mu.extend([A(0),mu[-1]*(2*i-1)/2-h*T**(2*i-1)])
    b=[A(0)]; r=[A(0)]; p=[A(1)]; norms=[mu[0]]
    for j in range(1,n+1):
        s=[A(0)]+p
        for i,w in enumerate(r):s[i]-=b[-1]*w
        norm=sum(v*mu[j+i] for i,v in enumerate(s))
        assert norm>0
        b.append(norm/norms[-1]);norms.append(norm);r=p;p=s
    e=np.diag([float(v.sqrt()) for v in b[1:n]],1)
    r0=np.linalg.eigvalsh(e+e.T)
    def evalp(x):
        q=A(0);p=A(1);dq=A(0);dp=A(0)
        for j in range(n):
            q,p,dq,dp=p,x*p-b[j]*q,dp,p+x*dp-b[j]*dq
        return p,dp,q
    roots=[];weights=[]
    for u in r0:
        x=A(float(u))
        for j in range(5):
            p,dp,_=evalp(x)
            x=(x-p/dp).mid()
        rad=A('1e-80')
        assert evalp(x-rad)[0]*evalp(x+rad)[0]<0
        y=x+A(0,rad)
        assert abs(y)<T and (not roots or y>roots[-1])
        _,dp,q=evalp(y)
        v=norms[-2]/(dp*q)
        assert v>0 and v.rad()<A('1e-44')
        roots.append(y);weights.append(v)
    assert len(roots)==n and (sum(weights)-mu[0]).contains(0)
    ctx.prec=112
    return [u+A(0) for u in roots],[w+A(0) for w in weights]

def asym(P,H):
    """Bessel enclosure polynomials in Z/z, Z=2P, abs(t)/sqrt(P)<=H."""
    Z=2*P;X=Z*(1-H);assert X>145
    a=[A(1)]
    for k in range(1,J):a.append(a[-1]*(2*k-1)**2/(8*k*Z))
    c=[[u for u in a], [a[0]]+[a[k]-a[k-1]*(2*k-1)/(2*Z) for k in range(1,J)]]
    initial=A(16)*math.prod(A(2*i-1)/(4*X) for i in range(1,J+1))+A('1e-22')
    err=[initial,initial]
    for n in range(1,K+1):
        c.append([c[-2][0]]+[c[-2][j]-2*n*c[-1][j-1]/Z for j in range(1,J)])
        err.append(err[-2]+(2*n/X)*(err[-1]+abs(c[-2][-1])/(1-H)**(J-1)))
    assert max(sum(abs(u)/(1-H)**j for j,u in enumerate(v)) for v in c)<10
    return c,err

def partitions(p,q,g,R):
    """Certify nonvanishing on all three Bernstein ellipses by Taylor majorants."""
    rad=T*(R+1/R)/2
    budget=width*(RB+1/RB)/2/center
    h1=budget+rad*(1+budget).sqrt()/p.sqrt()
    h2=budget+rad*(1+budget).sqrt()/q.sqrt()
    rlog=-(1-budget).log()
    eps=pr*rlog/(4*center.log()*(center.log()-rlog))
    print('disk',budget,h1,h2,eps)
    assert 1/(4*g)-eps>A('.25')
    assert 2*q*(1+h2)<5500
    c,ep=asym(p,h1);d,eq=asym(q,h2)
    assert h1<A('.62') and h2<A('.38')
    plus=[];minus=[];E=A('1e-20')
    B=[(1-h1)**(-s)*(1-h2)**(-t) for s in range(J) for t in range(J)]
    B0=[v-1 for v in B]
    for i in range(K):
        k=A(i)+A('.5');a=(-k*k/(4*g)).exp()*(-1)**i
        plus.append([a*(c[i+1][s]*d[i+2][t]+c[i][s]*d[abs(i-1)][t]) for s in range(J) for t in range(J)])
        minus.append([a*(c[i+1][s]*d[i+2][t]-c[i][s]*d[abs(i-1)][t]) for s in range(J) for t in range(J)])
        E+=abs(a)*(k/2+eps*k*k).exp()*11*(ep[i+1]+ep[i]+eq[i+2]+eq[abs(i-1)])
    # k=i+1/2 and -k. exp(ik(pi-x))=(-1)^i(sin(kx)+i cos(kx))
    F=MAT(plus);G=MAT(minus)
    W=[A(i)+A('.5') for i in range(K)]

    def test(t,s):
        if s>A('.5'):return False
        sincos=[(k*t).sin_cos() for k in W]
        vv=[[u[j%2]*k**j/math.factorial(j) for u,k in zip(sincos,W)] for j in range(D+1)]
        ww=[[u[1-j%2]*k**j/math.factorial(j) for u,k in zip(sincos,W)] for j in range(D+1)]
        U=MAT(vv)*F;V=MAT(ww)*G
        A0=(sum(U[0,i] for i in range(J*J))**2+sum(V[0,i] for i in range(J*J))**2).sqrt()
        aa=[A(1),s]
        for j in range(2,D+1):aa.append((s*aa[-1]+2*eps*aa[-2])/j)
        dev=E+sum(200*(-k*k/(4*g)).exp()*((s*k+eps*k*k).exp()-sum(a*k**j for j,a in enumerate(aa))) for k in W)
        for j in range(D+1):
            if j==0:
                dev+=sum((U[0,i]**2+V[0,i]**2).sqrt()*B0[i] for i in range(1,J*J))
            else:
                dev+=aa[j]*math.factorial(j)*sum((abs(U[j,i])+abs(V[j,i]))*B[i] for i in range(J*J))
            if dev>A0*A('.93'):return False
        return dev<A0*A('.93') and A0>A('1e-6')
    stack=[(A(0),pi,0)];parts=[]
    while stack:
        x,y,l=stack.pop()
        m=(x+y)/2
        if test(m,(y-x)*5/6):parts.append((x,y))
        else:
            assert l<25,(x,y,E)
            stack.extend([(x,m,l+1),(m,y,l+1)])
    print('certified angular panels',len(parts),'U error contribution',E,flush=True)
    return parts


def factors(P,n):
    x,w=radial(n,float(T))
    data=[]
    for xi,wi in zip(x,w):
        ratio=1+xi/P.sqrt()
        z=2*P*ratio
        U=[(2*pi*z).sqrt()*z.bessel_i(j,scaled=True) for j in range(K+2)]
        data.append((U,wi*ratio.sqrt(),[(-1)**(j-1)*math.factorial(j-1)*(j*ratio**2-1/P)/P**(j-1) for j in range(1,5)]))
    return data
def coeffs(p,q,n):
    F=factors(p,n);G=factors(q,n)
    re=[];im=[];ws=[]
    for U,wx,s1 in F:
        for V,wy,s2 in G:
            a=[U[i+1]*V[i+2] for i in range(K)]
            b=[U[i]*V[abs(i-1)] for i in range(K)]
            re.append([u+v for u,v in zip(a,b)])
            im.append([u-v for u,v in zip(a,b)])
            s,t,u,v=[x+(-1)**(j+1)*y for j,(x,y) in enumerate(zip(s1,s2))]
            ws.append([-2*wx*wy*d for d in [s,s*s+t,s**3+3*s*t+u,s**4+6*s*s*t+3*t*t+4*s*u+v]])
    return MAT(re),MAT(im),ws
@lru_cache(None)
def leg(l):
    return [A.legendre_p_root(l,i,weight=True) for i in range(l)]

def value(rho,parts):
    n,l=NT,NY
    p=rho/10;q=3*p;g=rho.log()/pr
    assert p>579 and p<611 and g<1
    A1,B1,ws=coeffs(p,q,n)
    K1=[A(i)+A('.5') for i in range(K)]
    amp=[(-k*k/(4*g)).exp()*(-1)**i for i,k in enumerate(K1)]
    sums=[A(0)]*(n*n)
    for lo,hi in parts:
        h=(hi-lo)/2;mid=(lo+hi)/2
        y=[mid+h*u for u,v in leg(l)]
        weights=[h*v/pi for u,v in leg(l)]
        basis=[[(a*(k*z).sin(),a*(k*z).cos()) for z in y] for k,a in zip(K1,amp)]
        ss=MAT([[b[0] for b in row] for row in basis])
        cc=MAT([[b[1] for b in row] for row in basis])
        m=A1*ss;M=B1*cc
        for i in range(n*n):
            acc=A(0)
            for j,wj in enumerate(weights):
                a=m[i,j];b=M[i,j]
                acc+=wj*(a*a+b*b).sqrt()
            sums[i]+=acc
    return [sum(z*w[k] for z,w in zip(sums,ws)) for k in range(4)]

def savecsv(name,rows):
    with (out/name).open("w",encoding="utf-8-sig",newline="") as f:csv.writer(f).writerows(rows)
def angles():
    return [pi*(2*i+1)/(2*Nnodes) for i in range(Nnodes)]
def sample():
    t0=time.time()
    parts=partitions(center/10,3*center/10,center.log()/pr,Rg)
    result=[["index","budget","Jp","Jpp","Jppp","Jpppp"]]
    for i,t in enumerate(angles()):
        rho=center+width*t.cos()
        v=value(rho,parts)
        assert all(z.rad()<A('1e-28') for z in v)
        result.append([i,rho.str(31),*[z.str(31) for z in v]])
        if i%8==7:print(i+1,'of',Nnodes,'last',rho,'elapsed',time.time()-t0,flush=True)
    savecsv('nodes.csv',result)
    savecsv('panels.csv',[['left','right','subdomain_check']]+[[x,y,'passed'] for x,y in parts])
if __name__=='__main__':sample()

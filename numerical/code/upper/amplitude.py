"""Uniform, achievable, amplitude-quantized bounds on the four-read grid.
Run python -B amplitude.py with python-flint 0.9.0. No archived inputs."""
from flint import arb as A,arb_mat as Mat,ctx
from pathlib import Path
import csv,itertools,time,math
if not __debug__:raise RuntimeError('Run with assertions enabled')
ctx.prec=120
out=Path(__file__).resolve().parent
pi=A.pi()
M=21
L=128
I=range(-M,M+1)
CASES=[(420,(248,127,33,12),'-0.120','-0.030'),(900,(713,132,35,20),'-0.106','-0.022')]
levels=[('-.45','.45')]*3+[('0',)]
def write(file,rows):
    with (out/file).open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)
def orders(i,j):
    return 2+9*i+9*j,-1-10*i-4*j,i-6*j,j
def tail():
    # At shell m, either |ell_1|>=8m or |ell_10|>=4m.
    m=M+1
    def part(c,P):
        x=(1+A(c*m)/(2*P))**(-c//2)
        return 8*x**m*(m/(1-x)+x/(1-x)**2)
    return part(8,132)+part(4,35)
def radial(p,nmax,cuts):
    # Precompute regularized gamma P(a,z) by recurrence toward small a.
    # n>=0. The jth summand at order n uses a=j+n/2+1.
    jmax=2*p+120
    smax=2*jmax+nmax+4
    def gamma_prob(z):
        g=[None]*(smax+1)
        for k in (smax,smax-1):
            a=A(k)/2
            g[k]=z.gamma_lower(a,regularized=1)
            c=(-z).exp()*z**(a-1)/a.gamma()
            for t in range(k-2,1,-2):
                g[t]=g[t+2]+c
                c=c*t/(2*z)
        return g
    pp=A(p)
    cdf=[gamma_prob((pp.sqrt()+A(t))**2) for t in cuts]
    res=[]
    for n in range(nmax+1):
        h=A(n)/2
        term=(-pp).exp()*pp**h*(h+1).gamma()/A(n+1).gamma()
        mass=[A(0) for _ in cdf]
        full=A(0)
        for j in range(jmax+1):
            full+=term
            k=2*j+n+2
            for l,g in enumerate(cdf):mass[l]+=term*g[k]
            term=term*(p*k)/(2*(j+1)*(j+n+1))
            if j>p and term<A('1e-27'):break
        assert j+2>p
        rem=term/(1-A(p)/(j+2))
        assert rem<A('1e-23'),(p,n,j,rem)
        vals=[A(0)]+[v+A(0,rem) for v in mass]+[full+A(0,rem)]
        a=[v-u for u,v in zip(vals,vals[1:])]
        if n==0:assert (vals[-1]-1).contains(0) and all(w>0 for w in a)
        if n in (1,2,4,10,17):
            ref=(pi*pp).sqrt()/2*((pp/2).bessel_i(h-A('.5'),scaled=True)+(pp/2).bessel_i(h+A('.5'),scaled=True))
            assert (vals[-1]-ref).contains(0)
        res.append(a)
    return list(zip(*res))
def sinc(x):
    return A(1) if x==0 else (pi*x).sin()/(pi*x)
def evaluate(P,p,alpha,beta):
    assert P==sum(p) and p[1]<=132 and p[2]<=35
    h=list(itertools.product(I,I))
    order=[tuple(map(abs,orders(i,j))) for i,j in h]
    assert all(sum(orders(i,j))==1 and sum(a*b for a,b in zip(orders(i,j),(0,1,10,64)))==-1 for i,j in h)
    bins=[radial(y,max(x[l] for x in order),cuts) for l,(y,cuts) in enumerate(zip(p,levels))]
    # Factors are the exact averages of exp(-i(i-alpha)x) on a symmetric cell.
    kernel=[sinc((i-A(alpha))/L)*sinc((j-A(beta))/L) for i,j in h]
    # Cell centers 2 pi k/L with integer k. Symmetry halves the first-axis evaluation.
    c=Mat([[(2*pi*i*k/L).cos() for i in I] for k in range(L)])
    s=Mat([[(2*pi*i*k/L).sin() for i in I] for k in range(L)])
    hL=L//2
    ch=Mat([[c[k,i] for i in range(len(I))] for k in range(hL+1)])
    sh=Mat([[s[k,i] for i in range(len(I))] for k in range(hL+1)])
    ct=c.transpose();st=s.transpose()
    details=[]
    def integrate(b):
        f=[v*b[0][a]*b[1][x]*b[2][y]*b[3][z] for v,(a,x,y,z) in zip(kernel,order)]
        T=Mat(len(I),len(I),f)
        x=ch*T;y=sh*T
        r=x*ct-y*st
        q=x*st+y*ct
        gain=A(0)
        for k in range(hL+1):
            subtotal=A(0)
            for l in range(L):
                d=r[k,l]**2+q[k,l]**2
                if d>0:subtotal+=d.sqrt()
                # Dropping a tiny nonnegative modulus gives a lower bound.
            gain+=(1 if k in (0,hL) else 2)*subtotal
        return gain/L**2
    total=A(0)
    for idx in itertools.product(*(range(len(v)) for v in bins)):
        b=[u[i] for u,i in zip(bins,idx)]
        y=integrate(b)
        mass=math.prod(t[0] for t in b)
        details.append([P,*idx,mass,y,2*(mass-y)])
        total+=y
    reference=integrate([list(map(sum,zip(*u))) for u in bins])
    error=tail()
    a=(2-2*total+2*error).upper()
    b=(2-2*reference+2*error).upper()
    print('case',P,p,alpha,beta,'bins',len(details),'omitted gain at most',error,flush=True)
    print('quantized upper',a,'angle-only upper',b,flush=True)
    assert a<A('.0013658' if P==420 else '.00061195')
    assert b<A('.00136795' if P==420 else '.0006124')
    return [P,*p,alpha,beta,M,L,len(details),error,total,a,b],details
def main():
    start=time.time()
    big=[['P','p0','p1','p10','p64','alpha','beta','M','L','bins','Fourier_tail','gain_truncated','risk_upper','angle_only_risk_upper']]
    details=[['P','bin0','bin1','bin10','bin64','bin_mass','integrated_abs_truncated','twice_mass_minus_gain']]
    for args in CASES:
        x,y=evaluate(*args);big.append(x);details+=y
        print('elapsed',time.time()-start,flush=True)
    write('amplitude.csv',big)
    write('boxes.csv',details)
if __name__=='__main__':main()

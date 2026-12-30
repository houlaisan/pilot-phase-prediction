"""Cellwise circular decision, integer lifts implicit. Verified with Arb in python-flint."""
from functools import lru_cache
import csv,math,time
from pathlib import Path
from flint import arb as A,acb as C,ctx
D=Path(__file__).resolve().parent
ctx.prec=160
if not __debug__:raise RuntimeError('assertions required')
# P,d,p0,p1,pd,p64,1000*gamma1,1000*gamma2. Distances run backward from time N.
cases=[(420,10,248,127,33,12,59,-30),(900,10,713,132,35,20,28,-22),(4200,11,3916,175,38,71,6,-17),(42000,11,41081,220,53,646,1,-16)]
@lru_cache(None)
def moment(p,j):
    if j==0:return A(1)
    x=A(p)/2
    return (A.pi()*p).sqrt()/2*(x.bessel_i(A(j-1)/2,scaled=True)+x.bessel_i(A(j+1)/2,scaled=True))
def bound(M,K,J):
    a,b,c=map(A,['.6','.02','.45'])
    def geo(y,p,k):
        return 2*(p*y.sinh()**2-(k+1)*y).exp()/(1-(-y).exp())
    # k outside and sum over all possible second indices, then first-index range and j outside
    eps=geo(a,54,K)*(1+geo(b,220,0))+(2*K+1)*geo(c,220,J)
    return eps
def cell(t,M=256,K=120,J=320):
    P,d,p0,p1,pd,p64,g,h=t
    assert P==p0+p1+pd+p64 and pd<=54 and p1<=220
    gc=A(g)/1000;hc=A(h)/1000
    eps=bound(M,K,J)
    assert eps<A('1e-16')
    T=[[C(0)]*M for _ in range(M)]
    n=0
    for k in range(-K,K+1):
        sk=((k+gc)/M).sinc_pi()
        for l in range(-((J+d*k-1)//64),(J-d*k+1)//64+1):
            j=-1+d*k+64*l
            assert abs(j)<=J
            c=moment(p0,abs(1+k+l-j))*moment(p1,abs(j))*moment(pd,abs(k))*moment(p64,abs(l))
            T[k%M][l%M]+=c*sk*((l+hc)/M).sinc_pi()
            n+=1
    rows=[C.dft(row) for row in T]
    gross=sum(sum(abs(v) for v in C.dft(col)) for col in zip(*rows))
    rr=2-2*gross/(M*M)+A(0,2*eps)
    assert rr>0 and rr.rad()<A('1e-16'),rr
    x=A.pi()/64
    u=x.sin()**2;v=(14*x).sin()**2;a=(4*x).sin()**2;b=(56*x).sin()**2
    y1=(b-v)/(u*b-v*a);y14=(u-a)/(u*b-v*a)
    C2=(63*y1+700*y14)/1024
    assert C2>A('2.68109') and C2<A('2.68110')
    L=A(33)**2/(2048*P)
    E=L+L*C2*(2*A(P).log()-A(P).log().log()/2)/P
    # independent thresholds
    cap=A({420:'0.0013681',900:'.0006124',4200:'.00012773',42000:'.0000126751'}[P])
    assert rr<cap and (rr<E if P!=420 else rr>E),(rr,cap,E)
    print(P,M,n,'R',rr,'E',E,'scaled',(rr-L)/(E-L),flush=True)
    enc=lambda q:q.str(30)
    return [*t,M,K,J,n,enc(eps),enc(rr),enc(E),enc((rr-L)/(E-L)),enc((rr/E-1)*100),float(rr),float(E),float((rr-L)/(E-L))]
if __name__=='__main__':
    start=time.perf_counter()
    rows=[cell(t) for t in cases]
    with open(D/'cell.csv','w',newline='') as z:
        csv.writer(z).writerows(['P d p0 p1 pd p64 g1000 h1000 M K J harmonics tail_ball risk_ball E_ball excess_ball percent_ball risk E excess'.split()]+rows)
    print('duration',time.perf_counter()-start)

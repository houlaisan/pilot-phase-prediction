"""Finite-budget certificates. python-flint 0.9.0. No floating-point search in acceptance."""
from flint import arb as A,ctx
from math import comb
from functools import lru_cache
from pathlib import Path
from csv import writer
ctx.prec=150
if not __debug__: raise RuntimeError('Enable assertions')
out=Path(__file__).resolve().parent
pi=A.pi()
def f(a,b):return A(int(a))/int(b)
def twiceQ(x):return (x/A(2).sqrt()).erfc()
def score(P):
    S=f(33,32)
    return S*S/(2*P+S*S)
# Distances from time 64 are 0,1,d,64. Last weight at each site is applied to
# a lifted angle, on the consistent common affine branch.
specs={420:(9,[179,143,79,19],[14,14,13,13]),
       900:(9,[653,141,80,26],[19,17,15,16]),
       4200:(14,[3709,374,42,75],[25,20,18,21]),
       42000:(14,[40850,448,53,649],[33,25,22,29])}

def feasible(P):
    d,p,z=specs[P]
    assert sum(p)==P and all(0<y<x for x,y in zip(p,z))
    b=[];s=[];tail=A(0)
    for x,y in zip(p,z):
        a=(f(y,x).sqrt()).asin()
        s.append(a*a/(2*y))
        b.append(f(1,2*x)+3*(a*a-f(y,x))/(4*y*y))
        tail+=twiceQ(A(2*y).sqrt())
    slips=[]
    for i,j,r in [(1,2,A(d)),(2,3,f(64,d))]:
        var=(r-1)**2*s[0]+r*r*s[i]+s[j]
        slips.append(twiceQ(pi/var.sqrt()))
    t=[1,2,d+1,65]
    G=[sum(A(x)**j/v for x,v in zip(t,b)) for j in range(3)]
    det=G[0]*G[2]-G[1]**2
    assert det>0
    V=G[2]/det
    weights=[(G[2]-x*G[1])/det/v for x,v in zip(t,b)]
    assert (sum(weights)-1).contains(0) and sum(w*x for w,x in zip(weights,t)).contains(0)
    assert (sum(w*w*v for w,v in zip(weights,b))-V).contains(0)
    return (V,tail,*slips,V+4*(tail+sum(slips)))
@lru_cache(None)
def trig(k,D):
    x=f(k,D)
    return x.sin_pi(),x.cos_pi()
@lru_cache(None)
def overlap(k,D,u):
    return (A(u).sqrt()*abs(trig(k,D)[0])).erfc()
def exclude_triples(P,cap,step=10):
    cap=A(cap)
    required=A('.0006387') if P==975 and step==10 else cap
    blocks=0;local=0;count=0;worst=1.0;where=None
    for h in range(1,64):
        for D in range(2,66-h):
            S=1+f(2*h,D)
            base=S*S/(2*P+S*S)
            for m in range(1,D):
                count+=1
                if base>cap:
                    local+=1
                    continue
                choices=[k for k in range(1,D) if (k*h)%D]
                assert choices # remaining h is strictly below D
                k=min(choices,key=lambda j:min(j*m%D,D-j*m%D))
                v=f(2*m-D,D)
                x=trig((h*k)%(2*D),D)
                amp=v*trig((2*k*m)%(2*D),D)[0]*x[1]/S
                for l in range(0,P,step):
                    u=min(l+step,P)
                    t=S*S/(S*S+2*(P-l*(1-v*v)))
                    blocks+=1
                    a=(1-t)*x[0]
                    # affine signed distance at the two ends, hull before squaring
                    L=a-t*l*amp;H=a-t*u*amp
                    M=L.union(H)
                    o=overlap(min(k*m%D,D-k*m%D),D,u)
                    bound=t+o*M.abs_lower()**2
                    assert bound>required,(h,D,m,k,l,u,bound)
                    if float(bound)<worst:
                        worst=float(bound);where=(h,D,m,k,l,u)
    assert count==comb(65,3)
    if P==975 and step==10:
        assert (count,local,blocks)==(43680,39929,367598)
    print('triple signal',P,'triples',count,'score-only',local,'share cells',blocks,'diagnostic minimum on remaining cells',worst,where)
def check():
    print('alpha=1/16 net 2,3,4,5:',[1200-75*j for j in range(2,6)])
    assert score(825)>A('.000644')
    S=A(3)
    assert S*S/(2100+S*S)>A('.00426')
    # Leading low-energy comparison, independently of integer or floating-point trees.
    # u=x^2. K convex: pi*K <= (1-u)*22/7+4u. Drop x^3 to x^2.
    assert f(22,7)**2<4*f(11,10)*(f(33,10)-f(6,7))
    a=3*pi/4-2;b=(3*pi/4-1)/2
    assert 2*a*a<1 and 1/(1-b*b/4)<f(11,10)**2
    assert f(11,10)**2<f(14,13)**3 and f(8,7)**3<f(14,12)**3
    # N=64, h=1. C_2 certified separately in allocation/proof.py.
    c1=f(63,1024)/f(1,64).sin_pi()**2
    assert A('25.55')<c1<A('25.56')
    v1,v2,v3,v4=[f(k,64).sin_pi()**2 for k in (1,14,4,56)]
    c2=(f(63,1024)*(v4-v2)+f(700,1024)*(v1-v3))/(v1*v4-v2*v3)
    assert A('2.6810940909')<c2<A('2.6810940911')
    assert c1-c2>A('22.8') and c1-c2<A('23')
    exact_bounds={420:('.001264','.001489'),900:('.000590','.000629'),4200:('.0001265','.0001284'),42000:('.00001265','.00001269')}
    with (out/'certificate.csv').open('w',newline='') as h:
        w=writer(h);w.writerow('P d energy cuts score variance tail slip1 slip2 upper expansion'.split())
        for P,(d,p,z) in specs.items():
            lo=score(P); vals=feasible(P);R=A(P)
            H=f(1089,2048)/R*(1+c2*(2*R.log()-R.log().log()/2)/R)
            print(P,'lower',lo,'upper',vals[-1],'two terms',H,flush=True)
            assert lo>A(exact_bounds[P][0]) and vals[-1]<A(exact_bounds[P][1])
            w.writerow([P,d,' '.join(map(str,p)),' '.join(map(str,z)),lo,*vals,H])
    # Screen with the conservative 635e-6 bound before the stronger cell test.
    exclude_triples(975,'.000635')
    exclude_triples(420,'.00161')
if __name__=='__main__':check()


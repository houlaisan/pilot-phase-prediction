"""R12 shift certificates. python -B lower12.py"""
from collections import Counter
from pathlib import Path
from itertools import combinations
from functools import lru_cache
import math,sys,platform,time,csv
import flint
from flint import arb as R,ctx
if not __debug__:raise RuntimeError("Do not use -O")
ctx.prec=180
dst=Path(__file__).resolve().parent
tic=time.perf_counter()
def read(name):
    with open(dst/name,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,header,rows):
    with open(dst/name,'w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
def whole(x):
    return int(math.floor(float(x)))
print("python",sys.version.split()[0],platform.system(),platform.machine(),"python-flint",flint.__version__,"Arb bits",ctx.prec)
pi=R.pi();S=R(33)/32
c=[R(m*(64-m))/1024 for m in range(1,33)]
def sr(k):
    return (pi*(k%128)/64).sin() if k%64 else R(0)
def cr(k):
    return sr(32+k)
A=[[sr(k*m)**2 for m in range(1,33)] for k in range(1,33)]

D=[[R(m-32)/32*sr(2*k*m) for m in range(1,33)] for k in range(1,33)]
for k,m in ((k,m) for k in range(1,33) for m in range(1,33)):
    assert (R(32-m)/32*sr(2*k*(64-m))).overlaps(D[k-1][m-1])
    assert A[k-1][m-1].overlaps(sr(k*(64-m))**2)
# Check two-term value from the (1,14) support with binding rows 1 and 4.
a0,b0,c0,d0=[sr(k)**2 for k in (1,14,4,56)]
C2=(c[0]*(d0-b0)+c[13]*(a0-c0))/(a0*d0-b0*c0)
gridN=32; knots=32
pgrid=[R(j)/gridN for j in range(4*gridN+1)]
phi=[(-x*x/2).exp()/(2*pi).sqrt() for x in pgrid]
Phi=[(x/R(2).sqrt()).erf()/2 for x in pgrid]
bins=[]
for j,(z,r) in enumerate(zip(pgrid,pgrid[1:])):
    w=Phi[j+1]-Phi[j]
    v=1+(z*phi[j]-r*phi[j+1])/w
    assert w>0 and z*z<v<r*r
    bins.append((w,v))
@lru_cache(None)
def tangent(index,knots):
    # y = index/knots. Jensen in Z^2 on each positive Gaussian bin.
    y=R(index)/knots;f=R(0);h=R(0)
    for w,v in bins:
        u=(2*y*v).sqrt()
        z=w*(-y).exp()/u.cosh()
        f+=z
        h+=z*(1+u*u.tanh()/(2*y))
    assert h>f>0
    return y,h,f

def pos(x):return x if x>0 else R(0)
def B(x):
    if x>30:return R(0)
    y,h,f=tangent(max(1,round(float(x)*knots)),knots)
    return pos(f+h*(y-x))

import numpy as np
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def norm(a,b):return sum(abs(x)*y for x,y in zip(a,b))
def com(a):return [x-a[0] for x in a[1:]]
def plus(a,b):return [x+y for x,y in zip(a,b)]
def getangle(h,p,rows):
    # Heuristic choice of rational shifts. No floating results are used to certify a leaf.
    H=np.array(h,dtype=float)
    U=np.stack([1-H/64,H/64])
    P=np.array(p,dtype=float)
    Q=np.linalg.solve((U*P)@U.T,U*P).T
    ang=np.array(rows)[:,None]*(np.pi/64)*H
    z=np.zeros((len(rows),2))
    for _ in range(7):z-=np.sin(2*(ang+z@U))@Q/2
    return np.rint(-z*1.e5).astype(int).tolist()
def row_bound(k,X,Y,h,p,w,v,eta):
    # Log-convex lower tangent in x, log d lower chord and exponential tangent at box midpoint.
    z=[-pi*k*t/64+R(X*(64-t)+Y*t)/6400000 for t in h]
    delta=pi*k/64+R(65*X-Y)/6400000
    if not 0<delta<pi/4:return
    sx=[a.sin()**2 for a in z]
    sd=[-u*(2*a).sin()*delta.cos() for a,u in zip(z,v)]
    x=dot(sx,p);d=delta.sin()/eta+dot(sd,p)
    xx=com(sx);dd=com(sd)
    lo=x-norm(xx,w);dl=d-norm(dd,w);dh=d+norm(dd,w)
    if not dl>0 or not 0<x<30 or not dh>dl:return
    y,b,f=tangent(max(1,round(float(x)*knots)),knots)
    alpha=(dh/dl).log()/(dh-dl)
    g=2*f*dl**2*(2*alpha*(d-dl)-b*(x-y)/f).exp()
    gc=[g*(2*alpha*da-b*dx/f) for da,dx in zip(dd,xx)]
    return k,X,Y,z,x,lo,dh,g,gc
def joint(P,h,p,w,v,eta,D,dvec,T,rows,debug=False):
    # At most three symmetric shifts. Discard a combination if determinant positivity is unresolved.
    vals=[]
    for k,(X,Y) in zip(rows,getangle(h,p,rows)):
        u=row_bound(k,X,Y,h,p,w,v,eta)
        if not u:continue
        vals.append(u)
        bound=D+u[-2]-norm(plus(dvec,u[-1]),w)
        if bound>T:return 'one',bound,[u[:3]]
    top=sorted(vals,key=lambda u:-float(u[-2]))[:4]
    penalties={}
    if debug:print('D',D,'terms',[(v[0],float(v[-2])) for v in top])
    for i,j in combinations(range(len(top)),2):
        t,r=top[i],top[j]
        ds=[(x-y).sin()**2 for x,y in zip(t[3],r[3])]
        x=dot(ds,p);xm=x-norm(com(ds),w)
        if not (xm>0 and t[5]>0 and r[5]>0):continue
        a=abs(t[4]+r[4]-x)+(t[4]-t[5])+(r[4]-r[5])+(x-xm)
        det=t[5]*r[5]-a*a/4
        if not det>0:continue
        cst=pi/(12*det.sqrt())
        pen=8*t[6]*r[6]*cst*(-4*(t[5]+r[5]+xm)/9).exp()
        penalties[i,j]=pen
        b=D+t[-2]+r[-2]-pen-norm(plus(dvec,plus(t[-1],r[-1])),w)
        if debug:print('two',i,j,float(b),float(pen))
        if b>T:return 'two',b,[t[:3],r[:3]]
    for i,j,l in combinations(range(len(top)),3):
        if not all(n in penalties for n in ((i,j),(i,l),(j,l))):continue
        t,r,s=top[i],top[j],top[l]
        b=D+t[-2]+r[-2]+s[-2]-penalties[i,j]-penalties[i,l]-penalties[j,l]-norm(plus(dvec,plus(t[-1],plus(r[-1],s[-1]))),w)
        if debug:print('three',i,j,l,float(b))
        if b>T:return 'three',b,[t[:3],r[:3],s[:3]]
def support(P,T,m,n,oriented=False):
    # Distances from last pilot. Every folded tree uses only invariant expressions.
    i=min(m,64-m)-1;j=min(n,64-n)-1
    if i%2==1 and j%2==1:
        assert R(1)/(2*(S/(2*(P-T)))**2)>T
        return [(1,'even',float(R(1)/(2*(S/(2*(P-T)))**2)),32)]
    eta=S/(2*(P-T))
    h=[0,m,n,64];hh=[t+1 for t in h]
    box=[R(min(P,1+whole(T/c[r]))) for r in (i,j)]+[R(P)]
    assert all(u==P or c[r]*u>T for u,r in zip(box,[i,j]))
    scale=[c[i],c[j],R(5)/8 if oriented else R(0)]
    stack=[(1,[R(0)]*3,box)];out=[]
    ss=[sr(k)/eta for k in range(1,33)]
    cc=[cr(k) for k in range(1,33)]
    row=sorted(range(32),key=lambda k:float(A[k][i]*box[0]+A[k][j]*box[1]))
    choices=[k+1 for k in row if k<15][:5]
    def proof(l,r,node):
        if sum(l)>P:return 'budget',sum(l),[]
        low=c[i]*l[0]+c[j]*l[1]
        if low>=T:return 'cost',low,[]
        for k in row:
            x=A[k][i]*r[0]+A[k][j]*r[1]
            if x>22:continue
            a=D[k][i]*(r[0] if D[k][i]>0 else l[0])+D[k][j]*(r[1] if D[k][j]>0 else l[1])
            g=B(x)*pos(ss[k]-a*cc[k])**2
            value=low+g*(2 if k<16 else 1)
            if value>T:return 'fixed',value,[(k+1,)]
        if not oriented:return
        p=[(a+b)/2 for a,b in zip(l,r)]
        w=[(b-a)/2 for a,b in zip(l,r)]
        p=[P-sum(p)]+p
        slope=S*dot(hh,p)/dot([t*t for t in hh],p)
        v=[S-slope*t for t in hh]
        dc=P-dot([z*z for z in v],p)
        deriv=[v[0]**2-z*z for z in v[1:]]
        bound=dc-norm(deriv,w)
        if bound>T:return 'score',bound,[]
        if p[0]>0 and max(a*b for a,b in zip(w,scale))<14:
            return joint(P,h,p,w,v,eta,dc,deriv,T,choices,node.bit_length()>36)
    while stack:
        node,l,r=stack.pop()
        result=proof(l,r,node)
        if result:
            name,value,items=result
            out.append((node,name,float(value),' '.join(str(t) for a in items for t in a)))
            continue
        if node.bit_length()>20 and not oriented:return
        if node.bit_length()>36:raise ValueError((m,n,choices,l,r))
        k=max(range(3),key=lambda k:float(scale[k]*(r[k]-l[k])))
        rl=r.copy();lr=l.copy()
        rl[k]=lr[k]=(l[k]+r[k])/2
        stack.extend([(node*2+1,lr,r),(node*2,l,rl)])
    return out
def main():
    prior=read('finite11.csv')
    book=[];supports=[];allrows=[]
    assert len(prior)==4
    for P,q,old in zip([420,900,4200,42000],[146,149,174,231],prior):
        T=R(q)/5
        def emit(g,a,b,mode,z):
            assert len(z)>0
            depth=max(u[0].bit_length()-1 for u in z)
            types=Counter(v[1] for v in z)
            supports.append([P,g[0],g[1],a,b,mode,len(z),depth]+[types[u] for u in ('even','cost','fixed','score','one','two','three','budget')])
            allrows.extend([[P,a,b,mode,*leaf] for leaf in z])
        exact=[];remaining=[]
        for i,j in combinations(range(1,33),2):
            rows=support(P,T,i,j)
            if rows:
                exact.append((i,j));emit((i,j),i,j,'fold',rows)
            else:
                remaining.append((i,j))
                for a in sorted({i,64-i}):
                    for b in sorted({j,64-j}):
                        emit((i,j),a,b,'full',support(P,T,a,b,True))
        assert len(exact)+len(remaining)==496
        assert set(k for key in exact for k in key)==set(range(1,33))
        H=S*S/(2*P);E=H*(1+C2*(2*R(P).log()-R(P).log().log()/2)/P)
        L=S*S/(2*(P-T)+S*S)
        assert int(old['P'])==P and R(old['lower_ball'])<L<R(old['upper_ball'])
        assert (L>E if P==420 else L<E)
        assert abs(E-R(old['two']))<R('1e-17')
        normval=(L-H)/(E-H)
        out=whole(normval*1000)
        assert R(out)/1000<normval<R(out+1)/1000
        leaves=[row for row in allrows if row[0]==P]
        mx=max(row[4].bit_length()-1 for row in leaves)
        book.append([P,float(T),float(H),float(E),float(L),float(L/E-1),float(normval),out/1000,
                     old['lower'],old['coeff_low'],len(exact),len(remaining),len(leaves),mx,str(L),str(E)])
        print(P,'T',float(T),'lower',float(L),'normalized',float(normval),'relative',float(L/E-1),
              'unfolded',remaining,'leaves',len(leaves),'depth',mx)
    save('lower12.csv','P T first two lower rel_low coeff_low outer_low lower11 coeff11 folded expanded leaves depth lower_ball two_ball',book)
    save('supports12.csv','P i j m n mode leaves depth even cost fixed score one two three budget',supports)
    save('cells12.csv','P m n mode node kind bound witness',allrows)
    print('All interval checks passed, trees',len(supports),'leaves',len(allrows),Counter(row[5] for row in allrows))
    print('seconds',time.perf_counter()-tic)
if __name__=='__main__':main()
"""Witness-only interval verifier. Does not use the search, binary floats, or NumPy.
Run python -B verify12.py with python-flint. Input is cells12.csv only.
All leaf supports and tree branches are reconstructed from the labels.
"""
from pathlib import Path
from itertools import combinations,product
from collections import defaultdict
from functools import cache
import csv,time
import flint
from flint import arb as Ball
if not __debug__:raise RuntimeError('Enable assertions')
flint.ctx.prec=224
tic=time.perf_counter()
pi=Ball.pi()
S=Ball(33)/32
print('precision',flint.ctx.prec,'python-flint',flint.__version__)
archive=defaultdict(dict)
with (Path(__file__).parent/'cells12.csv').open(encoding='utf8',newline='') as f:
    for item in csv.DictReader(f):
        name=(int(item['P']),int(item['m']),int(item['n']),item['mode'])
        u=int(item['node'])
        assert u>0 and u not in archive[name]
        archive[name][u]=(item['kind'],tuple(int(t) for t in item['witness'].split()))
# Upper and lower normal tails give mass and conditional moment on each bin.
z=[Ball(j)/32 for j in range(129)]
Q=[(a/Ball(2).sqrt()).erfc()/2 for a in z]
b=[a*(-a*a/2).exp()/(2*pi).sqrt() for a in z]
masses=[a-t for a,t in zip(Q,Q[1:])]
means=[1+(a-t)/u for a,t,u in zip(b,b[1:],masses)]
@cache
def tangent(j):
    y=Ball(j)/32
    f=Ball(0);grad=Ball(0)
    for p,v in zip(masses,means):
        h=(y*v*2).sqrt()
        r=2/(h.exp()+(-h).exp())
        f+=r*p
        grad+=v*r**2*h.sinh()*p/h
    return y,(-y).exp()*f,-1-grad/f
def logplane(x):
    # Any tangent is valid. A dyadic near x gives a short independent search.
    i=max(1,int((32*x+Ball(1)/2).mid().floor().unique_fmpz()))
    return tangent(i)
def inner(x,y):return sum(u*v for u,v in zip(x,y))
def width(q,hw):return sum(abs(a)*b for a,b in zip(q,hw))
def affine(z):return [a-z[0] for a in z[1:]]
def zipadd(x,y):return [u+v for u,v in zip(x,y)]
def verify_free(k,X,Y,p,hw,v,h,eta):
    offset=Ball(X)/100000
    slope=(Ball(Y)/100000-offset-k*pi)/64
    target=offset-slope
    assert 0<target<pi/4
    theta=[2*(offset+t*slope) for t in h]
    gap=[(1-u.cos())/2 for u in theta]
    score=[u.sin()*t*target.cos() for t,u in zip(v,theta)]
    x=inner(gap,p)
    shift=target.sin()/eta-inner(score,p)
    xdir=affine(gap);ddir=[-i for i in affine(score)]
    dr=width(ddir,hw)
    lo=shift-dr;hi=shift+dr
    assert hi>lo>0
    beta=(hi.log()-lo.log())/(2*dr)
    y,f,g=logplane(x)
    r=2*f*((x-y)*g+hi.log()+lo.log()).exp()
    slopeJ=[r*(g*a+2*beta*b) for a,b in zip(xdir,ddir)]
    return theta,gap,x-width(xdir,hw),hi,r,slopeJ
def cross(u,v,p,hw):
    g=[(1-(i-j).cos())/2 for i,j in zip(u[0],v[0])]
    least=inner(g,p)-width(affine(g),hw)
    s=[(i+j-k)/2 for i,j,k in zip(u[1],v[1],g)]
    upper=abs(inner(s,p))+width(affine(s),hw)
    det=u[2]*v[2]-upper*upper
    assert least>0 and u[2]>0 and v[2]>0 and det>0
    return 8*u[3]*v[3]*(-4*(u[2]+v[2]+least)/9).exp()*pi/(12*det.sqrt())
def check_tree(key,nT):
    P,m,n,mode=key
    entries=archive[key]
    # T=nT/5. Endpoint distances and prices are used in exact integer form.
    T=Ball(nT)/5;eta=S/(2*(P-T))
    h=[0,m,n,64]
    prices=[u*(64-u) for u in [m,n]]
    dom=[min(P,1+1024*nT//(5*q)) for q in prices]+[P]
    scale=prices+[640 if mode=='full' else 0]
    root=[Ball(v)/2 for v in dom]
    stack=[(1,root,root)];checked=0
    while stack:
        node,mids,hw=stack.pop()
        if node not in entries:
            assert node.bit_length()<40
            k=max(range(3),key=lambda t:hw[t]*scale[t])
            widths=hw.copy();widths[k]/=2
            for u in (0,1):
                child=mids.copy()
                child[k]+=(2*u-1)*widths[k]
                stack.append((2*node+u,child,widths))
            continue
        checked+=1
        kind,labels=entries[node]
        lv=[x-y for x,y in zip(mids,hw)]
        if kind=='budget':
            assert sum(lv)>P
            continue
        cost=inner(prices,lv[:2])/1024
        if kind=='even':
            assert not (m%2 or n%2) and 1/(2*eta*eta)>T
            continue
        if kind=='cost':
            assert cost>=T
            continue
        if kind=='fixed':
            k,=labels
            assert 1<=k<=32
            delta=k*pi/64
            xx=[(1-(2*delta*u).cos())/2 for u in (m,n)]
            aa=[(-2*delta*u).sin()*(1-Ball(u)/32) for u in (m,n)]
            x=inner(xx,mids)+width(xx,hw)
            a=inner(aa,mids)+width(aa,hw)
            d=delta.sin()/eta-a*delta.cos()
            y,f,g=logplane(x)
            # Exponentiating the log tangent is stronger than using a value tangent.
            assert d>0 and cost+(2 if k<=16 else 1)*d*d*f*(g*(x-y)).exp()>T
            continue
        assert mode=='full'
        p=[P-sum(mids)]+mids
        l=[u+1 for u in h]
        den=inner(p,[u*u for u in l])
        gamma=S*inner(p,l)/den
        v=[S-gamma*u for u in l]
        terms=[1-q*q for q in v]
        value=inner(terms,p)
        # Correct the cost representation to avoid cancellation in the center sum.
        vec=affine(terms)
        if kind!='score':
            assert len(labels)==3*{'one':1,'two':2,'three':3}[kind]
            shifts=[verify_free(*labels[q:q+3],p,hw,v,h,eta) for q in range(0,len(labels),3)]
            for sh in shifts:
                value+=sh[4]
                vec=zipadd(vec,sh[5])
            for t,u in combinations(shifts,2):value-=cross(t,u,p,hw)
        assert value-width(vec,hw)>T,(key,node,kind,value-width(vec,hw),T)
    assert checked==len(entries)
    return checked
used=set()
for P,q in [(420,146),(900,149),(4200,174),(42000,231)]:
    subset=set()
    merged=set()
    for i,j in combinations(range(1,33),2):
        if (P,i,j,'fold') in archive:
            subset.add((P,i,j,'fold'))
            merged.update([i,j])
        else:
            subset.update((P,a,b,'full') for a,b in product({i,64-i},{j,64-j}))
    assert len(merged)==32
    count=sum(check_tree(key,q) for key in sorted(subset))
    print('P',P,'trees',len(subset),'leaves',count,'verified')
    used.update(subset)
assert used==set(archive)
print('Complete witness replay passed, seconds',time.perf_counter()-tic)
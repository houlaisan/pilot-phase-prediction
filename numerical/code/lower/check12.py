"""Independent numerical audit for lower12.py. No imports from that program."""
import csv,sys,time,itertools,math
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from scipy.special import roots_legendre
from mpmath import mp
if not __debug__:raise RuntimeError("Assertions required")
tic=time.perf_counter()
mp.dps=60
dst=Path(__file__).resolve().parent
def read(name):
    with (dst/name).open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def folded(i):return 32-abs(i-32)
def price(i):return 1-(1-i/32)**2
records=defaultdict(dict)
for q in read("cells12.csv"):
    key=(int(q['P']),int(q['m']),int(q['n']),q['mode'])
    node=int(q['node'])
    assert node>0 and node not in records[key]
    records[key][node]=(q["kind"],float(q["bound"]),tuple(map(int,q["witness"].split())))
table={int(row['P']):row for row in read('lower12.csv')}
assert len(table)==4
S=33/32
# Resolve the two-column program independently. On each admissible support,
# candidate vertices come from a row and a coordinate axis or two rows.
idx=np.arange(1,33)
A=(1-np.cos(np.pi*np.outer(idx,idx)/32))/2
prices=price(idx)
def solve_pair(i,j):
    B=A[:,[i,j]]
    F=np.vstack([B,[1.,0.],[0.,1.]])
    r=np.r_[np.ones(32),0.,0.]
    a,b=np.triu_indices(len(F),1)
    det=F[a,0]*F[b,1]-F[a,1]*F[b,0]
    nz=abs(det)>1.e-10
    a=a[nz];b=b[nz];det=det[nz]
    V=np.stack([r[a]*F[b,1]-r[b]*F[a,1],F[a,0]*r[b]-F[b,0]*r[a]])/det
    valid=((F@V)>=r[:,None]-1.e-8).all(axis=0)
    return np.min(prices[[i,j]]@V[:,valid],initial=np.inf)
best=min((solve_pair(i,j),i+1,j+1) for i,j in itertools.combinations(range(32),2))
assert best[1:]==(1,14)
print('Two-site coefficient via independent vertex enumeration',float(best[0]),best[1:])
# Integrate the two normalized Gaussian densities and their harmonic mean
# directly rather than using the sech expression of the main script.
def direct(n,x):
    t,w=roots_legendre(n)
    u=np.sqrt(2*x)[:,None]
    a=-(12*(t+1)/2+u)**2/2;b=-(12*(t+1)/2-u)**2/2
    M=np.exp(a+b-np.logaddexp(a,b))
    return M@(w*12/np.sqrt(2*np.pi))
xx=np.arange(1,961)/32
D1=direct(160,xx);D2=direct(224,xx)
assert max(abs(D1-D2))<2.e-13
# Recover the Jensen function from positive Gaussian-bin moments by
# independent Gauss-Legendre quadrature on each bin.
z,w=roots_legendre(16)
grid=(np.arange(128)[:,None]+.5+z/2)/32
wt=w*np.exp(-grid*grid/2)/(64*np.sqrt(2*np.pi))
mass=wt.sum(axis=1);moment=(grid**2*wt).sum(axis=1)/mass
t=np.sqrt(2*np.outer(xx,moment))
integrands=np.exp(-xx[:,None])/np.cosh(t)
F=integrands@mass
H=(integrands*(1+t*np.tanh(t)/(2*xx[:,None])))@mass
assert np.all(F<D2)
print("Max direct harmonic quadrature change",max(abs(D1-D2)),"least direct / Jensen",min(D2/F))

corners=np.array(list(itertools.product([0.,1.],repeat=3)))
hardterms=Counter()
def evaldynamic(P,T,m,n,l,r,kind,witness):
    eta=S/(2*(P-T))
    h=np.array([0,m,n,64])
    q=corners*(r-l)+l
    vertex=np.c_[P-q.sum(axis=1),q]
    center=vertex.mean(axis=0)
    time=h+1
    v=S-time*S*(center@time)/(center@(time*time))
    assert abs((center*v)@time)<2.e-8
    cost=P-vertex@(v*v)
    if kind=='score':return min(cost)
    assert len(witness)==3*{'one':1,'two':2,'three':3}[kind]
    pieces=[]
    for k,X,Y in np.array(witness).reshape(-1,3):
        # Construct the affine phase shift by interpolation from two endpoints.
        slope=(Y/1.e5-k*np.pi-X/1.e5)/64
        phase=np.exp(2j*(X/1.e5+h*slope))
        delta=X/1.e5-slope
        assert 0<delta<np.pi/4
        x=vertex@(abs(phase-1)**2)/4
        dd=np.sin(delta)/eta-np.cos(delta)*(vertex@(v*phase.imag))
        lo=min(dd);hi=max(dd)
        assert hi>lo>0
        iy=max(0,round(32*x.mean())-1)
        a=np.log1p((hi-lo)/lo)/(hi-lo)
        logcuts=np.log(2*F[iy])+2*(np.log(lo)+a*(dd-lo))-H[iy]/F[iy]*(x-xx[iy])
        cost+=np.exp(logcuts.mean())*(1+logcuts-logcuts.mean())
        pieces.append((x,dd,phase))
        hardterms[k]+=1
    for left,right in itertools.combinations(pieces,2):
        x,d,u=left;y,e,vv=right
        z=vertex@(abs(u-vv)**2)/4
        # Bound the Gram matrix using true corner extrema of its entries.
        # The main interval program uses a looser triangle bound.
        cov=np.max(abs(x+y-z))/2
        gram=min(x)*min(y)-cov**2
        assert gram>0 and min(x)>0 and min(y)>0 and min(z)>0
        T3=np.exp(-4*(min(x)+min(y)+min(z))/9)*np.pi/(12*np.sqrt(gram))
        cost-=8*max(d)*max(e)*T3
    return min(cost)
fixed=[]
def cover(P,m,n,mode,leaves):
    T=float(table[P]['T'])
    eta=S/(2*(P-T));c=np.array([price(m),price(n)])
    scale=np.r_[c,0 if mode=='fold' else .625]
    root=np.r_[np.minimum(P,np.floor(T/c)+1),P]
    todo=[(1,np.zeros(3),root)]
    seen=set();errors=[];slack=[]
    while todo:
        node,l,r=todo.pop()
        if node not in leaves:
            assert node.bit_length()<35
            k=np.argmax((r-l)*scale);middle=(r[k]+l[k])/2
            a=r.copy();b=l.copy();a[k]=b[k]=middle
            todo.extend([(2*node,l,a),(2*node+1,b,r)])
            continue
        seen.add(node)
        kind,val,proof=leaves[node]
        if kind=='budget':
            assert l.sum()>P
            continue
        if kind=='cost':estimate=c@l[:2]
        elif kind=='even':
            assert m%2==n%2==0;estimate=1/(2*eta*eta)
        elif kind=='fixed':
            k=proof[0];d=k*np.pi/64;idx=np.array([m,n])
            phase=np.exp(-2j*d*idx)
            x=r[:2]@(abs(phase-1)**2)/4
            a=(corners[:,:2]*(r-l)[:2]+l[:2])@((1-idx/32)*phase.imag)
            b=max(0,np.sin(d)/eta-np.cos(d)*max(a))
            fixed.append((x,b*b*(1 if k>16 else 2),c@l[:2],val,T,P))
            continue
        else:
            assert mode=='full'
            estimate=evaldynamic(P,T,m,n,l,r,kind,proof)
        errors.append((estimate-val)/max(1,abs(val)));slack.append(estimate-T)
        assert estimate+2.e-9*max(1,abs(val))>=val and estimate>=T-2.e-8,(P,m,n,node,kind,estimate,val)
    assert seen==leaves.keys()
    return errors,slack

errors=[];slack=[]
for P,row in table.items():
    T=mp.mpf(row['T']);s=mp.mpf(33)/32
    E=s*s/(2*P)*(1+mp.mpf(float(best[0]))*(2*mp.log(P)-mp.log(mp.log(P))/2)/P)
    L=s*s/(2*(P-T)+s*s)
    assert abs(E-mp.mpf(row['two']))<mp.mpf('1e-17')
    assert abs(L-mp.mpf(row['lower_ball'].split()[0][1:]))<mp.mpf('1e-51')
    assert (L>E)==(P==420)
    # Every distinct folded support has either a whole folded tree or complete
    # oriented trees. Pairs with the same folded location use a folded zero site.
    pairs={};foldable=set();used=set()
    for i,j in itertools.combinations(range(1,33),2):
        key=P,i,j,'fold'
        if key in records:
            used.add(key);foldable.update((i,j));pairs[i,j]='fold'
        else:
            for m in {i,64-i}:
                for n in {j,64-j}:
                    assert (P,m,n,'full') in records
                    used.add((P,m,n,'full'))
            pairs[i,j]='full'
    assert used=={k for k in records if k[0]==P}
    assert len(foldable)==32 and len(pairs)==496
    raw=0
    for a,b in itertools.combinations(range(1,64),2):
        (i,m),(j,n)=sorted([(folded(a),a),(folded(b),b)])
        assert (i==j and i in foldable) or (P,i,j,'fold') in used or (P,m,n,'full') in used
        raw+=1
    assert raw==1953
    for key in sorted(used):
        e,u=cover(*key,records[key]);errors.extend(e);slack.extend(u)
    print('P',P,'trees',len(used),'leaves',sum(len(records[k]) for k in used),
           'raw pairs covered',raw,'plus singletons and empty support')
v=np.array(fixed)
def integrate_all(n):
    return np.concatenate([direct(n,x) for x in np.array_split(v[:,0],20)])
numerical=integrate_all(172);other=integrate_all(132)
assert max(abs(numerical-other))<2.e-13
values=numerical*v[:,1]+v[:,2]
assert np.all(values>=v[:,3]-2.e-9*np.maximum(1,v[:,3]))
assert np.all(values>=v[:,4]-2.e-8)
print('dynamic and cost leaves least relative excess',min(errors),'least surplus',min(slack))
print('fixed-row leaves',len(fixed),'least direct surplus',min(values-v[:,4]),'quadrature change',max(abs(numerical-other)))
print('Dynamic shift frequencies',dict(sorted(hardterms.items())))
print('Independent checks passed, seconds',time.perf_counter()-tic)

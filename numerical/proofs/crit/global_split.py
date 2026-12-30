"""Rigorous all-split exclusion. Run python -B global_split.py. Requires python-flint >=0.9.
Details in proof.md. The independent local crossing is recomputed separately by integrate.py/prove.py."""
from flint import arb as A,arb_mat as MAT,ctx
from pathlib import Path
import math,csv
ctx.prec=128; pi=A.pi();out=Path(__file__).resolve().parent
J,K,D=10,16,18
lo=A(5800);hi=A(6100)
pr=A('.95')**2*pi**2
theta_lo=pr/(4*hi.log());theta_hi=pr/(4*lo.log())
th=(theta_lo+theta_hi)/2;dh=(theta_hi-theta_lo)/2
assert theta_lo>A('.25')
pmin=A('.06')*lo;pmax=A('.152')*hi
qmin=A('.248')*lo;qmax=A('.34')*hi
rad=A('.25')
def poly():
    a=[A(1)]
    for k in range(1,J):a.append(a[-1]*(2*k-1)**2/(8*k))
    c=[a,[a[0]]+[a[k]-a[k-1]*(2*k-1)/2 for k in range(1,J)]]
    for n in range(1,K+1):
        c.append([c[-2][0]]+[c[-2][j]-2*n*c[-1][j-1] for j in range(1,J)])
    return c
C=poly()
def berr(X):
    assert X>230
    err=[16*math.prod(A(2*i-1)/(4*X) for i in range(1,J+1))+A('1e-22')]*2
    for n in range(1,K+1):
        err.append(err[-2]+2*n/X*(err[-1]+abs(C[n][-1])/X**(J-1)))
    assert all(sum(abs(a)/X**j for j,a in enumerate(row))<10 for row in C)
    return err
# Uniform disk bounds for each radial slab.
slabs=[0,1,2,3,5,7]
def limits(b):
    # |p'-p|<=rad*p, q'=q-(p'-p)
    k=rad;p=pmin;q=qmin
    j=rad*pmax/qmin
    X=2*(p*(1-k)-b*(p*(1+k)).sqrt())
    Y=2*(q*(1-j)-b*(q*(1+j)).sqrt())
    Xhi=2*(pmax*(1+k)+b*(pmax*(1+k)).sqrt())
    Yhi=2*(qmax*(1+j)+b*(qmax*(1+j)).sqrt())
    assert Xhi<6000 and Yhi<6000
    def argh(k,t):
        r=b/(t*(1-k)).sqrt()
        return k.asin()+(r*(k.asin()/2).sin()/(1-r)).atan()
    assert all(r<A('.4') for r in [argh(k,p),argh(j,q)])
    H=((1+b/(p*(1-k)).sqrt())*(1+b/(q*(1-j)).sqrt())).sqrt()
    a=berr(X);c=berr(Y)
    # M and its angular derivative.
    E=sum(11*(-theta_lo*(A(i)+A('.5'))**2).exp()*(i+1)*(a[i]+a[i+1]+c[abs(i-1)]+c[i+2]) for i in range(K))+A('1e-24')
    return X,Y,H,E,A('.4').cos()*(A('.5')/Xhi+A('1.5')/Yhi)
L=[limits(A(b)) for b in slabs[1:]]
print('disk bounds',[(float(x),float(y),float(h),float(e),float(a)) for x,y,h,e,a in L])
powers=[(i,j) for i in range(J) for j in range(J)]
W=[A(i)+A('.5') for i in range(K)]
amps=[(-th*k*k).exp()*(-1)**i for i,k in enumerate(W)]
def pair(i,a,b):
    z=C[i+1][a]*C[i+2][b];w=C[i][a]*C[abs(i-1)][b]
    return z+w,z-w
F=MAT([[amps[i]*pair(i,a,b)[0] for a,b in powers] for i in range(K)])
G=MAT([[amps[i]*pair(i,a,b)[1] for a,b in powers] for i in range(K)])
def taylor(h):
    c=[A(1),h]
    for j in range(2,D+1):c.append((h*c[-1]+2*dh*c[-2])/j)
    return c
def angle(mid,h):
    # Enclose coefficients of U_p U_q paired Fourier sums, including first derivative of R.
    c=taylor(h)
    sc=[(mid*k).sin_cos() for k in W]
    M=MAT([[u[j%2]*k**j for u,k in zip(sc,W)] for j in range(D+2)])*F
    P=MAT([[u[1-j%2]*k**j for u,k in zip(sc,W)] for j in range(D+1)])*G
    tail=sum(200*(-th*k*k).exp()*max(A(1),k)*((h*k+dh*k*k).exp()-sum(w*k**j for j,w in enumerate(c))) for k in W)
    # Component j has the same angular parity even with the heat variation.
    def bound(M,j,offset=0):
        return M[offset,j]+A(0,sum(m*abs(M[t+offset,j]) for t,m in enumerate(c) if t))
    R=[bound(M,j) for j in range(J*J)]
    Z=[bound(M,j,1) for j in range(J*J)]
    I=[bound(P,j) for j in range(J*J)]
    return R,Z,I,abs(tail)
def mean():
    # Integrated real component; no cosine contributions remain after pairing angles.
    # Use common Taylor cancellation in theta.
    M=MAT([[k**(2*j)/(pi*k) for k in W] for j in range(D+1)])*F
    # Integral of sin(k xi) is 1/k, since cos(k*pi)=0 at a half-integer.
    rem=sum(200*(-th*k*k).exp()*(dh*k*k)**(D+1)*(dh*k*k).exp()/math.factorial(D+1) for k in W)
    assert rem<A("1e-30")
    v=[M[0,i]+A(0,sum(dh**j*abs(M[j,i])/math.factorial(j) for j in range(1,D+1))) for i in range(J*J)]
    U=v[0]+A(0,A('1e-23'))
    R=[U*C[0][a]*C[0][b]-v[j] for j,(a,b) in enumerate(powers)]
    assert R[0].contains(0)
    R[J]+=A(0,A('1e-22'));R[1]+=A(0,A('1e-22'))
    assert U>0 and U<1 and R[J]>A('.125') and R[1]>A('1.125')
    print('mean Fbar, a,b',U,R[J],R[1])
    return U,R
def panels(n=64):
    # Uniform panel in each subinterval. Near the seam use derivative lower bound.
    edges=[A(0),A('.001'),A('.004'),A('.01'),A('.03'),A('.1'),pi]
    count=[1,2,3,4,8,n]
    err=[A(0)]*len(L)
    details=[];mins=[A(10)]*len(L);mers=[A(0)]*len(L)
    for x0,x1,m in zip(edges,edges[1:],count):
        for i in range(m):
            h=(x1-x0)/(2*m);mid=x0+(2*i+1)*h
            R,Z,I,ta=angle(mid,h)
            near=x1<A('.04')
            for j,(X,Y,H,E,imin) in enumerate(L):
                RR=Z if near else R
                base=RR[0].lower()-ta
                assert base>0,(base,mid)
                er=(sum(abs(RR[t])/(X**a*Y**b) for t,(a,b) in enumerate(powers) if a+b>0)+E+ta)/base
                assert er<A('.22'),('er',mid,j,er)
                im0=abs(Z[0])*(A('.5')/X+A('1.5')/Y)
                imr=sum(abs(I[t])/(X**a*Y**b) for t,(a,b) in enumerate(powers) if a+b>=2)+E+ta
                im=im0+imr
                if near:
                    mins[j]=min(mins[j],base.lower());mers[j]=max(mers[j],er.upper())
                    re=mins[j]*(1-mers[j])*(mid-h)
                else:re=base*(1-er)
                if near:
                    u=sum(abs(I[t])/(X**(a-1)*Y**b) for t,(a,b) in enumerate(powers) if a>=1 and a+b>=2)
                    v=sum(abs(I[t])/Y**(b-1) for t,(a,b) in enumerate(powers) if not a and b>=2)
                    irr=(max((2*u).abs_upper(),(2*v/3).abs_upper())/A('.4').cos()+(E+ta)/imin)/base
                    assert irr<A('.28'),('imr',mid,j,irr)
                else:
                    assert im/re<A('.55'),('bulk',mid,j,im/re)
                if near:
                    loss=3*im
                    if x0>0 or i>0:
                        loss=min(loss.abs_upper(),(im**2/re).abs_upper())
                else:loss=im**2/(re*(1+(1-(im/re)**2).sqrt()))
                err[j]+=2*h*loss.abs_upper()/pi
                details.append([mid-h,mid+h,slabs[j+1],str(er.abs_upper()),str(im.abs_upper()),str(loss.abs_upper()),'seam' if near else 'bulk',str(irr.abs_upper() if near else (im/re).abs_upper())])
    print('correction bounds',list(map(float,err)))
    return err,details

def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)
def check_tails():
    # Fourier tails with one angular derivative and one extra factor of 100.
    k=A('16.5')
    modes=200*k*(-theta_lo*k*k).exp()/(1-(1+1/k)*(-theta_lo*(2*k+1)).exp())
    assert modes<A('1e-24')
    # Real tail at fixed concentrations, |s1|/X^2 and |Q2|/X^4.
    T=A('6.5')
    s1=sum(2/(T*p.sqrt())+1/p for p in [pmin,qmin])
    q2=s1**2+sum((2*(1/T+1/p.sqrt())**2+1/(p*T**2))/(p*T**2) for p in [pmin,qmin])
    assert s1<A('.031') and q2<A('.0012')
    # Product cut and its first two derivatives.
    d=1/pmin.sqrt()+7/(2*pmin)
    dd=1/(pmin*pmin.sqrt())+21/(4*pmin**2)
    c1=6*d;c2=2*(24*d*d+3*dd)+18*d*d
    assert d<A('.065') and dd<A('.001') and c1<A('.4') and c2<A('.3')
    assert 1/T+1/pmin.sqrt()<A('.21')
    assert 4*A('.21')*(pi/2)**2<3
    assert 3*(A('.0012')+A('.8')*A('.031')/T**2+A('.3')/T**4)<A('.02')
    assert T.erfc()<A('1e-18')
    print('mode, score, Q2, cut bounds',modes,s1,q2,c1,c2)
def main(n=64):
    if not __debug__:raise RuntimeError('Run without -O for checked bounds')
    check_tails()
    U,R=mean();E,details=panels(n)
    # Symmetric cutoff in each coordinate equals one on [-6.5,6.5].
    T=A(7);Pt=pmin*(1-rad);Qt=qmin-rad*pmax
    def even2(X):
        r=1/(2*X)
        return r*(A(3)/8+A(35)/128*(T*T/X)/(1-T*T/X))+A('1e-18')
    def even1(X):
        r=1/(2*X)
        return r*(A(1)/8+A(5)/128*(T*T/X)/(1-T*T/X))+A('1e-18')
    L0=abs(R[J])/Pt*((1+even2(Pt))*(1+even1(Qt))-1)+abs(R[1])/Qt*((1+even1(Pt))*(1+even2(Qt))-1)
    eb=0;eh=0
    sb=[['X_lo','X_hi','mass','Re_z_min','Re_w_min','H','Bessel_ERR','integrated_imaginary_correction','real_remainder']]
    for j,(X,Y,H,e,mi) in enumerate(L):
        prob=A(slabs[j+1]).erf()**2-A(slabs[j]).erf()**2
        ur=sum(abs(R[t])/(X**a*Y**b) for t,(a,b) in enumerate(powers) if a+b>=2)+e*3+A('1e-16')
        eb+=2*prob*H*E[j];eh+=2*prob*H*ur
        sb.append([slabs[j],slabs[j+1],prob,X,Y,H,e,E[j],ur])
    err=(L0+eb+eh).upper()
    print('beyond reciprocal order one: correction, real, radial and total',eb,eh,L0,err)
    # Exterior lower bounds from the Gaussian information inequality.
    A1=R[J].lower(); B1=R[1].lower()
    def tail(k):
        T=A('6.5')
        return 4*T**(k-1)*(-T*T).exp()/(2-A(k)/T**2)
    extra=(2*(1-U)+abs(R[J]-A('.125'))*10/lo+abs(R[1]-A('1.125'))*10/(3*lo)+L0+eh+3*tail(1)).upper()
    assert err<A('9e-6') and extra<A('4.97e-5') and A('.02')*tail(5)<A('1e-15')
    print('nominal excess upper',extra,'curvature tail',A('.02')*tail(5))
    ex=[['f_min','f_max','risk_minus_2_over_B_lower','nominal_excess_upper','gap_lower']]
    for a,b,t in [('0','.15','.15'),('.38','1','.38')]:
        f=A(t)
        z=(A('.5')+f)**2/(f*(1-f)+A(1)/2320)-3
        gap=z/4880-((4+z)/4640)**2
        assert gap>A('5.67e-5') and gap>extra
        ex.append([a,b,gap.lower(),extra,(gap-extra).lower()])
    # Exact endpoints with one absent observation cost at least 2(1-exp(-k^2/(4g))).
    for t,k in [('0',A('.5')),('1',A('1.5'))]:
        gap=2*(1-(-k*k/4).exp())-A(2)/2320
        assert gap>extra
        ex.append([t,t,gap.lower(),extra,(gap-extra).lower()])
    # Intersecting rectangles enclose all (p,B) with f in [0.15,0.38].
    tx=[['p_lo','p_hi','q_max','leading_curvature_lower','analytic_error_upper','cutoff_error_upper','Jpp_lower','Jpp_lower_rounded_premises']]
    lower=A(1)
    for i in range(348,928):
        prev=A(i);end=A(i+1);q=2440-prev
        base=2*A1/end**3+2*B1/q**3
        dz=2*err/(prev*rad)**2
        bound=(base-dz-A('.02')*tail(5)).lower()
        coarse=A('.25')/end**3+A('2.25')/q**3-2*A('9e-6')/(prev*rad)**2-A('1e-15')
        assert bound>A('5.52e-10') and coarse>A('5.4e-10'),(i,bound)
        lower=min(bound,lower)
        tx.append([i,i+1,q,base,dz,A('.02')*tail(5),bound,coarse])
    print('global middle interval curvature',lower,'exterior gaps',ex[1:])
    save('curvature.csv',tx);save('exterior.csv',ex);save('slabs.csv',sb)
    save('angle_bounds.csv',[['xi_left','xi_right','centered_radius_cap','relative_real_bound','imag_abs_bound','loss_bound','domain','relative_imaginary_error_or_bulk_ratio']]+details)
    print('angle cells',len(details),'energy cells',len(tx)-1,'exterior cases',len(ex)-1)
if __name__=='__main__':main()

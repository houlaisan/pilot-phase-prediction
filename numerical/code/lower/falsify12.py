"""Exact-coefficient support test and negative controls for the shift proof."""
from pathlib import Path
from itertools import combinations
import csv
import flint
import numpy as np
from flint import arb as R
if not __debug__:raise RuntimeError("Keep assertions enabled")
flint.ctx.prec=180
pi=R.pi()
def s(k):
    return (pi*(k%128)/64).sin() if k%64 else R(0)
A=[[s(i*j)**2 for j in range(33)] for i in range(33)]
c=[R(i*(64-i))/1024 for i in range(33)]
a,b,u,v=A[1][1],A[1][14],A[4][1],A[4][14]
den=a*v-b*u
assert den<0
y1=(v-b)/den;y2=(a-u)/den
assert y1>0 and y2>0
for k in range(1,33):
    if k not in (1,4):assert A[k][1]*y1+A[k][14]*y2>1
C=c[1]*y1+c[14]*y2
jumps=np.array(A,float)
prices=np.array(c,float)
def choose(i,j):
    # Candidate dual witnesses are chosen in floating arithmetic. Their actual
    # feasibility and strict objective gaps are checked in Arb below.
    F=np.vstack([jumps[1:,i],jumps[1:,j]])
    axis=np.max(F/np.array([[prices[i]],[prices[j]]]),axis=0)
    if min(axis)==0:return int(np.argmin(axis))+1,0
    p,q=np.triu_indices(32,1)
    det=F[0,p]*F[1,q]-F[0,q]*F[1,p]
    keep=abs(det)>1.e-12
    p=p[keep];q=q[keep];det=det[keep]
    r=(prices[i]*F[1,q]-prices[j]*F[0,q])/det
    t=(prices[j]*F[0,p]-prices[i]*F[1,p])/det
    score=np.where((r>1.e-11)&(t>1.e-11),r+t,0.)
    if max(score,default=0)>max(1/axis):
        k=int(np.argmax(score));return int(p[k])+1,int(q[k])+1
    return int(np.argmin(axis))+1,0
out=[];second=R(1000)
for i,j in combinations(range(1,33),2):
    k,l=choose(i,j)
    if l==0:
        # A feasible witness of mass C+epsilon on a single constraint suffices.
        u=C+R(1)/1000000;v=R(0)
        assert u*A[k][i]<c[i] and u*A[k][j]<c[j]
    else:
        a,b,g,h=A[k][i],A[l][i],A[k][j],A[l][j]
        det=a*h-b*g
        assert det>0 or det<0
        # Both dual constraints are identities by Cramer's rule.
        u=(c[i]*h-c[j]*b)/det;v=(c[j]*a-c[i]*g)/det
        assert u>0 and v>0
    if (i,j)==(1,14):
        assert (k,l)==(1,4) and (u+v).overlaps(C)
    else:assert u+v>C
    out.append([i,j,k,l,float(u),float(v)])
assert len(out)==496
print('Coefficient certified on all supports',C)
with (Path(__file__).resolve().parent/'dual12.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f);w.writerow(['m','n','k','l','dual_k','dual_l']);w.writerows(out)

# Degenerate but admissible endpoint-only allocation, all powers at reverse
# distance zero. Integer-grid aliases then have f+=f-=f0, a=0 and B=1/2.
P=420;eta=(R(33)/32)/(2*(P-R(146)/5))
trueG=1/eta**2+P
biased=-(pi/8).sin()
assert biased<R('-.38')
print('Point prior and constant true estimate, E(W) at delta=pi/8',biased)
# At delta=pi/2 the W norm squared is 1, not B=1/2.
assert (pi/2).sin()**2>R('.999')
print('Squared norm at delta=pi/2 exceeds B:',(pi/2).sin()**2)
# Three distinct same-observation shifts cannot be added as independent tests.
falseG=sum(s(k)**2 for k in (14,15,16))/eta**2
assert falseG>trueG
print('Uncorrected three-shift lower expression',falseG,'actual G at constant estimator',trueG)
# Shift perturbations break column folding.
def displace(j):return (-pi*6*j/64+R(8)*(64-j)/6400).sin()**2
assert abs(displace(1)-displace(63))>R('.02')
print('Unfolded shift columns at 1 and 63',displace(1),displace(63))
print('Negative controls and all coefficient checks passed')
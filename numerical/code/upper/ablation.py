"""Upper-bound the attainable gain of the matching angle-only lookup.
Direct Bessel transform. No cumulative radial integrals or half-grid symmetry."""
from flint import arb as A,arb_mat as Mat,ctx
from pathlib import Path
import csv,math
if not __debug__:raise RuntimeError('Run with assertions enabled')
root=Path(__file__).resolve().parent
ctx.prec=144
pi=A.pi()
def moment(p,n):
    v=A(p)/2
    return (A(p)*pi).sqrt()*(v.bessel_i(A(n-1)/2,scaled=True)+v.bessel_i(A(n+1)/2,scaled=True))/2
def test(row):
    M=int(row['M']);L=int(row['L'])
    a=A(row['alpha']);b=A(row['beta'])
    power=[int(row['p'+j]) for j in ('0','1','10','64')]
    T=[list(map(lambda n:moment(x,n),range(N+1))) for x,N in zip(power,[18*M+2,14*M+1,7*M,M])]
    def sinc(x):return (pi*x).sin()/(pi*x)
    def calc(i,j):
        q=T[0][abs(2+9*i+9*j)]*T[1][abs(1+10*i+4*j)]*T[2][abs(i-6*j)]*T[3][abs(j)]
        return q*sinc((i-a)/L)*sinc((j-b)/L)
    I=range(-M,M+1)
    U=Mat([[calc(i,j) for j in I] for i in I])
    C=Mat([[(2*pi*i*k/L).cos() for i in I] for k in range(L)])
    S=Mat([[(2*pi*i*k/L).sin() for i in I] for k in range(L)])
    X=C*U*C.transpose()-S*U*S.transpose()
    Y=C*U*S.transpose()+S*U*C.transpose()
    top=sum((X[k,l]**2+Y[k,l]**2).abs_upper().sqrt() for k in range(L) for l in range(L))/L**2
    e=A('6.147e-14')
    assert A(row['Fourier_tail'])<e
    floor=(2-2*(top+e)).lower()
    quant=A(row['risk_upper']).upper()
    gap=(floor-quant).lower()
    assert gap>A('2.24e-6' if row['P']=='420' else '4.35e-7')
    print('P, angle lower, amplitude upper, certified saving',row['P'],floor,quant,gap)
    return [row['P'],floor,quant,gap]
if __name__=='__main__':
    with (root/'amplitude.csv').open(encoding='utf-8-sig') as f:
        result=[test(z) for z in csv.DictReader(f)]
    with (root/'ablation.csv').open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows([['P','same_cell_angle_rule_lower','quantized_radius_rule_upper','saving_lower']]+result)

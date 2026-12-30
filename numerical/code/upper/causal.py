"""Uniform branch comparisons for the finite critical example (conditional on R11's global split proof).
Run with python-flint, assertions enabled."""
from flint import arb as A,ctx
from pathlib import Path
import csv
if not __debug__:raise RuntimeError("Keep assertions enabled")
ctx.prec=120
pi=A.pi()
def F(x):return 2*x/(1+x+(1+2*x).sqrt())
gmin=A('.97')
qlo=A(1200);qhi=A(2440);pmin=A(240)
assert A(5800).log()/(A('.95')*pi)**2>gmin and A(6100).log()/(A('.95')*pi)**2<1
def q2(x):
    return (x/A(2).sqrt()).erfc()
nominal=2/A(2320)+A('4.97e-5')
assert nominal<A('.000912')
record=[['case','range','upper','lower','strict_margin']]
def test(name,dom,U,L):
    assert U<L,(name,U,L)
    print(name,dom,'U,L,margin',float(U),float(L),float(L-U))
    record.append([name,dom,U.upper(),L.lower(),(L-U).lower()])
def main():
    # First observation and far split exclusions.
    stop=2*(1-(-A(9)/16).exp())
    other=F(A(9)/(2*A('.7')*6100+32))
    t1=F(A('4.5')/(2440+4))
    reserve=F(A('1.125')/611)
    test('later start','first observation at 1 or 2',nominal,other)
    test('stop','all',nominal,stop)
    test('wrong second time','all',nominal,t1)
    test('reserve possible','all',nominal,reserve)
    test('small q','q <= 1200',nominal,F(A('1.125')/1201))
    s=A(240)+40
    x=A('.125')/(s+2)+A('1.125')/(2440-240+2)
    small=min([F(x).lower(),stop.lower(),t1.lower(),reserve.lower()])*(1-(-A(1600)/240).exp())
    test('small p','p <= 240',nominal,small)
    # Conditional endpoint comparison.
    d=A('.2')
    miss=q2((2*qlo).sqrt()*d.sin())
    tau=(d/d.sin())**2/2
    assert tau<A('.508') and tau+qlo*pi*pi*miss<A('.51')
    T=A(9)
    ee=(pi*T.sqrt()).erf()
    K=(A(12)/11).sqrt()/ee
    assert K<A('1.05')
    angle=(A(12)/11)**A('1.5')/(2*ee)+2*pi**3/(3*pi.sqrt()*ee)*T**A('1.5')*(-11*T/12).exp()
    assert angle<A('.70')
    print('late second-moment factor, VM central envelope, VM moment factor',tau+qlo*pi*pi*miss,K,angle)
    print('0 < g < 1, actual g lower',A(5800).log()/(A('.95')*pi)**2)
    resnear=F(A('1.125')/2)
    resfar=F(A('1.125')/371)
    for a,b in [(0,9),(9,40),(40,120),(120,500),(500,None)]:
        a=A(a)
        if a==0:U=A('.51')/qlo+1/(8*gmin)
        else:
            slip=miss+2*(pi*a).sqrt()*(-11*a/12).exp()/ee
            slip+=K*q2(pi/(1/(2*gmin)+A(6)/(11*a)+tau/qlo).sqrt())
            U=A('.70')/(4*a)+A('2.25')*A('.51')/qlo+4*slip
        sec=t1 if b is None else F(A(2)/(b+4))
        reb=resnear if a<120 else resfar
        dom=str(int(float(a)))+' to '+('infinity' if b is None else str(b))
        test('endpoint vs t=1',dom,U,sec)
        test('endpoint vs reserve',dom,U,reb)
        test('endpoint vs stop',dom,U,stop)
    exceptional=4*(-A(240)/4).exp()
    test('rare choice, exterior','p >= 240',exceptional,A('5.67e-5')-A('4.97e-5'))
    test('rare choice, interior','p >= 240 and |p-p0| >= 1',exceptional,A('5.4e-10')*A('.99')**2/2)
    with (Path(__file__).parent/'causal.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(record)
if __name__=='__main__':main()

"""Exclusion of the remaining preplanned schedules for the fixed instance."""
from flint import arb as A,ctx
from pathlib import Path
from itertools import combinations
import csv
ctx.prec=112
if not __debug__:raise RuntimeError('Run without -O for checked bounds')
alpha=A(3)/10
lo=A(5800);hi=A(6100)
def F(x):
    return 2*x/(1+x+(1+2*x).sqrt())
def floor(t):
    if not t:return A(2)
    if len(t)==1:return 2*(1-(-A((3-t[0])**2)/16).exp())
    a=A(2)/int(t[-1]-t[0]);b=-1-a*t[0]
    assert all(abs(a*j+b)<=1 for j in t)
    M=2*(1-len(t)*alpha)*hi+8*a*a
    return F((3*a+b)**2/M)
def main():
    assert hi.log()<A('.95')**2*A.pi()**2
    assert 4*alpha>1
    nominal=2/(A('.4')*lo)+A('4.97e-5')
    assert nominal<A('.000912')
    result=[['times','lower_bound','nominal_upper','strict_margin']]
    for n in range(4):
        for t in combinations(range(3),n):
            if t==(0,2):continue
            u=floor(t)
            assert u>nominal
            if n==1:assert u>A('.12')
            if n==2:assert u>A('.0018')
            if n==3:assert u>A('.0032')
            result.append([str(t),u.lower(),nominal.upper(),(u-nominal).lower()])
            print(*result[-1])
    with (Path(__file__).parent/'preplanned.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(result)
if __name__=='__main__':main()

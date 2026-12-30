from phase40_wrap import pair,moment
import numpy as np
from scipy.special import ndtr,erfc
from scipy.optimize import minimize_scalar,brentq
from pathlib import Path
def parity(order):
    t,w=np.polynomial.legendre.leggauss(order)
    t=t*np.pi/2;w=w*np.pi/2
    def density(p):
        a=np.sqrt(p)*np.cos(t)
        return w*(np.exp(-p)+np.sqrt(np.pi)*a*np.exp(-p*np.sin(t)**2)*erfc(-a))/(2*np.pi)
    E=t[:,None];F=t[None,:]
    weight=density(53)[:,None]*density(487)[None,:]
    change=1-2*ndtr(-np.sqrt(20)*np.cos((E+F)/2))
    n=np.arange(-22,23)
    c=np.sinc(2*.1235-n)*np.array([np.sum(weight*np.cos(F+j*(F-E)/2)*(change if j%2 else 1)) for j in n])
    return lambda sd:2-2*np.sum(c*np.exp(-.5*((4*n-1)*np.deg2rad(sd))**2))
def risk(sd,full):
    g=.5/(5*np.deg2rad(sd))**2
    fun=lambda p:pair(p,700-p,.2,g,16,2048) if full else moment(p,700-p,.2,g,L=2048)
    return minimize_scalar(fun,bounds=(56,350),method='bounded').fun
if __name__=='__main__':
    lines=[]
    for n in [256,384]:
        trip=parity(n)
        for full in [False,True]:
            s=brentq(lambda sd:risk(sd,full)-trip(sd),8.68,8.92,xtol=1e-8)
            lines.append(f'{n} full={full} crossing={s:.9f} risk3={trip(s):.10f} triple9={trip(9):.10f}')
            assert abs(trip(9)-.001449098)<1e-9
    print(*lines,sep='\n')
    Path(__file__).with_suffix('.txt').write_text('\n'.join(lines)+'\n')

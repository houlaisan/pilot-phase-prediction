"""Independent floating point stress test. No values here feed the proof."""
from pathlib import Path
import csv, math
import numpy as np
from scipy.special import ive,roots_hermite,roots_legendre
from independent import direction
from flint import arb
root=Path(__file__).resolve().parent

def numeric_risk(rho,f,m,order):
    B=.4*rho;p=f*B;q=B-p
    g=math.log(rho)/(.95*np.pi)**2
    if f in (0.,1.):
        t=.5+f
        projection=math.sqrt(np.pi*B)/2*(ive(0,B/2)+ive(1,B/2))
        return 2*(1-projection*math.exp(-t*t/(4*g)))
    n=np.arange(-18,22)
    u,v=roots_legendre(order)
    s=(u+1)/2
    phase=np.pi*(1-s**4)
    ang=np.exp(-(n[:,None]-1.5)**2/(4*g)+1j*n[:,None]*phase)
    x,wx=roots_hermite(m)
    def coeff(a,j):
        r=math.sqrt(a)+x
        assert min(r)>0
        zz=2*math.sqrt(a)*r
        return 2*r[:,None]*wx[:,None]*ive(np.abs(j),zz[:,None])
    kernel=(coeff(p,n-1)[:,None]*coeff(q,n))@ang
    return 2-float(np.sum(np.abs(kernel)@(4*s**3*v)))

def check_info(B,f,g):
    u=np.array([-.5,1.5])
    info=2*(np.diag([B*f,B*(1-f)])+g*np.array([[1.,-1.],[-1.,1.]]))
    x=u@np.linalg.solve(info,u)
    y=(1+(f+.5)**2/(f*(1-f)+g/B))/(2*B)
    return x/y-1,2*x/(1+x+math.sqrt(1+2*x))

def main():
    points=[(x,y) for x in [5800.,5927.6891,5927.6893,6100.] for y in [0.,.05,.149,.15,.17,.20,.25,.28,.33,.38,.381,.55,.9,1.]]
    rng=np.random.default_rng(351901)
    points+=list(zip(rng.uniform(5800,6100,20),rng.uniform(.15,.38,20)))
    with (root/'curvature.csv').open(encoding='utf-8-sig') as f:
        cells=list(csv.DictReader(f))
    output=[['rho','p_over_B','J','Jminus2overB','J_coarse_minus_fine','Fisher_matrix_minus_scalar_relative','Fisher_chord_lower','slope_centered','Jpp_FD_centered','Jpp_certified_lower','curvature_slack']]
    for x,f in points:
        B=.4*x
        e,F=check_info(B,f,math.log(x)/(.95*np.pi)**2)
        J=numeric_risk(x,f,23,140)
        h=numeric_risk(x,f,15,85)-J
        assert J>F and abs(e)<1.e-13 and abs(h)<5.e-10,(x,f,J,F,h,e)
        E=J-2/B
        if f<=.15 or f>=.38:assert E>5.67e-5
        if f==.25:assert E<4.97e-5
        row=[x,f,J,E,h,e,F]
        if .15<=f<=.38:
            p=f*B
            a=p-x/10
            d=.05
            def slope(t):return direction(x,t,16,82,2)
            value=slope(a)
            curv=(slope(a+d)-slope(a-d))/(2*d)
            cell=cells[math.floor(p)-348]
            assert int(cell['p_lo'])<=p<=int(cell['p_hi'])
            b=float(arb(cell['Jpp_lower']).upper())
            assert curv>b and (abs(a)<=.01 or a*value>0)
            row+=[value,curv,b,curv-b]
        else:row+=['']*4
        output.append(row)
    with (root/'check_global.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(output)
    rows=output[1:]
    print('rho-split checks',len(rows),'middle curvature tests',sum(r[-1]!='' for r in rows),'seed',351901)
    print('max absolute coarse/fine risk difference',max(abs(r[4]) for r in rows))
    print('max relative Fisher form difference',max(abs(r[5]) for r in rows))
    print('min FD curvature',min(r[8] for r in rows if r[-1]!=''),'min slack over certified lower',min(r[-1] for r in rows if r[-1]!=''))
    print('max nominal excess',max(r[3] for r in rows if r[1]==.25))
    print('min exterior excess',min(r[3] for r in rows if r[1]<=.15 or r[1]>=.38))
if __name__=='__main__':main()

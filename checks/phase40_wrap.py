"""Wrapped-normal split, phase-only loss and polar reference. No board access."""
import numpy as np,csv
from scipy.special import ive
from scipy.optimize import minimize_scalar
from phase40_critical import pair
from pathlib import Path
def D(p,j):
    a=(np.abs(j)-1)/2
    return np.sqrt(np.pi*p)/2*(ive(a,p/2)+ive(a+1,p/2))
def moment(p,q,r,g,mode='wn',L=512):
    m=int(3+np.sqrt(180*g))
    j=np.arange(-m,m+1)
    assert L>2*m+1
    base=np.exp(-(j-r)**2/(4*g))
    v=lambda x: .5/x+.25/x**2
    if mode=='wn':a=base*np.exp(-.5*(j**2*v(p)+(j+1)**2*v(q)))
    elif mode=='angle':a=base*D(p,j)*D(q,j+1)
    elif mode=='limit':
        z=np.fft.fft(base,L)
        assert np.min(abs(z))>1e-7
        return sum(np.mean((np.fft.fft(base*k*k,L)*z.conj()).imag**2/abs(z)**3)/x**3 for x,k in [(p,j),(q,j+1)])/32
    else:raise ValueError
    return 2-2*np.mean(np.abs(np.fft.fft(a,L)))
def splits():
    for N,h in [(8,1),(4,2),(8,7)]:
        r=h/N
        for beta in [.55,.97]:
            for rho in [2000,20000,100000]:
                alpha=(1+r)/(3+4*r);B=(1-2*alpha)*rho
                p0=B*r/(1+2*r);g=np.log(rho)/(np.pi*beta)**2
                def slope(z):
                    p=p0-z*g;d=.002*p
                    v=lambda u: moment(p+u,B-p-u,r,g,L=16384)
                    return ((v(-2*d)-v(2*d))+8*(v(d)-v(-d)))/(12*d)*rho**3/g
                from scipy.optimize import brentq
                z=brentq(slope,-1,3,xtol=1e-6)
                rows=list(csv.DictReader(Path(__file__).with_name('phase40_critical.csv').open()))
                ref=float([a for a in rows if int(a['N'])==N and int(a['h'])==h and int(a['rho'])==rho and float(a['Nc_over_pi'])==beta][-1]['shift_over_g'])
                yield dict(N=N,h=h,beta=beta,rho=rho,polar=ref,unwrapped=(2-.5/g)/(1+2*r),wrapped=z)
def spacing():
    for B in [140,350,700,1400]:
        for sd in [3,5,7,8,8.68,8.92,10,12,16,20]:
            options=[]
            for d in range(1,9):
                r=1/d;g=.5/(np.deg2rad(sd)*d)**2
                def evaluate(p,mode):
                    if mode=='full':return pair(p,B-p,r,g,10,512)
                    return moment(p,B-p,r,g,mode,512)
                def opt(mode):
                    res=minimize_scalar(lambda p:evaluate(p,mode),bounds=(.08*B,.5*B),method='bounded',options={'xatol':.0005})
                    return res.x,res.fun
                p,v=opt('wn');pf,vf=opt('full')
                options.append([d,p,v,pf,vf,evaluate(p,'full'),evaluate(p,'angle')])
            a=min(options,key=lambda a:a[2]);b=min(options,key=lambda a:a[4])
            yield dict(B=B,sd=sd,choice=a[0],reference=b[0],p=a[1],p_ref=b[3],risk_ref=b[4],risk_wn=a[2],risk_actual=a[5],risk_angle=a[6],regret=a[5]/b[4]-1,edge_loss=options[-1][4]/b[4]-1)
def gaps():
    for r,s in [(.2,.8),(.25,1.1),(.75,1.1)]:
        for B in [200,400,800,1600]:
            g=.5/s**2;p=B*.25;q=B-p
            gap=moment(p,q,r,g,'angle',1024)-pair(p,q,r,g,18,1024)
            theory=moment(p,q,r,g,'limit',1024)
            yield dict(r=r,s=s,B=B,gap=gap,leading=theory,ratio=gap/theory)
if __name__=='__main__':
    for fun in [splits,gaps,spacing]:
        rows=list(fun())
        with Path(__file__).with_name('phase40_'+fun.__name__+'.csv').open('w',newline='') as f:
            out=csv.DictWriter(f,rows[0]);out.writeheader();out.writerows(rows)
        print(fun.__name__,rows[-1],flush=True)

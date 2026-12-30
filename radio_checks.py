"""Post hoc receiver sensitivities and the design conversion used by Table VI.

Run via run.py radio or all. The local Gaussian approximation is a diagnostic
on a fixed proxy scale, not a bound on a measurement or a calibrated SNR.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import ndtr
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'main'))
from metrics29 import read,weighted,ladder
from scipy.optimize import linprog

def counts(site,db):
    t=np.array([1,site])
    u=t/64
    a=np.sin(np.pi*((np.arange(1,64)[:,None]*t)%64)/64)**2
    sol=linprog(4*u*(1-u),A_ub=-a,b_ub=-np.ones(63),method='highs')
    assert sol.success and (a@sol.x).min()>=1-1e-9
    rho=84*10**(db/10)
    inner=(2*np.log(rho)-.5*np.log(np.log(rho)))*sol.x
    x=(rho-inner.sum())/66
    raw=84*np.r_[x,inner,65*x]/rho
    # Allocate pairs of samples by the largest reduction in squared rounding error.
    n=np.ones(4,dtype=int)
    for _ in range(40):
        n[np.argmax(raw-n)]+=2
    return rho,n

def scales():
    q=pd.read_csv(D/'main/allocation_summary.csv').query("mode=='primary' and scheme=='theory'").set_index(['att','code'])
    a=pd.read_csv(D/'main/allocation_windows.csv').query("mode=='primary'")
    z=np.array([1.,65.])
    X=np.c_[np.ones(4),[0,1,14,64]]
    rows=[]
    for att,db,proxy in [(55,27,28.4),(65,17,18.2),(75,7,8.2)]:
        rho,n=counts(14,db)
        _,m=counts(8,db)
        assert n.tolist()==weighted[att] and m.tolist()==ladder[att]
        for method,col,w in [('equal','baseline',[21]*4),('theory','candidate',n)]:
            coef=np.linalg.lstsq(X*np.sqrt(w)[:,None],np.diag(np.sqrt(w)),rcond=None)[0].T@z
            assert np.allclose(coef@X,z)
            variance=((coef**2/w).sum()+1/31)/(2*10**(proxy/10))
            raw,center=(q.loc[(att,k),col] for k in ('raw','center'))
            t=a.query('att==@att and scheme==@method').pivot_table(index='block',columns='code',values='risk')
            rows.append([att,db,rho,method,*w,proxy,variance,raw,center,raw/variance,center/variance,int((t.center<t.raw).sum())])
    pd.DataFrame(rows,columns='tx_dB nominal_dB nominal_rho method n0 n1 n14 n64 proxy_dB local_variance raw centered ratio_raw ratio_center lower_after_center'.split()).to_csv(D/'tableVI_scale.csv',index=False)
    delta=2*np.pi*29/63
    sep=10**.7*(np.sin(delta/2)**2+5*np.sin(np.pi/63)**2)
    bound=4*(1-np.cos(delta/2))*ndtr(-np.sqrt(2*sep))
    assert .00275<bound<.00276
    print('Two-point lower bound in the ideal model for the rounded split at 7 dB:',bound)

def bandwidth():
    fs=120000
    rows=[]
    for j in range(3):
        z=read(D/f'returns/checks/data/hop{j}.bin')
        for k in range(10):
            o=4800+6000*k
            slope=np.unwrap(np.angle(z[o-2464:o-2460]))@np.array([-.3,-.1,.1,.3])
            def y(t):return z[o+t]*np.exp(-1j*(t+.5)*slope)
            ref=np.angle(y(1080+np.arange(-12,12)).sum())
            t=np.r_[np.arange(-2,2),960+np.arange(-14,14)]
            s=y(t)
            def fit(f):return s@np.exp(-2j*np.pi*f*(t+.5-1080)/fs)
            for N in (131072,262144):
                v=np.zeros(1024,dtype=complex);v[t+2]=s
                mags=np.abs(np.fft.fft(v,N))
                freq=np.fft.fftfreq(N,1/fs)
                for lim in (500,6000,60000):
                    fg=freq[np.argmax(np.where(abs(freq)<=lim,mags,-1))]
                    lo=max(-lim,fg-fs/N);hi=min(lim,fg+fs/N)
                    x=minimize_scalar(lambda f:-abs(fit(f))**2,bounds=(lo,hi),method='bounded',options={'xatol':1e-10}).x
                    x=max([x,-lim,lim],key=lambda f:abs(fit(f)))
                    e=np.rad2deg(np.angle(fit(x)*np.exp(-1j*ref)))
                    rows.append((j,k,N,lim,x,e))
    q=pd.DataFrame(rows,columns=['block','window','FFT','span_Hz','f_Hz','error_deg'])
    q.to_csv(D/'early_search.csv',index=False)
    assert q.f_Hz.abs().max()<231
    assert q.groupby(['block','window']).f_Hz.agg(lambda v:v.max()-v.min()).max()<.001
    for _,g in q.groupby(['FFT','span_Hz']):
        assert len(g)==30 and abs(np.sqrt((g.error_deg**2).mean())-.436501)<.00001
    print('Early retunings: checked 30 events across three search widths and two FFT grids.')

if __name__=='__main__':
    scales()
    bandwidth()

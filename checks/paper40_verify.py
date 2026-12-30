"""Raw data replay and constructive/dual squeeze for J=3."""
from pathlib import Path
import numpy as np,pandas as pd
here=Path(__file__).resolve().parent
src=here/'data'
def read(p):
    w=np.fromfile(p,'<u4')
    assert len(w)==65536
    def s(v):return ((v&16383).astype(int)+8192)%16384-8192
    return s(w>>14)+1j*s(w)
def line(z):
    t=np.arange(z.shape[-1]);t=t-t.mean()
    return np.unwrap(np.angle(z),axis=-1)@t/(t@t)
def wrap(a):return np.angle(np.exp(1j*a))
def measures(z,H,n):
    o=4800+6000*np.arange(10) if H else np.arange(260,len(z)-1100+1,1120)
    rate=line(z[o[:,None]+(-2460 if H else -20)+np.arange(-n,0)])
    def win(t,m):
        j=t*120+np.arange(-m//2,m//2)
        return z[o[:,None]+j]*np.exp(-1j*(j+.5)*rate[:,None])
    target=np.angle(win(9,24).mean(1))
    e={}
    for key,t,m in [('pair',[0,8],[4,28]),('short',[6,8],[8,24]),('triple',[0,7,8],[4,6,22]),('quad',[0,4,7,8],[4,4,4,20])]:
        t=np.array(t);m=np.array(m)
        W=[win(i,j) for i,j in zip(t,m)]
        P=np.stack([np.angle(w.mean(1)) for w in W],1)
        X=np.array([np.ones(len(t)),t]).T
        G=np.linalg.solve(X.T@(X*m[:,None]),X.T*m)
        ref=P[:,0,None,None]+(wrap(P[:,-1]-P[:,0])[:,None,None]+2*np.pi*np.arange(8)[None,:,None])*t/t[-1]
        if len(t)==2:
            est=P[:,-1]+wrap(P[:,-1]-P[:,0])/(t[-1]-t[0])
        else:
            Y=ref+wrap(P[:,None,:]-ref)
            fit=Y@G.T
            err=((Y-fit@X.T)**2*m).sum(2)
            j=(err+1e-8*abs(wrap(fit[:,:,1]))).argmin(1)
            est=(fit@np.array([1,9]))[np.arange(len(j)),j]
        e[key]=np.rad2deg(wrap(est-target))
        # Same post hoc coarse lifting rule, all designs; keep weights unchanged.
        pred=P[:,-1,None]+line(W[-1])[:,None]*120*(t-8)
        est=(pred+wrap(P-pred))@G.T@np.array([1,9])
        e[key+'_slope']=np.rad2deg(wrap(est-target))
    e['frequency_error_Hz']=(rate-line(z[o[:,None]+np.arange(960)]))*120000/(2*np.pi)
    # Archive uses historical center plus the two fresh measurements.
    ts=np.array([(-20 if not H else -2460)-n//2,840,960])
    def phase(t,m):
        j=t+np.arange(-m//2,m//2)
        return np.angle((z[o[:,None]+j]*np.exp(-1j*(j+.5)*rate[:,None])).mean(1))
    wt=np.array([n,6,26])
    obs=np.stack([phase(t,m) for t,m in zip(ts,wt)],axis=1)
    ref=obs[:,-1,None]+wrap(obs[:,2]-obs[:,1])[:,None]*(ts-960)/120
    X=np.array([np.ones(3),ts/1080]).T
    e['archived_pair']=np.rad2deg(wrap((ref+wrap(obs-ref))@np.linalg.solve(X.T@(X*wt[:,None]),X.T*wt).T@np.ones(2)-target))
    for d in range(1,9):
        l=max(2,2*round(16/(d+2)))
        a,b=phase(960-120*d,l),phase(960,32-l)
        e['risk_d'+str(d)]=2-2*np.cos(b+wrap(b-a)/d-target)
    e['n']=n;e['event']=np.arange(len(o))
    return pd.DataFrame(e)
def replay():
    train=pd.concat([measures(read(src/f'ddc{j}.bin'),False,4) for j in range(2)])
    assert train.filter(regex='^risk_d').mean().idxmin()=='risk_d2'
    rows=[];events=[]
    for group in ['A','H']:
        for j in (range(2,6) if group=='A' else range(3)):
            z=read(src/(f'ddc{j}.bin' if group=='A' else f'hop{j}.bin'))
            anchor=2400+np.arange(10)*6000
            def fit(i):
                w=z[anchor[:,None]+i+np.arange(240)]
                return line(w),np.unwrap(np.angle(w),axis=1).mean(1)
            a,p=fit(-360);b,q=fit(1440)
            events.append(pd.DataFrame(dict(group=group,block=j,event=range(10),phase_deg=np.rad2deg(wrap(q-p-(a+b)*900)),delta_hz=(b-a)*120000/(2*np.pi))))
            for n in [4,240]:
                df=measures(z,group=='H',n);df['group']=group;df['block']=j;rows.append(df)
    ev=pd.concat(events)
    ev.to_csv(here/'paper40_events.csv',index=False)
    print(ev.groupby('group')[['phase_deg','delta_hz']].agg(lambda x:x.abs().median()))
    df=pd.concat(rows,ignore_index=True)
    print(df.groupby(['group','n']).frequency_error_Hz.agg(lambda a:abs(a).median()))
    print(df.groupby(['group','n']).archived_pair.agg(lambda a:(a**2).mean()**.5))
    df.to_csv(here/'paper40_replay.csv',index=False)
    rms=df.groupby(['group','n'])[list(df.columns[:8])].agg(lambda y:np.mean(y**2)**.5)
    print(rms.round(5).to_string())
    assert abs(rms.loc[('H',4),'triple']-.4662879165)<1e-8
    assert abs(rms.loc[('A',4),'short']-11.8225410695)<1e-7
def ladder():
    out=[]
    for a in [1,2,3,4,6,8,12,16,24,32,64,128,256,512,1024,2048,4096]:
        qs=[4*a,32*a**3,1024*a**7];b=qs[-1]
        prev=[1]+qs[:-1]
        c=4/np.array(qs,float)*(1-1/np.array(qs,float))
        mat=np.array([[np.sin(np.pi*k/q)**2 if k%q else 0 for q in qs] for k in prev])
        y=1/np.diag(mat)
        dual=np.linalg.solve(mat.T,c)
        assert min(dual)>0 and min(mat@y)>=1-1e-10
        out.append(dict(a=a,b=b,upper=c@y,restricted_lower=dual.sum(),global_lower=2*b**(1/7)/np.pi**2,scaled=c@y/b**(1/7)))
    pd.DataFrame(out).to_csv(here/'paper40_ladder.csv',index=False)
    print(out[0],out[-1])
if __name__=='__main__':replay();ladder()


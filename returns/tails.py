"""Post-hoc half-turn diagnosis. The retrospective slope uses samples within steps 0..8 only."""
from pathlib import Path
import sys,numpy as np,pandas as pd
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'checks'))
from paper40_verify import read,line,wrap
def loss(x):return 2-2*np.cos(np.deg2rad(x))
def diagnostic(z,o):
    anchor=o-2400;h=z[o-2464:o-2460]
    rate=float(line(h));freq=float(line(z[o:o+960]))
    def window(t,n):
        j=120*t+np.arange(-n//2,n//2)
        x=z[o+j]*np.exp(-1j*(j+.5)*rate)
        return np.angle(x.mean()),abs(x.mean())
    a,m=window(6,8);b,n=window(8,24);truth,_=window(9,24)
    principal=wrap(b-a)
    raw=np.unwrap(np.angle(z[o:o+1100]))
    def lift(k,l):
        j=120*k+np.arange(-l//2,l//2)
        center=np.mean(raw[j]-(j+.5)*rate)
        return center+wrap(window(k,l)[0]-center)
    actual=lift(8,24)-lift(6,8)
    # predicted branch from dense samples is diagnostic only
    return [120000*rate/(2*np.pi),120000*freq/(2*np.pi),np.min(abs(h)),m,n,np.rad2deg(actual),np.rad2deg(principal),np.rad2deg(wrap(b+principal/2-truth)),np.rad2deg(wrap(b+actual/2-truth))]
def gain(x):return 100*(1-loss(x.triple).mean()/loss(x.short).mean())
if __name__=='__main__':
    t=pd.read_csv(D/'events.csv')
    q=t[(t.group=='H')&(t.n==4)].copy().reset_index(drop=True)
    rows=[]
    for tag,x in q.iterrows():
        d=D/'checks/data' if x.batch=='original' else D/'data'/x.batch
        z=read(d/f'hop{x.block}.bin')
        rows.append(diagnostic(z,4800+6000*x.event))
    q=pd.concat([q,pd.DataFrame(rows,columns='hist_Hz reference_Hz min_history_amplitude amp6 amp8 actual_deg principal_deg direct_deg lifted_deg'.split())],axis=1)
    assert np.allclose(q.direct_deg,q.short) and np.allclose(q.hist_Hz-q.reference_Hz,q.frequency_error_Hz)
    q['predicted']=q.frequency_error_Hz.abs()>250
    q['branch']=q.actual_deg.abs()>180
    q['short_loss']=loss(q.short);q['triple_loss']=loss(q.triple)
    q.to_csv(D/'tail_events.csv',index=False)
    w=q[q.cohort=='new']
    print(w[w.branch][['batch','block','event','actual_deg','principal_deg','direct_deg','lifted_deg','triple','frequency_error_Hz']].to_string(index=False))
    print(pd.crosstab(w.predicted,w.branch))
    print('conditional gain without identified branch errors',gain(w[~w.branch]))
    print('fraction of short risk',w[w.branch].short_loss.sum()/w.short_loss.sum())
    print('max triple',w.triple.abs().max())
    print(w.groupby('batch')[['short','triple']].agg(lambda v: np.median(abs(v))))

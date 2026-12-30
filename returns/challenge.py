"""Post-hoc alternative comparator. Hold out complete RF reloads, never random events."""
from pathlib import Path
import sys,numpy as np,pandas as pd
from scipy.stats import wilcoxon
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'checks'))
from paper40_verify import read,line,wrap
def designs(z,H,n):
    o=4800+6000*np.arange(10) if H else np.arange(260,len(z)-1100+1,1120)
    r=line(z[o[:,None]+(-2460 if H else -20)+np.arange(-n,0)])
    def phase(i,m):
        k=120*i+np.arange(-m//2,m//2)
        return np.angle((z[o[:,None]+k]*np.exp(-1j*(k+.5)*r[:,None])).mean(1))
    y=phase(9,24)
    b={m:phase(8,32-m) for m in range(2,32,2)}
    return {(d,m):wrap(b[m]+wrap(b[m]-phase(8-d,m))/d-y) for d in range(1,9) for m in b}
def risk(x):return 2-2*np.cos(x)
if __name__=='__main__':
    raw=pd.read_csv(D/'events.csv');raw=raw[raw.cohort=='new']
    frame=[];tests=[]
    for g in ['A','H']:
        s=raw[(raw.group==g)&(raw.n==4)]
        grouped=s.groupby('record').apply(lambda x: np.mean(risk(np.deg2rad(x.short))-risk(np.deg2rad(x.triple))),include_groups=False)
        print(g,'record means, two-sided signed rank',len(grouped),wilcoxon(grouped))
        for n in (4,8,240):
            sub=raw[(raw.n==n)&(raw.group==g)].copy()
            sub=sub.sort_values(['batch','block','event'])
            chunks=[]
            for (batch,j),q in sub.groupby(['batch','block']):
                z=read(D/'data'/batch/(('ddc' if g=='A' else 'hop')+str(j)+'.bin'))
                chunks.append(pd.DataFrame(designs(z,g=='H',n)))
            tab=pd.concat(chunks,ignore_index=True)
            assert np.allclose(np.rad2deg(tab[2,8]),sub.short)
            tri=risk(np.deg2rad(sub.triple.to_numpy()))
            qloss=risk(tab.to_numpy())
            cv=np.zeros(len(sub))
            for name in sorted(sub.batch.unique()):
                mask=(sub.batch==name).to_numpy()
                index=qloss[~mask].mean(0).argmin()
                d,m=tab.columns[index]
                cv[mask]=qloss[mask,index]
                frame.append([g,n,name,d,m,32-m,cv[mask].mean(),tri[mask].mean()])
            tests.append([g,n,cv.mean(),tri.mean(),100*(1-tri.mean()/cv.mean()),100*(1-tri.mean()/qloss.mean(0).min())])
    pd.DataFrame(frame,columns='group history withheld d m1 m2 pair_loss triple_loss'.split()).to_csv(D/'heldout.csv',index=False)
    t=pd.DataFrame(tests,columns='group history cv_pair triple cv_gain_pct oracle_gain_pct'.split())
    print(t);t.to_csv(D/'strong_pair.csv',index=False)

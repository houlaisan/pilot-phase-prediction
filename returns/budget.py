"""Exploratory sample-equivalent activation toll on independent test recordings."""
from pathlib import Path
import sys,os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'checks'))
from paper40_verify import read,line,wrap,measures
def experiment(z,H,n,c):
    o=4800+6000*np.arange(10) if H else np.arange(260,len(z)-1100+1,1120)
    r=line(z[o[:,None]+(-2460 if H else -20)+np.arange(-n,0)])
    def phase(i,m):
        k=120*i+np.arange(-m//2,m//2)
        return np.angle((z[o[:,None]+k]*np.exp(-1j*(k+.5)*r[:,None])).mean(1))
    y=phase(9,24)
    t=np.array([0,7,8]);m=np.array([4,6,22-c])
    p=np.stack([phase(i,j) for i,j in zip(t,m)],1)
    X=np.stack([np.ones(3),t],1)
    G=np.linalg.solve(X.T@(X*m[:,None]),X.T*m)
    ref=p[:,0,None,None]+(wrap(p[:,-1]-p[:,0])[:,None,None]+2*np.pi*np.arange(8)[None,:,None])*t/8
    Y=ref+wrap(p[:,None,:]-ref);est=Y@G.T
    score=((Y-est@X.T)**2*m).sum(2)+1e-8*abs(wrap(est[:,:,1]))
    e=wrap((est@np.array([1,9]))[np.arange(len(p)),score.argmin(1)]-y)
    return 2-2*np.cos(e)
if __name__=='__main__':
    rows=[]
    for n in [4,6,8,12,16,32,64,120,240]:
        train=pd.concat([measures(read(D/f'checks/data/ddc{i}.bin'),False,n) for i in [0,1]])
        d=train.filter(regex='^risk_d').mean().idxmin()
        for f in sorted((D/'data').glob('batch*/*.bin')):
            z=read(f);H=f.stem.startswith('hop');q=measures(z,H,n)
            for c in range(0,18,2):
                tr=experiment(z,H,n,c)
                if not c:assert np.allclose(tr,2-2*np.cos(np.deg2rad(q.triple)))
                rows.append([n,'H' if H else 'A',f.parent.name,f.name,d,c,c/(32+2*c),q[d].mean(),tr.mean()])
    data=pd.DataFrame(rows,columns='history group batch record spacing cost alpha pair triple'.split())
    data.to_csv(D/'budget_by_record.csv',index=False)
    tab=data.groupby(['history','group','spacing','cost','alpha'])[['pair','triple']].mean().reset_index()
    tab['gain']=100*(1-tab.triple/tab.pair)
    tab.to_csv(D/'budget.csv',index=False)
    print(tab[tab.group=='H'].pivot(index='history',columns='cost',values='gain').round(2))

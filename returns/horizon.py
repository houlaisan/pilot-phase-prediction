"""Exploratory horizon diagnostic. No re-training, no extra pilot samples."""
import numpy as np,pandas as pd,sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'checks'))
from paper40_verify import read,wrap,line
rows=[]
for f in sorted((D/'data').glob('batch*/hop?.bin')):
    z=read(f)
    for event in range(10):
        o=4800+6000*event
        rate=line(z[o-2464:o-2460])
        path=np.unwrap(np.angle(z[o-12:o+1940]))
        def phase(t,n):
            j=t*120+np.arange(-n//2,n//2)
            az=np.angle((z[o+j]*np.exp(-1j*rate*(j+.5))).mean())
            lifted=np.mean(path[j+12]-rate*(j+.5))
            return az,lifted+wrap(az-lifted)
        for d,m in [(2,8),(8,4)]:
            a,a0=phase(8-d,m);b,b0=phase(8,32-m)
            for h in range(1,9):
                target=phase(8+h,24)[0]
                principal=wrap(b+h/d*wrap(b-a)-target)
                dense=wrap(b+h/d*(b0-a0)-target)
                k=int(round((b0-a0-wrap(b-a))/(2*np.pi)))
                assert abs(wrap(principal-dense+2*np.pi*k*h/d))<1e-9
                rows.append([f.parent.name,int(f.stem[-1]),event,d,h,k,(k*h)%d!=0,np.rad2deg(principal),np.rad2deg(dense)])
t=pd.DataFrame(rows,columns='batch block event d h turns changes_target error lifted_error'.split())
q=pd.read_csv(D/'events.csv');q=q[(q.cohort=='new')&(q.group=='H')&(q.n==4)]
for d,key in [(2,'short'),(8,'pair')]:
    s=t[(t.d==d)&(t.h==1)].merge(q,on=['batch','block','event'],validate='1:1')
    assert len(s)==320 and np.allclose(s.error,s[key])
t.to_csv(D/'horizon_events.csv',index=False)
t['branch']=t.turns!=0
a=t.groupby(['d','h']).agg(N=('event','size'),slips=('branch','sum'),harmful=('changes_target','sum'),rms=('error',lambda x:np.mean(x*x)**.5),dense_rms=('lifted_error',lambda x:np.mean(x*x)**.5),gt10=('error',lambda x:sum(abs(x)>10)))
a.to_csv(D/'horizon.csv')
print(a.round(3))

"""Reported same-record sensitivities. Run inside the output copy only."""
from pathlib import Path as P
import sys
D=P(__file__).resolve().parent
sys.path[:0]=[str(D/'returns/checks'),str(D/'main')]
import numpy as np,pandas as pd
import paper40_verify as ev
from metrics29 import allocation,read
def product_line(y):
    n=y.shape[-1]
    i=np.arange(1,n)
    return np.angle(y[...,1:]*y[...,:-1].conj())@(6*i*(n-i)/(n*(n*n-1)))
def weak():
    org=ev.line
    rows=[]
    try:
        for method,fn in [('scalar',org),('product',product_line)]:
            ev.line=fn
            cases=[]
            for i in range(5,9):
                z=read(D/'returns/levels'/f'ddc{i}.bin')
                h=z[(260+1120*np.arange(58))[:,None]-20+np.arange(-240,0)]
                t=ev.measures(z,False,240)
                cases.append(t.assign(zero=(h==0).any(1),tie=(abs(np.diff(np.angle(h)))==np.pi).any(1)))
            q=pd.concat(cases)
            assert len(q)==232 and q.zero.sum()==16
            for name,x in [('all',q),('no_zero_or_pi',q[~(q.zero|q.tie)])]:
                for key in ['pair','triple']:
                    s=x[key].to_numpy()
                    rows.append([method,name,key,len(x),np.sqrt(np.mean(s*s)),np.mean(2-2*np.cos(np.deg2rad(s)))])
    finally:
        ev.line=org
    f=pd.DataFrame(rows,columns='method histories receiver n rms_deg chord'.split())
    print(f)
    np.testing.assert_array_equal(f.rms_deg.round(2),[9.33,14.08,9.33,14.37,14.86,14.09,9.33,14.37])
    np.testing.assert_array_equal(f.chord.round(5)[4:6],[.04764,.05754])
    f.to_csv(D/'weak_slope.csv',index=False)
def old():
    rows=[]
    for i in (3,4):
        z=read(D/'allocation/data/fresh'/f'ddc{i}.bin')
        for s,h,f,r,v in allocation(z,65,True):
            rows.append([i,s,h,f,r,v.mean()])
    x=pd.DataFrame(rows,columns='record split mode Hz residual mean_loss'.split())
    x.to_csv(D/'legacy_rounding.csv',index=False)
    t=x.pivot_table(index='mode',columns='split',values='mean_loss')
    print(t)
    np.testing.assert_array_equal(t.loc['pilots',['equal','theory']].round(6),[.005001,.004975])
def new():
    x=pd.read_csv(D/'main/folds.csv').query('att==65 and budget==16')
    for code,g in x.groupby('code'):
        a=g.assign(delta=g.pair-g.triple).pivot(index='block',columns='h',values='delta')
        assert (a[4]>a[240]).all() and len(a)==12
        assert g.query('h==4').selected.str.startswith('plain_1_').all()
        assert g.query('h==240').selected.str.startswith('plain_8_').all()
    x=pd.read_csv(D/'main/allocation_windows.csv').query("att==65 and code=='raw' and mode=='primary'")
    v=x.pivot(index=['block','slot','win'],columns='scheme',values='risk')
    delta=v.theory-v.equal
    assert len(v)==192 and (delta<0).sum()==127
    assert len(set(delta.nlargest(3).index.get_level_values(0)))==3
    print('Total excess, largest three, ladder saving %',delta.sum(),delta.nlargest(3).sum(),100*(1-v.ladder.mean()/v.equal.mean()))
    assert round(delta.sum(),3)==.504 and round(delta.nlargest(3).sum(),3)==.697
    assert round(100*(1-v.ladder.mean()/v.equal.mean()),1)==26.7
    v.assign(excess=delta).sort_values('excess',ascending=False).to_csv(D/'influence65.csv')
if __name__=='__main__':
    weak()
    old()
    new()

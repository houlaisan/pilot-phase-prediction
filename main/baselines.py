"""Matched pilot-window controls. Run in the staged main/ copy via run.py main.
No radio access. The 24-sample reference is used only for scoring.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from metrics29 import read, line, fs, window, fixed, wrap, trilens, tr

root = Path(__file__).resolve().parent
steps = np.arange(1, 9)
critical = t.ppf(.975, 11)
blocks = sorted((root/'raw').glob('b??'))
assert len(blocks)==12

def stats(pair, triple):
    d = pair-triple
    assert d.shape==(12,)
    hw = critical*d.std(ddof=1)/np.sqrt(12)
    return dict(pair=pair.mean(), triple=triple.mean(),
                reduction_pct=100*(1-triple.mean()/pair.mean()), wins=int(sum(d>0)),
                lo=d.mean()-hw, hi=d.mean()+hw, min_delta=d.min(), max_delta=d.max())

def controls():
    """All registered budget/attenuation cells and fixed sensitivity comparators."""
    f = pd.read_csv(root/'folds.csv')
    r = pd.read_csv(root/'risks.csv')
    rows = []
    for (code,att,budget),df in r[r.h==4].groupby(['code','att','budget']):
        key = dict(code=code,att=att,budget=budget)
        cv = f[(f.code==code)&(f.h==4)&(f.att==att)&(f.budget==budget)].sort_values('block')
        p = df.pivot_table(index='block',columns='method',values='risk')
        tri = p.pop('triple').to_numpy()
        assert list(cv.block)==list(p.index)
        np.testing.assert_allclose(tri,cv.triple,atol=1e-12)
        rows.append(dict(**key,rule='held_out',choice='see folds.csv',**stats(cv.pair.to_numpy(),tri)))
        d,s = fixed[budget][att]
        choices = {'fixed_slope':f'slope_{d}_{s}', 'best_fixed_in_hindsight':p.mean().idxmin()}
        for gap in (1,2,8):
            first = max(2,2*round(budget/(2*(gap+2))))
            for rule in ['plain','slope']:
                choices[f'gap_{gap}_{rule}']=f'{rule}_{gap}_{first}'
        for rule,choice in choices.items():
            rows.append(dict(**key,rule=rule,choice=choice,**stats(p[choice].to_numpy(),tri)))
    out=pd.DataFrame(rows)
    assert len(out)==162
    out.to_csv(root/'budget_controls.csv',index=False)

def offsets(t,n):
    return t*120+np.arange(-n//2,n//2)

def tone_levels():
    records=[]
    for b in blocks:
        for rec in map(json.loads,(b/'frames.jsonl').read_text().splitlines()):
            z=read(b/f"ddc{rec['slot']}.bin")
            for code,delta in [('raw',0),('center',.5+.5j)]:
                records.append(dict(block=b.name,slot=rec['slot'],att=rec['att'],
                                    code=code,**tr(z+delta)))
    frame=pd.DataFrame(records)
    assert len(frame)==144
    frame.to_csv(root/'tone_levels.csv',index=False)
    print(frame.groupby(['code','att']).tr.median())

def samples(code):
    x=[]
    for b in blocks:
        for rec in map(json.loads,(b/'frames.jsonl').read_text().splitlines()):
            if rec['att']!=65:continue
            z=read(b/f"ddc{rec['slot']}.bin")
            if code=='center':z=z+.5+.5j
            x.append(z[window[:,None]+np.arange(-24,1092)])
    y=np.vstack(x)
    assert y.shape==(1392,1116)
    freq=line(y[:,:4])
    data=y*np.exp(-1j*freq[:,None]*(np.arange(-24,1092)+.5))
    return data, np.angle(data[:,-24:].mean(axis=1))

def single_tone(z,idx,span,step):
    """Profile out complex amplitude. Retain peaks using a curvature bound.
    Frequencies are relative to the four-sample history estimate, in Hz.
    """
    tau=(idx+.5-1080)*2*np.pi/fs
    grid=np.arange(-span,span+1,step)
    assert grid[-1]==span
    basis=np.exp(-1j*np.outer(tau,grid))
    ans=[]
    for base in range(0,len(z),116):
        y=z[base:base+116]
        a=abs(y)
        curv=2*(a.sum(1)*(a@(tau**2))-(a@tau)**2)
        score=abs(y@basis)**2
        # Any grid point nearest a higher interior peak lies within K*step^2/8
        # of its height. Include both endpoints as constrained candidates.
        sel=score>=score.max(1,keepdims=True)-curv[:,None]*step**2/8-1e-8
        sel[:,[0,-1]]=True
        row,col=np.where(sel)
        f=grid[col].astype(float)
        chosen=y[row]
        best=np.zeros(len(f))
        phi=np.zeros(len(f))
        for _ in range(6):
            v=chosen*np.exp(-1j*f[:,None]*tau)
            u=v.sum(1)
            power=abs(u)**2
            keep=power>best
            phi[keep]=np.angle(u[keep])
            best[keep]=power[keep]
            der=v@(-1j*tau)
            second=((v@(-tau**2))*u.conj()).real+abs(der)**2
            inc=(der*u.conj()).real/np.minimum(-1e-20,second)
            f=np.clip(f-np.where(second<0,np.clip(inc,-step,step),0),-span,span)
        order=np.lexsort((-best,row))
        pick=order[np.r_[True,np.diff(row[order])!=0]]
        assert np.array_equal(row[pick],np.arange(len(y)))
        ans.extend(phi[pick])
    return np.array(ans)

def compare_ml(code,span,step):
    y,ref=samples(code)
    def risk(ids):
        predicted=single_tone(y[:,24+ids],ids,span,step)
        return (2-2*np.cos(predicted-ref)).reshape(12,116).mean(1)
    tri=risk(np.concatenate([offsets(i,n) for i,n in zip([0,7,8],trilens[16])]))
    keys=[(int(d),m) for d in steps for m in range(2,16,2)]
    a=np.stack([risk(np.r_[offsets(8-d,m),offsets(8,16-m)]) for d,m in keys])
    picks=np.asarray([np.delete(a,i,axis=1).mean(1).argmin() for i in range(12)])
    pair=a[picks,np.arange(12)]
    folds=[dict(code=code,span_hz=span,grid_hz=step,block=blocks[i].name,gap=keys[j][0],
                first=keys[j][1],pair=pair[i],triple=tri[i]) for i,j in enumerate(picks)]
    return dict(code=code,span_hz=span,grid_hz=step,**stats(pair,tri)),folds

def local_and_lift():
    """Diagnostic only. Neither intermediate samples nor reference enter the fits."""
    y,ref=samples('raw')
    folds=pd.read_csv(root/'folds.csv')
    p=folds[(folds.code=='raw')&(folds.att==65)&(folds.h==4)&(folds.budget==16)].sort_values('block')
    def variance(ts,ns):
        X=np.column_stack([np.ones(len(ts)),ts])
        target=np.array([1.,9.])
        return target@np.linalg.solve(X.T@(X*np.array(ns)[:,None]),target)+1/24
    v3=variance([0,7,8],[2,4,10])
    rows=[]
    for i,f in enumerate(p.itertuples()):
        rule,gap,first=f.selected.split('_')
        m=int(first)
        assert gap=='1'
        iq=y[116*i:116*(i+1)]
        dense=np.unwrap(np.angle(iq[:,24+820:24+980]),axis=1)
        def phase(t,n):
            j=offsets(t,n)
            return np.angle(iq[:,24+j].sum(1)),dense[:,j-820].mean(1)
        a,u=phase(7,m)
        b,v=phase(8,16-m)
        dp=wrap(b-a)
        k=np.rint((v-u-dp)/(2*np.pi)).astype(int)
        e=wrap(b+dp-ref[116*i:116*(i+1)])
        np.testing.assert_allclose(np.mean(2-2*np.cos(e)),f.pair,atol=1e-12)
        np.testing.assert_allclose(np.exp(1j*e),np.exp(1j*(e+2*np.pi*k)),atol=1e-12)
        v2=variance([7,8],[m,16-m])
        rows.append(dict(block=f.block,first=m,windows=len(k),nonzero_lifts=np.count_nonzero(k),
                         v_pair=v2,v_triple=v3,local_reduction_pct=100*(1-v3/v2)))
    tab=pd.DataFrame(rows)
    assert tab.nonzero_lifts.sum()==735 and tab.windows.sum()==1392
    tab.to_csv(root/'local_check.csv',index=False)

if __name__=='__main__':
    controls()
    tone_levels()
    local_and_lift()
    rows=[]; details=[]
    for code in ['raw','center']:
        for span,step in [(6000,6),(12000,6)]:
            r,f=compare_ml(code,span,step)
            print(r,flush=True)
            rows.append(r);details.extend(f)
    pd.DataFrame(rows).to_csv(root/'ml_summary.csv',index=False)
    pd.DataFrame(details).to_csv(root/'ml_folds.csv',index=False)

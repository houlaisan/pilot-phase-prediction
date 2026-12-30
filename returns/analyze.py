"""Replay the original and additional conducted records. Run from any directory."""
from pathlib import Path
import os,sys,ast
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd
from scipy.stats import wilcoxon
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'checks'))
from paper40_verify import read,measures,line,wrap
from profile_tone import profile
rng=np.random.default_rng(20261217)
def snr(z,hop,n):
    # Matched stationary intervals before and after each event. Do not remove DC.
    k=2400+6000*np.arange(10)
    x=z[(k+2400)[:,None]+np.arange(n)]
    t=np.arange(n)-(n-1)/2
    s=line(x)
    for _ in range(4):
        r=x*np.exp(-1j*s[:,None]*t)
        a=r.mean(1); b=(-1j*t*r).mean(1); c=(-t*t*r).mean(1)
        s-=(b*a.conj()).real/((c*a.conj()).real+abs(b)**2)
    r=x*np.exp(-1j*s[:,None]*t)
    amp=r.mean(1);res=abs(r-amp[:,None])**2
    return 10*np.log10(np.mean(abs(amp)**2)/res.mean())
def extras(z,H):
    o=4800+6000*np.arange(10) if H else np.arange(260,len(z)-1100+1,1120)
    hist=-2460 if H else -20
    rate=line(z[o[:,None]+hist+np.arange(-4,0)])
    def sample(t,n):
        u=t+np.arange(-n//2,n//2)
        return z[o[:,None]+u]*np.exp(-1j*(u+.5)*rate[:,None]),(u+.5-1080)/120000
    target=np.angle(sample(1080,24)[0].mean(1));out={}
    def fit(t,m):
        ts=np.array(t);wt=np.array(m)
        obs=np.stack([np.angle(sample(i,j)[0].mean(1)) for i,j in zip(t,m)],1)
        ref=obs[:,-1,None]+wrap(obs[:,-1]-obs[:,-2])[:,None]*(ts-960)/120
        X=np.array([np.ones(len(t)),ts/1080]).T
        return np.rad2deg(wrap((ref+wrap(obs-ref))@np.linalg.solve(X.T@(X*wt[:,None]),X.T*wt).T@np.ones(2)-target))
    out['archive3']=fit([hist-2,0,840,960],[4,4,6,22])
    for name,sched in [('pair',[(0,4),(8,28)]),('short',[(6,8),(8,24)]),('triple',[(0,4),(7,6),(8,22)]),('quad',[(0,4),(4,4),(7,4),(8,20)])]:
        y,t=zip(*(sample(i*120,j) for i,j in sched))
        ph,f=profile(np.hstack(y),np.hstack(t),1)
        out[name+'_ml']=np.rad2deg(wrap(ph-target))
    return out
def loss(a):return 2-2*np.cos(np.deg2rad(a))
def effect(x):
    a,b=loss(x.short),loss(x.triple)
    return 100*(1-b.mean()/a.mean())
def rms(a):return np.sqrt(np.mean(a*a))
frames=[];sounds=[]
for batch,d in [('original',root/'checks/data')]+[(q.name,q) for q in sorted((root/'data').glob('batch*'))]:
    files=sorted(d.glob('*.bin'))
    assert len(files)==9
    for f in files:
        H=f.stem.startswith('hop');j=int(f.stem[-1]);v=np.fromfile(f,'<u4')
        assert len(v)==65536 and np.all(v>>28==np.arange(65536)%16)
        if batch!='original':
            m=ast.literal_eval(f.with_suffix('.txt').read_text())
            assert m[0]==126 and abs(m[-2]-m[-1])<2000
            if H:assert set(m[3:31:3])=={63}
        z=read(f)
        sounds.append(dict(batch=batch,file=f.name,**{f'dB_{n}':snr(z,H,n) for n in [120,240,480]}))
        if batch=='original' and not H and j<2:continue
        for n in (4,8,240):
            q=measures(z,H,n)
            if n==4:
                for key,a in extras(z,H).items():q[key]=a
            frames.append(q.assign(batch=batch,group='H' if H else 'A',block=j,record=batch+f.stem))
snd=pd.DataFrame(sounds);snd.to_csv(root/'tone.csv',index=False)
print(snd.groupby('batch').dB_240.agg(['mean','std']))
df=pd.concat(frames,ignore_index=True)
df['cohort']=np.where(df.batch=='original','original','new')
df.to_csv(root/'events.csv',index=False)
orig=pd.read_csv(root/'checks/paper40_replay.csv')
keys=['group','block','event','n']
match=df[df.batch=='original'].merge(orig,on=keys,validate='1:1')
assert len(match)==len(orig) and all(np.allclose(match[k+'_x'],match[k+'_y']) for k in ['pair','short','triple','quad','pair_slope','archived_pair'])
a=df[df.n==4]
out=[];paired=[];sensitivity=[]
for (co,g),q in a.groupby(['cohort','group']):
    for k in ['pair','short','triple','quad','archived_pair','archive3']+[k+s for s in ['_slope','_ml'] for k in ['pair','short','triple','quad']]:
        lo,med,hi=np.percentile(abs(q[k]),[25,50,75])
        out.append([co,g,k,len(q),rms(q[k]),lo,med,hi,hi-lo,loss(q[k]).mean()])
    if g=='H':
        x,y=loss(q.short),loss(q.triple);delta=x-y
        test=wilcoxon(delta,alternative='two-sided',method='exact' if len(q)==30 else 'approx')
        rec=q.assign(x=x,y=y).groupby('record')[['x','y']].mean().values
        b=rec[rng.integers(len(rec),size=(20000,len(rec)))].mean(axis=1)
        ci=np.percentile(100*(1-b[:,1]/b[:,0]),[2.5,97.5])
        paired.append([co,len(q),len(rec),effect(q),*ci,np.median(delta),sum(delta>0),test.statistic,test.pvalue])
        for label,z in q.groupby('batch'):
            print(label,len(z),rms(z.short),rms(z.triple),effect(z))
for (co,g,n),q in df.groupby(['cohort','group','n']):
    sensitivity.append([co,g,n,*[rms(q[k]) for k in ['pair','short','triple','quad','archived_pair','pair_slope']]])
for name,rows,cols in [('summary',out,'cohort group method N rms_deg abs_q25 abs_median abs_q75 abs_iqr mean_chord_loss'),('paired',paired,'cohort events records gain_pct record_boot_low record_boot_high median_delta wins W event_p'),('history',sensitivity,'cohort group n pair short triple quad archive2 pair_slope')]:
    table=pd.DataFrame(rows,columns=cols.split());table.to_csv(root/(name+'.csv'),index=False)
    if name=='paired':print(table.to_string(index=False))

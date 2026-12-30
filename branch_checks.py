"""Post hoc diagnostics for Table VI. Rebuild with run.py branches OUTPUT.

Classify by frequency only. The independent-of-loss reference uses samples
withheld from the pilot fit and scoring window, from the same wired record.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/"main"))
from metrics29 import read, starts, weighted, ladder, profile

ROOT = Path(__file__).resolve().parent
S = 96
NF = 65536
TWOPI = 2*np.pi

def peak_cycles(z, nfft):
    return np.fft.fftfreq(nfft)[np.argmax(np.abs(np.fft.fft(z,nfft)))]

def tone_snr(z):
    # Single complex sinusoid on the same 1024 centered samples as the coarse fit.
    n = np.arange(len(z))
    f = peak_cycles(z,NF)
    def power(x):
        return abs(z @ np.exp(-1j*TWOPI*x*n)/len(n))**2
    opt = minimize_scalar(lambda x:-power(x),bounds=(f-1/NF,f+1/NF),
                          method='bounded',options={'xatol':1e-13})
    assert opt.success
    return -opt.fun/(np.mean(abs(z)**2)+opt.fun)

def local(n,t,snr):
    # Local linearized phase variance with independent 31-sample reference.
    x = np.column_stack([np.ones(len(t)),t])
    target = np.array([1.,65.])
    variance = target @ np.linalg.solve(x.T @ (np.array(n)[:,None]*x),target)
    return (variance+1/31)/(2*snr)

def sums(z,site,n,r):
    k = np.arange(-(n//2),n//2+1)
    return z[starts[:,None]+S*site+k] @ np.exp(-1j*r*k)

def offsets(w,cycles):
    # mod one cycle per step, expressed in long-baseline bins
    return 64*((w/TWOPI-S*cycles+.5)%1-.5)

def replay():
    rows,signals = [],[]
    for b in range(12):
        path = ROOT/'main'/'raw'/f'b{b:02d}'
        for j,line in enumerate((path/'frames.jsonl').read_text().splitlines()):
            a = json.loads(line)['att']
            z = read(path/f'ddc{j}.bin')+(.5+.5j)
            snr = tone_snr(z[:1024])
            signals.append([b,j,a,10*np.log10(snr)])
            r = TWOPI*np.rint(peak_cycles(z[:1024],8192)*S)/S
            target = np.angle(sums(z,65,31,r))
            # Long reference overlaps pilots, the shorter reference lies strictly
            # between the last interior and final pilot. Neither is a fit input.
            refs = [np.array([peak_cycles(z[o+l:o+h],NF) for o in starts])
                    for l,h in [(0,6240),(2200,5400)]]
            for scheme,mid,n in [('equal',14,[21]*4),('theory',14,weighted[a]),
                                 ('ladder',8,ladder[a])]:
                t = np.array([0,1,mid,64])
                assert np.all((t*S+np.array(n)//2<2200)|(t*S-np.array(n)//2>=5400))
                obs = np.column_stack([sums(z,i,m,r) for i,m in zip(t,n)])
                phi,w = profile(obs,t,return_frequency=True)
                labels = [offsets(w,f) for f in refs]
                loss = 2-2*np.cos(phi-target)
                for i in range(len(starts)):
                    rows.append([b,j,a,i,scheme,loss[i],w[i],refs[0][i],refs[1][i],
                                 labels[0][i],labels[1][i]])
    df = pd.DataFrame(rows,columns=('reload slot att win scheme loss omega '
                      'long_cps gap_cps long_offset gap_offset').split())
    sig = pd.DataFrame(signals,columns='reload slot att snr_dB'.split())
    for name in ('long','gap'):
        df[name+'_k'] = df[name+'_offset'].round().astype(int)
    assert len(df)==1728 and len(sig)==72
    df.to_csv(ROOT/'centered_windows.csv',index=False)
    sig.to_csv(ROOT/'centered_snr.csv',index=False)
    return df,sig

def report(df,sig):
    ref = pd.read_csv(ROOT/'main/ref_allocation_summary.csv')
    ref = ref.query("mode=='primary' and code=='center'").set_index(['att','scheme'])
    out = []
    for (att,scheme),g in df.groupby(['att','scheme']):
        assert len(g)==192
        expected = (ref.loc[(att,'theory'),'baseline'] if scheme=='equal'
                    else ref.loc[(att,scheme),'candidate'])
        np.testing.assert_allclose(g.loss.mean(),expected,rtol=1e-7,atol=1e-10)
        snr_db = sig.loc[sig.att==att,'snr_dB'].median()
        n = {'theory':weighted[att],'equal':[21]*4,'ladder':ladder[att]}[scheme]
        v = local(n,[0,1,8 if scheme=='ladder' else 14,64],10**(snr_db/10))
        hit = g.gap_k!=0
        share = g.loss[hit].sum()/g.loss.sum()
        kept = g.loss[~hit].mean()
        out.append([att,scheme,snr_db,g.loss.mean(),v,g.loss.mean()/v,
                    hit.sum(),(g.long_k!=g.gap_k).sum(),share,kept,kept/v])
    summary = pd.DataFrame(out,columns=('att scheme snr_dB mean local ratio '
                'off_branch disagreements loss_share on_branch_mean on_branch_ratio').split())
    summary.to_csv(ROOT/'centered_summary.csv',index=False)
    print(summary.to_string(index=False))
    g = df.query("att==75 and scheme=='theory'")
    off = g.gap_k!=0
    assert g.gap_k.value_counts().to_dict()=={-5:22,0:135,5:34,10:1}
    assert (g.gap_k==g.long_k).all()
    assert (g.gap_offset-g.gap_k).abs().max()<.23
    assert round(100*g.loss[off].sum()/g.loss.sum(),2)==95.37
    assert abs(g.loss[~off].mean()-.005465)<5e-7
    print('75 dB high-energy split, centered. Branch counts by reload')
    cross = pd.crosstab(g.reload,g.gap_k)
    print(cross)
    cross.to_csv(ROOT/'branch75_counts.csv')

if __name__=='__main__':
    report(*replay())

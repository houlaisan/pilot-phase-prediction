"""Independent level sweep, attenuation plateaus assigned in chronological order.
Readbacks from TX and a received-amplitude change test validate assignments."""
from pathlib import Path
import numpy as np,pandas as pd,ast
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'checks'))
from paper40_verify import measures,read,line
def metrics(f):
    z=read(f);v=np.fromfile(f,'<u4')
    assert np.all(v>>28==np.arange(len(v))%16)
    m=ast.literal_eval(f.with_suffix('.txt').read_text())
    assert m[0]==126 and abs(m[-2]-m[-1])<2000
    x=z[(4800+6000*np.arange(10))[:,None]+np.arange(240)]
    t=np.arange(240)-119.5
    # FFT start to avoid cycle-slip bias in weak tones, followed by LS.
    k=np.argmax(abs(np.fft.fft(x,2048,axis=1)),axis=1)
    s=2*np.pi*np.fft.fftfreq(2048)[k]
    for _ in range(4):
        r=x*np.exp(-1j*s[:,None]*t)
        a=r.mean(1); b=(-1j*t*r).mean(1); c=(-t*t*r).mean(1)
        s-=(b*a.conj()).real/((c*a.conj()).real+abs(b)**2)
    r=x*np.exp(-1j*s[:,None]*t)
    amp=abs(r.mean(1));res=abs(r-r.mean(1)[:,None])**2
    db=10*np.log10(np.mean(amp**2)/res.mean())
    env=np.sqrt((abs(z)**2).reshape(64,1024).mean(1))
    return float(np.median(amp)),db,20*np.log10(env.max()/env.min()),np.median(s)*120000/(2*np.pi)
if __name__=='__main__':
    tx=(D/'levels/firmware_log.txt').read_text()
    for marker in ['tx1=55000','mdB=65000','mdB=75000','TONE_END','CLEANUP: rc=0','stage=6 guard=4']:assert marker in tx
    files=sorted((D/'data').glob('batch*/ddc0.bin'))+sorted((D/'levels').glob('ddc?.bin'))
    assert len(files)==13
    mat=np.array([metrics(f) for f in files])
    base=np.median(mat[:4,0])
    dbdiff=20*np.log10(base/mat[:,0])
    levels=np.where(np.arange(len(files))<4,45,np.clip(45+10*np.rint(dbdiff/10),55,75)).astype(int)
    keep=(mat[:,2]<3)&(abs(dbdiff-(levels-45))<4)
    print(np.c_[levels,keep,mat].round(3))
    assert np.all(np.diff(levels[keep])>=0) and set(levels[keep])=={45,55,65,75}
    rows=[]
    for f,level,valid,values in zip(files,levels,keep,mat):
        for n in (4,8,240):
            z=read(f);q=measures(z,False,n)
            # d=1 under the same length rule as the original spacing search
            q['adjacent']=np.rad2deg(np.arccos(np.clip(1-q.risk_d1/2,-1,1)))
            for method in ['pair','short','adjacent','triple','quad','pair_slope','archived_pair']:
                u=q[method].to_numpy()
                rows.append([f.parent.name,f.name,level,valid,*values,n,method,len(u),np.mean(u**2),np.mean(2-2*np.cos(np.deg2rad(u))),np.median(abs(u)),np.mean(abs(u)>10)])
    t=pd.DataFrame(rows,columns='batch file atten valid amplitude tone_dB envelope_span_dB carrier_Hz history method windows mse loss median_abs tail10'.split())
    t.to_csv(D/'levels_detail.csv',index=False)
    q=t[t.valid].groupby(['atten','history','method']).agg(records=('file','size'),windows=('windows','sum'),tone_dB=('tone_dB','mean'),mse=('mse','mean'),loss=('loss','mean'),tail10=('tail10','mean')).reset_index()
    q['rms']=np.sqrt(q.mse)
    print(q[q.history==4].pivot(index='atten',columns='method',values='rms').round(3).to_string())
    q.to_csv(D/'levels.csv',index=False)

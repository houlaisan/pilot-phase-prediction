"""Reconstruct the Figure 3 event and all horizons. Called by run.py in a new output folder."""
from pathlib import Path
import numpy as np
import pandas as pd
import hashlib
here=Path(__file__).resolve().parent
out=Path.cwd()
assert out != here, "Use run.py figure3 with a new output directory."
root=here
R=root/'returns'
digest={k:h for h,k in [s.split('  ',1) for s in (root/'SHA256SUMS').read_text().splitlines()]}
def wrap(a):return (a+np.pi)%(2*np.pi)-np.pi
def deg(a):return np.rad2deg(a)
def channel(file):
    assert hashlib.sha256(file.read_bytes()).hexdigest()==digest[file.relative_to(root).as_posix()]
    w=np.fromfile(file,'<u4')
    assert len(w)==65536 and np.all(w>>28==np.arange(len(w))%16)
    def signed(x):return ((x.astype('int64') & 16383)^8192)-8192
    return signed(w>>14)+1j*signed(w)
def estimate(z,event):
    origin=4800+6000*event
    idx=np.arange(-12,1940)
    rate=np.dot(np.arange(4)-1.5,np.unwrap(np.angle(z[origin-2464:origin-2460])))/5
    iq=z[origin+idx]
    phase=np.unwrap(np.angle(iq))-(idx+.5)*rate
    v=iq*np.exp(-1j*(idx+.5)*rate)
    def pilot(t,n):
        m=np.abs(idx+.5-120*t)<n/2
        assert sum(m)==n
        ang=np.angle(v[m].sum())
        return ang+np.rint((phase[m].mean()-ang)/(2*np.pi))*2*np.pi
    return pilot,phase,idx,rate
rows=[]; src=[]
for file in sorted((R/'data').glob('batch*/hop?.bin')):
    z=channel(file)
    src.append((file.relative_to(root).as_posix(),hashlib.sha256(file.read_bytes()).hexdigest()))
    for ev in range(10):
        pilot,phase,idx,rate=estimate(z,ev)
        for d,m in [(2,8),(8,4)]:
            a=pilot(8-d,m);b=pilot(8,32-m)
            span=wrap(b-a)
            k=int(round((b-a-span)/(2*np.pi)))
            for h in range(1,9):
                ref=pilot(8+h,24)
                ep=deg(wrap(b+h*span/d-ref))
                ed=deg(wrap(b+h*(b-a)/d-ref))
                assert abs(wrap(np.deg2rad(ep-ed)+2*np.pi*k*h/d))<1e-10
                rows.append((file.parent.name,int(file.stem[3:]),ev,d,h,k,(k*h)%d!=0,ep,ed))
df=pd.DataFrame(rows,columns='batch block event d h turns changes_target error lifted_error'.split())
assert len(src)==32 and len(df)==5120
official=pd.read_csv(R/'ref/horizon_events.csv')
def align(t):return t.sort_values(['batch','block','event','d','h']).reset_index(drop=True)
df=align(df);official=align(official)
pd.testing.assert_frame_equal(df,official,atol=2e-9,rtol=1e-10)
print('32 SHA-verified IQ records; 5120 aligned rows. Max difference in degrees:',np.max(abs(df.error-official.error)), np.max(abs(df.lifted_error-official.lifted_error)))
df.to_csv(out/'all_events.csv',index=False)
(out/'inputs.sha256').write_text(''.join(f'{v}  {n}\n' for n,v in src))
one=df.query('d==2 and turns!=0')
assert len(one)==8 and one.turns.eq(-1).all()
row=one.iloc[0]
print(one.to_string(index=False))
one.to_csv(out/'single_return.csv',index=False)
file=R/'data'/row.batch/('hop%d.bin'%row.block)
pilot,phase,idx,rate=estimate(channel(file),int(row.event))
a=pilot(6,8);b=pilot(8,24)
t=(idx+.5)/120.
mask=(t>6)&(t<10)
trace=pd.DataFrame({'t_ms':t[mask],'iq_phase_deg':deg(wrap(phase[mask]-a))})
trace.to_csv(out/'trace.csv',index=False)
targets=[]
for i,v in enumerate([a,b,pilot(9,24),pilot(10,24)]):
    tt=[6,8,9,10][i]
    yp=wrap(b-a)*(tt-6)/2
    yd=(b-a)*(tt-6)/2
    targets.append((tt,deg(wrap(v-a)),deg(wrap(yp)),deg(wrap(yd)),abs(deg(wrap(yp+a-v)))))
p=pd.DataFrame(targets,columns='t_ms observed fit offline abs_error'.split())
p.to_csv(out/'anchors.csv',index=False)
print(p)
print('Coarse rate (Hz)',rate*120000/(2*np.pi))
print('Pair slope in degrees/ms from principal / dense phase',deg(wrap(b-a))/2,deg(b-a)/2)
assert (np.round(p.abs_error[2:].values,2)==[179.92,.22]).all()
summary=df.groupby(['d','h']).agg(n=('event','size'),slips=('turns',lambda x:(x!=0).sum()),harmful=('changes_target','sum'),rms=('error',lambda x:np.mean(x**2)**.5),offline=('lifted_error',lambda x:np.mean(x**2)**.5)).reset_index()
assert summary.n.eq(320).all()
q=summary[summary.d==8]
assert q.slips.eq(134).all() and q.harmful.tolist()==[134]*3+[125]+[134]*3+[0]
print(q)
summary.to_csv(out/'summary.csv',index=False)

assert len(trace)==480 and np.allclose([q.iloc[3].rms,q.iloc[7].rms],[111.590099,3.838687],atol=1e-6)
assert (row.batch,row.block,row.event)==('batch3',7,7)
assert np.isclose(p.fit.iloc[1],177.30178249)
from plot3 import plot
plot(out)
# Also regenerate the exact vector paths and annotation coordinates for
# the typeset panels. The photographs are not needed to reproduce these.
D=data=out
A=pd.read_csv(data/'anchors.csv')
T=pd.read_csv(data/'trace.csv')
S=pd.read_csv(data/'summary.csv').query("d==8")
def xy(t,v):return f'({175+36*(t-6):.4f},{94.5+v*48/180:.4f})'
def path(pts,style):
 return r'\draw['+style+'] '+' --\n'.join(pts)+';\n'
s=''
for seg in np.split(np.arange(len(T)),np.where(np.abs(np.diff(T.iq_phase_deg))>180)[0]+1):
 s+=path([xy(T.t_ms[i],T.iq_phase_deg[i]) for i in seg],'iq')
slope=A.fit.iloc[1]/2
cut=6+180/slope
s+=path([xy(6,0),xy(cut,180)],'orangefit')
s+=path([xy(cut,-180),xy(10,A.fit.iloc[3])],'orangefit')
for q in A.itertuples():
 if q.t_ms in [6,8]:
  s+=r'\filldraw[draw=white,fill=ink,line width=.5bp] '+xy(q.t_ms,q.observed)+r' circle[radius=2.5bp];'+'\n'
 else:
  s+=r'\draw[fill=white,draw=bluefit,line width=1.1bp] '+xy(q.t_ms,q.observed)+r' circle[radius=2bp];'+'\n'
  s+=r'\fill[cinnabar] '+xy(q.t_ms,q.fit)+r' circle[radius=1.35bp];'+'\n'
e1=A.iloc[2];e2=A.iloc[3]
s+=r'\draw[measure] '+xy(9,e1.fit+10)+'--'+xy(9,e1.observed-10)+';\n'
s+=r'\node[fill=forecastbg,inner sep=1.1bp,font=\smalltext] at (283,93.5) {$%.2f^\circ$};'%e1.abs_error+'\n'
s+=r'\draw[ink,line width=.5bp] (317.6,96.1)--(311,119.4);'+'\n'
s+=r'\node[font=\smalltext] at (308,124.7) {$%.2f^\circ$};'%e2.abs_error+'\n'
(D/'event.tex').write_text(s)
s=''
for col,style in [('rms','draw=cinnabar,line width=1.15bp'),('offline','diag')]:
 coords=[(350.5+19*i.h,46.5+getattr(i,col)*.76) for i in S.itertuples()]
 s+=path(['(%.4f,%.4f)'%p for p in coords],style)
 for x,y in coords:
  if col=='rms':s+=r'\fill[cinnabar] (%.4f,%.4f) circle[radius=2.15bp];'%(x,y)+'\n'
  else:s+=r'\draw[bluefit,fill=white,line width=1.05bp] (%.4f,%.4f) rectangle (%.4f,%.4f);'%(x-1.9,y-1.9,x+1.9,y+1.9)+'\n'
s+=r'\node[font=\smalltext,fill=white,inner sep=.7bp,text=cinnabar] at (426.5,140.2) {$%.2f^\circ$};'%S.iloc[3].rms+'\n'
s+=r'\node[font=\smalltext,text=ink] at (467.5,62) {$%.2f^\circ$};'%S.iloc[7].rms+'\n'
s+=r'\draw[ink,line width=.5bp] (479,61)--(498.8,51.2);'+'\n'
(D/'aggregate.tex').write_text(s)

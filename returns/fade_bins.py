"""Decompose replication risks at each receiver's own worst slope, per seed.
Requires mc_check.csv and mc_check_raw.csv from verify_mc.py. No new fits."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import ndtr
import wireless as w
D=Path(__file__).resolve().parent
w.omega=np.deg2rad(np.arange(-40,40.001,1/32))
raw=pd.read_csv(D/'mc_check_raw.csv')
raw=raw[(raw.rho==1000)&(raw.K==5)&(raw.q==0)&(raw.alpha==.15)]
assert len(raw)==8
ds=['d'+str(j) for j in range(1,9)]
d=int(raw[ds].mean().idxmin()[1:])
print('optimal finite-grid pair',d,raw[ds].mean().to_dict())
rows=[];diag=[];n=65536;tau=2*np.pi
for _,ref in raw.iterrows():
 seed=int(ref.seed);r=np.random.default_rng(seed)
 def cn():return (r.normal(size=n)+1j*r.normal(size=n))/np.sqrt(2)
 K=10**.5
 A=abs(np.sqrt(K)+cn())/np.sqrt(1+K)
 z0,z8,z3=cn(),cn(),cn()
 B=700;C=550;P=min(.18*C,12*np.log(C))
 a=np.angle(np.sqrt(B/(2+d))*A+z0); b=np.angle(np.sqrt(B*(1+d)/(2+d))*A+z8)
 v=b-a
 curve=w.worst(v,b+v/d,d,curve=True)
 op=w.omega[curve.argmax()]
 y=np.angle(np.exp(1j*(op*d+v)))
 pair=2-2*np.cos(b+y/d-op)
 assert abs(pair.mean()-ref['d'+str(d)])<1.e-11
 a=np.angle(np.sqrt(.1*(C-P))*A+z0)
 b=np.angle(np.sqrt(.9*(C-P))*A+z8)
 c=np.angle(np.sqrt(P)*A+z3)
 v=b-a
 curve=w.bounded(v,b+v/8,c-a-3*v/8,curve=True)
 ot=w.omega[curve.argmax()]
 delta=np.angle(np.exp(1j*(8*ot+v)))
 k=np.arange(-2,3)
 cand=(delta[:,None]+tau*k)/8
 score=np.where(abs(cand)<=np.pi/3,np.cos(3*(ot-cand)+(c-a)[:,None]),-np.inf)
 chosen=k[score.argmax(1)]
 slip=chosen!=np.rint((8*ot-delta)/tau)
 tri=2-2*np.cos(b+(delta+tau*chosen)/8-ot)
 assert abs(tri.mean()-ref.triple)<1.e-11
 diag.append([seed,np.rad2deg(op),np.rad2deg(ot),pair.mean(),tri.mean()])
 for j,m in enumerate([A*A<.05,(A*A>=.05)&(A*A<.15),(A*A>=.15)&(A*A<.4),A*A>=.4]):
  rows.append([seed,j,m.sum(),pair[m].sum(),tri[m].sum(),slip[m].sum(),tri[m&slip].sum()])
x=pd.DataFrame(rows,columns='seed bin count L2 L3 slip_n L3slip'.split())
x.to_csv(D/'fade_by_seed.csv',index=False)
pd.DataFrame(diag,columns='seed pair_deg triple_deg pair triple'.split()).to_csv(D/'fade_maxima.csv',index=False)
s=x.groupby('bin').sum().drop(columns='seed')
s['share']=s['count']/n/8
s['slip']=s.slip_n/s['count']
s[['L2','L3','L3slip']]/=(8*n)
s['excess_fraction']=(s.L3-s.L2)/(s.L3.sum()-s.L2.sum())
print(s.to_string());print('shares',s.L3[0]/s.L3.sum(),s.L3slip.sum()/s.L3.sum(),100*(s.L3.sum()/s.L2.sum()-1))
s.to_csv(D/'fade_bins.csv')
t=pd.read_csv(D/'tail_events.csv');t=t[t.cohort=='new']
f=np.sqrt(np.mean(t.frequency_error_Hz**2))
train=pd.read_csv(D.parent/'checks/slips.csv').train_Hz.iloc[0]
print('N, slips, frequency RMS Hz, predicted counts (training, same-group)',len(t),sum(t.branch),f,640*ndtr(-250/train),640*ndtr(-250/f))
assert len(t)==320 and sum(t.branch)==1

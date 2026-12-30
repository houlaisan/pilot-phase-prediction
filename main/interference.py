"""Exploratory diagnostics, not used to reject outcomes. Weak narrow lines, off-band bursts and receiver residuals."""
from metrics29 import *
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--source',type=P,default=here/'raw');ap.add_argument('--out',type=P,default=here/'results');ap.add_argument('--partial',action='store_true')
a=ap.parse_args();out=a.out
j=np.arange(240)-119.5
def detail(z,active):
 block=z.reshape(64,-1)
 amp=np.sqrt(np.mean(abs(block)**2,1))
 old=np.std(block,1)
 x=z[:(len(z)//240)*240].reshape(-1,240)
 if active:
  f=np.fft.fftfreq(2048)[np.argmax(abs(np.fft.fft(x,2048,axis=1)),axis=1)]*2*np.pi
  for _ in range(4):
   c=x*np.exp(-1j*f[:,None]*j)
   t=c.mean(1);v=c@(-1j*j)/240;u=c@(-j*j)/240
   f-=(v*t.conj()).real/((u*t.conj()).real+abs(v)**2)
  C=x*np.exp(-1j*f[:,None]*j)
  err=C-C.mean(1)[:,None]
  medHz=np.median(f)*fs/(2*np.pi)
  p5,p95=np.percentile(f*fs/(2*np.pi),[5,95])
  hzOutliers=int((np.abs(f*fs/(2*np.pi)-medHz)>500).sum())
 else:
  err=x-x.mean(1)[:,None];medHz=p5=p95=np.nan;hzOutliers=0
 power=np.mean(abs(err)**2,1)
 burst=10*np.log10(power/np.median(power))
 # profile 128-point blocks at high resolution in time without subtracting complex DC
 v=np.mean(abs(z.reshape(-1,128))**2,1)
 med=np.median(v)
 return dict(spanRMS=20*np.log10(amp.max()/amp.min()),spanOldSTD=20*np.log10(old.max()/old.min()),
 max128overMed=10*np.log10(v.max()/med),min128overMed=10*np.log10(v.min()/med),
 peakResidOverMedian=burst.max(),over6dB=int((burst>6).sum()),over10dB=int((burst>10).sum()),
 blocks=len(x),medianHz=medHz,p5=p5,p95=p95,maxOffsetHz=int(hzOutliers))
rows=[]
for path in sorted(a.source.glob('b??')):
 if not (path/'qc.pass').exists():continue
 for slot in range(-1,7):
  flag=slot in range(6)
  name=f'ddc{slot}' if flag else ('idle' if slot==-1 else 'after')
  z=read(path/(name+'.bin'))
  rows.append(dict(block=path.name,slot=slot,active=flag,**detail(z,flag)))
df=pd.DataFrame(rows);df.to_csv(out/'interference.csv',index=False)
if not a.partial:assert len(df)==96
print(df.groupby('active')[['spanRMS','spanOldSTD','max128overMed','peakResidOverMedian']].max().round(3))
print(df.groupby('active')[['blocks','over6dB','over10dB','maxOffsetHz']].sum())
print('over 3 dB',df[df.spanRMS>=3].block.unique(),'std flags',df[df.spanOldSTD>=3].block.unique())


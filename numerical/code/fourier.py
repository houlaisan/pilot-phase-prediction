
import csv, io, zipfile
import numpy as np
from scipy.optimize import brentq
fs=120000.
u=np.r_[np.arange(-2,2),np.arange(946,974)]
r=np.arange(1068,1092)
i,j=np.triu_indices(len(u),1)
lag,k=np.unique(u[j]-u[i],return_inverse=True)
q=-2j*np.pi*lag/fs
records=[]
defs=[1.e-13,1.e-11]
from pathlib import Path
D=Path(__file__).resolve().parent
with zipfile.ZipFile(D/'input'/'fourier_input.zip') as z:
 ref={(int(v['block']),int(v['window'])):(float(v['Hz']),float(v['error_deg'])) for v in csv.DictReader(io.StringIO(z.read('checks/profile.csv').decode('utf-8-sig'))) if v['group']=='H' and v['method']=='long'}
 print('ref',len(ref),'lags',len(q),'CRC',[hex(z.getinfo('checks/data/hop%d.bin'%b).CRC) for b in range(3)])
 for b0 in range(3):
  w=np.frombuffer(z.read(f'checks/data/hop{b0}.bin'),'<u4')
  conv=lambda x:((x&16383).astype(np.int32)^8192)-8192
  a=conv(w>>14)+1j*conv(w)
  for m in range(10):
   o=4800+6000*m
   slope=np.dot([-3,-1,1,3],np.unwrap(np.angle(a[o-2464:o-2460])))/10
   y=a[o+u]*np.exp(-1j*slope*(u+0.5))
   y/=np.abs(y).sum()
   target=np.angle((a[o+r]*np.exp(-1j*slope*(r+0.5))).sum())
   c=np.zeros(len(q),complex)
   np.add.at(c,k,2*y[j]*y[i].conj())
   b2=np.sum(abs(c*q**2))
   b3=np.sum(abs(c*q**3))
   def der(f,n=1):return np.real((c*q**n)@np.exp(q*f))
   for slack in defs:
    roots=[];ncut=0;intervals=[(-500.,500.)]
    while intervals:
     lo,hi=intervals.pop();mid=.5*(lo+hi);d=.5*(hi-lo)
     if abs(der(mid))>b2*d+slack:continue
     if abs(der(mid,2))>b3*d+slack:
      if der(lo)*der(hi)<=0:roots.append(brentq(der,lo,hi,xtol=1e-10))
     else:
      assert d>1e-9
      ncut+=1;intervals.extend([(lo,mid),(mid,hi)])
    pts=np.unique(np.r_[-500.,500.,roots]);v=(y[None,:]*np.exp(-2j*np.pi*np.outer(pts,(u+0.5-1080)/fs))).sum(1)
    idx=np.argsort(abs(v)**2);h=idx[-1];f=pts[h]
    err=np.angle(v[h]*np.exp(-1j*target))*180/np.pi
    rf,re0=ref[b0,m]
    records.append([slack,b0,m,len(roots),ncut,f,err,rf,re0,abs(v[h])**2-abs(v[idx[-2]])**2,abs(der(f)),max(abs(abs(v)**2-(np.sum(abs(y)**2)+[der(x,0) for x in pts])))])
for slack in defs:
 a=np.array([v for v in records if v[0]==slack]);print('slack',slack,'rms',np.mean(a[:,6]**2)**.5,'RMSref',np.mean(a[:,8]**2)**.5,'max f and angle delta',abs(a[:,5:7]-a[:,7:9]).max(0),'roots MinMaxTotal',a[:,3].min(),a[:,3].max(),a[:,3].sum(),'ncut total',a[:,4].sum(),'gap min',a[:,9].min(),'max der/mismatch',a[:,10:].max(0),'frequency range',a[:,5].min(),a[:,5].max())
print('largest difference',a[abs(a[:,6]-a[:,8]).argmax()]);print('smallest score gap',a[a[:,9].argmin()])

assert len(records)==60 and len(q)==58
for slack in defs:
 a=np.array([v for v in records if v[0]==slack])
 assert int(a[:,3].sum())==481 and abs(np.mean(a[:,6]**2)**.5-.436501054242)<1.e-10
with (D/'fourier.csv').open('w',newline='') as ff:
 csv.writer(ff).writerows(['slack block window roots cuts freq angle ref_freq ref_angle gap deriv discrepancy'.split()]+records)

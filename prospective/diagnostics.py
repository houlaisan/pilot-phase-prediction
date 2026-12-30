from sweep import *
def diag(z,tx):
 y=z[:240*273].reshape(273,240)
 v=np.mean(abs(z.reshape(64,-1))**2,axis=1)
 e=np.arange(240)-119.5
 f=np.fft.fftfreq(2048)[np.argmax(abs(np.fft.fft(y,2048,axis=1)),axis=1)]*2*np.pi
 if tx:
  for i in range(4):
   a=y*np.exp(-1j*f[:,None]*e)
   b=a.mean(1);d=a@(-1j*e)/240;h=a@(-e*e)/240
   f-=np.clip((b.conj()*d).real/((b.conj()*h).real+abs(d)**2),-.001,.001)
  y=y*np.exp(-1j*f[:,None]*e)
 s=y.mean(1)
 n=np.mean(abs(y-s[:,None])**2,1)
 burst=10*np.log10(n/np.median(n))
 hit=np.where(burst>6)[0]
 snr=10*np.log10(np.mean(abs(s)**2)/np.mean(n))
 return dict(dcI=z.real.mean(),dcQ=z.imag.mean(),rms=z.std(),peak=abs(z).max(),span=10*np.log10(v.max()/v.min()),maxBurst=burst.max(),nBurst=len(hit),idx=' '.join(map(str,hit)),toneRatio=snr if tx else np.nan,medianHz=np.median(f)*fs/(2*np.pi) if tx else np.nan,spur40=abs(z@np.exp(-2j*np.pi*np.arange(len(z))/3))/len(z))
def main():
 rows=[];hits=[]
 for d in sorted((here/'raw').glob('b??')):
  flags=(d/'qc.pass').exists()
  frames=[(-1,0,read(d/'idle.bin')),*list(blockdata(d)),(20,0,read(d/'tail.bin'))]+([(21,0,read(d/'after.bin'))] if (d/'after.bin').exists() else [])
  for slot,att,z in frames:
   ctx=dict(block=d.name,slot=slot,att=att,passed=flags,kind='signal' if att else ('tail' if slot==20 else 'quiet'))
   vals=diag(z,att>0 or slot==20)
   rows.append(dict(**ctx,**vals))
   if not att:continue
   for n in map(int,vals['idx'].split()):
    # Map 2ms flags and high-amplitude outliers to scoring windows.
    for i,start in enumerate(starts):
     loc=240*n-start
     for k in range(66):
      radius=15 if k==65 else 38 if k==64 else 2 if k==1 else 0
      if loc<=k*96+radius and loc+239>=k*96-radius:
       q=abs(z[start+k*96-radius:start+k*96+radius+1])
       hits.append(dict(**ctx,segment=n,win=i,site=k,radius=radius,maxCode=max(q)))
 q=pd.DataFrame(rows);q.to_csv(here/'interference.csv',index=False)
 pd.DataFrame(hits,columns=['block','slot','att','passed','segment','win','site','radius','maxCode']).to_csv(here/'hit.csv',index=False)
 print(q[q.nBurst>0][['block','slot','att','span','maxBurst','idx']].round(2).to_string(index=False))
 print(q.groupby('kind')[['nBurst','maxBurst','span']].max())
 print(q.groupby('kind')[['toneRatio','spur40','dcI','dcQ']].median())
if __name__=='__main__':main()


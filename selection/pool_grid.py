from radio_grid import *
def pooled(job):
 panel,ch=job
 samples=[]
 for seed in range(111001+16*panel,111017+16*panel):
  rng=np.random.default_rng(seed)
  def cn():return (rng.standard_normal(n)+1j*rng.standard_normal(n))/np.sqrt(2.)
  zz,z0,z8,z3=cn(),cn(),cn(),cn()
  K=10**(ch/10.)
  g=1. if ch==0 else abs(np.sqrt(K)+zz)/np.sqrt(K+1)
  samples.append((z0,z8,z3,g))
 raw=np.empty((2,4,2,8,31,9))
 for ia in range(31):
  B=(1-ia/50)*1000;C=(1-3*ia/100)*1000;P=min(.18*C,12*np.log(C))
  curves=[]
  for z0,z8,z3,g in samples:
   data=[]
   for d in range(1,9):
    a=np.angle(np.sqrt(B/(d+2))*g+z0);b=np.angle(np.sqrt(B*(1+d)/(d+2))*g+z8)
    v=b-a
    data.append(worst(v,b+v/d,d))
   a=np.angle(np.sqrt(.1*(C-P))*g+z0);b=np.angle(np.sqrt(.9*(C-P))*g+z8);c=np.angle(np.sqrt(P)*g+z3)
   v=b-a;res=c-a-3*v/8;data.append(bounded(v,b+v/8,res));data=np.array(data)
   curves.append(data)
  curves=np.asarray(curves)
  for i,batch in enumerate((1,2,4,8)):
   block=curves.reshape(2,8//batch,batch,9,-1).mean(2)
   for j,stride in enumerate((1,8)):
    x=block[...,::stride];mid=x.shape[-1]//2
    y=np.maximum.accumulate(np.maximum(x[...,mid:],x[...,mid::-1]),axis=-1)
    raw[:,i,j,:,ia]=y[...,widths*(32//stride)].mean(1).transpose(0,2,1)
 return raw
if __name__=='__main__':
 t=time.perf_counter()
 jobs=[(p,k) for p in range(32) for k in (0,5,10)]
 results=[]
 with ft.ProcessPoolExecutor(int(os.environ.get('TSP_JOBS','5'))) as pool:
  for j,v in enumerate(pool.map(pooled,jobs),1):
   results.append(v)
   if j%12==0:print(j,'of',len(jobs),'s',time.perf_counter()-t,flush=True)
 data=np.asarray(results).reshape(32,3,2,4,2,8,31,9)
 assert (np.diff(data,axis=5)>=0).all() and (np.diff(data,axis=3)<1e-12).all()
 ref=np.load(D/'wireless.npz')['risk'].reshape(32,2,8,3,2,8,31,9).mean(2).transpose(0,2,1,3,4,5,6)
 err=np.max(abs(data[:,:,:,0]-ref));assert err<1e-12
 np.savez_compressed(D/'pool.npz',risk=data)
 print('raw',data.shape,data.size,'replay error',err)

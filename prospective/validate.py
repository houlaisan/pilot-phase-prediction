"""Independent wider scan of the primary outcomes: 32768-point grid and scalar bounded minimization at top eight lobes."""
from sweep import *
def check(d):
 from scipy.optimize import minimize_scalar
 q=pd.read_csv(here/'results'/(d.name+'.csv')).query("variant=='center'").set_index(['slot','win','j'])
 rows=[]
 for slot,a,z in blockdata(d):
  if a!=65:continue
  z=z+.5+.5j
  f=np.fft.fftfreq(8192,1/fs)[np.argmax(abs(np.fft.fft(z[:1024],8192)))]
  fr=1250*np.rint(f/1250)
  for k,s in enumerate(starts):
   def total(i,m):
    h=(m-1)//2;xx=z[s+96*i-h:s+96*i+h+1]
    return xx@np.exp(-2j*np.pi*fr*np.arange(-h,h+1)/fs)
   y0=total(0,1);y1=total(1,5);y64=total(64,77);ref=np.angle(total(65,31))
   for j in pd.read_csv(here/'predictions.csv').query('set17').j:
    t=np.array([0,1,j,64]);obs=np.array([y0,y1,total(j,1),y64])
    M=32768; x=np.zeros(65,complex);x[t]=obs
    prof=abs(np.fft.fft(x,M)); ii=np.flatnonzero((prof>np.roll(prof,1))&(prof>=np.roll(prof,-1)))
    sel=ii[np.argsort(-prof[ii])[:8]]
    # vectorized golden-section refinement of distinct candidates
    a1=(sel-1)*2*np.pi/M;b=(sel+1)*2*np.pi/M;g=(np.sqrt(5)-1)/2
    def fun(x):return np.exp(-1j*x[:,None]*t)@obs
    for _ in range(36):
     left=b-g*(b-a1);right=a1+g*(b-a1)
     pick=abs(fun(left))>=abs(fun(right))
     a1,b=np.where(pick,a1,left),np.where(pick,right,b)
    m=(a1+b)/2;v=fun(m);i=abs(v).argmax();w=m[i]
    ll=2-2*np.cos(np.angle(v[i])+w*65-ref)
    o=q.loc[slot,k,j]
    rows.append([d.name,slot,k,j,abs(wrap(w-o.w)),abs(ll-o.loss)])
 return rows
if __name__=='__main__':
 allrows=[]
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(max_workers=int(os.environ.get('TSP_JOBS','3'))) as ex:
  for r in ex.map(check,sorted((here/'raw').glob('b??'))):allrows+=r
 a=pd.DataFrame(allrows,columns='block slot win j omegaError lossError'.split())
 a.to_csv('grid_check.csv',index=False)
 print(len(a),a.omegaError.max(),a.lossError.max())
 assert len(a)==960*17 and a.omegaError.max()<1e-5 and a.lossError.max()<1e-5


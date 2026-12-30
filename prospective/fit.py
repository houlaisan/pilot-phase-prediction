"""Methods frozen by plan.md. No RF access. Recompute both half-code and integer variants."""
from sweep import *
def verify_manifest():
 for name in ['manifest_first.json','manifest60.json']:
  cfg=json.loads((here/name).read_text())
  for f in ['plan.md','predictions.csv']:
   assert hashlib.sha256((here/f).read_bytes()).hexdigest()==cfg[f]
def fit(d):
    assert [x.name for x in sorted((here/'raw').glob('b??'))]==[f'b{i:02}'for i in range(6)]
    frames=list(blockdata(d))
    assert len(frames)==20
    rows=[]
    for slot,_,z in frames:
        local,lag=truth(z+.5+.5j)
        for label,x in [('center',z+.5+.5j),('raw',z)]:
            f=np.fft.fftfreq(8192,1/fs)[np.argmax(abs(np.fft.fft(x[:1024],8192)))]
            fr=1250*np.rint(f/1250)
            def sample(center,n):
                u=np.arange(-(n//2),n//2+1)
                return (x[starts[:,None]+96*center+u]*np.exp(-2j*np.pi*fr/fs*u)).sum(1)
            a=sample(0,1);b=sample(1,5);c=sample(64,77);ref=np.angle(sample(65,31))
            for j in range(2,64):
                y=np.column_stack([a,b,sample(j,1),c])
                phi,w,ratio=maximize(y,np.array([0,1,j,64]),8192,6)
                err=wrap(phi-ref);dw=wrap(w-2*np.pi*local/1250);alt=wrap(w-2*np.pi*lag/1250)
                for i in range(8):
                    rows.append([d.name,slot,i,j,label,f,fr,local[i],lag[i],w[i],dw[i],alt[i],ratio[i],err[i],2-2*np.cos(err[i])])
    out=pd.DataFrame(rows,columns='block slot win j variant f fr local lag w dw alt ratio err loss'.split())
    assert len(out)==19840 and np.isfinite(out.loss).all()
    out.to_csv(here/'results'/(d.name+'.csv'),index=False)
    return d.name
if __name__=='__main__':
    verify_manifest()
    (here/'results').mkdir(exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=int(os.environ.get('TSP_JOBS','3'))) as e:
        for name in e.map(fit,sorted((here/'raw').glob('b??'))):print('fit',name,flush=True)


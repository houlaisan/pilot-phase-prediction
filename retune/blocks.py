"""Fixed output sensitivity. Resample blocks, not single windows."""
from grid import *
def run():
 src=f.load(f.D/'input/events.csv')
 tab=[['n','batch','event','short','triple','gap','removed']]
 allrows=[['n','deleted','code','pooled','mean_of_rates','mean_gap']]
 ss=[['n','deleted','batch','count','short','triple','savings']]
 for n in (4,8,240):
  g=[r for r in src if r['group']=='H' and r['cohort']=='new'and int(r['n'])==n]
  assert len(g)==320
  a=np.array([[4*math.sin(math.radians(float(r[k]))/2)**2 for k in ['short','triple']]for r in g])
  b=np.array([int(r['batch'][-1]) for r in g])
  j=int(a[:,0].argmax())
  for i,r in enumerate(g):tab.append([n,b[i],r['event'],*a[i],a[i,0]-a[i,1],int(i==j)])
  for omit in [0,1]:
   u=[]
   for k in range(1,5):
    z=a[(b==k)&((np.arange(len(g))!=j)if omit else True)]
    x,y=z.sum(axis=0);u.append([x,y,len(z)])
    ss.append([n,omit,k,len(z),x,y,100*(1-y/x)])
   for ids in itertools.product(range(4),repeat=4):
    x,y,c=np.array(u)[list(ids)].T
    allrows.append([n,omit,''.join(str(i+1)for i in ids),100*(1-y.sum()/x.sum()),100*(1-np.mean(y/x)),np.mean((x-y)/c)])
   v=np.array([t[3:] for t in allrows[-256:]])
   print(n,omit,'pooled min,max,positive',v[:,0].min(),v[:,0].max(),sum(v[:,0]>0),'equal positive',sum(v[:,1]>0))
 assert len(allrows)==1537 and len(tab)==961 and len(ss)==25
 f.save('events',tab);f.save('rates',ss);f.save('blocks',allrows)
if __name__=='__main__':run()

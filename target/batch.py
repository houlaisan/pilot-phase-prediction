"""Influence of a single preidentified event and of simultaneous event removals."""
from posterior import *
def main():
 r=[x for x in load(D/'input/events.csv')if x['group']=='H'and x['n']=='4'and x['cohort']=='new']
 ids=sorted({x['batch'] for x in r})
 assert len(ids)==4 and len(r)==320
 X=np.array([[abs(1-np.exp(1j*np.deg2rad(float(x[k]))))**2 for k in ['short','triple']] for x in r])
 idx=np.array([x['batch'] for x in r]);j=np.argmax(X[:,0]);v=X[j]
 gap=X[:,0]-X[:,1]
 assert np.argmax(gap)==j and len(np.unique(gap))==len(gap)
 t=np.array([X[idx==g].sum(0)for g in ids])
 a=ids.index(idx[j]);tc=t.copy();tc[a]-=v
 w_star=(tc[a,1]-tc[a,0])/(v[0]-v[1])
 assert 0<w_star<1
 data=[['event_weight','savings_pooled','savings_equal','savings_batch3','abs_difference_batch3','largest_fraction']]
 for w in sorted([0.,1.e-4,w_star,.001,.01,.1,.25,.5,.75,1.]):
  u=tc.copy();u[a]+=w*v
  x,y=u.T
  data.append([w,100*(1-y.sum()/x.sum()),100*(1-y/x).mean(),100*(1-y[a]/x[a]),x[a]-y[a],w*v[0]/x.sum()])
 save('leverage',data)
 print('critical weight',w_star,'ordered event',idx[j],r[j]['event'],'total and removed',data[-1],data[1])
 # The worst deletion set of any size is a prefix of the sorted differences.
 o=np.argsort(-gap);base=math.fsum(gap)
 worst=[['k','newly_removed_batch','newly_removed_event','last_gap','remaining_sum','remaining_mean','strict_triple_win']]
 for k,i in enumerate(o[:-1],1):
  remain=math.fsum(gap[t] for t in o[k:])
  worst.append([k,idx[i],r[i]['event'],gap[i],remain,remain/(320-k),int(remain>0)])
 save('deletions',worst)
 switch=next(k for k in worst[1:] if not k[-1])
 print('first nonpositive after adversarial delete',switch,'previous',worst[switch[0]-1])
 # exhaustive combinations of at most two events and sign assignments at batch resolution
 pairs=base-gap[:,None]-gap[None,:]
 z=pairs[np.triu_indices(len(gap),1)]
 assert len(z)==51040 and abs(z.min()-worst[2][4])<1e-12
 test=(t[:,0]-t[:,1])/80
 stats=np.array(list(itertools.product([-1,1],repeat=4)))@test/4
 p=np.mean(abs(stats)>=abs(test.mean())-1e-14)
 assert p==.125
 print('pairs',len(z),int(sum(z<=0)),'min',z.min(),'sign flips',p)
 save('summary',[['total','largest','residual','n_to_reverse','deleted_two_min_gap','sign_flip_p','batch3_weight'],[base,gap[j],worst[1][4],switch[0],z.min(),p,w_star]])
if __name__=='__main__':main()

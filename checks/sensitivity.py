from paper40_verify import here,src,read,wrap, np,pd
deg=180/np.pi
def metric(e):
    a=wrap(e)
    return [np.mean(a*a)**.5*deg,np.quantile(abs(a),.95)*deg, np.mean(2-2*np.cos(a)), np.mean(abs(a)>np.pi/8)]
def line(z):
    a=np.unwrap(np.angle(z),axis=-1)
    t=np.arange(z.shape[-1]);t=t-t.mean()
    return (a*t).sum(axis=-1)/(t*t).sum(),a.mean(axis=-1)
def trial(z,kind,L=4,step=120):
 # time coordinate of point j equals j+1/2. reference pilot centered at base.
 ev=np.arange(10)*6000+2400
 trs=kind=='TRS'
 if kind=='A':base=260+np.arange(0,len(z)-280-step*9+1,step*9+40)
 elif trs:base=np.arange(260,len(z)-100,360)
 else:base=ev+2400
 hist=-2460 if kind in ('H','S') else -20
 rate,_=line(z[base[:,None]+hist+np.arange(-L,0)])
 def obs(t,n):
  off=t+np.arange(-n//2,n//2)
  return np.angle((z[base[:,None]+off]*np.exp(-1j*rate[:,None]*(off+.5))).mean(axis=1))
 target=87 if trs else step*9
 tgt=obs(target,4 if trs else 24)
 e={};cross={}
 def fit(tag,points):
  # unwrap around the last close pair, then GLS with observation length weights
  ts,w=np.array(points).T
  last=obs(*points[-1]);sl=wrap(last-obs(*points[-2]))/(ts[-1]-ts[-2])
  P=np.array([last+sl*(t-ts[-1]) for t in ts])
  Y=P+wrap(np.stack([obs(t,n) for t,n in points])-P)
  X=np.stack((np.ones_like(ts),ts/target),1)
  coef=np.array([1,1])@np.linalg.solve(X.T@(w[:,None]*X),X.T*w)
  e[tag]=wrap(coef@Y-tgt)
 if trs:
  for tag,pts in [('end',[(0,4),(77,4)]),('last',[(60,4),(77,4)]),('three',[(0,2),(60,2),(77,4)]),('four',[(0,2),(17,2),(60,2),(77,2)]),('four_full',[(0,4),(17,4),(60,4),(77,4)])]:fit(tag,pts)
  return e,cross
 a=np.unwrap(np.angle(z))
 def lifted(t,n):
  ix=t+np.arange(-n//2,n//2)
  x=a[base[:,None]+ix]-(ix+.5)*rate[:,None]
  c=x.mean(1)
  return c+wrap(obs(t,n)-c)
 for d in range(1,9):
  n=max(2,2*round(16/(d+2)))
  u,v=(8-d)*step,8*step
  fit('two'+str(d),[(u,n),(v,32-n)])
  cross['two'+str(d)]=abs(lifted(v,32-n)-lifted(u,n))>np.pi
 for tag,ts,ns in [('three',[0,7,8],[4,6,22]),('four',[0,4,7,8],[4,4,4,20])]:
  T=np.array(ts,float);W=np.array(ns,float)
  P=np.stack([obs(t*step,n) for t,n in zip(ts,ns)],axis=1)
  X=np.stack((np.ones_like(T),T),axis=1)
  H=np.linalg.solve(X.T@(W[:,None]*X),X.T*W)
  Q=P[:,0,None,None]+(wrap(P[:,-1]-P[:,0])[:,None,None]+2*np.pi*np.arange(8)[None,:,None])*T/8
  Y=Q+wrap(P[:,None,:]-Q)
  B=Y@H.T
  err=((Y-B@X.T)**2*W).sum(axis=2)
  pick=(err+1e-8*abs(wrap(B[:,:,1]))).argmin(axis=1)
  e[tag]=wrap((B@np.array([1,9]))[np.arange(len(P)),pick]-tgt)
 for m in (2,3):
  fit(f'archive{m}',[(hist-L//2,L)]+([(0,4)] if m==3 else [])+[(7*step,6),(8*step,26 if m==2 else 22)])
 return e,cross
if __name__=='__main__':
 d=src;A=[read(d/f'ddc{i}.bin') for i in range(6)]
 H=[read(p) for p in sorted(d.glob('hop?.bin'))]
 stats=[];audit=[]
 for L in (4,8,240):
  for step in (120,60,240):
   T=[trial(z,'A',L,step) for z in A[:2]]
   best=min(range(1,9),key=lambda k:metric(np.concatenate([e['two'+str(k)] for e,_ in T]))[2])
   for group,records in [('A',A[2:]),('S',A[2:]),('H',H),('TRS',A[2:])]:
    if not records or (group!='A' and step!=120) or (group=='TRS' and L!=4):continue
    D=[trial(z,group,L,step) for z in records]
    tags=list(D[0][0]);selected='two'+str(best)
    for tag in tags:
     for ix,(e,c) in enumerate(D):
      audit.append(dict(group=group,block=ix+(0 if group=='H' else 2),history=L,step=step,method=tag,n=len(e[tag]),risk=metric(e[tag])[2],rms=metric(e[tag])[0]))
     errors=np.concatenate([e[tag] for e,c in D])
     rms,p95,risk,_=metric(errors)
     stats.append(dict(group=group,history=L,step=step,method=tag,n=len(errors),risk=risk,rms=rms,p95=p95,cross=sum(c[tag].sum() for e,c in D) if tag in D[0][1] else None,selected=tag==selected))
 pd.DataFrame(stats).to_csv(here/'sensitivity.csv',index=False)
 pd.DataFrame(audit).to_csv(here/'by_record.csv',index=False)

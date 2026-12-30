"""W=40, alpha=.15, rho=1000. Direct decoder check and sensitivity sweep."""
from wireless import *
def direct_check():
    r=np.random.default_rng(8964)
    n=250;v=r.normal(size=n)*1.5;e=r.normal(size=n);res=r.normal(size=n)
    risks=[]
    for u in omega:
        h=np.angle(np.exp(1j*(8*u+v)))
        candidates=(h[:,None]+tau*np.arange(-2,3))/8
        err=res+3*(u+v/8)
        score=np.where(abs(candidates)<=np.pi/3,np.cos(err[:,None]-3*candidates),-np.inf)
        x=candidates[np.arange(n),score.argmax(1)]
        risks.append((2-2*np.cos(e+x-u-v/8)).mean())
    assert np.allclose(bounded(v,e,res),[np.max(np.array(risks)[abs(omega)<=np.deg2rad(w)+1e-10]) for w in W])
def simulate(seed,n,K):
    rng=np.random.default_rng(seed)
    def cn():return (rng.normal(size=n)+1j*rng.normal(size=n))/np.sqrt(2)
    gain=1 if K<0 else abs(np.sqrt(10**(K/10))+cn())/np.sqrt(1+10**(K/10))
    z0,z8,z3=cn(),cn(),cn()
    path=np.vstack((np.zeros(n),np.cumsum(rng.normal(size=(9,n)),axis=0)))
    B=700;C=550;P=min(.18*C,12*np.log(C))
    a=np.angle(np.sqrt(.1*(C-P))*gain+z0)
    b=np.angle(np.sqrt(.9*(C-P))*gain+z8)
    c=np.angle(np.sqrt(P)*gain+z3)
    a2=np.angle(np.sqrt(B/6)*gain+z0);b2=np.angle(np.sqrt(B*5/6)*gain+z8)
    rows=[]
    for q in np.r_[0,np.logspace(-6,-2,17)]:
        phi=path*np.sqrt(q)
        future=phi[9]-phi[8];v=b-a+phi[8]
        tri=bounded(v,b+v/8-future,c-a+phi[3]-3*v/8)[20]
        v2=b2-a2+phi[8]-phi[4]
        pair=worst(v2,b2+v2/4-future,4)[20]
        rows.append([seed,n,K,q,pair,tri])
    return rows
if __name__=='__main__':
    direct_check()
    rows=[]
    for K in [-1,5,10]:
        for seed in range(6701,6709):rows.extend(simulate(seed,16384,K))
    t=pd.DataFrame(rows,columns='seed N K q pair4 triple'.split())
    t.to_csv(D/'noise_trials.csv',index=False)
    q=t.groupby(['K','q'])[['pair4','triple']].mean().reset_index()
    q['ratio']=q.triple/q.groupby('K').triple.transform('first')
    q.to_csv(D/'noise.csv',index=False)
    print(q[q.ratio>=4].groupby('K').first())
    print(q.groupby('K').tail(1))

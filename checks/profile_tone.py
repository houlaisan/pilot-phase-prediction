"""Exploratory receiver comparison. Complex samples are independent under the working ML model only."""
from paper40_verify import *
from scipy.special import ndtr
fs=120000.
def profile(y,t,df=2):
    # Each time is measured in seconds relative to target. Scan all local peaks.
    grid=np.arange(-500,501,df)
    a=abs(y@np.exp(-2j*np.pi*np.outer(t,grid)))**2
    rows,j=np.where((a>=np.roll(a,1,1))&(a>=np.roll(a,-1,1)) & (abs(grid)<500))
    x=grid[j].astype(float)
    z=y[rows]
    h=-2j*np.pi*t
    for _ in range(6):
        v=z*np.exp(x[:,None]*h)
        m=v.sum(1);u=(v*h).sum(1);w=(v*h**2).sum(1)
        x=np.clip(x-(u*m.conj()).real/((w*m.conj()).real+abs(u)**2),grid[j]-df,grid[j]+df)
    rows=np.r_[rows,np.repeat(np.arange(len(y)),2)]
    x=np.r_[x,np.tile([-500,500],len(y))]
    c=(y[rows]*np.exp(x[:,None]*h)).sum(1)
    scores=np.full(len(y),-1.)
    np.maximum.at(scores,rows,abs(c));best=np.zeros(len(y),int)
    ix=np.flatnonzero(abs(c)==scores[rows]);best[rows[ix]]=ix
    return np.angle(c[best]),x[best]
def record(g,j):
    H=g=='H';z=read(src/(f'hop{j}.bin' if H else f'ddc{j}.bin'))
    o=4800+6000*np.arange(10) if H else np.arange(260,len(z)-1100+1,1120)
    rate=line(z[o[:,None]+(-2460 if H else -20)+np.arange(-4,0)])
    def sample(t,n):
        u=120*t+np.arange(-n//2,n//2)
        return z[o[:,None]+u]*np.exp(-1j*(u+.5)*rate[:,None]),(u+.5-1080)/fs
    target=np.angle(sample(9,24)[0].mean(1))
    out=[]
    for name,sched in [('long',[(0,4),(8,28)]),('short',[(6,8),(8,24)]),('triple',[(0,4),(7,6),(8,22)]),('four',[(0,4),(4,4),(7,4),(8,20)])]:
        ys,ts=zip(*(sample(*v) for v in sched))
        y=np.hstack(ys);t=np.hstack(ts)
        assert len(t)==32
        ph,f=profile(y,t);ph2,f2=profile(y,t,1)
        assert np.max(abs(wrap(ph-ph2)))<1e-6
        for k,err in enumerate(wrap(ph-target)):
            out.append((g,j,k,name,np.rad2deg(err),2-2*np.cos(err),f[k],abs(f[k]-f2[k])))
    return out
if __name__=='__main__':
    a=pd.DataFrame([r for g in ['A','H'] for j in (range(2,6) if g=='A' else range(3)) for r in record(g,j)],columns=['group','block','window','method','error_deg','loss','Hz','grid_change_Hz'])
    a.to_csv(here/'profile.csv',index=False)
    print(a.groupby(['group','method']).agg(rms=('error_deg',lambda x:np.sqrt(np.mean(x*x))),loss=('loss','mean'),max_grid_change=('grid_change_Hz','max')))
    train=pd.concat([measures(read(src/f'ddc{i}.bin'),False,4) for i in [0,1]])
    rms=lambda x:np.sqrt(np.mean(x**2))
    tr=rms(train.frequency_error_Hz)
    print('Training RMS Hz',tr)
    table=[]
    for group,b in pd.read_csv(here/'paper40_replay.csv').query('n==4').groupby('group'):
        scale=rms(b.frequency_error_Hz)
        for d in [2,8]:
            row=pd.read_csv(here/'sensitivity.csv')
            row=row.query('group==@group and history==4 and step==120 and method==@method',local_dict={'group':group,'method':'two'+str(d)}).iloc[0]
            table.append((group,d,len(b),tr,scale,*[2*len(b)*ndtr(-500/(d*s)) for s in [tr,scale]],int(row.cross)))
    tab=pd.DataFrame(table,columns=['group','d','n','train_Hz','group_Hz','pred_train','pred_group','observed'])
    print(tab);tab.to_csv(here/'slips.csv',index=False)


"""Revision figures. Vector PDFs and inline PNGs; inputs are the accompanying tables."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import pandas as pd,numpy as np
D=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
 'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9.2,'axes.titleweight':'bold',
 'axes.linewidth':.7,'lines.linewidth':1.4,'xtick.labelsize':7.6,'ytick.labelsize':7.6,
 'legend.fontsize':7.4,'legend.frameon':False,'pdf.fonttype':42,'axes.axisbelow':True})
blue='#14597B';gold='#BC561B';green='#177765';gray='#465363'
def ax2(h=2.9):
    f,aa=plt.subplots(1,2,figsize=(7.22,h),layout='constrained')
    for a in aa:a.grid(axis='y',color='#d7dce0',lw=.45)
    return f,aa
def save(f,n):
    f.savefig(D/(n+'.pdf'),bbox_inches='tight',pad_inches=.04)
    f.savefig(D/(n+'.png'),dpi=190,bbox_inches='tight',pad_inches=.04)
    plt.close(f)
def sim():
    t=pd.read_csv(D/'switches.csv')
    f,(a,b)=ax2(3)
    u=t[(t.q==0)&(t.K==-1)]
    v=u[u.rho==100000]
    a.step(v.W,100*v.theory,where='post',c='k',lw=1.2,label='Asymptotic (integer grid)')
    for rho,c,m in [(100000,gray,'x'),(1000,blue,'o'),(200,gold,'^')]:
        v=u[u.rho==rho];z=v.crossing.to_numpy().copy()
        z[(v.crossings==0)&(v.gain0<=0)]=0
        a.plot(v.W,z*100,marker=m,ms=3.3,mfc='white',c=c,ls='none' if rho==100000 else '-',label=r'$\rho=$'+str(rho))
    a.set(xlabel='Frequency half-width W (deg/step)',ylabel='Break-even charge (%)',xlim=(19,56),ylim=(-1,31))
    a.set_title('(a)  AWGN, no phase diffusion',loc='left')
    a.legend(loc='upper left',ncol=2,handlelength=1.2,columnspacing=.8)
    v=pd.read_csv(D/'noise.csv')
    for K,c,m in [(-1,blue,'o'),(10,green,'s'),(5,gold,'^')]:
        u=v[(v.K==K)&(v.q>0)]
        b.semilogx(u.q,u.ratio,c=c,marker=m,ms=3.7,mfc='white',label='AWGN' if K<0 else f'Rician, K = {K} dB')
    b.axhline(4,c=gray,ls='--',lw=.9)
    b.text(1.3e-6,4.13,'Fourfold risk',color=gray,fontsize=7.5)
    b.set_title('(b)  Phase diffusion, W = 40°/step',loc='left')
    b.set(xlabel=r'Wiener variance (rad$^2$/step)',ylabel='Triple risk / zero-diffusion risk',ylim=(.6,8.6))
    b.legend(loc='upper left');save(f,'F7')
    f,(a,b)=ax2()
    x=pd.read_csv(D/'wireless.csv');v=x[(x.rho==1000)&(x.W==40)&(x.q==0)]
    for k,c in [(-1,blue),(10,green),(5,gold)]:
        u=v[v.K==k]
        a.plot(u.alpha*100,10*np.log10(u.pair/u.triple),c=c,label='AWGN' if k<0 else f'Rician, K = {k} dB')
    a.axhline(0,c='black',lw=.7)
    a.set(xlabel='Activation charge (%)',ylabel='Pair / triple risk (dB)')
    a.set_title('(a)  Triple relative to the best pair',loc='left')
    a.legend(loc='lower left')
    for key,txt,c in [('pair','Best pair',gray),('triple','Triple, bounded lifts',blue),('unrestricted','Triple, unrestricted lifts',gold)]:
        u=v[v.K==10]
        b.semilogy(u.alpha*100,u[key],c=c,label=txt)
    b.set(xlabel='Activation charge (%)',ylabel='Worst grid-point chord loss')
    b.set_title('(b)  Lift selection, Rician K = 10 dB',loc='left')
    b.legend(loc='upper left')
    save(f,'wireless_detail')
def real():
    f,(a,b)=ax2()
    r=pd.read_csv(D/'records.csv');r=r[r.cohort=='new']
    for j,(batch,v) in enumerate(r.groupby('batch')):
        a.scatter(np.arange(1,9)+j*8,v.gain,facecolor='white',edgecolor=blue,s=17)
        a.hlines(100*(1-v.ly.mean()/v.lx.mean()),j*8+.5,j*8+8.5,color=gold,lw=2)
        if j:a.axvline(j*8+.5,lw=.6,color='#cccccc')
    a.axhline(0,c=gray,ls='--',lw=.8)
    a.set_xticks([4.5,12.5,20.5,28.5],['1','2','3','4'])
    a.set(xlabel='Hardware initialization batch',ylabel='Loss reduction vs. trained pair (%)')
    a.set_title('(a)  Ten retunings per record',loc='left')
    a.plot([],[],marker='o',mfc='white',ms=4,ls='',c=blue,label='Record')
    a.plot([],[],c=gold,label='Pooled batch')
    a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,-.43))
    v=pd.read_csv(D/'history.csv');v=v[(v.cohort=='new')&(v.group=='H')]
    for key,label,c,m in [('pair','Long pair',gray,'o'),('short','Trained pair',green,'s'),('triple','Triple',blue,'^'),('pair_slope','Long pair + slope',gold,'x')]:
        b.semilogy(range(3),v[key],c=c,marker=m,label=label,ms=4)
    b.set_xticks(range(3),['4','8','240'])
    b.set(xlabel='Historical samples',ylabel='RMS discrepancy (deg)',ylim=(.3,60),xlim=(-.1,2.1))
    b.set_title('(b)  Retuning and retained information',loc='left')
    b.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,-.46),columnspacing=.7,handlelength=1.4)
    save(f,'retuning')
if __name__=='__main__':
    sim()
    if len(list((D/'data').glob('batch*')))==4:real()

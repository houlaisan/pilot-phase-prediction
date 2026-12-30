"""Generate all vector figures at final IEEE column widths."""
from paper40_verify import *
from phase40_parity7 import parity
from phase40_wrap import moment
from scipy.optimize import minimize_scalar
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
mpl.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':8,'axes.labelsize':8.5,'xtick.labelsize':7.8,'ytick.labelsize':7.8,'axes.linewidth':.5,'lines.linewidth':1.1,'lines.markersize':4,'legend.fontsize':7.3,'xtick.direction':'in','ytick.direction':'in','legend.frameon':False,'legend.handlelength':2.25,'legend.borderpad':.2,'pdf.fonttype':42,'axes.axisbelow':True,'grid.color':'.85','grid.linewidth':.4,'grid.linestyle':':'})
blue='#004b82'; red='#ad3e13'; grey='#30303a';green='#026a5b'
def fig(d=False,h=2.25):
    f,ax=plt.subplots(1,2 if d else 1,figsize=(7.05 if d else 3.45,h),layout='constrained')
    f.set_constrained_layout_pads(w_pad=.025,h_pad=.025,wspace=.04)
    for a in np.atleast_1d(ax):
        a.grid();a.tick_params(top=True,right=True)
    return f,ax
def save(f,k):
    f.savefig(here/f'F{k}.pdf');plt.close(f)
def guide():
    f,a=fig(h=2.17)
    x=np.arange(0,61,.01);d=np.array([max([1]+[j for j in range(2,9) if j*i<180]) for i in x])
    G=((1+2/d)/1.25)**2
    y=100*(G-1)/(3*G-2)
    a.step(x,y,where='post',color=blue,lw=1.35)
    for j in [7,6,5,4,3]:
        i=180/(j+1);z=y[np.argmax(x>=i)]
        a.plot(i,z,'o',c=blue,ms=3.6)
        a.plot(i,y[np.argmax(x>=i)-1],'o',c=blue,mfc='white',ms=3.6)
        a.text((i+180/j)/2,z+1.2,fr'$d={j}$',ha='center',size=7)
    a.axhline(15,color=grey,ls='--',lw=.8)
    a.text(18.5,15.7,r'$\alpha=0.15$',ha='left')
    a.text(42,7,'Three pilots',color=blue)
    a.text(26,24,'Two pilots',color=grey)
    a.set(xlim=(18,56),ylim=(-1,29),xlabel=r'Hard half-width $W$ (deg/step)',ylabel=r'Break-even charge $\alpha_*$ (%)')
    a.set_xticks([20,25,30,35,40,45,50,55]);save(f,1)
def count():
    f,(a,b)=fig(True,2.28)
    s=np.linspace(8.45,9.14,106);trip=parity(256)
    r=[]
    for t in s:
        g=.5/(5*np.deg2rad(t))**2
        r.append(minimize_scalar(lambda p:moment(p,700-p,.2,g),bounds=(56,350),method='bounded').fun)
    pd.DataFrame({'sigma':s,'wrapped':r,'parity':[trip(x) for x in s]}).to_csv(here/'paper40_countcurve.csv',index=False)
    a.axvspan(8.68,8.92,fc='.93',zorder=-1)
    a.plot(s,1e3*np.array(r),c=blue,label='Five-step pair (wrapped)')
    a.plot(s,[1e3*trip(t) for t in s],'--',c=red,label='Parity triple')
    a.plot(8.8236907,1.4484652,'o',mfc='white',c=grey)
    a.annotate(r'$8.824^\circ$',(8.82369,1.44846),(8.74,1.468),arrowprops={'arrowstyle':'->','lw':.6})
    a.legend(loc='lower right')
    a.set(xlim=(8.45,9.14),ylim=(1.412,1.497),xlabel=r'(a)  Residual standard deviation (deg/step)',ylabel=r'Chord risk ($\times 10^{-3}$)')
    a.set_xticks([8.5,8.6,8.68,8.8,8.92,9,9.1])
    df=pd.read_csv(here/'phase40_switch.csv')
    for B,ls in [(140,'-'),(700,'--')]:
        z=df[df.B==B]
        for k,label,m,c in [('simple','Additive','s',red),('wn','Wrapped','o',blue)]:
            b.semilogy(z.d,abs(z[k]-z.full),ls,marker=m,label=label+fr', $B={B}$',color=c,mfc='white')
    b.set(ylim=(7e-6,.6),xticks=range(3,9),xlabel=r'(b)  Longer spacing $d$ (steps)',ylabel=r'Crossing error (deg/step)')
    b.legend(ncol=2,columnspacing=1,loc='center',bbox_to_anchor=(.5,.57))
    save(f,2)
def support():
    f,a=fig(h=2.13)
    w=pd.read_csv(here/'paper40_ladder.csv')
    x=np.array(w.b,float)
    a.loglog(x,w.upper,'o-',c=blue,mfc='white',label='Constructive cost')
    a.loglog(x,w.restricted_lower,'x',c=red,label='Fixed-support dual')
    a.loglog(x,w.global_lower,'--',c=grey,label='All-support lower bound')
    a.legend(loc='upper left')
    a.set(xlabel=r'Alias order $b=1024a^7$',ylabel=r'Cost for three interior pilots',xticks=[1e3,1e8,1e13,1e18,1e23,1e28])
    save(f,3)
def stopping():
    f,a=fig(h=2.14)
    r=1/8;u=9/7;x=.07;P=.63;H=.48
    t=np.linspace(.04,.85,601);e=t*x;w=np.minimum(u,r*H/((1+r)*e))
    a.plot(t,r*r/e+(1+r)**2/P,c=blue,label='Finish with one pilot')
    a.plot(t,(1+r+r*w)**2/(e*w*w+H),'--',c=red,label='Reserve a third pilot')
    y=.0120392/x
    a.axvline(y,lw=.7,ls=':',c=grey)
    a.annotate(r'$\kappa_*/f_*=0.172$',(y,3.31),(.32,4.02),arrowprops={'arrowstyle':'->','lw':.6})
    a.legend(loc='upper right')
    a.set(xlim=(.035,.85),ylim=(2,5.5),xlabel=r'First concentration relative to its nominal value $\kappa/f_*$',ylabel=r'Conditional risk coefficient')
    save(f,4)
def rf():
    f,(a,b)=fig(True,2.34)
    ev=pd.read_csv(here/'paper40_events.csv')
    for i,(g,name,m,c) in enumerate([('A','No retuning','o',blue),('H','Retuning','^',red)]):
        z=ev[(ev.group==g)&((ev.block>=2)|(g=='H'))]
        a.plot(z.delta_hz,z.phase_deg,m,c=c,mfc='white',mew=.8,ms=4.3,label=f'{name} ({len(z)})')
    a.legend(loc='upper center',ncol=2,columnspacing=.6,handletextpad=.1)
    a.set(xlabel='(a)  Frequency difference (Hz)',ylabel='Phase discrepancy (deg)',ylim=(-180,210),yticks=np.arange(-180,181,60))
    z=pd.read_csv(here/'paper40_replay.csv').query("group=='H' and n==4")
    for i,(k,l,m,c) in enumerate([('short','Short pair','o',grey),('triple','Triple','s',red),('pair_slope','Long pair + slope','^',blue)]):
        b.plot(z.block*10+z.event+1+.18*(i-1),abs(z[k]),m,color=c,mfc='white',ms=3.65,mew=.8,label=l)
    for j in [10.5,20.5]:b.axvline(j,c='.4',ls='--',lw=.6)
    b.set(xticks=[1,5,10,15,20,25,30],xlim=(0,31),ylim=(0,max(abs(z.short).max(),abs(z.triple).max(),abs(z.pair_slope).max())*1.22),xlabel='(b)  Retuning event in acquisition order',ylabel='Absolute prediction error (deg)')
    b.legend(loc='upper center',ncol=3,handlelength=.8,columnspacing=.7,handletextpad=.25)
    save(f,5)
if __name__=='__main__':guide();count();support();stopping();rf()



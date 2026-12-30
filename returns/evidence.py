"""Supplementary hardware figures."""
from plots import *
def tail():
    q=pd.read_csv(D/'tail_events.csv');q=q[q.cohort=='new']
    f,(a,b)=ax2(2.82)
    a.axvspan(-250,250,color='#eef4f6')
    for x in [-250,250]:a.axvline(x,color=gray,ls=':',lw=1)
    a.scatter(q.frequency_error_Hz,abs(q.short),s=9,c=gold,alpha=.65,label='Trained pair')
    a.scatter(q.frequency_error_Hz,abs(q.triple),s=9,c=blue,marker='x',linewidths=.75,label='Triple')
    a.set(yscale='log',xlabel='Retrospective frequency error (Hz)',ylabel='Absolute discrepancy (deg)',ylim=(.001,420),xlim=(-285,285))
    a.set_xticks([-250,-125,0,125,250]);a.legend(loc='upper center',ncol=2)
    a.set_title('(a)  Half-turn boundary at 2 ms',loc='left')
    for k,c,ls,label in [('short',gold,'-','Trained pair'),('triple',blue,'-','Triple'),('pair_slope',green,'--','Long pair + slope')]:
        val=np.sort(abs(q[k]))
        b.step(val,np.arange(len(val),0,-1)/len(val),where='pre',color=c,ls=ls,label=label)
    b.set(xscale='log',yscale='log',xlabel='Absolute discrepancy (deg)',ylabel='Fraction at or above threshold',xlim=(.05,250),ylim=(.002,1.3))
    b.legend(loc='upper right')
    b.set_title('(b)  Empirical tail over retunings',loc='left')
    save(f,'tail')
def horizon():
    t=pd.read_csv(D/'horizon_events.csv')
    x=t[(t.d==2)&(t.turns!=0)]
    assert len(x)==8
    f,(a,b)=ax2(2.72)
    a.plot(x.h,abs(x.error),color=gold,marker='o',label='Principal phase')
    a.plot(x.h,abs(x.lifted_error),color=blue,marker='x',ls='--',label='Dense lift (diagnostic)')
    a.set(xticks=range(1,9),yticks=[0,45,90,135,180],ylim=(-10,220),xlabel='Prediction horizon h (ms)',ylabel='Absolute discrepancy (deg)')
    a.legend(ncol=2,loc='upper center',columnspacing=.5,handlelength=1.3)
    a.set_title('(a)  One 2 ms pair, same two observations',loc='left')
    s=pd.read_csv(D/'horizon.csv');s=s[s.d==8]
    b.plot(s.h,s.rms,c=gold,marker='o',label='Principal phase')
    b.plot(s.h,s.dense_rms,c=blue,ls='--',marker='x',label='Dense lift (diagnostic)')
    b.set(xticks=range(1,9),ylim=(-5,145),xlabel='Prediction horizon h (ms)',ylabel='RMS discrepancy (deg)')
    b.legend(ncol=2,loc='upper center',columnspacing=.5,handlelength=1.3)
    b.set_title('(b)  8 ms pair, all 320 retuning events',loc='left')
    save(f,'horizon')
def sweep():
    t=pd.read_csv(D/'levels.csv')
    f,(a,b)=ax2(2.85)
    for ax,n,lab in [(a,4,'(a)  Four historical samples'),(b,240,'(b)  240 historical samples')]:
        for k,txt,c,m in [('adjacent','Adjacent pair',gray,'o'),('short','Trained pair',green,'s'),('triple','Triple',blue,'^'),('pair_slope','Long pair + slope',gold,'x')]:
            u=t[(t.history==n)&(t.method==k)].sort_values('tone_dB')
            ax.semilogy(u.tone_dB,u.rms,c=c,marker=m,ms=4,label=txt)
        ax.set(xlabel='Tone-to-residual ratio (dB)',ylabel='RMS discrepancy (deg)',ylim=(.3,200))
        ax.set_title(lab,loc='left')
        ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,-.45),columnspacing=.7,handlelength=1.4)
    save(f,'levels')
if __name__=='__main__':
    tail();horizon()
    if (D/'levels.csv').exists():sweep()

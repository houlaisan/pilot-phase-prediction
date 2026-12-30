"""Portable rendering of the two IQ panels. Replace photos with the wiring diagram."""
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator

def plot(root):
    trace = pd.read_csv(root/'trace.csv')
    tab = pd.read_csv(root/'anchors.csv')
    stats = pd.read_csv(root/'summary.csv').query("d==8")
    plt.rcParams.update({'font.size':8, 'font.family':'DejaVu Serif',
                         'axes.linewidth':.6,'xtick.major.size':2.5,
                         'ytick.major.size':2.5,'pdf.fonttype':42})
    blue,red,ink='#0067a3','#ce4817','#152732'
    fig,(a,b,c)=plt.subplots(1,3,figsize=(7.16,2.44),
                              gridspec_kw={'width_ratios':[.62,1,1]})
    fig.subplots_adjust(left=.02,right=.985,top=.84,bottom=.27,wspace=.42)
    a.set_axis_off()
    for i,(name,sub) in enumerate([('ZU15 TX1','3500.96 MHz'),('30 dB','Fixed pad'),('SC706 RX1','120 kS/s')]):
        y=.92-i*.406
        a.text(.5,y,name,ha='center',va='center',color=ink,weight='bold',fontsize=9)
        a.text(.5,y-.095,sub,ha='center',va='center',color=ink)
        if i<2:
            a.annotate('',(.5,y-.34),(.5,y-.15),arrowprops={'arrowstyle':'-|>','color':blue,'lw':1})
    b.axvspan(8,10.14,color='#f1f5f7',zorder=-3)
    b.axvline(8,color='gray',ls=':',lw=.7)
    # Split at the branch cut. No connecting segment across +/-180 degrees.
    cuts=np.flatnonzero(abs(np.diff(trace.iq_phase_deg))>180)+1
    for i,idx in enumerate(np.split(np.arange(len(trace)),cuts)):
        b.plot(trace.t_ms[idx],trace.iq_phase_deg[idx],color=blue,lw=1,
               label='I/Q phase' if not i else None)
    slope=tab.fit.iloc[1]/2
    cut=6+180/slope
    b.plot([6,cut,np.nan,cut,10],[0,180,np.nan,-180,tab.fit.iloc[-1]],'--',lw=1.15,color=red,label='Two-pilot fit')
    b.scatter(tab.t_ms[:2],tab.observed[:2],s=12,color=ink,zorder=5)
    b.scatter(tab.t_ms[2:],tab.observed[2:],s=14,edgecolors=blue,facecolors='white',zorder=5)
    b.scatter(tab.t_ms[2:],tab.fit[2:],s=5,color=red,zorder=6)
    b.annotate('',(9,tab.observed.iloc[2]-5),(9,tab.fit.iloc[2]+5),arrowprops={'arrowstyle':'<->','lw':.65})
    b.text(9,-5,f'{tab.abs_error.iloc[2]:.2f}°',ha='center',va='center',bbox={'facecolor':'#f1f5f7','edgecolor':'none','pad':.4})
    b.annotate(f'{tab.abs_error.iloc[3]:.2f}°',(10,-1),(9.65,110),ha='center',arrowprops={'arrowstyle':'-','lw':.6})
    b.set(xlim=(5.86,10.14),ylim=(-196,196),ylabel='Wrapped phase (°)',xlabel='Time (ms)',xticks=range(6,11))
    b.yaxis.set_major_locator(MultipleLocator(90))
    c.plot(stats.h,stats.rms,'o-',ms=3.6,color=red,lw=1,label='Principal')
    c.plot(stats.h,stats.offline,'s-',ms=3.4,color=blue,lw=1,mfc='white',label='Offline lift')
    c.text(4,stats.rms.iloc[3]+7,f'{stats.rms.iloc[3]:.2f}°',color=red,ha='center',bbox={'fc':'white','ec':'none','pad':.25})
    c.annotate(f'{stats.rms.iloc[7]:.2f}°',(7.95,5),(5.85,22),ha='center',arrowprops={'arrowstyle':'-','lw':.65})
    c.set(xticks=range(1,9),xlim=(.7,8.3),ylim=(-6,133),ylabel='RMS phase error (°)',xlabel='Prediction horizon (ms)')
    c.yaxis.set_major_locator(MultipleLocator(30))
    for ax in [b,c]:
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.35,color='#cdd6db')
        ax.legend(loc='lower center',bbox_to_anchor=(.5,1.005),ncol=2,frameon=False,fontsize=7.4,handlelength=1.35,handletextpad=.35,columnspacing=.75)
    for ax,label in zip([a,b,c],['(a) Conducted link','(b) One slip, d = 2 ms','(c) 320 returns, d = 8 ms']):
        ax.text(.5,-.39,label,ha='center',va='center',transform=ax.transAxes)
    fig.savefig(root/'Figure_03.pdf',metadata={'CreationDate':None})
    plt.close(fig)

if __name__=='__main__':
    plot(Path.cwd())

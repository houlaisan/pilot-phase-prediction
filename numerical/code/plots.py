"""Figure 2. Panel (a) uses original certified support enumeration; (b) reads conservative enclosures."""
from pathlib import Path
import numpy as np,pandas as pd
d=Path(__file__).resolve().parent
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from flint import arb,ctx

ctx.prec=140

plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'xtick.direction':'out','ytick.direction':'out','font.size':8,'pdf.fonttype':42})

blue='#005D8B';red='#B8410D';black='#192C39'

a=pd.read_csv(d/'supports.csv')
fig,(ax,bx,cx)=plt.subplots(1,3,figsize=(7.04,1.91),gridspec_kw={'width_ratios':[.92,1,1.16]})

fig.subplots_adjust(.068,.232,.982,.845,.37)

ax.set_title('(a)  Interior cost',loc='left',fontsize=8.6,pad=7)

ax.scatter(a.weight,a.cost,s=6,c='#889DAA',edgecolors='none')

for j,m,color,label,offset in [(8,'s',blue,'(1, 8)',(-9,10)),(14,'D',red,'(1, 14)',(15,0))]:

    row=a.query('i==1 and j==@j').iloc[0]

    ax.scatter([row.weight],[row.cost],color=color,marker=m,s=22,zorder=4)

    ax.annotate(label,(row.weight,row.cost),xytext=offset,textcoords='offset points',color=color,fontsize=7.6,weight='bold',va='center',bbox=dict(facecolor='white',boxstyle='round,pad=.1',edgecolor='none'))

ax.set(xscale='log',yscale='log',xlabel=r'Interior weight $Y$',ylabel=r'Cost $c^\mathsf{T}y$')

ax.set_xlim(7,200);ax.set_ylim(.9,185)

for b in (ax,bx,cx):b.tick_params(labelsize=7.0,pad=2);b.grid(which='major',linewidth=.38,c='#d1dbe0');b.set_axisbelow(True)

bx.set_title('(b)  Excess ratio',loc='left',fontsize=8.6,pad=7)
bx.axhline(1,c=red,lw=1.1,ls='--',zorder=0)
for i,t in enumerate(pd.read_csv(d/'finite12.csv').itertuples()):
    lo,hi=t.outer_low,t.outer_high
    assert 0<lo<hi and (lo>1 if i==0 else hi<1)

    bx.vlines(i,lo,hi,color=blue,lw=1.55)
    bx.hlines([lo,hi],i-.09,i+.09,color=blue,lw=1.45)
    for y,dy,va in ((hi,.011,'bottom'),(lo,-.011,'top')):
        # Keep the two inner labels clear of the unit reference line.
        if (i==0 and y==lo) or (i==1 and y==hi):
            bx.text(i+.13,y,f'{y:.3f}',ha='left',va='bottom' if i==0 else 'top',fontsize=6.8,color=blue)
        else:
            bx.text(i,y+dy,f'{y:.3f}',ha='center',va=va,fontsize=6.8,color=blue)
bx.set(xlabel=r'Signal budget $P$',xlim=(-.49,3.47),ylim=(.745,1.20),yticks=[.8,.9,1,1.1,1.2])
bx.set_xticks(range(4),['420','900','4200','42000'])


cx.set_title('(c)  Placement and energy',loc='left',fontsize=8.6,pad=7)
q=pd.read_csv(d/'continuous.csv')
cx.axhline(0,color='#7c8790',lw=.6,zorder=0)
for h,color,mark in [(2,blue,'o'),(10,red,'s')]:
 for name,ln,tag in [('tuned','-','fit'),('full_power','--','fix')]:
  g=q[(q.h==h)&(q.design==name)].sort_values('P')
  cx.plot(np.arange(5),g.pct,color=color,marker=mark,markersize=3.4,markerfacecolor='white' if tag=='fix' else color,ls=ln,lw=1.05,label=f'{tag}, $h$={h}')
cx.set(ylim=(-12,71),xlim=(-.15,4.24));cx.set_yticks([-10,0,20,40,60])
cx.set_xticks(range(5),['240','480','960','1920','3840'])
cx.set_xlabel('Signal budget $P$',labelpad=3);cx.set_ylabel('Saving (%)',labelpad=.4)
cx.legend(loc='upper right',fontsize=6.8,handlelength=2,handletextpad=.35,borderaxespad=.1,frameon=False,labelspacing=.16)
def save(fig,name):
 fig.savefig(d/(name+'.pdf'),metadata={'CreationDate':None});plt.close(fig)
save(fig,'Bridge')

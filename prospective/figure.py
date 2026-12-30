"""Plot all six paired contributions and their zero-vote denominators."""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
mpl.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#889ca4','axes.labelcolor':'#203543','text.color':'#172e3a','xtick.color':'#395469','ytick.color':'#395469','pdf.fonttype':42})
here=Path(__file__).resolve().parent
g=pd.read_csv(here/'reload_votes.csv')
q=pd.read_csv(here/'inference.csv').query("tag=='center'").iloc[0]
d=pd.read_csv(here/'layout_hits.csv').query("set17==True").sort_values('j')
fig,(a,b)=plt.subplots(1,2,figsize=(10.8,4.35),gridspec_kw={'width_ratios':[1.28,1]})
fig.subplots_adjust(left=.076,right=.98,top=.705,bottom=.26,wspace=.25)
fig.text(.024,.916,'Where the two branch predictions disagree',weight='bold',fontsize=14)
fig.text(.024,.843,'17 layouts   /   960 paired IQ windows   /   6 reloads   /   65 dB TX attenuation',color='#3e5668',size=10)
c1='#165d91';c2='#ba4819';c3='#91a8b1'
for ax in (a,b):
 ax.grid(axis='y',lw=.7,color='#e0e6e9')
 ax.set_axisbelow(True);ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
a.set_title('A   Off-peak estimates by layout',loc='left',weight='bold',fontsize=10,pad=10)
xp=np.arange(len(d))
a.bar(xp,d.refit,.72,color=c1,label='Refit')
a.bar(xp,d.fixed,.72,bottom=d.refit,color=c2,label='Fixed endpoints')
assert (d.off>=d.refit+d.fixed).all()
a.bar(xp,d.off-d.refit-d.fixed,.72,bottom=d.refit+d.fixed,color=c3,label='Neither')
a.set_xticks(xp,d.j,fontsize=8)
a.set_ylabel('Off-peak estimates');a.set_xlabel('Interior location j')
a.set_ylim(0,max(2,d.off.max()*1.17))
b.set_title('B   One vote per IQ window',loc='left',weight='bold',fontsize=10,pad=10)
r=np.arange(6)
b.bar(r-.19,g.positive,.37,color=c1);b.bar(r+.19,g.negative,.37,color=c2)
b.set_xticks(r,[str(i+1) for i in r]);b.set_xlabel('Reload  (160 windows each)');b.set_ylabel('Wins')
b.set_ylim(0,max(2,np.max(g.positive+g.negative)*1.2))
fig.legend(*a.get_legend_handles_labels(),loc='lower left',ncol=3,frameon=False,bbox_to_anchor=(.017,.063),columnspacing=1.4,handlelength=1.3)
fig.text(.98,.105,f'Window votes: {int(q.plus)} refit, {int(q.minus)} fixed, {int(q.tie)} tied or no event',ha='right',weight='bold')
fig.text(.025,.029,'Multiple layouts can share the same error. The paired test uses reload totals. Reload 1 had no usable post-run quiet control.',fontsize=8.5,color='#415969')
for ext in ['png','pdf']:fig.savefig(here/('vote.'+ext),dpi=200)


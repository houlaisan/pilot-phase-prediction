"""Predeclared rule: each IQ window contributes -1, 0 or 1; the six reload totals are flipped as a unit."""
from sweep import *
from scipy.stats import spearmanr
pred=pd.read_csv(here/'predictions.csv').set_index('j')
assert pred[pred.set17].index.tolist()==[9,10,11,12,14,18,19,27,28,37,40,46,52,53,54,55,56]
q=pd.read_csv(here/'interference.csv').query("kind=='signal'")[['block','slot','span','nBurst','passed','toneRatio']]
assert len(q)==120
x=pd.concat([pd.read_csv(f)for f in sorted((here/'results').glob('b??.csv'))],ignore_index=True)
assert len(x)==2*62*960 and not x.duplicated(['block','slot','win','j','variant']).any()
x=x.merge(q,on=['block','slot'],validate='m:1').join(pred,on='j',validate='m:1')
keys=['block','slot','win']
agg=[];allstats=[];rank=[];tables=[];checks=[]
def calc(g,diff='dw',exact=False):
 t=g.copy()
 t['off']=t[diff].abs()>.05
 t['refit']=t.off&((t[diff].abs()-(t.peak_rad if exact else np.pi*t.k/32)).abs()<=.025)
 t['fixed']=t.off&((t[diff].abs()-np.pi*t.kd/32).abs()<=.025)
 return t
def summarize(t,tag,save=False):
 if t.empty:return
 v=t[t.set17].groupby(keys)[['off','refit','fixed']].sum().reset_index()
 v['vote']=np.sign(v.refit-v.fixed)
 b=v.groupby('block').vote.sum()
 signs=np.array(list(itertools.product((-1,1),repeat=len(b))))
 p=np.mean(abs(signs@b.values)>=abs(b.sum()))
 events=t[t.set17&t.off]
 agg.append(dict(tag=tag,n=len(v),event_count=v.off.sum(),event_windows=(v.off>0).sum(),event_frames=len(events[['block','slot']].drop_duplicates()),refit=v.refit.sum(),fixed=v.fixed.sum(),plus=(v.vote>0).sum(),minus=(v.vote<0).sum(),tie=(v.vote==0).sum(),empty=(v.off==0).sum(),net=b.sum(),blocknet=' '.join(map(str,b.tolist())),p=p,allEvents=t.off.sum(),allRefit=t.refit.sum(),allFixed=t.fixed.sum()))
 if save:
  v.to_csv(here/'window_votes.csv',index=False)
  events.to_csv(here/'disagreement_events.csv',index=False)
  v['positive']=v.vote>0;v['negative']=v.vote<0;v['exposed']=v.off>0
  v.groupby('block')[['off','refit','fixed','exposed','positive','negative','vote']].sum().to_csv(here/'reload_votes.csv')
  t.groupby('j')[['off','refit','fixed']].sum().join(pred).to_csv(here/'layout_hits.csv')
 for ix,sg in [(0,t)]:
  h=sg.groupby('j').loss.mean();rho=spearmanr(pred.total,h).statistic;old=spearmanr(pred.height,h).statistic
  rank.append(dict(tag=tag,n=len(v),total=rho,height=old,delta=rho-old))
  u=sg[sg.j.isin([6,8,14])].pivot(index=keys,columns='j',values='loss')
  sel=u[14].idxmax()
  w=u.drop(sel)
  vs=u.groupby(level=0).mean()
  checks.append(dict(tag=tag,**{f'L{i}':u[i].mean() for i in [6,8,14]},delta14_8=(u[14]-u[8]).mean(),peakShare=u[14].max()/u[14].sum(),peakID=str((sel[0],int(sel[1]),int(sel[2]))),dropDelta=(w[14]-w[8]).mean(),n14wins=int((vs[14]<vs[8]).sum())))
  if save:
   vs.to_csv(here/'risk_6_8_14.csv')
   sg.groupby('j').loss.mean().to_csv(here/'risk_all.csv')
for v in ('center','raw'):
 g=x[x.variant==v]
 t=calc(g)
 summarize(t,v,save=v=='center')
 summarize(calc(g,exact=True),v+'_continuous')
 summarize(calc(g,'alt'),v+'_lag')
 summarize(t[t.passed],v+'_strict')
 summarize(t[t.span<3],v+'_RMS')
 summarize(t[t.nBurst==0],v+'_noBurst')
 summarize(t[(t.nBurst==0)&(t.span<3)&t.passed],v+'_allQC')
 if v=='center':
  for b in sorted(t.block.unique()):summarize(t[t.block!=b],'omit'+b)
  t[t.off].to_csv(here/'offpeak.csv',index=False)
a=pd.DataFrame(agg);a.to_csv(here/'inference.csv',index=False)
pd.DataFrame(rank).to_csv(here/'ranking.csv',index=False)
pd.DataFrame(checks).to_csv(here/'influence.csv',index=False)
print(a.iloc[:8].to_string(index=False))
print(pd.read_csv(here/'reload_votes.csv').to_string(index=False))
print(pd.DataFrame(checks).iloc[:2].to_string(index=False))
print(pd.DataFrame(rank).iloc[:2].to_string(index=False))


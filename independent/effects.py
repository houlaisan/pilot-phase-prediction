"""Second calculation from event and seed rows. Run after verify.py."""
from pathlib import Path
import csv,sys,math,itertools,statistics as st
from scipy.stats import t, wilcoxon
from mpmath import iv
assert __debug__
iv.dps=50
P=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else P.parent/'result'
def read(k):
 with (D/(k+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(k,ar):
 with (P/(k+'.csv')).open('w',newline='',encoding='utf-8-sig')as f:csv.writer(f).writerows(ar)
def loss(z):return 2-2*math.cos(math.radians(float(z)))
raw=read('input/events')
v=[(s['batch'],s['record'],s['event'],loss(s['short']),loss(s['triple']))for s in raw if (s['group'],s['cohort'],s['n'])==('H','new','4')]
b=sorted(set(r[0]for r in v))
assert len(v)==320==len(set(r[:3]for r in v)) and len(b)==4 and all(sum(x[0]==k for x in v)==80 for k in b)
def measure(u,cap=4.):
 xp=[min(r[-2],cap)for r in u];yp=[min(r[-1],cap)for r in u]
 return st.mean(xp)-st.mean(yp),100*(1-sum(yp)/sum(xp))
zs=[measure([r for r in v if r[0]==k])[0]for k in b]
ranked=sorted(zs,key=abs);sr=sum(math.copysign(i+1,z)for i,z in enumerate(ranked))
test=[abs(sum((i+1)*sg for i,sg in enumerate(s)))>=abs(sr)for s in itertools.product([-1,1],repeat=4)]
assert st.mean(test)==.125 and sum(r[-2]>r[-1]for r in v)==179
# Historical RMS, predictive count and sensitivity to batch concentration.
def rms(k,n):
 z=[float(x[k])for x in raw if (x['group'],x['cohort'],x['n'])==('H','original',str(n))]
 assert len(z)==30
 return math.sqrt(st.mean(x*x for x in z))
hist=[['measure','value','display','units']]
def check(name,x,display,units):
 assert round(x,len(display.split('.')[1]))==float(display),(name,x,display)
 hist.append([name,x,display,units])
check('pair240',rms('pair',240),'0.436','deg')
check('pairSlope4',rms('pair_slope',4),'0.435','deg')
check('slips_d2',320*math.erfc(250/(78.34*math.sqrt(2))),'0.45','per 320')
check('median',st.median(x[3]-x[4] for x in v),'0.0000127','chord')
check('batch3share',100*zs[2]/sum(zs),'99.71','percent')
check('max_pair_share',100*max(x[3] for x in v)/sum(x[3] for x in v),'98.20','percent')
check('diff',st.mean(zs),'0.01253','chord')
check('SD',st.stdev(zs),'0.02496','chord')
check('lo',st.mean(zs)-t.ppf(.975,3)*st.stdev(zs)/2,'-0.0272','chord')
check('hi',st.mean(zs)+t.ppf(.975,3)*st.stdev(zs)/2,'0.0523','chord')
write('cohort',hist)
print('four batches',zs,st.mean(zs),st.stdev(zs),st.mean(test))
top=max(v,key=lambda t:t[-2])
a=[['cap','omit','events','pair_minus_triple','saving_percent']]
cached_caps=read('caps')
for cap in [4.,1.,.1,.01,.001]:
 z=measure(v,cap);base=next(r for r in cached_caps if r['series']=='new' and int(r['n'])==4 and float(r['cap'])==cap)
 assert abs(float(base['saving'])-z[1])<1e-7 and abs(float(base['delta'])-z[0])<1e-12
 for name,sub in [('none',v),('max_pair',[r for r in v if r!=top])]+[(q,[r for r in v if r[0]!=q])for q in b]:
  a.append([cap,name,len(sub),*measure(sub,cap)])
print('sensitivities',a[1:3],a[19:21]);write('sensitivity',a)
out=[['batch','record','event','pair','triple','leave_one_return_saving','maximum_pair']]
for r in v:out.append([*r,measure([k for k in v if k!=r])[1],int(r==top)])
write('event_deletions',out)
g=read('input/horizon_events')
assert all((int(r['h'])*int(r['turns'])%int(r['d'])!=0)==(r['changes_target']=='True')for r in g)
sub=[r for r in g if r['d']=='8'and r['h']=='4']
assert (len(sub),sum(int(r['turns'])!=0 for r in sub),sum(r['changes_target']=='True'for r in sub))==(320,134,125)
print('modular check',len(g),'rows')
res=read('paired_paths');summary=read('mc')
pp=[['h','design','stage','n','mean_delta','sd','lo95','hi95','wins','wilcoxon','min_jack','max_jack','holm_p']]
for r in summary:
 data=[x for x in res if x['h']==r['h']]
 # The split optimal at site 11 has the larger interior power for both tested horizons.
 l,m=sorted(set(float(x['q'])for x in data))
 a,b={'tuned':(m,l),'full':(m,m),'target':(l,l),'exchange':(l,m)}[r['design']]
 def sample(j,q):return {int(x['seed']):float(x[r['stage']])for x in data if int(x['m'])==j and float(x['q'])==q}
 u,v=sample(11,a),sample(10,b)
 assert set(u)==set(v)==set(range(124001,124033))
 z=[u[i]-v[i]for i in sorted(u)]
 mu=st.mean(z);s=st.stdev(z);w=s*t.ppf(.975,31)/math.sqrt(32)
 pv=wilcoxon(z,method='exact').pvalue
 jack=[(sum(z)-v)/31 for v in z]
 expected=[float(r[k])for k in ['mean','sd','lo','hi','wins','p']]
 vals=[mu,s,mu-w,mu+w,sum(v>0 for v in z),pv]
 assert max(abs(i-j)for i,j in zip(vals,expected))<1e-12
 pp.append([r['h'],r['design'],r['stage'],32,*vals,min(jack),max(jack)])
adj=0.
for i,row in enumerate(sorted(pp[1:],key=lambda z:z[9])):
 adj=max(adj,min(1.,(16-i)*row[9]));row.append(adj)
assert len(pp)==17 and all(r[-2]*r[-3]>0 for r in pp[1:])
print('paired rows',len(pp)-1,'largest Holm',adj);write('paired_recheck',pp)
def ball(s):
 x,e=s.strip('[]').split(' +/- ');return iv.mpf(x)+iv.mpf([-1,1])*iv.mpf(e)
tab=[['budget','lower_percent','upper_percent','direction_true_minus_expansion']]
for r in read('finite12'):
 p=int(r['P']);E=ball(r['E']);a=100*(ball(r['lower'])/E-1);b=100*(ball(r['upper'])/E-1)
 assert a<b and ((p==420 and a>0)or(p!=420 and b<0))
 tab.append([p,str(a),str(b),1 if a>0 else -1])
assert [r[0]for r in tab[1:]]==[420,900,4200,42000]
write('finite_signs',tab)
# Check the two-sided tail envelope via a scaled Mills ratio.
from scipy.special import erfcx
vals=[['eta','log_budget','side_mass_over_Mills','log_leading_bound','monotone_from_log_budget']]
for ratio in [0.8,0.9,0.95,0.98,0.99,0.999,1.]:
 eta=1/ratio**2
 for ell in [4.,8.,16.,32.,64.,128.,256.,512.,1024.,2048.,4096.]:
  z=math.sqrt(eta*ell);factor=math.sqrt(math.pi)*z*erfcx(z)
  assert 0<factor<1
  vals.append([eta,ell,factor,1.5*math.log(ell)-(eta-1)*ell,1.5/(eta-1)if eta>1 else 'none'])
write('fold_scale',vals)
print('finite and fold',len(tab)-1,len(vals)-1,'PASS')

"""Run from a fresh extraction. Default: validate manifest, no long jobs."""
from pathlib import Path
import argparse,sys,io,math,json,hashlib,csv,time,platform,subprocess,zipfile,os
P=Path(__file__).resolve().parent
def need(ok,where):
 if not ok:raise ValueError(where)
def extract(path):
 with zipfile.ZipFile(path)as z:
  names={k+'.csv' for k in ['bounds','comparisons','odd','draws','batches','power']}
  need(names|{'status.json'}==set(z.namelist()) and len(z.namelist())==7,'table list')
  return {n:list(csv.reader(io.StringIO(z.read(n).decode('utf8')))) for n in sorted(names)}
def compare(a,b):
 need(a.keys()==b.keys(),'keys')
 info=[]
 for k,ref in b.items():
  x=a[k];m=0.0;num=0
  need(x[0]==ref[0] and len(x)==len(ref),k)
  for j,(actual,expect) in enumerate(zip(x[1:],ref[1:]),1):
   need(len(actual)==len(expect)==len(ref[0]),(k,j))
   for label,v,w in zip(x[0],actual,expect):
    if label=='seconds':continue
    num+=1
    if label in ('seed','digest','h','n','N','wins','excluded','contrast','positive','misses','signed_p','holm') or w=='none':
     need(v==w,(k,j,label))
    elif k=='bounds.csv':
     from flint import arb,ctx
     ctx.prec=180
     t=arb(v);u=arb(w)
     need(t.is_finite() and t.rad()<arb('1e-40') and abs(t-u)<arb('1e-39'),(k,j,label))
    else:
     delta=abs(float(v)-float(w))/max(1.,abs(float(w)))
     tol=3e-6 if label=='f_hyp' else 2e-10
     need(math.isfinite(delta) and delta<=tol,(k,j,label))
     m=max(m,delta)
  info.append([k,len(x)-1,num,m])
 return info
def evidence():
 ref=extract(P/'charged/expected.zip');current=extract(P/'charged/charged.zip')
 info=compare(current,ref)
 bad=[]
 for key,col,value in [('bounds','margin','0'),('comparisons','sd','nan'),('power','risk','0'),('draws','digest','x'),('odd','max_orbit_error','inf'),('batches','pooled_pct','-100')]:
  n=key+'.csv';a={**ref,n:[row[:] for row in ref[n]]};a[n][1][a[n][0].index(col)]=value
  try:compare(a,ref)
  except ValueError:bad.append([key,col,value,'rejected'])
  else:raise RuntimeError(('fault accepted',n))
 return dict(tables=info,rejected=bad)
if __name__=='__main__':print(evidence())

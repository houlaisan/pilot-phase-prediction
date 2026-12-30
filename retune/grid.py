"""Run from the archive after verify.py. Same feasible set for all actions."""
from pathlib import Path
import sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'target'))
import posterior as f
import itertools, math,time,csv
import numpy as np
f.P=P
tags=['Haar','corrected','lift']
def grid():
 rows=[['h','m','p0','pm','p12',*tags,'mass_error','seconds']]
 check=[['h','m','rule','screen_rank','p0','pm','p12','coarse','refined','seconds']]
 picks=[['h','m','rule','p0','pm','p12','risk','gap','changed']]
 for h,m in itertools.product([2,10],[10,11]):
  local=[]
  for u in range(32,417,8):
   for v in range(32,449-u,8):
    p=np.array([u,v,480-u-v]);assert min(p)>=32
    start=time.perf_counter()
    val,mass=f.integrate(p,h,m,8,180,128)
    row=[h,m,*p,*val,mass,time.perf_counter()-start]
    rows.append(row);local.append(row)
  assert len(local)==1225
  fine={}
  for i in range(3):
   best=sorted(local,key=lambda r:r[5+i])[:4];cost=[]
   for j,r in enumerate(best):
    p=tuple(r[2:5]);start=time.perf_counter()
    if p not in fine:
     x=np.array(p)
     a=f.integrate(x,h,m,14,240,256)[0]
     b=f.integrate(x,h,m,14,240,512)[0]
     fine[p]=(4*b-a)/3
    cost.append((fine[p][i],p,j))
    check.append([h,m,tags[i],j+1,*p,r[5+i],cost[-1][0],time.perf_counter()-start])
   cost.sort()
   picks.append([h,m,tags[i],*cost[0][1],cost[0][0],cost[1][0]-cost[0][0],int(cost[0][2]!=0)])
   print(picks[-1],flush=True)
 f.save('search',rows);f.save('refine',check);f.save('picks',picks)
 assert len(rows)==4901 and len(check)==49 and len(picks)==13
def cross():
 picks=f.load(P/'picks.csv')
 table=[['h','source','m','rule','p0','pm','p12',*tags,'delta','seconds']]
 for r in picks:
  h,b=int(r['h']),int(r['m']);p=np.array([int(r[k])for k in ['p0','pm','p12']])
  for m in (10,11):
   start=time.perf_counter()
   x=f.integrate(p,h,m,12,200,256)[0]
   y=f.integrate(p,h,m,16,260,512)[0]
   z=f.integrate(p,h,m,18,300,1024)[0]
   w=(4*z-y)/3;delta=max(abs(w-(4*y-x)/3))
   table.append([h,b,m,r['rule'],*p,*w,delta,time.perf_counter()-start])
   assert delta<1e-8
 f.save('transfer',table);print('max refinement',max(t[-2]for t in table[1:]))
if __name__=='__main__':grid();cross()

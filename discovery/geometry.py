"""Forecast using no new IQ. Sum of binary competitors for specification, not a risk bound."""
import numpy as np, pandas as pd
from scipy.special import ndtr
from scipy.optimize import minimize_scalar
from pathlib import Path
import os
def geom(j,w=(1,5,1,77),snr=60):
 t=np.array([0,1,j,64]);n=np.array(w)
 z=lambda x:np.exp(-1j*t*x)@n
 total=sum(w)
 # locate every local maximum in one period
 x=np.arange(8192)*(2*np.pi/8192)
 v=abs(np.exp(-1j*x[:,None]*t)*n)
 v=abs(np.sum(np.exp(-1j*x[:,None]*t)*n,1))
 ix=np.where((v>np.roll(v,1))&(v>=np.roll(v,-1))&(x>0)&(x<=np.pi))[0]
 peaks=[]
 for k in ix:
  h=2*np.pi/8192
  u=minimize_scalar(lambda a:-abs(z(a)),bounds=(x[k]-h,x[k]+h),method='bounded',options={'xatol':1e-14}).x
  A=z(u);B=total-abs(A)
  c=2-2*np.cos(65*u+np.angle(A))
  p=(1 if k==4096 else 2)*ndtr(-np.sqrt(B*snr))
  peaks.append(dict(j=j,w=u,ht=abs(A)/total,B=B,c=c,p=p,score=p*c))
 a=pd.DataFrame(peaks).sort_values('ht',ascending=False)
 r=a.iloc[0];s=a.iloc[a.score.argmax()]
 g=(1/total+(65-n@t/total)**2/(n@((t-n@t/total)**2)))/2
 return dict(j=j,peak=r.w,height=r.ht,barrier=r.B,cost=r.c,mass=a.p.sum(),dominant=s.w,penalty=a.score.sum(),local=g/snr,total=g/snr+a.score.sum()),a
if __name__=='__main__':
 rows=[];ps=[]
 for j in range(2,64):
  d,a=geom(j);rows.append(d);ps.append(a)
 y=pd.DataFrame(rows).sort_values('total');y.to_csv('forecast.csv',index=False)
 pd.concat(ps).to_csv('competitors.csv',index=False)
 print(y.iloc[:12].round(7).to_string(index=False))
 print(y[y.j.isin([8,14,32,13,7,61,6])].to_string(index=False))
 print('worst', y.tail(10).j.tolist())


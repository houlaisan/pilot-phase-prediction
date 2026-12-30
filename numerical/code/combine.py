"""Rejoin interval certificates and verify mirror classes and exact prefix tree coverage."""
import csv,itertools
from flint import arb as R,ctx
from pathlib import Path
from collections import defaultdict
D=Path(__file__).resolve().parent
ctx.prec=150
if not __debug__:raise RuntimeError("Keep assertions enabled")
def read(path):
 with (D/path).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
trees=defaultdict(set)
for row in read('lower/cells12.csv'):
 k=(int(row['P']),row['mode'],int(row['m']),int(row['n']))
 n=int(row['node'])
 assert n>0 and n not in trees[k]
 trees[k].add(n)
assert len(trees)==2089 and sum(map(len,trees.values()))==34091
for v in trees.values():
 b=max(t.bit_length() for t in v)
 assert sum(1<<(b-t.bit_length()) for t in v)==1<<(b-1)
 for t in v:
  while t>1:
   t>>=1
   assert t not in v
fold=lambda i:min(i,64-i)
# Independently certify the C2 optimum by dual feasible values, with strict slack.
B={(k,j):(R.pi()*(k*j%64)/64).sin()**2 for k in range(1,33) for j in range(1,33)}
c=lambda j:R(j)*(64-j)/1024
x,y,z,t=B[1,1],B[1,14],B[4,1],B[4,14]
a,b=(t-y)/(x*t-y*z),(x-z)/(x*t-y*z)
assert a>0 and b>0 and all(B[k,1]*a+B[k,14]*b>1 for k in range(1,33) if k not in (1,4))
C=c(1)*a+c(14)*b
dual=set()
for r in read('lower/dual12.csv'):
 i,j,k,l=map(int,[r[p] for p in ('m','n','k','l')])
 if (i,j)==(1,14):k,l=1,4
 if l==0:l=k
 u,v,w,z=B[k,i],B[k,j],B[l,i],B[l,j]
 # dual degeneracies can use one active constraint only
 if k==l or (u*z-v*w).contains(0):
  cost=min(h.lower() for h in [c(j)/v if v>0 else R(1000),c(i)/u if u>0 else R(1000)])
 else:
  y1=(c(i)*z-c(j)*w)/(u*z-v*w);y2=(c(j)*u-c(i)*v)/(u*z-v*w)
  assert y1>R('-1e-35') and y2>R('-1e-35')
  cost=(y1+y2)*R('.99999999999999999999999')
  assert max(R(0),y1)*u+max(R(0),y2)*w<c(i)*R('1.000000000000000000000001')
  assert max(R(0),y1)*v+max(R(0),y2)*z<c(j)*R('1.000000000000000000000001')
 if (i,j)==(1,14):assert (y1+y2).overlaps(C)
 assert (cost>R('2.6811') if (i,j)!=(1,14) else abs(cost-C)<R('1e-20')),(i,j,k,l,cost)
 if i%2 or j%2:dual.add((i,j))
assert dual=={(i,j) for i,j in itertools.combinations(range(1,33),2) if i%2 or j%2}
print('C2',C,'dual count',len(dual))
out=[]
for lo,hi in zip(read('lower/lower12.csv'),read('cell.csv')):
 P=int(lo['P']); assert P==int(hi['P'])
 pairs={(i,j) for p,h,i,j in trees if h=='fold' and p==P}
 phys={(i,j) for p,h,i,j in trees if h=='full' and p==P}
 for i,j in itertools.combinations_with_replacement(range(1,64),2):
  a,b=sorted([fold(i),fold(j)])
  assert ((a,b) in pairs or (i,j) in phys or (j,i) in phys or (a==b and any(a in s for s in pairs)))
 L=R(1089)/(2048*P)
 E=L*(1+C*(2*R(P).log()-R(P).log().log()/2)/P)
 low=R(1089)/(2048*(P-R(lo['T']))+1089)
 high=R(hi['risk_ball'])
 assert low.overlaps(R(lo['lower_ball'])) and E.overlaps(R(hi['E_ball'])) and E.overlaps(R(lo['two_ball']))
 il,iu=(low-L)/(E-L),(high-L)/(E-L)
 l,u=int(1000*float(il)),int(1000*float(iu))+1
 assert R(l)/1000<il<iu<R(u)/1000 and (l>1000 if P==420 else u<1000)
 print(P,len(pairs),len(phys),l,u,100*(low/E-1),100*(high/E-1))
 out.append([P,L,E,low,high,l/1000,u/1000,100*(low/E-1),100*(high/E-1),len(pairs),len(phys)])
with (D/'finite12.csv').open('w',newline='') as h:
 csv.writer(h).writerows(['P L E lower upper outer_low outer_high rel_lower_pct rel_upper_pct fold orient'.split()]+out)

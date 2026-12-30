"""Independent continuous enclosure from fresh quadrature nodes. See README.md."""
from pathlib import Path
import csv
from mpmath import iv
assert __debug__
iv.dps=60
F=iv.mpf
S=iv.sqrt
X=iv.exp
Z=F(0);o=F(1);pi=iv.pi
P=Path(__file__).resolve().parent
def box(x):return F([-abs(x).b,abs(x).b])
def rad(s):
 t=s.strip('[]').split(' +/- ')
 if len(t)==2:return F(t[0])+box(F(t[1]))
 if t[0].startswith('+/- '):return box(F(t[0][4:]))
 return F(s)
def write(k,a):
 with (P/(k+'_iv.csv')).open('w',newline='',encoding='utf-8-sig')as f:csv.writer(f).writerows(a)
def tail(k):return 4*F(8)**(k-1)*X(-64)/(2-F(k)/64)
with (P/'nodes.csv').open(encoding='utf-8-sig')as f: rows=list(csv.reader(f))[1:]
n=len(rows);assert n==56
R=F('2.15');r=F('.25')
eps=400000*(2*R**(-89)/(R-1)+F(3)**(-65)/2)+F('1e-24')
e0=400000*r**n/(1-r)
e1=400000*r**n*(n*n/(1-r)+2*n*r/(1-r)**2+r*(1+r)/(1-r)**3)/150
# Independent interval cosine transform
cs=[iv.cos(pi*k/(2*n)) for k in range(4*n)]
cols=[[]for _ in range(4)]
for i,row in enumerate(rows):
 assert int(row[0])==i and 0 in rad(row[1])-(5950+150*cs[2*i+1])
 for c,t in zip(cols,row[2:]):c.append(rad(t)+box(eps))
def transform(c):
 return [sum((cs[((2*i+1)*j)%(4*n)]*v for i,v in enumerate(c)),Z)*(1 if j==0 else 2)/n for j in range(n)]
co=[transform(c)for c in cols]
# Derivative via backward recurrence rather than a global triangle inequality.
def diff(a):
 b=[Z]*(n+1)
 for j in range(n-1,0,-1):b[j-1]=b[j+1]+2*j*a[j]
 b[0]/=2
 return [v/150 for v in b[:n]]
def local(a,x,m=12):
 t,u=Z,Z
 for k in range(m-1,0,-1):t,u=2*x*t-u+a[k],t
 return x*t-u+a[0]+box(sum((abs(z)for z in a[m:]),Z))
def H(x):
 # Evaluate isolated points in forward bases to avoid recurring coefficient radii.
 t=(F(x)-5950)/150
 a,b=o,t
 v=co[0][0]
 for k in range(1,n):
  v+=co[0][k]*b
  a,b=b,2*t*b-a
 return v+box(e0+200*tail(4))
dd=diff(co[0]);delta=F('.01')
tbl=[['lo','hi','slope_rate','nominal_slope','tube_curvature','edge_margin']]
mins=[1.]*3
for k in range(5800,6100):
 x=(F([k,k+1])-5950)/150
 slope=local(dd,x)+box(e1+500*tail(5))
 b=[local(a,x)+box(e0+(200*tail(4)if j==0 else tail(10)))for j,a in enumerate(co)]
 cur=b[1]+box(delta*abs(b[2])+delta**2*abs(b[3])/2+delta**3*120/20**5)
 margin=delta*cur-abs(b[0])
 for j,(v,w)in enumerate(zip([slope,cur,margin],['1.6e-14','1.4e-9','2e-12'])):
  assert v>F(w),(k,j,v);mins[j]=min(mins[j],float(v.a))
 tbl.append([k,k+1,str(slope),str(b[0]),str(cur),str(margin)])
write('budget',tbl)
print('budget panels',len(tbl)-1,mins)
edges=[['rho','slope','sign']]
for s in ['5800','5927.6891','5927.6893','6100']:
 v=H(s);sg=-1 if F(s)<F('5927.6892') else 1
 assert sg*v>0;edges.append([s,str(v),sg]);print('edge',s,v)
write('crossing',edges)
cells=[['p_left','p_right','q_upper','curvature_floor']]
for i in range(348*4,928*4):
 a=F(i)/4;b=a+o/4;q=2440-a
 d=o/(4*b**3)+9*o/(4*q**3)-F('18e-6')*16/a**2-F('1e-15')
 assert d>F('5.4e-10')
 cells.append([str(a),str(b),str(q),str(d)])
write('split',cells);print('split panels',len(cells)-1)
def chord(x):return 2*x/(1+x+S(1+2*x))
def gauss(x):return S(2/pi)*X(-x**2/2)/x # two-sided Mills bound
w=[['test','endpoint_bound','competitor_bound','margin']]
def check(name,u,l):
 assert l>u,(name,u,l);w.append([name,str(u),str(l),str(l-u)])
nom=F('4.97e-5')
for t in (F('.15'),F('.38')):
 d=(t+F('.5'))**2/(t*(1-t)+o/2320)-3
 check('exterior '+str(t),F('5.67e-5'),d/4880-((4+d)/4640)**2)
g=iv.log(F([5800,6100]))/(F('.95')*pi)**2
assert g>F('.97')and g<1
base=o/1160+nom
stop=2*(1-X(-F(9)/16));early=chord(F('4.5')/2444)
reserve=chord(F('1.125')/611)
small=chord(F('.125')/282+F('1.125')/2202)
for k,v in [('late',chord(F(9)/8572)),('stop',stop),('time1',early),('reserve',reserve),('small q',chord(F('1.125')/1201)),('small p',min(small,stop,early,reserve)*(1-X(-F(1600)/240)))]:
 check(k,base,v)
d=F('.2');tau=(d/iv.sin(d))**2/2;miss=gauss(S(2400)*iv.sin(d))
check('second moment',tau+1200*pi**2*miss,F('.51'))
ee=1-gauss(S(2)*3*pi);K=S(F(12)/11)/ee
check('vm moment',(F(12)/11)**F('1.5')/(2*ee)+2*pi**3*27*X(-F(99)/12)/(3*S(pi)*ee),F('.70'))
for a,b in [(0,9),(9,40),(40,120),(120,500),(500,None)]:
 if a==0:u=F('.51')/1200+o/(8*F('.97'))
 else:
  x=pi/S(o/F('1.94')+F(6)/(11*a)+tau/1200)
  u=F('.70')/(4*a)+F('2.25')*F('.51')/1200+4*(miss+2*S(pi*a)*X(-F(11*a)/12)/ee+K*gauss(x))
 for name,v in [('early',early if b is None else chord(F(2)/(b+4))),('reserve',chord(F('1.125')/(2 if a<120 else 371))),('stop',stop)]:check(name+' '+str(a),u,v)
check('exceptional-exterior',4*X(-60),F('7e-6'))
check('exceptional-central',4*X(-60),F('5.4e-10')*F('.99')**2/2)
write('actions',w);print('branch and premise checks',len(w)-1,'PASS')

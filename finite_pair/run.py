"""Run from any directory. All outputs remain beside this script."""
from pathlib import Path
import hashlib,io,zipfile,subprocess,time,platform,sys,os,csv,math,json
import numpy, scipy
P=Path(__file__).resolve().parent
def check_file(name,a,b):
 if not a or len(a)!=len(b) or a[0]!=b[0]:raise ValueError((name,'shape'))
 exact={'n','nodes','N','h','r','count','layouts','positive','zero','seed','omit','digest','p','holm'}
 fields=0;err=0.;peak=[]
 for i,(x,y) in enumerate(zip(a[1:],b[1:]),2):
  if len(x)!=len(y) or len(x)!=len(a[0]):raise ValueError((i,'columns'))
  for k,z,v in zip(a[0],x,y):
   if k=='seconds':continue
   fields+=1
   if k in exact or v=='none':
    if z!=v:raise ValueError((name,i,k,z,v))
    continue
   q,w=float(z),float(v)
   tol=2e-8 if k=='z' else 2e-10
   e=abs(q-w)/max(1.,abs(w))
   if not math.isfinite(e) or e>tol:raise ValueError((name,i,k,z,v))
   if e>err:err=e;peak=[i,k]
 return [name,len(a)-1,fields,err,peak]
def read(b):return list(csv.reader(io.StringIO(b.decode('utf-8-sig'))))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 src=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else P.parent/'result/input/events.csv'
 expected=json.loads((P/'inputs.json').read_text(encoding='utf8'))
 for k,h in expected.items():
  if digest(src if k=='events.csv' else P/k)!=h:raise ValueError('Input mismatch '+k)
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 rec=dict(system=platform.system(),release=platform.release(),processor=platform.processor(),machine=platform.machine(),python=sys.version,numpy=numpy.__version__,scipy=scipy.__version__,octave=subprocess.check_output(['octave-cli','--version'],env=env).decode('utf8','replace').splitlines()[0],inputs=expected,comparison=[],negative=[])
 t=time.perf_counter()
 proc=subprocess.run([sys.executable,'-B','study.py',str(src)],cwd=P,env=env,capture_output=True)
 rec.update(stdout=proc.stdout.decode('utf8','replace'),stderr=proc.stderr.decode('utf8','replace'),exit_code=proc.returncode,seconds=time.perf_counter()-t)
 print(rec['stdout'],rec['stderr']);proc.check_returncode()
 with zipfile.ZipFile(P/'expected.zip') as z:
  for name in z.namelist():
   ref=read(z.read(name));raw=read((P/name).read_bytes())
   rec['comparison'].append(check_file(name,raw,ref))
  if len(rec['comparison'])!=7:raise ValueError('Missing tables')
  for name,col,value in [('finite.csv','risk','1.1'),('octave.csv','second','nan'),('weight.csv','radius','0.5'),('draws.csv','digest','wrong'),('contrasts.csv','positive','-1'),('orbit.csv','layouts','-1'),('summary.csv','se','inf')]:
   ref=read(z.read(name));corrupt=[x.copy()for x in ref];corrupt[1][ref[0].index(col)]=value
   try:check_file(name,corrupt,ref)
   except ValueError:rec['negative'].append([name,col,value,'rejected'])
   else:raise ValueError('Negative test passed '+name)
 with zipfile.ZipFile(P/'finite_receipt.zip','w',compression=8)as z:
  for name,*_ in rec['comparison']:z.write(P/name,name)
  z.writestr('receipt.json',json.dumps(rec,indent=2))
 print('PASS',sum(c[2]for c in rec['comparison']),'non-timing fields and 7 rejection checks. No independent-host assertion.')

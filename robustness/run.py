"""Reproduce the new experiments. Works with Python 3.11 and 3.12."""
from pathlib import Path
import os,sys,subprocess,csv,hashlib,json,time,platform,zipfile,io,math
if not __debug__:raise RuntimeError('Assertions are required')
P=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else P.parent/'result'
if not (D/'input/events.csv').is_file() or not (D/'free.csv').is_file():
 raise SystemExit('First run python -B verify.py in the parent directory.')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for line in (P/'inputs.sha256').read_text('utf8').splitlines():
 h,n=line.split('  ',1)
 if digest(P/n)!=h:raise RuntimeError(n+' changed')
def parse(b):return list(csv.reader(io.StringIO(b.decode('utf-8-sig'))))
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
run={'python':sys.version,'platform':platform.platform(),'machine':platform.machine(),'cpu':platform.processor(),'commands':[],'inputs':{f:digest(D/f)for f in ['input/events.csv','free.csv']},'manifest':digest(P/'inputs.sha256')}
run['compiler']=subprocess.check_output([env.get('CXX','g++'),'--version']).decode(errors='replace').splitlines()[0]
for name,r in [('gain_check',0),('gain_check',1),('quadrature',0),('recheck',0)]:
 t=time.perf_counter()
 a=subprocess.run([sys.executable,'-B',P/(name+'.py'),D],cwd=P,capture_output=True,env=dict(env,GAIN_REPEAT=str(r)))
 out=(a.stdout+a.stderr).decode(errors='replace')
 print(name,r,a.returncode,out[-160:],flush=True)
 run['commands'].append([name,r,a.returncode,time.perf_counter()-t,out])
 a.check_returncode()
result=[]
with zipfile.ZipFile(P/'expected.zip') as z:
 for n in z.namelist():
  actual=parse((P/n).read_bytes());ref=parse(z.read(n))
  assert len(actual)==len(ref) and actual[0]==ref[0],n
  count=0;worst=0.;where=''
  for i,(x,y) in enumerate(zip(actual[1:],ref[1:]),2):
   assert len(x)==len(y)==len(ref[0]),(n,i)
   for k,u,v in zip(ref[0],x,y):
    if k in ('python_seconds','pipe_cpp_seconds'):continue
    count+=1
    if u==v:continue
    if k in ('positive','positive_seeds','n_positive','point_miss','B28_miss','opposite_means','input_digest'):raise AssertionError((n,i,k,u,v))
    a,b=map(float,(u,v));err=abs(a-b)/max(1.,abs(b))
    tol=1e-7 if k in ('signed_se','z_mc') else 1e-10
    assert math.isfinite(err) and err<=tol,(n,i,k,u,v,err)
    if err>worst:worst=err;where=[i,k]
  result.append([n,len(actual)-1,count,worst,where])
run['compared']=result
with zipfile.ZipFile(P/'gain_receipt.zip','w',zipfile.ZIP_DEFLATED)as z:
 z.writestr('details.json',json.dumps(run,indent=2))
 for n,*_ in result:z.write(P/n,n)
print('PASS',sum(r[2]for r in result),'fields. Timing excluded. No host-independence claim.')

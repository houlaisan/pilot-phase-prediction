"""From the archive root run python -B target/run.py after verify.py."""
from pathlib import Path
import hashlib,io,json,zipfile,csv,time,sys,platform,os,subprocess,math
P=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Use assertions')
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def parse(s):return list(csv.reader(io.StringIO(s.decode('utf-8-sig'))))
def compare(n,t,u):
 assert len(t)==len(u) and t[0]==u[0],n
 worst=0.;where=[];fields=0
 for i,(x,y) in enumerate(zip(t[1:],u[1:]),2):
  assert len(x)==len(y)==len(t[0])
  for k,a,b in zip(t[0],x,y):
   if k=='seconds':continue
   fields+=1
   if k in ('h','source','m','type','gaussian_sha256','positive','miss','strict_triple_win','n_to_reverse','p_raw','holm'):
    if a!=b:raise ValueError((n,i,k,a,b))
    continue
   if a==b:
    if a.lower() in ['nan','-inf','inf']:raise ValueError((n,i,k,a))
    continue
   x1,y1=map(float,(a,b))
   err=abs(x1-y1)/max(1.,abs(y1))
   tol=2e-5 if k=='z' else 1e-8 if n=='direct.csv' else 1e-10
   if not math.isfinite(err) or err>tol:raise ValueError((n,i,k,a,b,err))
   if err>worst:worst=err;where=[i,k]
 return [n,len(t)-1,fields,worst,where]
def main():
 import numpy,scipy
 D=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else P.parent/'result'
 for line in (P/'manifest.txt').read_text('utf8').splitlines():
  h,n=line.split('  ',1)
  if digest(P/n)!=h:raise RuntimeError(n+' changed')
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1')
 audit={'OS':platform.system(),'release':platform.release(),'cpu':platform.processor(),'machine':platform.machine(),'python':sys.version,'numpy':numpy.__version__,'scipy':scipy.__version__,'thread_count':1,'manifest':digest(P/'manifest.txt'),'inputs':{n:digest(D/n)for n in ['free.csv','input/events.csv']},'runs':[],'comparison':[]}
 for name in ['posterior','sample','batch']:
  start=time.perf_counter()
  run=subprocess.run([sys.executable,'-B',P/(name+'.py'),D],env=env,capture_output=True,text=True,encoding='utf8',errors='replace')
  print(name,run.returncode,run.stdout[-168:],run.stderr[-260:],flush=True)
  audit['runs'].append([name,run.returncode,time.perf_counter()-start,run.stdout,run.stderr])
  run.check_returncode()
 with zipfile.ZipFile(P/'expected.zip')as f:
  for n in f.namelist():
   t=parse((P/n).read_bytes());u=parse(f.read(n))
   audit['comparison'].append(compare(n,t,u))
  # Verify that corruption of a decision, a numerical result, or input identity is detected
  audit['negative']=[]
  for n,col,x in [('summary.csv','n_to_reverse','15'),('contrasts.csv','mean','nan'),('draws.csv','gaussian_sha256','broken'),('fixed.csv','target','0.1')]:
   u=parse(f.read(n));t=[r.copy()for r in u];t[1][t[0].index(col)]=x
   try:compare(n,t,u)
   except ValueError:audit['negative'].append([n,col,x,'rejected'])
   else:raise RuntimeError('corrupt fixture accepted')
 with zipfile.ZipFile(P/'target_receipt.zip','w',zipfile.ZIP_DEFLATED)as f:
  f.writestr('audit.json',json.dumps(audit,indent=2))
  for n,*_ in audit['comparison']:f.write(P/n,n)
 print('PASS',sum(r[2]for r in audit['comparison']),'non-timing fields, four negative tests. Physical host independence not inferred.')
if __name__=='__main__':main()

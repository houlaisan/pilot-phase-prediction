"""Rebuild results in a new directory; never uses TX/RX or downloads."""
from pathlib import Path
import sys,subprocess,hashlib,shutil
base=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Assertions required')
out=Path(sys.argv[1] if len(sys.argv)>1 else '../rebuilt60').resolve()
out.mkdir(exist_ok=False)
for line in (base/'SHA256SUMS').read_text(encoding='utf8').splitlines():
 s,name=line.split('  ',1)
 assert hashlib.sha256((base/name).read_bytes()).hexdigest()==s,name
for patt in ['*.py','manifest*.json','predictions.csv','plan.md']:
 for f in base.glob(patt):shutil.copy2(f,out/f.name)
shutil.copytree(base/'raw',out/'raw')
for name in ('diagnostics','fit','vote','validate','figure'):
 subprocess.run([sys.executable,'-B',name+'.py'],cwd=out,check=True)
import pandas as pd
for n in ('inference','ranking','influence','disagreement_events','layout_hits','risk_all','window_votes','reload_votes','interference'):
 pd.testing.assert_frame_equal(pd.read_csv(base/(n+'.csv')),pd.read_csv(out/(n+'.csv')),check_exact=False,rtol=1e-6,atol=1e-9)
print('Compared archived and rebuilt tables.')


"""Offline entry point. Source data and frozen reference tables stay untouched."""
import argparse, hashlib, os, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
def verify():
    if not __debug__:
        raise RuntimeError('Run without -O or PYTHONOPTIMIZE.')
    lines=(ROOT/'SHA256SUMS').read_text(encoding='utf8').splitlines()
    for row in lines:
        h,name=row.split('  ',1)
        p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT) or hashlib.sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError('Digest mismatch: '+name)
    print('Verified',len(lines),'files',flush=True)

def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['check','certificate','charged','returns','main','discovery','prospective','all','radio','channels','design','figure3','figure2','bounds','deep','selection','branches','core'])
    cli.add_argument('output',nargs='?',type=Path)
    a=cli.parse_args()
    verify()
    if a.mode=='check':return
    if not a.output:cli.error('Supply a new output directory outside this package')
    out=a.output.resolve()
    if out.is_relative_to(ROOT):cli.error('Use a new directory outside the package')
    out.mkdir(parents=True,exist_ok=False)
    os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
                      PYTHONUTF8='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(out/'mpl'))
    import pandas as pd
    def cmd(cwd,script,*args):
        print('Running',script,flush=True)
        subprocess.run([sys.executable,'-B',str(script),*args],cwd=cwd,check=True)
    def compare(actual,ref,cols=None):
        x,y=pd.read_csv(actual),pd.read_csv(ref)
        if cols:x,y=x[cols],y[cols]
        pd.testing.assert_frame_equal(x,y,check_exact=False,rtol=1e-7,atol=1e-10)
        print('Compared',actual.name,'rows',len(x),flush=True)
    def stage(name):
        return shutil.copytree(ROOT/name,out/name)
    if a.mode in ['figure3','radio','all']:
        fig=out/'figure3'
        fig.mkdir()
        cmd(fig,ROOT/'make3.py')
        if a.mode=='figure3':
            shutil.copyfile(fig/'Figure_03.pdf',out/'Figure_03.pdf')
    if a.mode in ['all','core','certificate']:
        d=stage('certificate')
        for s in ['certify','crosscheck','cell']:cmd(d,s+'.py')
        compare(d/'certificate.csv',d/'reference.csv',['P','d','energy','cuts'])
        compare(d/'cell.csv',d/'ref_cell.csv',['P','d','risk','E','excess'])
        # Compare enclosure overlaps as well as checking strict bounds in certify.py.
        from flint import arb,ctx
        ctx.prec=180
        x,y=[pd.read_csv(d/f) for f in ('certificate.csv','reference.csv')]
        for col in x.columns[4:]:
            for val,ref in zip(x[col],y[col]):
                assert arb(val).overlaps(arb(ref)),(col,val,ref)
    if a.mode in ['all','core','radio','returns']:
        d=stage('returns')
        for s in ['analyze','horizon','receiver_info']:cmd(d,s+'.py')
        for s in ['events.csv','horizon_events.csv']:compare(d/s,d/'ref'/s)
    if a.mode in ['all','core','charged']:
        stage('charged')
        (out/'code/input').mkdir(parents=True)
        src=out/'returns/events.csv' if a.mode in ('all','core') else ROOT/'returns/ref/events.csv'
        shutil.copyfile(src,out/'code/input/events.csv')
        shutil.copyfile(ROOT/'check_charged.py',out/'check_charged.py')
        cmd(out,'charged/test.py')
        cmd(out,'check_charged.py')
    if a.mode in ['all','core','radio','main']:
        d=stage('main')
        cmd(d,'paired.py')
        cmd(d,'baselines.py')
        cmd(d,'line_check.py')
        cmd(d,'interference.py','--out','.')
        for s in ['history_summary.csv','folds.csv','allocation_summary.csv','interference.csv']:compare(d/s,d/('ref_'+s))
    if a.mode in ['branches','radio','all']:
        if a.mode=='branches':stage('main')
        shutil.copyfile(ROOT/'branch_checks.py',out/'branch_checks.py')
        cmd(out,'branch_checks.py')
    if a.mode in ['all','core','discovery']:
        d=stage('discovery')
        for s in ['geometry','diagnostics','sweep','compare']:cmd(d,s+'.py')
        compare(d/'rank.csv',d/'ref_rank.csv')
    if a.mode in ['all','core','prospective']:
        cmd(out,ROOT/'prospective/replay60.py',str(out/'prospective'))
    if a.mode in ['all','radio','channels','design','figure2','bounds','deep','selection']:
        from paper import extend
        extend(out,a.mode)
    print('PASS',a.mode,flush=True)

if __name__=='__main__':run()

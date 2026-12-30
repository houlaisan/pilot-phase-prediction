"""Replay studies added to the six core targets. Called by run.py, offline."""
import shutil,sys,subprocess,os,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent

def extend(dest,mode):
    import numpy as np,pandas as pd
    def run(path,*args):
        p=dest/path
        print('Running',path,flush=True)
        subprocess.run([sys.executable,'-B',p,*map(str,args)],cwd=p.parent,check=True)
    def copy(name):
        return shutil.copytree(HERE/name,dest/name)
    def compare(a,b):
        x,y=pd.read_csv(a),pd.read_csv(b)
        pd.testing.assert_frame_equal(x,y,check_exact=False,rtol=1e-7,atol=1e-10)
        print('Checked',a.name,len(x),flush=True)
    def check_fields(folder,names):
        with zipfile.ZipFile(dest/folder/'expected.zip') as z:
            for name in names:
                a=pd.read_csv(dest/folder/name)
                with z.open(name) as f:b=pd.read_csv(f)
                keep=[k for k in b if k not in ('seconds','octave_error','elapsed','time')]
                pd.testing.assert_frame_equal(a[keep],b[keep],check_exact=False,rtol=2e-7,atol=2e-10)
                print('Matched archived fields',name,len(a),flush=True)
    if mode in ('all','radio'):
        d=dest/'returns'
        c=copy('checks')
        shutil.copytree(d/'checks/data',c/'data')
        for f in ['paper40_verify','sensitivity','profile_tone','draw']:
            run('checks/'+f+'.py')
        for f in ['tails','stats','budget','levels_eval','challenge','evidence']:
            run('returns/'+f+'.py')
        for f in ['records','tail_events','budget_by_record','levels']:
            compare(d/(f+'.csv'),d/'ref'/(f+'.csv'))
        copy('allocation')
        shutil.copy2(HERE/'diagnostics61.py',dest)
        run('diagnostics61.py')
        shutil.copy2(HERE/'radio_checks.py',dest)
        run('radio_checks.py')
    if mode in ('all','channels'):
        if mode!='all':
            d=copy('returns')
            copy('checks')
            shutil.copy2(d/'ref/history.csv',d/'history.csv')
            shutil.copy2(d/'ref/records.csv',d/'records.csv')
            shutil.copy2(d/'ref/tail_events.csv',d/'tail_events.csv')
        for f in ['wireless','noise','verify_mc','fade_bins','plots']:
            run('returns/'+f+'.py')
        for f in ['wireless','noise','mc_check','switches','fade_bins']:
            compare(d/(f+'.csv'),d/'ref'/(f+'.csv'))
    if mode in ('all','design','bounds','deep','selection','figure2'):
        u=copy('numerical')
        c=u/'code'
        with zipfile.ZipFile(u/'reference.zip') as z:z.extract('free.csv',u/'ref')
    if mode in ('all','design'):
        # Frozen continuous powers ensure the receiver test uses a single design.
        # "bounds" computes them afresh and checks against the same reference.
        shutil.copy2(u/'ref/free.csv',c/'free.csv')
        copy('target');copy('retune');copy('robustness');copy('finite_pair')
        run('target/run.py',c)
        run('retune/run.py',c)
        run('finite_pair/portable_pair.py',c/'input/events.csv')
        check_fields('finite_pair',['finite.csv','contrasts.csv','summary.csv','weight.csv','orbit.csv'])
        for f in ['portable_gain','quadrature','portable_check']:run('robustness/'+f+'.py',c)
        check_fields('robustness',['gains.csv','repeat_gains.csv','quadrature.csv'])
    if mode in ('all','bounds','figure2'):
        # Recompute all three panels. Keep reference values only for comparison.
        run('numerical/code/generate_supports.py')
        for step in ['lower/lower12','lower/verify12','lower/check12','lower/falsify12','cell','combine']:
            run('numerical/code/'+step+'.py')
        run('numerical/proofs/envelope.py')
        compare(u/'proofs/continuous.csv',c/'continuous_reference.csv')
        shutil.copyfile(u/'proofs/continuous.csv',c/'continuous.csv')
        run('numerical/code/plots.py')
        if mode=='figure2':
            shutil.copyfile(c/'Bridge.pdf',dest/'Figure_02.pdf')
            return
    if mode in ('all','bounds'):
        i=copy('independent')
        for s in ['upper/amplitude','upper/check','upper/ablation','upper/causal','free','cross','fourier','robust']:
            run('numerical/code/'+s+'.py')
        run('numerical/compare.py')
        for s in ['effects','enclose','ablate19','factorial']:run('independent/'+s+'.py',c)
        x=pd.read_csv(i/'R11_19_contrasts.csv')
        v=x.query("m==14 and first=='lift_only' and second=='both'").sort_values('P')
        np.testing.assert_allclose(v.reduction_pct,[-9.22,-14.25,-6.42,.40],atol=.005)
    if mode=='deep':
        copy('independent')
        for s in ['integrate','prove','global_split','preplanned','independent','check_global']:run('numerical/proofs/crit/'+s+'.py')
        run('independent/fresh_nodes.py')
        run('independent/enclose.py')
        run('numerical/proofs/envelope.py')
        compare(u/'proofs/continuous.csv',c/'continuous_reference.csv')
    if mode=='selection':
        v=copy('selection')
        for f in ['radio_grid','pool_grid','pool_bands']:run('selection/'+f+'.py')
        with np.load(v/'pool_delta.npz') as a, np.load(c/'pool_delta.npz') as b:
            assert set(a.files)==set(b.files)
            for k in a.files:
                if a[k].dtype.kind in 'iu':np.testing.assert_array_equal(a[k],b[k])
                else:np.testing.assert_allclose(a[k],b[k],rtol=1e-7,atol=1e-10)
        compare(v/'pooled.csv',c/'pooled.csv')
    if mode=='all':
        from paper_tables import export
        export(dest)
        for a,b in [('checks/F1','01'),('numerical/code/Bridge','02'),('returns/horizon','03'),('returns/F7','04'),('checks/F5','05')]:
            shutil.copyfile(dest/(a+'.pdf'),dest/('Figure_'+b+'.pdf'))

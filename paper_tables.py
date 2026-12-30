"""Export the printed contrasts and link the new controls to their replayed rows."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr

def export(out):
    folder=out/'paper_tables'
    folder.mkdir()
    def read(path):
        return pd.read_csv(out/(path+'.csv'))
    def emit(t,name):
        t.to_csv(folder/(name+'.csv'),index=False)
    a=read('retune/tests')
    b=read('target/contrasts')
    rows=[]
    for h in [2,10]:
        s=a.query('h==@h').set_index('type')
        t=b.query('h==@h')
        rows.append([h,s.loc['fixed11','integral'],s.loc['own','integral'],
                     t.query("type=='site' and source==11").quadrature.item(),t.query("type=='joint'").quadrature.item()])
    f=pd.DataFrame(rows,columns=['h','Haar_fixed','Haar_own','Corrected_fixed','Corrected_own'])
    f.iloc[:,1:]=f.iloc[:,1:]*1e6
    np.testing.assert_array_equal(np.rint(f.values[:,1:]),[[-136,277,-138,279],[-458,572,-515,587]])
    emit(f,'IV_VII_millionths')
    q=read('returns/summary')
    emit(q[q.method.isin(['short','triple','pair_slope','pair','archived_pair','quad'])],'V')
    t=q.query("cohort=='new' and group=='H'").set_index('method')
    assert round(t.loc['pair_slope','rms_deg'],3)==.770 and round(t.loc['triple','rms_deg'],3)==.807
    a=read('main/allocation_summary').query("code=='raw' and mode=='primary'")
    s=a.query("scheme=='theory'").set_index('att').sort_index()
    s=s[['baseline','candidate','wins']].rename(columns=dict(baseline='equal',candidate='high_energy',wins='high_energy_wins'))
    s['ladder']=a.query("scheme=='ladder'").set_index('att').candidate
    np.testing.assert_array_equal(s[['equal','high_energy','ladder']].round(6),[[.000658,.000331,.000332],[.003788,.006412,.002777],[.043240,.156123,.193577]])
    scale=read('tableVI_scale').query("method=='theory'").set_index('tx_dB')
    s.insert(0,'nominal_rho',scale.nominal_rho)
    np.testing.assert_array_equal(s.nominal_rho.round(),[42100,4210,421])
    emit(s.reset_index(),'VI')
    p=read('returns/horizon').query('h==1')
    h=read('returns/events').query("cohort=='new' and group=='H' and n==4")
    v=read('checks/slips')
    hz=np.sqrt(np.mean(h.frequency_error_Hz**2))
    prior=v.train_Hz.iloc[0]
    for d in (8,2):
        n=len(h)
        pred=2*n*ndtr(-500/(d*np.array([prior,hz])))
        v.loc[len(v)]=['new H',d,n,prior,hz,*pred,p[p.d==d].slips.item()]
    assert v.observed.tolist()==[1,114,0,15,134,1]
    np.testing.assert_array_equal(v.pred_group.round(2).values[-2:],[140.88,.65])
    emit(v,'VIII')
    emit(read('returns/levels'),'IX')
    a=read('returns/fade_bins')
    assert round(a.share.iloc[0]*100,3)==1.076 and round(a.excess_fraction.iloc[0]*100,1)==80.1
    emit(a,'X')
    t=read('main/history_summary').query('att==65 and budget==16 and h in [4,240]')
    emit(t,'SIII_history')
    e=read('prospective/inference').query("tag=='center'").iloc[0]
    assert [e.event_windows,e.plus,e.minus,e.p]==[25,19,4,.0625]
    print('Paper tables checked and exported',flush=True)

if __name__=='__main__':
    import sys
    export(Path(sys.argv[1]))

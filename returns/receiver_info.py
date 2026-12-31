"""Audit the information used by the 32-sample pairs on the additional records.

Run after analyze.py in the staged returns directory. The four history samples
provide a frequency estimate to all receivers. Only the archive fit also uses
their phase. No reference sample enters a prediction.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from checks.paper40_verify import read, line, wrap

ROOT = Path(__file__).resolve().parent
EVENTS = pd.read_csv(ROOT / "events.csv")
EVENTS = EVENTS[(EVENTS.cohort == 'new') & (EVENTS.n == 4)]
ROWS = []
for path in sorted((ROOT / "data").glob("batch*/*.bin")):
    z = read(path)
    hop = path.stem.startswith("hop")
    group = 'H' if hop else 'A'
    key = path.parent.name + path.stem
    prior = EVENTS[EVENTS.record == key].sort_values("event")
    origins = 4800 + 6000*np.arange(10) if hop else 260 + 1120*np.arange(58)
    assert np.array_equal(prior.event, np.arange(len(origins)))
    end = -2460 if hop else -20
    history = z[origins[:, None] + end + np.arange(-4, 0)]
    rate = line(history)

    def window(center, width):
        k = center + np.arange(-(width//2), width//2)
        return z[origins[:, None] + k] * np.exp(-1j*(k + 0.5)*rate[:, None])

    def phase(center, width):
        return np.angle(window(center, width).sum(axis=1))

    # Four samples at t=0, 28 at 8 ms. Use only the final window to lift the pair.
    last = window(960, 28)
    b = np.angle(last.sum(axis=1))
    dp = wrap(b - phase(0, 4))
    turns = np.rint((960*line(last) - dp)/(2*np.pi))
    plain = b + dp/8
    slope = b + (dp + 2*np.pi*turns)/8

    # Matched 6+26 control, with and without the historical phase.
    a, b = phase(840, 6), phase(960, 26)
    adjacent = 2*b - a
    times = np.array([end-2, 840, 960])
    phase_means = np.column_stack([phase(end-2, 4), a, b])
    lifts = b[:, None] + wrap(b-a)[:, None]*(times-960)/120
    unwrapped = lifts + wrap(phase_means - lifts)
    X = np.column_stack([np.ones(3), times/1080])
    weights = np.array([4, 6, 26])
    c = weights * (X @ np.linalg.solve(X.T @ (weights[:, None]*X), np.ones(2)))
    archive = unwrapped @ c
    truth = phase(1080, 24)
    for method, pred in [('pair', plain), ('pair_slope', slope),
                         ('adjacent_6_26', adjacent), ('archived_pair', archive)]:
        err = np.rad2deg(wrap(pred-truth))
        if method != 'adjacent_6_26':
            np.testing.assert_allclose(err, prior[method], rtol=0, atol=1e-8)
        ROWS.extend((group, key, j, method, e) for j,e in enumerate(err))

data = pd.DataFrame(ROWS, columns=['group','record','event','method','error_deg'])
assert not data.duplicated(['record','event','method']).any()
result = []
for (group, method), d in data.groupby(['group','method']):
    result.append([group,method,len(d),np.sqrt(np.mean(d.error_deg**2))])
tab = pd.DataFrame(result, columns=['group','method','N','rms_deg'])
assert len(tab)==8
for group,n,expect in [('A',232,[.833,.733,32.190,.693]),('H',320,[.888,4.228,31.948,.770])]:
    part = tab[tab.group==group].set_index('method')
    assert (part.N==n).all()
    np.testing.assert_allclose(part.loc[['adjacent_6_26','archived_pair','pair','pair_slope'],'rms_deg'],
                               expect, atol=.0005, rtol=0)
tab.to_csv(ROOT/'receiver_info.csv', index=False)
print(tab.to_string(index=False))

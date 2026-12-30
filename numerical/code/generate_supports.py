"""Figure 2(a): enumerate vertices of each two-variable covering LP.

This independent floating-point plot check does not decide the strict dual gaps.
See lower/falsify12.py and combine.py for the interval checks.
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

def solve(i, j):
    # Fold k and 64-k. Reduce the numerator modulo 64 to retain exact zeroes.
    rows = np.sin(np.pi * ((np.arange(1,33)[:,None]*[i,j]) % 64)/64)**2
    prices = 4*(np.array([i,j])/64)*(1-np.array([i,j])/64)
    # Include both axes as active constraints. Only nonsingular vertices matter.
    a = np.vstack((rows,np.eye(2)))
    rhs = np.r_[np.ones(32),0.,0.]
    u,v = np.triu_indices(len(a),1)
    det = a[u,0]*a[v,1]-a[u,1]*a[v,0]
    keep = np.abs(det)>1e-13
    u,v,det = u[keep],v[keep],det[keep]
    points = np.column_stack(((rhs[u]*a[v,1]-rhs[v]*a[u,1])/det,
                              (rhs[v]*a[u,0]-rhs[u]*a[v,0])/det))
    feasible = points[np.all(points @ a.T >= rhs-1e-10,axis=1)]
    best = feasible[np.argmin(feasible @ prices)]
    return (i,j,best.sum(),best @ prices)

if __name__=='__main__':
    out=Path(__file__).resolve().parent
    rows=[solve(i,j) for i,j in combinations(range(1,33),2) if i%2 or j%2]
    result=pd.DataFrame(rows,columns=['i','j','weight','cost'])
    assert len(result)==376 and tuple(result.loc[result.cost.idxmin(),['i','j']])==(1,14)
    reference=pd.read_csv(out/'supports_reference.csv')
    pd.testing.assert_frame_equal(result,reference,check_exact=False,rtol=1e-10,atol=1e-11)
    result.to_csv(out/'supports.csv',index=False)
    print('Figure 2(a): regenerated and checked',len(result),'feasible folded supports.')

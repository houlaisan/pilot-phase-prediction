"""Second mesh for the finite critical split. Reads the shipped Arb quadrature code."""
from pathlib import Path
import sys,os
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'numerical'/'proofs'/'crit'))
from importlib import import_module
def main():
    assert __debug__
    import integrate as g
    g.out=P
    # Same analytic ellipses, stricter quadrature and a different interpolation grid.
    g.NT,g.NY,g.Nnodes=45,33,56
    g.ctx.prec=144
    old=g.radial
    def radial(n,t):
        a,b=old(n,t)
        g.ctx.prec=144
        return a,b
    g.radial=radial
    g.sample()
    import global_split as h
    h.out=P
    print('Recheck the global split with a refined angular mesh',flush=True)
    h.main(96)
if __name__=='__main__':main()

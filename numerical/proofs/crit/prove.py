"""Continuous verification from the budget nodes produced by integrate.py."""
from integrate import A,pi,RB,Rg,T,NT,NY,center,width,Nnodes,angles,savecsv,out,csv,ctx,math
def proof():
    assert NT==43 and NY==31 and Nnodes==48 and Kcheck()
    assert RB==4 and (Rg-A('2.15')).contains(0)
    C=A(10)**5;n=Nnodes
    # Cauchy/Chebyshev bounds for exact integrals on the truncated box.
    sample_error=4*C*(2*Rg**(1-2*NT)/(Rg-1)+A(3)**(1-2*NY)/2)+A('1e-24')
    value_error=4*C*RB**(-n)/(1-1/RB)
    z=1/RB
    slope_error=4*C*RB**(-n)*(n*n/(1-z)+2*n*z/(1-z)**2+z*(1+z)/(1-z)**3)/width
    def tail(k):
        return 4*T**(k-1)*(-T*T).exp()/(2-A(k)/T**2)
    errs=[200*tail(4)]+[tail(10)]*3
    de=500*tail(5)
    print('Sample quadrature+mode error',sample_error,'value and slope interpolation remainders',value_error,slope_error,'tails',errs[0],de,errs[1])
    nodes=list(csv.reader((out/'nodes.csv').read_text('utf-8-sig').splitlines()))[1:]
    assert len(nodes)==n
    grid=angles()
    for j,r in enumerate(nodes):
        assert int(r[0])==j and (A(r[1])-(center+width*grid[j].cos())).contains(0)
    coeff=[]
    for i in range(4):
        v=[A(r[2+i])+A(0,sample_error) for r in nodes]
        coeff.append([sum(y*(j*t).cos() for t,y in zip(grid,v))*(1 if j==0 else 2)/n for j in range(n)])
    savecsv('coefficients.csv',[['j','Jp','Jpp','Jppp','Jpppp']]+[[j,*a] for j,a in enumerate(zip(*coeff))])
    def rough(i):
        c=coeff[i]
        return c[0]+A(0,sum(abs(z) for z in c[1:])+value_error+errs[i])
    h=coeff[0]
    dH=(h[1]+A(0,sum(j*j*abs(z) for j,z in list(enumerate(h))[2:])))/width+A(0,slope_error+de)
    def H(x):
        s=(A(x)-center)/width
        assert s.abs_upper()<=1
        q=A(1);r=s;v=h[0]
        for j in range(1,n):v+=h[j]*r;q,r=r,2*s*r-q
        return v+A(0,value_error+errs[0])
    print('Jp,Jpp,Jppp,Jpppp at nominal',*[rough(i) for i in range(4)])
    print('dJp/drho',dH)
    # The pair risk is analytic in split at fixed budget by the concentration change.
    # For all |delta|<=.01 a complex disk of radius 20 gives |J-2|<6.
    a=A('.01')
    curvature=rough(1)+A(0,a*abs(rough(2))+a*a*abs(rough(3))/2+a**3*120*6/(6*20**5))
    edge=a*curvature.lower()-abs(rough(0))
    print('curvature, edge margin',curvature,edge)
    assert dH>A('1.6e-14') and curvature>A('1.4e-9') and edge>A('2e-12')
    print('strict floors',dH.lower(),curvature.lower(),edge.lower())
    cuts=['5800','5900','5927','5927.6891','5927.6893','5928','6000','6100']
    b=[H(x) for x in cuts]
    for x,z in zip(cuts,b):print(x,z)
    assert all(t<0 for t in b[:4]) and all(t>0 for t in b[4:])
    write=[['rho_left','rho_right','H_left','H_right','dH_drho','Jpp_in_tube','min_outer_margin','H_zero_count','stationary_shift_in_tube']]
    for j in range(len(cuts)-1):
        write.append([cuts[j],cuts[j+1],b[j],b[j+1],dH,curvature,edge.lower(),int(j==3),'p*>p0' if j<3 else 'reversal' if j==3 else 'p*<p0'])
    savecsv('segments.csv',write)
def Kcheck():
    from integrate import K
    return K==16 and center==5950 and width==150 and T==8
if __name__=='__main__':proof()

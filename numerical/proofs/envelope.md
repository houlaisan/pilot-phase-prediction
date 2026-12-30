# Continuous energy comparison for Fig. 2(c)

This calculation fixes the nearest-lift receiver of (19), the endpoint split $h:(12+h)$ and $N=12$. Its risk is invariant to the two true angles, so both are set to zero. The result compares that receiver at six sites. It gives no minimax ordering of arbitrary finite-budget receivers. Budgets are 240, 480, 960, 1920, 3840. The horizon is 2 or 10. Sites 1, 5, 7, 11 identify every slope lift and sites 2, 10 leave a harmless twofold ambiguity. Other sites have harmful coincident centers and do not enter either class.

## A one-dimensional risk

Write $r=h/12,\ S=1+2r,\ u=m/12,\ q=P\sin^2 x$ with $0<x<\pi/2$. Endpoint energies are $p_0=(P-q)r/S$ and $p_{12}=(P-q)(1+r)/S$. For endpoint angle errors $a,b$ set $t=(1-u)a+ub$ and $e=(1+r)b-ra$. Write the interior observation as $R e^{i\phi}$, and $\beta=S(2u-1)\sqrt q/P$. The selected lift $j$ minimizes circular distance between $\phi-t$ and $2\pi mj/12$. Denote its signed residual by $\delta$. Then $|\delta|\le\pi/M$, $M=12/\gcd(m,12)$. The corrected phasor is
$$
 e^{i e}e^{2\pi i jh/12}\exp(i\beta R\sin\delta).
$$
Coincident centers give identical predictions and corrections. The limiting risks at the design endpoints use the same decision function by continuity in the energy parameter. They need not represent an optimal two-read receiver.

After factoring out $e^{ie}$ the function of $\phi-t$ acquires a factor $e^{2\pi i h/12}$ on translation by $2\pi m/12$. Thus its nonzero Fourier orders obey $mn\equiv h\bmod12$. At such an order, write $k=(mn-h)/12$. The phase $e-nt$ has coefficients $k-n$ and $1-k$ on $a,b$. Let $F_{d,l}(q)=\mathbb E[R^l e^{id\phi}]$ at energy $q$, with $F_{-d,l}=F_{d,l}$. All are real. With normalized sinc, expanding only on the central sector gives the mean cosine as the sum over these orders of
$$
 F_{k-n,0}(p_0) F_{1-k,0}(p_{12})
 \sum_{l\ge0}\frac{\beta^l F_{|n|,l}(q)}{2^l l!}
 \sum_{j=0}^{l}(-1)^j {l\choose j}\,\mathrm{sinc}((n-l+2j)/M).
$$
The risk for cosine gain $G$ is $2-2G$. The Gaussian radial integral is
$$F_{d,l}=2e^{-q}\int_0^\infty r^{l+1} e^{-r^2} I_d(2r\sqrt q)\,dr.$$
Integrating the power series of $I_d$ yields $F_{0,0}=1$ and $F_{d,0}=\sqrt{\pi q}e^{-q/2}(I_{(d-1)/2}(q/2)+I_{(d+1)/2}(q/2))/2$ for $d>0$. Using the Bessel recurrence in the radial integral and integrating by parts gives, for $d>0$,
$$
 F_{d,1}=\frac{\sqrt q}{2d}[(d+1)F_{d-1,0}+(d-1)F_{d+1,0}],\quad
 F_{d,l+1}=\sqrt q F_{d+1,l}+\tfrac{d+l+1}{2} F_{d,l-1}\quad(l\ge1).
$$
The second identity follows by differentiating $r^{l+1}e^{-r^2}I_d(2r\sqrt q)$. Order zero cannot satisfy the congruence. The code uses exponentially scaled Bessel functions.

## Error budget in exact arithmetic

1. Set $K=\lceil15\sqrt P\rceil$, $y=6/\sqrt P$. Shift the angle in the Gaussian density by $iy$ with sign chosen for decay. The modulus integrates to at most $\exp(P\sinh^2 y)$ by completing the square with displaced mean $\sqrt q\cosh y$. The sector response coefficient has modulus at most one at every radius. Summing both tails bounds omitted risk by $4\exp(P\sinh^2y-(K+1)y)/(1-e^{-y})<10^{-18}$ on the five budgets. This shift acts on the density, without continuing the discontinuous decision.
2. The real-phase Taylor remainder after degree 20 is bounded in expectation per retained order by
$$
 \big[S|2u-1|\sin(\pi/M)(1+\Gamma(11.5)^{1/21}/\sqrt P)\big]^{21}/21!.
$$
This uses the triangle inequality in $L^{21}$ for $R$ and the Rayleigh noise moment. For the six sites the product $S|2u-1|\sin(\pi/M)$ is at most $8/9$. Including the risk factor and all retained orders gives less than $10^{-15}$.
3. On a panel of half-width at most $1/\sqrt P$ the Bernstein ellipse with parameter 4 satisfies $|\Im x|\le b=1.875/\sqrt P$. At fixed observations the decision cells are independent of $x$. Continue the real Gaussian means using $\sin x,\cos x$. The absolute joint density integrates to at most $e^{P\sinh^2 b}$ since the sum of squares of their imaginary parts is $P\sinh^2 b$. The remaining cosine has complex argument from the linear correction alone. Conditional on the endpoints, bound the selected projection by considering all possible lifts, or use the absolute interior radius directly. For the latter, $R\le\sqrt P\cosh b+|Z|$ in the shifted real Gaussian, with $Z$ standard circular noise. At $t=S\sinh b/\sqrt P$, $\mathbb E e^{t|Z|}\le2e^{t^2/2}$ by $t|Z|\le(t^2+|Z|^2)/2$. The integrand is dominated on each compact ellipse. The resulting analytic risk has modulus bounded by
$$
 e^{P\sinh^2 b}\big[2+4\exp(S\sinh b\cosh b+t^2/2)\big]<300.
$$
Using 25 first-kind roots, the degree-24 uniform interpolation error is below $4(300)4^{-24}/3$. Even a factor 50 on node errors suffices, since the discrete cosine representation bounds the interpolation operator by $1+2(24)$.
4. Check both ends and all real derivative roots of each interpolant. Independently bound it on each subinterval by the smaller endpoint value minus $H(\Delta x)^2/8$ in local coordinates. For Chebyshev coefficients $c_j$, $H=\sum |c_j|j^2(j^2-1)/3$ bounds the second derivative. Bisect until every lower bound is within $10^{-11}$ of the candidate or higher. Including twice the uniform error gives less than $2\cdot10^{-11}$ risk gap **before roundoff**. No interval claim is made for library floating-point evaluation or for the optimizer coordinate.

## Independent evidence

The 1,680 panels retain coefficients, candidate, lower bound and three independent abscissas each in pieces.csv.gz. The check uses degree 24 in the exponential and $17\sqrt P$ frequency truncation. Separately, independent_energy.py integrates the projected endpoint densities by FFT, the interior radius and sector by 128 and 400 Gauss–Legendre nodes, with frequency cutoff 1100. At 60 site minima the largest absolute difference is below $7\cdot10^{-14}$. The simulation uses 32 independent seeds 113001–113032 of 131072 paired complex-noise draws with uniform phases and slopes. It computes distances to candidate predictions directly and uses the same draws before and after correction. The paired t intervals and signed-rank results in mc.csv describe simulation variation alone. Equalizing both energies at the site-11 value changes both signs at 480. Equalizing at the site-10 value preserves the site-10 preference. This distinction matters when using the finite comparison to interpret the asymptotic gcd result.

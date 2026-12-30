# Joint energy comparison in Section VI

We optimize a fixed receiver, equation (19), at P=480 with N=12 and h=2,10. The two site classes are {1,5,7,11} and {2,10}. Within a class the choice is over those sites and the entire power simplex. The original one-parameter comparison remains in Figure 2(c). Powers are in forward time, unlike the finite upper certificate.

## Risk surface

Write $r=h/12,\ S=1+2r,\ u=m/12,\ q=P\sin^2 x$ with $0<x<\pi/2$. Endpoint energies are $p_0=(P-q)\sin^2 y$ and $p_{12}=(P-q)\cos^2 y$, $0<y<\pi/2$. For endpoint angle errors $a,b$ set $t=(1-u)a+ub$ and $e=(1+r)b-ra$. Write the interior observation as $R e^{i\phi}$, and $\beta=S(2u-1)\sqrt q/P$. The selected lift $j$ minimizes circular distance between $\phi-t$ and $2\pi mj/12$. Denote its signed residual by $\delta$. Then $|\delta|\le\pi/M$, $M=12/\gcd(m,12)$. The corrected phasor is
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

1. Set $K=\lceil15\sqrt P\rceil$, $y=6/\sqrt P$. Shift the angle in the Gaussian density by $iy$ with sign chosen for decay. The modulus integrates to at most $\exp(P\sinh^2 y)$ by completing the square with displaced mean $\sqrt q\cosh y$. The sector response coefficient has modulus at most one at every radius. Summing both tails bounds omitted risk by $4\exp(P\sinh^2y-(K+1)y)/(1-e^{-y})<10^{-18}$ at this budget. This shift acts on the density, without continuing the discontinuous decision.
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
In the new endpoint angle $y$ the decision is fixed at fixed observations. Only the endpoint densities change, so the corresponding bound on modulus is $4e^{P\sinh^2 b}<300$. The tensor error is at most $(1+49)4(300)4^{-24}/3+49^2(10^{-15}+10^{-18})<8\cdot10^{-11}$ by inserting the two interpolation operators successively. Uniform integrable domination gives the extension up to the edges. Energy zero is interpreted by continuity with the same estimator.
4. On each of $18^2$ panels the sum of nonconstant absolute coefficients bounds deviation from the constant term. For remaining boxes compute $H_x=\sum |c_{ij}|i^2(i^2-1)/3$ and the analogous $H_y$. Two successive chord interpolations bound the polynomial from below by its minimum corner value minus $(H_x\Delta x^2+H_y\Delta y^2)/8$ in local coordinates. Split along the larger contribution. All 3,888 panels have a lower bound at least the candidate value minus $1.001\cdot10^{-9}$. With the interpolation and node errors included the risk gap is below $2\cdot10^{-9}$ before roundoff. Library floating-point evaluations and candidate coordinates are not interval certified.

## Independent checks

At all 12 minima, cross.py evaluates separate FFT endpoint densities and 128 by 400 Gauss–Legendre nodes in the interior radius and angle. Absolute disagreement was below $3.1\cdot10^{-15}$. In increasing horizon order the winning sites were 11 and 10 for full and target resolution. Compare the site-specific optima, both fixed at site 11, both fixed at site 10, then the swapped powers. All three powers travel together. The paired simulation shares the same complex noises and true parameters across cases. Seeds 124001–124032 each give 131072 draws. It enumerates physical lifts and saves both the raw and corrected losses. See paired_paths.csv and mc.csv. The intervals concern independent simulation seeds only. Before correction the full split gives the opposite ranking at both horizons. A site-only claim would ignore this intervention.

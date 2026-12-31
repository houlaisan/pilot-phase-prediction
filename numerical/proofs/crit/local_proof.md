# One crossing of the locally optimal first energy

All bounds below refer to the Bayes risk of two fixed endpoint observations. Fix $N=2$, $h=1$, $Nc=0.95\pi$, $\alpha=0.3$, a uniform phase and the shrinking Gaussian slope prior in Supplement S-V, Theorem 3. Let $J(p;\rho)$ denote that risk at first energy $p$, second energy $q=0.4\rho-p$, with total budget $\rho$. Define $p_0=\rho/10$ and $H(\rho)=J_p(p_0;\rho)$.

**Result.** For every real $5800\le\rho\le6100$, $H'(\rho)>1.6\cdot10^{-14}$. Throughout $|p-p_0|\le0.01$, $J_{pp}>1.4\cdot10^{-9}$ and the slopes at the left and right boundaries are strictly negative and positive, respectively. The unique minimum in that neighborhood passes from above $p_0$ to below it once. Its crossing budget lies strictly between 5927.6891 and 5927.6893. This result is local in split and limited to the stated interval in budget.

Run `python -B integrate.py`, then `python -B prove.py` with python-flint 0.9.0 and NumPy. The first program creates interval nodes and verifies the analytic domain. The second bounds the entire continuous interval. Both require assertions enabled. The separate floating-point check uses SciPy and is not used as proof.

## 1. Fixed-concentration differentiation

Let $r,s$ be the observed radii, $z=2\sqrt p\,r$, $w=2\sqrt q\,s$, $b=3/2$, $g=\log(\rho)/(Nc)^2$ and $\theta=1/(4g)$. Put $U_j(z)=\sqrt{2\pi z}\,e^{-z}I_{|j|}(z)$. Conditional phase errors given the radii are independent von Mises variables. The prediction moment relative to the first measured phase is $e^{i(bN\omega-U)}$ for first angle error $U$. Fourier analysis in the observed phase difference $N\omega+V_1-U$ gives orders $n-1,n$ in the two Bessel factors. Using $\xi=\pi-y$ for $0\le y\le\pi$ and factoring out $e^{iby}$ gives
$$M=\sum_{n\in\mathbb Z}e^{-\theta k^2+ik(\pi-\xi)}U_{n-1}(z)U_n(w),\qquad k=n-b.$$
The other half period has the same modulus. Set $t=r-\sqrt p$, $u=s-\sqrt q$, $A_p=r/\sqrt p$, $A_q=s/\sqrt q$, $d\nu(t)=e^{-t^2}dt/\sqrt\pi$ with $r>0$, and use the analogous measure for $s>0$. The gain $1-J/2$ integrates $\sqrt{A_p A_q}|M|$ under $d\nu(t)d\nu(u)d\xi/\pi$.

**Take split derivatives before centering the radii.** At fixed $z,w$ the entire split dependence of the gain density is proportional to
$$\frac{1}{pq}\exp[-p-q-z^2/(4p)-w^2/(4q)].$$
Consequently its log derivatives of orders $j\ge1$ are
$$s_j=(-1)^{j-1}(j-1)!\left[\frac{j A_p^2-1/p}{p^{j-1}}+(-1)^j\frac{j A_q^2-1/q}{q^{j-1}}\right].$$
Writing $s_1,s_2,s_3,s_4=a,d,e,f$ in that order, the multipliers for the first four derivatives of the density are
$$Q_1=a,\quad Q_2=a^2+d,\quad Q_3=a^3+3ad+e,\quad Q_4=a^4+6a^2d+3d^2+4ae+f.$$
Thus $J_{p^j}$ integrates $-2Q_j\sqrt{A_p A_q}|M|$ under the centered measures above. The modulus itself does not undergo split differentiation in the fixed-concentration variables.

For complex split $p+\delta,q-\delta$ the gain continues analytically by the same density since the kernel at fixed concentrations is independent of split. On compact sets with both real parts positive the Gaussian factors in $z,w$ dominate all split derivatives. If $a_1=p+\delta,a_2=q-\delta$, bounding the gain by the radial observation density gives
$$|J-2|\le 2\prod_{i=1}^2 \frac{|a_i|}{\Re a_i}\exp\{(\Im a_i)^2/\Re a_i\}.$$
Indeed, replace the conditional phasor mean by one and integrate $zI_0(z)e^{-z^2\Re a_i/(4|a_i|^2)}/(2|a_i|)$, including $e^{-\Re a_i}$. This is the normalized real radial integral at energy $|a_i|^2/\Re a_i$ times the displayed factor. For any real split in the stated neighborhood and $|\delta|=20$, the bound is below 6. Cauchy's estimate therefore gives $|J_{p^5}|\le 6\cdot5!/20^5$.

## 2. Tails and the budget derivative

Let $T=8$ and $X=\max(|t|,|u|)$. The box $X\le T$ lies strictly inside the radial domain. On $X\ge T$ over the real budget interval, $|s_1|\le0.021X^2$, $|s_j|\le(0.03X^2)^j$ for $2\le j\le4$ by substitution. Express $\sqrt{A_p A_q}M$ using $L_n(z)=e^{-z}I_n(z)$ instead of $U_n$, with prefactor $4\pi rs\le600X^2$. Here $|L_n|\le1$, $|L'_n|\le2$, and the sums over half-integers of $e^{-k^2/4}$ and $k^2 e^{-k^2/4}$ are below 4 and 8 respectively (sum the first 16 pairs and bound the remainder geometrically). The absolute integrands, excluding the normalized measures, are bounded by $200X^4$ for $H$ and by $X^{10}$ for orders 2 through 4.

For the budget derivative use fixed $t,u$ along the nominal line. We have $|\dot z|+|\dot w|\le0.8+0.012 X$, $|\dot\theta|<0.00003$, $|(4\pi rs)^{\cdot}|\le X$, and $|\dot s_1|\le0.021X^2/5800$. The derivative of the prefactored Fourier sum is bounded by $5000X^3$, so the absolute derivative integrand for H is below $500X^5$. The modulus is Lipschitz and its zeros occur on angular null sets since the Fourier series is analytic with nonzero coefficients whenever both radii are positive. Extension by zero beyond the moving lower radial limits adds no boundary term because $rs$ vanishes there. The same polynomial bounds on a small budget neighborhood justify differentiation by dominated convergence. For all the above tails use
$$\tau_j=4T^{j-1}e^{-T^2}/(2-j/T^2).$$
This bounds the normalized integral of $X^j$ outside the box by partitioning according to the larger coordinate and applying $(T+x)^j\le T^je^{jx/T}$ on each tail. The four tail bounds used are $200\tau_4$, $\tau_{10}$ for orders 2–4, and $500\tau_5$ for the derivative of H.

## 3. Analytic box and absence of hidden zeros

The next steps concern the box integral before discarding any Fourier modes. Scale $\rho=5950+150x$. Use Bernstein ellipses of parameters 4 in $x$, 2.15 in each centered radius rescaled by T and 3 on each affine angular panel. Put $\beta=150(4+1/4)/(2\cdot5950)$, $r_T=T(2.15+1/2.15)/2$. For reference energies $P_1=595,P_2=1785$, the relative changes of $z,w$ from $2P_1,2P_2$ have moduli at most
$$H_i=\beta+r_T\sqrt{(1+\beta)/P_i}.$$
The integrator verifies $H_1<0.494,H_2<0.308$. With $l=\log5950$, $d=-\log(1-\beta)$, $|\theta-\theta_0|\le\varepsilon=(Nc)^2d/[4l(l-d)]$, where $\theta_0=(Nc)^2/(4l)$ and $\theta_0-\varepsilon>1/4$. Each angular disk radius $s$ is five sixths of the panel width and at most 1/2. Principal square roots of the radial factors are analytic.

On these domains $\Re z,\Re w>145$, $|z|,|w|<5500$, and $|U_j(z)|\le(\pi/2)\sqrt{|z|/\Re z}<4$ using $1-\cos a\ge2a^2/\pi^2$. The discarded complex-domain Fourier tail beyond $|k|=15.5$ is below $10^{-20}$ by geometric comparison with $16e^{-k^2/4+|k|/2}$. The retained modes are used for a nonzero test as follows.

- For orders zero and one use $\sqrt{z/\pi}\int_0^2 e^{-zx}T_j(1-x)x^{-1/2}(1-x/2)^{-1/2}\,dx$, where $T_j$ is a Chebyshev polynomial. Retain terms up to degree nine in the polynomial multiplying $x^{-1/2}$. On $[0,1]$ the binomial remainder including multiplication by $1-x$ for order one is at most $4(x/2)^{10}$. Extending the polynomial integral to infinity and bounding the tail of the true integral adds at most $4\sqrt{|z|/\pi}e^{-Y}/(Y-9)+\sqrt{2\pi|z|}e^{-Y}<10^{-22}$, where $Y=2P_i(1-H_i)$. The resulting reciprocal polynomial has error at most $16(19!!)/(4Y)^{10}+10^{-22}$. Propagate via $U_{j+1}=U_{j-1}-2jU_j/z$, adding the dropped degree-ten term. The retained absolute polynomial sums are below 10. The product error is bounded by 11 times the sum of the two errors.
- Pair $k=\pm(i+1/2)$, $i=0,\ldots,15$. The real and imaginary components use $(-1)^i\sin(k\xi)$ times the sum, and $(-1)^i\cos(k\xi)$ times the difference, of the two respective radial products for positive k. Extend these real components analytically, forming $M_+,M_-$ by combining them with $\pm i$. At the panel center and reference energies let $A_0$ be the nominal polynomial magnitude. For reciprocal powers of degrees $a,b$, $B=(1-H_1)^{-a}(1-H_2)^{-b}$ bounds their product and $B-1$ bounds its departure from one in the binomial expansion. The zero-order perturbation uses the coefficient modulus times $B-1$.
- To vary both budget and angle, expand $\exp(-ik\Delta\xi-k^2\Delta\theta)$. Its majorant coefficients $a_j$ are generated by $\exp(sx+\varepsilon x^2)$. Since total degree j in k always has the parity of the angular derivative, the paired sine and cosine coefficient arrays at each order are the jth angle derivatives up to a common scalar bounded by $a_j$. Sum componentwise absolute bounds with B through degree 17. Bound the remaining error by
$$200\sum_{0<k\le15.5}e^{-\theta_0 k^2}\left[e^{sk+\varepsilon k^2}-\sum_{j=0}^{17}a_j k^j\right].$$
- Add the reciprocal approximation errors and full mode tail. An angular panel passes only if $A_0>10^{-6}$ and both deviations are below $0.93A_0$. All 32 panels pass. Hence an analytic branch of $\sqrt{M_+M_-}$ exists on each product domain and agrees with the positive modulus on the real box.

The complex integrands are bounded by $C=10^5$ before the normalized weights. Indeed $|\sqrt{A_p A_q}|<2$, the extended mode sum is bounded by $16\sum e^{-k^2/4+|k|/2}<160$, and direct substitution gives $|s_1|<2$, $|s_j|<0.03$ for $j=2,3,4$, hence $|Q_j|<25$. At real quadrature nodes dropping the high modes costs less than $10^{-24}$ in the integral since $\sum_{|k|>15.5} e^{-k^2/4}<6\cdot10^{-30}$. The reciprocal polynomials were only used for validation. The quadrature evaluates the retained Bessel terms directly with Arb.

## 4. Continuous enclosure and local minimum

A positive Gaussian rule of order m exact through degree $2m-1$ has error at most $4CR^{1-2m}/(R-1)$ per unit measure mass on an ellipse of parameter R by truncating the Chebyshev series. Apply this bound additively to the two order-43 truncated Gaussian radius rules and the panelwise order-31 Legendre angle rules. The radial rule uses 3072-bit interval moments. Monic orthogonal polynomials follow the symmetric three-term recurrence, with $\int x^j p_j\,d\nu=\|p_j\|^2$. Machine eigenvalues only seed Newton iteration. Distinct brackets with strict sign changes verify all roots, and the weights $\|p_{m-1}\|^2/[p'_m(x)p_{m-1}(x)]$ are enclosed and positive. All remaining computations use 112-bit balls. Mode and quadrature error per sample together are below $4.11\cdot10^{-23}$.

At the 48 roots of $T_n(x)$, $n=48$, interpolate each box integral by the discrete cosine transform, with the full sample error added **before** transformation. The true series coefficients are bounded by $2C4^{-j}$. Each omitted $T_j$ aliases at these roots to zero or $\pm T_i$, $i<n$, agreeing in magnitude at most one. Since $|T_j'|\le j^2$ on the interval, add the uniform remainders
$$E_0=4C\sum_{j=n}^{\infty}4^{-j},\qquad E_1=\frac{4C}{150}\sum_{j=n}^{\infty}j^2 4^{-j}.$$
For H, bound the derivative of its interpolant below by $(c_1-\sum_{j\ge2}j^2|c_j|)/150$. Subtract $E_1$ and the slope tail from section 2. The certified lower bound exceeds $1.61\cdot10^{-14}$. Point values use the same coefficient intervals, $E_0$ and the value tail. At 5927.6891 and 5927.6893 they are respectively negative and positive, establishing the single crossing on the full stated interval.

For all four nominal derivatives use $c_0\pm\sum_{j\ge1}|c_j|$, enlarged by $E_0$ and the corresponding radius tails. With $\delta=0.01$, enlarge the second derivative interval further by $\delta |J_{ppp}|+\delta^2|J_{pppp}|/2+\delta^3(6\cdot5!/20^5)/6$ using section 1. The resulting lower endpoint exceeds $1.4227\cdot10^{-9}$. Its product with $\delta$ exceeds the upper bound on $|H|$ by more than $1.08\cdot10^{-11}$. Thus every neighborhood has opposite endpoint slopes and exactly one local minimum. Its offset has the sign opposite to H, which establishes the claimed unique reversal. No exclusion is made outside this split neighborhood or outside the specified budget interval.

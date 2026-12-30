# Global split exclusion for the finite-budget crossing

Consider the Gaussian instance $N=2$, $h=1$, $Nc=0.95\pi$, $\alpha=0.3$, $\sigma=c/\sqrt{2\log\rho}$ with uniform initial phase and $5800\le\rho\le6100$. Let $g=\log\rho/(Nc)^2<1$, $B=0.4\rho$, $p_0=\rho/10$, $q=B-p$ and $f=p/B$. The endpoint-pair Bayes risk $J$ uses a unit-modulus decision and squared chord loss.

**Claim.** At every real budget in this interval the minimizer on $[0,B]$ is unique and satisfies $|p_*-p_0|<0.01$. Its offset changes from positive to negative exactly once, at a budget strictly between 5927.6891 and 5927.6893. Section 6 also excludes every other preplanned schedule on this integer grid. No statement about finite-budget optimality for data-dependent decisions or budgets outside this interval follows.

## 1. Exterior splits and endpoints

The directional score inequality of (4) applies to the Gaussian slope by integration by parts on the line. The phase boundary terms cancel by periodicity. With $v=(-1/2,3/2)^T$, $u=(1,-1)^T$ the information is $2\operatorname{diag}(p,q)+2guu^T$ and its inverse form at $v$ is
$$x=\frac{1}{2B}\left[1+\frac{(1/2+f)^2}{f(1-f)+g/B}\right].$$
The information is positive definite even at $p=0$ or $q=0$. The sign of the derivative of the fraction is the sign of $2f-1/2+2g/B$. On $[0,.15]$ and $[.38,1]$ its minimum occurs at the inner boundary $t=.15,.38$, respectively. Put $d=(1/2+t)^2/[t(1-t)+1/2320]-3>0$. Then $x\ge (4+d)/(2B)$. Applying the increasing $F$ in (4) at this smaller argument and using $F(x)\ge x-x^2$ gives
$$J-2/B\ge d/4880-[(4+d)/4640]^2>5.67\cdot10^{-5}.$$
Independently, a single measured phase is uniform and independent of the slope. Even perfect knowledge of this phase leaves risk $2(1-e^{-k^2/(4g)})$ with $k=1/2$ at $p=0$ and $k=3/2$ at $q=0$. Both exterior intervals and both endpoints are recorded in `exterior.csv`.

## 2. A complex split disk on the central interval

Assume $.15\le f\le.38$. Thus $348\le p\le927.2$, $1438.4\le q\le2074$. Use the notation of [the local calculation](local_proof.md), §1, and set $H=\sqrt{(1+t/\sqrt p)(1+u/\sqrt q)}$. A bar denotes integration in $\xi$ under $d\xi/\pi$ on $[0,\pi]$. Write $\theta=1/(4g)$ and let $\Phi$ denote the Fourier kernel with both radial factors set to one. With $k$ running over all half-integers,
$$M=\sum_k e^{-\theta k^2+ik(\pi-\xi)}U_{k+1/2}(z)U_{k+3/2}(w),\qquad
\Phi=\sum_k e^{-\theta k^2+ik(\pi-\xi)}.$$
Use the real and imaginary components $R,I$ of $M$ on real splits, extended separately to complex splits. At real splits the radial density integrates to one, $\int H U_0(z)U_0(w)\,d\nu(t)d\nu(u)=1$. Hence with $C=2(1-\bar\Phi)$,
$$J-C=2\int H\left[U_0(z)U_0(w)\bar\Phi-\overline{\sqrt{R^2+I^2}}\right]\,d\nu(t)d\nu(u).$$

Multiply the integrand by $\chi(t)\chi(u)$, where $\chi$ is one on $|t|\le6.5$, zero for $|t|\ge7$, and $1-3v^2+2v^3$ for $v=2(|t|-6.5)\in[0,1]$. Denote the discarded integral by $L$. Only the retained integral uses complex splits $P=p+\delta$, $Q=q-\delta$, $|\delta|\le p/4$ at fixed centered radii. Set $z=2(P+t\sqrt P)$, $w=2(Q+u\sqrt Q)$ and use the same substitution in $H$.

For $X=\max(|t|,|u|)$ split at $0,1,2,3,5,7$. For an upper edge $b_s$, a reference energy $A\in[A_-,A_+]$ and relative change at most $r$, the corresponding concentration satisfies
$$Z_- =2[A_-(1-r)-b_s\sqrt{A_-(1+r)}]\le\Re z,\quad |z|\le Z_+=2[A_+(1+r)+b_s\sqrt{A_+(1+r)}].$$
The expression for the lower bound increases in $A$. With $\lambda=b_s/\sqrt{A_-(1-r)}$, the argument is at most $\arcsin r+\arctan[\lambda\sin((\arcsin r)/2)/(1-\lambda)]$ in absolute value. Use $r=1/4,927.2/(4\cdot1438.4)$ for $p,q$. Throughout, the real parts exceed 230, the moduli are below 6000 and the absolute arguments are below 0.4. The product of the two bounds $\sqrt{1+\lambda}$ controls $|H|$. See `slabs.csv`.

## 3. Reciprocal expansions and the square-root branch

For $U_j(z)=\sqrt{2\pi z}e^{-z}I_{|j|}(z)$ use the degree-nine reciprocal expansion of [the local calculation](local_proof.md), §3. Here $|U_j|\le(\pi/2)\sqrt{|z|/\Re z}<2$. At $Z_->230$ the same integral estimate gives the starting error $16(19!!)/(4Z_-)^{10}+10^{-22}$ for orders 0 and 1. The recursion $U_{j+1}=U_{j-1}-2jU_j/z$ includes the dropped degree-ten term at each step. All absolute polynomial sums are below 10. Multiply the sum of both errors by 11 for a product bound. The modes $|k|\ge16.5$ with an angular derivative and an extra factor 100 cost below $10^{-24}$ by geometric summation.

Let $\Phi_K$ use the first 16 positive and negative pairs. At $k=i+1/2>0$ the two radial products use orders $(i+1,i+2)$ and $(i,|i-1|)$. Multiply their sum and difference by $(-1)^ie^{-\theta k^2}$ times $\sin(k\xi)$ and $\cos(k\xi)$ respectively for $R,I$. In particular the leading real term is $\Phi_K$, and the first imaginary term is $-\eta\Phi_K'$ where $\eta=1/(2z)+3/(2w)$.

On each angular interval use midpoint $\xi_0$, half-width $s$, and midpoint $\theta_0$ and half-width $\epsilon$ of the entire heat-parameter range. In the expansion of $\exp(-ik\Delta\xi-k^2\Delta\theta)$ all contributions at degree $j$ in $k$ have the same angular parity. Their common scalar has magnitude bounded by $c_j=[x^j]\exp(sx+\epsilon x^2)$. Sum the signed Fourier coefficients at each degree before applying the absolute bound. For each of $R,I,R'$ the remainder after degree 18 is at most
$$200\sum_{0<k\le15.5}e^{-\theta_0 k^2}\max(1,k)
\left[\exp(sk+\epsilon k^2)-\sum_{j=0}^{18}c_j k^j\right].$$
The factor 200 covers the two radial products. The interval calculation uses 82 angular panels for each of five radial shells. All stated inequalities include reciprocal errors, angular remainders and missing modes.

* For $.03\le\xi\le\pi$, $\Phi_K>0$, $|R-\Phi_K|<.22\Phi_K$, $a_s=|I|/|R|<.55$. The branch $R\sqrt{1+(I/R)^2}$ is analytic on the disk. The absolute correction to $R$ is at most $|I|^2/(|R|(1+\sqrt{1-a_s^2}))$.
* For $0\le\xi\le.03$, $\Phi_K'>0$, $|R'-\Phi_K'|<.22\Phi_K'$. Both real terms vanish at zero, so integration gives $|R-\Phi_K|\le.22\Phi_K$. The program takes cumulative derivative minima from zero on these panels. Also $|I+\eta\Phi_K'|<.28|\eta|\Phi_K'$. To check this latter inequality, remove $1/z$ from each higher term containing it and $1/w$ from every remaining term. If their absolute sums are $u_1,u_2$, divide by $|\eta|\ge\cos(.4)(.5/|z|+1.5/|w|)$ to obtain the bound $\max(2u_1,2u_2/3)/\cos(.4)$. Add the remaining errors divided by the lower bound on $|\eta|$. Consequently $|\arg R|\le\arcsin(.22)$ away from zero and $|\arg(-I)|\le.4+\arcsin(.28)<.685$. In particular $\Re(R^2+I^2)\ge\cos(1.37)(|R|^2+|I|^2)>0$. The principal square root has argument of magnitude below .685, so its sum with $R$ has magnitude at least $\max(|R|,|I|/3)$. The correction is bounded by $3|I|$ and, when $R\ne0$, also by $|I|^2/|R|$.

Both choices agree with the real modulus. Summing these corrections against angular lengths and the radial bounds $2\sup|H|[\operatorname{erf}^2(b_s)-\operatorname{erf}^2(b_{s-1})]$ costs below $7.251\cdot10^{-6}$. The panel enclosures are in `angle_bounds.csv`. At the real nominal split this correction decreases risk, so its upper contribution is zero.

## 4. Mean real part, radial averaging and tails

The first two nonconstant terms of $U_0(z)U_0(w)\bar\Phi-\bar R$ are $a/z+b/w$. From $U_j=1+(1-4j^2)/(8z)+\cdots$ and $\Phi'(\pi)=0$,
$$a=\bar\Phi/8+\Phi'(0)/(2\pi)>.125,\qquad b=a+\bar\Phi>1.125.$$
The code integrates the paired sines as $1/(\pi k)$, with the common $\theta$ expansion through degree 18. Its remaining error on retained products is below $10^{-30}$. The enclosure of $\bar\Phi$ adds $10^{-23}$ and those of $a,b$ add $10^{-22}$ for the full series. For the higher degrees, sum each absolute coefficient divided by the appropriate concentration lower bounds. Add three times the shell product-error sum, covering also the $U_0U_0$ term, and $10^{-16}$ for the integrated series tails. With the same shell masses the higher real terms contribute below $8.0\cdot10^{-7}$.

The leading integrand $2H(a/z+b/w)$ equals
$$\frac aP(1+t/\sqrt P)^{-1/2}(1+u/\sqrt Q)^{1/2}
+\frac bQ(1+t/\sqrt P)^{1/2}(1+u/\sqrt Q)^{-1/2}.$$
Each radial integral is symmetric on the retained domain. The absolute even coefficients at powers 2 and 4 are $(3/8,35/128)$ for exponent $-1/2$ and $(1/8,5/128)$ for exponent $1/2$. Subsequent coefficients decrease. For a lower bound $D$ on the energy modulus, bound the error from one by $[c_2+c_4(49/D)/(1-49/D)]/(2D)+10^{-18}$ using the second moment $1/2$ and the missing Gaussian mass. The two products thus differ after integration from $a/P+b/Q$ by less than $8.19\cdot10^{-7}$.

The discarded real integral $L$ requires a separate derivative bound. Hold concentrations fixed before taking derivatives, as in [the local calculation](local_proof.md), §1. On $X\ge T=6.5$ the log score and second density multiplier satisfy $|s_1|\le.031X^2$, $|s_1^2+s_2|\le.0012X^4$. At the cut, $|dt/dp|\le1/\sqrt p+7/(2p)$ and $|d^2t/dp^2|\le p^{-3/2}+21/(4p^2)$, with analogous bounds for $u$. Since $|\chi'|\le3$, $|\chi''|\le24$ almost everywhere and $\chi'$ is Lipschitz, the product cut derivatives are bounded by .4 and .3. At fixed concentrations the angular factor is constant under split differentiation. Its average modulus is at most $U_0(z)U_0(w)$ by conditioning. The real integrand of $J-C$ is therefore bounded by $3X$ since $H\le.21X$ and $|U_0|\le\pi/2$. Its discarded second derivative after multiplying by the cut complement is bounded by $.02X^5$ using the product rule. These bounds are integrable and cut boundaries have zero measure. With $\tau_j=4T^{j-1}e^{-T^2}/(2-j/T^2)$ as in §2 of the local calculation,
$$|L|\le3\tau_1,\qquad |L''|\le.02\tau_5<10^{-15}.$$

## 5. Comparison and strict curvature

Combining the bounds gives $J=C+a/p+b/q+E$ with $E=E_{\rm cut}+L$. On the disk $|E_{\rm cut}|<9\cdot10^{-6}$. For the nominal risk drop the nonpositive imaginary correction and use $.125/p_0+1.125/(B-p_0)=2/B$. In particular
$$J(p_0)-2/B\le C+|a-.125|/580+|b-1.125|/1740+8.0\cdot10^{-7}+8.19\cdot10^{-7}+3\tau_1<4.97\cdot10^{-5}.$$
Together with §1 this excludes the entire exterior by risk. By Cauchy's estimate $|E''|\le2(9\cdot10^{-6})/(p/4)^2+10^{-15}$. On $i\le p\le i+1$ use $q\le2440-i$. For every integer $348\le i\le927$,
$$J''\ge\frac{.25}{(i+1)^3}+\frac{2.25}{(2440-i)^3}-\frac{2(9\cdot10^{-6})}{(i/4)^2}-10^{-15}>5.4\cdot10^{-10}.$$
See `curvature.csv` for all 580 interval checks with the full and rounded constants. These intervals cover the middle continuously.

The recomputed [local certificate](local_proof.md) encloses opposite slopes at $p_0\pm.01$ and gives $d[J_p(\rho/10;\rho)]/d\rho>1.6\cdot10^{-14}$ on the entire budget interval. The central strict convexity promotes that stationary point to the unique central minimum. The strict exterior risk gaps promote it to the unique global minimum on $[0,B]$. Its offset has sign opposite to $J_p(p_0;\rho)$, whose two signs at the bracket boundaries are certified in `segments.csv`. There is no need to count stationary points of larger risk in the exterior.

## 6. Other preplanned schedules

On the integer grid there are only three possible times. For a phase perturbation $v(t)=at+b_1$ the information is $2\sum_t p_t v(t)^2+8ga^2$ and the target derivative is $v(3)$. For a unit-spacing pair starting at $i$, take $v(t)=2(t-i)-1$. The risk is at least $F(9/(2B+32g))>.0018$. For the triple take $v(t)=t-1$. The risk is at least $F(4/(2B_3+8g))>.0032$. A single observation leaves slope uncertainty of cost at least $2(1-e^{-1/(16g)})>.12$. The zero-observation risk is 2. The nominal risk satisfies $J(p_0)<.000912$. If a fixed endpoint pair leaves slack, both full-budget completions obtained by spending all slack on either endpoint have no greater risk by Gaussian degradation. At least one of those two distinct splits is strictly suboptimal. This excludes slack at a minimizer. See `preplanned.csv`.

## Reproduction

Use the fixed case in the opening paragraph and the versions in the package root requirements.txt. All mathematical inputs are constants in the scripts. Keep Python assertions enabled. Run in this directory.

```text
python -B integrate.py
python -B prove.py
python -B global_split.py
python -B preplanned.py
python -B independent.py
python -B check_global.py
```

The first four commands give the interval proofs. The last two test implementation differences using floating-point methods. In particular `check_global.py` integrates scaled Bessel functions without any reciprocal approximation or split cutoff, compares direct matrix inversion to the scalar score bound, and tests curvature by centered finite differences of a separately differentiated direction. The 76 test cases include 48 central splits. Their minimum observed curvature exceeds the corresponding certified lower bound by more than $3.28\cdot10^{-10}$. Only the interval inequalities establish the continuum result.


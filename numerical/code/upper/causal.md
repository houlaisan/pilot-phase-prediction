# Finite critical equality for causal scheduling

This argument uses only the endpoint-split part of the accompanying global certificate in `crit/proof.md` and its local proof. The notation is $N=2$, $h=1$, $Nc=.95\pi$, $\alpha=.3$, $\sigma=c/\sqrt{2\log\rho}$, $5800\le\rho\le6100$, $g=g_0=1/(8\sigma^2)\in(.97,1)$, $B_2=.4\rho$, $p_0=B_3=.1\rho$. Times increase strictly on the integer grid and every path pays its full count charge. The phase is uniform and independent of the Gaussian slope. Decisions have unit modulus.

**Claim.** Throughout this interval $R_{\rm seq}=R_{\rm count}=R_{\rm plan}=J(p_*)$, where $p_*$ is the unique optimal first energy for the full endpoint pair. In particular all three criteria share the previously established crossing, $5927.6891<\rho<5927.6893$. This conclusion concerns this instance throughout the stated interval. It gives no transition outside that interval.

## Ingredients from the endpoint proof

For $p\in[0,B_2]$ let $J(p)$ denote Bayes risk for reads of energies $p,q=B_2-p$ at times 0 and 2. The endpoint proof gives $J(p_*)\le J(p_0)<.000912$, $|p_*-p_0|<.01$, and $J(p)-J(p_*)>7\cdot10^{-6}$ outside $.15<p/B_2<.38$. In the central interval $J''>5.4\cdot10^{-10}$. Therefore for $|p-p_0|\ge1$ the risk gap is at least
$$\min\left(7\cdot10^{-6},\,\tfrac12\cdot5.4\cdot10^{-10}(.99)^2\right)=2.64627\cdot10^{-10}.$$

## 1. Conditional alternatives

Randomization of the initial action can be conditioned upon. Any policy starting at time 1 or later is dominated by granting two observations at times 1 and 2 with total energy $B_1=.7\rho$. If acting first at time 1, keep its energy and give all remaining energy to time 2, simulating any decision to stop or use a smaller energy by discarding or degrading that observation. A policy starting at 2 may take zero energy at 1. Direction $v(t)=2(t-1)-1$ in the score inequality gives risk at least $F(9/(2B_1+32g))>.001$ with $F(x)=2x/(1+x+\sqrt{1+2x})$. Zero observations give risk 2.

Suppose the first read is at 0 with energy $p$. Condition on that observation. Let $A$ be its phase and $s=\sqrt p\,|Y_0|$. The posterior phase is von Mises with center $A$ and concentration $2s$, independently of the original slope. Its Fisher information is at most $2s$. Stopping has risk at least $2(1-e^{-9/(16g)})>.86$ even if the phase is known. This also excludes $p>B_2$.

For $q=B_2-p\ge0$ and $L=B_3-p$, the second action is covered by the following comparisons.

* Reading at 2 has minimum conditional risk $R_e(s)$ when all $q$ is used. Conditioning on $s$ suffices by rotation. Its posterior information in coordinates $(\phi_0,\phi_2)$ is bounded by $2\operatorname{diag}(s,q)+2g(1,-1)^T(1,-1)$. The target gradient is $(-1/2,3/2)$. Direction $(0,1)$ and the diagonal bound $(a-b)^2\le2a^2+2b^2$ give, respectively,
$$R_e\ge F(1.125/(q+g)),\qquad
R_e\ge F(.125/(s+2g)+1.125/(q+2g)).$$
* Reading at 1 with no option to read at 2 is dominated by assigning all $q$ to 1. In coordinates $(\phi_0,\phi_1)$ the prior slope information is $8g$ and the target gradient is $(-2,3)$. The two coordinate directions give conditional risk at least
$$\max\{F(2/(s+4g)),\,F(4.5/(q+4g))\}.$$
* For a read at 1 with energy $l\le L$, even if a third read might be skipped after seeing $Y_1$, grant the full remaining energy $L-l$ at 2. This dominates every such adaptive choice by Gaussian degradation. The perturbation $v(t)=t/2$ has zero initial direction, target direction $3/2$ and total information at most $2(g+L)$. The conditional risk is at least $F(1.125/(g+L))$. A second energy $l>L$ precludes the third read by the pathwise budget and is covered by the preceding case.

All comparisons are conditional on data available when choosing the second action. No lower bound has been conditioned on the outcome of a future stopping test.

For $q\le1200$ all alternatives now exceed $.000912$ using $g<1$, $q\le2440$ and $L\le610$. For $0\le p\le240$ we have $s\le p+40$ except on an event of probability at most $e^{-1600/240}$ by the complex Gaussian norm tail. On that event of high probability the diagonal bound has argument at least $.125/(p+42)+1.125/(2442-p)$, decreasing to its value at 240. Multiplying the smallest of all these conditional lower bounds by $1-e^{-1600/240}$ still exceeds $.000912$. This leaves $p\ge240$, $q\ge1200$.

## 2. Uniform comparison for the remaining first energies

Write $E_0=\operatorname{wrap}(A-\theta)$, $B'=\arg Y_2$, $E_2=\operatorname{wrap}(B'-\theta-2\omega)$. Conditionally, $E_0$, $E_2$, and $\omega$ are independent. For $d=.2$ put $m=2Q(\sqrt{2400}\sin d)$, $\tau=(d/\sin d)^2/2<.508$. Outside $|E_2|\le d$ the probability is at most $2Q(\sqrt{2q}\sin d)\le m$. Conditional on this cut, $|E_2|$ is stochastically bounded by $|\mathcal N(0,\tau/q)|$. Indeed conditioning on an upper cut decreases all absolute tails, and $\sin t\ge t\sin d/d$ on $[0,d]$ in the half-plane bound. Thus $\mathbb E E_2^2\le .51/q$ because $q\,2Q(\sqrt{2q}\sin d)$ decreases for $q\ge1200$ by the Gaussian tail bound.

For $0\le s\le9$ use $B'$ alone, with risk at most $.51/1200+1/(8\cdot.97)$. For $s\ge9$ put $e_*=\operatorname{erf}(3\pi)$ and $K=\sqrt{12/11}/e_*$. The density of $E_0$ has normalizer at least $e_*\sqrt{\pi/s}$ in the representation $\exp[-2s(1-\cos x)]$. On $|x|\le1$ it is bounded by $K$ times the centered normal density with variance $6/(11s)$, since $2(1-\cos x)\ge11x^2/12$. Outside that interval its mass is bounded by $2\sqrt{\pi s}e^{-11s/12}/e_*$. The same calculation with $x^2$ inserted gives
$$s\,\mathbb E E_0^2\le\frac{(12/11)^{3/2}}{2e_*}+\frac{2\pi^3s^{3/2}e^{-11s/12}}{3\sqrt\pi e_*}<.70.$$

Use $B'+\tfrac12\operatorname{wrap}(B'-A)$. The no-slip error is $1.5E_2-.5E_0$. A slip requires $|2\omega+E_2-E_0|\ge\pi$. On the cuts replace the density of $E_0$ by its central Gaussian majorant and integrate over the line. The other Gaussian term $2\omega$ has variance $1/(2g)$. Shifting their sum away from zero increases its two-sided tail. Hence replacing the cut absolute $E_2$ by the Gaussian bound above is valid. For $s\ge a\ge9$ the resulting slip upper bound is
$$M(a)=m+2\sqrt{\pi a}\,e^{-11a/12}/e_*+
2KQ\!\left(\frac{\pi}{\sqrt{1/(2\cdot.97)+6/(11a)+\tau/1200}}\right).$$
Using the unconditional second moments for the squared linear error and charging four for any slip gives $R_e(s)\le .70/(4a)+2.25\cdot.51/1200+4M(a)$. The table rounds upper bounds up and lower bounds down. For the first three rows use the reserve column only when $L\le1$. For the last two use $L\le370$, which always holds here. Negative $L$ disallows reserves.

| $s$ | Endpoint upper | Read at 1 lower | Reserve lower |
|---|---:|---:|---:|
| $[0,9]$ | .12930 | .13393 | .37248 |
| $[9,40]$ | .03167 | .04349 | .37248 |
| $[40,120]$ | .00540 | .01587 | .37248 |
| $[120,500]$ | .00248 | .00395 | .00302 |
| $[500,\infty)$ | .00136 | .00183 | .00302 |

Thus if $|p-p_0|\le1$, every conditional optimum uses time 2. If $|p-p_0|\ge1$, a cheaper continuation is possible only when $s<120\le p/2$. This event has probability at most $e^{-p/4}$ by the complex Gaussian norm tail. Even a saving of four there is bounded by $4e^{-60}<3.51\cdot10^{-26}$, strictly less than the split gap above. The global infimum therefore equals $J(p_*)$. This proof treats the possible increase of energy after stopping through the pathwise count comparisons in §1.

## 3. Strict use of the terminal energy

For completeness any strictly smaller terminal energy $q'<q$ gives larger conditional risk. Obtain the smaller observation by scaling the full one by $\sqrt{q'/q}$ and adding independent complex Gaussian noise of variance $1-q'/q$. Given its degraded version, the full observation has positive density everywhere. Equality in the conditional triangle inequality for posterior phasor means would force all nonzero full means to lie on a common ray almost surely. Conditional on $Y_0$, reflection around $A$ and the identity
$$
\mathbb E[\sin(\theta+3\omega-A)\,\Im(e^{-iA}Y_2)]
=\tfrac{\sqrt q}2[e^{-\sigma^2/2}-\mathbb E\cos(2(\theta-A))e^{-25\sigma^2/2}]>0
$$
exclude that possibility. The imaginary part must take both signs with positive probability. Together with the strict alternatives above this proves uniqueness of the optimal times and powers up to null histories. No uniqueness claim is needed for the decision at a zero posterior mean.

Run `python -B causal.py` with assertions enabled to reproduce the 23 comparisons in `causal.csv`. The global split and crossing are external inputs to this argument and are documented separately in the critical-split proof.

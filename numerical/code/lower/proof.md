# A finite-budget lower bound using translated likelihoods

## Statement and reproducibility

Consider independent complex normal observations with variance one, deterministic powers of sum at most $P$, two endpoint sites and at most two preassigned interior sites on $\{0,\ldots,64\}$. The target is the unit phasor one time step beyond site 64. Both initial phase and frequency range over the circle. There is no activation charge. For the squared chord loss, let $R_{[2]}$ denote optimal worst-case risk over this class. Randomizing the design independently of the observations does not weaken the common Haar-risk bound below. The argument does not allow data-dependent times or powers.

Let $S=33/32$, $H=S^2/(2P)$ and
$$
E_P=H\{1+C_2[2\log P-\tfrac12\log\log P]/P\}.
$$
The values $T$ in the table give rigorous lower endpoints $L=S^2/[2(P-T)+S^2]$. The columns for $L$ and the two normalized quantities are rounded down.

| $P$ | $T$ | $L$ | $(L-H)/(E_P-H)$ | $L/E_P-1$ | trees | leaves | max depth |
|---:|---:|---:|---:|---:|---:|---:|---:|
|420|29.2|0.00135879160628|1.026|0.001756|541|6444|25|
|900|29.8|0.00061067979708|0.892|−0.003913|526|4888|22|
|4200|34.8|0.00012764582903|0.824|−0.001731|514|5276|24|
|42000|46.2|0.00001267421644|0.848|−0.000195|508|17483|30|

In particular $R_{[2]}>E_P$ at 420. At 900 and higher budgets these lower bounds alone leave the sign open. A feasible upper bound constitutes separate evidence. No finite-budget interpolation or monotonicity follows.

## 1. From the local score to a residual

Use distances $l=64-m$ backwards from the last sample. The target is at $l=-1$. Force total power $P$ by assigning any unused power to one endpoint. Given a stronger endpoint observation, deterministic attenuation and independent added Gaussian noise reproduce the original observation. A lower bound for all full-power designs therefore applies to the original class.

Average over independent uniform phases on the two-dimensional parameter torus. This Haar risk $R$ is a lower bound on the worst-case risk. A translation of the two parameters produces a phase increment affine in $l$. Let $U$ be the target, $\widehat U$ the unit estimate, $e=\arg(\widehat U\bar U)$ and $s$ the real score along
$$
v_l=S-\gamma(l+1),\quad D=P-\sum_l p_l v_l^2,\quad
\eta=S/[2(P-T)].
$$
Here $\gamma$ is deterministic and $v_{-1}=S$. In particular $\gamma=1/32$ recovers $v_l=1-l/32$ in reverse time. With means $\mu_l$ and observations $Y_l$, the score is $2\sum_l v_l\Im(\bar\mu_lY_l)$ and $\mathbb E s^2=2(P-D)$. Integration by parts on the torus has no boundary term. It differentiates the true target angle at rate $S$, giving $\mathbb E(s\sin e)=S\mathbb E\cos e=S(1-R/2)$. Write $Z=U(1+\mathrm i\eta s)$. Expansion yields
$$
2\eta^2 G=\mathbb E|\widehat U-Z|^2
=(1+S\eta)R-2S\eta+2\eta^2(P-D).
$$
Consequently $D+G\ge T$ implies the stated $R\ge L$. The value of $\gamma$ may vary across deterministic power boxes, but it cannot depend on observed data.

## 2. Pairwise and simultaneous shifts

For a fixed affine half-angle $\alpha_l$, translate the parameter by either full increment $\pm2\alpha_l$. Define
$$
\delta=\alpha_{-1},\quad
x=\sum_l p_l\sin^2\alpha_l,\quad
a=\sum_l v_lp_l\sin(2\alpha_l),\quad
d=\sin\delta/\eta-a\cos\delta .
$$
For each fixed parameter write $f_0,f_\pm$ for the three data densities and $h_\pm=f_\pm/(f_0+f_\pm)$. Set
$$
W=\mathrm iU(e^{\mathrm i\delta}h_+-e^{-\mathrm i\delta}h_-).
$$
At fixed data the Haar integral of $f_0W$ is zero. Indeed in the positive term substitute the translated parameter. Its original $Ue^{\mathrm i\delta}$ becomes the translated target times $e^{-\mathrm i\delta}$ and the symmetric harmonic density $f_0 f_+/(f_0+f_+)$ becomes $f_-f_0/(f_-+f_0)$. This cancels the negative term. Thus $\mathbb E(\bar W\widehat U)=0$ even when the estimate is nonlinear.

The squared distance of the means is $4x$. Project the whitened real observation onto their difference direction at the common midpoint. Their one-dimensional normal means are $\pm\sqrt{2x}$, so
$$
\mathbb E h_\pm=B(x)=\tfrac12e^{-x}\mathbb E\operatorname{sech}(\sqrt{2x}\,Z_0),\qquad Z_0\sim\mathcal N(0,1).
$$
Reflection in the midpoint interchanges the two densities. In particular $\int f_0h_\pm^2=B/2$ since the two reflected integrands sum to the harmonic density. Under the normalized harmonic density the observation mean is the midpoint and the score mean is $\pm a$. It follows that
$$
\Re\mathbb E(\bar W Z)=-2\eta dB,\qquad
\mathbb E|W|^2=B-2\cos(2\delta)\mathbb E(h_+h_-).
$$
The latter value is at most $2B$ by Cauchy–Schwarz. Using $\mathbb E|\widehat U-Z-\eta dW|^2\ge0$ gives $G\ge Bd^2$. If $0<\delta\le\pi/4$, the norm squared is at most $B$ and the multiplier $2\eta d$ yields $G\ge2Bd^2$.

For a list of shifts with $0<\delta_i\le\pi/4$ and $d_i>0$, the opposite-sign cross products in $\Re\mathbb E\bar W_iW_j$ have coefficient $-\cos(\delta_i+\delta_j)\le0$. The two same-sign expectations coincide by complex conjugation after rotating away all base phases. Thus the inner product is at most $2\mathbb E h_{i+}h_{j+}$. Expanding $\mathbb E|\widehat U-Z-2\eta\sum_i d_iW_i|^2\ge0$ gives
$$
G\ge 2\sum_i d_i^2B(x_i)-8\sum_{i<j}d_id_j C_{ij}
$$
for any upper bounds $C_{ij}\ge\mathbb E h_{i+}h_{j+}$. In particular the two-point terms cannot be summed without paying for their overlap.

### Bounding cross terms without independent shifts

Drop the plus signs on shifted densities. Let $t_i=\log(f_i/f_0)$, and $r(t)=e^{2t/3}/(1+e^t)$. Direct multiplication gives
$$
f_0h_{i+}h_{j+}=(f_0 f_i f_j)^{1/3}r(t_i)r(t_j).
$$
Let $x_{ij}$ be the same $x$ evaluated at $\alpha_i-\alpha_j$. The geometric mean of the three complex normal densities is their centroid density times $\exp[-4(x_i+x_j+x_{ij})/9]$. Under the centroid law the two log likelihood ratios are jointly real normal because they are affine functions of the observed real coordinates. Their covariance is
$$
8\begin{pmatrix}x_i&(x_i+x_j-x_{ij})/2\\(x_i+x_j-x_{ij})/2&x_j\end{pmatrix}.
$$
Write $D_{ij}=x_ix_j-(x_i+x_j-x_{ij})^2/4$. If $D_{ij}>0$, the peak density is $1/(16\pi\sqrt{D_{ij}})$. Substituting $u=e^t$ in the integral of $r$ gives $\int_0^\infty u^{-1/3}/(1+u)\,du=2\pi/\sqrt3$ by the beta integral. Hence we can take
$$
 C_{ij}=\frac{\pi}{12\sqrt{D_{ij}}}
 \exp[-4(x_i+x_j+x_{ij})/9].
$$
The certificate discards any simultaneous test for which a strictly positive determinant is not established over its box.

## 3. A finite certificate on the full continuous power domain

At $\gamma=1/32$ and $\alpha_l=-\pi kl/64$ for $1\le k\le32$, the endpoint contributions to $x$ and $a$ vanish. The coefficients of $x,a,D$ are invariant under $l\mapsto64-l$, with both the sine and $v_l$ changing sign in $a$. Thus 496 pairs of distinct folded positions cover all cases except coincident columns, which can first be merged and padded by a zero-power site. The program checks that each folded position occurs in a tree requiring no unfolding. This accounts for every merged pair, singleton and the empty interior design.

Let $c_m=m(64-m)/1024$. If the cost of a folded pair reaches $T$, the fixed score proves the claim. Otherwise the power at site $m$ lies in $[0,\min(P,1+\lfloor T/c_m\rfloor)]$. The endpoint power at reverse distance 64 lies in $[0,P]$ and the remaining power is at reverse distance zero. Omit the third split coordinate for fixed tests. If a folded tree cannot be certified within its search budget, discard the whole tentative tree, enumerate each original orientation of its two sites and bisect the three powers. The center update is deterministic. Split the side with greatest width weighted by $c_m,c_n,5/8$ in that order, taking the first in a tie. Use weight zero on the third side for folded trees. The root is node 1, its left and right descendants are $2j,2j+1$ for each node $j$. The leaves cover full closed rectangles. Only powers satisfying the budget need to be tested.

Each proof uses one of these operations.

* At a pair of even positions the row $k=32$ has $x=0$ and $G\ge1/(2\eta^2)$. The same test works with a missing power. The fixed cost and single-shift tests use the minimum cost, maximum $x$ and upper endpoint of the signed $a$ on the box. Use the positive part of the resulting lower $d$ before squaring. The pair test uses the factor 2 only through $k=16$.
* For an oriented box with center powers $\bar p$, minimize $\sum\bar p_l v_l^2$ by taking $\gamma=S\sum\bar p_l(l+1)/\sum\bar p_l(l+1)^2$. For a center outside the feasible domain, any finite candidate slope remains a valid score direction. Once selected it is fixed throughout that box, so $D$ is affine. A lower bound on $D$ alone sometimes suffices.
* The records named one, two or three use that local score and list triples $(k,X,Y)$. Each triple defines $\alpha_l=-\pi kl/64+10^{-5}[X(1-l/64)+Yl/64]$. The script suggests $X,Y$ by iteratively reducing $x$ at the center and rounding. This search, its stopping rule and any presumed closeness to the best translation play no part in the verification. The verifier reconstructs and checks only the recorded witnesses, their signs, the norm conditions and every cross-term denominator where applicable.

For the harmonic density use 128 bins of length $1/32$ on $0\le Z_0\le4$, dropping the remaining positive tail and using symmetry. In bin $[l,r]$ use weight $w=\Phi(r)-\Phi(l)$ and conditional second moment $u=1+[l\phi(l)-r\phi(r)]/w$. The function $\log\operatorname{sech}\sqrt y$ is convex because $\tanh r/r$ decreases on $r>0$. Jensen in $Z_0^2$ yields
$$
 B(x)\ge F(x)=e^{-x}\sum w\operatorname{sech}\sqrt{2ux}.
$$
This positive sum is log-convex by Hölder. A fixed row can use the positive part of a tangent to $F$. For an oriented shift, linearize $\log F$ from below at a nearby positive multiple of $1/32$ and minorize $\log d$ by the secant over its positive box range. Their sum with factor two on $\log d$ and the constant $\log2$ lower bounds $\log(2Bd^2)$. Exponentiate and take the tangent at the box center. This yields an affine lower bound so that the cost and the selected terms can be minimized together at one corner. The cross penalty uses upper $d_i,d_j$, lower $x_i,x_j,x_{ij}$ and a lower Gram determinant using an upper absolute covariance. For an affine function, evaluation at the center minus the sum of absolute slopes times half-widths gives the exact rectangle minimum. All strict comparisons use ball arithmetic.

### Independent replay and falsification tests

Run the following commands in this directory without disabling assertions.

    python -B lower12.py
    python -B verify12.py
    python -B check12.py
    python -B falsify12.py

The primary computation uses Python 3.12, python-flint and NumPy. It reads finite11.csv solely for comparing previous endpoints, and outputs lower12.csv, supports12.csv and cells12.csv. The latter records witness integers and diagnostic rounded values. The independent 224-bit verifier requires only python-flint and cells12.csv. It ignores the displayed bound column, reconstructs every tree, uses endpoint interpolation for the phase translations, recomputes log-convex bounds and directly encloses the Gram covariance. It passed all 34,091 leaves. In particular at 420 the 223 three-shift leaves all belong to the reverse support $(1,10)$, which had 861 leaves in total.

The independent numerical program requires NumPy, SciPy and mpmath. It enumerates all 1953 unordered unreflected pairs per budget and checks the corner computations. Two quadrature rules for the direct harmonic-density integrals differed by less than $2.0\times10^{-14}$. The smallest dynamic or cost slack against $T$ was above $1.56\times10^{-5}$ in that numerical replay. Strict signs rely on the interval programs.

The final program verifies $C_2=2.68109409102031995\ldots$ by primal feasibility at $(1,14)$ with binding rows 1 and 4, and a dual certificate for every folded pair. A positive dual mass on one row or positive masses on two rows suffice. In the latter case Cramer's rule makes both column inequalities identities. The determinant and signs are checked with 180-bit intervals. At the candidate optimum the two active rows imply equality by complementary slackness. The other pairs have strictly larger dual values. The CSV file dual12.csv reports row labels and rounded weights.

Four checks expose invalid shortcuts. Put all power at reverse distance zero, so pure grid aliases have identical observation laws.

1. Under a point prior at the true target 1 with the estimate identically 1, the mean of $W$ at $\delta=\pi/8$ equals $-\sin(\pi/8)$, refuting unconditional use of the orthogonality formula with arbitrary priors.
2. At $\delta=\pi/2$, the squared norm equals 1 while $B=1/2$. Extending the smaller norm bound to every angle fails.
3. Under Haar averaging at 420, with fixed score and constant estimate, adding the three uncorrected terms for rows 14, 15 and 16 gives over 777467 while $G=1/\eta^2+P$ is below 574856. Here the Gram matrix is singular.
4. Perturbing row 6 by $0.08(1-l/64)$ in half-angle gives unequal coefficients $0.04584\ldots$ and $0.08496\ldots$ for sites 1 and 63. Folding these columns after perturbation would lose admissible designs.

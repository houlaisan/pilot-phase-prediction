# A feasible four-read rule using quantized radii

The prediction horizon is 65 and the read times are 64, 63, 54, 0 in reverse order. Label their distances $d=0,1,10,64$. Write $a_d$ for the observed angles and $p_d$ for the energies. Real and imaginary noises are independent with variance $1/2$. The estimator uses the known powers, the four angles and a coarse quantization of each radius. The inequalities below are uniform over fixed true phase and frequency.

| Total | $(p_0,p_1,p_{10},p_{64})$ | $(u,v)$ | With radii, risk upper | Angles only, risk upper |
|---:|---|---|---:|---:|
| 420 | (248,127,33,12) | (-.120,-.030) | .001365640351 | .001367883815 |
| 900 | (713,132,35,20) | (-.106,-.022) | .000611912550 | .000612348466 |

At 900 either upper bound is smaller than $E_{900}=.00061307817049\ldots$. The upper bounds at 420 exceed $E_{420}=.00135640913400\ldots$. They do not settle the sign there. Comparing two upper bounds alone does not prove dominance over all other estimators.

## 1. Receiver and risk identity

Take $b_0=2a_0-a_1$ as a baseline. Form the following two residuals modulo $2\pi$:
$$x=9a_0-10a_1+a_{10},\qquad y=9a_0-4a_1-6a_{10}+a_{64}.$$
Both annihilate affine time trends. For each of the first three radii subtract $\sqrt{p_d}$ and bin at $-.45,.45$. For the fourth bin at zero. Let $b$ denote the resulting one of 54 joint bins. On each circular coordinate use $L=128$ centers $2\pi k/L$, taking the nearest one. Denote the chosen center by $(x_c,y_c)$ and the two signed local offsets by $\delta_x,\delta_y\in[-\pi/L,\pi/L)$. Ties have probability zero.

For integer frequencies $i,j$ put
$$\ell=(2+9i+9j,\;-1-10i-4j,\;i-6j,\;j).$$
The coefficient sum is one and the time-weighted sum is 65. For a single radius bin $B$ at energy $p$, define the unconditional circular moment with its bin indicator by
$$A_n(p,B)=\int_B 2r e^{-p-r^2} I_{|n|}(2\sqrt p\,r)\,dr.$$
Here $B$ specifies the corresponding range of the uncentered radius. Let $C_b(i,j)=\prod_d A_{\ell_d}(p_d,B_d)$. These numbers are real and nonnegative. They equal the expectation of the bin indicator times $\exp(i_{\rm u}(b_0-\theta-65\omega+i x+j y))$, where $i_{\rm u}=\sqrt{-1}$ denotes the imaginary unit and the plain $i$ is an integer index. This follows from independent rotations of the observations and direct angular integration. Thus the complex measure on $(x,y)$ for the bin and baseline phasor error has Fourier series $\sum C_b(i,j)\exp[-i_{\rm u}(i x+j y)]$ relative to normalized Haar measure. Absolute convergence follows below.

For $M=21$ let
$$
T_{bc}=\sum_{|i|,|j|\le M} C_b(i,j)e^{-i_{\rm u}(ix_c+jy_c)}
\operatorname{sinc}((i-u)/L)\operatorname{sinc}((j-v)/L),
\qquad\operatorname{sinc}(z)=\frac{\sin(\pi z)}{\pi z}.
$$
Set $\operatorname{sinc}(0)=1$. The prediction angle is $b_0+u\delta_x+v\delta_y-\arg T_{bc}$. Choose zero for the last argument at a zero. This rule has a precomputed table and constant per-record arithmetic after angle and radius extraction. Integrating the retained Fourier terms times the local ramp over each cell gives exactly $T_{bc}/L^2$. The compensating phase then makes the retained gain real and positive. If $\epsilon$ bounds the omitted mass summed over bins, the chord risk satisfies
$$
R\le 2-\frac{2}{L^2}\sum_{b,c}|T_{bc}|+2\epsilon .
$$
The angles-only comparison first sums $A_n$ over the bins of each radius, then applies the same rule with a single bin. The computations certify ideal precomputed phases. The independent floating implementation is a validation aid.

## 2. A summable bound independent of bin count

The full moment for $n>0$ has the representation
$$
A_n(p,[0,\infty))=\frac{1}{\Gamma(h)}
\int_0^p t^{h-1}e^{-t}(1-t/p)^h\,dt
\le(1+h/p)^{-h},\qquad h=n/2.
$$
To see this, expand $I_n$ in the positive radial series below, use the beta integral for $\Gamma(k+h+1)/\Gamma(k+2h+1)$ and set $t=p(1-x)$. Then $(1-t/p)^h\le e^{-ht/p}$. The zeroth full moment is one. Nonnegativity gives $\sum_b C_b(i,j)$ as the product of full moments.

On shell $m=\max(|i|,|j|)>0$, either $|\ell_1|\ge8m$ or $|\ell_{10}|\ge4m$. Otherwise $|10i+4j|\le8m$ and $|i-6j|\le4m-1$. Solving these two linear forms for $i,j$ would give $|i|,|j|<m$. Use $p_1\le132$, $p_{10}\le35$. For $(c,P')=(8,132),(4,35)$ put $m_0=M+1$ and $z_c=(1+cm_0/(2P'))^{-c/2}$. The 8m points in each shell therefore cost at most $8m(z_8^m+z_4^m)$. Summing from $m_0$ gives
$$
\epsilon\le8\sum_c z_c^{m_0}\left(\frac{m_0}{1-z_c}+\frac{z_c}{(1-z_c)^2}\right)<6.147\cdot10^{-14}.
$$
This bound controls the sum over all 54 bins. No quadrature approximation in the two angles is used.

## 3. Certified radial moments

With $h=|n|/2$, the Bessel series gives
$$
A_n(p,[0,R])=\sum_{k\ge0}t_k\,P(k+h+1,R^2),
\quad t_k=e^{-p}\frac{p^{k+h}\Gamma(k+h+1)}{k!\,\Gamma(k+2h+1)},
$$
where $P(a,z)$ here denotes the regularized lower incomplete gamma function. The ratio $t_{k+1}/t_k=p(k+h+1)/[(k+1)(k+2h+1)]$ is bounded by $p/(k+1)$. After summing through $k$ with $k+2>p$ the remaining error is at most $t_{k+1}/(1-p/(k+2))$. The program enforces an error below $10^{-23}$. It computes the two parity sequences of gamma functions downward from the largest orders using $P(a-1,z)=P(a,z)+z^{a-1}e^{-z}/\Gamma(a)$ and subtracts cumulative moments for finite bins. For the full range $P(a,\infty)=1$. Five positive orders are also checked against the full scaled-Bessel formula at each energy.

All primary arithmetic uses 120-bit Arb enclosures. The real and imaginary transforms use sine and cosine matrices. Conjugate symmetry for opposite cell centers halves the transform. Any retained modulus too small for a positive interval test contributes a conservative zero. The output in `amplitude.csv` includes the omitted mass and the risk upper endpoints. `boxes.csv` records each bin mass and retained contribution.

## 4. Matched ablation

Replace the 54 radius bins by one bin, keeping all powers, residuals, centers and ramps fixed. To bound gain for any choice of center phase with this same ramp, `ablation.py` uses
$
A_n(p,[0,\infty))=\frac{\sqrt{\pi p}}{2}e^{-p/2}
[I_{(n-1)/2}(p/2)+I_{(n+1)/2}(p/2)]
$
for nonnegative $n$. This follows from the radial series by equating coefficients after multiplying by $e^{p/2}$, or the confluent hypergeometric reduction. One direct check uses the series above: $H(p)=A_n(p,[0,\infty))$ satisfies $pH''+(1+p)H'-n^2H/(4p)=0$ by the consecutive-term recurrence. Substituting the two modified Bessel orders gives the same equation with the same leading term $p^{n/2}\Gamma(n/2+1)/\Gamma(n+1)$ at zero. This fixes the regular series uniquely.

The full grid gives an upper bound on retained gain by summing modulus upper endpoints, even where a modulus could vanish. Add $6.147\cdot10^{-14}$ for the tail. The resulting angle-only risk lower bounds are .00136788381452 and .00061234846550, respectively. Subtraction of the quantized-radius upper bounds proves strict savings greater than $2.2434\cdot10^{-6}$ and $4.3591\cdot10^{-7}$ for these matched rules. This does not compare against unrestricted estimators of all four angles.

## 5. Reproduction and checks

Run `python -B amplitude.py` then `python -B ablation.py` and `python -B check.py` in this directory with assertions enabled. All design inputs are explicit in the scripts. The independent program integrates scaled Bessel functions directly at 64 and 96 Gauss–Legendre nodes per radial bin, then uses a full two-dimensional FFT. Its 64- and 96-node results for the 128-cell rule agree with the certified retained gains to within $10^{-13}$ in total chord-risk units. The largest single-bin absolute difference is below $1.1\cdot10^{-15}$. It additionally recomputes a finer 256-cell rule and checks equivariance of the actual lookup function on 2,048 random phase and slope changes per checked design and quadrature order, with seed 441306. Maximum phasor discrepancy was below $3.7\cdot10^{-14}$. These are implementation checks, without Monte Carlo inference about rare slips. The angular lattice and the bin coefficients are shared mathematical definitions. The second program imports no code from the primary calculation.

The separate finite critical-charge argument is in [causal.md](causal.md). It uses a different observation grid and a Gaussian slope prior.

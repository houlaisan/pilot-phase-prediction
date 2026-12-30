# Finite upper certificate for Figure 2(b)

Risk is expected squared chord distance. Times are indexed backwards from 64 here, so the target has index −1. All four budgets in the figure use the same class of angle-only rules. The separate radius test in upper/proof.md uses different coordinates and a different discretization. Neither upper bound needs optimality of its receiver.

## Rule and invariance

Write $a_l$ for observed angles in order $l=0,1,d,64$. The phasor noise is unit complex Gaussian. Put $v=2a_0-a_1$ and $u=((d-1)a_0-da_1+a_d,63a_0-64a_1+a_{64})$ on the two-torus. Adding any affine phase to the means leaves the law of $u$ invariant and increases $v$ by the target increment modulo $2\pi$. This follows by rotating the isotropic noises separately. Work at zero parameters when computing the rule.

Partition the torus into $M^2$ equal squares centered at $c=2\pi(j_1,j_2)/M$, $M=256$, wrapping around the seam. In the selected cell let $t=u-c\in[-\pi/M,\pi/M)^2$. With $\beta$ fixed by cell.py, define
$$G_c=\mathbb E_0[e^{i(v+\beta^\top t)}1_{\{u\in C_c\}}].$$
Predict $v+\beta^\top t-\arg G_c$, choosing zero angle if the moment vanishes. The expectation of the cosine of the error restricted to the cell is exactly $|G_c|$. The risk at every parameter is $2-2\sum_c|G_c|$. This constructs a feasible receiver with parameter-independent constants. The upper bound applies to the class minimum even if a different rule attains that minimum.

## Fourier evaluation without quadrature

For an independent read at power $p$ put $F_p(r)=\mathbb E e^{ir\arg(\sqrt p+Z)}$. Angular integration under $\pi^{-1}R\exp[-R^2-p+2R\sqrt p\cos a]$ gives $2e^{-p}\int_0^\infty R e^{-R^2}I_{|r|}(2R\sqrt p)\,dR$. Expanding $I$ and integrating term by term gives $e^{-p}\sum_{k\ge0}p^{k+j/2}\Gamma(k+1+j/2)/(k!\,\Gamma(k+j+1))$, $j=|r|$. Expanding the following expression in powers of $p$ gives the same coefficients after factoring out $e^{-p}p^{j/2}$,
$$F_p(r)=\sqrt{\pi p}\,e^{-p/2}\{I_{(j-1)/2}(p/2)+I_{(j+1)/2}(p/2)\}/2.$$
Use 1 directly for order zero. For an independent check, cross.py integrates the angle density by FFT at a different set of powers.

Use $k=(n,b)$, $j=dn+64b-1$ and $r=(1+n+b-j,j,-n,-b)$. Expanding the complex measure $\mathbb E[e^{iv}1_{\{u\in du\}}]$ gives Fourier coefficients $\mathbb E e^{i(v-k^\top u)}=\prod_l F_{p_l}(r_l)$. Integration over each cell gives
$$M^2G_c=\sum_k e^{ik^\top c}\prod_{a=1}^2\mathrm{sinc}((k_a+\beta_a)/M)\prod_l F_{p_l}(r_l),\qquad\mathrm{sinc}(x)=\sin(\pi x)/(\pi x).$$
Frequencies with equal residues modulo $M$ are summed. The sign of the two-dimensional DFT permutes the centers and cannot affect the absolute sum. The numerical gain uses no per-cell rounding of the decision.

## Infinite tail

Shift the angular integration at each fixed radius by $i\,\mathrm{sgn}(r)y$. Periodicity cancels the two vertical edges. The modulus integrates against the Gaussian with real mean $\sqrt p\cosh y$, multiplied by $\exp(p\sinh^2 y-|r|y)$. This proves absolute convergence and controls both the rectangular window and all alias terms. In particular let
$$T(y,p,K)=2\exp(p\sinh^2 y-(K+1)y)/(1-e^{-y}).$$
The map $(n,b)\mapsto(n,j)$ is injective. In the omitted sum use $|F|\le1$ except on the $d,1$ coordinates, with $p_d\le54,p_1\le220$. The absolute error of each scaled moment, hence of the summed gain, is at most
$$T(.6,54,120)[1+T(.02,220,0)]+241T(.45,220,320)<4.58\cdot10^{-20}.$$
This also justifies termwise integration. cell.py evaluates all retained orders and the DFT with 160-bit balls, enlarges risk by twice the bound, and checks strict inequalities. The choices are recorded as integer powers and thousandths for both coefficients in cell.csv.

## Linking the lower and upper results

combine.py recovers an optimal primal and dual on rows 1 and 4 for columns 1 and 14, and checks all competing folded supports. Row 32 makes both-even pairs infeasible. The dominant coefficient is $2.6810940910203199563\ldots$. The exact-risk comparison uses $L=1089/(2048P)$ and $E=L(1+C_2(2\log P-\tfrac12\log\log P)/P)$. The ratio $(R_{[2]}-L)/(E-L)$ is compared with 1, with interval endpoints rounded outwards. In increasing budget order the enclosures are (1.026,1.129), (.892,.969), (.824,.882), (.848,.891). The proof concerns four specified budgets. It establishes neither a unique crossing nor a value for an asymptotic remainder coefficient. The stronger radius results are displayed separately so all four plotted bars share one construction.

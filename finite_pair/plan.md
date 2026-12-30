Finite-energy checks. No adaptive tuning, power selection or exclusion of seeds.
P in {0.1,1,10,100,1050}, share in {0.2,1/3,0.5,2/3,0.8}, integer
r in {1,2,3,5}. 100 analytic risks. Compare the hypergeometric expression
with independent GNU Octave integration of the angle density at 4096 and
8192 points, and the series with radial integration. Absolute tolerance
2e-10. 24 independent Philox seeds 720001..720024 of 32768 pairs of unit
complex Gaussian samples each. Pair all treatments within seed. Assess
mean, SD, pointwise and familywise Student intervals. Flag deviations
over five standard errors. Compare r=2,3,5 against r=1, at fixed powers.
Test with exact signed ranks and Holm adjustment over the 75 differences.
Separate noise-free alias tests for N=2..16, h=1..N-1, all pairs and triples.
Compare change of target over indistinguishable shifts with the Fourier
criterion. Use the same input/events.csv as the paper for H, new,
n=4,8,240. For each n use all records then leave out the largest pair loss
once. Allow arbitrary probability weights on whole-batch totals. Minimize
TV from uniform to a pooled tie. Use sorted transfers plus an L1 linear
program. Do not interpret the TV radius as a confidence level.
Keep raw outputs, failure messages and negative tests. Re-run in a new
environment. Require independently identified hardware for cross-host claims.
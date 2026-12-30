Compare receivers on a common finite design set, not over the continuous simplex.
At N=12, P=480 use h in {2,10}, m in {10,11}. Exhaust all triples of multiples
of 8 with each p>=32 and sum 480 (1225 per h,m). The 32 floor keeps all three
Rice quadratures away from zero. Minimize each of the Haar, corrected (19)
and lift risks separately over exactly this grid. Screening: order 8/cut 180/
128 angles. Record every evaluation. Recheck the top four of each with
order 14/cut 240/256. Require no top change for the decision claimed, or report it.
Recheck the selected powers transferred both ways. Angle step extrapolation
for hard-decision actions. Report finite grid outcomes, never a global optimum.
For the Haar decisions use fresh Philox seeds 610001..610024 with 2048
three-dimensional complex normals per seed. Pair both sites and both allocation
sources at both horizons within each seed. Independent direct matrix evaluation
of the complex Fourier sum at 256 angular midpoints with order cutoff 200.
Compare the three site contrasts (same 10 powers, same 11 powers, own powers)
and the two within-site losses from transferring the other site's powers,
at each horizon. Use 10 paired contrasts, SD, Student intervals and Holm
adjustment of exact two-sided signed ranks. Investigate >5 standard errors.
Do not drop seeds or change the design based on outcomes.
For the archive hold predictions fixed. Enumerate all 4^4 equally likely
four-batch ordered resamples, not event resamples. Measure ratios pooled
and averaged over batches before/after removing the largest pair loss from
the original archive, separately for each n=4,8,240. Treat this solely as a
finite reweighting analysis, not a population confidence interval.
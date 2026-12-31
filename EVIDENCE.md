# Interpretation and checks

## Two numerical arguments at the same net energy

For the point-count comparison at total budget 1200 and charge fraction 1/16, the net budgets for two through five pilots are 1050, 975, 900 and 825. In certificate/certify.py, 150-bit Arb arithmetic checks all 43,680 triples at 975. At lift zero, a lower bound strictly above 0.000635 excludes 39,929 supports. Subdivision of the other 3,751 gives 367,598 cells with lower bounds above 0.0006387. At 900, the four-pilot upper bound is about 628.196 × 10⁻⁶, below the reported conservative triple lower bound 635 × 10⁻⁶. The integer 629 is a rounded-up upper bound. The additional floating-point scan and Monte Carlo checks in crosscheck.py are diagnostics.

For the expansion comparison at 900, certificate/cell.py instead evaluates a cellwise angle receiver with 160-bit balls. Its bound is about 612.382 × 10⁻⁶, below the two-term value 613.078 × 10⁻⁶. The first receiver alone does not establish this sign. The supporting note cell.md retains references to related checks in the full simulation archive. The independent charged calculation at N=12 uses 180-bit balls. It checks the five specified even horizons, odd-target orbits and simulation comparisons. The charged checker tests six altered fields and compares 1,782 fields excluding timing. In standalone mode it reads the supplied event table. In all mode it reads the replayed table.

## Receiver information

A pilot count refers to fresh windows. Two windows can supply different information depending on what the receiver retains. The symbols in the point-observation model are single complex values. In the conducted replays, the receivers can also use samples within each window.

In Table V, all rows use 32 fresh samples, four earlier samples for frequency estimation and a separate noisy 24-sample scoring window. The least-squares slope of unwrapped history phases is used to derotate the data. Each even-length window centered at index c spans [c−n/2, c+n/2). The history ends just before switch−60 on returns and origin−20 on stable tones.

- Long pair and long pair + slope use 4 and 28 samples at 0 and 8 ms. The latter chooses the integer turn from the slope within the final window. It adds no observation time or samples.
- Pair + archive uses 6 and 26 samples at 7 and 8 ms. It includes the historical phase as a third observation in the fit. Compare this row with the same 6+26 split without archived phase, not with the long pair. On the additional records, RMS errors in degrees change from 0.833 to 0.733 on stable tones and from 0.888 to 4.228 after retuning.
- The triple uses 4, 6 and 22 samples at 0, 7 and 8 ms. No scored receiver uses the dense offline lift in Fig. 3(c).

Run python -B run.py returns ../pair_replay from the package root with a fresh destination. Inspect returns/receiver_info.csv there. Group A denotes stable records and H denotes retuning. The audit recomputes the two matched comparisons directly from IQ. The 16-sample comparison below is a separate steady-tone experiment.

## Three separate radio questions

**Horizon.** Four batches of 80 returns give 320 events. The 8 ms pair misses 134 turn counts. Of these, 125 affect a 4 ms prediction and zero affect an 8 ms prediction. A phase-invariant turn error can still coexist with other estimation errors. Retaining the slope gives 0.770° RMS for the long pair versus 0.807° for the triple on these returns. Keep the 30 earlier returns separate.

**Budget and attenuation.** [All planned cells](PILOT_COMPARISONS.md) are reported alongside the primary contrast. The comparison concerns the specified designs and information sets. The two-window receiver can outperform the fixed triple, including at 75 dB with 32 retained samples. A nonzero turn label need not affect the target when the prediction horizon equals the pilot gap.

**Observation history.** Both receivers use the same history only for frequency estimation. Neither adds the historical phase to its fit. The triple at (0, 7, 8) ms uses (2, 4, 10) samples. The pair ends at 8 ms. In each fold, 11 reloads select the gap (1–8 ms), the even sample split and whether the last window supplies a slope. The remaining reload is scored. The stated reduction applies to this receiver class. In main/history_summary.csv use att=65, budget=16. Positive reduction_pct means smaller mean squared chord loss for the triple. Each row uses 12 software reloads. Intervals lo and hi describe the paired absolute loss difference across reloads. Training folds overlap. The t intervals describe variation on this bench.

| IQ convention | History samples | Pair | Triple | Reduction | Triple wins |
|---|---:|---:|---:|---:|---:|
| Raw, primary | 4 | 0.011516 | 0.003397 | 70.5% | 12/12 |
| Half-code centered | 4 | 0.005024 | 0.001337 | 73.4% | 12/12 |
| Raw | 240 | 0.003614 | 0.003344 | 7.5% | 9/12 |
| Half-code centered | 240 | 0.001167 | 0.001278 | −9.5% | 1/12 |

Longer history and centering are post hoc here. At four history samples the selected gap is 1 ms in all folds. Its prediction is twice the final phase minus the first phase modulo a turn. A turn error cancels and the difference amplifies noise. With 240 samples the chosen gap is 8 ms. The raw long-history difference interval contains zero and the centered comparison reverses sign. Do not infer a residual triple advantage. Projecting out a +40 kHz line over the entire frame gives 70.38% in the short comparison. This noncausal sensitivity does not establish absence of interference.

**Allocation.** Select code=raw, mode=primary, scheme=theory. At 55, 65 and 75 dB TX attenuation the nonuniform design wins 12, 8 and 0 of 12 reloads. At 65 dB the mean favors equal splitting despite the win count. Removing pilot frequency rounding still gives larger mean loss for the nonuniform split. Centering changes the win count to 11 at 65 dB while the mean still favors equal splitting. This is a fixed, discretized receiver comparison. It cannot decide a theorem about globally optimized designs.

## Keep discovery and confirmation separate

Discovery uses 96 shared windows at 65 dB and 62 layouts. The prespecified ranking comparison failed. Spearman correlations with observed mean loss were 0.571 for total and 0.601 for height. Of 333 off-peak combinations, the fixed rule located 324 and the refitted rule located 330. The aggregate hit rate is descriptive. The same IQ contributes to multiple layouts.

The new prospective sample uses only the 17 layouts with different frozen predictions for the primary comparison. Use the center row of inference.csv. There are 63 off-peak combinations in 25 windows. Of these windows 19 favor the refit, 4 favor the fixed rule and 2 tie. Another 935 windows have no off-peak event. Net votes by reload are 3, 3, 3, 4, 0, 2. The two-sided sign-flip result is 4/64 = 0.0625. **The primary criterion failed at 0.05.** The calculation assumes independent sign-symmetric reload totals under the null. Raw codes give 0.03125 as a sensitivity only. The strict QC subset gives 0.25. At site 14 the refit locates 11 of 12 events across five reloads. This does not establish a risk ordering across layouts.

The main and discovery references prefixed ref_ were regenerated during packaging for regression testing, except for the original interference table. The returns and numerical reference tables and the prospective tables come from archived runs. Comparing output to reference is a reproducibility check, not independent experimental evidence.


## Additional studies in RC2

The balanced scan supersedes the early fixed-order scan for the primary allocation comparison. For the 65 dB raw-code comparison, the unequal split wins 127 of 192 windows but loses on average. The three largest excesses sum to 0.697 versus 0.504 overall. No event is excluded. The ladder uses a different location and a different split and its mean loss is 26.7% below equal splitting.

The 1,225 integer-grid splits are the same at each site. At P=480 the signed Haar loss differences (site 11 minus site 10, in millionths) are −136 and −458 with site-11 powers, then +277 and +572 after reoptimization, for h=2 and 10. The numbers apply to this grid. Continuous optimization of a specified corrected fit is a separate comparison.

With the fixed channel receivers at 5 dB Rician factor, W=40 degrees per step, rho=1000, charge fraction 0.15 and zero phase diffusion, the first power bin has about 1.076% of draws and 80.1% of the mean loss difference. This is a channel simulation, not a measured fading distribution.

## How to interpret Table VI

The allocation uses 84 pilot samples. Nominal per-sample values of 27, 17 and 7 dB give design budgets near 42,100, 4,210 and 421. The receiver rounds its initial frequency to multiples of 1,250 Hz, derotates within each window, then fits a single tone to four complex sums. At 7 dB the first window has one sample worth about 5.01 units. The continuous example at 420 gives it 3.06 units. Re-evaluating the same two-point bound for the rounded split gives about 0.00275 in the ideal model. The continuous example's larger bound does not transfer.

In `radio_checks.py`, 28.4, 18.2 and 8.2 dB are fixed, approximate inputs for a post hoc sensitivity calculation. They are neither calibration measurements nor design inputs. The local approximation assumes a correct branch, linear phase errors and independent white noise. The reported loss also includes receiver effects and possible branch errors. Ratios depend on the proxy and centering. These comparisons test ordering under a specified receiver and do not establish absolute efficiency.

## Frequency branches after half-code centering

This analysis was added after the original comparison. Table VI retains all raw-code windows. The centered replay uses all 192 windows per setting, and classifies frequency errors separately from the measured phase loss.

For the 75 dB high-energy split (1,39,5,39), the counts at branches −5, 0, +5 and +10 are 22, 135, 34 and 1. Both reference spans give the same labels. All 12 reloads contribute nonzero labels. Those 57 fits contribute 95.37% of summed loss. The mean is 0.083045 over all windows and 0.005465 on branch zero. The approximate local prediction is 0.004507 at an estimated 8.13 dB. Conditioning on branch zero selects a subset of outcomes. The ratio 1.21 is descriptive and does not establish estimator efficiency or a calibrated noise floor.

At 55 dB all centered fits are classified on branch zero, yet the equal and high-energy means remain about 6.9 and 3.7 times their local predictions. We have not isolated the cause. The sensitivity check cannot validate an asymptotic minimax expansion on hardware.

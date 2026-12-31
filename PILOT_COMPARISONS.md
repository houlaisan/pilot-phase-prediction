# Which signals inform the two-window receiver?

Run the following from a clean extraction with dependencies from requirements.txt. Choose a fresh output path outside the repository.

    python -B run.py main ../steady
    python -B run.py returns ../retuning

These are offline replays of earlier recordings. All budgets refer to retained samples. They do not measure transmitter energy or a live joint transmission. The attenuation labels are transmitter settings in dB, not calibrated received SNRs.

## Stable tones with four history samples (Supplement S-III-F, Table X)

The plan is in main/plan.md. Each setting has 12 software reloads with two records and 58 predictions per record per reload. The design is selected on 11 reloads and scored on the remaining one, rotating through all 12. The fixed triple at 0, 7 and 8 ms uses 2/4/10, 4/4/16 or 4/6/22 samples. All pairs end at 8 ms. Training selects an integer gap from 1 to 8 ms, a positive even split of the budget, and whether to resolve turns with the slope of the final window. History only supplies a frequency estimate. A separate 24-sample window at 9 ms supplies a noisy scoring reference.

Each entry is the percentage reduction in mean squared chord loss for the triple relative to the selected pair, followed by the number of reloads favoring the triple. A negative sign favors the pair. The primary comparison is raw IQ, 65 dB, 16 samples. Half-code centering adds 0.5 to both I and Q and is a post hoc sensitivity analysis.

| TX attenuation | IQ | 16 samples | 24 samples | 32 samples |
|---|---|---:|---:|---:|
| 55 dB | raw | +15.3 (9) | +3.7 (5) | +6.1 (7) |
| 55 dB | centered | +83.6 (7) | −9.9 (2) | −14.4 (1) |
| 65 dB | raw | +70.5 (12) | +49.9 (12) | +55.0 (12) |
| 65 dB | centered | +73.4 (12) | +78.9 (12) | +22.6 (11) |
| 75 dB | raw | +7.8 (10) | +0.7 (7) | −16.1 (2) |
| 75 dB | centered | +12.0 (12) | +3.9 (8) | −24.8 (3) |

Under ../steady/main/, filter budget_controls.csv by rule=held_out for the table. The file includes paired mean losses, descriptive 95% t intervals and the range of differences across reloads. Folds overlap in training, and windows are not independent replicates. Large reductions may reflect a single reload. For example, the centered 55 dB result at 16 samples is sensitive to b04. Use folds.csv for per-reload checks and history_summary.csv for the longer histories.

Other rows in budget_controls.csv use the fixed pair in fixed.md, the best fixed pair chosen in hindsight, or 1, 2 and 8 ms controls with an even split rounded from the local gap rule. The hindsight row is a diagnostic, not a held-out result. In risks.csv each record is scored separately before averaging by reload. For 240 history samples the sign changes with centering. No stable long-history advantage is claimed.

The median tone-to-residual ratios on raw IQ were 28.0, 17.8 and 7.7 dB at 55, 65 and 75 dB attenuation. The tr column of tone_levels.csv comes from ten 240-sample fits per record. It includes drift and distortion and never enters selection or prediction.

## Local approximation and branch labels

local_check.csv uses the primary raw comparison. Given a design with times t, lengths n, X = [1,t], W = diag(n) and g = [1,9] transposed, the local variance coefficient is g' inv(X' W X) g + 1/24. This post hoc calculation assumes independent small phase errors of common per-sample variance and a correct or target-equivalent lift. It includes the 24-sample scoring noise. The coefficients are 0.15148 for the triple and 0.625 or 0.60833 for the selected pairs. This explains the scale of the observed loss reduction. It does not certify a nonlinear risk or a frequency-prior threshold.

Only for diagnosis, densely unwrap consecutive derotated IQ samples covering the two windows. Compare the phase difference of the averaged unwrapped angles to the principal difference of window means, rounding to a whole turn. There are 735 nonzero labels in 1,392 windows. The 1 ms gap equals the prediction horizon, so all those integers cancel in the predicted phasor. No dense samples enter training or prediction.

## Matched single-tone likelihood

The planned ML sensitivity at 65 dB and 16 samples uses all retained complex samples on both sides. The span and numerical resolution checks are post hoc. The four history samples center the frequency search. For each candidate frequency, profile out the complex amplitude and maximize the squared magnitude of the coherent sum. Use the phase of that sum referenced to the target time. The implementation samples a 6 Hz grid, includes both endpoints and refines near-maximal candidates using clipped Newton steps. For a squared sum over sample times t in radians per Hz, a bound on the second derivative is twice the sum over i<j of |z_i z_j| (t_i − t_j)^2. This gives the grid screen used in baselines.py. The result is a numerical sensitivity check.

At both ±6 and ±12 kHz, the raw pair and triple losses are 0.011588 and 0.003401. The reduction is 70.65%, with 12 of 12 reloads favoring the triple. With half-code centering it is 73.59%. See ml_summary.csv and ml_folds.csv. The fit does not reuse historical phase or read the reference. The 32-sample retuning measurements use a different protocol; see EVIDENCE.md and ../retuning/returns/receiver_info.csv.

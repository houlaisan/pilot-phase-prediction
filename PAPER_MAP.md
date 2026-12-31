# Reproducing the manuscript

Run from the package root with Python assertions enabled. Each row below assumes a new output directory. In all mode the six core studies and the radio, design, bounds and channels additions share that directory. Figures 1 through 5 use the current numbering. Figure_03_setup.md documents the cabled setup. Table I is notation. No numerical run is required for the algebraic theorem statements.

| Article or supplement | Mode | Where to look in the output tree |
|---|---|---|
| Fig. 1 · spacing and charge | radio | checks/draw.py calls guide in paper40_plots.py, producing checks/F1.pdf |
| Tables II–III · preplanned counts | certificate | certificate/certify.py checks the split, tail budgets, geometric exclusions and triple cells. Read certificate.csv and the console output. The independent floating-point diagnostic is crosscheck.py. |
| Sec. IV · one design across five horizons | charged | charged/charged.zip contains bounds, odd-orbit controls, power and batch checks. |
| Fig. 2 · price, surplus over leading order, and energy transfer | figure2 or bounds | In numerical/code, generate_supports.py enumerates 376 folded pairs, the lower and cell checks feed finite12.csv, and numerical/proofs/envelope.py builds 40 fixed-ratio rows. The plot uses the regenerated tables. The standalone figure2 mode also exports Figure_02.pdf. |
| Table IV and supplementary Table VII | design | retune/tests.csv, column integral for fixed11 and own, multiplied by one million. The corrected allocation controls are in target/contrasts.csv. See retune/transfer.csv and the experiment plans. |
| Fig. 3(a) · two-radio link | [Setup](TESTBED.md) | Diagram in the public replay. The local typeset figure includes board photos. |
| Fig. 3(b) · one 2 ms slip | figure3 | figure3/trace.csv contains 480 samples. anchors.csv gives the two pilot phases, predicted and reference phases and the errors at 9 and 10 ms. |
| Fig. 3(c) · 320 returns | figure3 | figure3/summary.csv, d=8, and all_events.csv. Offline unwrapping is a diagnostic. |
| Table V · retuning | returns | returns/summary.csv, history.csv and horizon.csv. The matched controls in returns/receiver_info.csv use 32 fresh samples per prediction and four earlier samples. Radio mode retains the earlier eight-horizon diagnostic in returns/horizon.pdf and the held-out comparison in heldout.csv. |
| Fig. 4 · fixed receivers under fading and phase diffusion | channels | returns/F7.pdf, wireless.csv, switches.csv, noise.csv and mc_check.csv. |
| Table VI · balanced record order | main | main/allocation_summary.csv, raw, primary, ascending att. Equal is baseline. Candidate is selected by the scheme field. The nonuniform and ladder columns use separate counts. |
| Table VI and S-III · post hoc frequency branches | branches | centered_windows.csv, centered_summary.csv, centered_snr.csv and branch75_counts.csv. Also run in radio and all. |
| Table VI and S-III · receiver checks | radio | tableVI_scale.csv checks six allocations and contrasts raw and centered loss with a local approximation at the original fixed proxy values. Use centered_summary.csv for the new record-derived SNR comparison. early_search.csv covers 30 earlier returns, three frequency spans and two FFT grids. |
| Supplement S-I | bounds | numerical/code/lower, cell.py, upper and free.md. The relative signs are in independent/finite_signs.csv. The file independent/R11_19_contrasts.csv uses an earlier equation identifier for the correction ablation. Filter first=lift_only and second=both. |
| S-II · folds and supports | bounds | numerical/code/supports.csv is a figure input. lower/falsify12.py and combine.py check the folded candidates and dual witnesses. independent/fold_scale.csv checks the scaling example. |
| Fig. 5 and Table VIII | radio | checks/F5.pdf, checks/slips.csv, checks/sensitivity.csv and returns/tail_events.csv. |
| Table IX · weaker tones | radio | returns/levels.csv, weak_slope.csv. The old fixed-order comparison at 65 dB is in legacy_rounding.csv. |
| S-III · 16 samples and extra history | main | main/history_summary.csv and folds.csv. Filter budget=16 and att=65. The gap and first length are encoded in selected. The 1 ms slope rule matches the plain rule modulo a full turn. |
| S-III · rare losses | radio | influence65.csv ranks paired excess losses for all 192 windows, retaining the largest three. |
| S-III · layout scan and new sample | discovery and prospective | discovery/rank.csv and off.csv, then prospective/inference.csv, reload_votes.csv, layout_hits.csv and risk_6_8_14.csv. Do not merge these samples. |
| S-III · sample charges and batch sensitivity | bounds and charged | numerical/code/charges.csv and caps.csv, independent/event_deletions.csv, batches.csv in charged/charged.zip |
| Table X and Supplement S-III-F · steady tones | main | main/budget_controls.csv (held_out rows), main/local_check.csv, main/ml_summary.csv and main/ml_folds.csv. See [comparison protocol](PILOT_COMPARISONS.md). |
| Table XI and selection variation | channels and selection | returns/fade_bins.csv. The optional selection mode regenerates selection/pooled.csv and pool_delta.npz from 512 seeds and compares them with the supplied inputs. |
| S-IV and S-V · finite comparisons and critical charge | design, bounds, deep | finite_pair/finite.csv and weight.csv, numerical/code/upper/causal.csv, independent/split_iv.csv and crossing_iv.csv. The optional deep run reconstructs the numerical/proofs/crit mesh before regenerating the 56-node check. |

## Reading the theory alongside the checks

* Section IV compares preplanned counts at fixed charge. The short adaptive observation at its end applies only to the stated Gaussian tracking regime.
* Section V, Theorem 2 gives the cold-start placement result with free reads. For the example with N = 8 and m = 4 the separation factor is one on odd k and zero on even k. At h = 4 only odd k change the target. At h = 1 the even shift k = 2 changes the prediction but remains invisible to the midpoint. The placement checks use this target-dependent constraint set.
* Supplement S-V contains Theorem 3 on stopping, its exponent, the critical charge analysis and the finite checks. See numerical/proofs/crit/local_proof.md and the entries above. The proof of the first-order causal comparison in Theorem 1(3) stays in Appendix A. Former Appendices C and D are now B and C.
* Section VI and S-III report the receiver studies. Table X reports the steady-tone grid. The fading bins are Table XI. Code paths such as checks/F5.pdf are historical names. Use the mapping above for the current display numbers.

## Analysis order and limits

* The 150-bit four-pilot check for Table II and the 160-bit phase-cell rule for Fig. 2(b) use different receivers. Both have a branch at net energy 900. The acquisition examples are not universal thresholds.
* The design analysis compares a fixed baseline over exactly the same 1,225 feasible splits at both sites. To keep the continuous controls fixed across hosts, design uses the archived free.csv. Bounds recomputes that search and compares its fields against the same reference. The separate fixed-ratio sweep runs in figure2, bounds, all and deep. Channels alone uses archived retuning controls. The all mode recomputes them.
* The bounds pipeline replays the numerical certificates, not just their printed centers. It checks 23 reference tables and retains all script assertions. Closeness of a stored midpoint alone cannot certify a bound. A few computational notes refer to earlier section and equation numbers. Use the paths in this map for the final numbering.
* Selection regenerates the pooled training and testing curves and their bootstrap bands. Its data are separate from the four-seed plot sweep. The standard run uses the frozen pooled curves for the jackknife. The archived 56-node table is consumed by independent/enclose.py. None of these calculations load board drivers.
* The original Octave and C++ checks are included for specialists with those external tools. They are not invoked by the default runner. In a writable copy of the output containing numerical/code, the optional commands are python -B finite_pair/run.py numerical/code/input/events.csv and python -B robustness/run.py numerical/code. The portable versions implement the angular mesh in Python and compare the Python gain calculations with archived summaries. They do not certify an independent host or a rerun of an external compiler.
* The scripts deliberately retain all raw-code comparisons and the failed prespecified tests. File-level plans describe the historical protocol. Archive names, reload indices and filenames are local to the experiment. Raw inputs are observations of a conducted tone, not an over-the-air beamforming demonstration.

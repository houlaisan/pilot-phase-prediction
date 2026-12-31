# Pilot placement for carrier phase prediction

**Offline reproducibility package · v1.5.0**
When does an extra pilot improve a carrier phase prediction? This repository includes finite-budget certificates, simulation code and 344 conducted IQ records from two independently clocked AD9361 radios. It covers the numerical and measurement results for a study of ambiguity-aware pilot placement. The hardware experiments use a wired link.

[Study map](PAPER_MAP.md) · [Results and limitations](EVIDENCE.md) · [Data dictionary](DATA.md) · [Versioned download](https://github.com/houlaisan/pilot-phase-prediction/releases/tag/v1.5.0)

The number of pilots counts new observation windows. The slope-aided pair uses raw samples within a window. The archive fit includes an earlier phase observation. See [receiver definitions](EVIDENCE.md#receiver-information) before comparing the rows.

The main mode now reports all three sample budgets at all three attenuation settings, with both raw and half-code-centered IQ. See [the comparison protocol](PILOT_COMPARISONS.md) for the single-tone likelihood sensitivity, the local variance calculation and instructions for reading Table X.

The scripts run locally. No radios, vendor tools or credentials are required.

## Quick start

Use a short, writable path. The tested runtime is 64-bit CPython 3.13.5 on Windows. Use a fresh environment. From the extracted package or cloned repository root run

    python -B run.py check
    python -m pip install -r requirements.txt
    python -B run.py certificate ../bounds
    python -B run.py main ../pilot_comparison
    python -B run.py figure2 ../bridge
    python -B run.py figure3 ../turns
    python -B run.py branches ../branches

The check uses only the standard library. The other commands use the pinned numerical packages. Each analysis needs a fresh output path outside this directory. Keep assertions on. Run the article pipeline, including figure generation, with

    python -B run.py all ../replication

The portable Figure 3 uses a wiring diagram in panel (a). Panels (b) and (c) reproduce the measured phase and all 320 returns. The all mode exports all five figures. To substitute the locally typeset Figure 3 with the board photos, use the optional command below.

    python -B export_figures.py ../replication ../figures --figure3 ../EN/Fig3.pdf

A complete run also exports selected table rows in paper_tables/. After installing dependencies, the analysis runs offline. No boards, vendor tools, accounts, proprietary drivers or hardware programming steps are needed. Keep the file bytes unchanged when unpacking or cloning. The root SHA256SUMS covers all supplied files except itself. It detects file changes, not authorship or acquisition time.

## What to run and where to look

Replace MODE and OUTPUT in `python -B run.py MODE OUTPUT`. Paths below are relative to OUTPUT.

| Mode | Question | First output to read |
|---|---|---|
| certificate | Can four pilots beat every triple at the specified budget? | certificate/certificate.csv and console counts. See certificate/cell.csv for the separate figure receiver. |
| charged | Can one charged design cover multiple prediction horizons? | charged/charged.zip, especially bounds.csv, odd.csv and batches.csv |
| returns | Which slips change the prediction, and what did each pair observe? | returns/horizon.csv, returns/receiver_info.csv, returns/history.csv and returns/summary.csv |
| main | How does a pair selected on other reloads compare with a fixed triple at equal sample count? | main/budget_controls.csv, main/folds.csv, main/local_check.csv and main/ml_summary.csv |
| main | When does a fixed nonuniform split help? | main/allocation_summary.csv, main/allocation_windows.csv and main/line_check.csv |
| discovery | Can a geometry score rank error, and where do off-peak estimates land? | discovery/rank.csv and discovery/off.csv |
| prospective | Which branch predictor wins when the rules disagree? | prospective/inference.csv, reload_votes.csv and layout_hits.csv |

The [interpretation guide](EVIDENCE.md) gives numerical targets, failed comparisons, acquisition exceptions and limitations. [Data notes](DATA.md) describe the raw files and windows. Acquisition notes are frozen records of procedures and amendments. No commands from those notes are required to replay the data.


## Full paper and supplementary checks

The [paper map](PAPER_MAP.md) lists exact output files and dependencies. The modes below also work separately. Give each invocation a different, nonexistent output folder. On Windows, keep the path short.

| Mode | Contents |
|---|---|
| core | Six core modules above. Useful for checking an installation. |
| branches | Reconstruct the centered Table VI means and classify frequency estimates using a separate stretch of each recording. See centered_summary.csv and branch75_counts.csv. |
| radio | Includes branches. Replay the 32-sample and 16-sample comparisons, short-history controls, weak tones, historical two-record scan and allocation diagnostics. Check the integer splits and residual-frequency search in Table VI and Supplement S-III. |
| channels | Generate Fig. 4 and repeat the fading-bin and diffusion calculations. |
| design | Regenerate the finite pair benchmark, position and split comparisons, two families of correction-gain trials and posterior-risk controls. |
| figure3 | Replay the 32 retuning records. Inspect Figure_03.pdf and figure3/ for the raw-sample trace, event labels, eight horizons and plot coordinates. |
| figure2 | Rebuild all three panels of Fig. 2 and compare the new support and fixed-ratio tables with their references. |
| bounds | Run figure2, check the upper and lower bounds, repeat the continuous search at 480 and compute the ablations and numerical diagnostics. |
| all | Combine core, radio, channels, design and bounds. Export Figures 1 through 5 plus [the setup for Figure 3](TESTBED.md). |
| selection | Optional long run. Regenerate the 512-seed training/test grid and confidence bands used in Supplement S-III. |
| deep | Optional long run. Rebuild the two critical-budget meshes and the continuous fixed-ratio data for Fig. 2(c). |

Selection and deep also rebuild inputs that all takes from archived files. The fixed-ratio sweep for Fig. 2(c) runs in both all and deep. To request them explicitly, run

    python -B run.py selection ../selection_run
    python -B run.py deep ../mesh_run

Leave Python assertions on. Use a dedicated local environment. If memory is limited, set TSP_JOBS and FREE_JOBS to 1 before a long run. For readability the paper rounds upper bounds upward and lower bounds downward. A simulated receiver and a certified bound are distinct outputs. A small difference between interval centers alone does not prove a strict inequality.

## Reuse and attribution

* **Code** in Python, C++ and Octave is available under the [MIT License](LICENSE). Include the copyright and permission notice when redistributing the software or substantial portions of it.
* **Data and documentation** are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This covers measurements, acquisition records, reference tables, data archives and documentation. See the [license text](LICENSE-DATA.txt). Credit the contributors, link the source and license, and indicate changes.
* Dependencies retain their own licenses. The research manuscript is outside this repository.

Suggested attribution for materials in this release

> Pilot Phase Prediction contributors (2026). *Pilot placement for carrier phase prediction*, v1.5.0. [Source](https://github.com/houlaisan/pilot-phase-prediction/tree/v1.5.0). Data and documentation under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Acquisition notes preserve the original experiment names and may mention lab-only tools. Follow [PAPER_MAP.md](PAPER_MAP.md) for current paths. The default workflow uses Python. Optional C++ and Octave cross-checks are described separately.

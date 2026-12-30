# Figure 3 · Conducted measurement setup

```
independent clock A                                  independent clock B
     ZU15 + AD9361         fixed inline pad           SC706 + AD9361
          TX1   ────────────── 30 dB ─────────────────────► RX1
       3500.96 MHz                                   3500 MHz nominal LO
                                                       120 kS/s complex
```

Panel (a) shows only the measured direction. Both boards use AD9361 front ends. Both boards have independent reference clocks. For the retuning test the receiver makes a 5 MHz excursion before returning to the nominal frequency. Each stored record contains 65,536 complex samples.

The fixed pad stays in the path. The 55, 65 and 75 dB settings in Table VI are transmitter attenuation settings, not values of that pad or calibrated receive SNRs. Pilot designs use samples from the recorded continuous tone. Different sample counts simulate energy allocations in offline processing. The setup does not perform over-the-air joint transmission.

## Evidence map

* `returns/` covers stable and retuned windows. See Table V and Fig. 3 for phase prediction and Supplement Fig. 5 for the diagnostic plots.
* `main/` contains the 72 balanced records for the short-history and allocation comparisons. Run `python -B run.py branches ../branch_output` for the frequency labels in S-III-G. The primary Table VI comparison retains all windows.
* `discovery/` and `prospective/` are separate experiments. Their layout tests do not define the post hoc labels for Table VI.

## Figure 3 replay

Run `python -B run.py figure3 ../turns` from the package root. The fresh directory receives a portable PDF and a figure3 subdirectory. The latter contains the following outputs.

* inputs.sha256 lists all 32 IQ files in returns/data/batch*/hop?.bin. Each contributes ten retunings. The two spacings and eight horizons reuse those 320 events. all_events.csv has 5,120 rows, checked against returns/ref/horizon_events.csv.
* single_return.csv lists all eight horizons of the unique 2 ms pair slip. The event is batch3/hop7.bin, zero-based event 7. The origin is sample 4800 + 6000 times the event index. The four historical samples at offsets −2464 through −2461 estimate a coarse slope. The 6 and 8 ms windows retain 8 and 24 samples. The fit uses the principal phase difference. The measured phase in trace.csv uses the first pilot's averaged phasor as its origin. The 480 samples are derotated, wrapped, and plotted without bridging the ±180 degree cut.
* anchors.csv reports measured and predicted phases in degrees. Two separate 24-sample scoring windows at 9 and 10 ms yield the annotated absolute errors. The trace after the last pilot is not available to the two-pilot predictor.
* For panel (c) select d=8 from summary.csv. This pair uses 4 and 28 samples at 0 and 8 ms. The reference at each target has 24 samples. The offline diagnostic uses densely unwrapped phases over offsets −12 through 1939 to select the turn, with no change to the pilot means. At 8 ms the turn term cancels. The continuous error remains.
* The publication graphic uses two separate equipment photographs in (a). The public plot substitutes a labeled schematic. For exact typesetting with the local manuscript files, copy event.tex and aggregate.tex from the output into a copy of the manuscript's figure3 folder and compile Fig3.tex. No photo is needed to reproduce the numerical results.

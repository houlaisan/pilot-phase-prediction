# Figure 3 · Conducted measurement setup

```
independent clock A                                  independent clock B
     ZU15 + AD9361         fixed inline pad           SC706 + AD9361
          TX1   ────────────── 30 dB ─────────────────────► RX1
       3500.96 MHz                                   3500 MHz nominal LO
                                                       120 kS/s complex
```

The photograph in the article shows two installed coaxial cables. The measurements here use only the direction shown above. Both boards have independent reference clocks. For the retuning test the receiver makes a 5 MHz excursion before returning to the nominal frequency. Each stored record contains 65,536 complex samples.

The fixed pad stays in the path. The 55, 65 and 75 dB settings in Table VI are transmitter attenuation settings, not values of that pad or calibrated receive SNRs. Pilot designs use samples from the recorded continuous tone. Different sample counts simulate energy allocations in offline processing. The setup does not perform over-the-air joint transmission.

## Evidence map

* `returns/` covers stable and retuned windows. See Table V and Fig. 4 for phase prediction and Supplement Fig. 6 for the diagnostic plots.
* `main/` contains the 72 balanced records for the short-history and allocation comparisons. Run `python -B run.py branches ../branch_output` for the frequency labels in S-III-G. The primary Table VI comparison retains all windows.
* `discovery/` and `prospective/` are separate experiments. Their layout tests do not define the post hoc labels for Table VI.

Figure 3 is a photograph from the article, not a plot calculated from IQ samples. The public replay provides this setup description. When the local manuscript source is available, the figure exporter can also copy the original Bench.pdf without modifying it. The plot files for Figures 1, 2, 4, 5 and 6 are generated from their respective workflows.

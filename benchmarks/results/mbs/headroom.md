# E0 headroom (2026-09-25 23:14)

2820 injections (expected S/N 3-15), 1000 null light curves. Random phases are shared by all estimators of an injection (paired); 95 % CIs from a star bootstrap.

| estimator | S/N ratio vs biweight, all | S/N 3-10 | same, noise from null light curve, S/N 3-10 | median retention, all | S/N 3-10 |
|---|---|---|---|---|---|
| umi | 0.979 [0.975, 0.983] | 0.965 [0.959, 0.969] | 0.955 [0.950, 0.961] | 0.784 | 0.766 |
| biweight | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.760 | 0.752 |
| masked | 1.037 [1.031, 1.044] | 1.032 [1.024, 1.038] | 1.010 [1.003, 1.017] | 0.950 | 0.947 |
| masked_whitened | 1.060 [1.049, 1.070] | 1.048 [1.035, 1.058] | 1.022 [1.013, 1.032] | 0.948 | 0.949 |
| biweight_whitened | 1.017 [1.014, 1.021] | 1.016 [1.012, 1.021] | 1.017 [1.013, 1.021] | 0.761 | 0.750 |

Predicted efficiency gain from the gate ratio g:
- ln(g)/ln(15) on the X1 S/N mix: +1.7 pp
- X1 logistic (TLS-biweight, FAP 1 %; w = -10.22 + 4.21 ln S/N) on the S/N 3-10 injections: +1.5 pp [+1.1, +1.9]

Null SES (masked_whitened, D = 3 h, cells >= 1 d apart): median mean -0.016, median SD 1.069 over 1000 light curves
Null SES (biweight_whitened, D = 3 h, cells >= 1 d apart): median mean -0.059, median SD 1.079 over 1000 light curves

**Gate G0 (masked_whitened / biweight, median, S/N 3-10 >= 1.05): 1.048 [1.035, 1.058] -> FAIL; not robust (CI includes values < 1.05)**

Notes (whole-branch review, 2026-09-25):
- baseline_mult was inactive in tuning (mult x D <= 1 d for T14 <= 8 h with floor 1.0): the effective tuned parameters are the baseline floor (1.0 d), polynomial order (1) and whitening window (2 d).
- The tuning set shared 1 star with X1's evaluation stars (TIC 441030229, a promoted spare); re-scoring without it gives the same winning parameters (1.0792 vs 1.0786). tuning_stars() now excludes all X1 TICs.
- Durations are odd cell counts (T14 = 2 h -> 13 cells = 2.17 h), so absolute retention is diluted by up to 1/n for all estimators alike; ratios are unaffected.
- 'snr' takes its noise from random phases on the injected light curve (spec); those baselines can include the true transits. 'snr_null' uses the same phases on the star's uninjected light curve, as a robustness check.

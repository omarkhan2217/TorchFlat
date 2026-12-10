# SPIKE: GP matched filter vs biweight, known ephemeris (2026-09-26 17:38)

2820 X1 injections (expected S/N 3-15), E0-identical inputs and random phases. 'null' = noise from the star's uninjected light curve with its own GP fit.

| arm | stratum | n | GP / biweight S/N (null) | GP / biweight S/N (same LC) | median retention GP / biweight |
|---|---|---|---|---|---|
| gp | quiet (beta3h < 1.2) | 2234 | 1.008 [1.000, 1.014] | 1.071 [1.063, 1.081] | 0.899 / 0.766 |
| gp | mid (1.2-1.5) | 193 | 1.066 [1.019, 1.110] | 1.099 [1.053, 1.160] | 0.848 / 0.696 |
| gp | red (beta3h >= 1.5) | 359 | 1.337 [1.238, 1.509] | 1.329 [1.253, 1.455] | 0.767 / 0.728 |
| gp | all | 2786 | 1.020 [1.014, 1.026] | 1.086 [1.077, 1.095] | 0.886 / 0.760 |
| gp_oracle | quiet (beta3h < 1.2) | 2234 | 1.094 [1.088, 1.102] | 1.088 [1.080, 1.095] | 0.930 / 0.766 |
| gp_oracle | mid (1.2-1.5) | 193 | 1.158 [1.127, 1.221] | 1.097 [1.049, 1.137] | 0.892 / 0.696 |
| gp_oracle | red (beta3h >= 1.5) | 359 | 1.425 [1.337, 1.583] | 1.264 [1.214, 1.375] | 0.793 / 0.728 |
| gp_oracle | all | 2786 | 1.108 [1.102, 1.115] | 1.096 [1.090, 1.103] | 0.913 / 0.760 |

GP calibration on null light curves: SD of the analytic random-phase S/N, median 0.988 (1.0 = noise model matches) over 2820 light curves.
Consistency with E0: biweight snr reproduced for 2815 injections, max |diff| 0.00e+00.

**Gate on the realistic 'gp' arm (red >= 1.1 and quiet >= 0.98, snr_null medians): red 1.337, quiet 1.008 -> PASS**
Oracle upper bound (hyperparameters from the uninjected light curve): red 1.425, quiet 1.094.

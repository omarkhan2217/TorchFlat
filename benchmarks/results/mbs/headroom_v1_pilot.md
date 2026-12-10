# E0 headroom (2026-09-25 21:08)

30 injections (expected S/N 3-15), 0 null light curves.

| estimator | median S/N ratio vs biweight, all | ... S/N 3-10 | median retention, all | ... S/N 3-10 |
|---|---|---|---|---|
| umi | 0.994 | 0.934 | 0.785 | 0.769 |
| biweight | 1.000 | 1.000 | 0.797 | 0.792 |
| masked | 1.032 | 1.027 | 1.008 | 1.101 |
| masked_whitened | 1.015 | 1.016 | 1.002 | 1.062 |
| biweight_whitened | 1.008 | 1.000 | 0.780 | 0.788 |

Predicted efficiency gain on the X1 S/N mix: ln(g)/ln(15) = +0.6 pp


**Gate G0 (masked_whitened / biweight, median, S/N 3-10 >= 1.05): 1.016 -> FAIL**

# C probe: UMI weight variants, known ephemeris (2026-09-26 02:36)

2820 X1 injections (expected S/N 3-15); variants {"umi_a2": [2.0, 0.0], "umi_a1": [1.0, 0.0], "c_u03": [2.0, 0.3], "c_u06": [2.0, 0.6]} as (alpha, u0). Paired random phases; 95 % CIs from a star bootstrap.

| variant | S/N vs biweight, all | S/N 3-10 | S/N 3-10, noise from null light curve | predicted detection change vs biweight, S/N 3-10 (X1 curve) | parity (>= 0.99)? |
|---|---|---|---|---|---|
| umi_a2 | 0.977 [0.973, 0.981] | 0.963 [0.958, 0.968] | 0.955 [0.950, 0.959] | -1.1 pp | no |
| umi_a1 | 1.001 [1.000, 1.001] | 1.000 [1.000, 1.001] | 1.001 [1.000, 1.001] | +0.0 pp | yes |
| c_u03 | 0.991 [0.989, 0.993] | 0.984 [0.982, 0.986] | 0.982 [0.979, 0.984] | -0.5 pp | no |
| c_u06 | 1.000 [0.999, 1.000] | 0.998 [0.998, 0.999] | 0.998 [0.997, 0.999] | -0.0 pp | yes |

Median depth retention by injected depth / sigma(10-min) (where the depth edge lives):

| variant | 0-1 | 1-2 | 2-4 | 4-inf |
|---|---|---|---|---|
| biweight | 0.742 (n=1473) | 0.769 (n=1036) | 0.783 (n=300) | 0.826 (n=6) |
| umi_a2 | 0.758 (n=1473) | 0.792 (n=1036) | 0.820 (n=300) | 0.885 (n=6) |
| umi_a1 | 0.742 (n=1473) | 0.769 (n=1036) | 0.782 (n=300) | 0.831 (n=6) |
| c_u03 | 0.748 (n=1473) | 0.775 (n=1036) | 0.807 (n=300) | 0.870 (n=6) |
| c_u06 | 0.741 (n=1473) | 0.770 (n=1036) | 0.788 (n=300) | 0.838 (n=6) |

**Variants reaching parity (go to the blind TLS probe): umi_a1, c_u06**

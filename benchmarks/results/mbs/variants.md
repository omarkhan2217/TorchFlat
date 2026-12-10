# C probe: UMI weight variants, known ephemeris (2026-09-26 15:16)

2820 X1 injections (expected S/N 3-15); variants {"umi_a2": [2.0, 0.0], "umi_a1": [1.0, 0.0], "c_u03": [2.0, 0.3], "c_u06": [2.0, 0.6]} as (alpha, u0). Paired random phases; 95 % CIs from a star bootstrap. 'null' = noise measured on the star's uninjected light curve (not contaminated by the transit).

## Detection side: S/N vs biweight

| variant | S/N 3-10 | S/N 3-10 (null) | null ratio by expected S/N 3-5 / 5-7 / 7-10 / 10-12.5 / 12.5-15 | predicted detection change, S/N 3-10 (X1 curve, per injection, null) |
|---|---|---|---|---|
| umi_a2 | 0.963 [0.958, 0.967] | 0.955 [0.950, 0.959] | 0.938 / 0.952 / 0.967 / 0.978 / 0.978 | -0.90 pp |
| umi_a1 | 1.000 [1.000, 1.001] | 1.001 [1.000, 1.001] | 1.000 / 1.001 / 1.001 / 1.000 / 1.002 | +0.18 pp |
| c_u03 | 0.984 [0.982, 0.986] | 0.982 [0.979, 0.984] | 0.976 / 0.979 / 0.988 / 0.993 / 0.992 | -0.37 pp |
| c_u06 | 0.998 [0.998, 0.999] | 0.998 [0.997, 0.999] | 0.996 / 0.998 / 1.000 / 0.999 / 1.001 | +0.10 pp |

## Depth side: paired retention difference vs biweight (mean-baseline convention), S/N 3-10

| variant | all S/N 3-10 | d/sigma10 0-1 | d/sigma10 1-2 | d/sigma10 2-4 | d/sigma10 4-inf |
|---|---|---|---|---|---|
| umi_a2 | +0.0135 [+0.0099, +0.0158] | +0.0073 [+0.0028, +0.0111] (n=1473) | +0.0192 [+0.0171, +0.0220] (n=1036) | +0.0340 [+0.0281, +0.0394] (n=300) | - (n=6) |
| umi_a1 | -0.0003 [-0.0005, -0.0000] | -0.0003 [-0.0006, +0.0000] (n=1473) | -0.0001 [-0.0003, +0.0001] (n=1036) | +0.0006 [+0.0002, +0.0010] (n=300) | - (n=6) |
| c_u03 | +0.0021 [+0.0013, +0.0032] | +0.0009 [-0.0003, +0.0022] (n=1473) | +0.0047 [+0.0034, +0.0065] (n=1036) | +0.0156 [+0.0136, +0.0174] (n=300) | - (n=6) |
| c_u06 | +0.0002 [-0.0002, +0.0006] | -0.0002 [-0.0005, +0.0003] (n=1473) | +0.0007 [+0.0003, +0.0011] (n=1036) | +0.0033 [+0.0026, +0.0040] (n=300) | - (n=6) |

Coverage (I6): mean in-transit |u| ~ depth / (c * 0.6745 * sigma_2min) has median 0.13, p95 0.33; 7.1 % of injections exceed 0.3 and 0.0 % exceed 0.6, so the u0 = 0.3 / 0.6 variants are only sampled where they barely differ from the symmetric weight. A null depth edge for them means 'not sampled', not 'absent'.

Declared rule (parity only, pooled 'snr' median >= 0.99): umi_a1, c_u06
**Corrected rule (parity on null noise and predicted change >= -0.5 pp, AND a depth edge whose CI excludes 0; umi_a1 is the symmetric control): none**

The rule was corrected after the adversarial verification, before the run finished; both are reported.

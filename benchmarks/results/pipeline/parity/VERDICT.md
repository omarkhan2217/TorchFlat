# Parity gate verdict: PASS

Analyzed 2026-10-20 06:25 after the run finished (7,847 jobs, 0 missing, 0 errors).

| Gate (PREREGISTRATION.md) | Result | Pass |
|---|---|---|
| pROC gpu_bw - tls_bw, 95 % CI inside +-1 pp | -0.01 pp [-0.74, +0.95] (S/N 3-10: +0.27 [-0.91, +1.51]) | yes |
| S/N at 50 % efficiency within 0.2 | 9.31 vs 9.29 | yes |
| Missing + error keys <= 2 % | 0 % | yes |

At FAP 1 %: thresholds SDE 12.31 (GPU) vs 12.33 (TLS), efficiency 42.6 % vs 42.7 %, discordant pairs 51 / 53.
The GPU biweight + TLS-equivalent search is at parity with wotan + TLS on fresh injections. Tasks 6-11 stand.

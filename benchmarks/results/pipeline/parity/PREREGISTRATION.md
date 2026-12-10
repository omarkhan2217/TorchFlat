# Parity gate: GPU search (gpu_bw) vs wotan + TLS (tls_bw)

Written 2026-10-20 03:00 local, after planning and before any run. Harness: `benchmarks/pipeline_eval.py` (plan Task 5).

## Question
Is the GPU biweight (wotan-exact) + TLS-equivalent GPU search at parity with wotan + TLS on **fresh** injections?

## Design
- The E1 core keys (4,800 injections on 1,600 stars, 3,047 nulls), injections regenerated with seed `SEED_DEV = 20261020` (not E1's).
- Same E1 conventions: window 0.5 d, mean normalisation, 10-min bins with >= 3 cadences, TLS period range 0.5 d to half the span, common cadence mask.
- Detection: score >= threshold from this run's nulls, period within 1 %, epoch within T14/2. Counting under R1 (identical for single-candidate arms).

## Gate (pass if all hold)
1. pROC (FAP 0.5-5 %, star bootstrap, thresholds re-derived) gpu_bw - tls_bw: 95 % CI inside +-1 pp, overall.
2. S/N at 50 % efficiency within 0.2.
3. Missing + error keys <= 2 %.
Spike 4 (E1 injections) gave -0.01 pp [-0.79, +0.94]. On FAIL, stop and report; Tasks 6-11 depend on this core.

## Seen before this document
Two smoke jobs (TIC 41087248 k=3, TIC 231831315 k=1): both arms ran, SDE 5.84/5.52 and 21.71/21.83.

# Null-calibration check (plan Task 8 Step 5)

Written 2026-10-20 03:11 local, before the run. Arm `nullcal` in `benchmarks/pipeline_eval.py`.

## Question
Are per-star p-values (observed SDE vs 100 surrogate SDEs of the same star) calibrated on REAL transit-free light curves?

## Design
120 random E1 null light curves (seed `SEED_DEV`), wotan biweight, mean norm, 10-min grid, GPU search. 100 surrogates each (recipe in `torchflat/nulls.py`; no candidate mask since nulls have no injection). p = empirical, GPD tail beyond the null maximum.

## Pass
Fraction of stars with p < 0.05 is <= 0.075 (1.5 x alpha), and fraction with p < 0.01 is <= 0.03. With 120 stars these have large sampling error (SE 0.02 at alpha = 0.05), so a fail is a flag to inspect, not proof.

## Deviation from the plan (Task 8 Step 5)
Plan: 500 stars x 200 nulls. Measured cost 0.43 s per null search (GPU shared with the parity run): 200 nulls = 85 s per star, so 500 stars would take ~12 h. Reduced to 120 x 100. This also means Task 11's null budget needs nulls only for candidates above the SDE floor.

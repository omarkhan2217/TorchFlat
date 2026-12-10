# Development-sector ablation of the GPU search pipeline (plan Task 11)

Written 2026-10-20 03:56 local, after planning and before any dev_ablation run row exists. Harness: `benchmarks/pipeline_eval.py`. Spec rulings R1-R5 apply (`docs/superpowers/specs/2026-10-20-gpu-transit-search-pipeline-design.md` section 8b).

## Status of the dependency
The parity gate (`../parity/`, Task 5) was still running (2,500 of 7,847 jobs) when this run was launched, at the user's request. **If the parity gate fails, this run is invalid and is reported as built on an unvalidated search.**

## Sample
E1 core keys: 4,800 injections (fresh seeds, `SEED_DEV = 20261020`) and 3,047 nulls. Jobs are ordered by a seeded star permutation (all keys of a star contiguous), so any completed prefix is a random star subset. Analysis uses the completed leading stars. **Subset rule:** if the full run cannot finish, analysis uses the completed prefix; this is decided now and does not depend on any outcome.

## Arms (paired on the same light curves)
| Arm | What | Source |
|---|---|---|
| tls_bw | wotan biweight + mean norm + TLS, score = SDE | parity folder |
| S0 | GPU biweight + TLS-equivalent GPU search, SDE | parity folder (gpu_bw) |
| S1 | S0 + gated prewhitening (beta3h >= 1.2), SDE | derived from S4 iteration 1 |
| S2 | S1 + model-shift/sine veto (vetoed score = 0), SDE | derived |
| S3 | S2 + per-star nulls, score = -log10 p (vetoed = 0) | derived |
| S4 | S3 + mask-and-repeat, up to 3 candidates | dev_ablation `S4` |
| S4u | S4 with UMI alpha = 1 as the flattener | dev_ablation `S4u` |
| tls_bw_v | tls_bw with the same veto applied at the TLS top peak | dev_ablation |

Pipeline arms use E1's common cadence mask as the valid mask. Vetting runs on the searched (prewhitened) residual. Nulls: 100 surrogates per candidate (the plan said 200; cost), skipped for vetoed candidates (score 0 anyway). Candidate floor SDE >= 7, window 0.5 d.

## Counting and metrics
R1: an injection is detected if a candidate that matches it (period within 1 %, epoch within T14/2) has score >= the threshold; a null's score is its best candidate. Thresholds come from each arm's own nulls. pROC over FAP 0.5-5 % with a 300-resample star bootstrap and thresholds re-derived per resample (`x1_detection.analyze`).

## Pre-registered reading
- **Primary:** S4 - tls_bw, all core injections (and S/N 3-10 regime). Claim if the 95 % CI lower bound is above 0.
- **Adoption gates (increments, 95 % lower bound > 0):** S1-S0, S2-S1, S3-S2, S4-S3. A stage that fails its gate is reported as failing and stays in the table.
- **Matched stages:** tls_bw_v - tls_bw, and S4 - tls_bw_v (pipeline gain beyond what the same veto gives wotan + TLS).
- **Flattener:** S4u - S4.
- **R2:** the veto may remove at most 1 % of true FAP-1 % detections overall and 3 % within any Tmag bin; reported by `veto_kills`.
- **Stop rule:** missing + error keys above 2 % of the analysed universe block analysis.
- **Timing:** mean wall seconds per star per arm, extrapolated to a 20k-star sector.

## Seen before this document
Three smoke jobs (TIC 41087248 k=2; TIC 38603976 k=0, k=2; TIC 231831315 k=1): arms run; S4 and tls_bw_v agree on bright injections (SDE 20-22); S4 found no candidate on two faint fresh injections. The parity run's own partial rows have not been analysed.

## Known limitations
- Post hoc development sector; no claim without an independent sector.
- Fresh injections differ from E1's, so E1 numbers are not directly comparable.
- The GPU is shared with the parity run while this runs, so timings are pessimistic and are re-measured afterwards.

## Deviation (2026-10-20 06:45, after 285 jobs, before any outcome analysis)
Measured throughput on the free GPU was 205 jobs/hour (35 h for the full sample); each job spent ~57 of 130 s on the secondary S4u arm. S4u is dropped from the main pass (the first ~285 rows keep it). The S4u - S4 comparison will be run on a seeded star subset afterwards (config \`dev_s4u\`) with the same rules. Primary and gated comparisons are unchanged. The run was restarted with 8 workers; it resumes from the finished keys.

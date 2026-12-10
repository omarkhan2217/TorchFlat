# GP-whitened blind search v2 vs biweight + TLS: pre-registration

Written 2026-09-28 at 00:30 local, before the v2 run. Code: `benchmarks/gp_search.py` (v2). Sample: `../gp_search/selection.json`, frozen with v1, seed 20260927, unchanged.

## Why v2: v1 was stopped

v1 (`../gp_search/`) ran from 23:30 to 00:21 on 2026-09-27/28 and was stopped after 254 rows. An adversarial code review running alongside it found three defects:

1. **Silent crashes.**
   - When pass 1 locked onto a short-period, long-duration peak (P ≤ 3·D), the pass-2 mask covered every cell and celerite2 crashed the worker natively.
   - No error row was written. Four jobs were silently lost, and the pool would have hung at the end.
   - Dropped keys vanish from both arms in the merge.
2. **Flare artefacts.**
   - Pass 2 recomputed the clip only on the unmasked cells, so flares inside the mask came back unclipped.
   - The masked refit could also drop the short-timescale GP term.
   - Flares then became single-event dips with MES 20–150. The 2-event peaks escaped the veto, which required at least 3 events.
   - Those artefacts would have set the GP arms' null thresholds.
3. **Missing short durations.** The shortest box was 70 min, while 17 % (red) and 25 % (quiet) of injections have T14 < 70 min, which TLS resolves.

The v1 pre-registration also misstated its own time: it said 23:40, but was written at 23:30. The v1 rows are kept for the record and will not be analyzed.

## What was seen before this document

- **v1 review.** The reviewers read v1 rows, including MES on injections, and a verifier's proxy showed that recovered injections had MES 5.5–38. No GP vs TLS detection rate was computed.
- **v2 debugging** used 17 light curves, all bwgp arm:
  - the six v1 artefact nulls (TIC 52242947, 50472380, 278634010, 441113522, 302298212, 441423591; k = 3) went from MES 20–150 in v1 to 6.2–9.4 in v2, with two vetoed;
  - the three crash jobs (300266322 k1, 140801898 k0/k3) now run, with the refit skipped;
  - six random red injections at S/N 8–15 (350930869 k2, 204441631 k0, 394634284 k0, 237939318 k1, 141865875 k0, 238180766 k2) were all recovered;
  - two timing jobs.
- All of these are in the sample. No parameter was tuned on them: the fixes are the defect repairs listed below.

## Changes from v1 (all else identical to `../gp_search/PREREGISTRATION.md`)

- **Pass-2 mask.** ±1.0 D around each pass-1 event (was ±1.5 T14). The refit is skipped, keeping the pass-1 model, if the mask would cover more than 1/3 of the finite cells.
- **Clipping.** Upward 5σ outliers are flagged against the GP prediction on all finite cells, plus one cell of flare tail. Clips accumulate across passes.
- **Fit guard.** `fit_noise` raises an error (recorded as an error row) below 100 usable cells or on non-finite hyperparameters.
- **Durations.** Boxes of 3, 5, 7, 9, 13, 19, 25, 37, 49 and 73 cells (30 min to 12.2 h).
- **Veto.** A single event carrying more than 70 % of the peak's inverse-variance weight vetoes the peak when it has 2 or more events (was 3 or more).
- **Grid.** 10-min cells with fewer than 3 cadences are dropped, as in E1's TLS binning.
- **Box solves.** m^T C⁻¹ m comes from 2-D prefix sums of the explicit C⁻¹. This gives identical results to 1e-9 and is about 5× faster.
- **Run hygiene.** Lost tasks time out after 30 min instead of hanging. `analyze` lists selected keys without an ok row and counts them against the 2 % stop rule.
- **Workers.** 6 (v1 actually ran with 6, not the 5 its text stated).

## Stratum definition (clarified, unchanged)

β3h is computed on the E1 null light curve: biweight residual, mean-normalized, 10-min bins with at least 3 cadences, segments concatenated.

β3h = MAD of means over consecutive blocks of 18 kept bins ÷ (MAD of bins / √18).

Blocks can straddle gaps. The red/mid stratum is β3h ≥ 1.2: 676 stars, 1,041 injections and 676 nulls. The quiet control has 300 injections at S/N_exp 7–15 and 300 nulls.

## Primary test and decision (unchanged)

**bwgp − biweight(TLS) on the red/mid stratum.** Paired partial ROC over FAP 0.5–5 %, star bootstrap with thresholds re-derived from the stratum's own nulls.

- **GO** if the 95 % CI excludes 0 on the positive side **and** the quiet-control pROC point estimate is ≥ −1 pp.
- Otherwise **NO-GO**.

The statistic is the final MES, set to 0 if vetoed. Detection needs |ΔP|/P < 1 % and epoch within T14/2.

## Secondary (reported, no decision)

- umigp − biweight(TLS) and umigp − bwgp.
- UMI α=1 (TLS) − biweight(TLS), from `x1_detection_meannorm_a1`.
- The S/N 3–10 regime and FAP-1 % efficiency with McNemar tests.
- Efficiency split by T14 < 70 min and ≥ 70 min.
- The null MES distribution, veto and refit-skip rates, and runtime.
- The fixed "sde7/sde9" rows of `analyze()` are MES 7/9 for the GP arms and are not interpreted.

## Process rules

- Errors plus missing keys above 2 % in a stratum: stop and investigate before any outcome analysis.
- No outcome analysis before completion. Progress, error and missing-key checks are allowed.
- Command: `X1_NORM=mean python benchmarks/gp_search.py run --workers 6`, then `analyze`.

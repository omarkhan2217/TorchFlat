# GP-whitened blind search vs biweight + TLS: pre-registration

Written 2026-09-27 at 23:40, before the run. Code: `benchmarks/gp_search.py`. Sample: `selection.json` (frozen, seed 20260927).

Before this was written, one pilot looked at outcomes on only two injections: TIC 41087248 k=0 and TIC 358154970 k=0, used for timing. Both were recovered by both arms.

## Question

Does a GP-whitened blind search, with a masked refit of the noise model, detect more injected transits than E1's biweight + TLS at matched false-alarm probability? The test is on the stars where the GP spike showed the gain, the red/mid-noise stars.

## Sample

- **Stars and injections.** The same stars and batman injections as E1 (`x1_detection_meannorm`, core bins, same seeds).
- **Stratum statistic β3h.** Computed from E1 null light curves: biweight residual, mean-normalized per segment, 10-min bins. β3h = MAD of 3-h (18-bin) block means ÷ (MAD of 10-min bins / √18).
- **Red/mid stratum (primary):** β3h ≥ 1.2, 676 stars. Includes all 1,041 core injections on those stars and 676 nulls.
- **Quiet control:** β3h < 1.2. 300 injections drawn at random from those with realized S/N_exp 7–15 (near threshold), plus 300 random nulls.

## Pipeline (frozen)

1. **Detrend.** biweight (wotan, 0.5 d; arm `bwgp`) or UMI α=1, u0=0 (the `umi_variants` CPU copy; arm `umigp`).
2. **Normalize and bin.** Mean-normalize per segment on the common valid mask, then mean-bin onto a 10-min grid. Subtract the per-segment mean.
3. **Pass 1.**
   - GP noise model (celerite2): SHO "rotation" (Q ≤ 10) + SHO (Q = 1/√2) + jitter. Fit by L-BFGS-B from 2 starts. Upward 5σ outliers are clipped and the model is refit.
   - Whitened box statistic at every cell for durations 1, 1.5, 2, 3, 4, 6, 8, 12 h (odd cell counts). A window needs at least half its cells.
   - Blind inverse-variance fold (`torchflat.search.fold_search`) over P from 0.5 d to half the span, with at least 2 events.
4. **Pass 2.**
   - Mask ±1.5 T14 around each pass-1 event and refit the GP hyperparameters on the rest.
   - Recompute the statistic on all cells and fold again.
5. **Veto.** If one event carries more than 70 % of the final peak's inverse-variance weight (with at least 3 events), the statistic is 0.
6. **Detection statistic.** Final MES, set to 0 if vetoed or if there were no events.
7. **Rotation-period exclusion.** Not used. It was dropped before any data: the GP spike showed the rotation term locking onto the planet's period, and exclusion would then delete the planet.

## Detection and metrics (same as X1/E1)

- **Detection.** Statistic ≥ threshold, with |ΔP|/P < 1 % and epoch within T14/2.
- **Thresholds.** Empirical, from the same stratum's nulls, per arm (FAP 1 %, 5 %).
- **Primary metric.** Paired partial ROC over FAP 0.5–5 %. Star-cluster bootstrap with thresholds re-derived from resampled nulls.

## Primary test and decision

**bwgp − biweight(TLS) on the red/mid stratum.**

- **GO** if the 95 % CI of the pROC difference excludes 0 on the positive side, **and** the quiet-control point estimate is ≥ −1 pp.
- Otherwise **NO-GO** for "GP search beats biweight + TLS".

## Secondary (reported, no decision)

- umigp − biweight(TLS), and umigp − bwgp, in both strata.
- UMI α=1 (TLS, from `x1_detection_meannorm_a1`) − biweight(TLS), in both strata, once that run finishes.
- The S/N 3–10 regime and FAP-1 % efficiency with McNemar tests.
- The null MES distribution (calibration), veto rates on injections and nulls, and runtime per light curve.

## Known limitations (stated in advance)

- Thresholds are stratum-specific; a survey would set one global threshold.
- The stratum is defined from biweight residuals of nulls. The selection is at star level and identical for all arms, so the paired comparison is fair, but results apply only to this stratum.
- Box template only, not limb-darkened. The fold uses a single phase per grid cell.

## Process rules

- Errors above 2 %: stop and investigate before analysis.
- No outcome analysis before the run completes. Progress counts and error checks are allowed.
- Commands: `X1_NORM=mean python benchmarks/gp_search.py run --workers 5`, then `... analyze`.

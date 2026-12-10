# E1: normalisation-corrected X1 re-run (amendment to X1's PREREGISTRATION.md)

Written 2026-09-27, before any E1 result existed.

## Why

X1 divided each light-curve segment by its **median** before TLS. TLS measures transit depth against a baseline of exactly 1 in the **mean** sense. When the binned mean sits above 1, TLS fits no transit at almost every trial period. The chi-square spectrum then goes flat, so tiny dips get very large SDE values, and some real transits get no fit at all.

The evidence:

- **Detection research** (`.superpowers/sdd/detection-research/RESULTS.md`). In X1, 22 biweight injections and 28 biweight null light curves had no TLS fit at all, against 5 and 6 for UMI.
- **Independent check** (`.superpowers/sdd/detection-research/normcheck/`), on 12 null light curves from X1's high-SDE tail and 8 near-threshold injections:
  - with mean normalisation, 2 of the 12 null light curves collapse (SDE 30.6 → 4.0 and 11.8 → 4.4);
  - the 8 injections are essentially unchanged (one drops from 8.7 to 6.0).

## The single change

Environment variable `X1_NORM=mean`. `seg_renorm` divides each segment by the **mean** of its finite common-mask cadences instead of the median.

Everything else is identical to X1:

- code: `benchmarks/x1_detection.py`
- stars: the same `sample.csv`, copied byte-identical
- seeds and injections
- cadence masks
- 0.5 d windows and 0.25 d gap segments
- 10-min binning
- TLS 1.32 settings
- detection criteria
- metrics and analysis code

Output goes to `benchmarks/results/x1_detection_meannorm/` (`X1_OUT`). The original X1 results are not modified.

## Metrics

The pre-registered X1 set:

- **Primary:** the paired UMI − biweight partial-ROC difference over FAP 0.5–5 %, for all core injections and for the expected-S/N 3–10 regime, with a star-bootstrap 95 % CI in which the thresholds are re-derived in every resample.
- **Secondary:**
  - FAP-1 % efficiencies and SDE thresholds
  - per-Tmag bins with Holm correction
  - S/N at 50 % efficiency
  - edge bins
  - the no-fit count per arm, meaning rows with no TLS transit fit (SDE ≤ 0 or no period)

## Decision rules

These were set in the detection-research memo before this run.

1. **Pilot check.** Mean normalisation must reproduce the probe values on the two light curves the research used: SDE ≈ 5.40 for TIC 31747723 and ≈ 5.55 for TIC 406344319. If it does not, stop and debug before the full run.
2. **No-fit counts.** These should fall to about 0. If they do not, stop and debug.
3. **Reporting.** Report the change as a documented deviation from X1's pre-registration, with X1 and E1 side by side.
4. **Interpretation.** If E1's UMI − biweight CI excludes 0, or the difference moves by more than about 2.5 pp (the CI half-width), rewrite the X1 conclusion. Otherwise keep the conclusion and update the numbers.

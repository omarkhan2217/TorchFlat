# X1 (median normalisation) vs E1 (mean normalisation): same stars, injections and settings

E1 finished 2026-09-27 at 03:57. 8,647 jobs plus 4 spare-replacement jobs, 0 errors. Full analysis: `analysis.md` / `analysis.json`.

## Decision rules (PREREGISTRATION.md)

| Rule | Result |
|---|---|
| 1. Probe light curves reproduce | Pass. TIC 31747723: 39.42 → 5.40. TIC 406344319: 37.51 → 5.59. |
| 2. No-fit counts fall to about 0 | Pass. biweight: 22 → 0 injections and 28 → 0 nulls. UMI: 5 → 0 and 6 → 0. |
| 4. Rewrite the conclusion if the CI excludes 0 or the difference moves by more than 2.5 pp | **Triggered.** The primary UMI − biweight CI now excludes 0. |

## Primary metric: UMI − biweight, paired partial ROC over FAP 0.5–5 % (star bootstrap, thresholds re-derived)

| Selection | X1 | **E1** |
|---|---|---|
| All core injections | −0.46 pp [−2.72, +2.24] | **−1.62 pp [−2.43, −1.00]** |
| Expected S/N 3–10 | −1.44 pp [−3.44, +0.53] | **−2.39 pp [−3.24, −1.65]** |

## Detection efficiency at FAP 1 %

| | X1 threshold | X1 efficiency | E1 threshold | E1 efficiency |
|---|---|---|---|---|
| biweight | SDE 14.95 | 35.9 % | SDE 12.33 | **43.2 %** (+7.3 pp) |
| UMI | SDE 14.65 | 35.5 % | SDE 12.58 | **41.4 %** (+5.9 pp) |

- **S/N at 50 % efficiency:** biweight 11.35 → 9.26; UMI 11.47 → 9.74.
- **Null FAP at SDE ≥ 7:** biweight 21.3 % → 18.1 %; UMI 20.2 % → 17.5 %.
- **Mechanism (unchanged).** UMI leaves 12.8 % more 3-h residual noise (92 % of null light curves), while near threshold depth retention is equal (0.841 vs 0.841). This is consistent with the C probe's known-ephemeris prediction for α = 2 (−0.9 pp), which E1 exceeds.

## Reading

Median normalisation before TLS created spurious high-SDE null peaks and no-fit cases, mostly in the biweight arm. Fixing it:

- lowers the FAP-1 % threshold by about 2.5 SDE;
- raises both methods' efficiency by 6–7 pp;
- turns X1's "indistinguishable" into a small but significant detection deficit for UMI (α = 2): −1.6 pp overall, −2.4 pp near threshold.

The C probe predicts that α = 1 ("search mode") would remove the deficit (about +0.2 pp at the known ephemeris). A blind confirmation of that is not yet run.

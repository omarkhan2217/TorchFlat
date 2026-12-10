# Null-calibration verdict: FAIL (p-values too small); impact on Task 11 is limited

120 real E1 null stars, 100 surrogates each, run 2026-10-20 (arm `nullcal`, no prewhitening).

| Check (PREREGISTRATION.md) | Result | Pass |
|---|---|---|
| fraction p < 0.05 <= 0.075 | 0.100 (12/120) | no (SE 0.027: ~1.9 sigma above 0.05) |
| fraction p < 0.01 <= 0.03 | 0.050 (6/120; 1.2 expected) | no (Poisson p ~ 0.002) |
| median p | 0.37 (0.5 expected) | - |

## Reading
Observed SDEs exceed their own star's surrogate SDEs more often than chance. Likely cause: the surrogates destroy
coherent short-period variability (cyclic shifts per segment), which is exactly what produces real stars' high-SDE
null tail. The surrogate distribution is therefore a noise-only null, not a null that includes the star's own periodic
signal. Also, this arm did not prewhiten, whereas the pipeline searches the prewhitened residual (and vets it).

## Impact
- The p-value as an absolute false-alarm probability is NOT trustworthy for variable stars.
- Task 11 is still valid: thresholds are derived empirically from each arm's own nulls, so the -log10 p score is only a
  ranking statistic. Whether it ranks better than SDE is what S3 - S2 measures.
- Do not report -log10 p as a probability in any claim.

## Follow-ups (not done)
1. Rerun this check with the pipeline's own prewhitening in the arm (cheap: 120 stars).
2. If S3 - S2 shows no gain, replace the surrogate null by phase-randomized surrogates that keep the periodogram.

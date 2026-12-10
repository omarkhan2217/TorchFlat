# E1-a1: blind detection with UMI alpha = 1 ("search mode")

Written 2026-09-27, before any E1-a1 result existed.

## Question

Does UMI with symmetric weights (alpha = 1; upper-RMS scale, c = 5, 5 iterations, 0.5 d window) reach blind-detection parity with wotan biweight? The C probe predicted parity at the known ephemeris, about +0.2 pp.

## Design

Identical to E1 (`../x1_detection_meannorm/PREREGISTRATION.md`):

- the same sample, seeds, injections and masks;
- mean normalisation;
- 10-min bins and the same TLS settings;
- the same detection criteria.

The only change is the UMI arm, with `X1_ALPHA=1.0`. Only that arm is searched (`X1_METHODS=umi`). The biweight arm is still detrended, which keeps the common cadence mask identical, but its deterministic TLS results are reused from E1 instead of re-run.

## Metric

The same pre-registered primary as X1 and E1: the paired UMI(alpha = 1) − biweight partial-ROC difference over FAP 0.5–5 %, over all core injections and over expected S/N 3–10, with a star bootstrap that re-derives thresholds in every resample. Secondary metrics as in E1.

## Reading

- **Parity:** the 95 % CI includes 0 and lies within ±2 pp.
- **Deficit:** the CI is entirely below 0.
- **Gain:** the CI is entirely above 0.

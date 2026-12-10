# X1 pre-registration

Written 2026-09-24, before any main-run result existed. This file fixes the design and the primary metrics; the plan (`audit/REFEREE-REVISION-PLAN.md`, DP4) requires that.

## Question

Does UMI (α = 2) change blind transit *detection* relative to the wotan biweight, and does that change vary with TESS magnitude? This answers referee comments R1 and R2.

## Design

The full code is `benchmarks/x1_detection.py`; `provenance.jsonl` records the git SHA and package versions.

- **Data:** local TESS sector-1 SPOC 2-min PDCSAP light curves. Cadences with quality bitmask 3455 set are excluded, and each light curve needs ≥ 12,000 valid cadences.
- **Stars:**
  - Only dwarfs (R★ < 1.5 R☉ or log g ≥ 4.0) with finite log g, R★ and CDPP.
  - TOI hosts and TESS EBs from the local Celix catalogs are excluded.
  - The draw is seeded (seed 20260923) and stratified by Tmag:
    - core bins [7,8) … [14,15): 200 injection stars and up to 200 null-only stars per bin ([14,15) has only 47 null-only stars);
    - edge bins [0,7) and [15,16): 100 injection stars each.
  - A star that fails to load is replaced by the next spare in its bin.
- **Injections:** 3 per star plus 1 null. Each is a batman quadratic limb-darkening model (u = 0.4, 0.2) multiplied into the raw PDCSAP flux.
  - P is log-uniform in 1–13 d and b is uniform in 0–0.9.
  - a/R★ comes from ρ★ (M★ = gR²/G, clipped to 0.1–2.5 M☉), which sets T14.
  - The epoch is uniform, and at least 2 transits must each have ≥ 50 % valid coverage.
  - The depth is set so that the expected S/N = δ·√N_tr/CDPP(T14) is log-uniform in **2–30**. CDPP(T14) is interpolated log–log from the header CDPP0_5/1_0/2_0 values.
  - Seeds are per (tic, k), so every injection can be regenerated.
- **Detrending:**
  - UMI: the current estimator (α = 2, c = 5, 5 iterations), CPU fallback. This path matches the GPU kernel to within 0.006σ on 10 stars (`x1_detection.py parity`).
  - Biweight: wotan, `break_tolerance = 0.25` d, `edge_cutoff = 0`.
  - Both use a 0.5 d window and the same 0.25 d gap segments.
  - Each method's output is divided by its per-segment median, and both are searched on the common set of cadences finite in both outputs.
- **Search:** TLS 1.32 over 0.5 d to baseline/2, the same range for every run. Each light curve is mean-binned to 10 min within segments before the search.
- **Detection:** the highest TLS peak must satisfy all three of:
  - SDE ≥ threshold;
  - |P − P_inj|/P_inj < 1 %;
  - folded |T0 − t0_inj| < T14/2.

## Changes made after the pilot, before the main run

The pilot is 24 jobs, stored in `pilot_fullres_snr4-40/`. It is excluded from all analysis.

1. **Expected S/N range: 4–40 → 2–30.** In the pilot, both methods detected down to S/N ≈ 5.5, so with 4–40 about 75 % of injections would have been trivially detectable.
2. **TLS on 10-min bins instead of the full 2-min cadence.** This is 2.9× faster (12.7 s vs 36.9 s per run). On the pilot light curves the periods were identical and SDE differed by at most ≈ 0.5.

## Metrics, fixed now

- **Primary metric:** the paired detection-efficiency difference UMI − biweight, averaged over null false-alarm probabilities 0.5–5 % (a partial ROC).
  - Each method's thresholds come from its own null light curves: 1 per injection star plus the null-only stars.
  - Every value is reported over all core injections and over the threshold regime (expected S/N 3–10).
  - 95 % CI from a star-cluster bootstrap that re-derives the thresholds in every resample.
- **Secondary metrics:**
  - efficiency per Tmag bin at FAP 1 %, with Wilson CIs, and paired exact McNemar tests (Holm-adjusted across the 8 core bins);
  - efficiency at fixed SDE 7 and SDE 9;
  - S/N at 50 % efficiency, from a logistic fit;
  - the diagnostic decomposition: depth retention at the true ephemeris, and noise binned to T14 on the null light curves.
- **Outcome wording.** Use the plan's A/B/C table (`audit/referee/A-detection.md`, §R2):
  - A (neutral): the CI includes 0 and lies within ±2 pp;
  - B (UMI worse): the CI lies below 0;
  - C (UMI better in some regime): the CI lies above 0 in that regime.

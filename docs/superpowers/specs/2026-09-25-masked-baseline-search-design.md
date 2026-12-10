# Masked-baseline search (UMI-search): design spec

**Date:** 2026-09-25. **Branch:** `umi` (local). **Status:** design approved in chat, sections 1–3; this spec is awaiting review.
**Context:** OJAp referee revision of the UMI paper (arXiv:2604.06602). See `audit/REFEREE-REVISION-PLAN.md` and the X1 results in `benchmarks/results/x1_detection/analysis.md`.

---

## 1. Problem

The referee (R1/R2) asked whether UMI improves transit *detection*. Experiment X1 tested this: 4,800 limb-darkened injections into TESS sector-1 dwarfs at T = 7–15, with a blind TLS search and thresholds matched to the false-alarm rate on 3,047 null light curves. The answer is no.

**Pre-registered primary metric** (paired UMI − biweight, averaged over FAP 0.5–5 %):

| Selection | Difference | 95 % CI |
|---|---|---|
| All injections | −0.5 pp | −2.7 to +2.2 |
| Threshold regime (expected S/N 3–10) | −1.4 pp | −3.4 to +0.5 |

**Mechanism, from the X1 diagnostics:**
- Near threshold, both detrenders keep only **84 %** of the injected depth. Every sliding-window estimator partly absorbs a shallow dip into its trend.
- UMI also leaves **13 % more 3-h residual noise** than the biweight, higher on 92 % of the null light curves. This comes from the lower statistical efficiency of the α = 2 estimator (ARE 0.44 against 0.84).
- On real stars **20 %** of null light curves reach SDE ≥ 7, so the 1 %-FAP thresholds sit at SDE ≈ 15. Much of the lost sensitivity is threshold height, not depth.

**Why a detrender-only fix cannot close the gap:**
- At threshold, a single transit is weak. For S/N ≈ 7 with 5 transits, the per-event S/N is ≈ 3.
- The information needed to separate a shallow dip from the trend lies in the *periodicity*, and only the search sees that.

## 2. Goal and success criteria

**Goal:** a UMI-family method, in this revision, that detects **significantly more** transits than the wotan biweight at matched false-alarm rates on the X1 benchmark, while **keeping UMI's depth-accuracy advantage**.

**Success means all three hold on the E1 evaluation (§5):**
1. The paired detection-efficiency difference D-full − TLS-biweight, averaged over FAP 0.5–5 %, has a 95 % star-bootstrap CI entirely above 0. This must hold over all core injections. It is also reported in the threshold regime.
2. The depth error of D's own depth estimate at the recovered ephemeris is no worse than UMI-detrended depth error on the same injections (median |error|, paired).
3. The whitened statistic is approximately calibrated on the null light curves: mean ≈ 0 and SD ≈ 1 at single-event level. This is reported regardless; it also answers R17.

**Constraints the author has set:**
- No compute limit.
- Search-in-the-loop methods are allowed.
- Genuinely new methods are allowed, not just new settings.

## 3. Non-goals

- A fused CUDA/HIP kernel for the search. That is a later optimisation if the method works.
- Changes to `torchflat/umi.py` or its kernels.
- H-UMI. It lives on the private `h-umi` branch and is out of scope for the revision.
- CLI integration and `__init__` exports. They wait until E1 succeeds.

## 4. Method

### 4.1 Grid

Each light curve is mean-binned within gap segments onto a regular grid with step δ = 10 min (the same binning X1 used for TLS). Empty cells are NaN, so all windows can be indexed in cells.

### 4.2 Single-event statistic

For every grid centre j and trial duration D_k:

- **In-window mean.** m_in(j,k) is the mean flux over cells with |t − t_j| < D_k/2, computed with prefix sums in O(1). The count n_in is kept.
- **Masked baseline.** b(j,k) is a robust fit to the cells with D_k/2 ≤ |t − t_j| < W_b/2 in the same segment as j, evaluated at t_j.
  - The fit is a polynomial of order p ∈ {0, 1, 2} (default 1).
  - It uses symmetric bisquare IRLS with c = 5 × MAD and 5 iterations. This is UMI's robust machinery at α = 1; asymmetry is unnecessary because the dip is excluded explicitly.
  - It is computed on unfolded windows (torch).
  - **Validity:** each side of the gap must contain at least 3 valid cells and at least 25 % of its expected cells. Otherwise b is NaN.
- **Dip.** d(j,k) = b(j,k) − m_in(j,k), with the flux normalised to a per-segment median of 1.
- **Whitening.** σ(j,k) = 1.4826 × MAD of d(·,k) over valid cells within ±W_w of j, excluding |Δt| < D_k. SES(j,k) = d/σ.
- **Ablation (`baseline="detrended"`).** On already-detrended, median-normalised input, set b ≡ 1. Everything downstream is identical. This is the **D-nomask** arm.

### 4.3 Fold (multi-event statistic)

- **Period grid.** The period runs from 0.5 d to T_span/2. The step is ΔP = P·δ/(2 T_span), so the last event moves by at most δ/2 between neighbouring trials. That is about 2.6 × 10⁴ periods for a 27-day sector.
- **Events.** For each period P, phase φ (step δ) and duration k, take the events at t_n = φ + nP and use the nearest grid cell for each.
- **Statistic.** MES = Σ_n (d_n/σ_n²) / √(Σ_n 1/σ_n²). The depth is δ̂ = Σ(d/σ²)/Σ(1/σ²). Events with NaN are skipped, and at least 2 valid events are required.
- **Periodogram.** S(P) = max over (φ, k) of MES. The detection statistic is the peak of S(P).
  - The result records P, t0, D, the statistic, δ̂, the number of events, and the top 5 peaks.
  - An SDE-style normalisation of S(P) is also stored, for comparison.
- **Implementation.** Batched gathers in torch (GPU in evaluation), in chunks over periods to bound memory.

### 4.4 Parameters: defaults and tuning ranges

Parameters are tuned on the tuning set only (§5.3).

| Parameter | Default | Tuning range |
|---|---|---|
| Grid step δ | 10 min | fixed |
| Durations D_k | {1, 1.5, 2, 3, 4, 6, 8, 12} h | fixed |
| Baseline window W_b | max(1.0 d, 3·D_k) | {0.75, 1.0, 1.5} d floor; {2, 3, 4}·D_k |
| Polynomial order p | 1 | {0, 1, 2} |
| Whitening half-window W_w | 2 d | {1, 2, 4} d |
| Robust c, iterations | 5 × MAD, 5 | fixed |
| Minimum events | 2 | fixed |

## 5. Evaluation

### 5.1 E0: headroom at the known ephemeris (decision gate)

**Data.** The 2,820 X1 core injections with expected S/N 3–15, plus the 3,047 null light curves.
- All are regenerated from the S1 FITS files with X1's `load_lc` and `make_injection` and the per-(tic, k) seeds, so they are identical to X1.
- X1 stored only the detrended null arrays, not the raw fluxes.

**Estimators.** Each is binned on the δ grid and folded at the true (P, t0) with D = T14:
1. UMI-detrended (X1 setup);
2. biweight-detrended (X1 setup);
3. masked baseline;
4. masked baseline plus whitening;
5. biweight plus whitening.

Estimator 5 isolates the whitening effect.

**Noise.** For each light curve and estimator, the noise is the SD of the same fold statistic over 200 random phases at the same P and D, excluding phases that overlap the true transits. This is empirical and includes red noise. S/N = statistic at the true epoch / that SD.

**Outputs.**
- The median S/N ratio against biweight for each estimator, over all injections and in the S/N 3–10 regime.
- The predicted efficiency gain, from ln(g)/ln(15) and from the X1 logistic efficiency curve.
- Depth retention per estimator.
- Null calibration of SES (mean, SD).

**Gate G0.** Proceed to E1 only if the masked+whitened S/N gain over biweight-unwhitened is **≥ 5 % (median, threshold regime)**. Otherwise stop, and report the negative result as the final answer to "can detection be improved".

### 5.2 E1: blind search on the X1 benchmark

**Data.** All 4,800 core X1 injections and 3,047 nulls, regenerated as in E0.

**Arms.**
- **D-full:** masked baseline plus whitening.
- **D-nomask:** biweight-detrended input, with the same whitening and fold.
- **Existing X1 arms, not rerun:** TLS-UMI and TLS-biweight.

**Detection.** The peak statistic must be at or above the arm's own threshold at a given null FAP, with |P − P_inj|/P_inj < 1 % and folded |t0 − t0_inj| < T14/2. This is identical to X1.

**Primary metric.** The paired difference D-full − TLS-biweight, averaged over FAP 0.5–5 %, for all core injections and for the threshold regime. The 95 % CI comes from a star bootstrap with the thresholds re-derived in every resample.
- This reuses X1's analysis code, generalised to take the name of the statistic field.
- It is written into `benchmarks/results/mbs/PREREGISTRATION.md` **before** the run.

**Secondary metrics.**
- D-full − D-nomask: the contribution of masking.
- Efficiency per Tmag bin, with Holm correction.
- S/N at 50 % efficiency.
- Depth error of δ̂ against UMI.
- Moments of the null statistic.

### 5.3 Tuning set

- About 200 sector-1 dwarfs drawn from X1's `sample.csv` rows with `role = spare`, seeded. None of them is in X1's evaluation sample.
  - 25 per core bin for [7,8) through [13,14): 175 stars.
  - [14,15) has no spares, because X1 used all 247 of its dwarfs. The remaining 25 come from the [15,16) edge-bin spares (11) and the faintest [13,14) spares.
  - This is a known limitation: the faint end is thinly represented in tuning.
- Each gets 3 injections and 1 null.
- §4.4 parameters are chosen on this set by the known-ephemeris S/N at the E0 estimator level, and then frozen before E0 and E1.

### 5.4 Later: real-planet check (if E1 succeeds)

A blind search of the 724 cached known-planet light curves (`tls_real/cache`, 82 TESS and 642 Kepler) with D-full against TLS-biweight, using the E1 null-matched thresholds.

## 6. Components and files

| File | Purpose |
|---|---|
| `torchflat/search.py` (new, ~300–400 lines) | Pure torch, device-agnostic; one light curve per call, with batching deferred (YAGNI). Functions: `normalize_segments`; `bin_to_grid`; `single_event_stat(grid_time, grid_flux, grid_seg, durations, *, step, baseline="masked" \| "detrended", ...)`, returning `dur_eff [K]` and `dip`, `sigma`, `ses`, `baseline`, `m_in` as `[K, G]`; `fold_at` (known ephemeris); `fold_search` (blind) -> dict. |
| `benchmarks/mbs_eval.py` (new) | Subcommands `tune`, `headroom`, `run`, `analyze`. Imports X1 helpers. Writes append-only JSONL with provenance to `benchmarks/results/mbs/`. |
| `benchmarks/x1_detection.py` (small change) | Generalise `analyze` to take the name of the statistic field and a pair of arms, so E1 reuses the paired-bootstrap and ROC code. |
| `tests/test_search.py` (new) | See §8. |

**Data flow:** FITS → `load_lc` (X1) → optional injection (X1 seeds) → per-segment median normalisation → `single_event_stat` → `fold_search` → JSONL row → `analyze`.

## 7. Error handling

- Windows that fail the baseline validity rules give NaN dip and SES. NaN events are skipped in the fold.
- A light curve with fewer than 2 valid events at every period returns `status: "no_events"`. It is never silently dropped.
- The evaluation script appends one row per job with a status. It resumes by (tic, k, arm) and never overwrites a non-empty results file. This fixes the April hazards 09-3/09-5/09-6.

## 8. Testing

1. **Masking invariance.** A box dip injected at t_j leaves b(j, k) unchanged within the noise (≤ 0.1σ over 100 realisations).
2. **Recovery.** A synthetic periodic box (white noise, known P, t0, D) is recovered at the right P (1 %) and t0 (D/2). δ̂ is unbiased to within 3 standard errors.
3. **Null calibration.** On white noise with a long whitening window (±5 d), SES sampled at cells ≥ 1 d apart over 8 realisations has |mean| < 0.15 and SD in 0.9–1.1. The tolerances follow from about 460 independent samples. With the default ±2 d window the local scatter estimate is itself noisy, and E0 measures the resulting calibration on real null light curves.
4. **Gaps and edges.** Segment boundaries and empty cells give NaN, not finite garbage. A light curve with no valid events returns `no_events`.
5. **Ablation equivalence.** With `baseline="detrended"` on flat input equal to 1 plus noise, the dip equals 1 − m_in.
6. **CPU/GPU parity.** Maximum absolute difference in SES < 1e-4 σ. Skipped without CUDA.

## 9. Risks

- **Curvature bias.** A trend curving across the masked gap biases b. Mitigated by p = 1 or 2, chosen on the tuning set.
- **New false-alarm modes.** Eclipsing binaries, flares and rotation could create them. The null-matched thresholds absorb them into the comparison, and the per-bin null FAP is reported.
- **Overfitting.** Mitigated by the disjoint tuning set and by pre-registration before E1.
- **Attribution.** Any gain might come from whitening rather than masking. D-nomask separates the two, and the paper states whichever is true.
- **Prior art.** The approach resembles Kepler TPS (Jenkins 2002: whitening plus a folded multi-event statistic) and the Notch/LOCoR filter (Rizzuto et al. 2017: local dip-aware detrending). A literature check is needed before claiming novelty. The contribution may be "robust masked baselines at GPU scale" rather than the concept itself.
- **Revision scope.** This adds a search stage to a paper that was reviewed as a detrender paper. It should be presented as an extension ("UMI-search") with the X1 detrender comparison kept, and the change flagged explicitly in the response letter.

## 10. Deliverables and order

1. `search.py` part 1 (single-event statistic and whitening), with tests 1, 3, 4 and 5.
2. The tuning set, `tune`, then freeze the parameters.
3. **E0 and gate G0.**
4. `search.py` part 2 (fold), with tests 2 and 6.
5. The E1 pre-registration, then the E1 run (GPU, ~2–3 h estimated) and `analyze`.
6. If E1 succeeds: the real-planet check, a manuscript section, and figures.

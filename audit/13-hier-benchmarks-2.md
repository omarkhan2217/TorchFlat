# 13 — H-UMI benchmarks part 2

> Scope: ten untracked scripts in `benchmarks/hierarchical/`. They are `correlation_mc`, `cval_ab_test`, `depth_uncertainty_bootstrap`, `fine_window_sweep`, `humi_aggressive`, `injection_recovery`, `kepler_cascade_sweep`, `kepler_umi_vs_hier`, `known_planet_recovery` and `multi_mission_injection`. Their outputs in `results/hierarchical/` get a structural check only: `correlation_mc_{flat,rotator}.json`, `depth_uncertainty_bootstrap.json`, `fine_window_sweep.json`, `humi_aggressive.json`, `injection_recovery.json`, `kepler_umi_vs_hier.json`, `known_planet_recovery.json` and `multi_mission_injection.json`. `cval_ab_test.py` and `kepler_cascade_sweep.py` write no file at all. The FITS inputs were checked read-only: the Celix TESS folder, `data/kepler`, `data/k2`, and headers of surviving files. Audit date 2026-09-22. Severity legend: 🔴 High = wrong results, crash, data loss, or an invalid science claim. 🟠 Medium = latent bug, fragile, misleading, or a reproducibility hazard. 🟡 Low = dead code, style, or a nit.

## Batch summary

- **What these scripts do.** They are the April-2026 "Phase 3" H-UMI validation and tuning runs:
  - injection-recovery on TESS sector 6 (`injection_recovery`, `humi_aggressive`, `fine_window_sweep`, `cval_ab_test`) and on Kepler and K2 (`kepler_umi_vs_hier`, `kepler_cascade_sweep`, `multi_mission_injection`)
  - catalog-depth recovery of confirmed planets (`known_planet_recovery`)
  - two checks of the `CorrelationStructure` uncertainty model (`correlation_mc`, `depth_uncertainty_bootstrap`)

  Every accuracy number is **depth preservation**: median(out) − median(in) at a known ephemeris. None of them is a detection experiment (R1/R2).
- **🔴 The uncertainty model's two validations do not support it.** `correlation_mc`'s own stored output shows the trend error of neighbouring cadences is correlated at ρ ≈ 0.80–0.96 over lags 1–50. That contradicts the diagonal (ρ = δᵢⱼ) model now in `hierarchical.py` (13-1). `depth_uncertainty_bootstrap` compares two different quantities. It holds the in-transit noise fixed, and it caps the analytic out-of-transit set at 200 points. Its "0.88–0.95" agreement, which is quoted in the `CorrelationStructure` docstring and in HUMI-VALIDATION §12, is therefore a coincidence of that cap (13-6). Both JSONs also predate the Tier-4c σ recalibration (13-7).
- **Kepler "long-cadence" samples are contaminated.** `data/kepler` mixes Q17 long cadence (31.8-d span), Q5/Q9 long cadence (~95 d) and 1,492 Q2 short-cadence `_slc` files. The scripts glob `*.fits` and hard-code a 29.4-min cadence. So 15 of the 1,000 "Kepler LC" stars are 1-min data, detrended by H-UMI with a 33-*minute* window. The UMI arm probably also falls back to the slow torch.sort path, which would explain UMI_batched (4.73 ms/star) being 4× slower than UMI_single (13-18). The sample is Q17, not the paper's "quarter 5".
- **The UMI-vs-H-UMI comparisons are confounded.** UMI runs at W = 0.5 d with cval 5, and H-UMI at W = 0.65 d with cval 3. In `fine_window_sweep`, the 0.5 → 0.65 d change alone improves H-UMI at 1000 ppm by 5.3 pts. So a large part of the headline "−13.9 pts at 0.1%" may be window length rather than architecture (13-14).
  - *(Verifier note.)* This applies to the 04-14 JSONs (`injection_recovery`, `kepler_umi_vs_hier`) and to any re-run. The stored `known_planet_recovery.json` (04-08) and `multi_mission_injection.json` (04-07) were made while the H-UMI default was still W = 0.5 d with cval 5, so those two had matched knobs.
- **Results cannot be regenerated or tied to code.** Six scripts read the Celix `sector_6` folder, which no longer exists. `known_planet_recovery` finds 0 TESS planets today, because the Celix `sector*` subfolders are gone, and it downloads the Kepler catalog live (13-20). `torchflat/hierarchical.py` is untracked and was last modified on 2026-04-25, after every JSON here (04-07 to 04-14). The JSON configs omit W, cval and the code version (13-13).
- **Unrecorded evidence for defaults.** The cval 5 → 3 A/B test (`cval_ab_test`) and the Kepler cascade sweep behind the `W ≥ 100` cascade gate (`kepler_cascade_sweep`) write no files. The sweep also mixes cval 3 (Layer 1) with cval 5 (informed pass), so it is not the library pipeline (13-4, 13-16, 13-17).
- **The window-length sweep does not show 0.65 d is optimal.** Error still falls at the grid edge (0.70 d) for the two shallowest depths, and 0.75 d was excluded only because of the kernel's 512-sample cap (13-9).
  - *(Verifier note.)* 0.70 d already fails the stated 5% variable-star RMS threshold (+14.5%), so going wider is moot. The open question is 0.60 against 0.65 d without CIs; 13-9 was downgraded to 🟡.
- **Metric hygiene is inconsistent across scripts:**
  - Some drop `rec ≤ 0` failures (`humi_aggressive`, `kepler_*`, `known_planet_recovery`, `fine_window_sweep`, `cval_ab_test`); others keep them (`injection_recovery`, `multi_mission_injection`).
  - Some pair the methods and some do not.
  - None reports a confidence interval.
  - Surviving-subset medians flatter aggressive configs: H-UMI-aggressive loses 99 more injections than UMI at 500 ppm (13-11).
- **K2 is broken but was marked PASS.** K2 median |Δρ| = 0.977depth error is 41% (UMI) and 28% (H-UMI) even at a 1% depth. PHASE-3-SUMMARY marks this as "All 3 missions process correctly: PASS" (13-23).
  - *(Verifier correction.)* The main cause is the sample, not only the 3–8 h injection geometry. The first 100 sorted C5 files are custom-aperture superstamp targets (EPIC 200008644–200008759, no KEPMAG), 13 of them with negative median |Δρ| = 0.977flux. TESS 5–6-h transits in the same 12-h window lose only ~1.8% at 1% depth.
- **Useful for the referee response.** The per-injection records in `injection_recovery.json` already quantify R3 and R11. UMI's median |Δρ| = 0.977depth bias at 1000 ppm grows from −6% for 2–3 h transits to −33% for 5–6 h transits. The error at shallow depths is dominated by that systematic suppression, not by noise. Also, `humi_aggressive.json` independently reproduces the paper's Table 1 UMI numbers (22.3/15.8 and 17.7/11.3).

---

## `benchmarks/hierarchical/correlation_mc.py` — 196 lines — untracked

**Role:** A Monte-Carlo check of `CorrelationStructure` ("Track C"). It detrends N noise realisations of one synthetic light curve and forms the empirical covariance of the **trend error** at 13 cadences. That is compared with `CorrelationStructure.correlation_block`. The script writes `results/hierarchical/correlation_mc_{scenario}.json`.

**Walkthrough:**
- `L1–16` Module docstring. It states the factored model `Σ(i,j) ≈ σ(i)σ(j)·ρ_local(|i−j|)·ρ_chunk·ρ_global`. That model has since been removed: `correlation_block` is now diagonal ([hierarchical.py:L152-L159](../torchflat/hierarchical.py#L152-L159)).
- `L17–29` Imports: argparse, json, math, time, datetime, Path, numpy, torch, and `hierarchical_detrend`.
- `L32–35` Constants:
  - `CADENCE = 2/1440` d.
  - `device` is CUDA if available, else CPU. This is the only script in the batch that can run on CPU.
  - `RESULTS_DIR` is `mkdir`-ed at import time.
- `L38–49` `make_realisation(L, true_trend, noise_std, seed)`:
  - Uses `np.random.default_rng(seed)`.
  - The time grid is `arange(L)·CADENCE`: gap-free and starting at 0.
  - `flux = true_trend + N(0, noise_std)`, cast to float32.
  - Returns `[1, L]` tensors: time float64, flux float32, valid all True, segment int32 zeros.
- `L52–82` `run(n_realisations, L, scenario)` setup:
  - `flat`: the trend is 1.
  - `rotator`: `1 + 0.005·sin(2πt/5 d)`, i.e. 0.5% amplitude with a 5-d period. With the default `L = 4000` (5.55 d) this is only about 1.1 cycles.
  - `noise_std = 0.001`, i.e. 1000 ppm per 2-min cadence (white).
  - Query indices are `L_mid + {0, ±1, ±2, ±5, ±10, ±25, ±50}` (K = 13).
- `L84–96` Reference realisation (seed 0):
  - Calls `hierarchical_detrend(..., cadence_minutes=2.0, return_correlation=True)` with library defaults. Today those are W = 0.65 d → 469 samples, and cval 3.0.
  - `L89` is a conditional *expression statement*: `torch.cuda.synchronize() if device.type == "cuda" else None`.
  - The analytic covariance is `corr.correlation_block(unc_ref[0], indices)`, which includes `sigma_calibration` (1.279 today).
  - `rho_an` is the covariance normalised by its own diagonal. With the current code it is the identity matrix.
- `L98–116` MC loop (seeds 1…n):
  - Detrends each realisation.
  - Stores `trend[idx] − true_trend[idx]`, the algorithm's trend error, not the residual. `det` is unused.
  - Prints progress every 50.
- `L118–123` Empirical covariance with ddof = 1, σ floored at 1e-15, then ρ.
- `L125–145` Prints ρ_em vs ρ_an against the central index, plus the median |Δρ| = 0.977and max |Δρ|.
- `L147–162` σ comparison:
  - `sig_em` is the standard deviation of the trend error.
  - `sig_pred = unc_ref[0, idx]` is the **raw** uncertainty, without the 1.279 factor that `rho_an`/`sig_an` include.
  - Prints the median |Δρ| = 0.977ratio and a "Recommended sigma_calibration" equal to that median ratio.
- `L164–187` JSON: title, date, scenario, n, L, noise (ppm), detected rotation period, median/max |median |Δρ| = 0.977|, σ-ratio stats, the indices, both ρ matrices and both σ vectors. There is one file per scenario, overwritten each run.
- `L190–196` CLI: `--n` 100, `--L` 4000, `--scenario flat|rotator`.

**Output check:**
- `correlation_mc_flat.json` (2026-04-08, n = 200, L = 4000):
  - ρ_em at lags 1, 2, 5, 10, 25, 50 (left side) is 0.957, 0.95, 0.956, 0.953, 0.92, 0.799.
  - ρ_an was then the triangular model: 0.997 → 0.861. Since 0.861 = 1 − 50/361, the run used W = 361 (0.5 d): the H-UMI default window on 04-08 was still 0.5 d.
  - Median |median |Δρ| = 0.977| = 0.031.
  - σ_em ≈ 8.1e-5 (range 7.8–9.3e-5) against σ_pred ≈ 4.8e-5, a median |Δρ| = 0.977ratio of 1.71. *(Verifier correction: 9.3e-5 is only the first element.)*
- `correlation_mc_rotator.json` (L = 10000):
  - The detected period is 5.03 d.
  - ρ_em is 0.69–0.85.
  - Median |median |Δρ| = 0.977| = 0.154 and the σ ratio is 2.27.

Both files predate the switch to the diagonal model and the Tier-4c change to the meaning of `uncertainty`.

**Issues:**

### 13-1 🔴 The script's own stored result contradicts the diagonal covariance model now shipped in `CorrelationStructure`
**Verification:** ✅ Verified — `correlation_mc_flat.json` central row of `rho_empirical` is [0.799, 0.92, 0.953, 0.956, 0.95, 0.957, 1, 0.961, …, 0.876] (rotator 0.69–0.85), while `hierarchical.py` L45-L61 says the cascade "completely decorrelates neighboring points' **trend estimates**" and L156 sets `rho = (d == 0)`. `correlation_bootstrap.py` L141-L183 correlates re-detrended **flux values** (`det_boot`), in which resampled white noise dominates, so its ρ ≈ 0 says nothing about the trend. Nuance: per element, a diagonal *residual* covariance is nearly right (trend-error variance ≈ (8e-5)² against σ² = 1e-6). The missing term matters for a depth error bar when the transit is flagged or rejected from its own trend. For an unflagged shallow dip, the anti-correlation between the in-window noise and the trend error partly cancels it. The exact ρ_em on current code (cascade + warm start) needs a re-run, but a sliding-window trend cannot decorrelate at lags ≪ W.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/13-1.py` re-runs the `correlation_mc` "flat" scenario on the current working tree on CPU (n = 36, L = 4000, W = 469, cval 3, cascade on). Layer 1 is routed through the library's own vectorized `_layer1_local_torch_per_point_asymmetry`, which matches the CPU loop exactly at full-window points (`audit/_recheck/_fastl1.py`). I re-read the stored `correlation_mc_flat.json`: ρ_em is 0.799/0.92/0.953/0.956/0.95/0.957 at lags 50…1, and ρ_an's 0.861 equals 1 − 50/361. On the current code, the trend-error ρ_em is 0.997/0.991/0.976/0.957/0.847/0.513 at lags −1/−2/−5/−10/−25/−50 (0.996…0.771 on the + side), while the shipped `correlation_block` gives the identity; median |Δρ| = 0.977\|Δρ\| = 0.977. The predicted "0.8–0.96 at every lag" is therefore only approximate: it is higher at short lags and 0.51–0.77 at lag 50. Trend-error σ is 1.47e-4 = 0.15σ (N_eff ≈ 46, not ≈ W). Consequence: for a 3-h (90-cadence) box on pure white noise (180 pooled samples), the std of mean(out) − mean(in) of the detrended flux is 176 ppm, against `transit_depth_uncertainty` = 109 ppm (ratio 1.62). So the shipped error bar is too small, and the first verifier's "anti-correlation partly cancels" nuance does not hold here. 🔴 is proportionate.
- Location: [correlation_mc.py:L93-L96](../benchmarks/hierarchical/correlation_mc.py#L93-L96), [correlation_mc.py:L107-L110](../benchmarks/hierarchical/correlation_mc.py#L107-L110); claim in [hierarchical.py:L45-L61](../torchflat/hierarchical.py#L45-L61)
- Evidence:
  - `correlation_mc_flat.json` has `rho_empirical` central row `[0.799, 0.92, 0.953, 0.956, 0.95, 0.957, 1.0, 0.961, …, 0.876]` for lags 50…1…50.
  - The rotator scenario gives 0.69–0.85.
  - Against that, `hierarchical.py` says "empirical rho ~ 0 at all lags from 1 to 300" and uses `rho = (d == 0).to(dtype)`.
  - If this script were re-run on current code, `rho_an` would be the identity, giving |median |Δρ| = 0.977| ≈ 0.8–0.96 at every lag.
- Why it matters:
  - The Monte-Carlo directly measures what matters for a depth error bar: the correlated **trend** error. It is almost perfectly correlated within one window, which agrees with the physical argument in 03-11.
  - The bootstrap that motivated the diagonal switch measured **residuals**, where white noise swamps the trend term.
  - `transit_depth_uncertainty` therefore omits a term that does not average down with n_in within a transit; it only averages down as 1/√N_transits.
  - HUMI-VALIDATION ("Validated diagonal noise model", "No other sliding-window detrender has this property") and HUMI-NEW-FINDINGS L115 ("MES … only valid when residuals are decorrelated — exactly H-UMI's property") rest on the opposite conclusion.
- Fix:
  - Re-run this script on the current code and put its numbers next to the bootstrap numbers.
  - Model depth variance as σ²/n_in + σ²/n_out + Σ_transits σ_trend²/N_tr², with σ_trend ≈ σ/√N_eff,window.
  - Drop the "decorrelated" claims from the docs.

### 13-2 🟠 The σ comparison divides trend-error σ by per-point noise σ, and the printed "Recommended sigma_calibration" is meaningless
**Verification:** ✅ Verified — L153-L162 divide `sig_em` (the std of `trend − true_trend`) by the raw `unc_ref[0, idx]` and print the median |Δρ| = 0.977as "Recommended sigma_calibration". Caveat: when the file was written (04-08, σ_pred ≈ 4.8e-5 ≈ σ/√W), `uncertainty` was a windowed-mean precision, so the ratio (1.71) was then a meaningful comparison. It becomes meaningless only under the current per-point predictive semantics (`hierarchical.py` L34-L36). The "differ in σ convention" sub-point is minor: ρ_an is normalised, so the 1.279 factor cancels in it.
- Location: [correlation_mc.py:L147-L162](../benchmarks/hierarchical/correlation_mc.py#L147-L162)
- Evidence: `sig_em_val = sig_em[k]` (std of `trend − true_trend`) against `sig_pred = unc_ref[0, indices[k].item()].item()`, followed by `print(f"  Recommended sigma_calibration: {np.median(sigma_ratios):.2f}")`.
- Why it matters:
  - When the JSON was written, `uncertainty` was the standard error of the windowed mean. That value, 4.8e-5, is ≈ 1000 ppm/√W, consistent with the JSON's `sigma_predicted`.
  - Today the uncertainty is the predictive per-point upper-RMS, ≈ σ = 1e-3 (see the `CorrelationStructure` docstring and 03-16). A re-run would print a ratio of about 0.09 and "recommend" `sigma_calibration ≈ 0.09`.
  - `sig_pred` also omits the 1.279 factor that `rho_an` already includes, so the two halves of the output use different σ conventions.
- Fix: compare the trend-error σ with the model's trend-error term, not with per-point noise. Remove the "Recommended sigma_calibration" line. Store the calibrated and raw σ separately.

### 13-3 🟡 Stale docstring and small dead code
**Verification:** ✅ Verified — L8-L12 describe the factored model; L104 binds an unused `det`; L89 is an expression statement; L193 defaults `--L` to 4000 (8000 min = 5.56 d, i.e. 1.1 cycles of a 5-d rotator). The stored rotator JSON has L = 10000 and n = 200, so non-default CLI values were used.
- Location: [correlation_mc.py:L8-L12](../benchmarks/hierarchical/correlation_mc.py#L8-L12), [L89](../benchmarks/hierarchical/correlation_mc.py#L89), [L104](../benchmarks/hierarchical/correlation_mc.py#L104), [L193](../benchmarks/hierarchical/correlation_mc.py#L193)
- Evidence:
  - The docstring describes the removed factored model.
  - `det, trend, _ = hierarchical_detrend(...)` never uses `det`.
  - `torch.cuda.synchronize() if … else None` is written as an expression statement.
  - The default `--L 4000` covers only 1.1 cycles of the 5-d rotator, so the stored rotator run needed `--L 10000`.
- Fix: update the docstring, use `_, trend, _`, use a plain `if`, and make L depend on the scenario.

**Improvements:**
- Keep the script. It is the only direct test of the covariance model. Make it assert against the model actually shipped, and add a lag grid up to 2W.
- Reuse `make_realisation`'s tensor setup from a shared helper (see Cross-file).

**Paper / referee relevance:** R17 asks how the detection statistic scales with the number of transits. The ρ ≈ 0.9 trend-error correlation means per-transit noise has a common-mode part that averages as 1/√N_transits, not 1/√N_in-transit. The same applies to UMI, which uses a 0.5-d window with the same estimator family. A zero-mean, unit-variance claim for a MES built on UMI or H-UMI output must include this term.

---

## `benchmarks/hierarchical/cval_ab_test.py` — 134 lines — untracked

**Role:** An A/B test of Layer-1 `cval = 5` against `cval = 3` for H-UMI on 1000 TESS sector-6 stars × 6 depths, using the batched API. It prints median |Δρ| = 0.977error and bias per depth. It writes **no** output file.

**Walkthrough:**
- `L1–5` Docstring: "Definitive A/B test … Explicit cval argument logged. No reliance on defaults."
- `L6–17` Imports. `json` and `datetime` are unused.
- `L19–27` Constants:
  - `device = cuda`, hard-coded.
  - `DATA_DIR` is the Celix `sector_6` folder (now missing).
  - `HIER_DIR` is created but never used.
  - `PERIOD = 3.0` d, `DURATION = 3/24` d.
  - `DEPTHS = [0.0005, 0.001, 0.003, 0.005, 0.01, 0.05]` (500–50,000 ppm); `N_STARS = 1000`.
- `L30–46` `load_stars(n)`:
  - Scans only the first `n + 200` sorted files.
  - Mask: `(QUALITY & 3455) == 0` and finite values; requires more than 500 valid points.
  - Returns `(t, f)` with no names.
  - A bare `except` skips bad files. If more than 200 files fail, fewer than n stars come back and nothing reports it.
- `L49–61` `measure(detrended, t_v)`:
  - Requires at least 100 finite points.
  - Phase is measured from `t_v[0]` on the finite subset.
  - In-transit is `phase < half` or `phase > 1 − half`, with at least 3 in-transit and 50 out-of-transit points.
  - Returns median(out) − median(in).
- `L64–82` Builds 6 injections per star: subtract `depth·median(flux)` in-transit and cast to float32, giving 6,000 light curves.
- `L84–101` For `cval in [5.0, 3.0]`, calls `hierarchical_detrend_batch` with cadence 2.0, `max_batch = 100`, W = 0.65, `n_iter = 5`, the given cval and asymmetry 2.0, and times the run.
- `L103–125` Aggregation:
  - Drops `rec ≤ 0` and NaN.
  - Computes |err| and signed bias in %.
  - Prints a row when N ≥ 10.
- `L127–130` Prints a "SIDE-BY-SIDE COMPARISON" banner with nothing after it.
- `L133–134` `__main__`.

**Issues:**

### 13-4 🟠 The "definitive" A/B test behind the cval default writes no result, and its comparison section is empty
**Verification:** ✅ Verified — L127-L130 print a banner and nothing else. `json`, `datetime` (L8, L10) and `HIER_DIR` (L21-L22) are unused, and no file is written. The cascade-confound sub-claim holds only for a **re-run on current code**. The adaptive cascade was still being prototyped as an external replica in `accuracy_npass.py` on 04-13 (HUMI-VALIDATION §9), so the lost 04-12 run almost certainly had no cascade to flip.
- Location: [cval_ab_test.py:L127-L130](../benchmarks/hierarchical/cval_ab_test.py#L127-L130), [L8-L10](../benchmarks/hierarchical/cval_ab_test.py#L8-L10), [L21-L22](../benchmarks/hierarchical/cval_ab_test.py#L21-L22)
- Evidence:
  - `print("SIDE-BY-SIDE COMPARISON")` is followed only by a `===` line.
  - `json`, `datetime` and `HIER_DIR` are imported or created but never used.
  - The script is dated 2026-04-12. HUMI-VALIDATION (2026-04-14) lists `cval=3.0` as the H-UMI default, and `humi_aggressive.py` (04-09) still called cval = 5 "H-UMI default".
- Why it matters:
  - The default-changing evidence exists only in a lost console log.
  - It also ran through `hierarchical_detrend_batch`, whose cascade gate is pooled over the whole batch (03-2). The cval arm changes pass-1 residuals, and so can flip the cascade for a batch. The A/B therefore confounds cval with cascade on/off.
- Fix: write `results/hierarchical/cval_ab_test.json` with per-injection records for both arms. Report paired differences with bootstrap CIs. Run per star, or after 03-2 is fixed.

### 13-5 🟡 The silent `[:n + 200]` scan cap means "1000 stars" is not guaranteed
**Verification:** ✅ Verified — L32 slices `[:n + 200]` and there is no count check. The same pattern is at `humi_aggressive.py` L66 and `depth_uncertainty_bootstrap.py` L45. It mirrors the paper's `bench_all_methods.py` L26 (`[:1100]`), so it is deliberate for Table-1 parity. It still loses stars silently.
- Location: [cval_ab_test.py:L32](../benchmarks/hierarchical/cval_ab_test.py#L32)
- Evidence: `for f in sorted(DATA_DIR.glob("*.fits"))[:n + 200]:` has no check that `len(stars) == n`. The same pattern appears in `humi_aggressive.py` L66 and `depth_uncertainty_bootstrap.py` L45.
- Fix: `raise` if fewer than n stars load, and save the star list.

**Improvements:** Fold this into `humi_aggressive.py`, which already runs configs side by side and saves JSON. There, cval is just one more `Config` row, which would let this file be deleted.

---

## `benchmarks/hierarchical/depth_uncertainty_bootstrap.py` — 243 lines — untracked

**Role:** "Test 3" of the H-UMI uncertainty validation. For 30 stars split into quiet, mid and variable, it compares the scatter of a recovered 5000 ppm depth under a full-pipeline bootstrap with `CorrelationStructure.transit_depth_uncertainty`. It writes `depth_uncertainty_bootstrap.json`.

**Walkthrough:**
- `L1–19` Docstring: steps 1–4. It says the key fix over the "broken Test 3" is that every sample re-runs the full pipeline, and that the test "measures … how much the *detrending pipeline itself* contributes".
- `L20–31` Imports.
- `L33–40` Constants: CUDA, Celix `sector_6`, `N_STARS = 30`, `N_BOOTSTRAP = 100`, `TRANSIT_DEPTH = 0.005`.
- `L43–65` `load_stars_ranked(n)`:
  - Scans the first `n + 200` sorted files; requires more than 1000 valid points and a positive median.
  - `var` is IQR/median |Δρ| = 0.977of the raw PDCSAP flux, which includes any real eclipses or systematics.
  - Sorts ascending by `var`.
- `L68–83` `detrend(t, f, return_corr)`: builds `[1, L]` tensors and calls `hierarchical_detrend(cadence_minutes=2.0)` with defaults. Returns numpy arrays, plus `corr` when requested.
- `L86–92` `measure_depth(det, in_tr)`: median(out) − median(in), with at least 2 in-transit and 20 out-of-transit points.
- `L95–105` `rng = default_rng(42)`. The subsets are `stars[:10]`, `stars[n//3 : n//3 + 10]` and `stars[-10:]`, an exact partition when n = 30.
- `L116–125` Detrends the real flux to get `trend_real`; `residuals_real = det − 1` (0 where not finite).
- `L127–137` Draws P ~ U(2, 6) d and duration ~ U(2, 4) h, builds the box mask from `t_v[0]`, and injects `0.005·median`.
- `L139–160` Analytic σ:
  - Detrends the injected LC with `return_corr=True`.
  - `in_idx` holds all in-transit points; `out_idx` holds the finite out-of-transit points.
  - `out_idx` is **capped at the 200 points nearest (in index) to the mean in-transit index** (`L149–154`).
  - `σ_an = transit_depth_uncertainty(unc_inj, in_idx, out_idx) / flux_median`.
- `L162–190` Bootstrap:
  - Resamples out-of-transit residuals i.i.d. with replacement.
  - Starts `f_boot` from `f_inj` and overwrites each out-of-transit cadence with `trend_real·(1 + r*)` in a Python loop. `if k < len(boot_oot)` is always true.
  - In-transit cadences keep the **original injected real flux**.
  - Re-detrends and measures.
- `L192–211` If at least 30 samples are valid: `σ_emp = np.std` (ddof 0), `ratio = σ_emp/σ_an`, and the record is stored.
- *(Verifier addition.)* The single `rng` (L100) is used both for the per-star geometry (L128-L129) and for the bootstrap draws (L170). Each star's P and duration therefore depend on how many bootstrap draws the earlier stars consumed, so changing `N_BOOTSTRAP` changes the injected geometry.
- `L213–227` Subset summary with median, IQR and range. `ratios` is defined only inside `if depth_results:`; the same guard protects its later use.
- `L229–243` JSON: title, date, `n_bootstrap`, `transit_depth`, subsets.

**Output check:** `depth_uncertainty_bootstrap.json` is dated 2026-04-12.

| Subset | Median σ_emp/σ_an | Per-star ratios |
|--------|------------------:|-----------------|
| Quiet | 0.954 | 0.72–1.86 |
| Mid | 0.882 | 0.63–2.89 |
| Variable | 0.754 | 0.04–3.61 |

In the variable subset, the mean recovered depths of the 5000 ppm injection include 1147 ppm and **−2412 ppm**.

**Issues:**

### 13-6 🔴 The bootstrap and the analytic formula measure different things; the "0.88–0.95 agreement" is an artifact of the 200-point cap
**Verification:** ✅ Verified — the cited code matches:
- L175 is `f_boot = f_inj.copy()`, and only `finite & ~in_tr` positions are overwritten (L176-L179).
- L149-L154 cap `out_idx` at the 200 points nearest the mean in-transit index. Because transits span the whole light curve, those 200 points cluster mid-LC.
- `transit_depth_uncertainty` (`hierarchical.py` L162-L200) is σ·√(1/n_in + 1/n_out) for means, while L86-L92 measure medians.

The 1/200 vs 1/≈500 arithmetic holds, and so does the conclusion that the two σ's estimate different quantities. The exact attribution of the ≈0.9 ratio would need a re-run, and the ratio was also produced under pre-Tier-4c σ semantics (13-7).
**Independent recheck (2nd pass):** ◐ Partially — the core is reproduced, but item 4 (the ≈1.25 median-vs-mean factor) does not apply to this design. With in-transit flux frozen, σ_emp from medians and from means agrees within 2% (73.4 vs 72.0 ppm), and in a full resample it also agrees (80.9 vs 80.1 ppm), because the trend term dominates. Method: `audit/_recheck/13-6.py` mirrors L127–L190 on a synthetic 700 ppm white-noise star with the current code (L = 4000, W = 469, P = 1.8 d, 3-h transit, n_in = 315, 40 draws per mode, σ_emp ±11%; logs in `audit/_recheck/13-6_frozen.log` and `audit/_recheck/13-6_full.log`). A real-star run is impossible because Celix `sector_6` is gone. Results: σ_an is 65.7 ppm with the 200-point cap and 44.2 ppm with the full out-of-transit set of 3685 points. The cap therefore inflates σ_an by 1.49×, and 61% of σ_an² comes from the 1/200 term. The script-design bootstrap (in-transit frozen) gives σ_emp = 73.4 ppm, a ratio of 1.12 against the capped σ_an and 1.66 against the uncapped one. A bootstrap that also resamples the in-transit cadences gives 80.9 ppm, 1.83× the uncapped formula. The near-unity ratio is thus produced by the cap standing in for the missing trend-error term, and the "5–12%" claim is unsupported. 🔴 is proportionate.
- Location: [depth_uncertainty_bootstrap.py:L149-L154](../benchmarks/hierarchical/depth_uncertainty_bootstrap.py#L149-L154), [L172-L179](../benchmarks/hierarchical/depth_uncertainty_bootstrap.py#L172-L179), [L86-L92](../benchmarks/hierarchical/depth_uncertainty_bootstrap.py#L86-L92)
- Evidence:
  - The in-transit flux is never resampled: `f_boot = f_inj.copy()  # start from injected (has transit)`. Only out-of-transit positions are overwritten.
  - The analytic σ uses `out_idx = out_idx[topk.sort().values]` with 200 points.
  - The measurement uses **all** out-of-transit cadences (~15k) and medians, while the formula is for means (`c = −1/n_in, +1/n_out`).
- Why it matters:
  1. With the in-transit noise frozen, σ_emp contains only (a) the out-of-transit median |Δρ| = 0.977scatter, ≈1.25σ/√15000 and negligible, and (b) the detrending (trend) error at the transit. It has no in-transit white-noise term.
  2. The diagonal formula has **no** trend-error term. It is purely σ√(1/n_in + 1/n_out).
  3. Typical draws give about 6 transits × 90 cadences ≈ 500 in-transit points. Then 1/n_out = 1/200 = 0.005 is about 2.5× the 1/n_in ≈ 0.002 term. So roughly 70% of σ_an² comes from the arbitrary cap, which stands in for the trend-error term the model lacks.
  4. The median-vs-mean mismatch adds a factor of about 1.25.

  The ≈ 0.9 ratio is therefore a coincidence of these choices, not a validation. The claims "Transit depth uncertainties match full-pipeline bootstrap to within 5-12%" (HUMI-VALIDATION §12) and "median |Δρ| = 0.977ratio 0.88-0.95" ([hierarchical.py:L59-L61](../torchflat/hierarchical.py#L59-L61)) are unsupported.
- Fix:
  - Resample residuals at **all** cadences, in-transit included. Better still, inject at many random epochs into real light curves and use the scatter of recovered depths.
  - Use the full out-of-transit set in the formula, or cap both sides the same way.
  - Measure with means, or scale the formula by √(π/2) for medians.
  - Use a block bootstrap (blocks ≥ W) to keep red noise and heteroscedasticity. I.i.d. resampling (`rng.choice(oot_residuals, …)`) destroys both.
  - Then report per-star coverage of the ±1σ interval, not a median |Δρ| = 0.977ratio.

### 13-7 🟠 The stored result predates Tier-4c, and the median |Δρ| = 0.977hides the per-star spread
**Verification:** ✅ Verified — the dates line up: JSON `2026-04-12T08:13:09`; `benchmarks/sigma_calibration_test.py` (Tier 4c) 04-24; `hierarchical.py` 04-25. The per-star values match the JSON: ratio ranges 0.72–1.86, 0.63–2.89 and 0.04–3.61; variable-subset mean depths include 1147 and −2412 ppm. HUMI-VALIDATION L319 says "Corrected by sigma_calibration = 2.0". One variable star has σ_an = 3501 ppm against σ_emp = 141 ppm.
- Location: [depth_uncertainty_bootstrap.py:L229-L238](../benchmarks/hierarchical/depth_uncertainty_bootstrap.py#L229-L238); cited in [hierarchical.py:L59-L61](../torchflat/hierarchical.py#L59-L61)
- Evidence:
  - The JSON is dated `2026-04-12T08:13:09`.
  - HUMI-VALIDATION §12 Test 1 says the uncertainties were "Corrected by sigma_calibration = 2.0".
  - The code now uses a kernel without the 0.6745 factor and `sigma_calibration = 1.279`. `hierarchical.py` was last modified on 2026-04-25.
  - Per-star ratios reach 2.89 (mid) and 0.04–3.61 (variable). One variable star's mean recovered depth is −2412 ppm for a +5000 ppm injection.
- Why it matters: the docstring presents the numbers as the current validation. Even if the median |Δρ| = 0.977is right, a factor-2–3 miscalibration for individual stars makes σ unusable as a per-star error bar. That matters for any per-point-σ-weighted detection statistic (HUMI-NEW-FINDINGS TL;DR items 12 and 14).
- Fix: re-run after fixing 13-6; report per-star coverage and the fraction of stars within ±20%; record the code hash and `sigma_calibration` in the JSON.

### 13-8 🟡 A per-cadence Python loop in the bootstrap inner loop
**Verification:** ✅ Verified — the guard `k < len(boot_oot)` is always true, because `boot_oot` has `len(oot_residuals)` = `(finite & ~in_tr).sum()` = `len(oot_positions)`. `oot_positions` is recomputed on each of the 100 samples at L176.
- Location: [depth_uncertainty_bootstrap.py:L176-L179](../benchmarks/hierarchical/depth_uncertainty_bootstrap.py#L176-L179)
- Evidence: `for k, pos in enumerate(oot_positions): if k < len(boot_oot): f_boot[pos] = …`. The guard is always true, and `oot_positions` is recomputed on every bootstrap sample.
- Fix: hoist `oot_positions` and write `f_boot[oot_positions] = trend_real[oot_positions] * (1.0 + boot_oot)`.

**Improvements:** Build all 100 bootstrap light curves as one `[100, L]` batch and call `hierarchical_detrend` once, which is about 100× fewer launches. Once 03-2 is fixed so the cascade gate is per star, batching becomes safe.

---

## `benchmarks/hierarchical/fine_window_sweep.py` — 188 lines — untracked

**Role:** Sweeps the H-UMI `window_length_days` over {0.50, 0.55, 0.60, 0.65, 0.70} on the same 100 stars and seed as `variant_sweep.py`. It writes `fine_window_sweep.json`, which is the cited basis for the 0.65-d default.

**Walkthrough:**
- `L1–19` Docstring:
  - The motivation is that "W = 0.7d closes 40-44% of the oracle headroom".
  - It includes a W-in-samples table: 0.50 → 361 … 0.70 → 505.
  - 0.75 d → 541 is "over limit, would fall back to CPU — skipped".
- `L20–31` Imports.
- `L34–42` Constants: CUDA, Celix `sector_6`, `N_STARS = 100`, `DEPTHS = [0.0005, 0.001, 0.002, 0.005]`, `SEED = 42`, `WINDOWS`.
- `L45–69` `load_stars(n)`:
  - Scans all sorted files until n are found.
  - The mask additionally requires finite `PDCSAP_FLUX_ERR > 0`; at least 1000 valid points.
  - Returns `(t, f, ferr, stem)`, identical to `variant_sweep.load_stars`.
- `L72–78` `measure_recovered_depth`: at least 3 in-transit and 50 out-of-transit points.
- `L81–92` `hier_w(t, f, w)`: calls `hierarchical_detrend` with cadence 2.0 and `window_length_days = w`. Everything else is the library default, which today is cval 3.0; see 13-10.
- `L95–131` `run()`:
  - `rng(42)` draws per-star geometry: P ~ U(2, 8) d and duration ~ U(2, 5) h, drawn identically to `variant_sweep`.
  - For each W, `W_pts` is computed for printing only.
  - Skips P > 0.8·span.
  - Injects and runs one single-star call per depth; exceptions are swallowed.
  - Keeps only `rec > 0`.
- `L133–153` Prints the median-error table, with `None` when N < 10.
- `L155–171` Prints the improvement in points relative to W = 0.50.
- `L173–184` JSON: title, date, `n_stars`, depths, seed, and per-window medians.

**Output check:** `fine_window_sweep.json` is dated 2026-04-08. Median error (%):

| W (d) | 500 ppm | 1000 ppm | 2000 ppm | 5000 ppm |
|------:|--------:|---------:|---------:|---------:|
| 0.50 | 26.44 | 19.91 | 9.73 | 2.76 |
| 0.60 | 23.48 | 15.27 | **7.02** | 2.38 |
| 0.65 | 22.87 | 14.63 | 7.24 | **2.27** |
| 0.70 | **21.62** | **14.37** | 7.20 | 2.66 |

**Issues:**

### 13-9 🟡 The sweep does not locate an optimum; its best shallow-depth value sits at the grid edge, which is set by a kernel limit (severity adjusted: was 🟠 Medium)
**Verification:** ✅ Verified (facts), severity lowered. The JSON values are as quoted: 0.70 d best at 500/1000 ppm, 0.60 d at 2000 ppm, 0.65 d at 5000 ppm. But the decision rule *is* stated: HUMI-VALIDATION §8 and PHASE-3-SUMMARY L280 say "W=0.70d fails the 5% RMS regression threshold", and `window_variable_regression.json` shows +14.5% variable-star RMS at 0.70 d against +1.1% at 0.65 d. Extending the grid past 0.70 d is therefore moot. What remains:
- no CIs
- no RMS test at 0.55 or 0.60 d
- the docstring's "~30%" headroom (`hierarchical.py` L1714) against "~40%" in HUMI-VALIDATION §8
- Location: [fine_window_sweep.py:L42](../benchmarks/hierarchical/fine_window_sweep.py#L42), [L9-L16](../benchmarks/hierarchical/fine_window_sweep.py#L9-L16)
- Evidence:
  - `WINDOWS = [0.50, 0.55, 0.60, 0.65, 0.70]`, with "0.75d -> 541 (over limit … skipped)".
  - The JSON shows 0.70 d best at 500 and 1000 ppm, 0.60 d best at 2000 ppm, and 0.65 d best only at 5000 ppm.
  - The 0.60/0.65/0.70 spread at 2000 ppm (7.02/7.24/7.20) comes with no uncertainty estimate.
  - Meanwhile the `hierarchical_detrend` docstring says 0.65 d "closes ~30% of the oracle headroom", and HUMI-VALIDATION §8 calls it "the Pareto optimum".
- Why it matters:
  - The choice of 0.65 d rests on a residual-RMS trade-off (`window_variable_regression.py`), not on this sweep.
  - The sweep's own question ("is the gradient still going?") is answered "yes" at shallow depth, but it is truncated by an implementation constraint.
  - With 100 stars and no paired CIs, differences below ~1 pt are not resolved.
- Fix:
  - Extend the grid past 0.70 d using the torch fallback, which is slow but only needed for this sweep.
  - Report paired bootstrap CIs of the per-star error difference.
  - State the decision rule explicitly (accuracy against the variable-star RMS regression).

### 13-10 🟡 The JSON omits the configuration, and the run predates the cval default change
**Verification:** ✅ Verified — `hier_w` (L87-L91) passes only cadence and W. The JSON (L173-L180) stores title, date, n_stars, depths, seed and windows. The run date is 04-08, while `humi_aggressive.py` (04-09) still calls cval 5 the "H-UMI default", so W = 0.65 d was tuned at cval 5 and now ships with cval 3.
- Location: [fine_window_sweep.py:L87-L91](../benchmarks/hierarchical/fine_window_sweep.py#L87-L91), [L173-L180](../benchmarks/hierarchical/fine_window_sweep.py#L173-L180)
- Evidence:
  - `hierarchical_detrend(ft, tt, vt, st, cadence_minutes=2.0, window_length_days=w_days)` relies on the default cval.
  - The JSON stores no cval, `n_iter`, asymmetry, duration range or star list.
  - The run is dated 04-08; `humi_aggressive` (04-09) still used cval = 5 as "H-UMI default", and the cval A/B is dated 04-12.
- Fix: pass every knob explicitly, and store it with the TIC list and code hash.

**Improvements:** Merge this with `variant_sweep.py`, which uses the same loader, seed and geometry, as a `--windows` option.

**Paper / referee relevance:** R3. A window of 0.65 d is 15.6 h. The sweep covers only 2–5 h transits, so it says nothing about the long-duration tail the referee raises (up to 53 h).

---

## `benchmarks/hierarchical/humi_aggressive.py` — 259 lines — untracked

**Role:** Compares UMI default and aggressive settings with H-UMI default and aggressive settings on 1000 TESS stars with the paper's injection geometry (P = 3 d, duration 3 h, 6 depths). It writes `humi_aggressive.json`.

**Walkthrough:**
- `L1–18` Docstring:
  - Cites the paper: "UMI aggressive … 11.3% at 0.1% … vs default 15.8%".
  - Lists **5** configs, including "H-UMI ag+wide … flag_sigma=2.0".
  - Says it "Reports: accuracy …, bias …, and speed".
- `L19–33` Imports, including `dataclass` and `umi_detrend`.
- `L35–43` Constants: CUDA, Celix `sector_6`, P 3 d, duration 3 h, `DEPTHS = [0.0005, 0.001, 0.003, 0.005, 0.01, 0.05]`, `N_STARS = 1000`.
- `L46–53` `Config` dataclass: name, method, asymmetry, cval, `window_length_days`, `layer2_flag_sigma` (3.0).
- `L56–61` `CONFIGS`, which has **4** entries:

  | Config | asymmetry | cval | W (d) |
  |--------|----------:|-----:|------:|
  | UMI default | 2 | 5 | 0.5 |
  | UMI aggressive | 10 | 2.5 | 0.5 |
  | H-UMI "default" | 2 | 5 | 0.65 |
  | H-UMI aggressive | 10 | 2.5 | 0.65 |

- `L64–80` `load_stars(n)`: scans the first n + 200 sorted files, requires more than 500 valid points, returns `(t, f, stem)`. This is the same selection as the paper's `bench_all_methods.py`.
- `L83–104` `detrend_one(t, f, cfg)`:
  - UMI: `umi_detrend(W, asym, cval, n_iter=5)` with the cadence auto-detected.
  - H-UMI: `hierarchical_detrend(cadence 2.0, W, asym, cval, n_iter=5, layer2_flag_sigma)`.
- `L107–120` `measure`: returns `(recovered, recovered)`, a duplicated tuple.
- `L123–140` Pre-builds 6,000 `(t, f_inj, depth, in_tr)` tuples in memory, float64 (about 6000 × 16k × 8 B ≈ 0.8 GB).
- `L142–168` For each config, runs per-injection single-star calls, synchronizes, swallows exceptions, keeps only `rec > 0`, and prints progress every 500.
- `L170–220` Prints three tables: accuracy, signed bias, and improvement relative to UMI default.
- `L222–255` JSON summary for N ≥ 10. The params include method, asymmetry, cval and W, but not `flag_sigma`.

**Output check:** `humi_aggressive.json` is dated 2026-04-09. Median error (%) and N:

| Config | 500 ppm | 1000 ppm | 5% depth |
|--------|--------:|---------:|---------:|
| UMI default | 22.31 (N 923) | 15.79 (N 954) | — |
| UMI aggressive | 17.75 (N 894) | 11.26 | — |
| H-UMI (cval 5) | 18.03 (N 919) | 11.96 | — |
| H-UMI aggressive | 34.17 (N 824) | 21.41 | 0.67 (vs 0.21 for H-UMI) |

The UMI rows reproduce the paper's Table 1 (22.3/15.8 and 17.7/11.3).

**Issues:**

### 13-11 🟠 Medians are over different surviving subsets because the `rec > 0` filter hides failures
**Verification:** ✅ Verified — L158 is `if np.isfinite(rec) and rec > 0:`. The JSON `n` values at 500 ppm are 923, 894, 919 and 824 (923 − 824 = 99). At 1000 ppm they are 954, 938, 949 and 896. The medians are unpaired across configs.
- Location: [humi_aggressive.py:L158-L161](../benchmarks/hierarchical/humi_aggressive.py#L158-L161)
- Evidence: `if np.isfinite(rec) and rec > 0:` appends only successes. At 500 ppm the JSON `n` values are 923, 894, 919 and 824.
- Why it matters: H-UMI aggressive drops 99 more injections than UMI default. That includes negative recoveries, which are complete failures, so its reported median |Δρ| = 0.977is conditional on success. The same bias applies to the paper-table replication and to every other script that filters this way (see Cross-file). Comparisons across configs are not like-for-like.
- Fix: keep every injection (score a failure as 100% error or larger), report the success fraction separately, and compute medians on the paired set.

### 13-12 🟡 The docstring and configs have drifted
**Verification:** ✅ Verified — the docstring (L7-L17) lists 5 configs and "speed", but `CONFIGS` (L56-L61) has 4 and no timing is stored. L59 uses `cval=5.0` for "H-UMI default" against `hierarchical.py` L1684 `cval: float = 3.0`. L120 is `return recovered, recovered`.
- Location: [humi_aggressive.py:L7-L17](../benchmarks/hierarchical/humi_aggressive.py#L7-L17), [L56-L61](../benchmarks/hierarchical/humi_aggressive.py#L56-L61), [L107-L120](../benchmarks/hierarchical/humi_aggressive.py#L107-L120)
- Evidence:
  - The docstring lists "H-UMI ag+wide … flag_sigma=2.0" and "speed". Neither exists.
  - `Config("H-UMI default", "hier", asymmetry=2.0, cval=5.0, …)`, but the library default is now `cval=3.0` ([hierarchical.py:L1684](../torchflat/hierarchical.py#L1684)).
  - `measure` returns `recovered, recovered`.
- Fix: rename the row to "H-UMI cval5", add a real current-default row, drop the phantom config from the docstring, and return a scalar.

**Improvements:** This is the natural home for all per-config accuracy comparisons: cval A/B, window, and a UMI W = 0.65 control. Save per-injection records so failures and pairing can be analysed later.

**Paper / referee relevance:**
- It independently confirms the paper's UMI Table 1 values on the same 1000 sector-6 stars (500 ppm: 22.3/17.7; 1000 ppm: 15.8/11.3).
- The signed UMI-default bias is −17.3% at 500 ppm and −12.7% at 1000 ppm, i.e. −86 and −126 ppm. So most of the "error" is systematic suppression, not noise, which bears on R11.
- The depth metric is a difference of medians, so it is blind to the constant ~−451 ppm baseline offset raised in R9/R17. Answering R17 needs an SNR-based statistic.

---

## `benchmarks/hierarchical/injection_recovery.py` — 271 lines — untracked

**Role:** Phase 3.1 of H-UMI validation. It injects a box transit into real TESS sector-6 PDCSAP light curves, detrends with UMI and H-UMI, and compares recovered depths across 6 depths with random period and duration per star. It writes `injection_recovery.json`, which feeds `summarize.py` and HUMI-VALIDATION §2. Its `load_stars()` is the canonical copy of the sector-6 loader. It is **not imported** by any other script: the TLS benchmarks, e.g. `tls_detection_comparison.py` L62–79, carry equivalent copies, and 36 scripts hard-code `sector_6`.

**Walkthrough:**
- `L1–9` Docstring: steps 1–4; output path.
- `L11–25` Imports, including the private `_get_umi_kernel` and `_get_hierarchical_kernel`.
- `L32–35` `device = cuda`; `DATA_DIR = C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6`; `RESULTS_DIR` is created at import.
- `L38–55` **`load_stars(n)`: how stars are selected.**
  1. `sorted(DATA_DIR.glob("*.fits"))` gives lexicographic **filename** order. The files are named `tic<TICID>_s0006.fits`, per the star names stored in the JSON, so the order is a string sort of TIC IDs. It is neither random nor magnitude-ordered.
  2. Each file is opened with astropy. From HDU 1 (the light-curve table) it reads `TIME` (BTJD, float64), `PDCSAP_FLUX` (e⁻/s, float64) and `QUALITY` (int32).
  3. `v = ((QUALITY & 3455) == 0) & isfinite(PDCSAP_FLUX) & isfinite(TIME)`. 3455 equals `torchflat._utils.TESS_QUALITY_BITMASK` but is hard-coded here. `PDCSAP_FLUX_ERR` is not used.
  4. A star is kept if `v.sum() > 1000`, and `(t[v], fl[v], f.stem)` is appended. Boolean indexing already copies the arrays.
  5. The scan stops at n stars. `except Exception: continue` silently skips unreadable files; there is no count check.
  6. **Product:** SPOC 2-min-cadence light-curve files, PDCSAP flux, sector 6. The 2-min cadence and SPOC origin are confirmed on a surviving sector-1 file from the same Celix download (`ORIGIN = NASA/Ames`, `CREATOR = …LightCurveExporterPipelineModule`, `PROCVER = spoc-5.0.10`, `TIMEDEL = 2 min`). The sector-6 files themselves are gone.
  7. **Magnitudes:** `TESSMAG` is in each file's primary header, along with `TEFF`, `RADIUS`, `CAMERA` and `CCD`. The extension header carries `CDPP0_5`, `CDPP1_0`, `CDPP2_0` and `CROWDSAP`. For example, on `tic114890866_s0001.fits`: TESSMAG 9.61, CDPP 270/230/198 ppm, R★ 0.88 R☉, CROWDSAP 0.980. **None of these is read or stored.**
  8. Stored run: 100 stars, `tic100478849_s0006` … `tic100830119_s0006`, i.e. one contiguous TIC-ID block.
- `L62–70` `umi_detrend_one`: `[1, L]` tensors; `valid` all True; **`segment_id` all 0**; calls `umi_detrend(asymmetry=2.0)`. The defaults are W = 0.5 d → 361 samples, cval 5, `n_iter` 5, cadence auto-detected. The first and last W//2 cadences come back NaN.
- `L73–81` `hier_detrend_one`: `hierarchical_detrend(ft, tt, vt, st)` with **all** defaults: W = 0.65 d → 469, cval 3.0 today, cadence auto-detected. It returns `(det, unc)`, and `unc` is never used.
- `L88–102` `inject_box_transit`: phase from `t_v[0]`, so the first transit is centred on the first cadence and half of it falls outside the data. Subtracts `depth·median(f)`.
- `L105–116` `measure_recovered_depth`: at least 100 finite, 3 in-transit and 50 out-of-transit points; median(out) − median(in).
- `L123–196` `run(n_stars, seed)`:
  - Loads the stars, then `assert`s that both kernels exist.
  - `depths = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.05]`; `rng = default_rng(seed)`.
  - Per star: P ~ U(1, 10) d and duration ~ U(2, 6) h, drawn once and shared across depths. Stars with P > 0.8·span are skipped.
  - Per depth: inject → UMI → H-UMI → synchronize → keep the pair if both recoveries are finite. **Negative recoveries are kept.**
  - Progress is printed every 50.
- `L198–240` Summary per depth: N, the median |Δρ| = 0.977|err| and median signed bias for each method, and the delta.
- `L242–262` JSON:
  - `config` holds only the star count, depths, period/duration ranges, `"asymmetry": 2.0` and the seed.
  - `summary` holds the per-depth table.
  - `per_depth_recoveries` has one record per injection: star, period, `duration_h`, recovered depth, error and bias for each method.
- `L265–271` CLI: `--n-stars 100`, `--seed 42`.

**Output check:** `injection_recovery.json` is dated 2026-04-14 and has N = 100 at every depth. Median error (%) and bias:

| Depth | UMI error | H-UMI error | UMI bias | H-UMI bias |
|------:|----------:|------------:|---------:|-----------:|
| 500 ppm | 32.9 | 20.8 | — | — |
| 1000 ppm | 25.4 | 11.5 | −24.9% | −4.4% |
| 2000 ppm | 13.4 | 5.7 | — | — |

At 500 ppm, 15 of the 100 pairs contain a negative recovery.

**Issues:**

### 13-13 🟠 The JSON under-specifies the run, and published summaries disagree with it
**Verification:** ✅ Verified — `config` (L248-L255) has no W, cval, n_iter or version. PHASE-3-SUMMARY L22/L28 (v2, 04-09, "reflect the new W = 0.65 d default") gives H-UMI 17.5% at 0.1%. `injection_recovery.json` (`2026-04-14T08:48:21`) gives 11.5%, as HUMI-VALIDATION §2 does. The script file itself dates from 04-07, so only library defaults changed between the runs, most plausibly cval 5 → 3 plus the cascade.
- Location: [injection_recovery.py:L245-L258](../benchmarks/hierarchical/injection_recovery.py#L245-L258), [L69](../benchmarks/hierarchical/injection_recovery.py#L69), [L80](../benchmarks/hierarchical/injection_recovery.py#L80)
- Evidence:
  - `"config": {..., "asymmetry": 2.0, "seed": seed}`, with no W, cval, `n_iter`, cadence or code version.
  - Both calls rely on library defaults, which changed during April (the cval 5 → 3 change).
  - PHASE-3-SUMMARY §3.1 reports "T3.1.1 … PASS (17.5% vs 25.4%, -7.9 pts)". The current JSON, overwritten on 04-14, gives H-UMI 11.5%, and HUMI-VALIDATION §2 uses 11.5%.
- Why it matters: two documents quote different H-UMI numbers from the "same" benchmark, and neither can be tied to a code state. `torchflat/hierarchical.py` is untracked and changed again on 04-25.
- Fix: pass all kwargs explicitly and store them. Write `git rev-parse HEAD` plus an md5 of `hierarchical.py`/`umi.py` into the JSON. Never overwrite; write dated files instead.

### 13-14 🟠 The UMI and H-UMI arms differ in window length and cval, so the "architecture" gain is confounded
**Verification:** ✅ Verified for `injection_recovery.json` (04-14) — L69 uses UMI defaults (0.5 d, cval 5) and L80 uses H-UMI defaults (0.65 d; cval 3 per HUMI-VALIDATION L8). The fine sweep's 19.91 → 14.63 at 1000 ppm is exact. Further support: at W = 0.65 d with cval 5, PHASE-3-SUMMARY recorded 17.5%, so cval alone moved H-UMI by about 6 pts. The cross-file extension to `known_planet_recovery.json` (04-08 08:29) and `multi_mission_injection.json` (04-07) does **not** hold for those stored files. At that time the H-UMI default was W = 0.5 d: `correlation_mc_flat.json` (04-08 08:58) has ρ_an(50) = 0.861 = 1 − 50/361, and PHASE-3-SUMMARY v2 moved it to 0.65 d on 04-09. cval was still 5 then.
- Location: [injection_recovery.py:L69](../benchmarks/hierarchical/injection_recovery.py#L69), [L80](../benchmarks/hierarchical/injection_recovery.py#L80)
- Evidence: `umi_detrend(ft, tt, vt, st, asymmetry=2.0)` runs at 0.5 d and cval 5, while `hierarchical_detrend(ft, tt, vt, st)` runs at 0.65 d and cval 3. In `fine_window_sweep.json`, 0.50 → 0.65 d alone takes H-UMI from 19.9% to 14.6% at 1000 ppm.
- Why it matters: HUMI-VALIDATION §2 attributes the whole −13.9 pts at 0.1% to H-UMI. Part of it is plausibly just the wider window. The duration-stratified numbers below show UMI's error is dominated by a duration/window suppression.
- Fix: add UMI(W = 0.65, cval = 3) and H-UMI(W = 0.5, cval = 5) control arms, or run both at matched knobs.

### 13-15 🟠 The loader is non-random, magnitude-blind and now broken
**Verification:** ✅ Verified — L41 sorts by filename. The stored TIC range is `tic100478849_s0006` … `tic100830119_s0006` (100 stars). `…/Celix/data/fits/sector_6` does not exist, so `Path.glob` yields nothing, `stars = []`, and `run` writes an empty summary. Header keys were confirmed on `tic114890866_s0001.fits`: TESSMAG 9.611, CDPP0_5/1_0/2_0 = 269.7/230.4/197.8 ppm, RADIUS 0.884, CROWDSAP 0.980. 36 `benchmarks/**/*.py` files hard-code `sector_6`, and `tls_detection_comparison.py` L62-L79 is a verbatim copy of this loader.
- Location: [injection_recovery.py:L33](../benchmarks/hierarchical/injection_recovery.py#L33), [L38-L55](../benchmarks/hierarchical/injection_recovery.py#L38-L55)
- Evidence:
  - `for f in sorted(DATA_DIR.glob("*.fits")): if len(stars) >= n: break`. The stored sample is one TIC block (100478849–100830119).
  - The `sector_6` folder no longer exists: the Celix `fits/` folder now holds only `k2/`, `kepler/` and 15,889 `tic*_s0001.fits`. So `load_stars` returns `[]`, and `run` would write an empty summary. This is the same failure as 09-6.
  - No `TESSMAG`, `CDPP*` or `RADIUS` is kept, although every SPOC file carries them.
- Why it matters: this is the loader the TLS detection benchmarks copied, so none of the TESS results can be stratified by magnitude or regenerated (R2, R6, R7).
- Fix: take `DATA_DIR` from the CLI or an environment variable, and `raise` if fewer than n stars load. Draw a seeded random or Tmag-stratified sample. Return and store `tmag`, `cdpp1_0`, `cdpp2_0`, `radius` and `crowdsap` per star.

**Improvements:**
- Move `load_stars`, `inject_box_transit` and `measure_recovered_depth` into one `benchmarks/_common.py` and import them from all 36 `sector_6` scripts.
- Drop the unused `unc`.
- Replace the `assert`s with explicit `RuntimeError`s, since `assert` is stripped under `-O`.

**Paper / referee relevance:**
- **R3 and R11, from the existing per-injection records** (`per_depth_recoveries`, stratified by `duration_h`). Median signed bias:

  | Depth | Duration | UMI | H-UMI |
  |------:|---------:|----:|------:|
  | 1000 ppm | 2–3 h (n = 22) | −6.0% | +1.6% |
  | 1000 ppm | 3–4 h (n = 26) | −16.0% | −2.6% |
  | 1000 ppm | 4–5 h (n = 26) | −27.3% | −6.5% |
  | 1000 ppm | 5–6 h (n = 26) | −32.7% | −13.0% |
  | 2000 ppm | 2–3 h | −5.2% | — |
  | 2000 ppm | 5–6 h | −20.0% | — |

  So UMI's 12-h window suppresses a growing fraction of a shallow transit as its duration approaches W/2. The paper's fixed 3-h geometry is a favourable case, and >6-h transits (R3) would be worse still.
- At a given duration, the relative suppression is larger for shallow depths: UMI median |Δρ| = 0.977bias is −29% at 500 ppm, −25% at 1000 ppm, −12% at 2000 ppm and −3% at 5000 ppm. That is the answer to R11. Deep transits fall beyond the asymmetric-bisquare cut and are rejected. Shallow ones sit inside the noise and are partly absorbed into the trend, so the larger shallow-depth error is mainly systematic, not stochastic.
- **R10:** the product is SPOC 2-min PDCSAP, sector 6, not TESS-SPOC FFI. So the referee's items a) Jenkins et al. 2016 and b) Stumpe et al. 2012/2014 plus Smith et al. 2012 apply; Caldwell et al. 2020 does not.
- **R2/R6/R7/R13:** Tmag, CDPP (0.5, 1 and 2 h) and R★ are one header read away and should be recorded.

---

## `benchmarks/hierarchical/kepler_cascade_sweep.py` — 293 lines — untracked

**Role:** An exploratory sweep of seven hand-assembled H-UMI layer sequences on 500 Kepler stars (W = 33). It asks why the adaptive cascade hurts Kepler. It prints only, and writes no file. It is the likely basis for the `W >= 100` cascade gate in [hierarchical.py:L1846-L1851](../torchflat/hierarchical.py#L1846-L1851).

**Walkthrough:**
- `L1–12` Docstring listing options 0–6.
- `L13–24` Imports, including the **private** `_detect_and_fit_rotation`, plus `layer1_local`, `layer2_supervisor`, `layer3_global` and `layer1_informed`.
- `L26–33` Constants: CUDA, `D:/TorchFlat/data/kepler`, P = 5 d, duration 4 h, `DEPTHS = [0.0005, 0.001, 0.005]`, `N_STARS = 500`, `KEPLER_CADENCE = 29.4`.
- `L36–53` `load_stars(n)`:
  - Scans all sorted `*.fits`. That picks up **7 `_slc` short-cadence files** among the first 500.
  - Mask: `SAP_QUALITY == 0`, finite flux, time and error, with `err > 0`. Requires more than 800 valid points.
  - Returns `(t, f)`.
- `L56–62` `prep`: `[1, L]` tensors plus L (unused by the options).
- `L65–76` `measure`: at least 50 finite, 2 in-transit and 30 out-of-transit points; phase from `t_v[0]`.
- `L79–80` `get_W()`: `max(3, round(0.65/(29.4/1440))) | 1 = 33`.
- `L85–95` `opt0_baseline`:
  1. `layer1_local(cval=3.0, asym 2)`
  2. rotation fit → subtract
  3. `layer2_supervisor(cadence 29.4)` → `layer3_global` → add the sinusoid back
  4. `layer1_informed(window_size=W)`, which falls back to **cval = 5.0**
- `L98–127` `opt1_cascade_standard`: pass 1 as above. Pass 2: L1 on `ft − trend1`, plus `trend1`, then rotation, L2, L3 and informed on `ft`. Warm start: L1 on `ft − trend2`, zeroed at the flags, giving `trend3`; `det3 = ft/trend3` where positive and finite.
- `L130–148` `opt2_warm_only`: pass 1 plus a warm-start L1.
- `L151–174` `opt3_wider_pass2`: `W2 = min(2W+1, 511) | 1 = 67`. The docstring says 65. Pass 2 uses W2 for L1 and informed.
- `L177–198` `opt4_fewer_iter`: pass 2 with `n_iter = 3` in L1 and informed.
- `L201–222` `opt5_low_asym_pass2`: pass 2 with asymmetry 1.5 in L1 and informed.
- `L225–240` `opt6_layer2_refit`: L2 twice, the second time on `vt & ~flags1`; union of flags; L3; informed.
- `L243–251` The `OPTIONS` registry.
- `L254–289` `run()`:
  - Injections for stars spanning at least 10 d.
  - For each option, loops over all injections. `except Exception: continue` gives no failure count.
  - Keeps `rec > 0`.
  - Prints one line of per-depth medians and the elapsed time.
- `L292–293` `__main__`.

**Issues:**

### 13-16 🟠 Every option mixes cval 3 in Layer 1 with cval 5 in the informed pass, so no option matches the library pipeline
**Verification:** ✅ Verified (core) — every `layer1_informed` call (L94, 108, 118, 139, 163, 173, 187, 197, 211, 221, 239) omits `cval`, which defaults to 5.0 (`hierarchical.py` L1296). The library passes `cval` to both layers (L1820-L1825 and L1875-L1879). The `layer2_supervisor` defaults do match the library (n_irls_iter 5, asym 2, flag_sigma 3). The causal link is weaker than stated: the script's own docstring (L3, L6) already treats "cascade hurts Kepler" as *known*. The gate's premise may therefore come from library runs, and what the replica undermines is the "no variant fixes it" exploration. The 7 `_slc` files among the first 500 were confirmed (sorted indices 163…478).
- Location: [kepler_cascade_sweep.py:L88](../benchmarks/hierarchical/kepler_cascade_sweep.py#L88), [L94](../benchmarks/hierarchical/kepler_cascade_sweep.py#L94) (and L108, L118, L139, L163, L173, L187, L197, L211, L221, L239)
- Evidence: `layer1_local(..., cval=3.0, asymmetry=2.0)`, but `layer1_informed(ft, expected, bias, tt, vt, st, transit_flags=flags, window_size=W)` has default `cval: float = 5.0` ([hierarchical.py:L1296](../torchflat/hierarchical.py#L1296)). `hierarchical_detrend` passes the same `cval` to both ([hierarchical.py:L1820-L1825](../torchflat/hierarchical.py#L1820-L1825)).
- Why it matters:
  - "0_baseline" is not H-UMI's 1-pass output, and "1_cascade_standard" is not the library cascade.
  - The conclusion that motivated the `W >= 100` gate ("the cascade amplifies instability" on Kepler) was drawn from a mis-parameterised replica.
  - The 7 short-cadence files are processed with a 33-min window (see 13-18).
- Fix: call `hierarchical_detrend` itself, adding a `force_cascade` flag if needed, or pass `cval=3.0` everywhere. Restrict the glob to `*_llc.fits`.

### 13-17 🟡 No saved output, silent failures, a stale "W=65" comment, and a private import
**Verification:** ✅ Verified — `json` is imported (L15) but never used, and the only output is the `print` at L289. `except Exception: continue` is at L280-L281. L152 says W=65, but L154-L155 give `min(67, 511) | 1 = 67`. The private `_detect_and_fit_rotation` is imported at L22. The `L` parameter is unused in all 7 options.
- Location: [kepler_cascade_sweep.py:L286-L289](../benchmarks/hierarchical/kepler_cascade_sweep.py#L286-L289), [L280-L281](../benchmarks/hierarchical/kepler_cascade_sweep.py#L280-L281), [L151-L155](../benchmarks/hierarchical/kepler_cascade_sweep.py#L151-L155), [L21-L24](../benchmarks/hierarchical/kepler_cascade_sweep.py#L21-L24)
- Evidence:
  - Results go only to `print(f"  {opt_name:<22} {cells}  ({elapsed:.0f}s)")`.
  - `except Exception: continue` drops failures uncounted.
  - `"""Pass 2 uses W=65"""`, but the code gives 67.
  - `from torchflat.hierarchical import (… _detect_and_fit_rotation …)`.
  - The `L` argument is unused in all seven options.
- Fix: write JSON with per-option N, failures and medians; fix the comment; expose a public rotation helper or go through `hierarchical_detrend`.

**Improvements:** Seven near-copies of the same 10-line pipeline could be one `run_pipeline(ft, …, pass2=dict(W=…, n_iter=…, asym=…), warm=bool, l2_refit=bool)` of about 30 lines. Better still, delete the script and keep only its conclusion, re-derived with 13-16 fixed.

---

## `benchmarks/hierarchical/kepler_umi_vs_hier.py` — 316 lines — untracked

**Role:** The Kepler long-cadence counterpart of the TESS wotan comparison. It runs UMI and H-UMI, both batched and fresh, on 1000 Kepler stars with P = 5 d and a 4-h duration at 5 depths, plus a single-star speed test. It writes `kepler_umi_vs_hier.json`, which is HUMI-VALIDATION §4.

**Walkthrough:**
- `L1–23` Docstring:
  - "Kepler quarter span ≈ 30 days".
  - "PDCSAP noise ≈ 100 ppm for bright stars".
  - "W ≈ 25 vs W ≈ 361". That is UMI's W; H-UMI's is 33.
  - "Chunk size auto-adapts to ~24 points". It is actually 15 (see 13-19).
- `L24–36` Imports.
- `L39–49` Constants: CUDA, `data/kepler`, P 5 d, duration 4 h, `DEPTHS = [0.0005, 0.001, 0.002, 0.005, 0.01]`, `N_STARS = 1000`, `KEPLER_CADENCE_MIN = 29.4`.
- `L52–81` `load_stars(n_target)`:
  - Sorted `*.fits` in KIC order, which picks up `_llc` **and** `_slc` files.
  - Mask: `SAP_QUALITY == 0` and finite flux, time and error with `err > 0`; more than 800 valid points.
  - Returns `(t, f, ferr, stem)`.
- `L84–96` `measure_recovered_depth(det, t_v, P, dur)`: at least 50 finite, 2 in-transit and 30 out-of-transit points.
- `L99–148` `_batched_umi`:
  - Length buckets of **200** samples, batches of 100.
  - Calls `umi_detrend(W 0.5, asym 2, cval 5, n_iter 5)` with the cadence auto-detected. W is the batch median |Δρ| = 0.977of per-star W.
  - Exceptions leave `None`.
- `L151–184` `run()`:
  - Loads; prints the typical length and span.
  - Builds 5 injections per star with span ≥ 10 d, as float32.
- `L186–205` UMI batched timing, then `hierarchical_detrend_batch(cadence_minutes=29.4, max_batch=100)` with defaults (W 0.65 → 33, cval 3, bucket 1000).
- `L207–223` Aggregation, **unpaired**: each method's list keeps its own `rec > 0` successes. The comment at L211–212 ("Walk back to the first row") is stale.
- `L225–255` Summary rows when both N ≥ 10, with a "hier/umi/tied" marker.
- `L257–290` Speed: `stars[0]`, uninjected (a Q17 file with about 1,120 valid points); 5 warm-ups; mean of 20 synchronized runs per method.
- `L292–312` JSON: summary plus `speed_ms_per_star`.

**Output check:** `kepler_umi_vs_hier.json` is dated 2026-04-14, with 1000 stars.

| Depth | UMI error | H-UMI error |
|------:|----------:|------------:|
| 500 ppm | 16.9% (N 988) | 11.4% (N 985) |
| 1000 ppm | 7.7% | 5.7% |
| 2000–10000 ppm | ≈ equal | ≈ equal |

| Speed (ms/star) | Single | Batched |
|-----------------|-------:|--------:|
| UMI | 1.09 | **4.73** |
| H-UMI | 2.78 | 0.20 |

**Issues:**

### 13-18 🟠 The "long-cadence" sample includes 1-min short-cadence files processed at an assumed 29.4-min cadence, and it is Q17, not the paper's Q5
**Verification:** ✅ Verified — the sorted glob holds 15 `_slc` files among the first 1,000 (Q2, e.g. `kplr001164109-2009259162342_slc`: QUARTER 2, OBSMODE "short cadence", 35,940 valid points, 0.98-min spacing). The other 985 are Q17 LC; `stars[0]` has 1,120 valid points. UMI's W = 0.5 d / 0.98 min → 735 > 512, which hits the fallback branch in `umi.py` L101. The speed attribution is plausible but unproven. It is corroborated by `multi_mission_injection.json` (first 100 Kepler files, no SC), where batched UMI took 0.046 ms per light curve, ≈100× faster. However, this script also does its first GPU work (CUDA context init and kernel load) inside the timed UMI block, with no warm-up before L189.
- Location: [kepler_umi_vs_hier.py:L59](../benchmarks/hierarchical/kepler_umi_vs_hier.py#L59), [L197-L201](../benchmarks/hierarchical/kepler_umi_vs_hier.py#L197-L201)
- Evidence:
  - `files = sorted(DATA_DIR.glob("*.fits"))`, where `data/kepler` holds 74,751 `_llc` and 1,492 `_slc` files.
  - **15 of the first 1,100 sorted files are `_slc`** (Q2 short cadence, 0.98-min spacing, about 36k valid cadences). All the others are Q17 `…-2013131215648_llc` files: QUARTER 17, span 31.8 d.
  - `hierarchical_detrend_batch(..., cadence_minutes=KEPLER_CADENCE_MIN)` forces W = 33 samples. On the SC files that is a 33-*minute* window against a 4-h (240-cadence) transit.
  - UMI auto-detects the cadence as 0.98 min, giving W = 735 > 512, so it runs the torch.sort fallback.
- Why it matters:
  - About 1.5% of the H-UMI results are physically wrong: the trend follows the transit.
  - The UMI_batched cost (4.73 ms/star, 4× *slower* than the single-star 1.09 ms) is most plausibly this fallback, so the batched speed comparison is confounded.
  - The paper's Kepler table says "1,000 Kepler quarter 5 stars", but this sample is essentially Q17 (R10).
- Fix: glob `*_llc.fits`, filter on the header `QUARTER` (and `OBSMODE == 'long cadence'`), and detect the cadence per star. Store KIC, quarter and `KEPMAG` per star.

### 13-19 🟡 Docstring facts are wrong or quarter-specific, and the comparison is unpaired
**Verification:** ✅ Verified — `_compute_chunk_params(29.4)` (`hierarchical.py` L494-L500) gives max(15, round(7.35·60/29.4)) = 15. The comment at L211-L212 is stale. `n_umi`/`n_hier` are 988/985 at 500 ppm. Measured spans are 31.7 d (Q17), 93.7 d (first Q5 file) and 97.4 d (first Q9 file).
- Location: [kepler_umi_vs_hier.py:L8-L13](../benchmarks/hierarchical/kepler_umi_vs_hier.py#L8-L13), [L210-L223](../benchmarks/hierarchical/kepler_umi_vs_hier.py#L210-L223), [L234-L240](../benchmarks/hierarchical/kepler_umi_vs_hier.py#L234-L240)
- Evidence:
  - "Kepler quarter span ≈ 30 days" is true only for Q17. The Q5 and Q9 files in the same folder span about 94–97 d (93.7 d and 97.4 d for the first file of each).
  - "Chunk size auto-adapts to ~24 points": `_compute_chunk_params(29.4)` gives `max(15, round(7.35·60/29.4)) = 15`.
  - The comment "Walk back to the first row for this star_idx" does not match the code.
  - `n_umi` and `n_hier` are counted separately, e.g. 988 vs 985.
- Fix: correct the docstring, and aggregate only injections where both methods returned a value (or score failures).

**Improvements:** `_batched_umi` is a third copy of the batching helper; it differs from the other two only in its 200-sample bucket. Put a `umi_detrend_batch` in the library next to `hierarchical_detrend_batch`.

**Paper / referee relevance:**
- **R10:** state which Kepler quarter(s) and cadence were used. The loaders here would pick Q17 plus some Q2 SC. The paper's "quarter 5" needs checking against its generating script (batch 06).
- **R7/R14:** `KEPMAG` and `CDPP3_0`/`CDPP6_0` are in every Kepler header, e.g. KEPMAG 11.68 and CDPP3_0 96 ppm for KIC 757076.

---

## `benchmarks/hierarchical/known_planet_recovery.py` — 417 lines — untracked

**Role:** Phase 3.2. For confirmed or known planets (TOI "KP" plus Kepler cumulative-table `CONFIRMED`), it detrends the real light curve with UMI and H-UMI, phase-folds at the catalog ephemeris, and compares the box-median |Δρ| = 0.977depth with the catalog depth. It writes `known_planet_recovery.json`.

**Walkthrough:**
- `L1–8` Docstring: adapted from `benchmarks/rerun_planets.py`.
- `L10–25` Imports. `hierarchical_detrend` is unused.
- `L28–34` Constants:
  - `KEPLER_DIR = D:/TorchFlat/data/kepler`.
  - `TOI_FILE = Celix/data/catalogs/toi_catalog.csv`, which still exists.
  - `TESS_BASE = Celix/data/fits`.
  - `TESS_BJD_OFFSET = 2457000`.
- `L41–56` `build_indexes()`:
  - TESS: only **sub-folders named `sector*`**. TIC is parsed from the stem, and the last file wins for multi-sector stars.
  - Kepler: every `*.fits`, `_slc` included. The KIC has leading zeros stripped, and the last file in `iterdir` order wins.
- `L59–91` `load_tess_planets`:
  - Keeps rows where the TESS or the TFOPWG disposition is `KP`, the TIC is indexed, and the TIC has **not been seen before**. Only the first KP planet per star is kept.
  - Parses depth (ppm), period (d), duration (h) and epoch (BJD).
  - The name is `Planet Name` or `TOI`. The CSV does have a `Planet Name` column (col. 22), but it is empty for all 592 KP rows, so the TOI number (e.g. `102.01`) is used. *(Verifier correction: the original text said the column did not exist.)*
  - Uses `QUALITY` with bitmask 3455.
- `L94–134` `load_kepler_planets`:
  - Downloads the cumulative KOI table where `koi_disposition = 'CONFIRMED'` **live** from the legacy `nph-nstedAPI` endpoint (60-s timeout; failure returns `[]`).
  - No per-KIC deduplication: every planet of a system is kept.
  - `koi_depth` in ppm, `koi_duration` in h, `koi_time0bk` in BKJD; `SAP_QUALITY == 0`.
- `L141–154` `measure_recovered_depth(det, t, planet)`:
  - Needs at least 50 finite points.
  - The epoch is converted to BTJD for TESS; BKJD is used as-is for Kepler.
  - Phase is centred on [−0.5, 0.5); in-transit is |phase| < T14/2.
  - At least 2 in-transit and 20 out-of-transit points.
  - Returns median(out) − median(in) over the full T14.
- `L160–163` `MISSION_CADENCE_MIN = {tess: 2.0, kepler: 29.4}`.
- `L166–210` `batched_umi`: 1000-sample buckets, batches of 100, `umi_detrend(asymmetry=2.0)` with defaults (W 0.5 d, cval 5); exceptions leave `None`.
- `L217–232` `run(limit)`: builds the indexes and catalogs. `limit` slices the TESS-first list.
- `L234–269` Phase 1 load: per-planet FITS; mask; at least 100 valid; grouped by mission; flux float32.
- `L271–336` Phase 2, per mission:
  - Batched UMI and then batched H-UMI, at the fixed mission cadence and H-UMI defaults.
  - Per-planet records: error and recovered depth where `rec > 0` and `pub > 0`, else `None`.
- `L338–389` `aggregate()` over the both-valid set: overall, per mission, and by depth (< 1000, 1000–10000, ≥ 10000 ppm). Reports median |Δρ| = 0.977and mean error, wins and ties.
- `L391–408` JSON, including `per_planet`.
- `L411–417` CLI `--limit`.

**Output check:** `known_planet_recovery.json` is dated 2026-04-08.
- 82 TESS + 867 Kepler = 949 planets; 827 both-valid; 122 excluded.
- 152 Kepler IDs appear more than once, up to 5 planets per KIC.

| Subset | UMI median |Δρ| = 0.977| H-UMI median | UMI wins | H-UMI wins |
|--------|-----------:|-------------:|---------:|-----------:|
| Overall | 30.2% | 29.0% | 380 | 446 |
| Deep | 16.1% | 17.2% | — | — |

In the deep bin, the mean error is 18.2% for UMI and 22.6% for H-UMI.

**Issues:**

### 13-20 🟠 The TESS half cannot be regenerated today, and the Kepler half depends on a live, uncached catalog
**Verification:** ✅ Verified — the Celix `fits/` folder now holds only `k2/`, `kepler/` and 15,889 loose `tic*_s0001.fits`, so L45 finds no `sector*` directory. L96-L108 fetch the table live and never save it. Last-file-wins was quantified with today's `data/kepler` (`iterdir` is name-ordered on NTFS, so the latest quarter wins). The 867 stored Kepler planets map to 588 Q17, 181 Q5 and 72 Q9 LC files, plus **26 Q2 `_slc` files**, processed by H-UMI at a forced 29.4 min.
- Location: [known_planet_recovery.py:L44-L48](../benchmarks/hierarchical/known_planet_recovery.py#L44-L48), [L96-L108](../benchmarks/hierarchical/known_planet_recovery.py#L96-L108), [L50-L54](../benchmarks/hierarchical/known_planet_recovery.py#L50-L54)
- Evidence:
  - `if d.is_dir() and d.name.startswith("sector")`. Celix `fits/` now has no `sector*` folders, only `k2/`, `kepler/` and loose `tic*_s0001.fits`. So `fits_index` is empty and 0 TESS planets load.
  - The Kepler table is fetched from `…/nph-nstedAPI?table=cumulative…` at run time and never saved.
  - `kic_files[kic] = str(f)` keeps whichever quarter or cadence file comes last per KIC, which can be a 1-min `_slc` file processed at 29.4 min.
- Why it matters: the 82-planet TESS subset (HUMI-VALIDATION §1, PHASE-3-SUMMARY §3.2) is irreproducible. The Kepler N (867) will drift with the archive.
- Fix:
  - Save the catalog snapshot (CSV and query date) next to the JSON.
  - Index TESS files by glob pattern rather than folder name.
  - Restrict Kepler to `_llc` and store the chosen file per planet.

### 13-21 🟠 The catalog-depth metric carries a ≈16% definitional offset, and the docs quote a head-to-head this JSON contradicts
**Verification:** ✅ Verified, with corrections:
- The head-to-head mismatch is confirmed. This JSON gives 446/380/1 on 827. Recomputing from `benchmarks/results/known_planet_recovery_all_methods.json` (04-14, `HUMI_err` against `UMI_err`) gives 571/248/7 on 826, and the 1-decimal rounding explains the doc's 572/247.
- The "~30% definitional bias" is overstated. On deep planets, where noise is negligible, the median |Δρ| = 0.977recovered/catalog ratio is 0.84 for UMI and 0.83 for H-UMI (n = 70), so the definitional floor is ≈16%. The 30–35% overall median also includes detrender suppression on shallow planets (ratio 0.66/0.69, n = 615).
- "Wins measure bias alignment" is overstated too. 88–99% of recoveries fall below the catalog depth, so most wins do reflect less suppression. The concern is valid only at the margin, for a method that over-recovers relative to the true box depth.
- Location: [known_planet_recovery.py:L141-L154](../benchmarks/hierarchical/known_planet_recovery.py#L141-L154), [L317-L334](../benchmarks/hierarchical/known_planet_recovery.py#L317-L334), [L65-L78](../benchmarks/hierarchical/known_planet_recovery.py#L65-L78)
- Evidence:
  - The recovered value is the median |Δρ| = 0.977of all points within T14, including ingress/egress and limb-darkened wings, compared with the catalog's fitted model depth. Both methods show about 30% median "error" overall (UMI 30.2%, H-UMI 29.0%).
  - *(Verifier correction.)* Only part of that 30% is definitional. On the 70 deep planets (≥ 1%, noise negligible), median |Δρ| = 0.977recovered/catalog is 0.84 (UMI) and 0.83 (H-UMI), a ≈16% floor. The shallow bin (0.66/0.69, n = 615) adds detrender suppression on top.
  - Negative recoveries are dropped (`rec_umi > 0`).
  - Sibling planets are not masked (152 multi-planet KICs), and TESS keeps only the first KP planet per TIC.
  - HUMI-VALIDATION §1 claims "H-UMI vs UMI head-to-head (826 planets): 572 wins (69.2%) vs 247". This script's JSON gives **446 vs 380 on 827**. The 572/247 figure comes from a different script (`known_planet_recovery_all_methods.json`).
- Why it matters:
  - When the reference is systematically deeper than a box median, any method with less negative, or positive, bias "wins", whether or not it preserves the true depth better. "Wins" measure bias alignment, not accuracy.
  - The bins show H-UMI losing on deep planets (median |Δρ| = 0.97717.2 vs 16.1, mean 22.6 vs 18.2). That is not reflected in the "wins" framing.
- Fix:
  - Fit a limb-darkened transit model (batman) with the catalog b, a/R★ and LD to both detrended light curves, and compare the fitted depths. Or measure only the central 50% of T14.
  - Mask sibling planets.
  - Keep failures.
  - Make HUMI-VALIDATION cite one source JSON per table.

### 13-22 🟡 Unused import and duplicated helpers
**Verification:** ✅ Verified — `hierarchical_detrend` (L25) is unused. `diff` shows `batched_umi` is code-identical to `multi_mission_injection.py` L71-L119. It is not byte-for-byte: the latter has a longer docstring and one extra comment.
- Location: [known_planet_recovery.py:L25](../benchmarks/hierarchical/known_planet_recovery.py#L25), [L166-L210](../benchmarks/hierarchical/known_planet_recovery.py#L166-L210)
- Evidence: `from torchflat.hierarchical import hierarchical_detrend, hierarchical_detrend_batch`; only the batch function is used. `batched_umi` is code-identical to the one in `multi_mission_injection.py` L71–119; only the docstring and one comment differ.
- Fix: delete the unused import and share one `umi_detrend_batch`.

**Paper / referee relevance:**
- **R10:** TESS used TOI `KP` rows (not only confirmed planets) with SPOC 2-min PDCSAP from the Celix sector folders. Kepler used the NASA Exoplanet Archive cumulative KOI table (CONFIRMED) with mixed-quarter PDCSAP. Both need citing, together with the catalog date.
- About 16 of the ~30 points of real-planet depth "error" are metric definition: the deep-planet floor has recovered/catalog ≈ 0.84. The rest, on shallow planets, is detrender suppression plus noise. If the paper's real-planet section (via `rerun_planets.py`) uses the same measure, it should say so or switch to model fits.

---

## `benchmarks/hierarchical/multi_mission_injection.py` — 325 lines — untracked

**Role:** Phase 3.4. It runs injection-recovery on TESS (sector 6), Kepler and K2 (C5) at 3 depths with UMI and H-UMI, both batched, and reports median |Δρ| = 0.977error and per-star time. It writes `multi_mission_injection.json`, which is PHASE-3-SUMMARY §3.4 ("G5 … PASS").

**Walkthrough:**
- `L1–6` Docstring.
- `L8–21` Imports. `hierarchical_detrend` is unused.
- `L24–38` Constants:
  - `MISSION_DIRS`: TESS is Celix `sector_6` (missing); Kepler is `data/kepler`; K2 is `data/k2` (21,008 `ktwo…-c05_llc.fits`).
  - `MISSION_QUALITY`: TESS `QUALITY & 3455`; Kepler and K2 `SAP_QUALITY == 0`.
- `L41–68` `load_mission_stars(mission, n)`:
  - Prints and returns `[]` if the folder is missing.
  - Scans sorted `*.fits`, applies the mask, requires more than 500 valid points.
  - Returns `(t, f, stem)`.
- `L71–119` `batched_umi`: 1000-sample buckets, batches of 100, `umi_detrend(asym 2)` with defaults.
- `L122–130` `measure_recovered_depth(det, in_tr)`: at least 100 finite, 3 in-transit and 50 out-of-transit points.
- `L133–159` `run_mission`:
  - Loads the stars.
  - The **cadence comes from `stars[0]` only** (median |Δρ| = 0.977diff).
  - If the median |Δρ| = 0.977span is over 50 d, P ~ U(5, 20) and duration ~ U(3, 8) h; otherwise P ~ U(1, 8) and duration ~ U(2, 5) h.
- `L161–182` Per-star geometry, drawn once: skips P > 0.8·span or fewer than 3 in-transit points; stores `in_tr` and the median |Δρ| = 0.977flux.
- `L184–243` Per depth:
  - Builds the injected list, then runs UMI batched and H-UMI batched (with the first star's cadence).
  - Aggregates when both are non-`None` and both finite. **There is no `rec > 0` filter here.**
  - `n_processed` accumulates across depths.
- `L245–260` Summary per depth.
- `L262–285` Throughput is total/n but is stored as `umi_median_ms` and `hier_median_ms`. The mission dict records span-dependent ranges.
- `L288–321` `main`:
  - CLI: `--n-stars` defaults to **50**; the stored JSON used 100. `--seed` defaults to 42.
  - One `rng = default_rng(seed)` is **shared across missions**, which run in the order TESS → Kepler → K2.
  - `depths = [0.001, 0.005, 0.01]`.
  - Each mission sits in a try/except that stores `None`.
  - JSON: config and missions.

**Output check:** `multi_mission_injection.json` is dated 2026-04-07, with `n_stars_per_mission = 100`.

| Mission | Cadence | 1000 ppm (UMI / H-UMI) | 5000 ppm | 1% depth | Geometry |
|---------|--------:|-----------------------:|---------:|---------:|----------|
| TESS | 2.0 min | 21.0% / 20.1% | — | — | — |
| Kepler (Q17, span 31.8 d) | 29.4 min | 9.0% / 9.0% | — | — | P 1–8 d, duration 2–5 h |
| K2 (C5, span 74.8 d) | 29.4 min | 120% / 110% | 44.5% / 47.8% | 41.0% / 27.8% | P 5–20 d, duration **3–8 h** |

K2 has N = 95. *(Verifier addition.)* The 100 K2 light curves are the first sorted C5 files, `ktwo200008644`…`ktwo200008759`. All are EPIC < 201000000 custom-aperture (superstamp) targets with no KEPMAG:
- 13 have a negative median |Δρ| = 0.977PDCSAP flux
- the median |Δρ| = 0.977point-to-point scatter is ≈6,400 ppm

In both runs, H-UMI used the then-default W = 0.5 d.

**Issues:**

### 13-23 🟠 The K2 results are broken (mainly by the sample, partly by geometry), yet were reported as PASS; the mission comparison is confounded
**Verification:** ✅ Verified (broken K2 row reported as PASS), but the **cause is corrected**:
- **Geometry alone does not explain it.** On TESS in `injection_recovery.json`, 5–6-h transits in a 12-h UMI window (42–50% of W) give only 1.8% median |Δρ| = 0.977UMI error at 1% depth. Only K2 draws above about 6 h (≥13 of 25 cadences, 40% of U(3, 8)) exceed half the window, so geometry cannot produce a 41% *median*.
- **The sample is the main cause.** The first 100 sorted `data/k2` files that `load_mission_stars` keeps are `ktwo200008644`…`ktwo200008759`, all EPIC < 201000000 custom-aperture (superstamp) targets with no KEPMAG. 13 of the 100 have a **negative** median |Δρ| = 0.977PDCSAP flux, the 25th-percentile median flux is 15 e⁻/s, and the median point-to-point scatter is ≈6,400 ppm (75th percentile ≈38%). 637 of the 21,008 C5 files are such custom targets.
- **Window size at run time.** The JSON is from 04-07, when the H-UMI default was W = 0.5 d, so both methods used 25 samples, not 33.
- Location: [multi_mission_injection.py:L151-L158](../benchmarks/hierarchical/multi_mission_injection.py#L151-L158)
- Evidence:
  - `if span_typical > 50: period_range = (5.0, 20.0); duration_range = (3.0, 8.0)`.
  - For K2 at 29.4 min, an 8-h transit is 16 cadences in UMI's 25-sample (0.5-d) window, and in H-UMI's 33-sample window. The asymmetric bisquare cannot reject a dip that fills more than half of its window.
  - The JSON has K2 errors of 41% and 28% **at a 1% depth**, against Kepler's 0.6% with 2–5 h transits.
  - PHASE-3-SUMMARY §3.4 concludes "T3.4.1-3 All 3 missions process correctly: **PASS**".
- Why it matters: mission-to-mission differences here are driven by the injected duration range, which depends on span, not by the mission. A "PASS" on 41% error at a 1% depth is misleading, and it hides a real limitation that R3 raises.
- Fix:
  - *(Verifier addition.)* Exclude K2 custom-aperture targets (EPIC < 201000000), and require a finite KEPMAG and a positive median |Δρ| = 0.977flux. Draw a seeded random sample rather than the first N sorted files.
  - Use the same duration grid for every mission, and stratify results by duration/W.
  - Report K2 as a failure mode at durations above about 0.3·W, if it persists on a clean sample.
  - Replace the gate with a numeric accuracy threshold.

### 13-24 🟡 Misnamed timing keys, a shared RNG across missions, first-star cadence, and an inconsistent failure filter
**Verification:** ✅ Verified — the cited lines check out:
- L264 and L283-L284 hold a mean stored under a `median` key.
- L295 creates one generator for all missions, and L166-L167 draw 2 uniforms per star even for skipped stars. Today the missing TESS folder also shifts every Kepler and K2 draw.
- L147-L148 detect the cadence from the first star only.
- L233 has no `rec > 0` filter.
- L21 imports `hierarchical_detrend`, which is unused.
- Location: [multi_mission_injection.py:L283-L284](../benchmarks/hierarchical/multi_mission_injection.py#L283-L284), [L295](../benchmarks/hierarchical/multi_mission_injection.py#L295), [L147-L148](../benchmarks/hierarchical/multi_mission_injection.py#L147-L148), [L233](../benchmarks/hierarchical/multi_mission_injection.py#L233), [L21](../benchmarks/hierarchical/multi_mission_injection.py#L21)
- Evidence:
  - `"umi_median_ms": umi_per_star_ms` is `umi_total*1000/n_processed`, a mean.
  - `rng = np.random.default_rng(args.seed)` is passed to all three missions, so K2's geometry depends on how many TESS and Kepler stars were drawn first.
  - `cadence_min = float(np.median(np.diff(t_v))) * 1440.0` is taken from the first star.
  - `if np.isfinite(r_umi) and np.isfinite(r_hier)` keeps negative recoveries, unlike the other scripts.
  - `hierarchical_detrend` is imported but unused.
- Fix:
  - Rename the keys to `*_mean_ms_per_star`.
  - Use `rng = default_rng([seed, mission_index])` per mission.
  - Detect the cadence per star, or assert it is uniform.
  - Adopt one failure convention (see Cross-file).

**Improvements:** Together with `kepler_umi_vs_hier.py` and `injection_recovery.py`, this is the third implementation of "inject → batch UMI → batch H-UMI → median |Δρ| = 0.977error". One parameterised script (`--mission`, `--n`, `--durations`) would replace all three.

**Paper / referee relevance:**
- **R3:** *(Verifier correction.)* The K2 row is **not** clean evidence about long durations. Its sample is custom-aperture superstamp tiles (13-23 verification), and TESS 5–6-h transits in a 12-h window lose only ~1.8% at 1% depth. For R3, use the duration-stratified `injection_recovery.json` records instead: UMI bias at 1000 ppm goes from −6% for 2–3 h to −33% for 5–6 h.
- **R10:** K2 data is Campaign 5 LC PDCSAP (`ktwo*-c05_llc.fits`, span 74.8 d) and should be cited if used.

---

## Cross-file observations

- **Hard-coded external paths; TESS inputs gone.**
  - Six of the ten scripts read `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6`, which no longer exists: `cval_ab_test`, `depth_uncertainty_bootstrap`, `fine_window_sweep`, `humi_aggressive`, `injection_recovery`, and `multi_mission_injection` for TESS.
  - `known_planet_recovery` reads Celix `fits/sector*` folders, now also gone, and `catalogs/toi_catalog.csv`, which still exists.
  - Across the repo, 36 benchmark scripts hard-code `sector_6`.
  - Every TESS number in HUMI-VALIDATION and PHASE-3-SUMMARY is therefore unregenerable as the code stands.
  - The surviving Celix TESS data is sector 1 (15,889 `tic*_s0001.fits`).
  - One `TORCHFLAT_DATA` environment variable, with a check that raises when a folder is empty, would fix this everywhere.
- **Results cannot be tied to code.**
  - `benchmarks/hierarchical/`, `results/hierarchical/` and `torchflat/hierarchical.py` are all untracked.
  - `hierarchical.py` was last modified on 2026-04-25, after every JSON here (dated 04-07 to 04-14).
  - The JSONs record no git hash, no library defaults (W, cval), and no star lists.
  - Several scripts rely on changed defaults (cval 5 → 3; W 0.5 → 0.65; `uncertainty` semantics and `sigma_calibration` 2.0 → 1.279).
  - PHASE-3-SUMMARY and HUMI-VALIDATION already disagree on the same benchmark (17.5% vs 11.5%, 13-13), and on the planet head-to-head (446/380 vs 572/247, 13-21).
- **Duplicated helpers** (one `benchmarks/_common.py` would remove about 400 lines):

  | Helper | Copies | Where |
  |--------|-------:|-------|
  | `load_stars` variants | 9 | every file except `correlation_mc` |
  | `[1, L]` tensor-prep blocks | 7 | — |
  | `measure_recovered_depth` variants | 7 | — |
  | Box injection | 8 | — |
  | Batched-UMI helper | 3 | `kepler_umi_vs_hier` (200-bucket), `known_planet_recovery`, `multi_mission_injection` (identical) |

  The batched-UMI helper belongs in `torchflat` as `umi_detrend_batch`, next to `hierarchical_detrend_batch`.
- **Inconsistent sample and metric definitions make numbers non-comparable across scripts:**
  - Minimum valid cadences: > 500, > 1000, ≥ 1000 or > 800.
  - Some scripts apply a `PDCSAP_FLUX_ERR` filter and some don't.
  - `[:n + 200]` scan caps in some.
  - Some drop `rec ≤ 0` and some keep it.
  - Some pair the methods and some don't.
  - The in/out minimum counts vary: 3/50, 2/30 or 2/20.
  - None reports bootstrap CIs or paired tests, although many headline deltas are 1–2 pts on 100 stars.
- **Method confound in every UMI-vs-H-UMI comparison.** UMI runs at W = 0.5 d with cval 5 and H-UMI at W = 0.65 d with cval 3 (`injection_recovery`, `kepler_umi_vs_hier`, `known_planet_recovery`, `multi_mission_injection`). No script has a matched-knob control (13-14).
  - *(Verifier note.)* This is true of the scripts as they would run today. The stored `known_planet_recovery.json` (04-08 08:29) and `multi_mission_injection.json` (04-07) predate the 0.5 → 0.65 d change (04-08/09) and the cval 5 → 3 change (≈04-12), so their H-UMI arm ran at matched knobs.
- **Segmentation bypassed.** Every script passes `valid = True` and `segment_id = 0` over the quality-masked arrays. Both kernels use index-based windows, so windows straddle the TESS mid-sector downlink gap and Kepler/K2 gaps. The benchmarks therefore do not exercise the segment-aware behaviour the `torchflat` pipeline provides.
- **Different evaluated cadences per method.** UMI returns NaN for the first and last W//2 cadences, while H-UMI uses partial windows there. Transits near the edges enter H-UMI's measurement but not UMI's, so even "paired" comparisons are not on identical cadence sets.
- **The batch-pooled cascade gate (03-2)** affects every batched TESS run here: `cval_ab_test`, `known_planet_recovery` (TESS) and `multi_mission_injection` (TESS). Per-star results depend on which stars share a batch. Per-star scripts (`injection_recovery`, `humi_aggressive`, `fine_window_sweep`) are not affected, so batched and per-star numbers for "H-UMI" are not the same estimator.
  - *(Verifier note.)* This applies to re-runs on current code. The cascade was still an external replica in `accuracy_npass.py` on 04-13, so the stored 04-07/04-08 JSONs and the lost 04-12 cval A/B almost certainly ran without it.
  - The Kepler runs never cascade, because W = 33 < 100.
- **Kepler data folder hazards.** `data/kepler` mixes Q17 LC (44,604), Q9 LC (16,474), Q5 LC (13,673) and Q2 SC (1,492). Globbing `*.fits` with a fixed 29.4-min cadence mis-processes the SC files (13-18), and KIC-sorted order means "first N" is essentially Q17.
- **Unseeded or shared RNG.** All scripts seed with 42, except `multi_mission_injection`, which shares one generator across missions (13-24). `cval_ab_test`, `humi_aggressive`, `kepler_*` use fixed geometry with no RNG. No script saves the drawn geometry except `injection_recovery` (in its per-injection records).
- **Scripts with no output file:** `cval_ab_test`, `kepler_cascade_sweep`. Their conclusions (the cval default and the cascade `W ≥ 100` gate) are unrecorded.
- **Paper scope.** Per the user's decision, the revision stays UMI-only. Of this batch, the parts useful for the UMI paper are:
  - the `injection_recovery.json` UMI records (duration and depth stratification for R3/R11)
  - `humi_aggressive.json` (an independent reproduction of Table 1)
  - the observation that the depth metric is blind to the R9/R17 baseline offset
  - the header keywords (TESSMAG/KEPMAG, CDPP, RADIUS, CROWDSAP) needed for R2/R6/R7/R13/R15/R18

  The rest concerns the separate H-UMI paper.

---

## Verification summary

Adversarial verification on 2026-09-22 was read-only. It checked every cited line against the source, inspected the stored JSONs with short Python one-liners, and read FITS headers and folder listings for `data/kepler`, `data/k2` and the Celix folder. No GPU code was run.

| ID | Severity | Verdict | Note |
|----|----------|---------|------|
| 13-1 | 🔴 High | ✅ Verified | The stored MC trend-error ρ is 0.80–0.96 while the docstring says trend estimates are decorrelated. The bootstrap it relies on measured detrended flux values dominated by white noise. How much the missing term matters depends on the regime (flagged or rejected transits). |
| 13-2 | 🟠 Medium | ✅ Verified | Meaningless only under the current per-point σ semantics. At write time the comparison was valid. |
| 13-3 | 🟡 Low | ✅ Verified | Stale docstring, unused `det`, expression-statement sync, L default too short for the rotator. |
| 13-4 | 🟠 Medium | ✅ Verified | No output and an empty side-by-side section. The cascade confound applies only to re-runs; the cascade postdates 04-12. |
| 13-5 | 🟡 Low | ✅ Verified | Mirrors the paper's `bench_all_methods.py` `[:1100]` selection. |
| 13-6 | 🔴 High | ✅ Verified | In-transit flux frozen, 200-point `out_idx` cap, mean-formula vs median-measure mismatch. |
| 13-7 | 🟠 Medium | ✅ Verified | JSON 04-12; Tier-4c 04-24; per-star ratios 0.04–3.61. |
| 13-8 | 🟡 Low | ✅ Verified | Always-true guard and a per-sample recompute. |
| 13-9 | 🟡 Low (was 🟠) | ✅ Verified | Facts are right, but 0.70 d fails the stated 5% RMS gate (+14.5%), so a wider grid is moot. |
| 13-10 | 🟡 Low | ✅ Verified | JSON lacks cval and knobs; W was tuned at cval 5. |
| 13-11 | 🟠 Medium | ✅ Verified | N at 500 ppm: 923/894/919/824. |
| 13-12 | 🟡 Low | ✅ Verified | 5 configs in the docstring against 4 in code; cval 5 labelled "default". |
| 13-13 | 🟠 Medium | ✅ Verified | 17.5% (PHASE-3) against 11.5% (JSON and HUMI-VALIDATION). |
| 13-14 | 🟠 Medium | ✅ Verified | Holds for the 04-14 JSONs. The 04-07/08 JSONs ran H-UMI at W 0.5 d and cval 5, i.e. matched. |
| 13-15 | 🟠 Medium | ✅ Verified | `sector_6` missing; 36 scripts hard-code it; header keys confirmed. |
| 13-16 | 🟠 Medium | ✅ Verified | The cval 3/5 mix is real. The link to the gate is weaker: the docstring already calls the harm "known". |
| 13-17 | 🟡 Low | ✅ Verified | No output, silent excepts, W = 67 not 65, private import. |
| 13-18 | 🟠 Medium | ✅ Verified | 15 Q2 `_slc` files in the first 1,000. The speed attribution is plausible; MMI Kepler batched UMI took 0.046 ms, but context init is also inside the timed block. |
| 13-19 | 🟡 Low | ✅ Verified | Chunk size 15, stale comment, unpaired 988/985. |
| 13-20 | 🟠 Medium | ✅ Verified | 0 TESS planets today; live catalog; 26 of 867 Kepler planets map to `_slc` files. |
| 13-21 | 🟠 Medium | ✅ Verified (corrected) | 446/380 against 572/247 confirmed (recomputed as 571/248/7). The definitional floor is ≈16% (deep-planet ratio 0.84), not 30%. |
| 13-22 | 🟡 Low | ✅ Verified | Unused import. The helper is code-identical, not byte-identical. |
| 13-23 | 🟠 Medium | ✅ Verified (cause corrected) | The K2 row is broken and marked PASS, mainly because the sample is custom-aperture superstamp tiles (13 of 100 with negative median |Δρ| = 0.977flux), not only the geometry. |
| 13-24 | 🟡 Low | ✅ Verified | Mean stored as a median, shared RNG, first-star cadence, no `rec > 0` filter. |

**Counts:**
- 24 issues: 24 verified, 0 refuted, 0 unclear.
- Final severities: 2 🔴, 12 🟠, 10 🟡.
- One severity change: 13-9, 🟠 → 🟡.
- Two findings verified with corrected magnitude or cause: 13-21 and 13-23.

**Other corrections made in place:**
- `correlation_mc` σ_em: ≈8.1e-5, not 9.3e-5. Also noted that the stored run used W = 361.
- The TOI CSV *has* a `Planet Name` column, but it is empty for all KP rows.
- `multi_mission_injection` CLI default is `--n-stars 50`, while the stored run used 100.
- The Q5 span is ≈93.7–94.7 d.
- The K2 R3 paper-relevance claim was retracted.
- Cross-file notes added on which stored JSONs predate the W, cval and cascade changes.
- Added the shared-RNG coupling between bootstrap draws and injection geometry in `depth_uncertainty_bootstrap`.

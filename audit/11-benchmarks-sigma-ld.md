# 11 — Sigma calibration, LD detector, shape-aware, GLS benchmarks

> **Scope.** This batch covers eleven untracked April-2026 benchmark scripts: `sigma_asymmetry_sweep.py`, `sigma_calibration_test.py`, `sigma_constant_sweep.py`, `sigma_per_star_calibration.py`, `sigma_per_star_detection_impact.py`, `shape_aware_validation.py`, `autocorr_penalty_validation.py`, `ld_detector_validation.py`, `ld_injection_depth.py`, `phase3_gls_uncertainty_bootstrap.py` and `phase3_per_planet_ld_validation.py`. It also covers their outputs in `benchmarks/results/`, checked for structure and summary numbers only: `sigma_*.json` (5 files), `tier4a_shape_aware.json`, `tier4b_autocorr.json`, `ld_detector.json`, `fig1_ld_injection.json` and `phase3_*.json` (2 files). I read every script line by line. Callees were read only as far as needed to judge correctness: `torchflat/hierarchical.py` (`layer1_local`, `_layer1_local_cpu`, `_layer1_local_torch_per_point_asymmetry`, `layer1_informed`, `_per_star_sigma_calibration`, `_autocorr_*`, `_compute_duration_based_asymmetry`, `_refine_uncertainty_with_flags`, `_detect_and_fit_rotation`, `hierarchical_detrend`), `torchflat/ld_detector.py`, `torchflat/depth_estimator.py` and `torchflat/umi.py:umi_detrend`. Numbers marked "(recomputed)" come from short read-only Python passes over the stored JSON. For one issue (11-20) I also ran a noiseless CPU simulation of `ld_injection_depth.inject_ld_transit` + `measure_depth` (300 draws, no GPU, about 10 s). Nothing else was re-run. Audit date: **2026-09-22**. Severity legend: 🔴 High = wrong results, a crash, data loss, or an invalid science claim; 🟠 Medium = a latent bug, something fragile or misleading, or a reproducibility hazard; 🟡 Low = dead code, style, or a nit.

## Batch summary

- **What the batch does.** These are the "Tier 4" and "accuracy-gap closure Phase 1–3" experiments behind `docs/HUMI-NEW-FINDINGS.md` §9.6–§9.12. They cover four things:
  - **σ calibration** of the H-UMI per-cadence `uncertainty`: where `sigma_calibration = 1.279` comes from, and the opt-in `sigma_calibration_mode="per_star"`.
  - The **shape-aware asymmetry** option (Tier 4a) and the **autocorrelation whitening** option (Tier 4b).
  - A **limb-darkened matched filter / WLS depth fit** (`ld_detector.py`, `depth_estimator.py`), including per-planet catalog LD parameters and a GLS uncertainty bootstrap.
  - A **limb-darkened injection depth-recovery** run on 1,000 TESS sector-6 stars (`fig1_ld_injection`). This is the only script in the batch that includes plain UMI.
- **Data.** Nine scripts (eight with their own loader, plus the Tier-4b wrapper) use the same cohort: the first *N* rows of the live NASA Exoplanet Archive `cumulative` table (CONFIRMED, legacy `nstedAPI` endpoint) that have a local **Kepler Q15 long-cadence PDCSAP** file (`data/kepler/kplr*-2013131215648_llc.fits`, `SAP_QUALITY == 0`, 29.4 min). **Multi-planet hosts are not de-duplicated (11-1).** The 100-row cohort has only **61 distinct stars**; the 89-row LD cohort has 57; the 200-row σ cohort has 130; the 28-row bootstrap cohort has 21. `ld_injection_depth.py` uses TESS sector-6 2-min SPOC PDCSAP from the external Celix tree, which **no longer exists on disk**. No script records Kepler or TESS magnitude.
- **σ calibration.** The constant 1.279 is exactly 1/0.7818, the grand median of `sigma_calibration_test.py`. That test is synthetic white noise at 2-min cadence and takes the TESS cascade path, which no Kepler consumer uses (11-4). On real Q15 data, the static constant gives a median σ/σ_MAD of **0.983**, with a per-star spread of **9.8 %**. The "per-star" mode gets **1.005 and 1.8 %**. That figure is **circular (🔴 11-7)**: the mode sets each star's σ to 1.4826·MAD of its own detrended flux, and the validation compares it with 1.4826·MAD of the same detrended flux.
- **Per-star σ has no detectable effect by construction (11-8).** WLS depths are identical to ≤ 1.06 ppm (recomputed), and the weighted-LRT and LD-LRT counts stay at 47/47 and 48/48, because each statistic is only rescaled by a per-star constant. The claimed benefit, that "LRT thresholds now correspond to the same false-alarm rate on every star", was never measured. No script in the batch runs a null or false-alarm experiment.
- **Tier 4a/4b negative results are partly built in.** Variant A of the shape-aware option cannot change any output: the lowered asymmetry is applied only at Layer-2-flagged window centres, where `layer1_informed` zeroes the local correction and `_refine_uncertainty_with_flags` overwrites σ (11-10). All the differences between A and baseline come from switching to a different Layer-1 implementation. Both shape-aware variants also apply the asymmetry in the *opposite* direction to their docstrings, since a higher asymmetry protects dips rather than suppressing them. B's 3-cadence threshold also classifies every Kepler transit longer than about 1.5 h as "variability" (11-14). The whitening variants are scored with *unwhitened* box metrics against koi_depth (11-16). Running the Tier-4b wrapper also deletes any existing Tier-4a output (11-15).
- **The Phase 1 conclusion "WLS loses to box because of LD shape mismatch" is a unit mismatch (🔴 11-17).** `wls_depth_fit` returns α = (Rp/R★)². `koi_depth` is the depth at transit minimum, about 1.2α for the default LD at b = 0. Multiplying WLS by 1.2 gives a median |error| of **15.9 %**, which beats box at **17.5 %** (recomputed). The Phase 3 "14 % relative improvement" from per-planet parameters is a shift in the median with 43 planets better and 45 worse (sign-test p = 0.92, Wilcoxon p = 0.20; 11-25).
- **`fig1_ld_injection` measures its own geometry bug, not detrending (🔴 11-20).** The injector fixes a/R★ = 15 and solves for b with the wrong formula, so the injected T14 matches the `duration_h` used by `measure_depth` within ±10 % for only about 13 % of injections. A **perfect, noiseless detrender** reproduces the stored 5 %-depth row: median |error| 16.8 % against 16.6–17.5 % stored, and mean 41.0 % against 40.8–41.8 % stored. Those simulated figures are at 1 % depth; the verifier's re-run at 5 % gives 16.6 % and 40.5 %. For 25 % of injections the metric *rewards* detrenders that suppress depth. This supersedes the LD-only attribution in 07-14.
- **Headline stored numbers** (details in the results section):
  - σ: median raw ratio 0.764 at asymmetry 2 (Kepler), rising to 1.029 at asymmetry 1.
  - LD detector: 40 box-MES detections against 47 LD-LRT detections (McNemar p = 0.09).
  - GLS bootstrap: analytic/bootstrap σ ratio of 0.707.
  - fig1_ld: UMI's median |error| is below biweight's at every depth. For example, 51.0 % against 55.0 % at 0.1 % depth.
  - Tier 4b: AR(1) whitening drops MES detections from 41 to 19.
- **Referee relevance.** None of these experiments is a blind detection test (R1/R2). Every "detection" is a statistic evaluated at the catalog ephemeris, and no null distribution exists. The LD-fit scripts fit a transit model *after* detrending, with the baseline fixed at 1. That is the sequential approach the referee cautions against ("model fit should be performed in tandem with any detrending"). `ld_injection_depth.py` is the only candidate UMI-vs-wotan depth experiment here, and it has to be fixed (11-20, 11-21) before any of its numbers can be used for R11.

---

## `benchmarks/sigma_asymmetry_sweep.py` — 181 lines — untracked

**Role:** A Phase-2 design experiment. For asymmetry a ∈ {1.0, 1.5, 2.0, 2.5, 3.0}, it runs H-UMI on the first 100 Q15 confirmed-planet rows and computes median(σ_H-UMI)/σ_MAD for each star. It uses the spread of that ratio to decide between a static per-asymmetry lookup table and per-star adaptive calibration.

**Walkthrough:**
- `L1–L21`, docstring. It states the plan and a decision rule: a table works if the spread is ≤ 5 % at the optimal asymmetry; per-star calibration is needed if the spread is about 10 %+ at every asymmetry. Output: `benchmarks/results/sigma_asymmetry_sweep.json`.
- `L22–L37`, imports (argparse, csv, io, json, time, urllib.request, warnings, datetime, Path, numpy, torch). `warnings.filterwarnings("ignore")` is global.
- `L39–L43`, constants.
  - `KEPLER_DIR = Path("D:/TorchFlat/data/kepler")` is absolute; the directory exists and holds 44,604 Q15 `_llc` files.
  - `Q15_DATE = "2013131215648"` is the Q15 LC file timestamp.
  - `ASYMMETRIES = [1.0, 1.5, 2.0, 2.5, 3.0]`.
- `L46–L70`, `load_planets(n)`.
  - Builds a `{kic: path}` index from `*2013131215648*.fits`: the stem `kplr000757076-2013131215648_llc` is split on "-", "kplr" is removed and leading zeros are stripped.
  - Downloads the `cumulative` table (`koi_disposition='CONFIRMED'`; columns `kepid, koi_period [d], koi_duration [h], koi_time0bk [BKJD]`) from the legacy `nstedAPI` with a 30 s timeout.
  - Keeps the first `n` rows that have a local file. Each KOI row is one planet, so multi-planet hosts appear several times (11-1). Rows with unparsable floats are skipped silently.
- `L73–L84`, `load_lc(p)`. Reads TIME, PDCSAP_FLUX and SAP_QUALITY from HDU 1 and keeps `q == 0 & finite`. It returns `(None, None)` below 100 points, otherwise float64 time and float32 `flux/median(flux)`.
- `L87–L152`, `main()`.
  - `--n-stars` defaults to 100.
  - The loop order is **asymmetry outer, star inner**, so every FITS file is read and parsed five times.
  - Stars with fewer than 500 cadences are skipped.
  - It builds `[1, L]` CUDA tensors with `valid` all True and `segment_id` all 0, so there is no gap segmentation (11-28).
  - It calls `hierarchical_detrend(..., cadence_minutes=29.4, asymmetry=asy)` inside `try/except Exception: continue`, which drops failures silently. Defaults: window 0.65 d → W = round(31.84) | 1 = **33** samples; cval 3; n_iter 5. The cascade needs W ≥ 100, so it never runs on Kepler LC.
  - Reference σ:
    - normalise `det` by its nanmedian;
    - fold on the catalog period and epoch;
    - out-of-transit = |phase| ≥ T14/(2P), with the full catalog T14 and no padding;
    - `sigma_mad = 1.4826·MAD(out-of-transit)`.
  - `u_med` is the median of **all** finite `unc`, including in-transit and flag-refined positions. The stored ratio is `u_med / sigma_mad`.
  - For each asymmetry it stores `n`, median, mean, std, `spread_pct = 100·std/mean` and `optimal_calibration = 1/median`.
- `L154–L165`: prints the table and a two-branch interpretation. Constant spread → "per-star adaptive is the correct fix"; a sweet spot → "static table".
- `L167–L177`: writes `{generated, n_stars_per_cell, asymmetries, summary}`. **No per-star rows and no KIC list** (11-2). The `default=` NaN hook is a no-op (11-29).
- `L180–L181`: entry point.

**Output** (`sigma_asymmetry_sweep.json`, 2026-04-25 10:36, n = 100 per asymmetry):

| asymmetry | median ratio | spread | "optimal cal" |
|---|---|---|---|
| 1.0 | 1.029 | 5.2 % | 0.972 |
| 1.5 | 0.890 | 7.6 % | 1.124 |
| 2.0 | 0.764 | 10.7 % | 1.310 |
| 2.5 | 0.660 | 12.6 % | 1.515 |
| 3.0 | 0.571 | 13.0 % | 1.752 |

**Issues:**

### 11-1 🟠 Multi-planet hosts are not de-duplicated, so the same light curve is counted up to 5 times (all nine Kepler-Q15 scripts)
**Verification:** ✅ Verified. All eight loaders append one row per KOI with no KIC de-duplication, and the cited line ranges are correct. The stored JSONs give 200→130, 100→61, 89→57 and 28→21 rows→stars, and the unique-star recomputation gives 0.994 and 2.02 %. Correction: in `sigma_constant_sweep.json`, **two** KICs appear 5× (5436502 and 5301750). Seven appear 4×, nine 3×, 23 twice and 89 once.
- Location: [sigma_asymmetry_sweep.py:L55-L69](../benchmarks/sigma_asymmetry_sweep.py#L55-L69). The same loop appears in `sigma_constant_sweep.py` L47–L61, `sigma_per_star_calibration.py` L41–L55, `sigma_per_star_detection_impact.py` L51–L66, `shape_aware_validation.py` L63–L78, `ld_detector_validation.py` L47–L62, `phase3_gls_uncertainty_bootstrap.py` L53–L82 and `phase3_per_planet_ld_validation.py` L58–L93.
- Evidence: `for row in csv.DictReader(...): ... out.append({"id": kic, "fits": str(kic_idx[kic]), ...})`. Each KOI row is one planet. Recomputed from the stored JSON:
  - `sigma_constant_sweep.json`: 200 rows but only 130 distinct KICs. KICs 5436502 and 5301750 appear 5× each, seven KICs 4× (for example 4139816), nine 3× (for example 3832474, 5358241 and 5792202), 23 twice and 89 once.
  - `sigma_per_star_detection_impact.json` and `tier4a/4b`: 100 rows, 61 stars.
  - `ld_detector.json` and `phase3_per_planet_ld.json`: 89 rows, 57 stars.
  - `phase3_gls_bootstrap.json`: 28 rows, 21 stars.
- Why it matters:
  - The σ-ratio studies are properties of the *star*: `sigma_raw` is byte-identical across a host's rows (for example KIC 3342970: 4.0948e-4 twice). Duplicates therefore weight multi-planet systems 2–5× and shrink the apparent standard error.
  - In the detection and TLS scripts, one blind search can match at most one sibling, which caps recall on those rows (see 11-11).
  - Every "spread" and every "n = 100" in HUMI-NEW-FINDINGS §9.10–§9.12 overstates the effective sample.
- Fix: for σ studies, key on KIC (`dict.setdefault(kic, row)`). For planet-level studies, keep all planets but report `n_stars` next to `n_planets` and cluster-bootstrap by star. The unique-star recomputation moves the static median from 0.983 to 0.994 and the per-star spread from 1.8 % to 2.0 %.

### 11-2 🟠 The cohort is "whatever a deprecated live API returns first", and this script saves no per-star data
**Verification:** ✅ Verified. L49–L53 query `nstedAPI` with no `order by` and take the first `n` matches (L56–L57). The output dict (L167–L172) has only `generated, n_stars_per_cell, asymmetries, summary`, and the stored JSON has the same four keys and no KICs.
- Location: [sigma_asymmetry_sweep.py:L49-L53](../benchmarks/sigma_asymmetry_sweep.py#L49-L53) and [L144-L152](../benchmarks/sigma_asymmetry_sweep.py#L144-L152).
- Evidence: `url = ("https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/nph-nstedAPI" "?table=cumulative&where=koi_disposition=%27CONFIRMED%27" ...)`. There is no `order by`, and the first `n` matches are taken. The JSON `summary` has only aggregate keys.
- Why it matters: the sample depends on the server's row order and on the current disposition list, which changes as KOIs are re-vetted. The endpoint is the legacy API (09 notes the same). The asymmetry sweep is the evidence for the per-star design decision, yet it stores neither the KIC list nor per-star ratios. It cannot be de-duplicated (11-1), stratified by magnitude, or re-analysed without a GPU re-run.
- Fix: snapshot the catalog once to `benchmarks/data/koi_confirmed_<date>.csv` (TAP `ps`/`cumulative` with an explicit `ORDER BY kepid`), and make every Kepler script read that file. Store per-star rows (`kic, a, u_med, sigma_mad, n_cad, kepmag`).

### 11-3 🟠 The interpretation built on this sweep is not supported by its numbers
**Verification:** ✅ Verified. The stored spread rises monotonically (5.20 → 7.63 → 10.65 → 12.62 → 13.00 %), so it is not "constant", and none of the values is ≤ 5 %. Both quotes are in `docs/HUMI-NEW-FINDINGS.md` (L1050 "*irreducible*", L1057 "better than even the irreducible 5.2%"). The Gaussian MAD standard error for n ≈ 4,000 is √(1.36/n) ≈ 1.8 %. Correction: the synthetic within-cell scatter is 1.7–2.1 %, not 1.8–2.2 %.
- Location: [sigma_asymmetry_sweep.py:L15-L18](../benchmarks/sigma_asymmetry_sweep.py#L15-L18) and [L160-L165](../benchmarks/sigma_asymmetry_sweep.py#L160-L165).
- Evidence: the script's rule is "If spread is ~constant across asymmetry values … per-star adaptive is the correct fix". The stored spread is **not** constant (5.2 → 13.0 %, monotonic), and no asymmetry reaches the ≤ 5 % "table works" criterion. HUMI-NEW-FINDINGS §9.11 then calls the 5.2 % at a = 1 "*irreducible* per-star variability". Three paragraphs later it says per-star calibration "achieves 1.8 % spread — better than even the irreducible 5.2 %".
- Why it matters:
  - The spread mixes three things: true per-star calibration differences, sampling noise in `u_med`, and sampling noise in the MAD reference.
  - Sampling noise alone is not small. The MAD of about 4,000 Gaussian cadences has ≈ 1.8 % relative standard error. The synthetic test (`sigma_calibration_test.json`) shows 1.7–2.1 % star-to-star scatter of `u_med/σ_true`, even when σ_true is known exactly.
  - A value that is "irreducible" and then reduced by a factor of 3 is the symptom of the circular metric in 11-7, not evidence for the design.
- Fix: report the spread with a bootstrap CI and subtract, in quadrature, the sampling-noise floor measured on synthetic stars of the same length and cadence. Decide on the design by comparing against an independent σ truth (see 11-7).

**Improvements:**
- Read each light curve once and loop over asymmetries inside the star loop. That cuts FITS I/O by 5×.
- Replace the whole sweep with the analytic κ(cval, a, n_iter) from 03-4. The Gaussian value 0.779 at a = 2 matches the synthetic 0.782. The real-data ratios then only measure departures from Gaussianity.
- Drop `try/except: continue` around the detrend, or at least count and report failures.

**Paper / referee relevance:** H-UMI only. For R17 (zero-mean, unit-variance detection statistics), the sweep shows that the **scale of an asymmetric-bisquare residual σ depends strongly on the asymmetry** (0.57–1.03 of the MAD). Any UMI detection statistic therefore needs an explicit, per-star empirical normalisation, such as MAD of out-of-transit residuals, rather than a model σ.

---

## `benchmarks/sigma_calibration_test.py` — 126 lines — untracked

**Role:** A synthetic calibration of H-UMI's per-point `uncertainty`. It is the provenance of the hard-coded `sigma_calibration = 1.279` (= 1/0.7818) in `hierarchical.py` L106 and L1942.

**Walkthrough:**
- `L1–L11`, docstring. The target ratio is σ_out/σ_true ≈ 1. It says the pre-Tier-4c estimator was about 0.5.
- `L13–L25`, imports, with a global warnings filter.
- `L27–L28`: `RESULTS_DIR` is created at import time.
- `L30–L32`: `N_STARS = 50`, `L = 10000` samples, `CADENCE_MIN = 2.0`. That is 13.9 d with no gaps.
- `L34–L39`, three templates: quiet (no rotation); mid (P_rot = 12 d, 3,000 ppm); variable (P_rot = 5 d, 15,000 ppm).
- `L41`: `NOISE_LEVELS_PPM = [500, 1000, 3000]`, as white Gaussian noise per 2-min cadence.
- `L43`: `SEED = 20260424`.
- `L46–L54`, `make_lightcurve`. `t = arange(L)·cadence/1440` in days from 0, and `f = 1 + A·sin(2π(t/P + φ)) + σ·N(0,1)` with φ ~ U(0,1). Returns float64 t and float32 f.
- `L57–L103`, `main()` up to the cell loop's end.
  - Device is CUDA when available, else CPU. The CPU path is the per-position Python loop and is slow.
  - **One RNG serves all nine cells**, so each cell's draws depend on cell order.
  - For each cell × star it detrends with **all defaults**: window 0.65 d → W = 469; cval 3; a 2; n_iter 5; static mode.
  - It computes `sigma_out = median(unc[finite])` and `ratio = sigma_out/(noise_ppm·1e-6)`, then records median, mean, std, p25 and p75 per cell.
  - Every cell satisfies the cascade gate (W ≥ 100, and median |det − 1| is at most about 0.8σ, i.e. about 2,400 ppm even at 3,000 ppm noise and allowing for H-UMI's −0.6σ baseline offset (03-3), below the 5,000 ppm gate). So every synthetic star takes cascade pass 2 plus the warm start, and the returned σ is the warm-start Layer-1 σ.
- `L104–L108`: `grand_median` is the median of the nine cell medians.
- `L110–L122`: writes JSON without a `default=` hook, which is fine because there are no NaNs, and prints the wall time.
- `L125–L126`: entry point.

**Output** (`sigma_calibration_test.json`, 2026-04-24 16:15):
- `grand_median_ratio = 0.781808`, and 1/0.781808 = 1.2791.
- Cell medians run from 0.775 (variable, 3,000 ppm) to 0.801 (variable, 500 ppm).
- Within-cell std is 0.0136–0.0170, i.e. about 1.7–2.1 % star-to-star with σ_true known (recomputed as std/mean; verifier-corrected from 0.0138 and 1.8–2.2 %).

**Issues:**

### 11-4 🟠 The only source of the 1.279 constant is a regime no real-data consumer uses
**Verification:** ✅ Verified. The test uses L = 10,000, 2-min cadence and white noise with all-default parameters. At 29.4 min, W = round(0.65·1440/29.4) = 32, and `| 1` makes it 33. `do_cascade` requires W ≥ 100 (`hierarchical.py` L1851), so the Kepler consumers (`ld_detector_validation.py` L136, `sigma_per_star_calibration.py` L85, `sigma_per_star_detection_impact.py` L142) never take the cascade path the constant was derived on. The stored real-data ratio is 0.7688, which gives k = 1.3007. The numerical difference on Kepler is small (1.7 %), which is why this stays at medium: the problem is the constant's provenance and how far it generalises.
- Location: [sigma_calibration_test.py:L30-L43](../benchmarks/sigma_calibration_test.py#L30-L43) and [L82-L83](../benchmarks/sigma_calibration_test.py#L82-L83).
- Evidence: `L = 10000`, `CADENCE_MIN = 2.0`, white `rng.standard_normal`, no gaps, no transits, and `hierarchical_detrend(ft, tt, vt, st, cadence_minutes=CADENCE_MIN)` at the default (cval, a, n_iter).
- Why it matters:
  - Every consumer of 1.279 in this batch (`ld_detector_validation.py` L136, `sigma_per_star_*` L85/L142, `phase3_gls_*` static mode) runs **Kepler 29.4-min data with W = 33 and no cascade**. The constant was derived on the 2-min cascade path (W = 469, warm-start σ).
  - On real Q15 data the matching ratio is 0.769, not 0.782 (`sigma_constant_sweep.json`), so the "optimal" constant is 1.301.
  - The test also cannot see red noise, gaps, or other (cval, a, n_iter) settings. For those, 03-4 shows the constant is wrong: 1.172 at cval = 5, and 1.0 at a = 1.
  - HUMI-NEW-FINDINGS §9.9 presents 0.782 as an empirical property of the estimator ("structural effect of asymmetric IRLS … ~0.3σ"). 03-3 shows the location offset is actually about +0.65σ.
- Fix: replace the constant with κ(cval, a, n_iter), computed analytically or tabulated, as 03-4 recommends. Keep this script as a regression test: assert |median·κ − 1| < 2 % for a small grid of (cadence, W, cval, a), and add an AR(1) cell and a gapped cell.

**Improvements:**
- Use `rng = np.random.default_rng([SEED, cell_index])` so each cell reproduces independently.
- Report the per-cell spread as the estimator's intrinsic noise floor. 11-3 and 11-7 need exactly that number.

**Paper / referee relevance:** H-UMI only. It is useful for R17 as a template: a synthetic-truth calibration is the right way to show that a detection statistic built on a robust σ has unit variance, and the same script with `umi_detrend` would do that for UMI.

---

## `benchmarks/sigma_constant_sweep.py` — 218 lines — untracked

**Role:** It measures median(σ_raw)/σ_MAD on real Q15 stars and asks which scalar multiplier k gives median 1.

**Walkthrough:**
- `L1–L15`, docstring. Its premise is "On real Kepler data the raw ratio is ~0.93, so 1.279 over-corrects" (11-5).
- `L16–L31`, imports and warnings filter.
- `L33–L35`, constants, as in the previous script.
- `L38–L62`, `load_planets`, a verbatim copy.
- `L65–L73`, `load_lc`. It returns **raw** PDCSAP; normalisation happens in `main`.
- `L76–L144`, `main()`.
  - `--n-stars` defaults to 80; the stored JSON used 200.
  - `device = cuda`, hard-coded.
  - Per star: a guarded load, a skip below 500 points, normalisation by `median(f)` (L103–L110, with a comment explaining an earlier spurious-ratio bug), and a default static detrend at `cadence_minutes=29.4`.
  - The out-of-transit mask and σ_MAD are computed as in the previous script. `sigma_raw = median(unc)`.
  - It appends `{kic, sigma_raw, sigma_mad, raw_to_mad}` and prints progress every 20.
- `L146–L154`: prints the distribution (median, mean, p25, p75, std).
- `L156–L178`, the "sweep".
  - Candidates are `[0.6745, 0.8, √(2/π), 1.0, 1.075, 1.127, 1.279, 1.4, 1/median]`, rounded to 4 dp, de-duplicated and sorted. `sqrt2_over_pi :=` is an unused walrus binding.
  - For each k: `reported = raw_ratios·k`, then median, mean, and the fraction in [0.9, 1.1].
  - A "best" marker is printed if |median − 1| < 0.02.
- `L180–L191`: `optimal_k = 1/median`, the effective ratio under 1.279, and the suggestion.
- `L193–L214`: writes JSON including the `per_star` list. It uses the no-op NaN hook.
- `L217–L218`: entry point.

**Output** (`sigma_constant_sweep.json`, 2026-04-25 10:02):
- n = 200 rows, 130 stars.
- raw/MAD: median **0.7688**, mean 0.7617, IQR 0.702–0.810, std 0.0743.
- `optimal_k` = 1.3007. Under 1.279 the median is **0.9833** and 65 % of rows fall in [0.9, 1.1]. At k = 1.3007 the fraction is 67 %; at 1.4 it is 53 %.

**Issues:**

### 11-5 🟡 The docstring's premise is contradicted by the script's own output
**Verification:** ✅ Verified. L6–L7 read "On real Kepler data the raw ratio is ~0.93, so 1.279 over-corrects". The stored `raw_to_mad_distribution.median` is 0.7688 and `current_effective_ratio` is 0.9833. Correction: the guess that 0.93 came from the unnormalised run cannot be right. The L103–L106 comment says that run gave "spurious huge ratios" (raw ~1e6 counts against relative ~1e-4 residuals), not ~0.93. The 0.93 has no traceable source.
- Location: [sigma_constant_sweep.py:L6-L7](../benchmarks/sigma_constant_sweep.py#L6-L7).
- Evidence: the docstring says `On real Kepler data the raw ratio is ~0.93, so 1.279 over-corrects.` The stored result is a median of 0.769, and 1.279 gives 0.983, a 1.7 % *under*-correction.
- Why it matters: anyone who reads the header will draw the opposite conclusion. No stored output reproduces the 0.93. It cannot come from the earlier unnormalised run either, because the L103–L106 comment says that run produced "spurious huge ratios".
- Fix: rewrite the docstring with the stored numbers, or delete the script. `sigma_per_star_calibration.py` recomputes the same static column (11-7 improvements).

### 11-6 🟡 The "kernel constant sweep" is a scalar rescaling of one vector
**Verification:** ✅ Verified. L167–L171 compute `reported = raw_ratios * k`, and there is no detrend inside the loop. The stored `sweep[].median_ratio` equals k × 0.76882 for all nine candidates. `sqrt2_over_pi` (L160) is never read.
- Location: [sigma_constant_sweep.py:L156-L178](../benchmarks/sigma_constant_sweep.py#L156-L178).
- Evidence: `reported = raw_ratios * k; med = float(np.median(reported))`. No detrend is re-run for any k.
- Why it matters: `median_ratio` equals k × 0.7688 by algebra, so eight of the nine table rows carry no information. The only non-trivial quantity is `frac_in_band`, and it is maximised near 1/median anyway. The docstring's "hypothetical kernel constants" suggests a kernel experiment that never ran.
- Fix: keep one line (`optimal_k = 1/median`) and one histogram of `raw_to_mad`.

**Improvements:** Merge this script with `sigma_per_star_calibration.py`. They share the loader, the reference and the static column.

**Paper / referee relevance:** H-UMI only. The per-star `sigma_mad` column (130 stars) is a ready-made per-cadence noise proxy that could be joined with `koi_kepmag` for R6/R7/R18-style stratification.

---

## `benchmarks/sigma_per_star_calibration.py` — 199 lines — untracked

**Role:** It is meant to validate `sigma_calibration_mode="per_star"` by comparing the per-star spread of σ/σ_MAD under static and per-star calibration. The Phase-2 target is under 5 % spread.

**Walkthrough:**
- `L1–L8`, docstring. It compares static 1.279 with per-star on 200 Q15 stars, with the target of reducing "11 % spread to < 5 %".
- `L10–L25`, imports and warnings.
- `L27–L29`, constants.
- `L32–L56`, `load_planets`, a copy.
- `L59–L70`, `load_lc`, normalised.
- `L73–L143`, `main()`.
  - `--n-stars` defaults to 200 and `STATIC_CAL = 1.279`.
  - Per star it runs **two full detrends**, static and `sigma_calibration_mode="per_star"`. Per-star mode is a post-pass on `uncertainty` only (`hierarchical.py` L1931–L1934), so both detrended arrays are identical.
  - The reference σ_MAD comes from the static `det`, with the out-of-transit mask as above.
  - `ratio_static = median(u_s)·1.279/σ_MAD` and `ratio_per_star = median(u_p)/σ_MAD`.
  - Each row stores `{kic, sigma_mad, u_static_calibrated, u_per_star, ratio_static, ratio_per_star}`.
- The callee post-pass (`hierarchical.py` L1362–L1413) works per star:
  - eligible cadences are `valid & finite(detrended) & ~transit_flags`;
  - it needs ≥ 100 eligible points and ≥ 100 finite u > 0;
  - `sigma_mad = 1.4826·median(|d − median(d)|)` on the eligible cadences;
  - `k = sigma_mad/median(u)`, applied only if 0 < k ≤ 100, as `unc·k`.
- `L145–L168`: prints median, mean, std, spread, IQR and the fraction in [0.9, 1.1] for each mode.
- `L170–L195`: writes JSON. `L198–L199`: entry point.

**Output** (`sigma_per_star_calibration.json`, 2026-04-25 10:33): n = 200 (130 stars).

| Mode | Median | Spread | In [0.9, 1.1] |
|---|---|---|---|
| Static | 0.9825 | 9.76 % | 64.5 % |
| Per-star | 1.0047 | 1.78 % | 99.5 % |

- Per-star range is 0.960–1.118 (recomputed).
- On unique stars: static 0.994 / 9.5 %, per-star 1.007 / 2.0 %.
- The static column matches `sigma_constant_sweep.json` × 1.279 row for row (same KIC order), but only to within 0.3 %, not to all digits. 165 of 200 rows agree to 1e-6; the other 35 differ by up to 0.29 % in `u_static` (20 rows also differ in `sigma_mad`). That is run-to-run nondeterminism (11-27), so the medians are 0.9825 here against 0.9833 in the sweep (verifier recomputation). For KIC 3342970, `u_static_calibrated = 5.2373e-4 = 4.0948e-4 × 1.279` exactly.

**Issues:**

### 11-7 🔴 The per-star "validation" is circular: σ is set to the MAD of the detrended flux and then compared with the MAD of the detrended flux
**Verification:** ✅ Verified. `_per_star_sigma_calibration` (`hierarchical.py` L1393–L1412) sets `k = 1.4826·MAD(detrended[valid & finite & ~flags]) / median(u)`, and its docstring (L1376) says "eliminating per-star spread by construction". The script's reference (L107–L121) is 1.4826·MAD of the same detrended array (static run, identical up to nondeterminism) over catalog out-of-transit cadences. The only differences are the Layer-2 flags against the catalog T14 mask, the d/median normalisation (≈ 1), and the median of u over all points against eligible points. The 1.78 % spread therefore measures agreement between two nearly identical MADs. High stands because §9.11 of the docs presents it as a validated 5.4× improvement.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/11-7.py` (CPU H-UMI with TORCHFLAT_NO_KERNEL=1 on the first 25 unique stored Q15 KICs, using the script's own ratio construction with a random-epoch out-of-transit mask because epochs are not stored; output in `audit/_recheck/11-7.out.txt`); the static and per-star detrended arrays are identical for all 25 stars, and the per-star ratio comes out at 0.997 median with 2.29 % spread. Feeding `_per_star_sigma_calibration` a meaningless σ (static σ × a random per-star 10^U(−1,1) × per-cadence lognormal(0,1)) gives 0.999 with 1.91 % spread, so the "validation" passes just as well for garbage σ. A held-out check (k from even cadences, MAD on odd) gives 6.3 % spread. 🔴 is proportionate as an invalid "validated" claim, but the claim lives only in HUMI-NEW-FINDINGS (item 15, §9.11), not in `paper/preprint.tex`.
- Location: [sigma_per_star_calibration.py:L107-L131](../benchmarks/sigma_per_star_calibration.py#L107-L131), with the callee at [hierarchical.py:L1402-L1412](../torchflat/hierarchical.py#L1402-L1412).
- Evidence:
  - Calibration: `sigma_mad = 1.4826 * (d - d_med).abs().median(); k = (sigma_mad / u_med).item(); out[b] = uncertainty[b] * k`, over the not-flagged detrended cadences.
  - "Validation": `sigma_mad = 1.4826 * float(np.median(np.abs(d_v[out_tr] - np.median(d_v[out_tr])))); ratio_per_star = u_p_med / sigma_mad`, over the not-in-catalog-transit detrended cadences of the *same* array.
  - The callee's own docstring says it is "eliminating per-star spread **by construction**".
- Why it matters:
  - HUMI-NEW-FINDINGS §9.11 reports "spread reduced from 9.8 % to 1.8 % (5.4× improvement)" and "99.5 % of stars … within ±10 %" as a validated result. What the 1.8 % measures is the difference between two MAD estimates over nearly the same cadences.
  - It sits *below* the independent-estimator noise floor. `u_med` alone scatters by about 2 % even with σ_true known (11-4 output), and a 4,000-point MAD adds about 1.8 %. Two independent estimates could not agree to 1.8 %; these two agree only because they share the data.
  - Nothing here shows that the per-star σ is closer to the *true* per-cadence noise, or that detection statistics built on it have unit variance.
- Fix: validate against something independent.
  1. Run `sigma_calibration_test.py` with `sigma_calibration_mode="per_star"` and compare with σ_true.
  2. On real data, split the cadences: calibrate on even cadences and evaluate the MAD on odd ones.
  3. Better still, inject at random epochs and check that (depth_hat − depth)/σ_depth has unit variance.

  Until then, describe per-star mode as "normalises σ to the empirical MAD", which is true by definition, and not as a calibration result.

**Improvements:**
- Drop the second `hierarchical_detrend` call. Call `_per_star_sigma_calibration(det_s, unc_s, vt, None)` on the first result, or compute `k` inline. That halves GPU time.
- Delete `sigma_constant_sweep.py`, since its content is this script's static column.

**Paper / referee relevance:** H-UMI only. It bears on R17 because it shows what a unit-variance normalisation does *not* prove: equality of two MADs is not a check of the detection statistic's null variance. A UMI revision should validate the statistic on null or injection runs instead.

---

## `benchmarks/sigma_per_star_detection_impact.py` — 254 lines — untracked

**Role:** It evaluates whether per-star σ changes (a) a weighted box "LRT", (b) the LD matched-filter statistic and (c) the WLS LD-template depth, all at the **catalog ephemeris**, on 100 Q15 planets.

**Walkthrough:**
- `L1–L13`, docstring. It lists three expected benefits: comparability of LRT thresholds across stars, lower per-planet variance of statistics, and "possibly" more detections at a fixed false-alarm rate.
- `L15–L34`: imports, including the module-level `ld_matched_filter`, `wls_depth_fit` and `hierarchical_detrend`.
- `L36–L39`: constants, with `LD = (0.4, 0.2)`.
- `L42–L67`: `load_planets` adds `koi_depth` [ppm].
- `L70–L81`: `load_lc`, normalised.
- `L84–L114`, `weighted_lrt_at_period(t, det, sigma, period, t0, dur_h)`.
  - Filters to finite values with σ > 0, then divides `det` and `sigma` by the nanmedian of `det`.
  - In-transit is the box |phase| < T14/(2P). It needs ≥ 3 in-transit and ≥ 50 out-of-transit points.
  - `med_out` is the unweighted median out-of-transit. The L103 replacement of non-positive σ is redundant after the L86 filter.
  - Weights are w = 1/σ², and the return value is `Σ w(med_out − f) / √Σw`. That is the SNR of the inverse-variance-weighted in-transit depth, not a likelihood ratio.
- `L117–L178`, `main()`.
  - `--n-planets` defaults to 100.
  - Per planet it runs two detrends, static and per_star; `det_p` is unused (11-9).
  - `u_static = unc·1.279` and `u_per_star = unc_p`.
  - `depth_ref = max(1e-3, koi_depth·1e-6)` is the LD template depth; the statistic is amplitude-invariant, so this only changes the template shape through rp.
  - It computes the weighted statistic twice (on `det_np`, which the function normalises itself), the LD statistic twice on `det_norm`, and the WLS depth twice.
- `L180–L207`.
  - `THR = 7.1` and the nested `det_count` applies it; the nested `med_finite` (L197–L199) takes the median of the non-None values.
  - L194–L196 is a comment about a "false-alarm-matched threshold (median ratio with MES baseline)" that is never computed.
  - It prints the median statistics.
- `L209–L225`: absolute relative WLS depth error against `koi_depth`. `box_errs` is initialised and never used.
- `L227–L250`: writes JSON with `summary` and `per_planet`. `L253–L254`: entry point.

**Output** (`sigma_per_star_detection_impact.json`, 2026-04-25 10:34): 100 rows (61 stars).
- Weighted statistic ≥ 7.1: 47 static, 47 per-star.
- LD statistic ≥ 7.1: 48 and 48.
- Medians: 8.09 and 8.26 (weighted); 6.86 and 6.21 (LD).
- WLS median |error|: 21.0617 % and 21.0619 %.
- Recomputed:
  - per-planet |WLS_static − WLS_per_star| ≤ 1.06 ppm;
  - per-star/static statistic ratio has a median of 0.949 (range 0.72–1.20), which is simply 1.279/k;
  - signed WLS error median −19.2 %;
  - koi_depth ranges from 69 to 30,222 ppm (median 613), with 69 of 100 rows below 1,000 ppm.

**Issues:**

### 11-8 🟠 The experiment cannot show an effect: WLS depth is scale-invariant, the statistics are only rescaled, and there are no null runs
**Verification:** ✅ Verified. `wls_depth_fit`'s α̂ = Σ(sh·y/σ²)/Σ(sh²/σ²) is invariant under σ → kσ, and both `weighted_lrt_at_period` (L110–L114) and `ld_matched_filter` scale as 1/σ. Recomputed: the per-star/static ratio has a median of 0.949 (weighted) and 0.946 (LD), and the two ratios agree per planet to 1.6e-5, as a common 1.279/k requires. The maximum |ΔWLS| is 1.064 ppm, and no null statistic is computed anywhere. Both doc quotes exist: `HUMI-NEW-FINDINGS.md` L1077 "Cross-star comparability" and L1199–L1200 "the constant scaling factor cancels", against L886–L890 "LRT values are ~0.67× smaller … drop from 76 to 44".
- Location: [sigma_per_star_detection_impact.py:L149-L162](../benchmarks/sigma_per_star_detection_impact.py#L149-L162) and [L183-L207](../benchmarks/sigma_per_star_detection_impact.py#L183-L207).
- Evidence: per-star mode multiplies each star's σ by one constant k, so:
  - `alpha_hat = Σ(sh·(f−1)/σ²)/Σ(sh²/σ²)` is invariant (stored WLS difference ≤ 1.06 ppm);
  - both SNR statistics scale by exactly 1.279/k.

  The docstring's goals ("Improve cross-star comparability of LRT thresholds", "detection counts at fixed false-alarm rate") need a null distribution, and the script computes none. The comment at L194–L196 admits that the false-alarm-matched threshold is missing.
- Why it matters:
  - HUMI-NEW-FINDINGS §9.11 lists "Cross-star comparability: LRT thresholds now correspond to the same false-alarm rate on every star" as an "actual benefit". Nothing measured it.
  - §9.12 later says the detection statistics are unaffected because "the constant scaling factor cancels". That contradicts §9.9 ("LRT values are ~0.67× smaller … detections drop from 76 to 44"). The statistics scale as 1/σ; only the WLS *depth* cancels.
- Fix: evaluate each statistic on null data (cyclic time-shift or phase-scrambled epochs, or out-of-transit windows at random ephemerides) and report the per-star null mean and std under both calibrations. Unit null variance per star is the claim to test. Drop the WLS comparison, which is invariant by algebra.

### 11-9 🟡 Dead computations and comments
**Verification:** ✅ Verified. `det_p` (L139) is never read, because L141 uses `det_s`. The L194–L196 comment is followed only by the plain medians (L197–L207). `box_errs = []` (L210) is never appended to or read.
- Location: [sigma_per_star_detection_impact.py:L139-L140](../benchmarks/sigma_per_star_detection_impact.py#L139-L140), [L194-L196](../benchmarks/sigma_per_star_detection_impact.py#L194-L196) and [L210](../benchmarks/sigma_per_star_detection_impact.py#L210).
- Evidence: `det_p, _, unc_p = hierarchical_detrend(...)`, where `det_p` is never used; `# False-alarm-matched threshold (median ratio with MES baseline)`, followed by no such computation; `box_errs = []`, never filled.
- Fix: delete them. The second detrend can be replaced by the post-pass alone, which halves GPU time.

**Improvements:** Rename `weighted_lrt_at_period` to `weighted_box_snr`, since it is not a likelihood ratio. Use the out-of-transit *weighted* mean as the baseline so the estimator is consistent.

**Paper / referee relevance:** Every "detection" count here is at the known ephemeris, which is not the blind detection R1/R2 ask for. The 69 % of rows below 1,000 ppm make this cohort a reasonable source of shallow real planets for an R2 test if it is de-duplicated and run blind.

---

## `benchmarks/shape_aware_validation.py` — 337 lines — untracked

**Role:** The Tier-4a harness. It runs H-UMI baseline, shape-aware "A" (flag-modulated asymmetry) and "B" (duration-modulated asymmetry) on 100 Q15 planets. It scores each with box MES at the catalog ephemeris, blind TLS SDE, and box depth error against koi_depth, then prints a PROCEED/DROP verdict. `autocorr_penalty_validation.py` reuses it.

**Walkthrough:**
- `L1–L16`, docstring. The four metrics are TLS SDE (≥ 7 with the period within 1 %), MES ≥ 7.1, depth error, and σ median as a "sanity check".
- `L18–L37`: imports; global warnings ignore; `NUMEXPR_MAX_THREADS = 2`.
- `L39–L42`: constants. `RESULTS_DIR.mkdir` runs at import time.
- `L44–L48`, `VARIANTS`: `baseline {shape_aware: None}`, `A_flag {"A"}` and `B_dur {"B"}`. The callee defaults give:
  - A: flagged cadences get asymmetry 1.0.
  - B: `short_threshold = max(3, W//10) = 3` at W = 33; below-trend runs of 1–2 cadences (≤ about 1 h) get 1.0, and runs of 3 or more cadences (≥ about 1.5 h, i.e. essentially every transit) get 2.5. Both mappings run the opposite way to their stated intent (11-14).
- `L49–L51`: `MES_THRESHOLD = 7.1`, `SDE_THRESHOLD = 7.0`, `PERIOD_TOL = 0.01`.
- `L54–L79`, `load_planets(max_n)`. It includes `koi_depth`. Unlike the siblings it does not `lstrip("0")` the kepid; this works because `kepid` has no leading zeros.
- `L82–L90`, `load_lc`. It returns **raw, unnormalised** PDCSAP flux in e⁻/s (11-12).
- `L93–L104`, `detrend_variant(t, f, kw)`. Builds CUDA tensors (all valid, one segment), calls `hierarchical_detrend(..., cadence_minutes=29.4, **kw)`, and returns `det[0]` and `unc[0]` as numpy.
- `L107–L135`, `compute_mes`. Normalises by the nanmedian, then:
  - box in/out of T14;
  - `depth = median(out) − median(in)`;
  - `σ = 1.4826·MAD(out)`;
  - `MES = depth·√N_in/σ`.

  It needs ≥ 3 in-transit and ≥ 50 out-of-transit points, and returns a dict with a `depth_expected_ppm` placeholder.
- `L138–L162`, `_tls_worker`. Loads the `.npy` pair, keeps finite values, needs ≥ 500 points, normalises by the median, and runs TLS on `period_min = 0.5` to `period_max = max(20, 1.5·P_pub)` with `use_threads = 1`, stdout suppressed and no `dy`. Returns SDE and period, or an error string. `import contextlib` is repeated locally.
- `L165–L229`, `main()` stage 1.
  - Arguments: `--n-planets 100`, `--n-tls-workers 8`, `--skip-tls`.
  - Warm-up uses `planets[0]`, which raises IndexError if the API returns nothing.
  - **Wipes** `results/tier4a_tmp/*.npy`.
  - Per planet: save `t_{kic}.npy`. For each variant: detrend, compute MES, store `{v}_mes`, `{v}_depth_ppm` and `{v}_sigma_med` (median unc in e⁻/s), save `det_{v}_{kic}.npy`, and queue a TLS job with pid `f"{v}::{kic}"` (11-11).
- `L231–L243`, stage 2: a `spawn` pool with `imap_unordered(chunksize=2)`.
- `L245–L257`, merge. `sde_match = SDE ≥ 7 and |P_TLS − P_pub|/P_pub < 1 %`, with no alias acceptance.
- `L259–L279`, summary per variant. MES and SDE percentages use `len(per_planet)` as the denominator, including 11 planets with no MES (too few in-transit points in Q15). It also reports the median MES and the median |depth error|.
- `L281–L294`: writes `tier4a_shape_aware.json` with the no-op NaN hook.
- `L296–L302`: **deletes** the TLS inputs and the temp dir.
- `L304–L315`: prints the table.
- `L317–L331`, the decision gate. PROCEED if ΔSDE ≥ max(1, 0.04·base) and ΔMES > −3; "DROP — regression" if ΔMES < −3; else "DROP — no gain" (11-13).
- `L333–L337`: wall time and entry point.

**Output** (`tier4a_shape_aware.json`, 2026-04-24 18:22): 100 rows (61 stars). Recomputed:
- 38 of the 89 rows that have a MES differ between A_flag and baseline in MES, 24 of 89 in depth, 58 of 89 in σ-median, and **all 100 in SDE**, though only 1 of 100 in TLS period. That leaves 36 of 89 rows identical in MES, depth and σ, while HUMI-NEW-FINDINGS §9.6 claims "bit-identical … on 66 of 100" (verifier-corrected from "38 of 100 … 58").
- Signed baseline depth error median −12.2 %.
- `*_sigma_med` spans 2.67–219 (e⁻/s).

| Variant | MES ≥ 7.1 | Median MES | SDE match | Median \|depth err\| |
|---|---|---|---|---|
| baseline | 41 | 5.88 | 21 | 16.70 % |
| A_flag | 41 | 5.88 | 21 | 16.70 % |
| B_dur | 38 | 6.09 | 19 | 16.18 % |

**Issues:**

### 11-10 🟠 Variant A is a structural no-op, so "A = baseline" measures only an implementation switch
**Verification:** ✅ Verified. A's `where(transit_flags, 1.0, asymmetry)` (L1802–L1807) is read only at the window centre (L461, L469: `a.unsqueeze(-1)` broadcasts one value across the window). At flagged centres, `layer1_informed` zeroes `local_corr` (L1345–L1346). `_refine_uncertainty_with_flags` then overwrites σ there (L1651 `has_flag_nbr` includes the centre, L1668), except in degenerate windows (< 3 upper residuals, L1664–L1665). There is no cascade at W = 33, and non-flagged centres use a = 2.0 in both runs. All differences therefore come from `layer1_local` routing to `_layer1_local_torch_per_point_asymmetry` (L263–L267): a sort-based lower median, a `flux` degenerate fallback, and a different summation order. The GPU kernel is used for the baseline.
- Location: [shape_aware_validation.py:L44-L48](../benchmarks/shape_aware_validation.py#L44-L48). The mechanism is at [hierarchical.py:L1802-L1807](../torchflat/hierarchical.py#L1802-L1807), [L1345-L1346](../torchflat/hierarchical.py#L1345-L1346), [L469](../torchflat/hierarchical.py#L469) and [L1668](../torchflat/hierarchical.py#L1668).
- Evidence:
  - A sets `asymmetry_per_point = where(transit_flags, 1.0, asymmetry)`.
  - The per-point path reads the asymmetry at the **window centre**: `u_abs = torch.where(u < 0, -u * a.unsqueeze(-1), u)`, where `a` is `[B, L]`.
  - At exactly those flagged centres, `layer1_informed` does `local_corr = torch.where(transit_flags, zeros, local_corr)`.
  - `_refine_uncertainty_with_flags` then replaces σ at every flagged position (`has_flag_nbr & valid_mask`), because a flagged point's window contains itself.
  - Non-flagged centres keep the scalar default. In exact arithmetic, A's treatment therefore changes neither `trend` nor `uncertainty`, apart from windows with fewer than 3 upward residuals.
  - The stored differences (38/100 MES, 100/100 SDE) come from routing Layer 1 to `_layer1_local_torch_per_point_asymmetry`, which uses a lower median, a different degenerate fallback and a different summation order (03-12, 03-13).
- Why it matters: HUMI-NEW-FINDINGS §9.6 records shape-aware A as a tested and failed idea ("DROP — no gain"). It was never tested. The option cannot act on the cadences it targets, because the transit protection that zeroes `local_corr` already covers them. Readers will think "reduce asymmetry at flagged dips" has been ruled out empirically.
- Fix: either delete the option (03-12 recommends this), or apply the per-point asymmetry to the window *members* (a `[B, L, W]` gather of `a` over the window) and correct its direction (11-14). Run the baseline through the same torch path so the comparison isolates the treatment.

### 11-11 🟠 TLS job IDs collide for multi-planet hosts; siblings share one arbitrary TLS result
**Verification:** ✅ Verified. The pid is `f"{vname}::{pl['id']}"` (L223) with `id` = KIC, and `det_{vname}_{kic}.npy` (L220) is also shared. `tls_results[r["pid"]] = r` (L239) keeps whichever result `imap_unordered` returns last, and the merge (L246–L257) applies it to every sibling. `per_max = max(20, 1.5·P)` differs only when P > 13.33 d. KIC 3832474 shows `baseline_sde` = 1.0480824921 on all 3 rows of `tier4b_autocorr.json`.
- Location: [shape_aware_validation.py:L223-L224](../benchmarks/shape_aware_validation.py#L223-L224) and [L248-L257](../benchmarks/shape_aware_validation.py#L248-L257).
- Evidence: `tls_jobs.append((f"{vname}::{pl['id']}", pl["period"], ...))` and `tls_results[r["pid"]] = r`. `pl['id']` is the KIC, so a host with k planets queues k identical searches, which differ only in `period_max = max(20, 1.5·P_pub)`. Whichever finishes **last** under `imap_unordered` is stored and applied to every sibling. In `tier4b_autocorr.json`, KIC 3832474 appears 3× with an identical `baseline_sde` of 1.04808.
- Why it matters: this wastes (k − 1)/k of the TLS time on those hosts. For a sibling with P_pub > 13.3 d, the result depends on scheduling, because the grid it gets may be a shorter sibling's. The same defect is 10-28 in the Tier-1/2 scripts.
- Fix: run TLS once per (variant, KIC) with `period_max = max(20, 1.5·max(P_pub of siblings))`, then score each planet against that result. Report "any sibling recovered" separately.

### 11-12 🟡 Raw PDCSAP flux is detrended here while the other Kepler scripts normalise it, so `*_sigma_med` is in e⁻/s
**Verification:** ✅ Verified. `load_lc` returns `t[v], f[v]` (L90) with no division, `detrend_variant` passes it through unchanged (L97), and the stored `baseline_sigma_med` spans 2.667–219.4. The other seven Kepler loaders all normalise. That covers `sigma_constant_sweep.py`, which does it in `main` at L107–L110.
- Location: [shape_aware_validation.py:L82-L90](../benchmarks/shape_aware_validation.py#L82-L90) and [L218](../benchmarks/shape_aware_validation.py#L218).
- Evidence: `return t[v], f[v]` has no `/median`, and `row[f"{vname}_sigma_med"] = float(np.median(unc[np.isfinite(unc)]))`. The stored values run from 2.67 to 219.
- Why it matters: the docstring calls σ-median a "sanity check", but in raw units it cannot be compared across stars, or with any other script's σ (03-5). H-UMI's degenerate-window sentinel `_LARGE_UNCERTAINTY = 1.0` is "large" only for normalised flux (03-6). Detrended flux, MES and depth are scale-invariant, so they are unaffected.
- Fix: normalise in `load_lc` as the seven other Kepler loaders do, or store `sigma_med / median(f)`.

### 11-13 🟡 The PROCEED/DROP gate treats a one-planet change as a decision
**Verification:** ✅ Verified. With base_sde = 21, `max(1, 0.04·21) = max(1, 0.84) = 1` (L327), so ΔSDE = +1 passes. √(100·0.21·0.79) = 4.07. No paired test is computed.
- Location: [shape_aware_validation.py:L326-L330](../benchmarks/shape_aware_validation.py#L326-L330).
- Evidence: `"PROCEED" if delta_sde >= max(1, 0.04 * base_sde) and delta_mes > -3`. With base_sde = 21, a single extra match out of 100 rows (61 stars) passes.
- Why it matters: the binomial standard deviation of 21/100 is about 4. Only a paired test on discordant planets (McNemar) can separate a real effect from noise, and run-to-run nondeterminism alone moves SDE values (11-27).
- Fix: report discordant counts and an exact McNemar p-value, and gate on it.

### 11-14 🟠 Both Tier-4a variants apply the asymmetry in the opposite direction to their stated intent, and B classifies every Kepler transit as "variability"
**Verification:** ✅ Verified. In L469, `u_abs = -u·a` for u < 0, so a larger `a` pushes dip points past the bisquare cutoff sooner and keeps the trend off the dip. That is the protective direction. The docstrings (L1549–L1552, L1796–L1800, script L5–L8) assign a = 1 to "preserve" and 2.5 to "suppress", which is backwards. `short_threshold = max(3, W // 10) = max(3, 3) = 3` at W = 33 (L1813), and L1594–L1595 give runs ≥ 3 cadences (≥ 88 min) `asymmetry_long` = 2.5.
- Location: [shape_aware_validation.py:L5-L8](../benchmarks/shape_aware_validation.py#L5-L8). The callee is at [hierarchical.py:L1549-L1552](../torchflat/hierarchical.py#L1549-L1552), [L1796-L1817](../torchflat/hierarchical.py#L1796-L1817) and [L469](../torchflat/hierarchical.py#L469).
- Evidence:
  - Stated intent. This script's docstring says "asymmetry=1 at Layer-2-flagged cadences" and "short below-trend runs get asymmetry=1, long runs get asymmetry=2.5". The callee says: "`asymmetry_short` if its run length < short_threshold (box-shaped / transit-like → preserve)", "`asymmetry_long` otherwise (smooth dip / variability → suppress)", and "flagged cadences get reduced asymmetry (preserve transit-like dips)".
  - Mechanics. The IRLS step is `u_abs = torch.where(u < 0, -u * a.unsqueeze(-1), u)`, followed by bisquare weights. A larger `a` inflates downward residuals, so dip points get *less* weight and the trend does *not* follow the dip. That is what preserves a transit. So a = 1 *removes* dip protection where the docs say it "preserves", and a = 2.5 *adds* protection to the long dips the docs want "suppressed".
  - Threshold. `short_threshold = max(3, W // 10)` is 3 cadences at W = 33 (29.4 min). Every Kepler transit longer than about 1.5 h is therefore a "long run" and gets 2.5, and only 1–2-cadence dips count as "transit-like".
- Why it matters: B as run means "extra protection for every dip of ≥ 3 cadences, transits and stellar variability alike; symmetric treatment for 1–2-cadence dips". The stored pattern fits that reading:
  - median depth error improves from 16.70 % to 16.18 %;
  - MES detections fall from 41 to 38 and SDE matches from 21 to 19, as more residual variability dips survive.

  HUMI-NEW-FINDINGS §9.6 records "shape-aware asymmetry" as a negative result for the stated idea, which was never tested. A is additionally a no-op (11-10).
- Fix: delete the option (03-12). If it is kept, reverse the mapping: raise the asymmetry on transit-length dips and lower it on long variability dips. Set the threshold from the transit durations of interest in hours rather than from `W // 10`, and correct the docstrings.

**Improvements:**
- Add `--variants` (a JSON string) and `--out` arguments. That removes the need for the monkey-patching wrapper (11-15).
- Use a per-run temp dir (`tempfile.mkdtemp(dir=RESULTS_DIR)`) instead of the shared `tier4a_tmp`.
- Keep the detrended arrays, or at least the TLS outputs, so results can be re-scored without a GPU.

**Paper / referee relevance:** This is H-UMI only. It is also the one place in the batch where a blind TLS search is run on real planets, although only for H-UMI variants, with no UMI and no biweight. The TLS pool and scoring code could host a UMI-vs-biweight blind comparison for R1/R2.

---

## `benchmarks/autocorr_penalty_validation.py` — 46 lines — untracked

**Role:** A thin Tier-4b wrapper. It swaps `shape_aware_validation.VARIANTS` for baseline, AR(1) whitening and Savitzky–Golay residual subtraction, runs the Tier-4a harness, and renames its output.

**Walkthrough:**
- `L1–L10`, docstring: three variants on 100 Q15 planets, output `tier4b_autocorr.json`.
- `L13–L18`: puts `benchmarks/` on `sys.path` and imports `shape_aware_validation as sv`. The import itself creates `results/`.
- `L20–L25`: `sv.VARIANTS` is overridden.
  - `baseline {}`.
  - `A_whiten {"autocorr_whiten": "A"}`, with default threshold |ρ₁| > 0.1. The callee (`hierarchical.py` L1416–L1467) computes ρ₁ from `detrended − 1`, clamps it to ±0.95, and sets `d' = 1 + (r_i − ρ r_{i−1})`.
  - `B_savgol {"autocorr_whiten": "B", window 51, polyorder 2}`. 51 × 29.4 min ≈ 25 h. The callee (L1470–L1529) subtracts `savgol(residual)` when |ρ₁| > 0.1.
- `L28–L42`, `_patched_main()`. Wraps `sv.main`. After it runs, it renames `tier4a_shape_aware.json` to `tier4b_autocorr.json`, deleting any existing destination first.
- `L45–L46`: entry point.

**Output** (`tier4b_autocorr.json`, 2026-04-24 18:19): 100 rows.

| Variant | MES ≥ 7.1 | Median MES | SDE match | Median \|depth err\| |
|---|---|---|---|---|
| baseline | 41 | 5.88 | 21 | 16.70 % |
| A_whiten | 19 | 4.22 | 15 | 53.3 % |
| B_savgol | 29 | 4.46 | 23 | 32.5 % |

**Issues:**

### 11-15 🟠 The output is handed off by renaming the Tier-4a file, and both scripts wipe the same temp directory
**Verification:** ✅ Verified as a code hazard. `wrapped()` calls `sv.main()`, which writes `tier4a_shape_aware.json` (L290), and then renames it over `tier4b_autocorr.json` (L35–L40). Both runs wipe and clean `tier4a_tmp` (L186–L189, L296–L302), and L174 prints "Tier 4a" in both. Correction: the stored outputs show **no** sign of an actual collision (0 missing or None SDE values in any variant of either file). The 3-minute gap between `generated` stamps does not prove the runs overlapped, since a sequential 4b→4a run is possible if TLS is fast.
- Location: [autocorr_penalty_validation.py:L33-L40](../benchmarks/autocorr_penalty_validation.py#L33-L40), together with [shape_aware_validation.py:L186-L189](../benchmarks/shape_aware_validation.py#L186-L189) and [L296-L302](../benchmarks/shape_aware_validation.py#L296-L302).
- Evidence: `orig()` writes `tier4a_shape_aware.json`, then `src.rename(dst)`. Both scripts begin with `for old in cache_dir.glob("*.npy"): old.unlink()` on `results/tier4a_tmp` and end with the same cleanup. The detrended arrays are keyed only by `det_{vname}_{kic}.npy`, and `baseline` is a name the two runs share.
- Why it matters:
  - Running Tier 4b after Tier 4a **destroys the Tier-4a result**: it is overwritten, then moved away.
  - Running the two concurrently lets either one delete, or overwrite, the other's TLS inputs mid-run. The stored `generated` stamps are 18:19:05 (4b) and 18:22:18 (4a), so the runs *finished* 3 minutes apart. Neither file contains a TLS error or a missing SDE, so there is no evidence that this particular pair collided.
  - The header printed by the Tier-4b run still says "Tier 4a".
- Fix: add `--out` and `--variants` to the harness (see the `shape_aware_validation.py` improvements) and use a per-run temp dir. Then delete the wrapper.

### 11-16 🟠 The whitening variants are scored with unwhitened box metrics, so their negative result is largely built in
**Verification:** ✅ Verified. `_autocorr_ar1_whiten` (L1454–L1466) maps a box of depth δ to −δ on the first in-transit cadence, −δ(1−ρ) for the rest, and +ρδ after egress. `compute_mes` and the depth score (L107–L135, L265–L269) use an unwhitened box against `koi_depth`. For AR(1) noise the whitened MES/raw MES ≈ √((1−ρ)/(1+ρ)), which equals the honest SNR of a long box in red noise. §9.7 of the docs describes the (1−ρ) attenuation but reads it as a failure. 51 × 29.4 min = 24.99 h.
- Location: [autocorr_penalty_validation.py:L21-L25](../benchmarks/autocorr_penalty_validation.py#L21-L25). The scoring is in [shape_aware_validation.py:L107-L135](../benchmarks/shape_aware_validation.py#L107-L135) and [L265-L269](../benchmarks/shape_aware_validation.py#L265-L269).
- Evidence: after AR(1) prewhitening, a box transit of depth δ becomes a plateau of δ(1 − ρ) with a +ρδ spike after egress. The harness still measures `median(out) − median(in)` against `koi_depth`, and MES with an unwhitened box. The Savitzky–Golay variant subtracts a 25-hour quadratic smooth of the residual, which partly follows a 3–10 h dip.
- Why it matters:
  - Much of the 53 % "depth error" is the expected (1 − ρ) scaling of the whitened plateau, not a failure to preserve the transit.
  - The baseline's white-noise MES is *inflated* when residuals are red, so a drop in MES after whitening can mean the statistic became honest.
  - HUMI-NEW-FINDINGS §9.7 records Tier 4b as "NEGATIVE (MES −54 %)". A like-for-like test would whiten the template too, i.e. use a matched filter on the prewhitened series, and compare detections at a matched false-alarm rate.
- Fix: score whitening by (a) the depth of a *whitened template* fitted to the whitened data, and (b) blind-search recall at a fixed null false-alarm rate. Otherwise label the result as "not evaluated on a comparable metric".

**Improvements:** Delete this file once the harness takes arguments. Its 46 lines exist only to patch a module global.

**Paper / referee relevance:** It bears on R17 indirectly. It is the only experiment in the repo that touches correlated residual noise, and it shows that the H-UMI residuals often have |ρ₁| > 0.1 at 29.4 min. A UMI paper that argues its statistic is unit-variance would need this lag-1 information, measured on UMI residuals.

---

## `benchmarks/ld_detector_validation.py` — 214 lines — untracked

**Role:** The Phase-1 validation of `torchflat/ld_detector.py` and `depth_estimator.py`. On 100 Q15 planets it compares box MES with the LD matched-filter statistic (catalog ephemeris) and box depth with the WLS LD-template depth, both against `koi_depth`.

**Walkthrough:**
- `L1–L9`, docstring: three estimators and the output `ld_detector.json`.
- `L10–L29`: imports and warnings.
- `L31–L35`: constants, including `MES_THRESHOLD = 7.1` and `LD = (0.4, 0.2)`.
- `L38–L63`: `load_planets`, the same copy with `koi_depth` added.
- `L66–L77`: `load_lc`, normalised.
- `L80–L98`, `main()` warm-up. It detrends `planets[0]` once, and raises IndexError on an empty list.
- `L100–L167`, the per-planet loop.
  - Default static H-UMI at 29.4 min.
  - Box MES as in `compute_mes`; planets with fewer than 3 in-transit points are skipped silently, 11 of 100.
  - `sigma_for_ld = unc·1.279` (L136). This is not divided by `d_med`, while `det_norm` is, but d_med ≈ 1.
  - `depth_ref = koi_depth`, falling back to 1e-3.
  - `ld_matched_filter(t, det_norm, sigma_for_ld, P, epoch, T14, depth_ref, ld=LD)` with b = 0 and a/R★ derived from the duration.
  - `wls_depth_fit(..., ld=LD)` with the default `reference_depth = 0.01`, i.e. an rp = 0.1 shape (11-19).
  - Each row stores `{kic, period_pub, depth_ppm_pub, duration_h_pub, mes_box, depth_box_ppm, lrt_ld, n_in_ld, depth_wls_ppm, depth_wls_uncertainty_ppm}`.
- `L169–L187`: detection counts at 7.1 for both statistics, and the median |relative error| against koi_depth for box and WLS.
- `L189–L210`: writes JSON (no-op hook) and prints the summary, delta and WLS/box error ratio. `L213–L214`: entry point.

**Output** (`ld_detector.json`, 2026-04-25 10:23): 89 rows (57 stars).
- Box MES ≥ 7.1: **40**. LD statistic ≥ 7.1: **47**.
- Median |error|: box **17.47 %**, WLS **21.05 %**.
- Recomputed:
  - signed medians are box −13.4 % and WLS −18.7 %;
  - median LD/MES ratio is 1.22;
  - discordant planets: 10 detected only by LD, 3 only by box (exact McNemar p = 0.092);
  - WLS × 1.2 has a median |error| of **15.9 %**.

**Issues:**

### 11-17 🔴 WLS "depth" is (Rp/R★)², but it is scored against koi_depth (the depth at minimum), so "WLS loses to box" is a unit mismatch
**Verification:** ✅ Verified. `ld_template` sets `rp = sqrt(depth)` and `wls_depth_fit` divides by `reference_depth` (`depth_estimator.py` L54–L56), so α is (Rp/R★)². For u = (0.4, 0.2) at b = 0 the central factor is 1/(1 − u1/3 − u2/6) = 1.20. Recomputed from `ld_detector.json`: signed medians are box −13.41 % and WLS −18.72 %, and |WLS·1.2 − koi|/koi has a median of 15.90 % against box's 17.47 %. Correction to the quote attribution: the exact wording "WLS depth fit lost to box-median (21.1% vs 17.5% rel err) because of LD-template shape mismatch" is `phase3_per_planet_ld_validation.py` L4–L5. §9.10 of the docs says "-3.6 percentage points (1.21× WORSE than box) … sensitive to LD-shape mismatch" (L972–L973).
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/11-17.py`, plus a fresh archive TAP pull saved as `audit/_recheck/koi_confirmed.csv` (output in `11-17.out.txt`). The exact template `wls_depth_fit` builds has min(shape) = −1.1988 for all 89 planets. On a noiseless synthetic LD transit, α/rp² is 1.00–1.04 but α/(depth at minimum) is 0.83–0.86, so even a perfect fit scores about −15 % against koi_depth. Rescoring the stored `ld_detector.json` gives median |err| of box 17.47 %, WLS 21.05 % and WLS×1.1988 15.78 % (signed −13.41 / −18.72 / −2.56 %), and WLS×1.1988 is closer than box for 59 of 89 planets. Nuance: against catalog koi_ror² (the other like-for-like target), α has a median |err| of 20.3 % (signed −5.9 %), so the ranking flip holds for the observable-depth comparison only. Catalog koi_depth/koi_ror² has a median of 1.18 (IQR 1.05–1.22), and the stored depth_ppm_pub matches the archive for 89 of 89. 🔴 is proportionate because the §9.10 conclusion and the Phase-3 motivation rest on it, though it does not reach the preprint.
- Location: [ld_detector_validation.py:L174-L180](../benchmarks/ld_detector_validation.py#L174-L180). The same comparison appears at [phase3_per_planet_ld_validation.py:L211-L227](../benchmarks/phase3_per_planet_ld_validation.py#L211-L227) and [sigma_per_star_detection_impact.py:L213-L221](../benchmarks/sigma_per_star_detection_impact.py#L213-L221).
- Evidence:
  - The error is computed as `wls_errs.append(abs(r["depth_wls_ppm"] - r["depth_ppm_pub"]) / r["depth_ppm_pub"] * 100)`.
  - `wls_depth_fit` builds `shape = ld_template(..., reference_depth)/reference_depth` with `rp = sqrt(depth)`, so α multiplies rp². The minimum of `shape` is about −1.2 for u = (0.4, 0.2) at b = 0 (02-23 measured −1.199).
  - The archive defines `koi_depth` as "the fraction of stellar flux lost at the minimum of the planetary transit", which is about 1.1–1.25 × rp² depending on b and LD.
  - The stored signed WLS bias is −18.7 %, against −13.4 % for box. Rescaling by the central-depth factor (×1.2) gives a median |error| of 15.9 %, *below* box's 17.5 %.
- Why it matters: HUMI-NEW-FINDINGS §9.10 concludes that WLS is "1.21× WORSE than box" because it "is sensitive to LD-shape mismatch", and the Phase-3 docstring restates this as "WLS depth fit lost to box-median (21.1% vs 17.5% rel err) because of LD-template shape mismatch". That conclusion motivated all of Phase 3 (per-planet `koi_dor`, `koi_impact`, `koi_ldm_coeff*`). Most of the gap is a definitional factor, not a shape error. Box depth is not a clean reference either: it includes ingress and egress inside the T14 window and the 29.4-min exposure smearing that the unintegrated template ignores (02-26), which is part of why both estimators come out negative.
- Fix: compare like with like. Either report the observable depth of the fitted model, `−min(ld_template(t_fine, …, α̂))` on a supersampled grid, against koi_depth, or compare α̂ with `koi_ror²`. Report signed bias and scatter separately. Then re-evaluate whether Phase 3 was needed.

### 11-18 🟠 Box MES and the LD statistic are compared at one threshold with different noise models, at the known ephemeris, without false-alarm control
**Verification:** ✅ Verified. `sigma_box` is the empirical out-of-transit MAD (L130) and `sigma_for_ld = unc·1.279` (L136), and both are thresholded at 7.1 (L170–L171). Recomputed: the median LD/MES ratio is 1.217, the discordant counts are 10 (LD only) and 3 (box only), and the exact two-sided binomial p is 0.0923. No null evaluation exists.
- Location: [ld_detector_validation.py:L130-L144](../benchmarks/ld_detector_validation.py#L130-L144) and [L170-L171](../benchmarks/ld_detector_validation.py#L170-L171).
- Evidence: `sigma_box = 1.4826 * float(np.median(np.abs(d_v[out_tr] - med_out)))` is an empirical MAD from a median-based box depth. `sigma_for_ld = unc_np * 1.279` is the model σ from H-UMI, in a template-weighted linear statistic. Both are thresholded at `MES_THRESHOLD = 7.1`. The stored LD/MES ratio has a median of 1.22. The headline "+7 detections" rests on 10 against 3 discordant planets, with an exact McNemar p of 0.092.
- Why it matters: HUMI-NEW-FINDINGS §9.10 reports the LD detector as a detection gain. At the catalog ephemeris a larger statistic is not more detection power unless its null distribution has the same scale. A σ that is 10 % too small (the static spread, 11-7) moves stars across 7.1 on its own. None of the statistics was run on null data.
- Fix: calibrate both statistics on null evaluations (random epochs on the same light curves), compare at a matched false-alarm rate, and report the paired McNemar test. Better, make the comparison a blind search (TLS or BLS with an LD template), since that is what R1/R2 ask about.

### 11-19 🟡 The detector and the depth fit use different templates in the same script
**Verification:** ✅ Verified. L137–L144 pass `depth_ref = koi_depth·1e-6` to `ld_matched_filter`, while L147–L150 call `wls_depth_fit` without `reference_depth`, so it defaults to 0.01 (`depth_estimator.py` L32). In `ld_template`, rp enters both a/R★ (L46) and batman's `rp` (L54). 02-23 reports mean in-transit/depth of 0.974 against 1.063, a 9 % difference.
- Location: [ld_detector_validation.py:L137-L150](../benchmarks/ld_detector_validation.py#L137-L150).
- Evidence: the LRT is called with `depth_ref = pl["depth_ppm"] * 1e-6`, so rp = √koi_depth. `wls_depth_fit(...)` uses its default `reference_depth=0.01`, so rp = 0.1. rp enters the duration-derived a/R★ and the ingress length. 02-23 shows the mean in-transit shape differs by up to 9 % between rp² = 1e-4 and 1e-2.
- Fix: pass `reference_depth=depth_ref` to `wls_depth_fit`, or refit iteratively at α̂ (02-23).

**Improvements:**
- Record skipped planets and the reason, which currently disappear at L125–L126 and L131–L132. 11 of 100 are dropped, all long-period or with too few in-transit Q15 points, which biases the cohort toward short periods.
- Use the catalog `koi_dor`, `koi_impact` and LD in the default path (Phase 3 did this later) and supersample the template for 29.4-min cadence.

**Paper / referee relevance:**
- The referee's summary paragraph asks that "the subsequent limb-darkened model fit should be performed in tandem with any detrending". This script and `phase3_*` do the opposite: a sequential fit after detrending, with the baseline fixed at 1 (02-22). They are nonetheless the natural starting point for a UMI section that fits an LD model after UMI detrending and compares the result with the injected rp².
- Any such section must avoid the α-versus-observed-depth confusion (11-17).
- R13/R15 (depth ↔ planet size) turn on the same distinction between rp² and the observed LD depth, so the paper's conversions should say which one they use.

---

## `benchmarks/ld_injection_depth.py` — 336 lines — untracked

**Role:** "Experiment 2 — LD injection depth recovery (fig1 v2)". It injects batman quadratic-LD transits into 1,000 TESS sector-6 2-min light curves at six depths and measures box depth recovery for H-UMI, UMI, wotan biweight and wotan welsch. Its output drives `figures/generate_figures.py:fig1_ld_injection` (07) and HUMI-NEW-FINDINGS §2.3. It is **the only script in this batch that evaluates plain UMI.**

**Walkthrough:**
- `L1–L13`, docstring. It says "fig1 v2 with real transits", although the transits are *injected*. It lists 1,000 stars, 6 depths, 4 methods and the output `fig1_ld_injection.json`.
- `L14–L28`: imports; global warnings ignore; `NUMEXPR_MAX_THREADS = 2`.
- `L30–L37`, constants.
  - `DATA_DIR = C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6`. It **no longer exists**, and the Celix `fits/` folder holds no `_s0006` files.
  - `OUT_DIR.mkdir` runs at import.
  - `METHODS = ["humi", "umi", "biweight", "welsch"]`.
  - `DEPTHS = [0.0005, 0.001, 0.003, 0.005, 0.01, 0.05]`, i.e. 500 ppm to 5 %.
  - `U1, U2 = 0.4, 0.2`, described as "TESS … Claret 2018, Teff ~5500 K" but applied to every star.
- `L41–L58`, `load_stars(n)`. Takes the sorted `*.fits`, reads TIME, PDCSAP_FLUX and QUALITY, and keeps `(q & 3455) == 0 & finite`. The 3455 mask omits bit 128, Manual Exclude (01-5). It needs more than 1,000 valid points and returns `(t, raw_flux, stem)`. The flux is **not normalised**; all four detrenders are scale-invariant.
- `L61–L106`, `inject_ld_transit(t, f, P, T14_h, depth, epoch)`.
  - `rp = √depth`; `a = 15` is fixed, with the comment "(generic, doesn't affect depth)".
  - `t14_max = (P/π)·arcsin((1 + rp)/a)` is the b = 0 duration.
  - If the requested T14 ≥ `t14_max`, then b = 0. Otherwise `b = √((1 + rp)² − (sin(π·dur_ratio)·a)²)`, clipped, where `dur_ratio = T14/t14_max`. That formula is wrong (11-20).
  - `inc = arccos(b/a)`, e = 0, quadratic LD. It returns `f·model` and the model.
- `L109–L123`, `measure_depth(det, t, P, T14_h, epoch)`. Uses finite points; phase-folds; in-transit is |phase| < T14/(2P) using the **requested** T14; needs ≥ 3 in-transit and ≥ 50 out-of-transit points; returns `median(out) − median(in)`. A constant baseline offset, such as UMI's, cancels in this difference.
- `L129–L137`: a lazy global `_device`, CUDA if available.
- `L140–L150`, `detrend_umi`: `umi_detrend(..., window_length_days=0.5, asymmetry=2.0)` with the default cval of 5, all valid, one segment.
- `L153–L163`, `detrend_humi`: `hierarchical_detrend(..., cadence_minutes=2.0)` with its default window of **0.65 d** and cval of 3.
- `L166–L169`, `detrend_wotan`: `flatten(method, window_length=0.5, return_trend=True)`. It uses wotan's default `break_tolerance`, so wotan **splits at gaps** while UMI and H-UMI do not (11-21, 11-28).
- `L173–L183`, `_wotan_worker`: loads the `.npy` pair, detrends, measures, and returns a status dict.
- `L189–L245`, `main()` stage 1.
  - Arguments: `--n-stars 1000`, `--n-wotan-workers 6`, `--seed 42`.
  - `rng = default_rng(seed)`.
  - The `ld_tmp/` directory is wiped.
  - Per star it draws `P ~ U(1, 10)` d, `T14 ~ U(2, 6)` h (independently) and an epoch ~ t₀ + U(0, min(P, span)). It skips stars with P > 0.8·span, which never happens here.
  - Per depth it injects, writes `t_*.npy` and `f_*.npy` (the same `t` six times per star), keeps `(t, f_inj, meta)` **in RAM** for the GPU stage (6,000 `f_inj` arrays plus 1,000 `t` arrays shared by reference), and queues two wotan tasks.
- `L247–L267`, stage 2: serial GPU work. For each task, H-UMI then UMI, each followed by `measure_depth`; exceptions are stored as `rec = None` with an error.
- `L269–L290`, stage 3: a spawn pool running `imap_unordered(chunksize=8)` over the wotan tasks. Error rows lose their period, duration and epoch.
- `L292–L304`, aggregate. For each method × depth: `errs = |rec − d|/d·100`, reported as n, median and mean. **No signed bias and no dispersion measure.**
- `L306–L312`: deletes `ld_tmp`.
- `L314–L324`: writes `{generated, n_stars, methods, depths, limb_darkening, summary, per_run}` (24,000 records).
- `L326–L332`: prints the table and wall time. `L335–L336`: entry point.

**Output** (`fig1_ld_injection.json`, 6.5 MB, 2026-04-22 14:07): 1,000 stars (TIC names such as `tic100478849_s0006`), 24,000 runs, no error rows.

| Median \|err\| % (mean) | 0.05 % | 0.1 % | 0.3 % | 0.5 % | 1 % | 5 % |
|---|---|---|---|---|---|---|
| H-UMI | 52.8 (116.6) | 43.7 | 30.7 | 25.8 | 20.7 | 16.7 (40.8) |
| UMI | 58.5 (102.5) | 51.0 | 35.1 | 28.2 | 20.4 | 16.6 (41.0) |
| biweight | 61.7 (101.7) | 55.0 | 41.6 | 34.8 | 26.6 | 17.5 (41.8) |
| welsch | 64.6 (98.0) | 55.9 | 39.4 | 32.8 | 23.7 | 17.0 (41.3) |

Recomputed:
- Signed median error at 0.1 %: H-UMI −30.7, UMI −46.1, biweight −51.1, welsch −51.4. At 5 %: −7.8, −8.4, −16.1 and −8.9.
- In paired comparisons, UMI is closer to the injected depth than biweight for 713 of 1,000 stars at 0.1 %, and for 494 of 1,000 at 5 %.
- In the stored parameters, 69.4 % of injections request a T14 longer than the b = 0 maximum for a/R★ = 15. That figure is at 1 % depth (rp = 0.1); across the six depths it ranges from 61.6 % (5 %) to 73.5 % (0.05 %).
- The stored UMI median at 1 % is 20.45 %, which rounds to 20.4, while HUMI-NEW-FINDINGS §2.3 prints 20.5 % (verifier-corrected table cell).

**Issues:**

### 11-20 🔴 Injected transit duration ≠ the measurement window, so the metric has a large detrender-independent floor and rewards depth suppression
**Verification:** ✅ Verified and reproduced. The verifier re-ran the module's own `inject_ld_transit` + `measure_depth` on a noiseless 25-d 2-min grid (seed 42, 300 draws, model used as the detrended flux, CPU only). At 1 % depth it gave exactly the audit's table (28/35/13/25 %; −100/−1.4/+10.9/+16.5 %; median |err| 16.82 %, mean 40.99 %). At the **5 %** depth that the stored row is compared against, the perfect detrender gives median 16.55 % and mean 40.48 %, a closer match to the stored 16.6–17.5 % and 40.8–41.8 %. In that run the ratio > 1.1 group is 33 % of draws, at +15.0 %. With a = 15, `sin(π·dur_ratio)·15 > 1 + rp` except when `dur_ratio` is within about 0.02 of 0 or 1, so `b` collapses to 0.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/11-20.py` imports the module's own `inject_ld_transit` and `measure_depth` and replays the **stored** per-star (P, T14, epoch) for all 1,000 stars × 6 depths from `fig1_ld_injection.json`. It uses a synthetic sector-6-like 2-min grid, because the SPOC files are gone, and a perfect detrender (output in `11-20.out.txt`). The perfect detrender gives a median |err| of 16.5–16.9 % and a mean of 41.7–42.2 % at **every** depth, against the stored 5 % row's 16.6–17.5 % and 40.8–41.8 %. Stored signed errors track it star by star (Spearman 0.92–0.96 at 5 %, 0.83–0.89 at 1 %). At 1 % the ratio groups are 29/34/12/25 % at −100/−1.5/+10.7/+16.3 %. The correct-window perfect detrender gives +11.25 %, and T14 is at or above the b = 0 maximum for 69.4 % of draws (61.6–73.5 % across depths). In the > 1.1 group, a detrender that shaves 15 % scores −1.1 % against +16.3 % for the perfect one. Minor correction: t14_max ≈ 0.51·P h holds only as rp → 0; it is 0.56·P h at rp = 0.1. 🔴 is proportionate, because the metric invalidates the figure and the §2.3 ranking, though `fig1_ld_injection` is not in the current `paper/preprint.tex`.
- Location: [ld_injection_depth.py:L82-L98](../benchmarks/ld_injection_depth.py#L82-L98) and [L119-L123](../benchmarks/ld_injection_depth.py#L119-L123).
- Evidence:
  - The code reads `params.a = 15.0  # a/Rs (generic, doesn't affect depth)`, then `if t14_target >= t14_max: b = 0.0`, then `b = sqrt((1+rp)^2 - (np.sin(np.pi * dur_ratio) * params.a)^2)` with `dur_ratio = t14_target / t14_max`.
  - With a/R★ = 15, `t14_max ≈ 0.51·P` hours, so any requested T14 above 0.51·P h is impossible and is injected at b = 0 with the shorter `t14_max`. For example, P = 3 d allows at most 1.5 h, against requested values of 2–6 h.
  - The correct relation is `sin(π·T14/P) = √((1+rp)² − b²)/(a·sin i)`. The code puts the *ratio* T14/t14_max inside the sine, which sets b = 0 for most ratios. The injected transit is then **longer** than requested.
  - `measure_depth` always uses the requested `duration_h`.
  - My check used this module's `inject_ld_transit` and `measure_depth`: seed 42, the same P and T14 distributions, a noiseless 25-d 2-min grid, depth 1 %, and the **model itself as the detrended flux** (a perfect detrender).

    | Actual/requested T14 | Share of draws | Median signed error, perfect detrender |
    |---|---|---|
    | < 0.5 | 28 % | **−100 %** (the window median is out-of-transit) |
    | 0.5–0.9 | 35 % | −1.4 % |
    | 0.9–1.1 | 13 % | +10.9 % |
    | > 1.1 | 25 % | **+16.5 %** |

  - Overall, the perfect detrender has a median |error| of **16.8 %** and a mean of **41.0 %**. The stored 5 %-depth row has medians of 16.6–17.5 % and means of 40.8–41.8 % for all four methods. At 5 % depth the stored numbers are almost entirely the metric's own artifact.
- Why it matters:
  - In the > 1.1 group, a detrender that shaves about 15 % off the dip scores about 0 % error, while a perfect one scores +16.5 %. The metric therefore **rewards depth suppression** for a quarter of the injections.
  - The 28 % scored −100 % for everybody compress real differences between methods.
  - HUMI-NEW-FINDINGS §2.3 says "the cross-method comparison is valid and H-UMI leads throughout", and 07-14 attributes the floor to LD-versus-box depth only. Neither holds. The LD-versus-rp² part exists too: with the *correct* window the perfect detrender is still +11.2 %. The duration bug dominates.
  - Any use of these numbers for R11 (why the error rises for shallow transits) would be wrong.
- Fix:
  - Draw (P, T14, b) and derive a/R★ from them, as `ld_template` does: `a = √((1+rp)² − b²)/sin(π·T14/P)`, with a check that a > 1 + rp.
  - Measure with the injected model's own in-transit mask, `model < 1`.
  - Compare the recovered depth against the **injected model's** box depth, `median(1 − model[in])`, or better, fit the LD model to the detrended flux and compare with rp².
  - Report signed bias and robust scatter separately, stratified by T14/window and by the star's noise or Tmag.

### 11-21 🟠 The four methods run with different windows, cval and gap handling, so the ranking is not like-for-like
**Verification:** ✅ Verified. `umi_detrend` defaults to cval 5.0 (`umi.py` L37) and is called with 0.5 d (L149). `hierarchical_detrend` defaults to 0.65 d and cval 3.0 (`hierarchical.py` L1681, L1684; call at L162). `wotan.flatten`'s signature has `break_tolerance=None` (wotan then uses window_length/2, so it splits at gaps > 0.25 d) and `cval=None` (a method-specific default). UMI and H-UMI get `segment_id = 0` everywhere.
- Location: [ld_injection_depth.py:L149](../benchmarks/ld_injection_depth.py#L149), [L162](../benchmarks/ld_injection_depth.py#L162) and [L168](../benchmarks/ld_injection_depth.py#L168).
- Evidence:

  | Method | Call | Window | cval | Gaps |
  |---|---|---|---|---|
  | UMI | `umi_detrend(..., window_length_days=0.5, asymmetry=2.0)` | 0.5 d | 5 | one segment |
  | H-UMI | `hierarchical_detrend(..., cadence_minutes=2.0)` | 0.65 d (default) | 3 | one segment |
  | wotan | `flatten(t, f, method=method, window_length=0.5, ...)` | 0.5 d | method default | splits at gaps (default `break_tolerance`) |

  Injected durations run up to 6 h, or longer given 11-20, and the sector-6 mid-sector gap is inside every star.
- Why it matters: a 30 % longer window by itself reduces transit absorption for 3–6 h transits. "H-UMI wins at every depth" (HUMI-NEW-FINDINGS §2.3) therefore mixes the algorithm with the window choice. For a UMI-only revision, the UMI-versus-biweight comparison at equal 0.5-d windows is the clean part, but UMI runs across the data gap while wotan does not (09-1, 10-13).
- Fix: run all methods at the same window, or sweep windows for all of them. Pass real `segment_id` from `torchflat.gaps` to UMI and H-UMI. Record the window and cval in the JSON.

### 11-22 🟡 Misleading docstring and comments; wasteful staging
**Verification:** ✅ Verified. L1 says "with real transits", L82 has the a/Rs comment, and L235 saves `t` once per depth. Correction to the memory estimate: `gpu_tasks.append((t, f_inj, meta))` stores the **same** `t` object for all six depths, so the RAM held is about 6,000 float64 `f_inj` arrays (~0.9 GB at ~18k cadences) plus 1,000 shared `t`, not 1.7 GB.
- Location: [ld_injection_depth.py:L1](../benchmarks/ld_injection_depth.py#L1), [L82](../benchmarks/ld_injection_depth.py#L82) and [L233-L240](../benchmarks/ld_injection_depth.py#L233-L240).
- Evidence:
  - `(fig1 v2 with real transits)`: the transits are injected.
  - `# a/Rs (generic, doesn't affect depth)`: a/R★ sets the duration, which does change the measured depth (11-20).
  - `np.save(t_path, t)` runs once per depth (six identical copies per star on disk), and `gpu_tasks.append((t, f_inj, meta))` keeps all 6,000 injected flux arrays in memory, about 0.9 GB at around 18k float64 cadences. `t` is shared by reference, so it is not copied six times; this corrects the earlier 1.7 GB figure.
- Fix: correct the text. Save `t` once per star, and inject on the fly in the GPU loop from `(star_idx, depth)`.

**Improvements:**
- Record each star's TIC and Tmag, and a per-star noise figure such as the CDPP-1h of the uninjected flux, in `per_run`. The stems already carry the TIC, so a MAST join is possible even though the FITS files are gone.
- Add a zero-depth row. It would show each method's baseline bias, which is what R9 (UMI's offset) needs, and act as the null for any detection metric.
- Seed per star (`default_rng([seed, star_idx])`) so that subsets reproduce.

**Paper / referee relevance:**
- This is the **only UMI-inclusive experiment in the batch** and the natural replacement for paper Fig 3 (`fig1_accuracy`), for R11 (depth error against depth) and for the referee's LD-fit remark. It cannot be used as is:
  - fix 11-20 and 11-21;
  - stratify by magnitude and noise, which covers R6/R7/R11/R18 (the per-run TIC names allow a Tmag join);
  - report signed bias separately (R9).
- The data product is TESS sector-6 2-min **SPOC PDCSAP** with QUALITY mask 3455, which R10 asks to be stated and cited. It cannot be re-run from this machine because the sector-6 files are gone.
- The x-axis label "geometric depth" and any planet-size annotation need a stellar-radius assumption (R13/R15; 07 flags this in the figure).

---

## `benchmarks/phase3_gls_uncertainty_bootstrap.py` — 287 lines — untracked

**Role:** Phase 3 Part A. On 30 Q15 planets it compares the analytic GLS/WLS depth uncertainty (per-star and static σ) with a residual-bootstrap standard deviation of the WLS depth.

**Walkthrough:**
- `L1–L13`, docstring. It says the script "Resample[s] out-of-transit residuals 200 times" and that a ratio near 1 validates "the diagonal-Sigma model + sigma calibration".
- `L15–L33`: imports (`wls_depth_fit`, `gls_depth_fit`, `hierarchical_detrend`, and `CorrelationStructure`, which is unused) and warnings.
- `L35–L40`: constants, including `N_BOOTSTRAP = 200`, `DEFAULT_LD = (0.4, 0.2)` and `SEED = 20260425`.
- `L43–L83`, `load_planets`. It adds `koi_impact` (default 0), `koi_dor` (None if missing) and `koi_ldm_coeff1/2` (defaults 0.4/0.2) through the nested `_maybe` helper.
- `L86–L97`: `load_lc`, normalised.
- `L100–L154`, `bootstrap_depth_sigma(...)`.
  - Keeps finite points with σ > 0 and needs ≥ 200 of them.
  - Builds in- and out-of-transit masks, used only for the ≥ 3 / ≥ 50 guard.
  - Reference WLS fit with per-planet LD, b and a/R★; `model = 1 + α·shape`, with shape at reference 0.01; `residuals = d − model` over **all** cadences.
  - For each of `n_boot` iterations: `rng.choice(residuals, len(d_v), replace=True)` (an **i.i.d.** resample), `d_synth = model + noise`, and a WLS refit with the same σ.
  - Returns `std(depths)` and the analytic σ of the reference fit.
- `L157–L238`, `main()`.
  - `--n-planets 30` and `--n-bootstrap`; the stored run used 300.
  - `rng_outer = default_rng(SEED)`.
  - Per planet: **two full detrends** (`per_star` and `static`, both with `return_correlation=True`), whose detrended flux is identical; `det_norm`.
  - `gls_depth_fit` diagonal path for each σ; the `CorrelationStructure.sigma_calibration` is 1.0 or 1.279.
  - The bootstrap uses `u_per`. The bootstrap σ is invariant to a global σ scale.
  - Each row stores `{kic, depth, analytical_per_star_ppm, analytical_static_ppm, bootstrap_sigma_ppm, ratio_per_star_to_bootstrap, ratio_static_to_bootstrap}`.
- `L240–L261`: `report()` prints median, mean, std, IQR and the fractions in [0.8, 1.2] and [0.5, 2.0] for both modes.
- `L263–L283`: the JSON summary covers **only the per-star ratios**. The static summary is printed, not saved; the per-planet rows contain it.
- `L286–L287`: entry point.

**Output** (`phase3_gls_bootstrap.json`, 2026-04-25 10:55): 28 rows (21 stars), 300 resamples.
- Per-star analytic/bootstrap ratio: median **0.707**, mean 0.732, IQR 0.557–0.882; 32 % fall in [0.8, 1.2] and 86 % in [0.5, 2.0].
- Static: median 0.713, IQR 0.508–0.895 (recomputed).
- The ratio is uncorrelated with depth (Spearman ρ = 0.04, p = 0.84; recomputed) and ranges from 0.16 to 1.32.

**Issues:**

### 11-23 🟠 An i.i.d. residual bootstrap over all cadences cannot test the diagonal-Σ model or red noise; the "heavy tails → multiply by 1.4" conclusion is untested
**Verification:** ✅ Verified, with one nuance. `residuals = d_v - model` covers every finite cadence (L142), and `rng.choice(..., replace=True)` (L146) is i.i.d. For roughly constant σ_i the algebra gives analytic/bootstrap ≈ σ_MAD / std(pool). The stored 0.707 therefore **does** show std(pool) ≈ 1.4 × σ_MAD, so "the pool has heavier-than-Gaussian spread" is implied by the result. What remains untested is the *cause*: real tails, in-transit misfit, or heteroscedastic σ_i shuffled across cadences. Red noise and the diagonal-Σ model are not tested at all. Recomputed: per-star median 0.7071, static 0.7129, range 0.162–1.321, and Spearman against depth ρ = 0.040 (p = 0.84).
- Location: [phase3_gls_uncertainty_bootstrap.py:L5-L11](../benchmarks/phase3_gls_uncertainty_bootstrap.py#L5-L11) and [L141-L146](../benchmarks/phase3_gls_uncertainty_bootstrap.py#L141-L146).
- Evidence: `residuals = d_v - model` over every cadence, including in-transit ones, although the docstring says "out-of-transit". `noise = rng.choice(residuals, size=len(d_v), replace=True)` draws independently for each cadence.
- Why it matters:
  - An i.i.d. resample destroys all time correlation. The bootstrap σ is therefore the white-noise σ of a WLS fit using the residuals' *standard deviation* instead of the per-cadence MAD-based σ. A ratio below 1 then mainly reflects std/MAD > 1 in the residual pool: tails, outliers and in-transit misfit. It says nothing about the "diagonal-Σ model" the docstring claims to validate.
  - HUMI-NEW-FINDINGS §9.12 names the mechanism "heavy tails" without checking it; the check is one line, comparing `np.std(residuals)` with `1.4826·MAD`. It then recommends multiplying by about 1.4 for "paper-ready error bars".
  - Correlated (red) noise on transit timescales, which 03-11 argues is physically present, would make the true depth uncertainty *larger still*, so the 1.4× factor is a lower bound, not a calibration.
- Fix: validate σ_depth with (a) injection–recovery at random epochs on the same light curves, taking the std of depth_hat − depth_inj, or (b) a prayer-bead or cyclic-shift residual permutation that preserves correlation. Report the std/MAD ratio of the residual pool to test the heavy-tail explanation.

### 11-24 🟡 Only one mode is summarised in the JSON; the second detrend and an import are redundant
**Verification:** ✅ Verified. L261 has `ratios = rps`, and the `summary` (L267–L275) is built only from it. The static-mode call at L187–L190 discards its detrended output (`_`). `CorrelationStructure` is imported at L31, and grep finds no other use of it in the file.
- Location: [phase3_gls_uncertainty_bootstrap.py:L182-L190](../benchmarks/phase3_gls_uncertainty_bootstrap.py#L182-L190) and [L261-L275](../benchmarks/phase3_gls_uncertainty_bootstrap.py#L261-L275).
- Evidence: `ratios = rps  # used in summary below`, so the static statistics are only printed. The static-mode `hierarchical_detrend` call recomputes an identical detrended array. `CorrelationStructure` is imported and never used.
- Fix: store both summaries. Compute the static σ as `u_per / k·1.279`, or run the post-pass alone, to avoid a second detrend.

**Improvements:** Reuse the null-epoch machinery that 11-8 recommends. A single "random-epoch injection" helper would serve 11-7, 11-8 and 11-23.

**Paper / referee relevance:** It bears on R17 (unit variance): the analytic σ from the diagonal model underestimates the empirical scatter by about 30 % even before red noise. A UMI detection statistic normalised with a white-noise σ would have null variance above 1 and inflated significance. The revision should calibrate the UMI statistic empirically, with null or random-epoch injections, instead of relying on a σ formula.

---

## `benchmarks/phase3_per_planet_ld_validation.py` — 275 lines — untracked

**Role:** Phase 3 Part B. It tests whether catalog `koi_impact`, `koi_dor` and `koi_ldm_coeff1/2` improve the WLS LD-template depth, against the Phase-1 defaults and box depth, and whether they change the LD statistic's detection count.

**Walkthrough:**
- `L1–L18`, docstring. It restates the Phase-1 finding ("WLS lost to box … because of LD-template shape mismatch"; see 11-17) and lists four estimators.
- `L19–L44`: imports and constants (`MES_THRESHOLD = 7.1`, `DEFAULT_LD`).
- `L47–L94`, `load_planets`. Same pattern, plus the catalog fields through `_maybe_float`, and three flags:
  - `has_catalog_dor = isfinite(a_dor)`;
  - `has_catalog_impact = isfinite(impact) and impact != 0.0`;
  - `has_catalog_ld = (u1, u2) != (0.4, 0.2)` (11-26).
- `L97–L108`: `load_lc`, normalised.
- `L111–L205`, `main()`.
  - Prints catalog coverage.
  - Per planet: H-UMI with `sigma_calibration_mode="per_star"`; `depth_ref = max(1e-3, koi_depth)`; `det_norm`.
  - Box depth: median out minus median in over the catalog T14.
  - WLS with default parameters (b = 0, duration-derived a/R★, LD 0.4/0.2).
  - WLS with per-planet parameters.
  - The LD statistic with per-planet and with default parameters.
  - Each row stores the depths, both statistics, both WLS σ values and the three flags.
- `L207–L227`, `err()`: the median |relative error| against koi_depth for box, WLS default and WLS per-planet.
- `L229–L236`: LD-statistic counts ≥ 7.1 and medians.
- `L238–L247`: a "full catalog" subset. The condition `has_catalog_dor and has_catalog_ld` is true for all 89 rows.
- `L249–L271`: writes JSON. `L274–L275`: entry point.

**Output** (`phase3_per_planet_ld.json`, 2026-04-25 10:47): 89 rows (57 stars); every row has catalog `koi_dor`, `koi_impact` ≠ 0 and LD.
- Median |error|: box **17.47 %**, WLS default **21.05 %**, WLS per-planet **18.10 %**.
- LD statistic ≥ 7.1: 48 with default parameters, 48 with per-planet parameters (medians 8.43 and 8.50).
- Recomputed:
  - signed medians are box −13.4 %, WLS default −18.7 % and WLS per-planet −13.4 %;
  - paired per-planet against default: 43 better and 45 worse (sign test p = 0.92, Wilcoxon p = 0.20).

**Issues:**

### 11-25 🟠 The "14 % relative improvement" is not significant, and the reference depth comes from the same DV fit as the per-planet parameters
**Verification:** ✅ Verified. Recomputed on the 88 rows where both WLS fits are finite: 43 better and 45 worse by strict comparison (sign test p = 0.915, Wilcoxon p = 0.203). The docs' "43 improved, 44 worse, 1 about equal" uses a tolerance, since one pair differs by < 0.1 pp, and the p-value is the same. The signed WLS bias moves from −18.72 % to −13.43 %, the same as box's −13.41 %, which fits the central-depth-factor explanation. Nuance: `koi_ldm_coeff1/2` are theoretical coefficients held fixed from stellar parameters, not fitted values. The shared-fit argument holds for `koi_depth`, `koi_impact` and `koi_dor`.
- Location: [phase3_per_planet_ld_validation.py:L221-L227](../benchmarks/phase3_per_planet_ld_validation.py#L221-L227).
- Evidence: only medians are printed (`np.median(e_wls_def)` 21.05 → `np.median(e_wls_pp)` 18.10). Paired: 43 improved and 45 worsened, so the sign test gives p = 0.92 and the Wilcoxon signed-rank test p = 0.20 (recomputed). HUMI-NEW-FINDINGS §9.12 reports "WLS depth error reduced 14 % relative" and marks the item ✅.
- Why it matters:
  - The median shift is within noise.
  - Most of the "improvement" is the per-planet b and LD changing the central-depth/rp² factor toward the definition used by `koi_depth`, which is 11-17 again, not better shape recovery.
  - `koi_depth`, `koi_impact` and `koi_dor` come from the same Kepler DV transit fit, which used `koi_ldm_coeff*` as fixed LD inputs, so matching its parameters partly reproduces its depth by construction.
- Fix: report paired statistics and a bootstrap CI over stars. Compare α̂ with `koi_ror²` for the per-planet fit, or compare observable depths as described in 11-17. Include `koi_depth_err` to judge whether 18 % is even outside the catalog uncertainty for shallow planets.

### 11-26 🟡 The coverage flags are proxies, and the "full catalog" subset is the whole sample
**Verification:** ✅ Verified. L91 has `impact != 0.0` and L92 compares against DEFAULT_LD. The stored JSON has `n_with_catalog_dor/impact/ld` = 89/89/89, so `full` (L239) selects all 89 rows.
- Location: [phase3_per_planet_ld_validation.py:L90-L92](../benchmarks/phase3_per_planet_ld_validation.py#L90-L92) and [L239](../benchmarks/phase3_per_planet_ld_validation.py#L239).
- Evidence: `"has_catalog_impact": bool(np.isfinite(impact) and impact != 0.0)`. A genuine catalog b = 0 counts as missing, and a missing value (default 0) is indistinguishable from it. `has_catalog_ld` is "differs from (0.4, 0.2)". `full = [r for r in rows if r["has_catalog_dor"] and r["has_catalog_ld"]]` selects all 89 rows, so the subset block repeats the main result.
- Fix: record presence directly (`row.get(field) not in ("", None)`) and drop the subset block unless it selects something.

**Improvements:**
- Share one `load_planets(extended=True)` with `phase3_gls_uncertainty_bootstrap.py`; the two copies differ only in their flags.
- Add the paired Wilcoxon test to the printout.

**Paper / referee relevance:** For the referee's LD remark, this shows that post-hoc LD template fits on detrended Kepler LC data are biased low by 13–19 % against the DV depth. The causes are definitional (11-17), unmodelled 29.4-min integration (02-26) and detrending attenuation. A UMI paper that reports LD-fit depths must separate these, ideally with injection–recovery where the truth is known.

---

## Result files in `benchmarks/results/` (structure and summary numbers only) — all untracked

| File | Size | `generated` | Producer | Top-level keys | Rows |
|---|---|---|---|---|---|
| `sigma_asymmetry_sweep.json` | 1.5 kB | 2026-04-25 10:36 | `sigma_asymmetry_sweep.py` | generated, n_stars_per_cell, asymmetries, summary | none (summary only) |
| `sigma_calibration_test.json` | 3.0 kB | 2026-04-24 16:15 | `sigma_calibration_test.py` | generated, n_stars_per_cell, L, cadence_min, grand_median_ratio, per_cell | 9 cells |
| `sigma_constant_sweep.json` | 35 kB | 2026-04-25 10:02 | `sigma_constant_sweep.py` | …, raw_to_mad_distribution, sweep, optimal_k…, per_star | 200 (130 KIC) |
| `sigma_per_star_calibration.json` | 54 kB | 2026-04-25 10:33 | `sigma_per_star_calibration.py` | …, static, per_star, per_planet | 200 (130 KIC) |
| `sigma_per_star_detection_impact.json` | 34 kB | 2026-04-25 10:34 | `sigma_per_star_detection_impact.py` | …, threshold, summary, per_planet | 100 (61 KIC) |
| `tier4a_shape_aware.json` | 90 kB | 2026-04-24 18:22 | `shape_aware_validation.py` | …, variants, mes/sde thresholds, summary, per_planet | 100 (61 KIC) |
| `tier4b_autocorr.json` | 93 kB | 2026-04-24 18:19 | `autocorr_penalty_validation.py` | same as 4a | 100 (61 KIC) |
| `ld_detector.json` | 34 kB | 2026-04-25 10:23 | `ld_detector_validation.py` | …, mes_threshold, summary, per_planet | 89 (57 KIC) |
| `fig1_ld_injection.json` | 6.5 MB | 2026-04-22 14:07 | `ld_injection_depth.py` | …, methods, depths, limb_darkening, summary, per_run | 24,000 (1,000 TIC) |
| `phase3_gls_bootstrap.json` | 10 kB | 2026-04-25 10:55 | `phase3_gls_uncertainty_bootstrap.py` | …, n_bootstrap (300), summary (per-star only), per_planet | 28 (21 KIC) |
| `phase3_per_planet_ld.json` | 48 kB | 2026-04-25 10:47 | `phase3_per_planet_ld_validation.py` | …, n_with_catalog_*, summary, per_planet | 89 (57 KIC) |

- All headline numbers are quoted in the file sections above. They match `docs/HUMI-NEW-FINDINGS.md` §2.3 and §9.9–§9.12 to the printed precision.
- No stored file contains a magnitude, CDPP or noise-level column except `sigma_constant_sweep.json:per_star[].sigma_mad` and `sigma_per_star_calibration.json:per_planet[].sigma_mad`, which are per-cadence noise proxies.
- **No file stores a null (no-transit) statistic.**
- `sigma_asymmetry_sweep.json` cannot be re-analysed per star (11-2). `fig1_ld_injection.json` cannot be regenerated because its input FITS are gone. The per-run TIC names would allow a MAST re-download.

### 11-27 🟠 Identical H-UMI configurations give different results across runs (Tier 4a vs 4b baselines)
**Verification:** ✅ Verified. `{"shape_aware": None}` and `{}` both resolve to the defaults. Recomputed: 38 differing baseline MES, depth or σ values (13 of them MES), a maximum MES change of 0.836 % (KIC 3832474: 0.38009 vs 0.37694), and 17 differing SDE values (KIC 5531576: 5.7362 vs 5.7431). The MES values are computed in-process before any file is shared, so file clobbering cannot explain them. Independent evidence of the same effect is `sigma_per_star_calibration.json` against `sigma_constant_sweep.json`: 35 of 200 static-σ values differ, by up to 0.29 %.
- Location: [shape_aware_validation.py:L101-L103](../benchmarks/shape_aware_validation.py#L101-L103), which produces both `tier4a_shape_aware.json` and `tier4b_autocorr.json`.
- Evidence: the `baseline` variant is the same code path with the same inputs in both runs (`{"shape_aware": None}` and `{}` both give the defaults). Comparing row by row (recomputed), 38 values across the baseline MES, depth and σ-median fields differ between the files, 13 of them MES values; separately, 17 of the 100 baseline SDE values differ. The largest MES change is 0.83 % (KIC 3832474: 0.3801 vs 0.3769), and SDE differs, for example 5.736 vs 5.743 for KIC 5531576. The aggregate counts happen to match.
- Why it matters: this is the practical size of 03-27 (float atomics in the Layer-2 and Layer-3a kernels). Any A/B comparison of H-UMI variants that differs by one or two planets (11-13; Tier-4a ΔSDE = −2) is within run-to-run jitter. Stored results cannot be reproduced bit-for-bit.
- Fix: make the kernels deterministic (a fixed-order reduction), or run each configuration several times and report the spread. At minimum, run the baseline once and share it across variants within a harness run.

---

## Cross-file observations

- **One cohort underlies Phases 1–3.** Nine scripts take the same "first N CONFIRMED rows with a Q15 file" and use a 100-row cohort of **61 stars**, one Kepler quarter at 29.4-min cadence. Every §9.6–§9.12 conclusion rests on about 57–61 stars and 21 for the bootstrap, with no magnitude or noise stratification and no TESS short-cadence counterpart. The only TESS experiment (`ld_injection_depth.py`) cannot be re-run.
- **Duplicated code.**
  - `load_planets` appears 8 times across 8 files, in 3 variants: basic, `koi_depth`, and extended LD.
  - `load_lc` appears 8 times, plus a TESS variant (`load_stars`) in `ld_injection_depth.py`.
  - The out-of-transit mask, σ_MAD and box-depth/MES block is inlined about 9 times.
  - The CUDA tensor-building boilerplate appears about 11 times.

  A `benchmarks/_kepler_q15.py` with `load_cohort(n, extended=False, unique_hosts=True)`, `load_lc(path, normalise=True)`, `oot_mask(t, P, t0, T14, pad=…)`, `box_depth_mes(...)` and `run_humi(t, f, **kw)` would delete about 500 lines and fix 11-1, 11-2 and 11-12 in one place.
- **Inconsistent σ conventions in one results family.**

  | Script | σ convention |
  |---|---|
  | `ld_detector_validation.py`, `sigma_per_star_detection_impact.py` (static) | `unc × 1.279` |
  | `phase3_per_planet_ld_validation.py`, `phase3_gls_*` | per-star MAD-normalised σ |
  | `shape_aware_validation.py` | raw e⁻/s σ |
  | Every box MES | the out-of-transit MAD |

  The same **7.1 threshold** is applied to box MES, the weighted box SNR and the LD matched filter under two different σ conventions, and none of these is null-calibrated. This is why the LD count is 47 in `ld_detector.json` (static σ) but 48 for `ld_lrt_default` in `phase3_per_planet_ld.json` (per-star σ, with `depth_ref` floored at 1e-3) for the same 89 planets and default template.
- **Self-contradictory docs built on these outputs** (batch 16 owns the docs). §9.9 says rescaling σ changes LRT detections from 76 to 44. §9.12 says "the constant scaling factor cancels" for detection statistics. §9.11 calls a spread "irreducible" and then reduces it (11-3, 11-7).

### 11-28 🟠 All GPU scripts run UMI/H-UMI without gap segmentation and with `cuda` hard-coded
**Verification:** ✅ Verified. Every script builds `vt = ones` and `st = zeros`. `device="cuda"` / `torch.device("cuda")` is hard-coded in nine scripts: sigma_asymmetry L107, sigma_constant L82, sigma_per_star_calibration L79, detection_impact L133, shape_aware L95, the wrapper via sv, ld_detector L94/L106, phase3_gls L176 and phase3_per_planet L133. Only `sigma_calibration_test.py` (L63) and `ld_injection_depth.py` (L136) fall back to CPU. Layer 1 restricts windows by `segment_id` only, so a single segment lets windows straddle the Q15 gaps.
- Location: [ld_detector_validation.py:L105-L110](../benchmarks/ld_detector_validation.py#L105-L110). The same pattern appears in every script in this batch except `sigma_calibration_test.py`, which has synthetic data with no gaps.
- Evidence: `vt = torch.ones(1, L, dtype=torch.bool, device="cuda")` and `st = torch.zeros(1, L, dtype=torch.int32, device="cuda")`.
- Why it matters:
  - Q15 LC has monthly downlink gaps, and TESS sector 6 has its mid-sector gap. H-UMI Layer 1 and the Layer 2 chunks are index-based, so windows straddle the gaps (03-1), while wotan splits at gaps (11-21). The "segment-aware" UMI is also fed one segment.
  - `device="cuda"` makes nine of the eleven scripts crash on a CPU-only machine. `sigma_calibration_test.py` and `ld_injection_depth.py` fall back.
  - This is the same defect as 09-1 and 10-13.
- Fix: build `segment_id` with `torchflat.gaps` (or the pipeline helper) and use `device = "cuda" if torch.cuda.is_available() else "cpu"` in the shared loader.

### 11-29 🟡 The `json.dump(default=…)` NaN hook is a no-op in nine scripts
**Verification:** ✅ Verified, and latent. `default` runs only for non-serialisable objects, and `float`/`np.float64` NaN is emitted as `NaN`. For `np.float32` the hook returns the same object, so the dump would fail with a circular-reference error. All nine scripts carry the hook. None of the eleven stored JSONs contains a `NaN` or `Infinity` token (grep), so no current output is affected.
- Location: [sigma_asymmetry_sweep.py:L175-L176](../benchmarks/sigma_asymmetry_sweep.py#L175-L176). The same hook is in every script here except `sigma_calibration_test.py` and the Tier-4b wrapper (which inherits it).
- Evidence: `default=lambda x: None if isinstance(x, float) and not np.isfinite(x) else x`. `default` is called only for objects that are not serialisable. Python floats and `np.float64` are serialised directly, so NaN is written as the bare token `NaN`, which is invalid JSON. The same defect is 09-8 and 10-9.
- Fix: sanitise before dumping (`math.isfinite` on a walk of the object), or pass `allow_nan=False` so NaNs fail loudly.

- **Reproducibility hazards (summary).**
  - Absolute paths: `D:/TorchFlat/data/kepler` exists; the Celix `sector_6` tree is gone, so `ld_injection_depth.py` cannot run.
  - Live catalog pulls from the legacy `nstedAPI` in eight scripts (nine counting the wrapper), with no snapshot (11-2).
  - The shared temp dirs `tier4a_tmp` and `ld_tmp` are wiped at start and end (11-15).
  - Run-to-run H-UMI nondeterminism (11-27).
  - Seeds are set only in `sigma_calibration_test.py`, `ld_injection_depth.py` and `phase3_gls_*`. The other scripts have no RNG, apart from TLS.
- **Scope for the UMI-only revision.** Ten of the eleven scripts are H-UMI-only. Two things are reusable for a UMI-only revision:
  - `ld_injection_depth.py`, which includes UMI but needs 11-20 and 11-21 fixed;
  - the method-agnostic LD/WLS fitting code (`ld_detector.py`, `depth_estimator.py`) that the Phase 1–3 scripts exercise.

  Everything else (σ calibration, per-star mode, Tier 4a/4b, GLS) can stay out of the paper. The Tier-4 option code is a deletion candidate together with these benchmarks (03-12).

---

## Verification summary

Adversarial verification pass, 2026-09-22. The verifier re-read all eleven scripts in full, plus the cited callees: `hierarchical.py` L223–L487 and L1286–L1953, all of `ld_detector.py` and `depth_estimator.py`, and the `umi_detrend` signature. It recomputed every quoted number from the stored JSONs with read-only Python. It re-ran one small noiseless CPU batman simulation for 11-20 (300 draws at 1 % and at 5 % depth). No GPU code, detrend or benchmark was run.

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 11-1 | 🟠 Medium | ✅ Verified | Row→star counts confirmed; the 5× KIC list was incomplete (5301750 also 5×), now corrected |
| 11-2 | 🟠 Medium | ✅ Verified | No `order by`; the output holds only 4 aggregate keys |
| 11-3 | 🟠 Medium | ✅ Verified | Spread is monotonic from 5.2 to 13.0 %; doc quotes at L1050/L1057; synthetic scatter corrected to 1.7–2.1 % |
| 11-4 | 🟠 Medium | ✅ Verified | W = 33 and cascade needs W ≥ 100; the Kepler gap is only 1.7 %, so the issue is provenance |
| 11-5 | 🟡 Low | ✅ Verified | Docstring premise is wrong; the guess that 0.93 came from the unnormalised run is refuted and was removed |
| 11-6 | 🟡 Low | ✅ Verified | `median_ratio` = k × 0.76882 for every candidate |
| 11-7 | 🔴 High | ✅ Verified | Both sides are 1.4826·MAD of the same detrended array; the callee docstring says "by construction" |
| 11-8 | 🟠 Medium | ✅ Verified | Both statistics scale by one common factor (ratios agree to 1.6e-5); ΔWLS ≤ 1.06 ppm; no null run |
| 11-9 | 🟡 Low | ✅ Verified | `det_p`, the FAP comment and `box_errs` are dead |
| 11-10 | 🟠 Medium | ✅ Verified | Centre-read `a` + zeroed `local_corr` + refined σ ⇒ no-op; diffs are 38/89 MES, not 38/100 |
| 11-11 | 🟠 Medium | ✅ Verified | pid = variant::KIC; last-finished result wins; KIC 3832474 has 3 identical SDEs |
| 11-12 | 🟡 Low | ✅ Verified | Raw e⁻/s; σ-med spans 2.67–219 |
| 11-13 | 🟡 Low | ✅ Verified | max(1, 0.84) = 1 ⇒ one planet passes |
| 11-14 | 🟠 Medium | ✅ Verified | Larger `a` protects dips; threshold = 3 cadences at W = 33 |
| 11-15 | 🟠 Medium | ✅ Verified | Code hazard is real; stored files show no TLS errors, so an actual collision is unproven (corrected) |
| 11-16 | 🟠 Medium | ✅ Verified | Whitened plateau δ(1−ρ) scored against an unwhitened box and koi_depth |
| 11-17 | 🔴 High | ✅ Verified | WLS × 1.2 → 15.90 % against box 17.47 %; quote attribution corrected to the Phase-3 docstring and §9.10 L972–L973 |
| 11-18 | 🟠 Medium | ✅ Verified | 10 vs 3 discordant, exact p = 0.092; different σ models at one threshold |
| 11-19 | 🟡 Low | ✅ Verified | rp = √koi_depth for the LRT against rp = 0.1 for WLS |
| 11-20 | 🔴 High | ✅ Verified | Reproduced exactly at 1 %; at 5 % the perfect detrender gives 16.55/40.48 %, matching the stored row |
| 11-21 | 🟠 Medium | ✅ Verified | 0.5 d/cval 5 vs 0.65 d/cval 3 vs wotan default with gap splitting |
| 11-22 | 🟡 Low | ✅ Verified | Text and comments confirmed; RAM estimate corrected from 1.7 GB to about 0.9 GB (`t` shared) |
| 11-23 | 🟠 Medium | ✅ Verified | i.i.d. over all cadences; the ratio ≈ σ_MAD/std(pool) by algebra, so the cause is untested and red noise unaddressed |
| 11-24 | 🟡 Low | ✅ Verified | Summary is per-star only; static detrend output discarded; unused import |
| 11-25 | 🟠 Medium | ✅ Verified | 43 better vs 45 worse, sign p = 0.92, Wilcoxon p = 0.20; LD coefficients are fixed, not fitted (nuance) |
| 11-26 | 🟡 Low | ✅ Verified | 89/89/89 flags, so the subset equals the full set |
| 11-27 | 🟠 Medium | ✅ Verified | 38 values (13 MES) and 17 SDE differ; the 35/200 σ mismatch between the σ scripts corroborates it |
| 11-28 | 🟠 Medium | ✅ Verified | 9 scripts hard-code cuda; all use a single segment |
| 11-29 | 🟡 Low | ✅ Verified | No-op hook; latent, since no stored JSON contains NaN or Infinity |

**Counts:** 29 issues: 29 ✅ verified, 0 ❌ refuted, 0 ⚠️ unclear. Severity: 3 🔴 high (11-7, 11-17, 11-20), 16 🟠 medium and 10 🟡 low. No severity was changed.

**Corrections made in place:**
- 11-1: the list of KICs that appear several times.
- 11-3 and the `sigma_calibration_test` output: within-cell std is 0.0136–0.0170, i.e. 1.7–2.1 %.
- 11-5: the claimed origin of the "0.93".
- `sigma_per_star_calibration` output: the static column agrees with the sweep to 0.3 %, not to every digit (medians 0.9825 vs 0.9833).
- Tier-4a output: the A-vs-baseline difference counts are out of 89 rows with a MES, not 100.
- 11-15: the concurrency evidence.
- 11-17: the source of the quote.
- fig1 table: the UMI cell at 1 % is 20.4, not 20.5.
- fig1: the 69.4 % figure is specific to 1 % depth.
- 11-20: the matching simulation at 5 % depth.
- 11-22: the RAM estimate.
- 11-25: the note on catalog LD coefficients.
- `sigma_per_star_detection_impact` walkthrough: added the `med_finite` helper.

**Walkthrough spot-checks** (✓ = matches the source):
- `sigma_asymmetry_sweep.py`:
  - ✓ `ASYMMETRIES` at L43;
  - ✓ `--n-stars 100` at L89;
  - ✓ star loop inside the asymmetry loop (L98/L102);
  - ✓ skip below 500 points at L104;
  - ✓ 44,604 Q15 files on disk.
- `sigma_calibration_test.py`:
  - ✓ `N_STARS/L/CADENCE_MIN` at L30–L32;
  - ✓ `SEED` at L43;
  - ✓ one shared RNG at L68;
  - ✓ W = 469 at 2 min;
  - ✓ no `default=` hook (L120).
- `sigma_constant_sweep.py`:
  - ✓ default 80 at L78;
  - ✓ hard-coded cuda at L82;
  - ✓ normalisation at L107–L110;
  - ✓ candidate list at L160–L162.
- `sigma_per_star_calibration.py`:
  - ✓ `STATIC_CAL` at L85;
  - ✓ two detrends at L99/L101;
  - ✓ reference taken from `det_s` at L103/L121.
- `sigma_per_star_detection_impact.py`:
  - ✓ `LD` at L39;
  - ✓ the redundant σ replacement at L103;
  - ✓ `depth_ref` floor at L146;
  - ✓ `THR` at L183.
- `shape_aware_validation.py`:
  - ✓ no `lstrip` at L66;
  - ✓ warm-up on `planets[0]` at L180;
  - ✓ wipe at L186–L189;
  - ✓ `chunksize=2` at L238;
  - ✓ `len(per_planet)` used as the denominator at L274/L277;
  - ✓ 11 rows with no MES.
- `autocorr_penalty_validation.py`:
  - ✓ variants at L21–L25;
  - ✓ rename at L35–L40;
  - ✓ 51 × 29.4 min ≈ 25 h.
- `ld_detector_validation.py`:
  - ✓ constants at L34–L35;
  - ✓ warm-up at L90–L98;
  - ✓ `sigma_for_ld` not divided by `d_med` at L136;
  - ✓ 89 of 100 rows kept.
- `ld_injection_depth.py`:
  - ✓ `DATA_DIR` missing (`sector_6` is absent and there are no `_s0006` files in Celix `fits/`);
  - ✓ QUALITY mask 3455 at L53;
  - ✓ P/T14/epoch draws at L219–L221;
  - ✓ 24,000 runs with no error rows.
- `phase3_gls_uncertainty_bootstrap.py`:
  - ✓ `N_BOOTSTRAP` = 200 but the stored run used 300;
  - ✓ `SEED` at L40;
  - ✓ `sub_rng` drawn per planet at L217;
  - ✓ residuals taken over all cadences at L142.
- `phase3_per_planet_ld_validation.py`:
  - ✓ per-star mode at L138–L139;
  - ✓ `depth_ref` floor at L144;
  - ✓ subset condition at L239;
  - ✓ LD detection counts 48/48, medians 8.43/8.50.
- Result files: ✓ every size, `generated` stamp, top-level key list and row/KIC count in the table.

**Coverage:** every assigned script has its own section, and each walkthrough covers all of its top-level and nested functions. The result-file table covers all 11 outputs.

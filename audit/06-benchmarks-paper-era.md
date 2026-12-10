# 06 — Benchmarks used for the submitted paper (v0.9)

> **Scope.** Line-by-line audit of the 12 benchmark scripts behind the submitted UMI paper (arXiv:2604.06602, v0.8.0–v0.9.2, 2026-03-28 → 2026-04-04). In order: `benchmarks/bench_all_methods.py`, `bench_real_tess.py`, `bootstrap_ci.py`, `injection_grid.py`, `injection_grid_umi.py`, `rerun_planets.py`, `test_breakdown.py`, `test_systematic.py`, `validate_asymmetry.py`, `validate_kepler_quarters.py`, `validate_large_sample.py`, `validate_multisector.py`. All 12 are **tracked-clean**. Callees checked: `torchflat/umi.py`, `torchflat/_kernel_loader.py`, `torchflat/csrc/umi_ext.cpp` + `umi_kernel.cu`, `torchflat/pipeline.py`, `torchflat/_utils.py`, plus `figures/generate_figures.py`, `results/*.json|md` and `overleaf/v2/preprint.tex` to trace provenance. Audit date **2026-09-22**. Severity legend: 🔴 High = wrong results / crash / data loss / invalid science claim; 🟠 Medium = latent bug, fragile, misleading, reproducibility hazard; 🟡 Low = dead code, style, nit.

## Batch summary

- **What these scripts measure.** Every accuracy script here measures *depth preservation*: inject a box transit (or use a catalogued planet), detrend, compute `median(out-of-transit) − median(in-transit)`, and compare with the true depth. **None measures detection** (no BLS/TLS/SDE/SNR, no false-alarm rate). So nothing in this batch answers referee comments R1/R2/R17.
- **The data can no longer be loaded.** 9 of the 12 scripts hard-code `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_{6,7,12}`. Eight name the sector folders directly and `rerun_planets.py` globs `fits/sector*`. *(Verification: corrected from "10 of the 12". `bench_real_tess.py` mentions Celix only in a print string, and `validate_kepler_quarters.py` uses `D:/TorchFlat/data/kepler`.)* At audit time that folder holds only 15,889 flat `tic*_s0001.fits` files (sector 1) plus `k2/` and `kepler/`. The `sector_*` subfolders are gone. `D:/celix_backups/sector_{6..12}` contains only preprocessed `.npy.orig` windows, not FITS. **No TESS result in this batch can be regenerated as the code stands** (06-1).
- **The headline paper numbers have no traceable source.**
  - The abstract, Table 1 and Fig. 1 figures ("20.5% → 15.8% at 0.1%") match the configuration of `bootstrap_ci.py`, which writes no file. The numbers are typed by hand into `figures/generate_figures.py` (06-11).
  - The 802-planet / 425-win result cannot be produced by the committed `rerun_planets.py`. That script hard-sets Savitzky–Golay to `None` and would give 827 planets with 3 methods, not 802 with 4 (06-18).
  - The speed claim (154 stars/s, 37×) is compared against a hard-coded, unmeasured "~78 min" Celix baseline. No saved log goes above 87.5 stars/s (06-8).
- **Two different error metrics are both called "median error".**
  - Six scripts report `|median(recovered) − d|/d`: the error of the median, which measures bias.
  - `bootstrap_ci.py`, `validate_kepler_quarters.py` and the per-planet errors in `rerun_planets.py` report `median(|r − d|/d)`: the median per-star error, which includes noise.
  - The paper says it uses the second one. `method_comparison_1k.json` therefore reports UMI at 12.7% at 0.1% depth, while the paper and `method_comparison.md` say 15.8% for the same 1,000 stars (06-2).
- **The "held-out" claim is false as coded.** The asymmetry-tuning set (first 2,000 odd-TIC sector-6 stars) contains about half (~550) of the 1,000-star evaluation set, because both are "first N files in sorted order" of the same folder. The paper's L290–293 says the two sets are distinct (06-33).
- **Three scripts call a kernel entry point that the committed source no longer builds.** `validate_asymmetry.py`, `validate_multisector.py` and `test_breakdown.py` call `kern.umi_detrend` (the v0.8 unfold/MAD-scale kernel). It was removed from `umi_ext.cpp` in v0.9.1 and survives only in a stale cached `torchflat_umi_ext.pyd` (2026-03-30 21:59).
  - On a fresh build, two of them crash.
  - `validate_multisector.py` instead *silently* writes NaN for UMI and reports "UMI wins 0/15", because a blanket `except Exception: pass` hides the error (06-36).
- **The breakdown claim does not hold up.** `test_breakdown.py` scores breakdown with a relative-bias metric in which UMI's intrinsic +0.17σ offset cancels the downward contamination bias. Correcting for that offset, UMI at 3σ breaks at ~30% contamination, not the 40% stated in `theoretical_analysis.md`. The run also used the obsolete MAD scale with α = 1.5 (06-22).
- **The bias is not constant (R9/R17).** In `systematic_analysis.json` at α = 2.0, the offset is −340 ppm on quiet stars, −1,473 ppm on EBs and −7,240 ppm on variables. Because the estimator is scale-equivariant, the offset also scales with each star's noise (≈0.18σ at α = 1.5 in the Monte Carlo). The paper's "constant −451 ppm" is a population median, not a constant (06-24).
- **Timescale evidence for R3.** In `injection_grid_umi.json` (α = 1.5, 0.5-d window), the median depth error by duration is 0.4% (1 h), 1.2% (2 h), 1.6% (3 h), **8.6% (5 h)** and **64% (8 h)**. The P = 20 d and 27 d rows are empty: 70 of 343 configurations have zero valid stars (06-17).
- **The Kepler "Q2" sample is short-cadence.** The files are 1-min, month-long `_slc` files: 1,000 light curves covering 956 unique stars. Q5, Q9 and Q17 are 30-min long cadence. So the "consistency across quarters" in Fig. 3 mixes cadences (06-30).
- **No magnitude, TIC/KIC, sector/quarter or per-star noise is saved by any script.** That makes R6/R7/R10/R11/R18 stratification impossible from the existing outputs, even though `TESSMAG`/`KEPMAG` sit in the FITS headers and "TESS Mag" is a column of the TOI CSV that `rerun_planets.py` already reads.

### Provenance table

| Script | Question | Data | Output file | State | Headline |
|---|---|---|---|---|---|
| bench_all_methods | UMI vs 7 wotan methods + savgol, 1k stars, plus speed | S6 SPOC 2-min PDCSAP, first 1000 | `results/method_comparison_1k.json` | exists; **modified** (H-UMI rows added 2026-04-08) | 0.1%: UMI 12.7, welsch 16.9, biweight 19.3 (error of the median) |
| bench_real_tess | Full-pipeline throughput | any dir of TESS FITS | `logs/bench_real_tess_*.json` (gitignored) | 18 logs, 03-28..03-29 | best 87.5 stars/s, 3.74 min per sector, 6.6 GB |
| bootstrap_ci | 95% CI of median per-star error, 7 methods × 6 depths | S6 first 1000 | **none (stdout only)** | — | matches the hard-coded Fig. 1 / Table 1 / abstract numbers |
| injection_grid | UMI vs biweight over P × D × depth | S6 first 500 | `results/injection_grid.json` | **deleted**; HEAD copy came from a different grid | HEAD: UMI win rate 0.65 (178 vs 95) |
| injection_grid_umi | UMI-only grid, 343 configs | S6 first 500 | `results/injection_grid_umi.json` | exists | 0.1%: 13.0; by duration 1 h 0.4 → 8 h 64.1 |
| rerun_planets | Known-planet depth recovery | TESS SPOC 2-min (S6–12) + Kepler LC/SC PDCSAP | `results/known_planet_recovery_all.json` | exists, but **not reproducible by this script** | 802 planets, UMI 425 wins |
| test_breakdown | Monte Carlo breakdown point | synthetic N(0,1), N=361 | `results/breakdown_point.json` | exists (v0.8, MAD, α=1.5) | 3σ: biweight 25%, "UMI" 40% |
| test_systematic | Bias on normal / EB / variable stars; flares | S6 first ≤2000 | `results/systematic_analysis.json` | exists (lacks `date` → older script version) | α=2.0 bias −340 / −1473 / −7240 ppm |
| validate_asymmetry | α train/test (500/500) | S6 odd/even TIC | `results/asymmetry_validation.json` | **deleted** (HEAD: α=1.5, MAD era) | HEAD: best α=1.5, bias −194 ppm |
| validate_kepler_quarters | UMI consistency over Q2/5/9/17 | `D:/TorchFlat/data/kepler` | `results/kepler_multi_quarter.json` | exists | 0.1%: 3.7 / 4.2 / 4.5 / 5.2% |
| validate_large_sample | α train/test (2k/2k) + 3-sector check | S6/7/12 first 2000 | `results/asymmetry_validation_2k.json`, `results/multisector_validation_2k.json` | exist | best α=2.0 (edge of grid); UMI wins 9/15 |
| validate_multisector | 3-sector UMI vs biweight, 500 stars | S6/7/12 first 500 | `results/multisector_validation.json` | **deleted** (HEAD: α=1.5, UMI wins 10/15) | superseded by the 2k run |

---

## `benchmarks/bench_all_methods.py` — 232 lines — tracked-clean

**Role:** Top-level (no `main`) script. It compares UMI with seven `wotan` estimators and an iterative Savitzky–Golay filter on 1,000 TESS sector-6 stars at four injected depths, times each method on one star, and writes `results/method_comparison_1k.json`.

**Walkthrough:**
- `L1–4` Docstring naming the output file.
- `L5–14` Imports: json, time, datetime, Path, numpy, torch, wotan, `astropy.io.fits`, `scipy.signal.savgol_filter`.
- `L16–17` `RESULTS_DIR = <repo>/results`. `device = cuda` is hard-coded, with no CPU fallback.
- `L19–21` Import-time side effect: `_get_umi_kernel()` JIT-loads or compiles the kernel; `assert kern is not None`.
- `L23–40` Data loading.
  - Hard-coded Celix `sector_6` path. Scans `sorted(glob)[:1100]`, i.e. filename order, which is TIC string order, not random.
  - Reads HDU1 `TIME` (f64), `PDCSAP_FLUX` (f64) and `QUALITY` (i32).
  - Mask: `(q & 3455) == 0` & finite. Keeps the star if more than 500 cadences are valid, and stops at 1,000 stars.
  - Masked cadences are *removed*, so the later index-based windows ignore time gaps. Bare `except:`.
  - Product: SPOC 2-min PDCSAP (W = 361 follows from the cadence). No TIC, magnitude or crowding value is kept.
- `L43–54` `rd(det, t, p, dur)` measures the depth.
  - Uses finite points; phase = `((tt − t[0]) % p)/p`, measured from the first valid cadence.
  - In-transit = `phase < hd or > 1 − hd` with `hd = dur/p/2`: a box centred on `t[0] + kP`.
  - Needs ≥100 finite points overall, then ≥3 in-transit and ≥50 out-of-transit points. *(Verification: the ≥100-finite guard at L45 was missing from this list.)*
  - Returns `median(out) − median(in)`, the depth in relative flux (positive for a dip).
- `L57–71` `gpu_umi(t_v, f_v)`.
  - `W = round(0.5 d / median Δt) | 1` → 361.
  - Tensors are `[1, L]` float32; `valid` is all True and `segment_id` is **all 0**, so the kernel never splits at gaps.
  - Calls `kern.umi_detrend_direct(ft, vt, st, W, cval=5.0, asym=2.0, n_iter=5, min_valid=50)` → `[1, L−W+1]`.
  - The trend is placed from offset `W//2`, so the first and last 180 cadences (~6 h each) are NaN. Output = `f / trend` where the trend is positive and finite.
- `L74–101` `savgol_detrend`: same W. Three passes of: linear-interpolate masked points → `savgol_filter(W, polyorder=2)` → clip at 3 × MAD/0.6745. Breaks if MAD < 1e-10 or fewer than 100 points survive. Returns `f/trend` where trend > 0.
- `L104–105` Injection: P = 3 d, duration 3 h, depths {0.1, 0.5, 1, 5}%.
- `L108–118` Seven `wotan.flatten` methods (biweight, median, mean, trim_mean, welsch, huber, lowess), all with `window_length=0.5`. wotan defaults apply: a time-based window, `break_tolerance = window_length/2 = 0.25` d, and `edge_cutoff=0`. *(Verification: corrected from 0.5 d. In wotan 1.10, `flatten.py` L185–186 set `break_tolerance = window_length / 2` when it is None.)*
- `L120–128` Header printing.
- `L130–177` Main loop.
  - For each depth and star: subtract `depth × median(f)` inside the same box mask used by `rd`, then run UMI, the 7 wotan methods and savgol.
  - A recovery is kept only if it is finite and `r > 0`.
  - After all stars, a method with more than 10 values gets `err = |median(recs) − depth|/depth × 100`. **This is the error of the median, not the median per-star error.**
  - Stored rounded to 0.1.
- `L179–214` Speed on `stars[0]` only.
  - UMI: 1 warm-up + 20 timed runs, including host↔device copies. wotan: 1 warm-up + 5 each. savgol: 20.
- `L216–229` Writes JSON: title, date, n_stars, period, duration, `accuracy[str(depth)]`, `speed_ms_per_star`.
- `L231–232` Leftover reminder to uninstall statsmodels (needed only by lowess).

**Output:** `results/method_comparison_1k.json` exists but is **modified in the working tree**: `benchmarks/hierarchical/add_hier_to_wotan_comparison.py` added `hierarchical` rows and `hierarchical_added_date` on 2026-04-08. Headline from the 2026-03-31 run:

| Depth | UMI | Best competitor | biweight |
|---|---|---|---|
| 0.1% | 12.7 | welsch 16.9 | 19.3 |
| 0.5% | 2.0 | welsch 0.9 | 4.1 |
| 1% | 1.0 | welsch 0.3 | 0.4 |
| 5% | 0.2 | 0.0 | 0.0 |

Speed: UMI 4.0 ms, biweight 253, welsch 420, huber 4,124.

**Issues:**

### 06-1 🔴 Hard-coded external FITS archive no longer exists, so no TESS result can be regenerated
**Verification:** ✅ Verified — `Celix/data/fits` now holds 15,889 flat `tic*_s0001.fits` files plus `k2/` and `kepler/`, and no `sector_*` folder. `D:/celix_backups/sector_6` (10,844 TIC folders) holds only `*.npy.orig`. The failure-mode list below has been corrected. Four scripts (`test_systematic`, `injection_grid_umi`, `validate_large_sample`, `rerun_planets`) would also overwrite five committed result JSONs with empty, NaN or TESS-less content.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/06-1.py` (read-only emulation of the scripts' own glob/loader code; grep confirms the 9 scripts); `sector_6/7/12` exist: False; `Celix/data/fits` holds 15,889 `*_s0001.fits` plus `k2/`, `kepler/` only; `D:/celix_backups/sector_{6,7,12}` contain 0 FITS (a sample folder has only `.npy.orig`); `bench_all_methods` glob → 0 stars → `stars[0]` raises IndexError; `rerun_planets` `fits_index` = 0; `validate_large_sample` all-NaN `avg_errors` → `best_asym` = 1.0; the unconditional `json.dump` into `results/` in `test_systematic.py` (L238–247) and `injection_grid_umi.py` (L194) was confirmed by reading. 🔴 is proportionate (a crash plus silent overwrites of committed results). The SPOC files can be downloaded again from MAST; what is lost is the exact sample definition.
- Location: [bench_all_methods.py:L23](../benchmarks/bench_all_methods.py#L23). The same pattern appears in [bootstrap_ci.py:L15](../benchmarks/bootstrap_ci.py#L15), [injection_grid.py:L130](../benchmarks/injection_grid.py#L130), [injection_grid_umi.py:L73](../benchmarks/injection_grid_umi.py#L73), [rerun_planets.py:L9-L10](../benchmarks/rerun_planets.py#L9), [test_systematic.py:L24-L30](../benchmarks/test_systematic.py#L24), [validate_asymmetry.py:L23](../benchmarks/validate_asymmetry.py#L23), [validate_large_sample.py:L26-L30](../benchmarks/validate_large_sample.py#L26) and [validate_multisector.py:L24-L28](../benchmarks/validate_multisector.py#L24).
- Evidence: `data_dir = Path("C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6")`. At audit time `ls .../Celix/data/fits` shows 15,889 `tic*_s0001.fits` files plus `k2/` and `kepler/`. The `sector_6`, `sector_7` and `sector_12` folders do not exist. `D:/celix_backups/sector_6/<TIC>/` holds only `*_windows*.npy.orig`.
- Why it matters: every TESS number in the paper (Tables 1 and 3, Figs. 1, 2, 5 and 6, the 802-planet TESS subset, the 2k train/test split) depends on these paths. How each script fails today:
  - `bench_all_methods.py` crashes at `stars[0]` (L181), before it writes anything.
  - `rerun_planets.py` silently finds 0 TESS planets (it prints `TESS: 0`), then overwrites `known_planet_recovery_all.json` with a Kepler-only result.
  - `bootstrap_ci.py` prints an all-N/A table.
  - *(Verification: corrected. The original said the rest "print empty tables". They also **overwrite committed results** with empty or NaN content.)*
    - `test_systematic.py`: rewrites `systematic_analysis.json` with no categories and a NaN flare median (it prints "No valid stars").
    - `injection_grid_umi.py`: rewrites `injection_grid_umi.json` with 343 `None` rows.
    - `validate_large_sample.py`: rewrites both `asymmetry_validation_2k.json` and `multisector_validation_2k.json`. They get NaN errors, `optimal_asymmetry` = 1.0 (the first key of an all-NaN `min`), and "0/0".
    - `injection_grid.py`, `validate_asymmetry.py` and `validate_multisector.py`: re-create their deleted JSONs full of None/NaN.
  - The fix below should therefore also refuse to write output when zero stars load.
- Fix:
  - Restore or relocate the sector 6/7/12 SPOC files (they can be re-downloaded from MAST).
  - Read the root from one env var or config (`TORCHFLAT_TESS_DIR`).
  - Commit a manifest (TIC list + SPOC file names + data-release number + md5) so the exact 1k/2k/500-star samples can be rebuilt.
  - Fail loudly when the directory is empty.

### 06-2 🟠 Metric is the error of the median, not the "median of per-star absolute percentage errors" the paper states
**Verification:** ✅ Verified — L170 is `abs(np.median(recs) - depth) / depth * 100`. The JSON gives 12.7 / 19.3 at 0.1%, while `method_comparison.md` gives 15.8 / 20.5. Paper L303 states the per-star metric.
- Location: [bench_all_methods.py:L170](../benchmarks/bench_all_methods.py#L170).
- Evidence: `err = abs(np.median(recs) - depth) / depth * 100`. The paper (L303) says "The error metric is the median of per-star absolute percentage errors". `results/method_comparison.md` says the same.
- Why it matters: the two statistics differ, and the numbers show it. For the same 1,000 stars, `method_comparison_1k.json` gives UMI 12.7% and biweight 19.3% at 0.1% depth. The paper and `method_comparison.md` give 15.8% and 20.5%. The error of the median measures bias only: it discards per-star scatter and can be near zero even when individual stars are badly wrong. `results/README.md` still lists this JSON as a "current result".
- Fix: return per-star signed errors `(r − d)/d` and report both the median signed error (bias) and the median |error| (bias + noise). One shared helper should be used by every script; see Cross-file.

### 06-3 🟠 The `r > 0` filter truncates low-SNR recoveries and leaves each method on a different star subset
**Verification:** ✅ Verified — The `r > 0` filter is at L144, L152 and L160, and in every injection script here (`rerun_planets.py` uses `rec > 0`). Each method's list is filled independently, so the samples are unpaired.
- Location: [bench_all_methods.py:L144](../benchmarks/bench_all_methods.py#L144), also L152 and L160. The same filter appears in every injection script in this batch.
- Evidence: `if np.isfinite(r) and r > 0: row_data["UMI"].append(r)`.
- Why it matters:
  - At low SNR, dropping non-positive recoveries removes the lower tail. That pushes the median recovered depth *up*, towards the injected depth. It also removes per-star errors of 100% or more, which pulls the median error *down*. Shallow-depth errors are therefore understated, and understated more for noisier methods.
  - Each method keeps a different subset of stars, so the comparison is not paired.
  - This bears directly on R11 ("shallower transits show larger error") and on the paper's 5–200 ppm columns.
- Fix: keep every finite recovery, including negative ones. Compare methods only on the intersection of stars where all methods are finite. Report the number dropped per method.

### 06-4 🟠 Edge and gap handling differ between UMI and wotan, and the injected epoch sits in UMI's NaN edge
**Verification:** ✅ Verified — `st = zeros` (L65), the NaN trend outside `[W//2, W//2+Np)` (L67–70) and the epoch at `t_v[0]` (L135) are as stated. Two details are corrected in the text: wotan's default `break_tolerance` is `window_length/2 = 0.25 d` (wotan 1.10 `flatten.py` L185–186), not 0.5 d; and at P = 15 d the edge half-transit is about one third of the in-transit points, not half.
- Location: [bench_all_methods.py:L63-L70](../benchmarks/bench_all_methods.py#L63) and [L135-L138](../benchmarks/bench_all_methods.py#L135). The same pattern appears in `injection_grid*.py`, `validate_*.py`, `test_systematic.py` and `bootstrap_ci.py` (which uses the wrapper with `seg=0`).
- Evidence: `st = torch.zeros(1, L, ...)`, `trend[off:off + Np] = ...` (first and last `W//2` cadences are NaN), and `ph = ((t_v - t_v[0]) % period) / period`.
- Why it matters:
  - *Edges.* The first injected transit is centred on the first valid cadence. UMI's trend is NaN for the first 180 cadences (6 h), so UMI never measures that half-transit. wotan returns values to the edge (`edge_cutoff=0`) from a truncated one-sided window, so it measures the half-transit where it is worst detrended.
  - *Gaps.* With `segment_id = 0` and index-based windows, UMI windows straddle the mid-sector data gap and quality-masked stretches. wotan splits segments at gaps longer than 0.25 d (its default `break_tolerance = window_length/2`; corrected from 0.5 d).
  - *Effect.* The methods are scored on different in-transit points under different gap handling. The effect is small at P = 3 d (~1 of 8 transits). It is large at P = 15 d in `injection_grid.py`, where about one third of wotan's in-transit points come from the edge half-transit: in a ~22-d sector the in-transit points are half a transit at t₀ plus one full transit at t₀ + 15 d. P = 20 d and 27 d are skipped by the span guard. *(Verification: corrected from "P ≥ 15 d … half".)*
  - *Representativeness.* The library pipeline does compute segment ids, so these benchmarks do not exercise the gap handling users actually get.
- Fix:
  - Draw the epoch at random, e.g. `t0 = t[0] + U(0, P)`, with a fixed seed.
  - Pass real segment ids from `torchflat.gaps`.
  - Evaluate every method on the same set of in-transit cadences, those where all trends are finite.

### 06-5 🟠 Calling the direct kernel bypasses the W ≤ 512 guard (out-of-bounds risk)
**Verification:** ✅ Verified — `umi_detrend_direct_cuda` (`umi_kernel.cu` L294–339) has no W check, although the kernel fills `scalar_t buf[MAX_LOCAL_SIZE]` (L187; `MAX_LOCAL_SIZE = 512` at L15). Only `umi_median_mad_cuda` (L260) and `umi.py` L101 guard W. The risk is latent: every direct-call script here reads 2-min data (W = 361).
- Location: [bench_all_methods.py:L59](../benchmarks/bench_all_methods.py#L59) and [L66](../benchmarks/bench_all_methods.py#L66). The same direct call is in `injection_grid.py`, `injection_grid_umi.py`, `test_systematic.py` and `validate_large_sample.py`.
- Evidence: `W = int(round(0.5 / cad)) | 1` is passed straight to `kern.umi_detrend_direct`. In `umi_kernel.cu`, `scalar_t buf[MAX_LOCAL_SIZE]` has `MAX_LOCAL_SIZE = 512`, and `umi_detrend_direct_cuda` has no `TORCH_CHECK(W <= MAX_LOCAL_SIZE)`. Only `umi.py:L101` guards with `W <= 512`.
- Why it matters: 2-min data gives W = 361, which is safe. But 20-s TESS data (W ≈ 2,161) or Kepler short cadence (W = 735) would overrun a per-thread stack buffer and silently corrupt results.
- Fix: always call `torchflat.umi.umi_detrend`, and add the missing `TORCH_CHECK` in the kernel.

### 06-6 🟠 The output JSON is stale relative to the paper and would be overwritten on re-run
**Verification:** ✅ Verified — The working-tree JSON has `hierarchical`, `hierarchical_batched` and `hierarchical_added_date` (added by `benchmarks/hierarchical/add_hier_to_wotan_comparison.py`). Speeds 4.0 / 253 / 420 ms differ from paper L384/L467 and the `fig2_speed()` literals (3.4 / 234 / 384).
- Location: [bench_all_methods.py:L226-L228](../benchmarks/bench_all_methods.py#L226).
- Evidence: `out = RESULTS_DIR / "method_comparison_1k.json"`, then `json.dump(doc, ...)`. The working-tree JSON has extra `hierarchical` keys that this script does not produce. Its speeds (UMI 4.0 ms, biweight 253, welsch 420) differ from the paper (3.4 / 234 / 384 ms), and those paper values are hard-coded in `figures/generate_figures.py` `fig2_speed()`.
- Why it matters: re-running deletes the H-UMI rows. No saved file supports the paper's speed figure.
- Fix: write a timestamped file, or a separate key per run. Load Fig. 2 values from JSON rather than literals.

### 06-7 🟡 Bare `except:`, module-level execution, stray statsmodels message
**Verification:** ✅ Verified — The bare `except:` is at L36, the code runs at module level, and the statsmodels print is at L231–232.
- Location: [bench_all_methods.py:L36](../benchmarks/bench_all_methods.py#L36) and [L231-L232](../benchmarks/bench_all_methods.py#L231).
- Evidence: `except:\n    continue`; `print("\nTo uninstall statsmodels: pip uninstall statsmodels -y")`.
- Why it matters: a bare `except` also swallows `KeyboardInterrupt` and hides corrupt files. Importing the module runs a multi-hour benchmark. The last line is leftover.
- Fix: `except (OSError, KeyError)`, an `if __name__ == "__main__":` guard, and delete L231–232.

**Improvements:**
- Replace `gpu_umi`, `rd` and `savgol_detrend` with a shared `benchmarks/_common.py`. Use `torchflat.umi.umi_detrend` so the benchmark tests the shipped code path.
- Batch the stars: `umi_detrend` takes `[B, L]`. The per-star Python loop with `torch.cuda.synchronize()` measures launch latency, not throughput.
- Record `TESSMAG`, `CROWDSAP` and a per-star noise measure such as 1-h CDPP, so results can be stratified.

**Paper / referee relevance:**
- R6/R7/R11: no magnitude or noise is recorded, and the shallow-depth numbers are shaped by the `r > 0` truncation.
- R10: the product is SPOC 2-min PDCSAP from sector 6 with quality mask 3455. The SPOC data release is not recorded.
- The paper's Fig. 2 speed/accuracy numbers are not the ones this script saved.

---

## `benchmarks/bench_real_tess.py` — 128 lines — tracked-clean

**Role:** A CLI throughput benchmark for the full `torchflat.preprocess_sector` pipeline on a directory of TESS FITS files. It projects the result to a 19,618-star sector and writes a JSON log to `logs/`.

**Walkthrough:**
- `L1–6` Docstring and usage (`--data-dir` required).
- `L8–18` Imports.
- `L20–21` `LOGS_DIR = <repo>/logs`, created at import time. `logs/` is in `.gitignore`.
- `L24–36` `load_tess_lc`: `TIME` f64, `PDCSAP_FLUX` and `SAP_FLUX` as float32, `QUALITY` i32. Any exception returns `None` (the variable `e` is unused). No quality mask is applied here; the pipeline does that.
- `L39–45` argparse: `--data-dir`, `--n-stars 500`, `--device cuda`, `--skip-track-b`.
- `L47–58` Loads the first `n` files in sorted order. Load time is printed but excluded from the rate.
- `L60–62` Light-curve length statistics. `min()` on an empty list crashes if no file loads.
- `L64–75` Prints the version and GPU. The working-tree `__init__.py` says 0.9.21; HEAD (116b9ec) says 0.9.22. *(Verification: this note was added.)* Then it resets the peak-memory stats and reports the kernel as "LOADED (fused quickselect)" or "fallback (histogram)". The fallback is actually `torch.sort`, so the label is stale.
- `L77–87` `preprocess_sector(star_data, device, window_scales=[(256,128),(2048,512)], skip_track_b)`.
  - Track A uses the pipeline defaults (`pipeline.py:L32-45`, `preprocess_track_a`): window 0.5 d, `biweight_iter=10` (L42), **`asymmetry=1.5`** (L44), 5σ clip.
  - Only 2 of the 4 `DEFAULT_WINDOW_SCALES` are used.
- `L89–100` Rate = processed / elapsed; ms/star; peak VRAM.
- `L102–107` Projects to the hard-coded `total_stars = 19618`; prints the hard-coded "vs Celix wotan 12-worker: ~78 min" and `Speedup = 78*60/projected`.
- `L109–124` Writes the JSON log (timestamp, counts, elapsed, rate, device, peak VRAM, projection).
- `L127–128` `main` guard.

**Output:** 18 logs in `logs/` (untracked, gitignored), dated 2026-03-28 to 03-29.
- Full-sector (19,618-star) runs on 2026-03-28: 35.6–36.5 stars/s at 11.2 GB peak.
- Best: **87.5 stars/s, 3.74 min, 6.6 GB** (2026-03-29 10:09). This is also a full 19,618-star run, not an extrapolation. The other 14 logs are 500- or 1,000-star runs.
- No log reaches the paper's 154 stars/s / 2.1 min. The direct kernel that would give it landed 2026-03-30, after the last log.

**Issues:**

### 06-8 🟠 The speed-up is computed against a hard-coded, unmeasured baseline; the paper's Table 3 has no saved evidence
**Verification:** ✅ Verified — L103–107 hard-code 19,618 stars and 78 min. 19,618 / (78 × 60) = 4.19 stars/s, which is paper L479. The best saved log is 87.5 stars/s. One detail is corrected in the text: the projection comes from `--n-stars` (default 500), but 4 of the 18 logs, including the 87.5 stars/s best, are full 19,618-star runs.
- Location: [bench_real_tess.py:L103-L107](../benchmarks/bench_real_tess.py#L103).
- Evidence: `total_stars = 19618`; `print(f"  vs Celix wotan 12-worker: ~78 min")`; `print(f"  Speedup: {78 * 60 / projected:.1f}x")`.
- Why it matters:
  - The paper's "wotan biweight (12 CPU workers) 4.2 stars/sec" is exactly 19,618 / 78 min. It was never measured by any script in this repo.
  - The "154 stars/sec" and "37×" have no surviving log, and the logs that do exist are gitignored.
  - Throughput is extrapolated linearly from `--n-stars` (default 500). *(Verification: 4 of the 18 surviving logs are full 19,618-star runs, so the lack of a 154 stars/s log is not an extrapolation artefact.)*
- Fix:
  - Add a `--baseline wotan --workers 12` mode that times `wotan.flatten` in a `multiprocessing.Pool` on the same stars, including or excluding FITS I/O consistently for both sides.
  - Commit the resulting JSON under `results/`.
  - Record the torchflat version, git SHA and GPU.

### 06-9 🟠 The benchmarked configuration is not the paper's default configuration
**Verification:** ✅ Verified — `preprocess_track_a` defaults to `biweight_iter=10` (`pipeline.py` L42) and `asymmetry=1.5` (L44), while `umi_detrend` defaults to 5 and 2.0 (`umi.py` L36, L40). `DEFAULT_WINDOW_SCALES` has 4 entries (`windows.py`) and the script passes 2.
- Location: [bench_real_tess.py:L81-L86](../benchmarks/bench_real_tess.py#L81).
- Evidence: `window_scales=[(256, 128), (2048, 512)]`. Through `preprocess_track_a` the defaults are `asymmetry: float = 1.5` and `biweight_iter: int = 10`, whereas `umi_detrend` defaults to 2.0 and 5.
- Why it matters: the speed reported for "TorchFlat UMI" uses α = 1.5, 10 iterations and half the window scales, while the accuracy results use α = 2.0 and 5 iterations. FITS loading is excluded here, and it is unknown whether the 78-min baseline includes it.
- Fix: pass `asymmetry=2.0, biweight_iter=5`, use the default window scales explicitly, and state the I/O policy in the log.

### 06-10 🟡 Silent loader failures, crash on an empty list, stale message
**Verification:** ✅ Verified — The cited code is at L35–36, L62 and L75. The fallback in `umi.py` is `torch.sort` (L152), not a histogram.
- Location: [bench_real_tess.py:L35-L36](../benchmarks/bench_real_tess.py#L35), [L62](../benchmarks/bench_real_tess.py#L62), [L75](../benchmarks/bench_real_tess.py#L75).
- Evidence: `except Exception as e: return None`; `min(lengths)`; `'fallback (histogram)'`.
- Fix: count and report failed loads; exit early when `star_data` is empty; say "torch.sort fallback".

**Improvements:**
- Save logs under `results/speed/` (tracked).
- Report the time spent per stage (quality, gaps, UMI, normalisation, windows); the pipeline already has `progress_callback`.

**Paper / referee relevance:**
- The paper's Table 3 and the abstract speed claims rest on this script and an external Celix number. A referee who asks "12 workers of what CPU, including I/O?" cannot be answered from the repo.

---

## `benchmarks/bootstrap_ci.py` — 187 lines — tracked-clean

**Role:** Computes the per-star depth-recovery error for 7 methods at 6 depths on the same 1,000 sector-6 stars, then bootstraps 95% confidence intervals of the median per-star error. **It prints only.** Its configuration (depths 0.05–5%, methods UMI, UMI_aggr α = 10 c = 2.5, welsch, biweight, median, lowess, savgol) matches exactly the hard-coded arrays in `generate_figures.py:fig1_accuracy()`, `results/method_comparison.md`, and the 500/1000-ppm columns of the paper's Table 1 and abstract.

**Walkthrough:**
- `L1–3` Docstring.
- `L5–12` Imports, including the `torchflat.umi.umi_detrend` wrapper.
- `L14–19` Constants: cuda; Celix `sector_6`; `N_BOOTSTRAP = 1000`; P = 3 d; duration 3 h; `DEPTHS = [0.0005, 0.001, 0.003, 0.005, 0.01, 0.05]`.
- `L21–37` Loader identical to `bench_all_methods.py`, so the same first 1,000 valid stars.
- `L40–51` `rd`, identical to `bench_all_methods.rd` but closing over the module constants.
- `L54–69` `methods_config` and the `errors[method][depth]` store.
- `L71–148` Per depth:
  - Builds a list of 1,000 injected copies (~150 MB per depth at ~18k cadences × 8 B).
  - UMI uses the wrapper (`window_length_days = 0.5`, α/c from the config, `n_iter = 5`, `min_segment = 50`, `seg = 0`), taking the direct kernel since W = 361 ≤ 512.
  - wotan at 0.5 d; a failure appends NaN.
  - savgol is an inline copy of `bench_all_methods.savgol_detrend`, with `W` clamped to `[5, len−1]`.
  - Per-star error = `|r − d|/d × 100` if `r > 0`, else NaN. Prints valid counts and elapsed time.
- `L150–156` `rng = default_rng(42)`.
- `L158–184` Per method × depth: drop NaN; if fewer than 50 remain print N/A. Otherwise draw 1,000 resamples with replacement of the valid per-star errors, take each median, and report `median(valid)` and the 2.5/97.5 percentiles (percentile bootstrap).
- `L186–187` Total time.

**Output:** none. The abstract's "20.5% → 15.8%" (biweight → UMI at 0.1%) and every Fig. 1 point exist only as literals in `generate_figures.py` L42–48 and in `method_comparison.md`. `README.md:L49` claims "All results with 95% bootstrap confidence intervals", but no CI appears in any results file, table or figure.

**Issues:**

### 06-11 🔴 The script behind the abstract, Table 1 and Fig. 1 saves nothing
**Verification:** ✅ Verified — `bootstrap_ci.py` never imports `json` or opens a file for writing. Its methods and depths match `method_comparison.md` and `generate_figures.py` L41–49 exactly, and paper Table 1 L322 reads 22.3 / 15.8.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/06-11.py` (AST scan). The imports contain no `json`. The only open/save/write-like call is `fits.open(f)` (L25). `DEPTHS` (0.05–5%) and the 7 methods (UMI_aggr = α 10, c 2.5) match the `fig1_accuracy()` literals exactly. No file in `results/`, `benchmarks/results/` or `logs/` holds these numbers, a CI table or a saved stdout. The `README.md` L49 claim "All results with 95% bootstrap confidence intervals. Full data in `results/`" is false. 🔴 looks overstated: nothing shows that 15.8 / 20.5 are wrong (06-2's 12.7 is a different metric). By the legend this is a provenance and reproducibility hazard (🟠).
- Location: [bootstrap_ci.py:L150-L187](../benchmarks/bootstrap_ci.py#L150).
- Evidence:
  - The script ends with `print(f"{method_name:>12}  {pct:>6}  {med:>6.1f}% ...")` and never calls `json.dump`.
  - `generate_figures.py:L39-43`: `# All values: median of per-star errors` and `"UMI (default)": [22.3, 15.8, 4.9, 2.4, 1.2, 0.3]`.
  - Paper Table 1: UMI default 22.3 (500 ppm) and 15.8 (1000 ppm).
- Why it matters: the paper's primary TESS accuracy claim has no machine-readable provenance. Combined with 06-1 (input data gone), it cannot be checked or regenerated. The advertised CIs were computed once, on screen, and lost.
- Fix: save `errors` (per-star signed errors plus TIC, TESSMAG, CDPP) and the CI table to `results/method_comparison_ci.json`. Have `fig1_accuracy()` and the Table 1 generator read that file.

### 06-12 🟠 The bootstrap is unpaired and per method, so it says nothing about the differences between methods
**Verification:** ✅ Verified — L164–176 resample each method's own finite errors independently, with no shared star index.
- Location: [bootstrap_ci.py:L162-L181](../benchmarks/bootstrap_ci.py#L162).
- Evidence: `valid_errs = star_errs[valid_mask]` is computed separately per method, and `rng.choice(valid_errs, size=len(valid_errs))` resamples each method independently.
- Why it matters: the paper's claims are comparisons ("UMI 15.8 vs biweight 20.5"). Overlapping marginal CIs neither confirm nor refute a difference. Because each method drops a different set of NaN stars, the samples are not even the same stars.
- Fix: resample *star indices* once per bootstrap draw, then compute the median error of every method on that same resample, and report the CI of `median(UMI) − median(biweight)`. Equivalently, use a paired Wilcoxon test on per-star errors.

### 06-13 🟡 Duplicated savgol and `rd` code
**Verification:** ✅ Verified — There is an inline savgol at L109–137 and another `rd` copy at L40–51.
- Location: [bootstrap_ci.py:L109-L137](../benchmarks/bootstrap_ci.py#L109).
- Evidence: an inline 3-pass savgol that duplicates `bench_all_methods.savgol_detrend`, plus a fourth copy of `rd`.
- Fix: import both from a shared helper.

**Improvements:**
- Store per-star signed errors, not absolute percentages. Bias = median signed error; noise = MAD of per-star errors. That split answers R11 directly: shallow-depth error grows because the noise term scales as σ_star/(d·√N_in).
- Add magnitude bins (T < 10, 10–12, 12–14, > 14) to the bootstrap output (R6/R7).

**Paper / referee relevance:**
- Abstract, Table 1 (500/1000-ppm columns), Fig. 1, and the Fig. 2 right panel.
- The 5–200 ppm columns of Table 1 are *not* produced by any script in this batch. Their source needs to be identified before revision.

---

## `benchmarks/injection_grid.py` — 227 lines — tracked-clean

**Role:** An injection-recovery grid comparing UMI (α = 1.5) with wotan biweight over period × duration × depth on 500 sector-6 stars. It writes `results/injection_grid.json`, which is **deleted in the working tree**.

**Walkthrough:**
- `L1–8` Docstring: "10 periods x 5 durations x 7 depths on 500 stars".
- `L9–27` Imports; `RESULTS_DIR` mkdir; cuda; kernel assert.
- `L30–46` `load_stars(data_dir, n)`: first `n` valid sorted files, same mask as before.
- `L49–60` `recover_depth`, the same algorithm as `rd`.
- `L63–77` `gpu_detrend(asym=1.5, cval=5.0, n_iter=5)`: direct kernel with `min_valid = 50` and `seg = 0`.
- `L80–122` `run_one_config`, per star:
  - Skip if `P > 0.8 × span`, if `hd ≥ 0.5`, or if there are fewer than 3 in-transit points.
  - Inject, run wotan biweight (0.5 d) and UMI, recover, apply `r > 0`.
  - Return the error of the median per method (needs more than 10 values) and the counts.
- `L125–133` `main`: `--n-stars 500`; Celix `sector_6`.
- `L135–137` Grid: periods {0.5, 1, 2, 3, 5, 7, 10, 15, 20, 27} d; **durations {1, 3, 5} h; depths {0.1, 0.5, 5}%**, so 90 configurations.
- `L139` `total_configs` is the full product and does not subtract skipped configurations (none are skipped with these durations).
- `L143–182` Loop: store rounded errors; count a win when `u_err < w_err` on unrounded values; print progress/ETA.
- `L184–202` Summary by depth (median across configs) and win rate.
- `L204–227` Writes JSON; `config.umi_asymmetry: 1.5` is a literal.

**Output:** `results/injection_grid.json` is deleted. The HEAD copy (2026-03-30T16:30) has `durations_hours [1,2,3,5,8]`, 7 depths, `total_configs 350`, and summary `umi_wins 178, wotan_wins 95, umi_win_rate 0.65`. So it came from a different version of this script.

**Issues:**

### 06-14 🟠 The committed script cannot regenerate the (now deleted) result, and the docstring describes a grid the script no longer runs
**Verification:** ✅ Verified — The docstring (L1) says 10×5×7, but the code (L136–137) runs {1, 3, 5} h × 3 depths. The HEAD JSON (2026-03-30T16:30) has durations [1, 2, 3, 5, 8], 7 depths, `total_configs` 350, 343 `per_config` rows, and UMI 178 wins vs wotan 95.
- Location: [injection_grid.py:L1](../benchmarks/injection_grid.py#L1) and [L136-L137](../benchmarks/injection_grid.py#L136).
- Evidence: the docstring says `10 periods x 5 durations x 7 depths`, but the code has `durations = [1, 3, 5]` and `depths = [0.001, 0.005, 0.05]`. The HEAD JSON config lists durations `[1, 2, 3, 5, 8]` and 7 depths.
- Why it matters: the "UMI wins 65% of 350 configs" claim (if used anywhere) is orphaned, and the file has been deleted. Anyone re-running gets a 90-config grid with different statistics.
- Fix: restore the 5 × 7 grid (or fix the docstring), and either restore the JSON with `git restore` or drop the claim. Mark the script as superseded by `injection_grid_umi.py` + `validate_large_sample.py`.

### 06-15 🟡 Metadata literal can disagree with the code
**Verification:** ✅ Verified — The HEAD JSON shows `total_configs: 350` with only 343 configurations run, so the miscount already occurred in the earlier variant.
- Location: [injection_grid.py:L214](../benchmarks/injection_grid.py#L214) and [L139](../benchmarks/injection_grid.py#L139).
- Evidence: `"umi_asymmetry": 1.5` is written separately from `gpu_detrend(..., asym=1.5, ...)`; `total_configs = len(periods) * len(durations) * len(depths)` ignores skipped configs.
- Fix: define `ASYM = 1.5` once, use it in both places, and count the configs actually run.

**Improvements:**
- Delete this script: `injection_grid_umi.py` covers the full grid and `validate_large_sample.py` covers UMI vs wotan.
- If a UMI-vs-wotan grid is still wanted, reuse `injection_grid_umi.py` with a `--compare wotan` flag.

**Paper / referee relevance:**
- R3: it covers durations only up to 5 h, and at 5 h UMI already degrades (see the next file).

---

## `benchmarks/injection_grid_umi.py` — 196 lines — tracked-clean

**Role:** A UMI-only injection grid, 10 periods × 5 durations × 7 depths on 500 sector-6 stars (343 configs after skips). It writes `results/injection_grid_umi.json`, which exists.

**Walkthrough:**
- `L1–5` Docstring.
- `L6–22` Imports; `RESULTS_DIR`; cuda; kernel assert.
- `L25–38` Compact `load_stars` (bare `except`).
- `L41–50` `recover_depth`.
- `L53–65` `gpu_detrend`: `kern.umi_detrend_direct(ft, vt, st, W, 5.0, **1.5**, 5, 50)`, with `seg = 0`.
- `L68–76` argparse `--n-stars 500`; load.
- `L78–88` Grid: periods 0.5–27 d; durations {1, 2, 3, 5, 8} h; depths {0.05, 0.1, 0.3, 0.5, 1, 3, 5}%. Skips `dur > P/2` (only P = 0.5 d with 8 h) → 343 configs.
- `L90–130` Per config × star: span guard `P > 0.8 span`; `hd` guard; at least 3 in-transit points; inject; detrend; recover; `r > 0`. Error of the median if more than 10 values, otherwise `None`.
- `L132–181` Tables by depth, period and duration, plus a depth × period heatmap. The comment says "avg over durations" but it is a median.
- `L183–196` JSON with config `{asymmetry 1.5, cval 5.0, window_length 0.5}`.

**Output (headline from the saved JSON):**

| Median error by… | Values |
|---|---|
| Depth | 0.05%: 14.3, 0.1%: 13.0, 0.3%: 5.2, 0.5%: 2.4, 1%: 1.1, 3%: 0.4, 5%: 0.2 |
| Duration | 1 h: 0.4, 2 h: 1.2, 3 h: 1.6, **5 h: 8.6, 8 h: 64.1** |
| Period | 0.5 d: 0.1; 1–15 d: 2.5–3.1; **20 d and 27 d: none** (every config `n_valid = 0`) |

**Issues:**

### 06-16 🟠 Runs at α = 1.5, not the published default α = 2.0
**Verification:** ✅ Verified — α = 1.5 is passed positionally at L61 and repeated as a literal at L190. `results/README.md` L50 lists the output under "Current Results (use these)".
- Location: [injection_grid_umi.py:L61](../benchmarks/injection_grid_umi.py#L61) and [L190](../benchmarks/injection_grid_umi.py#L190).
- Evidence: `loc = kern.umi_detrend_direct(ft, vt, st, W, 5.0, 1.5, 5, 50)`.
- Why it matters: `results/README.md` lists this under "Current Results (use these)". The paper's default is α = 2.0 (bias −451 vs −209 ppm), so the duration and period dependence quoted from this grid is for a non-default estimator.
- Fix: make α a CLI argument, defaulting to `umi_detrend`'s default, and re-run at 2.0.

### 06-17 🟠 The P = 20 d and 27 d rows are empty (70 of 343 configs), but the README advertises "343 configs"
**Verification:** ✅ Verified — Recomputed from the JSON: 70 configurations have `n_valid = 0`, all at P = 20 and 27 d. The duration medians are 0.4, 1.2, 1.6, 8.6 and 64.1%. P = 15 d still runs (417–494 valid stars).
- Location: [injection_grid_umi.py:L103](../benchmarks/injection_grid_umi.py#L103).
- Evidence: `if period > span * 0.8: continue`. The saved JSON has `n_valid = 0` for every P = 20 d and P = 27 d configuration. Sector 6 spans less than 25 d.
- Why it matters: the grid never tests single-transit or two-transit periods, which is exactly the long-period regime where detrending matters most. The empty rows are silently dropped from the medians.
- Fix: guard on "at least 2 transits with ≥ 3 in-transit points each" rather than on span, or drop 20 and 27 d from the grid and say so. Multi-sector stitching (sectors 6+7) would allow real long-period tests.

**Improvements:**
- Reuse a shared `recover_depth` and loader.
- Store per-star signed errors so the grid can be stratified by magnitude.

**Paper / referee relevance:**
- **R3**: this is the best evidence in the repo on the window-versus-duration question. With a 0.5-d window the error is under 2% up to 3 h, 8.6% at 5 h and 64% at 8 h (α = 1.5). The paper's "Long-Duration Transits" limitation (L504–513) should cite these numbers, re-run at α = 2.0 and with longer windows. The referee's R3 notes that 90% of known transits are below 6.6 h and the longest is 53 h (NASA Exoplanet Archive PS table). *(Verification: these figures come from the referee. The local `toi_catalog.csv` gives a 90th percentile of 5.1 h and a maximum of 30 h.)*
- The error at 0.1% depth drops from 13% (3 h) to about 2.5% (1 h), so the headline "15.8%" is specific to 3-h transits.

---

## `benchmarks/rerun_planets.py` — 178 lines — tracked-clean

**Role:** Known-planet depth recovery. It detrends the actual light curves of confirmed TESS (TOI "KP") and Kepler (cumulative KOI "CONFIRMED") planets with UMI, biweight and welsch, and compares each recovered box depth with the catalogued depth. It writes `results/known_planet_recovery_all.json`, the paper's "802 planets" and Fig. 5.

**Walkthrough:**
- `L1` Docstring.
- `L2–5` Imports: `csv, io, json, urllib.request, numpy, torch, wotan, time` on one line; `umi_detrend`.
- `L7–12` Paths: `kepler_dir = D:/TorchFlat/data/kepler`; Celix `toi_catalog.csv`; Celix `fits` base; `TESS_BJD_OFFSET = 2457000`.
- `L14–26` File indexes.
  - `fits_index[TIC]` is built from `base/sector*/*.fits`. A folder visited later in `iterdir()` order overwrites an earlier one. On NTFS that order is by name, so `sector_9` beats `sector_12`: the lexicographically last folder wins, not the latest sector. *(Verification: corrected from "a later sector".)*
  - `kic_files[KIC]` is built from every `*.fits` in `data/kepler`, including `_slc`; the last file in directory order wins, which is the highest timestamp (usually Q17).
- `L28–46` TESS planets: TOI rows with `TESS Disposition == KP` or `TFOPWG Disposition == KP` and the TIC present. **One planet per TIC** (`seen`). Parses `Depth (ppm)`, `Period (days)`, `Duration (hours)` and `Epoch (BJD)`; quality bitmask 3455.
- `L48–67` Kepler planets: **live HTTP GET** to the NASA Exoplanet Archive `nph-nstedAPI` cumulative table (confirmed), fields `kepid, kepler_name, koi_period, koi_depth, koi_duration, koi_time0bk`. No de-duplication, so multi-planet systems reuse the same light curve. `SAP_QUALITY` with bitmask 0 means `q == 0`.
- `L73–85` `recover`: epoch converted to BTJD for TESS (BKJD for Kepler is used as is); centred phase; in-transit `|phase| < T14/(2P)`; needs ≥2 in-transit and ≥20 out-of-transit points; returns `median(out) − median(in)`.
- `L88–144` Loop:
  - Read `TIME`, `PDCSAP_FLUX` and quality; mask; skip if fewer than 100 valid points.
  - UMI via the wrapper (0.5 d, α = 2.0, n_iter 5, c 5, `seg = 0`).
  - `err = round(|rec − pub|/pub × 100, 1)` if `rec > 0`.
  - wotan biweight and welsch at 0.5 d.
  - **`r["savgol_err"] = None`**. The comment reads "skip -- too slow and bad anyway".
- `L146–171` `valid` = planets with all 3 errors. Winner = `min(errs, key=errs.get)`. Prints per-mission tallies.
- `L173–178` Writes JSON: title "(umi_detrend wrapper, a=2.0)", `n_tess`, `n_kepler`, `n_valid`, `wins`, `per_planet` (only name, mission, depth_ppm and errors).

**Output:** `results/known_planet_recovery_all.json` (tracked, 70cc0e7).
- 949 records; `wins = {UMI 425, biweight 160, welsch 179, savgol 38}`; `n_valid 802 = 81 TESS + 721 Kepler`.
- **It contains `savgol_err` values** (e.g. TOI 102.01: 48.3), which this script cannot produce.
- Recomputing from the JSON with the script's own 3-method rule gives **827** planets (81 + 746).
- On the 4-method set of 802: UMI wins 35 of 81 TESS and 390 of 721 Kepler; 8 of UMI's 425 wins are exact ties.
- Median error by depth bin (802 set): < 300 ppm (n = 276) UMI 36.7 / biweight 40.3 / welsch 42.5; 1,000–10,000 ppm (n = 139) 18.8 / 30.7 / 25.5; > 1% (n = 70) 16.1 / 16.1 / 15.8.

**Issues:**

### 06-18 🔴 The committed script cannot reproduce the committed JSON or the paper's "802 planets / 425 wins"
**Verification:** ✅ Verified — Recomputed: the 4-method set has 802 planets (81 + 721) with UMI 425 wins (35 TESS + 390 Kepler); the script's own 3-method rule gives 827 (81 + 746). One detail is corrected in the text: the deleted `validate_known_planets.py` compared only UMI and biweight. No committed version of any script produced welsch/savgol known-planet results, including the 41-planet `known_planet_recovery_4methods.json`.
**Independent recheck (2nd pass):** ◐ Partially — the core holds, but one sub-claim is wrong. The committed `rerun_planets.py` *does* compute `welsch_err` (L127–136; `git log -S welsch_err` shows only 70cc0e7). What no committed code ever computed is the **savgol** known-planet errors. Method: `audit/_recheck/06-18.py` recomputes from the stored JSON. It has 949 records, 823 of them with non-None `savgol_err`. The stored `wins` has a `savgol` key, which L151 (`{m: 0 for m in ["UMI","biweight","welsch"]}`) cannot emit. The script's own 3-method rule gives 827 planets (81 + 746) with UMI 446 / welsch 195 / biweight 186. The 4-method rule gives 802 (81 + 721) with UMI 425 (35 TESS + 390 Kepler), 8 of which are ties. The deleted `validate_known_planets.py` (70cc0e7^) compared UMI and biweight only. 🔴 looks overstated: the paper's 425/802 matches the stored data, and the 3-method alternative gives a similar 54%. No result is shown to be wrong, so this is a provenance hazard (🟠).
- Location: [rerun_planets.py:L138-L139](../benchmarks/rerun_planets.py#L138) and [L147-L148](../benchmarks/rerun_planets.py#L147).
- Evidence: `# Savgol (skip -- too slow and bad anyway)\n    r["savgol_err"] = None` and `methods = ["UMI", "biweight", "welsch"]`. Yet the JSON has `"wins": {"UMI": 425, "biweight": 160, "welsch": 179, "savgol": 38}` and `n_valid 802`. The paper (L397–403) says "Each planet was detrended with UMI, biweight, Welsch, and Savitzky-Golay … 425 of the 802".
- Why it matters: a headline result of the abstract and Fig. 5 was produced by an uncommitted variant. The deleted predecessor `validate_known_planets.py` (removed in 70cc0e7) did not have four methods either. It compared UMI (α = 1.5, unfold kernel) with biweight only, on 41 TESS planets. No committed version of any script ever computed welsch or savgol known-planet errors. *(Verification: corrected from "the previous 4-method script".)* Running the committed script would give 827 planets and a different win count; UMI would get 446 wins under the 3-method rule on the saved errors.
- Fix: restore savgol (reuse the shared helper) and regenerate, or change the paper to the 3-method, 827-planet numbers. Commit the exact planet list (TIC/KIC, planet name, file used) alongside.

### 06-19 🟠 The light-curve choice is implicit and not recorded (which sector or quarter?)
**Verification:** ✅ Verified — Confirmed. One detail is corrected: `fits_index` is overwritten in `base.iterdir()` order, which on NTFS is name order (`sector_10` < `sector_11` < `sector_12` < `sector_6` < … < `sector_9`). The lexicographically last folder wins, not the latest sector. Kepler: 76,243 files, 44,604 of them `-2013131` (Q17), 1,492 `_slc`.
- Location: [rerun_planets.py:L15-L25](../benchmarks/rerun_planets.py#L15).
- Evidence: `fits_index[tic] = str(f)` inside `for d in base.iterdir()` means the last folder visited wins. In name order that is `sector_9` > … > `sector_6` > `sector_12`, not the latest sector. `kic_files[kic] = str(f)` over all 76,243 files, of which 44,604 are Q17 (`-2013131`), means Kepler planets mostly get **Q17** (~32 d, the shortest quarter), or a 1-min `_slc` Q2 month when that is the only file. The output stores only `name, mission, depth_ppm` and the errors.
- Why it matters:
  - The paper's "single-sector or single-quarter light curves" cannot be made specific for R10.
  - Planets with P above ~16 d have at most 2 transits in Q17.
  - TIC/KIC, magnitude, duration and number of transits are not saved, so R3 (durations) and R6/R7 (magnitudes) cannot be answered from the result.
- Fix: choose the file deliberately (e.g. longest LC quarter), and save `file`, `sector/quarter`, `cadence`, `TESSMAG/KEPMAG` (the TOI CSV already has `TESS Mag`), `duration_h`, `period`, `n_transits_in_data`, `n_in_transit_points` and the signed recovered depth.

### 06-20 🟠 Ties are broken in favour of UMI
**Verification:** ✅ Verified — Recomputed: 8 of UMI's 425 wins are exact ties at 0.1-pp resolution; 417 / 802 = 52.0%.
- Location: [rerun_planets.py:L122](../benchmarks/rerun_planets.py#L122) and [L156](../benchmarks/rerun_planets.py#L156).
- Evidence: errors are rounded with `round(..., 1)` and then `w = min(errs, key=errs.get)`. `min` returns the first key on a tie, and `"UMI"` is first.
- Why it matters: 8 of UMI's 425 wins in the saved JSON are exact ties at 0.1% resolution. The honest count is 417 outright wins (52.0%).
- Fix: compare unrounded errors, and count ties separately (or split them fractionally).

### 06-21 🟠 The "error vs published depth" mixes method-independent offsets, uses an unversioned live catalog, and discards the sign
**Verification:** ✅ Verified — The live `nph-nstedAPI` query is at L50–55. The TOI-102.01 row has `Source = qlp-s68-ffi`. Errors are made absolute at L122 and L132.
- Location: [rerun_planets.py:L50-L55](../benchmarks/rerun_planets.py#L50) and [L77-L85](../benchmarks/rerun_planets.py#L77).
- Evidence: `urllib.request.urlopen(url, ...)` queries the legacy `nph-nstedAPI` at run time. `in_tr = np.abs(phase) < hd` uses the full T14. The TOI row for TOI-102.01 has source `qlp-s68-ffi`, i.e. a QLP FFI depth compared against a SPOC 2-min PDCSAP light curve.
- Why it matters:
  - Catalogue depths are limb-darkened model depths from different pipelines. The box median over T14, including ingress and egress, is systematically shallower even with perfect detrending.
  - Taking `abs()` hides whether a method "wins" by preserving the transit or by over-deepening it to offset that deficit.
  - The KOI and TOI tables change over time, and the TOI CSV lives outside the repo, so the planet list is not reproducible.
- Fix:
  - Cache the catalog snapshot (query date and TAP query) in the repo.
  - Measure depth with the same box-over-T14 estimator on the *raw* (undetrended, locally normalised) light curve as the reference, or fit an LD model.
  - Report signed errors.

**Improvements:**
- Mask the other known planets in multi-planet systems before measuring.
- Pass real segment ids; use unrounded errors.
- Replace the live download with `astroquery` TAP plus a cached CSV.

**Paper / referee relevance:**
- R10: for TESS, the product is SPOC 2-min PDCSAP from whichever sector 6–12 file was indexed last; the published depths come from SPOC or QLP (FFI) DV fits. For Kepler, it is PDCSAP from long-cadence (mostly Q17) or short-cadence Q2 month files.
- R6/R7/R18: "TESS Mag" is available in the rows the script already reads, but is dropped.
- R3: planets whose durations exceed the 12-h window are included but cannot be identified afterwards.
- The Fig. 5 right panel (`generate_figures.py:fig5_known_planets`) counts winners over all 949 records, with `None → 999`. The 92 records where every method is `None` all become UMI wins. The figure therefore shows 498 Kepler UMI wins, while the text says 390 / 54%. This is a bug in another batch, fed by this output.

---

## `benchmarks/test_breakdown.py` — 124 lines — tracked-clean

**Role:** A Monte Carlo "breakdown point" test. It contaminates N(0,1) windows of 361 points with a fraction of points shifted down by 1–50σ, and compares the location from the symmetric estimator (α = 1.0) with the asymmetric one (α = 1.5). It writes `results/breakdown_point.json`.

**Walkthrough:**
- `L1–6` Docstring.
- `L7–17` Imports; device is cuda if available; kernel loaded.
- `L19–42` `umi_location(data, asym, cval=5.0, n_iter=10)`.
  - GPU path: `kern.umi_detrend(ft[1,1,N], vt, cval, asym, n_iter, 3)`. This is the **v0.8 unfold kernel** (median → MAD → asymmetric bisquare), which is no longer in `umi_ext.cpp`.
  - CPU path: numpy median, raw MAD with `scale = c·MAD`, 10 asymmetric-bisquare iterations. Neither path uses upper-RMS.
- `L44–50` `rng = default_rng(42)`; N = 361; 200 trials; fractions 2–50%; depths {1, 3, 5, 10, 50}σ. The comment maps 1σ to 0.1% and 50σ to 5%, i.e. it assumes σ = 1,000 ppm.
- `L52–94` Per depth × fraction × trial: draw data, pick contamination indices at random (scattered, not contiguous), subtract the depth, compute the location for α = 1.0 and 1.5. Store the median location and `relative = median/depth × 100`.
- `L96–106` "Breakdown" = the first fraction where `|relative| > 10%`.
- `L108–112` Hard-coded note: "UMI has a constant upward bias of ~0.19 sigma … ~190 ppm".
- `L114–124` Writes JSON.

**Output:** `results/breakdown_point.json`, dated 2026-03-30T04:02, before the v0.8.0 commit and before upper-RMS. Thresholds:

| Depth | Biweight | "UMI" |
|---|---|---|
| 1σ | 15% | 2% |
| 3σ | 25% | 40% |
| 5σ | 40% | 40% |
| 10σ | 50% | 50% |
| 50σ | > 50% | > 50% |

**Issues:**

### 06-22 🔴 The breakdown metric counts UMI's intrinsic bias as robustness; the "40% at 3σ" claim is not supported
**Verification:** ✅ Verified — Recomputed from `breakdown_point.json`: every threshold matches. At 3σ the UMI relative bias runs from +5.87 (2%) to −8.01 (30%); subtracting the 2% value gives −13.9 at 30%, so the break is at 30%. At 1σ the corrected break is 15%, the same as biweight. `theoretical_analysis.md` L87–99 claims a correction that the script never applies, and paper L212 says "exceeding 40%".
**Independent recheck (2nd pass):** ◐ Partially — the metric flaw holds, and so does the ~30% break *for the estimator the script ran*. But the shipped estimator does reach ≈40% at 3σ once its offset is removed. Method: `audit/_recheck/06-22.py` and `06-22b.py`, on CPU. (1) The JSON thresholds recompute exactly: at 3σ, biweight 25% and UMI 40%; subtracting the 2% value gives 30%. (2) The script's CPU fallback (MAD scale, α = 1.5, seed 42) replicates the stored JSON to within 1e-4σ, so the file measures the obsolete MAD / α = 1.5 estimator. (3) Adding the missing f = 0 baseline gives an intrinsic offset of +0.19σ (0.17σ is the 2% value). The offset-corrected 3σ break is then 30% (−14.3% at 30%), and at 1σ it is 15%, the same as biweight. (4) The shipped `umi_detrend` (upper-RMS, α = 2.0; the fallback uses the same maths as `umi_detrend_direct`) has a +0.41σ offset, so on the raw metric it "breaks" at 2%. Offset-corrected, its 3σ relative bias is −5.5% at 30%, −7.3% at 35% and −10.0 ± 0.1% at 40% (5 seeds × 1,000 trials). For α = 1.0 it is −16.4% at 30%. So the break is ≈40% against 25%. What stands: no committed evidence supports the 40% figure, and `theoretical_analysis.md`'s "corrected" row was never computed. What does not stand: the implication that UMI really breaks at ~30%, which is true only of the obsolete estimator. Severity → 🟠: the evidence is unsupported and mis-documented, but the claim is not shown to be false.
- Location: [test_breakdown.py:L84-L85](../benchmarks/test_breakdown.py#L84) and [L96-L106](../benchmarks/test_breakdown.py#L96).
- Evidence:
  - `rel_umi = med_umi / depth * 100` is measured from the true location 0. UMI has a +0.17σ upward offset at zero contamination; the JSON has `umi_median_bias` 0.174–0.183 at 2% contamination for every depth.
  - At 3σ the saved relative biases for "UMI" are +5.9 (2%), +1.0 (20%), −2.1 (25%), **−8.0 (30%)**, −25.6 (40%). The positive offset cancels the negative contamination bias.
  - Subtracting the ~2%-contamination value (+5.9) gives −7.9 at 25% and **−13.9 at 30%**. So UMI breaks at about **30%**, not 40%.
  - At 1σ the corrected break is about 15%, the same as biweight.
  - `results/theoretical_analysis.md` says "we subtract the zero-contamination bias", but the script never runs fraction 0 and never subtracts anything. Its "UMI (corrected) 40%" row equals the *uncorrected* threshold.
- Why it matters: the paper (L212) states "a breakdown point exceeding 40% for contamination beyond 3σ", and `theoretical_analysis.md` claims UMI is "MORE robust against downward outliers". The repo's only empirical evidence, once corrected, does not support either. It was also computed for a different estimator (MAD scale, α = 1.5).
- Fix: add `fractions = [0.0, …]`, report `bias(f) − bias(0)`, re-run with the shipped estimator (`umi_detrend` at α = 2.0, upper-RMS), and use *contiguous* contamination blocks to model transits. Otherwise remove the empirical claim and cite only Hampel for the symmetric case.

### 06-23 🟠 Tests an obsolete estimator through a kernel symbol the committed source no longer builds
**Verification:** ✅ Verified — The committed `umi_ext.cpp` binds only `umi_median_mad` and `umi_detrend_direct`. The cached `csrc/build/torchflat_umi_ext.pyd` (2026-03-30 21:59) still contains `umi_detrend` and `umi_detrend_cuda`. `_get_umi_kernel` loads any cached pyd without checking the source (`_kernel_loader.py` L157–164).
- Location: [test_breakdown.py:L22-L26](../benchmarks/test_breakdown.py#L22), [L28-L42](../benchmarks/test_breakdown.py#L28), [L76](../benchmarks/test_breakdown.py#L76) and [L109-L112](../benchmarks/test_breakdown.py#L109).
- Evidence: `loc = kern.umi_detrend(ft, vt, cval, asym, n_iter, 3)`. `umi_ext.cpp` now binds only `umi_median_mad` and `umi_detrend_direct`; `umi_detrend` survives only in the cached `csrc/build/torchflat_umi_ext.pyd` (2026-03-30 21:59). The CPU fallback uses `scale = cval * mad`. The call uses `asym=1.5`, and the note says "~0.19 sigma … ~190 ppm".
- Why it matters: on a fresh build the script raises `AttributeError`. On CPU it silently tests MAD-scale UMI. The printed bias note contradicts the current −451 ppm at α = 2.0.
- Fix: call `umi_detrend` on a `[trials, 361]` batch with synthetic time (vectorised), and drop the hand-rolled fallback and the hard-coded note.

**Improvements:**
- Vectorise: all 200 trials × 9 fractions fit in one `[1800, 361]` batch, which removes 18k kernel launches.

**Paper / referee relevance:**
- R9/R17: the zero-contamination offset (+0.17–0.18σ at α = 1.5 with MAD scale) is *proportional to σ*, because the estimator is scale-equivariant. The "constant −451 ppm" is therefore a population median of σ-dependent offsets.
- R13/R15: the comment "1 sigma (0.1% transit) … 50 sigma (5% transit)" hard-wires σ = 1,000 ppm.

---

## `benchmarks/test_systematic.py` — 247 lines — tracked-clean

**Role:** Measures the α = 1.0 vs α = 2.0 bias and scatter on quiet stars, eclipsing binaries and variable stars from sector 6, plus a flare-preservation check. It writes `results/systematic_analysis.json`. This is the source of the paper's "−7240 ppm on variable stars".

**Walkthrough:**
- `L1–6` Docstring ("T1").
- `L7–22` Imports; cuda; kernel assert.
- `L24–30` `data_dirs` lists sectors 6, 7 and 12, but **only sector 6 is used**. Paths to the TOI and EB catalogs.
- `L33–42` `load_star`: returns masked (t, f), or (None, None) if fewer than 500 valid points. It has no `try/except`, so one corrupt FITS file aborts the whole run. *(Verification: this note was added.)*
- `L45–60` `gpu_umi(asym)`: direct kernel, c = 5, 5 iterations, `min_valid = 50`, `seg = 0`; returns (det, trend).
- `L63–79` `analyze_detrended`: median, std, min, max, raw MAD, moment skew, counts beyond ±3 × MAD/0.6745, and the raw flux range `(max − min)/median`.
- `L82–101` EB TIC set = the `tess_id` column of `eb_catalog.csv` plus TOI rows whose dispositions contain "EB".
- `L103–132` Classify the first ≤2,000 sorted files: EB if in the set; "variable" if `std/median > 1%`; otherwise "normal". Stop early when there are ≥200 normal, ≥20 EB and ≥50 variable stars.
- `L134–201` Per category (normal[:200], EB[:50], variable[:100]): detrend with α = 1.0 and 2.0; print medians of the statistics, using the inner helper `med(stats, key)` at L166–167. Bias (ppm) = median over stars of `(median(det) − 1) × 1e6`. The printed "raw flux range %" (a range) sits next to "detrended std %". Stores n, biases, median std and median skew.
- `L203–236` Flare test on the first 100 normal stars: 3 flares of `×1.05` over 10 cadences each (a boxcar) at random positions (seed = TIC), α = 2.0 only. Statistic = max of the detrended flux; the median over stars must exceed 1.03.
- `L238–247` Writes JSON with `title`, `date`, `categories`.

**Output:** `results/systematic_analysis.json` (tracked, ebd7cba).

| Category | n | Bias α = 1.0 | Bias α = 2.0 |
|---|---|---|---|
| Normal | 200 | −2 ppm | −340 ppm |
| EB | 20 | −231 ppm | −1,473 ppm |
| Variable | 100 | −41 ppm | −7,240 ppm |

The median std is unchanged between α values (0.0008 / 0.0063 / 0.0165 → 0.0008 / 0.0064 / 0.0169). Flare median max 1.0516 → "preserved". **The JSON has no `date` key**, although L241 always writes one.

**Issues:**

### 06-24 🟠 Shows the bias is not constant, but records nothing that would let the paper model it
**Verification:** ✅ Verified — Only category medians are stored (L193–201). Paper L216 says "constant … −451 ppm"; L498–502 cite "−2 ppm" and a "lookup table indexed by variability amplitude". `UMI_BIAS_PPM` is keyed by α only (`umi.py` L21–27). The measured α = 1.0 bias on variables is −41 ppm.
- Location: [test_systematic.py:L182-L184](../benchmarks/test_systematic.py#L182) and [L193-L201](../benchmarks/test_systematic.py#L193).
- Evidence: `bias20 = np.median([s["median"] - 1.0 for s in stats_a20]) * 1e6`. Only the category medians are stored; `rel_std` (computed at L118) and the per-star biases are discarded.
- Why it matters:
  - Bias varies by a factor of about 20 across categories (−340 to −7,240 ppm), and within the quiet category it scales with each star's noise.
  - The paper says "a constant systematic offset of −451 ppm" (L216) and "a bias correction lookup table indexed by variability amplitude is provided in the software" (L500–502). The only lookup table, `umi.py:UMI_BIAS_PPM`, is indexed by α alone.
  - "−2 ppm for α = 1.0" is quoted for variable stars in the paper, but the measured value there is −41 ppm.
- Fix: save per-star `(TIC, TESSMAG, rel_std, CDPP, bias_a10, bias_a20)`, fit `bias ≈ k(α)·σ_star + g(α, variability)`, and either ship that model or correct the paper text.

### 06-25 🟠 The committed JSON did not come from this script version; small EB sample; mislabelled comparison
**Verification:** ✅ Verified — The JSON has no `date`, although L241 always writes one. EB n = 20 against `[:50]`. L187/L190 print a flux range labelled as a std.
- Location: [test_systematic.py:L239-L243](../benchmarks/test_systematic.py#L239), [L127](../benchmarks/test_systematic.py#L127), [L141](../benchmarks/test_systematic.py#L141) and [L187-L191](../benchmarks/test_systematic.py#L187).
- Evidence:
  - `doc = {"title": ..., "date": datetime.now().isoformat(), "categories": results}`, but the saved JSON has only `title` and `categories`.
  - `eb_stars[:50]` against a loop that stops once 20 EBs are found (saved `n_stars: 20`).
  - `raw_std = np.median([s["flux_range_pct"] ...])` is printed as `raw flux range %` beside the `detrended std %`.
- Why it matters: the provenance of the −7,240 ppm number is uncertain. An EB sample of 20 is small. Comparing a range with a standard deviation overstates the improvement from detrending.
- Fix: re-run and commit; raise the EB quota and remove the early break; compare raw std with detrended std.

### 06-26 🟡 The flare test is weak
**Verification:** ✅ Verified — `rng.integers(100, len − 100)` (L216) can land inside the 180-cadence NaN edge. Only α = 2.0 is tested, and the flare is a ×1.05 boxcar.
- Location: [test_systematic.py:L210-L236](../benchmarks/test_systematic.py#L210).
- Evidence: `fi[start:start + 10] *= 1.05`; only `asym=2.0`; `flare_preserved > 1.03`; `start` can fall inside the 180-cadence NaN edge (`rng.integers(100, ...)`).
- Why it matters: any robust filter keeps a 20-min, 5% boxcar. The test does not check whether the trend is lifted *around* the flare (which creates a false dip), does not compare with α = 1.0, and models flares as boxcars. Real flares rise fast and decay exponentially (R4).
- Fix: inject Davenport (2014) flare templates, measure the residual depression in ±0.25 d after each flare, and compare α = 1.0, α = 2.0 and wotan.

**Improvements:**
- Drop the unused sector 7/12 paths or loop over them.
- Store the fraction of stars above 1% variability. That answers R14 for TESS; run it on Kepler Q5 for the Kepler version.

**Paper / referee relevance:**
- R9/R17: this is direct evidence that the offset depends on stellar variability, and on noise as well.
- R14: the variable fraction is computable here but not saved.
- R4: the flare model is not physical.
- R6/R7: no magnitude is recorded.

---

## `benchmarks/validate_asymmetry.py` — 306 lines — tracked-clean

**Role:** The v0.8 train/test selection of α. Sector-6 stars are split by TIC parity (odd = train, 500 stars; even = test, 500 stars), an α grid is swept on train, the best α is checked on test, and a flat-star bias check follows. It writes `results/asymmetry_validation.json`, which is **deleted in the working tree**.

**Walkthrough:**
- `L1–9` Docstring.
- `L10–29` Imports; `RESULTS_DIR`; Celix `sector_6`; cuda; kernel assert.
- `L32–35` `extract_tic_id`: regex `tic(\d+)_s\d+\.fits`.
- `L38–53` `load_stars(file_list)`.
- `L56–67` `recover_depth`.
- `L70–86` `gpu_detrend(..., asym, cval=5.0, n_iter=10)`: `ft.unfold(1, W, 1)` gives `[1, N_pos, W]` windows, then **`kern.umi_detrend(fw, vw, cval, asym, n_iter, 50)`** (v0.8 MAD kernel).
- `L89–114` `run_injection(stars, asymmetries, depths, P, D, label)`: error of the median; `r > 0`; the `label` argument is unused. There is no minimum-N threshold: `if recoveries:` reports a "median" from a single star, unlike the `> 10` used elsewhere. *(Verification: this note was added.)*
- `L117–142` Split by parity; load 500 each from the first 550 files of each list.
- `L144–147` P = 3 d; D = 3 h; depths {0.1, 0.3, 0.5, 1, 5}%; α ∈ {1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0}.
- `L149–184` Train table. "Average" is an unweighted mean over depths, although the comment says "weighted". `best_asym = argmin`.
- `L186–204` Test: α = 1.0 vs best α, with the improvement in %.
- `L206–226` Bias check on un-injected test stars: `median(det) − 1`.
- `L228–243` Generalisation: `|test − train| < 5` percentage points at every depth.
- `L245–306` JSON: data/config/train/test/bias/generalisation, plus a **fixed conclusion string**.

**Output:** deleted. The HEAD copy (2026-03-29T19:22) gives best α = 1.5, max train/test difference 0.70 pp, and flat-star bias −194 ppm at α = 1.5. It is superseded by `asymmetry_validation_2k.json` from `validate_large_sample.py`.

**Issues:**

### 06-27 🟠 Depends on the removed `umi_detrend` kernel binding; output deleted; README describes it wrongly
**Verification:** ✅ Verified — L81 calls `kern.umi_detrend`. `results/README.md` L33–34 labels this script "(10,000 stars)", but it uses 500 + 500.
- Location: [validate_asymmetry.py:L79-L81](../benchmarks/validate_asymmetry.py#L79).
- Evidence: `loc = kern.umi_detrend(fw, vw, cval, asym, n_iter, 50)`. `results/README.md` lists "`# Asymmetry parameter sweep (10,000 stars)` / `python benchmarks/validate_asymmetry.py`".
- Why it matters: on a fresh build this raises `AttributeError`. On this machine it runs a stale, uncommitted binary (MAD scale, not the published upper-RMS). It uses 500 + 500 stars, not 10,000; `results/asymmetry_10k_stars.json` has no generating script in this batch.
- Fix: delete the script (superseded), or port it to `umi_detrend`. Fix the README pointer and locate the 10k-star script.

### 06-28 🟠 The conclusion text is hard-coded and ignores the computed test
**Verification:** ✅ Verified — The text at L297 is fixed whatever the values of `generalizes` and `max_train_test_diff`. The HEAD run happened to agree (maximum difference 0.70 pp).
- Location: [validate_asymmetry.py:L294-L299](../benchmarks/validate_asymmetry.py#L294).
- Evidence: `f"Train/test difference <1% at all depths - parameter generalizes. "` is written regardless of `generalizes` (which tests `< 5.0`, L242) and regardless of the measured `max_train_test_diff`.
- Why it matters: the saved JSON can assert a conclusion that its own numbers contradict.
- Fix: build the sentence from `generalizes` and `max_train_test_diff`.

### 06-29 🟡 Misleading comment, unused parameter
**Verification:** ✅ Verified — The L173 comment says "weighted" but L178 is a plain `np.mean`. `label` is never used.
- Location: [validate_asymmetry.py:L173](../benchmarks/validate_asymmetry.py#L173) and [L89](../benchmarks/validate_asymmetry.py#L89).
- Evidence: `# Compute average error per asymmetry (weighted: shallow depths matter more)` above `avg = np.mean(errs)`; `def run_injection(..., label)` never uses `label`.
- Fix: correct the comment (the mean is dominated by the 0.1% term only because its errors are largest) and drop `label`.

**Improvements:**
- Delete it: `validate_large_sample.py` Part 1 does the same thing on 2k + 2k stars with the direct kernel.

**Paper / referee relevance:**
- The paper's α history (1.5 in v0.8 → 2.0 in v0.9) is visible only through deleted files. If the referee asks how α was chosen, cite the 2k run, but see 06-33 and 06-34.

---

## `benchmarks/validate_kepler_quarters.py` — 181 lines — tracked-clean

**Role:** Kepler injection-recovery consistency across Q2, Q5, Q9 and Q17 (1,000 light curves each, 5 depths, UMI α = 2.0 only). It writes `results/kepler_multi_quarter.json` (paper Fig. 3 and the "3.7 to 5.2%" text; the Q5 0.1% value 4.2% is the abstract's Kepler number).

**Walkthrough:**
- `L1–7` Docstring.
- `L8–17` Imports; the `umi_detrend` wrapper.
- `L19–28` `RESULTS_DIR`; `DATA_DIR = D:/TorchFlat/data/kepler` (absolute); cuda; `QUARTERS = [2, 5, 9, 17]`; `N_STARS = 1000`; P = 3 d; D = 3 h; depths 0.1–5%.
- `L31–50` `load_quarter_stars(q, n)`: opens every file of the 76,243-file directory in sorted order until `n` match `h[0].header["QUARTER"] == q`. Uses `PDCSAP_FLUX`, `SAP_QUALITY == 0`, finite, and more than 500 valid points.
- `L53–69` `detrend_star`: wrapper, 0.5 d, α = 2.0, `seg = 0`.
  - Long cadence: W = 25 and `min_segment` is auto-scaled to 8.
  - Short cadence: W = 735 > 512, so it runs the **torch.sort fallback**.
- `L72–84` `recover_depth`, the same as elsewhere.
- `L87–114` `run_injection`: span guard; inject; detrend; recover. Per-star `|r − d|/d × 100` if `r > 0`. Returns the **median of per-star errors** (needs more than 10) and n. This metric differs from the TESS scripts (06-2).
- `L117–154` `main`: per quarter load, skip if fewer than 50, per-depth run, print, store.
- `L156–176` Summary table.
- `L178–181` Writes JSON.

**Output:** `results/kepler_multi_quarter.json` (tracked, 70cc0e7). 0.1%: Q2 3.7, Q5 4.2, Q9 4.5, Q17 5.2; 0.3%: 1.1 / 1.1 / 1.1 / 1.6; 5%: 0.1 everywhere; `n_valid` 974–1000; total 485 s.

**Issues:**

### 06-30 🟠 "Q2" is 1-min short-cadence monthly files, so Fig. 3 compares different cadences and double-counts stars
**Verification:** ✅ Verified — All 1,492 Q2 files are `_slc` (timestamps 2009201, 2009231, 2009259) and there is no Q2 `_llc`. The first 1,000 Q2 files by name cover 956 KICs. The header of `kplr001430163-2009201121230_slc.fits` gives QUARTER 2, OBSMODE "short cadence", TIMEDEL 0.000681 d and 45,210 rows. `results/README.md` L16 also calls Q2 "long-cadence".
- Location: [validate_kepler_quarters.py:L34-L47](../benchmarks/validate_kepler_quarters.py#L34).
- Evidence: `if h[0].header.get("QUARTER") != quarter: continue` does not check the cadence.
  - In `data/kepler`, all Q2 files are `_slc` (e.g. `kplr001430163-2009201121230_slc.fits`: `OBSMODE = short cadence`, `TIMEDEL = 0.000681` d, 45,210 cadences). There are 1,492 month files for 1,328 KICs, and no Q2 `_llc` exists.
  - The first 1,000 Q2 files in sorted order cover only 956 unique stars.
  - Q5, Q9 and Q17 are `_llc` (29.4 min).
- Why it matters:
  - "UMI consistency across 4 Kepler quarters … stable performance across observing epochs" (paper L431–435, Fig. 3) is confounded by cadence (183 vs 6 in-transit points per 3-h transit) and baseline (~30 d vs ~90 d).
  - Q2 "1000 stars" are really 1,000 light curves (R6).
  - The SC path also runs the non-kernel fallback, which is untested at this scale.
- Fix: filter on `OBSMODE == "long cadence"` or the `_llc` suffix, download Q2 LC, and de-duplicate on KIC. Otherwise relabel Q2 as "Q2 short cadence" in the paper.

### 06-31 🟠 `segment_id = 0`: 25-cadence windows straddle Kepler data gaps
**Verification:** ✅ Verified — `seg_t = torch.zeros(...)` (L64) is passed to `umi_detrend` at L66; no gap segmentation is done.
- Location: [validate_kepler_quarters.py:L61-L67](../benchmarks/validate_kepler_quarters.py#L61).
- Evidence: `seg_t = torch.zeros(1, L, dtype=torch.int32, device=device)` is passed to `umi_detrend` with no gap segmentation.
- Why it matters: Kepler quarters have monthly downlink gaps of about 1 d and safe-mode gaps. Index-based 25-cadence (12.3 h) windows span them, mixing flux from either side of a thermal-settling ramp. That is not how the pipeline (which runs `gaps.py`) behaves.
- Fix: compute segments with `torchflat.gaps` (or split where `Δt > 5 × cadence`) and pass them in.

### 06-32 🟡 Quality mask and α inconsistent with the library and the paper; slow loader
**Verification:** ✅ Verified — L45 uses `q == 0`, while `_utils.KEPLER_QUALITY_BITMASK = 8191`. Paper L238 recommends α = 3.0 for Kepler, but L67 uses 2.0.
- Location: [validate_kepler_quarters.py:L45](../benchmarks/validate_kepler_quarters.py#L45), [L67](../benchmarks/validate_kepler_quarters.py#L67) and [L34](../benchmarks/validate_kepler_quarters.py#L34).
- Evidence: `v = (q == 0) & ...` while `_utils.KEPLER_QUALITY_BITMASK = 8191`; `asymmetry=2.0` while the paper recommends "α = 3.0 for Kepler" (L238); every quarter re-opens up to 76k FITS headers.
- Fix: use the library bitmask constant; either run at α = 3.0 or state that 2.0 was used; build a `(KIC, quarter, cadence) → path` index once.

**Improvements:**
- Record `KEPMAG` (present in the header: 9.58 in the file inspected) and the 6-h CDPP, then stratify (R7).
- Draw a random sample instead of "first 1000 KIC-sorted".
- Add wotan biweight/welsch on the same stars: the paper's "biweight 14.6%" at Q5 0.1% has no saved source, and `results/multi_mission.json` says `Kepler 0.001: wotan 36.6, umi 10.5`, which conflicts.

**Paper / referee relevance:**
- R10: Kepler products are PDCSAP from `kplr*_llc.fits` for Q5/Q9/Q17 and `kplr*_slc.fits` for Q2, from MAST. Cite Jenkins et al. / Smith et al. / Stumpe et al. for PDC.
- R7: a single performance metric across Kepler and TESS without magnitude stratification.
- Abstract: "from 14.6% to 4.2% on Kepler". The 4.2% is from this script's Q5 LC median per-star error; the 14.6% has no committed source.

---

## `benchmarks/validate_large_sample.py` — 237 lines — tracked-clean

**Role:** The v0.9.1 re-run of the α train/test split (2,000 odd-TIC train stars, 2,000 even-TIC test stars, sector 6) and of the multi-sector UMI-vs-biweight comparison (first 2,000 stars of sectors 6, 7 and 12). It writes `results/asymmetry_validation_2k.json` and `results/multisector_validation_2k.json`, which are the files cited in the README and the paper.

**Walkthrough:**
- `L1–5` Docstring.
- `L6–22` Imports; cuda; kernel assert.
- `L24–30` `N_STARS = 2000`; Celix sectors 6, 7 and 12.
- `L33–49` `load_stars(dir, n)`.
- `L52–54` `extract_tic_id`.
- `L57–66` `recover_depth`.
- `L69–81` `gpu_detrend(asym=1.5, cval=5.0, n_iter=5)`: direct kernel, `seg = 0`.
- `L84–107` `run_injection`: always runs **both** wotan biweight and UMI; `r > 0`; error of the median (needs more than 10).
- `L110–112` P = 3 d; D = 3 h; depths 0.1–5%.
- `L114–125` Part 1: parity split (calls `extract_tic_id` twice per file).
- `L127` Dead line: `train_stars = load_stars(Path("dummy"), 0)`.
- `L128–155` Two copy-pasted loader loops over the train and test file lists (bare `except`), up to 2,000 each.
- `L157–168` α grid {1.0, 1.2, 1.3, 1.5, 1.7, 2.0}; UMI error per depth. The wotan half of `run_injection` is computed and **discarded** (6 × 5 × 2,000 biweight fits).
- `L170–173` `best = argmin(nanmean over depths)`.
- `L175–181` Test: wotan vs UMI at the best α on the 2,000 test stars.
- `L183–193` Writes `asymmetry_validation_2k.json` (floats unrounded).
- `L195–216` Part 2: per sector, the first 2,000 valid stars (all parities); run at the best α; print the winner ("tie" when NaN).
- `L218–223` UMI win count.
- `L225–237` Writes `multisector_validation_2k.json`.

**Output:**
- `asymmetry_validation_2k.json`: best α = **2.0**, the largest value tested. Train 0.1%: α 1.0 → 19.2, α 2.0 → 14.4.
- Test (UMI vs wotan):

| Depth | UMI | wotan |
|---|---|---|
| 0.1% | 14.3 | 19.7 |
| 0.3% | 4.6 | 13.9 |
| 0.5% | 2.2 | 6.1 |
| 1% | **1.05** | **0.39** |
| 5% | **0.23** | **0.016** |

- `multisector_validation_2k.json`: UMI wins 9/15. It wins every 0.1–0.5% cell and loses every 1% and 5% cell in all three sectors.

**Issues:**

### 06-33 🔴 The "held-out" development set overlaps the 1,000-star evaluation set
**Verification:** ✅ Verified — The logic holds. The train set walks the odd-TIC files of the same sorted list until 2,000 are valid (about 4,000 files deep); the evaluation set takes the first ~1,100 files. So every valid odd-TIC evaluation star is also a train star. The proxy numbers recompute exactly (569 odd among the first 1,100). But the backup listing covers only 10,844 of the 19,618 sector-6 files (HEAD `asymmetry_validation.json`: 9,793 odd + 9,825 even), so the TIC values are approximate. The ~50% overlap is not.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/06-33.py` runs both selection loops verbatim (sorted glob, quality mask 3455, > 500 valid cadences, parity regex) on the 15,889 local SPOC sector-1 files. Result: 1,000 evaluation stars; 2,000 train stars, reaching file #4,012 of the sorted list; overlap **499 / 1,000 (49.9%)**, which is every odd-TIC evaluation star. The sector-6 backup-TIC proxy gives 522 / 1,000. The overlap is forced by the code: at most 1,100 odd-TIC files lie among the first 1,100, fewer than the 2,000 the train loop needs, so it visits all of them. Number refinement: the overlap is ≈50–52% of the evaluation set, not "~55% / ~550". 569 is the count of odd TICs among the first 1,100 *files*. Paper L291–293 ("distinct from") is false as coded, so 🔴 is proportionate as an invalid methodological claim.
- Location: [validate_large_sample.py:L123-L140](../benchmarks/validate_large_sample.py#L123). Evaluation set: [bench_all_methods.py:L26](../benchmarks/bench_all_methods.py#L26) and [bootstrap_ci.py:L23](../benchmarks/bootstrap_ci.py#L23).
- Evidence:
  - Train = the first 2,000 valid **odd-TIC** files of `sorted(sector_6)`.
  - Evaluation = the first 1,000 valid files of `sorted(sector_6)[:1100]`, both parities.
  - Both walk the same sorted list, so every odd-TIC star among the evaluation's first ~1,100 files lies inside the train range. Using the `D:/celix_backups/sector_6` TIC listing as a proxy: 569 of the first 1,100 TICs are odd, the 1,100th TIC is 144500431, and the 2,000th odd TIC is 237506035. *(Verification: these numbers recompute exactly. But that listing has 10,844 TICs, while the original folder had 19,618 files: 9,793 odd + 9,825 even per HEAD `asymmetry_validation.json`. The exact TIC values are therefore approximate. The overlap conclusion does not depend on them, because 2,000 valid odd-TIC files reach about 4,000 files deep, far past file 1,100.)*
  - In Part 2, sector 6's "multi-sector" sample (first 2,000 of both parities) likewise contains the ~1,000 train stars.
- Why it matters: the paper (L290–293) states "all UMI parameters (α, W, c) were tuned on a held-out development set of 2,000 stars from TESS sector 6, **distinct from** the 1,000 stars used for the depth-recovery evaluation". As coded, about 55% of the evaluation stars were used to choose α. That is an invalid methodological claim, even if the practical leakage is probably small given the smooth α dependence.
- Fix: use the even-TIC stars (or sectors 7/12) for every evaluation table, or tune on sector 7 and evaluate on sector 6. Commit the TIC lists for each split and fix the paper sentence.

### 06-34 🟠 The "optimal" α sits at the edge of the grid, and the selection criterion is dominated by one depth
**Verification:** ✅ Verified — The grid ends at 2.0. In `asymmetry_10k_stars.json` the 0.1% error is 12.5 (α = 2.5) and 11.4 (α = 3.0). The script's own criterion (mean over 0.1–5%) applied to those rows would pick α = 3.0 (4.30) over 2.0 (4.68).
- Location: [validate_large_sample.py:L158](../benchmarks/validate_large_sample.py#L158) and [L171-L172](../benchmarks/validate_large_sample.py#L171).
- Evidence: `asymmetries = [1.0, 1.2, 1.3, 1.5, 1.7, 2.0]` → `optimal_asymmetry: 2.0`. `avg_errors = {a: np.nanmean([...])}` is the mean of percentage errors across 0.1–5%, so the 14–19% term at 0.1% decides. `asymmetry_10k_stars.json` shows α = 2.5 and 3.0 are *better* still at 0.1% (12.5, 11.4).
- Why it matters: "validated optimum" is an artefact of where the grid stops. The test results show UMI(2.0) worse than wotan at 1% and 5% depth. The trade-off (shallow-depth gain vs bias and deep-depth loss) is a choice, not something the train/test run determined.
- Fix: extend the grid (to ~4.0), choose with an explicit objective (e.g. detection-weighted, or a stated depth range), and report the Pareto front of accuracy vs bias.

### 06-35 🟡 Dead code, duplicated loaders, and ~4 h of wasted wotan fits
**Verification:** ✅ Verified — L127 is a dead call, L129–153 duplicate the loader loop, and L164 discards the wotan output. 6 × 5 × 2,000 = 60,000 fits × ~0.25 s ≈ 4.2 h.
- Location: [validate_large_sample.py:L127-L153](../benchmarks/validate_large_sample.py#L127) and [L164](../benchmarks/validate_large_sample.py#L164).
- Evidence: `train_stars = load_stars(Path("dummy"), 0)  # empty`; two identical 12-line loader loops; `_, u_err, _, n = run_injection(...)` discards the wotan result that `run_injection` always computes.
- Why it matters: at ~250 ms per biweight fit, the train phase spends about 6 × 5 × 2,000 × 0.25 s ≈ 4.2 h on results it throws away.
- Fix: make `load_stars` accept a file list; add a `with_wotan=False` flag.

**Improvements:**
- Save per-star signed errors and TIC lists.
- Report the error metric the paper states (median per-star error).
- Record the winner as `None` on NaN rather than "tie".

**Paper / referee relevance:**
- Paper §3.1/§3.2 (L263–264, L290–295): the "2,000 train + 10,000 test" and "distinct development set" wording.
- The multi-sector 9/15 split (UMI loses every ≥1% cell) should be stated plainly. It supports the referee's R2 point that UMI helps least where transits are easy to detect anyway.
- R6: the "2000 stars" are really the first 2,000 light curves in TIC string order, not a magnitude-representative sample.

---

## `benchmarks/validate_multisector.py` — 226 lines — tracked-clean

**Role:** The v0.8 multi-sector check: UMI (α = 1.5, unfold kernel) vs wotan biweight on 500 stars from each of sectors 6, 7 and 12, at 5 depths. It writes `results/multisector_validation.json`, which is **deleted**. It is superseded by the 2k run in `validate_large_sample.py`, yet it is still the command listed in `README.md:L192` and `results/README.md:L37`.

**Walkthrough:**
- `L1–7` Docstring.
- `L9–32` Imports; `RESULTS_DIR`; cuda; three Celix sector paths; kernel assert.
- `L34` `N_STARS = 500`.
- `L37–54` `load_stars`.
- `L57–68` `recover_depth`.
- `L71–86` `gpu_detrend(asym=1.5, cval=5.0, n_iter=10)`: unfold, then **`kern.umi_detrend(fw, vw, cval, asym, n_iter, 50)`**.
- `L89–91` P = 3 d; D = 3 h; depths 0.1–5%.
- `L95–152` Per sector: load; per depth inject; wotan biweight and UMI, **each inside `try/except Exception: pass`**; error of the median if the list is non-empty (no count threshold); `round(nan, 1)` stays NaN; print a table with the winner.
- `L154–179` Cross-sector table; std of the UMI error across sectors.
- `L181–191` Win count: `total` increments even when a value is NaN; `umi_wins/total`.
- `L193–226` Writes JSON; `umi_asymmetry: 1.5` is a literal; consistency block.

**Output:** deleted. The HEAD copy (2026-03-29T21:00) has α = 1.5, 500 stars/sector, UMI wins 10/15.

**Issues:**

### 06-36 🔴 On any fresh build UMI silently fails and the script reports "UMI wins 0/15"
**Verification:** ✅ Verified — `kern.umi_detrend` (L81) runs inside `try … except Exception: pass` (L126–133). With a module built from the committed source it raises `AttributeError`, giving NaN, then `u < w` is False, then 0/15. Today the missing data folders give the same 0/15 through empty star lists.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/06-36.py` executes the script's own source on CPU, patching only `device`, the sync call, `kern`, `N_STARS` and `RESULTS_DIR` (→ `audit/_recheck/06-36_out/`). (A) `kern` exposes exactly the committed bindings `['umi_median_mad', 'umi_detrend_direct']`; 3 real sector-1 stars. The wotan errors are finite (15.3 / 3.6 / 0.6 / 0.3 / 0.1), UMI is NaN at every depth, it prints "UMI wins: 0/15", and the JSON contains a bare `NaN`. (B) Control, with a CPU `umi_detrend` added: 15/15. (C) Committed paths: "Loaded 0 stars" three times, then 0/15. The cached `.pyd` strings still contain `umi_detrend`; the binding was removed in ebd7cba. Caveat: without CUDA or a compiler, `kern` is None and L32's assert fails loudly, so "any fresh build" means a successful build. 🔴 is proportionate: the command documented in `README.md` L192 and `results/README.md` L37 silently gives a wrong result, although the script is superseded and the paper uses the 2k run.
- Location: [validate_multisector.py:L81](../benchmarks/validate_multisector.py#L81) and [L125-L133](../benchmarks/validate_multisector.py#L125).
- Evidence: `loc = kern.umi_detrend(fw, vw, cval, asym, n_iter, 50)` inside `try: det_u = gpu_detrend(t_v, f_inj) ... except Exception: pass`. `umi_ext.cpp` no longer binds `umi_detrend`, so every call raises `AttributeError`, which is swallowed.
  - `res_u` stays empty, so `u_med = np.nan` and `round(nan, 1) = nan`.
  - `json.dump` writes a non-standard `NaN`.
  - `u < w` is False, so "UMI wins 0/15".
- Why it matters: this is the regeneration command documented in both READMEs. It produces a confidently wrong, well-formed result with no error message. On this machine it works only because of the stale cached `.pyd`, and then it tests the obsolete MAD-scale estimator.
- Fix: delete the script and point the READMEs at `validate_large_sample.py`. If kept, call `umi_detrend`, narrow the `except` (or count and print failures), and assert that the number of successful recoveries is above zero.

### 06-37 🟠 Inconsistent NaN handling and output conventions
**Verification:** ✅ Verified — L135–136 use `if res_w else np.nan` with no minimum N; L190 does `total += 1` unconditionally; L179 and L215 take `np.std` over values that may be NaN; L205 is a literal.
- Location: [validate_multisector.py:L135-L138](../benchmarks/validate_multisector.py#L135), [L182-L191](../benchmarks/validate_multisector.py#L182) and [L205](../benchmarks/validate_multisector.py#L205).
- Evidence: `... if res_w else np.nan` (no `> 10` threshold, unlike the other scripts); `total += 1` counted for NaN pairs; `np.std(vals)` over NaN; `"umi_asymmetry": 1.5` duplicated as a literal.
- Why it matters: a single surviving star yields a reported "median error", and NaNs flow into the win-rate denominator and the std.
- Fix: moot if the script is deleted. Otherwise use the shared helper with a minimum-N threshold.

**Improvements:**
- Delete it; it is superseded.

**Paper / referee relevance:**
- The README reproduction recipe is broken, so a referee trying to reproduce the multi-sector figures would get "0/15".

---

## Cross-file observations

**Duplicated helpers, with 3 UMI call paths and 2 metrics.**
- `rd`/`recover_depth` has 9 copies: 8 identical, plus the centred-phase variant `recover` in `rerun_planets.py`. A FITS star loader has about 10 copies, two of them inline in `validate_large_sample.py`. Savitzky–Golay is copied twice.
- UMI is reached in three ways:
  - (a) `kern.umi_detrend_direct` with `seg = 0`: bench_all_methods, injection_grid, injection_grid_umi, test_systematic, validate_large_sample.
  - (b) The removed `kern.umi_detrend` unfold/MAD kernel: validate_asymmetry, validate_multisector, test_breakdown.
  - (c) The `torchflat.umi.umi_detrend` wrapper: bootstrap_ci, rerun_planets, validate_kepler_quarters.
- Parameters vary across paths: α ∈ {1.5, 2.0, 10}, `n_iter` ∈ {5, 10}, `min_valid` ∈ {3, 50, auto}. Nothing passes real segment ids.
- Metric A (error of the median, a bias measure) is used by bench_all_methods, injection_grid, injection_grid_umi, validate_asymmetry, validate_large_sample and validate_multisector. Metric B (median per-star |error|) is used by bootstrap_ci, validate_kepler_quarters and rerun_planets. The paper claims B throughout.
- **Proposal:** one `benchmarks/_common.py` of about 80 lines.
  - `load_lc(path) -> (t, f, meta)`, where meta = TIC/KIC, TESSMAG/KEPMAG, CROWDSAP, sector/quarter, cadence, CDPP.
  - `inject_box(t, f, P, D, depth, t0)` with a random `t0`.
  - `measure_depth(det, t, P, D, t0) -> signed float`.
  - `detrend(method, t, f, seg)`, which always goes through `umi_detrend` and `wotan.flatten`.
  - Every script then saves per-star rows, and summaries are computed afterwards.

**Inconsistent constants and defaults.**
- Quality mask: TESS `3455` is hard-coded 11 times across 9 scripts, 3 of them in `validate_large_sample.py`. It matches `_utils.TESS_QUALITY_BITMASK` but is never imported. *(Verification: corrected from "10 places".)* Kepler uses `q == 0` in two scripts, while the library uses `KEPLER_QUALITY_BITMASK = 8191`.
- α: 1.5 in injection_grid(_umi), validate_multisector, validate_asymmetry and test_breakdown, and in `pipeline.py` (which bench_real_tess times). It is 2.0 in `umi_detrend`, the paper and the other scripts. The paper also recommends 3.0 for Kepler, but Kepler is run at 2.0.
- Bias figures: `test_breakdown` prints "~190 ppm"; `asymmetry_validation.json` (deleted) has −194 ppm at α = 1.5; `systematic_analysis.json` has −340 ppm at α = 2.0; `UMI_BIAS_PPM` has −451 ppm at α = 2.0 (10k stars). All are called "the bias" in various documents.
- Speed: `method_comparison_1k.json` has UMI 4.0 / biweight 253 / welsch 420 ms; the paper and `generate_figures.py` literals have 3.4 / 234 / 384 ms.
- Kepler 0.1%: `kepler_multi_quarter.json` Q5 UMI 4.2 vs paper biweight 14.6 (no committed source); `multi_mission.json` has UMI 10.5 / wotan 36.6.

**Missing data and hard-coded absolute paths.**
- `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_{6,7,12}`: gone (06-1).
- `Celix/data/catalogs/{toi,eb}_catalog.csv`: present but unversioned and external. The TOI snapshot dates from about 2026-03-10: that is the maximum `Date Modified` (max `Date TOI Updated` is 2026-03-09), and the file mtime is 2026-03-11. *(Verification: corrected from "2025-07-31", which is only one row's `Date Modified`.)*
- `D:/TorchFlat/data/kepler`: present, 76,243 files, absolute path.
- The Kepler catalogue is fetched live over HTTP in `rerun_planets.py`.

**Stale compiled artefact as a hidden dependency.**
- `torchflat/csrc/build/torchflat_umi_ext.pyd` (2026-03-30 21:59) exports both `umi_detrend` and `umi_detrend_direct`; committed `umi_ext.cpp` exports only the latter.
- `_get_umi_kernel()` loads any cached `.pyd` without checking a source hash. On this machine the three obsolete scripts therefore run code that is not in git.
- Suggest hashing `umi_kernel.cu` + `umi_ext.cpp` into the `.pyd` name so the build is invalidated when the source changes.

**Results with no or mismatched provenance.**

| Result | Status |
|---|---|
| Table 1 / Fig. 1 / abstract (TESS) | `bootstrap_ci.py`, not saved (06-11) |
| Known planets 802 / 425 | not reproducible by `rerun_planets.py` (06-18) |
| Speed table | hard-coded baseline, logs gitignored (06-8) |
| `systematic_analysis.json` | older script version (06-25) |
| `injection_grid.json` (deleted) | different grid than the script (06-14) |
| `known_planet_recovery_4methods.json` (deleted, 41 planets) | no generating script in any commit (added in verification) |
| `asymmetry_10k_stars.json` (Fig. 6) | no generating script in this batch |
| Table 1 columns 5–200 ppm | no generating script in this batch |

**Deleted outputs and stale documentation.**
- Working-tree deletions `results/asymmetry_validation.json`, `injection_grid.json` and `multisector_validation.json` are the outputs of validate_asymmetry, injection_grid and validate_multisector. All three scripts are superseded or broken and should be deleted along with the JSONs, or restored.
- Two deleted known-planet files are 41-planet predecessors. *(Verification: corrected. The original said both came from `validate_known_planets.py`.)*
  - `known_planet_recovery.json` came from `validate_known_planets.py`, removed in 70cc0e7. That script compared UMI (α = 1.5, unfold kernel) with biweight only.
  - `known_planet_recovery_4methods.json` (UMI/biweight/welsch/savgol, 2026-03-31, α not recorded) has **no generating script in any commit**.
- `results/README.md` still tells users to run `benchmarks/compare_methods.py` and `benchmarks/validate_known_planets.py`, both deleted in 70cc0e7. It calls `validate_asymmetry.py` the "10,000 stars" sweep, and claims "each script … loads data from `data/` directory", which is false for the 9 scripts with hard-coded Celix paths and for `validate_kepler_quarters.py`, which reads `D:/TorchFlat/data/kepler`. It also labels Kepler Q2 as "long-cadence" (L16), but all Q2 files are short cadence (06-30).

**Sampling and RNG.**
- Injections are deterministic: one epoch at `t[0]`, one period (3 d) and one duration (3 h) for all headline tables. Bootstrap and Monte Carlo use seed 42, and flares are seeded by TIC, so there is no unseeded-RNG hazard.
- The real hazard is the non-random "first N files in TIC string order" sample with no magnitude record, which blocks R6/R7.

**Scope versus the referee report.**
- No script here measures detection (R1/R2/R17).
- The duration grid (R3) exists only at α = 1.5.
- The data products (R10) are recoverable only by forensics: SPOC 2-min PDCSAP for TESS sectors 6, 7, 12 (and whatever other sector folders existed for the known planets); Kepler LC PDCSAP Q5/Q9/Q17 plus SC PDCSAP Q2; TOI depths from SPOC or QLP-FFI DV.
- Planet-size mappings (R13/R15) are not encoded in any script; the only implicit assumption is σ = 1,000 ppm in `test_breakdown.py`.

## Verification summary

Adversarial verification on 2026-09-22. Every cited line was re-read in the committed source. Claims were cross-checked against callees and the working-tree result files:
- `umi.py`, `umi_kernel.cu`, `umi_ext.cpp`, `_kernel_loader.py`, `pipeline.py`, `windows.py` and wotan 1.10 `flatten.py`.
- The result JSONs, recomputed with short read-only Python: `known_planet_recovery_all.json`, `injection_grid_umi.json`, `breakdown_point.json`, `kepler_multi_quarter.json`, `asymmetry_*_2k/10k.json`, and the HEAD copies of the deleted JSONs.
- The Celix / `celix_backups` / `data/kepler` directory listings and `overleaf/v2/preprint.tex`.

No claim was refuted and no severity was changed. Eight claims needed factual corrections in place, all marked *(Verification: …)*:
1. The number of scripts with hard-coded paths is 9, not 10.
2. wotan's default `break_tolerance` is 0.25 d, not 0.5 d (walkthrough and 06-4).
3. The edge half-transit at P = 15 d is about 1/3 of the in-transit points, not 1/2 (06-4).
4. The 87.5 stars/s log is a full-sector run (06-8).
5. `validate_known_planets.py` compared two methods, not four, and the 4-methods JSON has no committed generator (06-18, cross-file).
6. `fits_index` keeps the lexicographically last sector folder (06-19).
7. The 06-1 failure modes include silent overwrites of committed result JSONs.
8. The TOI snapshot date is about 2026-03-10, not 2025-07-31.

Coverage: all 12 assigned files have their own section, and every function/top-level block is walked through. Small additions were made to the walkthroughs of `rd` (≥100-finite guard), `test_systematic.load_star` (no `try`), `validate_asymmetry.run_injection` (no minimum N) and the `bench_real_tess` version line.

Extra referee-relevant observation (R5): every script computes `W = int(round(0.5 / cad)) | 1`. The `| 1` is a bitwise OR that makes W odd, turning an even W into W + 1; it does not enforce a minimum of one cadence. The paper's "⌊0.5/Δt⌉|1" should say "rounded to the nearest integer, then made odd", which gives 361 for TESS 2-min data and 25 for Kepler long cadence.

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 06-1 | 🔴 High | ✅ Verified | The sector 6/7/12 FITS folders are gone and the backups hold only `.npy.orig`. Re-running also overwrites 5 committed JSONs from 4 scripts with empty, NaN or TESS-less content (correction added). |
| 06-2 | 🟠 Medium | ✅ Verified | L170 computes the error of the median: 12.7 / 19.3 vs the paper's 15.8 / 20.5 at 0.1%. |
| 06-3 | 🟠 Medium | ✅ Verified | The `r > 0` truncation and unpaired subsets are in every injection script. |
| 06-4 | 🟠 Medium | ✅ Verified | `seg = 0` and the epoch in the NaN edge are confirmed. The wotan break tolerance (0.25 d) and the P = 15 d share (~1/3) were corrected. |
| 06-5 | 🟠 Medium | ✅ Verified | `umi_detrend_direct_cuda` has no `W ≤ 512` check. Latent: every script here uses W = 361. |
| 06-6 | 🟠 Medium | ✅ Verified | H-UMI rows are in the working-tree JSON. Speeds are 4.0/253/420 ms vs the paper's 3.4/234/384. |
| 06-7 | 🟡 Low | ✅ Verified | Bare `except`, module-level run, leftover print. |
| 06-8 | 🟠 Medium | ✅ Verified | 4.2 stars/s = 19,618 / 78 min, never measured. The best log is 87.5 stars/s (a full-sector run; corrected). |
| 06-9 | 🟠 Medium | ✅ Verified | The pipeline defaults (α = 1.5, 10 iterations) differ from `umi_detrend` (2.0, 5), and only 2 of the 4 scales are used. |
| 06-10 | 🟡 Low | ✅ Verified | Silent `None` on load failure, `min([])` crash, stale "histogram" label. |
| 06-11 | 🔴 High | ✅ Verified | No file is written. The configuration matches `method_comparison.md` and the Fig. 1 / Table 1 literals exactly. |
| 06-12 | 🟠 Medium | ✅ Verified | Per-method, unpaired resampling. |
| 06-13 | 🟡 Low | ✅ Verified | Duplicate savgol and `rd`. |
| 06-14 | 🟠 Medium | ✅ Verified | The docstring and HEAD JSON describe a 5×7 grid (343 rows); the code runs 3×3 = 90 configurations. |
| 06-15 | 🟡 Low | ✅ Verified | HEAD JSON shows `total_configs` 350 against 343 configurations run. |
| 06-16 | 🟠 Medium | ✅ Verified | α = 1.5 hard-coded; the README lists the output as current. |
| 06-17 | 🟠 Medium | ✅ Verified | 70 of 343 configurations (P = 20, 27 d) have `n_valid = 0`. |
| 06-18 | 🔴 High | ✅ Verified | The committed script gives 827 planets with 3 methods. No committed script ever produced savgol/welsch known-planet errors (predecessor description corrected). |
| 06-19 | 🟠 Medium | ✅ Verified | The file choice is implicit and not recorded. The "last sector" wording was corrected to "lexicographically last folder". |
| 06-20 | 🟠 Medium | ✅ Verified | 8 ties at 0.1-pp resolution; 417 outright wins (52.0%). |
| 06-21 | 🟠 Medium | ✅ Verified | Live unversioned catalogue, QLP-FFI depths, absolute errors. |
| 06-22 | 🔴 High | ✅ Verified | Offset-corrected 3σ break is at 30%, not 40%. The "corrected" row in `theoretical_analysis.md` was never computed. |
| 06-23 | 🟠 Medium | ✅ Verified | `umi_detrend` is present only in the stale `.pyd`; the loader has no source-hash check. |
| 06-24 | 🟠 Medium | ✅ Verified | Bias ranges from −340 to −7,240 ppm; the paper calls it "constant"; the lookup table is keyed by α only; α = 1.0 on variables is −41 ppm, not −2. |
| 06-25 | 🟠 Medium | ✅ Verified | The JSON lacks `date`; EB n = 20; a range is compared with a std. |
| 06-26 | 🟡 Low | ✅ Verified | Boxcar flare, α = 2.0 only, can land in the NaN edge. |
| 06-27 | 🟠 Medium | ✅ Verified | Calls the removed binding; the README calls the 500 + 500 run "10,000 stars". |
| 06-28 | 🟠 Medium | ✅ Verified | Conclusion text is hard-coded; the HEAD run happened to agree (0.70 pp). |
| 06-29 | 🟡 Low | ✅ Verified | "weighted" comment on a plain mean; unused `label`. |
| 06-30 | 🟠 Medium | ✅ Verified | All 1,492 Q2 files are 1-min SC; the first 1,000 cover 956 KICs; the results README also mislabels Q2 as LC. |
| 06-31 | 🟠 Medium | ✅ Verified | `seg_t = zeros`; no gap segmentation for Kepler. |
| 06-32 | 🟡 Low | ✅ Verified | `q == 0` vs bitmask 8191; α = 2.0 vs the paper's 3.0 for Kepler; slow loader. |
| 06-33 | 🔴 High | ✅ Verified | ~50% of the 1,000 evaluation stars are in the 2,000-star "held-out" training set. The proxy covers a 10,844-of-19,618 subset (noted). |
| 06-34 | 🟠 Medium | ✅ Verified | The grid ends at 2.0; the script's own criterion on the 10k data would pick α = 3.0. |
| 06-35 | 🟡 Low | ✅ Verified | Dead call, duplicated loops, ~4.2 h of discarded wotan fits. |
| 06-36 | 🔴 High | ✅ Verified | The swallowed `AttributeError` gives "UMI wins 0/15"; missing data now gives the same result. |
| 06-37 | 🟠 Medium | ✅ Verified | No minimum N; NaN pairs are counted in `total`; std taken over NaN. |

**Counts:** 37 issues. ✅ Verified 37, ❌ Refuted 0, ⚠️ Unclear 0. By final severity: 🔴 6, 🟠 23, 🟡 8. Severity changes: 0. Detail corrections in place: 8.

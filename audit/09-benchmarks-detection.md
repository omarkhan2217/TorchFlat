# 09 — Detection benchmarks (TLS / MES / LRT) — April work

> **Scope.** This batch covers twelve untracked April-2026 scripts in `benchmarks/`: `tls_detection_comparison.py`, `tls_diagnostic.py`, `tls_topn_rerun.py`, `merge_tls_results.py`, `tls_mes_analysis.py`, `tls_lrt_detection.py`, `tls_lrt_blind.py`, `itls_detection.py`, `weighted_lrt.py`, `real_planet_tls_recovery.py`, `planet_recovery_all_methods.py` and `detection_floor_analysis.py`. It also covers their outputs in `benchmarks/results/`, checked for structure and summary numbers only: `tls_detection*.json`, `tls_detection_progress*.json`, `real_planet_tls_recovery.json`, `real_planet_tls_topn.json`, `mes_analysis.json`, `tls_lrt.json`, `tls_lrt_blind*.json`, `itls_detection.json`, `weighted_lrt.json`, `detection_floor.json` and `known_planet_recovery_all_methods.json`. I read every script line by line. Callees (`torchflat/umi.py`, `torchflat/hierarchical.py`, `torchflat/gaps.py`, the installed `transitleastsquares/stats.py`) were read only as far as needed to judge correctness. Numbers marked "(recomputed)" come from short read-only Python passes over the stored JSON and `.npy` caches; nothing was re-run. Audit date: **2026-09-22**. Severity legend: 🔴 High = wrong results, a crash, data loss, or an invalid science claim; 🟠 Medium = a latent bug, something fragile or misleading, or a reproducibility hazard; 🟡 Low = dead code, style, or a nit.

## Batch summary

- **What the batch does.** These scripts are the only code in the repo that measures transit *detection*, as opposed to depth preservation. Referee comments R1, R2 and R17 turn on detection. There are two data sets:
  - **Synthetic injections** (`tls_detection_comparison.py`): 200 TESS sector-6 2-min SPOC PDCSAP stars; box transits with P = 3 d and duration 3 h at depths of 0.1 / 0.3 / 0.5 / 1.0 %; TLS search; detection means SDE ≥ 7 and a period within 1 %; one null (no-injection) run per star.
  - **Real confirmed planets** (`real_planet_tls_recovery.py`, then `tls_topn_rerun`, `tls_mes_analysis`, `tls_lrt_detection`, `tls_lrt_blind` and `itls_detection` all reuse its cache in `results/tls_real/cache`): 724 light curves, 82 TESS (sectors 6–12, 2-min; corrected in verification from "3–9") and 642 Kepler. The Kepler files are 426 Q17 long cadence, 141 Q5 LC, 55 Q9 LC and 20 Q2 short cadence (1-min). The per-run table holds 949 planet entries.
- **Does any result show UMI improving detection over biweight? In a blind period search, no. Every blind-search result has UMI slightly *behind* biweight.**

  | Experiment (stored JSON) | UMI | H-UMI | biweight | welsch |
  |---|---|---|---|---|
  | Injection, SDE ≥ 7, 0.1/0.3/0.5/1.0 % (of 200) | 122/151/167/181 | 107/149/162/176 | **128/154/169/185** | 124/152/166/185 |
  | Injection null-run SDE ≥ 7 ("false alarms", of 200) | 35 | 32 | 48 | 43 |
  | Injection, false alarms matched at 20/200 (recomputed) | 118/150/164/180 | 105/146/161/175 | **123/153/167/184** | 121/150/166/183 |
  | Real planets, TLS SDE ≥ 7 (of 949 runs) | 254 | 233 | **276** | 264 |
  | Real planets, top-1 / top-5 peaks (of 724) | 208 / 212 | 192 / 199 | **223 / 231** | 217 / 225 |
  | Iterative TLS, 3 passes (of 724) | 217 | 202 | **236** | 229 |
  | "Blind LRT" grid search (of 724; grid invalid, 09-21) | 98 | **104** | 101 | 102 |
  | TLS candidates re-ranked by MES (of 724) | **168** | 153 | 160 | 158 |
  | MES at the *known* ephemeris, ≥ 7.1 (of ~652) | 242 | **271** | 222 | 218 |

  UMI scores higher than biweight only when the transit ephemeris is *given* and the noise is taken as white per-cadence scatter (MES, 09-15). There its better depth preservation shows up directly: the UMI/biweight per-cadence σ ratio is 0.998 and UMI's measured depth is higher by a median of 15 ppm (recomputed). In the injection test the paired counts at 0.1 % are 3 stars detected only by UMI and 9 only by biweight (exact McNemar p ≈ 0.15), so the two are statistically indistinguishable, with UMI nominally worse. This supports R2 and means the paper's detection claims must stay "potential" (R1).
- **H-UMI's deficit is partly a bug (🔴 09-32).** For every Kepler file, H-UMI was run with `cadence_minutes=29.4`, including the 20 one-minute short-cadence light curves. Its window was therefore 33 minutes long. On those files H-UMI finds 3 of 26 planets; UMI-agg finds 13 and every other method finds 14.
- **The "gold-standard blind LRT" is invalid (🔴 09-21).** It searches 500 log-spaced periods and 40 phases, which is far too coarse. It recovers about 14 % of planets for every method, against about 30 % for TLS. `fig13_metric_comparison` uses it as the "unbiased" metric on which H-UMI "wins".
- **The weighted-LRT experiment cannot answer its own question (🔴 09-28).** Its result is fixed by a hand-set σ calibration constant. The stored JSON was also produced by code that is not in the repo (09-29).
- **R17 null distribution.** This data already exists. The 200 null (no-injection) TLS runs per method give these null SDE distributions (mean ± sd):

  | Method | Null SDE |
  |---|---|
  | UMI | 6.15 ± 2.15 |
  | H-UMI | 6.05 ± 2.33 |
  | biweight | 6.35 ± 2.27 |
  | welsch | 6.39 ± 2.74 |

  UMI's null distribution is *not* inflated relative to biweight. Every script divides the detrended flux by its median before searching, which removes UMI's constant offset (the stored UMI null caches have a median of −444 ppm). No null runs exist for the MES or LRT statistics, but the cached null arrays in `tls_detection/cache/null_*.npy` (800 files) would let one compute them without a GPU.
- **Magnitude stratification (R2, R6, R7, R18).** No stored record includes Tmag, Kepmag or CDPP. They can be joined in afterwards:
  - `planet_id` is the TIC or KIC. The TOI CSV has `TESS Mag` and `Stellar Radius`; the Kepler cumulative table has `koi_kepmag`.
  - Injection records carry `tic…_s0006` names, but the sector-6 FITS files are no longer on disk.
  - `mes_analysis.json` stores the per-method `sigma_ppm`, which is usable as a noise-level proxy.
- **Reproducibility.** Every script depends on the external Celix tree. Its `sector_*` sub-directories no longer exist (the folder now holds only a flat set of 15,889 `_s0001` files), so the TESS halves cannot be re-run. Planet ephemerides are fetched live from the deprecated `nstedAPI` endpoint. Several summaries are misleading or wrong as stored (09-3, 09-25).
- **R3 (window vs. duration).** A duration split can be recomputed from stored data (top-1 recovery joined with catalog durations from `mes_analysis.json`, over the 654 light curves it covers). Planets with T14 > 6 h are almost never recovered by any method: UMI 4 of 92, biweight 4 of 92, H-UMI 5 of 92. For T14 < 3 h the numbers are 108, 124 and 104 of 284. This is confounded with long periods in 32-day Q17 windows, but it is directly relevant to R3.

---

## `benchmarks/tls_detection_comparison.py` — 513 lines — untracked

**Role:** An injection–recovery **detection** experiment on real TESS sector-6 stars. It compares UMI, H-UMI, wotan biweight and wotan welsch through TLS, with a null (no-injection) run for every star. It is the only experiment in the repo that is structurally what R1/R2 ask for, although it covers a single period, duration and sector, and no magnitude information is recorded.

**Walkthrough:**
- `L1–18`: module docstring. It lists the pipeline (N sector-6 stars; box injection at P = 3.0 d, duration 3.0 h; 4 methods; TLS; detected if SDE ≥ 7 and \|P_rec − P_inj\|/P_inj < 1 %; null runs give the false-alarm rate) and the outputs. The docstring's cache layout `tls_detection/<method>_<depth>/<star>.npy` does not match the real names, which are `cache/inj_{m}_{depth}_{star}.npy` and `cache/null_{m}_{star}.npy`.
- `L19–34`: imports. A global `warnings.filterwarnings("ignore")` hides every warning, including numerical ones. `NUMEXPR_MAX_THREADS=2`.
- `L36–57`: configuration.
  - `DATA_DIR` is hard-coded to `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6`, which **no longer exists**.
  - `OUT_DIR` and `CACHE_DIR` are created as an import-time side effect.
  - `INJ_PERIOD = 3.0` d and `INJ_DURATION_H = 3.0` h.
  - `DEPTHS = [0.001, 0.003, 0.005, 0.01]`, i.e. 1,000–10,000 ppm. There are no sub-1000-ppm depths, although the paper's depth tables go down to 5 ppm.
  - `SDE_THRESHOLD = 7.0`, `PERIOD_TOL = 0.01`, TLS period range 0.5–20 d.
- `L62–79` `load_stars(n)`:
  - Takes the **first n files in sorted filename (TIC) order**. This is not random and not magnitude-stratified.
  - Reads `TIME`, `PDCSAP_FLUX` and `QUALITY`, keeps `(q & 3455) == 0` plus finite values, and requires more than 1,000 valid points. 3455 is the same value as `torchflat._utils.TESS_QUALITY_BITMASK`, but it is hard-coded here.
  - A bare `except` skips unreadable files. Returns `(t, f, stem)`; no header data (TESSMAG, CDPP, CROWDSAP) is kept.
- `L85–92` `inject_box_transit(t, f, period, duration, depth)`:
  - Phase is computed from `t[0]`, so the first transit is centred on the first cadence and half of it falls before the data.
  - Subtracts `depth * median(f)` in flux units, which gives a fractional depth relative to the median.
  - The box shape differs from TLS's limb-darkened template. This is a small mismatch shared by all methods.
- `L98–106` `_get_device`: lazily caches `cuda` or `cpu`.
- `L109–119` `detrend_umi`: builds `[1, L]` tensors (float32 flux, float64 time), with `valid = True` everywhere and **`segment_id = 0` everywhere**. Calls `umi_detrend(..., asymmetry=2.0)` with the default window of 0.5 d and cval 5. Returns flux/trend, with NaN for the first and last W//2 cadences.
- `L122–132` `detrend_humi`: the same tensors into `hierarchical_detrend` with its defaults (0.65 d window, cval 3.0, cadence auto-detected). Returns the detrended row.
- `L135–138` `detrend_wotan`: `flatten(method, window_length=0.5)`. wotan's defaults include `break_tolerance=None`, which wotan sets to `window_length/2` = 0.25 d and which splits at gaps, and `edge_cutoff=0`.
- `L141–148` `detrend`: dispatches on the method name.
- `L156–172` `_wotan_worker(args)`: returns early if the output is cached; otherwise loads the time and injected-flux `.npy` files, flattens, saves float32, and returns `"ok"` or a truncated error string.
- `L175–271` `stage1_detrend(stars, n_wotan_workers=6)`:
  - **Pass A (`L178–213`)** saves `time_{name}.npy`, the null flux, and the injected flux for each depth to `_inj_tmp`, and queues wotan jobs (null plus 4 depths × 2 methods) and GPU jobs (null plus 4 depths × UMI/H-UMI).
  - **Pass B (`L215–234`)** runs UMI and H-UMI serially on the GPU, printing progress every 200 jobs.
  - **Pass C (`L236–260`)** runs wotan in a spawn pool through `imap_unordered(chunksize=2)`.
  - **Cleanup (`L262–268`)** deletes the temporary injected fluxes, so raw flux cannot be recovered later.
  - Returns `(n, 0, errs)`; `main` never uses the return value.
- `L277–324` `tls_worker(args)`:
  - Loads the cached time and detrended flux, drops non-finite values, and gives up below 500 points.
  - **Divides by the median**. The comment notes that TLS fails when the median is not 1; this step also removes UMI's constant offset (median −444 ppm over the 200 null caches, recomputed; an earlier draft said −451).
  - Runs TLS with a period range of 0.5–20 d, `use_threads=1`, and stdout silenced.
  - For injection runs, detected means SDE ≥ 7 and the period within 1 %. For null runs, detected means SDE ≥ 7 at any period.
- `L327–351` `build_job_list(stars)`: enumerates the injection jobs (depth × method), then the null jobs (method). `run_id` increments only for cache files that exist.
- `L354–390` `stage2_tls`:
  - Applies the optional method filter, then resumes by skipping `run_id`s already in `tls_detection_progress.json`.
  - Runs a spawn pool with `imap_unordered(chunksize=1)` and rewrites the whole progress JSON every `max(50, n/40)` results.
- `L396–427` `summarize(results, n_stars)`: builds detection counts, median SDE per method and depth, and false-alarm counts and rates, initialised with zeros for **all** `METHODS` whether or not they ran.
- `L433–509` `main()`:
  - Command-line options: `--n-stars 200`, `--n-workers 6`, `--n-wotan-workers 6`, `--methods`, `--skip-detrend`, `--skip-tls`.
  - Runs stages 1 → 2 → summarize and writes `results/tls_detection.json` (config plus summary plus per_run) through a `default=` lambda.
  - Prints the detection and false-alarm tables.
- `L512–513`: entry point.

**Issues:**

### 09-1 🟠 UMI and H-UMI run without gap segmentation, while wotan splits at gaps
**Verification:** ✅ Verified — `st = torch.zeros(...)` at L117/L130 (also `real_planet_tls_recovery.py` L163/L177, `weighted_lrt.py` L71, `planet_recovery_all_methods.py` L130), and neither `umi_detrend` nor `hierarchical_detrend` derives segments from `time`. Recomputed: all 200 UMI null caches have 0 NaN within ±200 cadences of the 1.10–1.38 d gap. Correction: wotan's default `break_tolerance` is `window_length/2` = 0.25 d here, not 0.5 d; it still splits the gap. The causal link to UMI's SDE deficit is plausible but not tested.
- Location: [tls_detection_comparison.py:L117](../benchmarks/tls_detection_comparison.py#L117), [L130](../benchmarks/tls_detection_comparison.py#L130). The same pattern appears in [real_planet_tls_recovery.py:L163](../benchmarks/real_planet_tls_recovery.py#L163), [L177](../benchmarks/real_planet_tls_recovery.py#L177), [weighted_lrt.py:L71](../benchmarks/weighted_lrt.py#L71) and [planet_recovery_all_methods.py:L130](../benchmarks/planet_recovery_all_methods.py#L130).
- Evidence: `st = torch.zeros(1, L, dtype=torch.int32, device=dev)`. The cached sector-6 light curves have a 1.10–1.38 d mid-sector gap (recomputed). The UMI null outputs contain **0 NaN within ±200 cadences of the gap**, so the 361-sample windows straddle it and mix pre- and post-downlink flux. The window has a fixed length in samples, so it spans about 1.7 d of wall-clock time at the gap. wotan's default `break_tolerance` (`window_length/2` = 0.25 d) treats the gap as a segment edge.
- Why it matters: UMI is not being tested the way the library pipeline runs it (`torchflat.gaps.detect_gaps` followed by segment-aware windows). Post-gap ramps are the dominant TESS systematic. A trend that bridges the gap leaves correlated residuals, which produce spurious TLS peaks and lower SDE. This is exactly the metric on which UMI trails biweight. The UMI-vs-biweight detection comparison is therefore not like-for-like.
- Fix: compute `segment_id, _ = detect_gaps(tt, vt)` (or run `torchflat.pipeline`) before `umi_detrend` and `hierarchical_detrend` in every script, then re-run the TLS stage from the new cache.

### 09-2 🟡 Injection epoch at `t[0]` falls inside UMI's NaN edge
**Verification:** ✅ Verified — L87 puts the epoch at `t[0]`. Recomputed: every one of the 200 UMI null caches has exactly 360 NaN (180 per edge, W = 361), against 0 for H-UMI, biweight and welsch.
- Location: [tls_detection_comparison.py:L87](../benchmarks/tls_detection_comparison.py#L87)
- Evidence: `phase = ((t - t[0]) % period) / period` puts transit 0 at the first cadence. UMI blanks the first and last W//2 = 180 cadences (6 h); the median UMI output has 360 NaN (recomputed). H-UMI and wotan produce 0 NaN.
- Why it matters: the half-transit at t0 (about 1.5 h, roughly 7 % of the in-transit points over the 21.8-d sector) is present for biweight, welsch and H-UMI but deleted for UMI alone. That costs UMI about 3 % in expected S/N: a small bias, but always against UMI.
- Fix: draw a random epoch per star from a seeded RNG, or put `T0 = t[0] + P/2`, and store T0 in `per_run`.

### 09-3 🟠 A filtered run overwrites the canonical `tls_detection.json` with zero rows for the other methods
**Verification:** ✅ Verified — the stored `tls_detection.json` holds 2,000 biweight/welsch rows but reports 0 detections and a 0.0 false-alarm rate for UMI and H-UMI. `generate_figures.py` L1368–1369 falls back to this file whenever `tls_detection_merged.json` is missing.
- Location: [tls_detection_comparison.py:L400](../benchmarks/tls_detection_comparison.py#L400), [L483](../benchmarks/tls_detection_comparison.py#L483)
- Evidence: `det_counts = {m: {d: 0 for d in DEPTHS} for m in METHODS}`, always written to `tls_detection.json`. The stored `tls_detection.json` (biweight/welsch run) reports `"umi": {"0.001": 0, ...}` with `false_alarm_rate` `"umi": 0.0` and `"humi": 0.0`, and its top-level `methods` still lists all four.
- Why it matters: anyone opening the file with the canonical name, which is also the fallback in `generate_figures.fig9_tls_detection` (`merged if merged.exists() else tls_detection.json`), reads "UMI detects nothing, with zero false alarms".
- Fix: summarise only the methods present in `results` (`sorted({r["method"] for r in results})`). When `--methods` is given, write to `tls_detection_<methods>.json`, and make `merge_tls_results.py` the only producer of the canonical file.

### 09-4 🟠 Null runs are not signal-free, so "false-alarm rate" mixes real astrophysical signals with detrending artefacts
**Verification:** ✅ Verified — L318. Recomputed: the best null period lies within 1 % of 3 d for 1/2/3/3 stars (UMI/H-UMI/biweight/welsch); the false-alarm rates are 17.5/16/24/21.5 %. `eb_catalog.csv` and `toi_catalog.csv` are both present in Celix `data/catalogs`.
- Location: [tls_detection_comparison.py:L316-L318](../benchmarks/tls_detection_comparison.py#L316-L318)
- Evidence: `detected = sde >= SDE_THRESHOLD  # false alarm if any`. The stars are simply the first 200 files, with no vetting against TOIs or eclipsing binaries. The stored null "false-alarm" rates are 16–24 %. The best null periods fall within 1 % of 3 d for only 1–3 stars per method (recomputed), so the SDE ≥ 7 null hits are mostly real variability, EBs or rotation.
- Why it matters: 17.5 % "FAR" for UMI against 24 % for biweight reads as a detrender property, but it is dominated by stellar signals that an ideal detrender should *preserve*. The numbers cannot be quoted as an R17 false-alarm rate without that caveat.
- Fix: cross-match the stars against the TOI and EB catalogs (both CSVs are in `Celix/data/catalogs`) and report the null rate on the clean subset. Also report the SDE threshold at a fixed null false-alarm fraction, which is the recomputed matched-FAR table in the summary.

### 09-5 🟠 Resume logic keyed on a `run_id` that depends on which cache files exist
**Verification:** ✅ Verified (latent) — the ordinal `run_id` resume works exactly as described in all four scripts. The stored outputs contain no duplicated (star/planet, method, depth) keys, so no holes or duplicates have occurred yet.
- Location: [tls_detection_comparison.py:L336-L337](../benchmarks/tls_detection_comparison.py#L336-L337), [L360-L368](../benchmarks/tls_detection_comparison.py#L360-L368). The same pattern is in [tls_topn_rerun.py:L180-L184](../benchmarks/tls_topn_rerun.py#L180-L184), [tls_lrt_blind.py:L211-L217](../benchmarks/tls_lrt_blind.py#L211-L217) and [real_planet_tls_recovery.py:L370-L376](../benchmarks/real_planet_tls_recovery.py#L370-L376).
- Evidence: `if not Path(flux_path).exists(): continue` happens before `run_id += 1`, and resume skips `j[0] in done_ids`. In `tls_lrt_blind`, jobs also depend on `durations`, which comes from a live network fetch (`except Exception: pass`).
- Why it matters: if a stage-1 error is fixed, or the Kepler catalog fetch succeeds on a retry, every later `run_id` shifts. Resume then skips jobs that never ran and re-runs others, silently leaving holes and duplicates in `per_run`.
- Fix: key resume on a natural key such as `(star, method, depth, kind)` or `(mission, planet_id, method)`, not an ordinal.

### 09-6 🟠 The input directory no longer exists, and `load_stars` silently returns an empty list
**Verification:** ✅ Verified — `ls` of `sector_6` fails. Traced: `load_stars` → `[]`, then `stage2_tls` returns the old progress rows unchanged (no jobs), then `summarize(results, 0)` writes `n_stars: 0` over them.
- Location: [tls_detection_comparison.py:L39](../benchmarks/tls_detection_comparison.py#L39), [L65](../benchmarks/tls_detection_comparison.py#L65)
- Evidence: `DATA_DIR = Path("C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6")`. `ls` of that path fails ("No such file or directory"); the Celix `fits/` folder now holds only `k2/`, `kepler/` and 15,889 `tic*_s0001.fits` files. `Path.glob` on a missing directory yields nothing, so `load_stars` returns `[]`, and `main` writes `n_stars: 0` together with the old progress records.
- Why it matters: the experiment cannot be regenerated, and a re-run corrupts the summary instead of failing.
- Fix: make `DATA_DIR` a command-line option or environment variable, `raise` if fewer than `n` stars load, and write the TIC list (plus Tmag) into the JSON.

### 09-7 🟡 The star sample is the first 200 TIC-sorted files, with no magnitude or noise recorded
**Verification:** ✅ Verified — L65–67 take the first n files in sorted order; no header keyword is read.
- Location: [tls_detection_comparison.py:L65-L67](../benchmarks/tls_detection_comparison.py#L65-L67)
- Evidence: `for f in sorted(DATA_DIR.glob("*.fits")): if len(stars) >= n: break`.
- Why it matters: the sample is neither random nor magnitude-stratified (R2, R7). It is also a subset of the "first 1000/1100 sorted" set used for the paper's depth tables (`bench_all_methods.py`, `bootstrap_ci.py`); see the cross-file observations.
- Fix: select a seeded random sample, or stratify by `TESSMAG` from the FITS header, and store `tmag` and `cdpp` per star.

### 09-8 🟡 The `json.dump(default=…)` NaN hook is dead code, so NaN is written as a bare `NaN` token
**Verification:** ✅ Verified (latent) — `default=` is called only for objects that are not serialisable. The hook appears in 10 of the 12 scripts; it is absent from `planet_recovery_all_methods.py` and from `tls_diagnostic.py`, which writes no JSON. A grep finds 0 `NaN`/`Infinity` tokens in all 11 stored outputs, so strict-JSON consumers are not broken today.
- Location: [tls_detection_comparison.py:L496](../benchmarks/tls_detection_comparison.py#L496). The same line appears in every script of this batch except `planet_recovery_all_methods.py`.
- Evidence: `default=lambda x: None if isinstance(x, float) and not np.isfinite(x) else x`. `json` calls `default` only for objects it cannot serialise. Python floats, NaN included, are serialisable, so they are emitted as `NaN` (because `allow_nan=True`).
- Why it matters: the output is not strict JSON (jq, JavaScript and some parsers reject it), and the code does not do what its author intended.
- Fix: sanitise explicitly (`None if not math.isfinite(v) else v` when building each record) and pass `allow_nan=False`.

**Improvements:**
- Use `torchflat.gaps.detect_gaps` for segment IDs (09-1) and `TESS_QUALITY_BITMASK` from `torchflat._utils` in place of the literal 3455.
- Batch UMI over all stars in one `[B, L]` call (the kernel is built for batches) instead of about 2,000 serial single-star calls.
- Add sub-1000-ppm depths (100–500 ppm) and several durations (1, 3, 6, 12 h) and periods. Record the per-star Tmag and a 1-hour CDPP so detection efficiency can be plotted against magnitude and duration-to-window ratio (R2, R3, R6, R7).
- Report detection at a matched null false-alarm fraction (ROC) alongside the fixed SDE ≥ 7 count.
- Store the TLS `snr`, `depth` and `duration` per run as well, which costs nothing.

**Paper / referee relevance:**
- **R1/R2.** This is the only existing injection-detection experiment. Result: UMI ≈ biweight, nominally worse by 3–6 detections per 200 at each depth. The difference is not significant (paired 3 vs 9 at 0.1 %). H-UMI is worse still. Detection claims must stay "potential".
- **R17.** The null SDE distributions (listed in the batch summary) show no inflation from UMI's offset. The median normalisation at `L299-L301` removes the offset before TLS runs. This directly answers the paper's own "planned for future work" in Sec. 4.5 (`overleaf/v2/preprint.tex` L553–560) with the caveats in 09-4.
- **R10.** TESS SPOC 2-min PDCSAP, sector 6, QUALITY bitmask 3455.
- **R3.** Only a 3 h duration against a 12 h window (ratio 4) is tested.

---

## `benchmarks/tls_diagnostic.py` — 260 lines — untracked

**Role:** A plotting and diagnostic script that tries to explain why wotan detects more injected transits than UMI/H-UMI in `tls_detection_merged.json`. It is meant to produce `figures/fig9b_tls_diagnostic.{pdf,png}`, which is not present in `figures/`.

**Walkthrough:**
- `L1–10`: docstring describing four panels: A, SDE violins per depth; B, null SDE histogram; C, recovered depth vs. SDE; D, null residual RMS.
- `L11–19`: imports, with the `Agg` backend.
- `L21–36`: paths; the merged JSON is loaded **at import time**. Sets `METHODS`, labels and colours, and takes `DEPTHS`, `SDE_THRESH`, `INJ_PERIOD` and `INJ_DURATION` from the JSON.
- `L38–39`: rcParams: serif, 10 pt, 300 dpi.
- `L45–48`: splits `per_run` into injection and null runs with finite SDE.
- `L51–55` `sde_at(rows, method, depth=None)`: returns an array of SDEs.
- `L62–80` `measure_depth(star, method, depth)`: rebuilds the box mask from `t[0]` on the cached detrended injected flux and returns `median(out) − median(in)`, requiring at least 3 in-transit and 50 out-of-transit points. Arrays of different length are **truncated** (`L69–71`).
- `L83–92` `residual_rms(star, method)`: `np.std` (not robust) of the null detrended flux, requiring at least 500 finite points.
- `L98–100`: a 16×10 in figure on a 2×2 GridSpec.
- `L103–137`: Panel A, violins per depth and method, threshold line, group labels at a hard-coded y = 2 (`L124` contains `... if False else 2`), legend built from zero-height bars.
- `L140–154`: Panel B, step histograms of null SDE over 0–20 with 40 bins (`np.linspace(0, 20, 41)` gives 41 edges).
- `L157–190`: Panel C, recovered depth (ppm) vs. SDE at 0.1 % and 0.3 %, with `xlim(-500, 11000)`. The data sit near 1,000 and 3,000 ppm, so most of the axis is empty.
- `L193–224`: Panel D, log-binned (10^1.8–10^5 ppm) histograms of null residual RMS with dotted median lines and text labels (`L212` contains `... if False else 0.5`).
- `L226–235`: suptitle "Why does wotan detect more planets than UMI/H-UMI despite worse depth accuracy?"; saves PDF and PNG.
- `L240–260`: prints numeric summaries: median RMS, median SDE per depth, and the median recovered depth and bias at 0.1 %.

**Issues:**

### 09-9 🟡 Dead `if False else` conditionals
**Verification:** ✅ Verified — L124 and L212 are exactly as quoted.
- Location: [tls_diagnostic.py:L124](../benchmarks/tls_diagnostic.py#L124), [L212](../benchmarks/tls_diagnostic.py#L212)
- Evidence: `axA.get_ylim()[1] * 0.95 if False else 2` and `axD.get_ylim()[1] * 0.02 if False else 0.5`.
- Why it matters: leftover debugging code that obscures the intended placement.
- Fix: replace with the literal (`2`, `0.5`) or use axis-fraction coordinates (`transform=ax.get_xaxis_transform()`).

### 09-10 🟡 Arrays of mismatched length are silently truncated
**Verification:** ✅ Verified (dormant) — L69–71. Stage 1 always saves full-length arrays, so the branch never fires on the current cache.
- Location: [tls_diagnostic.py:L69-L71](../benchmarks/tls_diagnostic.py#L69-L71)
- Evidence: `if f.shape != t.shape: m = min(len(t), len(f)); t = t[:m]; f = f[:m]`.
- Why it matters: a length mismatch means the cache is corrupt or stale. Truncating misaligns time and flux, so the phase mask lands on the wrong cadences.
- Fix: `raise` or return `None` on a mismatch.

### 09-11 🟡 Annotation fonts of 7–8.5 pt on a 16×10 in canvas (R16)
**Verification:** ✅ Verified — sizes 7 (L179, L181, legend L188), 7.5 (L214) and 8.5 (Panel A legend, **L135**, which was missing from the location list) on a 16×10 in canvas. The figure is not in `figures/` and is not cited, so the R16 point is forward-looking.
- Location: [tls_diagnostic.py:L135](../benchmarks/tls_diagnostic.py#L135), [L179-L182](../benchmarks/tls_diagnostic.py#L179-L182), [L188](../benchmarks/tls_diagnostic.py#L188), [L213-L214](../benchmarks/tls_diagnostic.py#L213-L214)
- Evidence: `fontsize=7`, `fontsize=7.5`, `fontsize=8.5`, with `figsize=(16, 10)`.
- Why it matters: once scaled to a journal column width, these become about 3–4 pt, which is exactly referee R16's complaint.
- Fix: design at the final size (7 in wide) with at least 9 pt text, or drop the per-point annotations.

**Improvements:** remove the import-time JSON load (wrap it in `main()`), and use `np.median` together with a 1.4826·MAD RMS in Panel D, because `np.std` is dominated by residual variability.

**Paper / referee relevance:** R1/R2, as an internal diagnosis that wotan out-detects UMI and H-UMI. R16 for the font sizes.

---

## `benchmarks/tls_topn_rerun.py` — 248 lines — untracked

**Role:** Re-runs TLS on the cached real-planet detrended light curves and keeps the top 5 peaks of the power spectrum, to test whether planets missed at the top-1 peak are "buried" (recoverable at top-N) or absent. It writes `results/real_planet_tls_topn.json`.

**Walkthrough:**
- `L1–13`: docstring. "Recovered@N" means any of the top-N peaks is within 1 % of the published period.
- `L14–30`: imports, warnings suppressed, NUMEXPR set to 2.
- `L32–39`: `CACHE = results/tls_real/cache`; the 4 methods; `TOP_N=5`; `MIN_PEAK_SEPARATION=0.02`; `SDE_THRESHOLD=7`; `PERIOD_TOL=0.01`.
- `L42–85` `find_top_n_peaks(periods, power, n, min_sep_frac)`:
  - Keeps finite values (needs at least 10) and re-normalises `(power − mean)/std`.
  - Sorts all bins by descending value and greedily accepts bins more than 2 % (fractional) away from bins already chosen.
  - TLS's `power` is already scaled to mean 0 and std 1 (installed `transitleastsquares/stats.py` L123–127), so the re-normalisation is an identity.
- `L88–121` `tls_worker`: loads, applies a finite mask, returns below 500 points, divides by the median, and sets `per_max = max(20, 1.5·P_pub)`. Runs TLS over 0.5–`per_max` d and takes the top-N from `res.periods` and `res.power`, falling back to `(res.period, res.SDE)`.
- `L124–143` `build_jobs(methods)`: parses `time_{mission}_{pid}.npy` and adds one job per existing `det_{m}_…` file; 724 light curves × 4 methods.
- `L146–161` `attach_published_periods`: builds `{(mission, pid): (period_pub, depth_ppm)}` from `real_planet_tls_recovery.json['per_run']`, so the **last row wins**, and drops jobs without a match.
- `L164–244` `main()`:
  - Command-line options `--n-workers 10` and `--methods`; resume from `tls_topn_progress.json` by `run_id`; spawn pool.
  - Aggregates `counts[m][n]`, the number of runs where a peak among the top n has SDE ≥ 7 and \|ΔP\|/P < 1 %.
  - Writes `real_planet_tls_topn.json` (config, totals, `detections_at_n`, per_run) and prints a table.
- `L247–248`: entry point.

**Issues:**

### 09-12 🟠 For multi-planet light curves, which planet is tested depends on dict "last wins" over a completion-ordered list
**Verification:** ✅ Verified — recomputed: 152 Kepler KICs with two or more distinct periods, 867 Kepler rows over 642 light curves, at most 5 rows per key, and KIC 12470844 at 8.4724 and 60.4189 d. The chosen periods agree between top-N and MES for all 654 shared light curves, so the period choice is latent. The 949 → 724 denominator change is real.
- Location: [tls_topn_rerun.py:L150-L151](../benchmarks/tls_topn_rerun.py#L150-L151). The same idiom is in [tls_lrt_detection.py:L155-L158](../benchmarks/tls_lrt_detection.py#L155-L158), [tls_lrt_blind.py:L146-L149](../benchmarks/tls_lrt_blind.py#L146-L149) and [itls_detection.py:L167-L170](../benchmarks/itls_detection.py#L167-L170).
- Evidence: `pub = {(r["mission"], r["planet_id"]): (r["period_pub"], r["depth_ppm"]) for r in d["per_run"] ...}`. `per_run` is in `imap_unordered` completion order. The recomputed data show 152 Kepler KICs with two or more distinct published periods (e.g. KIC 12470844: 8.47 d and 60.42 d), 867 Kepler runs over 642 light curves, and up to 5 rows per `(mission, pid, method)`.
- Why it matters: for 152 light curves, the planet each downstream experiment scores is effectively arbitrary. It also changes TLS's search range, because `per_max` depends on the chosen `P_pub`. Denominators silently shrink from 949 to 724, which makes the comparison with `real_planet_tls_recovery` apples-to-oranges. A recomputed cross-check found the chosen periods agree between the top-N and MES outputs for all 654 shared light curves, so this is currently latent.
- Fix: count a light curve as recovered if *any* of its planets matches, store `planet_name` and `koi`/`toi` per row, and build a single frozen planet table (see the cross-file observations).

### 09-13 🟡 The top-N picker ranks bins, not local maxima, and re-normalises a spectrum that is already normalised
**Verification:** ✅ Verified — in the installed TLS 1.32, `stats.spectra` (L119–127) already scales `power` to mean 0 and std 1, so L59–64 are an identity; the picker ranks raw bins. The practical impact is small (TLS peak widths are much narrower than 2 %), so Low is right.
- Location: [tls_topn_rerun.py:L59-L84](../benchmarks/tls_topn_rerun.py#L59-L84)
- Evidence: `order = np.argsort(-sde)` over every bin, with a 2 % exclusion. The docstring's claim "(matches TLS internal definition)" holds only because the operation is an identity (TLS `power` already has std 1).
- Why it matters: the shoulders of a broad dominant peak, or of its harmonics, more than 2 % away can fill slots 2–5, so top-N recovery is underestimated. Aliases (P/2, 2P) are never counted.
- Fix: use `scipy.signal.find_peaks(power, distance=…)` and drop the re-normalisation. Optionally report alias matches separately.

**Improvements:** reuse `real_planet_tls_recovery.tls_worker` with a `top_n` argument instead of a fourth copy of the TLS worker. Store the TLS `SDE` alongside the peak list so it can be checked.

**Paper / referee relevance:** R1/R2. At top-1, 208 (UMI) vs 223 (biweight); at top-5, 212 vs 231. Peak stripping does not close the gap.

---

## `benchmarks/merge_tls_results.py` — 77 lines — untracked

**Role:** A one-off script that concatenates the UMI/H-UMI and biweight/welsch runs of `tls_detection_comparison` into `tls_detection_merged.json` and rebuilds the summary.

**Walkthrough:**
- `L1–3`: docstring. It says the output is "a single canonical tls_detection.json"; the file actually written is `tls_detection_merged.json`.
- `L4–11`: imports and the `RESULTS` path.
- `L13–16`: loads `tls_detection_umi_humi.json` and `tls_detection.json` at module level.
- `L18–21`: concatenates `per_run` and renumbers `run_id` 0..N−1.
- `L23–43`: recounts detections, SDE lists and false alarms per method, using string depth keys.
- `L45–62`: `merged = {**d_umi, summary, methods, per_run, merged_from}`. Metadata (`generated`, `n_stars`, the config) comes from the UMI file only. `median_sde_by_method_depth` iterates `{str(x) for x in DEPTHS}`, a set, so key order is not deterministic (the stored JSON shows the order 0.01, 0.003, 0.005, 0.001).
- `L64–67`: writes with the dead NaN hook (09-8).
- `L69–77`: prints tables. "of 200 per cell" is hard-coded.

**Issues:**

### 09-14 🟡 No compatibility check between merged runs, and the docstring names the wrong output
**Verification:** ✅ Verified — the docstring disagrees with L64, and nothing asserts compatibility. Recomputed: the two inputs share the same 200 stars and identical config keys, so the stored merge is valid.
- Location: [merge_tls_results.py:L1-L2](../benchmarks/merge_tls_results.py#L1-L2), [L13-L21](../benchmarks/merge_tls_results.py#L13-L21)
- Evidence: the docstring says "into a single canonical tls_detection.json", but the code writes `RESULTS / "tls_detection_merged.json"`. Nothing asserts that `n_stars`, `depths`, `injected_period_d` or the star sets match.
- Why it matters: merging runs with different configurations would go unnoticed. I verified that the stored inputs share the same 200 stars and configuration, so the current output is valid.
- Fix: `assert` equality of the config keys and the star sets, fix the docstring, and use a `list` for depth keys.

**Improvements:** delete this script once 09-3 is fixed (a single run writes all four methods). Otherwise fold it into `tls_detection_comparison.py --merge`.

---

## `benchmarks/tls_mes_analysis.py` — 286 lines — untracked

**Role:** Computes a known-ephemeris "MES" (box S/N) for every cached real-planet light curve and all 8 detrenders, and counts MES ≥ 7.1. It writes `results/mes_analysis.json` and supplies panel B of `fig13_metric_comparison` and `fig10_mes_detection`.

**Walkthrough:**
- `L1–21`: docstring. It defines MES = depth·√N_in/σ_1cad, with depth the out-of-transit median minus the in-transit median and σ = 1.4826·MAD of out-of-transit points. It calls 7.1 "Kepler's standard ... after accounting for the search multiplicity", and states there is no period search.
- `L22–39`: imports and constants (`TESS_BJD_OFFSET = 2457000`, 8 `METHODS`, `MES_THRESHOLD = 7.1`).
- `L42–98` `load_planet_catalog()`:
  - Indexes TESS FITS files from the Celix `sector*` directories (now absent) and Kepler files from `D:/TorchFlat/data/kepler`.
  - TOI rows with a KP disposition give the *first* KP per TIC (`seen`).
  - Fetches the Kepler cumulative table live from the deprecated `nstedAPI` and stores it in `planets[("kepler", kic)]`, where the **last** confirmed row per KIC wins.
  - A fetch failure is only printed.
- `L101–145` `compute_mes(t, flux, period, duration_h, epoch, mission)`:
  - Applies a finite mask (needs at least 100 points); converts the TESS epoch to BTJD (the Kepler `koi_time0bk` is already BKJD, matching `TIME`).
  - In-transit is `|phase| < T14/(2P)`, requiring at least 3 in-transit and 50 out-of-transit points.
  - Computes the median depth and σ from the out-of-transit MAD, then `mes = depth·√n_in/σ`.
- `L148–205` `main()`: loops over the cached time files and each method, loads and median-normalises, computes MES, and appends a row. Rows where `compute_mes` returns `None` are dropped per method.
- `L210–248`: aggregates per method: totals, detections, TESS/Kepler splits, depth buckets (< 1,000 ppm, < 10,000 ppm, ≥ 10,000 ppm), median MES, and median depth bias (measured minus catalog).
- `L250–262`: writes the JSON.
- `L264–282`: prints a table sorted by percentage.

**Issues:**

### 09-15 🟠 "MES" here is a white-noise, per-cadence box S/N, not the Kepler TPS MES, and 7.1 is an uncalibrated threshold for it
**Verification:** ✅ Verified — L133–141. Recomputed over 651 shared planets: median UMI/biweight σ ratio 0.998, median depth difference +14.6 ppm, and UMI has the higher MES on 62 %. `generate_figures.py` L975 and L1053 still label it "physics-based".
- Location: [tls_mes_analysis.py:L6-L15](../benchmarks/tls_mes_analysis.py#L6-L15), [L133-L141](../benchmarks/tls_mes_analysis.py#L133-L141)
- Evidence: `sigma = 1.4826 * mad`, then `mes = depth * np.sqrt(n_in) / sigma`. The TPS MES whitens the flux with an adaptive filter and uses the noise at the transit-duration timescale (CDPP). Here, correlated residual noise lowers neither σ nor MES. The recomputed UMI/biweight σ ratio has a median of 0.998, so the method ranking comes entirely from the measured depth, which UMI preserves better by design.
- Why it matters: the statistic rewards depth preservation and is blind to the red-noise penalty that makes UMI lose in every blind search. `fig13` still presents it as "Kepler TPS pipeline metric; physics-based". The docstring's "after accounting for the search multiplicity" does not apply, because there is no search at a known ephemeris.
- Fix: rename it "known-ephemeris box S/N". Use σ at the transit duration (the std of residuals binned to T14, or CDPP) instead of the per-cadence MAD. Calibrate the threshold with null ephemerides (random epochs, or the fixed 3 d / 3 h ephemeris applied to the `null_*` caches).

### 09-16 🟠 The planet catalog is rebuilt independently from external directories and a live archive
**Verification:** ✅ Verified — `DATA_BASE` now holds only `k2/`, `kepler/` and 15,889 flat `_s0001` files, with no `sector*` directories, so a re-run drops every TESS planet. The Kepler dict is last-row-wins (L93).
- Location: [tls_mes_analysis.py:L44-L58](../benchmarks/tls_mes_analysis.py#L44-L58), [L78-L97](../benchmarks/tls_mes_analysis.py#L78-L97)
- Evidence: `fits_index` is built only from `DATA_BASE` sub-directories starting with `sector`, and none exist now. The code includes `urllib.request.urlopen(<nstedAPI cumulative URL>)` and `planets[("kepler", kic)] = {...}`, where the last row wins.
- Why it matters: a re-run today drops all 82 TESS planets (they are not in `fits_index`) and depends on the archive's current row order, and the `nstedAPI` endpoint is deprecated in favour of TAP. The script can therefore silently score a different planet than the TLS scripts did.
- Fix: read the planet list, ephemerides and durations from one frozen CSV written by `real_planet_tls_recovery.py`, with TIC/KIC, planet name, Tmag/Kepmag, R★, file path and sector/quarter.

### 09-17 🟡 Per-method denominators differ, and the summary print crashes on an empty method
**Verification:** ✅ Verified — totals are 651 (UMI, UMI-agg) against 654. The 3 planets missing for UMI (KIC 5436502, 3548044, 5374854) have only 5–12 in-transit points, and UMI's 12-cadence Kepler NaN edges remove them. L281 formats `None` with `:>7.1f`.
- Location: [tls_mes_analysis.py:L195-L196](../benchmarks/tls_mes_analysis.py#L195-L196), [L281](../benchmarks/tls_mes_analysis.py#L281)
- Evidence: `if mes_info is None: continue`. The stored totals are UMI 651 against 654 for biweight, welsch and H-UMI, because UMI's NaN edges remove in-transit points. `f"{s['median_mes']:>7.1f}"` fails with `TypeError` when `median_mes` is `None`.
- Why it matters: detection percentages are compared on slightly different planet sets.
- Fix: restrict to the intersection of planets valid for every method and guard the print.

**Improvements:** share `compute_mes` with `tls_lrt_detection.mes_at_period` and `weighted_lrt.mes_unweighted` (three copies of the same formula). Add a paired per-planet comparison (UMI − biweight MES; recomputed: UMI is higher on 62 % of planets, with a median ΔMES of +0.30).

**Paper / referee relevance:**
- **R1/R17.** The only metric on which UMI beats biweight (242 vs 222 of about 652) is this white-noise, known-ephemeris statistic. It must not be presented as a detection result.
- **R6/R18.** `sigma_ppm` is stored per planet and method, so results can be stratified by noise level. Recomputed tertiles of biweight σ (cut points ≈ 204 and 415 ppm) give UMI/biweight counts of 75/65, 56/52 and 111/105 (corrected in verification from 57/53 and 110/104).
- **R13/R15.** The depth buckets (< 1,000 ppm "shallow") carry no stellar-radius information. The TOI CSV has `Stellar Radius (R_Sun)` if a size conversion is needed.

---

## `benchmarks/tls_lrt_detection.py` — 279 lines — untracked

**Role:** Re-ranks each light curve's top-5 TLS candidate periods (from `real_planet_tls_topn.json`) by the maximum epoch-searched MES, and declares a detection if the best-MES candidate matches the published period and has MES ≥ 7.1. It writes `results/tls_lrt.json`.

**Walkthrough:**
- `L1–17`: docstring. It calls MES "the matched-filter LRT ... Neyman-Pearson optimal detector" and claims "wotan's correlated residuals do not [satisfy Gaussian noise], so the LRT threshold is conservative for wotan but tight for H-UMI."
- `L19–41`: imports and constants (`MES_THRESHOLD=7.1`, `PERIOD_TOL=0.01`, `N_EPOCH_GRID=80`).
- `L45–77` `mes_at_period(t, flux, period, duration_d, n_epochs=80)`:
  - Computes phase from `t[0]` and loops over 80 evenly spaced epochs.
  - For each: builds the in-transit mask, requires at least 3 in-transit and 50 out-of-transit points, computes the median depth and 1.4826·MAD σ, and keeps the maximum MES.
  - Returns `(best_mes, best_phase)`, giving 0 when nothing is valid.
- `L80–133` `worker`:
  - Loads, applies a finite mask, divides by the median, and uses the published duration.
  - Scores each candidate `(p, sde)` and also the published period, which is kept as a reference and does not take part in the detection decision.
  - `detected` means best MES ≥ 7.1 and a period match.
- `L136–275` `main()`:
  - Loads the candidate map (keyed `(mission, pid, method)`), the metadata map (last row wins, 09-12), and durations: TOI rows over **all** KP rows (the last row wins, unlike the first-row rule used for periods) plus a live Kepler fetch.
  - Builds jobs, runs a spawn pool with no progress file or resume, and aggregates `lrt_detected`, `pub_period_mes_detected` and the median LRT MES.
  - Writes `tls_lrt.json` and prints a table.

**Issues:**

### 09-18 🟠 The docstring's statistical reasoning is backwards: correlated residuals inflate a white-noise MES
**Verification:** ✅ Verified — the L11–15 docstring reads as quoted. With positively correlated residuals, a white-noise MES is inflated, so a fixed threshold is anti-conservative. The `fig13` docstring (`generate_figures.py` L973–979) repeats the argument.
- Location: [tls_lrt_detection.py:L11-L15](../benchmarks/tls_lrt_detection.py#L11-L15)
- Evidence: "H-UMI's decorrelated residuals satisfy this assumption; wotan's correlated residuals do not, so the LRT threshold is conservative for wotan but tight for H-UMI."
- Why it matters: with positively correlated noise, the per-cadence σ *underestimates* the noise of an N_in-point average, so a white-noise MES is *inflated* and the threshold is **anti-conservative** (too many detections, including false ones). Nothing in the batch shows H-UMI's residuals are decorrelated. The same argument appears in `generate_figures.fig13` ("SDE ... biased against methods that preserve ... structure").
- Fix: delete the claim, or measure it by computing the residual autocorrelation, or σ(binned to T14)/(σ_1/√N) per method, from the caches.

### 09-19 🟠 The 80-phase epoch grid is coarser than the transit for long periods, and the maximum over phases is never calibrated
**Verification:** ✅ Verified — `N_EPOCH_GRID = 80` (L41) and the loop at L59. The step P/80 is 6 h at 20 d, against a recomputed median T14 of 3.24 h. `pub_period_mes` (L112) is also epoch-searched.
- Location: [tls_lrt_detection.py:L41](../benchmarks/tls_lrt_detection.py#L41), [L59](../benchmarks/tls_lrt_detection.py#L59)
- Evidence: `N_EPOCH_GRID = 80` and `for phi0 in np.linspace(0, 1, n_epochs, endpoint=False)`. The epoch step is P/80: 6 h at P = 20 d and 3 h at P = 10 d, compared with a median T14 of 3.24 h (recomputed from `mes_analysis.json`).
- Why it matters: long-period candidates can be scored with the box half off the transit, which biases their MES low. Taking the maximum over 80 correlated trials raises the null MES, but the same 7.1 is applied. The reference `pub_period_mes` also uses the epoch search instead of the catalog epoch.
- Fix: step the epoch by T14/3 (so n_epochs = ceil(3P/T14)), or take T0 from TLS for each candidate. Calibrate the threshold on null light curves.

### 09-20 🟠 Period and duration come from different sources, and 3 planets are mismatched
**Verification:** ✅ Verified — recomputed exactly 3 duration mismatches between `tls_lrt.json` and `mes_analysis.json` (the three listed), with 0 period mismatches. For TESS 366443426 the cause is first-row (MES) against last-row (LRT) selection among that TIC's KP rows.
- Location: [tls_lrt_detection.py:L160-L191](../benchmarks/tls_lrt_detection.py#L160-L191). The same pattern is in [tls_lrt_blind.py:L151-L178](../benchmarks/tls_lrt_blind.py#L151-L178).
- Evidence: the period comes from `real_planet_tls_recovery.json` (first KP row per TIC). The duration comes from a separate loop over *all* KP rows (the last row wins) plus a new live Kepler fetch. Recomputed mismatches against `mes_analysis.json`:
  - Kepler 8478994: T14 of 3.733 h there, 8.99 h here.
  - TESS 136916387: 3.877 h vs 3.534 h.
  - TESS 366443426: 4.931 h vs 2.333 h.
- Why it matters: the matched-filter width is wrong for those planets, and the error can be different on the next run.
- Fix: carry the duration and epoch inside the `per_run` metadata of `real_planet_tls_recovery.py` (the loader already parses them) and read them from there.

**Improvements:** reuse `tls_mes_analysis.compute_mes` for the per-epoch statistic, and take T0 from TLS (`res.T0`) instead of searching over epochs.

**Paper / referee relevance:** R1/R2. Re-ranking gives UMI 168, biweight 160, welsch 158 and H-UMI 153 of 724. The difference (+8 for UMI) is small and rests on the white-noise statistic of 09-15 and 09-18.

---

## `benchmarks/tls_lrt_blind.py` — 277 lines — untracked

**Role:** A "full blind LRT period search": a (P, φ0) grid search that maximises a mean/std box S/N on each cached detrended light curve, with detection meaning max S/N ≥ 7.1 and a period match. It writes `results/tls_lrt_blind.json`, which `fig13` panel C presents as the "unbiased" metric.

**Walkthrough:**
- `L1–18`: docstring. It calls this "the gold-standard LRT-based detection ... If H-UMI's residuals contain the transit signal at all, this search will find it."
- `L20–50`: imports and constants (`N_PERIODS=500`, `N_PHASES=40`, `PERIOD_MIN=0.5`, `PERIOD_MAX_DEFAULT=20`).
- `L53–102` `blind_lrt_search(t, flux, duration_d, period_max)`:
  - `periods = np.logspace(log10(0.5), log10(period_max), 500)` and phases on a 40-point grid.
  - Filters finite values separately for `f` and then `t`; this is misaligned (`L65–66`).
  - Median-normalises and computes relative time.
  - For each P and φ0: builds the in-transit mask, needs at least 3 in-transit and 50 out-of-transit points, computes depth from the **mean** out-of-transit minus the mean in-transit, and σ as `np.std` out of transit. The docstring says this is "for speed".
  - Keeps the maximum.
- `L105–130` `worker`: uses the published duration and `p_max = max(20, 1.5·P_pub)`; `detected` means the best period matches and best MES ≥ 7.1. `lrt_phase` is set to `None` when `best_phi == 0.0`.
- `L133–273` `main()`: builds the metadata map and durations (09-20), builds jobs from the cache, resumes from `tls_lrt_blind_progress.json` by `run_id`, runs a spawn pool, summarises (total, detected, percentage, median MES), and writes the JSON.

**Issues:**

### 09-21 🔴 The period and phase grids are far too coarse, so the "gold-standard" blind LRT counts are invalid
**Verification:** ✅ Verified — `N_PERIODS = 500` and `N_PHASES = 40` (L47–48), giving Δln P = 0.74 %. Stored: 98–104 of 724 detected, against 192–223 at TLS top-1; TESS 56–60 of 82, Kepler 41–47 of 642. Correction: a phase step above T14 (P > 40·T14) cuts worst-case box overlap to about 50 %. A complete miss needs a step above 2·T14 (P > 80·T14, 10 d for a 3-h transit). Together with the period-grid drift, the conclusion still holds.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/09-21.py` (a vectorised copy of `blind_lrt_search` that reproduces the stored `lrt_mes` and `lrt_period` exactly on 10/10 validation runs with the original 500×40 grid; it then re-searches the cached residuals with Δln P = 0.5·T14/baseline and a phase step of T14/3, using the same statistic and the same 7.1 / 1 % rule); a full fine-grid search raises detections from 16 → 28 on a random 90-LC H-UMI sample and from 4 → 9 on a 40-LC biweight sample. Most flipped cases were coarse-grid peaks at P/2, 2P or spurious ~0.5-d periods. Rows whose best MES within ±1 % of P_pub reaches 7.1 rise from 170 → 242 (biweight) and 220 → 325 (H-UMI) of 724. Minor: the median T14 of these rows is 3.5 h (Kepler 3.6, TESS 3.0), not 3.2 h.
- Location: [tls_lrt_blind.py:L47-L48](../benchmarks/tls_lrt_blind.py#L47-L48), [L60-L61](../benchmarks/tls_lrt_blind.py#L60-L61), and the claim at [L14-L16](../benchmarks/tls_lrt_blind.py#L14-L16)
- Evidence: 500 log-spaced periods over [0.5, 20] d gives Δln P = ln(40)/499 = 0.74 %. The nearest grid period can be off by 0.37 %, i.e. 0.011 d at P = 3 d.
  - Over a 32-day Q17 window (about 10 transits) the phase drift is about 0.11 d = 2.7 h, comparable to the median T14 of 3.2 h.
  - For the 90-day Q5/Q9 light curves (196 of 642) the drift is several times T14.
  - The phase step is P/40. It exceeds T14 for P > 40·T14 (P > 5 d for a 3 h transit), where the worst-case box overlap drops to about 50 %. It exceeds 2·T14 for P > 80·T14 (10 d), where the box can miss the transit entirely. (Corrected in verification: the earlier text said "miss entirely" from 5 d.)
  - Recomputed outcome: the blind LRT detects 98–104 of 724 for every method, against 192–223 at TLS top-1. Most real signals are simply not sampled.
- Why it matters: the claim "If H-UMI's residuals contain the transit signal at all, this search will find it" is false. `fig13` cites this result as the "unbiased" metric on which H-UMI wins (104 vs 101, a difference of 3 in 724 that is well inside the noise). No null runs calibrate the 7.1 threshold for a maximum over about 20,000 trials.
- Fix: delete this experiment, or replace the loop with `astropy.timeseries.BoxLeastSquares` using `objective="snr"` and `autoperiod(durations, frequency_factor≈1)`, or with TLS's own `period_grid`, which uses Ofir-optimal sampling. Use a phase step of T14/3, and calibrate on null runs.

### 09-22 🟡 `lrt_phase` is stored as `None` when the best phase is 0.0
**Verification:** ✅ Verified — L126. Recomputed: 69 of 2,896 rows have `lrt_phase: null`.
- Location: [tls_lrt_blind.py:L126](../benchmarks/tls_lrt_blind.py#L126)
- Evidence: `"lrt_phase": float(best_phi) if best_phi else None`, and `0.0` is falsy. Recomputed: 69 of the 2,896 records have `lrt_phase: null`.
- Fix: `if best_phi is not None`. The same pattern exists in `lrt_period` at L125 and [tls_lrt_detection.py:L125](../benchmarks/tls_lrt_detection.py#L125); it is harmless there because a period is never 0.

### 09-23 🟡 Finite-value filtering of `t` and `f` is misaligned
**Verification:** ✅ Verified (dormant) — L65–66. `worker` applies a joint mask first (L110–111).
- Location: [tls_lrt_blind.py:L65-L66](../benchmarks/tls_lrt_blind.py#L65-L66)
- Evidence: `f = f[np.isfinite(f)]`, then `t = t[np.isfinite(t)][:len(f)] if len(t) > len(f) else t[:len(f)]`. If NaNs are in the middle of `f`, `t` is truncated at the end instead, which shifts every timestamp.
- Why it matters: it is dormant only because `worker` already applies a joint finite mask (`L110–111`). Any other caller gets silently wrong phases.
- Fix: `m = np.isfinite(t) & np.isfinite(f); t, f = t[m], f[m]`.

### 09-24 🟡 The mean/std statistic differs from the median/MAD MES used elsewhere, but the same 7.1 threshold is applied
**Verification:** ✅ Verified — L91–95 use mean/std; `tls_lrt_detection.py` L66–71 and `tls_mes_analysis.py` L129–137 use median/MAD.
- Location: [tls_lrt_blind.py:L91-L95](../benchmarks/tls_lrt_blind.py#L91-L95)
- Evidence: `mean_out`, `mean_in`, `sigma = float(np.std(f[~in_tr]))`, while `tls_lrt_detection` and `tls_mes_analysis` use the median and 1.4826·MAD.
- Why it matters: `np.std` includes outliers, flares and other planets' transits, and the mean depth is not robust, so "MES ≥ 7.1" means something different in each script. `fig13` nonetheless puts them side by side.
- Fix: use one statistic across the batch.

**Paper / referee relevance:** none usable. Do not cite. `fig13` panel C should be dropped or regenerated with a proper BLS grid.

---

## `benchmarks/itls_detection.py` — 266 lines — untracked

**Role:** Iterative TLS: up to 3 passes, each dividing out a box at the previous best peak. A light curve counts as detected if any pass matches the published period with SDE ≥ 7. It writes `results/itls_detection.json`, used by `fig16_itls`.

**Walkthrough:**
- `L1–17`: docstring ("4 methods × 724 Kepler"; the 724 light curves include 82 TESS).
- `L19–42`: imports and constants (`SDE_THRESHOLD=7`, `PERIOD_TOL=0.01`, `N_ITERATIONS=3`).
- `L45–56` `box_transit_model(t, t0, period, duration, depth)`: 1 − depth where \|phase\| < T/(2P), 1 elsewhere.
- `L59–85` `run_tls_once(t, flux, period_max)`: divides by the median, runs TLS over 0.5–`period_max`, returns `SDE`, `period`, `T0`, `duration` and `depth` (TLS's `depth` is the in-transit flux level, converted here to 1 − depth and clipped at 0). Any exception gives `None`×5.
- `L88–149` `itls_worker`:
  - Loads, applies a finite mask, divides by the median, sets `per_max = max(20, 1.5·P_pub)`.
  - Loop up to 3 times: run TLS, record the pass, and stop on a match. It also stops when SDE < 7 or when subtraction is impossible. Otherwise it divides the flux by the box model.
  - Returns the passes, `detected_any` and `n_passes_run`.
- `L152–262` `main()`: builds the metadata map (09-12) and jobs, runs a spawn pool, writes `itls_progress.json` periodically (never read back), summarises detections per pass, and writes the JSON.

**Issues:**

### 09-25 🟠 The pass-breakdown summary arithmetic is wrong, and the stored JSON has negative counts
**Verification:** ✅ Verified — the stored summary is exactly as quoted. Recomputed per-pass matches are 192/8/2, 208/7/2, 223/12/1 and 217/12/0 (H-UMI/UMI/biweight/welsch), and each sums to `detected_any`.
- Location: [itls_detection.py:L234-L235](../benchmarks/itls_detection.py#L234-L235)
- Evidence: `"detected_pass2_only": det_pass2 - det_pass1` and `"detected_pass3_only": det_pass3 - det_pass2`. The loop `break`s on a match (`L127–129`), so `det_pass2` already counts only new pass-2 detections. Stored: `humi` −184/−6, `umi` −201/−5, `biweight` −211/−11, `welsch` −205/−12. The recomputed true pass-2/pass-3 gains are 8/2, 7/2, 12/1 and 12/0, which sum exactly to `detected_any`.
- Why it matters: the stored summary is nonsensical. `fig16` uses only `detected_any`, but any reader of the JSON is misled.
- Fix: `"detected_pass2_only": det_pass2`, `"detected_pass3_only": det_pass3`, and assert that they sum to `det_any`.

### 09-26 🟡 Dividing by a box instead of masking leaves ingress and egress behind, so pass 2 often re-finds the pass-1 period
**Verification:** ✅ Verified, with a correction — recomputed: pass 2 re-finds the pass-1 period in 17/15/12/11 light curves (H-UMI/UMI/biweight/welsch). Mechanism corrected: TLS `depth` is the flux at transit bottom, so a full-T14 box at that depth matches the bottom and *over*-corrects ingress and egress. Errors in T0 and period leave further residual.
- Location: [itls_detection.py:L133-L138](../benchmarks/itls_detection.py#L133-L138)
- Evidence: `model = box_transit_model(t, t0, per, dur, depth); flux_current = flux_current / model`. TLS fits a limb-darkened template and reports `depth` as the flux at the transit bottom. Dividing by a full-T14 box at that depth therefore matches the bottom and over-corrects ingress and egress, leaving bumps; errors in T0 and period leave further residual. (Corrected in verification: the earlier text said it "over-corrects the bottom and under-corrects the limbs".) Recomputed: pass 2 re-found the pass-1 period (within 1 %) in 11–17 light curves per method.
- Why it matters: it wastes iterations and undercounts the benefit of iterating.
- Fix: use the standard approach, `from transitleastsquares import transit_mask`, then `keep = ~transit_mask(t, per, 2*dur, t0)` and `t, f = t[keep], f[keep]`.

### 09-27 🟡 The docstring miscounts the sample, and the progress file is written but never read
**Verification:** ✅ Verified — L15, and L198/L207–208 write `itls_progress.json`, which is never read back.
- Location: [itls_detection.py:L15](../benchmarks/itls_detection.py#L15), [L198](../benchmarks/itls_detection.py#L198)
- Evidence: "4 methods × 724 Kepler" (it is 642 Kepler + 82 TESS). `itls_progress.json` is dumped periodically but `main` never resumes from it.
- Fix: correct the text, and either add resume keyed on `(mission, pid, method)` or stop writing the file.

**Paper / referee relevance:** R1/R2. With iteration, UMI finds 217 and biweight 236 of 724; iteration does not change the ranking.

---

## `benchmarks/weighted_lrt.py` — 291 lines — untracked

**Role:** Tests whether H-UMI's per-cadence σ output allows a better detection statistic. It compares an inverse-variance weighted box LRT against the unweighted MES at the known ephemeris for 200 Kepler "Q15" planet rows, and writes `results/weighted_lrt.json`, used by `fig14_weighted_lrt`.

**Walkthrough:**
- `L1–23`: docstring. It gives MES = depth·√N_in/σ_global and the weighted LRT = Σ_in (f_i − f_out)/σ_i² / √(Σ_in 1/σ_i²). The docstring's sign is flipped relative to the code, which uses `med_out − f_i` so that a dip is positive. Plan: "Re-detrend 100 Kepler Q15 planets"; "If LRT > MES, H-UMI's per-point σ is providing real value".
- `L24–43`: imports and constants (`KEPLER_DIR`, `Q15_DATE = "2013131215648"`, `MES_THRESHOLD = 7.1`).
- `L46–54`: device cache.
- `L57–86` `humi_detrend_with_sigma(t, f)`: calls `hierarchical_detrend` with `segment_id` all 0 and `cadence_minutes=29.4`, then computes σ_frac = `SIGMA_CALIBRATION(=2.0)·unc/trend`. The comment cites "CorrelationStructure.sigma_calibration = 2.0 in hierarchical.py"; the library now has 1.279 (`hierarchical.py` L106, L1942).
- `L89–102` `mes_unweighted(flux, in_tr, out_tr)`: the median/MAD MES, identical in form to `tls_mes_analysis`.
- `L105–132` `lrt_weighted(flux, σ, in_tr, out_tr)`: fills bad σ with the median positive σ, sets weights w = 1/σ², computes the numerator Σ(med_out − f_i)w_i over in-transit points and divides by √Σw_i. Also returns the weighted depth and effective N = (Σw)²/Σw². This is the correct matched-filter S/N if σ_i is the true noise.
- `L135–151` `compute_metrics`: joint finite mask; divides both flux and σ by the median flux; builds the epoch mask (BKJD `koi_time0bk`, consistent with Kepler `TIME`).
- `L154–179` `load_planets(max_n)`: KIC → file for `*2013131215648*`; fetches the live cumulative table and takes the first `max_n` rows with a matching file. Multi-planet rows are included (200 rows over 130 KICs, recomputed).
- `L182–190` `load_lc`: PDCSAP with `SAP_QUALITY == 0`.
- `L193–287` `main()`: warm-up call, per-planet detrend and metrics, per-row flags, aggregates (both, only-MES, only-LRT, medians, fraction LRT > MES), writes the JSON, prints. With 0 planets loaded, the warm-up `planets[0]` (L204) raises `IndexError`. If planets load but every one fails, the print divides by `total = 0` and raises `ZeroDivisionError`.

**Issues:**

### 09-28 🔴 The weighted-LRT vs MES comparison is set by an arbitrary σ calibration constant
**Verification:** ✅ Verified — LRT ∝ 1/SIGMA_CALIBRATION, because w = 1/σ² and LRT = Σ(Δf)w/√Σw. Corrected number: the stored median LRT/MES is **0.75** over 180 pairs (not 0.73), so it would be about 1.17 with 1.279. Mitigation: `fig14` uses the matched-threshold keys (5.343), which would remove the scale dependence if they were calibrated on nulls. That code is missing (09-29), so High stands.
**Independent recheck (2nd pass):** ◐ Partially — the core holds for the script's own outputs, but fig14's headline counts do not depend on the constant. The stored "false-alarm matched" threshold 5.343 is exactly 7.1·median(LRT)/median(MES) (= 5.3426), which rescales with σ, so LRT ≥ thr stays at 68 for C = 2.0, 1.279 or 1.0. fig14 is still unsupported, because that threshold matches the signal medians, not a null distribution: a null-std-matched threshold of 5.73 gives LRT 60 vs MES 65, which reverses the "+3 LRT advantage". — `audit/_recheck/09-28.py` (the original `weighted_lrt.py` functions on CPU, 45 Q17 planet rows, 60 shifted null epochs each). A rerun with C = 2.0 reproduces the stored `lrt` to about 1 % (for example 9.638 vs 9.639), so the stored per-planet rows used 2.0 despite the JSON note "1.279". LRT scales exactly as 1/C: 9.638 / 15.071 / 19.276 for C = 2.0 / 1.279 / 1.0. At the shared 7.1 threshold the stored outcome flips with C: at 2.0, LRT detects 44 against MES 65, and LRT > MES in 41 of 180 pairs; rescaled to 1.279, LRT detects 76 and LRT > MES in 115 of 180. Null-epoch std is 1.31 for MES and 1.06 for LRT at C = 2.0.
- Location: [weighted_lrt.py:L76-L85](../benchmarks/weighted_lrt.py#L76-L85), [L20](../benchmarks/weighted_lrt.py#L20), [L232-L233](../benchmarks/weighted_lrt.py#L232-L233)
- Evidence: `SIGMA_CALIBRATION = 2.0` and `sigma_frac = SIGMA_CALIBRATION * unc_np / trend_np`. The MES uses an empirical MAD σ; the LRT uses the model σ times this constant. Because LRT ∝ 1/SIGMA_CALIBRATION, the docstring's test ("If LRT > MES ... real value") and both detection counts at a shared 7.1 threshold are decided by the constant, not by the weighting. The stored ratio LRT/MES has a median of 0.75 over 180 pairs (recomputed; corrected from 0.73), which would become about 1.17 with a constant of 1.279.
- Why it matters: `fig14` presents this as an "H-UMI-only capability". The experiment cannot show that, as written.
- Fix: compare weighted and unweighted statistics with the *same* σ scale, for example unweighted = Σ(f_out − f_i)/(σ̄√N) with σ̄ the mean model σ. Otherwise normalise both to unit variance on null ephemerides and compare at a matched false-alarm rate.

### 09-29 🟠 A stale calibration constant, and the stored JSON came from code that is not in the repo
**Verification:** ✅ Verified — the keys exist in the JSON. A repo-wide grep finds them only in `generate_figures.py` L747–751 (reader) and in the JSON. Its `generated` stamp is 16:16:20 but the file mtime is 16:17, which fits a later hand edit. Recomputed: LRT ≥ 5.343 on the stored `per_planet` gives exactly 68/57/8/11.
- Location: [weighted_lrt.py:L77-L80](../benchmarks/weighted_lrt.py#L77-L80)
- Evidence: the script uses `2.0` ("See CorrelationStructure.sigma_calibration = 2.0"), while `hierarchical.py` has `sigma_calibration: float = 1.279`. The stored `weighted_lrt.json` summary contains `"sigma_calibration_applied": "1.279 (Tier 4c)"`, `"lrt_false_alarm_matched_threshold": 5.343`, `lrt_detected_matched_thr` (68), `both_detected_matched_thr` (57), `only_mes_matched_thr` (8) and `only_lrt_matched_thr` (11). None of these keys is produced by this script, and a repo-wide grep finds them only in `generate_figures.py` (which reads them) and the JSON itself.
- Why it matters: `fig14` shows the false-alarm-matched numbers, whose generating code is missing, so the figure cannot be regenerated or checked.
- Fix: commit the code that produced the matched-threshold keys, read the constant from `CorrelationStructure` instead of copying it, and store the git hash in the JSON.

### 09-30 🟠 The file stamp labelled "Q15" is actually Kepler Q17
**Verification:** ✅ Verified — the `data/kepler` timestamps are 2009201121230/2009231120729/2009259162342 (Q2 SC), 2010174085026 (Q5), 2011177032512 (Q9) and 2013131215648 (Q17 LC). The stored spans are 31.71–31.76 d. The "Kepler Q15" label also appears in the text of fig14 (L742), fig18 (L1579, L1604) and fig19 (L1682).
- Location: [weighted_lrt.py:L42](../benchmarks/weighted_lrt.py#L42), [detection_floor_analysis.py:L35](../benchmarks/detection_floor_analysis.py#L35)
- Evidence: `Q15_DATE = "2013131215648"`. That timestamp is the Q17 long-cadence release (Q15 is `2013011073258`, Q16 is `2013098041711`). This fits the data: stored `span_d` is 31.71–31.76 d in `detection_floor.json`, and the 426 Q17 light curves in `tls_real/cache` span about 31.8 d, whereas Q15 is about 90 d. `fig14`'s title also says "Kepler Q15".
- Why it matters: R10 asks exactly which data products were used. A wrong quarter label ends up in figure titles and any citation.
- Fix: rename to `Q17_DATE` and correct the figure text.

### 09-31 🟡 An H-UMI-only experiment with a hard-coded cadence, no gap segmentation, and a stale docstring count
**Verification:** ✅ Verified — L17, L195 and L71–72. Recomputed: 200 rows over 130 unique KICs. The 29.4-min cadence is correct for these Q17 LC files; only the hard-coding is fragile.
- Location: [weighted_lrt.py:L17](../benchmarks/weighted_lrt.py#L17), [L71-L72](../benchmarks/weighted_lrt.py#L71-L72), [L195](../benchmarks/weighted_lrt.py#L195)
- Evidence: the docstring says "100 Kepler Q15 planets" but the default is `--n-planets 200`. The code has `st = torch.zeros(...)` and `cadence_minutes=29.4`. Rows repeat light curves (130 unique KICs for 200 rows).
- Fix: correct the docstring, auto-detect the cadence, use `detect_gaps`, and report per-KIC unique counts.

**Paper / referee relevance:** not in the submitted paper. Not suitable as evidence for R1/R17 until 09-28 and 09-29 are fixed. R10 for the quarter label.

---

## `benchmarks/real_planet_tls_recovery.py` — 504 lines — untracked

**Role:** "Experiment 1". It detrends every confirmed-planet light curve (TOI KP planets that have a local TESS file, and Kepler confirmed KOIs that have a local Kepler file) with 8 methods, runs TLS, and counts recoveries (SDE ≥ 7 and \|ΔP\|/P < 1 %). It writes `results/real_planet_tls_recovery.json` and builds the shared `results/tls_real/cache` (7,240 files: 724 light curves × (8 detrended + time + flux)) that five other scripts reuse.

**Walkthrough:**
- `L1–18`: docstring. The methods are H-UMI, UMI, UMI-aggressive, biweight, welsch, median, lowess and savgol; TLS is described as "blind — no period hint".
- `L19–37`: imports, warnings suppressed.
- `L39–52`: hard-coded paths: Celix `fits` and `toi_catalog.csv`, and `D:/TorchFlat/data/kepler`. The cache directory is created at import. `SDE_THRESH=7`, `PERIOD_TOL=0.01`.
- `L58–123` `load_planets()`:
  - Indexes TESS FITS files in Celix `sector*` sub-directories (the key is the TIC; later sectors overwrite).
  - Maps each Kepler file by KIC, where the **last** file iterated per KIC wins (on NTFS, which lists names in order, that is the latest quarter present).
  - Adds TOI KP rows, first per TIC (bitmask 3455), and Kepler confirmed rows from the live `nstedAPI` with **no per-KIC de-duplication** (`SAP_QUALITY == 0`).
- `L126–138` `load_lc(pl)`: PDCSAP and the quality mask.
- `L144–152`: device cache.
- `L155–166` `detrend_umi(t, f, asymmetry, cval)`: `segment_id = 0`, window 0.5 d.
- `L169–179` `detrend_humi(t, f, cadence_minutes)`: `segment_id = 0`, explicit cadence.
- `L182–185` `detrend_wotan`: window 0.5 d.
- `L188–196` `detrend_savgol`: window = int(0.5 d / median dt), made odd, at least 5, polyorder 2. It counts samples, so it ignores gaps.
- `L199–210` `detrend`: dispatcher. `umi_agg` means asymmetry 10 and cval 2.5.
- `L216–226` `_wotan_worker`: runs the CPU methods from the cached time and flux.
- `L229–313` `stage1_detrend`:
  - **1.A (`L232–252`)** caches time and flux (skips light curves with fewer than 500 points).
  - **1.B (`L254–281`)** runs UMI, H-UMI and UMI-agg serially on the GPU, with **`cad = 2.0 if tess else 29.4`**.
  - **1.C (`L283–310`)** runs the CPU methods in a spawn pool.
- `L319–351` `tls_worker`: divides by the median, sets `per_max = max(20, 1.5·P_pub)`, runs TLS over 0.5–`per_max`, and applies the detection rule.
- `L354–397` `stage2_tls`: one job per planet entry × method (duplicate light curves included); resume by `run_id`; progress file `tls_real_progress.json`.
- `L403–428` `summarize(results, planets)`: counts per method (total/detected, TESS/Kepler, depth buckets). The `planets` argument is unused.
- `L431–500` `main()`: command-line options (`--n-workers 10`, `--n-wotan-workers 6`, skip flags, `--methods`), the stages, JSON write and table print.

**Issues:**

### 09-32 🔴 H-UMI's cadence is hard-coded to 29.4 min for Kepler, which breaks the 20 short-cadence light curves
**Verification:** ✅ Verified — L264. Recomputed: 20 Kepler light curves have a 0.98-min cadence (Q2 SC: 2, 4 and 14 files for months 1–3). H-UMI's std on KIC 11446443 is 32,838 ppm, against 1,633 (UMI) and 1,716 (biweight). On the 26 rows, H-UMI recovers 3, UMI-agg 13 and every other method 14 (corrected from "every other method 14"). The hard-coding does no harm in `weighted_lrt.py`, which reads only Q17 LC files, but does affect `planet_recovery_all_methods.py` L132.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/09-32.py` (cache scan, stored per-run recount, and a CPU `hierarchical_detrend` rerun on the first 9,000 cadences of KIC 11446443 / TrES-2 with 29.4 min vs auto cadence; output in `audit/_recheck/09-32.out`). The cache has 20 Kepler light curves at 0.981 min, and the stored rows on them are H-UMI 3, UMI-agg 13 and every other method 14 of 26 (UMI − H-UMI = 11 of the 254 − 233 = 21 deficit). At 29.4 min, W = 33 samples (32 min) absorbs the transit: the box depth is 355 ppm (cached GPU output 361 ppm), against 12,603 ppm for biweight, and auto-detected cadence (W = 955) restores it to 12,547 ppm. Nuance: the 32,838 ppm full-curve std comes from 47 outlier cadences in the cached output (min 0.67, max 7.0). The damage mechanism is transit absorption, not inflated noise: on the crop, H-UMI's std is 431 ppm against 1,967 ppm for biweight, and the full-length CPU rerun gives 396 ppm.
- Location: [real_planet_tls_recovery.py:L264](../benchmarks/real_planet_tls_recovery.py#L264). The same hard-coding is in [planet_recovery_all_methods.py:L132](../benchmarks/planet_recovery_all_methods.py#L132) and [weighted_lrt.py:L72](../benchmarks/weighted_lrt.py#L72).
- Evidence: `cad = 2.0 if pl["mission"] == "tess" else 29.4`. Of the 642 cached Kepler light curves, 20 have a median cadence of 0.98 min (Q2 short-cadence `_slc` files `2009201121230`, `2009231120729` and `2009259162342`, which sort after nothing else for those KICs). `hierarchical_detrend` computes W = round(0.65 d/(29.4 min)) | 1 = 33 samples, a 33-minute window at 1-min cadence. That is shorter than any transit. Recomputed results:
  - The H-UMI detrended std on KIC 11446443 is 32,838 ppm, against 1,633 (UMI) and 1,716 (biweight).
  - On these 26 planet rows, H-UMI recovers 3, UMI-agg 13, and every other method 14.
- Why it matters: 11 of H-UMI's 21-detection deficit against UMI (233 vs 254) comes from this bug. The same code path feeds the "H-UMI wins" depth comparison in `planet_recovery_all_methods.py`.
- Fix: pass `cadence_minutes=None` (auto-detect) or `float(np.median(np.diff(t)) * 1440)`. Re-run the H-UMI rows.

### 09-33 🟠 Kepler multi-planet systems are not de-duplicated, so denominators count the same light curve up to 5 times
**Verification:** ✅ Verified — the Kepler loop (L106–118) has no `seen` set. 867 Kepler rows cover 642 light curves, and the 7,592 per-run rows equal 8 × 949.
- Location: [real_planet_tls_recovery.py:L106-L118](../benchmarks/real_planet_tls_recovery.py#L106-L118)
- Evidence: the TESS loop uses `seen`; the Kepler loop appends every confirmed row. Recomputed: 867 Kepler rows over 642 light curves, and 152 KICs with several published periods. Each row is scored against TLS's single best peak, so at most one planet per light curve can be "recovered", and multi-planet systems inflate the denominator (949).
- Why it matters: recovery percentages (for example biweight 276/949 = 29 %) are depressed and not per-planet meaningful. Downstream scripts collapse to 724 in an arbitrary way (09-12), so the metrics shown side by side in `fig13` use different samples (949 / 724 / 654).
- Fix: score recovery per light curve as "any planet matched", or mask the recovered planet and search again (a properly implemented version of the iTLS idea). Report both per-light-curve and per-planet denominators.

### 09-34 🟠 Which file, quarter or sector each planet used is decided implicitly and never recorded
**Verification:** ✅ Verified, with a correction — the last file wins (L66, L72) and `per_run` stores no file, sector or quarter. The cache confirms 426 Q17 LC, 141 Q5 LC, 55 Q9 LC and 20 Q2 SC files. The TESS start times (1468.3–1629.0 BTJD), however, fall in **sectors 6–12**, not 3–9; this is corrected in the text.
- Location: [real_planet_tls_recovery.py:L61-L72](../benchmarks/real_planet_tls_recovery.py#L61-L72)
- Evidence: `fits_index[tic] = str(f)` and `kic_files[kic] = str(f)`, where the last file wins, and `per_run` stores neither the file nor the sector or quarter. Reconstructed from the cached time arrays:
  - Kepler: 426 Q17 LC (about 32 d), 141 Q5 LC, 55 Q9 LC (about 90 d) and 20 Q2 SC.
  - TESS: 2-min light curves from sectors 6–12 (start times 1468–1629 BTJD; sector 6 starts at 1468.27 in the injection cache). Corrected in verification from "sectors 3–9". Recomputed per sector: 14 / 19 / 5 / 13 / 13 / 15 / 3.
  - The Celix `sector*` directories that held the TESS files no longer exist.
- Why it matters: the data products cannot be cited (R10) or regenerated, and baselines differing by 3× between quarters make "Kepler recovery" a mixture.
- Fix: choose one product per mission deliberately (for example all Q5 or all Q17 LC). Store `file`, `sector`/`quarter`, `cadence_min` and `baseline_d` in each `per_run` row.

### 09-35 🟡 The "blind" search uses the published period to set its upper limit, and planets with P < 0.5 d are excluded by construction
**Verification:** ✅ Verified — the L4 docstring says "blind — no period hint", while L333 sets `per_max` from P_pub. The same rule is at `tls_topn_rerun.py` L100, `itls_detection.py` L104 and `tls_lrt_blind.py` L116.
- Location: [real_planet_tls_recovery.py:L4-L5](../benchmarks/real_planet_tls_recovery.py#L4-L5), [L333](../benchmarks/real_planet_tls_recovery.py#L333). The same rule is in [tls_topn_rerun.py:L100](../benchmarks/tls_topn_rerun.py#L100), [itls_detection.py:L104](../benchmarks/itls_detection.py#L104) and [tls_lrt_blind.py:L116](../benchmarks/tls_lrt_blind.py#L116).
- Evidence: "ask TLS (blind — no period hint)", yet `per_max = max(20.0, p_pub * 1.5)` and `period_min=0.5`.
- Why it matters: the range is the same for all methods, so the comparison is fair, but the search is informed by the answer for P_pub > 13.3 d, and ultra-short-period planets can never count.
- Fix: use a fixed range (for example 0.3 d to baseline/2) and say "same search range for all methods" instead of "blind".

**Improvements:**
- Batch the GPU detrends.
- Store `sde`, `snr`, `depth`, `duration` and `T0` from TLS.
- Store Tmag/Kepmag from the TOI CSV (`TESS Mag`) and `koi_kepmag`.
- Remove the unused `planets` argument.
- Write a frozen `planets.csv` that every downstream script reads.

**Paper / referee relevance:**
- **R1/R2.** The headline real-planet detection results: biweight 276, median 268, welsch 264, UMI 254, lowess 242, H-UMI 233 (bug-affected), UMI-agg 221, savgol 206 of 949. On TESS UMI finds 70 of 82 against 71 for biweight; on Kepler 184 of 867 against 205. **UMI does not improve blind detection over biweight.**
- **R10.** The products are listed in 09-34.
- **R3.** See the duration split in the batch summary.

---

## `benchmarks/planet_recovery_all_methods.py` — 251 lines — untracked

**Role:** A known-planet **depth-recovery** comparison (not detection), despite being in this batch: H-UMI, UMI, UMI-agg, biweight, welsch and savgol on the same planet list as `real_planet_tls_recovery`. It writes `results/known_planet_recovery_all_methods.json`, whose numbers are hard-coded into `generate_figures.py` L505–510 (the right panel of Fig. 5).

**Walkthrough:**
- `L1–5`: docstring ("H-UMI vs UMI vs wotan biweight vs welsch vs savgol ... median error and win counts").
- `L6–19`: top-level imports (torch, wotan, astropy, scipy, torchflat). `device = torch.device("cuda")` is hard-coded. Paths to Celix and `data/kepler`.
- `L21–35`: builds the TESS index (Celix `sector*` directories) and the Kepler index (last file per KIC).
- `L37–55`: TOI KP planets, first per TIC; bare `except:`.
- `L57–79`: Kepler confirmed rows from the live `nstedAPI`, no de-duplication.
- `L81–82`: concatenation (82 TESS + 867 Kepler = 949).
- `L85–97` `recover(det, t_v, pl)`: computes `median(out) − median(in)` over the full T14 box at the catalog ephemeris; requires at least 2 in-transit and 20 out-of-transit points.
- `L100`: `METHODS = ["HUMI", "biweight", "welsch", "savgol"]`. UMI is absent.
- `L104–188`: the per-planet loop:
  - Loads the FITS file and applies the quality mask.
  - Runs H-UMI with cadence 2.0/29.4 (`L132`; 09-32 applies), UMI (0.5 d, asymmetry 2.0), UMI-agg (asymmetry 10, cval 2.5), wotan biweight and welsch (0.5 d), and savgol (sample window).
  - Each error is computed as `round(|rec−pub|/pub·100, 1)`, or `None` if `rec ≤ 0` or not finite.
  - Prints progress every 100 planets.
- `L190–237`: summary prints over `CORE_METHODS = METHODS  # all 6`: overall, per mission and per depth regime, with wins counted by `min(errs, key=errs.get)`.
- `L239–251`: saves `{title, n_total, n_valid_all5, methods, overall_wins, per_planet}`.

**Issues:**

### 09-36 🟠 UMI is computed but left out of every summary, and the Fig. 5 numbers cannot be reproduced from the output
**Verification:** ✅ Verified, refined — the stored `overall_wins` recompute exactly, and 793 planets are left once UMI is included. The hard-coded wins [468, 130, 97, 75, 23] reproduce **exactly** when ties are broken in the order H-UMI, UMI, biweight, welsch, savgol. The hard-coded medians do not reproduce on the 793-planet set. Only H-UMI's 21.5 matches, and that is its median over all 840 valid rows. In the 4-method recompute there are 803 planets and 424 UMI wins, against the paper's 802/425 (preprint = `overleaf/v2/preprint.tex` L393–402).
- Location: [planet_recovery_all_methods.py:L100](../benchmarks/planet_recovery_all_methods.py#L100), [L191-L192](../benchmarks/planet_recovery_all_methods.py#L191-L192), [L243-L245](../benchmarks/planet_recovery_all_methods.py#L243-L245)
- Evidence: `METHODS = ["HUMI", "biweight", "welsch", "savgol"]` and `CORE_METHODS = METHODS  # all 6`, and the JSON key is `"n_valid_all5"`. The stored `overall_wins` is `{HUMI: 536, biweight: 98, welsch: 140, savgol: 27}` over 801 planets, with no UMI. `generate_figures.py` L507–510 hard-codes "793 planets, 5 methods" with wins [468, 130, 97, 75, 23] and medians [21.5, 30.4, 38.2, 37.6, 59.8]. Recomputing from this JSON with UMI included gives 793 planets, wins HUMI 468 / UMI 130 / welsch 100 / biweight 72 / savgol 23, and medians 20.1 / 29.2 / 37.6 / 36.9 / 59.8. The hard-coded wins reproduce exactly when ties are broken in the order H-UMI, UMI, biweight, welsch, savgol. The hard-coded medians do not reproduce on the 793-planet set; only H-UMI's 21.5 matches, and that is its median over all 840 valid rows. (Refined in verification: the earlier text said the tie-broken counts also differ.) The paper's four-method claim (802 planets, UMI 425 wins; `overleaf/v2/preprint.tex` L393–402) recomputes from this JSON as 803 planets and UMI 424 wins, which is close but not exact.
- Why it matters: the script does not output the table the paper and figure rely on, and the numbers were transcribed by hand.
- Fix: include `"UMI"` (and `"UMI_agg"`) in `METHODS`, let the script write the exact figure inputs (wins and medians per method set), and have `generate_figures` read them instead of hard-coding.

### 09-37 🟠 Survivorship bias: planets where any method returns rec ≤ 0 are dropped for every method
**Verification:** ✅ Verified — L137 and L192. The non-null counts recompute exactly (HUMI 840, UMI 839, biweight 845, welsch 844, savgol 825). 156 of the 949 planets are dropped from the 5-method set (148 from the stored 4-method set).
- Location: [planet_recovery_all_methods.py:L137](../benchmarks/planet_recovery_all_methods.py#L137), [L192](../benchmarks/planet_recovery_all_methods.py#L192)
- Evidence: `... if (np.isfinite(rec) and rec > 0 and pub > 0) else None`, then `valid = [r for r in results if all(r.get(f"{m}_err") is not None ...)]`. Recomputed non-null counts per method: HUMI 840, UMI 839, biweight 845, welsch 844 and savgol 825 of 949. About 150 planets are excluded from the "all methods" set.
- Why it matters: the hardest cases, where a detrender erases the transit (rec ≤ 0, i.e. 100 %+ error), vanish from the medians and win counts instead of counting as failures. That biases every median low and hides method-specific failures.
- Fix: store the signed recovered depth. Treat rec ≤ 0 as 100 % error, or report the failure count per method explicitly.

### 09-38 🟡 No TIC/KIC identifier or provenance is saved; CUDA is hard-coded; ties go to dict order
**Verification:** ✅ Verified — L124 stores no TIC/KIC, L13 hard-codes `cuda`, and L203 uses `min(errs, key=errs.get)`. A recompute confirms that tie order alone accounts for 97/75 vs 100/72.
- Location: [planet_recovery_all_methods.py:L124](../benchmarks/planet_recovery_all_methods.py#L124), [L13](../benchmarks/planet_recovery_all_methods.py#L13), [L203](../benchmarks/planet_recovery_all_methods.py#L203)
- Evidence: `r = {"name": pl["name"], "mission": ..., "depth_ppm": ...}` stores only a TOI number or Kepler name. The file sets `device = torch.device("cuda")`. It uses `min(errs, key=errs.get)`, and 0.1 %-rounded errors tie often, with the winner decided by `METHODS` order. There are several bare `except:` clauses, and no timestamp or configuration in the JSON.
- Why it matters: joining Tmag or Kepmag (R7) requires a name lookup, and tie handling explains the 97/75 vs 100/72 discrepancy in 09-36.
- Fix: store `id` (TIC/KIC), `file` and `tmag`; count ties as split or report them; use the cached device helper.

**Improvements:** reuse the loader and detrenders from `real_planet_tls_recovery.py` (this is an older copy of them), and compute depth errors from the existing `tls_real/cache` instead of re-detrending.

**Paper / referee relevance:**
- **This is the source of the paper's known-planet result** (Sec. 3.4 and Fig. 5; 802/425). It measures depth preservation, not detection (R1, R12).
- **R13/R15.** The depth regimes (< 0.1 %, 0.1–1 %, > 1 %) carry no stellar-radius information.
- **R10.** The data are single-sector TESS 2-min light curves and mixed Kepler quarters (09-34).

---

## `benchmarks/detection_floor_analysis.py` — 145 lines — untracked

**Role:** For each Kepler "Q15" (really Q17) confirmed planet, computes a theoretical MES from the catalog depth, the number of in-transit cadences, and a per-cadence σ, and flags planets below 7.1 as undetectable "by any method". It writes `results/detection_floor.json`, which `generate_figures.py` L1668 consumes.

**Walkthrough:**
- `L1–17`: docstring. It defines MES_theo = depth_pub·√N_in/σ, with N_in = (span/P)·(T14/cadence) and σ described as a "robust MAD of residuals". Its claim: "A planet with MES_theo < 7.1 cannot be detected ... by any method, regardless of detrender choice."
- `L18–37`: imports and constants (`Q15_DATE` is Q17, 09-30; `KEPLER_LC_CADENCE_H = 0.49066667` h, i.e. 29.44 min; `MES_THRESHOLD = 7.1`).
- `L40–63` `load_planets()`: Q17 files by KIC; live cumulative-table fetch; every confirmed row, multi-planet systems included (515 rows over 381 KICs, recomputed).
- `L66–78` `load_lc(p)`: `SAP_QUALITY == 0` and finite values, needing at least 100 points; returns `f / median(f)` **without detrending**, plus the median, which is never used.
- `L81–141` `main()`:
  - Builds the phase mask at the catalog ephemeris; requires at least 100 out-of-transit and 3 in-transit points.
  - σ = 1.4826·MAD of out-of-transit *raw normalised* flux.
  - N_in is estimated analytically; MES_theo is computed and the row flagged.
  - Prints summary statistics and writes the JSON (`n_planets`, `n_below_floor`, per-planet rows).

**Issues:**

### 09-39 🟠 σ comes from undetrended flux, so the "undetectable by any method" claim does not hold
**Verification:** ✅ Verified — L77 normalises raw PDCSAP flux without detrending, and L99 takes the MAD of that. Stored: 413 of 515 below the floor, median MES_theo 3.26.
- Location: [detection_floor_analysis.py:L77](../benchmarks/detection_floor_analysis.py#L77), [L99](../benchmarks/detection_floor_analysis.py#L99), [L3](../benchmarks/detection_floor_analysis.py#L3), [L11-L14](../benchmarks/detection_floor_analysis.py#L11-L14)
- Evidence: `f_norm = f / np.median(f)` (no detrending), then `sigma_cad = 1.4826 * float(np.median(np.abs(f[out_tr] - np.median(f[out_tr]))))`. The docstring says "photon noise" and "residuals". The stored result is 413 of 515 (80 %) below the floor, with a median MES_theo of 3.26.
- Why it matters: for variable stars, the MAD of raw flux includes stellar variability, which any detrender removes. MES_theo is therefore understated and "below floor" overstated for exactly the stars where detrending matters. The conclusion "regardless of detrender choice" does not follow.
- Fix: compute σ from a detrended residual (any method's cached output, or the minimum across methods), or use the Kepler CDPP. Rename the label to "noise floor after detrending".

### 09-40 🟡 N_in is estimated analytically even though the exact count is already computed
**Verification:** ✅ Verified — `in_tr` (L95) is not used for N_in; L103–108 use the analytic estimate.
- Location: [detection_floor_analysis.py:L95](../benchmarks/detection_floor_analysis.py#L95), [L103-L108](../benchmarks/detection_floor_analysis.py#L103-L108)
- Evidence: `in_tr` is computed at L95, but `n_in_total = max(1.0, (span_d/period)*(duration_h/cadence_h))` ignores gaps, quality-flag removals and partial transits.
- Fix: `n_in_total = int(in_tr.sum())`, and drop `KEPLER_LC_CADENCE_H`.

**Improvements:** once σ is fixed, merge this into `tls_mes_analysis.py` as an "expected MES" column. Adding `koi_kepmag` to the query would allow the floor to be shown against magnitude (R2, R7).

**Paper / referee relevance:** R2 (magnitude-dependent detectability), which it could address once σ is corrected. R10 for the quarter label.

---

## `benchmarks/results/` outputs (structure and summary numbers only; all untracked)

- **`tls_detection.json`** (2026-04-21 21:19; 609 KB). Keys: `generated`, `n_stars` (200), `methods`, `depths`, `injected_period_d` (3.0), `injected_duration_h` (3.0), `sde_threshold` (7.0), `period_tolerance` (0.01), `summary`, `per_run`. `per_run` holds 2,000 biweight/welsch rows: `{run_id, star ("tic…_s0006"), method, depth, kind, injected_period, sde, period_rec, detected, error}`, with no errors. **The summary shows 0 for UMI and H-UMI** (09-3).
- **`tls_detection_umi_humi.json`** (20:23) is the same structure with the 2,000 UMI/H-UMI rows. **`tls_detection_merged.json`** has 4,000 rows plus `merged_from`, and is the canonical source. Detections and false alarms are in the batch-summary table; median SDE at 0.1 % is UMI 11.87, H-UMI 10.62, biweight 12.74, welsch 12.37. **`tls_detection_progress*.json`** contain the same rows as `{results, updated}` and are redundant.
- **`real_planet_tls_recovery.json`** (04-22 16:31; 2.3 MB). Summary per method `{det, total, tess_det/tot, kep_det/tot, shallow/medium/deep [det, tot]}`; 7,592 rows `{run_id, planet_id, mission, method, period_pub, depth_ppm, sde, period_rec, detected, error}`. It stores no duration, epoch, file, sector or magnitude.
- **`real_planet_tls_topn.json`** (17:58). `totals` is 724 per method; `detections_at_n` is UMI 208/211/212/212/212, H-UMI 192/198/198/199/199, biweight 223/229/230/230/231 and welsch 217/223/224/225/225. Rows carry `peaks: [[P, SDE]×5]`.
- **`mes_analysis.json`** (18:17; 2.4 MB). Totals are 651–654 per method. Detections: H-UMI 271, UMI 242, UMI-agg 241, biweight 222, welsch 218, median 213, lowess 196, savgol 172. Median depth bias (measured − catalog): H-UMI −103, UMI −153, biweight −180, savgol −289 ppm. Rows carry `sigma_ppm`, `n_in` and `duration_h`.
- **`tls_lrt.json`** (04-23 16:49; 4.2 MB). `lrt_detected` is H-UMI 153, UMI 168, biweight 160, welsch 158; `pub_period_mes_detected` is 262 / 227 / 197 / 193 of 724.
- **`tls_lrt_blind.json`** plus its progress file (17:02). Detected: H-UMI 104, UMI 98, biweight 101, welsch 102 of 724. TESS 56–60 of 82 against Kepler 41–47 of 642. Invalid per 09-21.
- **`itls_detection.json`** (04-24 12:07). `detected_any` is H-UMI 202, UMI 217, biweight 236, welsch 229; the pass breakdowns are negative (09-25).
- **`weighted_lrt.json`** (`generated` 04-24 16:16:20, file mtime 16:17; 200 rows, 130 KICs). MES detects 65 and LRT 44 at 7.1; at the matched threshold of 5.343, LRT detects 68. It has keys the script does not write (09-29).
- **`detection_floor.json`** (04-25 10:18). 515 rows; 413 below the floor (09-39). Spans are 31.7–31.8 d, which confirms Q17.
- **`known_planet_recovery_all_methods.json`** (Apr 14; no `generated` key). 949 rows `{name, mission, depth_ppm, HUMI_err, UMI_err, UMI_agg_err, biweight_err, welsch_err, savgol_err}`; `overall_wins` excludes UMI (09-36).
- **Leftover progress files** (`tls_real_progress.json`, `tls_topn_progress.json`, `itls_progress.json`) duplicate their final JSONs.

---

## Cross-file observations

- **Answer to the R1/R2 question.** Across 6 detection experiments, UMI never beats biweight in a blind period search:
  - Injection SDE: −6 at 0.1 %.
  - Real-planet TLS: −22 of 949.
  - Top-N: −15 at top-1.
  - iTLS: −19.
  - Blind LRT: −3 (invalid).

  It wins only on statistics computed at a supplied ephemeris with white-noise σ (MES +20, LRT re-rank +8). The consistent explanation, which is also `tls_diagnostic.py`'s hypothesis, is that UMI keeps more depth but leaves at least as much correlated residual structure. This is worsened here by the missing gap segmentation (09-1). The paper should state detection as untested or neutral. If new experiments are run, fix 09-1, 09-2 and 09-32 first.
- **R17 null data.** The 800 null TLS runs in `tls_detection_merged.json` already give an empirical null SDE distribution per method (see the batch summary; SDE ≥ 9 counts are 18 / 16 / 19 / 16 of 200). The cached `tls_detection/cache/null_{method}_*.npy` arrays (800 files, still on disk) make it cheap to compute a null distribution for a known-ephemeris box S/N as well, for example at P = 3 d, T = 3 h and random epochs. That would give mean and variance per method, directly answering "zero-mean, unit-variance". The only change needed is to keep the median normalisation, which every script already applies.
- **Magnitude stratification (R2, R6, R7, R18).** No record stores magnitude. Join keys exist: `planet_id` (TIC/KIC) against the TOI CSV `TESS Mag` and the cumulative table's `koi_kepmag`. Injection stars have `tic…_s0006` names, but their FITS files (and TESSMAG headers) are no longer on disk. `mes_analysis.json` `sigma_ppm` and `detection_floor.json` `sigma_cad_ppm` can serve as noise proxies.
- **Duplicated code across the batch.**
  - The planet-catalog loader exists in 6 copies: `real_planet_tls_recovery`, `planet_recovery_all_methods`, `tls_mes_analysis`, `tls_lrt_detection`, `tls_lrt_blind`, and partly `weighted_lrt`/`detection_floor_analysis`. The copies disagree on "first vs. last row per star".
  - The TLS worker exists in 4 copies.
  - The known-ephemeris MES exists in 4 copies, with median/MAD in three and mean/std in one.
  - UMI/H-UMI tensor wrappers exist in 5 copies.
  - One `benchmarks/_detection_common.py` (catalog → frozen CSV, `load_lc`, detrenders with `detect_gaps`, `tls_run`, `box_snr`) would remove roughly 800 lines.
- **Inconsistent constants and defaults.**
  - H-UMI cadence is hard-coded (29.4 for Kepler, including short cadence).
  - `SIGMA_CALIBRATION` is 2.0 in `weighted_lrt` but 1.279 in the library.
  - The quality bitmask 3455 is a literal instead of `TESS_QUALITY_BITMASK`.
  - The "Q15" label is Q17.
  - The window is 0.5 d for UMI/wotan/savgol and 0.65 d for H-UMI, so H-UMI runs with a different window than the others and the comparison is not like-for-like on the window alone.
- **Reproducibility hazards.**
  - Hard-coded `C:/Users/USER/Desktop/Website/trips-section/Celix/...` paths, whose `sector_*` sub-directories are gone; the TESS halves of every experiment are not regenerable.
  - A live, deprecated `nstedAPI` fetch with no snapshot (the recomputed duration mismatches show catalog drift between runs, 09-20).
  - `run_id`-based resume (09-5).
  - `weighted_lrt.json` fields with no generating code (09-29).
  - Figure numbers hard-coded from a JSON the script cannot reproduce (09-36).
  - No git hash, TLS version or parameters stored in any JSON.
  - No random numbers are used anywhere, so seeding is not an issue.
- **Sample overlap.** `tls_detection_comparison` uses the first 200 TIC-sorted sector-6 files. `bench_all_methods.py` and `bootstrap_ci.py` (the paper's depth tables) use the first 1,100, and `test_systematic.py` uses the first 2,000. The paper's statement (`overleaf/v2/preprint.tex` L290–295) that parameters were tuned on a 2,000-star development set *distinct from* the 1,000-star evaluation set should be checked against those selections (batches 06 and 08).
- **Figure consumers repeat the flawed claims.**
  - `generate_figures.fig13_metric_comparison` calls the blind LRT "unbiased" and says H-UMI "wins on physically-motivated metrics", which is invalid per 09-15, 09-18 and 09-21.
  - `fig14_weighted_lrt` calls the per-point σ an "H-UMI-only capability", resting on 09-28 and 09-29.
  - `fig16_itls` is fine as far as it goes.
  - `fig9b_tls_diagnostic` is not present in `figures/`.
  - None of these belong in the revision without the fixes above.
- **Dead or obsolete files.** `merge_tls_results.py` becomes unnecessary once 09-3 is fixed. `tls_lrt_blind.py` should be deleted or rewritten. The six `*_progress.json` files (`tls_detection_progress`, `tls_detection_progress_umi_humi`, `tls_real_progress`, `tls_topn_progress`, `tls_lrt_blind_progress`, `itls_progress`) and the stale `tls_detection.json` summary can go.


---

## Verification summary

An adversarial verification pass ran on 2026-09-22. It re-read every cited line in the 12 scripts; the callees `torchflat/umi.py`, `torchflat/hierarchical.py`, the installed `wotan/flatten.py` and `transitleastsquares/stats.py` (TLS 1.32); and the `generate_figures.py` consumers and `overleaf/v2/preprint.tex`. Every stored number that could be recomputed was recomputed with short read-only Python passes over the JSON outputs, the `tls_real/cache` and `tls_detection/cache` arrays, and the `data/kepler` filenames. No GPU code, benchmark or test was run. **None of the 40 claims was refuted.** Several numbers and one mechanism were corrected in place; each correction is marked "corrected in verification".

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 09-1 | 🟠 Medium | ✅ Verified | `segment_id = 0` everywhere; 0 NaN at the gap in all 200 UMI nulls; corrected wotan's `break_tolerance` default (0.25 d, not 0.5 d) |
| 09-2 | 🟡 Low | ✅ Verified | Every UMI null cache has exactly 360 NaN; the epoch at `t[0]` falls in the NaN edge |
| 09-3 | 🟠 Medium | ✅ Verified | The stored `tls_detection.json` shows 0 detections / 0 FAR for UMI and H-UMI; it is the figure fallback |
| 09-4 | 🟠 Medium | ✅ Verified | Null best-P near 3 d for only 1–3 stars; FAR 16–24 % |
| 09-5 | 🟠 Medium | ✅ Verified | Latent: no duplicates or holes in the stored outputs yet |
| 09-6 | 🟠 Medium | ✅ Verified | `sector_6` absent; traced path writes `n_stars: 0` over the old rows |
| 09-7 | 🟡 Low | ✅ Verified | First-n sorted files, no header data |
| 09-8 | 🟡 Low | ✅ Verified | Dead hook in 10 scripts; 0 NaN tokens in the stored outputs (latent) |
| 09-9 | 🟡 Low | ✅ Verified | Exact quotes at L124 and L212 |
| 09-10 | 🟡 Low | ✅ Verified | Dormant: lengths always match |
| 09-11 | 🟡 Low | ✅ Verified | Location extended to L135 (8.5 pt legend); the figure is not in `figures/` |
| 09-12 | 🟠 Medium | ✅ Verified | 152 multi-period KICs; the period choice currently agrees across scripts (latent), the denominator shift is real |
| 09-13 | 🟡 Low | ✅ Verified | TLS `power` already has std 1 (stats.py L119–127) |
| 09-14 | 🟡 Low | ✅ Verified | Inputs share the same 200 stars and config |
| 09-15 | 🟠 Medium | ✅ Verified | σ ratio 0.998, Δdepth +14.6 ppm; `fig13` calls it "physics-based" |
| 09-16 | 🟠 Medium | ✅ Verified | No `sector*` directories left; a re-run drops all TESS planets |
| 09-17 | 🟡 Low | ✅ Verified | The 3 UMI-missing planets have 5–12 in-transit points lost in the NaN edges |
| 09-18 | 🟠 Medium | ✅ Verified | Correlated noise inflates white-noise MES (anti-conservative) |
| 09-19 | 🟠 Medium | ✅ Verified | P/80 step = 6 h at 20 d vs median T14 3.24 h |
| 09-20 | 🟠 Medium | ✅ Verified | Exactly the 3 duration mismatches listed; 0 period mismatches |
| 09-21 | 🔴 High | ✅ Verified | 98–104 vs 192–223 of 724; corrected the "miss entirely" limit (P > 80·T14, not 40·T14) |
| 09-22 | 🟡 Low | ✅ Verified | 69 of 2,896 `lrt_phase: null` |
| 09-23 | 🟡 Low | ✅ Verified | Dormant; the caller masks jointly |
| 09-24 | 🟡 Low | ✅ Verified | mean/std vs median/MAD confirmed |
| 09-25 | 🟠 Medium | ✅ Verified | Negative pass counts stored; true gains 8/2, 7/2, 12/1, 12/0 |
| 09-26 | 🟡 Low | ✅ Verified | 11–17 re-finds; mechanism corrected (the box over-corrects the limbs) |
| 09-27 | 🟡 Low | ✅ Verified | The docstring miscounts; the progress file is never read |
| 09-28 | 🔴 High | ✅ Verified | LRT ∝ 1/c; median ratio corrected to 0.75 (≈ 1.17 at c = 1.279); the matched-threshold path would fix it, but its code is missing |
| 09-29 | 🟠 Medium | ✅ Verified | Keys are read only by `generate_figures.py` L747–751; 68/57/8/11 reproduce at 5.343; mtime is after `generated` |
| 09-30 | 🟠 Medium | ✅ Verified | 2013131215648 = Q17; spans 31.7 d; the "Q15" label also appears in the fig14/fig18/fig19 text |
| 09-31 | 🟡 Low | ✅ Verified | 200 rows / 130 KICs; 29.4 min is correct for Q17 LC |
| 09-32 | 🔴 High | ✅ Verified | 20 SC LCs; std 32,838 vs 1,633 ppm; 3 vs 14 recoveries (UMI-agg 13) |
| 09-33 | 🟠 Medium | ✅ Verified | 867 Kepler rows / 642 LCs; 7,592 = 8 × 949 |
| 09-34 | 🟠 Medium | ✅ Verified | 426/141/55/20 confirmed; TESS sectors corrected to **6–12** |
| 09-35 | 🟡 Low | ✅ Verified | `per_max` depends on P_pub in 4 scripts |
| 09-36 | 🟠 Medium | ✅ Verified | Hard-coded wins reproduce with a different tie order; medians do not; 803/424 vs the paper's 802/425 |
| 09-37 | 🟠 Medium | ✅ Verified | Non-null counts reproduce exactly; 156 of 949 dropped |
| 09-38 | 🟡 Low | ✅ Verified | Tie order alone explains 97/75 vs 100/72 |
| 09-39 | 🟠 Medium | ✅ Verified | σ from raw normalised flux; 413 of 515 below the floor |
| 09-40 | 🟡 Low | ✅ Verified | The exact `in_tr` count is computed but unused |

**Counts.** 40 issues: 40 ✅ verified, 0 ❌ refuted, 0 ⚠️ unclear. By severity: 3 🔴 High, 19 🟠 Medium, 18 🟡 Low. No severity was changed. For 09-28, High is kept for the script as written, while noting that `fig14`'s matched-threshold numbers would sidestep the scale problem if their missing null calibration is sound.

**Walkthrough spot-checks** (at least 3 per file, against source).
- `tls_detection_comparison.py`: line ranges for every function; `DEPTHS`, `SDE_THRESHOLD`, TLS range, bitmask 3455; the resume/`save_every` logic. Corrected: wotan's `break_tolerance` default and the UMI offset (−444 ppm, not −451).
- `tls_diagnostic.py`: panel line ranges, the `if False else` literals, the truncation branch. Corrected: 40 bins (41 edges), not 41 bins.
- `tls_topn_rerun.py`: constants, the peak picker, `per_max`, last-wins `pub` map; the `detections_at_n` totals recomputed exactly.
- `merge_tls_results.py`: module-level flow, set-ordered depth keys, docstring vs output name.
- `tls_mes_analysis.py`: `compute_mes` formula and guards, first-row (TESS) vs last-row (Kepler) catalog rules, summary totals and detections recomputed. The R6/R18 tertile counts were corrected to 75/65, 56/52, 111/105.
- `tls_lrt_detection.py` and `tls_lrt_blind.py`: grid constants, the epoch-search loop, the duration loaders, stored summaries.
- `itls_detection.py`: box model, TLS depth conversion, break conditions, stored summary.
- `weighted_lrt.py`: `SIGMA_CALIBRATION = 2.0`, the LRT formula, the Q17 file glob. Corrected: the docstring sign note, and the empty-run failure mode (`IndexError` first).
- `real_planet_tls_recovery.py`: loader dedup rules, `cad = 2.0 if tess else 29.4`, cache layout (7,240 files), summary per method. Corrected: TESS sectors.
- `planet_recovery_all_methods.py`: `METHODS` list, `recover` guards, win/median recompute.
- `detection_floor_analysis.py`: undetrended σ, analytic N_in, stored 515/413/3.26.

**Batch-summary numbers re-checked.** Every row of the headline table was re-checked, including the matched-FAR row, which reproduces with threshold = 21st-highest null SDE and a strict ">". Also re-checked: the null SDE mean ± sd, McNemar 3 vs 9 (p = 0.146), SDE ≥ 9 counts, and the R3 duration split. Corrected in the summary: TESS sectors (6–12), the UMI-agg short-cadence count (13), and the R3 denominator (the 654 MES light curves).

**Coverage.** All 12 assigned scripts have their own section, with a walkthrough that covers every function (or every module-level block for `merge_tls_results.py`, `tls_diagnostic.py` and `planet_recovery_all_methods.py`). The `benchmarks/results/` outputs have their own section. No sections were missing.

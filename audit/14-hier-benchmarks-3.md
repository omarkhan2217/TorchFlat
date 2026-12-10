# 14 — H-UMI benchmarks part 3

> Scope: line-by-line audit of 11 scripts in `benchmarks/hierarchical/`: `param_sweep_batched.py`, `plato_simulation.py`, `profile_layer2.py`, `run_all.py`, `summarize.py`, `uncertainty_calibration.py`, `variable_star_test.py`, `variant_sweep.py`, `varstar_layer3_combos.py`, `varstar_layer3_options.py`, `window_variable_regression.py`. It also covers the structure and headline numbers of their outputs in `results/hierarchical/`: `param_sweep.json`, `plato_simulation.json`, `uncertainty_calibration.json`, `variable_star_test.json`, `variant_sweep.json`, `window_variable_regression.json`, plus every JSON that `summarize.py` reads and the `PHASE-3-SUMMARY.md` it is supposed to write. The whole `benchmarks/hierarchical/` directory and `results/hierarchical/` are **untracked** in git. I checked the callees in `torchflat/hierarchical.py` (`layer1_local` L223–302, `_layer1_local_cpu` L305–392, `_compute_chunk_params` L494–500, `_batched_irls` L576–643, `layer2_supervisor` L646–835, `_batched_lomb_scargle_peak` L937–965, `_detect_and_fit_rotation` L1091–1130, `layer3_global` L1212–1279, `layer1_informed` L1286–1359, `hierarchical_detrend` L1676–1953, `hierarchical_detrend_batch` L1960–2112) and `torchflat/umi.py` (`umi_detrend` L30–41, kernel limit L101). Nothing was run except read-only JSON inspection, AST checks for unused imports, a directory listing that showed the Celix `sector_6` input folder is gone, and one run of `summarize.py`'s logic with its output redirected to the scratchpad. The repo file was not touched. Audit date 2026-09-22. Severity legend: 🔴 High = wrong results / crash / data loss / invalid science claim; 🟠 Medium = latent bug, fragile, misleading, reproducibility hazard; 🟡 Low = dead code, style, nit.

## Batch summary

- These scripts are the "Phase 3" validation and tuning harness for H-UMI. There are parameter sweeps (`param_sweep_batched`, `variant_sweep`, `window_variable_regression`), variable-star experiments (`variable_star_test`, `varstar_layer3_options`, `varstar_layer3_combos`), an uncertainty-coverage test (`uncertainty_calibration`), a PLATO-like simulation (`plato_simulation`), a profiler (`profile_layer2`), and an orchestrator plus report generator (`run_all`, `summarize`). `summarize.py` reads 9 JSONs from `results/hierarchical/` and writes `PHASE-3-SUMMARY.md` with a "gates passing" table.
- **🔴 Data-loss hazards.** The TESS input folder `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6` no longer exists. `Path.glob` then silently yields nothing. On a re-run, `param_sweep_batched.py` and `variant_sweep.py` would **overwrite** their untracked JSONs with empty results (14-1, 14-28). `run_all.py --quick` is described as a "smoke test", but it writes 20/50-star results over the canonical 100/500-star JSONs because the child scripts use fixed output names (14-13).
- **🔴 Baseline-doubling bug in the Layer-3 variability experiments.** `varstar_layer3_combos.py` (all three pipelines) and option C of `varstar_layer3_options.py` add the flux level back twice (`expected ≈ 2F`). At every Layer-2-flagged cadence, `layer1_informed` zeroes the local correction, so the detrended flux there is ≈ 0.5. Two rows of `HUMI-VALIDATION.md` §11 ("Long-window median (1d) 32.7%", "Spline 33.8%") come from this code (14-29, 14-31). The "Spline" row is contaminated whichever script produced it; the attribution of the "1d" row to the combos script is inferred, because neither script saves output (see the 14-29 verification).
- **🔴 `uncertainty_calibration.py` does not test calibration.** The "truth" is the trend from a second H-UMI run on uninjected flux, not the true continuum. The `uncertainty` it checks against is the **per-point flux scatter** (hierarchical.py L362–382), not the uncertainty of the trend. The observed coverages (68 % → 91.3 %, 95 % → 94.2 %, 99 % → 95.5 %) are far from Gaussian. The single "calibration factor 1.184" that `summarize` reports as PASS is meaningless, and it contradicts the bootstrap result in `HUMI-VALIDATION.md` §12 (σ_emp/σ_pred ≈ 1.8–2.1×) (14-20).
- **`PHASE-3-SUMMARY.md` is hand-edited and out of sync.** Re-running `summarize.py` on today's JSONs (simulated into the scratchpad) flips "variable stars: positive at every depth: YES" to **"no"**: H-UMI 59.7 % vs UMI 58.1 % at 0.1 % depth, where the MD says 48.4 %. It also removes the hand-written §3.11. It leaves a hard-coded Kepler "14.8 % vs 16.9 %" under a table that now says 11.4 % vs 16.9 % (14-15, 14-16). The gate table cherry-picks: T3.5.1/T3.5.3/T3.5.5 from the spec would FAIL, and G8 is an unconditional PASS (14-17). The spec's own G4 ("residual variability RMS reduced by > 30 % vs UMI") would also FAIL, because H-UMI's RMS is 17 % *higher* (14-25). The code also omits G1, G9 and G10.
- **Survivorship filter.** Every tuning script except `variable_star_test` keeps only recoveries with `rec > 0`. The number of stars per cell therefore varies (82–100 in `param_sweep`; `n_umi = 10` vs `n_humi = 19` in the PLATO run), and configs or methods that fail more often have their worst cases thrown away. `plato_simulation.json`'s "UMI beats H-UMI at 84–100 ppm" is an artefact of this (14-3, 14-7).
- **Confounded comparisons.** UMI runs at 0.5 d / cval 5 with NaN edges. H-UMI runs at 0.65 d / cval 3 with partial-window edges. Every injection puts a half transit at the first cadence, where UMI returns NaN. The Layer-3 "options" use the informed-pass default cval 5.0 and drop the cascade. None of these is a clean ablation (14-24, 14-32).
- **Variability proxy.** The "variable" quartile is defined by raw PDCSAP IQR/median, which mostly ranks faint, noisy stars. The post-detrend residual RMS of the "variable" subset is 11,161 ppm (UMI), against 510 ppm for "quiet" (14-23). This matters for R7/R11/R14, because the variable-star conclusions are conflated with magnitude.
- **The PLATO simulation is not PLATO.** It adds 50 ppm of white noise per 25-s point (≈ 4 ppm/h), roughly 10× below the per-hour PLATO requirement. The 72×-interpolated Kepler Q17 noise dominates anyway, and H-UMI never runs at 25 s because it bins to ≈ 2 min. Depth labels repeat the R13/R15 errors ("0.5 % (Neptune)", "0.1 % (super-Earth)"), and the RNG is unseeded (14-6, 14-8, 14-9).
- **Tuning is in-sample and single-geometry.** `param_sweep` uses P = 3 d, T = 3 h and an epoch at the first cadence, on the first 100 TIC-sorted sector-6 files. Those stars overlap the stars used for the headline validation, and no duration longer than 6 h is tested anywhere in the batch (R3) (14-4).
- `profile_layer2.py` is obsolete. It times PyTorch-fallback sub-steps while `layer2_supervisor` on TESS takes the fused-kernel path (14-12). The two `varstar_*` scripts persist no results at all (14-30, 14-33).

---

## `benchmarks/hierarchical/param_sweep_batched.py` — 277 lines — untracked

**Role:** A grid search over H-UMI `asymmetry × cval × layer2_flag_sigma` (6 × 6 × 4 = 144 configs) at a fixed 0.65-d window. It uses 100 TESS sector-6 stars with 5 injected box depths and processes everything through `hierarchical_detrend_batch`. Output: `results/hierarchical/param_sweep.json`.

**Walkthrough:**
- `L1–8` Module docstring: purpose, the use of `hierarchical_detrend_batch` "for full GPU saturation", output path.
- `L9–21` Imports: json, time, dataclass, datetime, Path, numpy, torch, `astropy.io.fits`, `hierarchical_detrend_batch`.
- `L24–38` Constants. `device = torch.device("cuda")` is hard-coded, with no CPU fallback; the repo `.venv312` has `torch 2.4.1+cpu`. `DATA_DIR` is the Celix `sector_6` path, **which no longer exists**. `HIER_DIR` is created at import time. `PERIOD = 3.0` d. `DURATION = 3/24` d (3 h). `DEPTHS = [5e-4, 1e-3, 3e-3, 5e-3, 1e-2]`, i.e. 500–10,000 ppm. `N_STARS = 100`. Grid `ASYMMETRIES = [1, 1.5, 2, 3, 4, 6]`, `CVALS = [2.5, 3, 4, 5, 6, 8]`, `FLAG_SIGMAS = [2, 2.5, 3, 4]`. `WINDOW = 0.65` d is labelled "fixed — already optimised"; that optimisation was done at cval 5 by `variant_sweep`/`fine_window_sweep`.
- `L41–49` `Config` dataclass `(asymmetry, cval, flag_sigma)` with `label` `"a{a}_c{c}_f{f}"`.
- `L52–68` `load_stars(n)`. It scans the first `n+200` files in sorted name order (TIC order, not random) and reads `TIME`, `PDCSAP_FLUX` and `QUALITY`. The valid mask is `(q & 3455) == 0` plus finite flux and time; 3455 omits bit 128, see 01-5. A star needs more than 500 valid points. It stores `(t[v], fl[v])` as float64, swallows every exception, and stops at `n`. If the directory is missing, it returns `[]` without any message.
- `L71–85` `build_injections(stars)`. For each star, `phase = ((t − t₀) mod P)/P` with **t₀ = the first valid cadence**. In-transit means `phase < D/2P` or `> 1 − D/2P`, so the first transit is centred on the light curve's first point. For each depth it subtracts `depth × median(f)` in transit (an additive box) and casts to float32. `keys = (sidx, depth, in_tr)`. This gives 100 × 5 = 500 light curves.
- `L88–119` `measure_all(results, keys, stars)`. `stars` is unused. It skips `None` results, results with fewer than 100 finite points, and cases with fewer than 3 in-transit or 50 out-of-transit points. L99 is a conditional whose two branches are identical. `rec = median(det_out) − median(det_in)`. **Only `rec > 0` is kept** (L104). `err = |rec − d|/d·100`, `bias = (rec − d)/d·100`. The per-depth median is computed if at least 5 recoveries exist and rounded to 2 decimals. Output keys are float depths.
- `L122–180` `run()`. Loads the stars and builds the injections. L130–132 comments that "most flag_sigma values" are skipped, **but L133–137 build the full 144-config grid**. The printed ETA assumes 3 s per config; the JSON median `elapsed_s` is 4.6 s. For each config it calls `hierarchical_detrend_batch(times, fluxes, cadence_minutes=2.0, device, max_batch=200, window_length_days=0.65, n_iter=5, cval, asymmetry, layer2_flag_sigma)`, synchronises, times the call, aggregates, and prints progress every 10 configs.
- `L182–200` Prints the top 5 configs per depth by median error.
- `L202–234` Two text heatmaps (asym × cval at flag 3.0) for the 0.1 % and 0.05 % depths.
- `L236–252` flag-σ sweep at asym 2 / cval 5, labelled "current default". That is stale: the library default is now cval 3.0 (hierarchical.py L1684).
- `L254–273` Writes the JSON: title, date, n_stars, period, duration, depths, window, grid, results. Float dict keys become strings (`"0.001"`).
- `L276–277` main guard.

**Output (`param_sweep.json`, 2026-04-09T19:18:36):** 144 rows, `n_stars = 100`. The current defaults (a2/c3/f3) give 8.56 % at 0.1 % (n = 92) and 14.36 % at 0.05 % (n = 87), but 1.16 % at 1 %, against 0.87 % for a2/c5/f3. So cval 3 trades deep-transit accuracy for shallow. The best config at 0.1 % is a3.0/c3.0/f2.5 at 7.90 % (n = 90). Per-cell n ranges from 82 to 100 (82–94 at 0.05 %; the minimum is a6/c4/f2.5) because of the `rec > 0` filter. *(Verification correction: the original text said "87 to 100".)*

**Issues:**

### 14-1 🔴 Missing input folder makes the sweep silently overwrite `param_sweep.json` with empty results
**Verification:** ✅ Verified. `DATA_DIR` (L25) is gone (`ls` fails). `hierarchical_detrend_batch` returns `[]` for zero stars (hierarchical.py L2004–2006). The 144-config loop still runs, and L270–272 rewrite the JSON with `n_stars: 0` and every `depths` set to `{}`. Two nuances. The run prints "Loaded 0 stars", so it is not fully silent. On the repo's CPU-only `.venv312`, `torch.cuda.synchronize()` at L159 raises `AssertionError` before the write, so the overwrite happens only on a CUDA/ROCm build (the one the results were produced on). Severity kept at 🔴 for consistency with 12-2.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/14-1.py` (imports the script, redirects only `HIER_DIR` to `audit/_recheck/14-1_out`, keeps the real missing `DATA_DIR`); as-is on the CPU-only `.venv312`, `run()` prints "Loaded 0 stars" and then raises `AssertionError: Torch not compiled with CUDA enabled` at L159, before any write. With `torch.cuda.synchronize` stubbed to simulate the CUDA/ROCm build, the 144-config loop finishes in under 1 s with no error and writes `param_sweep.json` with `n_stars: 0`, 144 rows and 0 non-empty `depths` (the canonical file has `n_stars` 100 and was left untouched). "Silently" means no error and exit code 0: the run still prints "Loaded 0 stars" and `0.1%=?` on every progress line. 🔴 is proportionate, because on the build the script targets one re-run destroys the only copy.
- Location: [param_sweep_batched.py:L25](../benchmarks/hierarchical/param_sweep_batched.py#L25), [L54](../benchmarks/hierarchical/param_sweep_batched.py#L54), [L270–272](../benchmarks/hierarchical/param_sweep_batched.py#L270)
- Evidence: `DATA_DIR = Path("C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6")`. `ls` of that path gives "No such file or directory", and `list(Path(DATA_DIR).glob('*.fits'))` returns `[]` on Python 3.12.10. With no stars, `hierarchical_detrend_batch([], [])` returns `[]` (hierarchical.py L2005–2006), `measure_all` returns `{}`, and L270–272 still writes `param_sweep.json` with 144 rows whose `"depths": {}` is empty.
- Why it matters: the JSON is untracked, so it is the only copy of the sweep that justified `cval = 3.0`. One accidental re-run destroys it without any error.
- Fix: in `load_stars`, `raise FileNotFoundError` if `DATA_DIR` does not exist or `len(stars) < n`. Write to a timestamped file, or refuse to overwrite when `n_stars == 0`. Commit, or at least archive, `results/hierarchical/*.json`.

### 14-2 🟠 Batched sweep measures batch-mode behaviour: the cascade gate is pooled over up to 200 light curves
**Verification:** ✅ Verified. L152 sets `max_batch=200`. `hierarchical_detrend` takes one median over `detrended[valid_mask & finite]` of the whole `[B, L]` batch and derives one scalar `do_cascade` (hierarchical.py L1839–1853), so every light curve in a sub-batch shares the cascade decision. The per-star scripts in this batch (variant_sweep, window_variable_regression, variable_star_test, uncertainty_calibration) call it with B = 1.
- Location: [param_sweep_batched.py:L148–158](../benchmarks/hierarchical/param_sweep_batched.py#L148)
- Evidence: `max_batch=200,  # bigger batches = better GPU saturation`. `hierarchical_detrend` computes `residual_scatter = (det_finite - 1.0).abs().median().item()` over **all** stars in the batch and sets `do_cascade = (residual_scatter < 0.005) and (W >= 100)` (hierarchical.py L1839–1851; see 03-2).
- Why it matters: whether a star gets the cascade depends on its 199 batch-mates, which include its own 5 depth copies and the other stars in its length bucket. Every other validation script calls `hierarchical_detrend` one star at a time, where the gate is per star. The defaults picked here (cval 3.0, flag 3.0) were therefore tuned under a different algorithm from the one users run, and the results change with `max_batch` and bucket composition.
- Fix: fix 03-2 (a per-star gate) before any re-tuning, or run the sweep with `max_batch=1`-equivalent semantics. Record `max_batch` and the bucket width in the JSON.

### 14-3 🟠 `rec > 0` survivorship filter makes the per-config sample size vary and biases the ranking
**Verification:** ✅ Verified. L104 drops every `rec ≤ 0`. Per-config n in `param_sweep.json` varies (corrected range: 82–100 overall, 82–94 at 0.05 %), so each config's medians come from a different, unpaired subset. The n range in the Evidence has been fixed.
- Location: [param_sweep_batched.py:L104–107](../benchmarks/hierarchical/param_sweep_batched.py#L104)
- Evidence: `if np.isfinite(rec) and rec > 0:` then `by_depth[depth].append((err, bias))`. In the JSON, n at 0.05 % depth ranges from 82 (a6/c4/f2.5) to 94 (a1.5/c8/f4). The current default a2/c3/f3 has 87 and a1/c2.5/f2 has 93. *(Verification correction: the original text gave the range as 87–93.)*
- Why it matters: a recovery with `rec ≤ 0` has error ≥ 100 %, which is the worst possible outcome, and it is dropped instead of counted. A config that fails on more stars gets its median computed over a friendlier subset. The ranking at L186–200 and the choice of defaults are biased toward configs that fail more often. The medians are also unpaired across configs.
- Fix: keep every finite `rec` (the error is then simply ≥ 100 %), or report the failure fraction as its own column. Rank on paired per-star differences against a reference config.

### 14-4 🟠 Defaults tuned on one geometry (P = 3 d, T = 3 h, epoch at first cadence) and on the same stars later used for validation
**Verification:** ✅ Verified. L29–30, L54 and L75 are as quoted. `injection_recovery.py` L41, `add_hier_to_wotan_comparison.py` L49, `variable_star_test.py` L37 and `uncertainty_calibration.py` L48 all iterate `sorted(DATA_DIR.glob("*.fits"))` over the same folder. 0.65 d / 3 h = 5.2.
- Location: [param_sweep_batched.py:L29–31](../benchmarks/hierarchical/param_sweep_batched.py#L29), [L54](../benchmarks/hierarchical/param_sweep_batched.py#L54), [L75](../benchmarks/hierarchical/param_sweep_batched.py#L75)
- Evidence: `PERIOD = 3.0`, `DURATION = 3.0 / 24.0`, `phase = ((t_v - t_v[0]) % PERIOD) / PERIOD`, `sorted(DATA_DIR.glob("*.fits"))[:n + 200]`. `injection_recovery.py`, `add_hier_to_wotan_comparison.py`, `variable_star_test.py` and `uncertainty_calibration.py` all load the same TIC-sorted head of sector 6.
- Why it matters: every injection has the same 3-h duration, a window/duration ratio of 5.2, and a half transit on the first cadence, where H-UMI uses partial windows. The selected cval/asymmetry is therefore tuned to 3-h transits (R3: observed durations reach 53 h) and scored in-sample. Later "validation" on overlapping stars is optimistic.
- Fix: draw P, T (including 6–24 h) and the epoch at random. Split the stars into a tuning set and a held-out validation set, for example by TIC parity, and report held-out numbers only.

### 14-5 🟡 Dead conditional, a comment that contradicts the code, unused parameter, stale "current default"
**Verification:** ✅ Verified. Both branches of the L99 ternary are identical. The L130–132 comment says most flag values are skipped, but L133–137 build the full grid (144 configs). `measure_all` never uses `stars`. L238 labels cval 5 as the "current default", while the library default is 3.0 (hierarchical.py L1684).
- Location: [param_sweep_batched.py:L99](../benchmarks/hierarchical/param_sweep_batched.py#L99), [L130–132](../benchmarks/hierarchical/param_sweep_batched.py#L130), [L88](../benchmarks/hierarchical/param_sweep_batched.py#L88), [L238](../benchmarks/hierarchical/param_sweep_batched.py#L238)
- Evidence: `in_fin = in_tr[: len(det)][finite] if len(in_tr) == len(det) else in_tr[:len(det)][finite]` (both branches are identical). `# ... skip most flag_sigma values ... Full flag_sigma sweep only at a few interesting (asym, cval) combos` sits above a full triple loop. `def measure_all(results, keys, stars)` never uses `stars`. `"FLAG_SIGMA SWEEP at asym=2.0, cval=5.0 (current default)"`.
- Fix: use `in_fin = in_tr[finite]` (batch results have the input length, hierarchical.py L2104–2110), delete the comment and the parameter, and label the slice at the actual defaults.

**Improvements:**
- Replace the three hand-rolled print tables (L183–252) with one `pandas.DataFrame.pivot_table`, or drop them: the JSON already holds everything.
- Store per-injection `(star, depth, rec)` so any metric (paired deltas, failure fraction, bias) can be recomputed without the missing FITS files.
- Sweep the window jointly with cval. The 0.65-d window was optimised at cval 5, and cval 3 was then chosen at a fixed 0.65 d, which is coordinate descent with one pass.

**Paper / referee relevance:**
- R3: only 3-h transits are tested. R10: TESS SPOC 2-min PDCSAP from sector 6 (`tic*_s0006.fits`, `QUALITY & 3455`). R11: the n drop at shallow depths (87 at 0.05 %) is noise-driven failure, which supports the referee's reading that shallow-depth error is a noise effect.

---

## `benchmarks/hierarchical/plato_simulation.py` — 293 lines — untracked

**Role:** Builds "PLATO-like" light curves by cubic-interpolating 20 Kepler long-cadence light curves onto a 25-s grid and adding 50 ppm of white noise. It injects 6 box depths from 1 % down to 84 ppm, detrends with H-UMI (binned back to ≈ 2 min) and UMI, and reports the median depth error. Output: `results/hierarchical/plato_simulation.json`.

**Walkthrough:**
- `L1–11` Docstring. It claims to test "~80,000-point light curves", PLATO depths down to 84 ppm, and speed.
- `L12–24` Imports, including `scipy.interpolate.interp1d`, `hierarchical_detrend` and `umi_detrend`.
- `L26–48` Constants. `device = cuda`. `DATA_DIR = D:/TorchFlat/data/kepler` (76,243 files; the first 20 in sorted order are all Q17 `*-2013131215648_llc.fits`, a 31.8-d span). `N_STARS = 20`. `KEPLER_CADENCE_S = 29.4·60` is **unused**. `PLATO_CADENCE_S = 25`. `PLATO_NOISE_PPM = 50`, commented "per-point noise for V~11 star". `DEPTHS = [1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 8.4e-5]` with labels "hot Jupiter", "Neptune", "super-Earth", "sub-Neptune", "Earth-like" and "Earth/Sun". `PERIOD = 10` d, `DURATION = 6` h.
- `L51–67` `load_kepler(n)`: `TIME`, `PDCSAP_FLUX`, `SAP_QUALITY == 0` (strict, unlike the library's Kepler bitmask), finite, more than 800 points. Stores `(t, f, stem)`.
- `L70–86` `upsample_to_plato`. A uniform 25-s grid from t₀ to t_end, **ignoring data gaps**. `interp1d(kind="cubic", fill_value="extrapolate")` of the Kepler flux. Then `rng = np.random.default_rng()` (**unseeded**) adds `N(0, 50e-6·median)`.
- `L89–95` `measure_depth`: `median(out) − median(in)` over finite points, with at least 3 in and 50 out.
- `L98–150` `detrend_humi(t, f, cadence_min)`. `W_samples = round(0.65·1440/cadence)` is 2246 at 25 s, which exceeds 512, so it takes the downsample path. `bin_factor = round(2/0.4167) = 5`, so bins are **125 s = 2.083 min**, but `cadence_minutes=2.0` is passed (L135). The bins are built with a Python loop over about 22k bins for a Q17 file (mean time, median flux). H-UMI runs on the binned data. The trend is linearly interpolated back (`interp1d` is re-imported at L139), and `det = f/trend` where `trend > 0`. H-UMI therefore never processes 25-s data.
- `L153–160` `detrend_umi`: `umi_detrend(..., window_length_days=0.5, asymmetry=2.0)` at 25 s, so W = 1728 > 512 and it uses the `torch.sort` fallback (umi.py L101).
- `L163–239` `run()`. For each star it upsamples and skips spans under 2P. For each depth it builds the in-transit mask with t₀ = first grid point and a box subtraction. The H-UMI call is timed with syncs; on an exception it prints and **`continue`s, skipping UMI too**. `rec > 0` goes into `results_humi`. Then UMI is timed; on an exception it `continue`s. `rec > 0` goes into `results_umi`. Running medians are printed every 5 stars.
- `L241–256` Final table: `n = min(len(h), len(u))`, but the medians are taken over the **different, unpaired** lists. A depth needs n ≥ 5.
- `L258–265` Average ms per star for each method. The numbers are printed only, not saved. The H-UMI time includes the Python binning loop, and neither method gets a warm-up.
- `L267–289` Writes the JSON (per-depth `n_humi`, `n_umi`, and the two median errors). `str(8.4e-05)` becomes the key `"8.4e-05"`.
- `L292–293` main guard.

**Output (`plato_simulation.json`, 2026-04-16T14:28:06):** n_stars 20. H-UMI/UMI median error: 1 % 1.15/1.29; 0.5 % 2.44/2.58; 0.1 % 11.96/16.37; 0.05 % 33.76/43.24; 0.01 % 66.26/57.23 (n_humi 19, **n_umi 10**); 84 ppm 75.09/59.31 (19 / **10**).

**Issues:**

### 14-6 🟠 Noise model is neither PLATO nor white: 50 ppm per 25-s point on top of 72× interpolated Kepler noise
**Verification:** ✅ Verified. L34 and L78–84 are as quoted. 50 ppm per 25-s point is 50/√144 ≈ 4.2 ppm/h, 8–12× below the 34–50 ppm/h PLATO figure. The first 20 sorted files in `data/kepler` are all Q17 (`-2013131215648_llc`). Grep finds no reference to `plato_simulation` outside the script itself.
- Location: [plato_simulation.py:L34](../benchmarks/hierarchical/plato_simulation.py#L34), [L78–84](../benchmarks/hierarchical/plato_simulation.py#L78)
- Evidence: `PLATO_NOISE_PPM = 50           # per-point noise for V~11 star` and `interp = interp1d(t_kepler, f_kepler, kind="cubic", ...)`, `f_plato += rng.normal(0, noise_abs, len(f_plato))`.
- Why it matters: PLATO's noise requirement is quoted per hour of integration (tens of ppm in 1 h for V ≲ 11; Rauer et al. 2014, which the repo cites). 50 ppm per 25-s point is ≈ 4 ppm per hour, about 10× too optimistic. More importantly, the added white noise is negligible next to the original Kepler 30-min noise, which the cubic spline turns into a smooth, strongly correlated component. A 6-h transit repeated 3–4 times in a 31.8-d Q17 span contains only about 36–48 independent Kepler cadences. The 12–75 % errors at 0.1 %–84 ppm therefore measure Kepler Q17 photometry, not PLATO, and the title "PLATO simulation" is misleading. The result is not cited anywhere yet (grep), so this is rated 🟠 rather than 🔴.
- Fix: to simulate PLATO, start from a smooth stellar model or a Kepler light curve that has first been low-pass filtered, then add white noise at σ₂₅ₛ = σ₁ₕ·√(3600/25) (≈ 400–600 ppm for 34–50 ppm/h) and, if wanted, a red-noise term. Otherwise rename the script "Kepler upsampled to 25 s" and do not quote it as PLATO.

### 14-7 🟠 UMI-vs-H-UMI comparison is unpaired and survivorship-filtered; "UMI better at 84–100 ppm" is an artefact
**Verification:** ✅ Verified. L213 and L229 apply `rec > 0` to each method separately. L250 takes `n = min(...)`, but L252–253 take the medians over the full, unequal lists. The JSON has n_humi 19 vs n_umi 10 at 0.01 % and at 84 ppm, and 20/20 at the four deeper depths. Line fix: the H-UMI `except … continue` that also skips UMI is at L208–210, not L207–210 (corrected).
- Location: [plato_simulation.py:L212–231](../benchmarks/hierarchical/plato_simulation.py#L212), [L250–254](../benchmarks/hierarchical/plato_simulation.py#L250)
- Evidence: `if np.isfinite(rec) and rec > 0:` for each method separately. `n = min(len(h), len(u))`, while `h_med = float(np.median(h)); u_med = float(np.median(u))` are taken over the full, different lists. The JSON has `"0.0001": {"n_humi": 19, "n_umi": 10, "humi_median_err": 66.26, "umi_median_err": 57.23}`.
- Why it matters: half of UMI's recoveries at 100 and 84 ppm were negative and were discarded. UMI's lower median error there reflects the 10 stars where it happened to recover a positive depth. If H-UMI throws an exception, L208–210 also skip UMI for that depth, so the two lists are not aligned in either direction.
- Fix: store `(star, depth, rec_humi, rec_umi)` tuples, keep all finite recoveries, report the failure (rec ≤ 0) fraction, and compare paired per-star errors.

### 14-8 🟡 Depth-to-planet labels repeat the R13/R15 errors (Neptune ≠ 0.5 %, super-Earth ≠ 0.1 % for a Sun-like host)
**Verification:** ✅ Verified (severity adjusted: was 🟠). The arithmetic is right: (3.88/109.1)² = 0.126 %, √0.001 × 109.1 = 3.45 R⊕, and 1.25–1.7 R⊕ gives 131–243 ppm, which matches referee R13/R15. However, `DEPTH_LABELS` is used only in the console table (L254/L256). It is never written to the JSON, and nothing cites the script, so this is cosmetic.
- Location: [plato_simulation.py:L38–45](../benchmarks/hierarchical/plato_simulation.py#L38)
- Evidence: `0.005: "0.5% (Neptune)"`, `0.001: "0.1% (super-Earth)"`, `0.0005: "0.05% (sub-Neptune)"`, `0.000084: "84 ppm (Earth/Sun)"`.
- Why it matters: for R★ = R☉, a Neptune gives (3.88 R⊕/109.1 R⊕)² ≈ 0.126 %. A 0.1 % depth is a 3.45 R⊕ planet, which is a sub-Neptune, not a super-Earth (1.25–1.7 R⊕ gives 130–245 ppm). The 0.05 % "sub-Neptune" label (2.4 R⊕) is *smaller* than the "super-Earth" label, so the ordering is inverted. Only the 84-ppm Earth/Sun label is right. These are the same mislabels the referee flagged in the paper (Table 1, Fig. 3).
- Fix: label by depth only, or by R_p for a stated R★ (for example "R★ = 1 R☉: 1 % ≈ 11 R⊕, 0.5 % ≈ 7.7 R⊕, 0.1 % ≈ 3.4 R⊕, 0.05 % ≈ 2.4 R⊕, 0.01 % ≈ 1.1 R⊕").

### 14-9 🟠 Unseeded noise RNG, so the run cannot be reproduced
**Verification:** ✅ Verified. L82 calls `np.random.default_rng()` with no seed, once per call. The saved doc (L268–285) records no seed.
- Location: [plato_simulation.py:L82](../benchmarks/hierarchical/plato_simulation.py#L82)
- Evidence: `rng = np.random.default_rng()` is created fresh inside `upsample_to_plato` for every star.
- Why it matters: every other Phase-3 script uses seed 42. Here the 84–100 ppm cells, which are noise-dominated, will differ from run to run, and the JSON does not record a seed.
- Fix: add a `--seed` argument, create one `default_rng(seed)` in `run()` and pass it in, and save the seed in the JSON.

### 14-10 🟡 H-UMI never runs at 25 s; the binning cadence is mislabelled; UMI and H-UMI use different windows and paths; timings are not comparable or saved
**Verification:** ✅ Verified. `bin_factor = round(2/(25/60)) = round(4.8) = 5` gives 125-s bins, while L135 passes `cadence_minutes=2.0`, so W is 469 instead of 449. The Python loop at L125–128 runs inside the timed block (L204–207). UMI at 25 s has W = 1728 > 512, so it takes the sort fallback (umi.py L101). Speeds are only printed (L258–265).
- Location: [plato_simulation.py:L107–135](../benchmarks/hierarchical/plato_simulation.py#L107), [L159](../benchmarks/hierarchical/plato_simulation.py#L159), [L258–265](../benchmarks/hierarchical/plato_simulation.py#L258)
- Evidence: `bin_factor = max(1, int(round(target_cadence_min / cadence_min)))` = 5, giving 2.083-min bins, while `hierarchical_detrend(..., cadence_minutes=target_cadence_min)` passes 2.0. `for i in range(n_bins):` is a Python loop over about 22k bins, inside the timed region. UMI runs `window_length_days=0.5` at full 25-s resolution with W = 1728 via the sort fallback.
- Why it matters: the docstring question "Does H-UMI handle ~80,000-point light curves?" is not tested; H-UMI sees about 22k binned points. The 4 % cadence mismatch shifts W from 449 to 469 samples. The speed comparison is between a Python-binning plus 2-min H-UMI path and a W = 1728 `torch.sort` UMI path, and neither result is persisted.
- Fix: use `t_bin`'s median `diff` as the cadence. Bin with `f[:n_bins*k].reshape(n_bins, k)` and `np.median(axis=1)`. Either warm up and save the timings or delete L258–265.

### 14-11 🟡 Gap-bridging interpolation, stale docstring, dead constant, duplicate import
**Verification:** ✅ Verified. L75 builds one `np.arange` over the full span. L8 says "~80,000", but a 31.8-d span at 25 s is ≈ 1.1 × 10⁵ points. `KEPLER_CADENCE_S` is never loaded (AST check). L139 re-imports `interp1d`. `SAP_QUALITY == 0` differs from the library's `KEPLER_QUALITY_BITMASK = 8191` (`_utils.py` L13).
- Location: [plato_simulation.py:L75](../benchmarks/hierarchical/plato_simulation.py#L75), [L8](../benchmarks/hierarchical/plato_simulation.py#L8), [L32](../benchmarks/hierarchical/plato_simulation.py#L32), [L139](../benchmarks/hierarchical/plato_simulation.py#L139), [L61–62](../benchmarks/hierarchical/plato_simulation.py#L61)
- Evidence: `t_plato = np.arange(t_start, t_end, plato_cadence_days)` fills every Kepler gap with cubic-spline flux, and injected transits can fall in fabricated data. The docstring says "~80,000-point", but a Q17 31.8-d span at 25 s is ≈ 1.1 × 10⁵ points. `KEPLER_CADENCE_S` is never used. `from scipy.interpolate import interp1d` is repeated inside `detrend_humi`. `SAP_QUALITY == 0` differs from the library's Kepler mask.
- Fix: build the grid per contiguous segment, where the Kepler Δt is ≤ 2 cadences. Delete the dead constant and the second import, and use the library's quality helper.

**Improvements:**
- Before doing anything else to this script, decide whether a PLATO simulation is needed at all. The paper's PLATO paragraph is qualitative; a correct noise model (14-6) is a prerequisite for any quantitative PLATO claim.

**Paper / referee relevance:**
- `overleaf/v2/preprint.tex` L603–610 says PLATO will reach "30 to 50 ppm" and "will monitor hundreds of thousands of stars at 2-minute cadence", and that the asymmetric weight gives "nearly perfect depth preservation". PLATO's normal-camera cadence is 25 s, and its noise figures are per hour. This script's own (flawed) numbers give UMI 16 % error at 0.1 % and 43 % at 0.05 %, which do not support "nearly perfect". Do not cite this simulation as it stands.
- R13/R15: the depth labels (14-8) must not be reused in the paper.

---

## `benchmarks/hierarchical/profile_layer2.py` — 166 lines — untracked

**Role:** A one-off profiler. On one TESS star it times the PyTorch-fallback sub-steps of Layer 2 (matrix build, 3×3 solves, one IRLS iteration, 5-iteration `_batched_irls`) against a full `layer2_supervisor` call.

**Walkthrough:**
- `L1` Docstring.
- `L2–6` Imports, including the private `_detect_and_fit_rotation`, `_compute_chunk_params` and `_batched_irls`.
- `L8` `device = cuda`.
- `L10–16` Opens the hard-coded Celix file `tic100478849_s0006.fits`, which no longer exists. `QUALITY & 3455`.
- `L18–29` Builds `[1, L]` tensors with seg = zeros. `W = 469` (0.65 d at 2 min). Runs `layer1_local(W=469, n_iter=5, cval=3.0, asym=2.0)` and `_detect_and_fit_rotation`, then de-rotates.
- `L31–41` `chunk_size, overlap = _compute_chunk_params(2.0, L)`, which gives 150 and 10, so chunk_len = 170. `C = ceil(L/150)`. The print hard-codes "98 tiny 3x3 systems".
- `L43–85` A verbatim copy of `layer2_supervisor`'s fallback internals (hierarchical.py L714–802): padding, `unfold`, first-valid-segment chunk mask, time normalisation to [−1, 1], Vandermonde `[BC, K, 3]`, and `w0 = 1/scale²` normalised.
- `L89` `N = 50` timed repeats.
- `L93–98` `time_matmul`: XᵀWX, including a `w0.clone()`.
- `L100–108` `time_solve`: `torch.linalg.solve_ex` on the prebuilt `[BC, 3, 3]` systems with a 1e-10 ridge.
- `L110–128` `time_one_irls_iter`: one hand-copied IRLS iteration. Scale = mean positive residual / 0.6745 (see 03-14), cval 5, asymmetry 2.
- `L130–132` `time_batched_irls`: `_batched_irls(X, trend_flat, w0, valid_flat, 5, 2.0, 5.0)`, whose argument order matches L576–584.
- `L134–151` 5 warm-ups, then 50 synced timings each; prints the mean ms.
- `L153–166` Warms up and times the full `layer2_supervisor` 50 times.

**Issues:**

### 14-12 🟡 Obsolete profiler: the sub-steps it times are not what `layer2_supervisor` runs, and it copies private internals
**Verification:** ✅ Verified. `_compute_chunk_params(2.0, L)` returns (150, 10), so chunk_len = 170 ≤ 256. `layer2_supervisor` therefore takes the fused-kernel branch on a GPU whenever the kernel loads (hierarchical.py L688–708), while L94–132 time the PyTorch-fallback pieces. The script runs at module level with no main guard, "98" is hard-coded at L40 and L136, and the input file path no longer exists.
- Location: [profile_layer2.py:L43–85](../benchmarks/hierarchical/profile_layer2.py#L43), [L154–166](../benchmarks/hierarchical/profile_layer2.py#L154), [L10](../benchmarks/hierarchical/profile_layer2.py#L10), [L40](../benchmarks/hierarchical/profile_layer2.py#L40)
- Evidence: `layer2_supervisor` uses the fused kernel whenever `trend_l1.is_cuda and chunk_len <= 256` (hierarchical.py L688–708). At 2-min cadence `chunk_len = 150 + 2·10 = 170`, so the "Full layer2_supervisor" line times the kernel while the other four lines time the PyTorch fallback. The input file path no longer exists. `print(f"solve_ex shape: [{BC}, 3, 3] -> 98 tiny 3x3 systems")` hard-codes 98. The code runs at module level, with no main guard.
- Why it matters: the output looks like a breakdown of a single code path, but it compares two different implementations, and the 40 copied lines will drift silently from the library.
- Fix: delete the script, or rewrite it with `torch.profiler.profile` around `layer2_supervisor` under both paths (toggled by forcing `_get_hierarchical_kernel` to None). Print `BC` instead of 98.

**Improvements:**
- `torch.profiler` (or `torch.utils.benchmark.Timer`) replaces the hand-rolled warm-up/timing loop in 3 lines.

---

## `benchmarks/hierarchical/run_all.py` — 90 lines — untracked

**Role:** The "Phase 3 reproducibility" orchestrator. It runs six validation scripts as subprocesses with full or `--quick` sample sizes, then `summarize.py`.

**Walkthrough:**
- `L1–6` Docstring: full run, or `--quick` "smoke test (~30s)".
- `L7–15` Imports; `HERE` is the script directory.
- `L18–27` `run(name, args)`: runs `[sys.executable, "-u", HERE/name, *args]` with `check=False`, prints the elapsed time and exit code, and returns `returncode == 0`.
- `L30–53` `main()`: argparse `--quick`. The `sizes` dict gives per-script CLI args: quick = 20/20/60/50/20/50, full = 100/100/200/all/100/500. These match the `add_argument` names in the children (`--n-stars`, `--n-load`, `--limit`).
- `L55–62` The script list: injection_recovery, uncertainty_calibration, variable_star_test, known_planet_recovery, multi_mission_injection, bias_correction.
- `L64–70` Runs each and collects failures.
- `L72–76` Runs `summarize.py`. **Its return value is ignored.**
- `L78–86` Prints the total time, exits 1 if any child failed, and otherwise prints "All scripts completed successfully." and the path to `PHASE-3-SUMMARY.md`.
- `L89–90` main guard.

**Issues:**

### 14-13 🔴 `--quick` smoke test overwrites the canonical (untracked) result JSONs with 20–60-star results
**Verification:** ✅ Verified. The quick sizes at L36–44 go to children that write fixed filenames: injection_recovery.py L259, uncertainty_calibration.py L255, variable_star_test.py L240, known_planet_recovery.py L405, multi_mission_injection.py L318 and bias_correction.py L285. `known_planet_recovery.json` currently holds 82 + 867 = 949 planets. In today's machine state the sector-6 children crash or return early (uncertainty_calibration L183–185, bias_correction L205–206). `multi_mission_injection.py` still runs, though: the Kepler and K2 folders exist under `D:/TorchFlat/data` and it skips the missing TESS folder (L45–47). It would therefore overwrite its JSON with a 20-star Kepler+K2-only result, and G5 would flip to FAIL.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/14-13.py`. (1) `run_all.main()` with `--quick` and `subprocess.run` stubbed sends 20/20/60/50/20/50 to the six children, then runs `summarize.py`. (2) An AST scan shows that every child's `out_path` is a constant `RESULTS_DIR / '<name>.json'` (L259/L255/L240/L405/L318/L285). (3) `multi_mission_injection.py --n-stars 20`, run in-process with output redirected and the detrenders stubbed, writes `multi_mission_injection.json` with `n_stars_per_mission: 20` and missions {tess: None, kepler: 20, k2: 20}; the canonical file has 100/100/100. (4) Run fully as-is in a fresh process on this machine's CPU-only venv, with only `RESULTS_DIR` redirected, the child **exits 0** and writes missions all `None`: the Kepler and K2 "Torch not compiled with CUDA enabled" errors are caught at L302. `summarize`'s G5 then reads FAIL, while `run_all` counts the child as a success. 🔴 is proportionate, because the documented smoke test destroys canonical results.
- Location: [run_all.py:L36–44](../benchmarks/hierarchical/run_all.py#L36), [L66–68](../benchmarks/hierarchical/run_all.py#L66)
- Evidence: `"injection_recovery": ["--n-stars", "20"]` and the others are passed to children that write fixed names: `RESULTS_DIR / "injection_recovery.json"` (injection_recovery.py L259), `"uncertainty_calibration.json"` (L255), `"variable_star_test.json"` (L240), `"known_planet_recovery.json"` (L405), `"multi_mission_injection.json"` (L318), `"bias_correction.json"` (L285). `summarize.py` then regenerates `PHASE-3-SUMMARY.md` from the smoke-test numbers.
- Why it matters: a 30-second smoke test replaces the 100-star, 500-star and 949-planet results, none of which is under version control, and the summary silently reports the smoke-test values. In the current machine state, the TESS children also read the missing Celix folder (14-1), so they crash or write degenerate files.
- Fix: pass `--out-dir` (for example `results/hierarchical/quick/`) to every child in quick mode, or set an env var that the children honour. Refuse to run if the input folders are missing.

### 14-14 🟠 Not a reproducibility harness: incomplete script set, summarize failure ignored, CUDA-only children, missing inputs
**Verification:** ✅ Verified. L76 discards the result of `run("summarize.py", [])`; only child failures decide the exit code (L82–84). `summarize.py` reads `celerite_comparison.json` (Apr 8), `wotan_vs_hierarchical.json` (Apr 13) and `kepler_umi_vs_hier.json` (Apr 14), none of which the six children write. All six children hard-code `torch.device("cuda")`. The spec's G10 ("all results reproducible from a single script", PHASE-3-VALIDATION.md L337) is therefore not met.
- Location: [run_all.py:L55–62](../benchmarks/hierarchical/run_all.py#L55), [L76](../benchmarks/hierarchical/run_all.py#L76), [L85](../benchmarks/hierarchical/run_all.py#L85)
- Evidence: `run("summarize.py", [])` discards the boolean. `summarize.py` also reads `celerite_comparison.json`, `wotan_vs_hierarchical.json` and `kepler_umi_vs_hier.json` (summarize.py L31–35), which none of the six scripts produces. Every child hard-codes `torch.device("cuda")`, while the repo venv is `torch 2.4.1+cpu`. The TESS children read the missing Celix `sector_6` folder.
- Why it matters: "ALL DONE … All scripts completed successfully" can be printed while the summary failed, and while half of the summary comes from JSONs of unknown provenance and date (Apr 8–14). The docstring's "Phase 3 reproducibility" claim does not hold.
- Fix: add the missing producer scripts, `sys.exit(1)` when summarize fails, record the git SHA, the input paths and the env in every JSON, and check that the inputs exist before starting.

---

## `benchmarks/hierarchical/summarize.py` — 781 lines — untracked

**Role:** The Phase-3.7 report generator. **Reads** `results/hierarchical/{injection_recovery, uncertainty_calibration, variable_star_test, known_planet_recovery, multi_mission_injection, celerite_comparison, wotan_vs_hierarchical, kepler_umi_vs_hier, bias_correction}.json`. **Writes** `results/hierarchical/PHASE-3-SUMMARY.md`: section tables, a combined comparison table, and a "Phase 3 exit criteria" gate table with a PASS count.

**Walkthrough:**
- `L1–3` Docstring.
- `L4–10` Imports; `RESULTS_DIR = <repo>/results/hierarchical`.
- `L13–18` `load_json(name)`: returns `None` if the file is missing.
- `L21–22` `find_row(rows, depth)`: the first row with |depth − target| < 1e-9.
- `L25–47` `main()` loads the 9 JSONs. The header stamps `datetime.now()` (L41), so the time is **not** hard-coded, but it hard-codes "Hardware: AMD Radeon RX 9060 XT, ROCm 7.2" and the data description. *(Verification correction: the original text said the time was hard-coded.)*
- `L49–82` §3.1 injection recovery: config line plus a 6-depth table (`n_recoveries`, UMI/H-UMI median error and bias). **T3.1.1** passes if hier ≤ UMI at 0.1 %. **T3.1.5** is labelled "Both >99% recovery @ 5% depth" but tests median error < 1 %.
- `L84–133` §3.2 known planets: config and a subset table (overall, TESS, Kepler, shallow/medium/deep) with win counts. The nested helper `format_subset` (L97–108) formats one row and returns `None` for an empty subset. Its win percentages divide by `agg['n']` with no zero guard. **T3.2.1** tests hier overall median error ≤ UMI; **T3.2.5** tests the shallow subset.
- `L135–175` §3.3 variable stars. The labels "variability < 0.1%" and "> 0.7%" are **hard-coded**; the JSON stores no range. Per-subset tables with `improvement_pct`. **T3.3.5** is the mean improvement across depths, with a "positive at every depth" flag. `len(var_sub)` can be 0, which raises `ZeroDivisionError`.
- `L177–220` §3.4 multi-mission: a per-mission table and a speed line with `hier/umi` labelled "x slower" even when it is below 1 (TESS: 7.18/7.44 prints "(1.0x slower)"). **T3.4.1-3** passes if all 3 mission dicts are truthy.
- `L222–253` §3.5 uncertainty: raw and calibrated coverage table and the factor. **Only T3.5.2** (95 % in [92, 98]) and **T3.5.4** (factor < 2) are evaluated.
- `L255–282` §3.6 bias correction: a UMI/H-UMI stats table and the `tests` dict from the JSON.
- `L284–405` §3.8 celerite. A config line. **Hard-coded prose** describes the vanilla, clipped and ideal variants. There is a table (the local `f` formatter is defined inside the loop) and a speed table relative to UMI. A **hard-coded note** says "celerite-ideal's 2.2 ms/call", "BLS ~30 s/star", "4-5 orders of magnitude". Then hard-coded "Key findings" ("0.1–12% error", "lag by 2-8×", "≲35%") and a hard-coded "Methodological framing for the paper".
- `L407–533` §3.9 wotan, headed "the apples-to-apples test". The config prose hard-codes "An older UMI value of 12.7% … published markdown (15.8%) … fresh UMI value reported here (15.7%)". There is a hard-coded "regime A/B" paragraph. The accuracy table covers depths [0.1, 0.5, 1, 5] %, with the best value per depth in bold. The speed table uses `umi_speed = speed.get("UMI", 4.0)`, a **silent 4.0-ms default**. Then a 0.1 % ranking and a conditional paragraph that inserts JSON numbers into hard-coded claims ("40-100× faster than the wotan methods", "welsch … edges out hierarchical by ~1 percentage point but is 100× slower").
- `L535–621` §3.10 Kepler. Config and a table with the winner by `delta_pct` (±0.05 tie band), where `n = min(n_umi, n_hier)` is shown although the medians are unpaired. A speed table. A `.format()` note that hard-codes the UMI-batched inflation story. **A hard-coded "Key takeaway: … (0.05% depth: 14.8% vs 16.9% …) … ~5× lower per-point noise"**.
- `L623–732` §3.7 final comparison table (placed after §3.10). A **hard-coded row** "Speed (ms/star, TESS B=50, batched) | 2.78 | 6.01". Then JSON-driven rows (celerite speed and errors, variable-star 0.1 %/1 %, known planets, CI coverage, calibration factor, bias). Four **hard-coded capability rows** follow; "Missions supported: UMI = TESS, Kepler" omits the K2 results that the multi-mission JSON contains for UMI.
- `L734–773` Gate table: G2 (inj 0.1 %), G3 (planets, labelled "hier >= UMI" but testing error ≤), G4 (mean variable improvement > 0), G5, G6 (95 % coverage), G7 (|bias| < 200 ppm), and **G8 "Comparison table complete" appended unconditionally as PASS**. Then "Total: n_pass/len(rows)".
- `L775–777` Writes the MD (UTF-8) and prints the line count and gates.
- `L780–781` main guard.

**Simulated regeneration (logic executed with output redirected to the scratchpad; repo untouched):** "Wrote … (281 lines, 7/7 gates pass)". Variable-star table: 0.1 % UMI 58.1 %, **H-UMI 59.7 %, −2.8 %**. "T3.3.5 … **+19.0%** … (positive at every depth: **no**)". The §3.9 paragraph gives "9.1% vs 15.7%". §3.10 still prints "Key takeaway: … 14.8% vs 16.9%" under a table showing 11.4 % vs 16.9 %.

**Issues:**

### 14-15 🟠 Generated report embeds hard-coded numbers and conclusions that contradict the JSON-driven tables beside them
**Verification:** ✅ Verified. Regenerating into the scratchpad prints "0.05% depth: 14.8% vs 16.9%" under a table row that says 16.9 % vs 11.4 % (`kepler_umi_vs_hier.json`, 2026-04-14). The same JSON's speeds do not support "40-100× faster than the wotan methods" or "100× slower". Single-star H-UMI takes 13.3 ms against 253 ms for biweight and 420 ms for welsch (19–32×); batched H-UMI takes 5.37 ms (47–78×). The celerite prose (2.2 ms/call, 0.1–12 %) still matches `celerite_comparison.json`, so that part is a staleness risk, not a current contradiction.
- Location: [summarize.py:L610–617](../benchmarks/hierarchical/summarize.py#L610), [L636](../benchmarks/hierarchical/summarize.py#L636), [L519–529](../benchmarks/hierarchical/summarize.py#L519), [L353–401](../benchmarks/hierarchical/summarize.py#L353), [L417–427](../benchmarks/hierarchical/summarize.py#L417), [L148–149](../benchmarks/hierarchical/summarize.py#L148)
- Evidence: `"shallowest regime (0.05% depth: 14.8% vs 16.9%, a 12% relative improvement)"`, while `kepler_umi_vs_hier.json` now has `umi 16.9, hier 11.4`. `"| Speed (ms/star, TESS B=50, batched) | 2.78 | 6.01 | … | Phase 2 |"`. `"**40-100× faster than the wotan methods**"`, `"~5× lower per-point noise"`, `"celerite-ideal's 2.2 ms/call"`, `"(0.1–12% error)"`, `"the fresh UMI value reported here (15.7%)"`, and `("Quiet stars (variability < 0.1%)", …), ("Variable stars (variability > 0.7%)", …)`.
- Why it matters: the script presents itself as a generator, but about a third of its output is frozen narrative that goes stale whenever an input changes, as the Kepler takeaway already has. Readers cannot tell computed from asserted numbers.
- Fix: compute every number from the JSON (for example the relative improvement from `kepler["summary"][0]`, and speed ratios from `wotan["speed_ms_per_star"]`). Move interpretive prose to a hand-written doc that cites the generated tables. Have `variable_star_test.py` store the actual var_amp ranges and print those.

### 14-16 🟠 The on-disk `PHASE-3-SUMMARY.md` was not produced by this script and disagrees with the current JSONs; regenerating flips headline claims
**Verification:** ✅ Verified. The on-disk MD (mtime 2026-04-09 14:21) contains several things the code never emits: `Generated: 2026-04-09T02:00:00`, a "v2 update" block, §3.11, and gate annotations such as `**PASS** (17.5% vs 25.4%, -7.9 pts)`. The code stamps `datetime.now()`, so a round 02:00:00 points to a hand edit. The MD also disagrees with the JSONs: variable-star 0.1 % H-UMI 48.4 % / "YES" vs 59.7 % / "no", injection 0.1 % 17.5 % vs 11.5 %, and wotan H-UMI 12.0 % vs 9.1 %. My scratchpad regeneration gives 281 lines, 7/7 gates, and "+19.0% … positive at every depth: no". The repo file was untouched (mtime unchanged).
- Location: [summarize.py:L775–777](../benchmarks/hierarchical/summarize.py#L775), [L168–172](../benchmarks/hierarchical/summarize.py#L168)
- Evidence: the MD has `Generated: 2026-04-09T02:00:00`, a "v2 update" block, a §3.11 and gate annotations such as `**PASS** (17.5% vs 25.4%, -7.9 pts)`, none of which this code emits. It shows variable-star 0.1 % "Hier **48.4%** … +16.7%" and "positive at every depth: YES". `variable_star_test.json` (2026-04-13) has 59.7 % (−2.8 %), and the simulated regeneration prints "positive at every depth: **no**". It shows injection 0.1 % hier 17.5 %, while `injection_recovery.json` (2026-04-14) has 11.5 %. It shows TESS wotan-comparison hier 12.0 %, while the JSON has 9.1 %.
- Why it matters: the shipped summary is neither reproducible nor current. Running `run_all.py` or `summarize.py` silently discards the hand edits and reverses a documented conclusion (G4 still passes, because it tests the mean).
- Fix: never hand-edit generated files. Put commentary in a separate MD. Regenerate now and review the diffs in the variable-star and injection sections; the H-UMI variable-star result at 0.1 % got worse between the Apr-9 and Apr-13 runs.

### 14-17 🟠 Gate logic cherry-picks passing criteria, mislabels tests, and counts an unconditional PASS
**Verification:** ✅ Verified, and the audit understates it. §3.5 evaluates only T3.5.2 and T3.5.4 (L246–250). Spec tests T3.5.1, T3.5.3 and T3.5.5 (PHASE-3-VALIDATION.md L245–249) fail on the JSON: 91.3 %, 95.5 %, and a calibrated 68 % of 92.0 %. The spec's own gate table (L326–337) makes it worse:
- It defines **G4 as "residual variability RMS reduced by > 30 % vs UMI" (T3.3.3)**. The JSON shows H-UMI's RMS is 17 % *higher* on both subsets, so the spec's G4 fails, while the code's G4 (mean depth-error improvement > 0) passes.
- **G1** (all T3 tests pass), **G9** (no regressions) and **G10** (single-script reproducibility) are left out of the code. G9 would fail on the RMS regression and on the variable-star 0.1 % regression.
- Spec T3.1.5, T3.2.1 and G3 are recovery *rates*, but the code tests median depth error.
- Location: [summarize.py:L243–250](../benchmarks/hierarchical/summarize.py#L243), [L77–79](../benchmarks/hierarchical/summarize.py#L77), [L750](../benchmarks/hierarchical/summarize.py#L750), [L752–754](../benchmarks/hierarchical/summarize.py#L752), [L765](../benchmarks/hierarchical/summarize.py#L765)
- Evidence: §3.5 evaluates only T3.5.2 and T3.5.4. The spec (`docs/phases/PHASE-3-VALIDATION.md` L245–252) also defines T3.5.1 (68 % coverage in [63, 73]), T3.5.3 (99 % in [97, 100]) and T3.5.5 (all levels pass after calibration). The JSON gives 91.3 %, 95.5 % and a calibrated 68 % of 92.0 %, so **all three would FAIL**. `t315` is labelled "Both >99% recovery @ 5% depth" but computes `umi_median_error_pct < 1.0 and hier… < 1.0`. G3 is labelled "hier >= UMI" but tests `hier_err <= umi_err`. G4 is `avg_imp > 0` although the 0.1 % variable-star depth regresses. `rows.append(("G8", "Comparison table complete", "PASS"))` has no condition.
- Why it matters: "7/7 gates passing" is the headline of the Phase-3 report, but it comes from choosing the passing subset of the spec and adding a free PASS.
- Fix: implement every spec gate (T3.5.1–T3.5.5, per-depth G4), label each by what it computes, and drop G8 or tie it to a real completeness check (all 9 JSONs present and dated after the last library change).

### 14-18 🟡 Fragile edge cases and cosmetic defects
**Verification:** ✅ Verified, with one correction.
- L166 and L753 divide by `len(var_sub)`.
- L479 uses `speed.get("UMI", 4.0)`.
- L210 prints "(1.0x slower)" for TESS, where H-UMI is actually faster (7.18/7.44 = 0.97; confirmed in the regeneration).
- L731 lists UMI missions without K2, although `multi_mission_injection.json` has UMI K2 rows.
- §3.7 is emitted after §3.10, and `f` is defined at both L323 and L658.

Correction: a zero-star run cannot trigger the ZeroDivisionError (fixed in the Evidence).
- Location: [summarize.py:L166](../benchmarks/hierarchical/summarize.py#L166), [L753](../benchmarks/hierarchical/summarize.py#L753), [L479](../benchmarks/hierarchical/summarize.py#L479), [L207–211](../benchmarks/hierarchical/summarize.py#L207), [L731](../benchmarks/hierarchical/summarize.py#L731), [L43](../benchmarks/hierarchical/summarize.py#L43)
- Evidence: `avg_imp = sum(...) / len(var_sub)` raises `ZeroDivisionError` if the depth summary is empty. That needs every detrend in the variable subset to raise inside the try at variable_star_test.py L147–151. A zero-star run does not produce it: it crashes at variable_star_test.py L217 before writing anything. *(Verification correction: the original text said a zero-star run produces an empty summary.)* `umi_speed = speed.get("UMI", 4.0)` silently invents 4.0 ms. `f"({m['hier_median_ms']/m['umi_median_ms']:.1f}x slower)"` prints "1.0x slower" when H-UMI is faster. `"| Missions supported | TESS, Kepler | TESS, Kepler, K2 |…"`. The hardware string is hard-coded. §3.7 is emitted after §3.10. The formatter `f` is redefined inside two loops.
- Fix: guard the empty cases, drop the magic default, print "×" ratios with a faster/slower word chosen by the sign, derive the missions from `multi["missions"]`, and emit the sections in numeric order.

### 14-19 🟡 "Apples-to-apples" heading for a comparison whose wotan numbers come from a different, historical run
**Verification:** ✅ Verified. The L410 heading and the L420–426 prose are as quoted. The wotan, savgol, median and lowess numbers are copied from `method_comparison_1k.json`, while UMI and H-UMI were recomputed.
- Location: [summarize.py:L410](../benchmarks/hierarchical/summarize.py#L410), [L417–427](../benchmarks/hierarchical/summarize.py#L417)
- Evidence: `"## 3.9 Wotan Comparison (the apples-to-apples test)"`, immediately followed by `"wotan/savgol/median/lowess numbers are from the historical UMI paper validation in method_comparison_1k.json"` and an unresolved UMI discrepancy between 12.7 % and 15.8 %.
- Why it matters: the UMI and H-UMI numbers are fresh, while the wotan numbers come from another script, another date and possibly another star selection. That is not apples-to-apples, and the unexplained UMI discrepancy shows the two runs are not interchangeable.
- Fix: re-run wotan in the same script on the same injections (as `bench_all_methods.py` does), or retitle the section and put the provenance in the table caption.

**Improvements:**
- Most of the 781 lines are string concatenation. A small `table(rows, cols)` helper plus a Jinja-free f-string template per section would cut it roughly in half. Better still, emit one tidy CSV and let a notebook or MD render it.
- Print each input JSON's `date` in the report so staleness is visible.

**Paper / referee relevance:**
- The paper is to stay UMI-only, but several UMI-relevant numbers here (UMI 15.7 % at 0.1 % on 1000 TESS stars, the 12.7 % vs 15.8 % discrepancy with `method_comparison_1k.json`) bear on the paper's Table/Fig. 2 provenance (batch 07/08). The unresolved UMI discrepancy should be settled before revision.

---

## `benchmarks/hierarchical/uncertainty_calibration.py` — 266 lines — untracked

**Role:** Phase 3.5. It is meant to test whether H-UMI's per-point uncertainty gives calibrated 68/95/99 % intervals, and to fit a scalar calibration factor. Output: `results/hierarchical/uncertainty_calibration.json`.

**Walkthrough:**
- `L1–23` Docstring. Steps 1–7, then a "simpler reference" paragraph saying the true trend "should be ~1.0 everywhere". That contradicts the code: `trend` is in flux units (e⁻/s).
- `L24–37` Imports; `scipy.stats` as `sps`.
- `L40–43` `device = cuda`, Celix `sector_6` `DATA_DIR`, `RESULTS_DIR` created at import.
- `L46–62` `load_stars(n)`: the first n sorted files with more than 1000 valid points (`QUALITY & 3455`, finite); returns `(t, f, stem)`.
- `L65–73` `detrend_with_uncertainty`: `hierarchical_detrend` with library defaults (0.65 d, cval 3, auto cadence). Returns numpy `det`, `trend`, `unc`.
- `L76–87` `coverage_at_level`: z = Φ⁻¹((1+c)/2); the fraction with `|est − true| ≤ z·unc`.
- `L90–105` `find_calibration_factor`: 40-step bisection on [0.1, 50]. Returns an endpoint silently if the target is outside the bracket.
- `L108–178` `run()`. `rng(seed)`. For each star it draws P ∈ U[2, 8] d, T ∈ U[2, 5] h and depth = 10^U[−3.5, −2.5] (316–3162 ppm), and injects a box with t₀ = the first cadence. It runs H-UMI twice: on the **uninjected** flux (`trend_ref`) and on the injected flux (`trend_inj`, `unc_inj`). `ok = ~in_tr & finite & unc > 0` must have at least 100 points. `residual = trend_inj − trend_ref`. It stores the residuals and uncertainties, plus per star `variability_amp` (raw IQR/median), `median_uncertainty` (flux units) and `n_points`.
- `L180–189` Concatenates all points; `true_values = 0`.
- `L191–220` Raw coverage at 0.68/0.95/0.99, the 95 % factor, and the coverage after calibration.
- `L222–235` Variability-vs-uncertainty. `order_v` and `order_u` are computed and **unused**; the comment says "Spearman" but the code computes a log-log Pearson `r`, which is **printed only**.
- `L237–258` Saves config, raw/calibrated coverage (string keys "68", "95", "99"), `calibration_factor_95` and `per_star`.
- `L261–266` argparse `--n-stars 50`, `--seed 42`.

**Output (`uncertainty_calibration.json`, 2026-04-08T09:01:59):** 100 stars, 1,409,313 points. Raw coverage 68 %→**91.3 %**, 95 %→94.2 %, 99 %→**95.5 %**. Factor 1.184. Calibrated: 92.0 / 95.0 / 96.1 %. Per-star median uncertainty is ≈ 1.04 (flux units). Log-log r(var, unc) recomputed from `per_star` = **−0.23**.

**Issues:**

### 14-20 🔴 The "calibration" test compares the wrong quantities: a trend perturbation against per-point flux scatter, with a non-truth reference
**Verification:** ✅ Verified. L142–143 run H-UMI on the uninjected and the injected flux, L156 takes `trend_inj − trend_ref`, and L189 sets `true_values = 0`. There is also a further reason the coverage is not a calibration. Layers 1 and 2 and the informed pass are local (W = 469, 150-point chunks). Out-of-transit cadences more than about W/2 from any in-transit point therefore get the same trend in both runs, unless a global step (rotation fit, cascade gate) flips. Their residual is ≈ 0, so they are covered at every CI level. The 91–96 % coverages largely measure the fraction of cadences outside the transit's influence zone. Point (b) holds for the current code (hierarchical.py L362–382). Whether the Apr-8 JSON used the older standard-error definition cannot be settled, because `hierarchical.py` is untracked.
**Independent recheck (2nd pass):** ✅ Reproduced (the mechanism; the stored 91.3/94.2/95.5 % cannot be re-derived because sector 6 is gone) — `audit/_recheck/14-20.py` (logs `14-20.log` and `14-20_partB.log`). Part A runs the script's own `detrend_with_uncertainty`, `coverage_at_level` and `find_calibration_factor` (device set to cpu, seed-42 draws) on 4 sector-1 stars cut to their first 3000 cadences. On 71–84 % of out-of-transit cadences `trend_inj − trend_ref` is exactly 0, and max |res|/unc ≤ 0.82, so coverage is 100/100/100 % and the 95 % bisection silently clamps to the 0.1 end of its bracket. Part B uses synthetic data with a known continuum and σ = 1 (flat, 10-d or 1.7-d sinusoid). The H-UMI trend sits +0.67–0.70σ above the truth; its random part is only 0.15–0.34σ, and median unc is 0.77–0.79σ. Coverage of the TRUE continuum is 73.6/100/100 % (flat). So the shared offset that the self-reference cancels is large, and unc tracks per-point scatter rather than the trend's random error. One nuance: unc is not "much larger" than the trend's *total* error against the truth (rms 0.68σ vs 0.77σ), only larger than its random part.
- Location: [uncertainty_calibration.py:L142–157](../benchmarks/hierarchical/uncertainty_calibration.py#L142), [L189](../benchmarks/hierarchical/uncertainty_calibration.py#L189), [L202](../benchmarks/hierarchical/uncertainty_calibration.py#L202)
- Evidence: `_, trend_ref, _ = detrend_with_uncertainty(t_v, f_v)` / `det_inj, trend_inj, unc_inj = detrend_with_uncertainty(t_v, f_inj)` / `residual = trend_inj[ok] - trend_ref[ok]`. The library defines the returned uncertainty as "the scatter of the flux around the trend at this point … you want the predictive scatter of individual flux points, not the precision of their average" (hierarchical.py L362–382).
- Why it matters: (a) `trend_ref` is H-UMI's own estimate on the uninjected data, not the true continuum, so any error shared by both runs (bias, the −0.6σ offset of 03-3, over- or under-fitting) cancels by construction. (b) `unc` is the scatter of a single flux point, which is much larger than the error of a trend averaged over W = 469 points, so the interval is far too wide for most points. (c) Where the two runs diverge (near the injected transit, or where a cascade or rotation gate flips) the residual is large. The result is a two-population mixture: 91 % of points are covered at the "68 %" level but only 95.5 % at the "99 %" level. No Gaussian interval is being tested, and a single factor (1.184) cannot calibrate it. The bootstrap test in `HUMI-VALIDATION.md` §12 found σ_emp/σ_pred ≈ 1.8–2.1×, which contradicts this "1.184, PASS". The JSON also predates the Tier-4c uncertainty redefinition described at hierarchical.py L368–381, so it may not even describe the current output.
- Fix: to calibrate the *flux* uncertainty, test `(flux − trend)/unc` on out-of-transit points of real data: its distribution should be N(0, 1), so check the coverage of |z| < 1, 1.96 and 2.58. To calibrate the *trend* uncertainty, inject into a known smooth continuum (synthetic, or a GP draw) and compare `trend − truth` with a trend standard error. Either way, report the coverage at all three levels and stop treating 94.2 % as a pass. Remove G6/T3.5 from the gate table until then.

### 14-21 🟠 Only out-of-transit points are evaluated, which is where calibration matters least
**Verification:** ✅ Verified. L150 has `ok = ~in_tr & …`, while spec PHASE-3-VALIDATION.md L206 says "At each transit point". Docstring step 5 (L14) excludes in-transit points on purpose, which contradicts the spec the script claims to implement.
- Location: [uncertainty_calibration.py:L150](../benchmarks/hierarchical/uncertainty_calibration.py#L150)
- Evidence: `ok = ~in_tr & np.isfinite(trend_inj) & ...`. The spec (PHASE-3-VALIDATION.md L206) says "At each transit point: is the true trend within the reported confidence interval?"
- Why it matters: depth errors come from the trend under the transit. The point of the injection is to learn whether H-UMI's uncertainty covers the trend error there, and the script throws those points away.
- Fix: evaluate in-transit points against the uninjected-trend reference (or a truth reference, per 14-20), and report in-transit and out-of-transit coverage separately.

### 14-22 🟡 Unit mismatch in the variability-uncertainty check; dead code; misleading comments; silent bracket clamp
**Verification:** ✅ Verified.
- `variability_amp` is a fraction, while `median_uncertainty` is in e⁻/s. Recomputed from `per_star`, the log-log r is −0.232 (median uncertainty 1.04 e⁻/s).
- `order_v` and `order_u` are assigned but never read (AST check).
- The "Spearman" comment sits above a Pearson on logs, and `r` is not saved in the JSON.
- The bisection at L97–105 has no bound check.
- Location: [uncertainty_calibration.py:L164–171](../benchmarks/hierarchical/uncertainty_calibration.py#L164), [L226–235](../benchmarks/hierarchical/uncertainty_calibration.py#L226), [L97–105](../benchmarks/hierarchical/uncertainty_calibration.py#L97), [L18–20](../benchmarks/hierarchical/uncertainty_calibration.py#L18)
- Evidence: `"variability_amp"` is a fraction (IQR/median), while `"median_uncertainty": float(np.median(unc))` is in e⁻/s. Recomputed from the JSON, log-log r = −0.23: brighter stars have larger absolute σ and smaller fractional IQR. `order_v = np.argsort(var_amps)` and `order_u` are unused, and `# Spearman rank correlation` sits above a Pearson computation. `r` is never saved. `lo, hi = 0.1, 50.0` returns an endpoint without a warning.
- Fix: divide `unc` by the star's median flux, use `scipy.stats.spearmanr`, save `r`, and raise if the bisection hits a bound. Correct the docstring.

**Improvements:**
- 14-20's first fix (pull statistics of `(f − trend)/σ`) needs only one H-UMI call per star, halving the runtime and removing the injection entirely.

**Paper / referee relevance:**
- R9/R17 ask about zero-mean, unit-variance detection statistics. This script cannot answer them because it tests neither the offset nor the variance of `(f − trend)/σ`. The 14-20 fix gives exactly the unit-variance check the referee asks for.

---

## `benchmarks/hierarchical/variable_star_test.py` — 252 lines — untracked

**Role:** Phase 3.3. It ranks the first 200 valid TESS sector-6 stars by raw-flux IQR/median, splits them into quiet (bottom 25 %) and variable (top 25 %) subsets, and compares UMI and H-UMI injection recovery at 4 depths, plus the un-injected residual RMS. Output: `results/hierarchical/variable_star_test.json`.

**Walkthrough:**
- `L1–10` Docstring: the hypothesis that H-UMI beats UMI on variable stars without regressing on quiet ones.
- `L12–25` Imports: `hierarchical_detrend`, `umi_detrend`.
- `L28–31` `device = cuda`, Celix `sector_6`, `RESULTS_DIR`.
- `L34–63` `load_stars_with_variability(n_load)`: sorted files, more than 1000 valid points (`QUALITY & 3455`, finite), `med > 0`. `var_amp = (P75 − P25)/median` of the **raw PDCSAP** flux. Stores name, time, flux and var_amp.
- `L66–73` `umi_detrend_one`: `umi_detrend(..., asymmetry=2.0)`, i.e. library defaults 0.5 d, cval 5, NaN edges.
- `L76–83` `hier_detrend_one`: `hierarchical_detrend` defaults (0.65 d, cval 3, auto cadence, partial-window edges).
- `L86–94` `measure_recovered_depth`: `median(out) − median(in)` with at least 100 finite points, 3 in and 50 out. Unlike the other scripts, there is **no `rec > 0` filter**.
- `L97–102` `measure_residual_rms` is **never called**; the RMS is computed inline instead.
- `L105–201` `run_subset(label, stars, depths, rng)`. It prints the var_amp range. For each star it draws P ∈ U[2, 8] d and T ∈ U[2, 5] h, skipping if P > 0.8·span (never true for sector 6). It detrends the un-injected flux with both methods and computes `RMS = sqrt(nanmean((det − 1)²))` over all finite points; UMI loses its NaN edges, H-UMI keeps its edges. For each depth it injects a box with t₀ = the first cadence, runs both methods, and records `|rec − d|/d·100` when both are finite (a paired design). The summary per depth gives the median errors, `improvement = (umi − hier)/umi·100` and the winner. The RMS summary gives the median RMS per method and `rms_reduction_pct`.
- `L204–243` `run(n_load, seed)`: loads, sorts by var_amp, takes quiet = `[:n//4]` and variable = `[3n//4:]`. It prints the ranges, which crashes with `IndexError` on an empty list (L217). One shared `rng`. Depths `[1e-3, 2e-3, 5e-3, 1e-2]`. Saves config, the quiet results and the variable results. Per-star var_amp and per-injection records are **not saved**.
- `L246–252` argparse `--n-load 200`, `--seed 42`.

**Output (`variable_star_test.json`, 2026-04-13T19:27:48):** 200 loaded, 50 + 50. Quiet UMI/H-UMI: 0.1 % 7.11/4.96 (+30.1 %), 0.2 % 2.31/2.08, 0.5 % 0.93/0.85, 1 % 0.46/0.43. Variable: 0.1 % **58.07/59.68 (−2.8 %)**, 0.2 % 38.24/34.64, 0.5 % 29.32/20.19, 1 % 25.16/15.53. Residual RMS: quiet UMI 510 ppm vs H-UMI **597 ppm (−17.0 %)**; variable 11,161 vs **12,986 ppm (−16.4 %)**.

**Issues:**

### 14-23 🟠 "Variability" is raw-flux IQR, which mostly ranks photometric noise (magnitude), not stellar variability
**Verification:** ✅ Verified. L54 computes IQR/median of the raw PDCSAP flux. In the JSON the post-detrend residual RMS is 11,161 ppm (UMI) for "variable" and 510 ppm for "quiet", i.e. dominated by point-to-point scatter. HUMI-VALIDATION §5 itself notes that the cascade gate skips these stars because their residual scatter exceeds 0.5 %. Caveat: some of the high-RMS set could be short-period pulsators or eclipsing binaries whose dips survive detrending. "Mostly faint" is therefore the likely reading but is unproven, and storing Tmag or CDPP would settle it.
- Location: [variable_star_test.py:L54](../benchmarks/hierarchical/variable_star_test.py#L54), [L211–214](../benchmarks/hierarchical/variable_star_test.py#L211)
- Evidence: `iqr_frac = (np.percentile(f_v, 75) - np.percentile(f_v, 25)) / med`. For white noise, IQR = 1.349σ. The "variable" subset's residual RMS *after detrending* is 11,161 ppm (UMI) against 510 ppm for "quiet". Detrending removes slow variability, so a 1.1 % post-detrend RMS means large point-to-point noise: faint stars. Even a 0.5 % transit then gives 20–29 % median error.
- Why it matters: every "variable star" conclusion here (and in `window_variable_regression`, `varstar_layer3_*`, and summarize §3.3/G4) is really a faint-vs-bright comparison. It says nothing about the physical regime the paper's §4.1 discusses (the −7240 ppm bias for stars with > 1 % intrinsic variability), and it does not separate noise from variability (R7/R11).
- Fix: measure variability on a binned light curve (for example the 5–95 % range of 6-h-binned flux, similar to Basri et al.'s R_var) and measure noise separately (the 1.48·MAD of point-to-point differences / √2, or CDPP). Stratify on both, and record Tmag.

### 14-24 🟠 UMI and H-UMI differ in window, cval and edge policy, and every injection puts a transit on the edge
**Verification:** ✅ Verified. `umi_detrend` defaults to 0.5 d / cval 5.0 (umi.py L35–37), and `hierarchical_detrend` to 0.65 d / cval 3.0 (hierarchical.py L1681–1684). L138 computes `phase = ((t_v - t_v[0]) % period)`. UMI's W = 361 at 2 min leaves 180 NaN cadences at each edge. The `window_variable_regression.json` figures (7.76 → 5.44) are confirmed.
- Location: [variable_star_test.py:L72](../benchmarks/hierarchical/variable_star_test.py#L72), [L82](../benchmarks/hierarchical/variable_star_test.py#L82), [L138](../benchmarks/hierarchical/variable_star_test.py#L138)
- Evidence: `umi_detrend(ft, tt, vt, st, asymmetry=2.0)` uses window 0.5 d and cval 5.0 (umi.py L35–37). `hierarchical_detrend(ft, tt, vt, st)` uses 0.65 d and cval 3.0 (hierarchical.py L1681–1684). `phase = ((t_v - t_v[0]) % period) / period` centres a transit on cadence 0, where UMI outputs NaN for W/2 = 180 cadences and H-UMI uses partial windows.
- Why it matters: the reported "hierarchy" gain mixes in window length and cval. `window_variable_regression.json` shows that the window alone moves H-UMI's quiet 0.1 % error from 7.76 % (0.5 d) to 5.44 % (0.65 d), about the same as the whole UMI→H-UMI gap here (7.11→4.96), although that run used an older cval. The two methods are also scored on different in-transit point sets.
- Fix: add a UMI arm at 0.65 d and cval 3 (or an H-UMI arm at 0.5 d and cval 5), draw the epoch uniformly within [t₀, t₀ + P), and score both methods on the intersection of finite points.

### 14-25 🟠 H-UMI's residual-RMS regression (+17 % on both subsets) is computed but never reported, and it is measured about 1.0 over unequal point sets
**Verification:** ✅ Verified. The JSON has `rms_reduction_pct` −16.98 (quiet) and −16.35 (variable). `summarize.py` never reads `rms_summary` (grep), and neither PHASE-3-SUMMARY nor HUMI-VALIDATION §5 reports the RMS. L131–132 take `nanmean((det − 1)²)`, each over that method's own finite set. H-UMI's partial-window edges may explain part of the gap, which is one more reason to compare on the common point set.
- Location: [variable_star_test.py:L131–135](../benchmarks/hierarchical/variable_star_test.py#L131), [L186–199](../benchmarks/hierarchical/variable_star_test.py#L186)
- Evidence: the JSON has `"quiet" … "umi_rms": 0.000510, "hier_rms": 0.000597, "rms_reduction_pct": -16.98` and `"variable" … -16.35`. `summarize.py` never reads `rms_summary`. `np.nanmean((det - 1.0)**2)` includes any baseline offset (R9/R17) and excludes UMI's NaN edges while including H-UMI's edge estimates.
- Why it matters: a 17 % higher out-of-transit RMS directly lowers detection S/N, which is exactly R1/R2's concern. It is hidden from the Phase-3 summary, which reports only depth-error "improvements".
- Fix: report the RMS (and CDPP at 1 h) for both methods on the common finite point set, about each light curve's own median. Surface it in `summarize.py`.

### 14-26 🟡 Per-star data not persisted; TESS only; dead helper
**Verification:** ✅ Verified. The config at L230–236 stores only counts, depths and the seed. The per-injection dicts built at L158–163, which include `star` and `var_amp`, are discarded after aggregation. `measure_residual_rms` is never called, and L217 indexes `quiet[0]`. HUMI-VALIDATION §5 quotes "variability 0.7-25%" from console output, which no artefact backs.
- Location: [variable_star_test.py:L227–239](../benchmarks/hierarchical/variable_star_test.py#L227), [L97–102](../benchmarks/hierarchical/variable_star_test.py#L97), [L217](../benchmarks/hierarchical/variable_star_test.py#L217)
- Evidence: the JSON `config` stores only counts, depths and the seed; `var_amp` values, subset ranges and per-injection errors are dropped. `measure_residual_rms` is never called. `quiet[0]['var_amp']` raises `IndexError` when no stars load.
- Why it matters: R14 ("fraction of Kepler targets with > 1 % variability") cannot be answered from this output, and the summary's hard-coded "< 0.1 % / > 0.7 %" labels cannot be checked.
- Fix: save a per-star table (name, var_amp, noise, Tmag, subset) and the per-injection records. Delete the dead helper. Fail early with a clear message when the input folder is missing.

**Improvements:**
- Reuse one loader and one pair of `*_detrend_one` helpers across the 6 scripts that copy them (see Cross-file).

**Paper / referee relevance:**
- R14: this script cannot answer it (TESS, noise-dominated IQR, nothing persisted). A proxy exists: from `uncertainty_calibration.json`'s `per_star`, 15/100 of the first 100 TIC-sorted sector-6 2-min targets have raw IQR/median > 1 %, and 20/100 have > 0.7 %. That is TESS, noise-inflated, and not a random sample. For the paper, compute R_var (or the 5–95 % range of binned flux) on the Kepler LC sample actually used (`data/kepler`) and quote that fraction.
- R7/R11: the quiet/variable split is effectively a magnitude split (14-23), which supports the referee's call for magnitude-stratified metrics.
- R9/R17: RMS about 1.0 mixes offset and scatter (14-25).
- R10: TESS SPOC 2-min PDCSAP, sector 6.

---

## `benchmarks/hierarchical/variant_sweep.py` — 315 lines — untracked

**Role:** A "detection-agnostic" sweep of 9 H-UMI parameter variants (asymmetry, cval, window, n_iter, flag σ) on the same 100 stars and injections as `bottleneck_decomposition.py`, with a comparison against oracle-mask and celerite-ideal "ceilings". Output: `results/hierarchical/variant_sweep.json`.

**Walkthrough:**
- `L1–32` Docstring. Goal and "honest prior". The headroom numbers from bottleneck_decomposition are 0.05 %: 14.3 vs 26.4; 0.1 %: 7.5 vs 19.9; 0.2 %: 4.0 vs 9.7. The variant table V0–V8 lists **V0 = asym 2, cval 5, W 0.5 d**, the library defaults at the time.
- `L33–45` Imports.
- `L48–56` `device = cuda`, Celix `DATA_DIR`, `HIER_DIR`, `N_STARS = 100`, `DEPTHS` (6, from 0.05 % to 5 %), `SEED = 42`.
- `L59–66` `Variant` dataclass with defaults asym 2.0, **cval 5.0**, window 0.5, n_iter 5, flag 3.0.
- `L69–79` The 9 variants.
- `L82–106` `load_stars`. Like bottleneck and celerite, it additionally requires finite `PDCSAP_FLUX_ERR > 0`, so the star set can differ from the non-ERR loaders. `ferr` is loaded and unused.
- `L109–115` `measure_recovered_depth` (same as the others).
- `L118–133` `hier_with_variant`: `hierarchical_detrend(cadence_minutes=2.0, window, n_iter, cval, asymmetry, flag)`.
- `L136–196` `run()`. It pre-draws (P, T) per star from `rng(42)` in the same order as bottleneck, including stars that are later skipped, so the geometry matches. For each variant, star and depth it injects a box with t₀ = the first cadence, detrends, and **catches exceptions silently** (`except Exception as e:` with `e` unused). It keeps `rec > 0`, prints progress, and times each variant.
- `L198–236` Summary: the median error per depth if n ≥ 10, `n_by_depth`, params.
- `L238–254` Improvement against V0 in points.
- `L256–296` Loads `bottleneck_decomposition.json` (`B_oracle_mask_err_pct`) and `celerite_comparison.json` (`cel_ideal_median_err_pct`) as "ceilings", keyed by float depth. Prints the best variant per depth. The nested `fmt_cell` (L271–272) formats a value or prints "-".
- `L298–311` Saves the JSON (`variants`, `ceilings` as string keys).
- `L314–315` main guard.

**Output (`variant_sweep.json`, 2026-04-08T11:33:15):** V0 26.44/19.91/9.73/2.76/1.38/0.29 %. V4 (W 0.7 d) is best at all six depths, 0.05–5 % (21.62/14.37/7.20/2.66/1.22/0.24). V1/V2/V8 (asym 4/8) regress at ≥ 0.2 %. V6 (asym 4 + cval 3) is slightly better at 0.2 % (9.59 vs 9.73) and regresses at ≥ 0.5 %. *(Verification correction: the original text said "best at 0.05–1 %" and grouped V6 with the ≥ 0.2 % regressions.)* V7 (flag 2σ) is at the noise level (19.79 at 0.1 %). n ranges from 85 to 100.

**Issues:**

### 14-27 🟡 Baseline and conclusions are stale: V0 is not today's default, yet the library docstring still cites this sweep
**Verification:** ✅ Verified (severity adjusted: was 🟠). V0 uses cval 5 / 0.5 d (L20, L63–64), and hierarchical.py L1722–1727 still cites this sweep for flag σ = 3.0. But the claim that the flag-σ result was never re-checked at the shipped defaults is overstated. `param_sweep.json` (0.65 d, cval 3, batch mode) did re-check flag σ and agrees within noise: at a2/c3 and 0.1 % depth, f2.5 gives 8.32 %, f3 8.56 % and f4 8.58 %. What remains is a stale docstring citation, which is a documentation-level issue.
- Location: [variant_sweep.py:L20](../benchmarks/hierarchical/variant_sweep.py#L20), [L62–66](../benchmarks/hierarchical/variant_sweep.py#L62)
- Evidence: `V0  baseline  asym=2  cval=5  W=0.5d` and `cval: float = 5.0`, `window_length_days: float = 0.5`. The library now defaults to `window_length_days: float = 0.65`, `cval: float = 3.0` (hierarchical.py L1681–1684). hierarchical.py L1722–1727 says flag σ = 3.0 is justified because the "sweep at `benchmarks/hierarchical/variant_sweep.py` showed no measurable benefit from lowering past 3.0".
- Why it matters: the flag-σ and asymmetry conclusions were reached at cval 5 / 0.5 d and were never re-checked at the shipped cval 3 / 0.65 d. (`param_sweep` covers flag σ at 0.65 d, but only in batch mode, 14-2.) The documented rationale points at a stale experiment.
- Fix: rebase V0 on the current defaults (import them from the function signature via `inspect.signature` so they cannot drift), re-run, and update the docstring citation to the JSON date.

### 14-28 🔴 Writes `variant_sweep.json` even when no stars load, and swallows every detrending failure
**Verification:** ✅ Verified, and easier to trigger than 14-1. With zero stars no CUDA call is reached, because the only `torch.cuda.synchronize()` (L182) is inside the star loop. Even the CPU-only `.venv312` would therefore reach L307–309 and overwrite `variant_sweep.json` with `n_stars: 0`, all-`None` medians and zero counts. `except Exception as e:` (L183) drops `e` without counting it.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/14-28.py` (only `HIER_DIR` redirected). Run A, fully as-is on the CPU-only venv with `sector_6` missing, prints "Loaded 0 stars" and writes `variant_sweep.json` with `n_stars: 0`, every median `None` and every n equal to 0. The canonical file has `n_stars` 100 and V0 at 26.44/19.91/…. Run B points `DATA_DIR` at 3 sector-1 files. All 162 `hierarchical_detrend` calls raise (a CUDA device on CPU torch), the L183 `except` swallows them without printing anything, and the JSON is still written with `n_stars: 3` and all-`None` medians. 🔴 is proportionate: a plain `python variant_sweep.py` on this machine today destroys the only copy.
- Location: [variant_sweep.py:L49](../benchmarks/hierarchical/variant_sweep.py#L49), [L183–185](../benchmarks/hierarchical/variant_sweep.py#L183), [L298–309](../benchmarks/hierarchical/variant_sweep.py#L298)
- Evidence: the `DATA_DIR` Celix `sector_6` folder is missing, so `load_stars` returns `[]`. The loops do nothing, every `median_err_pct_by_depth` is `None`, and L307–309 overwrite the untracked JSON. `except Exception as e: n_done += 1; continue` neither counts nor logs failures.
- Why it matters: this is the same data-loss mode as 14-1. It also means a variant that crashes on some stars reports a median over the survivors only, with no trace.
- Fix: abort when fewer than `N_STARS` stars load, count failures per variant into the JSON, and refuse to overwrite a non-empty result with an empty one.

**Improvements:**
- `variant_sweep`, `fine_window_sweep` and `param_sweep_batched` are three generations of the same grid search. Keep one parameterised sweep script with paired, per-injection output (see 14-3).

**Paper / referee relevance:**
- R3: the injected T is 2–5 h. V4's win (a longer window at 0.7 d) was never tested against long-duration transits, where a longer window is expected to help, and against fast variability, where it hurts (14-34).

---

## `benchmarks/hierarchical/varstar_layer3_combos.py` — 284 lines — untracked

**Role:** Exploratory. On the quiet and variable quartiles of 200 sector-6 stars it tests long-window median de-variabilisation at 1–5 d, and long-window combined with a 4-harmonic fit or a smoothing spline, each followed by Layers 2/3/informed. Results are printed only.

**Walkthrough:**
- `L1–8` Docstring: four tests. Test 4 ("long-window + iterative") is **not implemented**.
- `L9–23` Imports. `json`, `time` and `_detect_and_fit_rotation` are unused (AST check).
- `L25–31` `device = cuda`, Celix `DATA_DIR`, `DEPTHS = [1e-3, 5e-3]`, `SEED = 42`, `W = 469` (0.65 d at 2 min), `CADENCE = 2.0`.
- `L34–57` `load_stars_split(n_load=200)`: the first n+200 sorted files, more than 1000 valid points, var = raw IQR/median. Sorts and returns (bottom 25 %, top 25 %).
- `L60–66` `prep`: `[1, L]` tensors with seg = zeros.
- `L69–75` `measure_depth`.
- `L78–101` `long_window_detrend(…, window_days)`. `layer1_local(W=469, cval=3, asym=2)`. `w_samples = int(window_days·1440/2)` (assumes 2-min cadence), made odd and clamped to [3, L]. `slow = scipy.ndimage.median_filter(trend_l1)` (index-based, `reflect` edges, spanning gaps). `trend_devar = trend_l1 − slow + median(trend_l1)`. `layer2_supervisor` (flag 3, asym 2) and then `layer3_global`. **`expected = expected + slow_t − median(trend_l1) + median(ft)`**. Then `layer1_informed(window_size=W)` with default `cval = 5.0`.
- `L104–165` `long_window_plus_harmonic`: the same slow component, then `_batched_lomb_scargle_peak` on `trend_l1 − slow` (1–15 d), a 4-harmonic plus constant least-squares fit (`solve_ex` with a 1e-10 ridge, zero on failure), accepted if LS SNR ≥ 3. `total_var = slow + harm`, and the same `expected + total_var − median(trend_l1) + median(ft)`.
- `L168–203` `long_window_plus_spline`: `UnivariateSpline(k=3, s=len·std²·5)` on `trend − slow` (zeros on exception). `total = slow + spline`, and the same recombination.
- `L206–280` `run()`: builds injections per subset (P ∈ U[2, 8], T ∈ U[2, 5] h, t₀ = the first cadence). Baseline `hierarchical_detrend(cadence=2.0)` with no try/except. A long-window sweep at 1, 1.5, 2, 3, 4 and 5 d, also with no try/except (L249–255). Four combos at 2 and 3 d ("best window size (2d from previous test)"). All keep `rec > 0` and print medians; `np.median([])` gives nan with a warning.
- `L283–284` main guard.

**Issues:**

### 14-29 🔴 All three pipelines add the flux level back twice (expected ≈ 2F), corrupting every Layer-2-flagged cadence
**Verification:** ✅ Verified (the code). The chain, for L93/L97, L156/L161 and L195/L199:
**Independent recheck (2nd pass):** ◐ Partially — the code defect reproduces exactly, but the impact is overstated. Method: `audit/_recheck/14-29.py` runs the script's own three pipelines on CPU with a wrapper on `layer1_informed`, on a synthetic light curve and a sector-1 star at 0.1 % and 0.5 % depth (`14-29_d0.001.log`, `14-29.log`), and on the 2 most variable of 80 sector-1 stars (`14-29_variable.log`). median(expected)/median(flux) is 2.00–2.09 and the detrended flux is 0.42–0.50 at every flagged cadence; with the proposed fix these are 1.00–1.09 and ≈ 1. However, the flagged cadences were mostly out of transit (0–24 of about 224 in-transit points), so the recovered depth moved by only 3–17 ppm on the quiet and synthetic light curves (≤ 1.7 pts of error at 0.1 %). It moved **down** in 18 of 18 cases, so the bug does not "inflate `rec`", and the error is not governed by the flag rate. The shift was 41–367 ppm only on IQR 13–20 % stars whose recovery was already off by more than 1500 % or negative. Severity 🟠 fits better than 🔴: the scripts are exploratory, their output is never saved, and the measured effect (about 1–2 pts) is small against the 9-pt gain claimed in §11.
1. `trend_devar ≈ F`.
2. `layer3_global` returns `poly_trend.clone()` ≈ F (L1241).
3. `expected ≈ F + F − F + F = 2F`.
4. `layer1_informed` zeroes `local_corr` at flagged cadences (L1345–1346), so `trend = 2F` there and the detrended flux ≈ 0.5.

How much this moves the printed errors needs a GPU re-run. The attribution of HUMI-VALIDATION §11's "Long-window median (1d)" row to this script is inferred. Only this script runs a 1-d window, but the §11 row set otherwise matches `varstar_layer3_options.py`, whose option A is correct and uses 2 d. Neither script saves output, so the attribution cannot be proven.
- Location: [varstar_layer3_combos.py:L93–97](../benchmarks/hierarchical/varstar_layer3_combos.py#L93), [L156–161](../benchmarks/hierarchical/varstar_layer3_combos.py#L156), [L195–199](../benchmarks/hierarchical/varstar_layer3_combos.py#L195)
- Evidence: `trend_devar = trend_l1 - slow_t + trend_l1.median()` is at level ≈ F, because `slow ≈ trend_l1 ≈ F`. `layer3_global` returns `expected_flux = poly_trend.clone()` at the level of its input (hierarchical.py L1241), so `expected ≈ F`. Then `expected = expected + slow_t - trend_l1.median() + ft.median()` ≈ F + F − F + F = **2F**. The same pattern appears at L161 (`+ total_var …`) and L199 (`+ total_t …`). In `layer1_informed`, `residuals = flux − expected ≈ −F`, and `local_corr` absorbs the −F offset **except** where `transit_flags` is True, because there `local_corr` is zeroed (L1345–1346). So `trend = expected ≈ 2F` and `detrended ≈ 0.5`.
- Why it matters: the in-transit median is exactly where the flags concentrate. If a fraction p < ½ of in-transit cadences is flagged, the in-transit median moves to the (½ − p)/(1 − p) quantile of the remaining points, a shift of order 0.3σ_point for p = 0.2, which inflates `rec`. If p > ½, the recovered depth becomes ≈ 0.5. The error on each option therefore depends on the flag rate, not on the variability model. `results/hierarchical/HUMI-VALIDATION.md` §11 reports "**Long-window median (1d)** 32.7 % … improves variable stars by ~9 pts"; the 1-d long window exists only in this script. Compare with `varstar_layer3_options.optA`, which correctly uses `expected + slow_t − ft.median()`.
- Fix: use `expected = expected + (slow_t − trend_l1.median())` (or `+ total_var − trend_l1.median()`), i.e. add back only the zero-mean variability. Assert `abs(median(trend/flux) − 1) < 1e-3` in a unit test. Then re-run, and retract §11 until that is done.

### 14-30 🟡 No persisted output, a hard-coded 2-min cadence, an unimplemented test 4, and unused imports
**Verification:** ✅ Verified, with one correction. Docstring test 4 has no code, L84 hard-codes the 2-min cadence, `json`, `time` and `_detect_and_fit_rotation` are unused (AST check), and nothing is written to disk. The try/except statement in the Evidence was wrong and has been fixed: two loops lack one, not just the baseline loop.
- Location: [varstar_layer3_combos.py:L7](../benchmarks/hierarchical/varstar_layer3_combos.py#L7), [L84](../benchmarks/hierarchical/varstar_layer3_combos.py#L84), [L11](../benchmarks/hierarchical/varstar_layer3_combos.py#L11), [L259](../benchmarks/hierarchical/varstar_layer3_combos.py#L259), [L235–242](../benchmarks/hierarchical/varstar_layer3_combos.py#L235)
- Evidence: `"4. Long-window + iterative (Layer 2 flags → mask → redo)"` has no code. `w_samples = int(window_days * 1440 / 2)  # samples at 2-min cadence`. `import json, time` and `_detect_and_fit_rotation` are unused. `# Combos at best window size (2d from previous test)` is chosen by eye. The baseline loop (L235–242) and the long-window sweep loop (L249–255) have no try/except; only the combo loop (L269–273) has one. *(Verification correction: the original text said only the baseline loop lacked one.)* Nothing is written to disk.
- Why it matters: the numbers quoted in `HUMI-VALIDATION.md` §11 cannot be regenerated or audited from any artefact.
- Fix: write a JSON of per-injection results, derive `w_samples` from the median Δt, delete test 4 from the docstring, and remove the dead imports.

---

## `benchmarks/hierarchical/varstar_layer3_options.py` — 341 lines — untracked

**Role:** Exploratory. On 50 quiet and 50 variable sector-6 stars it compares the H-UMI baseline with four replacements for the single-sinusoid Layer 3a: (A) a 2-d median filter, (B) a 4-harmonic fit, (C) a smoothing spline, and (D) iterative flag, mask and refit. Results are printed only.

**Walkthrough:**
- `L1–15` Docstring: the diagnosis (non-sinusoidal variability leaves 5000–7000 ppm residuals) and options 0/A/B/C/D.
- `L17–32` Imports. `json` and `datetime` are unused, and `HIER_DIR` (L36) is unused.
- `L34–41` Constants as in the combos script (W 469, cadence 2, depths 0.1 % and 0.5 %).
- `L44–67` `load_stars_split` (identical copy).
- `L70–76` `prep`; `L79–85` `measure_depth` (copies).
- `L88–93` `opt0_baseline`: `hierarchical_detrend(cadence=2.0)`.
- `L96–130` `optA_long_window`: Layer 1, then `median_filter(trend, 1441)` ("2 days"). `flux_devar` (L117) is **unused**. `trend_l1_devar = trend_l1 − slow + median(trend_l1)`, then Layers 2/3. **`expected + slow_t − median(ft)`**, which is correct. Then `layer1_informed` with default cval 5.
- `L133–198` `optB_multi_harmonic`: LS peak on `trend_l1` (1–15 d), then a 4-harmonic plus constant fit. The fitted "sinusoid" therefore includes the DC level ≈ F, so `trend_derot ≈ 0` and `expected + sinusoid ≈ F`, which is self-consistent. Accepted if SNR ≥ 3 and amplitude > 0.05 %. `B_dim` is unused.
- `L201–239` `optC_spline`: `UnivariateSpline(s=len·std²·10)` on `trend_l1`, so `slow ≈ F`. `trend_devar = trend_l1 − slow + median(trend_l1)` ≈ F. `flux_offset = median(ft) − median(slow)` ≈ 0. **`expected = expected + slow_t + flux_offset` ≈ 2F.**
- `L242–275` `optD_iterative`: Layer 1, rotation, Layer 2 flags. Then Layer 1 again with `valid & ~flags`, rotation and Layer 2 again. Flags are OR-ed; `layer3_global(poly_b, …)` and `expected + sinusoid_b`; informed pass.
- `L278–284` The OPTIONS table.
- `L287–337` `run()`: injections as in combos. For each option it wraps everything in try/except, keeps `rec > 0`, needs n ≥ 5 for a median, and prints.
- `L340–341` main guard.

**Issues:**

### 14-31 🔴 Option C (spline) doubles the baseline, like the combos script
**Verification:** ✅ Verified. `slow_t` is a spline of `trend_l1`, so it is ≈ F. L229 then gives `trend_devar ≈ F`, L230 gives `flux_offset ≈ 0`, and L235 gives `expected + slow_t + flux_offset ≈ F + F = 2F`. Option A (L126) correctly subtracts `ft.median()`. Whether §11's "Spline" row came from option C here or from the combos `long+spline` path, both carry the 2F bug.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/14-31.py` runs the 14-29 harness on `varstar_layer3_options` (`14-31.log`, `14-31_variable.log`). For `optC_spline`, median(expected)/median(flux) is 2.00–2.09 and the detrended flux is 0.42–0.50 at flagged cadences. The `optA_long_window` control gives 1.00–1.17, and the `− median(flux)` fix gives 1.00–1.09. The recovered 0.1 % depth changed by 0–5 ppm on the synthetic and quiet sector-1 light curves; the only larger shift was 331 ppm, on an IQR-13 % star that was already at about 1600 % error. So "contaminated" holds qualitatively but the effect is small, and 🔴 overstates it; 🟠 fits.
- Location: [varstar_layer3_options.py:L229–238](../benchmarks/hierarchical/varstar_layer3_options.py#L229)
- Evidence: `trend_devar = trend_l1 - slow_t + trend_l1.median()` / `flux_offset = ft.median() - slow_t.median()` / `expected = expected + slow_t + flux_offset`. With `slow_t ≈ F` (a spline of `trend_l1`) and `expected ≈ F`, this gives ≈ 2F. Flagged cadences are then detrended to ≈ 0.5 (same mechanism as 14-29). Option A in the same file does it correctly: `expected = expected + slow_t - ft.median()`.
- Why it matters: `HUMI-VALIDATION.md` §11's "Spline 33.8 % / 20.5 % / 5.4 %" row is contaminated in a flag-rate-dependent way.
- Fix: use `expected = expected + slow_t - trend_l1.median()`, then re-run.

### 14-32 🟠 Options are not ablations: the informed pass uses cval 5 (baseline uses 3), with no cascade and no uncertainty refinement
**Verification:** ✅ Verified, with a nuance. L128–129, L196–197, L237–238 and L273–274 omit `cval`, so `layer1_informed` uses 5.0 (hierarchical.py L1296), against 3.0 in `hierarchical_detrend` (L1820–1825). No option runs the cascade or warm start (L1851–1897). `_refine_uncertainty_with_flags` changes only the returned uncertainty, not `det`. The confounds that matter for depth error are therefore two (informed-pass cval, and cascade plus warm start), not "at least three".
- Location: [varstar_layer3_options.py:L128–129](../benchmarks/hierarchical/varstar_layer3_options.py#L128), [L196–197](../benchmarks/hierarchical/varstar_layer3_options.py#L196), [L237–238](../benchmarks/hierarchical/varstar_layer3_options.py#L237), [L273–274](../benchmarks/hierarchical/varstar_layer3_options.py#L273)
- Evidence: `layer1_informed(ft, expected, bias, tt, vt, st, transit_flags=flags, window_size=W)` leaves out `cval`, so it is 5.0 (hierarchical.py L1296), while `hierarchical_detrend` passes `cval=cval` = 3.0 (L1820–1825) and runs the adaptive cascade and warm start (L1851–1897). The same holds in all three combos pipelines.
- Why it matters: every option differs from `0_baseline` in at least three ways besides the variability model, so "A beats baseline by 9 pts" cannot be attributed to the long-window model.
- Fix: add a "baseline-decomposed" option (Layer 1 → rotation → Layers 2/3 → informed with the same kwargs), which should reproduce `opt0` when the cascade is off. Pass `cval=3.0, n_iter=5, asymmetry=2.0` explicitly everywhere, or better, add a `variability_model` hook to `hierarchical_detrend` itself.

### 14-33 🟡 No results persisted; unused names; docstring/doc mismatch on the window; gap-blind median filter
**Verification:** ✅ Verified. `HIER_DIR`, `json`, `datetime`, `flux_devar` and `B_dim` are unused (AST check). The docstring says "W=2d" (L10), while HUMI-VALIDATION §11 says "(1d)". L113 applies `median_filter` in sample index over the gap-concatenated valid points.
- Location: [varstar_layer3_options.py:L36](../benchmarks/hierarchical/varstar_layer3_options.py#L36), [L117](../benchmarks/hierarchical/varstar_layer3_options.py#L117), [L146](../benchmarks/hierarchical/varstar_layer3_options.py#L146), [L110–113](../benchmarks/hierarchical/varstar_layer3_options.py#L110)
- Evidence: `HIER_DIR` is defined but nothing is written. `json` and `datetime` are unused. `flux_devar` and `B_dim` are assigned and unused. The docstring says "Long-window median (W=2d)", while HUMI-VALIDATION §11 reports "Long-window median (1d)", which comes from the combos script. `median_filter(trend_np, size=long_w)` works in sample index, so a 1441-sample window spans the sector-6 orbit gap.
- Fix: write a JSON, delete the dead names, and state in the docs which script and window produced each §11 row.

---

## `benchmarks/hierarchical/window_variable_regression.py` — 233 lines — untracked

**Role:** A promotion check for changing the H-UMI window from 0.50 d to 0.65 d (or 0.70 d). It compares un-injected residual RMS and injection-recovery error on the quiet and variable quartiles of 200 sector-6 stars, with the decision rule "variable-star RMS must not rise more than 5 %". Output: `results/hierarchical/window_variable_regression.json`.

**Walkthrough:**
- `L1–25` Docstring. It calls "W=0.50d (current default)", which is **stale** because 0.65 d is now the default. It lists the metrics and the decision rule (+5 % variable RMS).
- `L26–37` Imports.
- `L40–48` `device = cuda`, Celix `DATA_DIR`, `HIER_DIR`, `N_LOAD = 200`, `SEED = 42`, `DEPTHS` matching variable_star_test, `WINDOWS = [0.50, 0.65, 0.70]`.
- `L51–79` `load_stars_with_variability`, an identical copy of variable_star_test's loader.
- `L82–91` `hier_w`: `hierarchical_detrend(cadence=2.0, window_length_days=w)`, other params at the library defaults of the time.
- `L94–100` `measure_recovered_depth` (copy).
- `L103–186` `run_subset`. For each star it draws (P, T) and skips if P > 0.8·span. For each window it computes the un-injected RMS about 1.0 (`nanmean`). For each depth and window it injects (t₀ = first cadence), detrends, and keeps `rec > 0`. RMS summary: the median, `rel_change_vs_baseline_pct` (0.0 when the base is missing), and n. Recovery summary: the median per window if n ≥ 5.
- `L189–229` `run()`: load, sort, quartiles, shared rng, both subsets. The decision printout compares variable RMS at 0.65 and 0.70 against 0.5 using the key `"0.5"` (`str(0.50)`). Saves the JSON.
- `L232–233` main guard.

**Output (`window_variable_regression.json`, 2026-04-08T11:43:54):** Quiet RMS 535.1 / 535.0 / 548.2 ppm (0.50 / 0.65 / 0.70). Variable RMS 12,119 / 12,257 (**+1.1 %**, PASS) / 13,875 (**+14.5 %**, FAIL). Recovery, quiet: 0.1 % 7.76 / 5.44 / 6.19; 0.2 % 2.59 / **2.88** / 2.86; 0.5 % 0.99 / **1.13** / 0.82; 1 % 0.49 / **0.56** / 0.38. Variable: 0.1 % 42.31 / **43.94** / 42.68; 0.2 % 32.07 / **33.35** / 31.44; 0.5 % 24.67 / 18.32 / 15.07; 1 % 20.04 / 15.56 / 13.72.

**Issues:**

### 14-34 🟠 Promotion rule ignores the recovery regressions its own output shows; the library docstring overstates the result
**Verification:** ✅ Verified. L208–214 decide on `variable_results["rms"]` only. The JSON shows W = 0.65 worse than 0.50 at quiet 0.2/0.5/1 % and at variable 0.1/0.2 % (every figure matches). hierarchical.py L1712–1716 leaves these regressions out. The hand-written PHASE-3-SUMMARY §3.11 likewise quotes only "+1.1% residual RMS … gaining 6.4 pts", which is the variable-star 0.5 % gain (24.67 − 18.32).
- Location: [window_variable_regression.py:L23–24](../benchmarks/hierarchical/window_variable_regression.py#L23), [L208–214](../benchmarks/hierarchical/window_variable_regression.py#L208)
- Evidence: the decision prints PASS/FAIL on `variable_results["rms"]` only. The JSON shows W = 0.65 **worse** than 0.50 on quiet stars at 0.2/0.5/1 % (2.88 vs 2.59, 1.13 vs 0.99, 0.56 vs 0.49) and on variable stars at 0.1/0.2 % (43.94 vs 42.31, 33.35 vs 32.07). hierarchical.py L1712–1716 summarises this as "0.65d closes ~30% of the oracle headroom on shallow injections … with no measurable residual-RMS regression on either quiet or variable stars". The RMS part is true; the depth regressions are not mentioned.
- Why it matters: the default was promoted on a single metric chosen in advance, while the same run shows mixed results of about the same size as the claimed wins. The run also used the pre-cval-3 defaults, so it no longer describes the shipped configuration. With 50 stars per cell, differences of 0.1–0.3 points are within noise, but that argues for reporting paired uncertainties, not for a one-sided summary.
- Fix: report paired per-star differences with bootstrap CIs for every depth and subset, state the regressions in the docstring, and re-run at the current cval.

### 14-35 🟡 Stale docstring, silent zero delta, RMS about 1.0, unpaired survivorship
**Verification:** ✅ Verified. L10 still calls 0.50 d the "current default". L155 falls back to `else 0.0`. L126 measures RMS about 1.0 via `nanmean`. L146 applies `rec > 0` separately for each window.
- Location: [window_variable_regression.py:L10](../benchmarks/hierarchical/window_variable_regression.py#L10), [L152–155](../benchmarks/hierarchical/window_variable_regression.py#L152), [L126](../benchmarks/hierarchical/window_variable_regression.py#L126), [L146](../benchmarks/hierarchical/window_variable_regression.py#L146)
- Evidence: `- W=0.50d (current default)`. `delta = (med - base_rms) / base_rms * 100 if base_rms else 0.0` reports "0 % change" when the baseline is missing. `np.sqrt(np.nanmean((det_clean - 1.0) ** 2))` includes the baseline offset. `if np.isfinite(rec) and rec > 0:` is applied per window, so the n differ.
- Fix: update the docstring, use `nan` when the baseline is missing, measure RMS about the median, and keep all finite recoveries (14-3).

**Paper / referee relevance:**
- R3: the variable-star RMS rises 14.5 % from 0.65 d to 0.70 d. Longer windows track fast variability worse, which is the other side of the R3 trade-off (long transits need long windows). The paper should state both limits explicitly for UMI's 0.5-d default.

---

## Cross-file observations

- **Inputs are gone and the environment is external.** Eight of the 11 scripts read `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6` directly (and `run_all`'s TESS children read it too), but it no longer exists: the Celix `data/fits` folder now holds only `k2`, `kepler` and sector-1 files. Every GPU script hard-codes `torch.device("cuda")`, while the repo `.venv312` is `torch 2.4.1+cpu`. None of the TESS results in `results/hierarchical/` can be regenerated from this repo. Archive the sector-6 file list (and ideally the FITS) under `data/`, and make `device` a CLI flag.
- **Silent overwrite of untracked results.** `param_sweep_batched` and `variant_sweep` write their JSON even with 0 stars (14-1, 14-28), and `run_all --quick` targets the canonical filenames (14-13). `results/hierarchical/` is untracked, so each of these is a one-command data loss. Use one `save_result(name, doc, min_n=…)` helper that refuses empty docs and writes `{name}.{date}.json` plus a `latest` copy.
- **Seven near-identical loaders and helpers.** The sorted-glob, `QUALITY & 3455`, IQR-variability loader is copied in `variable_star_test`, `window_variable_regression`, both `varstar_*` scripts and (without IQR) in `param_sweep`, `uncertainty_calibration` and `variant_sweep`. `measure_recovered_depth`/`measure_depth` is copied 6 times, and the `[1, L]` tensor `prep` 7 times. A `benchmarks/hierarchical/_common.py` with `load_tess(n, need_ferr=False)`, `inject_box(t, f, P, T, depth, t0)`, `recovered_depth(det, in_tr)` and `to_batch(t, f)` would remove about 250 duplicated lines and the drift between them (the `ferr > 0` filter in `variant_sweep` selects a different star set).
- **Inconsistent survivorship filtering.** `rec > 0` is applied in param_sweep, plato, variant_sweep, window_variable_regression and both varstar scripts, but not in variable_star_test. Error medians across JSONs are therefore not comparable, and the filtered ones are biased low for the method or config that fails more (14-3, 14-7).
- **Transit on the first cadence in every injection.** Every script uses `phase = ((t − t[0]) % P)/P`, which centres a transit on cadence 0. There, UMI is NaN (half-window) and H-UMI uses a partial window, so the in-transit point sets differ systematically between the methods. Draw t₀ ~ U[t[0], t[0] + P).
- **`segment_id = zeros` everywhere.** Windows, chunks and the index-based `median_filter` straddle the ~1-d sector-6 orbit gap (see 03-7). Use `torchflat.gaps` segmentation in the shared helper.
- **Unequal UMI/H-UMI settings.** UMI runs at 0.5 d / cval 5, H-UMI at 0.65 d / cval 3 (14-24). The Layer-3 experiments further change the informed-pass cval and drop the cascade (14-32).
- **In-sample tuning.** `variant_sweep` → `fine_window_sweep` → `window_variable_regression` → `param_sweep` tune on the first 100–200 TIC-sorted sector-6 stars, and `injection_recovery`, `variable_star_test`, `uncertainty_calibration` and the wotan comparison validate on the same head of the list. No held-out set exists.
- **Stale JSONs versus current defaults.** `variant_sweep.json`, `window_variable_regression.json` and `uncertainty_calibration.json` (Apr 8) predate the cval 5→3 change and (probably) the Tier-4c uncertainty redefinition. `summarize` combines them with Apr 13–14 JSONs without showing dates.
- **Results that exist only in prose.** `varstar_layer3_combos` and `varstar_layer3_options` print but never save, so `HUMI-VALIDATION.md` §11 cannot be audited, and two of its rows come from the 2F bug (14-29, 14-31).
- **Private-API coupling.** `profile_layer2` and `varstar_*` import `_detect_and_fit_rotation`, `_batched_lomb_scargle_peak`, `_batched_irls` and `_compute_chunk_params`, and hard-code `W = 469` (0.65 d at 2 min) and 2-min sample arithmetic. Any library refactor breaks them silently.
- **Quality masks.** TESS uses `QUALITY & 3455` (omits Manual Exclude, 01-5). Kepler in `plato_simulation` uses `SAP_QUALITY == 0`, which differs from the library's Kepler preset.
- **No magnitude stratification anywhere in this batch**, and no noise metric with a stated timescale (R6/R7/R11). The "variable" subsets are effectively faint-star subsets (14-23).

---

## Verification summary

Adversarial pass, 2026-09-22. I opened every cited line in the 11 scripts and in their callees (`torchflat/hierarchical.py`, `torchflat/umi.py`, `torchflat/_utils.py`) and tried to refute each claim. I also recomputed the headline numbers read-only from `results/hierarchical/*.json` and re-ran `summarize.py`'s logic on copies of its 9 input JSONs in the scratchpad; the repo's `PHASE-3-SUMMARY.md` mtime is unchanged. Nothing was run on a GPU.

| ID | Severity | Verdict | Note |
|----|----------|---------|------|
| 14-1 | 🔴 High | ✅ Verified | Empty glob, then 144 empty rows are written. On the CPU-only venv, `torch.cuda.synchronize()` (L159) raises first, so the overwrite needs a CUDA/ROCm build. |
| 14-2 | 🟠 Medium | ✅ Verified | One scalar `do_cascade` per `[B, L]` batch (hierarchical.py L1839–1853), with `max_batch=200`. |
| 14-3 | 🟠 Medium | ✅ Verified | n range corrected to 82–100 (82–94 at 0.05 %). |
| 14-4 | 🟠 Medium | ✅ Verified | Fixed P/T/epoch; the same sorted sector-6 head is used by 4 validation scripts. |
| 14-5 | 🟡 Low | ✅ Verified | Identical ternary branches, contradicting comment, unused `stars`, stale label. |
| 14-6 | 🟠 Medium | ✅ Verified | ≈ 4 ppm/h vs 34–50 ppm/h; the first 20 Kepler files are all Q17; the script is uncited. |
| 14-7 | 🟠 Medium | ✅ Verified | n_umi 10 vs n_humi 19 at ≤ 100 ppm; line fixed to L208–210. |
| 14-8 | 🟡 Low (was 🟠) | ✅ Verified | Arithmetic right; the labels appear only in console output, not the JSON. |
| 14-9 | 🟠 Medium | ✅ Verified | `default_rng()` with no seed; no seed in the JSON. |
| 14-10 | 🟡 Low | ✅ Verified | 125-s bins are labelled 2.0 min; the Python binning loop is timed; UMI W = 1728 takes the sort fallback. |
| 14-11 | 🟡 Low | ✅ Verified | Gap-filling grid, ≈ 1.1×10⁵ points, dead constant, duplicate import. |
| 14-12 | 🟡 Low | ✅ Verified | chunk_len 170 ≤ 256, so the full call uses the fused kernel while the sub-steps time the fallback. |
| 14-13 | 🔴 High | ✅ Verified | Fixed child filenames. Today `multi_mission_injection` would still run (Kepler/K2) and overwrite its JSON. |
| 14-14 | 🟠 Medium | ✅ Verified | Summarize exit code ignored; 3 JSONs have no producer; spec G10 unmet. |
| 14-15 | 🟠 Medium | ✅ Verified | Kepler "14.8 %" contradicts 11.4 %; "40–100×" is unsupported (19–32× single-star). The celerite prose still matches its JSON. |
| 14-16 | 🟠 Medium | ✅ Verified | Hand-edited MD (round 02:00:00 stamp, §3.11). Regeneration flips "YES" to "no". |
| 14-17 | 🟠 Medium | ✅ Verified | Understated: the spec's G4 (RMS −30 %) would FAIL, and G1/G9/G10 are omitted. |
| 14-18 | 🟡 Low | ✅ Verified | Corrected: a zero-star run crashes before writing, so it cannot cause the ZeroDivisionError. |
| 14-19 | 🟡 Low | ✅ Verified | Historical wotan numbers sit under an "apples-to-apples" heading. |
| 14-20 | 🔴 High | ✅ Verified | Self-referential reference; locality means most out-of-transit residuals are ≈ 0, so they are covered trivially. |
| 14-21 | 🟠 Medium | ✅ Verified | `~in_tr` mask vs the spec's "at each transit point". |
| 14-22 | 🟡 Low | ✅ Verified | r = −0.232 recomputed; dead `order_*`; Pearson labelled "Spearman". |
| 14-23 | 🟠 Medium | ✅ Verified | 11,161 vs 510 ppm post-detrend. "Mostly faint" is likely; Tmag would confirm it. |
| 14-24 | 🟠 Medium | ✅ Verified | 0.5 d/c5 vs 0.65 d/c3; epoch at cadence 0. |
| 14-25 | 🟠 Medium | ✅ Verified | −16.98 / −16.35 % "reduction" (i.e. H-UMI worse); never surfaced. |
| 14-26 | 🟡 Low | ✅ Verified | Per-injection records discarded; dead helper; `quiet[0]` IndexError. |
| 14-27 | 🟡 Low (was 🟠) | ✅ Verified | Stale citation, but `param_sweep` re-checked flag σ at 0.65 d/cval 3 and agrees. |
| 14-28 | 🔴 High | ✅ Verified | Needs no CUDA call on the empty path, so even the CPU venv would overwrite. |
| 14-29 | 🔴 High | ✅ Verified | The 2F algebra is confirmed in all 3 pipelines. The §11 "1d" attribution is inferred. |
| 14-30 | 🟡 Low | ✅ Verified | Corrected: the long-window loop also lacks try/except. |
| 14-31 | 🔴 High | ✅ Verified | `expected + slow_t + flux_offset ≈ 2F`; option A is correct. |
| 14-32 | 🟠 Medium | ✅ Verified | Two material confounds (informed cval 5, no cascade); uncertainty refinement does not affect `det`. |
| 14-33 | 🟡 Low | ✅ Verified | Unused names (AST); 2 d vs "1d" mismatch; index-based filter. |
| 14-34 | 🟠 Medium | ✅ Verified | RMS-only rule; the depth regressions in the JSON are omitted from the docstring and §3.11. |
| 14-35 | 🟡 Low | ✅ Verified | Stale docstring, `else 0.0`, RMS about 1.0, per-window filter. |

**Counts:** 35 issues: 35 ✅ verified, 0 ❌ refuted, 0 ⚠️ unclear. Final severities: 6 🔴 High, 16 🟠 Medium, 13 🟡 Low. Two severities were adjusted (14-8 and 14-27, both 🟠 → 🟡).

**Walkthrough and evidence corrections made in place:**
- `param_sweep` per-cell n is 82–100, not 87–100 (Output, 14-3 Evidence, Batch summary).
- The `summarize` header time comes from `datetime.now()` and is not hard-coded.
- `variant_sweep` V4 is best at all six depths, and V6 does not regress at 0.2 %.
- In the combos script, the long-window loop also lacks try/except (14-30).
- The 14-18 zero-star claim was wrong.
- 14-7 line reference is L208–210.
- The spec G10 line is L337.

**Coverage:** every assigned file has its own section. I added the nested helpers `format_subset` (summarize L97–108) and `fmt_cell` (variant_sweep L271–272) to the walkthroughs. Each file had at least 3 walkthrough statements (line ranges, constants, defaults, JSON values) checked against the source.

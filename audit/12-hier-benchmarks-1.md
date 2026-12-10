# 12 — H-UMI benchmarks part 1

> **Scope.** This batch covers ten untracked scripts in `benchmarks/hierarchical/`: `accuracy_combos.py`, `accuracy_npass.py`, `accuracy_options.py`, `add_hier_to_wotan_comparison.py`, `bench_batched.py`, `bias_correction.py`, `bottleneck_decomposition.py`, `calibrate_bias_slope.py`, `celerite_comparison.py` and `correlation_bootstrap.py` (3442 lines in total). Every line was read. Their outputs in `results/hierarchical/*.json` were checked for structure and headline numbers only. Audit date: 2026-09-22. Nothing in the repo was modified. The only commands run were read-only: JSON structure and summary inspection, `git diff` of `results/method_comparison_1k.json`, a `hasattr(torchflat.hierarchical, "_BIAS_SLOPE")` check, an `import celerite2` check, and one ~4 s CPU probe of `hierarchical_detrend` on a synthetic 1500-point light curve with masked runs, written to the session scratchpad. **Severity legend:** 🔴 High = wrong results, crash, data loss, or an invalid science claim. 🟠 Medium = latent bug, fragile, misleading, or a reproducibility hazard. 🟡 Low = dead code, style, or a nit.

## Batch summary

- **What these scripts do.** They are the April-2026 H-UMI development benchmarks. There are three accuracy-tuning sweeps (options, combos, N-pass cascade), a merge of H-UMI numbers into the UMI-vs-wotan table, a batched-throughput check, two "bias" scripts, an oracle-mask bottleneck decomposition, a celerite2 GP comparison, and a bootstrap check of the `CorrelationStructure` noise model. All ten read the same first N TIC-sorted TESS sector-6 files from the external Celix folder. That folder **no longer exists** (`ls` fails), so none of the scripts can run today. Five of them would silently overwrite their untracked JSON with empty results (12-2).
- **R9/R17: neither "bias" script measures the −451 ppm offset.** `bias_correction.py` and `calibrate_bias_slope.py` measure **depth bias**, i.e. recovered − injected depth at 0.1 % depth. The −451 ppm in the paper is a **baseline offset**, median(detrended) − 1. An additive baseline offset cancels in `median(out) − median(in)`, so these scripts cannot see it. `bias_correction.py` still compares its result against "UMI's fixed −451 ppm" (12-16). No H-UMI "adaptive bias correction" exists: `bias_correction` is hard-wired to 0 (confirmed, see 03-3). `calibrate_bias_slope.py` **crashes**, because `_BIAS_SLOPE` has been removed from `hierarchical.py`. Yet `hierarchical.py:L205-L216` cites it as the evidence that an additive correction is a "no-op" (12-23, 12-24). Neither script applies any correction to UMI.
- **R11/R18: the depth deficit is roughly constant in ppm.** In `celerite_comparison.json` (100 stars), UMI's median signed depth error is −127, −172, −187, −151, −147 and −146 ppm at 0.05, 0.1, 0.2, 0.5, 1 and 5 % depth, and H-UMI's is similar. The GP with an oracle mask shows about −10 ppm. So the larger *relative* error on shallow transits comes mainly from a systematic, roughly depth-independent absolute deficit of 130–200 ppm, not from noise. That is a concrete, testable answer for R11/R18.
- **The cascade experiments are flawed.** `accuracy_combos.py` "cascade", "C_triple" and "E_cascade+multi" re-run a stateless pipeline on identical input. They reproduce the single pass exactly (9.73/9.74/9.75/9.72 % at 0.1 %) (12-1). `accuracy_npass.py` and four of the six options in `accuracy_options.py` call `layer1_informed` with its **default `cval=5.0`**, while the baseline uses 3.0. The "1pass" row (11.1 %) therefore is not the baseline (9.7 %), and the `HUMI-VALIDATION.md` §9/§10 verdicts are confounded (12-5, 12-8). The N-pass sweep does not converge: bias goes from −8 % to +40 % over five passes. The chosen "2pass+warm" sits at the zero crossing of that drift (12-6).
- **The merged wotan table mixes two metrics.** `add_hier_to_wotan_comparison.py` places fresh UMI/H-UMI `median(|rec−d|/d)` next to historical wotan values computed as `|median(rec)−d|/d` (`bench_all_methods.py:L170`), plus hard-coded paper values at two depths. This mismatch explains the "12.7 % vs 15.8 % — we don't know why" note in the script (12-10). As a by-product, the fresh UMI column (22.3/15.7/4.9/2.4/1.2/0.3 %) is the **only saved JSON that reproduces the paper's UMI accuracy row** (07-24).
- **The ρ≈0 claim is unsupported.** `correlation_bootstrap.py` TEST 2 snaps lags 1–200 onto probes spaced about 237 samples apart. It records only lag 236/238, with 8 identical entries per contributing star (7 mid, 2 variable), and nothing for the quiet subset. It also resamples i.i.d., which removes temporal correlation by construction. `hierarchical.py:L139-L155` nevertheless cites it for "ρ ≈ 0 at all lags from 1 to 300", and uses that to justify the diagonal noise model (12-29). TEST 3's ratio of 0.02 is a construction artefact (12-30).
- **celerite2 is fast in this repo's own run.** `celerite_comparison.json` gives 2.2 ms (fixed-hyperparameter, oracle mask), 5.8 ms (clipped) and 43 ms (ML fit) per star, against UMI 6.5 ms and H-UMI 19.4 ms per single-star call. That contradicts the script's docstring and the paper's "minutes per star" (12-26, 08-6). celerite2 is not declared as a dependency or installed in `.venv312` (12-25).
- **Reproducibility.** `hierarchical.py` is untracked, and no JSON records a code version. The H-UMI result for the *same* 100 injections changed between two runs on the same day (19.9 % → 14.6 % at 0.1 %; median per-injection difference 55 ppm) (12-22). Tuning (100 stars) and headline evaluation (1000 stars) use overlapping first-N TIC-sorted stars with a single transit geometry (P = 3 d, D = 3 h), and no magnitude or noise stratification.

---

## `benchmarks/hierarchical/accuracy_combos.py` — 366 lines — untracked

**Role:** Tests six combinations (A–F) of H-UMI accuracy tweaks against the baseline and a "single cascade", on 100 TESS stars × 5 depths. It writes `results/hierarchical/accuracy_combos.json`. It was superseded 33 minutes later by `accuracy_npass.py`.

**Walkthrough:**
- `L1–L12` Docstring. The combos are A (cascade + warm start), B (cascade + adaptive cval), C (triple cascade), D (cascade + 5-point flag dilation), E (cascade + multi-scale Layer 1) and F (B + warm start).
- `L13–L27` Imports: stdlib, numpy, torch, `astropy.io.fits`, and the H-UMI internals `hierarchical_detrend`, `layer1_local`, `layer2_supervisor`, the private `_detect_and_fit_rotation`, `layer3_global` and `layer1_informed`.
- `L29–L39` Constants.
  - `device = cuda` is hard-coded.
  - `DATA_DIR` is the external Celix `…/fits/sector_6`, which is missing. `HIER_DIR = <repo>/results/hierarchical`.
  - `N_STARS=100` and `DEPTHS=[5e-4, 1e-3, 2e-3, 5e-3, 1e-2]` (0.05–1 %).
  - Transit: `PERIOD=3.0` d, `DURATION=3/24` d (3 h).
  - `SEED=42` is never used.
  - `W=469` is 0.65 d at 2-min cadence, made odd. `CADENCE=2.0` min.
- `L42–L58` `load_stars(n)`.
  - Scans the first `n+200` sorted files and reads `TIME`, `PDCSAP_FLUX` (float64) and `QUALITY`.
  - Keeps cadences where `(q & 3455)==0` and flux and time are finite. The inline 3455 duplicates `_utils.TESS_QUALITY_BITMASK`, which omits ManualExclude (01-5).
  - A star needs more than 500 valid points. Its arrays are **compressed**, so data gaps become index-adjacent.
  - A bare `except Exception: continue` swallows read errors, and the function returns early once n stars are found.
- `L61–L67` `prep(t_v, f_v)`. Builds `[1,L]` tensors: float32 flux in **raw e⁻/s** (not normalised), float64 time, `valid` all True, and `segment_id` all zeros. There is no gap segmentation (see 09-1, 10-13 and 03-1).
- `L70–L76` `measure_depth(det_np, in_tr)`. Returns `median(det[out]) − median(det[in])` over finite points. It returns NaN when fewer than 3 in-transit or fewer than 50 out-of-transit points are finite.
- `L79–L84` `classify_star`.
  - Runs Layer 1 with cval 5 and takes the median of `scale` over valid, finite points.
  - Returns cval 3 when that median is below `20.0`, else 5.
  - `scale` is `0.6745·upper-RMS` in **raw flux units**, so this is effectively a brightness test (12-3).
- `L87–L100` `run_pipeline(ft,tt,vt,st,cval=3.0)`. One full H-UMI pass: L1(cval) → rotation sinusoid → L2 on the de-rotated trend → L3 (identity; `bias`=0) → sinusoid added back → `layer1_informed(..., cval=cval)`. It returns `(det, trend, flags)`. It is **stateless**, so the same input always gives the same output.
- `L106–L108` `opt_baseline`. Calls `hierarchical_detrend(..., cadence_minutes=2.0)`. At run time (2026-04-13 18:07) this was the single-pass pipeline: the JSON baseline equals `run_pipeline` to within 0.03 pt. Today it would include the adaptive cascade.
- `L114–L117` `opt_cascade`. Calls `run_pipeline` twice on identical inputs and discards pass 1 (12-1).
- `L123–L137` Option A. Two identical passes, then a warm start:
  - Layer 1 (cval 3) on `ft − trend2`, with the correction zeroed at `flags2`.
  - `trend3 = trend2 + corr`, and `det3 = ft/trend3`. The result is NaN where `trend3 ≤ 0`, where it is non-finite, or where the point is invalid.
  - A therefore equals "single pass + warm start".
- `L143–L147` Option B. Runs `classify_star` and then two identical passes at that cval.
- `L153–L157` Option C. Three identical passes (12-1).
- `L163–L190` Option D.
  - Pass 1, then the flags are dilated by ±5 samples (±10 min) with a Python loop over flagged positions.
  - Pass 2 runs L1 and L2 with `valid2 = vt & ~flags_d`. Rotation uses the full `vt`, and L3 uses `vt`.
  - The informed pass uses the union of flags and the **default cval 5.0** (12-5).
- `L196–L217` Option E.
  - Runs Layer 1 at W=361 (0.5 d) and at W=511 (0.71 d) and takes the plain average of trend and scale, then the rest of the pipeline and an informed pass (default cval 5).
  - `det1` is **discarded**, and the function returns a plain `run_pipeline`. The multi-scale branch is dead compute (12-1).
- `L223–L238` Option F. B plus a warm start at the classified cval.
- `L241–L250` The `OPTIONS` list (8 entries).
- `L253–L298` `run()`.
  - Loads the stars and builds 5 injections per star: a box transit with phase measured from `t_v[0]`, so the first transit is centred on the first cadence; `depth × median(flux)` is subtracted.
  - For each option: prep, run, `cuda.synchronize`. **Any exception silently skips the injection** (12-4).
  - Keeps only `rec > 0`, and stores `|rec−d|/d` and `(rec−d)/d` in percent. A depth row needs at least 10 values. Progress prints every 200 injections.
- `L300–L351` Three stdout tables: the median error, the improvement over the baseline, and the improvement over the cascade.
- `L353–L362` Saves `{title, date, n_stars, results}`. It records no seed, no geometry, no per-depth n, and no code version.
- `L365–L366` The `__main__` guard.
- **Output** (`accuracy_combos.json`, 2026-04-13T18:07:37, 100 stars), error in % at 0.1 %:

  | baseline | cascade | A | B | C | D | E | F |
  |---:|---:|---:|---:|---:|---:|---:|---:|
  | 9.73 | 9.74 | 8.69 | 9.70 | 9.75 | 11.0 | 9.72 | 9.27 |

  baseline, cascade, C and E agree to within atomic-add noise.

**Issues:**

### 12-1 🟠 "cascade", "C_triple" and "E_cascade+multi" are no-ops: they re-run a stateless pipeline on identical input
**Verification:** ✅ Verified — `run_pipeline` (L87-L100) takes only the raw `ft`, so the repeated calls at L115-L116, L154-L156 and L216 are identical, and E's `det1` (L212) is never used. The JSON rows at 0.1 % are 9.73/9.74/9.75/9.72. (severity adjusted: was 🔴 High) No document or script cites `accuracy_combos.json` (grep finds no reference; `HUMI-VALIDATION.md` §9/§10 use the npass/options JSONs), so this is a mislabeled scratch result with no downstream consumer.
- Location: [accuracy_combos.py:L114-L117](../benchmarks/hierarchical/accuracy_combos.py#L114), [accuracy_combos.py:L153-L157](../benchmarks/hierarchical/accuracy_combos.py#L153), [accuracy_combos.py:L196-L217](../benchmarks/hierarchical/accuracy_combos.py#L196)
- Evidence: `det1, trend1, flags1 = run_pipeline(ft, tt, vt, st)` / `det2, trend2, flags2 = run_pipeline(ft, tt, vt, st)` / `return det2[0].cpu().numpy()`. `run_pipeline` (L87–L100) takes only the raw flux, so pass 2 cannot use pass 1. In option E, `det1` from the multi-scale branch is never used (`# Second pass: standard cascade` / `det2, trend2, flags2 = run_pipeline(...)`). The JSON confirms this: at 0.1 %, baseline 9.73, cascade 9.74, C_triple 9.75, E 9.72; at 0.05 %, 15.30/15.33/15.36/15.48.
- Why it matters: three of the eight rows are labelled as cascade or multi-scale experiments but measure the single-pass pipeline. Options A, B and F are likewise "single pass + X", not "cascade + X". Anyone reading the JSON would conclude that the cascade, the triple cascade and multi-scale fusion are neutral, which this script never tested. `accuracy_npass.py` (L91–L97) implements the real cascade (`residuals = ft - trend_prev`) and shows it is **not** neutral.
- Fix: delete this script and its JSON, since `accuracy_npass.py` supersedes it. If it is kept, thread `trend_prev` through `run_pipeline` exactly as `run_npass` does, and return the multi-scale result in E.

### 12-2 🔴 With the input folder gone, re-running five of these scripts silently overwrites their untracked JSONs with empty results
**Verification:** ✅ Verified — `ls` of `DATA_DIR` fails, and `Path.glob` on a missing directory yields nothing without raising. combos/npass/options therefore write `{}` rows, and bottleneck/celerite write an empty `summary` (celerite only in an environment that has celerite2, see 12-25). `git status` shows `?? results/hierarchical/` (26 files). The crash sites are also right: add_hier `stars[0]` (L205, after the empty runs), correlation `stars[0]` (L94), bench_batched `min()` (L65) and calibrate `var_amp.min()` (L170); bias_correction returns at L204-L206.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/12-2.py` imports each of the ten scripts from its file, points `HIER_DIR`/`RESULTS_DIR` at `audit/_recheck/12-2_out`, hides CUDA, stubs the missing `celerite2` and calls `run()`; it also hashes all 26 files in `results/hierarchical/` before and after, and they were unchanged. `DATA_DIR.exists()` is False. combos, npass, options, bottleneck and celerite each print "Loaded 0 stars", finish without error and write `n_stars: 0` with every option row `{}` (8, 10 and 7 rows) or `summary: []` with zero speeds. bench_batched crashes at L65 and correlation_bootstrap at L94, as stated. calibrate_bias_slope dies one statement earlier than cited, in `np.percentile` on the empty `biases` (L168-L169, IndexError). add_hier and bias_correction could not be followed past `torch.cuda.synchronize()` (L160/L167) on this CUDA-less torch. Severity: the data loss is real but latent, because `run_all.py` runs none of the five and it needs a manual re-run.
- Location: [accuracy_combos.py:L30](../benchmarks/hierarchical/accuracy_combos.py#L30), [accuracy_combos.py:L44](../benchmarks/hierarchical/accuracy_combos.py#L44), [accuracy_combos.py:L359-L361](../benchmarks/hierarchical/accuracy_combos.py#L359); also [accuracy_npass.py:L226](../benchmarks/hierarchical/accuracy_npass.py#L226), [accuracy_options.py:L457](../benchmarks/hierarchical/accuracy_options.py#L457), [bottleneck_decomposition.py:L307](../benchmarks/hierarchical/bottleneck_decomposition.py#L307), [celerite_comparison.py:L651](../benchmarks/hierarchical/celerite_comparison.py#L651)
- Evidence: `DATA_DIR = Path("C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6")`. `ls` of that path returns "No such file or directory" (the Celix `fits/` folder now holds only `k2/`, `kepler/` and `tic*_s0001.fits`). `sorted(DATA_DIR.glob("*.fits"))` is then empty, `load_stars` returns `[]`, every option row is `{}`, and `json.dump(doc, f)` rewrites the file. The same path runs to completion in `accuracy_npass.py`, `accuracy_options.py`, `bottleneck_decomposition.py` (empty `summary`) and `celerite_comparison.py` (empty `summary`). `results/hierarchical/` is untracked (`?? results/hierarchical/`), so git has no backup. `add_hier_to_wotan_comparison.py`, `bench_batched.py`, `calibrate_bias_slope.py` and `correlation_bootstrap.py` crash instead (`stars[0]`, `min()` of an empty sequence), and `bias_correction.py` returns early ("No valid stars").
- Why it matters: this is data loss. A single re-run destroys the only copy of results that `HUMI-VALIDATION.md` §9/§10 and `PHASE-3-SUMMARY.md` quote. It is the same pattern as 09-6 and 10-12.
- Fix: in a shared loader, `raise FileNotFoundError` when `DATA_DIR` is missing, and `raise` when `len(stars) < N_STARS`. Take `DATA_DIR` from a CLI flag or environment variable. Write to a timestamped file, or refuse to overwrite a non-empty result. Commit or archive `results/hierarchical/`.

### 12-3 🟠 The "adaptive cval" classifier uses a raw-flux threshold, so it sorts stars by brightness, not variability
**Verification:** ✅ Verified — `scale = upper_rms * 0.6745` is computed on the raw input flux (`hierarchical.py` L343-L349, CPU path; same algorithm in the kernel), and `prep` passes un-normalised e⁻/s. The fixed 20 e⁻/s cut therefore tracks √F for photon-limited stars. The 0.65-d window also removes most slow variability from `scale`.
- Location: [accuracy_combos.py:L79-L84](../benchmarks/hierarchical/accuracy_combos.py#L79), [accuracy_options.py:L252-L260](../benchmarks/hierarchical/accuracy_options.py#L252)
- Evidence: `return 3.0 if med_scale < 20.0 else 5.0`. The comment in `accuracy_options.py` reads: `# threshold: scale < 20 (in raw flux units, ~500 ppm for flux ~40000)`. The input is un-normalised `PDCSAP_FLUX` in e⁻/s (`prep`, L63), and `scale = 0.6745·upper-RMS` in the same units.
- Why it matters: for photon-limited stars the absolute scatter in e⁻/s grows as √F. Bright quiet stars therefore get cval 5 ("variable"), while faint stars get cval 3 whatever their variability. The "Adaptive cval: No effect" verdict (`HUMI-VALIDATION.md` §10) tested a brightness split, not a variability split.
- Fix: classify on relative scatter, `median(scale/trend)`, or on `var_amp` normalised by the photometric noise. Better, drop the idea: the result was null either way.

### 12-4 🟡 Failures are swallowed without a count, and there are dead variables and a Python dilation loop
**Verification:** ✅ Verified — `except Exception: continue` at L280-L281; `SEED` (L37) is never used; `L` is used only by option D (L171); the dilation loop is at L169-L172; the JSON stores no per-depth n.
- Location: [accuracy_combos.py:L276-L281](../benchmarks/hierarchical/accuracy_combos.py#L276), [accuracy_combos.py:L169-L172](../benchmarks/hierarchical/accuracy_combos.py#L169), [accuracy_combos.py:L37](../benchmarks/hierarchical/accuracy_combos.py#L37)
- Evidence: `except Exception: continue` records neither the failure nor the exception type. `SEED = 42` is unused. The parameter `L` is unused in most options, as are `det1, trend1, flags1` in several. `for pos in np.where(flags_np)[0]: … dilated[lo:hi] = True`.
- Why it matters: a CUDA OOM or kernel error on a subset of stars quietly changes the per-depth sample, and the JSON gives no n to reveal it.
- Fix: count failures per option and store `n` per depth, as `accuracy_options.py` does. Replace the loop with `scipy.ndimage.binary_dilation(flags_np, iterations=5)`. Remove the unused names.

**Improvements:**
- Delete the script (see 12-1). Its only valid rows are A, B, D and F, which are "single pass + X", and `accuracy_options.py` covers those.
- If similar sweeps are needed again, write one module holding `load_stars`, `prep`, `measure_depth` and `inject_box`, parameterised by a list of callables. That avoids the copy-paste drift across these ten scripts.

**Paper / referee relevance:** The H-UMI tuning uses one geometry only (P = 3 d, D = 3 h, W = 0.65 d = 15.6 h), which is relevant to R3. The metric is depth accuracy, not detection (R1/R2). There is no magnitude stratification (R6/R7). Data: TESS sector-6 2-min `PDCSAP_FLUX` with QUALITY mask 3455 (R10). The filenames `tic*_s0006.fits` are not MAST product names, so the exact SPOC data release cannot be cited from the repo.

---

## `benchmarks/hierarchical/accuracy_npass.py` — 233 lines — untracked

**Role:** Sweeps the number of genuine cascade passes (1–5), each with and without a final warm start, on the same 100 stars × 5 depths. It writes `accuracy_npass.json`. This sweep chose the production "2pass+warm" cascade, which `hierarchical_detrend` L1827–L1897 now runs on TESS.

**Walkthrough:**
- `L1–L9` Docstring. Each pass re-runs the pipeline on the residuals from the previous trend, and the optional warm start adds one more Layer 1.
- `L10–L24` Imports, the same as combos minus `hierarchical_detrend`.
- `L26–L36` Constants, identical to `accuracy_combos.py`. `SEED` is unused and `DATA_DIR` is missing.
- `L39–L73` `load_stars`, `prep` and `measure_depth`, verbatim copies of combos L42–L76.
- `L76–L131` `run_npass(ft,tt,vt,st,L,n_passes,warm_start)`.
  - Pass 1 (L87–L90) runs Layer 1 on the flux with cval 3.
  - Passes 2 and later (L91–L97) run Layer 1 on `ft − trend_prev` with cval 3 and set `trend_l1 = trend_prev + local_corr`. This is the same construction as the library cascade (`hierarchical.py:L1855-L1860`).
  - Each pass then runs rotation (L100–L101), Layer 2 with `scale_l1` from the residual Layer 1 (L104–L105), Layer 3 plus the sinusoid (L108–L109), and `layer1_informed(... transit_flags=flags, window_size=W)` with **no cval, so the default 5.0 applies** (L112–L114; 12-5). The loop ends with `trend_prev = trend`.
  - The warm start (L119–L129) runs Layer 1 with cval 3 on `ft − trend_prev`, zeroes the correction at the last pass's flags, and computes `det = ft/trend_final` (NaN where the trend is ≤ 0, non-finite, or invalid).
  - `L` is unused.
- `L134–L182` `run()`.
  - Builds the same injections as combos.
  - The configs are `{1..5}pass` and `{1..5}pass+warm`, 10 in all.
  - The loop, exception swallowing and `rec>0` filter match combos, and a row needs at least 10 values.
- `L184–L219` Stdout tables: accuracy and the improvement over "1pass".
- `L221–L229` Saves `{title, date, results}`. There is no `n_stars`, no per-depth n and no config.
- `L232–L233` `__main__`.
- **Output** (`accuracy_npass.json`, 2026-04-13T18:40:04), error / signed bias in % at 0.1 %:

  | Config | Error / bias (%) |
  |---|---|
  | 1pass | 11.12 / −8.14 |
  | 1pass+warm | 8.55 / −6.92 |
  | 2pass | 7.81 / −5.71 |
  | 2pass+warm | 7.84 / +0.65 |
  | 3pass | 9.12 / +3.93 |
  | 3pass+warm | 13.43 / +11.13 |
  | 4pass | 22.39 / +16.24 |
  | 5pass | 42.16 / +40.15 |
  | 5pass+warm | 58.38 / +57.9 |

  `HUMI-VALIDATION.md` §9 reproduces this table.

**Issues:**

### 12-5 🟠 The informed pass runs at the default `cval=5.0`, while every other stage and the library use 3.0, so "1pass" is not the baseline and the shipped cascade was never measured
**Verification:** ✅ Verified — L112-L114 omits `cval`, and `layer1_informed` has `cval: float = 5.0` (`hierarchical.py` L1296). The library passes `cval=cval` (3.0) at L1823 and L1878. The npass "1pass" (11.12 %) and combos "cascade" (= `run_pipeline` with cval 3 everywhere, 9.74 %) differ only in the informed-pass cval, which isolates the ~1.4 pt.
- Location: [accuracy_npass.py:L112-L114](../benchmarks/hierarchical/accuracy_npass.py#L112); same pattern at [accuracy_combos.py:L187-L189](../benchmarks/hierarchical/accuracy_combos.py#L187)
- Evidence: `det, trend, _ = layer1_informed(ft, expected, bias, tt, vt, st, transit_flags=flags, window_size=W)`. `layer1_informed` defaults to `cval: float = 5.0` (`hierarchical.py:L1296`), while `hierarchical_detrend` passes `cval=cval` (3.0) at L1823 and L1878. The JSONs show the effect: npass "1pass" is 11.12 % at 0.1 %, while combos/options "baseline" (single pass, cval 3 throughout) is 9.73 %/9.70 %. At 0.05 % the numbers are 16.94 vs 15.30.
- Why it matters: `HUMI-VALIDATION.md` §9 presents "1pass 11.1 % → 2pass+warm 7.8 %" as the cascade gain (3.3 pt). About 1.4 pt of that is the cval mismatch in this script. The production cascade (`hierarchical.py:L1875-L1879`, cval 3 in the informed passes) is a configuration this sweep never ran. The "optimum at 2 passes" may therefore not carry over.
- Fix: pass `cval=3.0` (and `n_iter`, `asymmetry`) explicitly to every `layer1_informed` call, or better, call a single `hierarchical_detrend(..., n_passes=k)` so the benchmark exercises the shipped code. Re-run and report the difference against the real baseline.

### 12-6 🟠 The cascade diverges, and "2pass+warm" was picked where the drifting bias crosses zero, with no CI and no hold-out
**Verification:** ✅ Verified — the JSON bias at 0.1 % is −8.14, −5.71, +0.65, +3.93, +16.24 and +40.15 % (1pass, 2pass, 2pass+warm, 3pass, 4pass, 5pass). Only medians are saved, and `hierarchical.py` L1827-L1897 ships 2pass+warm. "About 90 stars" is an estimate, because npass stores no n.
- Location: [accuracy_npass.py:L150-L153](../benchmarks/hierarchical/accuracy_npass.py#L150), [accuracy_npass.py:L173-L179](../benchmarks/hierarchical/accuracy_npass.py#L173)
- Evidence: the signed bias at 0.1 % runs −8.1 % (1pass), −5.7 % (2pass), +0.65 % (2pass+warm), +3.9 % (3pass), +16.2 % (4pass), +40.2 % (5pass). The error difference between 2pass and 2pass+warm is 7.81 vs 7.84 on about 90 stars. The only statistic reported is a median; there is no bootstrap CI and no paired test.
- Why it matters: every pass moves the trend further in one direction. The code comment calls this "accumulates upward bias". The 2pass+warm configuration is where under-recovery and the accumulated over-correction happen to cancel for this one geometry (P = 3 d, D = 3 h, 0.65-d window) on the first 100 TIC-sorted sector-6 stars. The same stars and injections then appear in the 1000-star headline comparison (`add_hier_to_wotan_comparison.py` loads the same first files). The cancellation will differ for other durations, noise levels and cadences. That is why Kepler needs its own gate (`W >= 100`).
- Fix: report paired bootstrap CIs of the per-star error differences. Choose the pass count on a held-out star set and on a grid of durations (2–12 h) and noise levels. Consider a data-driven stop, e.g. stop when the out-of-transit median of `det` stops changing.

### 12-7 🟡 The JSON records no sample size or configuration, and there are unused parameters
**Verification:** ✅ Verified — the JSON's top-level keys are only `title`, `date` and `results`, and no row has an `n`. `SEED` (L34) and `run_npass`'s `L` are unused.
- Location: [accuracy_npass.py:L221-L225](../benchmarks/hierarchical/accuracy_npass.py#L221), [accuracy_npass.py:L34](../benchmarks/hierarchical/accuracy_npass.py#L34)
- Evidence: `doc = {"title": ..., "date": ..., "results": ...}`. There is no `n_stars` and no per-depth `n`. `SEED` and `L` are unused.
- Why it matters: the number of stars dropped by `rec > 0` or by exceptions cannot be recovered, yet the §9 table in `HUMI-VALIDATION.md` is quoted as coming from "100 TESS stars".
- Fix: store `n_stars`, per-depth `n`, the failure count, `W`, the cvals and `PERIOD`/`DURATION`.

**Improvements:**
- Fold this sweep into the library as an `n_passes` argument, then benchmark the library call (see 12-5).
- Keep the signed bias as a first-class output. It is the informative quantity here; the absolute error hides the sign flip.

**Paper / referee relevance:** H-UMI only (not part of the UMI paper). The monotone drift of the bias with the number of passes directly shows the upward location bias of the asymmetric estimator (R9/R17). Each pass re-applies an estimator whose location sits about 0.4–0.65σ above the mean (02-2, 03-3).

---

## `benchmarks/hierarchical/accuracy_options.py` — 464 lines — untracked

**Role:** Tests six single H-UMI modifications (cascade, multi-scale, above-median polynomial, flag propagation, adaptive cval, warm start) against the baseline on 100 stars × 5 depths. It writes `accuracy_options.json`, the source of `HUMI-VALIDATION.md` §10.

**Walkthrough:**
- `L1–L15` Docstring listing options 0–6.
- `L16–L31` Imports. `_compute_chunk_params` is imported but never used.
- `L33–L44` Constants, the same as combos. `HIER_DIR.mkdir(...)` runs at import time.
- `L47–L81` `load_stars`, `prep_tensors` and `measure_depth`, copies of combos L42–L76.
- `L87–L89` `opt0_baseline`: `hierarchical_detrend` (single pass as of 2026-04-13 17:57).
- `L95–L131` `opt1_cascade`.
  - Runs `hierarchical_detrend` to get `trend1` (L97).
  - Recomputes Layer 1 with cval 3 on the **raw flux**, then rotation, Layer 2 and Layer 3, exactly as pass 1 did (L102–L115). The comment "with transit flags from first pass informing which points to mask" (L107–L108) is false: no pass-1 flags are passed in.
  - Runs Layer 1 with cval 3 on `ft − trend1`, zeroed at the flags (L119–L123).
  - Builds `trend2 = expected + local_corr2 − bias` (L125). This **drops pass 1's local correction**: out of transit, `trend2` is roughly the Layer-2 polynomial plus a near-zero residual correction.
  - The result is not the cascade later shipped (see 12-8).
- `L137–L170` `opt2_multiscale`.
  - Runs Layer 1 at W=361 (0.5 d) and at 511 (the "max kernel allows"; the Layer-1 kernel requires W ≤ 512). The module docstring (L10) says "0.5d + 0.85d", but the code uses 0.71 d.
  - Fuses them with inverse-scale weights, with the long window ×2. `clamp(min=1e-10)` protects against zero scale.
  - Runs the standard pipeline, and the informed pass uses the **default cval 5**.
- `L176–L199` `opt3_above_median_poly`.
  - Takes the median of the de-rotated Layer-1 trend, with invalid points set to +inf. That shifts the median upward when points are invalid; here none are.
  - Only points at or above the median are fed to Layer 2 as `valid`. The informed pass uses cval 5.
- `L205–L240` `opt4_flag_propagation`.
  - Takes Layer-2 flags, dilates them by ±15 samples (±30 min) with a Python loop, and re-runs Layer 2 with the dilated flags masked.
  - Layer 3 and the informed pass use the union of flags. The informed pass uses cval 5.
- `L246–L280` `opt5_adaptive_cval`. Runs Layer 1 with cval 5, applies the raw-flux threshold `median_scale < 20` (12-3), and re-runs Layer 1 with cval 3 if needed. The informed pass uses the **same** `cval_use`: it is the only option whose informed cval is set.
- `L286–L317` `opt6_warm_start`. A standard pass with the informed pass at default cval 5, then Layer 1 with cval 3 on `ft − trend_std`, zeroed at flags, and `det2 = ft/trend2`.
- `L323–L331` `OPTIONS`.
- `L334–L391` `run()`.
  - `rng = np.random.default_rng(SEED)` is created but never used; the injections are deterministic.
  - Builds the same 500 injections as combos.
  - Exceptions increment `n_done` and are otherwise silent. `rec>0` filter. Stores `err`, `bias` and `n` per depth, with a row needing at least 10 values.
- `L393–L446` Stdout tables: error, improvement and signed bias.
- `L448–L460` Saves `{title, date, n_stars, depths, seed, results}`.
- `L463–L464` `__main__`.
- **Output** (`accuracy_options.json`, 2026-04-13T17:57:51), error in % at 0.1 % (n):

  | Option | Error (n) |
  |---|---|
  | baseline | 9.70 (94) |
  | 1_cascade | 8.21 (92) |
  | 2_multiscale | 11.62 (94) |
  | 3_above_med | 29.3 (90) |
  | 4_flag_prop | 10.56 (94) |
  | 5_adaptive | 9.71 (94) |
  | 6_warm | 8.67 (93) |

  At 0.05 %, `n = 81–91` out of 100 (baseline 88; option 3 81), so 9–19 % of stars are dropped by `rec > 0`. *(Corrected in verification: was "88–91", "9–12 %".)*

**Issues:**

### 12-8 🟠 Four options also switch the informed pass from cval 3 to 5, and "1_cascade" is not a cascade, so the §10 verdicts are confounded
**Verification:** ✅ Verified — options 2, 3, 4 and 6 omit `cval` (L167-L169, L196-L198, L237-L239, L299-L301). npass "1pass+warm" (8.55 %) is the same construction as option 6 (8.67 %), which confirms 11.12 % as the matched cval-5 reference. Option 1 at L125 drops pass 1's local correction, and the L107-L108 comment is false. `HUMI-VALIDATION.md` §10 verdicts ("Winner", "Runner-up", "Hurts", "No effect") are as quoted. Minor: option 4 passes `transit_flags=all_flags`, not `transit_flags=transit_flags`.
- Location: [accuracy_options.py:L167-L169](../benchmarks/hierarchical/accuracy_options.py#L167), [accuracy_options.py:L196-L198](../benchmarks/hierarchical/accuracy_options.py#L196), [accuracy_options.py:L237-L239](../benchmarks/hierarchical/accuracy_options.py#L237), [accuracy_options.py:L299-L301](../benchmarks/hierarchical/accuracy_options.py#L299), [accuracy_options.py:L95-L131](../benchmarks/hierarchical/accuracy_options.py#L95)
- Evidence: options 2, 3, 4 and 6 call `layer1_informed(ft, expected_flux, bias, tt, vt, st, transit_flags=transit_flags, window_size=W)` with the library default `cval=5.0`. The baseline (`hierarchical_detrend`) uses 3.0. The cval-5 single pass costs about 1.4 pt at 0.1 %: `accuracy_npass` "1pass" is 11.12 against baseline 9.70. Against that matched reference:
  - "4_flag_propagation" at 10.56 is an **improvement**, not "Hurts".
  - "2_multiscale" at 11.62 is about 0.5 pt worse, not 1.9 pt.
  - "6_warm_start" gains about 2.5 pt, not 1.0.

  For option 1, `trend2 = expected_flux + local_corr2 - bias.unsqueeze(-1)` discards pass 1's local correction, and its comment claims flags from pass 1 are used when they are not.
- Why it matters: `HUMI-VALIDATION.md` §10 labels the options "Winner", "Runner-up", "Hurts" and "No effect" from these rows. Two of the verdicts change sign or size once the cval confound is removed. The "Cascade (2pass) Winner" row describes a construction that differs from both `accuracy_npass`'s cascade and the shipped cascade.
- Fix: pass `cval=3.0` explicitly everywhere (or use a shared `run_pipeline(cval=...)` helper). Rename option 1 to what it computes. Re-run, and report paired per-star deltas with bootstrap CIs.

### 12-9 🟡 Unused RNG and import, a seed recorded for a deterministic run, and a directory created at import time
**Verification:** ✅ Verified — `rng` is unused (L340); `_compute_chunk_params` is imported at L30 and never used; `mkdir` runs at import (L36); `e` is unused (L365); `"seed": SEED` is saved at L454.
- Location: [accuracy_options.py:L340](../benchmarks/hierarchical/accuracy_options.py#L340), [accuracy_options.py:L30](../benchmarks/hierarchical/accuracy_options.py#L30), [accuracy_options.py:L36](../benchmarks/hierarchical/accuracy_options.py#L36), [accuracy_options.py:L365-L367](../benchmarks/hierarchical/accuracy_options.py#L365)
- Evidence: `rng = np.random.default_rng(SEED)` is never used, yet `"seed": SEED` is saved. `_compute_chunk_params` is unused. `except Exception as e: n_done += 1; continue` never uses `e`.
- Why it matters: the saved `seed` suggests a random design that does not exist, and failures are invisible.
- Fix: remove these, and count and store failures.

**Improvements:**
- Option 3 (29 % at 0.1 %) and option 2 are dead ends. Keep only the numbers in `HUMI-VALIDATION.md`, with the corrected cval-matched comparison, and delete the code.
- Use `scipy.ndimage.binary_dilation` instead of the per-flag Python loop (L220–L223).

**Paper / referee relevance:** H-UMI only. It shares R3, R6/R7 and R10 exposure with 12-1: one 3-h geometry, no magnitude bins, and SPOC 2-min PDCSAP data.

---

## `benchmarks/hierarchical/add_hier_to_wotan_comparison.py` — 412 lines — untracked

**Role:** Re-runs UMI and H-UMI on the first 1000 sector-6 stars (P = 3 d, D = 3 h, 6 depths). It merges their numbers with the historical wotan and savgol numbers from `results/method_comparison_1k.json` and hard-coded paper values, and writes `results/hierarchical/wotan_vs_hierarchical.{json,md}`.

**Walkthrough:**
- `L1–L17` Docstring. It says the script "updates `results/method_comparison_1k.json` in place + writes … `.md`". The code no longer does that (12-11).
- `L18–L30` Imports: `hierarchical_detrend`, `hierarchical_detrend_batch` and `umi_detrend`.
- `L33–L43` `device=cuda`; `DATA_DIR` (missing); `RESULTS_DIR` and `HIER_DIR` (mkdir at import); `PERIOD=3`, `DURATION=3 h`, `DEPTHS=[0.05, 0.1, 0.3, 0.5, 1, 5] %`; `N_STARS=1000`.
- `L46–L63` `load_stars`. Says "Match the loading order of `bench_all_methods.py` exactly": the same slice `[:n+200]`, mask, `>500` points and early break. It also returns `f.stem`.
- `L66–L78` `measure_recovered_depth(det, t_v, period, duration)`.
  - Requires at least 100 finite points.
  - The phase is computed on the finite subset relative to `t_v[0]`, with the same median difference as the other scripts.
- `L81–L131` `_batched_umi(times, fluxes)`.
  - Buckets by length rounded up to 1000, with sub-batches of 100.
  - Builds padded CPU tensors with `valid` True over the real length and `seg` zeros, and moves them to the GPU.
  - Calls `umi_detrend(..., window_length_days=0.5, asymmetry=2.0, cval=5.0, n_iter=5)`.
  - **An exception drops the whole sub-batch silently** (L127–L128).
  - It duplicates `hierarchical_detrend_batch`'s bucketing and `bias_correction.batched_umi`.
- `L134–L153` Builds `times`/`fluxes`/`keys` in star-major order, 6 depths per star, with flux cast to float32.
- `L155–L162` Runs the fresh UMI. The comment says: "don't trust the existing JSON's UMI numbers — they disagree with the published markdown".
- `L164–L173` Runs H-UMI through `hierarchical_detrend_batch(cadence_minutes=2.0, max_batch=100)`. The pooled cascade gate applies (03-2).
- `L175–L201` Aggregation.
  - `t_for_star = times[star_idx * len(DEPTHS)]` relies on the star-major order.
  - Each method is filtered **independently** by `rec > 0` into `|rec−d|/d` percentages.
  - A depth needs more than 10 values; the median is rounded to 0.1. The per-depth n is printed but not saved.
- `L203–L244` Speed.
  - Uses star 0 only, with 5 warm-up calls, then 20 timed calls each of `umi_detrend` (default 0.5 d) and `hierarchical_detrend` (cadence 2), each wrapped in `cuda.synchronize`.
  - The batched ms/star comes from the totals above, which include host-side bucketing.
- `L246–L263` Loads the historical JSON. `paper_wotan` **hard-codes** wotan/savgol values at 0.05 % and 0.3 % "from the paper table".
- `L264–L284` Merge.
  - Copies the historical wotan/savgol columns, fills the missing depths from `paper_wotan`, and overwrites UMI and H-UMI with the fresh values.
  - The historical columns use a **different metric** (12-10).
- `L286–L293` Merges the speed values: historical wotan timings plus the fresh UMI and H-UMI timings.
- `L295–L320` Writes `wotan_vs_hierarchical.json`. The `notes` field records the unexplained 12.7 % vs 15.8 % difference in UMI.
- `L322–L406` Markdown.
  - The table bolds the minimum in each row.
  - The speed table's "vs UMI" ratios use the fallback `umi_ms = ….get("UMI", 4.0)`. `UMI_batched` is computed but not listed.
  - It ranks the methods at 0.1 % and adds the paragraph: "Both methods are single-step (no transit detection required), so they are apples-to-apples."
- `L408–L412` Prints and runs `__main__`.
- **Output** (`wotan_vs_hierarchical.json`, 2026-04-13T19:29, 1000 stars), in %:

  | Depth | UMI | H-UMI |
  |---:|---:|---:|
  | 0.05 % | 22.3 | 16.8 |
  | 0.1 % | 15.7 | 9.1 |
  | 0.3 % | 4.9 | 3.5 |
  | 0.5 % | 2.4 | 2.1 |
  | 1 % | 1.2 | 1.1 |
  | 5 % | 0.3 | 0.2 |

  Speed: UMI 3.4 ms single / 3.12 ms batched; H-UMI 13.3 ms single / 5.37 ms batched.

**Issues:**

### 12-10 🔴 The merged table puts two different error metrics side by side, and two rows are hard-coded
**Verification:** ✅ Verified — `bench_all_methods.py:L170` is `abs(np.median(recs) - depth) / depth * 100`, while this script uses the per-star `abs(rec - depth)` (L183, L188). The `paper_wotan` literals match `results/method_comparison.md` rows 0.05 % and 0.3 % exactly. Those two rows are per-star, "Median per-star error", so they share the UMI/H-UMI metric; the mismatch is in the four historical rows (0.1, 0.5, 1 and 5 %). The paper's per-star welsch at 0.5 % is 1.8 %, against 0.9 % in the merged table.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/12-10.py`. Part 1 maps every merged cell to its source. Part 2 recomputes both metrics on CPU for 105–107 TIC-sorted TESS sector-1 SPOC stars: same P = 3 d / D = 3 h box, QUALITY&3455, `rec>0` filter, UMI at 0.5 d/cval 5/asym 2 and wotan welsch at 0.5 d, run in three parallel chunks and merged. The wotan cells at 0.1/0.5/1/5 % equal HEAD `method_comparison_1k.json` (error-of-median), and those at 0.05/0.3 % equal the `paper_wotan` literals. On real data welsch at 0.5 % scores 0.8 % per-star against 0.1 % error-of-median (×8); UMI at 0.1 % scores 12.4 % against 11.4 %. The mixed table is also hard-coded into `figures/generate_figures.py` L438-L444 as "Median per-star recovery error". Caveat: the UMI gap on sector 1 is only 1 pt. "The metric explains 12.7 vs 15.7" is therefore plausible (the ordering is guaranteed), but a 3-pt gap is not demonstrated, and the two runs used different UMI entry points (`umi_detrend_direct` vs `umi_detrend`) three weeks apart.
- Location: [add_hier_to_wotan_comparison.py:L182-L189](../benchmarks/hierarchical/add_hier_to_wotan_comparison.py#L182), [add_hier_to_wotan_comparison.py:L260-L278](../benchmarks/hierarchical/add_hier_to_wotan_comparison.py#L260), [add_hier_to_wotan_comparison.py:L305-L311](../benchmarks/hierarchical/add_hier_to_wotan_comparison.py#L305)
- Evidence:
  - UMI and H-UMI: `err = abs(rec - depth) / depth * 100`, then `np.median(recs)`. That is the **median of per-star absolute errors**.
  - wotan columns from `method_comparison_1k.json`, produced by `bench_all_methods.py:L170`: `err = abs(np.median(recs) - depth) / depth * 100`. That is the **absolute error of the median recovered depth** (06-2).
  - `paper_wotan = {"0.0005": {...}, "0.003": {...}}` are literals copied from `method_comparison.md` (07-24).
  - The script's own note: "The historical UMI number in that file (12.7%) disagrees with the published markdown (15.8%) — we don't know why."
- Why it matters: the error of the median is ≤ the median of absolute errors by construction, and roughly equal to |bias|. The wotan columns at 0.1, 0.5, 1 and 5 % are therefore systematically flattered relative to the UMI and H-UMI columns. Welsch's 0.9 % at 0.5 % beats H-UMI's 2.1 % partly because of this; the per-star value in the paper is 1.8 %. The metric difference also explains the "12.7 vs 15.8" puzzle: on the same 1000 stars and injections, UMI scores 12.7 under the error-of-median metric (2026-03-31 run) and 15.7 under the per-star metric (this run), which is the ordering |median(x)| ≤ median(|x|) guarantees. The ranking in the "Headline finding" section and the "relevant comparison for the hierarchical paper" therefore rest on incompatible numbers.
- Fix: re-run wotan inside this script, or store per-star recoveries for every method and compute a single metric. Drop `paper_wotan`. Report the median signed error (bias) and the MAD (scatter) separately for every method.

### 12-11 🟠 The docstring says the canonical JSON is updated in place, and an earlier run did so: `method_comparison_1k.json` carries a stale H-UMI column that contradicts this output
**Verification:** ✅ Verified — the docstring is at L15-L16. `git diff HEAD -- results/method_comparison_1k.json` shows `"hierarchical": 14.9/2.3/1.2/0.2`, speed `16.8`/`6.39` and `"hierarchical_added_date": "2026-04-08T10:11:32"`. `wotan_vs_hierarchical.json` has 9.1 % and 13.3 ms.
- Location: [add_hier_to_wotan_comparison.py:L15-L16](../benchmarks/hierarchical/add_hier_to_wotan_comparison.py#L15), [add_hier_to_wotan_comparison.py:L246-L248](../benchmarks/hierarchical/add_hier_to_wotan_comparison.py#L246)
- Evidence: the docstring reads "Output: updates `results/method_comparison_1k.json` in place". The code now writes `HIER_DIR / "wotan_vs_hierarchical.json"` (comment: "Write a SEPARATE JSON … so we don't clobber the existing file"). `git diff HEAD -- results/method_comparison_1k.json` shows an earlier version added `"hierarchical": 14.9` (0.1 %), `2.3`, `1.2` and `0.2`, plus `"hierarchical": 16.8, "hierarchical_batched": 6.39` in speed and `"hierarchical_added_date": "2026-04-08T10:11:32"`. The current output says 9.1 % at 0.1 % and 13.3 ms.
- Why it matters: the paper-era JSON (batch 07) now mixes a UMI-paper run with a stale H-UMI run from another code version. Two files disagree on H-UMI at 0.1 % (14.9 vs 9.1).
- Fix: `git checkout` that file's H-UMI additions back out (a user decision), and fix the docstring.

### 12-12 🟠 The comparison is unpaired, filtered for survivorship and mismatched in configuration, and the "apples-to-apples / no transit detection" claim is false
**Verification:** ✅ Verified, partly overstated. Confirmed:
- the per-method `rec > 0` filter (L182, L187);
- the UMI-only silent sub-batch drop (L127-L128), while `hierarchical_detrend_batch` has a per-star fallback (`hierarchical.py` L2071-L2097);
- UMI at 0.5 d and cval 5 (L124), against the batch defaults of 0.65 d and cval 3 (`hierarchical.py` L1967-L1969).

The "no transit detection required" wording is defensible if it means no *external* BLS pass; `PHASE-3-SUMMARY.md` L167 uses the same framing. The claim that is actually false is "apples-to-apples", because of the configuration, survivorship and metric (12-10) mismatches.
- Location: [add_hier_to_wotan_comparison.py:L178-L189](../benchmarks/hierarchical/add_hier_to_wotan_comparison.py#L178), [add_hier_to_wotan_comparison.py:L121-L128](../benchmarks/hierarchical/add_hier_to_wotan_comparison.py#L121), [add_hier_to_wotan_comparison.py:L397-L402](../benchmarks/hierarchical/add_hier_to_wotan_comparison.py#L397)
- Evidence:
  - `if np.isfinite(rec) and rec > 0:` is applied per method, so each method's median covers a different star set.
  - `except Exception: continue` in `_batched_umi` drops up to 100 injections for UMI only.
  - UMI runs at `window_length_days=0.5, cval=5.0`, while H-UMI uses its 0.65 d and cval 3 defaults (10-14).
  - The markdown says: "Both methods are single-step (no transit detection required), so they are apples-to-apples." Yet H-UMI's Layer 2 flags transit dips (`transit_flags`) and freezes the trend there (`layer1_informed` L1345–L1346).
- Why it matters: dropping non-positive recoveries removes the worst stars at shallow depths (06-2 discusses the bias this causes). The longer window is known to help shallow transits by itself (fine-window sweep: "0.65d closes ~30 % of the oracle headroom"). H-UMI does detect transits internally, which is exactly what the text denies.
- Fix: use a paired analysis (same star set; count rec ≤ 0 as a 100 % error, or report detection separately). Run UMI at 0.65 d as well, or H-UMI at 0.5 d. Rewrite the paragraph.

### 12-13 🟡 The speed table mixes fresh GPU timings with historical CPU timings, and the labels contradict the data
**Verification:** ✅ Verified — historical timings are carried over at L286-L289, and there is a `.get("UMI", 4.0)` fallback at L364. The header at L330-L336 says "wotan/UMI columns from the original UMI paper validation", while L280-L281 overwrite UMI. `UMI_batched` is absent from `speed_methods` (L365-L374).
- Location: [add_hier_to_wotan_comparison.py:L286-L293](../benchmarks/hierarchical/add_hier_to_wotan_comparison.py#L286), [add_hier_to_wotan_comparison.py:L330-L336](../benchmarks/hierarchical/add_hier_to_wotan_comparison.py#L330), [add_hier_to_wotan_comparison.py:L364](../benchmarks/hierarchical/add_hier_to_wotan_comparison.py#L364)
- Evidence: `merged_speed[k] = v` copies wotan timings from the 2026-03-31 run. `umi_ms = doc["speed_ms_per_star"].get("UMI", 4.0)`. The markdown header says "wotan/UMI columns from the original UMI paper validation", but the UMI column is fresh (L280–L281).
- Why it matters: the speed ratios compare runs from different sessions, possibly on different hardware, and the header misattributes where the UMI numbers come from.
- Fix: time every method in the same run, or state the provenance of each column. Drop the 4.0 fallback. List `UMI_batched`.

**Improvements:**
- Replace `_batched_umi` with a shared helper; it is duplicated in `bias_correction.py:L69-L113`.
- Store per-star recoveries (TIC, depth, method, rec) so any metric can be recomputed without the GPU.

**Paper / referee relevance:**
- The fresh UMI column (22.3/15.7/4.9/2.4/1.2/0.3 %) matches the paper's UMI row (22.3/15.8/4.9/2.4/1.2/0.3). That makes `wotan_vs_hierarchical.json` the only saved artefact that reproduces the paper's Table 1 / Fig. 3 UMI values (07-24 found none). The paper's per-star wotan values still have no saved JSON.
- The metric mismatch (12-10) must be avoided in the revision's tables.
- R10: SPOC 2-min PDCSAP, sector 6, first 1000 TIC-sorted files.
- R3: one 3-h duration.

---

## `benchmarks/hierarchical/bench_batched.py` — 135 lines — untracked

**Role:** Times `hierarchical_detrend_batch` against per-star `hierarchical_detrend` on N sector-6 stars and spot-checks that the two outputs agree. It prints only.

**Walkthrough:**
- `L1–L15` Docstring and imports.
- `L18–L19` `DATA_DIR` (missing) and `device=cuda`.
- `L22–L38` `load_stars(n)`. Scans all sorted files (no slice cap), reads flux as **float32**, and requires more than **1000** valid points, where the other scripts require more than 500.
- `L41–L57` `per_star_detrend`. For each star, builds tensors, calls `hierarchical_detrend(cadence=2.0)`, synchronizes, and copies to the CPU.
- `L60–L101` `run(n_stars)`.
  - Loads the stars and prints the length range; this crashes on an empty list.
  - Warms up both paths on 5 stars.
  - Times the per-star loop, then `hierarchical_detrend_batch(max_batch=50)` (the library default is 100), and prints the speedup.
- `L103–L128` Correctness spot check.
  - For the first 10 stars, compares `detrended` from both paths over `[50 : n−50]`. The comment says "skip last 50 points", but the code trims both ends.
  - Only diffs above `1e-3` are printed, followed by the maximum. There is no assertion and no exit code.
- `L131–L135` CLI `--n-stars` (default 100).

**Issues:**

### 12-14 🟡 The equivalence check prints only, with a 1000-ppm tolerance, so it would hide the batch-dependent cascade gate
**Verification:** ✅ Verified, with a narrower impact. (severity adjusted: was 🟠 Medium) The check is print-only, with a per-star 1e-3 threshold (L126-L127), and it covers only the first 10 stars. However, L128 always prints the overall maximum difference, so a sub-1e-3 divergence is visible, not hidden. `tests/test_hierarchical_batch.py` already asserts batched ≈ per-star (`atol=1e-4` for same-length input at L121-L122; `< 5e-3` for variable-length input at L151) on synthetic data. What is missing is a test that mixes quiet and variable stars in one batch, which would exercise the pooled gate (03-2).
- Location: [bench_batched.py:L103-L128](../benchmarks/hierarchical/bench_batched.py#L103)
- Evidence: `if d > 1e-3: print(f"  star {i}: max diff {d:.6f}")`. There is no `assert` or non-zero exit. The comment "skip last 50 points, which can be affected by zero-padding bleed-through in Layer 2" admits a known discrepancy near the padding.
- Why it matters: the batched path decides whether to run the cascade from the median |det−1| **pooled over the whole batch** (03-2). A star can therefore get different outputs batched and alone. That difference is about the size of a 0.1 % transit's depth error, and it passes under a 1e-3 tolerance unless it exceeds it. The "bleed-through" comment points to a padding leak that should not exist, since padded points are `valid=False`.
- Fix: turn this into a pytest (per-star vs batched, tolerance about 1e-6 on the interior, after fixing 03-2). Report the maximum difference in ppm, and assert on it.

### 12-15 🟡 Nothing is saved, and the cohort and batch size differ from the other scripts
**Verification:** ✅ Verified — `> 1000` at L34; `max_batch=50` at L92 (the library default is 100, `hierarchical.py` L2022-L2023); the comment at L114 says "skip last 50 points", but L117-L118 trims both ends; no file is written.
- Location: [bench_batched.py:L34](../benchmarks/hierarchical/bench_batched.py#L34), [bench_batched.py:L92](../benchmarks/hierarchical/bench_batched.py#L92), [bench_batched.py:L114-L118](../benchmarks/hierarchical/bench_batched.py#L114)
- Evidence: `if v.sum() > 1000:` vs `> 500` elsewhere; `max_batch=50` vs the library default of 100 used by every other caller. The comment/code mismatch on edge trimming is noted above.
- Why it matters: any speedup quoted from this script, e.g. in `HUMI-VALIDATION.md`, is unreproducible and was measured at a different batch size.
- Fix: save a small JSON (n, lengths, ms/star for each path, max diff, GPU name).

**Improvements:** `tests/test_hierarchical_batch.py` (batch 05) already asserts batched ≈ per-star on synthetic data (`test_same_length_batch`, `test_variable_length_batch`). Add a mixed quiet/variable batch case there to cover the pooled gate, and keep this file as a pure timing script.

---

## `benchmarks/hierarchical/bias_correction.py` — 296 lines — untracked

**Role:** "Phase 3.6" check. It injects a 0.1 % box transit (P ∈ [2,8] d, D ∈ [2,5] h, seed 42) into the first N sector-6 stars, detrends with batched UMI and batched H-UMI, and compares the per-star **recovered-depth error** in ppm. Its stated goal is to show H-UMI's "adaptive bias correction" beating "UMI's fixed −451 ppm". It writes `bias_correction.json`, and `run_all.py` runs it with `--n-stars 500`.

**Walkthrough:**
- `L1–L14` Docstring. It covers 200 stars, the 0.1 % injection, "bias = (recovered − true)/true", and the "Goal: hierarchical's adaptive bias correction should produce smaller |bias| and tighter IQR(bias) than UMI's fixed −451 ppm".
- `L15–L34` Imports. `umi_detrend`, `UMI_BIAS_PPM`, `hierarchical_detrend` (unused) and `hierarchical_detrend_batch`. `device=cuda`, `DATA_DIR` (missing), and `RESULTS_DIR` created at import.
- `L37–L66` `load_stars(n_load)`.
  - Uses all sorted files, requires at least 1000 valid points, and requires median flux > 0.
  - `var_amp = (P75 − P25)/median` of the **raw** PDCSAP flux. That mixes white noise with astrophysical variability.
  - Stores the name, time, flux and `var_amp`.
- `L69–L113` `batched_umi`. The same bucketing as `add_hier…:_batched_umi`, with `umi_detrend(..., asymmetry=2.0)` at the defaults (0.5 d, cval 5). A failing sub-batch is dropped silently.
- `L116–L124` `measure_recovered_depth(det, in_tr)`. Requires at least 100 finite points, then returns `median(out) − median(in)`.
- `L127–L160` `run()` injection phase.
  - `rng = default_rng(seed)`, and each star draws a period in U(2,8) d and a duration in U(2,5) h.
  - Stars with a period above 0.8 × baseline are skipped (never true for TESS). The phase is measured from `t_v[0]`.
  - Subtracts `0.001 × median(flux)` in raw flux.
- `L162–L179` Batched UMI, then `hierarchical_detrend_batch(max_batch=100)`, with timings printed. The pooled cascade gate applies (03-2).
- `L181–L206` Per-star results. A star is kept only if **both** methods return finite values (paired). The script stores `umi_bias_ppm = (r − 0.001)·1e6`, the same for H-UMI, and the raw recoveries. There is **no `rec > 0` filter here.**
- `L208–L242` `stats()` gives the median, |median|, IQR and MAD, which are printed. It then prints the reference line `"Reference (UMI paper): bias=-451 ppm, IQR=1186 ppm"` and `UMI_BIAS_PPM[2.0]`.
- `L244–L251` Gates: T3.6.1 passes when |H-UMI median| < 200 ppm, and T3.6.2 when the H-UMI IQR < 800 ppm.
- `L253–L263` Pearson r between log10(var_amp) and the bias, for both methods. It is printed but not saved.
- `L265–L288` Saves the config, both stats blocks, the tests and `per_star`.
- `L291–L296` CLI: `--n-stars` (default 200) and `--seed`.
- **Output** (`bias_correction.json`, 2026-04-08T08:27:52, n = 500 loaded and valid):

  | Method | Median | IQR | MAD |
  |---|---:|---:|---:|
  | UMI | −182 ppm | 271 ppm | 136 ppm |
  | H-UMI | −170 ppm | 292 ppm | 146 ppm |

  Both gates PASS. The mean is −244 ppm (UMI) and −229 ppm (H-UMI). 41 and 40 stars recover a negative depth, and they are kept. r(log var, bias) = −0.10 (UMI), −0.06 (H-UMI). `var_amp` percentiles: 0 % 2.2e-4, 50 % 1.8e-3, 100 % 0.26.

**Issues:**

### 12-16 🔴 It measures transit-depth bias but frames the result against UMI's −451 ppm *baseline* offset, and the "adaptive bias correction" it validates does not exist (R9/R17)
**Verification:** ✅ Verified — the docstring is at L10-L11 and the depth bias at L198-L199 (with `r = median(out) − median(in)`, L124); the reference line is at L241. `umi.py` L18-L20 documents `UMI_BIAS_PPM` as the "median shift on flat (no-transit) stars". `layer3_global` returns `torch.zeros(B)` (`hierarchical.py` L1277). The JSON stats match: UMI −182/271 ppm and H-UMI −170/292 ppm, with both gates PASS. Caveat: at run time (2026-04-08 08:27) the `_BIAS_SLOPE` correction may still have been non-zero. The library's own note (L205-L216) calls it a no-op on depth, so the conclusion stands. `PHASE-3-SUMMARY.md` L124-L134 reports it as PASS.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/12-16.py` recomputes the JSON, then runs UMI on CPU on 14 TESS sector-1 stars with the script's own `measure_recovered_depth` and its seed-42 P/D draws. The stored stats reproduce: UMI −182 ppm/IQR 271, H-UMI −170/292, both gates PASS. On real stars the flat-star baseline offset is −221 to −969 ppm (median −386 ppm, ≈ −0.40σ), and the 0.1 % depth bias is a separate quantity, −11 to −287 ppm (median −175). The CLI's actual `--bias-correct` step (`det − UMI_BIAS_PPM[2.0]`, `cli.py` L250-L268) changes the script's depth bias by exactly 0 ppm. A per-star `det/median(oot)` changes it by at most 0.77 ppm. The `layer3_global` source contains `bias_correction = torch.zeros(B`. Nuance: whether a non-zero `_BIAS_SLOPE` was live on 2026-04-08 cannot be recovered, because the file is untracked; it was an additive trend shift, which leaves depth unchanged either way.
- Location: [bias_correction.py:L10-L11](../benchmarks/hierarchical/bias_correction.py#L10), [bias_correction.py:L116-L124](../benchmarks/hierarchical/bias_correction.py#L116), [bias_correction.py:L198-L199](../benchmarks/hierarchical/bias_correction.py#L198), [bias_correction.py:L241-L242](../benchmarks/hierarchical/bias_correction.py#L241)
- Evidence:
  - The docstring says "smaller |bias| … than UMI's fixed −451 ppm".
  - The code computes `"umi_bias_ppm": float((r_umi - true_depth) * 1e6)` with `r = median(det[out]) − median(det[in])`, and prints `"Reference (UMI paper): bias=-451 ppm, IQR=1186 ppm"`.
  - `UMI_BIAS_PPM` in `umi.py:L18-L27` is documented as "the median shift on flat (no-transit) stars", i.e. median(det) − 1.
  - H-UMI's `layer3_global` returns `bias_correction = torch.zeros(B)` (`hierarchical.py:L1274-L1277`).
- Why it matters:
  - These are two different quantities. A baseline offset δ enters `median(out) − median(in)` only as a second-order factor (depth × (1+δ)⁻¹, about 5×10⁻⁴ relative), so this script **cannot** measure, validate or correct the offset the referee asks about. Its −182 ppm is UMI's **depth deficit** at 1000 ppm (−18 %), not its baseline offset.
  - Nothing adaptive is being tested: the "hierarchical adaptive bias correction" is identically zero. The 12 ppm H-UMI-vs-UMI difference comes from the other H-UMI layers.
  - Batches 02 and 03 show that the real baseline offset is noise-proportional (UMI ≈ −0.41σ, H-UMI ≈ −0.6σ), so it is magnitude-dependent. Nothing here stores σ or magnitude.
  - `PHASE-3-SUMMARY.md` §3.6 still reports this as "Per-Star Bias Correction … PASS".
- Fix:
  - Rename the depth quantity "depth bias".
  - Add the baseline measurement the referee needs: per star, `offset = median(det[~in_tr]) − 1`, and `σ = 1.4826·MAD(det[~in_tr])` (plus Tmag from the FITS header, `TESSMAG`). Fit offset against σ separately for UMI and H-UMI, and report the slope κ with a CI and the scatter.
  - Test the obvious correction `det /= median(det_oot)` per segment on detection statistics (R17).
  - Remove the −451 ppm comparison line and the word "adaptive".

### 12-17 🟠 The pass/fail gates cannot fail for either method, and H-UMI is not tighter
**Verification:** ✅ Verified — the gates at L246-L247 are absolute thresholds on H-UMI only. UMI's stored stats (|median| 182 ppm, IQR 271 ppm) would pass both, and H-UMI's IQR (292 ppm) exceeds UMI's.
- Location: [bias_correction.py:L244-L251](../benchmarks/hierarchical/bias_correction.py#L244)
- Evidence: `t361 = "PASS" if hier_stats["abs_median_ppm"] < 200` and `t362 = "PASS" if hier_stats["iqr_ppm"] < 800`. UMI's own values (182 ppm, IQR 271 ppm) pass both gates. H-UMI's IQR (292 ppm) is **wider** than UMI's, against the docstring goal of a "tighter IQR". The 800-ppm gate seems derived from the "IQR=1186 ppm" reference, which is a different quantity (12-16).
- Why it matters: the gates report PASS for a claim ("H-UMI improves bias") that the data do not support.
- Fix: make the gates relative. For example, compare the H-UMI |median| against UMI's and test the paired per-star difference with Wilcoxon or a bootstrap CI.

### 12-18 🟠 The documented default (200) differs from the stored run (500), and `run_all.py --quick` overwrites the 500-star result with a 50-star one
**Verification:** ✅ Verified — the default is 200 at L293 (and "200" in the docstring, L3). `run_all.py` passes `--n-stars 50` at L43 (quick) and `500` at L52 (full), and both write L285 `bias_correction.json`. `summarize.py` L36 reads it. The stored run has `n_loaded` = 500.
- Location: [bias_correction.py:L285-L287](../benchmarks/hierarchical/bias_correction.py#L285), [bias_correction.py:L293](../benchmarks/hierarchical/bias_correction.py#L293)
- Evidence: the docstring says "For 200 TESS stars", with `parser.add_argument("--n-stars", type=int, default=200)`. `run_all.py` (quick mode) passes `"bias_correction": ["--n-stars", "50"]` and writes to the same `bias_correction.json`. `summarize.py` then reports whatever run came last.
- Why it matters: a smoke test silently replaces the result quoted in `PHASE-3-SUMMARY.md`. Once the Celix folder was gone, it would instead crash or return early (12-2).
- Fix: write quick-mode output to a separate file, or include n in the filename.

### 12-19 🟡 `var_amp` mixes noise with variability, one import is unused, and the per-star noise and magnitude are not saved
**Verification:** ✅ Verified — L57 computes IQR/median of the raw flux; `hierarchical_detrend` (L28) is unused; r is only printed (L258-L263). Recomputed from the JSON: r = −0.100 (UMI) and −0.062 (H-UMI); `var_amp` percentiles 2.2e-4 / 1.8e-3 / 0.26.
- Location: [bias_correction.py:L57](../benchmarks/hierarchical/bias_correction.py#L57), [bias_correction.py:L28](../benchmarks/hierarchical/bias_correction.py#L28), [bias_correction.py:L253-L263](../benchmarks/hierarchical/bias_correction.py#L253)
- Evidence: `var_amp = (P75 − P25)/median` of the raw flux. For quiet stars this is about 1.35σ_white, so the "variability" axis is mostly a photometric-noise axis (median 0.18 %). `hierarchical_detrend` is imported but unused. The correlation r is printed but not saved.
- Why it matters: the "bias vs variability" analysis cannot separate the two drivers. That separation is what R6/R7/R9 need.
- Fix: save `σ_white` (point-to-point MAD) and `var_amp` separately, plus `TESSMAG`, and bin by both.

**Improvements:**
- Reuse `hierarchical_detrend_batch` for UMI as well (a `method=` switch), or the library's own batching in `pipeline.py`. Do not copy the bucketing a third time.
- Store `umi_baseline_ppm` and `hier_baseline_ppm` per star at no extra cost; the arrays are already in memory.

**Paper / referee relevance:**
- **R9/R17.** This script does not measure the −451 ppm baseline offset and does not apply any correction to UMI. The paper's constant (`UMI_BIAS_PPM`) has no generating script in this batch.
- **R11/R18.** It does give a clean, paired, 500-star measurement of UMI's **depth deficit** at 1000 ppm: median −182 ppm (−18 %), IQR 271 ppm. Together with `celerite_comparison.json` (roughly constant at −130 to −200 ppm across 0.05–5 % depths; see the batch summary), this suggests the larger shallow-transit error is mainly a systematic absolute deficit, not noise. It could answer R11/R18 once stratified by σ or Tmag.
- **R10.** Data: SPOC 2-min PDCSAP, sector 6.

---

## `benchmarks/hierarchical/bottleneck_decomposition.py` — 314 lines — untracked

**Role:** Splits the H-UMI vs celerite-ideal accuracy gap into two variants. A is standard H-UMI. B passes the injected in-transit points as `valid=False` (an oracle mask) and divides the original flux by the resulting trend. It uses the same 100 stars, seed and depths as `celerite_comparison.py`, and writes `bottleneck_decomposition.json`.

**Walkthrough:**
- `L1–L33` Docstring.
  - Premise: "celerite-ideal at 6.3 % … hierarchical at 19.9 % … 13.6 pt gap".
  - Four hypotheses: H1 transit identification, H2 polynomial stiffness, H3 bisquare efficiency, H4 cascade information loss.
  - Interpretation rules for how much of the gap B recovers.
- `L34–L56` Imports and constants: `N_STARS=100`, `DEPTHS` 0.05–5 % (6 values), `SEED=42`.
- `L59–L84` `load_stars`. The same as celerite (it also requires finite `PDCSAP_FLUX_ERR` > 0 and at least 1000 valid points), so the star lists match. `ferr` is loaded but unused.
- `L87–L93` `measure_recovered_depth`.
- `L96–L108` `hier_baseline`. Standard `hierarchical_detrend`.
- `L111–L149` `hier_oracle_mask`.
  - Sets `vt = ~in_transit` and runs `hierarchical_detrend`, keeping `trend`.
  - Linearly interpolates **non-finite** trend values over the index.
  - Returns `f/trend` where the trend is positive and finite. That overrides the library's NaN-at-invalid convention.
- `L152–L225` `run()`.
  - Draws a period and duration per star from the same RNG sequence as celerite (a verified match: the same stars and periods appear in both JSONs).
  - For each depth: inject, run A and B (exceptions become None), and record the recovered values, keeping `A_err_pct` and `B_err_pct` only when `rec > 0`. Progress prints every 50 injections.
- `L227–L261` Aggregation.
  - `a_errs` and `b_errs` are computed **independently**, while `n_both` counts the pairs.
  - A depth needs `n_both ≥ 10`. The script reports the unpaired medians, the delta and the relative improvement.
- `L263–L291` Cross-reference with `celerite_comparison.json`. It prints `gap_str = f"+{gap_b_to_ci:.1f} pts"`, which gives "+-x" for negative gaps.
- `L293–L310` Saves the summary and `per_injection`.
- `L313–L314` `__main__`.
- **Output** (2026-04-08T11:50), reported A → B (n = n_both):

  | Depth | A → B | n |
  |---:|---|---:|
  | 0.05 % | 22.9 → 16.2 | 75 |
  | 0.1 % | 14.6 → 8.7 | 78 |
  | 0.2 % | 7.2 → 4.5 | 81 |
  | 0.5 % | 2.3 → 1.8 | 82 |
  | 1 % | 1.1 → 1.0 | 84 |
  | 5 % | 0.2 → 0.2 | 84 |

  B is valid for only 76–84 of 100 stars at every depth.

**Issues:**

### 12-20 🟠 The medians are unpaired but reported with the paired n, which overstates the oracle gain
**Verification:** ✅ Verified — the evidence table below matches a recomputation from `per_injection`. At 0.2 %, the paired A/B is 5.6/4.4 against 7.2/4.5 reported, which is the largest inflation: a 1.2 pt paired gain against 2.8 pt reported. At 1 %, B is *worse* on the paired set (0.9 → 1.0), while the summary shows +0.2 pt. The paired median of the per-injection differences at 0.1 % is 3.5 pt. `PHASE-3-SUMMARY.md` L253 repeats the unpaired "~5.9 of the ~8.3 pt gap".
- Location: [bottleneck_decomposition.py:L238-L259](../benchmarks/hierarchical/bottleneck_decomposition.py#L238)
- Evidence: `a_errs = [r["A_err_pct"] for r in recs if r["A_err_pct"] is not None]` (n = 88–100), `b_errs = […B…]` (n = 76–84), and `"n": n_both`. Recomputed from `per_injection` on the paired subset:

  | Depth | Paired A / B | Reported A / B |
  |---:|---|---|
  | 0.05 % | 21.4 / 15.5 | 22.9 / 16.2 |
  | 0.1 % | 13.0 / 8.6 | 14.6 / 8.7 |

  The paired improvement at 0.1 % is **4.4 pt, not 5.9**.
- Why it matters: A's median includes the hardest stars, the ones where B failed, and B's does not. The "H1 explains ~40 %" reading is inflated.
- Fix: restrict both medians to the pairs, and report the paired median difference with a bootstrap CI.

### 12-21 🟠 The oracle variant silently produces garbage for 16 of 100 stars at every depth
**Verification:** ✅ Verified — the JSON has 16 injections at 1 % (and 16 at 5 %) with `B_recovered` of −2301.2, −39.5, −225.4, −275.7, −419.4, −154.1, … The same stars recur with near-identical values at every depth (e.g. −2323/−2322/−2320/−2313/−2301/−2208). L138 repairs only non-finite trend values, and L213 drops these rows via `r_B > 0` without logging them. The root cause (GPU masked-run handling vs data) still needs a GPU repro.
- Location: [bottleneck_decomposition.py:L129-L149](../benchmarks/hierarchical/bottleneck_decomposition.py#L129), [bottleneck_decomposition.py:L209-L216](../benchmarks/hierarchical/bottleneck_decomposition.py#L209)
- Evidence: at 1 % depth, 16 injections have `B_recovered` of −2301, −39.5, −225, −276, −419, −154, … (for example `tic100479262_s0006`). That means the in-transit `f/trend` is in the hundreds to thousands, i.e. the trend at the masked points is near zero but finite. `np.interp` only repairs **non-finite** values (`if not finite.all()`), so finite garbage passes through, and then `rec > 0` drops those stars without comment. The same 16 stars fail at 5 % depth.
- Probe: a CPU run of `hierarchical_detrend` on a synthetic L=1500, 2-min, 1000-ppm light curve with masked runs of 60–120 samples, including runs at the array start and end, gave finite trends within 0.2 % of the level at the masked points. The failure therefore does not reproduce on the CPU path. It is probably specific to the GPU kernels (Layer-1 or Layer-2 handling of invalid runs; cf. 03-1 and 03-6) or to the data.
- Why it matters: 16 % of the oracle sample is lost without a trace, and it is the subset where H-UMI's handling of masked runs breaks. That is also exactly what any real user who masks known transits or gaps would do.
- Fix: count and log B failures. Check `trend` at masked points against neighbouring valid trends, e.g. |trend/median(trend) − 1| < 0.1. Reproduce one failing TIC on the GPU and file it against `hierarchical.py`.

### 12-22 🟡 The docstring premise is already stale, and the gap string prints "+-"
**Verification:** ✅ Verified — the docstring is at L3-L5; the celerite JSON gives `hier` 19.9 % and bottleneck A gives 14.6 %. Recomputed: the median |Δrec| between celerite `hier_recovered` and bottleneck `A_recovered` at 0.1 % is 54.6 ppm, over 100 identical star/period injections. The window-change hypothesis is confirmed by `PHASE-3-SUMMARY.md` L253 ("Variant A uses the new W=0.65d default") and by the `fine_window_sweep.json` mtime of 11:42. L284 `f"+{gap_b_to_ci:.1f} pts"` gives "+-" for negative values.
- Location: [bottleneck_decomposition.py:L3-L5](../benchmarks/hierarchical/bottleneck_decomposition.py#L3), [bottleneck_decomposition.py:L283-L284](../benchmarks/hierarchical/bottleneck_decomposition.py#L283)
- Evidence: "hierarchical at 19.9 % error on the same stars", yet the script's own variant A gives 14.6 % on **identical** injections two hours later. Comparing the two JSONs star by star shows the same stars and periods, with a median |ΔA_rec| of 55 ppm at 0.1 %, so `hierarchical.py` changed in between (probably the 0.5 → 0.65 d window; `fine_window_sweep.json` is stamped 11:42). Separately, `f"+{gap_b_to_ci:.1f} pts"` prints "+-1.0" when the gap is negative.
- Why it matters: the "13.6 pt gap" framing is wrong for the code that was actually run, and no code version is recorded.
- Fix: store a code hash (e.g. `md5` of `hierarchical.py`) in every JSON, and use `f"{gap:+.1f}"`.

**Improvements:** Combine A, B and celerite-ideal in one script, so that one code version and one star set produce the whole decomposition.

**Paper / referee relevance:** H-UMI only. Methodologically it bears on R1/R2: at shallow depths, identifying the in-transit points accounts for about 4–6 pt of the depth error. That argues for evaluating detection end to end, not depth recovery given a known ephemeris.

---

## `benchmarks/hierarchical/calibrate_bias_slope.py` — 215 lines — untracked

**Role:** Was meant to fit the H-UMI `_BIAS_SLOPE` (an additive bias-correction per ppm of variability) from 500 injected sector-6 stars. It prints only. The constant it calibrates no longer exists, so the script crashes.

**Walkthrough:**
- `L1–L16` Docstring. It describes the hard-coded `_BIAS_SLOPE = 0.05`, running with the correction disabled, measuring the "raw bias on injected transits" against variability, fitting `bias = a·var + b`, and suggesting a replacement constant.
- `L18–L32` Imports and `DATA_DIR` (missing).
- `L35–L63` `load_stars`, identical to `bias_correction.py:L37-L66`.
- `L66–L80` `hier_detrend_no_bias`.
  - Monkey-patches `H._BIAS_SLOPE = 0.0` (the read `orig = H._BIAS_SLOPE` at L69 happens **before** the `try`), runs per-star `hierarchical_detrend`, and restores the value in `finally`.
- `L83–L91` `measure_recovered_depth`, identical to the other scripts.
- `L94–L125` Injection. The same RNG design as `bias_correction.py` (P U(2,8) d, D U(2,5) h, 0.1 %, seed 42).
- `L127–L145` Per-star detrend and bias in ppm, no `rec > 0` filter. Progress prints every 100 stars.
- `L147–L170` Bins stars by `var_amp` in ppm (edges 0, 500, 1k, 2k, 5k, 10k, 50k, ∞) and prints the median and IQR per bin, then the overall stats.
- `L172–L207` Fits.
  - A least-squares `np.polyfit` on all stars, and again on stars with var > 1000 ppm (labelled "Robust fit").
  - The comment mentions Theil–Sen, but the code uses plain least squares.
  - Compares the raw residual, `current_slope = 0.05` and the proposed slope, by |median| and IQR.
- `L210–L215` CLI: `--n-stars` 500, `--seed` 42.

**Issues:**

### 12-23 🟠 The script crashes on its first detrend because `_BIAS_SLOPE` was removed, yet `hierarchical.py` cites it as the evidence for zeroing the bias correction
**Verification:** ✅ Verified — `grep -rn _BIAS_SLOPE --include=*.py` hits only this script, so `orig = H._BIAS_SLOPE` (L69) raises `AttributeError`. It is cited at `hierarchical.py` L205-L216. (severity adjusted: was 🔴 High) This is an obsolete calibration script whose target constant was removed on purpose. The "no-op" conclusion it is cited for is analytically correct (see 12-24), so the only thing lost is the provenance of the "~166 ppm" figure. With `DATA_DIR` missing, the detrend loop is empty and the script crashes at `var_amp.min()` (L170), without ever reaching L69.
- Location: [calibrate_bias_slope.py:L68-L71](../benchmarks/hierarchical/calibrate_bias_slope.py#L68); cited at [hierarchical.py:L205-L216](../torchflat/hierarchical.py#L205)
- Evidence: `orig = H._BIAS_SLOPE`. Checked: `hasattr(torchflat.hierarchical, "_BIAS_SLOPE")` returns `False`, and `grep -rn _BIAS_SLOPE` finds the name only in this script. The library note says: "Empirical testing (benchmarks/hierarchical/calibrate_bias_slope.py) showed this is architecturally a no-op … The residual per-star bias … is ~166 ppm". The script saves nothing (stdout only), so no artefact backs the 166 ppm or the "no-op" finding.
- Why it matters: the only cited evidence for a design decision in the library cannot be re-run and left no record. Now that the Celix folder is gone, it would crash at `var_amp.min()` on an empty array (L170) instead, without ever reaching L69.
- Fix: delete the script, and change the note in `hierarchical.py` to cite `bias_correction.json`, which holds the H-UMI depth bias of −170 ppm on 500 stars. Also delete `bias_correction` from the `layer3_global` and `layer1_informed` API, since it is always zero (03-15).

### 12-24 🟠 The experiment was designed around the wrong quantity: an additive trend shift cannot change `median(out) − median(in)`, and the noise-proportional baseline offset is never measured (R9/R17)
**Verification:** ✅ Verified — L136-L140 fit `(median(out) − median(in) − d)·1e6`. The removed correction was `trend = expected + local − bias` (still visible at `hierarchical.py` L1349-L1350, with `bias` ≡ 0). A uniform shift b changes the depth only by T/(T−b). L173-L174 say "Theil-Sen-style … Simple least squares for now", and L185-L192 is `np.polyfit` on var > 1000 ppm.
- Location: [calibrate_bias_slope.py:L3-L15](../benchmarks/hierarchical/calibrate_bias_slope.py#L3), [calibrate_bias_slope.py:L136-L140](../benchmarks/hierarchical/calibrate_bias_slope.py#L136), [calibrate_bias_slope.py:L172-L192](../benchmarks/hierarchical/calibrate_bias_slope.py#L172)
- Evidence: the fitted quantity is `bias_ppm = (r − true_depth)·1e6` with `r = median(det[out]) − median(det[in])`. The correction under test was `trend = expected + local − bias`, a uniform additive shift of the trend. The shift enters r only through the factor T/(T−b), about 1 + O(10⁻⁴). The "Robust fit" is `np.polyfit` on a subset.
- Why it matters: the "no-op" conclusion recorded in `hierarchical.py` is correct, but only for *depth*. It says nothing about the **baseline** offset median(det) − 1, which H-UMI has at about −0.6σ (03-3) and UMI at about −0.41σ (02-2). The design confused the two quantities, and the same confusion appears in `bias_correction.py` (12-16) and in the paper's bias discussion.
- Fix: to calibrate a baseline correction, regress `median(det_oot) − 1` against the per-star σ (not var_amp), and apply a multiplicative `det / (1 + κσ̂_local)` or a per-segment re-normalisation. To correct depth, use a multiplicative, depth-aware factor, which the library note already says is future work.

**Improvements:** Delete the script. The useful part, binning depth bias by variability, belongs in `bias_correction.py` as saved output.

**Paper / referee relevance:** R9/R17. There is no evidence here that bears on UMI's −451 ppm. The script shows that the project's own attempt at a "bias correction" addressed depth bias, not baseline offset, which matters for the rebuttal. The rebuttal should present the baseline offset as ≈ −κ(α,c)·σ, with κ ≈ 0.41 for UMI (02-2). Its effect on detection statistics should be tested explicitly, e.g. SDE/SNR with and without per-segment re-normalisation.

---

## `benchmarks/hierarchical/celerite_comparison.py` — 666 lines — untracked

**Role:** "Phase 3.8 / Track D". It compares UMI, H-UMI and three celerite2 GP detrenders (vanilla ML fit; fixed ρ with sigma-clipping; fixed ρ with an oracle transit mask) on injected sector-6 stars. It records accuracy, bias and ms/call, and writes `celerite_comparison.json`.

**Walkthrough:**
- `L1–L18` Docstring. It calls celerite "the gold-standard GP detrending tool … much slower than UMI/hierarchical (typically seconds-to-minutes per star vs. ms)".
- `L19–L39` Imports, including `scipy.optimize.minimize` and a **module-level `import celerite2`** (L38–L39).
- `L42–L45` `device` falls back to CPU if CUDA is missing. On CPU, H-UMI would take the Python-loop path (03-19). `DATA_DIR` is missing.
- `L52–L83` `load_stars`. Requires finite `PDCSAP_FLUX_ERR` > 0 and at least 1000 valid points. The docstring says an earlier "std × 0.1" fake `yerr` was the main cause of GP transit absorption.
- `L90–L107` `detrend_umi` (defaults: 0.5 d, cval 5, α 2) and `detrend_hierarchical` (cadence 2).
- `L110–L120` `_normalize`. Returns `f/median − 1`, `ferr/median` and the median, or None if the median is ≤ 0.
- `L123–L197` `_shoterm_fit_free`.
  - Uses the SHOTerm with Q = 1/√2, bounds σ ∈ [1 ppm, 10 %] and ρ ∈ [0.3, 50] d, and returns 1e20 outside them.
  - Runs L-BFGS-B from σ₀ = std and ρ₀ = 2 d, with `maxiter=30` and `ftol=1e-5`.
  - Returns the GP mean predicted at all times, or None on failure.
- `L200–L243` `_shoterm_fit_fixed_rho`.
  - σ is `IQR/1.349` of the kept points, i.e. the **total** scatter, variability included, with no ML.
  - ρ comes from the caller. The docstring says "default 10 days", but the function has no default.
  - Runs compute and predict.
- `L246–L282` `detrend_celerite_vanilla`. A free fit on all points, returning `f / ((μ+1)·median)`. The docstring claims "realistic 30–70 % regime".
- `L285–L329` `detrend_celerite_ideal`. `keep = ~in_transit` (the oracle), with **ρ = 20 d**.
- `L332–L404` `detrend_celerite_clipped`.
  - Uses **ρ = 10 d** and 3 iterations of a downward clip at 3× the iteration-0 residual std. That std is not robust and is frozen.
  - Stops when the kept set stops changing.
- `L411–L429` `inject_box_transit` and `measure_recovered_depth`.
- `L436–L549` `run()`.
  - The per-star RNG draws P ~ U(2,8) d and D ~ U(2,5) h.
  - For each depth: 5 methods, each timed with `perf_counter` and synchronized for the GPU, with exceptions turned into None.
  - Records the recovery, plus `err` and `bias` when `rec > 0`, and prints progress.
- `L551–L615` Summary. Unpaired per-method medians, with `n_valid` = the injections where **all five** are valid. It stores the medians of error and bias.
- `L617–L626` Mean ms/call from the accumulated totals (no warm-up).
- `L628–L654` Saves the config strings (vanilla, clipped "rho=10d", ideal "rho=20d"), the summary, the speed and `per_injection`.
- `L657–L666` CLI: `--n-stars` 30, `--depths` 0.1/0.5/1 % by default. The stored run used 100 stars and 6 depths.
- **Output** (2026-04-08T09:56, 100 stars), error in % at 0.1 %:

  | UMI | H-UMI | cel_van | cel_clip | cel_ideal |
  |---:|---:|---:|---:|---:|
  | 18.8 | 19.9 | 78.7 | 27.2 | 6.3 |

  Median signed depth error in ppm (bias % × depth):

  | Method | 0.05 % | 0.1 % | 0.2 % | 0.5 % | 1 % | 5 % |
  |---|---:|---:|---:|---:|---:|---:|
  | UMI | −127 | −172 | −187 | −151 | −147 | −146 |
  | H-UMI | −125 | −179 | −184 | −134 | −136 | −137 |
  | cel_ideal | −8 | −10 | −11 | −15 | −17 | −17 |

  Speed (ms/call): UMI 6.5, H-UMI 19.4, cel_van 43.1, cel_clip 5.8, cel_ideal 2.2.

**Issues:**

### 12-25 🟠 celerite2 is neither declared nor installed, so the module fails at import in the project environment
**Verification:** ✅ Verified — `.venv312/Scripts/python.exe -c "import celerite2"` gives `ModuleNotFoundError`. `pyproject.toml` L25-L29 declares torch, numpy and scipy; the extras are `test` (pytest, pytest-benchmark, wotan) and `dev` (astropy). No requirements file mentions celerite.
- Location: [celerite_comparison.py:L38-L39](../benchmarks/hierarchical/celerite_comparison.py#L38)
- Evidence: `import celerite2` / `from celerite2 import GaussianProcess, terms`. Running `.venv312/Scripts/python.exe -c "import celerite2"` gives `ModuleNotFoundError: No module named 'celerite2'`. `pyproject.toml` lists only torch, numpy and scipy, with pytest/wotan/astropy as extras.
- Why it matters: the stored JSON came from another environment, probably the external Celix venv. The comparison cannot be reproduced from the repo.
- Fix: add a `bench` extra (`celerite2`, `astropy`, `wotan`, `transitleastsquares`), and record `celerite2.__version__` in the JSON.

### 12-26 🟠 The docstring's speed claim, and the paper's "minutes per star", are contradicted by this script's own timings, and the timings themselves are not like for like
**Verification:** ✅ Verified — the JSON has `speed_ms_per_call` umi 6.50, hier 19.38, cel_vanilla 43.11, cel_clipped 5.78 and cel_ideal 2.23. There is no warm-up before the timed loop (L471-L513). `overleaf/v2/preprint.tex` L86-L88 and L566-L567 say "minutes per star". Nuance: `PHASE-3-SUMMARY.md` L167 already notes that celerite-ideal needs a prior BLS pass. The ML fit is capped at `maxiter=30` (L179), so a fuller GP workflow (more optimiser steps or sampling) would be slower. The automated clipped and ML variants still run in milliseconds.
- Location: [celerite_comparison.py:L6-L9](../benchmarks/hierarchical/celerite_comparison.py#L6), [celerite_comparison.py:L617-L626](../benchmarks/hierarchical/celerite_comparison.py#L617), [celerite_comparison.py:L642-L648](../benchmarks/hierarchical/celerite_comparison.py#L642)
- Evidence: the docstring says "much slower than UMI/hierarchical (typically seconds-to-minutes per star vs. ms)". The stored `speed_ms_per_call` is `umi 6.50, hier 19.38, cel_vanilla 43.11, cel_clipped 5.78, cel_ideal 2.23`. There is no warm-up before the first UMI or H-UMI call (kernel load/JIT), the GPU timings include host→device copies of one star, and celerite runs single-threaded on CPU.
- Why it matters: a celerite GP with fixed hyperparameters is **faster per star** than single-star H-UMI and comparable to single-star UMI. Only the free ML fit is slower (43 ms), and still by milliseconds, not minutes. The paper's motivation (preprint L86–L88 and L566–L567, "operates at minutes per star") is false for the cited package (08-6).
- Fix: fix the docstring. For the paper, compare against *batched* UMI throughput (154 stars/s) and a realistic celerite recipe with hyperparameter fitting per star, and argue on robustness and tuning rather than raw speed.

### 12-27 🟠 The celerite variants differ in more than one factor, and the vanilla baseline is a strawman that contradicts its own docstring
**Verification:** ✅ Verified — ρ is 20 d at L290 and 10 d at L336. σ = IQR/1.349 of `f_norm` (L229-L231), while `yerr` (L240) also carries the white noise. The vanilla docstring (L264-L266) says "30-70 % regime", but the JSON's `cel_van` median error is 66.8/78.7/87.8/96.6/99.1/99.95 %.
- Location: [celerite_comparison.py:L209-L213](../benchmarks/hierarchical/celerite_comparison.py#L209), [celerite_comparison.py:L228-L231](../benchmarks/hierarchical/celerite_comparison.py#L228), [celerite_comparison.py:L262-L266](../benchmarks/hierarchical/celerite_comparison.py#L262), [celerite_comparison.py:L290](../benchmarks/hierarchical/celerite_comparison.py#L290), [celerite_comparison.py:L336](../benchmarks/hierarchical/celerite_comparison.py#L336)
- Evidence:
  - "ideal" uses `rho_days: float = 20.0`, while "clipped" uses `rho_days: float = 10.0`. The GP amplitude is `sigma = (q75 − q25)/1.349` of the flux itself, so white noise is counted as GP signal on top of `yerr`.
  - The vanilla docstring says "now in the realistic 30–70 % regime". The JSON's cel_van median error is 67, 79, 88, 97, 99 and 99.95 % from 0.05 to 5 % depth: it absorbs even 5 % transits.
- Why it matters: "ideal vs clipped" confounds the oracle mask with ρ (20 vs 10 d), so the gap between them cannot be attributed to transit identification. The ρ and σ choices are ad hoc, so "celerite-ideal 6.3 %" is one arbitrary GP configuration, not "what celerite can do". Presenting the vanilla fit as the "out-of-the-box" celerite result would be a strawman.
- Fix: use the same ρ for clipped and ideal. Fit σ and ρ by maximum likelihood on the masked data, with a ρ prior well above the transit duration, which is the standard two-step recipe. Drop or relabel the vanilla variant.

### 12-28 🟡 Medians are per method while `n` counts only the all-valid injections, and the docstring gives a non-existent default
**Verification:** ✅ Verified — `med()` (L571-L573) filters per key, while `n_valid` (L586-L593) requires all five. Recomputed per-method n at 5 % is 100/100/44/100/100 against a reported n of 44; at 0.1 % it is 91/93/93/94/95 against 88. `rho: float` (L205) has no default, but the docstring (L211) says "default 10 days".
- Location: [celerite_comparison.py:L571-L593](../benchmarks/hierarchical/celerite_comparison.py#L571), [celerite_comparison.py:L211-L213](../benchmarks/hierarchical/celerite_comparison.py#L211)
- Evidence: `med(key, recs)` filters on each key separately. `n_valid` requires all five to be non-None: 44 at 5 %, because cel_van usually returns rec ≤ 0 there. `_shoterm_fit_fixed_rho(..., rho: float)` has no default, yet its docstring says "default 10 days".
- Why it matters: the reported n does not match the sample behind any single median, and each method is summarised on a different subset.
- Fix: compute every median on the same paired subset, or report a per-method n.

**Improvements:**
- Remove the vanilla ML path (L123–L197, L246–L282); it only demonstrates a known failure mode.
- Run the GP variants in a process pool. At about 2 ms per fit, 100 stars × 6 depths take seconds.

**Paper / referee relevance:**
- The comparison section of the paper (§4.6) needs rewriting: the repo's own data show celerite2 at 2–43 ms per star (08-6).
- **R11/R18.** The table of median signed errors above shows that UMI's depth deficit is roughly **constant in ppm** (−127 to −187) across a 100× range of depths, while an oracle-masked GP has about −10 ppm. The larger fractional error on shallow transits is therefore systematic, not noise.
- **R10.** Uses `PDCSAP_FLUX` and `PDCSAP_FLUX_ERR` from SPOC 2-min data.

---

## `benchmarks/hierarchical/correlation_bootstrap.py` — 341 lines — untracked

**Role:** Bootstraps 30 sector-6 stars, split into 10 quiet, 10 mid and 10 variable, to test three things: (1) the per-point σ calibration, (2) the off-diagonal noise correlation of `CorrelationStructure`, and (3) the analytic transit-depth uncertainty. It writes `correlation_bootstrap.json`. `hierarchical.py` cites it for adopting the identity covariance model.

**Walkthrough:**
- `L1–L23` Docstring describing TESTs 1–3, called "each publishable".
- `L24–L43` Imports and constants: `N_STARS=30`, `N_BOOTSTRAP=100`, and `DATA_DIR` (missing).
- `L46–L69` `load_stars_ranked(n)`. Uses the first n+200 files and requires more than 1000 points. `var = IQR/median` (raw flux). The stars are sorted by `var`.
- `L72–L87` `detrend_one`. Per-star `hierarchical_detrend(cadence 2, return_correlation=…)`, returning numpy det, trend and unc, plus `corr`.
- `L90–L104` `run()` setup.
  - `rng(42)`. The subsets are `stars[:10]`, `stars[n//3 : n//3+10]` and `stars[-10:]`, the terciles of 30.
- `L117–L132` Per star: the reference detrend and residuals `det − 1`, with NaN replaced by 0. `unc_frac = unc / median(flux)` converts to relative units (cf. 03-5).
- `L134–L161` TEST 1.
  - 50 probe indices, evenly spaced between `L//10` and `L − L//10`.
  - 100 bootstraps: resample `residuals[finite]` **i.i.d. with replacement**, rebuild `f_boot = trend_ref·(1 + r)` and re-detrend, recording `det_boot` at the probes.
  - `sigma_emp = nanstd` over the bootstraps, compared with `sigma_pred = unc_frac[probe]`. The ratios are pooled. `unc` is **uncalibrated** (the 1.279 factor is not applied).
- `L163–L200` TEST 2.
  - `center = L//2` and lags [1, 2, 5, 10, 25, 50, 100, 200].
  - Each lag is mapped to the **nearest probe** (`argmin |probe_idx − (center+lag)|`) and skipped if that is the centre probe.
  - ρ_emp is the correlation of the two probes' bootstrap values. ρ_an comes from `corr.correlation_block(unc_frac, [i, j])`.
  - Stores lag = the actual probe spacing, ρ_emp, ρ_an and the difference.
- `L202–L270` TEST 3.
  - Injects 0.5 % (P U(2,6) d, D U(2,4) h) and re-detrends to get `det_inj`, `unc_inj` and `corr_inj`.
  - `in_idx` are the in-transit points. `out_idx` are the finite out-of-transit points, limited to the **200 nearest** to the mean in-transit index.
  - σ_an = `transit_depth_uncertainty(unc_inj, in, out) / median(flux)`.
  - The bootstrap resamples **only the out-of-transit** detrended residuals into `det_boot_inj`. It keeps the in-transit values fixed, does **not** re-detrend, and measures `median(out) − median(in)` over **all** out-of-transit points.
  - σ_emp is the std of those depths, with a minimum of 50 bootstraps. `trend_inj` (L239–L240) is computed and never used.
- `L272–L324` Per-subset summaries: TEST 1 median/IQR ("calibration factor needed"), TEST 2 |diff| by lag, and TEST 3 ratios.
- `L326–L337` Saves `{title, date, n_stars, n_bootstrap, subsets}`.
- **Output** (2026-04-12T07:40), per subset (quiet / mid / variable):
  - TEST 1 median σ_emp/σ_pred: 1.79 / 1.84 / 2.08.
  - TEST 2 lags recorded: **none** / {236: 8, 238: 48} / {236: 8, 238: 8}, i.e. 0, 7 and 2 contributing stars with 8 identical entries each. ρ_an = 0 everywhere. ρ_emp takes values such as −0.052 repeated 8 times.
  - TEST 3 median ratio: 0.023 / 0.022 / 0.024. σ_emp is 1.8–481 ppm (median 11) and σ_an is 82–34,687 ppm (median 493); the variable subset spans most of that range. *(Corrected in verification: was "σ_emp ≈ 4–74 ppm vs σ_an ≈ 200–3400 ppm".)*

**Issues:**

### 12-29 🔴 TEST 2 never measures lags 1–200 and uses i.i.d. resampling, yet the library cites it for "ρ ≈ 0 at all lags from 1 to 300"
**Verification:** ✅ Verified.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/12-29.py`. (A) It runs the script's exact probe/lag code (L136-L173) for every L from 10,000 to 20,000. (B) It counts the JSON entries. (C) It builds a synthetic 14,500-point light curve with a running-median detrender (W = 469, whose trend errors are correlated by construction) and applies the same i.i.d. `rng.choice` bootstrap ×100. A: every star gives 0, 1 or 8 entries, all for the same probe pair. Recorded lags are 163–399, so lags 1–100 are never measured for any L, and lag 200 only when the probe spacing happens to be ≈ 200 (0 entries at L = 14,500). B: quiet 0, mid 56 (7 distinct ρ), variable 16 (2 distinct), with ρ_an ≡ 0. C: the bootstrap ρ of detrended flux is −0.09 to +0.09 at lags 1/10/100/237, both for white noise and for AR(1) residuals with a true lag-1 autocorrelation of 0.89. The trend-error ρ is 0.998/0.96/0.68/0.32, and trend-error variance is ≈ 0.4 % of detrended variance, so the test returns ρ ≈ 0 whatever the truth. Nuance: `HUMI-VALIDATION.md` §16 shows a 200-draw table over lags 1–300 that the current script (100 draws, lags ≤ 200) cannot produce. It probably came from an earlier, overwritten version of this untracked file; if that version used the same i.i.d. flux-correlation design, it is equally blind.
- **Why the probes miss the lags.** `linspace(L//10, L-L//10, 50)` (L137) has an even number of points, so no probe sits at `center = L//2`. Probes 24 and 25 straddle the centre about 118 samples on each side. Every lag ≤ 200 therefore maps to the same probe pair, or is skipped when `center_k` is the upper probe.
- **What the JSON holds.** The quiet subset has 0 entries. The mid subset has 56 (48 at lag 238, 8 at lag 236), i.e. 7 stars × 8 identical entries. The variable subset has 16, i.e. 2 stars × 8. `rho_an` is 0.0 everywhere.
- **Resampling.** L142 resamples i.i.d.
- **A second citation site.** The claim is also made in the module docstring, `hierarchical.py` L45-L53 ("30 real TESS stars … rho ~ 0 at all lags from 1 to 300").
- **A separate, unmatched claim.** `HUMI-VALIDATION.md` §12 Test 2 ("60 stars, lag-1 rho = 0.01") cannot come from this script either.
- Location: [correlation_bootstrap.py:L136-L137](../benchmarks/hierarchical/correlation_bootstrap.py#L136), [correlation_bootstrap.py:L166-L173](../benchmarks/hierarchical/correlation_bootstrap.py#L166), [correlation_bootstrap.py:L142](../benchmarks/hierarchical/correlation_bootstrap.py#L142); cited at [hierarchical.py:L139-L156](../torchflat/hierarchical.py#L139) and in the module docstring [hierarchical.py:L45-L53](../torchflat/hierarchical.py#L45)
- Evidence:
  - `probe_idx = np.linspace(margin, L - margin, 50, dtype=int)` gives a spacing of 0.8L/49, about 237 samples for L ≈ 14.5k.
  - `lag_k = np.argmin(np.abs(probe_idx - (center + lag)))` maps every lag ≤ 200 to either the centre probe (skipped) or its neighbour. With 50 probes, none sits at `L//2`; probes 24 and 25 straddle it. The JSON records only lags 236/238. Each contributing star (7 of 10 mid, 2 of 10 variable) adds 8 identical entries, and the quiet subset contributes none.
  - `boot_residuals = rng.choice(residuals[finite], size=..., replace=True)` resamples i.i.d., so any temporal correlation in the residuals is destroyed before re-detrending.
  - The quantity correlated is the detrended **flux** at two points, which is dominated by independent white noise. The shared-window *trend error*, which is what ρ_local = 1 − d/W modelled, is about 1/W of the variance and invisible here.
  - `hierarchical.py`: "Bootstrap validation (benchmarks/hierarchical/correlation_bootstrap.py) … showed that the four-layer cascade … completely decorrelates neighboring points' trend estimates: empirical ρ ≈ 0 at all lags from 1 to 300".
- Why it matters: the claim used to justify the diagonal covariance model is not supported by what this code can measure. The design guarantees ρ ≈ 0 whatever the truth is. For depth uncertainty, the relevant term is the correlated trend error across a transit (common to all in-transit points), and a diagonal model omits it. See also 03-10/03-11.
- Fix:
  - Use a block or circular block bootstrap (block ≫ W), or inject the same noise realisation with a known correlated component.
  - Measure the covariance of **trend errors**: `trend_boot − trend_ref` at dense lags 0…2W around many centres.
  - Stop citing this result in `hierarchical.py` until it is redone.

### 12-30 🟠 TEST 3 cannot compare like with like: in-transit points are fixed, nothing is re-detrended, and the out-of-transit sets differ, so the ratio of 0.02 is meaningless
**Verification:** ✅ Verified — L248-L251 overwrite only the out-of-transit values, and there is no `detrend_one` call inside the bootstrap loop (L242-L258), even though the docstring (L17-L18) says "re-detrend". L224-L228 cap σ_an's out-of-transit set at the 200 nearest points. `trend_inj` (L239-L240) is unused. Corrected ranges from the JSON: σ_emp 1.8–481 ppm (median 11) and σ_an 82–34,687 ppm (median 493), not "4–74 vs 200–3400". The median ratios are 0.023, 0.022 and 0.024.
- Location: [correlation_bootstrap.py:L223-L228](../benchmarks/hierarchical/correlation_bootstrap.py#L223), [correlation_bootstrap.py:L238-L258](../benchmarks/hierarchical/correlation_bootstrap.py#L238)
- Evidence: `det_boot_inj[oot_positions] = 1.0 + boot_res` changes only out-of-transit values, and the in-transit median is identical in every bootstrap. σ_emp then covers only the median of about 14k OOT points (≈ 1.25σ/√14000, a few ppm). σ_an uses only the 200 nearest OOT points and includes the in-transit term. The JSON gives median ratios of 0.023, 0.022 and 0.024, with σ_emp 1.8–481 ppm (median 11) vs σ_an 82–34,687 ppm (median 493). `trend_inj` is dead code.
- Why it matters: the stored `test3_median_ratio` reads as "the analytic depth uncertainty is 40–50× too large", which the design produces by construction. The library docstring's "within ~2x of full-pipeline bootstrap" must come from `depth_uncertainty_bootstrap.py` (batch 13), not from here.
- Fix: resample residuals (block bootstrap) for **all** points, re-inject, re-detrend with the full pipeline, and measure the depth each time with the same in/out sets used for σ_an. Or delete TEST 3.

### 12-31 🟠 TEST 1 compares a global, non-robust bootstrap std with a local upper-RMS, and prints it as a "calibration factor"
**Verification:** ✅ Verified, with one correction. L142 resamples `residuals[finite]`, so the NaN→0 fill at L127 is **not** in the bootstrap pool; the evidence below has been amended. Everything else holds: `nanstd` over i.i.d. draws from the global pool (L156), compared with `unc_ref/median` without the 1.279 factor (L132, L157), and the "calibration factor needed" printout at L284. The ratios are 1.79/1.84/2.08. `HUMI-VALIDATION.md` §12 then claims "Corrected by sigma_calibration = 2.0", while the library uses 1.279.
- Location: [correlation_bootstrap.py:L140-L161](../benchmarks/hierarchical/correlation_bootstrap.py#L140), [correlation_bootstrap.py:L282-L284](../benchmarks/hierarchical/correlation_bootstrap.py#L282)
- Evidence: under i.i.d. resampling every probe sees draws from the same global residual pool, so `sigma_emp` is about the global `np.nanstd` of `det − 1`. That std includes flares and edge residuals. The NaN→0 fill (L127) is excluded, because L142 draws only from `residuals[finite]`. It is compared with the local upper-RMS `unc`, without the 1.279 factor. The script prints `=> calibration factor needed: {np.median(sr):.2f}x`, which gives 1.79–2.08.
- Why it matters: this contradicts the library's static 1.279 (03-4), yet neither number comes from a sound calibration. Here the ratio mixes robust against non-robust scale and local against global scatter, and it cannot test per-point variation in σ.
- Fix: compare `unc` with a *local* robust scatter of the out-of-transit residuals (1.4826·MAD in a sliding window), or use z-scores `(det − 1)/unc` and check that MAD(z) = 1. Drop the "calibration factor" printout.

**Improvements:** The whole script can be replaced by a z-score calibration check (TEST 1) plus a proper end-to-end depth bootstrap (TEST 3), which `depth_uncertainty_bootstrap.py` already attempts. Delete TEST 2 or redo it as described in 12-29.

**Paper / referee relevance:** H-UMI only. It is relevant to any future H-UMI paper claiming calibrated uncertainties. For the UMI revision it is a reminder not to claim a correlated or uncorrelated noise model without a block bootstrap. It connects to R9/R17 through the question of the noise model behind the detection statistics.

---

## Cross-file observations

- **External input is gone, and five scripts would overwrite untracked results with empty ones.** All 10 scripts hard-code `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6`, which no longer exists. On re-run, `accuracy_combos`, `accuracy_npass`, `accuracy_options`, `bottleneck_decomposition` and `celerite_comparison` rewrite their JSON with empty results (12-2). The rest crash. `results/hierarchical/` (26 files) is untracked. `celerite2` is missing from the project venv (12-25).
- **No code version is recorded anywhere.** `torchflat/hierarchical.py` is untracked, and no JSON stores a git hash, file hash or configuration of the library. The same 100 injections gave H-UMI 19.9 % (09:56) and 14.6 % (11:50) on 2026-04-08 (12-22). The `accuracy_*` "baseline" rows used the pre-cascade `hierarchical_detrend`, so re-running them today would change the baseline. Every H-UMI number in `HUMI-VALIDATION.md` and `PHASE-3-SUMMARY.md` therefore corresponds to an unrecoverable code state.
- **Copy-pasted helpers drift apart.** `load_stars` appears 10 times with different rules: `>500` / `>1000` / `≥1000` points; `[:n+200]` cap vs uncapped; with or without the `PDCSAP_FLUX_ERR` filter; float32 vs float64. `measure_depth` appears 10 times, `prep` 4 times, and the batched-UMI bucketing twice (`add_hier…:L81`, `bias_correction.py:L69`). The QUALITY mask `3455` is inlined everywhere instead of importing `_utils.TESS_QUALITY_BITMASK`, and it inherits the missing ManualExclude bit (01-5). One `benchmarks/hierarchical/_common.py` would remove about 400 lines.
- **Inconsistent defaults across the H-UMI API trap the benchmarks.** The cval defaults are `layer1_local` 5.0, `layer1_informed` 5.0 and `hierarchical_detrend` 3.0. Every script that re-assembles the pipeline from layers without passing `cval` silently mixes 3 and 5 (12-5, 12-8). `W=469` is hard-coded in three scripts instead of being derived from `window_length_days` and the cadence. UMI runs at 0.5 d / cval 5 and H-UMI at 0.65 d / cval 3 in every head-to-head (10-14).
- **The same methodological weaknesses recur.**
  - Survivorship filtering `rec > 0` is applied per method (unpaired) in 7 scripts.
  - Medians are unpaired, with no CIs or paired tests (12-20, 12-28).
  - Failures are swallowed silently (`except Exception: continue`).
  - Raw, un-normalised e⁻/s flux goes into H-UMI, which makes `_LARGE_UNCERTAINTY=1.0` a real weight (03-6) and the cval classifier a brightness test (12-3).
  - `segment_id` is all zeros, and invalid cadences are deleted rather than masked, so windows and chunks silently span the mid-sector gap.
- **Tuning and evaluation overlap.** The accuracy sweeps tune on the first 100 TIC-sorted sector-6 stars with one geometry (P = 3 d, D = 3 h). The headline 1000-star comparison uses the first 1000 files, which include those 100. There is no hold-out set and no second sector.
- **Referee coverage gaps across the batch.**
  - R1/R2: no script measures detection. All measure depth given the true ephemeris.
  - R3: durations are only 2–5 h. The long (≥ 10 h) transits relevant to a 0.5–0.65 d window are never injected.
  - R6/R7/R11/R18: no magnitude or σ stratification. `var_amp` conflates noise and variability.
  - R9/R17: no script measures median(det) − 1. The two "bias" scripts measure depth bias (12-16, 12-24).
  - R10: the inputs are SPOC 2-min PDCSAP files renamed `tic<id>_s0006.fits`, which blocks exact citation of the data release.
  - R16: no figures are produced in this batch.
- **Positive leads for the revision, already in the stored JSONs.**
  - `wotan_vs_hierarchical.json` reproduces the paper's UMI accuracy row.
  - `celerite_comparison.json` shows that UMI's depth deficit is roughly constant in ppm across depths, which is a direct, data-backed answer to R11/R18.
  - `bias_correction.json` gives a paired 500-star depth-bias distribution for UMI (−182 ppm, IQR 271 ppm at 1000 ppm depth).
- **Dead or obsolete scripts to delete.**
  - `accuracy_combos.py`: buggy and superseded (12-1).
  - `calibrate_bias_slope.py`: crashes and its target constant is gone (12-23).
  - `bench_batched.py`: print-only; its check belongs in tests (12-14).
  - `correlation_bootstrap.py` TEST 2 and TEST 3 (12-29, 12-30).
  - The vanilla celerite path (12-27).

---

## Verification summary

Adversarial verification on 2026-09-22. For every issue, the cited source lines, callers and library code were re-read, and the headline numbers were recomputed from the stored JSONs with short read-only Python one-liners. Nothing was run on the GPU and no source file was modified.

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 12-1 | 🟠 Medium (was 🔴) | ✅ Verified | Stateless `run_pipeline` re-run on identical input. Downgraded because nothing cites `accuracy_combos.json`. |
| 12-2 | 🔴 High | ✅ Verified | `DATA_DIR` missing, and `glob` yields nothing. 5 scripts overwrite; `results/hierarchical/` (26 files) is untracked. |
| 12-3 | 🟠 Medium | ✅ Verified | `scale = 0.6745·upper-RMS` in raw e⁻/s, with a fixed cut of 20. |
| 12-4 | 🟡 Low | ✅ Verified | Silent `except`, unused `SEED`/`L`, Python dilation loop. |
| 12-5 | 🟠 Medium | ✅ Verified | `layer1_informed` default cval 5.0 (L1296); the 1.4 pt is isolated by combos `cascade` = 9.74 %. |
| 12-6 | 🟠 Medium | ✅ Verified | Bias drifts from −8.1 % to +40.2 %; no CI, no n, no hold-out. |
| 12-7 | 🟡 Low | ✅ Verified | JSON keys are `title`, `date` and `results` only. |
| 12-8 | 🟠 Medium | ✅ Verified | Options 2/3/4/6 use informed cval 5; npass `1pass+warm` 8.55 % ≈ option 6 8.67 %. |
| 12-9 | 🟡 Low | ✅ Verified | Unused rng, import and `e`; seed saved; mkdir at import. |
| 12-10 | 🔴 High | ✅ Verified | `bench_all_methods.py:L170` error-of-median vs per-star error. The hard-coded 0.05/0.3 % rows are per-star, so the mismatch is in the other four rows. |
| 12-11 | 🟠 Medium | ✅ Verified | `git diff` shows the stale `hierarchical` column (14.9 %) from 2026-04-08. |
| 12-12 | 🟠 Medium | ✅ Verified (partly overstated) | Unpaired, survivorship and configuration mismatches confirmed. "No transit detection required" is defensible as "no external BLS"; "apples-to-apples" is what is false. |
| 12-13 | 🟡 Low | ✅ Verified | Mixed-provenance timings, 4.0 fallback, misattributed header, `UMI_batched` unlisted. |
| 12-14 | 🟡 Low (was 🟠) | ✅ Verified | Print-only, but L128 prints the max diff, and `tests/test_hierarchical_batch.py` already asserts equivalence. The pooled-gate case is untested. |
| 12-15 | 🟡 Low | ✅ Verified | `>1000` points, `max_batch=50`, comment/code mismatch, nothing saved. |
| 12-16 | 🔴 High | ✅ Verified | Depth bias framed against the −451 ppm baseline offset; `bias_correction` ≡ 0 (L1277). |
| 12-17 | 🟠 Medium | ✅ Verified | UMI (182/271 ppm) would pass both gates; H-UMI IQR 292 > 271. |
| 12-18 | 🟠 Medium | ✅ Verified | `run_all.py` quick (50) and full (500) runs write the same JSON. |
| 12-19 | 🟡 Low | ✅ Verified | `var_amp` = raw IQR/median; unused import; r not saved. |
| 12-20 | 🟠 Medium | ✅ Verified | Paired 13.0/8.6 vs reported 14.6/8.7 at 0.1 %. Worse at 0.2 % (1.2 vs 2.8 pt); at 1 %, B is worse on the paired set. |
| 12-21 | 🟠 Medium | ✅ Verified | 16 garbage `B_recovered` values (−2301 … −39.5) at every depth, silently dropped. Root cause needs a GPU repro. |
| 12-22 | 🟡 Low | ✅ Verified | Median |Δrec| of 54.6 ppm on identical injections; PHASE-3-SUMMARY L253 confirms the W change; "+-" formatting. |
| 12-23 | 🟠 Medium (was 🔴) | ✅ Verified | `_BIAS_SLOPE` is gone, so `AttributeError` at L69. Downgraded: an obsolete script whose cited "no-op" conclusion is analytically correct. |
| 12-24 | 🟠 Medium | ✅ Verified | Additive shift enters depth only via T/(T−b); the "robust" fit is `polyfit`. |
| 12-25 | 🟠 Medium | ✅ Verified | `import celerite2` fails in `.venv312`; not declared in `pyproject.toml`. |
| 12-26 | 🟠 Medium | ✅ Verified | 2.2–43 ms vs "minutes per star" (preprint v2 L86-L88, L566-L567). PHASE-3-SUMMARY L167 caveats only the ideal variant. |
| 12-27 | 🟠 Medium | ✅ Verified | ρ 20 vs 10 d; σ from total scatter; vanilla error 67–99.95 % vs docstring "30–70 %". |
| 12-28 | 🟡 Low | ✅ Verified | Per-method n at 5 % is 100/100/44/100/100 vs reported 44; `rho` has no default. |
| 12-29 | 🔴 High | ✅ Verified | 50 probes straddle `L//2`, so all lags ≤ 200 collapse to one pair (~237 apart); i.i.d. resampling. Also cited in `hierarchical.py` L45-L53. |
| 12-30 | 🟠 Medium | ✅ Verified | OOT-only resample, no re-detrend, different OOT sets. Ranges corrected to 1.8–481 vs 82–34,687 ppm. |
| 12-31 | 🟠 Medium | ✅ Verified (evidence corrected) | NaN→0 fill is not in the pool (L142 draws `residuals[finite]`); the rest holds. |

**Counts:** 31 issues. 31 verified, 0 refuted, 0 unclear. Final severities: 4 🔴 High, 18 🟠 Medium, 9 🟡 Low. Three severities were adjusted: 12-1 and 12-23 High → Medium, 12-14 Medium → Low.

**Walkthrough corrections made in place:**
- `accuracy_options` n at 0.05 % is 81–91, not 88–91.
- `accuracy_options` option 2's docstring says 0.85 d, but the code uses 0.71 d.
- `correlation_bootstrap` TEST 2: 8 entries per *contributing* star; TEST 3 σ ranges corrected.
- 12-31: the NaN fill is not resampled.
- 12-23: the crash-site wording.
- `bench_batched`: the equivalence tests already exist in batch 05.
- Two library line refs corrected: `hierarchical.py` L2022-L2023 and L2071-L2097.

**Coverage:** all ten assigned files have their own section, and every function is walked through. At least three walkthrough statements per file (line ranges, defaults, constants, JSON headlines) were re-checked against the source.

**Referee mapping note:** R18 asks for the magnitude range of "bright stars" and the timescale of the noise metric. The link this batch draws between the constant-ppm depth deficit and R18 is therefore indirect, through magnitude stratification. The direct fit is R11.

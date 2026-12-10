# GPU Transit-Search Pipeline, Phase 1: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the every-star GPU stages of the TorchFlat search pipeline (spec stages 3–9a, 10a). Prove on fresh sector-1 injections, stage by stage, how many more planets the stacked pipeline finds than plain wotan + TLS at matched false-alarm rate.

**Architecture:** New focused modules in `torchflat/`, batched over stars on the GPU. Each stage is a pure function on `[B, L]` or `[B, G]` tensors:
- `biweight.py`: wotan-exact flattener;
- `tls_grid.py`: TLS grids and SDE recipe;
- `gpu_search.py`: matched filter, fold and SDE;
- `prewhiten.py`;
- `vetting.py`;
- `nulls.py`;
- `characterize.py`;
- `search_pipeline.py`: the orchestrator and loop.

A benchmark harness (`benchmarks/pipeline_eval.py`) reuses the X1/E1 loader and injector with fresh seeds and scores every configuration against TLS.

**Tech stack:** Python 3.12, torch (ROCm on the RX 9060 XT; CUDA must also work), numpy. Test-only references: wotan, transitleastsquares 1.32, astropy, batman, exovetter.

**Spec:** `docs/superpowers/specs/2026-10-20-gpu-transit-search-pipeline-design.md` (read it first; §8b holds the rulings R1–R5).

**Out of scope (Phase 2 plan, written after this one's Task 11 report):**
- sector driver (stage 0 download, 11 cross-match, 12 table and plots);
- reused candidate-only tools (9b, 10b);
- H-UMI depth-mode spike;
- spikes for multi-window flattening (spec stage 3c) and the 2-min phase grid (spec §3.1 item 5), run against the Task 11 S4 configuration;
- evaluation-sector pre-registration and run.

## Global Constraints

- Never modify, overwrite or delete anything under `benchmarks/results/`. New runs write to new folders under `benchmarks/results/pipeline/`.
- No `git commit` / `git push` unless the user explicitly asks in that turn. Commit steps below are checkpoints to propose, not to run. Identity: `omarkhan2217 <ok.66677788@gmail.com>`, with no AI co-author lines. Branch: `pipeline`.
- The published UMI path (`torchflat/umi.py` `umi_detrend` defaults and kernel) must stay bit-identical (R5).
- Python environments:
  - GPU/reference: `C:/Users/USER/Desktop/Website/trips-section/Celix/.venv/Scripts/python.exe`
  - CPU unit tests: `D:/TorchFlat/.venv312/Scripts/python.exe`
  - Test-only dependencies must use `pytest.importorskip`.
- Every module works on CPU and GPU (`device` follows the input tensors). GPU-only paths fall back to CPU.
- E1 conventions that the baseline uses:
  - window 0.5 d;
  - break tolerance `BREAK_D = 0.25` d;
  - quality bitmask 3455;
  - TLS period range 0.5 d to half the span;
  - 10-min bins with ≥ 3 cadences;
  - per-segment **mean** normalization.
- Detection: |ΔP|/P < 1 % and epoch within T14/2. Primary metric: pROC over `FAP_GRID = linspace(0.005, 0.05, 10)`, star bootstrap with thresholds re-derived per resample.
- R1: an injection is detected if any candidate matches; a light curve's score is its best candidate's score.
- R2: vetting may veto ≤ 1 % of true FAP-1 % detections overall and ≤ 3 % per Tmag bin.
- R3: development gates use **fresh injection seeds** (`SEED_DEV = 20261020`), never E1's injections.
- Every long run has a `PREREGISTRATION.md` with the true wall-clock time, written before the run, and a missing/error-key report with a 2 % stop rule.

## Review Focus

1. **Light curves with short or empty segments, all-NaN stretches, or fewer valid cells than the longest box.** The search must return "no candidate" for that star and never raise or crash the batch. Test in Task 4.
2. **Batch independence.** A star's result must not depend on which stars share its batch or how it is padded (H-UMI audit 03-2). Tests in Tasks 4 and 9.
3. **Prewhitening eating a real transit.** A deep (S/N 20) P = 1.0 d transit on a variable star must still be found after prewhitening. Test in Task 6.
4. **Null surrogates.**
   - Flares turned into fake dips by inversion would make p-values too small.
   - Real transits leaking into surrogates would make them too conservative.
   - Test in Task 8 with white noise + flares, and white noise + transit.
5. **Silent loss in long multiprocess runs** (GP-search v1). Native worker crashes, hangs and dropped keys must surface as error rows or missing-key reports. Test in Task 10.

---

### Task 1: Mean normalization option

**Files:**
- Modify: `torchflat/search.py:20-28` (`normalize_segments`)
- Test: `tests/test_search.py`

**Interfaces:**
- Produces: `normalize_segments(flux, valid, segment_id, how: str = "median") -> Tensor`, with `how ∈ {"median", "mean"}`. The default stays `"median"` (existing tests).

- [ ] **Step 1: Write failing tests** `test_normalize_segments_mean_gives_unit_mean_per_segment`.
  - Build a positively skewed series (as in `tests/test_x1_norm.py::_skewed`) with 2 segments.
  - Assert that `out[seg == s].mean()` equals 1 within 1e-12 for both segments.
  - Assert that the median is not 1, within 1e-5.
  - Add `test_normalize_segments_rejects_unknown_how` (raises `ValueError`).
- [ ] **Step 2: Run** `.venv312/Scripts/python.exe -m pytest tests/test_search.py -k normalize -q`. Expected: the new tests FAIL (unexpected keyword).
- [ ] **Step 3: Implement** the `how` parameter.
- [ ] **Step 4: Run** the full `tests/test_search.py`. Expected: all pass (one GPU-only skip on CPU).
- [ ] **Step 5: Commit checkpoint:** `feat(search): mean normalisation option for TLS-style chi2`.

### Task 2: Wotan-exact GPU biweight (`torchflat/biweight.py`)

**Files:**
- Create: `torchflat/biweight.py`
- Test: `tests/test_biweight.py`

**Interfaces:**
- Produces: `biweight_detrend(flux, time, valid_mask, segment_id, window_length_days=0.5, cval=5.0, max_iter=10, tol=1e-9, dtype=torch.float64) -> (detrended, trend)`.
  - Shapes are `[B, L]`, the same contract as `umi_detrend`.
  - It must reproduce `wotan.flatten(t[valid], f[valid], method="biweight", window_length=0.5, break_tolerance=0.25, edge_cutoff=0)` exactly as `x1_detection.detrend_biweight` calls it.
  - Window: points within ±window/2 in **time**, inside the same segment. On the full 2-min cadence grid with a valid mask, this is a cadence window over valid points only.
  - Location: wotan's biweight. Read `wotan/slider.py` / `wotan/flatten.py` in the Celix venv for its exact scale (MAD), convergence rule and initial location, and match them.
  - Batched windows via `unfold` (as in the `umi_detrend` fallback). Watch memory; chunk positions if `[B, N, W]` is too large.

- [ ] **Step 1: Write failing tests.**
  - `test_matches_wotan_synthetic`: a 5-day 2-min series with a sinusoid, white noise and two gaps over 0.25 d. Assert `max |trend − wotan_trend| / median ≤ 1e-7`, and that NaN positions are identical.
  - `test_matches_wotan_real_lc`: one sector-1 FITS read via `x1_detection.load_lc`. Skip if the file or wotan is missing. Same assertion on all cadences.
  - `test_batch_independent`: a star alone vs the same star in a batch with a shorter padded star gives an identical trend.
- [ ] **Step 2: Run** with the Celix venv: `-m pytest tests/test_biweight.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `biweight_detrend`.
- [ ] **Step 4: Run.** Expected: PASS on CPU and GPU (parametrize `device`).
- [ ] **Step 5: Benchmark note.** Time 100 sector-1 stars, GPU batched vs wotan. Record ms/star in the docstring header comment.
- [ ] **Step 6: Commit checkpoint:** `feat: wotan-exact GPU biweight`.

### Task 3: TLS grids and SDE recipe (`torchflat/tls_grid.py`)

**Files:**
- Create: `torchflat/tls_grid.py`
- Test: `tests/test_tls_grid.py`

**Interfaces:**
- Produces:
  - `period_grid(time_span: float, period_min: float, period_max: float, R_star=1.0, M_star=1.0, oversampling_factor=3, n_transits_min=2) -> np.ndarray`, sorted ascending;
  - `duration_fraction_limits(periods: np.ndarray, n_points: int) -> tuple[float, float]`, the (min, max) of TLS `duration_grid` as fractions of P;
  - `sde_spectrum(chi2: np.ndarray, oversampling_factor=3) -> tuple[np.ndarray, float]`, which returns `(power, SDE)`, with `SDE_MEDIAN_KERNEL_SIZE = 30`.
- These are ports of `transitleastsquares` 1.32: `grid.period_grid`, `grid.duration_grid`, `stats.spectra`, `helpers.running_median` and `tls_constants` (MIT licence; keep the attribution comment). This avoids a runtime dependency on TLS and numba.

- [ ] **Step 1: Write failing tests** (`importorskip("transitleastsquares")`):
  - `test_period_grid_matches_tls`: spans 13.0 and 27.4 d, period_max = span/2. Compare against `transitleastsquares.grid.period_grid(...)`, sorted, with `allclose(rtol=1e-12)`.
  - `test_duration_limits_match_tls`.
  - `test_sde_matches_tls_spectra`: random chi2 with one dip. Compare SDE and power against `stats.spectra` to 1e-10.
- [ ] **Step 2: Run.** Expected: FAIL (module missing).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit checkpoint:** `feat: TLS period/duration grid and SDE recipe (port)`.

### Task 4: Batched GPU search (`torchflat/gpu_search.py`)

**Files:**
- Create: `torchflat/gpu_search.py`
- Test: `tests/test_gpu_search.py`

**Interfaces:**
- Consumes:
  - `search.bin_to_grid` (per star);
  - Task 3 `period_grid`, `duration_fraction_limits`, `sde_spectrum`.
- Produces:
  - `N_CELLS = (3, 5, 7, 9, 13, 19, 25, 37, 49, 73)` and `STEP = 10/1440`.
  - `grid_residual(t: np.ndarray, y: np.ndarray, common: np.ndarray, seg: np.ndarray) -> (grid_time, resid, grid_seg)`, ported from `benchmarks/gp_search.grid_residual`. It keeps 10-min cells with ≥ 3 cadences and subtracts each segment's mean. Add a test that copies `test_grid_residual_drops_sparse_cells_and_zeroes_segment_means`.
  - `ld_template(n: int, u=(0.4, 0.2)) -> np.ndarray`, the quadratic-LD chord profile, b = 0 (as `spike4_gpu_vs_tls.template`).
  - `matched_filter(resid: Tensor[B,G], n_cells=N_CELLS, template="ld") -> (dip: Tensor[B,K,G], sigma: Tensor[B,K,G], n_finite: Tensor[B])`.
    - White noise with σ = std of finite cells per star.
    - A window needs Σ m² over finite cells ≥ 0.5 of the full template's Σ m².
  - `fold_power(dip, sigma, step, periods: Tensor[P], frac_lo, frac_hi, min_events=2) -> (power: Tensor[B,P], best_k: Tensor[B,P], best_phase: Tensor[B,P])`. Maximum MES over phases and allowed durations; chunked over periods.
  - `gpu_tls_search(grid_time: Tensor[G], resid: Tensor[B,G], period_max: Tensor[B] | float, template="ld", n_peaks=5) -> list[SearchResult]`.
  - `@dataclass SearchResult: sde: float, period: float, t0: float, duration: float, mes: float, depth: float, peaks: list[tuple[period, power, t0, duration]], power: np.ndarray | None`.
    - chi2 = n_finite − max(MES, 0)². SDE via `sde_spectrum`. The chosen peak is `argmax(power)`.
    - Stars with no finite fold return `SearchResult(sde=0, period=nan, …)`.
- The algorithm is the spike-4 version (`scratchpad/spike4_gpu_vs_tls.py`, `ses` + `fold_power` + `search`), vectorized over B, with every star sharing one grid time axis (pad with NaN). Per-star period_max is applied by masking periods above it.

- [ ] **Step 1: Write failing tests.**
  - `test_recovers_injected_ld_transit`: white noise 1e-3 on 27 d, P = 3.21 d, T14 = 2.5 h, depth = 1.2e-3 limb-darkened. Expect |ΔP|/P < 1e-3, epoch within T14/2, SDE > 15.
  - `test_null_sde_is_modest`: pure white noise gives SDE < 9 for 20 seeds, median < 7.
  - `test_short_and_empty_segments_return_no_candidate` (Review Focus 1): a star with < 73 finite cells and a star that is all NaN, batched with a normal star. The first two return `sde == 0` and `isnan(period)`; the third is unaffected.
  - `test_batch_independent` (Review Focus 2): star A alone vs [A, B] with B shorter. Identical `SearchResult` for A within 1e-12.
  - `test_cpu_gpu_parity`: skip without CUDA; agreement within 1e-6.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** on both venvs. Expected: PASS (GPU parity skipped on CPU).
- [ ] **Step 5: Commit checkpoint:** `feat: batched GPU TLS-equivalent search`.

### Task 5: Evaluation harness (`benchmarks/pipeline_eval.py`) + TLS parity gate

**Files:**
- Create: `benchmarks/pipeline_eval.py`, `benchmarks/results/pipeline/README.md`
- Test: `tests/test_pipeline_eval.py`

**Interfaces:**
- Consumes: `x1_detection` (`load_lc`, `make_injection`, `build_sample`, `_tables`, `_threshold`, `FAP_GRID`, `seg_renorm` with `X1_NORM=mean`, `detrend_biweight`, `run_tls`, `bin_lc`).
- Produces the CLI `python benchmarks/pipeline_eval.py {plan,run,analyze} --config NAME --workers N`:
  - `plan`: writes `results/pipeline/<config>/jobs.json`. Same E1 core stars; injections regenerated with `np.random.default_rng([SEED_DEV, tic, k])`; nulls k = 3. It refuses if the folder already holds results.
  - `run`: append-only `runs.jsonl`.
    - Each row: `{tic, k, status, inj, methods: {arm: {score, period, t0, duration, candidates: [...], vetoed: bool}}}`.
    - Per-task try/except writes an error row.
    - `imap_unordered(...).next(timeout=1800)` guards against a dead worker.
  - `analyze`: R1 counting, pROC and FAP-1 % against a baseline arm, star bootstrap (300), missing/error key report with the 2 % stop rule. Writes `analysis_<arm>_vs_<base>.{md,json}`.
- Configs live in a dict `CONFIGS` in the harness. Each config is a list of arms, and each arm is a function `(t, f, valid, seg, star) -> method row`. Task 5 registers:
  - `tls_bw`: the E1 baseline, wotan + mean norm + 10-min bins + TLS, score = SDE;
  - `gpu_bw`: Task 2 `biweight_detrend` + Task 1 mean norm + Task 4 `grid_residual` + Task 4 search, score = SDE.

- [ ] **Step 1: Write failing tests.**
  - `test_analyze_counts_any_candidate_match` (R1): synthetic rows where the second candidate matches the injection count as detected.
  - `test_missing_keys_reported`: a plan with 10 keys and 8 rows reports 2 missing and the stop flag at > 2 %.
  - `test_plan_uses_fresh_seeds`: an injection for (tic, k) differs from E1's for the same key.
  - `test_refuses_existing_results`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Parity gate run.**
  - Write `results/pipeline/parity/PREREGISTRATION.md`.
    - Question: is `gpu_bw` at parity with `tls_bw` on fresh injections?
    - Gate: pROC CI within ±1 pp, and S/N50 within 0.2.
  - Then run `plan` + `run --config parity --workers 10`. TLS is the long arm, about 15.7k TLS runs, a few hours.
  - Then `analyze`.
  - Expected: gate PASS (spike 4 gave −0.01 [−0.79, +0.94]). On FAIL, stop and report; Tasks 6–11 depend on this core.
- [ ] **Step 6: Commit checkpoint:** `feat: pipeline evaluation harness; parity result`.

### Task 6: Noise profile + gated prewhitening (`torchflat/prewhiten.py`)

**Files:**
- Create: `torchflat/prewhiten.py`
- Test: `tests/test_prewhiten.py`

**Interfaces:**
- Produces:
  - `noise_profile(grid_time, resid: Tensor[B,G]) -> dict(sigma: Tensor[B], beta3h: Tensor[B])`. beta3h uses the definition frozen in `results/gp_search_v2/PREREGISTRATION.md` "Stratum definition": MAD of means of consecutive 18 finite cells ÷ (MAD of cells / √18).
  - `prewhiten(grid_time, resid: Tensor[B,G], gate: Tensor[B] (bool), max_sin=5, pmin=0.1, pmax=1.5, fap=1e-3, samples_per_peak=10) -> (resid_pw: Tensor[B,G], removed: list[list[(period, amplitude)]])`.
    - Only gated stars are changed.
    - Lomb–Scargle power with astropy's "standard" normalization. FAP uses astropy's default `method="baluev"`. Port its formula (`astropy.timeseries.periodograms.lombscargle._statistics`).
    - Batched GPU periodogram: start from `h-umi:torchflat/hierarchical.py::_batched_lomb_scargle_peak` and `_fit_sinusoid` (port them, never merge the branch). Sinusoids are fitted by least squares on all finite cells.
- Gate rule used by the pipeline: `beta3h ≥ 1.2`, fixed in spec stage 4.

- [ ] **Step 1: Write failing tests** (`importorskip("astropy")`):
  - `test_peak_and_fap_match_astropy`: 10 random series with and without a sinusoid. The peak frequency matches astropy `autopower` within one grid step; FAP agrees within 5 % relative where FAP > 1e-12; and the remove/stop decision is identical.
  - `test_removes_injected_sinusoids`: two sinusoids (0.4 d, 2e-3 and 0.9 d, 1e-3) plus noise 5e-4. Both are removed, and the residual std is < 1.1 × the noise std.
  - `test_ungated_star_untouched`.
  - `test_deep_short_period_transit_survives` (Review Focus 3): P = 1.0 d, depth 3e-3, T14 2 h on a 0.5-d sinusoid star. After `prewhiten` + the Task 4 search, the transit is recovered (period match) with SDE > 12.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit checkpoint:** `feat: GPU noise profile and gated prewhitening`.

### Task 7: GPU vetting statistics (`torchflat/vetting.py`)

**Files:**
- Create: `torchflat/vetting.py`
- Test: `tests/test_vetting.py`

**Interfaces:**
- Produces:
  - `vet(grid_time, resid: Tensor[B,G], cands: list[list[SearchResult-like (period, t0, duration, depth)]], star_radius, star_logg) -> list[list[dict]]`. Each dict has keys `MS1, MS2, MS3, sine_sig, oddeven_sigma, dur_ratio` and the flags `ms, sine, oddeven, dur`.
  - `vetoed(d) -> bool`, which applies exactly the published thresholds:
    - `MS1 > 1 or MS2 > 2 or MS3 > 4` (Robovetter DR25 model-shift);
    - `sine_sig > 15` (QLP sine);
    - plus `oddeven_sigma > 3` and `dur_ratio > 1.5`, **reported but not vetoing** until Task 11 shows they meet R2.
- The reference implementation is `.superpowers/sdd/detection-research/lit/vet_probe.py::vet` (MS1–3, sine) and `veto/vetostats.py` (odd/even, duration). It is CPU, single candidate, on the 10-min binned flux. The GPU version takes the regular grid.

- [ ] **Step 1: Write failing tests.**
  - `test_matches_reference_on_dev_lcs`. Take 50 E1 null rows and 50 E1 injection rows, regenerated with `x1_detection`, at their stored biweight TLS peaks. Compute `vet_probe.vet` on `bin_lc` flux and `vetting.vet` on the grid. Require identical flags on ≥ 98 % and `|MS1 diff| < 0.2` median.
  - `test_flags_sinusoid_as_sine`: a pure 0.8-d sinusoid "candidate" at P = 0.8 d gives `sine` True.
  - `test_clean_box_transit_passes`: a 5-transit box injection in white noise gives all flags False.
  - `test_matches_exovetter` (`importorskip("exovetter")`): for 20 clean and 20 sinusoid cases the ModShift and sine verdicts agree on ≥ 90 %. This is an informational cross-check; the threshold may be relaxed with a written ruling.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit checkpoint:** `feat: GPU vetting statistics (model-shift, sine, odd/even, duration)`.

### Task 8: Per-star null calibration (`torchflat/nulls.py`)

**Files:**
- Create: `torchflat/nulls.py`
- Test: `tests/test_nulls.py`

**Interfaces:**
- Consumes: Task 4 `gpu_tls_search`.
- Produces:
  - `surrogates(resid: Tensor[G], seg: Tensor[G], mask: Tensor[G], n: int, rng) -> Tensor[n, G]`. The recipe is fixed here (the spec left it to the builder):
    1. Set the cadences in `mask` (the star's candidate transits, ±1 T14) to NaN.
    2. Clip upward 5σ outliers and their next cell (flares) to NaN.
    3. Invert: `−resid`, so remaining dips become bumps the search ignores.
    4. Apply an independent random cyclic shift within each segment, which destroys any residual periodicity across segments.
  - `null_sdes(grid_time, resid, seg, mask, n=200, seed) -> np.ndarray[n]`. Batched search over the surrogates.
  - `pvalue(sde_obs: float, sde_null: np.ndarray) -> float`.
    - Empirical `(1 + #{null ≥ obs}) / (n + 1)`.
    - When `obs > max(null)`, use a generalized Pareto tail fit on the top 20 % of nulls, floored at 1e-6.
    - The pipeline score is `−log10(p)`.

- [ ] **Step 1: Write failing tests.**
  - `test_pvalues_uniform_on_white_noise`: 300 white-noise stars, n = 100 nulls each. KS test of the p-values against uniform, p > 0.01.
  - `test_flares_do_not_create_small_pvalues` (Review Focus 4): the same, plus 3 flares (20σ, exponential tail) per star. The fraction with p < 0.01 is ≤ 0.02.
  - `test_injected_transit_gets_small_pvalue`: S/N 12 transit, with the candidate mask from the search. p < 0.005.
  - `test_transit_masked_from_surrogates`: no surrogate cell inside the mask is finite.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Calibration check on real nulls.** Using the harness from Task 5 with config `nullcal`, apply `null_sdes` to 500 dev-sector null stars. Count the fraction with p < α for α ∈ {0.01, 0.05}. Record it in `results/pipeline/nullcal/` (with a pre-registration). Pass if the fraction is ≤ 1.5 α. If it fails, write a ruling and report it to the user before Task 9.
- [ ] **Step 6: Commit checkpoint:** `feat: per-star null calibration`.

### Task 9: Orchestrator + mask-and-repeat loop (`torchflat/search_pipeline.py`)

**Files:**
- Create: `torchflat/search_pipeline.py`
- Test: `tests/test_search_pipeline.py`

**Interfaces:**
- Consumes: Tasks 1, 2, 4, 6, 7 and 8, plus `umi_detrend` (for the `flattener="umi_a1"` option, `asymmetry=1.0`).
- Produces:
  - `@dataclass PipelineConfig`:
    - `flattener: str = "biweight"` (`"biweight"` = Task 2, or `"umi_a1"`);
    - `prewhiten: bool = True`;
    - `vetting: bool = True`;
    - `nulls: int = 200` (0 = off; the score is then SDE);
    - `max_planets: int = 3`;
    - `sde_floor: float = 7.0`;
    - `template: str = "ld"`.
  - `@dataclass Candidate`: `period, t0, duration, depth, sde, mes, score, pvalue, vet: dict, vetoed: bool, iteration: int`.
  - `search_stars(time: Tensor[B,L], flux: Tensor[B,L], valid: Tensor[B,L], segment_id: Tensor[B,L], period_max: Tensor[B], config: PipelineConfig, star_params: list[dict] | None = None) -> list[list[Candidate]]`.
- Loop per star, batched across the stars still active:
  1. Flatten with `valid & ~mask`.
  2. Mean-normalize.
  3. `grid_residual`.
  4. Run `noise_profile`, then `prewhiten` if enabled (gate `beta3h ≥ 1.2`).
  5. `gpu_tls_search`.
  6. If the SDE is below `sde_floor` or the iteration count has reached `max_planets`, stop.
  7. Otherwise record the candidate, vet it, and add its transits (±1 T14) to `mask`.
  8. Run nulls once per candidate, with the mask holding all of the star's candidates so far.
- Masked cadences are excluded from **both** the trend fit (via `valid & ~mask`) and the next search (set to NaN in the residual), as in standard iterative TLS. Each later candidate is therefore searched without the earlier ones.

- [ ] **Step 1: Write failing tests.**
  - `test_two_planets_found_in_order`: P = 2.1 d (S/N 20) and P = 5.3 d (S/N 12) in white noise. Two candidates come back, matching in order, and the loop stops at iteration 3 with SDE < floor.
  - `test_null_star_returns_no_unvetoed_candidate_above_p001`: white noise, 10 seeds.
  - `test_batch_independence` (Review Focus 2): a star's candidates alone vs in a batch of 4 are identical.
  - `test_config_off_switches`: with prewhiten, vetting and nulls off, the output equals the Task 4 search on the biweight residual for iteration 1.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit checkpoint:** `feat: search pipeline orchestrator with mask-and-repeat loop`.

### Task 10: Depth mode (`torchflat/characterize.py`) + harness hardening

**Files:**
- Create: `torchflat/characterize.py`
- Modify: `benchmarks/pipeline_eval.py`
- Tests: `tests/test_characterize.py`, `tests/test_pipeline_eval.py`

**Interfaces:**
- Produces: `characterize(time, flux, valid, segment_id, cands: list[list[Candidate]], star_radius_rsun) -> list[list[dict(depth, depth_err, rp_earth)]]`.
  - Re-flatten with `umi_detrend(asymmetry=2.0)` (published defaults) with all candidate transits excluded from `valid`.
  - The trend at masked cadences comes from neighbours. Verify that `umi_detrend` returns a finite trend there. If not, linearly interpolate the trend across masked runs ≤ 1 d.
  - WLS box depth as in `h-umi:torchflat/depth_estimator.py::wls_depth_fit` (port; σ = robust out-of-transit scatter).
  - `rp_earth = sqrt(depth) · R★ · 109.08`.

- [ ] **Step 1: Write failing tests.**
  - `test_depth_unbiased_on_injection`: batman LD transit, depth 1e-3, white noise 1e-3, 27 d. Recovered depth within 5 %, with error-bar coverage of 68 % ± 10 % over 200 seeds.
  - `test_masked_trend_finite_inside_transit`.
  - Harness, Review Focus 5: `test_worker_crash_becomes_error_or_missing`. A config whose arm calls `os._exit(1)` for one key gives a run that finishes (timeout path, set to 5 s in the test), and `analyze` lists that key as missing.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit checkpoint:** `feat: candidate depth mode; harness crash handling`.

### Task 11: Development-sector ablation (the Phase 1 result)

**Files:**
- Modify: `benchmarks/pipeline_eval.py` (register configs)
- Create: `benchmarks/results/pipeline/dev_ablation/PREREGISTRATION.md`, then `REPORT.md`

**Interfaces:**
- Consumes: everything above. The baseline arm `tls_bw` rows can be reused from the Task 5 parity run only if the keys and seeds are identical. Otherwise re-run.
- Arms (all on the same fresh-seed dev sample; each row is one config):

| Arm | Flattener | Prewhiten | Vetting | Score | Loop |
|---|---|---|---|---|---|
| `tls_bw` | wotan | – | – | TLS SDE | – |
| `S0` | biweight GPU | – | – | SDE | – |
| `S1` | biweight GPU | ✓ | – | SDE | – |
| `S2` | biweight GPU | ✓ | ✓ | SDE | – |
| `S3` | biweight GPU | ✓ | ✓ | −log10 p (200 nulls) | – |
| `S4` | biweight GPU | ✓ | ✓ | −log10 p | ✓ (3) |
| `S4u` | UMI α=1 | ✓ | ✓ | −log10 p | ✓ |
| `tls_bw+v` | wotan | – | ✓ (CPU reference `vet_probe`) | TLS SDE | – |

The last row is the "matched stages" secondary for the spec's user decision (a).

- [ ] **Step 1: Write the pre-registration** before any run. Include:
  - arms;
  - primary: `S4 − tls_bw` pROC over all core injections;
  - per-stage increments with 95 % lower bound > 0 as adoption gates;
  - R1 and R2 rules;
  - 2 % stop rule;
  - the honest timestamp.
- [ ] **Step 2: Run.**
  - Command: `plan` + `run --config dev_ablation --workers 10`.
  - Record per-arm wall time per star (spec §4).
  - Expected: completes with ≤ 2 % missing or error keys.
- [ ] **Step 3: Analyze.** `analyze --config dev_ablation`. Produce `REPORT.md` with:
  - the per-arm pROC, FAP-1 % efficiency and S/N 3–10 table;
  - increments with CIs;
  - the R2 kill counts per Tmag bin;
  - sector wall-time extrapolation;
  - an honest reading against the pre-registered gates.
- [ ] **Step 4: Adversarial review.** Run an independent review of `REPORT.md` and the harness code (workflow or reviewer subagent) before the user sees the numbers. Fix confirmed defects; re-run only if a defect changes rows.
- [ ] **Step 5: Hand back to the user** with the decision on which stages enter the frozen evaluation pipeline. Then write the Phase 2 plan.

# 04 — Tests: core pipeline

> **Scope.** This is a line-by-line audit of the 13 core-pipeline test files: `tests/__init__.py`, `conftest.py`, `test_utils.py`, `test_quality.py`, `test_normalize.py`, `test_gaps.py`, `test_windows.py`, `test_clipping.py`, `test_batching.py`, `test_highpass.py`, `test_pipeline.py`, `test_degenerate.py` and `test_determinism.py`. Together they hold 116 test functions, which become 117 items after parametrization. All 13 files are **tracked-clean**. They were last touched in `70cc0e7` (v0.9.2, 2026-04-04) or `87721af` (initial pipeline). To judge the tests I read the modules they call: `_utils.py`, `quality.py`, `normalize.py`, `gaps.py`, `windows.py`, `clipping.py`, `batching.py`, `highpass.py` and `pipeline.py` (all tracked-clean), plus `umi.py` and `cli.py` (both modified-uncommitted). I also read `.github/workflows/ci.yml`: CI runs `pytest tests/` on CPU-only torch with `TORCHFLAT_NO_KERNEL=1`. Where a coverage gap looked like it hid a real bug, I checked it with short CPU-only Python snippets run on stdin with `.venv312`. Each snippet took under 5 s, and no repo file was written. Those results are marked **(verified)**. Audit date: 2026-09-22.
> **Severity legend:** 🔴 High = wrong results / crash / data loss / invalid science claim; 🟠 Medium = latent bug, fragile, misleading, reproducibility hazard; 🟡 Low = dead code, style, nit.

## Batch summary

- These files are the unit and integration tests for the original "Track A / Track B" preprocessing pipeline. The chain is quality filter → gap detection → rolling clip → UMI → normalize → windows for Track A, and quality → gaps → conservative clip → FFT high-pass → robust z-score for Track B. The per-module unit tests are mostly well-formed: `masked_median` is fuzzed against `np.median` with exact float64 equality, and the gap and window index tests are exact.
- **Every test input is a clean synthetic star.** Inputs are Gaussian flux around a mean of 1, a 2-min cadence starting at t=0, `quality=0`, no NaN, no NaN time and no transit. None is padded beyond 2x its length. None is fed through the pipeline in the raw-FITS form that `cli.py` and `benchmarks/bench_real_tess.py` actually pass: unfiltered `TIME`/`PDCSAP_FLUX`/`SAP_FLUX`/`QUALITY` columns. As a result, the six confirmed pipeline defects below all pass the full suite.
- 🔴 **Silent truncation (verified).** `bucket_stars` sizes `pad_length` from the *valid* point count, but `assemble_batch` copies the *raw* array and cuts it at `pad_length`. A 20 000-cadence star with 3 000 NaN cadences comes back with only 18 000 points ([04-13](#04-13--silent-truncation-of-raw-light-curves-longer-than-the-bucket-pad_length-untested-verified)).
- 🔴 **Track B is broken on realistic input (verified).**
  - One NaN gap longer than 4 cadences makes 99.8 % of the star's Track B curve NaN.
  - Raw (non-mean-subtracted) SAP flux leaves brick-wall ringing of the DC level at 29x the noise level.
  - The FFT frequency axis for a whole batch uses the cadence of the first star.

  See [04-15](#04-15--fft_highpass-tests-use-only-zero-mean-signals-dc-ringing-dominates-real-sap-input-verified), [04-16](#04-16--nan-flux-at-invalid-positions-poisons-the-whole-fft-verified) and [04-17](#04-17--fast-path-applies-the-first-stars-cadence-to-the-whole-batch-verified).
- 🔴 **The Track A pre-detrend clip erases transits at long cadence (verified).** `rolling_clip` is a two-sided 5σ clip over a fixed 25-*sample* window, which is 12.5 h at 30-min cadence. It removes 100 % of the in-transit points of a 3-h, 1000-ppm transit, and `umi_detrend` then returns NaN at those points. This hits the Kepler / TESS-FFI pipeline path directly. Verification found the same at 2-min cadence for transits shorter than about 26 min (13 samples): a 20-min, 1 % transit is 100 % clipped ([04-10](#04-10--no-transit-preservation-test-for-the-pre-detrend-rolling_clip-transits-are-erased-at-long-cadence-verified)).
- 🔴 **`detect_gaps` breaks on padded or NaN time (verified).** It ignores `valid_mask`. A star with 360–500 valid points gets a median cadence of 0 when padded (verified at n = 450 and n = 500; n = 501 is fine), so every point becomes its own segment and the whole trend is NaN, yet the star is not reported as skipped. One NaN timestamp gives a NaN median, and then no segment boundaries are detected ([04-6](#04-6--detect_gaps-tests-only-use-fully-valid-unpadded-finite-time--hides-three-verified-failures)).
- Many tests cannot fail:
  - The pipeline tests wrap every assertion in `if r is not None`, so they pass even if every star is skipped.
  - `test_curve_length` checks the length of an array the code allocates at that length.
  - `test_batch_size_invariance` cannot see batch effects, because `pad_length` depends on the bucket, not the batch.
  - `test_results_on_cpu` gets CPU inputs, so it is true by construction.
- Dead code is tested while the live code is not:
  - All four `conftest.py` fixtures, including `device` and the transit and gap generators, are used by no test in the repo.
  - `gaps.interpolate_small_gaps` has 7 tests but is never called by production code. The live interpolation is a Python loop in `batching.assemble_batch` with zero tests, and `quality_filter` undoes its effect for quality-flagged gaps (verified).
- The pipeline tests run a configuration the paper does not use. They use the `preprocess_track_a` defaults `asymmetry=1.5`, `biweight_iter=10`, while the paper and CLI default is α = 2.0 and `umi_detrend` uses `n_iter=5`. They also run the CPU fallback only: the `device` fixture is unused and CI is CPU-only. Kernel-versus-fallback parity on NaN-containing input is therefore never tested. On CPU, a 10-cadence NaN gap costs 370 trend points (verified).
- Integration paths with no tests at all:
  - `preprocess_sector(**kwargs)` forwarding: `torchflat umi_detrend --method hierarchical` raises `TypeError` (verified). The `--method` option is an uncommitted working-tree change to `cli.py`.
  - Mission bitmasks: the Kepler preset 8191 never reaches the pipeline, which is hard-coded to the TESS mask 3455.
  - `cli.py`.
- **Referee relevance.** No test in this batch touches transit *detection* (R1/R2). The transit fixture exists but is unused, and no pipeline test *in this batch* asserts anything about depth. Outside the batch, `tests/test_injection.py` checks recovered depth through `preprocess_track_a` within ±50 %, but only with clipping disabled (`clip_sigma=100`). The rolling-clip finding is a concrete R3 issue: the clip window is set in samples, not in time. On R9, `normalize_track_a` divides by the global median, which removes UMI's constant offset from the Track A windows.

---

## `tests/__init__.py` — 0 lines — tracked-clean

**Role:** An empty marker that makes `tests/` a package. Under pytest's default `prepend` import mode, test modules are imported as `tests.test_*` and the repo root goes onto `sys.path`, so `import torchflat` resolves to the checkout (consistent with CI's `pip install -e`).

**Walkthrough:**
- `L0` — the file is empty. Nothing to execute.

**Issues:** None.

**Improvements:** None needed. Keep it: it stops module-name collisions if two test directories ever share a basename.

---

## `tests/conftest.py` — 133 lines — tracked-clean

**Role:** Meant to hold the shared fixtures: a device selector and three synthetic light-curve factories (flat, box-transit, gapped). **No test in the repo requests any of them.** I grepped for fixture names in test signatures and found only matches inside stale `.pyc` files.

**Walkthrough:**
- `L1–L8` Module docstring and imports (`numpy`, `pytest`, `torch`), followed by three blank lines (a cosmetic E303 nit that ruff's default rule set does not flag).
- `L9–L18` `device()` fixture. It returns `torch.device("cuda")` if `torch.cuda.is_available()` (true for both CUDA and ROCm builds), else CPU. It is used by no test. Every pipeline test hard-codes `device="cpu"` instead.
- `L21–L26` Constants. `TESS_CADENCE_DAYS = 2/1440` d (120 s). `BJD_OFFSET = 2457000.0` ("Arbitrary BJD start"). Real TESS `TIME` columns are BTJD = BJD − 2457000, with values around 1300–3500, so this fixture produces absolute BJD around 2.457×10⁶. That matters only if time is ever cast to float32 (resolution ≈ 0.25 d at 2.46×10⁶).
- `L29–L44` `synthetic_flat_lc` factory. `_make(n_points=18000, noise_std=0.001, seed=42)` does the following:
  - seeds `np.random.default_rng(seed)`
  - builds `time` as float64 uniform steps
  - builds `flux = (1 + N(0, noise_std))` as float32
  - sets `quality` to int32 zeros

  18 000 × 2 min = 25 d, about one TESS sector. The noise is **1000 ppm per 2-min cadence**.
- `L47–L74` `synthetic_transit_lc`. `_make(depth=0.01, period=3.0, duration=2/24, n_points=18000, noise_std=0.001, seed=42)` builds on the flat factory:
  - It computes `phase = ((t − t0) % P) / P` and sets `in_transit = phase < duration/P`, giving box transits that **start at t0**. The first transit fills cadences 0–59, right at the light-curve edge where the UMI trend is NaN for the first W//2 = 180 points.
  - That gives 9 transits in 25 d. `flux[in_transit] -= depth` works in place on the float32 array.
- `L77–L133` `synthetic_gapped_lc`. `_make(gap_sizes=None→[2,4,10], n_points, noise_std, seed)` works as follows:
  - `spacing = n // (n_gaps+1)`. It iterates `reversed(enumerate(gap_sizes))` (the comment says "so indices don't shift", but nothing is removed inside the loop, so the order is irrelevant).
  - Gap geometry: `center = spacing*(i+1)`, `start = max(0, center − gs//2)`, `end = min(n, start+gs)`.
  - Gaps of ≤ 4 get `flux = NaN` and `quality = 1`. Bit 1 (AttitudeTweak) is inside 3455, so the pipeline's interpolation would *not* restore these points; see [04-7](#04-7--testinterpolatesmallgaps-covers-dead-code-the-live-interpolation-is-untested-and-undone-by-quality_filter).
  - Gaps of > 4 have their indices removed via `keep_mask`, which leaves a natural time step of gs+1 cadences (ratio 11 for gs = 10, above `GAP_THRESHOLD = 5`).
  - `L127–L129` The comment admits that no time shift is applied. That contradicts the docstring at `L82` ("time shifted forward"), though the behaviour itself is correct.

**Issues:**

### 04-1 🟠 All four shared fixtures are dead; the realistic transit/gap generators and the GPU device fixture are never exercised
**Verification:** ✅ Verified. Nothing in `tests/` requests any of the four fixtures: the grep (exit 1) plus checks for multi-line signatures, `usefixtures` and `getfixturevalue` all come back empty. Correction: the fixture is not the only transit generator. `tests/test_injection.py` and `tests/test_umi.py` inject their own box transits, though only into clean 2-min stars with no NaN or flags. The NaN-gap and quality-flag generator is the one that no test uses.
- Location: [conftest.py:L13](../tests/conftest.py#L13), [conftest.py:L29](../tests/conftest.py#L29), [conftest.py:L47](../tests/conftest.py#L47), [conftest.py:L77](../tests/conftest.py#L77)
- Evidence: `grep -rnE "def test_\w+\([^)]*\b(device|synthetic_\w+)\b" tests/*.py` returns nothing (exit 1). Instead, each test file redefines its own `CADENCE = 2.0/1440.0` and its own `_make_star(s)`.
- Why it matters: The only generators that produce NaN gaps and quality flags are the ones no test uses. Transits are injected elsewhere, in `test_injection.py` and `test_umi.py`, but only into clean input. That is exactly why the pipeline defects in 04-6, 04-10, 04-13, 04-15 and 04-16 go undetected. The `device` fixture also implies GPU coverage that does not exist: even on a GPU workstation, every pipeline test runs the CPU fallback.
- Fix: Either delete the fixtures or, better, use them. Parametrize `test_pipeline`, `test_degenerate` and `test_determinism` over `synthetic_gapped_lc` and `synthetic_transit_lc`, and add a `device` parametrization that skips when CUDA is unavailable.

### 04-2 🟡 Fixture docstring and behaviour mismatches
**Verification:** ✅ Verified. The L82 docstring contradicts the L127–L129 comment. At L68–L69, `phase < duration/period` places transit 1 at cadences 0–59 (2 h / 2 min = 60), which is inside the 180-cadence NaN edge of the trend.
- Location: [conftest.py:L82](../tests/conftest.py#L82), [conftest.py:L127](../tests/conftest.py#L127), [conftest.py:L68](../tests/conftest.py#L68)
- Evidence: The docstring says `"Large gaps (>4 cadences): points removed, time shifted forward."`, while the code says `# Re-insert the time gap ... This is already handled naturally`. Separately, `in_transit = phase < (duration / period)` puts transit 1 at cadences 0–59.
- Why it matters: The docstring is wrong. If the transit fixture is ever used for depth tests, the first transit falls inside the NaN edge of the UMI trend (W//2 = 180 cadences) and will bias any per-transit statistic.
- Fix: Change the docstring to "points removed (creates a time gap)". Add an `epoch` argument to the transit fixture that defaults to `period/2`.

**Improvements:** Put `CADENCE`, `_make_stars` and a "raw-FITS-like" factory in `conftest.py` and delete the seven duplicated copies across the test files. The raw-FITS-like factory should produce NaN TIME, NaN flux runs longer than 4 cadences, desaturation flags every 3–5 d, and a raw length greater than the valid count. Make `BJD_OFFSET` a BTJD-like value (e.g. 1500.0) so it matches real TESS `TIME` columns.

**Paper / referee relevance:** R6/R7: the fixtures fix the noise at 1000 ppm per 2-min cadence (one magnitude only). A magnitude-stratified test would parametrize `noise_std` over roughly 60–10 000 ppm. R13: the fixture's default 1 % depth corresponds to a Jupiter around a Sun-like star; it is unused.

---

## `tests/test_utils.py` — 229 lines — tracked-clean

**Role:** Unit tests for `torchflat._utils`: `masked_median` (the median used by normalization, clipping and the UMI fallback), `pad_to_length`, and the module constants.

**Walkthrough:**
- `L1–L16` Imports (`math`, `numpy`, `pytest`, `torch`) plus `GAP_THRESHOLD`, `MIN_POINTS`, `MIN_SEGMENT_LENGTH`, `QUALITY_BITMASK`, `masked_median` and `pad_to_length`.
- `L24–L72` `TestMaskedMedianBasic` (7 tests):
  - `L27–L32` odd count `[3,1,4,1,5]` → 3; output shape `(1,)`.
  - `L34–L39` even count → 2.5 (checks the NumPy two-middle-average convention).
  - `L41–L46` a masked 999 is ignored → 2.5.
  - `L48–L52` all invalid → NaN.
  - `L54–L58` a single valid value → that value.
  - `L60–L64` two valid values → their mean.
  - `L66–L72` last dimension 0 → shape `(2,)` of NaN (the early-return branch at `_utils.py` L41–43).

  All assertions are exact and meaningful.
- `L75–L106` `TestMaskedMedianNumpyEquivalence.test_matches_numpy_random`. It is parametrized over float64 and float32 and runs 1000 trials each with N = 25, keep probability 0.7 and at least one valid point, all from a seeded `default_rng(12345)`. Float64 uses `approx(expected, abs=0)`: with only `abs` given, pytest ignores `rel`, so this is **exact equality**. Float32 uses `abs=1e-6`. This is a strong test.
- `L109–L167` `TestMaskedMedianBatched`:
  - `L112–L130` 2-D `[8,20]`, exact.
  - `L132–L153` 3-D `[3,10,15]`, exact (the windowed use case).
  - `L155–L167` a different valid count per row.
- `L175–L209` `TestPadToLength`: basic zero padding, no padding needed, NaN pad value, dtype preserved for float32 and float64, and output shape. `L207` uses unseeded `torch.randn`, which is harmless because only the shape is checked.
- `L217–L229` `TestConstants`: pins `QUALITY_BITMASK == 3455`, `MIN_POINTS == 100`, `GAP_THRESHOLD == 5.0` and `MIN_SEGMENT_LENGTH == 50`.

**Issues:**

### 04-3 🟡 The constant tests are change detectors; the pinned TESS bitmask 3455 is non-standard and undocumented
**Verification:** ✅ Verified. `0b0000110101111111` = 1+2+4+8+16+32+64+256+1024+2048 = 3455, so bits 128 and 512 are excluded. L220 only pins the value, and nothing tests `KEPLER_QUALITY_BITMASK`. The comparison with lightkurve's mask (175) comes from memory and was not re-checked, because lightkurve is not installed anywhere on this machine. The practical effect of excluding 128 on real data is verified in 01-5: 301 cadences with `QUALITY=128` are kept.
- Location: [test_utils.py:L219](../tests/test_utils.py#L219)
- Evidence: `assert QUALITY_BITMASK == 3455`. In `_utils.py`, `0b0000110101111111`, so 3455 = 1+2+4+8+16+32+64+256+1024+2048.
- Why it matters:
  - Under the TESS SPOC flag definitions used by lightkurve's `TessQualityFlags`, 3455 **omits bit value 128 (Manual Exclude) and 512 (Impulsive Outlier)**. It **includes** 16 (Argabrightening), 64 (Aperture Cosmic), 256 (Discontinuity), 1024 (Collateral Cosmic) and 2048 (Straylight).
  - lightkurve's `default` mask is 175, which includes 128. I could not cross-check the "hard" mask here because lightkurve is not installed in `.venv312`.
  - For PDCSAP, Manual-Exclude cadences are usually already NaN. For SAP flux (Track B) they are not.
  - The test would pass with any value typed into `_utils.py`. It documents nothing about why 3455 was chosen, and `KEPLER_QUALITY_BITMASK` (8191) is not tested at all.
- Fix: Replace the magic-number pins with behavioural tests, e.g. `quality_filter` rejects 1/2/4/8/32/128 and accepts 4096 for TESS. Cite the flag document in `_utils.py`. Reconsider adding 128.

### 04-4 🟡 `masked_median` is untested for non-finite values at valid positions and for `pad_to_length` edge cases
**Verification:** ✅ Verified. Re-running both cases gives exactly `inf` and `2.0`. In `_utils.py`, `pad_to_length([])` fails on `tensors[0]` (L92), and an over-length tensor fails in the slice assignment at L96.
- Location: [test_utils.py:L24](../tests/test_utils.py#L24), [test_utils.py:L175](../tests/test_utils.py#L175)
- Evidence (verified): `masked_median([[nan, nan, 1, 5]], mask=[[T,T,T,F]])` returns **`inf`**, and `masked_median([[1, 2, nan]], all True)` returns **2.0**, where `np.median` gives NaN. The cause is that `torch.sort` orders NaN after the `+inf` sentinel used for masked values.
- Why it matters: Every production caller today keeps NaN out of `valid`, so this is latent. But the function's contract ("median of valid values") silently returns `inf` or a wrong finite value, and nothing guards it. `pad_to_length([])` raises `IndexError` (`tensors[0]`), and an over-length tensor raises `RuntimeError`; neither is specified.
- Fix: Add `mask = mask & torch.isfinite(x)` inside `masked_median` (one line) and test it. Assert explicit errors for the `pad_to_length` edge cases, or document them.

**Improvements:** The fuzz test is good. Extend it with a CUDA parametrization that is skipped without a GPU. Delete `TestConstants` once behavioural bitmask tests exist.

**Paper / referee relevance:** R10: the paper should state the exact quality mask (3455, and 8191 for Kepler) together with the product (SPOC 2-min PDCSAP). This test is the only place in the batch where the value is recorded.

---

## `tests/test_quality.py` — 74 lines — tracked-clean

**Role:** Unit tests for `quality.quality_filter`: bitmask plus `isfinite(flux)` plus `isfinite(time)` gives the good-point mask.

**Walkthrough:**
- `L1–L5` Imports.
- `L10–L16` `test_clean_data`: `[2,100]` ones, zero quality → all True. The time is an `expand`ed (non-contiguous) view, which is fine.
- `L18–L28` `test_bitmask_rejection`: quality 1 at index 3 and 2 at index 7 → False; index 0 True; sum = 8. The `.item() is False` idiom is correct for bool tensors.
- `L30–L37` NaN flux rejected (sum 4). `L39–L45` +inf flux rejected. `L47–L53` NaN time rejected.
- `L55–L67` Batch dimension: star *i* has bad index *i* → exactly 9 good points per row.
- `L69–L74` `bitmask=0` accepts `quality=255` everywhere.

**Issues:** The file itself has no defects. Its gaps are that only bits 1 and 2 are exercised, and there is no test that bits outside the mask pass (e.g. 128, 512, 4096) or of the Kepler mask. See 04-3 and [04-21](#04-21--preprocess_sector-kwargs-forwarding-and-mission-bitmasks-are-untested-cli---method-hierarchical-crashes-verified): the pipeline never passes a `bitmask`, so the Kepler preset never reaches this function.

**Improvements:** Add one parametrized test over `(bit, expected)` pairs for both missions, plus `-inf` and negative int32 quality values (sign bit).

---

## `tests/test_normalize.py` — 104 lines — tracked-clean

**Role:** Unit tests for `normalize_track_a` (divide by the median, subtract 1, clamp to ±0.5, invalid → 0) and `normalize_track_b` (median/MAD robust z-score, invalid → 0).

**Walkthrough:**
- `L1–L9` Imports (with a double blank at L2–3).
- `L12–L59` `TestNormalizeTrackA`:
  - `L14–L19` constant flux → all zeros.
  - `L21–L29` a 1 % dip on 20/1000 points → asserts `−0.02 < v < −0.005`. The exact answer is −0.01.
  - `L31–L37` a 100x outlier → output within ±0.5 (the clamp).
  - `L39–L45` N(1, 1e-3) → |median| < 1e-3. It is exactly 0 up to rounding.
  - `L47–L52` all invalid → the NaN median is overwritten with 0.
  - `L54–L59` constant levels 1, 2 and 0.5 → all 0 (per-star median).
- `L62–L104` `TestNormalizeTrackB`:
  - `L64–L74` N(0,1), 10 000 points → output MAD ≈ 0.6745 ± 0.05. This confirms the 1.4826 factor.
  - `L76–L81` constant → 0. The comment says `scale clamped to 1e-8*1.4826`, but the code is `(mad*1.4826).clamp(min=1e-8)`, so the scale is 1e-8.
  - `L83–L87` all invalid → 0.
  - `L89–L104` three stars with different location and scale → each centre < 0.1. The scale is not checked.

**Issues:**

### 04-5 🟡 Tolerances are 5–1000x looser than the exact answers, a comment is wrong, and the degenerate scale is untested
**Verification:** ✅ Verified. The exact dip is 0.99/1.0 − 1 = −0.01, and the L80 comment is wrong (the scale is `(mad*1.4826).clamp(min=1e-8)`). Re-running the MAD = 0 case in the default float32 gives a maximum z of **1.00005×10⁵**. The 99 999.99 below is the float64 value; both are about 10⁵.
- Location: [test_normalize.py:L28](../tests/test_normalize.py#L28), [test_normalize.py:L45](../tests/test_normalize.py#L45), [test_normalize.py:L80](../tests/test_normalize.py#L80)
- Evidence: `assert (dip_vals < -0.005).all()` / `> -0.02` where the exact value is 0.99/1.0 − 1 = −0.01. `abs(med.item()) < 0.001` where the exact value is 0. The comment says `scale clamped to 1e-8*1.4826`.
- Why it matters:
  - A 2x regression in depth scaling (e.g. dividing by the wrong median) would still pass.
  - Two degenerate cases are untested. First, `normalize_track_b` with MAD = 0 but some deviating points gives z-scores near 10⁵: 90 points at 1.0 plus 10 at 1.001 → max z ≈ **10⁵** (verified: 99 999.99 in float64, 1.00005×10⁵ in float32). Second, `normalize_track_a` with a median ≤ 0 (e.g. already-detrended input around 0) divides by zero, clamps everything to ±0.5, and fails silently.
- Fix: Use `pytest.approx(-0.01, abs=1e-6)` and `abs=1e-6`. Fix the comment. Add tests for these degenerate cases, and floor Track B's scale at a physically meaningful value, or return NaN and flag the star.

**Improvements:** Collapse the per-star loops into vectorised `torch.testing.assert_close`.

**Paper / referee relevance:** R9/R17: `normalize_track_a` divides by each star's global median. This removes UMI's constant ~−451 ppm (α = 2) or −209 ppm (α = 1.5) offset from the Track A windows. `test_median_near_zero` is effectively a test of that re-centring, and a response to the referee could cite it. Note that the `"detrended"` array returned by the pipeline is *not* re-centred.

---

## `tests/test_gaps.py` — 181 lines — tracked-clean

**Role:** Unit tests for `gaps.detect_gaps` (segment IDs from `dt / median(dt) >= 5`) and `gaps.interpolate_small_gaps` (vectorised linear fill of runs of ≤ 4 invalid points).

**Walkthrough:**
- `L1–L13` Imports, `CADENCE = 2/1440` d, and `_uniform_time(n)` giving `[1,n]` float64 starting at 0.
- `L16–L98` `TestDetectGaps` (7 tests, all with `valid` = all True):
  - `L18–L25` no gaps → all segment 0, cadence ≈ 2 min (rel 1e-6).
  - `L27–L37` one 11-cadence step → segments 0 and 1 at indices 49 and 50.
  - `L39–L52` two 11-cadence steps → three segments.
  - `L54–L62` a 4-cadence step → a single segment.
  - `L64–L73` segment IDs are monotone.
  - `L75–L79` median cadence over 1000 points.
  - `L81–L98` per-star gap counts 0, 1 and 2 → max segment IDs 0, 1 and 2.
- `L101–L181` `TestInterpolateSmallGaps` (7 tests):
  - `L103–L109` no gaps → unchanged.
  - `L111–L125` a 2-gap between 3.0 and 6.0 → 4.0, 5.0.
  - `L127–L141` a 4-gap between 10 and 20 → 12, 14, 16, 18.
  - `L143–L151` a 5-gap is not filled.
  - `L153–L169` gaps at the start or end are not filled.
  - `L171–L181` the inputs are not mutated.

  The assertions are exact.

**Issues:**

### 04-6 🔴 `detect_gaps` tests only use fully valid, unpadded, finite time; hides three verified failures
**Verification:** ✅ Verified. Re-ran on CPU:
- A padded row with n = 450 or n = 500 gets `median_cadence = 0.0` and one segment per point. n = 501 works. For a 1 000-sample bucket the lower median at index 499 is a padding zero whenever n ≤ 500, so the affected range is 360–500 valid points (text corrected).
- End to end, a 450-point star gives `skipped == []`, a 0 % finite trend and 0 windows.
- One NaN timestamp gives `median_cadence = nan`, and a real 21-cadence gap then produces only one segment.

This is the same source defect as 01-7.
**Independent recheck (2nd pass):** ◐ Partially — all three failures reproduce, but "Larger buckets are not affected, because their stars always fill more than half the row" is wrong. The failure condition is raw row length ≤ pad_length/2, where the lower median of the pad−1 `dt` values lands on a padding 0. So a clean 1 000-cadence star (pfl 1 000 → 2 000 bucket, exactly half full) also fails: median 0, 1 000 one-point segments, `skipped == []`, trend 0 % finite, 0 windows. The NaN-time failure is also far broader than an edge case. 30/30 sampled TESS s0001 SPOC files have 815 NaN-`TIME` rows, and 5/5 Kepler files have 255. So every real star loaded by `cli._load_fits` or `bench_real_tess` gets `median_cadence = nan`. On tic114890866 the 1.13-d orbit gap is missed (1 segment instead of 2) and Track B returns 0 non-zero values out of 19 057 valid — `audit/_recheck/04-6.py` (CPU, TORCHFLAT_NO_KERNEL=1; `assemble_batch`→`quality_filter`→`detect_gaps`, `preprocess_track_a/b`, real FITS); n = 360/450/500 in a 1 000 row → median 0.0 and n segments, while n = 501 → 1.389e-3 and 1 segment; the 450-pt star gives `skipped == []`, trend finite 0.0 and 0 `windows_256`, against a 501-pt control with 64 % finite and 2 windows; one NaN time → median nan and 1 segment instead of 2; an all-True and an all-False `valid_mask` give bit-identical output (the mask is dead). 🔴 is proportionate.
- Location: [test_gaps.py:L21](../tests/test_gaps.py#L21) (all tests pass `valid = torch.ones(...)`), source [gaps.py:L36](../torchflat/gaps.py#L36)
- Evidence: The source is `median_cadence = torch.median(dt, dim=-1).values`. It uses neither `valid_mask`, which is accepted but never read, nor a masked median. In the pipeline, rows are zero-padded in *time* ([batching.py:L143](../torchflat/batching.py#L143)). Three failures follow **(verified)**:
  1. **Padded short star.** A 450-point star in a 1000-sample bucket gets `median_cadence = 0.0`: the lower median lands on a padding `dt = 0`. Then `gap_ratio = dt/1e-10`, and **every point becomes its own segment** (450 segments). Run through `preprocess_track_a`, that star is *not* skipped (`skipped == []`), but its trend is 0 % finite and it produces 0 windows. Any star whose post-filter length is in [360, 500] is silently lost: at least the 360-sample segment floor, and at most half the 1000-sample bucket. Larger buckets are not affected, because their stars always fill more than half the row.
  2. **NaN timestamp.** One NaN in `time` gives `median_cadence = nan`. `nan >= 5` is False, so **no segment boundaries are found**, even across a real 20-cadence gap (1 segment instead of 2). UMI windows then straddle real gaps. Track B's `if cadence > 0` is False for NaN, so the output is zeros ([highpass.py:L86](../torchflat/highpass.py#L86)). The pipeline explicitly expects non-finite time (`np.isfinite(t)` in `cpu_prescan`, `torch.isfinite(time)` in `quality_filter`), and `cli.py` and `bench_real_tess.py` pass raw FITS `TIME` columns unfiltered.
  3. `valid_mask` is dead. Invalid cadences contribute to `dt`.
- Why it matters: The output is silently wrong, and nothing is reported in `skipped`. The test design (all-valid, unpadded) cannot detect any of the three.
- Fix: Compute `median_cadence = masked_median(dt, valid_mask[:,1:] & valid_mask[:,:-1])`; this helper already exists and `umi.py` L76–78 already does exactly this. Compute gaps on valid-to-valid steps only. Add tests for a padded row (L < pad/2), a NaN time, and invalid points inside a segment.

### 04-7 🟠 `TestInterpolateSmallGaps` covers dead code; the live interpolation is untested and undone by `quality_filter`
**Verification:** ✅ Verified. A grep finds `interpolate_small_gaps` only at its definition (`gaps.py:L55`) and in `test_gaps.py`, and the body (L75–L132) never reads `time`. Re-ran: `assemble_batch` fills a 3-cadence NaN run with `QUALITY=32` to 1.0, and after `quality_filter` it is still `[False, False, False]`. The paper's tab:speed caption does list "gap handling" (`overleaf/v2/preprint.tex:L473`).
- Location: [test_gaps.py:L101](../tests/test_gaps.py#L101), source [batching.py:L156](../torchflat/batching.py#L156), [pipeline.py:L114](../torchflat/pipeline.py#L114)
- Evidence: `grep -rn interpolate_small_gaps` finds only `gaps.py:55` (the definition) and `test_gaps.py`. The pipeline instead interpolates in a pure-Python `while` loop inside `assemble_batch` (`# CPU gap interpolation`) that has **no test**. That loop leaves `quality` unchanged, and the pipeline then re-applies `quality_filter(flux, time_t, quality_t) & valid_mask`. Verified: a 3-cadence NaN gap flagged with quality 32 (Desat) is still `[False, False, False]` after the pipeline. Only NaN gaps with `quality == 0` (or flags outside the mask) are actually filled. Note also that `interpolate_small_gaps` never uses its `time` argument: the fraction is based on index, which the tests' uniform time cannot reveal.
- Why it matters: The paper's speed table lists "gap handling" as a pipeline stage. The tested implementation is not the one that runs, and the one that runs has no effect on the usual case of flagged momentum-dump cadences.
- Fix: Delete `interpolate_small_gaps` and its tests, or call it from the pipeline (it is vectorised) and delete the Python loop. Decide whether flagged cadences should be interpolated, and if so clear their quality bits. Test the chosen behaviour end-to-end through `preprocess_track_a`.

### 04-8 🟡 A wrong comment and an untested threshold equality in `test_small_gap_not_segment_boundary`
**Verification:** ✅ Verified. `t[50:] += 3*CADENCE` makes the step between indices 49 and 50 equal to 4 cadences. The L55 "(ratio ~3)" is wrong, but the L61 "~4" is right. Verification found a second wrong comment, at L112 (added below).
- Location: [test_gaps.py:L55](../tests/test_gaps.py#L55), [test_gaps.py:L61](../tests/test_gaps.py#L61), [test_gaps.py:L112](../tests/test_gaps.py#L112)
- Evidence: L55 says `# 3-cadence gap (ratio ~3)` and L61 says `# gap ratio ~4 < 5`. The actual step is 4 cadences (ratio 4), so only L55 is wrong. Separately, L112 says `# 2-cadence gap between values 10.0 and 20.0`, but the neighbours are 3.0 and 6.0, as the L121 comment and the assertions show. No test covers ratio exactly 5.0, where `is_large_gap = gap_ratio >= gap_threshold` is inclusive, or a float-rounding case like 4.9999.
- Fix: Correct the comment. Add a parametrized test over ratios `[4, 4.99, 5.0, 5.01]`.

**Improvements:** Once 04-6 is fixed, a single parametrized `detect_gaps` test over (padding, NaN time, invalid points) replaces most of the current seven tests.

---

## `tests/test_windows.py` — 130 lines — tracked-clean

**Role:** Unit tests for `windows.extract_windows`: multi-scale `unfold`, keeping only windows that lie in one segment and are fully valid, with results moved to CPU.

**Walkthrough:**
- `L1–L15` Imports and the helper `_make_simple_data(B, L)`: flux = `arange` (float32), time = `arange` (float64), so **time == index**; all valid; segment 0.
- `L20–L32` Shapes for L = 1024, (256, 128) → 7 windows per star × 2 stars; `window_times` is `[N, 2]`.
- `L34–L48` Segment boundary at 300. The test loops over the returned windows asserting none spans index 300.
- `L50–L56` A single scale → exactly one key. `L58–L63` L = 16 384 → all four `DEFAULT_WINDOW_SCALES` keys present (keys only).
- `L65–L76` Exact content: windows `[0:256]` and `[256:512]`.
- `L78–L88` Star indices are ordered `[0,0,1,1,2,2]`.
- `L90–L98` Window 0 has times (0, 255).
- `L100–L107` L < window → empty tensors.
- `L109–L120` An invalid point at 100 removes window 0 and keeps window 1.
- `L122–L130` Outputs are on CPU.

**Issues:**

### 04-9 🟡 Two tests are vacuous or true by construction
**Verification:** ✅ Verified. With L = 600 and (256, 128), `unfold` gives window starts 0, 128 and 256. Only the first lies within segment 0, so the correct count is 1 and the loop would pass on 0. `_make_simple_data` builds only CPU tensors.
- Location: [test_windows.py:L44](../tests/test_windows.py#L44), [test_windows.py:L122](../tests/test_windows.py#L122)
- Evidence:
  - `for i in range(w["windows"].shape[0]): ... assert not (start_time < 300 and end_time >= 300)` passes if zero windows come back. The correct count is 1: of the 3 windows starting at 0, 128 and 256, only the first lies within segment 0.
  - `test_results_on_cpu` builds its inputs on CPU, so `device.type == "cpu"` holds even if `.cpu()` were removed.
- Fix: Add `assert w["windows"].shape[0] == 1` to the first test. Parametrize the second over CUDA with `skipif(not torch.cuda.is_available())`.

**Improvements:**
- *Tail coverage is not tested or documented.* `unfold` drops the trailing points that do not fill a full stride. For an 18 000-point star at (8192, 2048), windows start at 0…8192, so the last 1 616 points (2.2 d) never appear in any 8192 window. At (256, 128) up to 127 points are dropped. A transit in the tail is invisible at that scale. Add a coverage assertion, or add a final right-aligned window.
- *Every point must be valid.* With quality-flagged cadences not re-validated (04-7), 2048- and 8192-sample windows (2.8 d and 11.4 d) will rarely survive on real TESS data with momentum dumps every few days. A test with a realistic mask would quantify how many windows per scale actually survive.

---

## `tests/test_clipping.py` — 122 lines — tracked-clean

**Role:** Unit tests for `clipping.rolling_clip` (Track A: a 25-sample rolling median, a global MAD from `torch.median`, two-sided 5σ) and `clipping.conservative_clip` (Track B: global median and MAD, 10σ).

**Walkthrough:**
- `L1–L8` Imports.
- `L11–L87` `TestRollingClip`:
  - `L13–L20` 2000 points of N(1, 1e-3) at 5σ → at least 1990 kept.
  - `L22–L33` five +0.1 (100σ) spikes → all clipped.
  - `L35–L40` output shape `[3,500]`.
  - `L42–L49` constant flux → nothing clipped. Despite the test's name, it does not check edge padding.
  - `L51–L59` `test_mad_calculation` computes `masked_median(|N(0,1)|) ≈ 0.6745`. **It never calls `rolling_clip`.**
  - `L61–L80` three noise levels plus a spike on star 1 → spike clipped, other stars keep at least 990/1000.
  - `L82–L87` all invalid → all False.
- `L90–L122` `TestConservativeClip`:
  - `L92–L106` 6σ spikes: asserts only that the 10σ global clip keeps ≥ the count kept by the 5σ rolling clip.
  - `L108–L114` a 500σ flare is clipped.
  - `L116–L122` clean data keeps at least 4990/5000.

**Issues:**

### 04-10 🔴 No transit-preservation test for the pre-detrend `rolling_clip`; transits are erased at long cadence (verified)
**Verification:** ✅ Verified. Re-ran `rolling_clip(sigma=5)`:
- At 30-min cadence, a 3-h, 1000-ppm transit with 100 ppm noise loses all 84 in-transit points.
- At 2-min cadence, a 30-min, 1 % transit loses none.
- **New:** at 2-min cadence, a 20-min, 1 % transit (10 samples, fewer than 13) also loses **100 %** of its points. Short TESS transits are therefore hit as well.

Correction on test coverage: `tests/test_injection.py`, which is tracked and outside this batch, does run depth tests through `preprocess_track_a`, but it passes `clip_sigma=100` to switch this clip off. Its module docstring says the clip "correctly removes deep transits". Its one test at the default clip asserts only that more than 100 points are finite. So no test anywhere checks that transits survive the default clip. This is the same defect as 01-10.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/04-10.py` (`rolling_clip(sigma=5)` on periodic box transits, plus `preprocess_track_a(device="cpu")` at default settings); in-transit points clipped: 2-min cadence → 2 h/1 %/1000 ppm 0 %, 1 h/1 %/200 ppm 0 %, 30 min 0 %, 26 min (13 samples) 0 %, **20 min (10 samples) 100 %**; 30-min cadence → **3 h/1 %/100 ppm 100 %**, **3 h/1000 ppm/100 ppm 100 %**, 6 h (12 samples)/1000 ppm 99.4 %; 10-min cadence, 2 h/2000 ppm/200 ppm → 99.7 %. Out-of-transit clipping is 0 % throughout. The loss requires the per-point depth to exceed about 5σ: 3 h/500 ppm/200 ppm loses only 0.6 %. End to end at 30-min cadence (P = 5 d), the in-transit `detrended` is 100 % NaN and `windows_256` = 0, against 30 windows and a recovered depth of 984 of 1000 ppm with `clip_sigma=100`. By grep, `test_clipping.py` injects only `+=` spikes, and `test_injection.py` disables the clip (`clip_sigma=100`), apart from one test that asserts only >100 finite points. The CLI default `--clip-sigma 5.0` feeds `preprocess_sector` → `rolling_clip`, so 🔴 is proportionate.
- Location: [test_clipping.py:L11](../tests/test_clipping.py#L11), source [clipping.py:L34](../torchflat/clipping.py#L34), [pipeline.py:L116](../torchflat/pipeline.py#L116), [umi.py:L217](../torchflat/umi.py#L217)
- Evidence: `windows = flux.unfold(dimension=1, size=window_size, step=1)` with `window_size=25` **samples**, followed by the two-sided `clip_mask = residuals <= threshold`. The pipeline runs this *before* UMI, and `umi_detrend` returns `NaN` wherever `valid_mask` is False. Verified with `rolling_clip(sigma=5)` on periodic box transits:

  | Cadence | Duration | Depth | Noise | In-transit points clipped |
  |---|---|---|---|---|
  | 2 min | 2 h | 1 % | 1000 ppm | 0 % |
  | 2 min | 1 h | 1 % | 200 ppm | 0 % |
  | **30 min** | **3 h** | **1 %** | **100 ppm** | **100 %** |
  | **30 min** | **3 h** | **1000 ppm** | **100 ppm** | **100 %** |

- Why it matters: At 30-min cadence the 25-sample median spans 12.5 h and cannot follow a transit shorter than ~6 h (fewer than 13 samples). Every in-transit point deeper than 5×MAD-σ is removed from `valid_mask`. The `"detrended"` output is NaN there, the Track A normalised value is 0, and every window containing those points is dropped. `torchflat detrend --mission kepler` and any TESS-SPOC 10-min or 30-min FFI input go through this path. The tests use only upward spikes on flat noise, so the scientifically critical case, preserving downward transits, is never checked.
- Fix: Clip only upward outliers before detrending (transits are downward), or scale `window_size` with cadence (≥ 3× the longest expected transit). Add parametrized tests (cadence × duration × depth) that assert zero in-transit loss. Also confirm that the paper's Kepler figures were made with direct `umi_detrend` calls, not `preprocess_sector`.

### 04-11 🟠 The `rolling_clip` MAD is biased upward by `+inf` fill of invalid points (verified); tests use only all-valid masks
**Verification:** ✅ Verified. `clipping.py` L52–L54 take `torch.median` over all L entries after the `+inf` fill. Re-ran: a +6σ spike is clipped when every point is valid and kept when 40 % are invalid. The 5 000-in-6 000 arithmetic holds: the median lands on the 60th percentile, giving 0.842/0.674 ≈ 1.25.
- Location: [test_clipping.py:L16](../tests/test_clipping.py#L16) (every test has `valid` all True except L82), source [clipping.py:L52–L54](../torchflat/clipping.py#L52)
- Evidence: `res_masked[~valid_mask] = float("inf"); mad = torch.median(res_masked, dim=-1).values`. The median is taken over *all* L entries, so each invalid point shifts it up one rank. Verified: a +6σ spike is clipped with all points valid but **kept** when 40 % of the points are invalid. In the pipeline, bucket padding alone makes points invalid. For example, a 5 000-point star in a 6 000-sample bucket takes its "median" at the 60th percentile of valid residuals, which inflates the threshold by about 0.842/0.674 ≈ 1.25, from 5σ to about 6.2σ. If more than half the points are invalid, MAD = `inf` and nothing is clipped.
- Fix: Use `masked_median(residuals, valid_mask)` (already imported in this module). Add a test with 40 % invalid points.

### 04-12 🟡 Three tests do not test what their names say
**Verification:** ✅ Verified, with one nuance. `test_edge_padding` (constant flux) and `test_mad_calculation` (which only calls `masked_median`) are as described. `test_conservative_wider` is not strictly true "by construction", because the two functions use different centre and MAD estimators. On flat white noise, though, a point rejected at 10σ from the global median is also more than 5σ from the rolling median in essentially every case, so the assertion carries almost no information.
- Location: [test_clipping.py:L42](../tests/test_clipping.py#L42), [test_clipping.py:L51](../tests/test_clipping.py#L51), [test_clipping.py:L92](../tests/test_clipping.py#L92)
- Evidence:
  - `test_edge_padding` uses constant flux, so the residuals are 0 everywhere and the edges are never probed.
  - `test_mad_calculation` only calls `masked_median`, which duplicates `test_utils`.
  - `test_conservative_wider` compares 10σ with 5σ, so ≥ holds for practical purposes. It is not a strict identity, because the estimators differ.
- Fix: Delete `test_mad_calculation`. Rewrite `test_edge_padding` with a linear ramp and a spike at index 2, checking that the replicate padding keeps the ramp and still clips the spike. For `conservative_clip`, assert the exact expected mask on the 6σ spikes (kept at 10σ).

**Improvements:** `segment_id` is documented as "reserved for future use", so the rolling median straddles segment boundaries; add a test once it is used. The even-`window_size` length-fix branch ([clipping.py:L43–L47](../torchflat/clipping.py#L43)) is never exercised.

**Paper / referee relevance:**
- R1/R2/R3: the clip window is set in *samples*, not in time. The paper states the detrending window in time (0.5 d, W = 361 at 2 min) but says nothing about this 25-sample, two-sided 5σ pre-clip in the pipeline.
- For TESS 2-min it is harmless for transits of 30 min or longer (verified), but it removes transits shorter than about 26 min at 2-min cadence (verified for 20 min) and removes Kepler-LC transits entirely.
- If any detection or recovery number in the paper went through `preprocess_track_a`, it must be re-checked.

---

## `tests/test_batching.py` — 142 lines — tracked-clean

**Role:** Unit tests for `batching.py`: the CPU pre-scan (valid count, small-gap insertions, longest segment, degenerate flags), length bucketing, batch assembly (padding plus in-loop gap interpolation), the VRAM estimate, and `compute_max_batch`.

**Walkthrough:**
- `L1–L23` Imports, `CADENCE`, and `_make_star(n, seed)`: time from 0, N(1, 1e-3) float32, zero quality.
- `L26–L64` `TestCpuPrescan`:
  - `L28–L36` clean 18 000-point star → `n_valid == 18000`, not degenerate, `post_filter_length >= n_valid`.
  - `L38–L42` 50 points → `too_few_valid_points`.
  - `L44–L55` segments of 100 (`t[i:] += 20*CADENCE` every 100 points) with `window_samples=360` passed explicitly → `segment_too_short`.
  - `L57–L64` three stars (18 000, 50, 15 000) → flags F, T, F.
- `L67–L91` `TestBucketStars`:
  - `L69–L79` the degenerate star is excluded, leaving 3 stars total.
  - `L81–L91` for each star, `post_filter_length <= pad_length`.
- `L94–L114` `TestAssembleBatch`:
  - `L96–L102` flux is zero past the length (100 and 80 in a 120-sample pad).
  - `L104–L108` `valid_mask` is True only within the length.
  - `L110–L114` `lengths == [100, 200, 150]`.

  Every case has `pad_length > len`.
- `L117–L127` VRAM estimate:
  - monotone in L.
  - `100 MB < estimate_peak_vram(20000, 360) < 500 MB`. It evaluates to 233 675 080 B ≈ 223 MiB, from N_pos = 19 641 and N_pos·W = 7.07 M.
- `L130–L142` `compute_max_batch`:
  - override → 10.
  - 12 GB → 44 versus 6 GB → 22 (both under the cap of 50).
  - CPU → 1.

**Issues:**

### 04-13 🔴 Silent truncation of raw light curves longer than the bucket `pad_length`; untested (verified)
**Verification:** ✅ Verified. Re-ran `cpu_prescan` → `bucket_stars` → `assemble_batch` on a raw 20 000-cadence star with a 3 000-cadence NaN block: `n_valid = 17 000`, `pad_length = 18 000` and `lengths == [18000]`. Both `cli._load_fits` (cli.py:L80–L85) and `bench_real_tess.py:L30–L33` pass the raw columns uncompacted. This is the same defect as 01-13.
**Independent recheck (2nd pass):** ✅ Reproduced (and understated) — `audit/_recheck/04-13.py` (`cpu_prescan`→`bucket_stars`→`assemble_batch`, plus `preprocess_track_b(device="cpu")`, on synthetic data and on 200 real TESS s0001 SPOC files loaded raw, the way `cli._load_fits` loads them). Synthetic: `n_valid` = pfl = 17 000, pad 18 000, `lengths == [18000]`, and the last kept time is 24.999 d against a raw end of 27.776 d. Real: **200/200** stars are truncated in Track A (raw length 20 076, pad 19 000 or less). They lose 1 076–2 076 raw rows, which is 852–2 046 valid cadences (median 992) covering 1.49–2.88 d at the end of the sector. "More than about 1 000 non-valid cadences" is sufficient but not necessary: the 815 NaN-`TIME` rows present in every s0001 file already push pfl below the raw length. Track B buckets on SAP (pad 20 000 for tic114890866) and still drops that star's last 76 valid cadences. All `test_batching.py` `assemble_batch` calls use pad > len (120/150/250). 🔴 is proportionate: silent loss of real data.
- Location: [test_batching.py:L81](../tests/test_batching.py#L81), [test_batching.py:L96](../tests/test_batching.py#L96), source [batching.py:L112](../torchflat/batching.py#L112), [batching.py:L153](../torchflat/batching.py#L153)
- Evidence: `bucket_key = (pfl // bucket_width) * bucket_width + bucket_width` with `post_filter_length = n_valid + n_insertions`, but `assemble_batch` does `L = len(t); n = min(L, pad_length)` on the **raw** array. Verified: raw length 20 000 with 3 000 NaN-flux cadences → `n_valid = 17 000`, `pad_length = 18 000`, and `preprocess_track_a` returns `len(trend) == 18000`. **The last 2 000 cadences are dropped, with no warning.** The invariant `test_bucket_width` checks (`pfl <= pad_length`) holds by construction. The invariant that matters, `len(raw) <= pad_length`, is never tested.
- Why it matters:
  - `cli.py` (`_load_fits`) and `benchmarks/bench_real_tess.py` pass raw SPOC arrays, which routinely contain hundreds to thousands of NaN or flagged cadences. Any star with more than about 1 000 non-valid cadences is guaranteed to lose the tail of its sector; stars sitting low in their bucket lose it with fewer.
  - Transits in the dropped tail disappear from every output.
  - Throughput is essentially unaffected, because cost scales with `pad_length`. So the paper's 154 stars/s figure stands, but those runs produced truncated outputs.
- Fix: Bucket on `len(t)`, or compact each star to its valid points before padding. Add a test with raw length greater than the valid count that asserts `len(result["trend"]) == len(t)`.

### 04-14 🟡 Tautological assertions, and a VRAM test pinned to a retired algorithm
**Verification:** ✅ Verified. Both invariants hold by construction: every counted insertion is `round(gr) − 1 ≥ 1`, and floor + width > value. `estimate_peak_vram(20000, 360) = 233 675 080` and the 12 GB / 6 GB budgets giving 44 / 22 all reproduce. Nuance: the unfold/sort memory model still describes the torch *fallback* on a GPU (`umi.py:L125–L193`, several `[B, N_pos, W]` tensors). It is wrong only for the fused-kernel path.
- Location: [test_batching.py:L36](../tests/test_batching.py#L36), [test_batching.py:L91](../tests/test_batching.py#L91), [test_batching.py:L124](../tests/test_batching.py#L124)
- Evidence:
  - `assert r["post_filter_length"] >= r["n_valid"]` is always true, since the value is `n_valid + n_insertions`.
  - `assert pfl <= b["pad_length"]` is always true, since floor plus width ≥ value.
  - `estimate_peak_vram` documents "biweight detrending … topk_clone", but UMI's fused kernel does no `unfold`. The 100–500 MB range therefore pins a model that no longer matches the GPU path, and `compute_max_batch` caps batches at 50 based on it.
- Fix: Assert exact bucket keys (14 500 → 15 000; 15 500 → 16 000) and exact `n_insertions` for a star with a known 3-cadence time gap. Update or re-derive the VRAM model for the kernel path, and test it against `torch.cuda.max_memory_allocated` in a GPU-only test.

**Improvements:**
- The CPU interpolation loop in `assemble_batch` (L156–L171) is not tested at all (see 04-7). It also hard-codes `QUALITY_BITMASK` (L157), ignoring any mission mask.
- `cpu_prescan`'s `window_samples=360` is the TESS 2-min / 0.5-d value, and the pipeline never overrides it. For Kepler LC it demands 360 × 30 min = 7.5-d contiguous segments, whereas UMI needs only W ≈ 25. `test_degenerate_segment_too_short` passes 360 explicitly, so the default is never questioned.

**Paper / referee relevance:** Speed table (tab:speed, "full pipeline … quality filtering, gap handling …, windowing"): the number was produced through this path on raw sector-6 FITS. After fixing 04-13, re-run it and state explicitly that Track B was skipped (or not).

---

## `tests/test_highpass.py` — 177 lines — tracked-clean

**Role:** Unit tests for `highpass._tukey_window` and `highpass.fft_highpass`. The filter is a per-segment Tukey-tapered brick-wall FFT high-pass at 1/5 d⁻¹ for Track B. Single-segment stars take a batched fast path with power-of-2 zero-padding; multi-segment stars take a per-segment loop.

**Walkthrough:**
- `L1–L11` Imports and `CADENCE`.
- `L14–L49` `TestTukeyWindow`:
  - `L16–L18` α = 0 → ones.
  - `L20–L26` α = 1 → Hann, `0.5(1 − cos(2πk/(n−1)))`.
  - `L28–L30` shape.
  - `L32–L44` α = 0.1, n = 1000 → `w[0] < 0.01`, `w[50] ≈ 1`, `w[500] == 1`, symmetric. The test's `taper_len = int(alpha*n/2)` copies the implementation's formula.
  - `L46–L49` n = 1 → `[1.0]`.
- `L52–L63` `_make_sinusoid(period, n)`: a **zero-mean** unit sinusoid, all valid, segment 0, `med_cad = [CADENCE]`.
- `L65–L73` 10-d sinusoid, n = 20 000 (27.8 d; zero-padded FFT length 32 768) → output/input power < 0.05.
- `L75–L81` 1-d sinusoid, n = 5 000 → power ratio > 0.8.
- `L83–L88` single segment → non-zero output.
- `L90–L100` two segments (slow path) → both non-zero.
- `L102–L124` 10-d signal in segment 0 and 1-d in segment 1 → < 0.1 and > 0.7 respectively. This is the strongest test in the file.
- `L126–L145` three stars with periods 1, 5 and 10 d, all at the **same** cadence → star 0 > 0.7, star 2 < 0.05. Star 1, exactly at the cutoff, is not asserted.
- `L147–L168` white noise, n = 4096. The ratio of power below 0.1 d⁻¹ to power at or above 0.4 d⁻¹ must be < 0.01.
- `L170–L177` all invalid with **finite** flux → all zeros.

**Issues:**

### 04-15 🔴 `fft_highpass` tests use only zero-mean signals; DC ringing dominates real SAP input (verified)
**Verification:** ✅ Verified. Re-ran with L = 18 000, DC 1.0 and 1e-3 noise:
- Mid-segment output std is 3.3×10⁻² over indices 4 000–14 000. The exact figure depends on the region; the audit's 2.87×10⁻² is the same order.
- Maximum |output| is 0.287.
- Subtracting the mean first gives 1.00×10⁻³.

Addition: inside the pipeline the Tukey taper spans the whole `pad_length` row (`highpass.py:L93`), not the star's data. The step from data to zero padding at index n is therefore not tapered at all, which makes the ringing worse for padded rows; see the 903 z figure in 04-17. This is the same defect as 01-16.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/04-15.py` (`fft_highpass` alone, `preprocess_track_b(device="cpu")`, and a real s0001 SAP star). At L = 18 000 with DC 1 + 1e-3 noise, the output std depends on the region: 2.87e-2 over [6000:12000] (the audit's figure), 3.34e-2 over [4000:14000], 8.6e-2 over the whole row, max 0.287. Mean-subtracted, the output std is 9.98e-4. At DC 1e4 with noise 10 the std is 287–334 and the max is 2 872; padded into a 19 000 row, the max is 5 151. Through `preprocess_track_b`, the z-curves of two DC stars with independent noise correlate **1.000** (a deterministic artifact), and a DC star's z-curve correlates only 0.011 with the zero-mean version of the same star. An injected 5σ, 3-h dip gives mean z −0.74 (DC input) against −4.82 (zero-mean input). Real tic114918596 SAP (median 15 004 e/s, NaN rows removed so Track B runs): z std 100.9 raw against 2.67 median-subtracted, max |z| 543 against 62, corr 0.056. By grep, every finite-flux `test_highpass` signal is a zero-mean sinusoid or N(0,1). Caveat: on raw SPOC rows the NaN `TIME` (04-6) zeroes Track B before this matters. 🔴 is proportionate, because this is wrong output from a public API.
- Location: [test_highpass.py:L57](../tests/test_highpass.py#L57), source [highpass.py:L88](../torchflat/highpass.py#L88), [pipeline.py:L215](../torchflat/pipeline.py#L215)
- Evidence: The pipeline passes raw SAP flux straight to `fft_highpass(flux, …)`, with no median subtraction. The filter tapers the DC level (`tapered = batch_flux * taper`), zero-pads it to the next power of 2, and applies a brick-wall mask. The transform of a tapered, padded constant has strong sidelobes above the cutoff that survive the filter as ringing. Verified at L = 18 000 and 2-min cadence:

  | Input | Mid-segment output std | Edge output |
  |---|---|---|
  | DC 1.0, noise 1e-3 | 2.87×10⁻² (29x the noise) | — |
  | Same input, mean subtracted first | 1.00×10⁻³ | — |
  | DC 10⁴, noise 10 | 287 | max about 2 870 (29 % of the flux level) |

- Why it matters: The Track B "anomaly curve" is dominated by a deterministic artifact whose shape is the same for every star of a given length. `normalize_track_b`'s robust z-score does not remove it. The zero-mean sinusoids and white noise in these tests hide it completely.
- Fix: Subtract each segment's masked median before tapering (one line). Add a test with `flux = 1e4 * (1 + 1e-3*noise)` asserting output std within 10 % of the input noise.

### 04-16 🔴 NaN flux at invalid positions poisons the whole FFT (verified)
**Verification:** ✅ Verified. Re-ran: one 10-cadence NaN run marked invalid makes `fft_highpass` output 100 % NaN. Through `preprocess_track_b`, 99.8 % of a 5 000-point star's curve is NaN, exactly as stated. The slow path at L131 uses the same multiply. 01-17 reports the same NaN × 0 mechanism.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/04-16.py` (`fft_highpass` fast and slow paths, `preprocess_track_b(device="cpu")`, 30 real s0001 files). On the fast path, a 10-cadence NaN run marked invalid → output **100 % NaN**; the same input with 0 in place of NaN → 0 % NaN. Through `preprocess_track_b`, the curve is 99.8 % NaN (the 10 invalid positions are 0). A NaN run of 4 is interpolated (0 % NaN), and a run of 5 gives 99.9 % NaN. Nuance: on the slow path, NaN poisons only the segment that contains it (segment 0 0 %, segment 1 100 %). Real data: 30/30 files have a 7-cadence NaN-SAP run among finite-time rows, and tic114918596 with its NaN-`TIME` rows dropped gives a Track B curve that is 99.56 % NaN. With raw rows (as the CLI loads them), 04-6 pre-empts this and the output is all zeros instead. 🔴 is proportionate.
- Location: [test_highpass.py:L171](../tests/test_highpass.py#L171), source [highpass.py:L90](../torchflat/highpass.py#L90), [highpass.py:L131](../torchflat/highpass.py#L131)
- Evidence: `batch_flux = batch_flux * batch_valid.float()`, but NaN × 0 = NaN. `test_all_invalid_no_crash` uses `torch.ones` (finite) flux, so it cannot see this. Verified: one 10-cadence NaN run marked invalid makes `fft_highpass` output **100 % NaN**. Through `preprocess_track_b`, **99.8 %** of the star's curve is NaN; the remaining 0.2 % are the invalid positions overwritten with 0. The pipeline fills only runs of ≤ 4 cadences, so any longer NaN run in raw SPOC SAP flux, which is common, destroys that star's Track B output.
- Fix: `batch_flux = torch.where(batch_valid, batch_flux, 0)` in both paths. Change the test to put NaN at the invalid positions and assert `torch.isfinite(out).all()`.

### 04-17 🟠 The fast path applies the first star's cadence to the whole batch (verified)
**Verification:** ✅ Verified. L85 reads the cadence of `single_indices[0]` only. Re-ran `preprocess_track_b` with a 20-s star first and a 2-min star second, both 5 000 points in the same 6 000-sample bucket. The 2-min star's curve differed from its solo run by up to **903 z**. The size depends on the setup: the audit measured 88 z in its own run, and a zero-mean, unpadded `fft_highpass`-only test gives about 3 z. A NaN cadence on the first star gives all-zero output for the whole batch (verified).
- Location: [test_highpass.py:L137](../tests/test_highpass.py#L137), source [highpass.py:L85](../torchflat/highpass.py#L85)
- Evidence: `cadence = median_cadence_days[single_indices[0]].item()` sets `rfftfreq(n_fft, d=cadence)` for **all** single-segment stars in the batch. `test_batch_dimension` uses `torch.full((B,), CADENCE)`, so all cadences are equal. Verified: the Track B output of a 2-min star changes by up to **88 (z units)** depending on whether a 20-s-cadence star is first in its batch. The verification re-run measured up to 903 z with a different setup. Separately, if the first star's cadence is NaN (04-6), `if cadence > 0` fails and *every* single-segment star in the batch gets zeros.
- Why it matters: Track B results depend on batch composition, e.g. when TESS 20-s and 2-min stars are mixed, or FFI cadences, or Kepler SC and LC.
- Fix: Build a per-star frequency mask, `freqs[None,:] / cadence[:,None]`. Add a mixed-cadence batch test that asserts equality with single-star runs.

### 04-18 🟡 A near-tautological spectrum test, and implementation-mirroring
**Verification:** ✅ Verified. n = 4096 at 2 min spans 5.69 d, so the bin width is 0.176 d⁻¹ and `freqs < 0.1` selects only the DC bin. Because 4096 is already a power of 2, the fast path adds no zero padding. L36 re-derives `int(alpha*n/2)` with the same formula the code uses.
- Location: [test_highpass.py:L150](../tests/test_highpass.py#L150), [test_highpass.py:L36](../tests/test_highpass.py#L36)
- Evidence: With `n = 4096` at 2 min, the frequency resolution is 1/(4096·CADENCE) = 0.176 d⁻¹, so `freqs < 0.1` selects **only the DC bin**. The assertion therefore reduces to "output mean ≈ 0". `taper_len = int(alpha * n / 2)` re-derives the expected value with the same formula as the code.
- Fix: Use n ≥ 20 000 so several bins fall below the cutoff. In the taper test, hard-code the expected taper length (50).

**Improvements:**
- The fast path zero-pads to 2^k but the slow path does not. A star with one stray tiny trailing segment flips to the slow path, and filters differently, with no test of consistency between the two paths.
- Assert star 1 (period = cutoff) explicitly, or drop it.

**Paper / referee relevance:** The paper's speed-table pipeline lists no high-pass stage, which suggests Track B was skipped. If Track B is presented anywhere as a feature (README/API), 04-15, 04-16 and 04-17 must be fixed first.

---

## `tests/test_pipeline.py` — 162 lines — tracked-clean

**Role:** Tier-2 integration tests for `preprocess_track_a`, `preprocess_track_b` and `preprocess_sector`, all on `device="cpu"`. That means the UMI fallback path (`torch.sort` plus PyTorch IRLS) with the pipeline defaults `asymmetry=1.5`, `biweight_iter=10` and `window_length_days=0.5`.

**Walkthrough:**
- `L1–L21` Imports, `CADENCE`, and `_make_stars(n_stars=5, n_points=5000, seed=42)`: N(1, 1e-3) float32, zero quality, time from 0. It generates the same data as `test_determinism._make_stars`. Only the default `n_stars` differs (5 here, 3 there), and every caller passes it explicitly.
- `L24–L84` `TestTrackA`:
  - `L26–L39` three stars → `len(results) == 3`; for each non-None result, the keys `trend`, `detrended`, `windows_256` and `window_times_256` exist.
  - `L41–L52` `test_window_counts`: for each non-None result with key present and more than 0 windows, `w.shape[1] == 256`. **It never checks a count.**
  - `L54–L64` scale (512, 256) → `windows_512` present and `windows_256` absent.
  - `L66–L69` empty input → `([], [])`.
  - `L71–L84` a 50-point star 1 → `results[1] is None` and it appears in `skipped`.
- `L87–L119` `TestTrackB`:
  - `L89–L100` curve and mask shapes are `(20000,)`.
  - `L102–L110` `output_length=20000` → shape `(20000,)`.
  - `L112–L119` `output_length=10000` → shape `(10000,)`, guarded by `if results[0] is not None`.
- `L122–L162` `TestPreprocessSector`:
  - `L124–L146` three dict-stars → `len == 3`; for each truthy entry, `"trend" in r or "track_b_curve" in r`.
  - `L148–L162` a 50-point star → `skipped[0]["index"] == 0`.

**Issues:**

### 04-19 🟠 Vacuous-pass guards: most assertions are skipped if the pipeline returns `None` for every star
**Verification:** ✅ Verified. The guards are at L35, L49, L62, L97, L109, L118 and L145–L146. Correction: a regression that returns `None` for every star would pass **all 10** tests, not 7. The three unguarded tests look only at empty input or at the skipping of a degenerate star. Re-ran one 5 000-point star: it yields exactly 38 `windows_256`, which confirms the proposed count. However, **2 of those 38 windows contain NaN** (180 and 52 values) from the UMI start edge, which stays marked valid (01-9). `test_window_counts` would not catch that either.
- Location: [test_pipeline.py:L35](../tests/test_pipeline.py#L35), [test_pipeline.py:L49](../tests/test_pipeline.py#L49), [test_pipeline.py:L62](../tests/test_pipeline.py#L62), [test_pipeline.py:L97](../tests/test_pipeline.py#L97), [test_pipeline.py:L109](../tests/test_pipeline.py#L109), [test_pipeline.py:L118](../tests/test_pipeline.py#L118), [test_pipeline.py:L146](../tests/test_pipeline.py#L146)
- Evidence:
  - `for r in results: if r is not None: …` appears in every test.
  - `if r is not None and "windows_256" in r: … if w.shape[0] > 0:`
  - `assert "trend" in r or "track_b_curve" in r`
  - In `test_curve_length`, the curve is allocated as `np.zeros(output_length)` ([pipeline.py:L225](../torchflat/pipeline.py#L225)), so the shape check is a tautology.
- Why it matters: A regression that skipped every star, dropped all windows, or silently disabled Track A or Track B would pass all 10 tests: 7 through the guards, and 3 that never look at processed output. Each fixture star is 5 000 clean points and must be processed, so the guards serve no purpose.
- Fix: `assert all(r is not None for r in results)`. Assert the exact window count, `(5000 − 256)//128 + 1 = 38` per star, and assert `np.isfinite(w).all()`. Assert both `"trend"` and `"track_b_curve"` in the combined test. Delete `test_curve_length`, or give it input longer than `output_length`, where truncation actually happens.

### 04-20 🟠 Clean-synthetic inputs only, no numerical assertions, and a non-paper configuration: six verified defects pass
**Verification:** ✅ Verified. Re-ran the CPU pipeline with a 10-cadence NaN run at index 2500: the trend is NaN at exactly **2320–2689** (370 = W + 10 − 1, with W = 361). The defaults check out: `pipeline.py` L42 and L44 (10 iterations, α = 1.5) against `umi.py` L36 and L40 (5, 2.0) and `cli.py` L124 and L130 (2.0, 5). Nuance: "no test injects a transit" holds for `test_pipeline.py` only. `tests/test_injection.py` injects transits through `preprocess_track_a`, with a ±50 % tolerance and clipping disabled. The NaN mechanism is 02-1.
- Location: [test_pipeline.py:L10](../tests/test_pipeline.py#L10), [pipeline.py:L44](../torchflat/pipeline.py#L44)
- Evidence: `_make_stars` produces finite, unflagged, gap-free, transit-free stars. No test asserts a trend or detrended *value*, not even `detrended ≈ 1` for a flat star, and no test injects a transit. `preprocess_track_a(..., biweight_iter: int = 10, ..., asymmetry: float = 1.5)` is exercised, not the paper and CLI defaults of α = 2.0 and 5 iterations (`umi_detrend(n_iter=5, asymmetry=2.0)`). Beyond 04-6, 04-10, 04-13, 04-15, 04-16 and 04-17 (all pass this suite), I verified that on the CPU fallback a single 10-cadence NaN-flux gap makes the trend NaN over indices 2320–2689 (370 points, 12.3 h). The cause is NaN × 0-weight in the IRLS ([umi.py:L187–L190](../torchflat/umi.py#L187)). The kernel path reads `valid_mask` and may behave differently, but CPU/GPU parity on such input is never tested.
- Why it matters: The "Tier 2 pipeline accuracy" named in the module docstring is not actually tested.
- Fix: Add one realistic-input integration test built from the conftest gapped/transit factories plus NaN TIME, flagged cadences, and raw length greater than the valid count. Assert:
  - no truncation;
  - a finite-trend fraction ≥ 1 − (2·W/2 + gap) / L;
  - the recovered transit depth within X ppm;
  - a finite Track B curve.

  Parametrize over `asymmetry ∈ {1.5, 2.0}`.

### 04-21 🟠 `preprocess_sector` kwargs forwarding and mission bitmasks are untested; `cli --method hierarchical` crashes (verified)
**Verification:** ✅ Verified. Re-running the call gives `TypeError: preprocess_track_a() got an unexpected keyword argument 'detrend_method'`. `_build_kwargs` (L165–L181) passes no bitmask. Corrections:
- The subcommand is `torchflat umi_detrend` (`cli.py:L404`), not `detrend`.
- The `detrend_method` injection is at L245–L246, not L244.
- The `--method` option and that injection exist only in the working tree (`git diff HEAD -- torchflat/cli.py`), so released v0.9.22 does not crash this way. The Kepler bitmask gap does exist in HEAD.

These are the same findings as 01-23 and 01-26.
- Location: [test_pipeline.py:L138](../tests/test_pipeline.py#L138), [cli.py:L245](../torchflat/cli.py#L245), [cli.py:L165](../torchflat/cli.py#L165)
- Evidence: `cmd_detrend` sets `kwargs["detrend_method"] = "hierarchical"` when `--method hierarchical` (a valid `choices` value, L120) is given. `preprocess_sector` forwards `**kwargs` to `preprocess_track_a`, which has no `**kwargs`. Verified: `preprocess_sector([], device='cpu', detrend_method='hierarchical')` raises `TypeError: preprocess_track_a() got an unexpected keyword argument 'detrend_method'`. Separately, `_build_kwargs` never passes the mission preset's `bitmask` (8191 for Kepler/K2), and `preprocess_track_a/b` have no `bitmask` parameter. Kepler data run through the CLI is therefore filtered by `cpu_prescan` / `assemble_batch` / `quality_filter` with the TESS mask 3455.
- Fix: Add `test_preprocess_sector_forwards_kwargs` (e.g. `asymmetry=2.0`, and assert it reaches `umi_detrend` via a monkeypatch), plus a `bitmask` parameter threaded through all three call sites and tested with Kepler flags. Either implement `detrend_method` or remove the CLI choice.

**Improvements:** Once the guards are removed, `test_output_format`, `test_window_counts` and `test_single_scale` can be merged into one parametrized test over `window_scales`.

**Paper / referee relevance:**
- R1/R2: There is no detection test anywhere in the suite. The only pipeline-level depth test is `tests/test_injection.py`, outside this batch. It uses a ±50 % tolerance and turns the Track A clip off. The paper's depth-preservation claims therefore rest on benchmark scripts, not on the unit suite.
- R9: The tests run α = 1.5 (bias −209 ppm per `UMI_BIAS_PPM`), while the paper reports α = 2.0 (−451 ppm).
- R10: The fixture keys are `pdcsap_flux` and `sap_flux`. Nothing in the suite identifies the product (SPOC 2-min) the pipeline was validated on.

---

## `tests/test_degenerate.py` — 92 lines — tracked-clean

**Role:** Integration tests showing that `preprocess_track_a` skips or survives degenerate stars (all NaN, too few points, zero MAD, all degenerate, mixed) and logs the skips.

**Walkthrough:**
- `L1–L9` Imports and `CADENCE`.
- `L14–L22` 1 000 points, all NaN → `results[0] is None`, one skipped (`n_valid < 2` branch of `cpu_prescan`).
- `L24–L32` 50 points → `reason == "too_few_valid_points"`.
- `L34–L44` 5 000 points of constant 1.0 → `len(results) == 1`. The comment says it "may produce a result or be skipped".
- `L46–L56` five 50-point stars → all None, five skipped.
- `L58–L66` `caplog` at WARNING on logger `"torchflat"` → some message contains "skipped" (from `pipeline.py:L73`, `"Star %d skipped: …"`).
- `L68–L92` stars valid / 30 points / valid → None only for index 1, and `skipped[0]["index"] == 1`. This test is meaningful.

**Issues:**

### 04-22 🟡 `test_zero_mad_no_crash` accepts any outcome; the "processed but all-NaN" failure mode is untested
**Verification:** ✅ Verified from the code path. For constant flux, the rolling-clip MAD is 0, so the threshold is about 7×10⁻¹⁰ and nothing is clipped. The upper RMS is 0, which is clamped to 1e-10, so the location stays at 1. The test asserts only `len(results) == 1`. A re-run of the 450-point star confirmed it is processed, not skipped, with a 0 % finite trend.
- Location: [test_degenerate.py:L44](../tests/test_degenerate.py#L44)
- Evidence: `# Should not crash; may produce a result or be skipped` and `assert len(results) == 1`. The constant-flux star is in fact processed; with the upper-RMS scale clamped to 1e-10 the location stays 1. The test could assert `np.nanmax(abs(r["detrended"] - 1)) < 1e-6` and a finite fraction of at least (L − W)/L. There is also no test for the degenerate-but-not-skipped star of 04-6: 361–~499 points, all-NaN trend, not in `skipped`.
- Fix: Assert the concrete outcome. Add `test_short_star_is_either_processed_or_skipped`, asserting that `r is None` or `np.isfinite(r["trend"]).any()`.

**Improvements:** Add degenerate cases that match real data: every point flagged but finite, a NaN-only gap longer than 4 cadences, and a single NaN timestamp.

---

## `tests/test_determinism.py` — 57 lines — tracked-clean

**Role:** Reproducibility tests. The same input must give bit-identical Track A output, and the output must not depend on `max_batch`.

**Walkthrough:**
- `L1–L20` Imports, `CADENCE`, and `_make_stars`, a near-copy of `test_pipeline._make_stars`. The differences are the loop variable (`_` instead of `i`), the default `n_stars=3` instead of 5, and the missing docstring.
- `L25–L40` Two identical calls → `assert_array_equal` on `trend`, `detrended` and `windows_256`. A `None` in the first run requires `None` in the second.
- `L42–L57` `max_batch=1` versus `max_batch=10` → `assert_allclose(trend, rtol=1e-5, atol=1e-7, equal_nan=True)`.

**Issues:**

### 04-23 🟠 The batch-size-invariance test cannot fail by construction, and Track B / GPU determinism are untested
**Verification:** ✅ Verified. Three 5 000-point stars all fall in the 6 000 bucket, and the CPU operations work row by row. Correction: Track A *also* depends on batch composition, which the "changes nothing" wording below overstates. `umi_detrend` picks one W per batch, `W = int(win_samples.median())` (`umi.py:L80–L81`, see 02-8), so a batch that mixes cadences changes every star's window. This test gives every star the same cadence, so it cannot see that either. The Track B difference was re-measured at up to 903 z (04-17).
- Location: [test_determinism.py:L42](../tests/test_determinism.py#L42)
- Evidence: All three stars are 5 000 points, so all land in the same bucket with the same `pad_length` (6 000). `pad_length` is set per bucket and not per batch, and `umi_detrend` handles each row independently on CPU. With equal cadences, changing `max_batch` therefore changes nothing that the code could get wrong. The class of batch-composition bug this test is named after actually exists in Track B (04-17, verified differences of 88 z and 903 z), and in Track A through the per-batch W (02-8). Neither can appear with same-cadence stars, and Track B is not tested at all. The run is also CPU-only, so GPU non-determinism (atomics, kernel reductions) is out of scope for CI.
- Fix: Use stars of different lengths *and* cadences, including a multi-segment star. Run both `preprocess_track_a` and `preprocess_track_b`. Add a `device` parametrization that is skipped without CUDA. Remove the `if r1 is None` escape by asserting that every star is processed.

**Improvements:** Reuse the shared `_make_stars` from conftest (see 04-1).

**Paper / referee relevance:** If the paper or README claims deterministic or bit-reproducible output, this suite supports that claim only for the CPU fallback on Track A.

---

## Cross-file observations

- **Duplication.** The following could all move into `conftest.py`, which already has unused factories for this (04-1):
  - `CADENCE = 2.0/1440.0` is defined in 6 of these files (`test_batching`, `test_degenerate`, `test_determinism`, `test_gaps`, `test_highpass`, `test_pipeline`) plus conftest's `TESS_CADENCE_DAYS`. Across `tests/` that makes 13 definitions: 12 files define `CADENCE`, plus conftest.
  - `_make_stars` is identical in `test_pipeline.py` and `test_determinism.py`.
  - `_make_star` in `test_batching.py` is the same generator for a single star.
- **Inconsistent defaults across layers.** The tests exercise only the `pipeline` defaults:

  | Layer | asymmetry (α) | iterations |
  |---|---|---|
  | `umi_detrend` | 2.0 | `n_iter=5` |
  | `preprocess_track_a` | 1.5 | `biweight_iter=10` |
  | `cli --asymmetry` | 2.0 | — |
  | Paper | 2.0 | — |

  `UMI_BIAS_PPM[1.5] = −209` while `UMI_BIAS_PPM[2.0] = −451`.
- **Hard-coded mission assumptions in the pipeline path.** The TESS mask 3455 is fixed in three places: the `cpu_prescan` default, the `assemble_batch` constant at L157, and the `quality_filter` default. `cpu_prescan(window_samples=360)` assumes TESS 2-min with a 0.5-d window. The rolling-clip window is 25 samples at any cadence. None of these is tested at a non-TESS cadence or mask, and the CLI's Kepler/K2 presets never reach them (04-21).
- **Tested code versus running code.**
  - `interpolate_small_gaps` is tested but dead. The live interpolation in `assemble_batch` is untested and ineffective for flagged cadences (04-7).
  - `estimate_peak_vram` models the retired biweight `unfold`/`topk` path (04-14).
  - The `device` fixture is dead, so no pipeline test ever runs the fused kernel. CI (CPU wheel, `TORCHFLAT_NO_KERNEL=1`) also skips `test_kernel.py` entirely via `skipif(not cuda)`.
  - Kernel/fallback parity on NaN-containing inputs is unverified. The CPU fallback loses ±W/2 around any NaN-flux run (04-20).
- **No realistic-input test anywhere in this batch.** Real inputs are exactly what `cli.py` `_load_fits` and `benchmarks/bench_real_tess.py` pass: raw FITS columns with NaN TIME and flux, quality flags, and raw length greater than the valid count. Every 🔴 in this batch (04-6, 04-10, 04-13, 04-15, 04-16) is triggered by such input and passes the current suite. A single small committed fixture would catch all of them: an `.npz` with about 3 000 cadences, a NaN run, a NaN time, desat flags and a 30-min-cadence variant.
- **Untested modules and entry points.**
  - `cli.py` has no tests (the verified `TypeError` in 04-21 would be caught by a smoke test).
  - `cbv.py` has no tests.
  - `hierarchical.py`, `depth_estimator.py` and `ld_detector.py` have tests, but those files are **untracked** and therefore not run in CI.
- **Reproducibility.** Every RNG in these files is seeded (`np.random.default_rng(42/99/12345)`). The only unseeded draw is `torch.randn` in `test_utils.py:L207`, which checks shape only. None of these files contains an absolute path or depends on the external Celix venv or FITS archive.
- **Lint (corrected in verification).** The CI lint step is `ruff check torchflat/ tests/`, with no `[tool.ruff]` section, so only ruff's default rules apply. A ruff 0.15 run is saved in `audit/_state/ruff.txt`. It reports 19 findings in this batch's files:
  - `I001` unsorted imports in `conftest`, `test_gaps`, `test_pipeline`, `test_utils` and `test_windows`.
  - `RUF059` unused unpacked variables: 4 in `test_pipeline`, 4 in `test_highpass`, 3 in `test_gaps`, 1 in `test_degenerate`.
  - `C408` `dict()` calls in `test_determinism`, 2 of them.

  All three codes fall outside ruff's default rules, so CI would not flag them. `_state/pytest_cpu.txt` shows that every test in these 13 files passes on CPU. The 5 failures in that run are all in the H-UMI files.
- **Referee-facing gap.** No test in this batch asserts anything about transit depth or detection, and the conftest transit generator is unused. `test_injection.py` and `test_umi.py`, both outside this batch, inject transits into clean 2-min stars. The pipeline-level check in `test_injection.py` switches clipping off and allows ±50 % depth error. For R1/R2, a small injection-recovery test would give the unit suite a regression guard for the property the paper claims. It would inject into the conftest transit factory at 3–4 noise levels (magnitude proxies) and check recovered depth and SNR. Make its tolerance loose but non-trivial.

---

## Verification summary

Adversarial verification, 2026-09-22. I re-read every cited line in the working tree and grepped the callers. Every numeric claim was re-run on CPU with small synthetic inputs (`.venv312`, `TORCHFLAT_NO_KERNEL=1`, each run under 5 s; no tests, benchmarks or GPU code). No source file was modified.

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 04-1 | 🟠 Medium | ✅ Verified | No test requests any conftest fixture. Corrected: `test_injection.py` and `test_umi.py` inject their own (clean) transits |
| 04-2 | 🟡 Low | ✅ Verified | Docstring and comment disagree; transit 1 falls at cadences 0–59, inside the 180-cadence NaN edge |
| 04-3 | 🟡 Low | ✅ Verified | 3455 excludes 128 and 512 (arithmetic); lightkurve's 175 not re-checked; real-data effect in 01-5 |
| 04-4 | 🟡 Low | ✅ Verified | `inf` and `2.0` reproduced exactly |
| 04-5 | 🟡 Low | ✅ Verified | MAD = 0 gives z ≈ 1.00005×10⁵ in float32 (text clarified) |
| 04-6 | 🔴 High | ✅ Verified | n = 450 and 500 give cadence 0 (n = 501 is fine); range corrected to 360–500; NaN time gives 1 segment; same as 01-7 |
| 04-7 | 🟠 Medium | ✅ Verified | Only the tests call `interpolate_small_gaps`; a QUALITY=32 gap is filled, then re-invalidated |
| 04-8 | 🟡 Low | ✅ Verified | L55 comment wrong (L61 right); second wrong comment found at L112 |
| 04-9 | 🟡 Low | ✅ Verified | Correct count is 1 of 3 window starts; CPU-only inputs |
| 04-10 | 🔴 High | ✅ Verified | 84/84 in-transit points clipped at 30 min; **new:** a 20-min transit at 2 min is also 100 % clipped; `test_injection.py` switches the clip off |
| 04-11 | 🟠 Medium | ✅ Verified | 6σ spike kept with 40 % of points invalid; ×1.25 threshold arithmetic confirmed |
| 04-12 | 🟡 Low | ✅ Verified | Nuance: `test_conservative_wider` is near-certain rather than a strict identity |
| 04-13 | 🔴 High | ✅ Verified | Raw 20 000 cadences → `lengths == [18000]`; same as 01-13 |
| 04-14 | 🟡 Low | ✅ Verified | 233 675 080 B and 44 / 22 reproduced; the VRAM model still fits the GPU fallback path |
| 04-15 | 🔴 High | ✅ Verified | Mid-segment std 3.3×10⁻², max 0.287 at DC 1.0; untapered padding step added; same as 01-16 |
| 04-16 | 🔴 High | ✅ Verified | 100 % NaN from `fft_highpass`; 99.8 % NaN through `preprocess_track_b` |
| 04-17 | 🟠 Medium | ✅ Verified | Up to 903 z through `preprocess_track_b` (size depends on setup); NaN cadence on the first star zeroes the batch |
| 04-18 | 🟡 Low | ✅ Verified | Bin width 0.176 d⁻¹, so the "low-frequency" set is the DC bin only |
| 04-19 | 🟠 Medium | ✅ Verified | Corrected: all 10 tests pass, not 7; 38 windows confirmed, 2 of them contain NaN (01-9) |
| 04-20 | 🟠 Medium | ✅ Verified | NaN trend at 2320–2689 (370 points) reproduced exactly; defaults confirmed |
| 04-21 | 🟠 Medium | ✅ Verified | TypeError reproduced; corrected: subcommand is `umi_detrend`, the line is L245, and the crash exists only in the working tree |
| 04-22 | 🟡 Low | ✅ Verified | Constant star processed; 450-point star processed with a 0 % finite trend and not skipped |
| 04-23 | 🟠 Medium | ✅ Verified | Same bucket, per-row CPU ops; corrected: Track A also depends on batch composition via the per-batch W (02-8) |

**Counts:**
- 23 issues: 23 ✅ verified, 0 ❌ refuted, 0 ⚠️ unclear.
- Final severities: 🔴 High 5 (04-6, 04-10, 04-13, 04-15, 04-16), 🟠 Medium 8, 🟡 Low 10.
- Severity adjustments: none.

**Corrections made in place:**
- 04-6 and the batch summary: the affected range is 360–500 valid points, not 361–~499 (n = 500 is still affected).
- 04-1 and the cross-file section: `test_injection.py` and `test_umi.py` do inject transits. The conftest NaN-gap and flag generator is the one nothing uses.
- 04-10: 2-min transits shorter than about 26 min are also erased. `test_injection.py` passes `clip_sigma=100`, so the default clip is never checked against a transit.
- 04-19: a regression that returns `None` for every star passes all 10 tests, not 7. The windows test also misses NaN inside windows.
- 04-21 and the batch summary: the CLI subcommand is `umi_detrend`; the line is `cli.py:L245–L246`; `--method` is an uncommitted change.
- 04-23: Track A also depends on batch composition through one W per batch.
- 04-17: magnitude re-measured (903 z); 04-5: float32 value added; 04-15: the untapered padding step added.
- 04-8: second wrong comment at `test_gaps.py:L112`.
- Walkthroughs: the two `_make_stars` helpers differ in their default `n_stars` (5 vs 3), so "identical" and "verbatim" were corrected.
- Cross-file: the counts of `CADENCE` definitions are spelled out. The claim that ruff was "not reproducible" is replaced with the saved `_state/ruff.txt` results (19 findings in these files, all outside ruff's default rules). The CI lint command is `ruff check torchflat/ tests/`.

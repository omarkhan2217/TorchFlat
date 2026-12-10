# 05 — Tests: UMI, kernel, injection, depth, LD, hierarchical

> Scope: line-by-line audit of nine test modules: `tests/test_umi.py`, `tests/test_kernel.py`, `tests/test_injection.py`, `tests/test_depth_estimator.py`, `tests/test_ld_detector.py`, `tests/test_hierarchical.py`, `tests/test_hierarchical_batch.py`, `tests/test_hierarchical_correlation.py` and `tests/test_hierarchical_kernel.py` (2,248 lines in total). The first three are tracked and clean. The other six are untracked April-2026 work that tests untracked modules (`torchflat/hierarchical.py`, `depth_estimator.py`, `ld_detector.py`). I read the callees (`umi.py`, `_utils.py`, `_kernel_loader.py`, `pipeline.py`, `clipping.py`, `hierarchical.py`, `ld_detector.py`, `depth_estimator.py`, `csrc/umi_kernel.cu`, `csrc/hierarchical_kernel.cu`) and `.github/workflows/ci.yml` as far as needed to judge the tests. Audit date: 2026-09-22. Severity legend: 🔴 High = wrong results / crash / data loss / invalid science claim; 🟠 Medium = latent bug, fragile, misleading, reproducibility hazard; 🟡 Low = dead code, style, nit.
>
> I did not run any tests. The numbers quoted as "measured" come from short read-only CPU computations: numpy fixed-point iteration of the asymmetric bisquare on 2×10⁶ Gaussian draws, a direct call to `CorrelationStructure.correlation_block`, one `_layer1_local_cpu` call on 5,000 points for each of four seeds, and `wls_depth_fit` / `ld_matched_filter` on synthetic arrays.

## Batch summary

- **No test anywhere compares the fused UMI GPU kernel (`umi_detrend_direct`) with the PyTorch fallback.** `tests/test_kernel.py` says it tests "the custom HIP/CUDA quickselect kernel", but it only calls `masked_median`. That function is pure `torch.sort` and has never dispatched to a kernel in any committed version. `TestKernelMatchesSort` therefore compares sort with sort. The paper's statement that the fallback produces "identical results" (preprint L253) has no test behind it. The two paths also differ in one edge case (what happens when every weight is zero).
- **Tests that never run in CI.** CI installs CPU-only torch and sets `TORCHFLAT_NO_KERNEL=1`. `test_kernel.py` runs 0 of 17 tests there, `test_hierarchical_kernel.py` 2 of 14 and `test_hierarchical_batch.py` 6 of 10. The GPU kernels behind the paper and the H-UMI numbers (UMI direct, hierarchical L1/L2-fused/L3a-fused) have no reference-equivalence test in CI.
- **Tests that fail today.** Four tests fail deterministically against the current code:
  - `test_hierarchical.py::test_transit_flagging` passes a `flux=` keyword that `layer2_supervisor` no longer accepts (TypeError).
  - Three `test_hierarchical_correlation.py` tests still expect the old correlation model. The model is now diagonal with `sigma_calibration=1.279`; I measured a diagonal/σ² ratio of 1.636, and ρ = 0 off the diagonal.
- **CI will break when the untracked files are committed.** All 9 tests in `test_depth_estimator.py` and `test_ld_detector.py` need `batman`, which is not declared in `pyproject.toml`. `ruff check tests/` (CI lint job, default rules E4/E7/E9/F) will flag E702 semicolons and F401 unused imports.
- **No test checks the UMI baseline offset (R9/R17).** For Gaussian noise the asymmetric bisquare pulls the trend upward by 0.408σ (α=2, cval=5), 0.188σ (α=1.5), 0.0007σ (α=1.0), and 0.652σ at H-UMI's cval=3. The ratio 0.188/0.408 = 0.46 matches the `UMI_BIAS_PPM` table (−209/−451 = 0.46). So the "constant −451 ppm" offset is really ≈ −0.41σ per star, which depends on magnitude. Every flat-star tolerance in these tests (1000–10,000 ppm) is loose enough to hide it.
- **The offset directly biases the new LD estimators.** `wls_depth_fit` and `ld_matched_filter` assume the baseline is exactly 1 and fit no baseline term. Measured:
  - A −450 ppm offset turns a 1000 ppm WLS depth into 1449 ppm (+45%).
  - On transit-free white noise, a −410 ppm offset moves the mean LRT from ≈0 to +4.6 (50 d) and +9.0 (27 d, 2-min cadence), with std ≈ 0.94. The shift scales as ≈0.41·√N_in.
  - Benchmarks avoid this by dividing by the median first, but neither the library nor the tests do. This is the quantitative answer to R17.
- **The "science validation" tests are weak.** `test_injection.py`:
  - runs the pipeline at α=1.5 and 10 iterations (the `preprocess_track_a` defaults), not the paper's α=2.0 and 5 iterations;
  - uses 50% relative tolerances and only high-SNR depths (≥10σ per point), and throws away negative recoveries;
  - has one test whose name says it checks that a shallow transit survives clipping, but it only checks that more than 100 of 18,000 points are finite.
  - The pytest cache records a failed `test_depth_recovery_box[0.001]` parametrization that is not in any committed version.
- **Many hierarchical tests are vacuous or rely on seed luck:**
  - The edge-vs-interior uncertainty test (T1.1.3) fails for seed 1; I measured left edge 824 ppm vs interior 871 ppm.
  - The gap and multi-star tests use constant flux, so they cannot see boundary artifacts or batch coupling.
  - Some tests exercise a zero-valued `bias_correction` or the dead `_select_poly_degree`.
  - Several tolerances are 10–25× looser than the docstring or the phase spec says ("200 ppm" in a comment vs `5e-3` in the code; "1 ppm" vs a median below 10 ppm).
- **Batch coupling that no test covers.** `hierarchical_detrend` decides whether to run the cascade from one median over all stars in the batch, so a star's output depends on which other stars share its batch. The batched-vs-per-star tests cannot catch a batched-path crash either: `hierarchical_detrend_batch` catches every exception and falls back to per-star processing, which reproduces the reference exactly.
- **GPU and CPU Layer 1 diverge in ways the only equivalence test (T2.2.1: trend only, median < 100 ppm, float32 vs float64) cannot see:**
  - For an even number of points the kernel returns the upper-middle value as the median, not the average of the two middle values.
  - When no residual is above the trend, the kernel returns uncertainty 1.0; the CPU path returns 0.

---

## `tests/test_umi.py` — 213 lines — tracked-clean

**Role:** Synthetic correctness tests for `torchflat.umi.umi_detrend`: constant flux, sinusoid, outliers, transit, edge NaNs, segments, dtype and batch. Every tensor is created on CPU, so only the unfold + `torch.sort` fallback path runs, both locally and in CI. Last changed in v0.9.2 (`70cc0e7`).

**Walkthrough:**
- `L1` Module docstring ("UMI (Unified Median Iterative) detrending").
- `L3–L8` Imports `math`, `numpy`, `torch`, `umi_detrend`.
- `L10` `CADENCE = 2.0 / 1440.0` (2-min cadence in days).
- `L13–L22` `_make_lc(n_points=5000, noise_std=0.0, seed=42)`:
  - `time` is `[1, L]` float64 starting at 0; `flux` is ones `[1, L]` float64 plus `default_rng(seed)` Gaussian noise.
  - `valid` is all-True bool; `seg_id` is zeros int32.
  - All CPU, one segment, no gaps.
- `L25–L26` `class TestBiweightSynthetic`. The name is left over from the v0.8.0 rename of `test_biweight.py`.
- `L28–L37` `test_constant_flux`: L=5000, float64. The finite trend and detrended values must equal 1.0 within 1e-10. With zero noise, upper-RMS is 0, so the scale is clamped to 1e-10 and every weight is 1.
- `L39–L56` `test_sinusoidal_trend`:
  - L=10,000 (13.9 d), noise-free sinusoid of amplitude 0.01 and period 2 d. RMSE between trend and 1+signal must be below 2e-3, which is 20% of the amplitude.
  - The comment at L54–55 attributes the residual to "default asymmetry=1.5", but the default is 2.0 (`umi.py` L40).
- `L58–L71` `test_outlier_rejection`:
  - σ = 0.001 noise, 5% symmetric ±0.01 (10σ) outliers.
  - Outlier indices come from a second `default_rng(42)`, the same seed as the noise stream (harmless).
  - Asserts max |trend − 1| < 0.002 (2σ). That is loose enough to hide the ≈+0.41σ asymmetric bias.
- `L73–L89` `test_transit_preservation`: σ = 1e-4, 60-cadence (2 h) box of depth 1% at the centre. The mean detrended value in transit must be below 0.995 (≥50% of a 100σ dip kept). Wrapped in an `if numel() > 0` guard.
- `L91–L104` `test_edge_nan_behavior`: recomputes `W = round(0.5/CADENCE) | 1 = 361` and `half_w = 180`. The first and last 180 trend values must be NaN, and `[190, L−190)` finite. This duplicates `umi.py`'s W logic (L80–83).
- `L106–L130` `test_segment_boundary_isolation`: two segments at levels 1.0 and 2.0 with the boundary at index 2000. Only `[190, 1810)` and `[2190, 3810)` are checked, and those windows never reach index 2000 (issue 05-1). Both checks are behind `if numel() > 0` guards.
- `L132–L138` `test_zero_mad_constant`: the same assertion as `test_constant_flux` with L=2000 (duplicate).
- `L140–L151` `test_short_segment_nan`: L=100 < W=361, so `umi_detrend` returns early (`umi.py` L91–93) and everything is NaN. The `min_segment_points` path (L204–211) is never exercised.
- `L153–L159` `test_dtype_float64`: σ = 0.001, trend within 0.01 (10σ).
- `L161–L168` `test_dtype_float32`: float32 flux with float64 time, same 10σ tolerance.
- `L170–L185` `test_batch_dimension`: B=3 at constant levels 1, 2 and 0.5, tolerance 0.001. Every star shares one cadence. The fact that `umi.py` L81 uses a single batch-median W for all stars is untested.
- `L187–L213` `test_float32_vs_float64_divergence`: σ = 0.001, compares float32 and float64 trends. The 99th-percentile relative error must be below 1e-4 (100 ppm), then the result is printed. CPU only, so the CUDA kernel's `--use_fast_math` float32 path is never compared.

**Issues:**

### 05-1 🟠 `test_segment_boundary_isolation` never checks a window that crosses the boundary
**Verification:** ✅ Verified — `seg0_interior` is `trend[190:1810]` and the segment-1 slice starts at 2190, so the outermost checked windows end at 1989 and start at 2010. No checked window contains the index-2000 boundary, so deleting the `seg_windows == center_seg` mask (`umi.py` L142) would leave the test green.
- Location: [test_umi.py:L121](../tests/test_umi.py#L121), [test_umi.py:L127](../tests/test_umi.py#L127)
- Evidence: `seg0_interior = trend[0, half_w + 10 : n // 2 - half_w - 10]` → positions 190–1809. The window for position p covers `[p−180, p+180]`, so the last window ends at index 1989, before the boundary at 2000. Segment 1 checks start at 2190, whose windows start at 2010.
- Why it matters: The test would still pass if the segment mask (`window_valid = valid_windows & (seg_windows == center_seg)`, `umi.py` L142) were deleted. Segment isolation, the property named in the test, is not tested at all.
- Fix: Assert on `trend[0, 2000-half_w : 2000+half_w]`, the windows that straddle the boundary. Each must be ≈1.0 or ≈2.0 depending on which side its centre is, or NaN where fewer than `min_segment_points` points are valid. Without masking those windows would give ≈1.5.

### 05-2 🟠 No test checks the asymmetric baseline offset, and the tolerances hide it (R9/R17)
**Verification:** ✅ Verified — tolerances at L71/L159/L168 confirmed. I re-ran the numpy fixed point (2×10⁶ draws, 5 iterations): k = 0.0007 / 0.188 / 0.409 at α = 1.0 / 1.5 / 2.0 (cval 5), and 0.359 / 0.654 at cval 3. A grep finds `UMI_BIAS_PPM` in no test.
- Location: [test_umi.py:L71](../tests/test_umi.py#L71), [test_umi.py:L159](../tests/test_umi.py#L159), [test_umi.py:L168](../tests/test_umi.py#L168)
- Evidence: `assert (finite_trend - 1.0).abs().max().item() < 0.002` (σ = 0.001) and `< 0.01` in both dtype tests. I iterated the fallback's estimator to its fixed point on Gaussian noise (cval=5, 5 iterations): the trend bias is +0.0007σ at α=1.0, +0.188σ at α=1.5 and +0.408σ at α=2.0. At σ = 1000 ppm that is a detrended offset of about −410 ppm, well inside every tolerance here. `UMI_BIAS_PPM` (`umi.py` L21–27) is not referenced by any test.
- Why it matters: The paper states a "constant systematic offset of −451 ppm" (preprint L216). The referee asks how it affects detection statistics (R9, R17). No test pins either the size or the scaling of the offset, so a regression that changes it, or a fix that removes it, would go unnoticed.
- Fix: Add `test_asymmetry_offset_scales_with_sigma`. At σ ∈ {2e-4, 1e-3, 5e-3}, assert `median(trend−1)/σ ≈ 0.41 ± 0.03` for α=2.0 and `≈ 0 ± 0.02` for α=1.0, using L ≈ 20,000 so the statistics are tight.

### 05-3 🟠 Guards let an all-NaN regression pass silently
**Verification:** ✅ Verified — all four guards exist at the cited lines. An all-NaN trend in those regions skips every value assertion.
- Location: [test_umi.py:L87](../tests/test_umi.py#L87), [test_umi.py:L123](../tests/test_umi.py#L123), [test_umi.py:L129](../tests/test_umi.py#L129), [test_umi.py:L203](../tests/test_umi.py#L203)
- Evidence: `if finite_transit.numel() > 0:`, `if seg0_finite.numel() > 0:`, `if seg1_finite.numel() > 0:`, `if both_finite.sum().item() > 0:`
- Why it matters: If a change made the trend NaN over those regions (for example a `min_segment_points` bug), these four tests would pass with no assertions run.
- Fix: Replace each guard with `assert x.numel() > 0` (or a minimum count) before the value check.

### 05-4 🟡 Stale comment on the default asymmetry; loose sinusoid tolerance
**Verification:** ✅ Verified — the L54–55 comment says the default is 1.5, but `umi.py` L40 sets 2.0. The bound 2e-3 is 20% of the 0.01 amplitude.
- Location: [test_umi.py:L54](../tests/test_umi.py#L54)
- Evidence: `# variability (~0.02% for default asymmetry=1.5)` while `umi_detrend(..., asymmetry: float = 2.0)`. The assertion `rmse < 2e-3` allows 20% of the 1% amplitude.
- Why it matters: It misleads readers about the default, and it would not catch a meaningful loss of tracking.
- Fix: Correct the comment. Compare against the analytic attenuation of a 0.5 d filter on a 2 d sinusoid (a boxcar gives sinc(π/4) ≈ 0.90) and tighten the bound to about 1.2× the observed value.

### 05-5 🟡 Weak or duplicate assertions
**Verification:** ✅ Verified — L89, the duplicate at L132–138 (same as L28–37 except L) and L211 confirmed.
- Location: [test_umi.py:L89](../tests/test_umi.py#L89), [test_umi.py:L132](../tests/test_umi.py#L132), [test_umi.py:L211](../tests/test_umi.py#L211)
- Evidence:
  - `assert finite_transit.mean().item() < 0.995` requires only 50% of a 100σ transit.
  - `test_zero_mad_constant` repeats `test_constant_flux`.
  - `assert p99_err < 1e-4` allows 100 ppm float32 error, about 1000× what float32 actually introduces (~1e-7), and only on CPU.
- Why it matters: These tests pass for implementations that would badly distort shallow transits or would carry large float32 error on the GPU.
- Fix: Assert the depth error of the transit test within ~1% of the injected depth. Delete the duplicate. Tighten the float32 bound to ~1e-6 and run it on the kernel path as well (see 05-6).

**Improvements:**
- Reuse the `synthetic_flat_lc` / `synthetic_transit_lc` fixtures in `conftest.py` instead of a private `_make_lc`.
- Add one parametrized test over α ∈ {1.0, 1.5, 2.0} that pins the offset against `UMI_BIAS_PPM`, scaled by σ.
- Add a mixed-cadence batch test (TESS 2-min plus Kepler 30-min) to document that `umi_detrend` uses one batch-median W.
- Rename `TestBiweightSynthetic` to `TestUMISynthetic`.

**Paper / referee relevance:**
- R9/R17/R6: the offset is proportional to noise (≈0.41σ at α=2, cval=5), not constant. The paper's −451 ppm corresponds to a population-median σ of ≈1.1 kppm. At σ = 200 ppm (T≈8) the offset is ≈−80 ppm; at σ = 5000 ppm (T≈15) it is ≈−2000 ppm. The paper's text at L216–220 ("constant systematic offset") should be revised, and a test should pin the scaling.
- Preprint L253 ("producing identical results"): these tests exercise only the fallback. See 05-6.

---

## `tests/test_kernel.py` — 192 lines — tracked-clean

**Role:** Meant to test the HIP/CUDA quickselect kernel. In practice every test calls `torchflat._utils.masked_median`, which is pure `torch.sort` (no kernel dispatch in any committed version; checked `87721af`, `d4b1e71`, `f46d977`, HEAD). So the module tests `torch.sort` on a GPU device. The whole module is skipped in CI.

**Walkthrough:**
- `L1–L4` Docstring: "Tests for the custom HIP/CUDA quickselect kernel. All tests are skipped if no GPU…"
- `L6–L13` Imports `math`, `os`, `numpy`, `pytest`, `torch`, `masked_median`.
- `L15–L18` Module-level `pytestmark = skipif(not torch.cuda.is_available())`.
- `L21–L27` Autouse fixture `_check_kernel`: calls `_get_umi_kernel()` and skips if it returns None. Side effect: may JIT-compile the UMI extension at test time (nvcc or amdclang, which can take minutes). Skips under `TORCHFLAT_NO_KERNEL=1`.
- `L30–L67` `TestKernelBasic` (six cases: odd, even, masked, all-invalid→NaN, single, two-valid average). Identical to `tests/test_utils.py::TestMaskedMedianBasic`, only on `device="cuda"`.
- `L70–L100` `TestKernelNumpyEquivalence.test_matches_numpy`, parametrized over dtype {f64, f32} × W {25, 361, 512}. 500 random draws each with ~30% masked, compared with `np.median` at 1e-10 (f64) or 1e-6 (f32). That is 3000 GPU round-trips, each ending in `.item()`.
- `L103–L137` `TestKernelBatched`: `test_batched_3d` (B=3, N=10, W=25 against numpy) and `test_biweight_shape` (B=5, N=1000, W=361, float32; unseeded `torch.randn`; checks shape and finiteness only).
- `L140–L174` `TestKernelMatchesSort.test_matches_sort_float64`:
  - Computes `masked_median`, then sets `os.environ["TORCHFLAT_NO_KERNEL"]="1"`, resets `_umi_kernel_load_attempted` / `_umi_kernel_module`, and calls `masked_median` again.
  - Restores the state without try/finally and asserts max diff < 1e-10.
  - Both calls run the same `torch.sort` code, so the comparison is a tautology.
- `L177–L192` `TestKernelFallback`: `test_cpu_uses_sort` (CPU median) and `test_large_w_uses_sort` (W=1000 on cuda, finite). Neither can observe which path ran.

**Issues:**

### 05-6 🟠 The "kernel" tests call no kernel code; the paper's kernel-vs-fallback equivalence is untested
**Verification:** ✅ Verified (severity adjusted: was 🔴) — `masked_median` is pure `torch.sort` at every commit I checked (87721af, 7d5a73c, d4b1e71, f46d977, ebd7cba, 70cc0e7, HEAD), and no test references `umi_detrend_direct` or `umi_median_mad`. The kernel (L240–241) and the fallback (`umi.py` L189–190) differ only when every weight is zero. Downgraded to Medium: this is a missing test plus a mislabelled test. No divergence is shown beyond that edge case and `--use_fast_math` float32 rounding, so the paper's claim is untested rather than shown to be wrong. (Caller list corrected below: `benchmarks/bench_all_methods.py` L66 also calls `umi_detrend_direct`.)
- Location: [test_kernel.py:L165](../tests/test_kernel.py#L165), [test_kernel.py:L36](../tests/test_kernel.py#L36), [_utils.py:L45](../torchflat/_utils.py#L45)
- Evidence:
  - `masked_median` body: `# torch.sort (O(n log n))` … `sorted_vals = torch.sort(working, dim=-1).values`. No dispatch to `_get_umi_kernel` or `umi_median_mad`.
  - The only Python-visible kernel entry points are `umi_detrend_direct` (called only from `umi.py` L120, `cli.py` L488 and `benchmarks/bench_all_methods.py` L66) and `umi_median_mad` (exported by `umi_ext.cpp`, called nowhere). No test calls either.
  - Paper, preprint L252–254: "UMI falls back to a pure-PyTorch implementation using `torch.sort` … producing identical results". `umi.py` L7: "Two execution paths (identical algorithm, identical results)".
  - The two paths do differ when every weight is zero. Fallback: `w_sum = weights.sum(dim=-1).clamp(min=1e-10); location = (flux_windows * weights).sum(dim=-1) / w_sum`, which gives 0. Kernel (`umi_kernel.cu` L240–241): `if (w_sum > 1e-10) location = wx_sum / w_sum;`, which keeps the previous location. The CUDA build also uses `--use_fast_math` (`_kernel_loader.py` L418).
- Why it matters: Every published UMI number was produced on the GPU kernel. This file looks like the verification of the "identical results" claim, but it only compares `torch.sort` with itself, so the claim has no test behind it.
- Fix: Replace the module with three tests, guarded by `requires_kernel`:
  1. A fuzz test comparing `kern.umi_median_mad(x, mask)` with `masked_median`, or delete `umi_median_mad`.
  2. `umi_detrend` with the kernel vs `umi_detrend` with `monkeypatch.setattr(kl, "_umi_kernel_module", None)` / `_umi_kernel_load_attempted=True`, on noisy data with gaps, two segments, a transit and masked points. Assert NaN-mask equality and max |Δtrend| < 1e-10 in float64 (the kernel dispatch supports double) and < 1e-6 in float32.
  3. An explicit test that pins the all-weights-zero behaviour, after aligning the fallback with the kernel.

### 05-7 🟠 Skipped in CI; duplicates `test_utils.py`; JIT at test time
**Verification:** ✅ Verified — 17 tests (6 + 6 + 2 + 1 + 2) under a module-level CUDA skip. CI installs CPU torch and sets `TORCHFLAT_NO_KERNEL=1`. `tests/test_utils.py` has the three equivalent classes (L24, L75, L109).
- Location: [test_kernel.py:L16](../tests/test_kernel.py#L16), [test_kernel.py:L21-L27](../tests/test_kernel.py#L21)
- Evidence:
  - `pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), ...)`.
  - `.github/workflows/ci.yml` installs `torch --index-url https://download.pytorch.org/whl/cpu` and sets `TORCHFLAT_NO_KERNEL: "1"`.
  - `tests/test_utils.py` already has `TestMaskedMedianBasic`, `TestMaskedMedianNumpyEquivalence` and `TestMaskedMedianBatched`.
- Why it matters: The module contributes 0 of 17 tests in CI. Locally it repeats the CPU tests on a different device and may trigger a multi-minute compilation from inside an autouse fixture.
- Fix: Delete `TestKernelBasic`, `TestKernelNumpyEquivalence`, `TestKernelBatched` and `TestKernelFallback`, keeping at most a device-parametrized `masked_median` test in `test_utils.py`. Put the real kernel tests from 05-6 behind a `gpu` marker and run them in a self-hosted GPU job, or at least document that they must be run manually before a release.

### 05-8 🟡 Global and environment mutation without cleanup
**Verification:** ✅ Verified (severity adjusted: was 🟠) — the restore at L168–170 is not in try/finally. The leak needs `masked_median` (plain `torch.sort`) to raise on a 5×100×361 tensor, and it affects only the same pytest session, so this is Low test hygiene.
- Location: [test_kernel.py:L158-L170](../tests/test_kernel.py#L158)
- Evidence: `os.environ["TORCHFLAT_NO_KERNEL"] = "1"` … `kl._umi_kernel_load_attempted = False` … the restore happens only on the success path (`os.environ.pop(...)`).
- Why it matters: If `masked_median` raised, the environment variable and the reset loader state would leak into every later test in the session. The kernel would then be silently disabled, or a recompile triggered.
- Fix: Use `monkeypatch.setenv` and `monkeypatch.setattr(kl, "_umi_kernel_module", None)`, which pytest undoes automatically.

### 05-9 🟡 "Fallback" tests cannot observe the path; unseeded RNG
**Verification:** ✅ Verified — L187–192 asserts only finiteness. `torch.randn` at L130 and L189 is unseeded.
- Location: [test_kernel.py:L187-L192](../tests/test_kernel.py#L187), [test_kernel.py:L130](../tests/test_kernel.py#L130)
- Evidence: `test_large_w_uses_sort` asserts only `torch.isfinite(result).all()`. `x = torch.randn(B, N_pos, W, device="cuda", ...)` is unseeded.
- Why it matters: The test names claim path behaviour the tests cannot check, and failures would not reproduce.
- Fix: Delete them, or spy on `_get_umi_kernel` with `monkeypatch` and seed `torch.manual_seed`.

**Improvements:**
- Delete the module (ponytail): it adds no coverage beyond `test_utils.py`. Replace it with one focused `test_umi_kernel_equivalence.py` (05-6).
- Remove the unused `umi_median_mad` export, or give it a single equivalence test. Its docstring in the `.cu` file says "for diagnostics/testing" but nothing tests it.

**Paper / referee relevance:**
- Preprint L112–118 and L252–254 describe the fused kernel and the "identical" fallback. That equivalence should be verified by a test before resubmission.

---

## `tests/test_injection.py` — 233 lines — tracked-clean

**Role:** Labelled "Tier 3 science validation". It injects box transits into flat synthetic light curves, runs the full Track-A pipeline (`preprocess_track_a` on CPU) and checks the recovered depth as median(out) − median(in). Unchanged since the initial commit `87721af`.

**Walkthrough:**
- `L1–L9` Docstring. It notes that "The sigma clipping step correctly removes deep transits (>5-sigma)", so the tests either use `clip_sigma=100` or shallow transits.
- `L11–L16` `from __future__ import annotations`, `numpy`, `pytest`, `preprocess_track_a`.
- `L18` `CADENCE = 2/1440` d.
- `L25–L38` `_inject_transit(time, flux, depth, period, duration)`:
  - Box dip with `phase = ((time - time[0]) % period) / period`.
  - The transit is centred at phase 0, so the first event straddles t=0, inside UMI's 180-point NaN edge.
  - Subtracts `depth * median(flux)` and returns the flux and the in-transit mask.
- `L41–L71` `_recover_depth(detrended, time, period, duration)`: uses `time[0]` as phase reference and needs ≥100 finite, ≥5 in-transit and ≥50 out-of-transit points. Returns `median(out) − median(in)`. A uniform multiplicative offset cancels to first order.
- `L74–L83` `_make_injection_star(n_points=18000, noise_std=0.001, seed=42)`: 25 d at 2-min, float32 flux, `time` starting at 0 (the `conftest.py` factory adds a BJD offset), zero quality, no gaps.
- `L91–L96` `TestTransitInjectionRecovery` docstring: "Uses clip_sigma=100 to effectively disable sigma clipping".
- `L98–L133` `test_depth_recovery_box`:
  - Parametrized depth ∈ {0.005, 0.01, 0.05}; P=3 d, 3 h duration, 5 stars at σ = 500 ppm (seeds 100–104).
  - Calls `preprocess_track_a(device="cpu", max_batch=10, window_scales=[(256,128)], clip_sigma=100.0)`, so asymmetry=1.5 and biweight_iter=10 come from the pipeline defaults.
  - Requires ≥2 finite recoveries, a positive mean, and relative error < 50%.
- `L135–L177` `test_no_systematic_bias`: P=5 d, depths {0.5, 1, 2, 5}%, 3 stars each. Keeps only `rd > 0`, then requires every relative bias below 0.5 and at least 2 depths recovered.
- `L179–L201` `test_flat_lc_no_false_signal`: 5 flat stars at σ = 1000 ppm with the default clip (5σ). Requires |median(det) − 1| < 0.001 and min > 0.95.
- `L203–L233` `test_shallow_transit_survives_clipping`: 0.1% depth, 4 h duration, σ = 1000 ppm, default clipping. Asserts only that ≥2 stars are processed and each has more than 100 finite detrended points.

**Issues:**

### 05-10 🟠 The "science validation" runs a configuration the paper does not use
**Verification:** ✅ Verified — `pipeline.py` L42/L44 set `biweight_iter=10` and `asymmetry=1.5`; `umi.py` L36/L40 set 5 and 2.0; `cli.py` L124 sets `--asymmetry` 2.0. The ebd7cba message says "now 2.0 everywhere".
- Location: [test_injection.py:L113-L118](../tests/test_injection.py#L113), [pipeline.py:L42-L44](../torchflat/pipeline.py#L42)
- Evidence: `preprocess_track_a(..., biweight_iter: int = 10, ..., asymmetry: float = 1.5, ...)`, while `umi_detrend(..., n_iter: int = 5, ..., asymmetry: float = 2.0)`, the CLI (`--asymmetry` default 2.0) and the paper all use α = 2.0 with 5 iterations. Commit `ebd7cba` states "Fixed asymmetry default conflict (now 2.0 everywhere)".
- Why it matters: The only end-to-end injection tests validate α = 1.5 and 10 iterations. That setting has about half the paper's offset (−209 vs −451 ppm) and different depth preservation. The Python pipeline API also silently disagrees with the CLI and the paper.
- Fix: Pass `asymmetry=2.0, biweight_iter=5` explicitly in the tests, and align the `preprocess_track_a` defaults, or document why Track A differs.

### 05-11 🟠 50% tolerances, high-SNR-only depths and selection bias; the shallow case appears to have been dropped after failing (R1/R2/R11)
**Verification:** ✅ Verified — the parametrization, the 50% tolerance and the `rd > 0` filter are confirmed. `.pytest_cache/v/cache/lastfailed` lists `test_depth_recovery_box[0.001]`, while `git log -p` shows only `[0.005, 0.01, 0.05]`. "Dropped after failing" is an inference from the cache.
- Location: [test_injection.py:L98](../tests/test_injection.py#L98), [test_injection.py:L131](../tests/test_injection.py#L131), [test_injection.py:L166](../tests/test_injection.py#L166)
- Evidence:
  - `@pytest.mark.parametrize("depth", [0.005, 0.01, 0.05])` at σ = 0.0005, i.e. 10–100σ per point.
  - `assert abs(mean_recovered - depth) / depth < 0.5`.
  - `if np.isfinite(rd) and rd > 0:` discards negative recoveries.
  - The docstring promises "No consistent over/under-estimation", but no sign check exists.
  - `.pytest_cache/v/cache/lastfailed` contains `"tests/test_injection.py::TestTransitInjectionRecovery::test_depth_recovery_box[0.001]": true`. That parametrization is in no committed version (`git log -p` shows `[0.005, 0.01, 0.05]` since `87721af`).
- Why it matters: A 49% depth error or a consistent sign bias passes. The regime the referee cares about (shallow, low-SNR transits; R2/R11) is absent, and the one shallow case that was once present seems to have been removed rather than investigated.
- Fix:
  - Tie the tolerance to the analytic depth uncertainty: |bias| < 3·σ_depth + 2%.
  - Add depths of 100–1000 ppm at σ ∈ {200, 1000, 5000} ppm.
  - Stop discarding negative recoveries.
  - Assert that the bias signs are not all the same.
  - Keep hard cases as `xfail(strict=True, reason=...)` so they stay visible.

### 05-12 🟠 `test_shallow_transit_survives_clipping` checks nothing about the transit
**Verification:** ✅ Verified — L229 and L233 are the only assertions. Points removed by `rolling_clip` go through `valid_mask` and become NaN in `detrended` (`umi.py` L217–221).
- Location: [test_injection.py:L227-L233](../tests/test_injection.py#L227)
- Evidence: `assert len(processed) >= 2` and `assert len(finite) > 100` (out of 18,000 points). In-transit points removed by `rolling_clip` become NaN in `detrended` through the `valid_mask` term (`umi.py` L217–221).
- Why it matters: The test would pass if every in-transit point were clipped or the transit fully absorbed. Its name claims a result that is never checked.
- Fix: Assert that the finite fraction inside the transit mask is within 1% of the out-of-transit fraction, and that `_recover_depth` returns 0.001 within 3σ_depth.

### 05-13 🟠 Default clipping plus a deep transit is never tested; the docstring calls transit removal "correct"
**Verification:** ✅ Verified — the L6–8 docstring and `clip_sigma=100.0` are confirmed, and no test combines default clipping with a transit deeper than 5σ. One correction (applied below): the docstring is wrong for the 3 h boxes used here. In a 25-point rolling median, every in-transit point of a box longer than ~13 cadences (26 min) has an in-transit majority in its window, so such boxes are not clipped at all.
- Location: [test_injection.py:L6-L8](../tests/test_injection.py#L6), [test_injection.py:L117](../tests/test_injection.py#L117)
- Evidence: "The sigma clipping step correctly removes deep transits (>5-sigma)", together with `clip_sigma=100.0,  # disable clipping`. `rolling_clip` (`clipping.py` L51–59) clips symmetric |residual| > 5·MAD/0.6745 around a 25-point (50 min) rolling median. In a box transit longer than ~13 cadences (26 min), every in-transit point has an in-transit majority in its 25-point window, so the box is not clipped at all. Shorter boxes are removed entirely, and V-shaped transits lose core points.
- Why it matters: The production default (5σ) is never exercised with a transit deeper than 5σ. The docstring describes transit loss as "correct" behaviour without any assertion showing which transits are lost.
- Fix: Add a default-settings test grid over durations {0.5, 1, 3, 8} h × depths {5, 20}σ that asserts the fraction of in-transit points kept, and correct the docstring.

### 05-14 🟡 The flat-star tolerance hides the asymmetric offset
**Verification:** ✅ Verified — the L200–201 bounds are confirmed. The expected offset (≈ −190 ppm at α = 1.5 and cval 5; Track A runs 10 iterations, so k may differ slightly) sits well inside the 1000 ppm bound.
- Location: [test_injection.py:L200-L201](../tests/test_injection.py#L200)
- Evidence: `assert abs(np.median(finite) - 1.0) < 0.001` at σ = 0.001 and α = 1.5. The expected offset is −0.19σ ≈ −190 ppm (≈−410 ppm at α = 2). `finite.min() > 0.95` is a 50σ bound.
- Why it matters: This is the only flat-light-curve test of the pipeline, and it cannot detect the R9/R17 offset or a change in it (see 05-2).
- Fix: Assert `median − 1 ≈ −k(α)·σ` with k(1.5) ≈ 0.19 and k(2.0) ≈ 0.41, within ±0.05σ.

### 05-15 🟡 Transit epoch sits in the NaN edge; duplicated helpers
**Verification:** ✅ Verified — the first event is centred at t = 0 (phase 0) and lies entirely inside the 180-sample (6 h) NaN edge. A grep finds no test anywhere in `tests/` that uses the conftest factories.
- Location: [test_injection.py:L33-L35](../tests/test_injection.py#L33), [test_injection.py:L74-L83](../tests/test_injection.py#L74)
- Evidence: `phase = ((time - time[0]) % period) / period` puts the first transit at t=0, inside `half_w = 180` NaN samples. `_make_injection_star` duplicates the `conftest.py::synthetic_flat_lc` / `synthetic_transit_lc` fixtures, which no test in this batch uses.
- Why it matters: One transit per star is always wasted, and the helper code is duplicated.
- Fix: Offset the epoch by P/2 and reuse the conftest fixtures.

**Improvements:**
- Collapse the three near-identical loops into one parametrized helper `(depth, period, duration, σ, α, clip_sigma)`.
- Add a transit-duration grid up to 13 h. With a 0.5 d window, longer transits should start to be absorbed; that is R3.
- Record results in a JSON fixture so the tolerances can be justified from data.

**Paper / referee relevance:**
- R1/R2: these tests measure depth preservation only, at 10–100σ per point. They say nothing about detection.
- R11: the shallow (0.1%, 2σ per point) case appears in the pytest cache as failed and is absent from the file.
- R3: durations are only 3–4 h. Nothing probes the ≥6 h regime the referee asks about.
- R6/R18: a single noise level per test and no magnitude stratification.
- The tests use α = 1.5, not the paper's 2.0 (05-10).

---

## `tests/test_depth_estimator.py` — 141 lines — untracked

**Role:** Unit tests for `torchflat.depth_estimator.wls_depth_fit` and `gls_depth_fit`: limb-darkened template WLS/GLS depth fits built on `ld_detector.ld_template` (batman).

**Walkthrough:**
- `L1` Docstring. `L2–L5` Imports `numpy`, `ld_template` (with a needless `# noqa: F401 — used in tests below`, since it is used) and `wls_depth_fit`.
- `L8–L22` `test_recovers_known_depth_clean`:
  - L=5000 over 50 d (14.4-min cadence), P=10, t0=5, 2 h, depth parameter 0.005, LD (0.4, 0.2), σ = 500 ppm, seed 0.
  - Requires relative error < 5%. The docstring says "within Cramer-Rao bound", but no bound is computed.
  - `L14` has four `;`-separated statements (ruff E702).
- `L25–L38` `test_depth_uncertainty_scales_with_noise`: the same flux fitted with σ = 0.001 and σ = 0.005, asserting `unc_high > unc_low`. This is an analytic identity (σ_α = 1/√Σ(sh²/σ²), exactly ×5).
- `L41–L49` `test_handles_nans`: L=1000 over 27 d with `flux[100:200]` NaN (t ≈ 2.7–5.4 d, overlapping the t=5 transit). Depth and uncertainty must be finite.
- `L52–L78` `test_gls_diagonal_path_matches_wls`:
  - Builds `CorrelationStructure(window_size=33, chunk_size=20, chunk_overlap=5, cadence_days=29.4/1440, rotation NaN, sigma_calibration=1.0)`. These are Kepler-like parameters that do not match the 14.4-min grid, and the diagonal path ignores them.
  - Asserts GLS and WLS relative difference < 1e-6 and `covariance_path == "diagonal"`.
- `L81–L106` `test_gls_full_covariance_path_runs`: L=2000 over 27 d, `use_full_covariance=True, max_full_cov_n=5000`. Checks the result is finite, `covariance_path=="full"` and the error < 10%. Under ρ = δ the full path is the diagonal path restricted to |h| > 1e-4.
- `L109–L141` `test_per_planet_params_match_correct_shape`:
  - Injects with b=0.6, a/R*=12, LD (0.55, 0.15), σ = 300 ppm. `dur_h=4.0` is passed but ignored at injection because `a_over_rs` is given; the true T14 ≈ 5.6 h.
  - Fits once with defaults (b=0, a/R* derived from 4 h) and once with the true parameters.
  - Asserts matched error < default error and matched error < 10%.

**Issues:**

### 05-16 🔴 `batman` is an undeclared dependency, so every LD/depth test errors in CI
**Verification:** ✅ Verified — `ld_template` runs `import batman` (`ld_detector.py` L41), `pyproject.toml` declares no batman, and all 9 tests call `ld_template`. Correction applied: the local `.venv312` has batman-package **2.5.3**, not 2.5.1.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/05-16.py` (blocks `import batman` with a meta-path finder, then runs pytest on both modules; also reads installed `Requires-Dist` of torchflat/wotan/pytest-benchmark/numba/scipy/numpy/torch); none of the CI-installed packages pulls batman transitively, and with batman blocked all 9 tests fail (6 in `test_depth_estimator.py`, 3 in `test_ld_detector.py`) vs 9 passed with batman present. Wording nit: they FAIL at call time, not collection ERRORs, because the import is lazy inside `ld_template`. Severity: 🟠 is more proportionate than 🔴 — this is a packaging/CI break that only happens once the files are committed; library output is not wrong, and the LD/depth modules are not exported from `torchflat/__init__.py`.
- Location: [test_depth_estimator.py:L4](../tests/test_depth_estimator.py#L4), [ld_detector.py:L41](../torchflat/ld_detector.py#L41)
- Evidence: `ld_template` executes `import batman`. `pyproject.toml` declares `dependencies = ["torch>=2.1.0","numpy>=1.24.0","scipy>=1.10.0"]` and `test = ["pytest>=7.0","pytest-benchmark","wotan"]`, with no batman. CI runs `pip install -e ".[test]"`. batman-package 2.5.3 is present only in the local `.venv312`.
- Why it matters: Once these files are committed, all 6 tests here and all 3 in `test_ld_detector.py` fail with `ModuleNotFoundError` on all 6 CI jobs. Library users calling `wls_depth_fit` hit the same error.
- Fix: Add `batman-package` to `[project.optional-dependencies].test`, and to core dependencies if the LD API is public. Alternatively start both test modules with `batman = pytest.importorskip("batman")`.

### 05-17 🟠 Estimators assume the baseline is exactly 1; no test with an offset (R9/R17)
**Verification:** ✅ Verified — I re-ran it noise-free: a 1000 ppm LD injection on a −450 ppm baseline gives `wls_depth_fit` = 0.0014487. The renormalisation workarounds at `ld_detector_validation.py` L140 and `phase3_per_planet_ld_validation.py` L146 are confirmed.
- Location: [test_depth_estimator.py:L16](../tests/test_depth_estimator.py#L16), [depth_estimator.py:L66](../torchflat/depth_estimator.py#L66)
- Evidence:
  - Every test builds `flux = 1.0 + delta + noise`.
  - The model is `flux = 1 + alpha*shape` with no baseline term (`num = float(np.sum(sh * (f - 1.0) * inv_var))`).
  - Measured: for a 1000 ppm injection at σ = 1000 ppm with a −450 ppm baseline, `wls_depth_fit` returns 0.001449 (+45%).
  - UMI (α=2, cval=5) leaves ≈ −0.41σ and H-UMI Layer 1 (cval=3) ≈ −0.65σ.
  - The consumers `benchmarks/ld_detector_validation.py` L140 and `phase3_per_planet_ld_validation.py` L146 work around this with `det_norm = det_np / d_med`. The library and the tests do not.
- Why it matters: A caller passing detrended output straight to the documented "consumer-facing" API gets depth errors equal to the offset. Nothing in the tests prevents it.
- Fix: Fit `[1, shape]` jointly (2-parameter WLS; the depth variance then includes the baseline covariance), or renormalize by the out-of-transit median inside the function. Add a test with a −0.4σ offset asserting unbiased recovery.

### 05-18 🟠 Tautological tests; the Cramér–Rao claim is not tested
**Verification:** ✅ Verified — the diagonal path (L156–180) duplicates the arithmetic at L58–85, and the uncertainty check is an exact ×5 identity. I re-ran full-covariance vs diagonal on the test's own inputs: the relative difference is 1.8e-16, so the proposed `approx(rel=1e-10)` assertion would hold.
- Location: [test_depth_estimator.py:L52-L78](../tests/test_depth_estimator.py#L52), [test_depth_estimator.py:L25-L38](../tests/test_depth_estimator.py#L25), [test_depth_estimator.py:L81-L106](../tests/test_depth_estimator.py#L81)
- Evidence:
  - `gls_depth_fit`'s diagonal path (`depth_estimator.py` L156–180) re-implements `wls_depth_fit` line for line. With `sigma_calibration=1.0` the "match" is the same arithmetic run twice.
  - `res_high["depth_uncertainty"] > res_low[...]` checks an exact ×5 identity with `>`.
  - The full-covariance test never compares with the diagonal result, although under `rho = (d == 0)` they must agree to rounding error.
- Why it matters: These tests cannot fail for any plausible bug in the statistics. The docstring claim "reaches the Cramer-Rao lower bound" is unverified.
- Fix: Add a Monte-Carlo pull test (≈200 seeds): mean((α̂ − α)/σ_α) ∈ [−0.15, 0.15] and std ∈ [0.9, 1.1]. Assert `full.depth == approx(diag.depth, rel=1e-10)`. Delete the duplicated diagonal code by calling `wls_depth_fit(t, flux, unc * s, ...)`.

### 05-19 🟡 Inverse crime, depth semantics and reference-depth nonlinearity
**Verification:** ✅ Verified — re-ran: min(delta) = −0.005996 for depth = 0.005. The noise-free WLS bias is +3.4% at 500 ppm, +1.5% at 5000 ppm and −2.5% at 2%. For b = 0.6, a/R* = 12, P = 10 d, T14 computes to 5.66 h.
- Location: [test_depth_estimator.py:L15](../tests/test_depth_estimator.py#L15), [test_depth_estimator.py:L120-L128](../tests/test_depth_estimator.py#L120)
- Evidence:
  - Injection and fit use the same `ld_template`.
  - The "depth" argument is (Rp/R*)², so the central depth is 1.2× larger (measured `min(delta)` = 0.00600 for depth=0.005).
  - The unit shape is built at `reference_depth=0.01`, which gives a depth-dependent bias even without noise: +3.4% at 500 ppm, +1.5% at 5000 ppm, −2.5% at 2%. The 5% tolerance absorbs most of it.
  - In the per-planet test the default fit uses 4 h while the injected T14 is ≈5.6 h, so duration mismatch and LD/impact mismatch are confounded.
- Why it matters: The tests would not detect template-model error, and "depth" means different things across the codebase (R13/R15).
- Fix: Inject with a different model (for example a trapezoid or a different LD law) for at least one test. Assert the noise-free bias below 1% after building the shape at the fitted rp (one fixed-point iteration). Rename the argument to `rp2`, or document that it is (Rp/R*)².

### 05-20 🟠 CI lint (`ruff check torchflat/ tests/`) will fail on the untracked files
**Verification:** ✅ Verified — E702 at `test_depth_estimator.py` L14/L61/L89/L115, `test_ld_detector.py` L23 and `depth_estimator.py` L63. Unused imports: `pytest` and `layer1_informed` in `test_hierarchical.py`, `math` in the batch and kernel tests. There is no ruff config, so the defaults E4/E7/E9/F apply. Additional finding: `torchflat/hierarchical.py` L289 is an f-string without placeholders (F541), a further `ruff check torchflat/` failure.
- Location: [test_depth_estimator.py:L14](../tests/test_depth_estimator.py#L14)
- Evidence: E702 (`period = 10.0; epoch = 5.0; dur_h = 2.0; depth_true = 0.005`) appears at L14, L61, L89 and L115 here, at `test_ld_detector.py` L23, and at `depth_estimator.py` L63. F401 unused imports: `test_hierarchical.py` L10 `import pytest` and L15 `layer1_informed`; `test_hierarchical_batch.py` L3 `import math`; `test_hierarchical_kernel.py` L7 `import math`. Ruff's default rule set (E4, E7, E9, F) includes E702 and F401.
- Why it matters: The lint job fails on the first push that includes these files.
- Fix: Split the statements onto separate lines, remove the unused imports, and drop the needless `noqa`.

**Improvements:**
- Collapse the repeated setup (`t = linspace(0, 50, 5000)`, P=10, t0=5, 2 h, LD (0.4, 0.2)) into one fixture.
- Replace the `CorrelationStructure` construction with a tiny helper that uses consistent cadence and window values.

**Paper / referee relevance:**
- R17: the WLS depth, and hence any SNR = α̂/σ_α, is shifted by the offset unless the data are renormalized first.
- R13/R15: the `depth` parameter is (Rp/R*)², not the observed depth. Planet-size statements need to say which one is meant and state the assumed R*.

---

## `tests/test_ld_detector.py` — 48 lines — untracked

**Role:** Unit tests for `ld_template` and the limb-darkened matched filter `ld_matched_filter`, which computes LRT = Σ d(f−1)/σ² / √(Σ d²/σ²).

**Walkthrough:**
- `L1–L4` Docstring and imports (`numpy`, `ld_template`, `ld_matched_filter`).
- `L7–L14` `test_ld_template_shape_at_center`: 1001 points over ±2 d, P=10, 2 h, depth 0.01. The template at t=0 must be below −0.005.
- `L17–L36` `test_matched_filter_recovers_known_transit`:
  - L=5000 over 50 d, 1% LD transit, σ = 0.001, seed 42.
  - Asserts LRT(correct epoch) > LRT(epoch + 0.5 d) and LRT > 7.0.
  - `L23` uses `;` (E702).
- `L39–L48` `test_matched_filter_handles_nans`: `flux[100:120]` NaN, no transit. Asserts only that the statistic is finite.

**Issues:**

### 05-21 🟠 The null distribution (zero-mean, unit-variance) is never tested, and a baseline offset inflates the LRT (R17)
**Verification:** ✅ Verified — the L95 numerator has no baseline term. An independent re-run (40 random epochs, different seed) with a −410 ppm offset gives mean LRT +4.4 (50 d, N_in ≈ 140) and +9.1 (27 d, L = 19,000, N_in = 531), against ≈ 0 without the offset; std ≈ 0.90.
- Location: [test_ld_detector.py:L39-L48](../tests/test_ld_detector.py#L39), [ld_detector.py:L95](../torchflat/ld_detector.py#L95)
- Evidence: The numerator is `float(np.sum(d * (f - 1.0) * inv_var))` with no baseline fit. Measured on transit-free white noise (σ = 1000 ppm, 40 trial epochs, P = 3 d, 2 h):

  | Setup | Offset | LRT mean | LRT std | N_in |
  |---|---|---|---|---|
  | 50 d, L=5000 | 0 | −0.15 | 0.94 | 132 |
  | 50 d, L=5000 | −410 ppm | **+4.64** | 0.94 | 132 |
  | 27 d, L=19000 | 0 | −0.29 | 0.96 | 531 |
  | 27 d, L=19000 | −410 ppm | **+8.98** | 0.94 | 531 |

  The shift is ≈ (|offset|/σ)·√N_in, i.e. ≈0.41·√N_in for the UMI α=2 offset (predicted 4.7 and 9.4). It grows with the number of transits and cadences in transit.
- Why it matters: The referee's R17 asks exactly whether UMI-detrended light curves break the zero-mean, unit-variance design of optimal detectors. For this detector, applied to un-renormalized UMI or H-UMI output, the answer is yes: the offset alone can exceed a 7σ threshold. The paper's argument (preprint L550–556) holds for BLS/TLS-style statistics that estimate the baseline, but not for a zero-mean matched filter like this one. No test documents either behaviour.
- Fix: Add `test_null_distribution`: over 200 random epochs on white noise, assert |mean| < 0.2 and std ∈ [0.85, 1.15]. Add `test_offset_invariance`, which should fail today. Then either subtract a local out-of-transit median inside `ld_matched_filter` or project out the constant (use the template minus its weighted mean).

### 05-22 🟡 Weak thresholds and a trivial alternative hypothesis
**Verification:** ✅ Verified — the `> 7.0` threshold and the 0.5 d (6× duration) offset are confirmed, and the LRT is invariant to template scale. Correction applied: the analytic noise-free LRT is √Σd²/σ² = 66.1 (n_in = 42), not ≈ 57.
- Location: [test_ld_detector.py:L30-L36](../tests/test_ld_detector.py#L30)
- Evidence: The analytic noise-free LRT is √Σ(d²/σ²) ≈ 66 (n_in = 42), but the assertion is `> 7.0`. The "wrong" epoch is 0.5 d away, 6× the duration, so it is trivially non-overlapping. The `depth` argument only changes the template shape (via rp), because the LRT does not depend on template amplitude.
- Why it matters: A 5× loss of sensitivity would still pass.
- Fix: Assert the LRT within ±15% of the analytic value √Σ(d²/σ²), and test a near-miss epoch (0.25 × duration).

**Improvements:**
- Share the synthetic setup with `test_depth_estimator.py`. Both modules need `pytest.importorskip("batman")` (05-16).

**Paper / referee relevance:**
- R17: the numbers above give the size of the offset's effect on a matched-filter statistic and its √N_in scaling with the number of transits. This belongs in the revision; the paper currently defers it as "planned for future work" at L557–559.

---

## `tests/test_hierarchical.py` — 529 lines — untracked

**Role:** Phase-1 tests for H-UMI (`torchflat/hierarchical.py`), keyed to `docs/phases/PHASE-1-PROTOTYPE.md` (gitignored). Covers Layer 1 local, Layer 2 supervisor, Layer 3 global, informed pass, end-to-end, and comparison with UMI. All on CPU, so Layer 1 runs the per-position Python loop `_layer1_local_cpu`.

**Walkthrough:**
- `L1–L4` Docstring referencing the phase document.
- `L6–L21` Imports `math`, `numpy`, `torch`, `pytest` (unused) and seven names from `hierarchical`, including `layer1_informed` (unused), plus `umi_detrend`.
- `L23–L24` `CADENCE` = 2 min in days; `CADENCE_MIN = 2.0`.
- `L27–L43` `_make_lc`: the same as `test_umi.py`'s, plus a `cadence` argument.
- `L46–L48` `_window_size(cadence, window_days=0.5)` → `max(3, round(w/c)) | 1` = 361. Production H-UMI uses 0.65 d, i.e. W = 469.
- `L56–L115` `TestLayer1Local` (`W = 361`, layer1 default cval 5.0):
  - `L61–L67` T1.1.1: no NaN or inf in trend, scale or uncertainty.
  - `L69–L82` T1.1.2: interior agreement with `umi_detrend` in float64. The docstring says "within 1 ppm"; the assertion is median diff < 10 ppm.
  - `L84–L94` T1.1.3: mean uncertainty over the left edge `[0, 180)` > interior mean (see 05-25).
  - `L96–L102` T1.1.4: constant flux gives trend 1 (1e-8) and unc < 0.01.
  - `L104–L115` T1.1.5: shapes for B=2, L=3000.
- `L123–L207` `TestLayer2Supervisor`:
  - `L128–L132` T1.2.1a: `_compute_chunk_params(2.0, 14000)` → (150, 10), assert 100..200 and 10.
  - `L134–L138` T1.2.1b: for 30-min cadence the code gives chunk 15 and overlap 5; the docstring says "~24 points", the assertion 10..30.
  - `L140–L147` T1.2.2: `_select_poly_degree` thresholds 50 and 15. The function is dead in production (05-26).
  - `L149–L164` T1.2.3: smoothness on a 3 d, 1% sinusoid, noise-free. The docstring says >10 ppm; the assertion allows max adjacent jump < 500 ppm. The natural slope is ≈29 ppm per cadence.
  - `L166–L179` T1.2.4: 1% dip over 60 cadences; calls `layer2_supervisor(..., flux=flux)`, which raises TypeError (05-23).
  - `L181–L188` T1.2.5: constant input gives poly = 1 (1e-6).
  - `L190–L207` T1.2.6: linear ramp 1 → 1.01. Slope ratio within 5%; the docstring says "degree-1 … within 1%", but degree 2 is always used.
- `L215–L299` `TestLayer3Global`:
  - `L218–L223` Helper `_run_layers12`.
  - `L225–L233` T1.3.1: shapes (`bc` and `va` are `[1]`).
  - `L235–L242` T1.3.2: |bias_correction| < 300 ppm, but `bias_correction` is identically zero.
  - `L244–L261` T1.3.3: rewritten after `bias_correction` became a no-op. Asserts `bc==0` and IQR-based `variability_amp` > 5000 ppm for a 1% sinusoid (expected ≈14,140 ppm).
  - `L263–L280` T1.3.4: amplitude ratio for 2× input between 1.2 and 3.5.
  - `L282–L299` T1.3.5: correlation of `expected_flux` with the sinusoid > 0.9.
  - The pytest cache `lastfailed` still lists the pre-rewrite `test_variable_star_larger_bias` and `test_bias_scales_with_amplitude`.
- `L307–L380` `TestLayer1Informed` (all call the full `hierarchical_detrend` defaults: 0.65 d, cval 3, cascade):
  - `L310–L321` T1.4.1: shapes for B=2.
  - `L323–L329` T1.4.2: constant input gives det = 1 (1e-6).
  - `L331–L348` T1.4.3: sinusoid plus 1% transit. The docstring says 5%; the code asserts measured > 50% of true, inside an `if finite.any()` guard.
  - `L350–L355` T1.4.4: unc finite and ≥ 0.
  - `L357–L380` T1.4.5: 1% sinusoid (P=2 d) plus 0.5% transit, recovery between 0.8 and 1.2.
- `L388–L476` `TestEndToEnd`:
  - `L394–L409` T1.5.1: σ = 500 ppm plus sinusoid, 1% transit, recovery between 0.5 and 1.5 (docstring: "within 10%").
  - `L411–L431` T1.5.3: B=5 constant levels, det ≈ 1 within 0.01.
  - `L433–L459` T1.5.4: constant flux with an invalid gap of 1000 cadences (docstring "2-day", comment 1.4 d) and two segments. det ≈ 1 within 0.01 behind an `if finite_outside.any()` guard.
  - `L461–L476` T1.5.5: Kepler 30-min, 0.1% sinusoid; asserts only that some det and some unc are finite.
- `L484–L518` `TestAccuracyComparison`:
  - `L490–L504` T1.6.3: H-UMI RMS below 3× UMI RMS. H-UMI uses 0.65 d / cval 3; UMI uses 0.5 d / cval 5.
  - `L506–L518` T1.6.4: UMI's trend is NaN at index 0; H-UMI's is finite at both ends.
- `L526–L529` `test_import`: `from torchflat import hierarchical_detrend`. This relies on the uncommitted `__init__.py` change, which also downgrades `__version__` to 0.9.21.

**Issues:**

### 05-23 🔴 `test_transit_flagging` fails with a TypeError (stale API)
**Verification:** ✅ Verified — the `layer2_supervisor` signature (`hierarchical.py` L646–656) has no `flux` and no `**kwargs`, so the call raises TypeError. `flag_source = trend_l1` is at L712.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/05-23.py` (prints `inspect.signature`, runs the single test with pytest, then reruns the test body without `flux=`). The test fails with `TypeError: layer2_supervisor() got an unexpected keyword argument 'flux'` at `test_hierarchical.py:173`. Additional finding that supports the auditor's caveat: without `flux=`, the CPU path flags **0/60** dip cadences at W=361 (12 of 4,940 cadences flagged outside the dip) and **0/60** at production W=469 (2 flagged in total). So just dropping the keyword still leaves the test red, and trend_l1-based flagging does not fire on a 2 h, 1% dip. Severity: the stale-API TypeError on its own is a test/CI failure (🟠). The non-firing flagging should be recorded as a separate issue and could justify 🔴 if H-UMI's depth-preservation claim depends on it.
- Location: [test_hierarchical.py:L173-L176](../tests/test_hierarchical.py#L173)
- Evidence: `layer2_supervisor(trend_l1, scale_l1, time, valid, seg, cadence_minutes=CADENCE_MIN, flux=flux,)`. The current signature (confirmed with `inspect.signature`) is `(trend_l1, scale_l1, time, valid_mask, segment_id, cadence_minutes=2.0, n_irls_iter=5, asymmetry=2.0, flag_sigma=3.0)`, with no `flux` and no `**kwargs`. Flagging now uses `flag_source = trend_l1` (`hierarchical.py` L712).
- Why it matters: The test fails deterministically, and transit flagging, the mechanism behind H-UMI's depth-preservation claim, has no working unit test.
- Fix: Drop `flux=`. Then assert that the flagged fraction inside `[2400, 2460)` is > 50% and outside is < 1%. If the trend_l1-based flagging does not fire for a 2 h, 1% dip (likely with a 15.6 h Layer-1 window), that is a finding to record rather than a test to loosen.

### 05-24 🟠 Layer-1 tests use non-production parameters; the equivalence tolerance is 10× looser than the spec
**Verification:** ✅ Verified — `layer1_local` defaults are W = 361 and cval 5.0 (L228–230), while `hierarchical_detrend` uses 0.65 d and cval 3.0 (L1681/L1684; W = 469). In the interior both paths run the same masked median, upper-RMS and IRLS (`hierarchical.py` L342–360 vs `umi.py` L147–191). PHASE-1 spec L56 says "within 1 ppm".
- Location: [test_hierarchical.py:L59](../tests/test_hierarchical.py#L59), [test_hierarchical.py:L82](../tests/test_hierarchical.py#L82)
- Evidence: `W = _window_size()` (0.5 d, W=361) and the `layer1_local` default `cval=5.0`, while `hierarchical_detrend(window_length_days=0.65, ..., cval=3.0)`. `assert diff_ppm.median().item() < 10` against a docstring and PHASE-1 spec of "within 1 ppm". Both code paths are the same float64 algorithm in the interior (same `masked_median`, upper-RMS ×0.6745, same IRLS).
- Why it matters: The Layer-1 unit tests validate a configuration H-UMI never uses. A median tolerance lets up to half the points diverge arbitrarily.
- Fix: Assert `max |Δ| < 1e-9` for the UMI-equivalence test, and add Layer-1 tests at the production cval=3 and W=469.

### 05-25 🟠 The edge-uncertainty premise (T1.1.3) no longer holds and the test passes by seed luck
**Verification:** ✅ Verified — I re-ran `_layer1_local_cpu` for seeds 42 and 1. Left / right / interior = 865.6 / 842.5 / 858.0 ppm and 824.4 / 954.8 / 871.1 ppm, matching the table.
- Location: [test_hierarchical.py:L84-L94](../tests/test_hierarchical.py#L84)
- Evidence: After the Tier-4c change, uncertainty is the predictive upper-RMS of residuals (`hierarchical.py` L362–382), not a standard error that grows as 1/√N at the edges. Measured `_layer1_local_cpu` mean uncertainty (ppm, σ = 1000):

  | Seed | Left edge | Right edge | Interior | Test result |
  |---|---|---|---|---|
  | 42 | 865.6 | 842.5 | 858.0 | passes (left edge only) |
  | 1 | 824.4 | 954.8 | 871.1 | **would fail** |
  | 2 | 838.7 | 884.1 | 830.4 | passes |
  | 3 | 902.0 | 963.8 | 832.1 | passes |

  With seed 42 the right edge (842.5) is already below the interior.
- Why it matters: The test encodes a property the estimator no longer has. It will flip with any change to the RNG or the estimator. `test_hierarchical_kernel.py` T2.2.3 has the same problem.
- Fix: Delete T1.1.3 and T2.2.3, or redefine edge uncertainty explicitly (for example add the location standard error for partial windows) and test that.

### 05-26 🟠 Tests pinned to a no-op output and to dead code
**Verification:** ✅ Verified — `bias_correction = torch.zeros(...)` is at L1277. A grep finds no callers of `_select_poly_degree` or `_irls_poly_fit` outside this test. Layer 2 always builds the 3-column design matrix (L796).
- Location: [test_hierarchical.py:L235-L242](../tests/test_hierarchical.py#L235), [test_hierarchical.py:L140-L147](../tests/test_hierarchical.py#L140), [test_hierarchical.py:L190-L207](../tests/test_hierarchical.py#L190)
- Evidence:
  - T1.3.2 asserts `bias_ppm < 300` on `bias_correction = torch.zeros(B, ...)` (`hierarchical.py` L1277).
  - T1.2.2 tests `_select_poly_degree`, which no production code calls. `grep` finds it only in this test; Layer 2 always builds `X = torch.stack([ones, t_norm, t_norm ** 2], dim=-1)` (L796). `_irls_poly_fit` (L512) is likewise unused.
  - The T1.2.6 docstring says "degree-1 polynomial recovers slope within 1%"; the assertion is 5% on a degree-2 fit.
- Why it matters: These are green tests that cannot fail and that suggest behaviour the code does not have.
- Fix: Delete T1.3.2, T1.2.2, `_select_poly_degree` and `_irls_poly_fit`. Remove `bias_correction` from the API, or keep it and assert that it is zero. Correct the T1.2.6 docstring.

### 05-27 🟠 End-to-end tests cannot see the artifacts they target (gap boundaries, batch coupling)
**Verification:** ✅ Verified — the pooled `det_finite` (L1839) and the single `do_cascade` bool (L1851) are confirmed. The rotation fallback uses `k25[0]`, `k50[0]` and `k75[0]` for every star (L1173–1175). Cadence auto-detection at L1752 is another batch median.
- Location: [test_hierarchical.py:L411-L431](../tests/test_hierarchical.py#L411), [test_hierarchical.py:L433-L459](../tests/test_hierarchical.py#L433)
- Evidence:
  - T1.5.4 uses constant flux on both sides of the gap, where any estimator returns 1.0, and runs behind `if finite_outside.any():`.
  - T1.5.3 ("no cross-contamination") uses constant levels.
  - In `hierarchical_detrend`, `det_finite = detrended[valid_mask & torch.isfinite(detrended)]` (L1839) pools all stars, and `do_cascade = (residual_scatter < 0.005) and (W >= 100)` (L1851) is one bool for the whole batch. A quiet star's output therefore depends on whether variable stars share its batch.
  - The CPU rotation-gate fallback also uses the first star's quantile index for every star (L1170–1175).
- Why it matters: Per-star results can change with batch composition, which affects reproducibility of every H-UMI benchmark, and no test would catch it.
- Fix: Give T1.5.4 different levels or slopes per segment and check the ±W region around the gap. For T1.5.3, batch one quiet star with four 2%-variable stars and assert that the quiet star's output equals its solo run (atol 1e-7). Then make the cascade gate per-star.

### 05-28 🟡 Loose and guarded depth tests; low noise hides the Layer-1 offset
**Verification:** ✅ Verified — the thresholds are confirmed. Corrections applied: T1.4.3 and T1.4.5 use σ = 1e-4, but T1.5.1 uses σ = 5e-4, where the offset is ≈ 3% of its 1% depth. The docstrings of T1.5.1 ("within 10%") and T1.6.3 ("within 10% of UMI") are also far tighter than their assertions. The −0.65σ figure is the Layer-1 fixed point, not a measurement on `hierarchical_detrend` output.
- Location: [test_hierarchical.py:L343-L348](../tests/test_hierarchical.py#L343), [test_hierarchical.py:L409](../tests/test_hierarchical.py#L409), [test_hierarchical.py:L504](../tests/test_hierarchical.py#L504), [test_hierarchical.py:L164](../tests/test_hierarchical.py#L164)
- Evidence:
  - T1.4.3: "depth preserved within 5%" vs `measured_depth > true_depth * 0.5`, inside `if finite.any()`.
  - T1.5.1: `0.5 < recovery_pct < 1.5` vs a docstring of "within 10%".
  - T1.6.3: `h_rms < u_rms * 3.0` vs a docstring of "within 10% of UMI".
  - T1.2.3: `max_jump_ppm < 500` vs a docstring of "10 ppm".
  - The depth metric `1.0 - mean(det_in)` includes the ≈ −0.65σ Layer-1 offset (cval 3). That is invisible at σ = 1e-4 (T1.4.3, T1.4.5), ≈3% of the 1% depth at σ = 5e-4 (T1.5.1), and ≈650 ppm at σ = 1000 ppm.
- Why it matters: These tests do not support the precision claims made for H-UMI.
- Fix: Use the paper's metric, median(out) − median(in), at realistic σ, with tolerances derived from σ_depth.

### 05-29 🟡 Untraceable spec, heavy CPU runtime, duplicates
**Verification:** ✅ Verified — `.gitignore` L7 is `docs/`. A cascaded `hierarchical_detrend` calls `layer1_local` five times (L1764, inside `layer1_informed` at L1336, L1856, inside the second `layer1_informed`, and L1884). The duplicate `test_import` is at `test_hierarchical_kernel.py` L268–271, and the vectorized path takes the lower-middle median (L446–447).
- Location: [test_hierarchical.py:L3](../tests/test_hierarchical.py#L3), [test_hierarchical.py:L526-L529](../tests/test_hierarchical.py#L526)
- Evidence:
  - "Test IDs map to the Phase 1 document (docs/phases/PHASE-1-PROTOTYPE.md)", but `.gitignore:7 docs/` means the document is not in the repo.
  - About 12 `hierarchical_detrend` calls with L up to 10,000 each run the per-position Python loop (`for i in range(L)`, `hierarchical.py` L327) up to five times (L1, informed, cascade L1, informed, warm start), on 6 CI jobs.
  - `test_import` is duplicated in `test_hierarchical_kernel.py` L268–271.
- Why it matters: The test IDs cannot be traced by anyone else, CI is slow, and there is redundant code.
- Fix: Commit the phase specs, or drop the references. Use the existing vectorized unfold implementation (`_layer1_local_torch_per_point_asymmetry`, after fixing its lower-middle median) as the CPU fallback. Delete the duplicate import test.

**Improvements:**
- Move `_make_lc` and `_window_size` into `conftest.py`. They are duplicated here, in `test_umi.py`, `test_hierarchical_correlation.py` and `test_hierarchical_kernel.py`.
- Add a production-default smoke test that asserts W = 469 and cval = 3 flow through, so parameter drift is caught.

**Paper / referee relevance:**
- H-UMI Layer 1 at cval = 3 carries a larger offset (≈0.65σ for α = 2) than UMI (0.41σ). Any H-UMI detection claim (R1/R2) needs the same zero-mean analysis as 05-21.
- The batch-coupled cascade (05-27) is a reproducibility hazard for any published H-UMI table.

---

## `tests/test_hierarchical_batch.py` — 256 lines — untracked

**Role:** Tests `hierarchical_detrend_batch`: variable-length stars bucketed by length, padded, and processed in one call. Covers the API contract, batched-vs-per-star equivalence on GPU, CPU smoke tests and GPU speed.

**Walkthrough:**
- `L1` Docstring. `L3–L12` Imports (`math` unused).
- `L15–L16` Constants (`CADENCE_MIN` unused).
- `L19–L22` `requires_cuda` marker.
- `L25–L32` `_make_star(n, noise_std=1e-4, seed=42)`: numpy time (float64, starting at 0) and float32 flux. No NaNs, no gaps.
- `L40–L81` `TestBatchContract`:
  - `L43–L46` Empty input returns `[]`.
  - `L48–L56` Mismatched lengths raise `ValueError`.
  - `L58–L68` Output keys.
  - `L70–L81` Per-star lengths. The construction `stars = [(_make_star(1200), ...)]; ts = [s[0] for s in stars[0]]` is convoluted, and all three stars use seed 42.
- `L89–L168` `TestBatchedMatchesPerStarGPU` (skipped without CUDA):
  - `L93–L107` Reference `_per_star` calls `hierarchical_detrend` on `[1, L]` CUDA tensors.
  - `L109–L122` Same length (B=5, L=2000, seeds 0–4): det and trend compared with `atol=1e-4`. `ref_unc` is never compared.
  - `L124–L151` Lengths 1500/1700/1900/2000 in one bucket: 50 edge points trimmed, `diff.max() < 5e-3`.
  - `L153–L168` Lengths 800/1500/2500/900/2300 in three buckets: order and shape preserved.
- `L176–L205` `TestBatchedCPU`:
  - `L179–L189` Constant flux, B=3, L=800: det ≈ 1 within 1e-4.
  - `L191–L205` Lengths [800, 5, 1000]: the 5-point star gives `None` (`L < 10` skip at `hierarchical.py` L2017).
- `L213–L256` `TestBatchedSpeed.test_speedup_vs_per_star` (CUDA): B=20, L=5000, one warm-up, then a single timed run of each path. Asserts speedup > 1.2 (docstring says 1.5×).

**Issues:**

### 05-30 🟠 The equivalence tests cannot detect a broken batched path, and they avoid the coupling that makes batch ≠ per-star
**Verification:** ✅ Verified — `except Exception` falls back to per-star calls with identical arguments (L2071–2097). `ref_unc` is unpacked (L118, L138) but never compared. Every star has σ = 1e-4, so the cascade gate takes the same branch for all of them.
- Location: [test_hierarchical_batch.py:L109-L122](../tests/test_hierarchical_batch.py#L109), [hierarchical.py:L2071-L2097](../torchflat/hierarchical.py#L2071)
- Evidence:
  - `except Exception as e: logger.warning("Batch ... failed: %s. Falling back to per-star.", ...)` followed by per-star `hierarchical_detrend` calls. The tests never check `caplog`.
  - All stars are σ = 1e-4 clones (`_make_star(2000, seed=s)`), so the batch-global cascade gate (05-27) takes the same branch for every star.
  - `ref_det, ref_trend, ref_unc = ref[i]` is unpacked, but `ref_unc` is never compared.
- Why it matters: If the batched path raised on every input, these tests would still pass, because the fallback reproduces the reference exactly. Uncertainty equivalence, which the LD/GLS estimators consume, is untested.
- Fix: Add `assert "Falling back" not in caplog.text`. Include one variable star (2% sinusoid) and one noisy star (σ = 5e-3) in the batch. Compare `uncertainty` too.

### 05-31 🟠 Tolerance 25× looser than its own comment; float32 excuse is off by about 1000×
**Verification:** ✅ Verified — the comment says "Allow 200 ppm" but the code uses `5e-3` (L143/L151); the other comment says "allow 100 ppm" with `atol=1e-4` (L120–122).
- Location: [test_hierarchical_batch.py:L141-L151](../tests/test_hierarchical_batch.py#L141), [test_hierarchical_batch.py:L119-L122](../tests/test_hierarchical_batch.py#L119)
- Evidence: The comment says "Allow 200 ppm and trim edges", but the code has `assert diff.max() < 5e-3` (5000 ppm). Same-length: "dominated by float32 round-off … allow 100 ppm" with `atol=1e-4`, while float32 epsilon at unity is ≈1.2e-7.
- Why it matters: 5000 ppm is 5–50× typical transit depths. A padding leak that erases shallow transits in batched mode, the mode used for large benchmark runs, would pass.
- Fix: Measure the actual leak, set the tolerance to about 2× that value (the comment suggests ≤200 ppm), and fix the root cause (Layer-2 chunks over zero padding) so batched and per-star agree to ~1e-6.

### 05-32 🟠 No test of NaN or gapped input, although the batch path marks everything valid in one segment
**Verification:** ✅ Verified — `seg_batch` is all zeros (L2043) and `valid_batch[j, :n] = True` (L2053), with no NaN or gap handling. On the fallback path a NaN flux turns the bisquare weights into NaN (`NaN * 0`), which poisons the whole window. `_make_star` never produces NaNs or gaps.
- Location: [test_hierarchical_batch.py:L25-L32](../tests/test_hierarchical_batch.py#L25), [hierarchical.py:L2043](../torchflat/hierarchical.py#L2043), [hierarchical.py:L2053](../torchflat/hierarchical.py#L2053)
- Evidence: `seg_batch = torch.zeros(B, pad_length, dtype=torch.int32)` and `valid_batch[j, :n] = True`. There is no gap detection or NaN masking, only the docstring note "already quality-filtered". `_make_star` never produces NaNs or time gaps.
- Why it matters: A real TESS sector has a mid-sector gap. Batch windows and Layer-2 chunks will straddle it (ignoring the segment logic the per-star API supports), and a NaN flux propagates through the IRLS sums. No test would show it.
- Fix: Add tests with a 1-day time gap and with scattered NaNs, compared against per-star `hierarchical_detrend` with explicit `valid_mask` and `segment_id`. Then run `detect_gaps` and `~isnan` inside `hierarchical_detrend_batch`.

### 05-33 🟡 CI skips, unused names, timing in unit tests
**Verification:** ✅ Verified — `math` and `CADENCE_MIN` are unused, L72 wraps a tuple in a list, the assertion is `> 1.2` against a docstring of 1.5×, and 4 of the 10 tests are CUDA-only.
- Location: [test_hierarchical_batch.py:L3](../tests/test_hierarchical_batch.py#L3), [test_hierarchical_batch.py:L72-L74](../tests/test_hierarchical_batch.py#L72), [test_hierarchical_batch.py:L256](../tests/test_hierarchical_batch.py#L256)
- Evidence:
  - `import math` unused (F401); `CADENCE_MIN` unused.
  - `stars = [(_make_star(1200), _make_star(1500), _make_star(1800))]` wraps a tuple in a list.
  - `assert speedup > 1.2` vs the docstring's "at least 1.5x".
  - Four of 10 tests are CUDA-only and never run in CI.
- Why it matters: Clutter, and a flaky single-shot timing test inside the unit suite.
- Fix: Simplify the construction to `ts, fs = zip(*(_make_star(n) for n in (1200, 1500, 1800)))`. Move the speed test to `benchmarks/`.

**Improvements:**
- Parametrize the CPU and GPU equivalence tests over `device` with the conftest `device` fixture, which currently no test uses, so the CPU path gets the same equivalence check in CI.

**Paper / referee relevance:**
- Large-sample H-UMI results (for example 1000-star runs) go through this batched path. Its 5000 ppm tolerance and missing gap handling are reproducibility risks for those numbers.

---

## `tests/test_hierarchical_correlation.py` — 273 lines — untracked

**Role:** Tests `CorrelationStructure`, returned by `hierarchical_detrend(return_correlation=True)`: API contract, covariance block properties, rotation period, and transit-depth uncertainty. It was written for the earlier factored off-diagonal model. The model is now diagonal: `rho = (d == 0)` and σ scaled by `sigma_calibration = 1.279`.

**Walkthrough:**
- `L1–L5` Docstring: "Validates the off-diagonal noise correlation approximation". This is stale.
- `L7–L16` Imports.
- `L19` `CADENCE`.
- `L22–L32` `_make_lc`: float32 flux, σ = 1e-3 by default.
- `L40–L69` `TestApiContract`:
  - `L41–L45` Default call returns 3 outputs.
  - `L47–L56` `return_correlation=True` returns 4 and a `CorrelationStructure`.
  - `L58–L69` Field sanity: `cadence_days ≈ CADENCE` and `rotation_period_days.shape == (1,)`.
- `L77–L126` `TestCorrelationBlock` (`setup_method` reruns `hierarchical_detrend` for each of 5 tests, L=3000):
  - `L87–L90` Shape (10, 10).
  - `L92–L95` Symmetry.
  - `L97–L104` Diagonal equals `unc[i]**2` with rel 1e-5 (**fails**).
  - `L106–L116` PSD via `eigvalsh` with `np.random.choice` indices, where numpy is not seeded.
  - `L118–L126` ρ(0,1) > ρ(0,4) (**fails**: both are 0).
- `L134–L167` `TestCorrelationEdgeCases`:
  - `L135–L146` Points 1000 apart have covariance 0. Trivially true.
  - `L148–L157` A single-point block equals `unc²` (**fails**, ×1.636).
  - `L159–L167` Quiet star (σ = 1e-4) gives NaN rotation period.
- `L175–L221` `TestRotationCorrelation`:
  - `L176–L187` `_make_rotator`: 5 d, 0.5% amplitude, σ = 5e-4, L=10,000.
  - `L189–L199` Detected period between 3.5 and 7.0 d.
  - `L201–L221` Phase-correlation test: the comment admits it "just check[s] correlation_block runs and is finite"; the indices use `% 100`.
- `L229–L273` `TestDepthUncertainty`:
  - `L230–L243` Transit-depth uncertainty is finite and > 0.
  - `L245–L273` Correlated σ ≥ 0.95× naive and < 50× naive.

**Issues:**

### 05-34 🔴 Three tests fail deterministically against the current diagonal model
**Verification:** ✅ Verified — `rho = (d == 0)` is at L156, and static mode (the default `sigma_calibration_mode`) sets `sigma_calibration` = 1.279 at L1942. So diag/unc² = 1.279² = 1.636 and every off-diagonal is 0, and L102, L126 and L157 fail deterministically.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/05-34.py` (runs the three cited tests with pytest, then evaluates `correlation_block` directly on the test's own 3,000-point LC). Result: 3 failed. L102: `9.674e-07 == 5.914e-07`; L126: `assert 0.0 > 0.0`; L157: `1.084e-06 == 6.627e-07`. Directly: `corr.sigma_calibration = 1.279`, diag/unc² = 1.6358 at every index, and ρ[0,1] = ρ[0,4] = 0.0. In separate runs, the other 7 tests I could run on CPU pass (`test_far_apart_points_low_correlation`, `test_no_rotation_for_quiet_star` and 3 of the 4 rotation/depth tests; the last was cut off by the 3-minute limit). `.pytest_cache/v/cache/lastfailed` (2026-04-25) lists no correlation test, while `hierarchical.py` mtime is 04-25 and the test file's is 04-08. Severity: 🟠 is more proportionate than 🔴 — the tests are stale against a deliberate model change (CI red once committed), and the library output is not wrong.
- Location: [test_hierarchical_correlation.py:L97-L104](../tests/test_hierarchical_correlation.py#L97), [test_hierarchical_correlation.py:L118-L126](../tests/test_hierarchical_correlation.py#L118), [test_hierarchical_correlation.py:L148-L157](../tests/test_hierarchical_correlation.py#L148)
- Evidence:
  - Code: `rho = (d == 0).to(dtype)`; `sigma = uncertainty[idx] * float(self.sigma_calibration)` (`hierarchical.py` L156–158); `cs_cal = 1.0 if sigma_calibration_mode == "per_star" else 1.279` (L1942).
  - Direct evaluation with σ = 1e-3: `diag 1.635841e-06, unc^2 1e-06, ratio 1.6358`; `rho01 0.0 rho04 0.0 assert rho01>rho04 -> False`.
  - So `cov[k,k] == approx(unc**2, rel=1e-5)` fails at L102 and L157, and `rho[0,1] > rho[0,4]` fails at L126.
- Why it matters: The test suite is red for the untracked H-UMI code. Committing it breaks CI. It also shows these tests were not re-run after the model changed. The pytest cache has no record of them failing, so the last full run predates the change.
- Fix: Update the expectations to diag = (1.279·σ)² and all off-diagonals exactly 0, or delete the three tests along with the other factored-model tests (05-35).

### 05-35 🟠 The remaining tests pass for the wrong reasons; docstrings still describe the old model
**Verification:** ✅ Verified — under ρ = δ, `transit_depth_uncertainty` is exactly 1.279 × σ_naive, so L271 passes on the calibration constant alone. The docstrings at L3 and L169 still describe the correlated model.
- Location: [test_hierarchical_correlation.py:L245-L273](../tests/test_hierarchical_correlation.py#L245), [test_hierarchical_correlation.py:L1-L5](../tests/test_hierarchical_correlation.py#L1), [test_hierarchical_correlation.py:L201-L221](../tests/test_hierarchical_correlation.py#L201)
- Evidence:
  - The docstring says "the correlated formula should give a larger σ than the naive independent formula (because effective N is smaller)". Under ρ = δ, σ_corr = 1.279 × σ_naive, so it passes purely because of the calibration factor.
  - PSD and "far apart ≈ 0" are trivially true for a diagonal matrix.
  - `test_phase_correlation_shape` uses `5000 + n_in % 100` and only checks finiteness.
  - `transit_depth_uncertainty` is still documented as "Properly correlated standard error".
- Why it matters: The module title promises validation of the correlation model, but none of its tests would fail if the model were wrong. What the diagonal model actually rests on, `sigma_calibration = 1.279` (raw σ ≈ 0.782 × true), is not tested here.
- Fix: Replace the file with two tests. First, a calibration test: on white noise at σ ∈ {5e-4, 1e-3, 3e-3}, assert `median(unc)*1.279/σ_true ∈ [0.95, 1.05]`. Second, a depth-uncertainty coverage test comparing `transit_depth_uncertainty` with the empirical scatter of injected depths.

### 05-36 🟡 Unseeded RNG and repeated setup
**Verification:** ✅ Verified — `torch.manual_seed(0)` is followed by the global `np.random.choice` (L108–110). `setup_method` reruns `hierarchical_detrend` for each of the 5 tests.
- Location: [test_hierarchical_correlation.py:L108-L111](../tests/test_hierarchical_correlation.py#L108), [test_hierarchical_correlation.py:L78-L85](../tests/test_hierarchical_correlation.py#L78)
- Evidence: `torch.manual_seed(0)` followed by `np.random.choice(2000, 30, replace=False)`; torch's seed does not seed numpy. `setup_method` recomputes `hierarchical_detrend` five times through the CPU loop.
- Why it matters: Non-reproducible inputs and wasted CI time.
- Fix: Use `np.random.default_rng(0).choice(...)` and a class-scoped fixture.

**Improvements:**
- Simplify `CorrelationStructure` itself: with ρ = δ, `correlation_block` could return `torch.diag(σ²)`, and `transit_depth_uncertainty` is `s·sqrt(mean(u_in²)/n_in + mean(u_out²)/n_out)`. The unused `window_size`, `chunk_size` and `chunk_overlap` fields, and the unused `star` parameter of `correlation_block`, exist only for the abandoned model.

**Paper / referee relevance:**
- If H-UMI uncertainties are used for detection significance (R1/R2/R17), the 1.279 calibration and the diagonal-noise assumption need a real test. The claim "empirical ρ ≈ 0 at all lags" comes from a gitignored benchmark and is not checked in the test suite.

---

## `tests/test_hierarchical_kernel.py` — 363 lines — untracked

**Role:** Phase-2 tests for the H-UMI GPU kernels, keyed to `docs/phases/PHASE-2-GPU-KERNEL.md` (gitignored). Covers Layer-1 kernel vs CPU, the full GPU pipeline, VRAM, the kernel loader and speed. Almost everything is skipped without CUDA plus a compiled kernel.

**Walkthrough:**
- `L1–L5` Docstring.
- `L7–L13` Imports (`math` unused).
- `L15–L16` `CADENCE` and `CADENCE_MIN` (unused).
- `L18–L21` `requires_cuda`.
- `L24–L39` `_has_hierarchical_kernel()`, evaluated at import time inside `requires_kernel = skipif(not _has_hierarchical_kernel())`. On a GPU machine this calls `_get_hierarchical_kernel()` during collection, which may JIT-compile and permanently sets the loader's `_attempted` flag.
- `L42–L44` `_window_size` (duplicate of `test_hierarchical.py`).
- `L47–L64` `_make_lc_gpu` (CUDA tensors, float32 by default).
- `L72–L184` `TestLayer1Kernel` (`requires_kernel`, W = 361):
  - `L78–L112` T2.2.1: CPU float64 reference `_layer1_local_cpu(..., W, 5, 5.0, 2.0)` vs GPU float32 `layer1_local`. Trend only; median ppm diff < 100 behind an `if both_finite.any()` guard.
  - `L114–L120` T2.2.2: no NaNs.
  - `L122–L132` T2.2.3: edge uncertainty > interior (same fragile premise as 05-25); finite endpoints.
  - `L134–L152` T2.2.4: B=50 constant levels 0.5–2.95, |trend − level| < 0.01.
  - `L154–L177` T2.2.5: speed for B=50, L=14,000. The docstring target is < 2 ms per star; the assertion is < 10 ms.
  - `L179–L184` T2.2.6: constant input gives trend = 1 (1e-5); `flux[:] = 1.0` is redundant. The uncertainty returned alongside is never checked.
- `L192–L245` `TestFullGPUPipeline` (`requires_cuda`, not `requires_kernel`, so without the kernel it runs the Python loop on GPU tensors):
  - `L197–L209` T2.4.1: constant float64 input gives det ≈ 1.
  - `L211–L223` T2.4.4: peak VRAM < 500 MB for B=50, L=14,000.
  - `L225–L245` T2.4.5: memory growth < 50 MB over 20 runs.
- `L253–L271` `TestKernelLoader`:
  - `L256–L266` T2.5.4: CPU input stays on CPU and has a finite result.
  - `L268–L271` T2.5.5: import (duplicate).
- `L279–L363` `TestSpeedBenchmark` (`requires_kernel`, unseeded `torch.randn`):
  - `L283–L307` T2.6.1 TESS: spec < 5 ms per star, assertion < 20.
  - `L309–L332` T2.6.2 Kepler: spec < 2, assertion < 10.
  - `L334–L363` T2.6.3: H-UMI < 10× UMI time.

**Issues:**

### 05-37 🟠 The GPU-vs-CPU Layer-1 test is too weak to see known kernel/reference differences
**Verification:** ✅ Verified — the kernel's `target = n/2` bisection converges to the upper-middle order statistic (L225–236), while CPU `masked_median` averages the two middle values. The kernel returns `LARGE_UNCERTAINTY` when `n_above_final == 0` (L297–302); the CPU path returns 0 (L376–382). T2.2.1 compares trend only. Correction applied: L9 says only "(identical algorithm)"; "identical results" appears at L240.
- Location: [test_hierarchical_kernel.py:L78-L112](../tests/test_hierarchical_kernel.py#L78), [test_hierarchical_kernel.py:L179-L184](../tests/test_hierarchical_kernel.py#L179), [hierarchical_kernel.cu:L225](../torchflat/csrc/hierarchical_kernel.cu#L225), [hierarchical_kernel.cu:L297-L302](../torchflat/csrc/hierarchical_kernel.cu#L297)
- Evidence:
  - The test compares only `trend`, as a median of relative ppm, float32 GPU vs float64 CPU, on one star, with limit `< 100`. The PHASE-2 spec requires "within 1 ppm for 100 random stars".
  - Kernel median: `int target = n / 2;  // for even n, this gives the upper-middle`. The comment at L238–240 then claims the bisection "converges to a value between them", but it converges to x₍ₙ/₂₎. The CPU path averages the two middle values through `masked_median`.
  - Kernel uncertainty: `if (n_above_final > 0) unc = sqrt(...); else unc = LARGE_UNCERTAINTY;` (1.0). CPU: `n_above_final = ...clamp(min=1)` gives `unc = 0` (`hierarchical.py` L376–382). A constant star gets uncertainty 1.0 (100%) on GPU and 0 on CPU, and T2.2.6 checks only `trend`.
  - `hierarchical.py` L9–11 claims "identical algorithm" and L240 claims "identical algorithm, identical results".
- Why it matters: Differences between the reference and the kernel in exactly the outputs the downstream LD/GLS estimators consume (`uncertainty`) go undetected. The fused Layer-2 (`hierarchical_layer2_fused`) and Layer-3a (`hierarchical_layer3a_fused`) kernels have no equivalence test at all (no test references them).
- Fix: Run the kernel in float64 (`AT_DISPATCH_FLOATING_TYPES` supports double) against `_layer1_local_cpu` in float64 on noisy data with masked points, two segments and edges. Assert `max|Δ| < 1e-9` for trend, scale and unc. Fix the even-n median and the n_above = 0 case in whichever implementation is wrong. Add the same style of equivalence tests for the L2 and L3a fused kernels against their PyTorch fallbacks.

### 05-38 🟠 Effectively skipped in CI; kernel probed at collection time
**Verification:** ✅ Verified — `requires_kernel` evaluates `_has_hierarchical_kernel()` at import (L36–39). Under the CI setup only `TestKernelLoader` runs, 2 of 14 tests.
- Location: [test_hierarchical_kernel.py:L24-L39](../tests/test_hierarchical_kernel.py#L24)
- Evidence: `requires_kernel = pytest.mark.skipif(not _has_hierarchical_kernel(), ...)` runs `_get_hierarchical_kernel()` when the module is imported. Under the CI setup (CPU torch, `TORCHFLAT_NO_KERNEL=1`) only `TestKernelLoader`'s 2 of 14 tests run.
- Why it matters: The kernels have no CI coverage. On GPU machines a compile, possibly minutes long, happens during collection even for `pytest -k something_else`.
- Fix: Replace the collection-time probe with a session-scoped fixture that calls `pytest.skip` lazily. Document a manual or self-hosted GPU test step for releases.

### 05-39 🟡 Relaxed performance gates, unseeded timing inputs, leftovers
**Verification:** ✅ Verified — the assertions are 10 / 20 / 10 ms against docstrings of 2 / 5 / 2 ms. `torch.randn` at L290/L316/L341 is unseeded, `math` is unused and `flux[:] = 1.0` (L182) is redundant.
- Location: [test_hierarchical_kernel.py:L177](../tests/test_hierarchical_kernel.py#L177), [test_hierarchical_kernel.py:L307](../tests/test_hierarchical_kernel.py#L307), [test_hierarchical_kernel.py:L332](../tests/test_hierarchical_kernel.py#L332), [test_hierarchical_kernel.py:L7](../tests/test_hierarchical_kernel.py#L7)
- Evidence: `assert per_star_ms < 10` vs "<2ms"; `< 20` vs "<5ms"; `< 10` vs "<2ms". Each is a single-shot `perf_counter` measurement. `torch.randn` is unseeded. `import math` is unused (F401). `flux[:] = 1.0` is redundant. `test_import` is duplicated.
- Why it matters: Passing does not demonstrate the documented speed targets, and timing assertions inside unit tests are flaky.
- Fix: Move speed and VRAM checks to `benchmarks/` with repeated timings and median reporting. Keep the spec numbers in the benchmark output.

**Improvements:**
- Merge `_window_size` and `_make_lc_gpu` into `conftest.py`, parametrized by device.
- Record in one place which kernel entry points each test covers: `hierarchical_layer1` (weak), `hierarchical_layer2_fused` (none), `hierarchical_layer3a_fused` (none), `umi_detrend_direct` (none), `umi_median_mad` (none).

**Paper / referee relevance:**
- Any H-UMI speed claim should come from benchmarks, not from these relaxed test gates (4–5× looser than the docstring targets: 10 vs 2, 20 vs 5 and 10 vs 2 ms per star).
- The GPU/CPU uncertainty divergence matters if H-UMI uncertainties feed a detection statistic (R1/R2/R17).

---

## Cross-file observations

- **CI coverage.** `ci.yml` installs CPU-only torch and sets `TORCHFLAT_NO_KERNEL=1`, so:

  | File | Tests run in CI |
  |---|---|
  | `test_kernel.py` | 0 of 17 |
  | `test_hierarchical_kernel.py` | 2 of 14 |
  | `test_hierarchical_batch.py` | 6 of 10 |
  | `test_umi.py`, `test_injection.py` | all, fallback path only |

  No GPU kernel (`umi_detrend_direct`, `umi_median_mad`, `hierarchical_layer1`, `hierarchical_layer2_fused`, `hierarchical_layer3a_fused`) has a reference-equivalence test anywhere, in CI or locally. The conftest `device` fixture is unused by every test.

- **What happens when the untracked tests are committed.** CI goes red on several counts:
  - 4 deterministic failures: 05-23 and the three in 05-34.
  - 9 batman `ModuleNotFoundError`s (05-16).
  - Ruff E702 and F401 violations (05-20); `torchflat/depth_estimator.py` L63 also has E702, and `torchflat/hierarchical.py` L289 has an f-string without placeholders (F541), so `ruff check torchflat/` fails too.
  - Stale entries in `.pytest_cache/v/cache/lastfailed` (`test_depth_recovery_box[0.001]`, `test_variable_star_larger_bias`, `test_bias_scales_with_amplitude`) suggest tests were rewritten or dropped after failing rather than investigated.

- **Inconsistent defaults across the tested entry points:**
  - `umi_detrend`: 0.5 d, cval 5, α 2.0, 5 iterations.
  - `preprocess_track_a`: α **1.5**, **10** iterations.
  - `hierarchical_detrend` and `hierarchical_detrend_batch`: **0.65 d**, cval **3.0**, α 2.0.
  - `layer1_local`: W 361, cval 5.0.

  Most unit tests use the layer-level defaults, which are not what the paper or H-UMI benchmarks run.

- **The baseline offset is untested everywhere.** No test references `UMI_BIAS_PPM` or checks `median(detrended) − 1`. The numpy fixed-point calculation shows the offset is ≈ k(α, cval)·σ:

  | α | cval | k |
  |---|---|---|
  | 1.0 | 5 | 0.0007 |
  | 1.5 | 5 | 0.188 |
  | 2.0 | 5 | 0.408 |
  | 1.5 | 3 | 0.358 |
  | 2.0 | 3 | 0.652 |

  This matches the ratio in the paper's table, so the offset is per-star and depends on magnitude. `ld_matched_filter` and `wls_depth_fit` do not fit a baseline (05-17, 05-21), so the offset propagates into depth (+45% at 1000 ppm) and LRT (+4.6 to +9.0 on pure noise) unless callers renormalize, as the benchmarks do ad hoc.

- **Duplicated helpers.**
  - `_make_lc` is defined 3 times (`test_umi.py`, `test_hierarchical.py`, `test_hierarchical_correlation.py`), with variants `_make_lc_gpu`, `_make_star` and `_make_injection_star`.
  - `_window_size` is defined twice.
  - `CADENCE` is defined in 6 files, and `test_import` twice.
  - The conftest factories (`synthetic_flat_lc`, `synthetic_transit_lc`, `synthetic_gapped_lc`, `device`) go unused by all nine files.
  - Ponytail recommendation: one conftest light-curve factory with `device`, `dtype`, `noise`, `gaps` and `transit` parameters, and delete the per-file helpers.

- **Dead code kept alive by tests.** `_select_poly_degree` and `_irls_poly_fit` in `hierarchical.py`, the always-zero `bias_correction`, `umi_median_mad` (exported, never called), and `CorrelationStructure`'s unused `window_size`, `chunk_size` and `chunk_overlap` fields and the unused `star` parameter of `correlation_block`.

- **Reproducibility hazards.**
  - Unseeded `torch.randn` (`test_kernel.py` L130, L189; `test_hierarchical_kernel.py` L290, L316, L341) and unseeded `np.random.choice` (`test_hierarchical_correlation.py` L110).
  - Test IDs refer to gitignored `docs/phases/*.md`.
  - Batch-composition-dependent H-UMI output: the global cascade gate at `hierarchical.py` L1839–1851, and the first-star quantile index in the CPU rotation gate at L1170–1175.
  - Two hand-maintained kernel sources, `csrc/*.cu` and the hipified `csrc/build/*_hip.cpp`, with no test tying them together. I checked the key lines and they agree today.
  - `torchflat/csrc/build/` holds many stray artifacts (`test_gfx1200_ext.pyd`, `test_kernel.cpp`, …). The `csrc/build/*.cpp` package-data glob would ship `test_*.cpp` in a wheel.
  - The uncommitted `torchflat/__init__.py` (needed by both `test_import` tests) sets `__version__ = "0.9.21"` while `pyproject.toml` says 0.9.22.

- **What the paper and referee report need from the tests.** The test suite supports neither "identical results" for the fallback (preprint L253) nor any detection claim (R1/R2).
  - Detection: the most direct additions are a null-distribution test and an offset test for the LD matched filter (05-21). Together they quantify R17 in about 30 lines.
  - Depth: a magnitude-stratified injection grid in `test_injection.py`, with σ ∈ {200, 1000, 5000} ppm, depths 100–10,000 ppm and durations 1–13 h, answers R6/R11/R3 at unit-test scale.

---

## Verification summary

Adversarial verification, 2026-09-22. I opened every cited line in the tests, `torchflat/umi.py`, `_utils.py`, `hierarchical.py`, `depth_estimator.py`, `ld_detector.py`, `clipping.py`, `pipeline.py`, both `.cu` kernels, `ci.yml`, `pyproject.toml`, the preprint (`overleaf/v2/preprint.tex` L216, L252–254, L550–559) and `docs/phases/PHASE-1/2-*.md`. I reproduced the key numbers with short CPU-only runs: the numpy fixed point, `wls_depth_fit` with an offset, the LRT null shift, the `_layer1_local_cpu` edge uncertainty for seeds 42 and 1, full-vs-diagonal GLS, template depth and T14. I ran no tests and no GPU code.

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 05-1 | 🟠 Medium | ✅ Verified | Checked windows never reach index 2000 |
| 05-2 | 🟠 Medium | ✅ Verified | k(α, cval) reproduced (0.409σ at α = 2) |
| 05-3 | 🟠 Medium | ✅ Verified | Four guards confirmed |
| 05-4 | 🟡 Low | ✅ Verified | Comment says 1.5; default is 2.0 |
| 05-5 | 🟡 Low | ✅ Verified | Duplicate and loose bounds confirmed |
| 05-6 | 🟠 Medium | ✅ Verified | Downgraded from 🔴: untested claim, not a demonstrated divergence; extra caller in benchmarks |
| 05-7 | 🟠 Medium | ✅ Verified | 0 of 17 tests in CI |
| 05-8 | 🟡 Low | ✅ Verified | Downgraded from 🟠: leak needs `torch.sort` to raise |
| 05-9 | 🟡 Low | ✅ Verified | Unseeded `randn`, path not observable |
| 05-10 | 🟠 Medium | ✅ Verified | Track A defaults α = 1.5, 10 iterations |
| 05-11 | 🟠 Medium | ✅ Verified | Cache entry confirmed; "dropped" is inferred |
| 05-12 | 🟠 Medium | ✅ Verified | Only length and count asserted |
| 05-13 | 🟠 Medium | ✅ Verified | Docstring wrong: boxes ≥ ~26 min are never clipped |
| 05-14 | 🟡 Low | ✅ Verified | 1000 ppm bound ≫ offset |
| 05-15 | 🟡 Low | ✅ Verified | First event inside the NaN edge |
| 05-16 | 🔴 High | ✅ Verified | batman version corrected to 2.5.3 |
| 05-17 | 🟠 Medium | ✅ Verified | +45% reproduced (0.0014487) |
| 05-18 | 🟠 Medium | ✅ Verified | Full vs diagonal agree to 1.8e-16 |
| 05-19 | 🟡 Low | ✅ Verified | Bias and T14 = 5.66 h reproduced |
| 05-20 | 🟠 Medium | ✅ Verified | Plus F541 at `hierarchical.py` L289 |
| 05-21 | 🟠 Medium | ✅ Verified | LRT shift +4.4 / +9.1 reproduced |
| 05-22 | 🟡 Low | ✅ Verified | Analytic LRT corrected to ≈66 |
| 05-23 | 🔴 High | ✅ Verified | Signature has no `flux` |
| 05-24 | 🟠 Medium | ✅ Verified | Spec says 1 ppm; test allows 10 |
| 05-25 | 🟠 Medium | ✅ Verified | Seed-1 failure reproduced exactly |
| 05-26 | 🟠 Medium | ✅ Verified | Dead helpers have no callers |
| 05-27 | 🟠 Medium | ✅ Verified | Batch-global gate and first-star k confirmed |
| 05-28 | 🟡 Low | ✅ Verified | σ per test and docstring gaps corrected |
| 05-29 | 🟡 Low | ✅ Verified | Five Layer-1 passes per call |
| 05-30 | 🟠 Medium | ✅ Verified | Fallback masks batch-path failures |
| 05-31 | 🟠 Medium | ✅ Verified | 5e-3 vs "200 ppm" comment |
| 05-32 | 🟠 Medium | ✅ Verified | NaN poisons the IRLS weights |
| 05-33 | 🟡 Low | ✅ Verified | 4 of 10 tests CUDA-only |
| 05-34 | 🔴 High | ✅ Verified | diag ratio 1.279² = 1.636; ρ off-diagonal = 0 |
| 05-35 | 🟠 Medium | ✅ Verified | σ_corr = 1.279 σ_naive exactly |
| 05-36 | 🟡 Low | ✅ Verified | Global numpy RNG unseeded |
| 05-37 | 🟠 Medium | ✅ Verified | Upper-middle median and unc 1.0 vs 0; L9 wording corrected |
| 05-38 | 🟠 Medium | ✅ Verified | Probe runs at collection time |
| 05-39 | 🟡 Low | ✅ Verified | Gates 4–5× looser than docstrings |

**Counts:** 39 issues, 39 ✅ verified, 0 ❌ refuted, 0 ⚠️ unclear. Final severities: 3 🔴 High (05-16, 05-23, 05-34), 23 🟠 Medium, 13 🟡 Low. Two severities changed: 05-6 🔴→🟠 and 05-8 🟠→🟡.

**Corrections made in place:**
- 05-6: added the `benchmarks/bench_all_methods.py` L66 caller.
- 05-13: box transits longer than ~13 cadences are not clipped at all.
- 05-16: batman version is 2.5.3.
- 05-22: analytic LRT is ≈66, not 57.
- 05-28: per-test σ values and docstring gaps for T1.5.1 and T1.6.3.
- 05-37: `hierarchical.py` L9 wording.
- `CorrelationStructure`: `star` is a method parameter, not a field.
- Added the F541 at `hierarchical.py` L289 to the lint findings.

Coverage check: all nine assigned files have their own section, and every test function and helper is walked through.

# 02 — UMI algorithm, kernel loader, CUDA/HIP UMI kernel, estimators

> **Scope.** Line-by-line audit of `torchflat/umi.py`, `torchflat/_kernel_loader.py`, `torchflat/csrc/umi_kernel.cu`, `torchflat/csrc/umi_ext.cpp`, `torchflat/csrc/hierarchical_ext.cpp`, `torchflat/depth_estimator.py`, `torchflat/ld_detector.py`, `torchflat/cbv.py`, and the handwritten sources in `torchflat/csrc/build/` (`umi_kernel_hip.cpp`, which I diffed against `umi_kernel.cu`, plus `test_combined.cpp`, `test_error_check.cpp`, `test_kernel.cpp`, `minimal.hip` and `simple_test.hip`). The binary artifacts are listed by name only. Audit date: **2026-09-22**. The repo was not modified. I read the callees `_utils.masked_median`, `batching.assemble_batch/bucket_stars`, `quality.quality_filter`, `gaps.detect_gaps`, `normalize.normalize_track_a`, `hierarchical.CorrelationStructure.correlation_block`, `cli.py` (bias correction), `tests/test_kernel.py` and the preprint (`overleaf/v2/preprint.tex`, the version the referee reviewed; every "preprint L…" citation below refers to this file, not to the stale `paper/preprint.tex`) §2 and §4 only as far as I needed to judge correctness. I ran a few short **CPU-only** checks on the pure-PyTorch fallback, batman and the WLS estimator, each under 60 s with synthetic data. The findings quote their results as "audit check". Severity legend: 🔴 High = wrong results / crash / data loss / invalid science claim; 🟠 Medium = latent bug, fragile, misleading, reproducibility hazard; 🟡 Low = dead code, style, nit.

## Batch summary

- **Implemented algorithm.** `umi_detrend` computes a sliding window of W samples. W is `round(0.5 d / median cadence)`, then the median over stars in the batch, then `max(·,3) | 1`. That gives 361 for TESS 2-min and 25 for Kepler LC. The window keeps only points that are valid and in the same segment as the window centre. Phase 1 takes the exact median (quickselect in the kernel, `torch.sort` in the fallback; the two middle values are averaged for even n). Phase 2 takes the scale `s = 0.6745·sqrt(mean((x−med)² | x>med))`, clamped to ≥1e-10. Phase 3 runs **exactly 5** asymmetric Tukey-bisquare IRLS steps: `u=(x−μ)/(c·s)`, c = 5, `u_eff = α·u` for u<0 with α = 2, `w=(1−u_eff²)²·[|u_eff|<1]`, `μ←Σwx/Σw`. There is no convergence test. The output is `detrended = flux/trend`. It is NaN at array edges (W//2 samples at each end), in windows with fewer than `min_segment_points` valid points, and wherever trend ≤ 0.
- **Where the −451 ppm comes from.** Below-location residuals are multiplied by α before weighting, so the IRLS fixed point sits **above** the true centre. The detrended flux is therefore biased low. The code has **no** bias correction or re-normalisation. `UMI_BIAS_PPM` is a constant lookup that only `cli.py --bias-correct` uses. The audit check shows the offset is **not constant**. It is ≈ −0.41 σ_point at α = 2: −40 ppm at σ = 100 ppm and −2032 ppm at σ = 5000 ppm. It also grows with stellar variability. That contradicts the paper's "constant offset" argument (§4.5, R9/R17) and the code's constant table (02-2).
- **Python fallback vs kernel.** The constants (0.6745, 1e-10 floors, c, α, the even-n median) and the window/segment/edge logic match. They are **not** numerically identical. The fallback is poisoned by NaN flux at *masked* cadences (NaN·0 = NaN), and the pipeline leaves PDCSAP NaNs in the flux tensor. One such NaN erased 361 trend values in the audit check (02-1, 🔴). The two paths also treat `Σw≈0` differently. The CUDA build uses `--use_fast_math` and the HIP build does not. No test checks the UMI kernel's output (only a GPU timing test executes it), so the "identical results" claim has never been tested (02-3).
- **What "unfold" means (R8).** In the fallback, `Tensor.unfold(1, W, 1)` builds a strided *view* `[B, N_pos, W]` whose row p is `flux[p:p+W]`, one row per window position. `.contiguous()` then materialises it, which costs W× the memory, and several such tensors exist at once. The fused kernel avoids this: each thread indexes `flux[star, pos:pos+W]` directly.
- **Build and load.** On CUDA, `torch.utils.cpp_extension.load` compiles and caches in the torch extensions dir. On ROCm, only **Windows with the pip ROCm 7.2 SDK** works. It uses a hand-hipified copy in the gitignored `csrc/build/`, compiles with amdclang++ hard-coded to **`--offload-arch=gfx1200`**, and caches a `.pyd` in the package dir with no source-hash check. Linux ROCm can never build the kernel (02-12). Other AMD archs crash or produce garbage, because kernel launches are never error-checked (02-11, 02-18). `TORCHFLAT_NO_KERNEL=1` forces the fallback.
- **Kernel robustness.** `umi_detrend_direct_cuda` does not check `W ≤ 512` (unlike the sibling entry points), shapes or devices. Direct callers (CLI, several benchmarks) can overflow the 512-element per-thread buffer (02-19). `umi_median_mad` is dead code.
- **`depth_estimator.py` / `ld_detector.py`.** Both assume the out-of-transit baseline is exactly 1.0. A residual offset therefore goes straight into depth (+371 ppm for a −400 ppm offset, audit check) and into the matched-filter statistic under H0, whose bias grows ∝ √N_in (02-22, 02-27). The fitted "depth" is (Rp/R★)², not the observed depth (×1.2 at the centre). The template shape is taken at 1% depth, which overestimates shallow depths by 3–4%. When a/R★ is derived from duration, impact is ignored, which shortens the template 23% at b = 0.7. There is no exposure-time integration for Kepler 30-min data.
- **`cbv.py`.** A minimal SVD cotrender. It has no noise weighting, no quiet-star selection and no transit masking, and uses plain least squares with 8 regressors. It is mis-attributed to Kepler "TPS" (it should be PDC) and is applied to PDCSAP flux, which is already cotrended.
- **Hygiene.** `csrc/build/` holds 5 debug sources and 34 binaries (≈ 15 MB) from the March ROCm bring-up and later cached builds, including an orphan `torchflat_masked_median_ext72.pyd` whose source is gone. All of it is gitignored except `umi_kernel_hip.cpp`, which is force-tracked. `hierarchical_kernel_hip.cpp` is **not** tracked, yet the loader needs it (02-14).

---

## `torchflat/umi.py` — 230 lines — modified (uncommitted)

**Role:** The public UMI detrender. It picks the window size, dispatches to the fused GPU kernel when possible and otherwise runs a pure-PyTorch `unfold`+`sort` implementation. It maps window locations back to a `[B, L]` trend and returns `flux/trend`. It also exports the `UMI_BIAS_PPM` lookup table.

**Walkthrough:**
- `L1–L10` Module docstring. It claims the module "Computes exact median + MAD" (stale: the scale has been upper-RMS since v0.9.1) and "Two execution paths (identical algorithm, identical results)".
- `L12–L16` Imports `torch`, plus `MIN_SEGMENT_LENGTH` (= 50, `_utils.py:L20`) and `masked_median` (torch.sort-based, numpy even-n convention) from `_utils`.
- `L18–L27` `UMI_BIAS_PPM = {1.0:-2, 1.5:-209, 2.0:-451, 2.5:-687, 3.0:-896}`, keyed by **asymmetry**. The comment says it was "measured on 10,000 real TESS stars … median shift on flat stars". It is a single population constant per α, with no dependence on noise level or variability (see 02-2). No library code uses it; only `cli.py:L251–L270` does, behind `--bias-correct`.
- `L30–L41` Signature `umi_detrend(flux, time, valid_mask, segment_id, window_length_days=0.5, n_iter=5, cval=5.0, min_segment_points=50, dtype=float32, asymmetry=2.0) -> (detrended, trend)`. Inputs are all `[B, L]`: flux float, time float64, valid bool, segment_id int32.
- `L42–L69` Docstring. "cval: rejection threshold in MAD units" is technically in units of the MAD-*equivalent* 0.6745·σ_upper. It says asymmetry 1.0 gives "zero bias".
- `L70–L71` Shapes and device.
- `L73–L83` **Step 0, window size.** `dt=time[:,1:]-time[:,:-1]` `[B,L-1]` is masked by both endpoints being valid. `masked_median` gives the per-star cadence `[B]`. `win_samples = round(0.5/cadence)` is computed per star, and **one W for the whole batch** is taken as `torch.median` over stars (the lower median for even B). Then `max(W,3)` and `W | 1`, a bitwise OR that makes W odd (360→361). W is counted in *samples*, not time, so any within-segment gaps stretch the physical window.
- `L85–L89` If `min_segment_points > W//2`, it is replaced by `max(W//3, 5)`. That gives 8 for Kepler LC (W = 25) and leaves TESS at 50. The replacement also hits values the caller passed explicitly (02-9).
- `L91–L93` If `L < W`, all-NaN detrended and trend are returned silently.
- `L95` `N_pos = L-W+1` window positions. Position p covers indices `[p, p+W)` with centre `p+W//2`.
- `L97–L113` **Kernel selection.** The kernel is used only if `flux.is_cuda and W <= 512` and `_get_umi_kernel()` returns a module with `umi_detrend_direct`. Otherwise, on CUDA, the first call logs a one-time warning: "UMI kernel not available … Install ROCm/CUDA toolkit". The same message fires when the real cause is W > 512 (02-5). The one-time flag is stored as a function attribute `umi_detrend._warned_fallback`.
- `L115–L123` **Kernel path.** Calls `umi_detrend_direct(flux.to(dtype), valid_mask, segment_id, W, cval, asymmetry, n_iter, min_segment_points)` and gets back `location [B, N_pos]` in `dtype`. The kernel handles segments and `min_valid` internally.
- `L124–L193` **Fallback path**, with uncommitted memory-hygiene `del`s:
  - `L126–L134` A new comment reports *silent tensor corruption near the VRAM limit on AMD HIP + Windows with ≥1000 stars*. The workaround is to delete intermediates and call `empty_cache` (02-7).
  - `L135–L145` `unfold(dimension=1,size=W,step=1)` produces `[B,N_pos,W]` views of flux, valid and seg, then `.contiguous()` copies them. `center_seg` is the segment at column `W//2`. `window_valid = valid & (seg == center_seg)` restricts each window to the centre's segment, the same rule as the kernel. `valid_f` is a float copy and `n_valid` is its sum clamped to ≥1.
  - `L147–L162` **Phase 1.** `working = flux_windows.clone()`, invalid entries set to +inf, full `torch.sort` over the last dimension, then gather the elements at `(n−1)//2` and `n//2` and average them. This matches the kernel's even-n median. A window with no valid points gets +inf (masked later).
  - `L164–L179` **Phase 2.** `residuals = flux_windows − location`, `above = (residuals>0) & window_valid`, `n_above` clamped to ≥1, `upper_rms = sqrt(Σ residual²·above / n_above)`, `scale = 0.6745·upper_rms`, `safe_scale = cval·clamp(scale,1e-10)`. Note that `residuals**2 * above_f` computes NaN·0 = NaN wherever flux is NaN at a masked cadence (02-1).
  - `L181–L191` **Phase 3**, `n_iter` IRLS steps. `u=(x−μ)/safe_scale`, `u_eff=where(u<0, α·u, u)`, `w=(1−|u_eff|²)²·[|u_eff|<1]·valid_f`, `μ = Σ(x·w)/clamp(Σw, 1e-10)`. If Σw = 0 this sets μ = 0, whereas the kernel keeps the previous μ (02-3). There is no convergence criterion (02-4).
  - `L193` Frees the big tensors.
- `L195–L200` **Step 2.** `trend` `[B,L]` is filled with NaN, then `trend[:, W//2 : W//2+N_pos] = location`. The first and last W//2 samples of the *array* stay NaN, which is 6 h each at default settings. Stars padded by `assemble_batch` get one-sided windows at their true end instead. Stars whose raw length exceeds `pad_length` are truncated and lose their last W//2 retained points (02-6, 01-13).
- `L202–L211` Fallback only: windows whose valid count is below `min_segment_points` are set to NaN, matching the kernel's `n < min_valid` check.
- `L213–L221` **Step 3.** `trend_out = trend.to(flux.dtype)`. `detrended = flux/trend_out` where `trend>0 & valid & finite`, otherwise NaN. The returned `valid_mask` is not updated, so callers still treat edge points as valid even though they are NaN (see Cross-file).
- `L223–L230` Uncommitted: on the fallback path on CUDA, delete `trend`, `location` and `window_valid` and call `torch.cuda.empty_cache()`. Returns `(detrended, trend_out)`.

**Uncommitted diff vs HEAD (`git diff HEAD`):** only memory hygiene. It adds about 15 `del` statements in the fallback, the long "silent tensor corruption" comment (`L126–L134`), and the final `empty_cache()` block (`L223–L228`). The algorithm and constants are unchanged.

**Issues:**

### 02-1 🔴 Fallback path turns every masked NaN cadence into W NaN trend values (kernel path does not)
**Verification:** ✅ Verified — re-ran on CPU (`TORCHFLAT_NO_KERNEL=1`, L=3000, 2-min): finite trend 2640 → 2279 after one NaN at an invalid cadence; the NaN reaches `upper_sq` (L171) → `safe_scale` NaN → all weights NaN. `assemble_batch` only interpolates NaN runs ≤ 4 cadences (`batching.py:L157–L169`), so longer NaN runs do reach `umi_detrend`. A NaN in a *different* segment inside the window poisons it too.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/02-1.py` (fallback, CPU, `TORCHFLAT_NO_KERNEL=1`); synthetic L=3000 2-min: finite trend 2640 → 2279 (exactly W=361 lost) from one NaN at a masked cadence, back to 2640 once masked flux is zeroed; a NaN just across a segment break also poisons 179 windows of the other segment. Real data: 40 TESS S1 SPOC stars through the pipeline steps (`assemble_batch` → `quality_filter` → `detect_gaps` → `rolling_clip` → `umi_detrend`) leave 62,513 NaNs in the flux tensor, and the fallback returns NaN detrended flux at 194,392 of 728,559 otherwise-finite valid cadences (26.7 %, 40/40 stars, median 4,860 per star; identical at α=1.5/10 iter and α=2/5 iter; bit-identical trend wherever both are finite). Public `preprocess_track_a(device="cpu")` on 8 stars: 101,794 finite detrended vs 145,767 with masked NaNs zeroed (indicative only, since bucket padding/truncation differs). Kernel immunity confirmed by reading `umi_kernel.cu:L188–L193` (gathers only `v[idx] && same segment`; GPU not run). Minor correction: at 2-min the W > 512 fallback starts at `window_length_days ≳ 0.711`, not 0.72. 🔴 is proportionate (silent loss of about a quarter of real TESS data on every fallback run).
- Location: [umi.py:L171](../torchflat/umi.py#L171), [umi.py:L187](../torchflat/umi.py#L187), [umi.py:L190](../torchflat/umi.py#L190)
- Evidence: `upper_sq = ((residuals ** 2) * above_f).sum(dim=-1)` and `weights = ((1.0 - u_abs ** 2) ** 2) * (u_abs < 1.0).to(dtype) * valid_f`. Masking by multiplication leaves NaN·0 = NaN. The pipeline keeps NaN flux in the tensor and only masks it: `batching.py:L144–L177` copies the raw `f`, and `quality.py:L28` sets `valid &= isfinite(flux)`. Audit check on CPU, L = 3000, 2-min cadence: finite trend points fell from **2640 to 2279**, i.e. W = 361 lost, after adding **one** NaN at a cadence already marked invalid. The kernel gathers only `v[idx]` points (`umi_kernel.cu:L191`) and is unaffected.
- Why it matters: TESS/Kepler PDCSAP has many NaN cadences (momentum dumps, flagged data). Every run that uses the fallback loses about 12 h of data around each one: CPU runs, `TORCHFLAT_NO_KERNEL=1`, any W > 512 (20-s cadence, Kepler SC, `window_length_days ≥ 0.72` at 2-min), and CUDA machines without nvcc. This silently changes recovery statistics and makes "identical results" false.
- Fix (one line): before unfolding, `flux_compute = flux.to(dtype).masked_fill(~valid_mask, 0.0)` (or `torch.nan_to_num`). Add a test with a NaN at an invalid cadence.

### 02-2 🔴 The "constant −451 ppm" bias is really ≈ −0.41 σ_point; the constant `UMI_BIAS_PPM` table is wrong for most stars and not what the paper describes
**Verification:** ✅ Verified — the estimator is location–scale equivariant, so the offset must scale with σ. Re-run (f64, α = 2, 5 iterations, different seed): trend offset +39 / +423 / +2122 ppm at σ = 100 / 1000 / 5000 ppm (0.39–0.42σ). Paper v2 L216 ("constant … −451 ppm") and L500–L502 ("indexed by variability amplitude") match the quotes; paper L489–L490 itself reports −7240 ppm on variable stars. `--bias-correct` is opt-in (`cli.py:L134`, `store_true`). The table's only data source is `results/asymmetry_10k_stars.json` (`bias_ppm`), and no script in `benchmarks/` writes that file.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/02-2.py` (fallback, f64, 5 iter, L=20000 white noise): detrended mean offset at α=2 is −41.7 / −411.9 / −2030 ppm at σ = 100 / 1000 / 5000 ppm (k = −0.417 / −0.412 / −0.406); k(1)≈0, k(1.5)≈−0.19, k(2.5)≈−0.61, k(3)≈−0.81. The table ratios 0.463 / 1.523 / 1.987 match the k ratios 0.466 / 1.487 / 1.954, so the table is k(α) × ≈1095 ppm. Real TESS S1 (40 SPOC stars, α=2, masked NaNs zeroed): median offset −394 ppm, but median(offset/σ_ptp) = −0.402 and corr(σ, offset) = −0.98; the quietest decile sits at −121 ppm and the noisiest at −3748 ppm; 17/40 stars are > 50 % away from −451 (an earlier 120-star run gave 65/120, median −455, corr −1.00). A 0.5 %, P = 2 d sinusoid gives mean −890 ppm and phase-binned −1373…−40 ppm, so the offset is not uniform across cadences either. The stored `results/systematic_analysis.json` agrees independently (normal stars −340 ppm at median std 800 ppm ≈ −0.43σ; variables −7240). Paper L216, L500–L502 and L552–L553 are quoted correctly, and `cli.py:L251–L268` subtracts a fixed −451 ppm from `detrended`. Nuance the issue omits: `normalize_track_a` (`normalize.py:L25–L27`) divides the Track A windows by the per-star median, so a per-star constant offset does not reach the windows. It survives in the returned `trend`/`detrended`, for direct `umi_detrend` callers and in `--bias-correct` output, and the phase-dependent part survives everywhere. 🔴 is proportionate: an invalid paper claim plus a wrong shipped correction.
- Location: [umi.py:L21](../torchflat/umi.py#L21)
- Evidence: `UMI_BIAS_PPM = {1.0: -2, 1.5: -209, 2.0: -451, 2.5: -687, 3.0: -896}`. The estimator is location–scale equivariant: `s ∝ upper-RMS ∝ σ`. Its fixed point is therefore `μ − μ₀ = k(α, c)·σ`. Audit check, white Gaussian noise, fallback path, 5 iterations:

  | α | σ = 100 ppm | σ = 1000 ppm | σ = 5000 ppm |
  |---|---|---|---|
  | 1.0 | +0.2 ppm | +10.7 | +31 |
  | 1.5 | −18.5 (−0.19σ) | −196 (−0.20σ) | −924 (−0.19σ) |
  | 2.0 | **−40.5 (−0.41σ)** | −414 (−0.41σ) | **−2032 (−0.41σ)** |
  | 3.0 | −79 (−0.79σ) | −784 (−0.78σ) | −3994 (−0.80σ) |

  The table's ratios (209/451 = 0.46, 896/451 = 1.99) match these k(α) ratios (0.46, 1.93). So the table is just k(α) × a typical σ of ≈ 1.1 × 10³ ppm. Variability changes the offset further. Same σ = 1000 ppm, α = 2: quiet star mean −398 ppm; star with a 0.5% P = 2 d sinusoid, mean −879 ppm, and phase-binned residual range −1270…−26 ppm. The paper (preprint L500–L502) says "A bias correction lookup table **indexed by variability amplitude** is provided", but the code is indexed by α.
- Why it matters: `cli.py --bias-correct` adds +451 ppm to every star. For a bright star (σ ≈ 100 ppm) that creates a **+410 ppm** offset; for a faint star it leaves about −1600 ppm. The paper's claims in §2.4 and §4.5 ("constant offset … applied uniformly to all cadences … without creating periodic structure") are contradicted by the code's own behaviour.
- Fix: correct the bias inside the estimator, where σ is already known. After the IRLS loop, `location -= k(α,c)·upper_rms`, with k solved once for the Gaussian model. From the audit check at 5 iterations: k(1.5) ≈ 0.19, k(2) ≈ 0.41, k(3) ≈ 0.79. Alternatively, ship a per-star robust-median renormalisation. Delete the constant table or re-express it as k(α). Fix the paper text.

### 02-3 🟠 "Both paths produce identical results" is untested and false in edge cases
**Verification:** ✅ Verified, with two corrections. (a) Evidence item 2 is practically unreachable. With ≥ 1 finite valid point, the first iteration always has a point with |u_eff| < 1 (the median). By induction, every later μ is bracketed by positively weighted points, so `w_sum > 0`. The only exception is n_valid = 0 windows, which are NaN-masked afterwards anyway. The real divergences are items 1, 3 and 4. (b) Item 5: `tests/test_hierarchical_kernel.py::test_vs_umi_speed` (L337–L349) does run `umi_detrend` on CUDA, so it executes `umi_detrend_direct`, but only for timing. No test compares kernel output with the fallback.
- Location: [umi.py:L7](../torchflat/umi.py#L7), [umi.py:L49](../torchflat/umi.py#L49), [umi.py:L189](../torchflat/umi.py#L189)
- Evidence:
  1. NaN handling differs (02-1).
  2. `w_sum = weights.sum(dim=-1).clamp(min=1e-10)` gives μ = 0 when every weight is 0, whereas the kernel does `if (w_sum > 1e-10) location = wx_sum / w_sum;` (`umi_kernel.cu:L240`) and keeps μ.
  3. The CUDA build uses `extra_cuda_cflags=["-O3", "--use_fast_math"]` (`_kernel_loader.py:L418`), while HIP uses plain `-O3` (`L374`).
  4. Summation order differs (sequential in the kernel, pairwise in torch).
  5. `tests/test_kernel.py` `TestKernelMatchesSort` compares `masked_median(x, mask)` with itself. `_utils.masked_median` has no kernel dispatch at all (`_utils.py:L45–L66`, pure `torch.sort`), so no test checks `umi_detrend_direct` output. The only test that executes it is the GPU timing test `test_hierarchical_kernel.py::test_vs_umi_speed`.
- Why it matters: The paper (preprint L253–L254) repeats "producing identical results". Numbers produced on CUDA, ROCm and CPU can differ, and nothing guards them.
- Fix: add a GPU test comparing `umi_detrend` with and without the kernel. Include masked NaNs, segment gaps and short segments, with tolerance about 1e-6 relative in f32 and 1e-12 in f64. Make the fallback keep μ when `w_sum ≤ 1e-10`, e.g. `location = torch.where(w_sum_raw > 1e-10, new, location)`. Drop `--use_fast_math` or document it.

### 02-4 🟠 Five IRLS steps do not reach the M-estimator fixed point; no convergence test
**Verification:** ✅ Verified — `for _ in range(n_iter)` (L181) and the kernel's `for (int iter …)` (L227) have no tolerance. Re-run with σ = 1000 ppm, α = 2 (other seed): n_iter 0/1/3/5/10/20/50 gives −10/+193/+353/**+398**/+415/+415/+415 ppm, so 5 steps reach about 96% of the fixed point. Paper v2 L210–L215 claims the converged properties.
- Location: [umi.py:L181](../torchflat/umi.py#L181) (and `umi_kernel.cu:L227`)
- Evidence: `for _ in range(n_iter):` has no tolerance. Audit check, σ = 1000 ppm, α = 2, median trend offset by `n_iter`: 0 → −5 ppm, 1 → +200, 3 → +365, **5 → +413**, 10 → +435, 20/50 → +436 ppm. At the default, the location has reached only about 95% of the fixed point.
- Why it matters: The paper's theoretical claims (preprint L210–L215: ARE ≈ 95%, breakdown > 40%) describe a *converged* M-estimator. The shipped estimator is a truncated iteration whose bias and efficiency depend on `n_iter`. That matters for referee questions about the offset (R9/R17).
- Fix: either iterate to `|Δμ| < 1e-3·s`, capped at about 20 iterations (cheap in registers), or state explicitly in code and paper that UMI is a 5-step IRLS from the median, and quote the bias for that estimator.

### 02-5 🟠 W > 512 silently falls back to a memory-exploding path with a misleading message
**Verification:** ✅ Verified — L101 gates on `W <= 512`, and L107–L112 log the "Install ROCm/CUDA toolkit" text whatever the cause. Paper v2 L510–L511 itself recommends `window_length=1.5` days (W = 1081). Minor correction: one `[50, 18720, 721]` f32 tensor is about 2.7 GB, not 2.8 GB.
- Location: [umi.py:L101](../torchflat/umi.py#L101), [umi.py:L107](../torchflat/umi.py#L107)
- Evidence: `if flux.is_cuda and W <= 512:` falls through to the warning "UMI kernel not available, using torch.sort fallback (slower). Install ROCm/CUDA toolkit to enable the fused kernel.". Examples: TESS 20-s gives W = 2161, Kepler SC gives W = 735, and 2-min with a 1-day window gives W = 721. In the fallback, one `[B,N_pos,W]` f32 tensor at B = 50, L = 19,440, W = 721 is about 2.8 GB. Several are alive at once (`flux_windows`, `window_valid`, `valid_f`, and `u`/`u_eff`/`weights` in the loop).
- Why it matters: Users following the paper's advice to lengthen the window for long transits (`window_length=1.5` d gives W = 1081) silently lose the kernel and run out of memory. They are then told to install a toolkit they already have.
- Fix: state the real reason in the log (`W={W} > kernel limit 512`). Chunk the fallback over positions. Better, lift the limit in the kernel with a per-block shared-memory tile or a two-pass histogram/select, so the recommended long windows stay on the fast path.

### 02-6 🟠 Edge handling depends on how much padding the star happens to get
**Verification:** ✅ Verified, with one correction to the evidence. The bucket key is `(post_filter_length//1000)*1000 + 1000` (`batching.py:L112`), where `post_filter_length = n_valid + n_insertions` (L73), not `len`. `assemble_batch` copies the raw arrays with `n = min(len(t), pad_length)` (L154). So stars with many flagged or NaN cadences are **truncated** rather than padded (01-13), and their retained end loses W//2 points. Stars with few flagged cadences get padding and one-sided end windows. The inconsistency the issue describes is real and is made worse by 01-13.
- Location: [umi.py:L198](../torchflat/umi.py#L198)
- Evidence: `trend[:, offset : offset + N_pos] = location` leaves the first and last W//2 *array* samples NaN. Short or padded segments instead get one-sided windows, both in the kernel (`n ≥ min_valid`) and in the fallback. `bucket_stars` sets `pad_length = (post_filter_length//1000)*1000 + 1000` (`batching.py:L112`), and `assemble_batch` pads with `valid=False` or truncates the raw array to that length (`L154`, see 01-13). A star that gets at least W//2 samples of padding keeps its last points with one-sided windows. A star with less than 180 samples of padding loses up to 180 end points. Every star loses its first 180 points.
- Why it matters: Which points survive at the end of a light curve, and how biased they are (one-sided windows track trends poorly), depends on bucket arithmetic rather than on the data. Edge transits (sector start/end) are handled inconsistently, which is a reproducibility hazard for injection/recovery statistics near edges.
- Fix: pick one policy. Either pad `flux/valid/seg` by W//2 invalid samples on **both** sides before calling the kernel or fallback, so every edge (array ends and gaps) uses truncated windows gated by `min_segment_points`. Or NaN the W//2 points next to every segment edge.

### 02-7 🟠 Undiagnosed "silent tensor corruption" on AMD HIP is worked around, not detected
**Verification:** ✅ Verified — the comment (L126–L134, L223–L225) and the `del`/`empty_cache()` workaround are in the uncommitted diff (`git diff HEAD`). Nothing in `umi.py` checks the output. Whether the corruption is real, or is really an allocator/driver bug or a symptom of 02-18, cannot be settled without the AMD GPU.
- Location: [umi.py:L126](../torchflat/umi.py#L126), [umi.py:L223](../torchflat/umi.py#L223)
- Evidence: "On AMD HIP + Windows with >=1000 stars, allowing the allocator pool to grow unchecked triggers silent tensor corruption near the VRAM limit (no exception, just bad values)." The fix is `del` plus `torch.cuda.empty_cache()`, and this is uncommitted.
- Why it matters: Results made on the fallback path on AMD before this change, including any H-UMI benchmark that called `umi_detrend` in a loop, may contain corrupted values. Freeing the cache narrows the window for the bug without removing it. Nothing verifies the output.
- Fix: add a cheap invariant check. A weighted mean of window values must lie in `[min, max]` of the window's valid flux, and trend must be finite wherever `n_valid ≥ min_segment_points`. Assert both, or log counts. Record the ROCm/driver version and re-run affected benchmarks with the kernel path.

### 02-8 🟡 One window length (in samples) for the whole batch
**Verification:** ✅ Verified — L81 `W = int(win_samples.median().item())`. `bucket_stars` (`batching.py:L111–L113`) keys on length only. This matters only when a single `preprocess_sector` call mixes cadences, so Low is right.
- Location: [umi.py:L81](../torchflat/umi.py#L81)
- Evidence: `W = int(win_samples.median().item())`, the median over stars. Buckets are built by length (`batching.bucket_stars`), not by cadence.
- Why it matters: A batch mixing cadences (for example 2-min and 200-s FFI, or Kepler LC and SC) gives some stars a physically wrong window. Within-segment gaps shorter than the gap threshold also lengthen the physical span.
- Fix: warn when `win_samples.min() != win_samples.max()` (or require it), or group batches by cadence upstream.

### 02-9 🟡 An explicit `min_segment_points` is silently overridden
**Verification:** ✅ Verified — L88–L89. With W = 361, W//2 = 180; a caller passing 200 gets `max(120, 5)` = 120.
- Location: [umi.py:L88](../torchflat/umi.py#L88)
- Evidence: `if min_segment_points > W // 2: min_segment_points = max(W // 3, 5)`. A caller passing 200 with W = 361 gets 120.
- Fix: default to `None`, auto-scale only then, and log the value used.

### 02-10 🟡 Stale docstrings describe MAD, not upper-RMS
**Verification:** ✅ Verified — the quoted text is at L3, L44 and L58. The code computes `upper_rms * 0.6745` (L175).
- Location: [umi.py:L3](../torchflat/umi.py#L3), [umi.py:L44](../torchflat/umi.py#L44), [umi.py:L58](../torchflat/umi.py#L58)
- Evidence: "Computes exact median + MAD", "Computes exact median and MAD via quickselect … or torch.sort", "cval: Rejection threshold in MAD units."
- Fix: say "median + upper-RMS scale (0.6745·σ_upper, MAD-equivalent for Gaussian noise)".

**Improvements:**
- Replace `L147–L162` with `location = masked_median(flux_windows, window_valid)`. The helper exists and uses the same convention. The fallback then shrinks to about 20 lines.
- Build the fallback on masked tensors once (`x = where(valid, x, 0)`) and drop the `valid_f` multiplications. This also fixes 02-1.
- Validate `asymmetry > 0` and `cval > 0`. With a negative α the kernel's `-u * asymmetry` and the fallback's `abs()` give different weights.
- Return the updated validity mask (`valid & isfinite(detrended)`) so downstream code does not count NaN edges as valid (see Cross-file).
- The upper-RMS scale is a plain RMS, so upward outliers inflate it. One flare leaks through the "transit dips never contaminate" argument. Audit check, fallback without `rolling_clip`: a 2%-peak, 20-cadence decaying flare 1.5 h before a 2000 ppm, 80-min transit cut the recovered depth from 1671 to 1574 ppm. Consider a one-sided robust scale, e.g. `1.4826·median(x−med | x>med)·√2`-type or the 68th percentile of the positive residuals, or document the reliance on the prior `rolling_clip`.

**Paper / referee relevance:**
- **R5 (`⌊0.5/Δt⌉|1`)**: in code, `round()`, then `max(W,3)`, then **bitwise OR with 1**, which forces W odd (360→361). It is not "a minimum of one cadence". Suggested wording: "rounded to the nearest integer and incremented by one if even".
- **R8 (unfold)**: see the batch summary. `Tensor.unfold(dim=1, size=W, step=1)` produces a `[B, L−W+1, W]` sliding-window (Hankel) view with no copy. The fallback then materialises it with `.contiguous()`, which multiplies memory by W = 361. The kernel instead assigns one thread per (star, position) and reads `flux[star, pos : pos+W]` in place.
- **R9/R17 (bias)**: mechanism as in 02-2. The offset is ≈ −k(α)·σ_point, with k ≈ 0.41 at α = 2 after 5 iterations and 0.436 converged. It scales with noise and therefore with **magnitude**, and it grows with variability. Any statistic that *fits* the out-of-transit baseline (BLS/TLS depth relative to the OOT mean) absorbs the global part, which is why callers divide by the global median. Detection statistics that assume zero-mean residuals (`ld_matched_filter`, `wls_depth_fit`) do not (02-22, 02-27). The bias does not grow with the number of transits for baseline-fitting searches. For a zero-baseline matched filter the H0 shift is ≈ 0.41·√N_in, i.e. it grows as √(number of transits × cadences per transit). The "constant offset" sentence in §4.5 needs rewriting.
- **R3 (window)**: the default `window_length_days = 0.5` is a **12 h full / 6 h half** window. The code has no duration-aware guard. Transits longer than about half the window push the median into the dip. Paper §4.2 says 5 h. Given R3's 90th percentile of 6.6 h and a maximum of 53 h, the default cannot preserve roughly the top 10% of durations. Recommend making the window a function of the maximum searched duration.
- **R6/R7/R11**: because the bias is ∝ σ, any depth metric referenced to 1.0 rather than to a fitted OOT baseline carries a fractional error ∝ σ/depth. That is one plausible reason shallow transits show larger depth errors (R11). It should be checked in the figure scripts, and the metric should be stratified by Tmag.
- Paper L231 says "A transit of depth d in noise σ produces a standardized residual |u| ≈ d/σ". The code's standardisation is `u = d/(c·0.6745·σ_upper) ≈ d/(3.37σ)`. The quoted weights (0.83 → 0.41 at u = −0.3) correspond to d ≈ 1.0σ under the code's definition, so the text's formula is off by a factor of about 3.4.
- Preprint L253 ("identical results") and L250–L251 ("supports both AMD ROCm and NVIDIA CUDA") overstate the code; see 02-3 and 02-12.

---

## `torchflat/_kernel_loader.py` — 520 lines — modified (uncommitted)

**Role:** Finds the toolchains, then compiles (JIT) or loads the cached UMI and hierarchical GPU extensions. On CUDA it uses `torch.utils.cpp_extension.load`. On Windows ROCm it hand-drives amdclang++ from the pip ROCm 7.2 SDK. It falls back to `None` (so PyTorch code paths run) on any failure or when `TORCHFLAT_NO_KERNEL=1`.

**Walkthrough:**
- `L1–L11` Docstring: two kernels (`umi_median_mad` for diagnostics and `umi_detrend_direct`), "compiled on first use and cached", `TORCHFLAT_NO_KERNEL=1` disables them.
- `L13–L24` Imports: ctypes (for the Win32 short path), glob, importlib.util, logging, os, shutil, subprocess, sys, sysconfig, Path.
- `L26–L32` `logger="torchflat"`. Module-level singletons `_umi_kernel_module/_attempted`, plus the uncommitted `_hierarchical_kernel_module/_attempted`.
- `L39–L63` `_auto_detect_cuda_home()`: checks `CUDA_HOME`/`CUDA_PATH`. On Windows it takes the first `…\NVIDIA GPU Computing Toolkit\CUDA\v*` containing `bin\nvcc.exe`, with folders ordered by `sorted(..., reverse=True)`, which is **lexicographic**. On Linux it checks `/usr/local/cuda`, `/opt/cuda`, then `/usr/local/cuda-*` (also lexicographic).
- `L66–L76` `_auto_detect_rocm_home()`: `ROCM_HOME`/`ROCM_PATH`, then `/opt/rocm`. The value is only exported, never used for compilation.
- `L79–L98` `_check_compiler_available()`: `cl` on PATH or `VSINSTALLDIR` on Windows; `g++`/`c++`/`clang++` elsewhere. Returns an install hint.
- `L101–L107` `_short_path(p)`: Win32 `GetShortPathNameW` with a 260-char buffer. Returns the input unchanged if the call fails.
- `L114–L239` `_get_umi_kernel()`: memoised by the `attempted` flag. Adds the ROCm DLL dirs, then returns `None` if `torch.cuda.is_available()` is false or `TORCHFLAT_NO_KERNEL=="1"`. The warning says the fallback is "20x slower, 44x more VRAM". `pyd_path = csrc/build/torchflat_umi_ext{.pyd|.so}`. It sets `CUDA_HOME`/`ROCM_HOME` if missing. **If the cached binary exists it is imported with no source-hash or mtime check**; if the import fails the file is **deleted** (`L157–L167`). Pre-flight: HIP needs `_find_rocm72_sdk()`; CUDA needs a host compiler and nvcc or `CUDA_HOME`. It then compiles with `_compile_hip_rocm72(csrc, name, csrc/build/umi_kernel_hip.cpp, csrc/umi_ext.cpp)` or `_compile_cuda_umi`. Errors are classified by substring (`L216–L237`, with the precedence bug in 02-15).
- `L242–L315` `_get_hierarchical_kernel()` (**new, uncommitted**): a near copy of the function above. It does not set `ROCM_HOME` and returns `None` silently on CUDA pre-flight failures. It needs `csrc/build/hierarchical_kernel_hip.cpp` (gitignored) on HIP, or `_compile_cuda_hierarchical` on CUDA.
- `L322–L405` `_compile_hip_rocm72(csrc_dir, pyd_name, hip_src, ext_src)`: Windows only.
  - It creates `build/`, finds the SDK and `lib/llvm/bin/amdclang++.exe`, and checks that the hipified source exists.
  - It converts include/lib paths to 8.3 short paths and sets up the MSVC env.
  - Defines: `-D__HIP_PLATFORM_AMD__ -DTORCH_EXTENSION_NAME=<name> -DTORCH_API_INCLUDE_EXTENSION_H`.
  - Step 1: `amdclang++ -O3 -c -x hip --rocm-path … --rocm-device-lib-path … --offload-arch=gfx1200 -std=c++17 -w` on the kernel.
  - Step 2: the binding compiled as C++.
  - Step 3: `-shared` link against `torch torch_cpu torch_python c10 c10_hip pythonXY amdhip64` into `<name>.pyd`, which is then imported with importlib.
  - There is no hipify step; the HIP source is a hand-maintained copy.
- `L409–L420` `_compile_cuda_umi`: `cpp_extension.load(name="torchflat_umi_ext", sources=[umi_ext.cpp, umi_kernel.cu], extra_cuda_cflags=["-O3","--use_fast_math"])`. The cache goes to the torch extensions dir with PyTorch's own source hashing.
- `L423–L434` `_compile_cuda_hierarchical` (**new**): the same, for the hierarchical sources.
- `L441–L461` `_add_rocm_dll_dirs()`: on Windows, `os.add_dll_directory` plus a PATH prepend for SDK `lib/` and `bin/`.
- `L464–L482` `_find_rocm72_sdk()`: candidates are `_rocm_sdk_core.__file__` parent, `sys.prefix/Lib/site-packages/_rocm_sdk_core` and `%APPDATA%/Python/PythonXY/site-packages/_rocm_sdk_core`. It returns the first one containing **`amdclang++.exe`**, so it is Windows-only by construction.
- `L485–L509` `_setup_msvc_env()`: if `VSINSTALLDIR` is unset, it runs the first existing of three hard-coded `vcvarsall.bat` paths (VS2019 BuildTools, VS2022 BuildTools, VS2022 Community) and imports every `k=v` of `set` into `os.environ`.
- `L512–L520` `_run_cmd(cmd)`: `subprocess.run`. On a non-zero return it raises with the first 5 argv tokens and the last 500 chars of stderr.

**Uncommitted diff vs HEAD:** adds the hierarchical module globals (`L31–L32`), `_get_hierarchical_kernel` (`L242–L315`) and `_compile_cuda_hierarchical` (`L423–L434`). The UMI loading logic is unchanged.

**Issues:**

### 02-11 🔴 HIP build is hard-coded to gfx1200, so every other AMD GPU gets a crash or garbage
**Verification:** ✅ Verified (defect); ⚠️ the symptom is unclear. L377 hard-codes the arch. `grep -a` finds only `amdgcn-amd-amdhsa--gfx1200` in both cached `.pyd`s (UMI and hierarchical). Cross-compiling for gfx1200 works on any machine and the import succeeds, so the loader never falls back. Which symptom a non-gfx1200 GPU shows is unsettled: an abort at fat-binary registration, a misattributed HIP error raised by PyTorch's next launch check (e.g. `torch.full` at `umi.py:L198`), or silent uninitialised output. That depends on the HIP runtime's `hipGetLastError` semantics and needs a gfx1201/gfx110x run to settle. All three count as High. The issue is limited to Windows + pip ROCm.
**Independent recheck (2nd pass):** ✅ Confirmed by reading — execution was not possible: the recheck is CPU-only, and the failure needs a non-gfx1200 AMD GPU. Code checked: `_kernel_loader.py:L377` has `--offload-arch=gfx1200` as the only arch flag, and there is no `gcnArchName` lookup anywhere in `torchflat/`. The load path (L157–L167) imports the cached `.pyd` with no arch/device check and no post-load self-test. In `csrc/build/umi_kernel_hip.cpp:L175–L186`, the output comes from `torch::empty`, followed by a bare `<<<…>>>` launch with no `hipGetLastError` or launch check before `return ol`. `grep -a` finds only `amdgcn-amd-amdhsa--gfx1200` in `torchflat_umi_ext.pyd` and `torchflat_hierarchical_ext.pyd`. `test_gfx1201_ext.pyd` carries gfx1201 and `test_gfx1200_gfx1201_ext.pyd` carries both, so multi-arch builds were tried and dropped. `pyproject.toml:L53` and the local wheel ship sources only, so every Windows pip-ROCm user compiles a gfx1200-only binary. On gfx1201/gfx110x the import succeeds (no graceful fallback), and the result is a HIP abort, a misattributed HIP error at PyTorch's next launch check, or an uninitialised `location`. All three are High. Scope caveat: Windows + pip ROCm only (Linux never builds, see 02-12). 🔴 is proportionate.
- Location: [_kernel_loader.py:L377](../torchflat/_kernel_loader.py#L377)
- Evidence: `"--offload-arch=gfx1200",`. The cached `csrc/build/torchflat_umi_ext.pyd` contains only `amdgcn-amd-amdhsa--gfx1200` code objects (strings check). The launch wrappers never check launch errors (02-18), and their outputs come from `torch::empty`. The leftover `test_gfx1201*` and `test_gfx1200_gfx1201*` binaries in `build/` show that multi-arch builds were tried and then dropped.
- Why it matters: On an RX 9070/9070 XT (gfx1201), RDNA3 (gfx110x) or any CDNA part, the extension still loads, but the kernel cannot run. Depending on the HIP runtime this either aborts at fat-binary registration or returns uninitialised memory as the trend. Wrong science results, with no warning.
- Fix: read the arch at build time (`torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]`), pass it to `--offload-arch`, and put it in the cached filename (`torchflat_umi_ext_<arch>.pyd`). Add launch checks (02-18).

### 02-12 🟠 Linux ROCm can never compile the kernel, despite `setup_rocm.sh` and the paper's claim
**Verification:** ✅ Verified — `_find_rocm72_sdk` only accepts a `…/lib/llvm/bin/amdclang++.exe` path (L479). The `is_hip` branch returns `None` when it finds nothing (L170–L179), and no `.so` is ever produced for the cache check (L141–L142). `setup_rocm.sh` prints `Kernel: FAILED` on Linux. Paper v2 L250–L251 claims ROCm support.
- Location: [_kernel_loader.py:L479](../torchflat/_kernel_loader.py#L479), [_kernel_loader.py:L329](../torchflat/_kernel_loader.py#L329), [_kernel_loader.py:L341](../torchflat/_kernel_loader.py#L341)
- Evidence: `clang = p / "lib" / "llvm" / "bin" / "amdclang++.exe"`, `pyd_path = build_dir / f"{pyd_name}.pyd"`, `…"amdclang++.exe")`. On Linux with a ROCm build of torch, `is_hip` is truthy and `_find_rocm72_sdk()` returns `None`, so the loader logs "ROCm SDK not found" and returns `None`. `setup_rocm.sh` checks `/opt/rocm` and `hipcc`, then runs `_get_umi_kernel()`, which will print FAILED.
- Why it matters: every Linux AMD user, including most clusters, runs the 20× slower fallback, which also hits 02-1. Preprint L250–L251 claims "supports both AMD ROCm (HIP) and NVIDIA CUDA".
- Fix (smallest): when `sys.platform != "win32"`, use `_compile_cuda_umi` on ROCm too. `torch.utils.cpp_extension.load` hipifies `.cu` sources automatically on ROCm builds of torch, so the manual `umi_kernel_hip.cpp` copy is not needed there.

### 02-13 🟠 The cached binary is loaded without checking it against its source, and deleted on any load error
**Verification:** ✅ Verified, with stronger evidence. Timestamps: `.pyd` 2026-03-30 21:59:24, `umi_kernel_hip.cpp` 22:13:14, commit ebd7cba at 22:39. The cached `torchflat_umi_ext.pyd` still exports **`umi_detrend`** / `umi_detrend_cuda` and the `_Z18umi_detrend_kernel…` device code, alongside `umi_detrend_direct`. `umi_ext.cpp` has not bound `umi_detrend` since v0.9.1. So the binary provably does not match the tracked source. It contains a single f32 `0.6745` literal, which suggests that only the direct kernel uses the upper-RMS scale and that the stale `umi_detrend` kernel is the v0.8 MAD version (see Cross-file).
- Location: [_kernel_loader.py:L157](../torchflat/_kernel_loader.py#L157), [_kernel_loader.py:L167](../torchflat/_kernel_loader.py#L167) (same pattern at `L272–L282`)
- Evidence: `if pyd_path.exists(): … spec.loader.exec_module(mod) … return _umi_kernel_module`, and on exception `pyd_path.unlink(missing_ok=True)`. File times: `torchflat_umi_ext.pyd` 2026-03-30 21:59:24, `umi_kernel_hip.cpp` 2026-03-30 **22:13:14**. The loaded binary is older than its source.
- Why it matters: any edit to the HIP kernel (for example the fix for 02-19) is silently ignored until someone deletes the `.pyd` by hand, so published numbers may come from code that is not in the repo. A transient DLL-path failure (ROCm SDK not on PATH) deletes a working binary, and the loader then tries a full rebuild.
- Fix: put `hashlib.sha1(src.read_bytes()+ext.read_bytes()+arch).hexdigest()[:8]` in the filename and rebuild on mismatch. That is what `cpp_extension` already does. Do not unlink on `ImportError`/`OSError`; log the error and fall back.

### 02-14 🟠 The hierarchical HIP source needed by the loader is gitignored
**Verification:** ✅ Verified for a clean clone, ❌ refuted for "wheel". `git check-ignore` matches `.gitignore:L59` `build/` (L49 `torchflat/csrc/build/` matches too), `git ls-files` confirms the file is untracked, and `diff -w` against `hierarchical_kernel.cu` is 19 lines. But setuptools ignores `.gitignore`: the local `dist/torchflat-0.9.22-py3-none-any.whl` **does** ship `csrc/build/hierarchical_kernel_hip.cpp`, a stale 8,106-byte copy (the current file is 40,651 bytes), together with the untracked `hierarchical.py` and `.cu`. A wheel therefore ships a *stale* HIP source rather than none. Note also that `hierarchical.py` and `hierarchical_kernel.cu` are themselves untracked, so a clean clone has no H-UMI at all. The HIP copy still hard-codes `c10::hip::getCurrentHIPStream()` at 3 launch sites, so it is not yet a single-source `#ifdef` pattern.
- Location: [_kernel_loader.py:L301](../torchflat/_kernel_loader.py#L301)
- Evidence: `csrc_dir / "build" / "hierarchical_kernel_hip.cpp"`. `.gitignore:L59` has `build/`. `git ls-files torchflat/csrc` lists only `build/umi_kernel_hip.cpp` (force-added), `umi_ext.cpp` and `umi_kernel.cu`. `hierarchical_kernel_hip.cpp` is ignored and untracked, and `pyproject.toml:L53` ships `csrc/build/*.cpp` only if the file exists at build time. Its only differences from `hierarchical_kernel.cu` are the stream API and an `#ifdef __HIP_PLATFORM_AMD__` include block (whitespace-insensitive diff: 19 lines).
- Why it matters: a clean clone or wheel on ROCm cannot build the H-UMI kernel, so H-UMI results cannot be reproduced on the hardware they were produced on.
- Fix: move hand-hipified sources out of `build/`, e.g. `csrc/hip/`, and track them. Better, make the `.cu` files HIP-compatible with the same `#ifdef` (as `hierarchical_kernel_hip.cpp` already does) and delete the copies.

### 02-15 🟡 Operator-precedence bug misreports compiler errors
**Verification:** ✅ Verified — L225 parses as `A or (B and C)`. It is worse than described: on HIP the error string always contains `"cl"`, because `_run_cmd` embeds `' '.join(cmd[:5])` and that includes the `…amdclang++.exe` path (L518). So **every** HIP compile error containing "not found" is reported as a missing MSVC compiler.
- Location: [_kernel_loader.py:L225](../torchflat/_kernel_loader.py#L225)
- Evidence: `elif "cl.exe" in err.lower() or "cl" in err.lower() and "not found" in err.lower():` parses as `A or (B and C)`, and `"cl"` matches "in**cl**ude", "**cl**ang" and "**cl**ass". A HIP error such as "fatal error: 'cusolver_common.h' file not found" (`#include`) is reported as "C++ compiler not found. Run from a Developer Command Prompt".
- Fix: `elif re.search(r"\bcl(\.exe)?\b", err, re.I) and "not found" in err.lower():`.

### 02-16 🟡 `_get_hierarchical_kernel` duplicates `_get_umi_kernel` but behaves differently
**Verification:** ✅ Verified — L257–L258 (silent `TORCHFLAT_NO_KERNEL`), L266–L270 (CUDA_HOME only, no ROCM_HOME), L291–L295 (silent `return None`).
- Location: [_kernel_loader.py:L242](../torchflat/_kernel_loader.py#L242)
- Evidence: about 75 near-identical lines. The hierarchical version never sets `ROCM_HOME`. On CUDA pre-flight failure it `return None` with no log (`L291–L295`), and it gives no message for `TORCHFLAT_NO_KERNEL`.
- Why it matters: when H-UMI silently runs its fallback there is nothing in the logs to explain it, and fixes to one copy (for example 02-11 or 02-13) will be missed in the other.
- Fix: one helper, `_load_ext(name, cu_src, ext_src, hip_src)`, returning a module or `None` with logging. Two three-line wrappers call it.

### 02-17 🟡 Fragile toolchain heuristics and unsourced performance numbers
**Verification:** ✅ Verified — the sort at L49 is string order, so `"v9.2" > "v12.8"`. The same holds for the Linux glob at L59. The `vcvarsall` list is at L492–L496. "44x more VRAM" (L133/L177/L198/L235) disagrees with paper v2 L248–L249 (6.6 GB / 319 MB ≈ 20.7×).
- Location: [_kernel_loader.py:L49](../torchflat/_kernel_loader.py#L49), [_kernel_loader.py:L133](../torchflat/_kernel_loader.py#L133), [_kernel_loader.py:L492](../torchflat/_kernel_loader.py#L492)
- Evidence:
  - `sorted(Path(base).iterdir(), reverse=True)` picks `v9.2` over `v12.8`, because the sort is lexicographic.
  - The `vcvarsall.bat` list has three hard-coded editions, missing VS 2022 Professional/Enterprise and newer VS releases.
  - The warnings say "20x slower, 44x more VRAM", while the paper gives 6.6 GB / 319 MB = **20.7×** VRAM (preprint L248–L249).
- Fix: sort by `packaging.version.Version(v.name.lstrip('v'))`; use `vswhere.exe -latest -property installationPath`; source the numbers from one benchmark or drop them.

**Improvements:**
- Collapse the Windows-ROCm path (about 90 lines) into `cpp_extension.load(..., extra_cflags=[f"--offload-arch={arch}"])` where the ROCm torch build supports Windows. Keep a manual path only if strictly needed.
- Log the exact compile command and full stderr at DEBUG level (currently truncated to 300–500 chars).
- Expose a public `torchflat.kernel_status()` that returns *why* the kernel is unused. Callers such as `cli.py:L231` could then report it.

**Paper / referee relevance:** Preprint L250–L251 says "compiles via JIT on first use and supports both AMD ROCm (HIP) and NVIDIA CUDA". In practice that means CUDA via cpp_extension, and ROCm only on **Windows + pip ROCm 7.2 + gfx1200**. The benchmark GPU (RX 9060 XT, preprint L462) is gfx1200, which explains why this never surfaced. The paper should state the tested platform. The CUDA build's `--use_fast_math` means NVIDIA results are not bit-comparable with the AMD numbers in the paper.

---

## `torchflat/csrc/umi_kernel.cu` — 339 lines — tracked-clean

**Role:** The CUDA source of the fused UMI kernel, plus a diagnostic median+MAD kernel and their ATen launch wrappers. The HIP build uses a hand-edited copy (`csrc/build/umi_kernel_hip.cpp`).

**Walkthrough:**
- `L1–L10` Header: two entry points, "Compiles on both AMD ROCm (via hipify) and NVIDIA CUDA". In practice the HIP path never hipifies this file (see `_kernel_loader`).
- `L12–L13` `#include <torch/types.h>`, `<c10/cuda/CUDAStream.h>`.
- `L15` `constexpr int MAX_LOCAL_SIZE = 512;`, the per-thread buffer length and hence the maximum W.
- `L20–L25` `swap_vals` (device, forceinline).
- `L27–L35` `median_of_3(buf, lo, mid, hi)`: sorts the three entries in place so `buf[lo] ≤ buf[mid] ≤ buf[hi]` and returns `buf[mid]`.
- `L37–L76` `nth_element(buf, lo, hi, k)`: iterative Hoare-style quickselect (Numerical-Recipes/Sedgewick variant). Ranges of fewer than 4 elements use insertion sort. Otherwise it takes the median-of-3 pivot and moves it to `hi−1`. `buf[lo] ≤ pivot` and `buf[hi−1] = pivot` act as sentinels, so the scans `while(buf[++i]<pivot); while(buf[--j]>pivot);` cannot run out of range, even with duplicates or NaN (all comparisons false). The pivot is swapped into place at `i`, and the loop narrows to the side containing `k`. Expected time is O(n), worst case O(n²). Equal elements stop both scans, so duplicate-heavy data stays balanced.
- `L78–L98` `compute_median(buf, n)`: n = 1 returns `buf[0]`; n = 2 returns the mean. Otherwise it selects `k_hi = n/2`. For even n, `val_lo = max(buf[0..k_hi−1])` (valid after selection) and it returns `(val_lo+val_hi)/2`, the same as numpy and the torch fallback. **n = 0 is not handled** and returns uninitialised `buf[0]` (02-20).
- `L103–L142` `umi_median_mad_kernel`: one thread per row of a `[n_rows, W]` pre-windowed input. It gathers masked values into `buf[512]`; if n = 0 it returns NaN/NaN. It computes the median, overwrites `buf` with |x−med| and computes the median again to get the MAD (raw, not scaled by 1.4826). Nothing calls it (02-21).
- `L156–L245` `umi_detrend_direct_kernel` (the production kernel):
  - `L171–L178` Thread mapping `tid → star = tid / N_pos`, `pos = tid % N_pos`, `center = pos + W/2`.
  - `L180–L184` Row pointers `f, v, s` for `[B,L]` flux, valid (bool) and seg (int32); `center_seg = s[center]`.
  - `L186–L194` Gathers `f[pos+i]` for i in `[0,W)` where `v && s == center_seg` into `scalar_t buf[512]` (local/scratch memory: 2 KB per thread for f32, 4 KB for f64).
  - `L196–L199` If `n < min_valid`, writes NaN.
  - `L202` Phase 1: `location = compute_median(buf, n)`. This permutes `buf`, which is harmless because later phases are order-independent.
  - `L204–L224` Phase 2: sums `d²` for `d = buf[i]−location > 0`; `scale = 0.6745·sqrt(sum/n_above)`, or 1e-10 if n_above = 0, floored at 1e-10; `safe_scale = cval·scale`.
  - `L226–L242` Phase 3: `n_iter` passes. `u=(x−μ)/safe_scale`; `u_abs = u<0 ? −u·asymmetry : u`; if `u_abs<1`, `w=(1−u_abs²)²`, accumulating `w_sum` and `wx_sum`. μ is updated **only if** `w_sum > 1e-10` (the fallback divides by the clamp instead). Sums run sequentially in `scalar_t`.
  - `L244` Writes `out_loc[tid]`.
- `L250–L291` `umi_median_mad_cuda(x, mask)`: checks `is_cuda` on both, equal sizes, bool mask and `W ≤ 512`. Output shape is the input minus the last dimension. 256 threads per block; `AT_DISPATCH_FLOATING_TYPES` (f32/f64) on the current stream. No launch check.
- `L294–L339` `umi_detrend_direct_cuda(flux, valid_mask, segment_id, W, cval, asymmetry, n_iter, min_valid)`: checks only `flux.is_cuda` and `flux.dim()==2`. Makes flux and valid contiguous, and seg contiguous int32. Returns `[B,0]` if `N_pos ≤ 0`. Allocates `out_loc = torch::empty({B,N_pos})`. Launches `ceil(B·N_pos/256)` blocks of 256 on the current stream. **No launch/error check** and **no W ≤ 512 check**.

**Issues:**

### 02-18 🟠 Kernel launches are unchecked and outputs come from `torch::empty`
**Verification:** ✅ Verified (defect), with the impact qualified. There is no `C10_CUDA_KERNEL_LAUNCH_CHECK` after either launch (L279, L324), and both outputs come from `torch::empty` (L270–L271, L317). On CUDA a launch error is not silent: `cudaGetLastError` keeps it until PyTorch's next launch check, which here is the fill kernel in `torch.full` at `umi.py:L198`, so it surfaces as a *misattributed* exception. Silent garbage is possible only where the HIP runtime overwrites the last error on a later successful call. Whether it does needs a HIP run. Medium stays.
- Location: [umi_kernel.cu:L317](../torchflat/csrc/umi_kernel.cu#L317), [umi_kernel.cu:L323](../torchflat/csrc/umi_kernel.cu#L323) (and `L270–L288`)
- Evidence: `auto out_loc = torch::empty({B, N_pos}, f.options());` followed by `<<<blocks, threads, 0, stream>>>(…)` with no `C10_CUDA_KERNEL_LAUNCH_CHECK()`. The author's own `build/test_error_check.cpp` shows the right pattern (`hipGetLastError()` after launch).
- Why it matters: any launch failure (no code object for the arch as in 02-11, too many resources, invalid config) returns uninitialised memory. That memory often holds stale data from a previous batch, so it looks plausible, and it becomes the trend.
- Fix: add `C10_CUDA_KERNEL_LAUNCH_CHECK();` after each launch (`C10_HIP_KERNEL_LAUNCH_CHECK()` in the HIP copy). Optionally allocate with `torch::full(..., NAN)`.

### 02-19 🟠 `umi_detrend_direct_cuda` validates almost nothing; W > 512 overflows the per-thread buffer
**Verification:** ✅ Verified — L304–L305 are the only checks. `umi.py:L101` guards the library path, but `cli.py:L480–L488` calls the kernel with `W = int(round(0.5/cad)) | 1` and no cap (it also skips `max(W,3)` and treats the whole curve as one segment). The five benchmark call sites were confirmed by grep. `buf[n++]` (L192) has no bound check.
- Location: [umi_kernel.cu:L304](../torchflat/csrc/umi_kernel.cu#L304)
- Evidence: only `TORCH_CHECK(flux.is_cuda(), …)` and `TORCH_CHECK(flux.dim() == 2, …)`. Compare `umi_median_mad_cuda` at `L260` (`TORCH_CHECK(W <= MAX_LOCAL_SIZE, …)`) and `hierarchical_layer1_cuda` (`hierarchical_kernel.cu:L1045`, the same check). Direct callers compute W themselves: `cli.py:L480–L488` (`W = int(round(0.5 / cad)) | 1`), `benchmarks/bench_all_methods.py:L66`, `injection_grid.py:L72`, `validate_large_sample.py:L77` and `test_systematic.py:L54`. On 20-s data W = 2161, so `buf[n++]` writes past `buf[511]`. Mismatched `valid_mask`/`segment_id` shapes or CPU tensors produce out-of-bounds or illegal host-pointer reads.
- Fix: `TORCH_CHECK(W >= 1 && W <= MAX_LOCAL_SIZE)`, `TORCH_CHECK(valid_mask.sizes()==flux.sizes() && segment_id.sizes()==flux.sizes())`, `TORCH_CHECK(valid_mask.is_cuda() && segment_id.is_cuda())`, `TORCH_CHECK(valid_mask.scalar_type()==kBool)` and `TORCH_CHECK(min_valid >= 1)`.

### 02-20 🟡 `compute_median` with n = 0 reads uninitialised memory
**Verification:** ✅ Verified — with n = 0, k_hi = 0 and k_lo = (−1)/2 = 0 (C++ truncation). `nth_element(buf,0,−1,0)` exits immediately and `buf[0]` is returned. This is reachable only if a caller passes `min_segment_points ≤ 0`: `umi.py:L88` does not raise 0 because `0 > W//2` is false. The same gap exists in the HIP copy (L56–L66).
- Location: [umi_kernel.cu:L79](../torchflat/csrc/umi_kernel.cu#L79)
- Evidence: `if (n == 1) … if (n == 2) …`; for n = 0, `k_hi=0`, `nth_element(buf,0,-1,0)` returns immediately, and `buf[0]` is returned uninitialised. It is reachable from `umi_detrend_direct_kernel` when `min_valid ≤ 0`.
- Fix: `if (n <= 0) return NAN;`, or enforce `min_valid ≥ 1` (02-19).

### 02-21 🟡 `umi_median_mad` is dead code
**Verification:** ✅ Verified — `grep -rn umi_median_mad --include=*.py` over the repo (excluding `.venv`) finds only the `_kernel_loader.py:L4` docstring.
- Location: [umi_kernel.cu:L103](../torchflat/csrc/umi_kernel.cu#L103), [umi_kernel.cu:L250](../torchflat/csrc/umi_kernel.cu#L250)
- Evidence: the repo-wide grep finds no Python caller of `umi_median_mad`. `tests/test_kernel.py` exercises `_utils.masked_median` (pure torch) instead.
- Fix: delete the kernel, the wrapper and the binding (about 90 lines across 3 files), or wire it into a real test of the quickselect.

**Improvements:**
- The per-thread `buf[512]` in scratch memory is the performance bottleneck (low occupancy, scratch traffic). Adjacent threads share W−1 of their W inputs. A block-level shared-memory tile of flux/valid/seg (`blockDim + W − 1` elements) would cut global reads about 256× and allow W > 512 with a block-cooperative select.
- Pass `asymmetry` and `cval` as `float` for f32 (already the case) and precompute `inv_safe_scale = 1/safe_scale` so the inner loop multiplies instead of dividing.
- Accumulate `wx_sum` on `(x − location)` rather than on x (`μ += Σw(x−μ)/Σw`). This avoids cancellation when raw flux is about 1e5 e⁻/s in f32.

**Paper / referee relevance:** This is the reference for §2.1–2.3 (median, upper-RMS, asymmetric bisquare). The constants match the paper: c = 5, α = 2, 0.6745, 5 iterations. The paper's "O(n) quickselect" is accurate for expected time.

---

## `torchflat/csrc/umi_ext.cpp` — 19 lines — tracked-clean

**Role:** The pybind11 binding for the UMI extension. The same file serves both the CUDA build (cpp_extension) and the Windows-HIP build (compiled as C++ by amdclang++).

**Walkthrough:**
- `L1–L3` Comment.
- `L5–L6` `#include <torch/extension.h>`, `<vector>`.
- `L8–L12` Forward declarations of `umi_median_mad_cuda(Tensor, Tensor) -> vector<Tensor>` and `umi_detrend_direct_cuda(flux, valid_mask, segment_id, int64 W, double cval, double asymmetry, int64 n_iter, int64 min_valid) -> Tensor`. These match `umi_kernel.cu:L250/L294` and `umi_kernel_hip.cpp:L89/L167`.
- `L14–L19` `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)` exports `umi_median_mad` and `umi_detrend_direct`. The arguments are positional-only (no `py::arg`), so all 8 must be passed in order.

**Issues:** none beyond 02-21 (the dead `umi_median_mad` export).

**Improvements:** add `py::arg("flux"), py::arg("valid_mask"), …` so the benchmarks that call `umi_detrend_direct` with 8 positional magic numbers become self-documenting. Remove the `umi_median_mad` export.

---

## `torchflat/csrc/hierarchical_ext.cpp` — 30 lines — untracked

**Role:** The pybind11 binding for the H-UMI kernels in `hierarchical_kernel.cu` (audited in another batch).

**Walkthrough:**
- `L1–L3` Comment.
- `L5–L6` Includes.
- `L8–L10` `hierarchical_layer1_cuda(flux, valid_mask, segment_id, W, cval, asymmetry, n_iter) -> vector<Tensor>`. Matches `hierarchical_kernel.cu:L1034`; it has no `min_valid`, unlike UMI.
- `L12–L17` `hierarchical_layer2_fused_cuda(trend_l1, scale_l1, time_arr, valid_mask, segment_id, chunk_size, overlap, cval, asymmetry, n_irls_iter, flag_sigma, n_flag_iter)`. Matches `L963`.
- `L19–L21` `hierarchical_layer3a_fused_cuda(time_arr, trend_l1, valid_mask, n_freq, period_min, period_max, snr_threshold)`. Matches `L916`.
- `L23–L30` Exports `hierarchical_layer1`, `hierarchical_layer2_fused` and `hierarchical_layer3a_fused`, which `hierarchical.py:L281/L691/L1122` probe with `hasattr`.

**Issues:** none. The signatures match the kernel file and its HIP copy exactly. The file is untracked; commit it together with `hierarchical_kernel.cu` and a tracked HIP source (02-14).

**Improvements:** as for `umi_ext.cpp`, add `py::arg` names. Layer 2 alone has 12 positional parameters.

---

## `torchflat/depth_estimator.py` — 234 lines — untracked

**Role:** Transit-depth estimators for the H-UMI output. `wls_depth_fit` is a weighted least-squares amplitude fit of a batman LD template. `gls_depth_fit` is the same fit with a `CorrelationStructure` covariance (diagonal fast path, or a Cholesky full-covariance path).

**Walkthrough:**
- `L1–L21` Docstring. It replaces box `median(out)−median(in)`; claims ML and Cramér–Rao efficiency "under the diagonal-noise assumption (verified for H-UMI in §7.4 of docs/HIERARCHICAL-DETRENDING.md)"; says `gls_depth_fit` exists for future off-diagonal models.
- `L22–L26` Imports: numpy, and `ld_template` from `.ld_detector`.
- `L29–L85` `wls_depth_fit(t, flux, sigma, period, t0, duration_h, ld=(0.4,0.2), impact=0.0, a_over_rs=None, reference_depth=0.01)`:
  - `L48–L50` Casts to float64 arrays.
  - `L52–L56` `shape = ld_template(..., reference_depth)/reference_depth`. Shape is ≤ 0 in transit; its minimum is about −1.2 for u = (0.4, 0.2), b = 0 (audit check: −1.199).
  - `L58–L62` Valid = finite flux, finite positive sigma and finite shape. Fewer than 10 → NaN dict.
  - `L63–L73` `num = Σ sh·(f−1)/σ²`, `den = Σ sh²/σ²`, `α̂ = num/den`, `σ_α = den^{-1/2}`. **Baseline fixed at 1.0.**
  - `L75–L76` χ² = Σ((f−1)−α̂·sh)²/σ² over **all** valid cadences.
  - `L78` `n_eff` = count of |sh| > 1e-3, i.e. in-transit cadences, not an effective sample size.
  - `L80–L85` Returns `{depth, depth_uncertainty, n_eff, chi2}`.
- `L88–L127` `gls_depth_fit(t, flux, uncertainty, correlation_structure, period, t0, duration_h, ld, impact, a_over_rs, reference_depth, star=0, use_full_covariance=False, max_full_cov_n=2000)`: docstring for both paths.
- `L129–L149` Builds the unit shape. Here `t` is **not** cast to float64, unlike `wls`. Uncertainty may be a torch tensor or `[B,L]`, in which case `[star]` is taken. Valid mask as in `wls`; fewer than 10 → NaN dict with `covariance_path: "none"`.
- `L151–L154` `sigma_cal = unc·correlation_structure.sigma_calibration` (default 1.279, `hierarchical.py:L106`); `h = shape`, `y = flux − 1`.
- `L156–L180` Diagonal path: the same arithmetic as `wls_depth_fit` with `sigma_cal`, labelled `"diagonal"`.
- `L182–L197` Full path: `significant = valid & |h| > 1e-4`, i.e. **in-transit only**. The comment "Add some out-of-transit padding for variance estimation" (`L191`) has no code behind it. More than `max_full_cov_n` points → `ValueError`.
- `L198–L206` Builds tensors and gets `cov` from `correlation_block(unc, indices, star=star)`. That block is diagonal `(unc·1.279)²` because ρ = δᵢⱼ (`hierarchical.py:L154–L159`); `star` is unused there.
- `L207–L215` Cholesky. On failure, a recursive call on the diagonal path.
- `L216–L227` `α̂ = hᵀΣ⁻¹y / hᵀΣ⁻¹h`. χ² computed as `r·Σ⁻¹y − α̂·r·Σ⁻¹h`, which is algebraically `rᵀΣ⁻¹r`, but over in-transit points only.
- `L228–L234` Returns with `n_eff = n_sig` and `covariance_path: "full"`.

**Issues:**

### 02-22 🟠 The baseline is fixed at exactly 1.0, so any offset goes straight into depth
**Verification:** ✅ Verified — re-ran the audit check (batman, P = 5 d, T14 = 3 h, 2-min): a −400 ppm offset shifts `depth` by +371.2 ppm at rp² = 1e-4, 1e-3 and 1e-2. It is identical because the shape is always taken at `reference_depth = 0.01`. The global-median guards are at `ld_detector_validation.py:L140` and `phase3_per_planet_ld_validation.py:L145–L146`.
- Location: [depth_estimator.py:L66](../torchflat/depth_estimator.py#L66)
- Evidence: `num = float(np.sum(sh * (f - 1.0) * inv_var))`, with no free baseline term. Audit check (noiseless batman transit, P = 5 d, T14 = 3 h, 2-min sampling): subtracting 400 ppm from the flux changes `depth` by **+371 ppm** at rp² of 1e-4, 1e-3 and 1e-2 alike.
- Why it matters: on UMI output that has not been renormalised, the offset is about −0.41σ (02-2), which adds about 0.37σ to every depth. The current benchmarks avoid this only because they divide by the global median first (`ld_detector_validation.py:L140`, `phase3_per_planet_ld_validation.py:L146`). The library function carries no such guard, and a time-variable offset (variability, 02-2) is not removed by a global median.
- Fix: fit `[1, shape]` jointly, a 2×2 WLS whose depth variance includes the baseline covariance. Minimum alternative: subtract the weighted mean of out-of-transit (`sh == 0`) residuals within ±3 T14 of each transit before fitting.

### 02-23 🟠 The returned "depth" is (Rp/R★)² of a 1%-depth template, not the observed depth; shallow planets are overestimated by 3–4%
**Verification:** ✅ Verified — re-run: `min(delta)/depth = −1.1988`; noiseless WLS/true = 1.037, 1.031 and 1.000 at rp² = 1e-4, 1e-3 and 1e-2. `phase3_per_planet_ld_validation.py` compares the WLS depth against `koi_depth` (L53/L68 → `depth_ppm_pub`, errors at L211–L223), so the definitional ≈ 1.2× mismatch does enter a benchmark.
- Location: [depth_estimator.py:L54](../torchflat/depth_estimator.py#L54)
- Evidence: `delta_ref = ld_template(t, period, t0, duration_h, reference_depth, …)`, `shape = delta_ref / reference_depth`, and the docstring says "alpha is the actual depth". `ld_template` sets `rp = sqrt(depth)`, so α multiplies rp² and the central LD depth is 1.2α (audit check: `min(delta)/depth = −1.199`). Ingress/egress shape also depends on rp (mean in-transit/depth: 0.974 at 1% vs 1.063 at 1e-4). Audit check, noiseless: WLS/true = **1.037** at rp² = 1e-4, **1.031** at 1e-3, and 1.000 at 1e-2.
- Why it matters: comparisons against catalog `koi_depth` (observed depth) or against box depths are biased by the depth definition (about 20%) and by the shape mismatch (3–4% for small planets, which are exactly the R1/R2 regime).
- Fix: document that α ≡ (Rp/R★)². Recompute the template at `reference_depth = max(α̂, 1e-6)` and refit once or twice (converges immediately). Report the observed depth as `−min(ld_template(α̂))` if that is what gets compared.

### 02-24 🟡 Full-covariance path: misleading comments, a different χ² domain, and duplicated code
**Verification:** ✅ Verified — L191 is a comment with no code under it, L186 uses `|h| > 1e-4`, χ² at L227 covers only the `significant` set, and L132 passes `t` uncast.
- Location: [depth_estimator.py:L191](../torchflat/depth_estimator.py#L191)
- Evidence: `# Add some out-of-transit padding for variance estimation` has no code after it. The comment at `L182–L185` says "in-transit + out-of-transit cadences", but `significant = valid & (np.abs(h_full) > 1e-4)` is in-transit only. χ² in the full path covers in-transit points; in the diagonal path it covers all points. The `L156–L180` block reimplements `wls_depth_fit`, and `t` is not cast to float64 (`L132`), unlike `wls`.
- Fix: diagonal path `= wls_depth_fit(t, flux, unc_np*s, …)` plus the extra key. Delete the dead comment. Document χ² per path, or compute both over the same set.

**Improvements:**
- The Cholesky path cannot differ from the diagonal path while `correlation_block` returns a diagonal matrix. Consider deleting it until a non-diagonal model exists (YAGNI). The module docstring already says the two are "numerically equivalent".
- Rename `n_eff` to `n_in_transit`.

**Paper / referee relevance:** Relevant to **R1/R2** (depth vs detection), **R10/R13/R15**, and the depth metrics behind **R11**. The WLS depth is (Rp/R★)² for a fixed LD law and assumed geometry. Any depth-to-planet-size statement still needs an explicit R★; no stellar radius appears anywhere in this code. The default LD `(0.4, 0.2)` is labelled "generic Sun-like star" but is not band-specific, so it cannot be right for both Kepler and TESS.

---

## `torchflat/ld_detector.py` — 101 lines — untracked

**Role:** A batman limb-darkened transit template, and a matched-filter "LRT" statistic evaluated at a **given** ephemeris. Used by the LD validation, per-planet and sigma-impact benchmarks.

**Walkthrough:**
- `L1–L15` Docstring. `LRT = Σ template·(flux−1)/σ² / sqrt(Σ template²/σ²)`, called the "Neyman-Pearson optimal detection statistic" under diagonal noise. "Consumer-facing … on H-UMI's (detrended, uncertainty)".
- `L17–L19` Imports numpy.
- `L22–L63` `ld_template(t, period, t0, duration_h, depth, ld=(0.4,0.2), impact=0.0, a_over_rs=None)`:
  - `L41` Lazy `import batman`.
  - `L42–L43` `rp = sqrt(depth)`.
  - `L44–L48` If no a/R★: `a = max(3, (1+rp)/sin(π·T14/P))`. This is the **b = 0** relation even when `impact ≠ 0`. Otherwise `max(3, a_over_rs)`.
  - `L49–L50` `inc = degrees(arccos(clip(b/a, −1, 1)))`.
  - `L51–L60` Circular orbit (`ecc=0, w=90`), quadratic LD.
  - `L61–L63` `TransitModel(params, t)` **without** `supersample_factor/exp_time`. Returns `flux − 1`.
- `L66–L101` `ld_matched_filter(t, flux, sigma, period, t0, duration_h, depth, ld, impact, a_over_rs)`:
  - Casts to float64 and builds `delta`.
  - Valid = all finite and σ > 0. Fewer than 10 → `(0.0, 0)`.
  - `num = Σ d·(f−1)/σ²`, `den² = Σ d²/σ²`; `den² ≤ 0` → `(0.0, 0)`.
  - `lrt = num/sqrt(den²)` is invariant to the template scale except through shape, i.e. an SNR.
  - `n_in = #(|d| > 1e-6)`.

**Issues:**

### 02-25 🟠 Duration-derived a/R★ ignores the impact parameter, shortening the template
**Verification:** ✅ Verified — re-run: T14 = 2.30 h at b = 0.7 vs 3.03 h at b = 0. It bites in `phase3_per_planet_ld_validation.py`, which passes `impact = koi_impact` with `a_over_rs=None` whenever `koi_dor` is NaN (L79–L88).
- Location: [ld_detector.py:L46](../torchflat/ld_detector.py#L46)
- Evidence: `a_over_rs = max(3.0, (1.0 + rp) / np.sin(np.pi * duration_d / period))`, then `inc = arccos(impact / a_over_rs)`. Audit check: `duration_h=3.0, impact=0.7` produces a template with **T14 = 2.31 h**, 23% short.
- Why it matters: callers that pass the catalog `impact` without `a_over_rs` get a template that is too short, which lowers the LRT and biases the WLS depth (the shared `ld_template`).
- Fix: use the exact circular-orbit relation, `a² = ((1+k)² − b²)/sin²(πT14/P) + b²` with k = rp, or require `a_over_rs` when `impact > 0`.

### 02-26 🟠 No exposure-time integration, so the template is wrong for 30-min Kepler/TESS-FFI data
**Verification:** ✅ Verified — L61 `batman.TransitModel(params, t)` has no `supersample_factor`/`exp_time`, and `ld_detector_validation.py:L110` runs H-UMI with `cadence_minutes=29.4` on Kepler LC.
- Location: [ld_detector.py:L61](../torchflat/ld_detector.py#L61)
- Evidence: `m = batman.TransitModel(params, t)` has no `supersample_factor`/`exp_time`, while the callers run on Kepler long cadence (`ld_detector_validation.py:L110`, `cadence_minutes=29.4`).
- Why it matters: over a 29.4-min exposure the ingress is smeared (Kipping 2010). An instantaneous template is sharper and deeper than the data. For 1–3 h transits this biases depth low and costs matched-filter SNR, which contaminates the LD-vs-box comparison the module was built for.
- Fix: add a `cadence_days=None` argument. When it is at least about 5 min, call `TransitModel(params, t, supersample_factor=15, exp_time=cadence_days)`.

### 02-27 🟠 The statistic assumes a zero-mean baseline; UMI's offset biases it under H0 in proportion to √N_in
**Verification:** ✅ Verified — the numerator at L95 uses `f − 1.0`, and the algebra gives E[LRT|H0] = −b√N_in/σ for a box template (0.41·√100 = 4.1, 0.41·√1000 = 13.0). One caveat: the module runs on H-UMI output, whose offset is not necessarily UMI's −0.41σ. The mechanism holds for any residual offset.
- Location: [ld_detector.py:L95](../torchflat/ld_detector.py#L95)
- Evidence: `numerator = float(np.sum(d * (f - 1.0) * inv_var))`. With a baseline offset b, `E[LRT|H0] = b·Σd/σ² / sqrt(Σd²/σ²)`. For a box template that is `−b·√N_in/σ`. With UMI's `b ≈ −0.41σ` (02-2) this gives **≈ +0.41·√N_in**: 4.1 at N_in = 100 in-transit cadences and 13 at N_in = 1000. That is a spurious "detection" at any trial ephemeris.
- Why it matters: this is exactly the referee's point **R17** (zero-mean, unit-variance statistics). The benchmarks avoid it only by dividing by the global median. A time-variable offset, such as the phase-coherent residual from variability shown in 02-2, is not removed that way.
- Fix: estimate the local baseline inside the function, using the out-of-transit weighted mean within ±2 T14 of each transit, or fit `[1, template]` and use the profile-likelihood SNR. Test that the H0 mean and variance are 0 and 1 on injected-null data.

### 02-28 🟡 Failure returns `(0.0, 0)`, which looks like a valid null statistic
**Verification:** ✅ Verified — L86 and L98.
- Location: [ld_detector.py:L86](../torchflat/ld_detector.py#L86), [ld_detector.py:L98](../torchflat/ld_detector.py#L98)
- Evidence: `return 0.0, 0`. An aggregate over planets then counts invalid cases as non-detections with SNR 0.
- Fix: return `(float("nan"), 0)`.

**Improvements:**
- Hoist the template: `ld_matched_filter` and `wls_depth_fit` each rebuild the batman model, and the benchmarks call both per planet. Accept a precomputed `delta`.
- Make `ld` band-aware (Claret tables for Kepler vs TESS) or require it explicitly.

**Paper / referee relevance:** **R1/R2.** `ld_matched_filter` scores the *known* ephemeris; it is not a search. It has no look-elsewhere or trial factor, so it cannot demonstrate the "improved detection" that R1/R2 ask for. That requires blind BLS/TLS injection–recovery across magnitude. **R17**: see 02-27.

---

## `torchflat/cbv.py` — 115 lines — untracked

**Role:** Experimental "Tier 5" common-mode cotrending. It builds K SVD basis vectors from trainer stars and regresses them out of a target before H-UMI.

**Walkthrough:**
- `L1–L19` Docstring: "Kepler-TPS-style ensemble cotrending", median-normalise and mean-subtract trainers, top-K SVD, regress and subtract. Transit-masked iteration is deferred. Refers to a design doc under `docs/superpowers/specs/`.
- `L20–L23` Imports torch and `Optional`.
- `L26–L64` `build_cbv_basis(flux_matrix [N,L], valid_mask=None, k=8)`:
  - `L45–L47` If `k ≥ min(N,L)`, set `k = max(1, min(N,L)−1)`.
  - `L48–L51` Clone; invalid → NaN.
  - `L52–L54` Per-star `nanmedian`, with non-positive medians replaced by 1; divide.
  - `L55–L57` Subtract the per-star `nanmean`.
  - `L58–L59` NaN → 0: missing data becomes the mean.
  - `L60–L63` `torch.linalg.svd(f, full_matrices=False)`; return `Vh[:k]`, `[k, L]`, orthonormal rows. No per-star noise normalisation and no star selection.
- `L67–L115` `cotrend(target_flux [L], basis [k,L], valid_mask=None)`:
  - `L79–L84` `med = nanmedian` (or 1.0 if non-finite or non-positive).
  - `L84–L88` Normalise; valid = mask & finite.
  - `L90–L91` If valid < k+5, return the input tensor itself (no copy).
  - `L93–L95` Centre at `med` (subtract 1); invalid → 0.
  - `L103–L110` Normal equations `(BᵀB + 1e-8·I)c = Bᵀf` over valid cadences, since `lstsq` "requires MAGMA in some builds".
  - `L111–L113` `projection = cᵀ·basis`; `cleaned = (f_centered − projection + 1)·med`.
  - `L114–L115` Invalid cadences pass through unchanged.

**Issues:**

### 02-29 🟠 The CBV basis and fit are methodologically weak and can inject or absorb signal
**Verification:** ✅ Verified — L52–L59 do no variance normalisation and zero-fill NaNs. L103–L110 fit plain OLS with a 1e-8 ridge over all finite cadences. In `tier5_cbv_validation.py:L130–L135`, trainers are masked invalid outside `[tt[0], tt[-1]]` and those cadences become 0 after centering. `np.interp` also linearly bridges internal data gaps. `tier5_cbv_validation.py:L174` calls `cotrend(f_t, basis_t)` with no transit mask.
- Location: [cbv.py:L49](../torchflat/cbv.py#L49), [cbv.py:L103](../torchflat/cbv.py#L103)
- Evidence:
  1. No per-star variance normalisation (`f = f / medians`, `f = f - means`), so the SVD is dominated by the highest-variance trainers (variables, EBs) rather than by common-mode systematics.
  2. `f = torch.nan_to_num(f, nan=0.0)` treats gaps as exact mean values. In `tier5_cbv_validation.py:L130–L135` whole trainer time ranges are zero-filled.
  3. The target regression is unweighted OLS on **all** valid cadences, transits included, with 8 free coefficients and no prior (`coeffs = torch.linalg.solve(BtB + 1e-8 * eye, Btf)`).
- Why it matters: Kepler PDC-MAP selects the most correlated quiet stars and uses a Bayesian prior precisely because unconstrained LS cotrending overfits. It removes stellar signal and injects noise from other stars' variability. Any Tier 5 conclusion ("does cotrending help H-UMI?") is confounded by these choices.
- Fix: divide each trainer by its robust σ (MAD) before the SVD, and keep the top ~50% by median |correlation| with the ensemble. Build the basis with an iterative low-rank fit that ignores missing data, not zero-fill. Fit coefficients on out-of-transit cadences only (mask known or injected transits) and use a ridge prior.

### 02-30 🟡 Mis-attributed to TPS and applied to already-cotrended PDCSAP flux
**Verification:** ✅ Verified — "Kepler-TPS-style" (L3), "matches the Kepler TPS pipeline" (L37–L38) and "PDCSAP fluxes" (L34). In Kepler, CBV cotrending belongs to PDC (Smith et al. 2012; Stumpe et al. 2012).
- Location: [cbv.py:L3](../torchflat/cbv.py#L3), [cbv.py:L37](../torchflat/cbv.py#L37)
- Evidence: "A scoped, non-iterative version of Kepler-TPS-style ensemble cotrending" and "k: … (default 8 matches the Kepler TPS pipeline)". In Kepler, CBV cotrending is done in **PDC** (Presearch Data Conditioning); TPS is the search. The docstring at `L34` says trainers are "PDCSAP fluxes", which PDC has already cotrended.
- Fix: say "PDC-style". Run on SAP flux if the goal is cotrending, or state clearly that this removes *residual* common modes from PDCSAP.

**Improvements:** `cotrend` should return `target_flux.clone()` on the early exit, for consistent aliasing. Check `basis.dtype == target_flux.dtype`; a mismatch raises in `@`. If neither 02-29 nor a paper section depends on this module, consider deleting it (YAGNI); it is experimental and untracked.

---

## `torchflat/csrc/build/` — handwritten sources: `umi_kernel_hip.cpp` 187 lines (tracked-clean, force-added); `test_combined.cpp` 29, `test_error_check.cpp` 47, `test_kernel.cpp` 29, `minimal.hip` 12, `simple_test.hip` 7 (all untracked + gitignored)

**Role:** `umi_kernel_hip.cpp` is the hand-hipified UMI kernel that the Windows ROCm loader compiles (`_kernel_loader.py:L204–L207`). The other five files are throwaway scaffolding from the 2026-03-29 ROCm 7.2 bring-up, used to test whether custom HIP kernels run at all.

**Walkthrough:**
- **`umi_kernel_hip.cpp`** (L1–L187). I ran a whitespace-insensitive diff against `umi_kernel.cu`. It is **semantically identical**, apart from:
  - `L1–L6` Header comment: uses `c10/hip/HIPStream.h` "to avoid cusolver_common.h missing header issue on Windows ROCm".
  - `L8–L10` Includes `<c10/hip/HIPStream.h>` and `<hip/hip_runtime.h>` instead of `<c10/cuda/CUDAStream.h>`.
  - `L12` `MAX_LOCAL_SIZE = 512`.
  - `L14–L66` Helpers compressed onto fewer lines. The logic of `swap_vals`, `median_of_3`, `nth_element` and `compute_median` is unchanged, including the n = 0 gap (02-20).
  - `L68–L86` `umi_median_mad_kernel`, same logic.
  - `L89–L106` `umi_median_mad_cuda`, same checks but **without messages** (`TORCH_CHECK(x.is_cuda() && mask.is_cuda())`); `c10::hip::getCurrentHIPStream()`.
  - `L108–L165` `umi_detrend_direct_kernel`, same constants and order of operations (0.6745, 1e-10 floors, `w_sum > 1e-10` guard, sequential sums).
  - `L167–L187` `umi_detrend_direct_cuda`, the same minimal checks (02-19), no launch check (02-18), HIP stream, dispatch name `"umi_detrend_direct"`.
  - The cached `torchflat_umi_ext.pyd` predates this file's last edit by 14 min (02-13).
- **`test_combined.cpp`** (L1–L29): a `fill_value_kernel` plus a pybind `test_fill(out, val)` that launches on the default stream (0) and calls `hipDeviceSynchronize()`. "Tests if the kernel actually runs on GPU".
- **`test_error_check.cpp`** (L1–L47): raw `hipMalloc`, `hipMemset`, launch, `hipGetLastError`, `hipDeviceSynchronize`, `hipMemcpy`, `hipFree`; returns "OK: [42, …]" or the HIP error string. This is the error-checking pattern the production kernels lack (02-18). The early-error returns leak `d_out`, which is fine for a probe.
- **`test_kernel.cpp`** (L1–L29): `fill_kernel` on the current HIP stream, and a declaration of `masked_median_cuda(x, mask)` from a **deleted** masked-median kernel (the binary `torchflat_masked_median_ext72.pyd` is an orphan).
- **`minimal.hip`** (L1–L12): `my_kernel` writes 42 through `launch_test(out, n, stream)`.
- **`simple_test.hip`** (L1–L7): `extern "C" __global__ fill_42`.
- **Binary artifacts** (listed by name only; **all untracked and ignored by `.gitignore:L59` `build/`**): `ext72.o`, `kernel72.o`, `minimal.o`, `simple.o`, `test_combined.o`, `test_combined_ext.{exp,lib,pyd}`, `test_err.o`, `test_err_ext.{exp,lib,pyd}`, `test_gfx1200.o`, `test_gfx1200_ext.{exp,lib,pyd}`, `test_gfx1200_gfx1201.o`, `test_gfx1200_gfx1201_ext.{exp,lib,pyd}`, `test_gfx1201.o`, `test_gfx1201_ext.{exp,lib,pyd}`, `torchflat_hierarchical_ext.{lib,pyd}`, `torchflat_hierarchical_ext_ext.o`, `torchflat_hierarchical_ext_kernel.o`, `torchflat_masked_median_ext72.{lib,pyd}`, `torchflat_umi_ext.{lib,pyd}`, `torchflat_umi_ext_ext.o`, `torchflat_umi_ext_kernel.o` (about 15 MB in total). Also present, ignored and untracked, but a **source file the loader needs**: `hierarchical_kernel_hip.cpp` (see 02-14).
- **`hierarchical_kernel_hip.cpp`** (L1–L1089, 40,651 B, mtime 2026-04-24). *Verifier addition, for coverage.* This is the hand-hipified H-UMI kernel. Its full walkthrough is in batch 03 (`03-hierarchical-core.md`, own section). `diff -w` against `csrc/hierarchical_kernel.cu` shows only (a) an `#ifdef __HIP_PLATFORM_AMD__` block at L14–L19 including `<c10/hip/HIPCachingAllocator.h>` and `<hip/hip_runtime.h>` (else `<c10/cuda/CUDAStream.h>`), and (b) `c10::hip::getCurrentHIPStream()` at the 3 launch sites (L949, L1009, L1074). It is compiled by `_get_hierarchical_kernel` via `_compile_hip_rocm72` (`_kernel_loader.py:L299–L303`). The cached `torchflat_hierarchical_ext.pyd` (2026-04-24 16:10) is gfx1200-only, like the UMI binary.
- **Packaging.** The local `dist/torchflat-0.9.22-py3-none-any.whl` already ships `csrc/build/test_combined.cpp`, `test_error_check.cpp`, `test_kernel.cpp`, `umi_kernel_hip.cpp` and an older 8,106-byte `hierarchical_kernel_hip.cpp`, because setuptools package-data ignores `.gitignore` (02-14, 02-31).

**Issues:**

### 02-31 🟡 Debug scaffolding and orphan binaries in the package's `build/` directory; wheels would ship them
**Verification:** ✅ Verified, and already the case: the local `dist/torchflat-0.9.22-py3-none-any.whl` contains `csrc/build/test_combined.cpp`, `test_error_check.cpp`, `test_kernel.cpp` and `hierarchical_kernel_hip.cpp` (`unzip -l`). `torchflat.egg-info/SOURCES.txt` lists them too. `test_kernel.cpp:L24` declares `masked_median_cuda`, whose source `csrc/masked_median_kernel_hip.cpp` was deleted in ebd7cba.
- Location: [build/test_kernel.cpp:L24](../torchflat/csrc/build/test_kernel.cpp#L24)
- Evidence: `torch::Tensor masked_median_cuda(torch::Tensor x, torch::Tensor mask);` refers to a kernel whose source no longer exists. `pyproject.toml:L53` `torchflat = ["csrc/*.cu", "csrc/*.cpp", "csrc/build/*.cpp"]`, so a wheel built from this working tree would include `test_combined.cpp`, `test_error_check.cpp` and `test_kernel.cpp`, and the loader writes compiled `.pyd` files into the installed package directory.
- Fix: delete the five scaffolding sources and all binaries. Narrow package-data to the specific kernel sources. Cache compiled binaries under `torch.utils.cpp_extension._get_build_directory()` or a user cache dir, not inside the package.

### 02-32 🟡 A hand-maintained HIP copy of `umi_kernel.cu` invites drift and has weaker error messages
**Verification:** ✅ Verified — `umi_kernel_hip.cpp:L90–L93` and `L171` use message-less `TORCH_CHECK`s. A side-by-side read of the helpers and the direct kernel (L14–L66, L108–L165 vs `.cu` L20–L98, L156–L245) confirms they are semantically identical today. Caveat on the fix: `hierarchical_kernel_hip.cpp` only `#ifdef`s the includes and still hard-codes `c10::hip::getCurrentHIPStream()` at its 3 launch sites, so it is not yet a working single-source example.
- Location: [build/umi_kernel_hip.cpp:L171](../torchflat/csrc/build/umi_kernel_hip.cpp#L171)
- Evidence: `TORCH_CHECK(flux.is_cuda() && flux.dim() == 2);` has no message, whereas `.cu:L304–L305` has "flux must be a CUDA/HIP tensor" and "flux must be [B, L]". The two files are in sync today only by hand. `hierarchical_kernel_hip.cpp` already shows the better pattern (`#ifdef __HIP_PLATFORM_AMD__` for the stream header only).
- Fix: one source, `umi_kernel.cu`, with `#ifdef __HIP_PLATFORM_AMD__ #include <c10/hip/HIPStream.h> #define STREAM c10::hip::getCurrentHIPStream() #else … #endif`. Compile it as `-x hip` on AMD and delete the copy.

**Improvements:** see 02-14: move any HIP source the loader needs out of `build/` and track it.

---

## Cross-file observations

- **Three different `min_valid` rules for the same kernel.** `umi.py:L88–L89` uses `max(W//3, 5)` when `> W//2`. `cli.py:L482` uses `min(50, W//2)`. Direct benchmark calls hard-code `50` (`bench_all_methods.py:L66`, `injection_grid.py:L72`, `injection_grid_umi.py:L61` (also α = 1.5), `test_systematic.py:L54`, `validate_large_sample.py:L77`). At Kepler W = 25 that gives 8, 12 and 50 respectively, and 50 > W makes *every* window NaN. Route all callers through `umi_detrend`.
- **Stale kernel API in benchmarks.** `benchmarks/test_breakdown.py:L25`, `validate_multisector.py:L81` and `validate_asymmetry.py:L81` call `kern.umi_detrend(...)`, which the current source no longer builds (the binding exports only `umi_median_mad` and `umi_detrend_direct`). *Verifier correction:* they do **not** crash on the author's machine. The stale cached `csrc/build/torchflat_umi_ext.pyd` still exports `umi_detrend` (`_Z18umi_detrend_kernel…`, see 02-13), so they silently run a pre-windowed kernel whose source is gone from the working tree. It is apparently the v0.8 MAD-scale version: the binary has only one f32 `0.6745` literal, and v0.8's `umi_kernel_hip.cpp` has none. They crash only after a rebuild (any CUDA machine, or once the `.pyd` is deleted). Either way, results attributed to them (asymmetry validation, multisector) cannot be regenerated from the tracked code. Batch 06 reaches the same conclusion.
- **Bias correction applied inconsistently.** `cli.py:L251–L270` applies the constant UMI table even when `--method hierarchical` is selected. H-UMI separately carries `sigma_calibration = 1.279` "corrects asymmetric-IRLS location bias" (`hierarchical.py:L106`). Neither is σ-dependent. Benchmarks instead divide by the global median (`ld_detector_validation.py:L140`). That makes three different conventions for the same offset, and the paper's numbers depend on which one each script used.
- **Stale valid mask downstream.** `umi_detrend` returns NaN detrended values at edges and short windows but not an updated mask. `normalize.normalize_track_a` then runs `masked_median(flux, valid_mask)` with those NaNs counted as valid. `torch.sort` puts NaN last, which shifts the chosen rank upward, by about 0.5% in quantile for 360 edge NaNs in 19k points. Return `valid & isfinite(detrended)` from `umi_detrend`.
- **Duplication.** There are three sort-median implementations (`_utils.masked_median`, the `umi.py` fallback at `L147–L162`, and the kernel's `compute_median`) plus two copies of the WLS arithmetic (`depth_estimator.py` wls vs the gls diagonal path), two near-identical kernel loaders, and two copies of each kernel source (`.cu` and hand-hipified). Each can be cut to one.
- **Reproducibility hazards.**
  - The cached `.pyd` has no source hash, and the current one is older than its source (02-13).
  - `gfx1200` is hard-coded (02-11).
  - The hierarchical HIP source is gitignored (02-14).
  - The fallback's NaN behaviour differs from the kernel (02-1), so results depend on which path ran. That depends on the toolkit install, W and `TORCHFLAT_NO_KERNEL`.
  - The uncommitted HIP "silent corruption" note (02-7) casts doubt on any fallback-path AMD run with 1000 or more stars.
  - The audited files contain no hard-coded Celix paths or unseeded RNG; they are deterministic apart from GPU summation order.
- **R10 (data products).** These files do not pick the product, but the documented presets (`doc/API.md` Mission Presets table) are TESS `PDCSAP_FLUX`/`QUALITY` with bitmask 3455 and Kepler/K2 `PDCSAP_FLUX`/`SAP_QUALITY` with bitmask 8191. `cbv.py` also assumes PDCSAP. The paper should say "SPOC 2-min PDCSAP (TESS) and Kepler LC PDCSAP" and cite them (see R10 references).
- **Paper text to correct, from this batch:**
  - "constant systematic offset of −451 ppm" (L216, L492, L552–L557). It is ≈ −0.41σ and variability-dependent (02-2).
  - "lookup table indexed by variability amplitude" (L500–L502). The table is indexed by α.
  - "|u| ≈ d/σ" (L231). It is ≈ d/(3.37σ).
  - "producing identical results" (L253). Not identical and not tested (02-1, 02-3).
  - "supports both AMD ROCm (HIP) and NVIDIA CUDA" (L250–L251). Windows gfx1200 ROCm only (02-11, 02-12).
  - "breakdown point exceeding 40%" / "ARE ≈ 95%" (L212–L215). These are properties of the converged M-estimator. The code runs 5 unconverged steps (02-4), and the upper-RMS scale has zero breakdown to upward outliers.

---

## Verification summary

Adversarial verification pass, 2026-09-22. I re-read every cited source line and its callers. Short CPU-only re-runs, each under 60 s, covered the fallback NaN poisoning, bias ∝ σ, `n_iter` convergence, and batman depth/geometry. Read-only binary inspection (`grep -a`) of the cached `.pyd` files and `unzip -l` of `dist/` checked provenance. No source files were modified.

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 02-1 | 🔴 High | ✅ Verified | Re-run: 2640 → 2279 finite trend points from one masked NaN. NaN runs > 4 cadences survive `assemble_batch`. |
| 02-2 | 🔴 High | ✅ Verified | Offset 0.39–0.42σ at σ = 100/1000/5000 ppm. The table's only source is the hand-written `results/asymmetry_10k_stars.json`. `--bias-correct` is opt-in. |
| 02-3 | 🟠 Medium | ✅ Verified | Item 2 (`w_sum` = 0) is practically unreachable. A GPU timing test executes the kernel but never checks its output. |
| 02-4 | 🟠 Medium | ✅ Verified | 5 steps give +398 ppm vs +415 ppm converged (≈ 96%). |
| 02-5 | 🟠 Medium | ✅ Verified | The paper itself recommends `window_length=1.5` (W = 1081). The tensor is ≈ 2.7 GB, not 2.8 GB. |
| 02-6 | 🟠 Medium | ✅ Verified | Evidence corrected: padding is keyed on `post_filter_length`, and real stars are often truncated instead (01-13). |
| 02-7 | 🟠 Medium | ✅ Verified | The workaround and comment exist and nothing validates the output. The root cause needs the AMD GPU. |
| 02-8 | 🟡 Low | ✅ Verified | Median W over the batch; buckets are keyed by length only. |
| 02-9 | 🟡 Low | ✅ Verified | 200 → 120 at W = 361. |
| 02-10 | 🟡 Low | ✅ Verified | Stale "MAD" text at L3/L44/L58. |
| 02-11 | 🔴 High | ✅ Verified | Hard-coded gfx1200; both cached `.pyd`s are gfx1200-only. Crash vs misattributed error vs garbage is runtime-dependent and needs a non-gfx1200 GPU. |
| 02-12 | 🟠 Medium | ✅ Verified | The SDK finder requires `amdclang++.exe`, so the Linux HIP path always returns `None`. |
| 02-13 | 🟠 Medium | ✅ Verified | Stronger evidence: the cached `.pyd` exports `umi_detrend`, which the tracked source no longer binds. |
| 02-14 | 🟠 Medium | ✅ Verified | Holds for clean clones. The "wheel" part is refuted: the local 0.9.22 wheel ships a stale 8 KB HIP copy. |
| 02-15 | 🟡 Low | ✅ Verified | Worse than stated: the HIP error string always contains "cl" (the amdclang path). |
| 02-16 | 🟡 Low | ✅ Verified | Silent `None` returns and no ROCM_HOME. |
| 02-17 | 🟡 Low | ✅ Verified | Lexicographic version sort; "44x" vs the paper's 20.7×. |
| 02-18 | 🟠 Medium | ✅ Verified | No launch checks. On CUDA the error surfaces misattributed at the next PyTorch launch; silent garbage is possible only on HIP. |
| 02-19 | 🟠 Medium | ✅ Verified | CLI single-star path and 5 benchmark call sites pass an uncapped W. |
| 02-20 | 🟡 Low | ✅ Verified | Reachable only with `min_segment_points ≤ 0`. |
| 02-21 | 🟡 Low | ✅ Verified | No Python caller. |
| 02-22 | 🟠 Medium | ✅ Verified | Re-run: +371.2 ppm per −400 ppm offset at every depth. |
| 02-23 | 🟠 Medium | ✅ Verified | Re-run: centre −1.199, WLS/true 1.037/1.031/1.000. The per-planet benchmark compares against `koi_depth`. |
| 02-24 | 🟡 Low | ✅ Verified | Dead comment and a χ² domain mismatch. |
| 02-25 | 🟠 Medium | ✅ Verified | Re-run: T14 2.30 h vs 3.03 h at b = 0.7. Bites when `koi_dor` is missing. |
| 02-26 | 🟠 Medium | ✅ Verified | No `supersample_factor`; Kepler LC 29.4-min callers. |
| 02-27 | 🟠 Medium | ✅ Verified | The algebra holds; the size depends on the H-UMI offset, not necessarily UMI's 0.41σ. |
| 02-28 | 🟡 Low | ✅ Verified | `(0.0, 0)` at L86/L98. |
| 02-29 | 🟠 Medium | ✅ Verified | Plus `np.interp` bridging trainer gaps in tier5. |
| 02-30 | 🟡 Low | ✅ Verified | PDC, not TPS. |
| 02-31 | 🟡 Low | ✅ Verified | Already happens: the 0.9.22 wheel contains the scaffolding sources. |
| 02-32 | 🟡 Low | ✅ Verified | Semantically identical today; the hierarchical HIP copy is not yet a single-source example. |

**Counts:** 32 issues. 32 ✅ verified (several with corrected evidence; the "wheel" half of 02-14 is refuted), 0 ❌ refuted, 0 ⚠️ unclear. The symptom of 02-11 and the root cause of 02-7 still need hardware. By final severity: 🔴 High 3 (02-1, 02-2, 02-11), 🟠 Medium 16, 🟡 Low 13. No severity changed.

**Corrections made in place by the verifier:**
- The scope now names `overleaf/v2/preprint.tex` as the source of all "preprint L…" citations.
- 02-3: item-5 wording, and the batch-summary wording on test coverage.
- 02-6: evidence rewritten (`post_filter_length`, truncation).
- `umi.py` walkthrough: Step 2 now covers truncated stars.
- Batch summary: binary count changed to 34 (≈ 15 MB).
- Cross-file "Stale kernel API": the scripts do not crash on the author's machine; they run the stale binary's v0.8 kernel.
- `build/` section: added coverage entries for `hierarchical_kernel_hip.cpp` (full walkthrough in batch 03) and for the packaged wheel contents.
- Spot-checked walkthrough statements (≥ 3 per file) all matched the source: window/W arithmetic, fallback phases, loader line ranges and flags, kernel helper semantics, binding signatures vs `hierarchical_kernel.cu` L916/L963/L1034, WLS/GLS arithmetic, batman parameters, CBV steps, and the scaffolding sources.

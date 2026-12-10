# 03 — H-UMI hierarchical detrending core + kernel

> **Scope.** This batch covers `torchflat/hierarchical.py` (2112 lines), `torchflat/csrc/hierarchical_kernel.cu` (1084 lines), and `torchflat/csrc/build/hierarchical_kernel_hip.cpp` (1089 lines; audited only as a diff against the `.cu`). Every line was read. Audit date: 2026-09-22. Nothing in the repo was modified. Short CPU-only checks were run to confirm three claims: a Layer-2 segment-boundary demo, a comparison of LS-SNR definitions, and a white-noise offset check (runtimes of about 2 s each; commands are summarised in the issues). **Severity legend:** 🔴 High = wrong results, crash, data loss, or an invalid science claim. 🟠 Medium = latent bug, fragile, misleading, or a reproducibility hazard. 🟡 Low = dead code, style, or a nit.

## Batch summary

- **What H-UMI is.** A 4-stage cascade: Layer 1 runs a per-point asymmetric-bisquare location over an index window of W samples. Layer 3a fits a rotation sinusoid by Lomb–Scargle. Layer 2 fits a degree-2 IRLS polynomial per 5-hour chunk to the Layer-1 trend and flags transits. Layer 3 is now just a copy of the Layer-2 output. An informed Layer-1 pass then runs on the residuals. TESS 2-min data gets an extra adaptive cascade (pass 2 plus a warm start). Three fused HIP/CUDA kernels cover Layers 1, 2 and 3a. PyTorch fallbacks exist for each, but they are **not** numerically identical to the kernels.
- **🔴 Segment boundary bug.** Layer 2 fits each chunk only to the segment of the chunk's *first valid point*, then evaluates and blends that polynomial for **every** point in the chunk. Points from the next segment therefore get an extrapolated quadratic. A CPU demo gave a trend error of 0.12 on a level of 1.01 and 150 false transit flags; the verifier re-ran it and got 150 flags again and a shape-dependent error of 0.008–0.63. The kernel has the same extrapolation defect, but it does not set the spurious flags. It never shows up in the benchmarks only because every benchmark passes `segment_id = zeros` (03-1).
- **🔴 Batch-dependent cascade gate.** The gate is one scalar computed from the median |det−1| over **all stars in the batch**. In `hierarchical_detrend_batch` (up to 100 stars), whether a star gets the TESS cascade therefore depends on which other stars share its batch (03-2).
- **Per-point σ.** σ is the upper-RMS of residuals about the asymmetric location. The documented factor `0.782 → sigma_calibration = 1.279` is **not empirical**. It is an analytic property of the default (cval=3, asymmetry=2, n_iter=5) estimator on Gaussian noise: I reproduce 0.779 by integration. The 1.279 is hard-coded, so it is wrong for any other cval, asymmetry or n_iter (03-4). The same analysis shows the Layer-1 location sits **+0.65σ above the true mean**, not "~0.3σ" as the findings doc says. A CPU run on white noise confirms that the H-UMI output baseline is −0.59σ to −0.63σ, i.e. −587 ppm at 1000 ppm noise. The offset scales with noise, so it depends on magnitude, and `bias_correction` is hard-wired to zero (03-3). This bears directly on referee comments R9 and R17.
- **Units.** `uncertainty` is in input-flux units, while `detrended` is dimensionless. `sigma_calibration_mode="per_star"` silently switches to dimensionless units. Degenerate-window sentinels of 1.0 are "large" only when the flux is normalised (03-5, 03-6).
- **Correlation model.** It is a diagonal model with a physically wrong justification: neighbouring points' trends are said to be "completely decorrelated", yet they share 468 of 469 window samples. The model builds a dense [k,k] matrix just to compute a diagonal sum (03-10, 03-11).
- **Dead April-2026 experiments.** The Tier 4a (`shape_aware`) and Tier 4b (`autocorr_whiten`) options were negative per HUMI-NEW-FINDINGS §9.6–9.7 but are still in the public API, about 300 lines in total. `shape_aware` is also diluted whenever the TESS cascade runs, so the Kepler-only negative result never tested it on TESS. Variant "A" turns out to be a structural no-op on the trend: it changes asymmetry only at flagged centres, whose local correction is then zeroed (03-12, verifier). `_irls_poly_fit`, `_select_poly_degree`, `flux_derot`, most of `layer3_global`, and the unused `CorrelationStructure` fields are dead too (03-15).
- **Kernel/CPU divergence.** The Layer-3a kernel uses **mean** periodogram power as its "SNR" denominator, where the CPU path uses the median. On a 1 %-amplitude, P=10 d rotator the kernel scores SNR 7.2 against 470 on CPU, so on GPU, long-period rotators sit at the edge of the SNR≥6 gate (03-20). The Layer-2 kernel casts float64 time to float32 **before** centring it (03-21). The Layer-1 median convention differs between paths (03-13).
- **Performance cliffs.** When W > 512 (20-s cadence, or a window ≥ 0.72 d at 2-min), Layer 1 drops to a per-position Python loop. The kernel's shared buffer already supports W ≤ 1025 (03-19). The σ refinement allocates O(B·L·W) float tensors, over 10 GB at the batch defaults (03-9).
- **HIP build.** The hipified copy differs from the `.cu` only in its stream and header lines. But it is **git-ignored**, and the ROCm loader cannot build without it, so a fresh clone on AMD hardware falls back to the slow CPU path (03-28).

---

## `torchflat/hierarchical.py` — 2112 lines — untracked

**Role:** The Python implementation of H-UMI (hierarchical UMI). It holds the public `hierarchical_detrend` and `hierarchical_detrend_batch`, the `CorrelationStructure` noise model used by `depth_estimator.py`, the PyTorch fallbacks for every layer, and the April-2026 experimental post-passes (Tier 4a/4b/4c and the "Phase 2" per-star calibration). It dispatches to the three kernels in `hierarchical_kernel.cu` through `_kernel_loader._get_hierarchical_kernel()`.

**Walkthrough:**

- **L1–L12 — module docstring.** Describes three layers plus the informed pass, and two Layer-1 paths described as an "identical algorithm". That claim is not true in detail (03-13).
- **L14–L24 — imports.** `logging`, `math`, `dataclass`, `torch`, and `masked_median` from `_utils`. `masked_median` averages the two middle values for even n (`_utils.py:L55-61`). Logger name is `"torchflat"`.
- **L27–L196 — `CorrelationStructure` dataclass.**
  - L33–L99, docstring. The σ output is the per-window upper-RMS. It says Tier 4c removed a spurious 0.6745 factor and that 1.279 = 1/0.782 corrects a leftover ~22 % bias from asymmetric IRLS. Before Tier 4c the default was 2.0. The off-diagonal model was dropped after a bootstrap on 30 TESS stars found ρ≈0 for lags 1–300. Depth uncertainty is quoted as "within 5–12 %" (L59–L61), but the text also says "~2x calibration accuracy" (L80–L83), which is inconsistent.
  - L101–L106, fields: `window_size`, `chunk_size`, `chunk_overlap` (samples), `cadence_days`, `rotation_period_days` ([B], NaN when no rotation is detected), and `sigma_calibration=1.279`. Neither method reads the first five (03-15).
  - L108–L160, `correlation_block(uncertainty[L], indices[k], star=0) -> [k,k]`. It builds the pairwise |i−j| matrix `d` (L135–L137), sets `rho = (d==0)` (L156; the identity), and returns `cov = σ_i σ_j ρ` with σ = `uncertainty[idx] * sigma_calibration`. `star` is unused.
  - L162–L195, `transit_depth_uncertainty(unc, in_idx, out_idx, star)`. Returns NaN when either set is empty. Otherwise it builds the full [k,k] covariance for `in ∪ out` and computes √(cᵀΣc) with contrast c = (−1/n_in, +1/n_out). The model is diagonal, so this is simply `sqrt(Σσ_in²/n_in² + Σσ_out²/n_out²)`, but it costs O(k²) memory (03-10).
- **L198–L216 — constants and bias note.**
  - `_MIN_WINDOW_VALID = 10` samples. `_LARGE_UNCERTAINTY = 1.0`, in flux units even though the name implies "large" (03-6).
  - The note says an additive `bias_correction` is "architecturally a no-op" for relative depth, so it is kept at zero. It quotes a residual bias of ~166 ppm at 0.1 % depth (03-3).
- **L219–L302 — `layer1_local(flux, time, valid_mask, segment_id, window_size=361, n_iter=5, cval=5.0, asymmetry=2.0, asymmetry_per_point=None) -> (trend, scale, uncertainty)`, all [B,L].**
  - A non-None `asymmetry_per_point` routes to the vectorised torch path (L263–L267).
  - Otherwise the kernel is used when `flux.is_cuda`, W ≤ 512, and the module exposes `hierarchical_layer1` (L269–L284).
  - If the tensor is on CUDA but the kernel is unusable, a one-time warning is set through a function attribute (L286–L291).
  - The kernel call converts `segment_id` to int32 (L293–L299). Otherwise it falls back to `_layer1_local_cpu` (L301–L302).
  - `time` is never used by any path (03-15). The docstring's "weighted standard error" for `uncertainty` is stale (03-16).
  - The default `cval=5.0` differs from `hierarchical_detrend`'s 3.0.
- **L305–L392 — `_layer1_local_cpu`.** A Python loop over all L positions (L327).
  - Each position uses a window `[i−W//2, i+W//2]` clipped to the array, restricted to the centre point's segment (L335–L337). A window is degenerate when it has fewer than 10 valid points (L340).
  - The starting location is `masked_median`, which averages the two middle values (L342).
  - The scale is `0.6745 · upper-RMS` of residuals above the median (L344–L349). With cval=3 the effective rejection is therefore at 2.02σ upward and 1.01σ downward (asymmetry 2).
  - Then `n_iter` asymmetric-bisquare weighted means run with a **fixed** scale (L351–L360).
  - The predictive σ is the upper-RMS about the final location, with no 0.6745 factor (L374–L382). If no residual is above the location, `unc = 0`; the kernel returns 1.0 instead (03-13).
  - Degenerate windows get median, 1.0 and 1.0 (L384–L386).
  - Cost is O(L) Python iterations, each with about 30 torch ops (03-19).
- **L395–L487 — `_layer1_local_torch_per_point_asymmetry`.** A vectorised Layer 1 with a per-centre asymmetry `a[B,L]`.
  - Zero-pads by W/2 and pads segments with −1 through a float cast (L420–L426).
  - `unfold` gives [B,L,W] views (L429–L433). The eligibility mask is valid ∧ same-segment.
  - The median is the **lower** middle after sorting with +inf fill, `floor((n−1)/2)` (L441–L447), unlike the CPU path's average. Degenerate windows fall back to the **raw flux** value, not a median (L448, L484).
  - Scale and IRLS match the CPU path (L450–L474). σ as in Tier 4c (L476–L481).
  - Memory is O(B·L·W), plus a full sort.
- **L494–L500 — `_compute_chunk_params(cadence_minutes, L)`.**
  - `chunk_hours = max(5, 15·cad/60)` and `chunk_points = max(15, round(...))`. That gives 150 points (5 h) at 2 min, 15 points (7.35 h) at 29.4 min, and 900 points at 20 s.
  - `overlap` is 10 when there are at least 50 points, otherwise 5.
  - The docstring promises `poly_degree`, but only a 2-tuple is returned, and `L` is unused (03-15).
- **L503–L509 — `_select_poly_degree`.** Returns 2 when n ≥ 50, 1 when n ≥ 15, and −1 otherwise. Only tests use it (dead in the library).
- **L512–L573 — `_irls_poly_fit`.** A single-chunk IRLS that builds a dense `diag(weights)` of size [N,N], using the median of positive residuals divided by 0.6745. Nothing references it (dead, 03-15).
- **L576–L643 — `_batched_irls(X[BC,K,3], y, w0, valid, n_iter, asymmetry, cval) -> coeffs[BC,3]`.**
  - The fallback coefficients are the weighted mean (L603–L608).
  - Each iteration builds the normal equations and adds a `1e-10·I` ridge. In float32 that ridge does nothing against O(1) entries (03-23). It then calls `solve_ex` and keeps the last good coefficients where `info≠0` (L612–L623).
  - The scale is the **mean** of positive residuals / 0.6745, although the comment calls it "MAD" (L628–L634; 03-14). The weights are asymmetric bisquare × w0.
- **L646–L930 — `layer2_supervisor(trend_l1, scale_l1, time, valid, seg, cadence_minutes=2.0, n_irls_iter=5, asymmetry=2.0, flag_sigma=3.0) -> (poly_trend[B,L], transit_flags[B,L], chunk_noise[B,C])`.**
  - L683–L708, kernel dispatch. Used when `is_cuda` and `chunk_len = chunk_size + 2·overlap ≤ 256`. Time is sent as float64. `cval` is **hard-coded to 5.0** and `n_flag_iter=3`. Flags are ANDed with `valid_mask`.
  - L710–L776, PyTorch path, chunking. Chunks are cut by **index**: `unfold(size=K, step=chunk_size)` over padded arrays, so a "time-based chunk" (docstring L657) can span a data gap. Each chunk's segment is the segment of its **first valid point** (L757–L763), and IRLS uses only those points (`chunk_valid`).
  - The crop at L745–L755 never runs: C_actual == C whenever overlap < chunk_size, so the extra `+ overlap` padding at L718 is unnecessary.
  - L778–L789, time normalisation. Times are centred on the mean of valid points and scaled by the half-span, computed in float64 and then cast.
  - L791–L805, the fit. The Vandermonde matrix is fixed at degree 2 (a comment records that degree 3 with BIC regressed). w0 = 1/scale², normalised, then the first IRLS call.
  - L807–L869, iterative flag-and-refit. The noise threshold is frozen from the first fit as mean|res|/0.6745 ≈ 1.18σ, not a robust σ (03-14).
  - The flags are `trend_l1 − poly < −flag_sigma·noise`, i.e. dips of the **smooth Layer-1 trend**, not of the flux. L711 says so, but L842 says "raw flux" (03-16).
  - Flagging uses `valid_orig_flat`, which includes other-segment points, and those points are compared against the extrapolated polynomial (03-1).
  - Refits need at least 3 clean points. The loop breaks early when the flag set stops changing.
  - L871–L930, blending. Linear ramps run over the overlap, but the PyTorch ramp is `linspace(0,1,o+1)[:-1]` while the kernel uses `(tid+1)/(o+1)`, so they differ (03-14). The chunks are scatter-added into padded buffers, normalised by the summed blend weight, and fall back to `trend_l1` wherever coverage is 0.
  - **Every** position in a chunk, including other-segment points, receives that chunk's polynomial (03-1).
- **L937–L1025 — `_batched_lomb_scargle_peak(time, y, valid, period_min=1, period_max=15, n_freq=120)`.**
  - A Schuster periodogram with no τ offset or floating mean. Uses 120 log-spaced periods from 1 to 15 d, and processes 16 frequencies at a time to bound memory.
  - Returns the best period, its power, and `snr = peak / median(power)`.
- **L1028–L1088 — `_fit_sinusoid`.** Batched least squares for A·cos + B·sin + c, solved with `solve_ex` and a zero fallback. It returns `(sinusoid, amplitude)`, but the annotation says `-> torch.Tensor` (03-16).
- **L1091–L1205 — `_detect_and_fit_rotation(time, trend_l1, valid, period_min=1, period_max=15, snr_threshold=6, n_freq=120) -> (sinusoid[B,L], period[B])`.**
  - L1118–L1130, kernel path. Uses `eff_valid = valid ∧ finite`. The kernel's SNR is defined differently (03-20).
  - L1132–L1153, CPU path. Requires a span greater than 2·period_min, then runs LS.
  - L1159, fits the sinusoid.
  - L1161–L1178, gate statistics. The quantiles come from `kthvalue` with **star 0's k applied to every star** (03-8).
  - L1185–L1191, gate: span ∧ SNR≥6 ∧ finite ∧ amp < 1.2·IQR ∧ amp/median > 0.1 %. The docstring (L1102–L1104) says "half the raw IQR" (03-16).
  - L1195–L1205, the sinusoid is masked by star and by position. Period is NaN when no signal is found.
  - Layer 1 is a 0.65-d running location, so it attenuates short-period rotation before LS sees it. At P = 1 d the boxcar gain is sinc(0.65π) ≈ 0.44. This is harmless, because the sinusoid is added back later.
- **L1212–L1279 — `layer3_global(poly_trend, chunk_noise, transit_flags, time, valid)`.**
  - `expected_flux = poly_trend.clone()`.
  - Then a full `torch.sort` of [B,L] computes `variability_amp` (IQR) and zero `bias_correction`. `hierarchical_detrend` throws both away (`var_amp` at L1788 is never used), and `chunk_noise` and `time` are unused. The layer is effectively the identity (03-15).
  - `docs/HIERARCHICAL-DETRENDING.md:L119` still describes Layer 3 as a per-segment global model.
- **L1286–L1359 — `layer1_informed(flux, expected_flux, bias_correction, time, valid, seg, transit_flags=None, window_size=361, n_iter=5, cval=5.0, asymmetry=2.0, asymmetry_per_point=None) -> (detrended, trend, unc)`.**
  - Runs Layer 1 on `flux − expected`, then zeroes the local correction at flagged cadences.
  - Sets `trend = expected + local − bias` and `detrended = flux/trend` where trend > 0 and is finite and valid.
  - `unc` comes from the residual Layer 1, **in flux units** (03-5).
- **L1362–L1413 — `_per_star_sigma_calibration`.** The "Phase 2" per-star calibration.
  - For each star with at least 100 eligible points (valid ∧ finite ∧ not flagged), it sets k = 1.4826·MAD(detrended) / median(unc) and multiplies that star's `unc` by k.
  - Stars with k ≤ 0, k > 100, or a non-finite k are skipped.
  - Because MAD(detrended) is dimensionless, the output units change to relative flux. Skipped stars stay in flux units and uncalibrated (03-5).
  - It runs as a Python loop over B.
- **L1416–L1467 — `_autocorr_ar1_whiten` (Tier 4b-A, negative).**
  - Estimates the lag-1 ρ per star, clamped to ±0.95.
  - Where |ρ| > threshold it sets `res − ρ·res[i−1]`, pairing only valid neighbours. Pairs across segments are not blocked.
  - The docstring claims transits are preserved, but box depth is attenuated by (1−ρ). `trend` and `uncertainty` are not updated (03-12).
- **L1470–L1529 — `_autocorr_savgol_whiten` (Tier 4b-B, negative).**
  - A per-star CPU numpy/scipy loop. It returns the input unchanged if scipy is missing.
  - Where |ρ| exceeds the threshold, it subtracts `savgol(res)`, with invalid points filled by 0 and the filter run across gaps. The default window is W//4, which is 117 samples ≈ 3.9 h at 2-min. That is comparable to transit durations, contradicting the comment at L1516–L1520. The comment specifically claims the window is ">> transit duration on Kepler LC", but there it is `max(5, 33//4) | 1` = 9 samples ≈ 4.4 h, which is no better (verifier addition).
- **L1532–L1598 — `_compute_duration_based_asymmetry` (Tier 4a-B, negative).**
  - Sets `below = flux < trend_l1`.
  - Run lengths come from a pure-Python `while` loop per star, after copying to the host. The `ids[j]==ids[i]` test is redundant, and the loop ignores `segment_id` even though the docstring says "within each segment". `import numpy` sits inside the loop.
  - Short runs get `asymmetry_short`, long runs get `asymmetry_long`.
- **L1601–L1669 — `_refine_uncertainty_with_flags` (Tier 4c-2).**
  - Computes `res = flux − trend`, which is a fixed per-point value, then unfolds [B,L,W] windows.
  - At every position whose window contains a flag, it recomputes the upper-RMS over un-flagged, same-segment positive residuals. With fewer than 3 such residuals it keeps the old σ.
  - Memory is O(B·L·W), although the residual is fixed per point, so prefix sums would work (03-9).
- **L1676–L1953 — `hierarchical_detrend(...)`, the public entry point.**
  - L1676–L1744, signature and docstring. Nine experimental keyword arguments (L1688–L1696) are undocumented in Args, and the `return_correlation` text still says "off-diagonal" (03-16).
  - L1747–L1753, cadence auto-detection: the median over stars of the per-star masked median of Δt, floored at 0.1 min. It crashes if any star is NaN (03-18).
  - L1755–L1758, `W = max(3, round(0.65 d / cadence)) | 1`. That gives 469 at 2-min, 33 at 29.4-min, 95 at 10-min, and 2809 at 20-s. In the last case the kernel is skipped and the Python loop runs (03-19).
  - L1761, chunk parameters are computed only for the `CorrelationStructure`.
  - L1764–L1767, Layer 1 with the hierarchical_detrend default **cval=3.0**.
  - L1776–L1778, rotation. `flux_derot` (L1777) is never used (03-15).
  - L1781–L1793, Layer 2 on the de-rotated trend, then Layer 3, then the sinusoid is added back.
  - L1795–L1817, Tier 4a per-point asymmetry. Variant "A"/"flag" uses 1.0 at flagged cadences. Variant "B"/"duration" uses the run-length rule with threshold `max(3, W//10)`. Other strings are ignored silently (03-17).
  - L1819–L1825, the informed pass.
  - L1827–L1851, the cascade gate: the median |det−1| over **all stars pooled** must be below 0.005, and W ≥ 100 (03-2).
  - L1853–L1897, the cascade itself: pass 2 re-runs L1 → 3a → 2 → 3 → informed on `flux − trend` **without** `asymmetry_per_point`; then a warm-start Layer 1 on the residuals whose correction is zeroed at flags; then `uncertainty = unc_ws`, and `detrended` is recomputed. The rotation period from pass 2 is dropped.
  - L1899–L1909, the Tier 4c σ refinement runs when any flag is set.
  - L1911–L1925, Tier 4b whitening. It changes `detrended` only.
  - L1927–L1934, the optional per-star σ.
  - L1936–L1953, the `CorrelationStructure`, with `sigma_calibration` hard-coded to 1.279 or 1.0 (03-4). It returns 3 or 4 values.
- **L1960–L2112 — `hierarchical_detrend_batch(times, fluxes, cadence_minutes, device="cuda", bucket_width=1000, max_batch=None, window_length_days=0.65, n_iter=5, cval=3.0, asymmetry=2.0, layer2_flag_sigma=3.0) -> list[dict]`** (the annotation says `list[dict]`, but the function actually returns `list[dict | None]`; verifier correction).
  - Stars shorter than 10 points are skipped and come back as `None`.
  - Stars are bucketed by length rounded up to the bucket width, in sub-batches of 100. `torch.cuda.empty_cache()` runs before each sub-batch; the comment attributes this to "silent tensor corruption" on HIP/Windows near the VRAM limit.
  - CPU padding uses float64 time and float32 flux. `valid=True` over the real length, **with no finiteness check**, and `segment_id` is all zeros (03-7).
  - The batch is transferred once. On any exception it retries star by star, and a failing star becomes `None` with no log line.
  - The function exposes none of the shape-aware, autocorr, sigma-mode or correlation options.

**Issues:**

### 03-1 🔴 Layer 2 extrapolates one segment's polynomial across segment boundaries (both PyTorch and kernel paths)
**Verification:** ✅ Verified — re-ran the CPU demo (L=600, 1-day gap at 160, `layer2_supervisor`): exactly **150 spurious flags** at indices 160–309 in segment 1, and a trend error of 0.39–0.63 in segment 1 for a curved segment 0 (0.008 for a gentle linear ramp; the size depends on segment 0's shape). Correction: the **kernel** does not flag other-segment points, because `my_valid=false` makes `new_flag` false (hierarchical_kernel.cu:L399, L565). So the spurious flags happen on the PyTorch path only. The kernel still extrapolates `fitted` into those points (L641). Because no flags are set there, `layer1_informed` does not zero the local correction, which partly repairs the error on the GPU path.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/03-1.py` (CPU, TORCHFLAT_NO_KERNEL=1), plus a reading of hierarchical_kernel.cu L386–L399, L565 and L629–L643. (A) `layer2_supervisor`, L=600 at 2-min, 1-day gap at index 160, labels 0|1: max|poly−trend| is 5.8e-5 in seg 0 and **0.064 at idx 160–309** for a curved seg-0 ramp, with **150 flags at exactly 160–309**. For a linear ramp the error is 0.263 with 0 flags, because flags appear only when the extrapolation overshoots. Seg 1 run alone gives 5.8e-5 and 0 flags. (B) End-to-end `hierarchical_detrend` (σ=300 ppm; seg 0 quadratic, seg 1 sinusoid): the seg-1 trend error is **14,540 ppm at the first 50 cadences and 9,883 ppm at cadences 50–150** after the gap, against 266 and 298 ppm when seg 1 is detrended on its own. From cadence 300 on the two runs agree (~394 ppm). The kernel correction holds: `new_flag = my_valid && …` (L565) and `atomicAdd(out_poly, fitted*blend_w)` for every `in_bounds` point (L641). Addendum: the PyTorch path also runs **on GPU** at 20-s cadence (chunk_len = 920 > 256), so the spurious flags are not CPU-only. `tests/test_hierarchical.py::test_gap_handling` uses constant flux in both segments and cannot catch this. The paper benchmarks pass zero segment IDs and are unaffected. 🔴 is proportionate: the documented segment-label usage gives wrong output. Side note: with perfectly noise-free input every IRLS weight collapses and `_batched_irls` returns zero coefficients (poly fell to 0.50 in the last chunk of a flat single-segment control), so 2e-5 of jitter was added.
- Location: [hierarchical.py:L757](../torchflat/hierarchical.py#L757), [hierarchical.py:L844](../torchflat/hierarchical.py#L844), [hierarchical.py:L906](../torchflat/hierarchical.py#L906); kernel [hierarchical_kernel.cu:L386](../torchflat/csrc/hierarchical_kernel.cu#L386), [hierarchical_kernel.cu:L641](../torchflat/csrc/hierarchical_kernel.cu#L641)
- Evidence: `first_valid_idx = valid_int.argmax(dim=-1, keepdim=True)` / `center_seg = seg_chunks.gather(-1, first_valid_idx)` fixes the segment used for the fit. `poly_final` is then evaluated at all K positions and scatter-added with `bw_template` whatever segment each point belongs to. The flags use `& valid_orig_flat`, which is every valid point, other segments included. The kernel does the same: `if (my_seg != dominant_seg) my_valid = false;`, and then `atomicAdd(&out_poly[out_idx], fitted * blend_w);` runs for every `in_bounds` point.
- Consequence: take a chunk whose first valid point belongs to segment s and whose core continues into segment s+1. The segment-(s+1) core points in that chunk are covered **only** by this chunk, so they get segment s's quadratic extrapolated across the gap. The time normalisation uses segment s's span only, so t_norm can reach tens.
- Reproduction (CPU, `layer2_supervisor`): L=600 at 2-min, a 1-day gap at index 160, and segment 0 is a smooth ramp while segment 1 is flat at 1.01. The result was `max|poly−trend|` = 1.2e-5 in segment 0, **0.1197 in segment-1 indices 160–289**, and 7e-7 beyond 310, with **150 spurious transit flags** in segment 1.
- Downstream: `layer1_informed` zeroes the local correction at flagged points, so `trend = expected` stays wrong there, and the detrended flux is garbage for about one chunk (5 h) after each boundary. If the first segment contributes fewer than 3 distinct times, the fit is also singular (03-23).
- The benchmarks never see this because every H-UMI caller passes `st = torch.zeros(...)`; see Cross-file observations. Any real user who follows the docstring ("segment labels from gap detection") will hit it.
- Fix: give zero blend weight, and no flag, to points outside the chunk's fitted segment. Also make sure every point is covered by a chunk fitted to its own segment. The simplest way is to start chunk boundaries at each segment boundary, i.e. compute the chunk grid per segment. The fallback at L924–L926 (`trend_l1` wherever coverage is 0) already handles points that end up uncovered. Add a regression test with two segments and a gap.

### 03-2 🔴 Cascade gate is one scalar pooled over the whole batch, so each star's output depends on its batch-mates
**Verification:** ✅ Verified — L1839–L1851 flatten `detrended[valid & finite]` across all B stars into one `.median().item()` and a Python `bool`. The batch function passes up to `max_batch=100` stars (L2022–L2023). All six listed benchmarks call `hierarchical_detrend_batch` (grep). Kepler W=33 < 100 always skips the cascade, as stated.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/03-2.py` runs the public `hierarchical_detrend_batch(device="cpu")` at 2-min cadence (W=469) and counts `layer2_supervisor` calls to see whether the cascade ran. For quiet star Q (500 ppm noise, injected 1000 ppm transit), batches `[Q]` and `[Q,Q2,Q3]` both run the cascade and give **bit-identical** output for Q. With `[Q,V1,V2]` (V = 1.5 % noise) the cascade is **OFF**: Q's detrended flux changes by up to 103 ppm (rms 40 ppm), and its recovered depth drops from **1001 to 952 ppm**. The reverse also holds. V1 alone skips the cascade, but batched with three quiet stars it runs it, and max Δdet = 0.42 %. A 2 %-amplitude, 0.45-d rotator skips the cascade alone (det rms 20,427 ppm), but with quiet batch-mates it runs it (det rms **57,130 ppm**, 2.8× worse), which is the very divergence the gate exists to prevent. Minor note: `param_sweep_batched.py` passes `max_batch=200`, so B ≤ 200 there, not ≤ 100. Kepler W=33 (29.4 min) is confirmed. 🔴 is proportionate: batch composition alone changes the science output.
- Location: [hierarchical.py:L1839-L1851](../torchflat/hierarchical.py#L1839)
- Evidence: `det_finite = detrended[valid_mask & torch.isfinite(detrended)]` flattens all B stars. Then `residual_scatter = (det_finite - 1.0).abs().median().item()` and `do_cascade = (residual_scatter < 0.005) and (W >= 100)`.
- Why it matters: the comment says highly variable stars "diverge" in the cascade and must skip it. In `hierarchical_detrend_batch` (B ≤ 100) one pooled median decides for all of them. A variable star batched with quiet stars gets the cascade, and a quiet star batched with variable stars loses its "+2–3 pts" gain. Results from batched runs (`add_hier_to_wotan_comparison.py`, `multi_mission_injection.py`, `known_planet_recovery.py`, `param_sweep_batched.py`, `cval_ab_test.py`, `bias_correction.py`) therefore depend on bucket and batch composition, and can differ from per-star calls for the same star. Kepler is unaffected, because W=33 < 100 always skips the cascade.
- Fix: compute `residual_scatter` per star as a masked median along dim −1. Run the cascade on the whole batch, then use `torch.where(do_cascade[:, None], cascaded, pass1)` to select per star. Also, `|det−1|` mixes the baseline offset (03-3) into the "scatter". Use |det − median(det)| instead.

### 03-3 🟠 H-UMI output has a noise-proportional baseline offset of about −0.6σ, while `bias_correction` is hard-wired to 0 and the docs misstate the bias
**Verification:** ✅ Verified — an independent quadrature matches: +0.654σ location after 5 iterations, a +0.899σ fixed point, and upper-RMS 0.779σ; cval=5 gives +0.408σ. A CPU re-run (seed 0, L=2000, 10-min) gave median(det)−1 = **−578 ppm (−0.58σ) at σ=1000 ppm and −1732 ppm (−0.58σ) at 3000 ppm**, so the offset scales with noise, as claimed. The audit's −0.63σ at 3000 ppm is seed-dependent. `docs/HUMI-NEW-FINDINGS.md:L875-L877` does say "~0.3σ".
- Location: [hierarchical.py:L205-L216](../torchflat/hierarchical.py#L205), [hierarchical.py:L1274-L1277](../torchflat/hierarchical.py#L1274), [hierarchical.py:L349-L360](../torchflat/hierarchical.py#L349)
- Evidence: the note reads "a uniform additive shift to the trend has zero effect on relative transit depth … The `bias_correction` output is therefore always zero". `docs/HUMI-NEW-FINDINGS.md:L875-L877` says "pulls the fit location upward by ~0.3σ".
- Analysis: the Layer-1 scale is `0.6745·upper-RMS` about the median, which is 0.6745σ for Gaussian noise. With cval=3 and asymmetry=2 the bisquare cuts at +2.02σ and −1.01σ. Numerically integrating the 5-iteration weighted mean over a unit Gaussian gives a location of **+0.654σ** (the fixed point is +0.90σ, so 5 iterations have not converged) and an upper-RMS about it of **0.779σ**. The informed pass and the cascade keep this offset: residuals are estimated with the same biased estimator, so the local correction is about 0.
- CPU confirmation (`hierarchical_detrend`, white noise, L=2000, 10-min cadence): median(det)−1 = **−587 ppm (−0.59σ) at σ=1000 ppm and −1894 ppm (−0.63σ) at σ=3000 ppm**.
- Why it matters: the offset is not uniform. It scales with the local σ, which changes with stellar magnitude and in time (scattered light, momentum dumps). A time-varying σ therefore leaves correlated baseline structure in the detrended flux. Any detection statistic that assumes a baseline of 1 or zero-mean residuals is biased (referee R9/R17). The same arithmetic for UMI's defaults (cval=5, asymmetry=2) gives +0.41σ, which matches the magnitude of the −451 ppm offset R9 questions, if the UMI scale definition is the same; batch 02 should confirm.
- Fix: subtract the analytic offset κ(cval, a, n_iter)·σ̂_local. That costs one line, because σ̂ is already computed. Alternatively, rescale detrended by its out-of-transit median per star or segment. Correct the "~0.3σ" in the docs. Report the offset as a function of σ, not as a constant.

### 03-4 🟠 `sigma_calibration = 1.279` is hard-coded, but it is an analytic function of (cval, asymmetry, n_iter)
**Verification:** ✅ Verified — quadrature gives 1/0.779 = 1.284 for (3, 2, 5), 1.172 for cval=5, 1.000 for a=1, 1.210 for n_iter=3 and 1.366 for n_iter=10. Both hard-codes exist (L106, L1942), and `weighted_lrt.py:L77-L83` still uses 2.0. One correction: `cval_ab_test.py`, `param_sweep_batched.py` and `variant_sweep.py` never read `uncertainty` (grep finds nothing), so the "sweeps compare differently calibrated σ" sub-claim is **refuted**. The σ-dependent sweeps are `sigma_asymmetry_sweep.py` and `sigma_constant_sweep.py`. The latter's own docstring says "On real Kepler data the raw ratio is ~0.93, so 1.279 over-corrects", which supports the point that 1.279 is a Gaussian-only constant.
- Location: [hierarchical.py:L106](../torchflat/hierarchical.py#L106), [hierarchical.py:L1942](../torchflat/hierarchical.py#L1942)
- Evidence: `sigma_calibration: float = 1.279    # 1/0.782` and `cs_cal = 1.0 if sigma_calibration_mode == "per_star" else 1.279`.
- Why it matters: the "empirical" 0.782 from `sigma_calibration_test.py` matches the analytic Gaussian value of 0.779 for cval=3, a=2, n_iter=5 (see 03-3). That also explains why it is "consistent across templates". It does not carry over to other settings: with cval=5 and a=2 the upper-RMS ratio is 0.853, so the factor should be 1.172, and a=1 gives 1.0. Every `hierarchical_detrend(cval=..., asymmetry=..., n_iter=...)` call that returns a `CorrelationStructure` gets a wrong calibration, and parameter sweeps (`cval_ab_test.py`, `param_sweep_batched.py`, `variant_sweep.py`) compare σ values calibrated differently.
- Fix: compute κ(cval, a, n_iter) once by 1-D quadrature, in about 10 lines using the loop from 03-3, cache it, and pass it into `CorrelationStructure`. Define the constant in one place; `weighted_lrt.py` still hard-codes 2.0.

### 03-5 🟠 Units of `uncertainty` are undocumented and change with `sigma_calibration_mode`
**Verification:** ✅ Verified — `unc` comes from `layer1_local(flux − expected)` (L1336), so it is in flux units. The per-star path multiplies by `k = 1.4826·MAD(detrended)/median(unc)` (L1404–L1412), so its output is dimensionless. Skipped stars keep their flux units (L1395–L1411). `weighted_lrt.py:L60-L62` quotes the RAW-units note verbatim, and `depth_estimator.py:L139-L152` uses `unc` as-is.
- Location: [hierarchical.py:L1336](../torchflat/hierarchical.py#L1336), [hierarchical.py:L1403-L1412](../torchflat/hierarchical.py#L1403), [hierarchical.py:L1942](../torchflat/hierarchical.py#L1942)
- Evidence: in static mode, `unc` comes from Layer 1 on `flux - expected_flux`, so it is in input-flux units, while `detrended = flux / trend` is dimensionless. `weighted_lrt.py:L60-L62` notes: "`uncertainty` from hierarchical_detrend is in RAW flux units". In per-star mode, `k = sigma_mad / u_med` with `sigma_mad = 1.4826 * MAD(detrended)`, so the output becomes **dimensionless**. Stars with fewer than 100 eligible points or a failed sanity check keep flux units with no calibration, yet `CorrelationStructure.sigma_calibration` is still 1.0.
- Why it matters: `transit_depth_uncertainty` and `depth_estimator` combine σ with depths measured on `detrended`, so the answer is right only if the input flux was normalised to about 1. With raw e⁻/s input, static mode is wrong by a factor equal to the flux level, and per-star mode is silently fine. Mixed-mode comparisons (`phase3_gls_uncertainty_bootstrap.py:L182-L189`) compare different units unless the input was normalised.
- Fix: return `uncertainty / trend` (relative units) in every mode and document it. In per-star mode, apply the static κ to the skipped stars.

### 03-6 🟠 Degenerate-window sentinel of 1.0 is in flux units, and it enters Layer 2 as a weight
**Verification:** ✅ Verified — `sc = 1.0` for degenerate windows in the CPU path (L385), the per-point path (L485) and the kernel (L216), and `w0 = 1/scale²` (L799, kernel L473). The effect is conditional on two things: the input flux is not normalised, **and** a window has fewer than 10 valid same-segment points. With `segment_id = 0` and no masking, that second condition is rare. It is still a latent bug, so medium stands.
- Location: [hierarchical.py:L203](../torchflat/hierarchical.py#L203), [hierarchical.py:L385](../torchflat/hierarchical.py#L385), [hierarchical.py:L799](../torchflat/hierarchical.py#L799); kernel [hierarchical_kernel.cu:L18](../torchflat/csrc/hierarchical_kernel.cu#L18), [hierarchical_kernel.cu:L216](../torchflat/csrc/hierarchical_kernel.cu#L216)
- Evidence: `_LARGE_UNCERTAINTY = 1.0`, and degenerate windows get `sc = 1.0` and `unc = 1.0`. Layer 2 uses `w0 = 1.0 / (scale_flat ** 2)`.
- Why it matters: for normalised flux, 1.0 is 100 %, a truly large value, and the weight is tiny. For raw e⁻/s flux with σ ≈ 50, genuine windows get w0 ≈ 4e-4 and the degenerate ones get **1**, so a window with fewer than 10 valid points dominates the chunk fit. Its "uncertainty" of 1 e⁻/s would also be smaller than the real noise.
- Fix: set the sentinel to NaN or +inf for `unc`, and to 0 for the Layer-2 weight (mask degenerate windows out of w0). Alternatively, normalise flux inside `hierarchical_detrend`.

### 03-7 🟠 `hierarchical_detrend_batch` drops segmentation, does not guard NaNs, and hides the new options
**Verification:** ✅ Verified — the zero segments, the NaN-blind validity and the silent `except: None` are all confirmed (L2043, L2053, L2095–L2096). One correction to the mechanism: `masked_median` does **not** return NaN. It sorts a valid NaN last and returns an upward-nudged finite value; a CPU check on `[1,2,NaN,3,4]` returned 3.0. The NaN comes from `upper_sq = (res²·above).sum()`, where NaN·0 = NaN. The CPU Layer-1 trend is still NaN for **every** window that contains the valid NaN: 11 of 11 positions for W=11 in a CPU check. So the consequence stands.
- Location: [hierarchical.py:L2043](../torchflat/hierarchical.py#L2043), [hierarchical.py:L2053](../torchflat/hierarchical.py#L2053), [hierarchical.py:L2095-L2096](../torchflat/hierarchical.py#L2095)
- Evidence: `seg_batch = torch.zeros(B, pad_length, dtype=torch.int32)`, `valid_batch[j, :n] = True`, and `except Exception: results[idx] = None`.
- Why it matters: every window and chunk spans the TESS mid-sector gap and the Kepler monthly and quarterly gaps (index-based, no segments). A NaN in `fluxes` counts as valid. The kernel mostly ignores it, but the CPU fallback's `masked_median` returns NaN for every window containing it. Per-star failures produce `None` with no log line, and the `-> list[dict]` annotation is wrong. `sigma_calibration_mode`, `return_correlation` and the other options cannot be used in batch mode, so batched results can only use static σ.
- Fix: set `valid = np.isfinite(f) & np.isfinite(t)` and build `segment_id` from Δt > break tolerance (reuse `torchflat.gaps`). Log per-star failures. Forward `**kwargs` to `hierarchical_detrend`.

### 03-8 🟠 CPU rotation gate uses star 0's quantile rank for every star
**Verification:** ✅ Verified — L1173–L1175 use `k25[0]`, `k50[0]` and `k75[0]` for every row, with invalid entries set to +inf. Reach is limited: in `hierarchical_detrend_batch`, lengths inside a bucket differ by less than `bucket_width` (1000), so the inf-rank failure (n_j < 0.75·n_0) only happens in short buckets (pad_length ≲ 4000) or in direct multi-star calls. It is CPU and non-kernel only. It is still a real latent bug.
- Location: [hierarchical.py:L1170-L1175](../torchflat/hierarchical.py#L1170)
- Evidence: `q25 = working.kthvalue(int(k25[0].item()), dim=-1).values`, with the comment "this is approximate but the gate thresholds are conservative enough".
- Why it matters: in a padded batch, any star with fewer valid points than star 0 has `+inf` at rank k75. Its IQR becomes inf, so the gate "amp < 1.2·IQR" always passes. If it has fewer than half of star 0's points, q50 is inf too, `sin_amp_rel` is 0, and rotation is always rejected. This is the path CPU runs and non-kernel GPUs take.
- Fix: use `sorted + gather` per star, as `layer3_global` already does at L1255–L1266 (copy those 6 lines), or `torch.nanquantile` with NaN fill.

### 03-9 🟠 `_refine_uncertainty_with_flags` materialises O(B·L·W) float tensors for a quantity that is a running sum
**Verification:** ✅ Verified — the `unfold` views are free, but `r*r`, `above.to(dtype)` and their product each allocate [B,L,W] floats: 100 × 20 000 × 469 × 4 B = 3.75 GB each, plus about 0.94 GB for each bool mask (`seg_match`, `above`). `res` is fixed per point, so the prefix-sum rewrite is valid.
- Location: [hierarchical.py:L1641-L1660](../torchflat/hierarchical.py#L1641)
- Evidence: `above = (r > 0) & elig_win & seg_match` and `upper_sq = ((r * r) * above.to(dtype)).sum(dim=-1)` over an `unfold`ed [B,L,W].
- Why it matters: at the batch defaults (B=100, L≈20 000, W=469) each float [B,L,W] temporary is 9.4e8 × 4 B = **3.75 GB**. `r*r`, `above.to(dtype)` and their product plus the bool masks add up to more than 10 GB. The step runs whenever any flag exists, which is nearly always for 100 stars. An OOM there sends the whole sub-batch to the per-star fallback (03-7).
- Fix: `res = flux − trend` is fixed per point and does not depend on the window, so the window sums of `(res>0)·elig` and `(res>0)·elig·res²` are box filters. Use `cumsum` differences, or `conv1d` with a ones kernel, per segment. Resetting at segment boundaries is enough, because a same-segment window is a contiguous slice. That is O(B·L) memory and about 10 lines.

### 03-10 🟠 `transit_depth_uncertainty` builds a dense [k,k] matrix to compute a diagonal sum
**Verification:** ✅ Verified — `correlation_block` builds the int64 `i_grid − j_grid` matrix, `d`, `rho` and `cov`, all [k,k]. The int64 difference alone is 2.9 GB at k = 19 000, so peak memory is worse than the 1.4 GB stated. `depth_uncertainty_bootstrap.py:L149` has the nearest-200 truncation word for word.
- Location: [hierarchical.py:L186-L194](../torchflat/hierarchical.py#L186), [hierarchical.py:L134-L159](../torchflat/hierarchical.py#L134)
- Evidence: `cov = self.correlation_block(uncertainty, all_idx, star=star)` and then `c @ cov @ c`, with `rho = (d == 0)`.
- Why it matters: k = n_in + n_out. A full TESS sector has n_out ≈ 19 000, giving a 19 000² float32 matrix of **1.4 GB**. `benchmarks/hierarchical/depth_uncertainty_bootstrap.py:L149` works around this: "Limit out_idx to nearest 200 to keep correlation_block tractable". That truncation changes the estimator being validated.
- Fix: `σ = s·sqrt((u[in]**2).sum()/n_in**2 + (u[out]**2).sum()/n_out**2)`, one line. Keep `correlation_block` only if a non-diagonal model returns.

### 03-11 🟠 The justification for the diagonal covariance is physically wrong, and the model leaves out correlated trend error
**Verification:** ✅ Verified (the explanation) — `correlation_bootstrap.py:L148-L183` correlates bootstrap realisations of `det_boot`, i.e. detrended values that include white noise, so it measured residual ρ and not trend-estimate ρ. The docstring's "decorrelates … trend estimates" is therefore unsupported. Also, its "lags 1 to 300" does not match the code, which uses lags [1…200]. The *consequence* (analytic σ_depth is optimistic) is theory only and is not demonstrated. Test 3 reports emp/analytic = 0.88–0.95, i.e. the formula is *conservative* on quiet and mid stars; the nearest-200 out-of-transit truncation lets common trend error cancel. The sign also depends on whether in-transit points are rejected from the trend window. If they are not rejected, var(mean residual) ≈ σ²/n_in − σ²/N, which is smaller, not larger. Keep medium for the misleading scientific explanation.
- Location: [hierarchical.py:L45-L53](../torchflat/hierarchical.py#L45), [hierarchical.py:L139-L155](../torchflat/hierarchical.py#L139)
- Evidence: "the four-layer cascade completely decorrelates neighboring points' trend estimates … The iterative bisquare reweighting gives each point a unique weight vector that breaks the linear coupling."
- Why it matters: neighbouring points share 468 of 469 window samples, so their **trend errors** are almost perfectly correlated. The bootstrap measured ρ≈0 for **residuals**, where independent white noise (variance σ²) swamps the trend-error variance (about σ²/N_eff, i.e. under 1 %). The diagonal model is fine for per-point residuals. But the depth variance also has a term ≈ σ²/N_eff,window that does **not** shrink with n_in: for TESS, W=469 against a 3-h transit of about 90 points, that term adds roughly 30 % to the variance. It does shrink as 1/N_transits, because transits more than a window apart are independent. So the analytic σ_depth is optimistic for long transits or few transits. That is consistent with "within 5–12 %" holding only for quiet and mid stars (Test 3).
- Fix: correct the explanation, and add σ_trend²·K(|i−j|<W) as a rank-structured term, or at least a scalar inflation (1 + n_in/N_eff). Validate σ_depth against injections as a function of transit duration.

### 03-12 🟠 Negative-result experimental options (Tier 4a and 4b) stay in the public API, and parts of them are broken
**Verification:** ✅ Verified, with a stronger finding for item 2 and a softer one for item 1. **Variant A is a structural no-op on `trend`.** It sets asymmetry 1.0 only at *flagged* window centres (L1803–L1807). `layer1_informed` then zeroes `local_corr` at exactly those cadences (L1345–L1346). So the only changes to `trend` and `detrended` come from the implementation switch to the torch per-point path, and `unc` at flagged points changes until Tier 4c overwrites it. That explains the "zero effect / bit-identical 66 of 100" result in §9.6 better than "flags are too sparse". Item 1 is overstated: the pass-1 trend, which includes the shape-aware change, seeds pass 2 through `trend_l1_p2 = trend + L1(flux − trend)` (L1860). The option is therefore *diluted*, not fully discarded. Only the final informed pass and the warm start ignore it. The keyword count is **eight** Tier-4a/4b keywords, not six (L1688–L1695). The §9.7 numbers (A: MES 41→19, i.e. −54 %; B: −12 detections) are confirmed in the doc.
- Location: [hierarchical.py:L1688-L1695](../torchflat/hierarchical.py#L1688), [hierarchical.py:L1801-L1825](../torchflat/hierarchical.py#L1801), [hierarchical.py:L1875-L1879](../torchflat/hierarchical.py#L1875), [hierarchical.py:L1911-L1925](../torchflat/hierarchical.py#L1911), [hierarchical.py:L1416-L1598](../torchflat/hierarchical.py#L1416)
- Evidence: HUMI-NEW-FINDINGS §9.6 ("Shape-aware … (NEGATIVE)") and §9.7 ("Autocorrelation penalty … (NEGATIVE)", with A_whiten at MES −54 % and B at MES −12) keep "Plumbing preserved" for future experiments. Four concrete defects:
  1. **`shape_aware` is silently discarded whenever the cascade runs.** Cascade pass 2 calls `layer1_informed(... asymmetry=asymmetry)` with no `asymmetry_per_point`, and so does the warm start. For TESS 2-min quiet stars the option therefore has almost no effect. The only validation (`shape_aware_validation.py`, 29.4-min Kepler, W=33, no cascade) never tested TESS.
  2. **`shape_aware="A"` switches implementation even when nothing is flagged.** A non-None tensor routes Layer 1 to `_layer1_local_torch_per_point_asymmetry` (L263–L267), which uses a lower median and a raw-flux degenerate fallback. The A-versus-baseline comparison therefore mixes the treatment with an implementation change. The "bit-identical on 66/100" claim only holds after rounding.
  3. **AR(1) whitening** attenuates box depths by (1−ρ). The docstring claims "Preserves transit signal", which the findings doc itself refutes. It also leaves `trend` and `uncertainty` unchanged, so the invariant `detrended == flux/trend` breaks, and σ is no longer the σ of the returned series.
  4. **Duration asymmetry** uses a pure-Python per-star O(L) loop with a host copy, ignores segments despite the docstring, and counts run lengths in samples rather than time.
- Fix (ponytail): delete `_autocorr_ar1_whiten`, `_autocorr_savgol_whiten`, `_compute_duration_based_asymmetry`, the eight `shape_aware*`/`autocorr*` keyword arguments (corrected from "six"), and the `asymmetry_per_point` plumbing: about 300 lines, plus the matching benchmarks in batch 11. The benchmarks and the git history keep the negative results. If per-point asymmetry is kept, thread it through the cascade and warm start as well.

### 03-13 🟡 The three Layer-1 implementations are not "identical"
**Verification:** ✅ Verified — the median conventions differ: `_utils.masked_median` averages the two middle values, the per-point path takes `floor((n−1)/2)` (the lower middle), and the kernel's bisection with `below <= target`, `target = n/2`, converges to order statistic n/2, the upper middle. The `unc` sentinels also differ: the CPU path returns `sqrt(0/1) = 0`, the kernel returns 1.0. The degenerate fallbacks differ as described. The test tolerance at `tests/test_hierarchical_kernel.py:L112` is a 100 ppm median.
- Location: [hierarchical.py:L240-L242](../torchflat/hierarchical.py#L240), [hierarchical.py:L342](../torchflat/hierarchical.py#L342), [hierarchical.py:L376-L382](../torchflat/hierarchical.py#L376), [hierarchical.py:L446-L448](../torchflat/hierarchical.py#L446); kernel [hierarchical_kernel.cu:L225-L240](../torchflat/csrc/hierarchical_kernel.cu#L225), [hierarchical_kernel.cu:L298-L302](../torchflat/csrc/hierarchical_kernel.cu#L298)
- Evidence: the docstring says "Two paths (identical algorithm, identical results)". The differences:
  - The starting median differs for even n: the CPU path averages the two middle values, the per-point path takes the lower middle (`floor((n-1)/2)`), and the kernel converges to the upper middle (`target = n/2`). The kernel comment claims it "converges to a value between them", which is wrong.
  - With no residual above the location, the CPU path returns `unc = sqrt(0/1) = 0` and the kernel returns 1.0.
  - For degenerate windows, the CPU path returns the masked median and the per-point path returns the raw flux.
  - `tests/test_hierarchical_kernel.py:L112` only requires median agreement within 100 ppm.
- Why it matters: a zero σ from the CPU fallback on constant or clipped windows means division by zero in weighted statistics. Results also depend on the device.
- Fix: write one vectorised torch reference (chunked over L) and use it as both the fallback and the parity oracle. Settle on one median convention; the kernel's upper median is fine if documented. Return the same sentinel everywhere.

### 03-14 🟡 Layer-2 "MAD" scales are actually mean absolute deviation / 0.6745, and PyTorch and kernel blending differ
**Verification:** ✅ Verified — the code matches the quotes: L628–L634, L836, and kernel L514–L524 and L551–L553. 0.798/0.6745 = 1.18. The ramps also differ: PyTorch gives [0, 0.1, …, 0.9] and the kernel gives [1/11, …, 10/11] for o=10.
- Location: [hierarchical.py:L628-L634](../torchflat/hierarchical.py#L628), [hierarchical.py:L836](../torchflat/hierarchical.py#L836), [hierarchical.py:L881-L886](../torchflat/hierarchical.py#L881); kernel [hierarchical_kernel.cu:L514-L524](../torchflat/csrc/hierarchical_kernel.cu#L514), [hierarchical_kernel.cu:L632-L637](../torchflat/csrc/hierarchical_kernel.cu#L632)
- Evidence: `# Robust scale: MAD of positive residuals` above `scale = (pos.sum(dim=-1) / n_pos) / 0.6745`, and `noise_per_chunk = (res_init.abs().sum(dim=-1) / n_v) / 0.6745`.
- Why it matters: for Gaussian residuals, mean|x| = 0.798σ, so these give 1.18σ. `flag_sigma=3` is effectively 3.55σ, and the IRLS cval=5 is effectively 5.9σ. The estimator is also not robust, since it is a mean. The PyTorch ramp `linspace(0,1,o+1)[:-1]` starts at weight 0, while the kernel's `(tid+1)/(o+1)` starts at 1/(o+1), so the two paths blend differently.
- Fix: use ·1.2533 (√(π/2)) for a mean-absolute estimate, or rename the constant. Use one ramp formula in both paths.

### 03-15 🟡 Dead code and unused parameters
**Verification:** ✅ Verified — grep shows `_irls_poly_fit` has no callers, `_select_poly_degree` is used only in `tests/test_hierarchical.py:L142-L147`, and neither `flux_derot` nor `var_amp` is read. Caveat: the `CorrelationStructure` fields are read by `tests/test_hierarchical_correlation.py:L65-L69`, `tests/test_depth_estimator.py` and `benchmarks/hierarchical/correlation_mc.py`, so they are metadata, not dead. Keep them, as the Fix's second option says.
- Location: [hierarchical.py:L512-L573](../torchflat/hierarchical.py#L512) (`_irls_poly_fit`, no callers), [hierarchical.py:L503-L509](../torchflat/hierarchical.py#L503) (`_select_poly_degree`, tests only), [hierarchical.py:L1777](../torchflat/hierarchical.py#L1777) (`flux_derot` unused), [hierarchical.py:L1243-L1272](../torchflat/hierarchical.py#L1243) (the full sort for `variability_amp`, which the caller discards as `var_amp`), [hierarchical.py:L494-L500](../torchflat/hierarchical.py#L494) (`L` unused, and the docstring promises `poly_degree`), [hierarchical.py:L101-L105](../torchflat/hierarchical.py#L101) (the `window_size`, `chunk_size`, `chunk_overlap`, `cadence_days` and `rotation_period_days` fields and the `star` argument, all unused by the methods)
- Evidence: e.g. `flux_derot = flux - sinusoid` is never read again; `expected_flux, bias_correction, var_amp = layer3_global(...)`, and `var_amp` is never read.
- Why it matters: every `hierarchical_detrend` call pays for a [B,L] sort (twice when the cascade runs) that produces nothing, and readers are misled about what Layer 3 does.
- Fix: delete `_irls_poly_fit` and `flux_derot`. Reduce `layer3_global` to `poly_trend` itself (or inline it). Drop the unused fields, or keep them only as metadata with a comment.

### 03-16 🟡 Stale or contradictory docstrings and comments
**Verification:** ✅ Verified — all eight items match the source at the cited lines. The Args list stops at `return_correlation` (L1728), so exactly nine keywords (L1688–L1696) are undocumented. One more example: L153–L155 also says "within ~2x".
- Location: [hierarchical.py:L257](../torchflat/hierarchical.py#L257), [hierarchical.py:L657](../torchflat/hierarchical.py#L657), [hierarchical.py:L711](../torchflat/hierarchical.py#L711) vs [hierarchical.py:L842](../torchflat/hierarchical.py#L842), [hierarchical.py:L1033](../torchflat/hierarchical.py#L1033), [hierarchical.py:L1102-L1104](../torchflat/hierarchical.py#L1102), [hierarchical.py:L1728-L1732](../torchflat/hierarchical.py#L1728), [hierarchical.py:L80-L83](../torchflat/hierarchical.py#L80) vs [hierarchical.py:L59-L61](../torchflat/hierarchical.py#L59)
- Evidence:
  - "uncertainty: weighted standard error per point": it is actually the predictive upper-RMS.
  - "IRLS polynomial fit per time-based chunk": the chunks are index-based.
  - "Transit flagging uses trend_l1 … not raw flux" vs "Transit flags from raw flux vs current polynomial".
  - `_fit_sinusoid(...) -> torch.Tensor` returns a tuple.
  - "amplitude exceeds half the raw IQR" vs the code's `sin_amp < 1.2 * trend_iqr`.
  - `return_correlation` describes an "off-diagonal noise correlation across the hierarchy's three scales", but the model is diagonal.
  - "~2x calibration accuracy" vs "within 5–12 %".
  - The nine new keyword arguments are missing from Args.
- Fix: update the text; each is a one-line edit.

### 03-17 🟡 String options are not validated
**Verification:** ✅ Verified — the membership and equality tests at L1802, L1808, L1914, L1918 and L1931 have no `else: raise` branch.
- Location: [hierarchical.py:L1802](../torchflat/hierarchical.py#L1802), [hierarchical.py:L1914](../torchflat/hierarchical.py#L1914), [hierarchical.py:L1931](../torchflat/hierarchical.py#L1931)
- Evidence: `if shape_aware in ("A", "flag") …`, `if autocorr_whiten in ("A", "ar1") …`, and `if sigma_calibration_mode == "per_star":`. Any other value, such as `"per-star"`, `"a"` or `"PER_STAR"`, silently selects the default.
- Fix: `if sigma_calibration_mode not in ("static", "per_star"): raise ValueError(...)`. Deleting the Tier 4 options (03-12) removes the other two.

### 03-18 🟡 Cadence auto-detection crashes when any star lacks consecutive valid pairs
**Verification:** ✅ Verified — checked on CPU: `torch.tensor([1,nan,2]).median()` returns `nan`, while `nanmedian` returns 1.0, and Python's `max(nan, 0.1)` returns `nan`. `masked_median` returns NaN when `n_valid == 0` (`_utils.py`). The batch path always passes `cadence_minutes`, so only direct calls can hit this.
- Location: [hierarchical.py:L1748-L1753](../torchflat/hierarchical.py#L1748)
- Evidence: `masked_median(dt, dt_valid)` returns NaN for such a star, `median_cad.median()` then propagates NaN, and `max(nan, 0.1)` returns `nan`. `round(window_length_days / nan)` raises `ValueError: cannot convert float NaN to integer`.
- Fix: use `torch.nanmedian`, and raise a clear error when every star is NaN.

### 03-19 🟠 Performance cliff: W > 512 drops to a per-position Python loop, although the kernel buffer supports W ≤ 1025
**Verification:** ✅ Verified — the gate is at L274 and the host check at kernel L1045. `L1_SHM_MAX = 1152 = 128 + 2·512` at kernel L115, and the shared arrays are about 10 KB, so W ≤ 1025 fits. Correction: the 2-min threshold is `window_length_days ≳ 0.711` (0.711·720 = 511.9 → 512 → |1 = 513), not 0.72. Also, raising the gate to 1025 does not help 20-s data (W=2809), which is why the vectorised-fallback half of the Fix matters.
- Location: [hierarchical.py:L274-L275](../torchflat/hierarchical.py#L274), [hierarchical.py:L327](../torchflat/hierarchical.py#L327); kernel [hierarchical_kernel.cu:L16](../torchflat/csrc/hierarchical_kernel.cu#L16), [hierarchical_kernel.cu:L115](../torchflat/csrc/hierarchical_kernel.cu#L115)
- Evidence: `elif W > 512: _why_no_kernel = f"W={W} > 512"` then `for i in range(L):`. The kernel has `L1_SHM_MAX = 1152;   // max shared region = BLOCK + 2*half_w … 128 + 2*512`, i.e. room for half_w = 512 (W = 1025).
- Why it matters: TESS 20-s data (W=2809), or any `window_length_days ≳ 0.711` at 2-min (corrected from 0.72), runs about 20 000 Python iterations × 5 Layer-1 calls per star, even on a GPU. The only notice is a single warning.
- Fix: raise `MAX_LOCAL_SIZE` and the Python gate to 1025. Replace `_layer1_local_cpu` with the existing vectorised `_layer1_local_torch_per_point_asymmetry` (pass `torch.full_like(flux, asymmetry)`), processed in L-chunks to bound memory. That deletes about 90 lines.

**Improvements:**
- Delete the Tier 4a/4b experiments and dead helpers (03-12, 03-15). About 400 of 2112 lines go, with no behaviour change on default settings.
- Replace the four hand-rolled masked-quantile blocks (L441–L447, L1161–L1178, L1254–L1266, and `_utils.masked_median`) with one helper.
- Make Layer 2 segment-aware by building the chunk grid per segment (03-1), and pass real segment ids from `torchflat.gaps` in `hierarchical_detrend_batch` (03-7).
- Derive κ(cval, a, n_iter) and the baseline offset analytically and apply both (03-3, 03-4). This would remove `sigma_calibration_test.py`'s role as the source of a magic constant.
- Return σ in relative units, i.e. `unc/trend` (03-5).
- Methodology: Layer 2 flags come from dips in the smooth **Layer-1 trend**, not in the flux. A deep transit is rejected by the Layer-1 bisquare, so it barely dents `trend_l1` and is rarely flagged; the §9.6 finding that "Layer 2's flags are conservative" follows from this design. Consider flagging on `flux − poly` against the Layer-1 σ.
- Allow `n_iter` to converge: the 5-iteration location of +0.654σ is still moving toward the +0.90σ fixed point, so results depend on `n_iter`. Alternatively, document that the estimator is deliberately truncated.

**Paper / referee relevance:**
- **R9/R17 (baseline offset and detection statistics).** The asymmetric bisquare places the trend about 0.65σ above the true continuum (H-UMI defaults). Integration gives +0.41σ for UMI's cval=5 if the scale definition matches. The resulting detrended baseline offset is **proportional to the per-point noise**, not constant: measured −587 ppm at σ=1000 ppm and −1894 ppm at 3000 ppm (03-3). The referee's "constant −451 ppm" is therefore magnitude-dependent across a sample, and it varies in time wherever σ does. That is the effect on zero-mean detection statistics R17 asks about. Report the offset as κ·σ and correct for it.
- **R11/R18 (larger depth error for shallow transits).** Downward rejection starts at cval·0.6745/asymmetry ≈ 1.0σ (H-UMI) or 1.7σ (UMI) per point. Transits shallower than about 1σ per point are only partly down-weighted and pull the trend down, so the fractional depth error rises as depth/σ falls. That is a noise, and hence magnitude, effect, as R11 suspects.
- **R3 (timescale).** The H-UMI window defaults to 0.65 d (15.6 h full width, `window_length_days`). The docs still say 0.5 d (HUMI-NEW-FINDINGS L275). Layer-2 chunks are 5 h (TESS 2-min) or 7.35 h (Kepler), and a transit longer than a chunk makes the chunk polynomial follow the dip, so it cannot be flagged. H-UMI's transit protection is therefore limited to transits shorter than about 5–7 h.
- **R7 (and R2).** Every σ-dependent quantity (offset, σ calibration, depth bias) should be stratified by magnitude, because the offset scales with σ. (Verifier correction: this was labelled R6, but R6 is about the wording "light curves" vs "stars" and the duration of the 1000-ppm metric. The magnitude-stratification request is R7, and R2 asks for injections spanning magnitude.)
- The revision plan keeps the paper UMI-only. Given 03-1 and 03-2, no H-UMI numbers should go into the revision without re-running after the fixes.

---

## `torchflat/csrc/hierarchical_kernel.cu` — 1084 lines — untracked

**Role:** The fused GPU kernels behind H-UMI. `hierarchical_layer1_kernel` handles per-point Layer 1. `layer2_fused_kernel` runs chunk IRLS, frozen-threshold flagging and blended scatter. `layer3a_fused_kernel` runs the LS periodogram, sinusoid fit and gate. Each has a host launcher bound in `hierarchical_ext.cpp`. On NVIDIA it is compiled by `_compile_cuda_hierarchical`; on AMD the loader compiles the separate hipified copy instead (next section).

**Walkthrough:**

- **L1–L11 — header.** Still titled "Layer 1 GPU kernel" and says "3 arrays", but the file now holds three kernels (03-25). It claims compilation "via hipify", which is actually a manual step (03-28).
- **L13–L18 — includes and constants.** `MAX_LOCAL_SIZE=512` (the W limit), `MIN_WINDOW_VALID=10`, `LARGE_UNCERTAINTY=1.0f` (flux units, 03-6).
- **L20–L101 — `swap_vals`, `median_of_3`, `nth_element`, `compute_median`.** Quickselect helpers copied from UMI. **None is called**: Layer 1 uses a counting median (03-25).
- **L103–L116 — Layer-1 design comment and constants.** `L1_BLOCK=128` points per block. `L1_SHM_MAX=1152`, sized for half_w ≤ 512 even though W is limited to 512 (03-19).
- **L118–L307 — `hierarchical_layer1_kernel<scalar_t>`.** Grid is B·⌈L/128⌉ blocks of 128 threads.
  - L133–L144, mapping: star = block / n_blocks_per_star, and `pos = region_start + tid`. Offsets are int64.
  - L146–L169, cooperative load of `[region_start − half_w, region_start + 128 + half_w)` into shared flux, valid and seg arrays. Out-of-range entries become 0, false and −999, then `__syncthreads()`.
  - L171–L193, window count. After an early return when `pos ≥ L` (safe, since no barrier follows), the window is clipped to the load region. The loop counts n (valid ∧ same segment) and tracks vmin and vmax.
  - L195–L219, degenerate window (n < 10). A 40-step value bisection gives the median, or NaN when n=0. Scale and uncertainty are set to 1.0.
  - L221–L240, counting median. 30 bisection steps on the value range with `target = n/2`, which converges to the upper-middle order statistic; the comment at L238–L240 says otherwise (03-13). Cost is about 30·W shared reads per point.
  - L242–L260, scale: 0.6745·upper-RMS, or 1e-10 when nothing lies above. `safe_scale = cval·scale`.
  - L262–L281, `n_iter` asymmetric-bisquare weighted means with a fixed scale. Location updates only when w_sum > 1e-10.
  - L283–L306, predictive σ: the upper-RMS about the final location with no 0.6745, or 1.0 when nothing lies above. Then trend, scale and unc are written.
  - A NaN flux flagged valid is counted in n but ignored by the comparisons, which nudges the median upward.
- **L309–L322 — Layer-2 comment and constants.** The comment says "shared-memory parallel reduction", but the code uses shared atomics. `LAYER2_MAX_K=256`. `LAYER2_POLY_DEG=3` is unused (03-25).
- **L324–L347 — `solve3x3`.** Cramer's rule, falling back to `x=[b0,0,0]` only when det==0 or NaN. That fallback returns the raw sum Σw·y. It is a weighted mean only on the first IRLS iteration, where the weight is the normalised w0. Later iterations use `bisq·w0` without renormalising, so Σw < 1 and the fallback is biased toward 0 (verifier correction). Near-singular systems are not caught (03-23).
- **L349–L644 — `layer2_fused_kernel<scalar_t>`.** One block per (star, chunk), with K = chunk_size + 2·overlap threads.
  - L365–L385, mapping and load. `global_start = chunk·cs − o`. **Time is cast from double to scalar_t at load** (03-21). `star_offset` is an int (overflows only when B·L > 2³¹).
  - L386–L400, dominant segment. `atomicMin` finds the first valid tid, and its segment becomes dominant. Other segments are marked invalid **for fitting only** (03-1).
  - L402–L467, time normalisation. `sh_tsum` (a float atomic) and `sh_nvalid` (an int atomic) give `t_center`. Several shared variables are dead: `sh_tmin`, `sh_tmax`, `sh_tmin2`, `sh_tmax2`, a no-op `atomicAdd(&sh_tmax2, 0)` "just to sync", and `my_t_contrib`. Thread 0 then scans `sh_tarr` serially for min and max to get `t_half_span` (03-25).
  - L469–L482, the Vandermonde row [1, t, t²] and w0 = 1/scale², normalised through a shared atomic sum.
  - L484–L535, IRLS for `n_irls_iter` iterations. Each thread does 12 shared atomicAdds to build XᵀWX and XᵀWy. Thread 0 adds a 1e-10 ridge (a float32 no-op) and solves. Residuals follow, then a scale of mean positive residual / 0.6745 and the asymmetric-bisquare weight.
  - L537–L559, the frozen noise threshold: mean|res|/0.6745 over valid points, written to `out_noise`. **WAR race:** thread 0 zeroes `sh_sum1` and `sh_count` at L544 with no barrier after the other warps read them at L523. Today that only corrupts the dead `weight` of the final iteration (03-22).
  - L561–L626, the flag loop, up to `n_flag_iter=3`. A flag is `trend − fitted < −flag_sigma·noise` among valid points. The loop breaks when nothing changed or nothing is flagged. Refits use `w_clean`, which is w0 with flagged points zeroed and re-normalised, plus inner IRLS. There is no minimum clean-point check; the PyTorch path requires 3.
  - L628–L643, output. Out-of-bounds threads return. The ramp weight is (tid+1)/(o+1) or (K−tid)/(o+1). `atomicAdd` goes into `out_poly` and `out_blend` for **every in-bounds point**, other segments included (03-1). `atomicMax` sets flags.
- **L647–L660 — Layer-3a comment and constants.** `L3_BLOCK=512` (it must be a power of 2 for the tree reduction) and `L3_MAX_FREQ=128`.
- **L662–L910 — `layer3a_fused_kernel<scalar_t>`.** One block per star.
  - L679–L733, phase 1: a strided scan accumulates Σt (double), Σy, Σy² (scalar_t), min, max and n_valid. The min/max reduction (L717–L733) feeds `sh_y_min` and `sh_y_max`, which are **never used** (03-25).
  - L735–L742, a star with fewer than 50 valid points gets zeros and NaN. There is no span check, unlike the CPU path (03-24).
  - L744–L752, statistics: t_mean. IQR is approximated as 1.349·std from the **one-pass float32 variance** E[y²]−E[y]², and median as the mean (03-24).
  - L754–L807, the LS power at n_freq log-spaced periods. Thread 0 builds the grid; it divides by `n_freq − 1`, which fails when n_freq = 1. For each frequency, a strided S/C sum uses the phase from double (t − t_mean), cast to scalar_t for sin and cos, then a shared tree reduction; power = (S² + C²)/nv.
  - L809–L828, peak and SNR. **SNR = peak / mean(power)**, with the comment "mean ≈ median for noise-dominated spectra" (03-20). `sh_best_idx` and `sh_best_power` are unused.
  - L830–L836, a uniform early exit when SNR < threshold.
  - L838–L888, sinusoid fit: thread-local 3×3 accumulators reduced with shared atomics, then Cramer's rule plus ridge; `sin_amp = √(A² + B²)`.
  - L890–L909, the gate: amp/mean > 0.1 %, amp < 1.2·IQR_gauss, and not NaN. The sinusoid is evaluated at valid points, or set to 0, and the period is written (NaN when rejected).
- **L913–L957 — `hierarchical_layer3a_fused_cuda`.** Checks that `trend_l1` is on CUDA and is 2-D. Makes the inputs contiguous. Checks n_freq ≤ 128. Allocates zeros and NaN outputs. Returns early when B=0. Dispatches float and double and launches `<<<B, 512>>>` on the current stream. Time, valid dtype, device and shape are not checked (03-26).
- **L960–L1028 — `hierarchical_layer2_fused_cuda`.** Checks the tensor is CUDA and 2-D. Casts `seg` to int32. Computes K and C = ⌈L/cs⌉ and checks K ≤ 256. Allocates zeroed atomic targets, launches `<<<B·C, K>>>`, and then divides `out_poly` by `clamp_min(blend, 1e-10)` and converts the flags to bool. It returns `(poly, flags, noise)`, and `out_blend` is discarded.
- **L1031–L1084 — `hierarchical_layer1_cuda`.** Checks the tensor is CUDA and 2-D, and that W ≤ 512. Makes inputs contiguous and casts seg to int32. Uses `empty` outputs, which the kernel fully writes because every pos < L writes. Launches `<<<B·⌈L/128⌉, 128>>>`. The L1064–L1065 comment about "padding for alignment" describes nothing the code does.

**Issues:**

The kernel shares defect **03-1**: the Layer-2 extrapolation across segments at L386–L399 and L641–L642. It is recorded above.

### 03-20 🟠 Layer-3a kernel's "SNR" divides by mean power, not median, which caps it at n_freq and makes GPU and CPU gating diverge
**Verification:** ✅ Verified — `sh_snr = best_p / mean_power` (L826), and since all powers are ≥ 0, peak/mean ≤ n_freq. A numpy re-run of the table gives mean-SNR 33.4, 14.4 and 7.2 for P = 2, 5 and 10 d, identical to the audit. At P = 14 d I got 9.8, not 8.1; the value depends on phase. The median-SNR values are the same order (958, 293, 433, 973).
- Location: [hierarchical_kernel.cu:L820-L826](../torchflat/csrc/hierarchical_kernel.cu#L820)
- Evidence: `// For 120 freqs, mean ≈ median for noise-dominated spectra` and `sh_snr = mean_power > 1e-20 ? best_p / mean_power : 0;`. The CPU path uses `median_power = power.median(dim=-1)` ([hierarchical.py:L1022](../torchflat/hierarchical.py#L1022)).
- Why it matters: even for pure noise (exponential power), median = ln 2 · mean. For a real rotator, leakage across the densely spaced log grid dominates the mean, and peak/mean can never exceed n_freq=120. CPU check with the same 120-period grid, a 1 % sinusoid, 19 000 × 2-min points and 100 ppm noise:

  | P (d) | SNR, median (CPU path) | SNR, mean (GPU kernel) |
  |---|---|---|
  | 2 | 967 | 33.4 |
  | 5 | 312 | 14.4 |
  | 10 | 470 | **7.2** |
  | 14 | 278 | **8.1** |

  With threshold 6, long-period (≥ 10 d) rotators with any red noise or gaps drop below the gate on GPU. Rotation is then silently left in Layer 2's input, while the CPU path keeps it. The benchmark results run on GPU, so they reflect the kernel semantics, not the documented design.
- Fix: find the median in thread 0 with a 120-element insertion sort or a partial selection; the quickselect helpers at L40–L101 already exist and are unused. Alternatively, use a standard normalised LS with an FAP threshold on both paths.

### 03-21 🟠 Layer-2 kernel casts float64 time to float32 before centring it
**Verification:** ✅ Verified — L383 casts to `scalar_t`, the Σt at L423 is a float32 atomic, and the ulp arithmetic holds: 2⁻¹² d = 2.4e-4 d for 2048–4096, and 0.25 d for 2²¹–2²². At BTJD/BKJD the effect is only quantisation. Centring reparametrises a full quadratic basis, so the fit itself is unaffected. The catastrophic case needs full-BJD input, which the docstring ("BJD or similar", L1708) invites.
- Location: [hierarchical_kernel.cu:L383](../torchflat/csrc/hierarchical_kernel.cu#L383), [hierarchical_kernel.cu:L423](../torchflat/csrc/hierarchical_kernel.cu#L423), [hierarchical_kernel.cu:L437](../torchflat/csrc/hierarchical_kernel.cu#L437)
- Evidence: `scalar_t my_time  = in_bounds ? static_cast<scalar_t>(time_arr[star_offset + gi]) : 0;`, then `atomicAdd(&sh_tsum, my_t_contrib)` and `t_c = my_time - t_center`. The Python side converts to float64 on purpose (L696, "always float64").
- Why it matters: the float32 ulp at BTJD 2000–4096 is 2.4e-4 d (21 s, about 18 % of a 2-min cadence). That quantisation is harmless for a smooth quadratic. But the float32 atomic sum of about 170 times (~5×10⁵) has a nondeterministic rounding order. At full BJD (~2.46×10⁶) the ulp is **0.25 d**, larger than the 0.24-d chunk span, so every chunk collapses to one or two distinct times: `t_half_span` becomes 1e-10 or a single step, and the fit is garbage. The PyTorch path centres in float64 and is correct.
- Fix: load as `double t = time_arr[...]`, reduce Σt in double (Layer 3a already does this), and cast only `t - t_center` to scalar_t.

### 03-22 🟡 Shared-memory WAR race on `sh_sum1`/`sh_count` after the Layer-2 IRLS loop
**Verification:** ✅ Verified — there is no barrier between the last-iteration read (L523–L524) and the tid-0 reset (L544). `weight` is next written at L588, before any use, and it is never used if the flag loop breaks, so the race is currently harmless. The other shared resets (L570, L583, L612) are all separated from their earlier reads by barriers.
- Location: [hierarchical_kernel.cu:L523](../torchflat/csrc/hierarchical_kernel.cu#L523), [hierarchical_kernel.cu:L544](../torchflat/csrc/hierarchical_kernel.cu#L544)
- Evidence: the final IRLS iteration reads `sh_count` and `sh_sum1` after the barrier at L521. Next, `if (tid == 0) { sh_sum1 = 0; sh_count = 0; }` runs at L544 with no `__syncthreads()` in between, so warp 0 can zero them while other warps are still reading.
- Why it matters: today only the final-iteration `weight` is corrupted, and it is dead (overwritten at L588 before use). Any refactor that uses `weight` after the loop, or that moves the reset, turns this into a silent wrong-fit bug. `compute-sanitizer --tool racecheck` would flag it.
- Fix: add `__syncthreads();` before L544, or use a separate accumulator for the noise threshold.

### 03-23 🟡 Float32 ridge of 1e-10 is a no-op, so near-singular chunk systems give unbounded coefficients
**Verification:** ✅ Verified, with nuance. XᵀWX[0][0] = Σw ≤ 1, and 1 + 1e-10 rounds to 1 in float32. With exactly 2 distinct times, t² = 1 makes two rows identical, so the Cramer det is usually **exactly** 0 and the fallback is taken. That fallback, `x = [b0, 0, 0]`, is Σw·y, but IRLS weights after the first iteration are `bisq·w0` and are **not renormalised**, so the "constant" fallback is biased toward 0 whenever Σw < 1. **The verifier also found a related defect in the other direction:** when a chunk is fitted exactly (noise-free float32), rounding residuals of about 1e-7 exceed the 1e-10 scale floor, so every bisquare weight becomes 0. The 1e-10 ridge then makes the all-zero system solvable, and `solve_ex` returns coefficients of **0** instead of taking the weighted-mean fallback (L603–L608). A CPU check with constant flux 1.01 and L = 450, 600, 750, 900, 1200 or 1500 gave poly = 0 over the last chunk (159 points). It does not happen in float64 or with 1e-5 noise, so it affects synthetic and unit-test inputs, not real light curves.
- Location: [hierarchical_kernel.cu:L333-L336](../torchflat/csrc/hierarchical_kernel.cu#L333), [hierarchical_kernel.cu:L502-L505](../torchflat/csrc/hierarchical_kernel.cu#L502); [hierarchical.py:L599-L601](../torchflat/hierarchical.py#L599)
- Evidence: `sh_XtWX[0][0] += 1e-10;`, whereas `XtWX[0][0] = Σw0 = 1` after normalisation, and 1 + 1e-10 == 1 in float32. `if (det == 0 || det != det)` catches only exact singularity.
- Why it matters: a chunk whose fitted segment has fewer than 3 distinct valid times (see 03-1) gets a det dominated by rounding, and coefficients up to about 1/det. They are blended into overlap neighbours with weight up to o/(o+1). `solve_ex` in the PyTorch path behaves the same way.
- Fix: before solving, fall back to a constant fit whenever the number of valid points is below 3, or when |det| < 1e-6·scale. Use a relative ridge such as `1e-6·trace/3`.

### 03-24 🟡 Layer-3a kernel gate uses approximations the CPU path does not: one-pass float32 variance, Gaussian IQR, and mean as median
**Verification:** ✅ Verified — L747–L752 and the `nv < 50` check (L736) with no span test. Two corrections. First, the accumulated error is larger than stated: 512 float32 atomic adds of about 40-term partial sums give roughly 1e-6 on E[y²], not 1e-7, which strengthens the claim. Second, "with raw e⁻/s input it is worse" is **refuted**: the cancellation error of E[y²] − E[y]² relative to var/mean² does not depend on the flux scale.
- Location: [hierarchical_kernel.cu:L744-L752](../torchflat/csrc/hierarchical_kernel.cu#L744), [hierarchical_kernel.cu:L735-L742](../torchflat/csrc/hierarchical_kernel.cu#L735)
- Evidence: `scalar_t y_var = sh_y_sq_sum / nv - y_mean * y_mean;`, `trend_iqr = y_std * 1.349`, `trend_med = y_mean; // approx`, and a check of only `nv < 50`, with no span requirement.
- Why it matters: for normalised flux with trend variations of about 3×10⁻⁴ (amplitudes near the 0.1 % gate), E[y²]−E[y]² in float32, summed over about 20 000 points, loses most significant digits. The float32 ulp at Σy² ≈ 2×10⁴ is 0.002, so the per-mean error is about 10⁻⁷ against var ≈ 5×10⁻⁸ to 10⁻⁷. The IQR gate becomes noise, and with raw e⁻/s input it is worse. The kernel also lacks the CPU path's `span > 2·period_min` test.
- Fix: accumulate in double, or use two passes (mean first). Match the CPU gate's definitions, or document the GPU gate as the reference.

### 03-25 🟡 Dead code and stale comments in the kernel
**Verification:** ✅ Verified — grep shows `compute_median`, `nth_element` and `median_of_3` referenced only by each other. `LAYER2_POLY_DEG` appears only at L322. `sh_tmin`, `sh_tmax`, `sh_tmin2`, `sh_tmax2`, `sh_y_min`, `sh_y_max`, `sh_best_idx` and `sh_best_power` are written but never read.
- Location: [hierarchical_kernel.cu:L20-L101](../torchflat/csrc/hierarchical_kernel.cu#L20), [hierarchical_kernel.cu:L322](../torchflat/csrc/hierarchical_kernel.cu#L322), [hierarchical_kernel.cu:L417-L447](../torchflat/csrc/hierarchical_kernel.cu#L417), [hierarchical_kernel.cu:L717-L733](../torchflat/csrc/hierarchical_kernel.cu#L717), [hierarchical_kernel.cu:L810-L825](../torchflat/csrc/hierarchical_kernel.cu#L810), [hierarchical_kernel.cu:L1-L8](../torchflat/csrc/hierarchical_kernel.cu#L1)
- Evidence:
  - `compute_median` has no caller, which makes `nth_element`, `median_of_3` and `swap_vals` dead too.
  - `constexpr int LAYER2_POLY_DEG = 3;` is unused.
  - `sh_tmin`, `sh_tmax`, `sh_tmin2` and `sh_tmax2` are initialised but never read, and `atomicAdd(&sh_tmax2, 0); // just to sync` does nothing.
  - The `sh_y_min`/`sh_y_max` reduction (a 512-element serial loop in thread 0) is never used.
  - `sh_best_idx` and `sh_best_power` are unused.
  - The file header says "Layer 1 GPU kernel … Outputs: … (3 arrays)".
- Fix: delete them (about 110 lines). The quickselect helpers could instead serve the median in 03-20.

### 03-26 🟡 Host launchers do not validate the auxiliary tensors
**Verification:** ✅ Verified — only the primary tensor is checked (L925–L926, L977–L978, L1043–L1046). `hierarchical_ext.cpp:L24-L28` binds all three launchers directly and adds no checks. A dtype mismatch in `data_ptr<double>()` does raise a c10 error, but a device or shape mismatch is unchecked.
- Location: [hierarchical_kernel.cu:L1043-L1050](../torchflat/csrc/hierarchical_kernel.cu#L1043), [hierarchical_kernel.cu:L977-L984](../torchflat/csrc/hierarchical_kernel.cu#L977), [hierarchical_kernel.cu:L925-L930](../torchflat/csrc/hierarchical_kernel.cu#L925)
- Evidence: only `flux`/`trend_l1` get `is_cuda()` and `dim()==2` checks. `valid_mask.data_ptr<bool>()`, `time_arr.data_ptr<double>()` and `scale_l1` have no shape, dtype or device checks.
- Why it matters: the bindings are importable directly (`_get_hierarchical_kernel().hierarchical_layer2_fused(...)`). A time tensor on the CPU, a mask of the wrong shape, or a float32 time passed without the Python wrapper's conversions causes out-of-bounds or illegal-address reads (or a `data_ptr<double>` dtype error) instead of a clear message.
- Fix: add `TORCH_CHECK(x.sizes()==t.sizes() && x.device()==t.device() && x.scalar_type()==...)` for each input.

### 03-27 🟡 Float atomics make Layer-2 and Layer-3a results nondeterministic from run to run
**Verification:** ✅ Verified (core) — shared float `atomicAdd`s exist at the cited lines, and `tests/test_determinism.py` only calls `preprocess_track_a`. Correction: the §9.9 citation does not support this issue. The 3.6 % and 5.9 % GPU/CPU differences are in **Layer-1** `scale` and `unc`, and the Layer-1 kernel has no atomics: each thread sums serially. §9.9's "float32 parallel-reduction summation order" attribution is itself wrong. Those differences more likely come from the median convention and sentinel differences in 03-13. Also, `out_poly` receives at most 2 addends per point, and two-term float addition commutes, so that step is deterministic.
- Location: [hierarchical_kernel.cu:L423](../torchflat/csrc/hierarchical_kernel.cu#L423), [hierarchical_kernel.cu:L494-L496](../torchflat/csrc/hierarchical_kernel.cu#L494), [hierarchical_kernel.cu:L713-L716](../torchflat/csrc/hierarchical_kernel.cu#L713), [hierarchical_kernel.cu:L869-L873](../torchflat/csrc/hierarchical_kernel.cu#L869)
- Evidence: `atomicAdd(&sh_XtWX[i][j], weight * X[i] * X[j]);` and similar statements accumulate float sums in whatever order the hardware schedules.
- Why it matters: the same input can give bitwise-different trends, and a flag threshold such as `flag_res < −3·noise` can flip. That hurts exact reproducibility of benchmark JSONs; `tests/test_determinism.py` only exercises `preprocess_track_a`, not H-UMI. HUMI-NEW-FINDINGS §9.9 attributes a 3.6–5.9 % GPU/CPU σ difference to this.
- Fix: use a fixed-order tree reduction in shared memory. The Layer-3a LS loop already has one at L796–L802, so reuse it for XᵀWX.

**Improvements:**
- Layer 1: the 30-step value bisection costs about 30·W shared reads per point. Warm-starting it from the previous thread's median, or a shared sort of the 640-element tile, would be cheaper, but the kernel is already fast, so this is low priority.
- Layer 2: replace the 12 shared atomics per thread per iteration with one warp-shuffle reduction of a 9-float struct; that makes it faster and deterministic (03-27).
- Layer 3a: compute each frequency's S and C once for all 120 frequencies per thread (a register array) instead of 120 full passes over L. That is one read of L instead of 120.
- Put MIN_WINDOW_VALID, LARGE_UNCERTAINTY and the 0.6745 constants in a shared header, or pass them from Python, so the kernel and `hierarchical.py` cannot drift apart.

**Paper / referee relevance:**
- Any H-UMI speed or accuracy numbers produced on the AMD GPU reflect the kernel's mean-based rotation gate and float32 time handling, not the documented CPU algorithm. That matters if H-UMI is ever put in the paper; the revision is UMI-only for now.

---

## `torchflat/csrc/build/hierarchical_kernel_hip.cpp` — 1089 lines — untracked (git-ignored by `build/` rule, `.gitignore:L59`)

**Role:** A hand-hipified copy of `hierarchical_kernel.cu`. `_kernel_loader._get_hierarchical_kernel()` compiles it with ROCm 7.2 `amdclang++` on Windows (`_kernel_loader.py:L299-L302`), together with `hierarchical_ext.cpp`, into `torchflat_hierarchical_ext.pyd`.

**Diff vs `hierarchical_kernel.cu` (the complete diff):**
- **L13–L19 (HIP) vs L13–L14 (.cu).** Adds `#ifdef __HIP_PLATFORM_AMD__` with `#include <c10/hip/HIPCachingAllocator.h>` and `#include <hip/hip_runtime.h>`, and `#else #include <c10/cuda/CUDAStream.h>` `#endif`. That adds 5 lines, which accounts for the 1089 vs 1084 line counts.
- **L949, L1009, L1074 (HIP) vs L944, L1004, L1069 (.cu).** `c10::cuda::getCurrentCUDAStream()` becomes `c10::hip::getCurrentHIPStream()` in all three launchers.
- Nothing else differs: every kernel body, constant and comment matches. The Tier 4c σ change is present in both, at HIP L297–L303 as cited in HUMI-NEW-FINDINGS §9.9. Timestamps: `.cu` 2026-04-24 16:08:46, HIP copy 16:08:56, `.pyd` 16:10:22. The compiled binary therefore postdates both sources and there is no drift as of this audit.
- Every issue in the `.cu` section (03-1 and 03-20 to 03-27) applies unchanged to the HIP build, which is the one that produced all the AMD benchmark results.

**Issues:**

### 03-28 🟠 The HIP source the ROCm loader needs is git-ignored and regenerated by hand
**Verification:** ✅ Verified — `git check-ignore -v` gives `.gitignore:59:build/`, and `git ls-files` lists `umi_kernel_hip.cpp` but not the hierarchical copy. The loader lines L299–L302 and L345–L346 match, and the exception is caught at L308–L314, which returns `None`. The cached-`.pyd` load at L272–L279 has no mtime check. `hierarchical.py`, the `.cu` and `hierarchical_ext.cpp` are all untracked.
- Location: [hierarchical_kernel_hip.cpp:L1](../torchflat/csrc/build/hierarchical_kernel_hip.cpp#L1); loader `_kernel_loader.py:L299-L302`, `_kernel_loader.py:L345-L346`
- Evidence: `git check-ignore -v` reports `.gitignore:59:build/`. The loader does `if not hip_src.exists(): raise RuntimeError(f"Hipified kernel source not found at {hip_src}")`, and the caller catches that and returns `None` (CPU fallback). By contrast, `torchflat/csrc/build/umi_kernel_hip.cpp` **is** tracked (`git ls-files`).
- Why it matters: when H-UMI is committed, a fresh clone on AMD will not have this file. `hierarchical_detrend` then warns once and runs the per-position Python Layer-1 loop (03-19): minutes per TESS star instead of milliseconds. Every edit to the `.cu` also needs a manual re-hipify. The loader loads a cached `.pyd` without checking its age, so a forgotten step silently runs stale kernels.
- Fix: force-add the file (`git add -f`, as was done for UMI). Better, generate it at build time: a two-line `#ifdef` stream macro in the `.cu`, for example `#define TF_STREAM c10::cuda::getCurrentCUDAStream()` / `c10::hip::getCurrentHIPStream()`, lets one source serve both back-ends and removes the copy. Also add an mtime or hash check for the cached `.pyd`.

### 03-29 🟡 The `#else` branch in the HIP file is dead and misleading
**Verification:** ✅ Verified — `diff` shows the guard at HIP L14–L19. The loader always passes `-D__HIP_PLATFORM_AMD__` (`_kernel_loader.py:L365`), and the three launchers call `c10::hip::getCurrentHIPStream()` unconditionally, so the `#else` branch can never compile.
- Location: [hierarchical_kernel_hip.cpp:L14-L19](../torchflat/csrc/build/hierarchical_kernel_hip.cpp#L14), [hierarchical_kernel_hip.cpp:L949](../torchflat/csrc/build/hierarchical_kernel_hip.cpp#L949)
- Evidence: `#else\n#include <c10/cuda/CUDAStream.h>\n#endif`, but the body calls `c10::hip::getCurrentHIPStream()` unconditionally. The file cannot compile for CUDA, so the guard only suggests portability it does not have.
- Fix: drop the guard, or better, adopt the single-source macro from 03-28 and delete this file.

**Improvements:**
- Delete the file after moving to a single source (03-28). Otherwise, add a CI step that runs `diff <(hipify-perl hierarchical_kernel.cu) build/hierarchical_kernel_hip.cpp`.

---

## Cross-file observations

- **Benchmarks never exercise segments or validity masks.** Every H-UMI caller builds `vt = torch.ones(...)` and `st = torch.zeros(...)`: `tls_detection_comparison.py:L129-L130`, `planet_recovery_all_methods.py:L129-L130`, `weighted_lrt.py:L70-L71`, `tier1_stress_tests.py:L134/L148`, and `hierarchical_detrend_batch` itself (L2043). Two consequences:
  - 03-1 was never caught.
  - Every index-based window (Layer 1, W=469 ≈ 15.6 h of samples) and Layer-2 chunk **spans data gaps**: the TESS orbit gap and the Kepler monthly downlinks. A window near a gap mixes cadences a day or more apart, and compressed time makes "W samples" differ from "0.65 d". wotan comparisons use a time window with break tolerance, so the methods are not treated alike near gaps. The UMI benchmarks (batch 06/09) pass zeros the same way.
- **Stale σ-calibration constant in consumers.** `benchmarks/weighted_lrt.py:L77-L83` still uses `SIGMA_CALIBRATION = 2.0` ("See CorrelationStructure.sigma_calibration = 2.0"), the value from before Tier 4c. There is no single exported constant, and 03-4 shows the value should be computed anyway.
- **Inconsistent defaults.** cval is 3.0 in `hierarchical_detrend` and `hierarchical_detrend_batch`, 5.0 in `layer1_local` and `layer1_informed`, hard-coded 5.0 in Layer 2 (both paths), and 5.0 in `umi_detrend`. The window is 0.65 d in the code, but HUMI-NEW-FINDINGS L275 says "H-UMI's 0.5d default", and UMI uses 0.5 d. The docs' location bias is "~0.3σ", against the 0.65σ derived here.
- **The design doc is out of date.** `docs/HIERARCHICAL-DETRENDING.md:L110/L119/L384` describes "time-based chunks" and a per-segment Layer-3 global model. The code has index-based chunks and a Layer 3 that is a clone.
- **Loose parity tests.** The "identical" GPU/CPU claim is enforced only to a median within 100 ppm (`tests/test_hierarchical_kernel.py:L112`), and nothing tests the Layer-3a SNR definition (03-20) or segment boundaries (03-1). Batch 05 should add both.
- **`depth_estimator.py` inherits 03-10 and 03-11.** It calls `correlation_structure.correlation_block` (`depth_estimator.py:L204`) and so builds the same dense [k,k] matrix.
- **CLI/pipeline hook is dangling.** `torchflat/cli.py:L120/L246` offers `--method hierarchical` and sets `kwargs["detrend_method"] = "hierarchical"`, but no function in `torchflat/` accepts `detrend_method` (grep finds only cli.py). Batch 01 should confirm.
- **Kernel cache staleness.** `_kernel_loader` loads `build/torchflat_hierarchical_ext.pyd` whenever the file exists, without comparing it to the `.cu` or HIP source. Combined with the hand-hipified copy (03-28), this is a reproducibility hazard for every kernel-backed number.
- **Unused-output chain.** Layer 2's `chunk_noise` flows into `layer3_global`, which ignores it. Layer 3's `variability_amp` and `bias_correction` (always 0) flow into `hierarchical_detrend`, which ignores or adds zero. Pass 2's `rotation_period` is dropped. All of this can go (03-15).
- **Untracked state.** `hierarchical.py`, `hierarchical_kernel.cu` and `hierarchical_ext.cpp` are untracked, and the HIP copy is ignored. The whole H-UMI implementation behind the April results exists only in this working tree and has no commit history to tie specific results to code versions.

---

## Verification summary

Adversarial pass on 2026-09-22. Every cited line was re-opened in the source. The CPU-only checks were: a re-run of the Layer-2 two-segment demo, Gaussian quadrature of the asymmetric-bisquare estimator, a white-noise run of `hierarchical_detrend` (L=2000, 10-min), a numpy re-run of the LS SNR table, and NaN-handling checks on `masked_median`, `_layer1_local_cpu` and `torch.median`. No GPU code ran and no source file was modified.

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 03-1 | 🔴 High | ✅ Verified | Re-run gives 150 spurious flags and a 0.39–0.63 error in segment 1. Kernel extrapolates but does not flag other-segment points |
| 03-2 | 🔴 High | ✅ Verified | One pooled `.median().item()` over all B stars sets a Python bool for the whole batch |
| 03-3 | 🟠 Medium | ✅ Verified | Quadrature: +0.654σ location. Re-run: −0.58σ at both 1000 and 3000 ppm |
| 03-4 | 🟠 Medium | ✅ Verified | 1.284, 1.172 and 1.000 reproduced. "Sweeps compare σ" sub-claim refuted: those scripts never read `uncertainty` |
| 03-5 | 🟠 Medium | ✅ Verified | Flux units in static mode, dimensionless in per-star mode, skipped stars left mixed |
| 03-6 | 🟠 Medium | ✅ Verified | Needs both un-normalised flux and fewer than 10 valid points in a window |
| 03-7 | 🟠 Medium | ✅ Verified | Mechanism corrected: the NaN comes from the upper-RMS sum, not `masked_median`. Consequence stands |
| 03-8 | 🟠 Medium | ✅ Verified | Reach limited to short buckets or direct multi-star calls on the CPU path |
| 03-9 | 🟠 Medium | ✅ Verified | 3.75 GB per float [B,L,W] temporary at B=100, L=20 k, W=469 |
| 03-10 | 🟠 Medium | ✅ Verified | Peak memory is worse than stated: the int64 [k,k] difference alone is 2.9 GB |
| 03-11 | 🟠 Medium | ✅ Verified | The bootstrap measured residual ρ, not trend ρ. The "optimistic σ_depth" consequence is untested; Test 3 shows the formula is conservative |
| 03-12 | 🟠 Medium | ✅ Verified | Stronger: variant A is a structural no-op on the trend. Item 1 softened to "diluted". Keyword count is 8, not 6 |
| 03-13 | 🟡 Low | ✅ Verified | Averaged, lower and upper medians. `unc` sentinel is 0 on CPU vs 1.0 in the kernel |
| 03-14 | 🟡 Low | ✅ Verified | Mean\|res\|/0.6745 ≈ 1.18σ. Ramps [0…0.9] vs [1/11…10/11] |
| 03-15 | 🟡 Low | ✅ Verified | `CorrelationStructure` fields are read by tests and a benchmark, so they are metadata, not dead |
| 03-16 | 🟡 Low | ✅ Verified | All eight items confirmed |
| 03-17 | 🟡 Low | ✅ Verified | No `else: raise` on any string option |
| 03-18 | 🟡 Low | ✅ Verified | `torch.median` propagates NaN, and `max(nan, 0.1)` returns nan |
| 03-19 | 🟠 Medium | ✅ Verified | Threshold corrected to ≳ 0.711 d, not 0.72 |
| 03-20 | 🟠 Medium | ✅ Verified | Mean-SNR 33.4, 14.4, 7.2 reproduced exactly. P=14 gives 9.8, depending on phase |
| 03-21 | 🟠 Medium | ✅ Verified | Only quantisation at BTJD. Catastrophic only for full-BJD input |
| 03-22 | 🟡 Low | ✅ Verified | No barrier between L523 and L544. The corrupted `weight` is dead today |
| 03-23 | 🟡 Low | ✅ Verified | Nuance on the 2-point case. Verifier adds: fallback bias from un-normalised weights, and zero coefficients for exactly-fitted float32 chunks |
| 03-24 | 🟡 Low | ✅ Verified | Error is larger than stated. The "worse with raw e⁻/s" sub-claim is refuted (scale-invariant) |
| 03-25 | 🟡 Low | ✅ Verified | Every listed symbol is unused (grep) |
| 03-26 | 🟡 Low | ✅ Verified | No checks in the launchers or in `hierarchical_ext.cpp` |
| 03-27 | 🟡 Low | ✅ Verified | Core claim holds. The §9.9 citation is misattributed, since the Layer-1 kernel has no atomics |
| 03-28 | 🟠 Medium | ✅ Verified | `.gitignore:59` rule, and the UMI HIP copy is tracked while this one is not. No `.pyd` mtime check |
| 03-29 | 🟡 Low | ✅ Verified | `-D__HIP_PLATFORM_AMD__` is always passed, and the body is HIP-only |

**Counts:** 29 issues: 🔴 2, 🟠 14, 🟡 13. Verdicts: 29 ✅ verified, 0 ❌ refuted, 0 ⚠️ unclear. There were no severity changes. Sub-claims were corrected in 03-1, 03-4, 03-7, 03-11, 03-12, 03-19, 03-24 and 03-27.

**Walkthrough spot-checks** (all matched the source unless noted):
- `hierarchical.py`: the W values (469, 33, 95, 2809), the chunk parameters (150, 15 and 900 points; overlap 10 or 5), the defaults for `layer1_local` (cval 5.0), `hierarchical_detrend` (cval 3.0) and the batch function (bucket 1000, max_batch 100), the dead crop at L745–L755 (C_actual == C whenever o < cs), and sinc(0.65π) = 0.44 were all correct. The batch return annotation is `list[dict]`, not `list[dict|None]`; this is now fixed above. The savgol window on Kepler LC is 9 samples (4.4 h); added above.
- `hierarchical_kernel.cu`: `L1_SHM_MAX = 1152` (L115), the counting median converging to the upper middle (L225–L235), the SNR as peak/mean (L822–L826), and the `<<<B·C, K>>>`, `<<<B, 512>>>` and `<<<B·⌈L/128⌉, 128>>>` launch shapes were all correct. `sh_nvalid` is an int atomic, not a float atomic, and the `solve3x3` fallback is a weighted mean only on the first IRLS iteration; both are fixed above.
- `hierarchical_kernel_hip.cpp`: `diff` confirms exactly 5 inserted header lines and 3 stream substitutions (L949, L1009, L1074), and the mtimes are 16:08:46, 16:08:56 and 16:10:22.

**Coverage:** every function and class in `hierarchical.py` (22 top-level defs plus 2 methods) and every device function, kernel and launcher in the `.cu` (4 helpers, `solve3x3`, 3 kernels, 3 launchers) appears in its walkthrough. The HIP copy is covered as a complete diff against the `.cu`. Nothing was missing.

**New findings from the verifier** (recorded in the notes above):
1. **Variant A is a no-op by construction.** Tier-4a variant "A" (flag) cannot change `trend` except through the implementation switch, because its asymmetry change applies only at centres whose local correction `layer1_informed` zeroes (03-12).
2. **Exactly-fitted float32 chunks return zero coefficients.** When every bisquare weight is 0, `_batched_irls` solves the 1e-10-ridge system to coeffs = 0, i.e. poly = 0, instead of taking the weighted-mean fallback. The kernel does the same by the same arithmetic: det = 1e-30 ≠ 0 and b = 0, though this was not run on GPU. Reproduced on CPU with noise-free constant flux (03-23).
3. **The Cramer fallback is biased low after the first iteration.** `x[0] = Σw·y` is a mean only on IRLS iteration 1. After that the weights are un-normalised `bisq·w0` (03-23 and the kernel walkthrough).
4. **HUMI-NEW-FINDINGS §9.9 misattributes the GPU/CPU σ differences.** It blames "parallel-reduction summation order" for the 3.6–5.9 % Layer-1 differences, but the Layer-1 kernel has no reductions. The median-convention and sentinel differences in 03-13 are the likely cause (03-27).

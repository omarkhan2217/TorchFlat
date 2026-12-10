# 18 — Independent recheck of the 70 High-severity issues

> **For:** Omar. A second pass over every 🔴 High issue in batches 01–17, run on 2026-09-23.
> **Result:** 53 reproduced, 15 partly reproduced, 1 confirmed by reading only, 1 not reproduced. 13 of the 70 look Medium rather than High.
> **Scope of changes:** this file, plus short "(2nd pass: …)" notes in [00-OVERVIEW.md](00-OVERVIEW.md). The per-issue evidence was already added under each issue heading in the batch files, as an **Independent recheck (2nd pass)** paragraph.

## 1. Why a second pass

The first verification pass confirmed 569 of 570 issues and only partly refuted one ([01-3][01]). A rate that high could mean the audit is accurate. It could also mean the verifiers read the code the same way the auditors did. The 70 High issues carry the overview's strongest statements, so each one was re-checked independently. Wherever possible, the recheck ran code instead of reading it.

**Verdicts:**
- **Reproduced:** a scratch script ran the failing path, or recomputed the number, and got the claimed behaviour. Small numeric refinements that leave the claim standing still count as reproduced.
- **Partially:** the core mechanism holds, but a sub-claim, a number or the stated scope does not.
- **Confirmed by reading:** the claim could not be executed (here it needs an AMD GPU other than gfx1200), so it was checked against the source and the built binaries only.
- **Not reproduced:** the core of the claim was tested and failed.
- **Severity proportionate?** is judged against the audit legend. High means wrong results, a crash, data loss or an invalid science claim. Medium means a latent bug, fragility, something misleading, or a reproducibility hazard.

**How it was run:**
- Scratch scripts, logs and outputs are in [`_recheck/`](_recheck/), named after the issue ID (for example `_recheck/01-7.py`). There are 137 files.
- **CPU only.** The runs used `.venv312` with torch 2.4.1+cpu, and set `TORCHFLAT_NO_KERNEL=1` wherever a UMI or H-UMI kernel could be involved. 16-5 used TLS 1.32.
- **Real inputs:**
  - local TESS S1 SPOC files (the S6/S7/S12 files are gone, see [06-1][06]);
  - the Kepler Q5/Q7/Q10/Q16/Q17 and K2 C5 files in `data/`;
  - the cached light curves under `benchmarks/results/`.

  Where a script needed S6, the recheck used S1 grids, stored per-star parameters or a synthetic mirror of the script. The Method column says which.
- **Canonical results were protected.** Scripts that write results were redirected into `_recheck/`. For 10-12, 12-2, 14-1, 14-13 and 14-28, the canonical result files were hashed, or their mtimes checked, before and after, and they were unchanged.
- **Process note.** While the 14-1 recheck paragraph was being inserted, a sed mistake briefly corrupted 114 lines of [14-hier-benchmarks-3.md][14]. `_recheck/_repair_apply.py` repaired it, and `_recheck/_repair_verify.py` confirmed that all 542 non-empty original lines match copies captured verbatim earlier.

## 2. Tally

| Verdict | Issues | Severity proportionate | Suggest Medium instead |
|---|---:|---:|---:|
| Reproduced | 53 | 47 | 6 |
| Partially | 15 | 9 | 6 |
| Confirmed by reading | 1 | 1 | 0 |
| Not reproduced | 1 | 0 | 1 |
| **Total** | **70** | **57** | **13** |

- **Core pipeline and CLI:** all 8 High issues in batch 01 hold. Two of them have a narrower scope or corrected numbers (01-13, 01-16).
- **Paper provenance:** the weak verdicts cluster here. 7 of the 15 High issues in batches 06–08 are partial, not reproduced or over-rated. The missing saved data is real, but the numbers themselves were not shown to be wrong.
- **Test and CI:** all 3 High issues in batch 05 reproduce exactly, but they are test failures, not wrong results.
- **If the severity suggestions are adopted,** the totals become 57 High, 317 Medium and 196 Low. [00-OVERVIEW.md](00-OVERVIEW.md) section 9 still shows the first-pass counts.

## 3. All 70 High issues

| ID | Claim (short) | Verdict | Method | Severity proportionate? | Note / correction |
|---|---|---|---|---|---|
| [01-7][01] | `detect_gaps` returns a NaN cadence and one segment on real SPOC files, and ignores `valid_mask` | Reproduced | Ran `01-7.py` and `01-7_impact.py`: 3 S1 and 3 Kepler Q17 FITS through prescan → `detect_gaps`, synthetic tensors, and an `fft_highpass`/UMI impact check | Yes | 815 NaN-TIME rows (the orbit gap) give cadence NaN and 1 segment. Valid-only times give 44 segments. Valid-based segmentation changes 1,490 valid points by >100 ppm (max 2,265 ppm) |
| [01-10][01] | The 25-sample symmetric rolling clip erases transits at long cadence, and short transits at 2 min | Reproduced | Ran `01-10.py` and `01-10_debug.py`: synthetic box transits, and `preprocess_track_a` on Kepler Q17 with an injected transit | Yes | 3-h transits at 5,000 and 10,000 ppm: 0 of 32 in-transit cadences survive, against 30/32 without the clip. 2,000 ppm survives only because the MAD is inflated (01-11) |
| [01-13][01] | `assemble_batch` truncates every real light curve | **Partially** | Ran `01-13.py` (40 S1 stars) and `01-13_other_missions.py` (12 Kepler/K2 files); read the loaders | Yes | Every S1 star loses about 1.5 d (852–992 valid cadences). None of the 12 Kepler Q7/Q10/Q17 and K2 C5 files is truncated. "Every real light curve" should read "every TESS S1 light curve" |
| [01-16][01] | No mean removal before zero-fill and taper, so the DC level rings through the brick-wall filter | **Partially** | Ran `01-16.py` and `01-16_zscore.py`: synthetic stars and real SAP | Yes | The mechanism holds (std 1,665 uncentred vs 19.5 centred), but the Evidence numbers do not reproduce: they are not 455–1,010, and the max z is 6.2–6.6, not 9.5. The taper alone causes it. On SPOC input it is currently hidden behind 01-7/01-17 |
| [01-19][01] | Masked NaN flux becomes NaN trends in the fallback, so CPU and GPU diverge | Reproduced | Ran `01-19.py` on real S1 FITS; read `umi_kernel.cu` L189–L193 | Yes | 12,726 vs 17,149 finite of 17,508. The bug's own loss is 25%; the rest of the "27%" is the W//2 edges, which both paths lose |
| [01-23][01] | `--method hierarchical` always crashes | Reproduced | Ran `01-23.py` (`cli.main`) | Yes | TypeError at pipeline.py:273. `benchmark --method hierarchical` silently runs UMI instead |
| [01-24][01] | The default FITS output crashes | Reproduced | Ran `01-24.py` (`cli.main`, TESS S1 and Kepler Q17) | Yes | ValueError `{19000, 20000}` after the `.npy` files are written. Track A output is never 20,000 long on 400 S1 stars |
| [01-25][01] | "Falling back to CPU" does not change the device | Reproduced | Ran `01-25.py` on torch 2.4.1+cpu | Yes | AssertionError in `compute_max_batch` right after the fallback warning. `benchmark` crashes the same way with no warning |
| [02-1][02] | The fallback turns each masked NaN into W NaN trend values | Reproduced | Ran `02-1.py`: synthetic, 40 real S1 stars, `preprocess_track_a`; read the kernel | Yes | Larger than stated: 26.7% of otherwise-finite valid cadences are lost across 40 stars. Minor: the W > 512 fallback starts at ≳0.711 d, not 0.72 |
| [02-2][02] | The "constant −451 ppm" offset is ≈ −0.41σ, so `UMI_BIAS_PPM` is wrong for most stars | Reproduced | Ran `02-2.py`: white noise, a sinusoid, 40 (and 120) real S1 stars; read `systematic_analysis.json`, the preprint and `cli.py` | Yes | Real stars: median −0.40σ, corr(σ, offset) = −0.98, deciles from −121 to −3,748 ppm. Nuance: Track A windows are median-normalised per star, so the constant part stays only in `trend`/`detrended` and in the `--bias-correct` output |
| [02-11][02] | The HIP build is hard-coded to gfx1200 | Confirmed by reading | Read `_kernel_loader.py`, the HIP wrapper and pyproject; grepped the `.pyd` code-object targets; listed the wheel contents | Yes | The cached `.pyd` files hold only gfx1200; multi-arch builds were tried and dropped. The scope is Windows with pip ROCm only (Linux never builds, 02-12). Which of the three symptoms occurs needs non-gfx1200 hardware |
| [03-1][03] | Layer 2 extrapolates across segment boundaries | Reproduced | Ran `03-1.py`: `layer2_supervisor` and `hierarchical_detrend` on a two-segment curve; read the kernel | Yes | Trend error just after the gap is 14,540 ppm, against 266 ppm with the segments run separately, and spurious flags appear. Side finding: noise-free input collapses the IRLS weights to zero coefficients |
| [03-2][03] | The cascade gate is pooled per batch | Reproduced | Ran `03-2.py`: `hierarchical_detrend_batch` with different batch-mates | Yes | A quiet star's depth goes from 1001.3 to 951.8 ppm when its batch-mates are noisy. A rotator's detrended RMS gets 2.8× worse with quiet batch-mates. Minor: `param_sweep_batched` uses max_batch = 200, not 100 |
| [04-6][04] | The `detect_gaps` tests hide three failures | **Partially** | Ran `04-6.py`: padded rows, `preprocess_track_a/b`, 30 S1 and 5 Kepler files | Yes | All three failures reproduce. But "larger buckets are not affected" is wrong: the condition is raw length ≤ pad_length/2, so a clean 1,000-cadence star in the 2,000 bucket also fails. The NaN-time failure hits every raw SPOC and Kepler file |
| [04-10][04] | No transit-preservation test for `rolling_clip` | Reproduced | Ran `04-10.py`: a `rolling_clip` grid, and `preprocess_track_a` vs clip_sigma = 100 | Yes | At 30-min cadence, 100% of in-transit points are clipped and `windows_256` = 0. With the clip off: 30 windows and 984 of 1,000 ppm recovered. The tests inject only upward spikes |
| [04-13][04] | Truncation is untested | Reproduced | Ran `04-13.py`: synthetic data and 200 S1 files | Yes | 200/200 S1 stars are truncated (852–2,046 valid cadences). Understated: the NaN-TIME rows alone force the truncation |
| [04-15][04] | The `fft_highpass` tests use only zero-mean signals | Reproduced | Ran `04-15.py` | Yes | A 5σ dip reads z = −0.74 with DC input against −4.82 zero-mean. A real star's z std is 100.9 vs 2.67 |
| [04-16][04] | NaN flux at invalid positions poisons the whole FFT | Reproduced | Ran `04-16.py` | Yes | A 10-cadence NaN run gives 100% NaN output. A real star with its NaN-TIME rows dropped gives 99.56% NaN. With raw rows, 04-6 fires first and the output is all zeros |
| [05-16][05] | `batman` is undeclared, so the LD and depth tests fail in CI | Reproduced | Ran `05-16.py`: blocked the batman import, ran pytest, read `Requires-Dist` | **No → Medium** | 9 tests fail without batman (at call time, not collection). It is a packaging/CI break that appears only once the untracked files are committed. No library result is wrong |
| [05-23][05] | `test_transit_flagging` raises a TypeError (stale API) | Reproduced | Ran `05-23.py`: pytest, then the test body without `flux=` | **No → Medium** | Test/CI failure only. **New finding:** without `flux=`, trend_l1-based flagging flags 0 of 60 cadences of a 2-h, 1% dip at W = 361 and 469. That deserves its own issue, and could be High if H-UMI's depth claims rely on flagging |
| [05-34][05] | Three tests fail against the diagonal model | Reproduced | Ran `05-34.py`: pytest plus a direct `correlation_block` evaluation | **No → Medium** | Exactly as claimed (3 failed; diag/unc² = 1.6358). These are stale expectations after a deliberate model change |
| [06-1][06] | The external FITS archive is gone, so no TESS result can be regenerated | Reproduced | Ran `06-1.py`: read-only emulation of the globs and loaders, plus directory listings | Yes | No S6/S7/S12 folders exist. `bench_all_methods` raises IndexError, and two scripts overwrite committed JSONs. The SPOC data can be re-downloaded, but the exact sample definition is lost |
| [06-11][06] | `bootstrap_ci.py` (abstract, Table 1, Fig 1) saves nothing | Reproduced | Ran `06-11.py`: AST scan, plus a grep for saved copies | **No → Medium** | Confirmed, and no saved copy exists anywhere; README L49 is false. But nothing shows 15.8 or 20.5 to be wrong. It is a provenance hazard |
| [06-18][06] | The committed script cannot reproduce the JSON or "802 / 425" | **Partially** | Ran `06-18.py`: recomputed both win rules; `git log -S`, `git show` | **No → Medium** | One sub-claim is wrong: the committed `rerun_planets.py` does compute `welsch_err`; only savgol never had a committed producer. The paper's 425/802 matches the stored data, and the 3-method rule gives a similar 54% UMI share |
| [06-22][06] | The breakdown metric counts intrinsic bias; "40% at 3σ" is unsupported | **Partially** | Ran `06-22.py` and `06-22b.py`: CPU Monte Carlo, a replica of the script, an f = 0 baseline and the shipped `umi_detrend` | **No → Medium** | The metric flaw and the missing committed evidence hold. But "~30%, not 40%" applies only to the obsolete MAD/α 1.5 estimator. Offset-corrected, the shipped upper-RMS α 2 estimator breaks at about 40%. The intrinsic offset is 0.19σ, not 0.17 |
| [06-33][06] | The "held-out" set overlaps the evaluation set | Reproduced | Ran `06-33.py`: both selection loops on 15,889 S1 files, plus an S6 TIC proxy | Yes | Overlap is 499/1,000 on S1 and 522 on the S6 proxy, so about 50–52%, not ~55%/550. The code forces it |
| [06-36][06] | On a fresh build the script reports "UMI wins 0/15" | Reproduced | Ran `06-36.py`: exec'd the script with the committed bindings, a control, and the missing paths | Yes | 0/15 with the committed bindings, 15/15 in the control, and a bare NaN token in the JSON. Caveat: without a successful build, `kern` is None and the script fails loudly |
| [07-1][07] | fig5 counts 949 records and awards all-failed planets to UMI | Reproduced | Ran `07-1.py`: verbatim fig5 loop; viewed the PNG | Yes | 498 Kepler UMI wins shown vs 390 counting valid records only. Refinement: the 55 partial-None records also add wins, so the fix must drop them too |
| [07-2][07] | fig4 Kepler/K2 numbers are hard-coded, unbacked, and contradict `multi_mission.json` | **Partially** | Ran `07-2.py`: AST extraction, a JSON scan, `git grep`, and CPU re-runs on Kepler Q5 and K2 C5 subsets | **No → Medium** | No saved data, confirmed. But the literals reproduce on independent subsets (Q5 0.1%: 3.9/13.7/7.3 vs 4.2/14.6/8.6). `multi_mission.json` is stale and plainly broken, so the "contradiction" carries no weight |
| [07-20][07] | The ARE ≈ 0.95 claim is wrong by about 2× | Reproduced | Ran `07-20.py`: quadrature plus a 4,000-window Monte Carlo | Yes | ARE is 0.437 at α = 2 (Monte Carlo 0.433) and 0.653 at α = 1.5 |
| [07-24][07] | Headline numbers are unsaved, and the only JSON of the run contradicts them | **Partially** | Ran `07-24.py`: parsed the md table and compared it with the 1k JSON, `humi_aggressive.json` and `wotan_vs_hierarchical.json` | **No → Medium** | "Contradicts" is wrong. The 1k JSON is a different statistic (abs. median bias) and is consistent with the table (md ≥ JSON in 24/24 cells). The UMI default and aggressive columns are backed by `humi_aggressive.json`. Only the baseline columns and the 5–200 ppm columns lack data |
| [08-1][08] | The "held-out" set is not held out, and W and c were never tuned | Reproduced | Ran `08-1.py`: rebuilt the S6 list from `fig1_ld_injection.json` and applied the training-selection logic | Yes | 502/1,000 overlap. The α grid ends at 2.0 with the error still falling, so there is no plateau, and no c/W sweep exists. The even-TIC count is exactly 9,825. The practical overfitting effect is probably small |
| [08-2][08] | −451 ppm is neither constant nor uniform | Reproduced | Ran `08-2.py` (quadrature, `umi_detrend`) and `08-2b_tmag.py` (398 S1 files) | Yes | The offset scales with σ (−0.39 to −0.41σ) and changes within one light curve when the noise steps up. It runs from about −172 ppm at T≈8 to about −2,970 ppm at T≈13 |
| [08-3][08] | The efficiency claim contradicts the estimator's definition | Reproduced | Ran `08-3.py`: quadrature plus empirical trend scatter | Yes | ARE 0.437 at α = 2. Minor: with the 5 iterations actually run, the trend-noise ratio is 1.29×, not the 1.38× fixed-point value |
| [08-4][08] | 32 of 48 depth-table cells have no source, and the text contradicts the tables | **Partially** | Ran `08-4.py` (repo scan) and `08-4b_kepler_shallow.py` (CPU re-run on 1,000 Kepler Q5 files) | **No → Medium** | No committed script, confirmed. But the 16 Kepler shallow cells regenerate from the stated protocol, all within 0.5 of the paper except one (470.7 vs 473). Only the 16 TESS cells are untestable (S6 is gone). Contradictions #1 and #2 hold; #3 is weak (the aggressive setting wins at 100 ppm) |
| [08-5][08] | The Kepler 14.6 → 4.2 and K2 numbers have no reproducible source, and the stored JSONs contradict them | **Not reproduced** | Ran `08-5.py`: the stated protocol on the first 1,000 local Kepler Q5 (0.1%) and K2 C5 (0.5%) files | **No → Medium or Low** | Reproduces exactly: Kepler UMI 4.2 vs biweight 14.6, K2 7.8 vs 20.3. `multi_mission.json` is an unlabelled, different run. What remains: hard-coded in `generate_figures.py` with no committed script or JSON, and 4.2 uses α = 2 while the paper recommends α = 3 for Kepler (α = 3 gives 3.4) |
| [09-21][09] | The blind-LRT period and phase grids are far too coarse | Reproduced | Ran `09-21.py`: a vectorised copy reproduces the stored values 10/10, then a fine-grid re-search | Yes | On the fine grid, detections go from 16 to 28 (H-UMI, 90 LCs) and from 4 to 9 (biweight, 40 LCs). Minor: the median T14 is 3.5 h, not 3.2 h |
| [09-28][09] | The weighted-LRT vs MES comparison is set by an arbitrary σ constant | **Partially** | Ran `09-28.py`: the original functions on 45 Q17 rows, C = 2.0/1.279/1.0, 60 null epochs | Yes | Holds for the shared-7.1 counts (LRT 44 vs MES 65 at C = 2; 76 at C = 1.279) and for fig14 panel B. Not for panel A: its 5.343 threshold is a median-ratio rescaling that cancels C. Panel A is still unsupported: a null-matched threshold (~5.73) gives LRT 60 vs MES 65, reversing the "+3" |
| [09-32][09] | H-UMI's 29.4-min cadence breaks the 20 short-cadence Kepler LCs | Reproduced | Ran `09-32.py`: cache scan, recount, CPU `hierarchical_detrend` on TrES-2 | Yes | At 29.4 min: W = 33 and depth 355 ppm, against biweight's 12,603. Auto cadence restores 12,547. These rows explain 11 of the 21-detection deficit. Nuance: the transit is absorbed into the trend; the noise is not inflated |
| [10-1][10] | LombScargle parameters are unpacked in the wrong order | Reproduced | Ran `10-1.py`: the script's functions vs astropy's model, on synthetic data and 40 Q17 curves | Yes | Residual RMS is 2–4e-3, against 6e-6 when unpacked correctly. 34/40 real curves come out worse. The claim appears only in internal docs |
| [10-10][10] | The injected duration comes from a/R★, while the metrics use `duration_h` | Reproduced | Ran `10-10.py`: the script's own functions with an identity detrender | Yes | A perfect detrender already scores 100/18.7/0.6% error at P = 5/10/15 d. The non-monotonic MES and the grazing/eccentric trends come from the metric, not the detrenders |
| [10-12][10] | Inputs are gone, and a re-run overwrites the results with empty ones | Reproduced | Ran `10-12.py`: the real `main()`s with outputs redirected; hashed the real JSONs | **No → Medium** | Every script exits 0 and writes empty summaries. But the harm needs a user-triggered re-run, and SPOC S6–S12 are public on MAST, so it is a latent reproducibility hazard. tier1's default also rewrites `long_period` with a valid Kepler run |
| [10-17][10] | A 3-h window over a 1.61-h transit | **Partially** | Ran `10-17.py`: identity detrender on the S1 grid (S6 is gone), 3-h vs true window | Yes | The ~50% error floor for every method reproduces (51.8% noiseless). Correction: MES is deflated to about 0.69× the true-window value, not inflated by 1.36× |
| [11-7][11] | The per-star σ validation is circular | Reproduced | Ran `11-7.py`: CPU H-UMI on 25 "Q15" (really Q17) KICs, plus a garbage-σ test | Yes | A garbage σ passes just as well (ratio 0.999, spread 1.91%). A held-out check gives 6.3% spread. Internal docs only |
| [11-17][11] | WLS depth is (Rp/R★)² but is scored against `koi_depth` | Reproduced | Ran `11-17.py`: template evaluation, noiseless WLS, and a rescoring against `koi_depth` and `koi_ror²` | Yes | WLS × 1.1988 beats box (15.78% vs 17.47%). Nuance: against `koi_ror²` the WLS median abs. error is 20.3%, so the ranking flip holds only for the observed depth |
| [11-20][11] | Injected duration ≠ window, so the metric rewards depth suppression | Reproduced | Ran `11-20.py`: replayed the stored per-star parameters with a perfect detrender | Yes | A perfect detrender scores a 16.5–16.9% median error, matching the stored rows (Spearman 0.92–0.96). Minor: t14_max at rp = 0.1 is 0.56·P h |
| [12-2][12] | Re-running five scripts overwrites their JSONs with empty results | Reproduced | Ran `12-2.py`: ten scripts with outputs redirected; SHA-256 check | Yes | Five scripts write empty JSONs without error. Latent: `run_all.py` calls none of them. Minor: `calibrate_bias_slope` crashes at L168–L169 |
| [12-10][12] | The merged table mixes two error metrics, and two rows are hard-coded | Reproduced | Ran `12-10.py`: cell mapping, plus both metrics on CPU for about 106 S1 stars | Yes | Welsch at 0.5%: 0.8% per-star vs 0.1% error-of-median (8×). The claimed 3-pt size of the UMI gap is not shown (1 pt on S1) |
| [12-16][12] | Depth bias is framed against the baseline offset, and the validated correction does not exist | Reproduced | Ran `12-16.py`: recomputed the stats; CPU UMI on 14 S1 stars with the `--bias-correct` step | Yes | The additive −451 ppm correction changes the depth bias by exactly 0 ppm. `layer3_global` sets `bias_correction` to zeros |
| [12-29][12] | TEST 2 never measures lags 1–200 and uses i.i.d. resampling | Reproduced | Ran `12-29.py`: the probe/lag mapping for every L, JSON counts, and a synthetic bootstrap | Yes | Recorded lags run only from 163 to 399. The bootstrap gives ρ ≈ 0 even when the true lag-1 value is 0.89 |
| [13-1][13] | The script's stored result contradicts the shipped diagonal covariance | Reproduced | Ran `13-1.py` (with `_fastl1.py` and `_equiv2.py`): re-ran the "flat" scenario | Yes | Trend-error ρ is 0.997 at lag 1, and the depth scatter is 1.62× the shipped uncertainty. Minor: the correlation deficit is 0.99+ at lags 1–5 and 0.51–0.77 at lag 50, and N_eff is about 46, not 469 |
| [13-6][13] | The bootstrap and the analytic formula measure different things; the "0.88–0.95 agreement" is an artefact of the 200-point cap | **Partially** | Ran `13-6.py`: a synthetic mirror of the script's logic (S6 is gone) | Yes | The cap inflates σ_an by 1.49×, and the ratio is 1.12 capped vs 1.66 uncapped. Item 4 of the claim (median vs mean, ×1.25) does not apply to this bootstrap |
| [14-1][14] | The missing input makes the sweep overwrite `param_sweep.json` | Reproduced | Ran `14-1.py`: A as-is on CPU, B with `cuda.synchronize` stubbed | Yes | On a CUDA build it writes an n_stars = 0 JSON; on CPU it asserts first. It prints "Loaded 0 stars", so it is not strictly silent |
| [14-13][14] | `--quick` overwrites the canonical JSONs | Reproduced | Ran `14-13.py`: stubbed subprocess, an AST scan of `out_path`, and an in-process run | Yes | All six children use a constant `out_path`. On CPU a child writes all-None missions, and `run_all` still counts it as a success |
| [14-20][14] | The "calibration" test compares the wrong quantities | Reproduced | Ran `14-20.py`: the script's functions on 4 S1 stars, plus a synthetic curve with a known continuum | Yes | On 71–84% of out-of-transit cadences, trend_inj − trend_ref is exactly 0. Coverage is 100%, and the bisection returns the bracket end. Coverage of the true continuum is 73.6% on the flat case |
| [14-28][14] | Writes `variant_sweep.json` with no stars and swallows every failure | Reproduced | Ran `14-28.py` | Yes | Writes an n_stars = 0 JSON on CPU, with no CUDA needed. With data, all 162 calls fail silently |
| [14-29][14] | The three pipelines add the flux level twice (expected ≈ 2F) | **Partially** | Ran `14-29.py`: the script's pipelines, buggy vs fixed, on synthetic and S1 stars | **No → Medium** | The code defect is confirmed (ratio 2.00–2.09; flagged cadences come out at 0.42–0.50). But the effect is small and goes the other way: depth moves 3–17 ppm *down* on quiet stars (≤ 1.7 pts at 0.1%). Large shifts appear only on stars already off by more than 1,500%. The output is never saved |
| [14-31][14] | Option C (spline) doubles the baseline | Reproduced | Ran `14-31.py` (the 14-29 harness) | **No → Medium** | The defect is as described, but the depth shift is 0–5 ppm on quiet and synthetic stars (≤ 0.5 pt at 0.1%). Exploratory script, output never saved |
| [15-1][15] | "Recovers more planets" is a depth-win count; detection ranks UMI below biweight | Reproduced | Ran `15-1.py`: recounted both JSONs, paired by planet | Yes | 425/802 depth wins; TLS 254 vs 276 of 949. Paired: 29 planets detected only by biweight, 7 only by UMI |
| [15-2][15] | The documented CLI invocations crash or misbehave | Reproduced | Ran `15-2.py`: synthetic SPOC and Kepler FITS through `cli.main` | Yes | Crashes as in 01-24/01-25. `--cval` and `--cutoff-days` do nothing. Kepler bit 128 is kept. 30/30 in-transit points are clipped at 30 min. astropy and matplotlib are undeclared |
| [15-21][15] | The α-table values are invented, the plateau is manufactured, and the bias arithmetic is wrong | Reproduced | Ran `15-21.py`: compared with three asymmetry JSONs and the git history | Yes | No file anywhere holds the α ≠ 2 values. Nuance: at 0.3% the 10k data do plateau; the invented plateau is at 0.05–0.1% |
| [15-22][15] | Efficiency ~95%, −122 ppm, and a breakdown that "matches biweight" | **Partially** | Ran `15-22.py`: Monte Carlo and quadrature, flat-star bias on Kepler Q16, a breakdown Monte Carlo | Yes | Efficiency ≈ 0.43–0.44 is confirmed, and −122 ppm has no source. But −122 ppm is plausible (a fresh −148 to −158 ppm at α = 2), and the breakdown sub-claim holds at α = 2 (30–40% at 3σ, at least as good as biweight) |
| [15-28][15] | The QUICKSTART example crashes, and loses segments once patched | Reproduced | Ran `15-28.py` on real S1 files | Yes | Byte-order ValueError at L47. Once patched, `detect_gaps` gives a NaN cadence and 1 segment, and 14,529 of 18,210 trends are NaN, against 290 with zero-filled flux |
| [16-5][16] | The offset breaks TLS, the doc understates it, and the paper's §4.5 is invalidated | **Partially** | Ran `16-5.py` and `16-5_seeds.py`: TLS 1.32 on synthetic curves, plus null-cache statistics | Yes | Inflation at small offsets, erasure at larger ones, and the cache statistics all reproduce. But "−0.2σ gives SDE 0" does not: in 4 realisations at −0.2σ, SDE was inflated to 18.7–21.2. SDE 0 appears from −0.3σ. The switch is near √duty × depth ≈ 0.21σ |
| [16-6][16] | The SDE-paradox "mechanism proof" rests on the cadence bug | Reproduced | Ran `16-6.py` | Yes | TrES-2 and HAT-P-7 are 0.981-min files. Re-run p1 is 0.99799 at 29.4 min vs 0.98684 with auto cadence |
| [16-7][16] | "+34%" is a median over all 724 runs, and H-UMI's median over detections is lower | **Partially** | Ran `16-7.py`: recomputed from `per_run` | Yes | The core holds. But "lower over detections" is a selection effect: on the 87 planets both methods detect, H-UMI's median is *higher* (52.7 vs 43.9). The fix should be a paired comparison |
| [16-8][16] | "Wins on every axis" omits the negative injection-detection result | Reproduced | Ran `16-8.py` | Yes | The counts reproduce. At a matched false-alarm rate and 0.1% depth: biweight 123, H-UMI 105. Nit: the binomial SE is 2.8–3.5 pp |
| [16-17][16] | The "decorrelation discovery" is an i.i.d.-bootstrap artefact | Reproduced | Ran `16-17.py`: recomputed the stored MC, a current MC, and the bootstrap design | Yes | The current MC gives lag-1 ρ = 0.998 for both H-UMI and biweight; the bootstrap design gives about 0 for both |
| [16-24][16] | Gate G6 does not test calibration | Reproduced | Ran `16-24.py` and `16-24_mc.py` | Yes | G6-style coverage is about 1.0, while coverage of the true trend is 0.41–0.80 at the 68% level |
| [17-25][17] | 24k lines exist in one working tree, and a partial commit crashes `import torchflat` | Reproduced | Ran `17-25.py`: a scratch partial-commit tree imported in a fresh interpreter | Yes | ModuleNotFoundError `torchflat.hierarchical`. The stale editable install in `.venv312` hides it locally, so local tests pass while CI and fresh clones fail. The counts match exactly |

## 4. Changes to the audit's conclusions

### 4.1 What still stands

- **Code correctness.** Every High code defect in the library, CLI and tests reproduces by execution. That covers NaN poisoning, gap detection, truncation on TESS, transit clipping, Track B, the CLI crashes, H-UMI segment extrapolation and the batch gate, and the partial-commit import crash. Two have narrower or corrected details (01-13, 01-16), and one is wider than stated (04-6).
- **Science claims about the estimator.** The σ-proportional offset (02-2, 08-2), ARE ≈ 0.44 (07-20, 08-3), the held-out overlap (06-33, 08-1), the invented α table (15-21) and the Fig 5 error (07-1) all reproduce.
- **H-UMI findings-doc refutations.** 12-29, 13-1, 16-6, 16-17 and 16-24 reproduce. So do the three duration/window metric floors (10-10, 10-17, 11-20).

### 4.2 Thirteen issues look Medium rather than High

| ID | Verdict | Why Medium |
|---|---|---|
| [05-16][05], [05-23][05], [05-34][05] | Reproduced | Test and CI failures that appear only once the untracked April work is committed. No library result is wrong |
| [06-11][06] | Reproduced | The script saves nothing, but no number is shown wrong: a provenance hazard |
| [06-18][06] | Partially | The 425/802 figure matches the stored data, and the committed 3-method rule gives a similar 54% UMI share |
| [06-22][06] | Partially | The breakdown claim is unsupported, not shown false: the shipped estimator reaches about 40% once corrected |
| [07-2][07] | Partially | The hard-coded literals reproduce on independent Kepler and K2 subsets |
| [07-24][07] | Partially | No contradiction: the JSON is a different statistic and is consistent, and the UMI columns are backed |
| [08-4][08] | Partially | The 16 Kepler cells regenerate from the stated protocol; only the TESS half is untestable |
| [08-5][08] | Not reproduced | Both headline numbers regenerate exactly. It is Medium at most (possibly Low) for the missing script and the α = 2 vs α = 3 wording |
| [10-12][10] | Reproduced | Latent: it needs a manual re-run, and the inputs are public on MAST |
| [14-29][14], [14-31][14] | Partially / Reproduced | Real code defects in exploratory scripts whose output is never saved. The effect is 0–17 ppm on quiet stars |

**Net effect:** section 5's items "unbacked or contradicted headline numbers" (Science validity 2) and "the committed script cannot reproduce the committed JSON" (Reproducibility 3) no longer read as High. What remains of them is **missing provenance, not wrong numbers**. Committing a script that saves per-star rows would close most of it, and the CPU re-runs in `_recheck/` (08-4b, 08-5, 07-2) are a working starting point.

### 4.3 Claims narrowed or corrected (partial or not reproduced)

| ID | What changes | Overview edit |
|---|---|---|
| [01-13][01] | Truncation hits every TESS S1 star (40/40 and 200/200), but none of 12 Kepler/K2 files | Notes at "At a glance" (tail truncated) and Correctness 3 |
| [01-16][01] | Mechanism holds; Evidence numbers corrected (std ≈ 1,665; max z 6.2–6.6); currently hidden behind 01-7/01-17 on SPOC input | Note at Correctness 5 |
| [04-6][04] | Wider than stated: the trigger is raw length ≤ pad_length/2, so larger buckets fail too | Note at Correctness 2 |
| [06-18][06] | The committed script does compute Welsch; only savgol has no committed producer | Notes at the "802 planets" row and Reproducibility 3 |
| [06-22][06] | "~30%" applies only to the obsolete MAD/α 1.5 estimator; the shipped α 2 estimator breaks at about 40% | Notes at the "Efficiency / breakdown" row and Science validity 4 |
| [07-2][07], [08-5][08] | The Kepler 4.2/14.6 and K2 7.8/20.3 values regenerate exactly; `multi_mission.json` is stale and carries no weight | Notes at "At a glance", the Kepler and K2 rows, Science validity 2 and item 9 of section 7 |
| [07-24][07] | The "contradicting" JSON is a different statistic and is consistent; the UMI columns are backed | Note at the TESS biweight row |
| [08-4][08] | The 16 Kepler shallow cells regenerate; only the 16 TESS cells cannot be tested | Notes at "At a glance", the Tables 1–2 row and item 9 of section 7 |
| [09-28][09] | The fig14 panel A counts cancel the constant, but its threshold is not null-calibrated; a null-matched threshold reverses the "+3 LRT" | Note at "Flaws in the experiments themselves" |
| [10-17][10] | MES is deflated (~0.69×), not inflated (1.36×) | None needed: the overview does not quote the direction |
| [13-6][13] | The median-vs-mean ×1.25 sub-point does not apply | None needed |
| [14-29][14] | Real defect, but small and downward; this also settles one of the five "needs a GPU" items on CPU | Notes at Correctness 10, the hardware-only list and the caveats |
| [15-22][15] | −122 ppm is unsourced but plausible; the breakdown sub-claim holds at α = 2 | Note at Docs drift (ALGORITHM.md) |
| [16-5][16] | "−0.2σ gives SDE 0" does not reproduce (SDE was inflated at −0.2σ; SDE 0 from −0.3σ). The rest holds | Notes at Science validity 1, the R17 row and the caveats |
| [16-7][16] | Over common detections H-UMI's median is higher (52.7 vs 43.9); the overview's "median over non-detections" is really over all runs | Note at "Headline H-UMI claims refuted" |

### 4.4 Refinements to reproduced issues (verdict and severity unchanged)

- **New issue candidate (05-23).** Without `flux=`, Layer 2's trend_l1-based flagging flags 0 of 60 cadences of a 2-h, 1% dip at both W = 361 and W = 469. If H-UMI's depth preservation depends on that flagging, this is a High issue in its own right. It was logged, not audited further.
- **Side finding (03-1).** With noise-free input every IRLS weight collapses, and `_batched_irls` returns zero coefficients. This may be related to the untraced `test_cpu_constant_flux` failure (zero-noise stars, all-NaN output). That link is not verified.
- **Impact larger than stated:** 02-1 (26.7% of valid TESS cadences lost), 04-13 (the NaN-TIME rows alone force truncation), 04-6 (see above).
- **Small numeric fixes:**
  - 01-19: the bug causes 25% of the loss; the rest is edges.
  - 02-1: the fallback starts at W > 512, i.e. ≳0.711 d.
  - 03-2: max_batch is 200.
  - 06-33: the overlap is about 50–52%, not 55%.
  - 08-1: the even-TIC count is exactly 9,825.
  - 08-3: the 5-iteration ratio is 1.29×.
  - 09-21: the median T14 is 3.5 h.
  - 11-20: t14_max at rp = 0.1 is 0.56·P h.
  - 12-2: the crash line is L168–L169.
  - 13-1: N_eff ≈ 46.
  - 16-8: the SE is 2.8–3.5 pp.
- **Mechanism nuances:**
  - 02-2: Track A windows are median-normalised, so the constant part of the offset is removed there.
  - 09-32: the transit is absorbed into the trend; the noise is not inflated.
  - 11-17: the ranking flip holds for the observed depth, not for `koi_ror²`.
  - 14-1: the overwrite happens on CUDA builds and prints "Loaded 0 stars".
  - 14-20: the trend's total error is comparable to `unc`.
  - 17-25: the crash is hidden locally by the stale editable install.
- **Scope:** 02-11 applies to Windows with pip ROCm only, and its actual symptom still needs non-gfx1200 hardware.

### 4.5 Edits made to 00-OVERVIEW.md

Each edit appends a "(2nd pass: …)" note next to the claim; no first-pass text was deleted. Notes were added at:
- **At a glance:** the issue count, "many paper numbers … contradicted", the 32-cell bullet, the biweight baselines, and the truncated tail.
- **Section 3:** the `test_transit_flagging` bullet (05-23 new finding) and the hardware-only list (14-29).
- **Section 4:** the TESS biweight, Kepler, K2, Tables 1–2, 802-planet and efficiency/breakdown rows; the weighted-LRT bullet; the "+34%" bullet.
- **Section 5:**
  - the verification outcome;
  - Correctness 2, 3, 5 and 10;
  - Science validity 1, 2 and 4;
  - Reproducibility 2 and 3;
  - Maintainability 1.
- **Sections 6–8:** Docs drift (ALGORITHM.md), item 9 of section 7, and the R17 row.
- **Audit coverage & caveats:** the GPU-items count, the 16-5 re-run caveat, and one new line with this tally.

The section 9 index keeps the first-pass severity counts.

## 5. Caveats of this pass

- **CPU only.** 02-11 could not be executed, and no kernel path was run. Kernel-immunity statements (01-19, 02-1, 03-1) were confirmed by reading the `.cu` source.
- **Subsets and proxies.** Several re-runs used subsets (the first 1,000 local Q5 or C5 files for 08-4 and 08-5, 80–400 stars for 07-2) or S1 and synthetic stand-ins for the deleted S6 files (10-17, 11-20, 13-6, 14-20). They test the protocol, not the exact paper sample.
- **Code drift.** No stored JSON records a git SHA, so re-runs on the current code describe the current code. Where a recheck reproduced a stored value closely, the relevant code path has not drifted in a way that matters: 08-5 matches the paper exactly, 09-21 matches 10 of 10 stored values, 09-28 matches to about 1%, and 06-22's replica matches to 1e-4σ.
- **Batch-file annotation.** The recheck agents wrote the 2nd-pass paragraphs in the batch files. This file summarises those results without re-running the scripts.

[01]: 01-core-pipeline.md
[02]: 02-umi-and-kernels.md
[03]: 03-hierarchical-core.md
[04]: 04-tests-core.md
[05]: 05-tests-umi-hierarchical.md
[06]: 06-benchmarks-paper-era.md
[07]: 07-figures-and-results.md
[08]: 08-paper-manuscript.md
[09]: 09-benchmarks-detection.md
[10]: 10-benchmarks-stress-tiers.md
[11]: 11-benchmarks-sigma-ld.md
[12]: 12-hier-benchmarks-1.md
[13]: 13-hier-benchmarks-2.md
[14]: 14-hier-benchmarks-3.md
[15]: 15-docs-core.md
[16]: 16-docs-humi-and-specs.md
[17]: 17-infra-config.md

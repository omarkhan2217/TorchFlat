# 16 — H-UMI docs, validation reports, April specs and plans

> **Scope.** I read every line of the eleven April-2026 planning and reporting documents behind the H-UMI work: `docs/HIERARCHICAL-DETRENDING.md` (design, 6 Apr), `docs/HUMI-NEW-FINDINGS.md` (running findings log, 22–25 Apr), the three reports in `results/hierarchical/` (`PHASE-3-SUMMARY.md` 9 Apr, `wotan_vs_hierarchical.md` 13 Apr, `HUMI-VALIDATION.md` 14 Apr), the Phase-1 accuracy-gap plan (`docs/superpowers/plans/2026-04-25-…`), and the five design specs in `docs/superpowers/specs/` (21–25 Apr). None of these files is under version control. `docs/` is git-ignored (`.gitignore:7`), and `results/hierarchical/*.md` are untracked. I checked the numbers these documents quote against the stored result JSONs (`benchmarks/results/*.json`, `results/hierarchical/*.json`), the cached arrays in `benchmarks/results/{tls_detection,tls_real}/cache/`, and the current `torchflat/hierarchical.py`, using short read-only Python passes. I also ran two **audit checks**, each under 60 s: a CPU-only TLS 1.32 run on synthetic white-noise light curves to test the baseline-offset failure described in §6.1 of the findings doc, and a Monte-Carlo integral linking the upper-RMS bias to the location shift. Both scripts live only in the session scratchpad; nothing in the repo was modified. Audit date **2026-09-22**. Severity legend: 🔴 High = wrong results / crash / data loss / invalid science claim; 🟠 Medium = latent bug, fragile, misleading, reproducibility hazard; 🟡 Low = dead code, style, nit.

## Batch summary

- **What these documents are.** They trace H-UMI from design (6 Apr) through validation (9–14 Apr) to a run of detection experiments (21–25 Apr), and log each result in `HUMI-NEW-FINDINGS.md`. The specs and plan are the "brainstorm → spec → plan" artefacts for the Tier 4a/4b/4c, Tier 5, CROWDSAP and Phase 1–3 work. None of them is referenced from the submitted UMI manuscript, but they contain **the repo's only statements on UMI detection, the baseline offset and GP speed**. All three bear directly on referee comments R1/R2, R9/R17 and the GP discussion.
- **🔴 §6.1 of the findings doc already shows that the UMI offset breaks TLS, which contradicts the manuscript's §4.5 argument (16-5).** The doc says un-renormalised UMI/H-UMI output makes TLS "silently fail" (SDE = 0, period = NaN). An audit check confirms the mechanism. TLS's no-transit baseline is hard-coded as χ² = N for a flux of exactly 1. A baseline offset of −0.2σ already gives SDE = 0 for a 1000 ppm transit, and smaller offsets *inflate* SDE (8.09 → 10.33 at −0.1σ). The cached null light curves also show the offset is anything but constant. UMI's per-star median offset over 200 TESS stars is −444 ppm with IQR 1582 ppm (10th–90th percentile −5230 to −156 ppm). The design doc already says it "varies wildly per star (IQR 1186 ppm)" (16-3).
- **What these files say about UMI (not H-UMI) detection.** Pooled from the JSONs they cite: UMI beats biweight **only when the ephemeris is given** (MES 242 vs 222 of ~652; shallow 98 vs 84). It loses in every blind search: TLS 254 vs 276 of 949, top-1 208 vs 223, iTLS 217 vs 236. It also loses in the spec'd synthetic TLS injection test (122 vs 128 at 0.1 %), which **the findings doc never reports** (16-8, 16-31). In the Tier-1/2 stress tests UMI and biweight are within ±3 pp (largest gaps: grazing b = 0.95, 24.0 vs 21.0; b = 0.85, 65.0 vs 62.5). This supports R2 and means the paper should present detection as "potential" (R1).
- **🔴 Three headline H-UMI claims do not hold up on the stored data:**
  - The "SDE/MES paradox" mechanism examples (TrES-2, HAT-P-7) are 1-min short-cadence files that H-UMI detrended with a hard-coded 29.4-min cadence. H-UMI flattened a 1.4 % transit (16-6).
  - The blind-LRT "+34 % signal quality" is a median over all 724 runs, most of them non-detections, so it measures the noise maximum. Over actual detections H-UMI's median MES is *lower* than biweight's: 39.0 vs 43.9 (16-7).
  - The "decorrelation discovery" comes from an i.i.d. residual bootstrap that would return ρ ≈ 0 for any detrender. The repo's own Monte-Carlo files measure a trend-error lag-1 ρ of 0.96 (flat) and 0.84 (rotator) (16-17).
- **Validation gates were loose, or did not test their target.** The G6 "95 % CI coverage" gate compares the trend with and without an injected transit, which is identical far from the transit (16-24). K2 "passes" at 120 % median error (16-26). The Phase-2 σ spread reduction is tautological by construction (16-11). The "false-alarm-matched" thresholds are median-ratio rescalings. Applying the same rule to the LD matched filter turns "+17.5 %" into +5 % (16-9).
- **Plans and specs vs outcomes.** All five specs are still marked "draft", and none of their checkboxes is ticked.

  | Deliverable | Planned | Outcome |
  |---|---|---|
  | TLS detection spec (21 Apr) | Run the study, produce fig9, bump the SDE threshold if nulls are noisy | Executed. fig9 never produced (function exists, not called). Null false-alarm rate 16–24 % but threshold not raised. Negative result never written up. |
  | Tier 4a shape-aware | Variants A, B, C (scaffold) | A: no-op. B: regresses. C: abandoned, no scaffold. |
  | Tier 4b autocorrelation penalty | Variants A, B, C | A: catastrophic. B: regresses. C: abandoned. |
  | Tier 4c calibrated σ | ≥ 0.90 ratio, 1e-4 GPU/CPU parity, regression run, false-alarm-matched threshold | 0.782. 5.9 % parity. Regression run skipped. Median-ratio threshold instead. Constant 1.279 adopted. |
  | CROWDSAP / Tier 5 | ≥ 30 planets per bin, CBV basis wired into `hierarchical_detrend` | Power criterion failed (LOW bin n = 6). CBV negative. `cbv_basis` never implemented. |
  | Phase 1 plan | Tasks 1–6, success gate | All six tasks delivered (floor, `ld_detector`, `depth_estimator`, validation, fig19, §9.10). By the plan's own gate the result is **NEGATIVE** (WLS error 21.1 % > box 17.5 %), yet it is reported as a success. |
  | Phase 2 | Lookup table | Pivoted to per-star calibration. |
  | Phase 3 | GLS fit | Done. Its target (uncertainty within 5 % of bootstrap) failed at 0.71. |
  | Phase 4 | — | Not started. |

  The per-star bias correction was a central design decision and "selling point #3". It was abandoned: `bias_correction` is always zero (`hierarchical.py` L205–216). The design doc was never updated (16-1).
- **Reproducibility.**
  - Headline numbers in `PHASE-3-SUMMARY.md` no longer match the JSONs, which later runs overwrote (16-25). The "V4 W = 0.65 d" winner row is actually the 0.70-d variant (16-23).
  - H-UMI parameters were tuned on the same TESS sector-6 stars they are later evaluated on. The same 1000-star set gives 14.9 % → 12.0 % → 9.1 % at 0.1 % depth within a week (16-20).
  - Every run depends on the external Celix venv and FITS tree. Its `sector_6` directory no longer exists (16-4).
  - "Kepler Q15" is Q17 throughout (16-13).
- **Referee material found here.**
  - R3: UMI's depth error at 0.1 % rises from 11.9 % for 2–3 h transits to 32.7 % for 5–6 h transits (`injection_recovery.json`).
  - R11: UMI's absolute depth bias is roughly constant at about −150 to −250 ppm, so the relative error scales as 1/depth.
  - R13: "super-Earth" is used for 500–3000 ppm, i.e. 2.4–6 R⊕ around a Sun-like star.
  - GP speed: `celerite_comparison.json` measures 2.2–43 ms per call against the paper's "minutes per star" (16-2).

---

## `docs/HIERARCHICAL-DETRENDING.md` — 721 lines — untracked (git-ignored via `.gitignore:7 docs/`, never committed; mtime 2026-04-06)

**Role:** The original design document ("complete specification for a separate project") for H-UMI, the hierarchical extension of UMI planned as a second paper. It sets the three-layer worker/supervisor/global architecture, six "finalized" design decisions, the uncertainty and correlation model, data sources and a four-phase plan. It predates every implementation and was never updated afterwards.

**Walkthrough:**
- `L1–L7` Header: author Omar Khan, "April 2026", **Status "Research idea, not yet implemented"**, builds on UMI (`pip install torchflat`), target "Second paper after UMI preprint".
- `L11–L31` Background:
  - Detrending separates slow variability ("hours to days") from transit dips ("1–8 hours, depth 0.01–5 %").
  - Output is `raw_flux / trend`, "flat at 1.0 except where transits dip".
- `L32–L51` UMI summary:
  - W = 361 (0.5 d at 2 min), quickselect median, upper-RMS scale, 5 asymmetric bisquare iterations with "downward deviations penalized 2x".
  - Claims 3.4 ms/star on an AMD RX 9060 XT, "69x faster than wotan biweight", 15.8 % median error at 0.1 % TESS depth ("23 % better than biweight", consistent with 15.8 vs 20.5), 802 planets. These match the paper (L384, L393, L467).
- `L53–L62` GPs: O(n³) or O(n) with celerite, "**3-10 minutes per star (vs 3.4ms for UMI = 60,000x slower)**", require kernel selection, give uncertainties.
- `L64–L71` Gap table (UMI 3.4 ms / GP 3–10 min / "THIS PROJECT ~5 ms/star, very good accuracy, uncertainty, global awareness").
- `L75–L92` Problem statement: UMI sees 361 points and cannot tell transit / spot / glitch apart. GPs are "1000-10000x slower" (inconsistent with the 60,000× at L58).
- `L96–L134` Architecture diagram:
  - Layer 1: one thread per data point (median, upper-RMS, asymmetric bisquare, weighted standard error).
  - Layer 2: ~100 supervisor blocks (asymmetric IRLS polynomial, transit flags, chunk noise, overlap).
  - Layer 3: global (dominant variability, expected flux, per-star bias).
  - Then Layer 2 adjusts, and Layer 1 is re-run on residuals with bias correction.
- `L138–L282` "Design Decisions (Finalized)":
  - (1) One thread per data point with partial edge windows, so no NaN edges; a new kernel, not UMI's.
  - (2) 10–20-point overlapping chunks with linear blending (worked example L163–L168).
  - (3) Chunk duration `max(5 h, 15·cadence/60 h)`. TESS gets 150 points; for Kepler "7.5 h → 15 points (round to 12 hours → 24 points for safety)". The code uses 7.35 h / 15 points (`hierarchical.py` L496–L497).
  - (4) IRLS with asymmetric bisquare, degree 2/1/median by chunk size (≥ 50, ≥ 15, < 15).
  - (5) Uncertainty = weighted standard error, `sqrt(Σw(x−trend)²/Σw)/sqrt(Σw)` (L226). Layer disagreement is only a diagnostic. **Per-star bias correction**: "0.5 % variability → ~2000 ppm bias … Quiet star … subtract ~200 ppm" (L243–L250). Calibration via 1000 injections and 95 % CI coverage, "REQUIRED before publishing".
  - (6) Adaptive supervisor per cadence.
- `L286–L362` GPU mapping (thread/warp/block/grid), kernel file plan (`hierarchical_kernel.cu`, the HIP copy, `hierarchical_ext.cpp`, `_get_hierarchical_kernel`), 3 separate launches, batched B = 50 layout. Estimated timings of 7–15 ms per 50 stars are flagged "speculative … Don't trust". VRAM: UMI 319 MB for 50 stars, H-UMI ~350–400 MB.
- `L366–L437` Per-layer algorithms:
  - Layer 1: partial windows, quickselect, upper-RMS, 5 iterations, weighted SE; ~1 ms.
  - Layer 2: IRLS 3–5 iterations, dip flags, blending; ~0.1 ms.
  - Layer 3: concatenated polynomials, optional Lomb–Scargle on chunk medians, variability amplitude, bias; ~0.5 ms.
  - Informed Layer 1: residual = flux − expected; final trend = expected + local − bias.
  - Total "~3.1 ms". The measured total was 10.4 ms single-star (HUMI-VALIDATION §13).
- `L441–L483` "What This Gains Over UMI":
  - Separates transit from variability (ASCII sketch L445–L459), better gap handling, no NaN edges, adaptive per-star behaviour.
  - **(5) "UMI has a fixed bias (-451 ppm at alpha=2.0) that varies wildly per star (IQR 1186 ppm)"** (L481–L483).
- `L487–L527` Uncertainty methods:
  - (1) Weighted SE, the primary method.
  - (2) Layer disagreement, diagnostic only, "because all layers share the same asymmetric bias".
  - (3) In-kernel bootstrap, optional, 10× compute.
  - (4) Propagated depth σ (L516).
  - Calibration procedure (L520–L527).
- `L531–L548` Correlated uncertainties: factored `local(|i−j|) × regional(chunk) × global(phase)` with ρ ≈ 0.95 for neighbours. This is the model HUMI-VALIDATION §16 later called "qualitatively wrong", although the repo's Monte-Carlo files support it (16-17).
- `L552–L559` Not a replacement for ML classification or BLS/TLS.
- `L563–L598` Data sources:
  - TESS: 2 min, ~14k points, W = 361, 150-point chunks, ~93 supervisors, "Noise: ~1000 ppm per cadence for typical stars", PDCSAP_FLUX, QUALITY 3455.
  - Kepler: 30 min, ~4000 points per ~90-d quarter, W = 25, 24-point chunks, "~100 ppm for bright stars", PDCSAP, SAP_QUALITY.
  - K2: same as Kepler, noisier.
  - PLATO: "launching 2026-2027", "noise ~30-50 ppm".
  - Test data (L593–L598): Celix `…/data/fits/sector_6/`, `D:/TorchFlat/data/kepler/`, `data/k2/`, Celix TOI CSV, and the Exoplanet Archive API.
- `L602–L621` Reusable infrastructure and the proposed API `hierarchical_detrend(...) -> det, trend, uncertainty`, which matches the implemented signature (`hierarchical.py` L1676).
- `L625–L663` Implementation phases:
  - Phase 1: Python prototype, 1–2 weeks.
  - Phase 2: GPU kernel with a < 5 ms target and celerite comparison, 2–3 weeks.
  - Phase 3: validation (1000-star injection, 802 planets, variables, multi-mission, 95 % CI, bias).
  - Phase 4: paper for "Astronomy and Computing or AJ".
- `L667–L673` Names (H-UMI, CASCADE, PRISM, MUSE, HMD).
- `L677–L694` Link to the UMI paper's Discussion and Conclusion ("154 stars per second"; "adaptive asymmetry selection").
- `L698–L708` Nine selling points. #1 "First detrending method with GP-like uncertainty at GPU speed"; #3 "Per-star bias correction (fixes UMI's biggest weakness)"; #5 "Factored correlation structure"; #9 PLATO.
- `L712–L721` References. Vaswani et al. 2017 is cited as an analogy.

**Issues:**

### 16-1 🟠 The design doc is stale and never marked as superseded. Its central "finalized" decisions were abandoned or reversed.
**Verification:** ✅ Verified. L5 still says "Research idea, not yet implemented" and L702 lists per-star bias correction as selling point #3. `hierarchical.py` L205–L216 says `bias_correction` "is therefore always zero". `_compute_chunk_params` (L494–L500) gives Kepler max(15, round(7.35·60/29.4)) = 15 points, not the doc's 24.
- Location: [HIERARCHICAL-DETRENDING.md:L5](../docs/HIERARCHICAL-DETRENDING.md#L5), [L237-L250](../docs/HIERARCHICAL-DETRENDING.md#L237-L250), [L531-L541](../docs/HIERARCHICAL-DETRENDING.md#L531-L541), [L700-L705](../docs/HIERARCHICAL-DETRENDING.md#L700-L705), [L184-L186](../docs/HIERARCHICAL-DETRENDING.md#L184-L186)
- Evidence:
  - The doc still says "**Status:** Research idea, not yet implemented" and "Per-star bias correction (fixes UMI's biggest weakness)".
  - The code reads: "The `bias_correction` output is therefore always zero; we keep it in the API for backwards compatibility" ([hierarchical.py:L205-L216](../torchflat/hierarchical.py#L205-L216)).
  - The factored correlation model (L535–L541) is declared "qualitatively wrong" in HUMI-VALIDATION §16.
  - The Kepler chunk is "24 points" here, but `max(15, round(7.35 h·60/29.4))` = 15 points in `_compute_chunk_params`.
- Why it matters: The doc calls itself "a complete specification" for a new session. Anyone (or any agent) starting from it will assume per-star bias correction exists and that the factored covariance is the model.
- Fix: add a status banner ("Implemented Apr 7–14; superseded by HUMI-VALIDATION.md / HUMI-NEW-FINDINGS.md"). Strike Decision 5's bias correction and selling point #3, and link the note at `hierarchical.py` L205.

### 16-2 🟠 The GP speed claim is contradicted by the repo's own celerite benchmark. The paper makes the same claim.
**Verification:** ✅ Verified. `celerite_comparison.json` `speed_ms_per_call` holds umi 6.50, hier 19.38, cel_vanilla 43.11, cel_clipped 5.78 and cel_ideal 2.23 ms. The vanilla figure includes the free ML hyperparameter fit. `overleaf/v2/preprint.tex` L88 says "operates at minutes per star" and L567 says "(minutes per star)".
- Location: [HIERARCHICAL-DETRENDING.md:L58](../docs/HIERARCHICAL-DETRENDING.md#L58), [L90-L92](../docs/HIERARCHICAL-DETRENDING.md#L90-L92)
- Evidence: "3-10 minutes per star (vs 3.4ms for UMI = 60,000x slower)" and "GPs are 1000-10000x slower". But `results/hierarchical/celerite_comparison.json` → `speed_ms_per_call`: `cel_ideal 2.23`, `cel_clipped 5.78`, `cel_vanilla 43.1`, `umi 6.50` ms per single TESS sector (SHOTerm, Q = 1/√2). The preprint has the same statement: "operates at minutes per star" ([preprint.tex:L86-L88](../overleaf/v2/preprint.tex#L86-L88), [L564-L567](../overleaf/v2/preprint.tex#L564-L567)).
- Why it matters: A referee who knows celerite (O(N) fits of a 14k-point light curve take milliseconds) will flag this. The repo's own measurement shows fixed-hyperparameter celerite is *faster* per call than single-star UMI. The honest distinction is methodological: celerite needs a transit mask or iterative clipping, and ML hyperparameter fits absorb transits (vanilla error 66–100 %).
- Fix: In the paper and this doc, replace "minutes per star" with measured numbers and the real trade-off: a known transit mask is required, and hyperparameter optimisation costs seconds with multiple restarts. Cite `celerite_comparison.json`.

### 16-3 🟠 The doc admits UMI's "−451 ppm" offset varies per star (IQR 1186 ppm). The manuscript calls it constant, and the IQR it attributes to "the UMI paper" is not in the paper.
**Verification:** ✅ Verified. I recomputed the per-star `median(det) − 1` from the 200 `null_umi_*.npy` caches and got exactly p10/p25/p50/p75/p90 = −5230/−1818/−444/−236/−156 ppm (IQR 1582). For H-UMI the median is −664 and the IQR 1654; for biweight the median is +1. `bias_correction.py:241` prints the 1186 reference, and neither `overleaf/` nor `paper/` contains "1186". Preprint L216 and L552 call the offset constant.
- Location: [HIERARCHICAL-DETRENDING.md:L481-L483](../docs/HIERARCHICAL-DETRENDING.md#L481-L483)
- Evidence:
  - The doc says: "UMI has a fixed bias (-451 ppm at alpha=2.0) that varies wildly per star (IQR 1186 ppm)". `benchmarks/hierarchical/bias_correction.py:241` prints "Reference (UMI paper): bias=-451 ppm, IQR=1186 ppm". A grep of `overleaf/` and `paper/` finds no "1186" and no IQR.
  - The preprint says "a constant systematic offset of −451 ppm" (L216) and "the bias is a constant offset applied uniformly to all cadences" (L552–L553).
  - Recomputed from the 200 cached UMI null light curves (`benchmarks/results/tls_detection/cache/null_umi_*.npy`, TESS s6, 2-min PDCSAP): per-star median offset is −444 ppm, IQR **1582 ppm** (p25 −1818, p75 −236), p10 −5230, range −30 323 to −73 ppm. H-UMI: median −664 ppm, IQR 1654. biweight: +1 ppm (p10/p90 −23/+19).
- Why it matters: R9/R17. The offset is ≈ −0.41 σ_point for UMI (batches 02/05), so it is magnitude- and variability-dependent. The manuscript's "constant" argument is contradicted by the author's own notes and data.
- Fix: Report the offset as κ·σ with its per-star distribution, and apply a per-star re-normalisation (see 16-5).

### 16-4 🟡 Dead absolute paths into an external project tree
**Verification:** ✅ Verified. `ls …/Celix/data/fits/sector_6` returns "No such file or directory"; `fits/` holds only `k2/`, `kepler/` and flat `tic*_s0001.fits` files. The TOI CSV still exists, but it sits outside the repo.
- Location: [HIERARCHICAL-DETRENDING.md:L593-L597](../docs/HIERARCHICAL-DETRENDING.md#L593-L597)
- Evidence: "TESS: C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6/". That directory no longer exists. `Celix/data/fits/` now holds only `kepler/`, `k2/` and flat `tic*_s0001.fits` files (checked 2026-09-22). The TOI CSV is also external.
- Fix: Document the MAST product (SPOC 2-min PDCSAP, sector 6) and a download script, and keep inputs under `data/`.

**Improvements:**
- Collapse this doc into a short "design rationale" section at the top of `HUMI-VALIDATION.md`. Keep the architecture diagram and the six decisions with a one-line outcome each ("implemented", "abandoned: no-op", "replaced by …"). Delete the timing estimates (L341–L349, L428–L437) now that measurements exist.
- State the transit-duration range the chunking assumes (5 h chunks vs 1–8 h transits, L24) and what happens for longer transits (R3).

**Paper / referee relevance:**
- R9/R17: L481–L483 is a first-party statement that the offset is not constant (16-3).
- GP comparison (manuscript §1, §4.6): 16-2.
- R3: the doc assumes 1–8 h transits (L24). The observed distribution reaches 53 h (R3).
- R6/R18: "Noise: ~1000 ppm per cadence for typical stars" (L572) and "PLATO … 30-50 ppm" (L589) give no magnitude or timescale. That is the ambiguity the referee flags in the manuscript.
- R10: the data products named here are TESS PDCSAP_FLUX with QUALITY 3455 and Kepler PDCSAP with SAP_QUALITY. That is what the manuscript should say and cite (Jenkins 2016; Stumpe 2012/2014; Smith 2012; Jenkins 2010a/b).

---

## `docs/HUMI-NEW-FINDINGS.md` — 1338 lines — untracked (git-ignored, never committed; mtime 2026-04-25 10:57)

**Role:** The running log of the 22–25 April H-UMI detection sessions. It holds the "paper-defensible claims" list, the SDE/MES "paradox", Tier 1/2 stress results, negative Tier 3/4/5 experiments, the Tier-4c σ recalibration, and the Phase 1–3 accuracy-gap work, with links to scripts, JSONs and figures fig10–fig19. It is the only document that interprets the detection experiments of batches 09–11.

**Walkthrough (section by section; stored-JSON cross-checks in brackets):**
- `L1–L7` Title, "companion to HIERARCHICAL-DETRENDING.md", artefacts in `benchmarks/results/` and fig10–fig13.
- `L11–L32` **TL;DR: 16 "paper-defensible claims"**. "H-UMI wins on every physically-motivated evaluation axis".
  - (1) depth; (2) MES +22 %; (3) blind LRT +3 and "+34 % median MES"; (4) long-period "wins or ties"; (5) grazing "+43 % relative at b = 0.95"; (6) eccentric; (7) multi-planet; (8) flare invariance 80–81 %; (9) cosmic rays; (10) 47× speed; (11) multi-sector, depth error 4× lower at P = 50 d; (12) weighted LRT +5 % after Tier 4c (+17 % before); (13) crowded field 2.3×, "confirmed" on real CROWDSAP; (14) LD detector +17.5 %; (15) per-star σ spread 9.8 → 1.8 %; (16) per-planet LD / GLS, 21.05 → 18.10 %, ~1.4× error-bar correction.
  - L32: "The only metric H-UMI loses is TLS's SDE — and we proved this is a metric-specific bias".
- `L36–L88` **§1 SDE/MES paradox.**
  - Numbers on 949 planets: TLS biweight 276 vs H-UMI 233 [✓ `real_planet_tls_recovery.json`]; MES 271 vs 222 [✓ `mes_analysis.json`, denominators 654]; blind LRT 104 vs 101 [✓].
  - SDE is written schematically as a z-score of power (L50). The claimed mechanism is that preserved rotation, "Kepler quarterly boundary artifacts (13.5d = 93d/7)" and systematics inflate std(power).
  - Wotan's "bias −199 ppm" (L61) is not in any JSON; `mes_analysis` gives −180 ppm.
  - fig13 table (L67–L71): SDE 192 vs 223 [✓ top-1 of 724].
  - "Mechanism proof" (L73–L88): of 36 biweight-only planets, 5 crashed, 12 were weak, 19 had the wrong period, and 28 have the planet outside the top 5. Examples KIC 11446443, 10666592, 1161345 with peaks near 13.5 d; "that's the Kepler spacecraft quarterly systematic" (L88). See 16-6.
- `L92–L153` **§2 New detection benchmarks.**
  - §2.1 "MES-based recovery of **724** confirmed planets" (L94). Table L98–L107 [✓ all values: H-UMI 271/41.4 %/5.8/−103; UMI 242/37.2 %/5.1/−153; UMI-agg 241; biweight 222/33.9 %/4.6/−180; welsch 218; median 213; lowess 196; savgol 172]. The denominators are 654/651, not 724.
  - Shallow counts: H-UMI 127/483 vs biweight 84/483 [✓]. UMI's is 98/480, not quoted.
  - L115: "MES … is the Kepler TPS pipeline's actual detection statistic … only valid when residuals are decorrelated — exactly H-UMI's property (section 16 of HIERARCHICAL-DETRENDING.md)". That section does not exist there; it is §16 of HUMI-VALIDATION.
  - §2.2 blind LRT (L117–L135): 500 periods × 40 phases; 104/101/102/98 and median MES 7.23/5.39/5.40/6.54 [✓ summary]. The interpretation at L131–L135 is wrong (16-7), and the grid is invalid (09-21).
  - §2.3 LD injection (L137–L153): 1000 TESS s6 stars, batman u = (0.4, 0.2). Table [✓ `fig1_ld_injection.json`]. "H-UMI wins at every depth" (L153) is false at 1 % and 5 %, and there is a "~15 % baseline floor" (16-14).
- `L157–L191` **§3 Tier 1 stress tests** ("200 real stars per scenario").
  - Long period P = 5/10/15 d: 70/64, 92/96, 96/96 [✓ 69.5/63.5, 92.0/95.5, 96/96]. UMI gets 64.0/94.5/95.5.
  - Grazing table [✓ 82.5/79.5, 78.5/73.5, 68.5/62.5, 29.5/21.0]. "+43 % relative" rounds 30/21; the stored value is 29.5/21.0 = +40 %.
  - Eccentric: "wins every" [✓ 82.5/79.5, 81.0/76.0, 74.5/69.5].
  - Multi-planet: 84/80, 80/78 [✓ 83.5/80.5, 80.0/78.0].
  - No uncertainties are given. The binomial SE at n = 200, p ≈ 0.8 is ≈ 2.8 pp.
- `L195–L217` **§4 Tier 2.**
  - Flares table [✓ exactly]. "H-UMI is contamination-invariant … biweight gets its trend pulled up by flares". Biweight is equally invariant (78.5/79.0/78.0/78.5).
  - Cosmic rays: "H-UMI leads at every spike count" [✓ 79.0 = UMI 79.0 at 10 spikes, a tie].
- `L221–L245` **§5 Failed approaches.**
  - §5.1 top-N: "only 1 of 36 recovered"; H-UMI top-1 → top-5 is 192 → 199 overall [`real_planet_tls_topn.json`].
  - §5.2 CBV pre-pass (500 trainers, 5 CBVs, 200 planets): ΔTLS/ΔMES −2/−10, −3/−16, −8/−15, −5/−11 [✓ `delta_cbv_minus_raw`]. The explanation that PDCSAP is already CBV-corrected is sound.
- `L249–L275` **§6 Bugs and fixes.**
  - §6.1 (L251–L259): UMI median ≈ 0.9998 and H-UMI ≈ 0.9996 against wotan's exact 1.0. "TLS silently fails on non-normalized flux — returns SDE=0, period=NaN". This caused 162/200 H-UMI failures. Fix: median-normalise in `tls_worker`. See 16-5.
  - §6.2: missing `device='cuda'` gave 325 s → 7 s, described as "51× speedup"; it is 46×.
  - §6.3: `.venv312` is `torch 2.4.1+cpu` [✓ `torch/version.py`]. All GPU work uses the external Celix venv (torch 2.9.1+rocm).
  - §6.4: "Wotan's default window is None → falls back to auto". In the installed wotan, `window_length=None` → 2.0 d (`wotan/flatten.py` L183–L184).
- `L279–L304` **§7 Insights.**
  - §7.1: H-UMI "preserves ALL periodic downward structure"; 28/36 misses have the planet outside the top 5.
  - §7.2: "The Kepler quarterly leaks through PDCSAP" (13.5 d = 93/7).
  - §7.3: "Detection metric matters more than detrender choice".
  - §7.4: per-point σ "untapped potential". It says "Layer 2 produces a per-cadence uncertainty (section 12 of HIERARCHICAL-DETRENDING.md)", but σ comes from Layer 1 (see spec 4c L46–L48) and there is no such section.
- `L308–L407` **§8 Improvement attempts (all negative).**
  - §8.1 Tier-1 wrappers table [✓ `tier1_improvements.json`: MES 41/41/40/39/39/39, TLS 21/21/20/19/18/18]. Variant A is invalid (10-1).
  - §8.2 Tier-3 cascade variants [✓ `tier3_core_variants.json`: 41/41/40/40 MES, 21/21/20/20 TLS, median MES 5.88/5.88/6.21/6.19, bias −95/−95/−113/−113, 2.4/2.6/14.6/12.0 ms]. "All Tier 3 changes have been reverted" is true for the library: `n_harmonics`/`kepler_prefit` are absent from `hierarchical.py`. The script still passes them (10-26).
  - §8.3 lists Tier 4–6 paths and the framing "H-UMI's cascade is near-optimal".
- `L413–L434` **§9 preamble**: 12 experiments, 7 positive and 4 negative. "The Section 1 SDE paradox is cornered from five independent directions".
- `L436–L463` **§9.1 iTLS** (724 × 4): 192→202, 208→217, 223→236, 217→229 [✓ `detected_pass1`/`detected_any`]. The JSON's pass-2/3-only counts are negative (09-25). The conclusion (ordering unchanged) is sound.
- `L465–L502` **§9.2 weighted LRT** (200 "Q15" rows).
  - Pre-4c 76/60/5/16 (+17 %). This is not in any stored artefact; the JSON was overwritten.
  - Post-4c 65 MES vs 68 LRT at the "false-alarm-matched" threshold 5.34; both 57, MES-only 8, LRT-only 11; medians 5.11 → 3.84 [✓ `weighted_lrt.json` summary].
  - The threshold is a median-ratio rescale (16-9), and the matched-threshold keys are produced by code that is not in the repo (09-29).
- `L504–L537` **§9.3 multi-sector TESS** (sectors 6–12, 200 TICs with ≥ 5 sectors, P = 20/30/50 d, depth 0.3/1.0 %).
  - Detection 95.0/93.5/92.5/92.5, 93.0/91.0/90.5/90.5, 95.5/93.5/91.0/91.0 [✓ JSON]. The doc's P = 50 d row prints biweight **90.5**, but `multi_sector_tess.json` has 91.0. Depth error 33.8/41.1/52.8/44.4, 22.1/31.5/45.0/36.5, 9.5/20.9/38.0/29.2 [✓]. The doc rounds P = 50 d to "~10 / 21 / 38 / 29".
  - "Detection" here is MES at the known ephemeris, not a search (10-32). The window-fill artefact is 10-31.
  - At 1 % depth the methods are within about 1 pp of each other (P = 20 d: H-UMI 17.2, welsch 17.3, biweight 17.9 %; P = 50 d: UMI 4.16 < H-UMI 4.23 %).
- `L539–L594` **§9.4 synthetic crowded field** (191 TICs, 5000 ppm LD transit, P = 5 d, T14 = 1.94 h, c = 0/0.3/1/3).
  - Detection and |error| tables [✓ JSON].
  - The table **bolds biweight** at c = 0 and 0.3, but UMI has the lowest error at c ≤ 1.0 (4.8/4.3/3.6 %).
  - c = 3: H-UMI 4.4 % vs biweight 10.2 %, MES 42.6 vs 37.0 [✓]. The doc's "absolute median bias 4× lower (32 vs 124 ppm)" uses the magnitude of the *signed* median. The median absolute bias is 55 vs 128 ppm (2.3×).
  - The mechanism text invokes "Layers 0/3". There is no Layer 0.
- `L596–L647` **§9.4.1 CROWDSAP real data.**
  - 642 KIC planets have CROWDSAP; 426 have usable caches. Bins HIGH 388 / MED 31 / LOW 7 [✓]. Per-method usable n is 342/28/6.
  - Rates and errors [✓: HIGH 36.3/29.2/26.6/24.6 %; MED 35.7/28.6/25.0/21.4 %; errors 21.2/32.3/38.1/40.6 and 17.7/22.6/40.2/34.5].
  - L627–L630: "exactly matching the synthetic prediction at c≈0.3". See 16-10.
- `L649–L659` **§9.5** implications ("now 13 axes total").
- `L661–L713` **§9.6 Tier 4a shape-aware** (100 planets).
  - baseline/A_flag/B_dur: MES 41/41/38, median 5.88/5.88/6.09, SDE 21/21/19, depth 16.7/16.7/16.2 % [✓ `tier4a_shape_aware.json`].
  - "A is bit-identical on 66 of 100"; ΔMES −0.016 / −2.45.
  - "The SDE gap with biweight (21 vs ~30)": there is no biweight SDE on this cohort.
  - Plumbing (`asymmetry_per_point`, `shape_aware`) is confirmed present in `hierarchical.py` L1688–L1824.
- `L715–L783` **§9.7 Tier 4b whitening.**
  - baseline/A/B: MES 41/19/29, median 5.88/4.22/4.46, SDE 21/15/23, depth 16.7/53.3/32.5 % [✓ `tier4b_autocorr.json`].
  - The mechanism argument (AR(1) prewhitening scales transits by (1−ρ)) is sound.
  - L765–L774 reasons that "SDE's numerator … is relatively insensitive to depth" (unsupported).
  - `autocorr_whiten` plumbing is present (L1692, L1914–L1918).
- `L785–L836` **§9.8 Tier 5 ensemble CBV** (200 random trainers, K = 8, 100 planets): MES 41→36, SDE 21→18, depth 16.7→20.8 % [✓ `tier5_cbv.json`]. `torchflat/cbv.py` provides `build_cbv_basis` and `cotrend` [✓].
- `L838–L915` **§9.9 Tier 4c calibrated σ.**
  - (c1) drops `*0.6745` from `unc`; links point to `hierarchical_kernel.cu:293-298`, the HIP copy 297–303, and `hierarchical.py:346-354`.
  - (c2) adds a flag-aware post-pass.
  - Bootstrap: 0.525 → 0.778 → 0.782 [✓ grand median 0.7818; only the final value is stored].
  - "asymmetry=2.0 pulls the fit location upward by ~0.3σ".
  - `CovarianceAnalyzer.sigma_calibration` 2.0 → 1.279. "Downstream depth-uncertainty values shift by 1.279/2.0 ≈ 0.64×".
  - Weighted LRT 76 → 44 at 7.1, 68 at 5.34.
  - GPU/CPU parity 5.9 % max relative error. "No benchmark regression run needed". See 16-12.
- `L918–L1001` **§9.10 Phase 1.**
  - `ld_detector.py` and `depth_estimator.py`, "6/6 unit tests" [3 + 3 at the time; now 3 + 6].
  - Detection floor: 515 / 102 ≥ 7.1 / 413 below (19.8 % / 80.2 %) [✓ 515 rows = 381 KICs].
  - Caveat (L948–L954): "67 are below this conservative floor yet H-UMI detects 40". Matching the 89 `ld_detector.json` rows to `detection_floor.json` by (KIC, period) gives **62** below the floor. Of those, 19 are detected by box MES and 26 by the LD LRT (verifier recount).
  - LD table: box MES 40, LD LRT 47, box depth 17.5 %, WLS 21.1 % [✓ 89 rows = 57 KICs].
  - "+17.5 % … first positive Tier 4/5 result … Neyman-Pearson optimal" (16-9). The WLS negative is honestly reported.
- `L1004–L1098` **§9.11 Phase 2 per-star σ.**
  - Static 0.983 / 9.8 % / 64.5 % vs per-star 1.005 / 1.8 % / 99.5 % [✓ `sigma_per_star_calibration.json`] (16-11).
  - Asymmetry sweep 1.029/0.890/0.764/0.660/0.571 with spread 5.2–13.0 % and optimal calibration 0.972–1.752 [✓].
  - Detection impact 47/47, 48/48, WLS 21.06 %, medians 8.09/8.26, 6.86/6.20 [✓].
  - The link to `hierarchical.py:1389-1438` is stale; the helper is at L1362.
- `L1101–L1226` **§9.12 Phase 3.**
  - Per-planet LD (`koi_dor`, `koi_impact`, `koi_ldm_coeff1/2`, 89/89): box 17.47 / WLS default 21.05 / per-planet 18.10 % [✓]; 43 better, 44 worse, 1 tie; LD LRT 48 → 48, median 8.43 → 8.50 [✓].
  - The default-template LD LRT count here is 48, versus 47 in §9.10 for the "same" 89 planets and settings.
  - `gls_depth_fit` diagonal and full paths; per-star mode sets `sigma_calibration = 1.0` [✓ `hierarchical.py` L1942].
  - Bootstrap on 28 rows (21 KICs), 300 resamples: analytical/bootstrap ratio 0.707 (32 %) per-star, 0.713 (36 %) static [✓ recomputed from `per_planet`]. "Multiply by ~1.4×".
  - Status table and "7 of 8 original gaps closed or partially closed".
- `L1229–L1263` **§10 Open questions**: struck-through items for CROWDSAP and Tier 4a/b/c; paper advice ("Use MES as the primary detection metric (consistent with Kepler's official pipeline)").
- `L1267–L1334` File inventory: 28 scripts (L1270–L1297), 22 artefact entries (26 files once the `tier1_*`/`tier2_*` globs are expanded) and 11 figures. Every listed path exists (verifier recount).
- `L1338` "*Last updated: 2026-04-24*". The file contains sections dated 04-25.

**Issues:**

### 16-5 🔴 §6.1 documents a TLS failure caused by the UMI/H-UMI baseline offset, understates it, and never reaches the paper, whose §4.5 argument it falsifies
**Verification:** ✅ Verified from the TLS 1.32 source. With `dy=None`, `validate.py` L39–L40 sets dy = std(y), so the out-of-transit χ² is ≈ N(1 + δ²/σ²). `core.py` L44–L46 initialises the best residual to `datapoints` (N). If every trial stays above N, `main.py` L203–L222 returns SDE = 0 and period = NaN. `tls_detection_comparison.py` calls `transitleastsquares(t, f)` without dy, after the median re-normalisation it added as a workaround. Preprint L550–L557 argues the offset is harmless. I did not re-run the audit's synthetic SDE numbers; the mechanism and the doc's own 162/200 failures support them.
**Independent recheck (2nd pass):** ◐ Partially — the mechanism and the cache statistics reproduce, but "−0.2σ already gives SDE = 0" does not. In 4 noise realisations at −0.2σ, TLS returned an **inflated** SDE of 18.7–21.2 (8.5 after re-normalisation). SDE = 0 / P = NaN began at −0.3σ and beyond. The switch sits near √(duty cycle)·depth ≈ 0.21σ, so which side of it −0.2σ falls on depends on the setup. Method: `audit/_recheck/16-5.py` and `audit/_recheck/16-5_seeds.py` (TLS 1.32 from `.venv312`, dy=None, 9720 × 2-min, σ = 1000 ppm, 3-h box at P = 3 d, periods 1–6 d), plus a reading of TLS `core.py` L44–L46/L80–L92, `main.py` L203–L222 and `validate.py` L25/L39–L40. Results for a 1000 ppm transit: SDE 8.02 / 8.68 / 10.39 / 19.39 / 0 (NaN) / 0 (NaN) at offsets 0 / −0.05 / −0.10 / −0.20 / −0.41 / −0.65σ, and 8.46 after re-normalisation in every case. A 5000 ppm transit at −0.41σ gives 12.09 against 10.99. Null caches (200 stars): UMI median −444 ppm, IQR 1582, p10 −5230; H-UMI median −664, p10 −8416; biweight +1 and welsch +6 ppm. The median offset/σ_MAD is −0.40 for UMI and −0.62 for H-UMI, and |offset| > 0.2σ in 200/200 stars for both. Every TLS caller re-normalises first (`tls_detection_comparison.py` L297–L301, `real_planet_tls_recovery.py` L328–L330, `itls_detection.py`, `tls_topn_rerun.py`). `umi_detrend` does not, and `overleaf/v2/preprint.tex` §4.5 (L546–L560) never mentions re-normalisation. 🔴 is proportionate.
- Location: [HUMI-NEW-FINDINGS.md:L251-L259](../docs/HUMI-NEW-FINDINGS.md#L251-L259)
- Evidence:
  - The doc says: "UMI output median ≈ 0.9998, H-UMI ≈ 0.9996 … **TLS silently fails on non-normalized flux** — returns SDE=0, period=NaN … caused 162/200 H-UMI runs to 'fail detection'".
  - Mechanism (TLS 1.32, installed): `core.py` L44–L46 starts the search with `summed_residual_in_rows = datapoints` ("at dy=1, the squared sum of residuals equals the number of datapoints"), which assumes a baseline of exactly 1. A baseline offset δ adds ≈ N·δ²/σ² to every out-of-transit χ². If no trial beats N, `main.py` L203–L222 sets `SDE = 0`, `period = nan`. `validate.py` L25 only warns when the mean lies outside [0.99, 1.01].
  - **Audit check** (synthetic, 9720 two-minute cadences, σ = 1000 ppm white, 3-h box at P = 3 d, TLS period range 1–6 d). A 1000 ppm transit gives SDE 7.72 at offset 0; **8.54** at −0.05σ; **10.33** at −0.10σ; **0 / NaN** at −0.20σ, −0.41σ and −0.65σ. Median re-normalisation restores 8.09 in every case. A 5000 ppm transit at −0.41σ gives SDE **12.20** against 10.96 re-normalised.
  - The stored null caches give a median offset of −444 ppm (UMI) and −664 ppm (H-UMI), not −200/−400 ppm, with p10 −5230/−8416 ppm (16-3).
- Why it matters: This is R17 exactly. The preprint (L550–L557) argues "a constant offset shifts the entire baseline equally … should not increase the false positive rate". For TLS as distributed, a UMI offset of a fraction of σ either **erases** detections or **inflates** SDE, depending on δ/σ and depth. Every stored TLS result in the repo is valid only because each worker divides by the median. That step is not in `umi_detrend` and not mentioned in the paper.
- Fix:
  - Re-normalise inside `umi_detrend`/`hierarchical_detrend`: divide by each star's (segment's) out-of-transit median or upper-trimmed median. Alternatively, return and document a mandatory `renormalize=True` default.
  - In the R17 response, show the TLS null SDE distributions with and without re-normalisation (the 800 cached null arrays make this CPU-only), and state that UMI output must be re-centred before BLS/TLS.
  - Replace the manuscript's "constant offset" reasoning.

### 16-6 🔴 The "mechanism proof" for the SDE paradox rests on a cadence bug: TrES-2 and HAT-P-7 are 1-min files that H-UMI detrended as 29.4-min data
**Verification:** ✅ Verified.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/16-6.py` (CPU, TORCHFLAT_NO_KERNEL=1). The cached `time_kepler_11446443/10666592.npy` have a 0.981-min step, N = 35,003/34,767 and a 27.09-d span; 20 of the 642 cached Kepler targets are short-cadence. Detrended 1st percentile: TrES-2 H-UMI 0.99775 vs UMI 0.98750 and biweight 0.98700; HAT-P-7 0.99877 vs 0.99328 and 0.99332. Re-running the current `hierarchical_detrend` on the cached raw TrES-2 flux gives p1 = 0.99799 with `cadence_minutes=29.4` (which `real_planet_tls_recovery.py` L264 passes) and **0.98684** with the cadence auto-detected. At 29.4 min, W = 0.65 d gives about 33 samples, i.e. a 33-min window at 1-min cadence, much shorter than the transit. The harness erases the transit, not H-UMI's design. In the JSON (26 SC runs from 20 KICs), H-UMI detects 3, UMI 14, umi_agg 13 and each wotan method and savgol 14. TrES-2: H-UMI SDE 12.5 at 13.487 d vs UMI 45.1 and biweight 42.4 at 2.471 d. HAT-P-7: H-UMI 12.5 at 13.517 d vs UMI 44.8 and biweight 42.1. KIC 1161345 (29.43-min LC) is also missed by UMI (SDE 10.2 at 14.27 d) and caught by biweight (23.5 at 4.29 d). 🔴 is proportionate.
- The cached `time_kepler_{11446443,10666592}.npy` have a 0.98-min step, N ≈ 35 000 and a 27.1-d span.
- The raw H-UMI 1st percentile is 0.99775/0.99877, against biweight 0.98701/0.99334.
- `real_planet_tls_recovery.py` L264 hard-codes `cad = 2.0 if tess else 29.4`.
- On the 26 runs from the 20 short-cadence KICs, H-UMI detects 3 and every other method 13–14.
- In `real_planet_tls_recovery.json`, UMI has SDE 45.1/44.8 and biweight 42.4/42.1.
- Location: [HUMI-NEW-FINDINGS.md:L73-L88](../docs/HUMI-NEW-FINDINGS.md#L73-L88), [L281-L291](../docs/HUMI-NEW-FINDINGS.md#L281-L291)
- Evidence:
  - The doc quotes "KIC 11446443: pub=2.471d, TLS rec=13.487d … KIC 10666592: pub=2.205d, TLS rec=13.517d … that's the Kepler spacecraft quarterly systematic bleeding through PDCSAP".
  - KIC 11446443 is TrES-2 (catalog depth 14 231 ppm) and KIC 10666592 is HAT-P-7 (6675 ppm). Their cached arrays (`tls_real/cache/time_kepler_{kic}.npy`) have a 0.98-min step, a 27.1-d span and about 35 000 cadences, from `kplr0…-2009*_slc.fits`.
  - H-UMI's detrended 1st percentile is **0.99775** against biweight's 0.987 for TrES-2, and 0.99877 against 0.99332 for HAT-P-7. The 1.4 % transit is gone.
  - Every other method detects both (SDE 20–47; UMI 45.1/44.8, biweight 42.4/42.1).
  - Cause: `cadence_minutes=29.4` is hard-coded for all Kepler files (09-32; H-UMI finds 3/26 planets on those files against 14 for the other methods). The "13.5 d" peak sits in a 27-d short-cadence segment, so it has nothing to do with a 93-d quarter.
  - The third example (KIC 1161345, long cadence) is also missed by UMI (14.27 d, SDE 10.2).
- Why it matters: §1, §7.1 and §7.2 present this as proof that H-UMI "preserves" systematics that SDE penalises. Part of H-UMI's SDE deficit is a harness bug, and the "quarterly systematic" narrative also drove variants G and `kepler_prefit` (10-4).
- Fix: Re-run the Kepler H-UMI arm with the cadence detected from `TIME` (or `TIMEDEL`). Recompute the 233-vs-276 gap and the 36-planet breakdown, and withdraw §7.2 unless a 13.5-d signal survives in the long-cadence subset.

### 16-7 🔴 The blind-LRT "+34 % signal quality" is a median over all 724 runs, not over detections. Over detections H-UMI's median is lower.
**Verification:** ✅ Verified. Recomputed from `tls_lrt_blind.json` `per_run`. Over all 724 runs the median `lrt_mes` is H-UMI 7.23, UMI 6.54, biweight 5.39 and welsch 5.40, which equals the stored `summary.median_mes`. Over the `detected_lrt` rows it is H-UMI 39.0 (n = 104), biweight 43.9 (101), welsch 46.0 (102) and UMI 53.9 (98).
**Independent recheck (2nd pass):** ◐ Partially — the core holds, but the second sentence of the title reflects a selection effect. The core: the stored `median_mes` is a median over all 724 runs (`tls_lrt_blind.py` L243–L246 takes every non-None `lrt_mes`), and biweight's 5.39 sits below the 7.1 threshold, so it cannot be a median over detections. The selection effect: on the 87 planets that **both** H-UMI and biweight detect, H-UMI's median MES is **52.7 vs 43.9**, higher in 50/87 pairs. The lower unpaired median (39.0) comes from the extra weak planets H-UMI detects. Method: `audit/_recheck/16-7.py` on `tls_lrt_blind.json` `per_run`. All runs: H-UMI 7.23, UMI 6.54, biweight 5.39, welsch 5.40 (equal to the stored summary). Each method's own detections: 39.00 (n = 104), 53.92 (98), 43.88 (101), 45.99 (102). Undetected runs only: 6.33 / 5.71 / 4.87 / 4.92. The grid maximum reaches ≥ 7.1 in 51 % of H-UMI runs vs 37 % of biweight runs, which supports the higher-noise-maximum reading. The fix should therefore be a paired comparison on common detections plus null-based thresholds, not the unpaired detection median. 🔴 is proportionate for the invalid "+34 % signal quality" claim.
- Location: [HUMI-NEW-FINDINGS.md:L131-L135](../docs/HUMI-NEW-FINDINGS.md#L131-L135), [L17](../docs/HUMI-NEW-FINDINGS.md#L17), [L71](../docs/HUMI-NEW-FINDINGS.md#L71)
- Evidence:
  - The doc says: "**34% higher median MES on its detections** (7.23 vs 5.39). Biweight's median MES of 5.39 sits BELOW the 7.1 detection threshold — most of its 'detections' are borderline". A detection median cannot sit below the detection threshold.
  - Recomputed from `tls_lrt_blind.json` `per_run`: 7.23/6.54/5.39/5.40 are medians of `lrt_mes` over all 724 runs, i.e. the grid maximum, mostly at wrong periods.
  - Over `detected_lrt` rows: H-UMI **39.0** (n = 104), biweight **43.9** (101), welsch 46.0 (102), UMI **53.9** (98).
- Why it matters: For undetected stars, a higher blind-grid maximum means a higher **noise** maximum, i.e. more false alarms at a fixed threshold. That is a warning sign for H-UMI and UMI null statistics (R17), not a "signal quality" win. The claim appears in the TL;DR, §2.2, the fig13 annotation (07) and the paper advice (§10). The grid itself is invalid (09-21).
- Fix: Report median MES over detections. Report the null distribution of the blind-grid maximum per method (from the cached null arrays) and set thresholds at matched false-alarm rates. Drop the "signal quality" claim.

### 16-8 🔴 "Wins on every axis" omits the one spec'd blind injection-detection experiment (negative) and overstates several items
**Verification:** ✅ Verified.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/16-8.py`, recomputed from `per_run`. `tls_detection_merged.json` (200 TESS stars, P = 3 d, 3-h box, SDE ≥ 7), detections at 0.1/0.3/0.5/1 %: UMI 122/151/167/181, H-UMI 107/149/162/176, biweight 128/154/169/185, welsch 124/152/166/185. Null false alarms are 35/32/48/43 of 200, matching the stored summary. At a matched false-alarm rate of 20/200, 0.1 % gives biweight 123, welsch 121, UMI 118 and H-UMI 105, so H-UMI is last at every depth. `tier1_long_period.json` P10d: H-UMI 92.0, UMI 94.5, biweight 95.5, welsch 95.0. At b = 0.95: 29.5 vs 21.0 = +40.5 %. The findings doc names `tls_detection_comparison.py` at L1270 (inventory) and also at L259, where §6.1 cites it only as the location of the re-normalisation fix. No section reports its detection counts. Nit: the binomial SE at n = 200 is 2.8–3.5 pp (3.5 at p = 0.5), slightly wider than the 2.8–3.2 quoted. 🔴 is proportionate: the "paper-defensible" list omits the spec'd negative result.
- `tls_detection_merged.json` summary: UMI 122/151/167/181, H-UMI 107/149/162/176, biweight 128/154/169/185, welsch 124/152/166/185. False alarms: 35/32/48/43.
- A grep of the findings doc finds the script only in the inventory, at L1270 (not L1271).
- Tier-1 P = 10 d: H-UMI 92.0, UMI 94.5, biweight 95.5.
- Grazing b = 0.95: 29.5 vs 21.0, i.e. +40 %.
- Location: [HUMI-NEW-FINDINGS.md:L13-L32](../docs/HUMI-NEW-FINDINGS.md#L13-L32), [L115](../docs/HUMI-NEW-FINDINGS.md#L115), [L1260-L1261](../docs/HUMI-NEW-FINDINGS.md#L1260-L1261)
- Evidence:
  - **Omitted.** The 21-Apr spec's injection → TLS experiment (`tls_detection_merged.json`, 200 TESS stars) gives detections at 0.1/0.3/0.5/1.0 %: biweight **128/154/169/185**, UMI 122/151/167/181, H-UMI **107/149/162/176**, welsch 124/152/166/185, with null SDE ≥ 7 in 48/35/32/43 of 200. The doc's file inventory lists `tls_detection_comparison.py` (L1270), but no section reports its result.
  - Item 2 and §10 call MES the "Kepler TPS standard metric". It is a white-noise box S/N at the **known** ephemeris (09-15), not TPS's wavelet-whitened adaptive matched filter (Jenkins et al. 2010a).
  - Item 4, "wins or ties": at P = 10 d H-UMI gets 92.0 against biweight 95.5 and UMI 94.5.
  - Item 5, "+43 %": the stored value is 29.5 vs 21.0 = +40 %.
  - Items 5–9 rest on 1–9 pp differences from 200 stars with no error bars. The binomial SE is ≈ 2.8–3.2 pp.
  - Item 13 is contradicted by 16-10, item 14 by 16-9, item 3 by 16-7, and L32's "we proved" by 16-6.
- Why it matters: This list is labelled "paper-defensible". Taken to a referee, the omitted negative injection result and the overstated items would undermine credibility, and R1/R2 ask for exactly that injection-detection evidence.
- Fix: Add a "Blind detection (synthetic injection)" section with the table above and matched-false-alarm counts. Batch 09 recomputed, at 20/200 false alarms and 0.1 % depth: biweight 123, UMI 118, H-UMI 105. Add Wilson intervals or paired McNemar tests to every "wins" claim. Rename MES to "known-ephemeris box S/N".

### 16-9 🟠 "False-alarm-matched" thresholds are median-ratio rescalings over planet-bearing stars. Applied consistently, the LD detector's +17.5 % becomes +5 %.
**Verification:** ✅ Verified, with a refinement. `weighted_lrt.json` gives 3.8436/5.1079 × 7.1 = 5.343. Spec 4c L164–L165 promised an out-of-transit false-alarm match. On `ld_detector.json` (88 finite rows), the median of the per-planet LRT/MES ratios is 1.22, which gives a threshold of 8.66 and 42 vs 40 detections. §9.2's *exact* rule, the ratio of the two medians, gives 1.362, a threshold of 9.67 and **35 vs 40**. So the LD "win" becomes a loss, which strengthens the point. At a fixed 7.1, 10 detections are LD-only and 3 box-only.
- Location: [HUMI-NEW-FINDINGS.md:L476-L498](../docs/HUMI-NEW-FINDINGS.md#L476-L498), [L886-L896](../docs/HUMI-NEW-FINDINGS.md#L886-L896), [L956-L970](../docs/HUMI-NEW-FINDINGS.md#L956-L970)
- Evidence:
  - The doc says: "false-alarm-matched threshold 5.34 (computed from `LRT_median/MES_median × 7.1`)". From the JSON, 3.8436/5.1079 × 7.1 = 5.343. That is a median ratio over the 200 **planet** rows, not a match of false-alarm rates on null data.
  - Spec 4c promised a threshold that "matches the same false-alarm rate on out-of-transit windows" ([layer1-calibrated-sigma-design.md:L164-L165](../docs/superpowers/specs/2026-04-24-layer1-calibrated-sigma-design.md#L164-L165)).
  - §9.10 compares LD LRT (model σ × 1.279) with box MES (MAD σ) at the same 7.1. In `ld_detector.json` the median of the per-planet LRT/MES ratios is **1.22** (88 rows), which gives a threshold of 8.66 and **42 vs 40** detections. §9.2's literal rule, the ratio of the two medians, is 8.42/6.18 ≈ 1.362 and gives a threshold of 9.67 and **35 vs 40**. At the fixed threshold, LD-only detections number 10 and box-only 3.
- Why it matters: Items 12 and 14 of the TL;DR, and the "Neyman–Pearson optimal" language, depend on σ normalisation, not on the weighting or template (09-28 makes the same point for §9.2). Neither statistic has a measured null distribution.
- Fix: Compute each statistic on the cached null light curves at random (P, T0) and pick thresholds at equal empirical false-alarm probability. Report counts with paired tests. Until then, drop "+17.5 %" and "+5 %".

### 16-10 🟠 The CROWDSAP "confirmation" is contradicted by the doc's own tables, and the bin fails the spec's power criterion
**Verification:** ✅ Verified. In `crowdsap_kepler.json`, MED has `n_planets` 31, per-method n 28 and `median_crowdsap` 0.9254, with H-UMI 10 and biweight 7 detections. HIGH errors are 21.2 vs 38.1 %. LOW has n = 6 and `frac_below_0.85` is 0.0164. The doc's synthetic table has c = 0.3 at 5.9 vs 5.8 % (L570); 2.3× appears only at c = 3.0 (L572–L575).
- Location: [HUMI-NEW-FINDINGS.md:L596-L647](../docs/HUMI-NEW-FINDINGS.md#L596-L647), [L27](../docs/HUMI-NEW-FINDINGS.md#L27)
- Evidence:
  - The doc says: "H-UMI's median depth error of 17.7% vs biweight's 40.2% gives a **2.3× advantage — exactly matching the synthetic prediction at c≈0.3**".
  - The synthetic table at c = 0.3 shows H-UMI 5.9 % vs biweight 5.8 % (L570), which is parity. The 2.3× figure is at c = 3.0 (75 % contamination).
  - MED's median CROWDSAP is 0.925, i.e. ≈ 7.5 % contamination (c ≈ 0.08).
  - The uncontaminated HIGH bin already shows a 1.8× ratio (21.2 vs 38.1 %), so the effect is not driven by contamination.
  - MED has 28 usable planets (not 31), with detection counts 10 vs 7. LOW has 6 usable, against the spec's "≥ 30 planets in each of the LOW and MED bins".
  - PDCSAP flux has already been crowding-corrected with CROWDSAP by PDC, so stratifying PDCSAP by CROWDSAP does not test dilution (10-37).
- Why it matters: Item 13 is presented as "the kind of cross-check reviewers ask for", but the numbers do not support it.
- Fix: Rephrase as "no contamination-dependent trend detectable; n too small". For a real test, use SAP flux with synthetic dilution or TESS-SPOC FFI crowded fields (R10 citations).

### 16-11 🟠 The per-star σ calibration's "5.4× spread reduction" is guaranteed by construction
**Verification:** ✅ Verified. `_per_star_sigma_calibration` (`hierarchical.py` L1362–L1413) scales each star by k = 1.4826·MAD(elig detrended) / median(unc), and its docstring says "eliminating per-star spread by construction". `sigma_per_star_calibration.py` L107–L131 then uses the same kind of reference, 1.4826·MAD of out-of-transit detrended flux. It differs only in its mask (ephemeris vs Layer-2 flags) and in the `unc` median pool.
- Location: [HUMI-NEW-FINDINGS.md:L1010-L1035](../docs/HUMI-NEW-FINDINGS.md#L1010-L1035), [L29](../docs/HUMI-NEW-FINDINGS.md#L29)
- Evidence:
  - The doc says: "spread reduced from 9.8% to 1.8% (5.4× improvement)". The metric is per-star σ_raw/σ_mad.
  - The helper scales each star "so its median equals 1.4826 * MAD of out-of-transit detrended residuals on that star — eliminating per-star spread by construction" ([hierarchical.py:L1362-L1381](../torchflat/hierarchical.py#L1362-L1381)).
  - The same MAD is the validation reference, so the residual 1.8 % reflects only differences in flag masks and finite masks.
- Why it matters: This is not evidence of calibration. The later bootstrap (§9.12) finds analytical σ_depth underestimated by about 30 % in **both** modes (0.707/0.713), i.e. per-star calibration did not improve agreement with an independent reference.
- Fix: Validate on held-out data: fit the scale on one half of the light curve and test coverage of injected-noise residuals on the other, or use the injection bootstrap. Report the result as "normalised to MAD", not "calibrated".

### 16-12 🟠 §9.9's arithmetic and mechanism are wrong, and its code anchors are stale
**Verification:** ✅ Verified.
- (a) 1.279/(2.0 × 0.6745) = 0.948.
- (b) A Gaussian integral of sqrt(E[(X−k)² | X > k]) gives 0.889 at k = 0.3, 0.853 at 0.41 and 0.780 at 0.65, and `sigma_calibration_test.json` has a grand median of 0.7818.
- (c) The parity value is "5.9 %" against the spec's 1e-4 criterion.
- (d) `hierarchical.py` L349 still has `sc = upper_rms * 0.6745`, and the `unc` fix is at L371–L382. `_refine_uncertainty_with_flags` is at L1601. `CovarianceAnalyzer` does not appear in `torchflat/`.
- Location: [HUMI-NEW-FINDINGS.md:L852-L860](../docs/HUMI-NEW-FINDINGS.md#L852-L860), [L874-L884](../docs/HUMI-NEW-FINDINGS.md#L874-L884), [L900-L906](../docs/HUMI-NEW-FINDINGS.md#L900-L906)
- Evidence:
  - (a) "Downstream depth-uncertainty values shift by 1.279/2.0 ≈ 0.64×". This ignores the 1/0.6745 = 1.48× increase of the raw `unc` from (c1). The net change is 1.279/(2.0 × 0.6745) = **0.948×**, so the recalibration is almost a no-op (1.349 → 1.279 effective).
  - (b) "asymmetry=2.0 pulls the fit location upward by ~0.3σ". **Audit check** (Gaussian Monte Carlo): an upper-RMS/σ ratio of 0.782 needs a location shift of **+0.65σ** (0.3σ would give 0.889). This matches batch 05's 0.652σ and the measured H-UMI null offset. The "structural bias" behind 1.279 is therefore the same mechanism as the baseline offset in 16-5.
  - (c) GPU/CPU parity "5.9 %" is reported as consistent, against the spec's 1e-4 criterion. "No benchmark regression run needed" skips a spec'd success criterion.
  - (d) Anchors: `hierarchical.py:346-354` is now the `scale` code, which still multiplies by 0.6745; the `unc` fix is at L376–L382. `_refine_uncertainty_with_flags` is at L1601, not L1236. "`CovarianceAnalyzer`" does not exist; the class is `CorrelationStructure` (L32, L106).
- Why it matters: (b) mis-sizes the effect that drives both the σ constant and the R17 offset. (a) misstates the change to published uncertainties.
- Fix: Correct the numbers, state the offset as ≈ 0.65σ for H-UMI (≈ 0.41σ for UMI), and link by symbol name rather than line number.

### 16-13 🟠 "Kepler Q15" is Q17, the "13.5 d = 93 d/7 quarterly systematic" is numerology on 31.8-d files, and the cohorts double-count multi-planet hosts
**Verification:** ✅ Verified. `kplr000757076-2013131215648_llc.fits` has header `QUARTER = 17` and a TIME span of 31.78 d. Rows vs unique KICs: `detection_floor` 515/381, `ld_detector` 89/57, `phase3_per_planet_ld` 89/57, `phase3_gls_bootstrap` 28/21, `weighted_lrt` 200/130. Duplicates are per-planet rows of multi-planet hosts: legitimate targets, but correlated. I fixed the line anchors (L54 → L55, L318 → L317).
- Location: [HUMI-NEW-FINDINGS.md:L55](../docs/HUMI-NEW-FINDINGS.md#L55), [L287-L291](../docs/HUMI-NEW-FINDINGS.md#L287-L291), [L317](../docs/HUMI-NEW-FINDINGS.md#L317), [L940-L946](../docs/HUMI-NEW-FINDINGS.md#L940-L946)
- Evidence:
  - The "Kepler Q15" files are stamped `2013131215648`, which is Q17: span 31.7–31.8 d, `QUARTER = 17` (09-30, 10-2).
  - "13.5d (93d/7)" assumes a 93-d quarter that is not in the data.
  - Duplicate rows: `ld_detector.json` has 89 rows for 57 KICs; `detection_floor.json` 515 rows for 381 KICs; `phase3_gls_bootstrap.json` 28 rows for 21 KICs; `weighted_lrt.json` 200 rows for 130 KICs (09-31).
- Why it matters: R10 asks which products were used. Figure titles (fig14, fig19) and any write-up would cite the wrong quarter. Duplicated hosts inflate counts and correlate errors.
- Fix: Relabel as Q17 LC PDCSAP. De-duplicate by KIC or report per-planet with host clustering. Drop the 93/7 explanation.

### 16-14 🟠 §2.3 LD injection: the metric has a ~16 % floor from a duration/geometry mismatch, and "H-UMI wins at every depth" is false in the doc's own table
**Verification:** ✅ Verified.
- `ld_injection_depth.py` L82 sets `params.a = 15.0`.
- The solver at L95–L97 uses `(sin(π·dur_ratio)·a)²`. That exceeds (1 + rp)² unless dur_ratio is within ~2 % of 0 or 1, so b clamps to 0 and the injected T14 is always `t14_max`.
- `measure_depth` (L109–L123) phases on the independently drawn `duration_h` (L220).
- `fig1_ld_injection.json`: H-UMI 20.71 vs UMI 20.45 at 1 %, and 16.72 vs 16.56 at 5 %. At 5 % the mean errors are 40.8–41.0 %.
- Preprint L370 still uses `fig1_accuracy.pdf`.
- Location: [HUMI-NEW-FINDINGS.md:L141-L153](../docs/HUMI-NEW-FINDINGS.md#L141-L153)
- Evidence:
  - The table shows 1.00 %: H-UMI 20.7 vs UMI **20.5**, and 5.00 %: 16.7 vs **16.6**, yet the text says "H-UMI wins at every depth".
  - At 5 % depth every method has a 16.6–17.5 % median error, and the JSON mean errors are ≈ 41 %.
  - In `ld_injection_depth.py`, `params.a = 15.0` is fixed. The impact-parameter solver uses `sin(π·dur_ratio)·a`, which is a unit error, so b clamps to 0. The injected T14 = (P/π)·asin((1+rp)/15), i.e. 0.5–5.1 h for P = 1–10 d, while `measure_depth` uses an independently drawn `duration_h ∈ [2, 6]` h window (L86–L97, L109–L123, L219–L220). This is the same class of bug as 10-10.
- Why it matters: The doc says this "Replaces the original box-injection fig1". The manuscript still uses `fig1_accuracy.pdf` (preprint L370). The LD version must not enter a revision in its current form.
- Fix: Use `a/R★` from ρ★ and P with b = 0, or solve b correctly. Measure in-transit points from the batman model (`model < 1`). Replace the median-in-window depth with a template fit.

### 16-15 🟠 The §8.1/§8.2 negative results are partly invalid, so their "why they failed" explanations are unsupported
**Verification:** ✅ Verified.
- `tier1_improvements.py` L126–L129 unpacks `offset, cos_amp, sin_amp = coef`.
- A one-liner confirms that astropy's `LombScargle.model_parameters` returns `[offset, sin, cos]`: for y = 3 sin, it returns [0, 3, 0].
- `tier3_core_variants.py` L44–L46 passes `n_harmonics` / `kepler_prefit`. `hierarchical_detrend` (L1676–L1697) has neither parameter and no `**kwargs`, so every non-baseline variant raises `TypeError`.
- Location: [HUMI-NEW-FINDINGS.md:L331-L335](../docs/HUMI-NEW-FINDINGS.md#L331-L335), [L357-L377](../docs/HUMI-NEW-FINDINGS.md#L357-L377)
- Evidence:
  - The doc says variant A is "identical to baseline … the existing single-sinusoid path has an SNR gate". In `tier1_improvements.py`, variant A unpacks astropy's `[offset, sin, cos]` as `(offset, cos, sin)`, which subtracts a phase-mirrored sinusoid (10-1).
  - G's fixed 13.5/6.75/3.375-d periods are unmotivated for Q17 (10-4).
  - `tier3_core_variants.py` passes kwargs that were later removed, so it cannot reproduce §8.2 (10-26).
- Fix: Mark §8.1 A/AG/ABG as "invalid (bug)" and either re-run or delete. Note that §8.2 cannot be reproduced against the current API.

### 16-16 🟡 Numeric and cross-reference nits
**Verification:** ✅ Verified.
- `mes_analysis.json`: biweight bias −180.16 ppm; totals 654/651.
- 325/7 = 46.4.
- Installed `wotan/flatten.py` L183–L184 sets `window_length = 2` when None.
- The design doc has no numbered sections.
- The doc's c = 0/0.3 rows bold biweight (6.1/5.8), while UMI shows 4.8/4.3.
- MED usable n = 28.
- LD LRT is 47 (§9.10) vs 48 (§9.11/§9.12).
- The footer is "2026-04-24".
- The SDE-gap sentence is at L703, not L704; anchor fixed.
- Location: [HUMI-NEW-FINDINGS.md:L61](../docs/HUMI-NEW-FINDINGS.md#L61), [L94](../docs/HUMI-NEW-FINDINGS.md#L94), [L115](../docs/HUMI-NEW-FINDINGS.md#L115), [L265](../docs/HUMI-NEW-FINDINGS.md#L265), [L275](../docs/HUMI-NEW-FINDINGS.md#L275), [L299](../docs/HUMI-NEW-FINDINGS.md#L299), [L569-L571](../docs/HUMI-NEW-FINDINGS.md#L569-L571), [L593](../docs/HUMI-NEW-FINDINGS.md#L593), [L703](../docs/HUMI-NEW-FINDINGS.md#L703), [L1338](../docs/HUMI-NEW-FINDINGS.md#L1338)
- Evidence:
  - "bias −199 ppm" (JSON: −180).
  - "724 confirmed planets" for MES (n = 654/651).
  - "section 16 / section 12 of HIERARCHICAL-DETRENDING.md" (these sections do not exist).
  - "51× speedup" (325/7 = 46×).
  - "default window is None → falls back to auto" (it is 2.0 d).
  - "Layer 2 produces a per-cadence uncertainty" (it is Layer 1).
  - Bold on biweight at c = 0/0.3, where UMI is lowest.
  - "Layers 0/3" (there is no Layer 0).
  - "SDE gap with biweight (21 vs ~30)" (no biweight SDE on this cohort).
  - "(n=31)" for MED (28 usable).
  - Footer "Last updated: 2026-04-24" on a file with 04-25 sections.
  - LD LRT 47 (§9.10) vs 48 (§9.12) for the "same" 89 planets.
- Fix: Correct in place.

**Improvements:**
- Split the doc into (a) a short, dated, **claims register** with columns claim / JSON / script / git hash / status (valid, invalid, superseded), and (b) an experiment log. Most of the 1338 lines narrate numbers already in the JSONs. A generated table (one `summarize.py` over the JSON summaries) would cut the doc by more than half and stop drift like 16-16.
- Give every "wins" claim a paired test and an interval, and every detection statistic a null distribution. The cached arrays make this CPU-only.
- Add a UMI column to the narrative. The JSONs already contain UMI for every experiment, and UMI is the subject of the paper under review.

**Paper / referee relevance:**
- **R1/R2 (UMI detection), from the files this doc cites:**

  | Experiment | UMI | biweight | Kind |
  |---|---|---|---|
  | TLS injection, 0.1/0.3/0.5/1 %, 200 TESS | 122/151/167/181 | 128/154/169/185 | blind |
  | TLS on real planets, 949 | 254 | 276 | blind |
  | TLS top-1 / iTLS, 724 | 208 / 217 | 223 / 236 | blind |
  | MES at known ephemeris, ~652 | 242 | 222 | ephemeris given |
  | Tier-1/2 stress (200 stars) | within ±3 pp of biweight (max +3.0 at b = 0.95) | — | ephemeris given |

  Conclusion: no demonstrated detection gain for UMI; R1's rephrasing is required, and R2's scepticism is borne out.
- **R9/R17:** 16-5 (TLS fails or inflates SDE with un-renormalised UMI output), 16-3 (offset spread), 16-12(b) (offset ≈ κσ).
- **R10:** "Q15" is Q17 LC PDCSAP. The real-planet set also mixes 20 short-cadence Kepler files and TESS sectors 3–9 2-min SPOC PDCSAP (09). PDC crowding and CBV corrections need Stumpe 2012/2014 and Smith 2012 citations (§5.2, §9.8, §9.4.1).
- **R6/R7/R18:** no experiment in this doc records Tmag/Kepmag. Join keys exist (09 cross-file).
- **R13:** §9.4 calls a 5000 ppm transit simply "0.5 %". Elsewhere the H-UMI reports call 500–3000 ppm "super-Earth/sub-Neptune", which is 2.4–6.0 R⊕ for a Sun-like star; super-Earths are 131–243 ppm.

---

## `results/hierarchical/HUMI-VALIDATION.md` — 544 lines — untracked (mtime 2026-04-14)

**Role:** The consolidated H-UMI validation report (14 Apr). It covers known-planet recovery, injection recovery, wotan and Kepler comparisons, variable stars, the bottleneck decomposition, parameter and window sweeps, the cascade, uncertainty bootstraps, speed, two bug fixes, and the "Decorrelation Discovery". It is hand-written (no generator script), and `figures/generate_figures.py:fig8_humi_comparison` hard-codes numbers from it (L429–L446).

**Walkthrough:**
- `L1–L9` Header: 2026-04-14, RX 9060 XT / ROCm 7.2, TESS s6 + Kepler LC + K2 C5. Defaults: window 0.65 d, cval 3.0, asymmetry 2.0, n_iter 5, flag σ 3.0, "adaptive cascade (2pass+warm on TESS, 1pass on Kepler)". These match `hierarchical_detrend` (L1676–L1696) and the gate `residual_scatter < 0.005 and W >= 100` (L1851).
- `L13–L58` **§1 Known planets.**
  - 801 planets: H-UMI 20.2 % / 536 wins; welsch 37.9 / 140; biweight 36.9 / 98; savgol 59.8 / 27 [✓ `benchmarks/results/known_planet_recovery_all_methods.json`: `overall_wins`, `n_valid_all5 = 801`].
  - By mission: TESS 15.8/18.2/20.8/55.2; Kepler 21.7/39.7/38.6/60.3. By depth: 24.7/14.0/15.2 for H-UMI.
  - H-UMI vs UMI 572/247/7 of 826 (recomputed 571/248/7).
  - **UMI is absent from the all-method table** (16-18).
- `L62–L91` **§2 Injection (100 TESS s6 stars, P ∈ [1, 10] d, T ∈ [2, 6] h, box).**
  - UMI 32.9/25.4/13.4/3.4/1.7/0.3 vs H-UMI 20.8/11.5/5.7/2.1/1.0/0.2 [✓ `injection_recovery.json`, 14 Apr].
  - Bias ppm: UMI −147/−249/−245/−149/−151; H-UMI −59/−44/−38/−36/−35 [✓ from `*_median_bias_pct` × depth].
  - "A 1000 ppm transit is measured as 956 ppm by H-UMI vs 751 ppm by UMI".
- `L95–L112` **§3 wotan comparison (1000 stars, P = 3 d, T = 3 h).** The UMI/H-UMI columns match `wotan_vs_hierarchical.json`, but the wotan columns come from two sources (verifier recount). The 0.5/1/5 % rows (biweight/welsch 5.1/1.8, 0.8/0.7, 0.1/0.1) match `results/method_comparison.md`, not the JSON (4.1/0.9, 0.4/0.3, 0.0/0.0). The 0.1 % row (19.3/16.9) matches the JSON, not the md (20.5/18.5). See 16-27. "Best single-pass detrender at 0.05–0.3 % (the super-Earth and sub-Neptune regime)" (R13). "At 0.5 %+ welsch is marginally better but 75x slower".
- `L116–L131` **§4 Kepler (1000 LC stars, P = 5 d, T = 4 h).** UMI 16.9/7.7/3.0/1.2/0.6 vs H-UMI 11.4/5.7/2.9/1.2/0.6 [✓ `kepler_umi_vs_hier.json`]. The cascade gate disables the cascade at W = 33.
- `L135–L165` **§5 Variable stars (200 loaded, bottom and top quartile by raw IQR, 50 each).** Quiet 7.1/5.0, 2.3/2.1, 0.9/0.9, 0.5/0.4; variable 58.1/59.7, 38.2/34.6, 29.3/20.2, 25.2/15.5 [✓ `variable_star_test.json`]. The residual-RMS regression is omitted (16-19).
- `L169–L184` **§6 Bottleneck (oracle mask).** A 22.9/14.6/7.2/2.3; B 16.2/8.7/4.5/1.8; celerite-ideal 12.1/6.3/3.2/1.4 [✓ `bottleneck_decomposition.json` (n = 75–84 of 100); celerite from `celerite_comparison.json`]. "Detection accounts for ~5.9 of the ~8.3 pt gap (71 %)" (16-20).
- `L188–L214` **§7 Parameter sweep (144 configs, W = 0.65).** Heatmap at flag 3.0 (mostly ✓; see 16-21). Key findings, including "No aggressive mode needed: H-UMI default beats UMI aggressive at every depth" (16-21).
- `L218–L243` **§8 Window.** Fine sweep 0.50–0.70 d [✓ `fine_window_sweep.json`]. RMS check 12119/12257/13875 and 535/535/548 ppm [✓ `window_variable_regression.json`]. "W = 0.65 d is the Pareto optimum".
- `L247–L263` **§9 N-pass cascade.** Table [✓ `accuracy_npass.json`]. "2pass+warm is the optimum" (16-21). Passes 4 and above diverge (4pass 28.1/22.4 …).
- `L267–L279` **§10 Accuracy options.** Baseline 15.4/9.7, cascade 14.1/8.2, warm 14.8/8.7, … [✓ `accuracy_options.json`].
- `L283–L299` **§11 Layer-3 options.** Long-window median, multi-harmonic, spline, iterative. **No stored JSON** (only `varstar_layer3_*.py` scripts). The "baseline variable 0.1 %" here is 41.6 %, against 59.7 % in §5 for the same 50 stars.
- `L303–L338` **§12 Uncertainty bootstrap (30 stars, 100 realizations).**
  - Test 1 σ_emp/σ_pred 1.79/1.84/2.08 [✓ `correlation_bootstrap.json` `test1_median`], "Corrected by sigma_calibration = 2.0".
  - Test 2 "lag-1 ρ = 0.01 … diagonal noise model is sufficient" (16-17).
  - Test 3 depth σ ratio 0.95/0.88/0.75 [✓ `depth_uncertainty_bootstrap.json`]. The stored `correlation_bootstrap.json` `test3_median_ratio` is ≈ 0.022 for every subset, which points to a bug in the first script's version of the test.
- `L342–L386` **§13 Speed.**
  - Per-layer single star 2.4/3.7/0.8/1.0/3.0 = 10.4 ms (13.5 with the cascade).
  - Batched 5.6/2.5/2.3/2.2 ms at B = 1/10/50/100.
  - Cross-method: H-UMI **5.4** ms batched (47×), UMI 3.1 (82×), savgol 6.0, biweight 253, welsch 420. Batched H-UMI is 2.2 vs 5.4 ms (16-21).
  - Optimisation table: 59.2 → 10.4 ms.
- `L390–L412` **§14–15 Bug fixes.** Layer-2 over-flagging (71 % → 0.3–0.8 % after flagging L1 trend vs polynomial). UMI fallback VRAM leak (~14 GB) fixed with `del` + `empty_cache`, "bit-identical … peak 7.6 GB".
- `L416–L525` **§16 "The Decorrelation Discovery".**
  - Motivation (shared-window correlation; "a reported 4-sigma detection might actually be 1-sigma").
  - Hypothesis ρ(i,j) = local × chunk × global; "the predicted ρ ~ 0.998 at lag 1, while the empirical ρ ~ −0.02".
  - Tables of lags 1–300 for 30 quiet/mid stars (200 realizations) and 30 "most pathological" stars.
  - Causes (layers "give each point a unique weight vector"). Consequences ("No GP correction needed", "When the BLS reports a transit at 5-sigma, it really is 5-sigma", "No other sliding-window detrender has this property"). See 16-17.
- `L529–L544` Summary table (accuracy, bias, wins, per-point uncertainty "Yes (calibrated to 2x)", residual correlation "White", no NaN edges, speed 3.1 vs 5.4 ms, 82× vs 47×).

**Issues:**

### 16-17 🔴 The "decorrelation discovery" is an artefact of an i.i.d. residual bootstrap. The repo's own Monte-Carlo shows lag-1 ρ ≈ 0.9.
**Verification:** ✅ Verified in substance, with corrected numbers.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/16-17.py` (CPU). (A) Stored MC, relative to the centre index, at lag +1/+5/+10/+50: flat 0.961/0.954/0.958/0.876, rotator 0.835/0.830/0.830/0.691. (B) Re-running the MC design on the **current** `hierarchical_detrend` (60 white-noise realisations, flat trend, L = 4000, 2 min) gives a trend-error ρ of **0.998**/0.989/0.974/0.662 at lag 1/5/10/50 (σ_trend-err 153 ppm). Wotan biweight gives 0.998/0.986/0.971/0.907 (65 ppm). The current code does not decorrelate either. (C) The `correlation_bootstrap.py` design (i.i.d. resampled residuals, re-detrend, correlate `det_boot`) on the same star gives ρ = +0.13/+0.21/+0.12/−0.04 for H-UMI and +0.05/+0.19/+0.10/+0.04 for wotan biweight at the same lags. All of these lie within the ±0.13 sampling noise of 60 resamples, and the expected value is about ρ_trend·σ_trend²/(σ_trend²+σ_white²) ≈ 0.02. The test cannot tell H-UMI from biweight. No script or JSON for the doc's lag 1–300 tables exists in `benchmarks/` or `results/`. 🔴 is proportionate: the repo's own MC and the current code both falsify "white residuals" and "no red-noise inflation".
- `correlation_bootstrap.py` L140–L150 resamples residuals i.i.d. and correlates `det_boot` at probe points.
- In the stored JSON, `test2_correlation_diffs` is empty for the quiet subset, and mid/variable hold only repeated lag-238/236 entries with `rho_an = 0.0`.
- `test3_median_ratio` is ≈ 0.022.
- The audit's MC figures were mis-indexed. 0.90/0.83 are row-0 entries (index 1950/4950 vs +25, i.e. lag 25), and 0.62/0.40 are lag 100. Relative to the centre index (2000/5000), the empirical trend-error ρ is **0.96/0.84 at lag 1** (analytic 0.997) and **0.88/0.69 at lag 50** (analytic 0.86). The evidence bullet below is corrected, and the conclusion is stronger.
- Caveat: a trend-error σ of about 80–100 ppm against 1000 ppm white noise means per-cadence residual ρ stays small. The correlated component matters for in-transit averages and depth σ (MC σ_emp/σ_pred = 1.7–2.3).
- Location: [HUMI-VALIDATION.md:L443-L517](../results/hierarchical/HUMI-VALIDATION.md#L443-L517), [L321-L327](../results/hierarchical/HUMI-VALIDATION.md#L321-L327), [L541](../results/hierarchical/HUMI-VALIDATION.md#L541)
- Evidence:
  - The generator ([correlation_bootstrap.py:L135-L150](../benchmarks/hierarchical/correlation_bootstrap.py#L135-L150)) runs `boot_residuals = rng.choice(residuals[finite], …, replace=True)`, then `f_boot[finite] *= (1.0 + boot_residuals)`, re-detrends, and correlates `det_boot` at probe points. `det_boot[i]` is dominated by the freshly drawn i.i.d. residual at i, so ρ ≈ 0 **for any detrender, including wotan**. The test cannot measure trend-error correlation.
  - Its 50 probes are about 239 cadences apart. Lags 1–100 map onto the centre probe and are skipped, and lag 200 maps to the next probe, so the stored JSON has only lags **236/238** (none for the quiet subset), and each value repeats.
  - The lag-1…300 tables (200 realizations) have no stored artefact.
  - `results/hierarchical/correlation_mc_flat.json` / `_rotator.json` (8 Apr) come from 200 independent noise realisations, correlating trend errors (`samples[r, k] = trend_np[idx] - true_trend[idx]`, [correlation_mc.py:L108-L110](../benchmarks/hierarchical/correlation_mc.py#L108-L110)). Relative to the centre index they give an empirical lag-1 ρ of **0.96 (flat) / 0.84 (rotator)** against the analytical 0.997, and 0.88 / 0.69 at lag 50 against 0.86 (verifier recomputation). That is close to the factored model the report calls "qualitatively wrong".
- Why it matters: "White residuals", "diagonal noise model" and "no red-noise inflation needed" support MES validity (findings §2.1, §7.3), Neyman–Pearson optimality of the LD/weighted LRT (§9.2, §9.10), the GLS "diagonal fast path" (§9.12), the `hierarchical.py` docstring (L46–L49) and design selling point #5. "No other sliding-window detrender has this property" was never tested.
- Fix: Retract §16. Measure trend-error covariance with the MC design (inject known noise on a known trend and re-detrend) for H-UMI, UMI and biweight. Compute the residual autocorrelation of real out-of-transit data (time-averaged β factor, Winn/Carter). Restore the correlated model where it is supported.

### 16-18 🟠 UMI is dropped from the all-method known-planet table, although the JSON has it and it beats biweight
**Verification:** ✅ Verified exactly, all recomputed from `known_planet_recovery_all_methods.json`.
- `methods` lists four methods, and every row carries `UMI_err`.
- Over the 793 planets valid for all five methods, the medians are UMI 29.2 (TESS 18.3 / Kepler 31.5) and biweight 36.9 (20.8 / 38.6).
- Head-to-head UMI beats biweight 504–282. Five-way wins: H-UMI 468 / UMI 130 / welsch 97 / biweight 75 / savgol 23.
- Four-way pool: UMI 424 of 803; TESS welsch 38, UMI 35.
- Location: [HUMI-VALIDATION.md:L21-L39](../results/hierarchical/HUMI-VALIDATION.md#L21-L39), [L536](../results/hierarchical/HUMI-VALIDATION.md#L536)
- Evidence:
  - `known_planet_recovery_all_methods.json` → `methods: ["HUMI","biweight","welsch","savgol"]`, but every `per_planet` row has `UMI_err`.
  - Recomputed over the 793 planets valid for all five methods: UMI median **29.2 %** (TESS 18.3, Kepler 31.5) vs biweight 36.9 (20.8, 38.6).
  - UMI beats biweight head-to-head **504–282**. With UMI in the pool, wins are H-UMI 468, **UMI 130**, welsch 97, biweight 75, savgol 23.
  - The summary row "Known planet wins (vs all others) — UMI: —" hides this (09-36).
- Why it matters: The paper's 802-planet claim is about UMI. The same untracked JSON is its provenance: pooling UMI/biweight/welsch/savgol reproduces the manuscript (UMI 424 of 803 wins vs the paper's 425/802; TESS UMI 35 vs welsch 38, exactly as in preprint L402–L405). Yet the H-UMI report shows only H-UMI in that role. H-UMI also runs at a 0.65-d window against 0.5 d for UMI and wotan (10-14).
- Fix: Add UMI to every table and run all methods at equal window lengths (or report both). Version `known_planet_recovery_all_methods.json` (and its script) as the provenance of manuscript §3.3, since R12 asks for that section to be renamed.

### 16-19 🟡 The report omits H-UMI's 17 % higher residual scatter and its 0.1 % regression on variable stars
**Verification:** ✅ Verified omission; the inference is overstated (severity adjusted: was 🟠). `variable_star_test.json` `rms_summary` gives quiet 510 vs 597 ppm (−17.0 %) and variable 11 161 vs 12 986 ppm (−16.4 %); §5 reports neither. But `variable_star_test.py` L131–L132 computes RMS about **1.0**, not about each star's median. That RMS absorbs the baseline offset, which is larger for H-UMI (null median −664 vs −444 ppm; ≈ 0.65σ vs 0.41σ adds about 10 % of RMS by itself). H-UMI also includes edge cadences that UMI returns as NaN. The "≈ 17 % S/N cost" does not follow, and MAD-based MES favours H-UMI. The 0.1 % variable-star row (59.7 vs 58.1, n = 50) is a 1.6-pp difference.
- Location: [HUMI-VALIDATION.md:L135-L165](../results/hierarchical/HUMI-VALIDATION.md#L135-L165), [L538-L539](../results/hierarchical/HUMI-VALIDATION.md#L538-L539)
- Evidence:
  - `variable_star_test.json` `rms_summary`: quiet UMI 510 ppm vs H-UMI **597 ppm** (`rms_reduction_pct` −17.0); variable 11 161 vs **12 986 ppm** (−16.4).
  - The variable-star 0.1 % row shows H-UMI 59.7 vs UMI 58.1 (worse); the text calls it "struggle equally".
- Why it matters: For detection, per-cadence scatter enters the S/N directly. A 17 % higher RMS costs about 17 % in S/N, which is consistent with H-UMI's blind-search deficit (09) and contradicts the "wins on every axis" narrative.
- Fix: Report RMS (and CDPP at 1 h) for every method in every comparison.

### 16-20 🟠 Mixed configurations, parameters tuned on the evaluation stars, and survivorship across configs
**Verification:** ✅ Verified.
- At 0.1 %: `fine_window_sweep` 0.65 d = 14.63; `accuracy_npass` 1pass = 11.12; `param_sweep` a2/c3/f3 = 8.56 (n = 92).
- `param_sweep` uses a fixed P = 3 d, T = 3 h, unlike the random geometry of the others. Its n at 0.1 % ranges from 87 to 95.
- `method_comparison_1k.json` "hierarchical" = 14.9. `humi_aggressive.json` H-UMI default (cval 5.0, W 0.65) = 11.96.
- PHASE-3 L155 itself flags the different celerite geometry.
- Location: [HUMI-VALIDATION.md:L169-L184](../results/hierarchical/HUMI-VALIDATION.md#L169-L184), [L188-L214](../results/hierarchical/HUMI-VALIDATION.md#L188-L214), [L247-L279](../results/hierarchical/HUMI-VALIDATION.md#L247-L279)
- Evidence:
  - The same 100 TESS s6 stars (seed 42) give "H-UMI at 0.1 %" as 14.63 (`fine_window_sweep`, cval 5), 11.12 (`accuracy_npass` 1pass), 9.70 (`accuracy_options` baseline) and 8.56 (`param_sweep` a2/c3/f3). The versions and cvals differ and are not stated side by side.
  - The 1000-star set gives 14.9 % (`method_comparison_1k.json`, 8 Apr) → 12.0 % (PHASE-3, 9 Apr) → 11.96 % (`humi_aggressive`, cval 5) → 9.1 % (13 Apr), with the window, cval and cascade tuned on those same stars in between.
  - §6 combines the 1-pass config (14.6 %) with celerite-ideal from a different injection geometry (PHASE-3 L155 says so) to derive "71 %".
  - Per-config n varies (87–100 of 100 in `param_sweep`; 75–84 in the bottleneck), so each config is scored on a different surviving subset.
- Why it matters: The reported H-UMI accuracy is an in-sample optimum with no held-out validation, so its advantage over UMI and wotan, whose settings were fixed earlier, is optimistic.
- Fix: Freeze parameters, then evaluate on held-out stars or sectors (e.g. sectors 7–12, or Kepler). Score all configs on the intersection of valid stars.

### 16-21 🟡 Several stated numbers disagree with the JSONs they cite
**Verification:** ✅ Verified, except that the UMI-aggressive bullet is refuted.
- `param_sweep.json`: a2/c3/f3 = 8.56, a2/c2.5/f3 = 8.19, a3/c3/f3 = 8.10, a3/c3/f2.5 = 7.90.
- Five-depth averages: 2pass 5.99, 2pass+warm 6.04, 1pass+warm 6.05.
- Batched speed: 2.2 ms (L367) vs 5.4 ms (L373).
- UMI aggressive: `humi_aggressive.json`'s "H-UMI default" is the **old** cval = 5 config. The 14-Apr default (cval 3; `wotan_vs_hierarchical.json`, same 1000 stars and geometry) gives 16.8/9.1/3.5/2.1/1.1/0.2 against UMI aggressive's 17.75/11.26/4.33/2.71/1.46/0.42. That is a win at every depth, so L214 holds, although no single JSON documents it.
- Location: [HUMI-VALIDATION.md:L199-L207](../results/hierarchical/HUMI-VALIDATION.md#L199-L207), [L214](../results/hierarchical/HUMI-VALIDATION.md#L214), [L256-L262](../results/hierarchical/HUMI-VALIDATION.md#L256-L262), [L364-L373](../results/hierarchical/HUMI-VALIDATION.md#L364-L373)
- Evidence:
  - "The default (asym=2, cval=3) … (8.2% at 0.1%)": `param_sweep.json` gives **8.56** (8.19 is cval 2.5). The heatmap cell a3/c3 shows 7.9, but f = 3.0 gives 8.10 (7.9 is f = 2.5).
  - ~~"H-UMI default beats UMI aggressive at every depth": `humi_aggressive.json` has UMI aggressive (α = 10, c = 2.5) at **17.75/11.26 %** vs H-UMI default 18.03/11.96 % at 0.05/0.1 %.~~ *Refuted by the verifier.* That JSON's "H-UMI default" is the pre-13-Apr cval = 5 config. Against the cval = 3 default (16.8/9.1 %), the claim holds, but no single artefact records the comparison.
  - "2pass+warm is the optimum": the 5-depth averages are 2pass 5.99, 2pass+warm 6.04, 1pass+warm 6.05 (a tie). 2pass is better at 0.05 %; 2pass+warm wins only on bias.
  - Batched speed: "2.2 ms" at B = 100 vs "5.4 ms (batched)" in the cross-method table.
- Fix: Regenerate the tables from the JSONs, and state the selection criterion (bias) explicitly.

### 16-22 🟡 The uncertainty statements are stale and conflict with the later calibration
**Verification:** ✅ Verified. HUMI-VALIDATION L319 and L540 say 2.0 / "calibrated to 2x". `CorrelationStructure.sigma_calibration = 1.279` (`hierarchical.py` L106). `uncertainty_calibration.json` gives `calibration_factor_95` = 1.184. `sigma_constant_sweep.json` gives `optimal_k_for_median_ratio_1.0` = 1.3007. Findings §9.11 gives 1.310 at α = 2.
- Location: [HUMI-VALIDATION.md:L317-L319](../results/hierarchical/HUMI-VALIDATION.md#L317-L319), [L540](../results/hierarchical/HUMI-VALIDATION.md#L540)
- Evidence: "Corrected by sigma_calibration = 2.0" and "Per-point uncertainty: Yes (calibrated to 2x)". The code now uses 1.279 after Tier 4c (`hierarchical.py` L106). PHASE-3 quotes 1.184. `sigma_constant_sweep.json` finds 1.3007 optimal on real Kepler. `sigma_asymmetry_sweep.json` gives 1.310 at α = 2. The later GLS bootstrap finds analytical depth σ low by about 30 % (findings §9.12), against "within 5–12 %" here (Test 3).
- Fix: Add a dated "superseded by findings §9.9–§9.12" note and one table of calibration constants with their provenance.

**Improvements:**
- Generate this report from the JSONs (extend `benchmarks/hierarchical/summarize.py`), so numbers cannot drift and UMI columns cannot be dropped silently.
- Merge §3 with `wotan_vs_hierarchical.md` and delete the latter (16-27).

**Paper / referee relevance:**
- **R3 (window vs duration), recomputed from `injection_recovery.json` (random T14 2–6 h, W = 0.5 d):**

  | Depth | T14 2–3 h | 3–4 h | 4–5 h | 5–6 h |
  |---|---|---|---|---|
  | 0.1 %, UMI | 11.9 % | 16.8 % | 27.3 % | 32.7 % |
  | 0.1 %, H-UMI | 6.3 % | 10.4 % | 8.2 % | 13.3 % |
  | 0.2 %, UMI | 7.0 % | 10.3 % | 16.4 % | 20.0 % |

  n = 22–26 per bin. The paper's fixed 3-h benchmark hides this nearly threefold degradation. It is the quantitative answer R3 asks for, and it argues for a duration-scaled window.
- **R11 (larger error for shallow transits):** UMI's median absolute bias is roughly constant, at −147/−249/−245/−149/−151 ppm for 0.05–1 % depths (§2). The relative error therefore scales as 1/depth. That explains the counter-intuitive trend in the paper's Fig. 2 better than "noise" alone.
- **R13:** "the super-Earth and sub-Neptune regime" for 0.05–0.3 % (L111). For R★ = R☉, 500 ppm is 2.4 R⊕ and 3000 ppm is 6.0 R⊕, so these are sub-Neptunes to Neptunes. Super-Earths (1.25–1.7 R⊕) are 131–243 ppm.
- **R10:** TESS sector 6 2-min SPOC PDCSAP, Kepler LC PDCSAP, K2 campaign 5 (header L6).
- **R7/R18:** the quiet/variable split is by raw-flux IQR, not magnitude. No magnitude stratification exists.

---

## `results/hierarchical/PHASE-3-SUMMARY.md` — 326 lines — untracked (mtime 2026-04-09 14:21)

**Role:** The Phase-3 validation report with seven exit gates (G2–G8). It was generated by `benchmarks/hierarchical/summarize.py` (L41, L775) and then **hand-edited**. The hand edits are the "v2 update" note, §3.11 (not emitted by the generator), the §3.9/§3.10 headline wording, and the fixed timestamp "2026-04-09T02:00:00". The generator does emit §3.9 (L410) and §3.10 (L538), but with different text (verifier correction). It is superseded by HUMI-VALIDATION.md five days later, but not marked as such.

**Walkthrough:**
- `L1–L11` Header, hardware, data. The v2 note says the window moved 0.5 → 0.65 d "via detection-agnostic variant sweep (Section 3.11)", plus the VRAM fix.
- `L15–L29` **§3.1 Injection (100 stars).**
  - UMI 32.9/25.4/13.4/3.4/1.7/0.3 vs Hier **24.1/17.5/9.4/3.5/1.7/0.4**, with bias columns.
  - The current `injection_recovery.json` (14 Apr) has Hier 20.8/11.5/5.7/2.1/1.0/0.2; the file was overwritten.
  - T3.1.1 and T3.1.5 PASS.
- `L31–L45` **§3.2 Known planets.** 827 valid: UMI 30.2 vs Hier 29.0; wins 380/446; per mission and per depth [✓ `known_planet_recovery.json`, 8 Apr]. Deep: UMI wins 36/33.
- `L47–L71` **§3.3 Variable stars.**
  - Quiet 7.1/5.4 (0.1 %), then regressions at 0.2–1 %. Variable 58.1/48.4, 38.2/33.9, 29.3/18.6, 25.2/15.8.
  - "+25.5 % average, positive at every depth". The current JSON shows 58.1 → **59.7** at 0.1 %.
- `L73–L107` **§3.4 Multi-mission (100 stars each).**
  - TESS 21.0/20.1, 2.8/2.7, 1.3/1.3 [✓ `multi_mission_injection.json`], 7.44 vs 7.18 ms, labelled "(1.0x slower)".
  - Kepler 9.0/9.0, 1.1/1.3, 0.6/0.7.
  - K2 **120.2/109.6, 44.5/47.8, 41.0/27.8 %**.
  - "All 3 missions process correctly: PASS" (16-26).
- `L109–L122` **§3.5 Uncertainty calibration.** 1 409 313 points; raw coverage 91.3/94.2/95.5 % at 68/95/99; calibrated 92.0/95.0/96.1; factor 1.184 [✓ `uncertainty_calibration.json`]. PASS (16-24).
- `L124–L134` **§3.6 "Per-Star Bias Correction".** 500 stars, 0.1 % transits: UMI −182 ppm, IQR 271; Hier −170, IQR **292** [✓ `bias_correction.json`]. PASS at "< 200 ppm" and "IQR < 800 ppm" (16-26).
- `L136–L175` **§3.8 celerite.**
  - Three variants (vanilla ML; clipped ρ = 10 d; ideal ρ = 20 d with known mask). Errors at 0.1 %: UMI 18.8, Hier 19.9, vanilla 78.7, clipped 27.2, ideal **6.3** [✓ `celerite_comparison.json`, n = 84–93].
  - Speed per call: UMI 6.5, Hier 19.4, vanilla 43.1, clipped 5.8, ideal 2.2 ms.
  - Note: celerite-ideal "requires running BLS first (~30 s/star) … 4-5 orders of magnitude" higher "than what's shown here". Relative to celerite's own 2.2 ms, 30 s is ≈ 4.1 orders, so the arithmetic roughly holds (verifier correction; relative to UMI's 6.5 ms it is 3.7). The "~30 s/star" BLS cost is not measured anywhere, and UMI also needs BLS/TLS downstream.
- `L177–L213` **§3.9 wotan (1000 stars).**
  - Hier 12.0/1.9/0.9/0.2; UMI 15.7/2.4/1.2/0.3; wotan from `method_comparison_1k.json`.
  - Speeds (UMI 3.2, Hier 16.9 single / 6.2 batched, biweight 253, welsch 420, lowess 473, median 55).
  - "**Hierarchical is the best single-step detrender at every depth**" (16-25).
- `L216–L237` **§3.10 Kepler.** Hier 12.1/5.8/2.6/1.1/0.5 vs UMI 16.9/7.7/3.0/1.2/0.6, "wins at every Kepler depth". The current JSON gives 11.4/5.7/2.9/1.2/0.6 (ties at 0.5 and 1 %). Speeds: UMI 1.1 single / 2.0 batched, Hier 21.6 / 0.55. The current JSON has UMI batched 4.73 and Hier batched 0.20.
- `L240–L280` **§3.11 Window optimisation.**
  - Bottleneck table [✓]. The variant sweep table's "**V4 W=0.65d**" row is 21.6/14.4/7.2/2.7 (16-23).
  - "Why V4 wins" (a 3-h transit is 25 % of W = 361 but "~18 % of W = 469").
  - Variable-star RMS check.
- `L283–L312` **§3.7 Final comparison table**, placed at the end, out of order.
- `L314–L326` **Exit criteria**: G2–G8 all PASS, "7/7".

**Issues:**

### 16-23 🟠 The winning "V4 W = 0.65 d" row is the 0.70-d variant. The default was chosen from a mislabelled sweep.
**Verification:** ✅ Verified. `variant_sweep.json` has `V4_window_0p7d` with `window_length_days` 0.7 and 21.62/14.37/7.2/2.66. `fine_window_sweep.json` has 0.65 d = 22.87/14.63/7.24/2.27. Ninety cadences are 19.2 % of 469 and 17.8 % of 505. The table sits at PHASE-3 L259–L269 and "Why V4 wins" at L271–L273.
- Location: [PHASE-3-SUMMARY.md:L259-L271](../results/hierarchical/PHASE-3-SUMMARY.md#L259-L271)
- Evidence:
  - The doc shows "**V4 W=0.65d** | **21.6%** | **14.4%** | **7.2%** | **2.7%** | **BEST at all depths**".
  - `variant_sweep.json` names that variant `V4_window_0p7d` with `window_length_days: 0.7`, `cval: 5.0` and values 21.62/14.37/7.2/2.66. `fine_window_sweep.json` gives 0.65 d = 22.87/14.63/7.24/2.27.
  - The rationale "only ~18 % of W = 469 (0.65 d)" is also wrong: 90/469 = 19.2 %, whereas 90/505 = 17.8 % is the 0.70-d value.
- Why it matters: The default window, one of H-UMI's two main tuning changes, is justified by a table whose winning row belongs to a different window.
- Fix: Relabel the row, and state that 0.65 d was chosen as a compromise because 0.70 d fails the variable-star RMS gate (+14.5 %).

### 16-24 🔴 Gate G6, "95 % CI coverage", does not test uncertainty calibration
**Verification:** ✅ Verified. `uncertainty_calibration.py` L150–L156 computes `residual = trend_inj[ok] - trend_ref[ok]` over `~in_tr`, the reference being a detrend of the same flux without the injection. `uncertainty_calibration.json` gives raw coverage 0.913/0.942/0.955 at 68/95/99 % and factor 1.184. The G6 row is at L322, not L323; anchor fixed.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/16-24.py` and `audit/_recheck/16-24_mc.py`, plus a reading of `uncertainty_calibration.py` L119–L156, where `residual = trend_inj[ok] - trend_ref[ok]` and `trend_ref` is H-UMI on the un-injected flux. I ran the current code on CPU on 3 synthetic LCs with a known trend; its `uncertainty` is now on the per-cadence scale, 790–990 ppm. The G6 metric gives 68/95/99 % coverage of 1.000/1.000/1.000, 1.000/1.000/1.000 and 0.966/0.990/0.994. Coverage of the **true** trend with the same σ is 0.801/1.000/1.000, 0.661/1.000/1.000 and **0.409/0.582/0.682** (1 % rotator). G6 stays near 1 whatever the true calibration. `trend_inj` equals `trend_ref` bit-for-bit at 52/36/10 % of out-of-transit points, and the rest differ by ≪ σ, because the global layers couple slightly. The same-day (8 Apr) MC gives σ_emp/σ_pred = 1.71 (flat) and 2.27 (rotator). That implies true Gaussian coverage of 0.44/0.75/0.87 and 0.34/0.61/0.74, against G6's stored 0.913/0.942/0.955 and "factor 1.184". 🔴 is proportionate.
- Location: [PHASE-3-SUMMARY.md:L109-L122](../results/hierarchical/PHASE-3-SUMMARY.md#L109-L122), [L306-L307](../results/hierarchical/PHASE-3-SUMMARY.md#L306-L307), [L322](../results/hierarchical/PHASE-3-SUMMARY.md#L322)
- Evidence:
  - [uncertainty_calibration.py:L150-L156](../benchmarks/hierarchical/uncertainty_calibration.py#L150-L156) computes `residual = trend_inj[ok] - trend_ref[ok]` at out-of-transit points, the "true value" being the trend of the *uninjected* light curve. Far from the injected transit the two inputs are identical, so the residual is ≈ 0 and every such point counts as covered.
  - The coverage profile (68 % CI covers 91–92 %, 99 % covers only 95.5–96 %) is the signature of a mixture of exact zeros and heavy tails, not of Gaussian calibration.
- Why it matters: "95 % CI coverage 94.2 %", "calibration factor 1.184" and "Per-point uncertainty: **Yes**" are presented as validation of H-UMI's main selling point. The test measures how locally an injected transit perturbs the trend, not whether σ is right.
- Fix: Retract G6. Calibrate against truth with synthetic light curves (known trend plus known noise), or with the Monte-Carlo design of `correlation_mc_*.py`, and report coverage at several levels plus a QQ plot.

### 16-25 🟠 The headline numbers were overwritten by later runs, several "wins" contradict the tables, and a generator re-run would erase the hand edits
**Verification:** ✅ Verified, with one evidence correction.
- `injection_recovery.json` (14 Apr) gives H-UMI 20.8/11.5/5.7.
- `variable_star_test.json` gives 59.7 at 0.1 %.
- `kepler_umi_vs_hier.json` gives ties at 0.5/1 %.
- The §3.9 table contradicts its own headline.
- `summarize.py` *does* emit §3.9/§3.10 (L410, L538), but its generated headline (L521) reads "best single-step detrender **at 0.1% depth** … At deeper depths (≥0.5%), welsch wotan edges out hierarchical". The md's "at every depth" is therefore a hand edit that turned a correct caveat into an overclaim.
- Location: [PHASE-3-SUMMARY.md:L3](../results/hierarchical/PHASE-3-SUMMARY.md#L3), [L21-L28](../results/hierarchical/PHASE-3-SUMMARY.md#L21-L28), [L64-L69](../results/hierarchical/PHASE-3-SUMMARY.md#L64-L69), [L185-L213](../results/hierarchical/PHASE-3-SUMMARY.md#L185-L213), [L237](../results/hierarchical/PHASE-3-SUMMARY.md#L237)
- Evidence:
  - §3.1 Hier 24.1/17.5/9.4 vs the current `injection_recovery.json` 20.8/11.5/5.7.
  - §3.3 "positive at every depth" vs the current `variable_star_test.json` (0.1 %: 58.1 → 59.7).
  - §3.10 "wins at every Kepler depth" vs the current JSON (ties at 0.5/1 %).
  - §3.9 "Hierarchical is the best single-step detrender at every depth" vs its own table: 0.5 % welsch **0.9** vs 1.9; 1 % biweight 0.4, welsch 0.3, lowess 0.3 vs 0.9; 5 % biweight 0.0 vs 0.2.
  - "Generated: 2026-04-09T02:00:00" is hand-set; `summarize.py` writes `datetime.now()` (L41). It does not produce §3.11 or the v2 note, and it words §3.9 differently (see the Verification line).
- Why it matters: None of the Phase-3 numbers can be regenerated. Readers cannot tell which figures are current.
- Fix: Mark the file superseded by HUMI-VALIDATION.md. Archive the result JSONs per run (date-stamped, with git hash) instead of overwriting.

### 16-26 🟠 The gates cannot fail usefully: K2 "PASSes" at 120 % error, and the bias gate is passed by UMI too although no correction exists
**Verification:** ✅ Verified. PHASE-3 L101–L107 shows K2 at 120.2/109.6 %, and G5 says PASS. `bias_correction.json` has UMI −182.3 ppm (IQR 270.9) and Hier −169.9 ppm (IQR 292.1). `hierarchical.py` L205–L216 says `bias_correction` is always zero. L312 claims K2 support.
- Location: [PHASE-3-SUMMARY.md:L97-L107](../results/hierarchical/PHASE-3-SUMMARY.md#L97-L107), [L124-L134](../results/hierarchical/PHASE-3-SUMMARY.md#L124-L134), [L318-L326](../results/hierarchical/PHASE-3-SUMMARY.md#L318-L326)
- Evidence:
  - G5 "All 3 missions process correctly: PASS" with K2 median errors of 120.2/109.6 % at 0.1 % and 44.5/47.8 % at 0.5 %. K2 thruster systematics are not handled by either method.
  - G7 "Hier |median bias| < 200 ppm: PASS" at −170 ppm, while UMI's −182 ppm also passes. Hier's IQR (292 ppm) is *larger* than UMI's (271).
  - The section title "Per-Star Bias Correction" refers to a correction that is always zero (`hierarchical.py` L205–L216).
- Why it matters: "7/7 gates passing" overstates readiness. K2 support is claimed in the final table (L312).
- Fix: Define gates relative to baselines (e.g. "IQR < UMI IQR", "K2 error < X %"), and report K2 as unsupported until detrending against pointing systematics exists.

**Improvements:** Delete this file, or reduce it to a pointer, once HUMI-VALIDATION.md is regenerated. The celerite section is the most valuable part (see below) and should move into HUMI-VALIDATION.

**Paper / referee relevance:**
- **GP comparison (manuscript §4.6):**
  - Measured celerite costs are 2.2–43 ms per call (16-2). The paper's "minutes per star" should be replaced.
  - With a known transit mask, celerite gets **6.3 %** error at 0.1 % against UMI's 18.8 % (§3.8). Without a mask (clipped), UMI is better (27.2 %).
  - That is the accurate framing: GP accuracy needs prior transit information, while UMI is mask-free.
- **R9/R17:** §3.6 shows UMI's depth bias for 0.1 % injections is −182 ppm with IQR 271 ppm over 500 stars. This is a per-star spread, not a constant.

---

## `results/hierarchical/wotan_vs_hierarchical.md` — 39 lines (no trailing newline) — untracked (mtime 2026-04-13 19:29)

**Role:** Script-generated summary (`benchmarks/hierarchical/add_hier_to_wotan_comparison.py` L322–L345) of the 1000-star TESS comparison: UMI, five wotan-family methods and H-UMI, with a speed table. It is the source of fig8's hard-coded panel A.

**Walkthrough:**
- `L1–L3` Title. The header claims "Same 1000 real TESS sector 6 stars … Hierarchical column added in 2026-04-13; **wotan/UMI columns from the original UMI paper validation**."
- `L5–L14` Error table at depths 0.05–5 %. UMI 22.3/15.7/4.9/2.4/1.2/0.3; H-UMI 16.8/9.1/3.5/2.1/1.1/0.2; biweight 23.5/19.3/12.7/4.1/0.4/0.0 [✓ `wotan_vs_hierarchical.json`].
- `L16–L27` Speed: UMI 3.4, H-UMI 13.3 single / 5.37 batched, biweight 253 (74.4×), median 55, welsch 420, lowess 473, savgol 6.0.
- `L29–L37` Ranking at 0.1 %.
- `L39` "hierarchical vs the wotan biweight … Both methods are single-step … so they are apples-to-apples."

**Issues:**

### 16-27 🟠 The "apples-to-apples" comparison uses unequal windows and mixed provenance, and the header contradicts the JSON it was written from
**Verification:** ✅ Verified. The header (L3) and the JSON `notes` contradict each other. `method_comparison_1k.json` accuracy keys are 0.001/0.005/0.01/0.05 only, and its 0.05/0.3 % wotan values match `results/method_comparison.md`. Speeds combine a fresh GPU run with historical CPU values.
- Additional finding (verifier): HUMI-VALIDATION §3 (L102–L109) mixes sources *within one table*. Its 0.5/1/5 % wotan cells (5.1/1.8, 0.8/0.7, 0.1/0.1) come from `method_comparison.md`, while this file and its JSON show 4.1/0.9, 0.4/0.3 and 0.0/0.0 for the same stars.
- Location: [wotan_vs_hierarchical.md:L3](../results/hierarchical/wotan_vs_hierarchical.md#L3), [L39](../results/hierarchical/wotan_vs_hierarchical.md#L39)
- Evidence:
  - The header says "wotan/UMI columns from the original UMI paper validation". The JSON note written by the same script says "UMI and hierarchical numbers were computed by this script in a single fresh run … The historical UMI number in that file (12.7%) disagrees with the published markdown (15.8%) — we don't know why".
  - The 0.05 % and 0.3 % wotan values do not exist in `method_comparison_1k.json` (depth keys are only 0.001/0.005/0.01/0.05). They come from `results/method_comparison.md`.
  - H-UMI runs at W = 0.65 d and cval 3 with its cascade, while wotan runs at 0.5 d (10-14).
  - Speeds mix a fresh GPU run with historical CPU timings.
- Why it matters: This comparison feeds fig8 and the "H-UMI best at 0.05–0.3 %" claim. It is not apples-to-apples. The unexplained 12.7 % vs 15.8 % UMI discrepancy also touches the **submitted paper's** headline 15.8 % (batch 07).
- Fix: Re-run wotan at 0.65 d as well, or H-UMI at 0.5 d. Store all columns from one run. Resolve and document the 12.7 % vs 15.8 % UMI discrepancy before the revision.

**Improvements:** Fold into HUMI-VALIDATION §3 and delete. Its only unique content is the speed table, which duplicates HUMI-VALIDATION §13.

**Paper / referee relevance:**
- **R11:** UMI's error rises from 0.3 % at 5 % depth to 22.3 % at 0.05 % depth, the same shallow-transit pattern the referee questions (see the R11 note under HUMI-VALIDATION).
- **R13:** these depths are labelled elsewhere as the super-Earth regime.
- The UMI 0.1 % value here (15.7 %, fresh) is the one that agrees with the paper. The committed `method_comparison_1k.json` says 12.7 %.

---

## `docs/superpowers/plans/2026-04-25-accuracy-gap-closure-phase1.md` — 1147 lines — untracked (git-ignored; mtime 2026-04-25 10:13)

**Role:** A superpowers "writing-plans" implementation plan for Phase 1 of closing the accuracy gap: an LD matched-filter detector, a WLS depth estimator, a detection-floor analysis, a validation harness, fig19 and a docs update. It also sketches Phases 2–4. Its code blocks were shipped almost verbatim. Diffing the plan against the shipped files: `detection_floor_analysis.py` differs in 6 lines (comments only) and `ld_detector_validation.py` in 11 (a `det_norm` refactor). `ld_detector.py` and `depth_estimator.py` were later extended by Phase 3 (`a_over_rs`, `gls_depth_fit`).

**Walkthrough:**
- `L1–L9` Header: requires subagent-driven development; goal (LD-shape mismatch plus detection floor; σ and Bayesian work deferred); architecture (two pure consumer modules plus a harness on the same 100-planet "Q15" cohort); tech stack (batman, TLS, Pool).
- `L13–L21` Scope. Phase 2 σ (11 % → < 5 % spread), Phase 3 GLS, Phase 4 Bayesian. "Phase 1 produces measurable detection-count improvement (+1–3 detections expected)".
- `L23–L36` File table (8 creates, 2 modifies).
- `L40–L262` **Task 1, detection floor.**
  - The script (L51–L197) builds a KIC index for `*2013131215648*`, runs a live `nstedAPI` cumulative query (kepid, period, depth, duration, time0bk), and loads PDCSAP with `SAP_QUALITY == 0`.
  - σ_cad = 1.4826·MAD of out-of-transit **undetrended** normalised flux (L150); N_in = span/P × T/cadence; MES_theo = depth·√N_in/σ; `below_floor` if < 7.1.
  - It runs through the Celix interpreter (L202). Expected: 400–500 usable, 50–150 below the floor, median 10–20 (L204–L211).
  - Step 3 cross-references `tier4a_shape_aware.json` for "recall on the detectable subset … the paper-defensible detection rate" (L213–L243). Step 4 is a commit.
  - L46 mentions "132 not-detected planets"; the 100-cohort has 59.
- `L266–L446` **Task 2, `ld_detector.py`.**
  - Three tests: template depth at centre, correct epoch beats wrong epoch with > 7, NaN handling.
  - `ld_template` uses batman quadratic LD with a/R★ from T14 (min 3) and b → inclination.
  - `ld_matched_filter` computes LRT = Σ(−d·(f−1)/σ²)/√Σ(d²/σ²) and n_in (|d| > 1e-6). Then a commit.
- `L450–L615` **Task 3, `depth_estimator.py`.** Three tests (5 % recovery, σ scaling, NaNs). `wls_depth_fit` computes the unit-depth shape (reference depth 0.01), α̂ = Σ(s(f−1)/σ²)/Σ(s²/σ²), σ_α, χ² and n_eff. Then a commit.
- `L619–L884` **Task 4, harness.**
  - `load_planets(n)` takes the first n rows with files. H-UMI runs at `cadence_minutes=29.4`, with `segment_id` all 0.
  - Box MES uses MAD σ on the median-normalised detrended flux. The LD LRT uses **σ = unc × 1.279** and the **catalog depth** as template depth (L770–L778). WLS depth is computed with the default LD. The result JSON is written.
  - Expected: box 41, LD 42–44, WLS 10–13 % (L856–L865).
  - **Gate (L867–L868): "If LD LRT detections are ≥ box MES + 1 AND WLS depth error is < 15%, declare SUCCESS … If LD LRT regresses or WLS is no better than box, declare NEGATIVE".**
- `L888–L993` **Task 5, fig19** (two panels; title `"(WLS is {1/ratio:.1f}x better than box)"`, L957–L959). Commit.
- `L997–L1061` **Task 6, docs §9.10 template.** Pre-written claims: "Closes two of the four detection-side gaps and three of the four depth-recovery gaps", and "Together these close the 'box-shape mismatch' and 'robust-statistics inefficiency' gaps" (L1011–L1012, L1039–L1041).
- `L1065–L1121` Roadmap:
  - Phase 2: per-asymmetry × template lookup table, "+2–4 detections" expected.
  - Phase 3: GLS with `CorrelationStructure`, uncertainties "within 5 %" of bootstrap, "Replace `wls_depth_fit` if GLS is bit-identical AND uncertainty calibration is tighter".
  - Phase 4: Bayesian, separate paper.
- `L1125–L1147` Self-review checklist (all ✅/🔜).

**Completion status:**
- **Delivered (untracked, never committed):**
  - T1: `detection_floor.json` with 515 planets, 413 below the floor (80 %, against the expected 10–30 %).
  - T2 and T3: `ld_detector.py` and `depth_estimator.py` with 3 + 3 tests, now 3 + 6.
  - T4: `ld_detector.json` with 89 planets (not 100).
  - T5: fig19; the shipped code fixed the title bug (`generate_figures.py` L1661–L1719).
  - T6: findings §9.10, rewritten rather than using the template.
- **Not executed:** all six commit steps. This is consistent with the user's global no-commit rule, but it means the plan's checkboxes and commit trail do not reflect reality.
- **Phases 2 and 3:** executed (findings §9.11–§9.12), with deviations (per-star calibration instead of a table; GLS not adopted; its uncertainty target was missed at 0.71). **Phase 4:** not started.

**Issues:**

### 16-28 🟠 By the plan's own gate Phase 1 was NEGATIVE, but the findings doc reports it as the "first positive" result, and the plan was never updated
**Verification:** ✅ Verified. Plan L867–L868 sets the AND-gate. `ld_detector.json` gives WLS 21.05 % vs box 17.47 %. The findings doc calls it the "first positive Tier 4/5 result" (L965–L966), and the plan has 24 `- [ ]` and 0 `- [x]`. In fairness, the findings doc does report the WLS failure plainly (L972–L983). The issue is that the post-hoc split of the combined gate is never acknowledged.
- Location: [accuracy-gap-closure-phase1.md:L856-L868](../docs/superpowers/plans/2026-04-25-accuracy-gap-closure-phase1.md#L856-L868), [L21](../docs/superpowers/plans/2026-04-25-accuracy-gap-closure-phase1.md#L21)
- Evidence:
  - The gate says SUCCESS needs "LD LRT ≥ box MES + 1 **AND** WLS depth error < 15 %"; if "WLS is no better than box, declare NEGATIVE".
  - The stored `ld_detector.json` gives WLS **21.05 %** vs box 17.47 %.
  - The findings doc says "**first positive Tier 4/5 result**" (HUMI-NEW-FINDINGS L965–L966).
  - The expected values were far off: WLS predicted at 10–13 %, got 21 %; below-floor predicted at 10–30 %, got 80 %. Every `- [ ]` remains unchecked.
- Why it matters: The gate was relaxed after the fact, which is exactly the pre-registration a plan like this is meant to provide.
- Fix: Add an "Outcome" block to the plan: tasks delivered, gate result NEGATIVE (WLS) / inconclusive (LD, see 16-9), and a link to §9.10.

### 16-29 🟠 Methodological flaws specified in the plan were shipped verbatim
**Verification:** ✅ Verified, with (c) recounted.
- Plan L770: `sigma_for_ld = unc_np * 1.279`. L772: `depth_ref = pl["depth_ppm"] * 1e-6`. L150: σ from undetrended normalised PDCSAP. L411: `(f - 1.0)`. L732/L744: `cadence_minutes=29.4` with `segment_id` all zeros. L805–L806: both statistics at 7.1.
- The plan code differs from the shipped `detection_floor_analysis.py` only in comments.
- (c) Recount matching rows by (KIC, period): 62 below the floor, 19 detected by box MES and 26 by LD LRT (the audit said 21).
- Location: [accuracy-gap-closure-phase1.md:L150](../docs/superpowers/plans/2026-04-25-accuracy-gap-closure-phase1.md#L150), [L411-L419](../docs/superpowers/plans/2026-04-25-accuracy-gap-closure-phase1.md#L411-L419), [L770-L778](../docs/superpowers/plans/2026-04-25-accuracy-gap-closure-phase1.md#L770-L778), [L805-L806](../docs/superpowers/plans/2026-04-25-accuracy-gap-closure-phase1.md#L805-L806)
- Evidence:
  - (a) `sigma_for_ld = unc_np * 1.279` against box MES using MAD σ, then `lrt_det = … >= MES_THRESHOLD` with the same 7.1. The comparison is decided by σ scale (median ratio 1.22; 16-9).
  - (b) The template uses the **catalog depth** and known epoch (`depth_ref = pl["depth_ppm"] * 1e-6`). It is evaluated at the true ephemeris, not searched, so "detection" means "S/N at the answer".
  - (c) The floor σ comes from undetrended PDCSAP (`np.abs(f[out_tr] - …)`, L150). In the cohort, 19 of 62 "below-floor" planets are detected by box MES, and 26 by LD LRT (verifier recount; cf. 09-39).
  - (d) `ld_matched_filter` hard-codes a baseline of 1 (`(f - 1.0)`, L411). With un-renormalised UMI/H-UMI output, the offset (≈ −0.4 to −0.65σ) biases the statistic by δ·Σd/σ² / √(Σd²/σ²). The harness hides this by dividing by `d_med`, but the library function does not (05).
  - (e) No null or false-alarm runs are planned for either statistic. The harness also hard-codes `cadence_minutes=29.4` and `segment_id = 0` (09-32).
- Fix: Plan a null (shuffled-ephemeris) run per statistic, a common σ, re-centring inside the detector (or a fitted baseline term, e.g. a 2-parameter WLS), and a floor computed from detrended residuals.

### 16-30 🟡 Plan code and text nits
**Verification:** ✅ Verified. The L957–L959 title uses `{1/ratio:.1f}x better`, which prints "0.8x better" for ratio 1.205. The shipped `generate_figures.py` L1713 has `verdict = "WLS WORSE" if ratio > 1.0 …`. L351 and L525 cite "Section 7.4 of docs/HIERARCHICAL-DETRENDING.md", which does not exist. L1011–L1012 and L1039–L1041 pre-write conclusions. L46 says "132 not-detected", while the 100-planet cohort has 59 non-detections by box MES (41 detected).
- Location: [accuracy-gap-closure-phase1.md:L46](../docs/superpowers/plans/2026-04-25-accuracy-gap-closure-phase1.md#L46), [L349-L352](../docs/superpowers/plans/2026-04-25-accuracy-gap-closure-phase1.md#L349-L352), [L957-L959](../docs/superpowers/plans/2026-04-25-accuracy-gap-closure-phase1.md#L957-L959), [L1011-L1012](../docs/superpowers/plans/2026-04-25-accuracy-gap-closure-phase1.md#L1011-L1012)
- Evidence:
  - The fig19 title `f"(WLS is {1/ratio:.1f}x better than box)"` would print "0.8x better" for the actual (worse) result; the shipped code has `verdict = "WLS WORSE" if ratio > 1.0 …`.
  - The docstring cites "Section 7.4 of docs/HIERARCHICAL-DETRENDING.md", which does not exist.
  - The §9.10 template pre-writes its conclusions ("Closes two of the four detection-side gaps").
  - "132 not-detected planets" does not match the 100-planet cohort (59).
  - Every run command hard-codes the Celix interpreter path.
- Fix: For future plans, keep conclusions out of templates and point to an env variable instead of an absolute interpreter path.

**Improvements:** For the superpowers workflow, add a mandatory "Outcome" section to every plan and spec (date, gate verdict, artefacts, deviations), and flip `Status: draft` to `done` / `abandoned`. That would have caught 16-28 and 16-33 to 16-35.

**Paper / referee relevance:**
- **R1/R2:** the floor analysis (as fixed) is the right tool for "which planets were detectable at all", as a function of magnitude-dependent σ.
- **R17:** (d) above is a concrete instance of a zero-mean matched filter broken by UMI's offset.

---

## `docs/superpowers/specs/2026-04-21-tls-detection-comparison-design.md` — 110 lines — untracked (git-ignored; mtime 2026-04-21)

**Role:** Design spec for the first **detection** experiment: "Does TorchFlat's asymmetric detrending (UMI, H-UMI) produce more transit detections downstream than wotan's robust methods … when fed into TLS?" It is implemented by `benchmarks/tls_detection_comparison.py` (09).

**Walkthrough:**
- `L1–L4` Title and question.
- `L6–L11` Motivation: depth recovery is a proxy, and detection count is what matters.
- `L15–L19` Data: 200 TESS s6 stars via `load_stars()` from `injection_recovery.py`, the same stars for all methods.
- `L21–L26` Box injection, P = 3.0 d, 3.0 h, depths 0.1/0.3/0.5/1.0 %.
- `L28–L35` Methods: UMI (α = 2), H-UMI (W = 0.65 d), biweight and welsch at 0.5 d. Cached `.npy` files.
- `L37–L39` Null runs: 800 TLS runs, with any SDE ≥ 7 counted as a false alarm.
- `L41–L45` TLS over [0.5, 20] d, default grid, `Pool(10)`.
- `L47–L51` Criterion: SDE ≥ 7 AND period within 1 %.
- `L53–L57` Compute: 4000 TLS runs, ~3.5 h, detrending ~2 min.
- `L59–L84` Output schema `tls_detection.json` (per_run, null_runs, summary).
- `L86–L91` Figure `fig9_tls_detection` (bars plus false-alarm rate).
- `L93–L104` Risks: box vs TLS template; "If the null runs show excessive false alarms at SDE=7, we may need to bump higher"; 1 % tolerance; spawn context and per-worker reseed; save progress every 100 runs.
- `L106–L110` Non-goals: CETRA, TLS parameter variation, a raw-PDCSAP baseline.

**Execution status:**
- The study ran. `tls_detection_merged.json` (the canonical `tls_detection.json` was later overwritten by a filtered run with zeros for UMI/H-UMI; 09-3) gives biweight ≥ welsch ≥ UMI > H-UMI at every depth. Null SDE ≥ 7: UMI 35, H-UMI 32, biweight 48, welsch 43 of 200.
- The figure `fig9_tls_detection` exists as a function (`generate_figures.py` L1358) but is not called from `__main__`, and no `fig9_*` file exists in `figures/`.
- The false-alarm contingency was not applied.
- The spec did not anticipate the median-normalisation failure (16-5) or the GPU-path bug (findings §6.2).

**Issues:**

### 16-31 🟠 The spec'd experiment ran and answered its question negatively, but the answer was never recorded. Its figure and contingency were dropped, and the design has comparability gaps.
**Verification:** ✅ Verified.
- `tls_detection_merged.json` summary: at 0.1 %, biweight 128 > welsch 124 > UMI 122 > H-UMI 107. False-alarm rates are 0.175/0.16/0.24/0.215.
- The canonical `tls_detection.json` (21 Apr 21:19) has zeros for UMI/H-UMI.
- `fig9_tls_detection()` exists at `generate_figures.py` L1358, but `__main__` never calls it and no `fig9_tls_detection.*` exists in `figures/`.
- The script uses `window_length=0.5` for wotan (L137, L168), and `--n-workers` defaults to 6 (L436).
- Location: [tls-detection-comparison-design.md:L3-L4](../docs/superpowers/specs/2026-04-21-tls-detection-comparison-design.md#L3-L4), [L29-L33](../docs/superpowers/specs/2026-04-21-tls-detection-comparison-design.md#L29-L33), [L86-L91](../docs/superpowers/specs/2026-04-21-tls-detection-comparison-design.md#L86-L91), [L97-L98](../docs/superpowers/specs/2026-04-21-tls-detection-comparison-design.md#L97-L98)
- Evidence:
  - The question is "Does TorchFlat's asymmetric detrending … produce more transit detections". The answer in the data is **no**: 0.1 %: biweight 128, UMI 122, H-UMI 107. It appears in no doc (16-8).
  - The spec says "If the null runs show excessive false alarms at SDE=7, we may need to bump higher". The measured false-alarm rates are 16–24 %, and no higher threshold was applied (batch 09 recomputed a matched false-alarm rate of 20/200).
  - H-UMI runs at W = 0.65 d while biweight and welsch run at 0.5 d.
  - There is one period, one duration (3 h) and one sector, and no magnitude is stored (09-7).
  - The spec says `Pool(10)`; the script defaults to 6.
- Why it matters: This design is the closest thing in the repo to what R1/R2 ask for, and its result is the evidence the referee needs (with the caveats of 09-1/09-2).
- Fix: Write a one-paragraph outcome into the spec and the findings doc. Re-run with equal windows, gap segmentation (09-1), P/T14 grids spanning 1–13 h (R3), stars stratified by Tmag (R2/R7), and matched false-alarm thresholds. Then generate fig9.

**Paper / referee relevance:** R1, R2, R3, R7 and R17 (null runs) all apply directly. This spec plus fixes is the natural template for the revision's detection experiment.

---

## `docs/superpowers/specs/2026-04-24-autocorrelation-penalty-design.md` — 162 lines — untracked (git-ignored; mtime 2026-04-24 18:13)

**Role:** Tier 4(b) spec. It aims to whiten H-UMI residuals so TLS SDE improves, staged A (AR(1) post-pass) → B (Savitzky–Golay) → C (in-kernel AR penalty).

**Walkthrough:**
- `L1–L3` Title, "Status: draft · 2026-04-24".
- `L5–L14` Context: TLS SDE assumes white residuals; H-UMI "preserves correlated non-planet structure … inflating the residual autocorrelation".
- `L16–L20` Goals: close the SDE gap while preserving MES/LRT/depth; staged gates.
- `L22–L27` Non-goals: no kernel rebuild unless A/B pass; MES regression no worse than −3.
- `L29–L37` Success table: SDE 21 → ≥ 24; MES ≥ 38; depth ≤ 20 % (fail > 25 %).
- `L39–L60` Variant A: r = det − 1, ρ₁ = Σ r_i r_{i−1}/Σ r_i²; whiten if |ρ₁| > 0.1. Rationale: "preserves transit signal at lag 0 but attenuates low-frequency correlated noise". 30 min effort.
- `L62–L83` Variant B: Savitzky–Golay with "window ∝ correlation length". 1–2 h.
- `L85–L118` Variant C: an IRLS weight modulation `w_corr = 1 − λ` for same-sign neighbour runs. Multi-day; "C is not credibly in-session".
- `L120–L133` Decision tree. `L135–L141` Files touched. `L143–L148` Harness extends `shape_aware_validation.py`.
- `L150–L156` Risks (the threshold keeps clean stars unaffected; W ≫ N_in for B). `L158–L162` Out of scope.

**Execution status:** A and B were run (`tier4b_autocorr.json`). A: MES 19, SDE 15, depth 53.3 %. B: MES 29, SDE 23, depth 32.5 %. Both **fail** the gates. B used a fixed window of 51 and polyorder 2, not "∝ correlation length". C was abandoned. The plumbing (`autocorr_whiten`) remains in `hierarchical_detrend`.

**Issues:**

### 16-32 🟡 The spec's premise contradicts HUMI-VALIDATION §16, its Variant A rationale is wrong, and its status was never closed
**Verification:** ✅ Verified. L3 says "Status: draft". The garbled sentence is at L10–L12, and the "preserves transit signal at lag 0" rationale at L50–L51. `autocorr_penalty_validation.py` L24 hard-codes `autocorr_savgol_window: 51`, and the library default is `max(5, W // 4)` (`hierarchical.py` L1922–L1923), not a correlation-length rule. `tier4b_autocorr.json` shows A = 19 MES / 15 SDE / 53.3 % and B = 29 / 23 / 32.5 %.
- Location: [autocorrelation-penalty-design.md:L3](../docs/superpowers/specs/2026-04-24-autocorrelation-penalty-design.md#L3), [L7-L12](../docs/superpowers/specs/2026-04-24-autocorrelation-penalty-design.md#L7-L12), [L50-L53](../docs/superpowers/specs/2026-04-24-autocorrelation-penalty-design.md#L50-L53), [L67-L68](../docs/superpowers/specs/2026-04-24-autocorrelation-penalty-design.md#L67-L68)
- Evidence:
  - The spec says "H-UMI preserves correlated non-planet structure that biweight absorbs, inflating the residual autocorrelation". HUMI-VALIDATION §16 claims H-UMI residuals are white. Both cannot be true, and the spec does not reconcile them.
  - The sentence "reducing TLS SDE's numerator/denominator ratio in H-UMI's favor less than it should" is garbled.
  - "Pure linear filter; preserves transit signal at lag 0": AR(1) prewhitening maps a box of depth D to (1−ρ)D plus an ingress spike, i.e. 60 % depth loss at ρ = 0.6, as the findings doc later works out (§9.7).
  - B's design ("window ∝ correlation length") was not implemented.
  - The status is still "draft".
- Fix: Add an outcome block (A/B fail, C abandoned), correct the rationale, and cross-reference 16-17.

**Improvements:** Delete the `autocorr_whiten` plumbing from `hierarchical_detrend` (L1692–L1695, L1914–L1924). The experiment is closed, and the options widen the public API with two known-harmful modes.

---

## `docs/superpowers/specs/2026-04-24-layer1-calibrated-sigma-design.md` — 220 lines — untracked (git-ignored; mtime 2026-04-24 15:56)

**Role:** Tier 4(c) spec. Remove the "spurious" 0.6745 factor from Layer 1's `unc` output (c1), add a transit-flag-aware σ post-pass (c2), validate with a synthetic bootstrap and GPU/CPU parity, re-run the weighted LRT, and update `sigma_calibration`.

**Walkthrough:**
- `L1–L3` Title, draft status.
- `L5–L23` Context: `sigma_calibration = 2.0` because the bootstrap measured 1.8–2.1×; LRT ∝ 1/σ; calibrate at source.
- `L25–L37` Goals (c1), (c2), (c3) with a median σ_out/σ_true target ≈ 1.0, and the weighted-LRT follow-through.
- `L39–L49` Non-goals: do not touch `scale`; σ "already comes from Layer 1 (contrary to some descriptions in prior docs)"; no IRLS loss rewrite.
- `L51–L62` File table with line anchors (kernel .cu 294–295, HIP 299–300, `hierarchical.py` 350, 1425–1435, 87), plus deleting the cached `.pyd`.
- `L64–L96` Math: 0.6745 is Φ⁻¹(0.75); "For a half-normal distribution E[X² | X > 0] = σ² … **no additional factor**"; predicted 1.48×. Remaining bias from (1) asymmetric IRLS, "a second-order effect", and (2) flagged cadences.
- `L98–L113` (c2) post-pass design (vectorised, ≪ 1 ms).
- `L115–L172` Validation:
  - Bootstrap on 3 templates × σ ∈ {500, 1000, 3000} ppm × 100 stars, L = 14k. Targets ~0.50 → ~0.70 → ≥ 0.90.
  - Parity < 1e-4. Regression `ld_injection_depth.py` within 0.2 % absolute. Weighted-LRT at 7.1 plus a "recalibrated threshold that matches the same false-alarm rate on out-of-transit windows".
  - Default update rule.
- `L174–L189` Order of work (12 steps, ending "Update … Section 9.6. Commit").
- `L191–L199` Risk table. `L201–L209` Out of scope. `L211–L220` Success criteria (≥ 0.90; 1e-4 parity; regression within 0.2 %; LRT ≥ 65, ideally ≥ 70).

**Execution status (findings §9.9):**
- (c1) and (c2) implemented (`hierarchical.py` L376–L382, L1601; kernel L294–L299).
- Bootstrap run with 50 stars at L = 10 000: 0.782, target **missed**.
- Parity 5.9 %, **missed**. Regression run **skipped**.
- The threshold was set by median ratio, not a false-alarm match (16-9). LRT 68 ≥ 65 but < 70.
- The default became 1.279. The doc section is 9.9, not 9.6.

**Issues:**

### 16-33 🟠 Most success criteria were missed yet the work is reported as done, and the "second-order" IRLS effect is actually the whole residual and the source of the baseline offset
**Verification:** ✅ Verified.
- Spec L95–L96 calls the effect "a second-order effect". The Gaussian integral gives an upper-RMS/σ of 0.780 at a +0.65σ shift and 0.853 at +0.41σ. `sigma_calibration_test.json` has a grand median of 0.7818, constant across 500/1000/3000 ppm, which fits a pure location-shift mechanism.
- Criteria at L213–L220: ≥ 0.90 missed; 1e-4 parity missed (5.9 %); regression run skipped. The bootstrap ran 50 stars at L = 10 000, not 100 at 14 k.
- The findings doc does say "What didn't work", so "reported as done" applies to the unchecked criteria, not a hidden failure.
- Location: [layer1-calibrated-sigma-design.md:L80-L96](../docs/superpowers/specs/2026-04-24-layer1-calibrated-sigma-design.md#L80-L96), [L135-L140](../docs/superpowers/specs/2026-04-24-layer1-calibrated-sigma-design.md#L135-L140), [L162-L165](../docs/superpowers/specs/2026-04-24-layer1-calibrated-sigma-design.md#L162-L165), [L211-L220](../docs/superpowers/specs/2026-04-24-layer1-calibrated-sigma-design.md#L211-L220)
- Evidence:
  - The spec calls the IRLS distortion "a second-order effect". The half-normal identity E[X²|X>0] = σ² holds only when residuals are taken from the **true** centre.
  - Audit check: with the location at +0.65σ (H-UMI, α = 2, cval 3), the upper-RMS/σ ratio is 0.780, which is the entire measured 0.782. At +0.41σ (UMI's α = 2, c = 5) it is 0.853.
  - Criteria "median(σ_out/σ_true) ≥ 0.90", "parity within 1e-4" and "regression within 0.2 %" were missed or skipped. The false-alarm-matched threshold was replaced by a median ratio.
- Why it matters: The location shift that forces the 1.279 constant is the same mechanism as the R17 baseline offset (16-5), so it is the first-order effect. Treating it as a σ bookkeeping issue hid that link. Its size scales with α and cval, so any change to the UMI defaults changes both σ and the offset.
- Fix: Add an outcome block listing each criterion as pass or fail. Model the shift k(α, c) analytically: the ratio at α = 2 is 0.853 for UMI and 0.78 for H-UMI. Correct σ *and* the baseline together by re-centring the residuals on the out-of-transit median before computing the upper RMS.

**Paper / referee relevance:**
- R9/R17: this spec, together with 16-12(b), quantifies the location shift behind the −451 ppm: ≈ 0.41σ for UMI.
- The manuscript's `s = 0.6745·σ_upper` scale (preprint L154) is a deliberate MAD-matching convention (consistent with wotan's c = 5 on MAD). The "spurious 0.6745" argument here applies only to H-UMI's `unc` output. It should not be read as a defect in UMI's scale.

---

## `docs/superpowers/specs/2026-04-24-shape-aware-asymmetric-bisquare-design.md` — 245 lines — untracked (git-ignored; mtime 2026-04-24 17:31)

**Role:** Tier 4(a) spec. It replaces the scalar α with per-cadence `asymmetry_per_point` in Layer 1's informed pass: A (flag-modulated), B (dip run-length), C (in-kernel second-derivative shape detector).

**Walkthrough:**
- `L1–L3` Title, draft status.
- `L5–L22` Context: uniform α = 2 at kernel L269. SDE paradox numbers 233 vs 276 (949) and 192 vs 223 (724) [✓].
- `L24–L36` Goals and non-goals (do not regress MES/LRT, "+5 %" post-calibration; depth; no cascade rebuild).
- `L38–L47` Success table on **724 planets**: SDE ≥ 200; MES ≥ 268; blind LRT ≥ 100; "Depth recovery median err (0.3 %) **H-UMI 4.9 %**" ≤ 6 %.
- `L49–L88` Shared architecture: a `layer1_informed(..., asymmetry_per_point=None)` signature; the kernel reads the per-cadence α; the first pass keeps scalar α; the harness runs 724 planets × 4 variants.
- `L90–L120` Variant A: `torch.where(transit_flags, 1.0, 2.0)`. "Layer 2's transit flagging IS a box-shape detector". 2–3 h.
- `L122–L160` Variant B: run-length of below-trend cadences; SHORT = W//10; α 1.0 for short and 2.5 for long runs. Half a day to a day.
- `L162–L204` Variant C: peak / mean |f''| shape score. Multi-week. "C's implementation will be paused at the 'kernel stub compiles' milestone".
- `L206–L224` Decision tree. `L226–L232` Risks. `L234–L239` Out of scope. `L241–L245` Reporting: `tier4a_<variant>.json` and a single Section 9.7.

**Execution status:**
- Executed on the **100-planet "Q15" cohort**, not the 724 cohort. Blind LRT and 0.3 % depth metrics were not run.
- A is identical to baseline; B gives MES −3 and SDE −2. Both fail.
- C was abandoned without the promised kernel stub.
- Plumbing exists (`hierarchical.py` L232, L263, L402–L461, L1688–L1824).
- The output is one file, `tier4a_shape_aware.json`, and the doc section is 9.6.

**Issues:**

### 16-34 🟡 Executed against a different cohort and metrics than specified, the baseline value is mislabelled, and the status was never closed
**Verification:** ✅ Verified.
- Spec L45: "H-UMI 4.9%". `results/method_comparison.md` L12 has UMI 4.9 % at 0.3 %; `wotan_vs_hierarchical.json` has hierarchical 3.5.
- Gates are on 724 planets (L42–L45), but `tier4a_shape_aware.json` has 100 planets.
- The C-scaffold point is weak: the execution plan (L222–L223) makes the scaffold conditional on "only if time remains". Low severity is right.
- Location: [shape-aware-asymmetric-bisquare-design.md:L38-L47](../docs/superpowers/specs/2026-04-24-shape-aware-asymmetric-bisquare-design.md#L38-L47), [L199-L204](../docs/superpowers/specs/2026-04-24-shape-aware-asymmetric-bisquare-design.md#L199-L204), [L241-L245](../docs/superpowers/specs/2026-04-24-shape-aware-asymmetric-bisquare-design.md#L241-L245)
- Evidence:
  - The table row reads "Depth recovery median err (0.3%) | H-UMI 4.9%". No stored H-UMI value at 0.3 % is 4.9 % (`wotan_vs_hierarchical.json`: 3.5 %; `fig1_ld_injection.json`: 30.7 %). 4.9 % is **UMI's** 0.3 % value in `results/method_comparison.md`.
  - The gates are defined on 724 planets (SDE 192 → ≥ 200) but were judged on 100 (21).
  - The promised C scaffold ("kernel stub compiles") does not exist.
- Fix: Add an outcome block and correct the baseline row. Remove `shape_aware*` kwargs from the public signature if Tier 4a is closed; `asymmetry_per_point` can stay internal.

---

## `docs/superpowers/specs/2026-04-25-crowdsap-and-tier5-design.md` — 123 lines — untracked (git-ignored; mtime 2026-04-25 08:35)

**Role:** A two-part spec. Phase 1 stratifies the existing Kepler cohort by header CROWDSAP to "confirm" the synthetic crowding result. Phase 2 is a Tier-5 non-iterative SVD CBV pre-pass before H-UMI.

**Walkthrough:**
- `L1–L14` Title, draft, task table (1–2 h / 3–5 h).
- `L16–L42` Phase 1:
  - Goal: confirm "2.3× better than biweight at 75 % contamination" on real targets.
  - Approach: read CROWDSAP from the Q15 [sic] header for the 724 planets; bins HIGH ≥ 0.95, MED 0.85–0.95, LOW < 0.85; MES per bin from the cached arrays.
  - Deliverables: script, JSON, figure, §9.4 paragraph.
  - Success: "**≥ 30 planets in each of the LOW and MED bins**", with the advantage growing with contamination.
- `L44–L103` Phase 2:
  - Scope: non-iterative; N quiet trainers, normalise, SVD top K = 4–8, regress and subtract.
  - Architecture: `torchflat/cbv.py` (`build_basis`, `cotrend`); `hierarchical_detrend(..., cbv_basis=)`; benchmark with **200 quiet trainers**, K = 8, 100 planets.
  - Gates: SDE ≥ 24 (fail < 21); MES ≥ 38; depth ≤ 18 % (fail > 22 %).
  - Honest-scope statement.
- `L105–L112` Out of scope (TESS bulge, iterative CBV, …). `L114–L123` Checklist (8 unchecked items).

**Execution status:**
- Phase 1 was run (`crowdsap_kepler.json`): 426 usable; bins 388/31/7, with per-method n of 342/28/6. The power criterion **failed**, yet the result is declared confirmed (16-10). A figure exists as fig18.
- Phase 2: `torchflat/cbv.py` exists (`build_cbv_basis`, `cotrend`). `cbv_basis` plumbing in `hierarchical_detrend` was **never implemented**; the benchmark applies `cotrend` externally.
- Trainers are "200 random", not quiet (10-29).
- Results: SDE 18 (fail), MES 36 (fail), depth 20.8 % (between the gates).

**Issues:**

### 16-35 🟠 Phase 1 fails its own power criterion, and its premise ignores PDC's crowding correction. Phase 2 deliverables were silently dropped.
**Verification:** ✅ Verified.
- Spec L40: "≥ 30 planets in each of the LOW and MED bins". `crowdsap_kepler.json` has LOW 7 (usable 6) and MED 31 (usable 28).
- `grep -c cbv_basis torchflat/hierarchical.py` returns 0.
- `tier5_cbv_validation.py` L88–L93 `pick_trainer_files` shuffles random files, although spec L73 says "quiet".
- The spec's `build_basis` shipped as `build_cbv_basis` (`cbv.py` L26).
- PDC's crowding/flux-fraction correction of PDCSAP is standard Kepler processing and matches the premise critique.
- Location: [crowdsap-and-tier5-design.md:L19-L21](../docs/superpowers/specs/2026-04-25-crowdsap-and-tier5-design.md#L19-L21), [L39-L42](../docs/superpowers/specs/2026-04-25-crowdsap-and-tier5-design.md#L39-L42), [L67-L76](../docs/superpowers/specs/2026-04-25-crowdsap-and-tier5-design.md#L67-L76), [L114-L123](../docs/superpowers/specs/2026-04-25-crowdsap-and-tier5-design.md#L114-L123)
- Evidence:
  - The criterion is "≥ 30 planets in each of the LOW and MED bins". The stored counts are LOW 7 (6 usable) and MED 31 (28 usable). Only 1.6 % of the sample has CROWDSAP < 0.85 (`crowdsap_distribution.frac_below_0.85 = 0.0164`).
  - PDCSAP flux has already been corrected for crowding with CROWDSAP/FLFRCSAP by PDC. On PDCSAP the bins differ in field density, not in residual dilution.
  - "`hierarchical_detrend` accepts optional `cbv_basis`": `grep cbv_basis torchflat/hierarchical.py` finds nothing.
  - "Pick 200 quiet trainer KICs": the implementation uses random trainers.
- Why it matters: The spec's own criteria said the real-data "confirmation" cannot be drawn. The unchecked checklist hides which deliverables were abandoned.
- Fix: Add an outcome block: Phase 1 underpowered and inconclusive; Phase 2 negative; `cbv_basis` plumbing abandoned. Test crowding on SAP flux with injected dilution.

**Paper / referee relevance:** R10. Any statement about crowding or CBVs on PDCSAP needs the PDC citations the referee lists (Stumpe et al. 2012, 2014; Smith et al. 2012) and a clear statement that PDCSAP is crowding-corrected.

---

## Cross-file observations

- **Contradictory statements on the same quantity:**

  | Quantity | Statements across files |
  |---|---|
  | UMI baseline offset | "constant −451 ppm" (preprint); "fixed … varies wildly … IQR 1186" (design L481); "≈ 0.9998" (findings §6.1); measured median −444 ppm, IQR 1582 ppm (null caches) |
  | σ calibration constant | 2.0 (HUMI-VALIDATION §12, `weighted_lrt.py`); 1.184 (PHASE-3 §3.5); 1.279 (code); 1.3007 (`sigma_constant_sweep` optimum); 1.310 (asymmetry sweep, α = 2) |
  | Residual correlation | "factored, ρ ≈ 0.95" (design); "white, ρ ≈ −0.02" (HUMI-VALIDATION §16); "correlated structure inflates autocorrelation" (spec 4b); trend-error lag-1 ρ = 0.96 / 0.84 (`correlation_mc_flat` / `_rotator.json`) |
  | biweight speed | 234 ms (preprint) vs 253 ms (all H-UMI docs) |
  | UMI speed | 3.1 / 3.2 / 3.4 / 4.0 / 6.5 ms |
  | Kepler UMI batched speed | 2.0 vs 4.73 ms |

  One provenance-tracked "constants and headline numbers" table would remove most of these conflicts.
- **What was abandoned, and where it still shows:**
  - Per-star bias correction: design Decision 5, selling point #3, PHASE-3 §3.6 title. `bias_correction` is always zero.
  - Factored correlation model: retracted in §16, although the MC data support it.
  - Tier-3 `n_harmonics`/`kepler_prefit`: reverted, but the script still calls them.
  - Tier 4a C and Tier 4b C: never scaffolded.
  - `cbv_basis` plumbing: never built.
  - fig9 TLS detection figure: function exists, never generated.
  - Phase 2 lookup table: replaced by per-star calibration.
  - Phase 3 "replace WLS with GLS": not done.
  - None of the five specs or the plan records these outcomes (all "draft", all boxes unchecked).
- **Dead API surface left behind by closed experiments:** `shape_aware`, `shape_aware_asymmetry_flagged`, `shape_aware_short_run_threshold`, `shape_aware_asymmetry_long`, `autocorr_whiten`, `autocorr_threshold`, `autocorr_savgol_window`, `autocorr_savgol_polyorder` (`hierarchical.py` L1688–L1695). They are all documented as negative. Remove them, or move them into a private experimental helper.
- **Stale code anchors.** Findings §9.9/§9.11 and spec 4c link line numbers that have since moved (`hierarchical.py` 346–354 → 376–382, 1236 → 1601, 1389 → 1362, 1425–1435, 87 → 106). Link by symbol instead.
- **Reproducibility hazards:**
  - (1) `docs/` is git-ignored and `results/hierarchical/` untracked, so none of these reports or specs is versioned.
  - (2) Result JSONs are overwritten in place with no git hash, so PHASE-3 numbers cannot be regenerated (16-25), and the canonical `tls_detection.json` was overwritten with zeros (09-3).
  - (3) All GPU work runs in the external `C:\Users\USER\Desktop\Website\trips-section\Celix\.venv` (torch 2.9.1+rocm). The repo's `.venv312` is `torch 2.4.1+cpu` (findings §6.3).
  - (4) Input FITS for TESS sectors 6–12 lived in `Celix/data/fits/sector_N`, which no longer exists.
  - (5) Planet ephemerides come from a live query to the deprecated `nstedAPI` endpoint.
  - (6) Every stored H-UMI tuning result used the same TESS-s6 stars as the final evaluation (16-20).
- **Duplication.** `PHASE-3-SUMMARY.md` is superseded by `HUMI-VALIDATION.md`, and `wotan_vs_hierarchical.md` duplicates HUMI-VALIDATION §3 and §13. Keep one generated report. The findings doc's narration of JSON numbers should become a generated claims table.
- **UMI is systematically under-reported.** The H-UMI documents drop UMI from the all-method known-planet table (16-18), omit the negative spec'd injection-detection result (16-8), and bold biweight where UMI is best (16-16). For the UMI-only referee response, these files still contain usable UMI evidence:
  - known-planet UMI 29.2 % vs biweight 36.9 %, 504–282 head-to-head;
  - UMI best depth at crowding c ≤ 1;
  - the R3 duration table;
  - the R11 constant-bias explanation;
  - the R17 TLS offset result;
  - null SDE distributions (09).

  They also show there is **no** demonstrated UMI detection gain (R1/R2).

---

## Verification summary

Adversarial pass on 2026-09-22 (Opus 5.5). Every cited line was re-opened. Numbers were recomputed from the stored JSONs and `.npy` caches, and the installed TLS 1.32, wotan and astropy sources were checked. No benchmark, GPU or TLS search was re-run.

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 16-1 | 🟠 medium | ✅ Verified | Status "not yet implemented"; `bias_correction` always zero (L205–L216); Kepler chunk 15 pts, not 24 |
| 16-2 | 🟠 medium | ✅ Verified | celerite 2.2–43 ms/call; preprint L88/L567 say "minutes per star" |
| 16-3 | 🟠 medium | ✅ Verified | UMI null offset median −444 ppm, IQR 1582 (exact recomputation); "1186" not in the paper |
| 16-4 | 🟡 low | ✅ Verified | `Celix/data/fits/sector_6` absent |
| 16-5 | 🔴 high | ✅ Verified | TLS χ² baseline = N when dy=None; SDE=0/NaN path confirmed in source; synthetic SDE numbers not re-run |
| 16-6 | 🔴 high | ✅ Verified | 1-min SC files, cad = 29.4 hard-coded (L264); H-UMI detects 3/26 SC runs vs 13–14 |
| 16-7 | 🔴 high | ✅ Verified | Medians over detections: H-UMI 39.0 < biweight 43.9 < welsch 46.0 < UMI 53.9 |
| 16-8 | 🔴 high | ✅ Verified | Injection-TLS 128/122/107 at 0.1 % never reported; inventory anchor fixed to L1270 |
| 16-9 | 🟠 medium | ✅ Verified | Literal §9.2 rule (ratio of medians 1.362) gives LD **35 vs 40**, stronger than the audit's 42 vs 40 |
| 16-10 | 🟠 medium | ✅ Verified | MED n = 28 usable, CROWDSAP 0.925; c = 0.3 synthetic is parity |
| 16-11 | 🟠 medium | ✅ Verified | Docstring: "eliminating per-star spread by construction" |
| 16-12 | 🟠 medium | ✅ Verified | 0.948× net; 0.3σ → 0.889, 0.65σ → 0.780; anchors stale |
| 16-13 | 🟠 medium | ✅ Verified | `QUARTER = 17`, span 31.8 d; row/KIC duplication confirmed; anchors fixed (L55, L317) |
| 16-14 | 🟠 medium | ✅ Verified | b clamps to 0, T14 ≠ `duration_h` window; H-UMI loses at 1 % and 5 % |
| 16-15 | 🟠 medium | ✅ Verified | astropy order [offset, sin, cos] confirmed; Tier-3 kwargs raise TypeError |
| 16-16 | 🟡 low | ✅ Verified | All nits confirmed; anchor L704 → L703 |
| 16-17 | 🔴 high | ✅ Verified | Numbers corrected: MC trend-error ρ = 0.96/0.84 at lag 1 and 0.88/0.69 at lag 50 (audit had quoted lag-25/lag-100 entries) |
| 16-18 | 🟠 medium | ✅ Verified | UMI 29.2 % vs biweight 36.9 %, 504–282; 4-way pool UMI 424/803 |
| 16-19 | 🟡 low (was 🟠) | ✅ Verified (inference overstated) | RMS is about 1.0, so it absorbs H-UMI's larger baseline offset and its edge points; "17 % S/N cost" does not follow |
| 16-20 | 🟠 medium | ✅ Verified | Same stars give 14.63/11.12/9.70/8.56 across configs; n 87–95 per config |
| 16-21 | 🟡 low | ✅ Verified (one bullet refuted) | 8.56 vs 8.2 etc. confirmed; the UMI-aggressive claim holds against the cval = 3 default (16.8/9.1 vs 17.75/11.26) |
| 16-22 | 🟡 low | ✅ Verified | 2.0 vs 1.279 / 1.184 / 1.3007 / 1.310 |
| 16-23 | 🟠 medium | ✅ Verified | `V4_window_0p7d` = 0.70 d; 90/505 = 17.8 % |
| 16-24 | 🔴 high | ✅ Verified | Residual = trend_inj − trend_ref; anchor L323 → L322 |
| 16-25 | 🟠 medium | ✅ Verified (evidence corrected) | `summarize.py` emits §3.9/§3.10, but its headline says "at 0.1% depth"; "every depth" is a hand edit |
| 16-26 | 🟠 medium | ✅ Verified | K2 120 % PASS; UMI −182 ppm also passes; Hier IQR 292 > UMI 271 |
| 16-27 | 🟠 medium | ✅ Verified (+ new evidence) | HUMI-VALIDATION §3 mixes md and JSON wotan values within one table |
| 16-28 | 🟠 medium | ✅ Verified | AND-gate failed (WLS 21.05 > 17.47); findings reports WLS honestly but relabels LD as "positive" |
| 16-29 | 🟠 medium | ✅ Verified | (c) recount: 19 (box) / 26 (LD) of 62 below-floor detected, not 21 |
| 16-30 | 🟡 low | ✅ Verified | "0.8x better" title bug; nonexistent §7.4 reference |
| 16-31 | 🟠 medium | ✅ Verified | Negative answer unrecorded; fig9 never generated; FA 16–24 % |
| 16-32 | 🟡 low | ✅ Verified | Status draft; Savgol window fixed at 51 |
| 16-33 | 🟠 medium | ✅ Verified | Ratio 0.78 constant across σ, consistent with a pure location shift; parity and regression criteria missed |
| 16-34 | 🟡 low | ✅ Verified | 4.9 % is UMI's value; C scaffold was conditional ("if time remains") |
| 16-35 | 🟠 medium | ✅ Verified | LOW 6 / MED 28 usable; `cbv_basis` absent; random trainers |

**Counts:** 35 issues; 35 verified (16-21 has one refuted sub-bullet, and 16-19 is verified with an overstated inference), 0 refuted, 0 unclear. Final severities: 🔴 high 6, 🟠 medium 21, 🟡 low 8. One severity changed: 16-19, medium → low.

**Walkthrough corrections made in place (spot-checks):**
- Findings §9.3: biweight at P = 50 d is 91.0 in the JSON; the doc prints 90.5.
- Findings §9.10 caveat: 62 planets below the floor, 19 box-MES / 26 LD-LRT detected.
- Findings file inventory: 28 scripts / 22 artefact entries / 11 figures.
- HUMI-VALIDATION §3: mixed wotan provenance.
- PHASE-3 role: the generator emits §3.9/§3.10.
- PHASE-3 §3.8: "4–5 orders" is ≈ 4.1 orders relative to celerite's 2.2 ms.
- R1/R2 table: UMI vs biweight in the stress tests is within ±3 pp, not ±2 pp.
- 16-17: correlation numbers corrected.

**Confirmed spot-checks** (≥ 3 per file):
- Design doc: 7.35 h / 15-point Kepler chunk; L58 60,000×; L481 IQR 1186; `hierarchical_detrend` signature.
- Findings: MES table vs `mes_analysis.json`; Tier-1/2 percentages; top-N 192 → 199; iTLS counts; Tier 1/3/4a/4b/5 summaries.
- HUMI-VALIDATION: §1 wins 536/140/98/27 and head-to-head 571/248/7; §2 bias ppm; §9 n-pass; §12 Test 3 ratios.
- PHASE-3: §3.5 coverage 0.913/0.942/0.955; §3.6 bias −182/−170; §3.8 speeds; §3.10 vs the current JSON.
- wotan: all error cells vs the JSON; 39 lines with no trailing newline.
- Plan: gate text L867–L868; fig19 title L957–L959; 24 unchecked boxes; comment-only diff vs the shipped floor script.
- Specs: line ranges, success tables and status lines; `sigma_calibration_test.json` has 50 stars at L = 10 000.

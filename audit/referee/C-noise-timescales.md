# Cluster C — Timescales, magnitudes, noise metrics, variability (R3, R6, R7, R11, R14, R18, G1)

Triage and revision plan for the OJAp referee report on `overleaf/v2/preprint.tex` (arXiv:2604.06602). The revision is **UMI only**: H-UMI results are not used as evidence below. Results files that include UMI as one of the methods are reused.

Scope rules followed: nothing was edited in the manuscript, bib, figures or code. All numbers below were computed during this triage by CPU-only scripts in [`_scratch/`](_scratch/). They read stored results, FITS headers, NASA Exoplanet Archive / MAST / VizieR queries, and one small numpy simulation. No GPU code ran and no benchmark was re-run. Query date for all web/TAP queries: **2026-09-22 (UTC)**.

## Summary

- **R3: the referee's numbers are correct, and they matter more than the paper admits.** NASA Exoplanet Archive PSCompPars (N = 4,649 planets with `pl_trandur`): median 3.14 h, P90 **6.62 h**, P99 13.5 h, maximum **53.6 h** (EPIC 248847494 b).
  - The default 0.5-d window meets the ≈3×T14 rule of Hippke et al. (2019) only for T14 ≲ 4 h. **33.7 %** of known planets have longer transits.
  - The stored UMI results (α = 2, W = 0.5 d) show a median depth bias at 1000 ppm of −6 % for T14 = 2–3 h, −16 % for 3–4 h, −27 % for 4–5 h and −33 % for 5–6 h.
  - The fused kernel caps W at 512 samples, which is 0.71 d at 2-min cadence.
  - No UMI test with a longer window exists. The "1.5 d for 12 h" advice (L511) is untested.
- **R3/R7 finding the author must act on.** Re-binning the stored 802-planet comparison by duration shows that most of UMI's advantage over biweight comes from transits the fixed 0.5-d window is too short for.
  - T14 < 4 h: median paired difference UMI − biweight is +1.4 / −4.6 / −0.5 pp in the three per-point S/N bins.
  - T14 ≥ 4 h: the same differences are −1.5 / **−10.6 / −19.1 pp**.
  - "Most of the advantage" needs qualifying (corrected on referee-check). The advantage is 2–4× larger at T14 ≥ 4 h, but a significant advantage remains at T14 < 4 h with per-point d/σ = 1–3: win rate 0.68, −4.6 pp, sign-test p = 6×10⁻⁷, N = 186. Say "a large part", not "most".
  - **Decision:** re-run Fig. 5 with duration-matched windows for every method (recommended), or present the result as "UMI tolerates undersized windows better".
- **R6: confirmed with a published model and with our own data.** The Sullivan et al. (2015) / Ricker et al. (2015, Fig. 8) TESS noise relation, in the form parameterised by Stassun et al. (arXiv:1706.00495 v1–v3) and implemented in `ticgen`, gives σ₁ₕ = **203 ppm at T = 10** and **1000 ppm at T = 12.83**, which are exactly the referee's values.
  - SPOC sector-1 headers (N = 1,589) give a 1-h CDPP of ≈1000 ppm at T ≈ 12.3–12.5 and ≈220 ppm at T = 10.
  - The paper's "~1000 ppm per cadence at T~12" is ≈2 mag off (corrected on referee-check; it was "≈3 mag"): 1000 ppm per 2-min cadence occurs at T ≈ 9.8.
  - The paper's TESS evaluation sample has median **T = 9.60** (MAST TIC, 1,000 stars).
  - The Kepler Q5 evaluation sample has median **Kp = 14.64** and a 3-h CDPP of 165 ppm. That is ≈320–400 ppm per 30-min cadence, not "~100 ppm" (corrected on referee-check; it was "≈400 ppm"). CDPP3_0×√6 gives 405 ppm, but the measured point-to-point white noise of the same files is ≈320 ppm (`r14_kepler_var.npy`, first 200 rows).
- **R7: a new stratified run is needed, but existing results already give a preliminary answer.** None of the paper's table/figure outputs stores per-star IDs or noise. The per-planet known-planet records can be joined to magnitudes, and I did this.
  - Kepler: UMI's win rate over biweight is above 0.5 in every Kp bin (0.61–0.69), but the difference is significant only for Kp ≥ 13 (sign-test p ≤ 3×10⁻⁴) (corrected on referee-check; it was "UMI beats biweight in every Kp bin"). Kp < 12 has p = 0.05 and Δ CI [−9.4, 0.0]. Kp 12–13 has p = 0.10, Wilcoxon p = 0.22, and a *higher* median error for UMI (39.6 % against 38.1 %). These bins use the 832-record superset of `known_planet_recovery_all.json` (751 Kepler), not the 802-planet paper set.
  - The gain is concentrated at per-point depth/σ between 1 and 10 (win rate 0.73–0.81). It is absent below 1 (0.49) and negligible above 10 (−0.2 pp).
  - TESS (81 planets): no significant difference except at T ≥ 11.
  - The stratified injection run takes ≈1 h of compute. The TESS S6 FITS files are gone, so **decide: re-download S6, or use the 15,889 local S1 files**. S1 is also disjoint from the α-tuning stars, which fixes audit issue 08-1.
- **R11: the rise in relative error toward shallow depths is mostly an absolute depth deficit that is roughly constant and scales with noise.** It is not a noise-free effect.
  - In the Fig. 2 data itself, UMI α = 2 loses ≈90–150 ppm at every depth from 0.05 % to 5 %.
  - In per-injection data, the deficit is ≈0.08–0.11 σ₂ₘᵢₙ for T14 = 2–4 h and 0.2–0.34 σ for 4–6 h, with Spearman ρ ≈ +0.5 against the star's noise.
  - Relative error therefore scales as σ/d, so it depends on magnitude, as the referee suspected.
  - For α ≥ 2 a floor remains even for 5 % transits. It is a UMI-specific offset artifact (shared with R9/R17).
  - Biweight and α = 1 show no such floor only when the window is long enough (corrected on referee-check). At T14 = 2–3 h (W/T14 ≥ 4) they converge to ≈0. At W/T14 ≤ 3, wotan biweight keeps much larger deficits than UMI: 13.7 % at 5σ for W/T14 = 3, and 48 % at 20σ for W/T14 = 2 (E6).
  - Table 1's 5–100 ppm columns are dominated by stochastic per-star noise (≈40–50 ppm per-star depth noise).
- **R14:** ≈**10 %** of Kepler Q5 targets vary by more than 1 %. This uses the 5–95 % range of 6.5-h-binned PDCSAP flux, measured on 2,735 local targets; 1-d bins give 8.6 %.
  - Literature floor: **≥ 7.0 %** of Kepler main-sequence targets (9,352 of 133,030) have rotational R_per > 1 % (McQuillan et al. 2014; counted from VizieR J/ApJS/211/24).
  - **Important:** the paper's own "variability > 1 %" class in §4.1 is defined by raw std/median > 1 % (`test_systematic.py:117`). It selects faint, noisy stars. Offset/σ_det ≈ 0.43 for both the "normal" (−340/800 ppm) and the "variable" (−7240/16,900 ppm) classes. The −7240 ppm reflects noise, not variability.
- **R18:** PLATO (Rauer et al. 2025, ExA 59, 26) has two relevant samples.
  - P1: ≥15,000 F5–K7 dwarfs and subgiants, V ≤ 11, < 50 ppm in 1 h (≈34 ppm for V < 10), 25-s cadence.
  - P5: ≥245,000 stars, V ≤ 13, mostly 600-s light curves (80 ppm/h at V ≈ 12; worst ≈240 ppm/h).
  - The manuscript's "2-minute cadence" is wrong.
  - Its "20–30σ" divides a depth by per-hour noise, but UMI weights act per cadence: 50 ppm/h is ≈600 ppm per 25-s cadence, so a 0.1 % dip is only ≈1.7σ per point.
  - P5's 600-s light curves have 80 ppm/h (V ≤ 12) to 240 ppm/h (worst case). That is ≈200–590 ppm per 600-s cadence, so a 0.1 % dip is ≈1.7–5σ per point, not ≈8σ (corrected on referee-check). The ≈8σ figure used P1's 50 ppm/h with P5's cadence.
  - At 25 s, a 0.5-d window is 1,728 samples, which exceeds the 512-sample kernel limit and so runs on the slow fallback.
- **G1:** the repo contains no joint detrend-plus-fit or transit masking for UMI (the only masking is inside H-UMI, which is excluded). UMI already supports masking through `valid_mask`: masked cadences are excluded from each window, and the trend is still returned at them. Recommend agreeing, adding a "search vs characterisation" paragraph, and optionally a small masked-vs-unmasked demonstration.
- **Decisions for the author:**
  1. S1 (local, out-of-sample) or re-downloaded S6 for the stratified TESS run.
  2. Duration-matched windows in the known-planet comparison.
  3. Replace Fig. 2's relative-error panel with signed deficit against d/σ (recommended).
  4. Whether to lift the 512-sample kernel limit, or bin, so that duration-aware windows keep the fast path.
  5. How much of §4.8 (PLATO) to keep once the "20–30σ" argument is removed.

Cross-cluster dependencies:
- R6 and R14 wording touches the offset sentences owned by the R9/R17 cluster, so harmonise.
- The R3 intro rewrite shares a paragraph with R4 (flares).
- The R7 stratified sample should be the same sample used for the R2 detection experiment.

---

### R3 — Detrending timescale vs the observed transit-duration distribution

**Referee-check:** ✅ Would satisfy. The comment asks only that the intro account for the observed duration distribution. The rewritten ¶1 quotes the NEA distribution (re-run here: median 3.14 h, P90 6.62 h, max 53.6 h). It also replaces the fixed 6-h timescale with the ≈3 T14 window rule, whose quotes were re-checked against ar5iv 1906.00966. The §4.2 rewrite and the new test go beyond what was asked. Three conditions follow.
- The [X]/[Y] placeholders must come from the new test. If the test is not run, drop that sentence; otherwise the recommendation W = max(0.5 d, 3 T14,max) is again untested advice, the same defect as the current "1.5 d for 12 h".
- The duration statistics should use only transiting planets (tran_flag = 1); corrected below.
- The kernel cap at Kepler cadence was wrong; corrected below.

- **Referee asks:** The introduction says a detrender must track variations on timescales longer than ~6 h and preserve 1–8 h transits. Known durations are skewed short (90 % < 6.6 h) but reach 53 h, and removing trends on timescales > 6 h is too aggressive in general. The text should account for the observed duration distribution from the NASA Exoplanet Archive.
- **Manuscript location:**
  - [preprint.tex:L63-L67](../../overleaf/v2/preprint.tex#L63): "A good detrending method must track slow variations on timescales longer than approximately 6 hours, reject fast outliers such as flares and cosmic ray hits, and crucially, not absorb transit dips that occur on timescales of 1 to 8 hours with depths of 0.01 to 5\%."
  - [preprint.tex:L131-L135](../../overleaf/v2/preprint.tex#L131): "default $W = 361$ for TESS 2-minute cadence … corresponding to a 0.501-day window".
  - [preprint.tex:L290-L292](../../overleaf/v2/preprint.tex#L290): "all UMI parameters ($\alpha$, $W$, $c$) were tuned" (false for W; audit 08-1).
  - [preprint.tex:L300](../../overleaf/v2/preprint.tex#L300): injections are "period 3~days, duration 3~hours".
  - [preprint.tex:L504-L513](../../overleaf/v2/preprint.tex#L504) §4.2: "UMI underestimates transit depth for transits longer than approximately 5 hours … We recommend a window length of at least 2 to 3 times the expected transit duration, or \texttt{window\_length=1.5} days for transits up to 12 hours."
  - [preprint.tex:L521-L535](../../overleaf/v2/preprint.tex#L521) Table 4 has no window column.
- **Category:** text edit; citation; re-analysis of existing data (done here); new experiment (small); optional code change.
- **What already exists:**
  - **Duration distribution (verified).** Query: NEA PSCompPars at 2026-09-22 18:35 UTC ([`_scratch/r3_durations.py`](_scratch/r3_durations.py), [`_scratch/pscomppars_trandur.csv`](_scratch/pscomppars_trandur.csv)).
    - N = 4,649 of 6,366 rows have `pl_trandur` (4,645 with `tran_flag=1`).
    - Percentiles: P10 1.57 h, P25 2.19 h, **P50 3.14 h**, P75 4.61 h, **P90 6.62 h**, P95 8.41 h, **P99 13.46 h**, P99.9 23.5 h.
    - **Maximum 53.60 h** (EPIC 248847494 b, P = 3650 d). K2-99 c (33.6 h) has `tran_flag=0`, i.e. it is not a transiting planet, so the next longest *transiting* planets are Kepler-279 e (24.7 h) and TOI-2180 b (24.1 h) (corrected on referee-check).
    - With `tran_flag=1` only (N = 4,645, the sample the intro should quote): median 3.14 h, P90 6.62 h, **P99 13.33 h**, max 53.6 h, > 4 h 33.7 % (re-run on referee-check).
    - Share of planets longer than a given duration: > 4 h **33.7 %**; > 5.68 h 15.5 %; > 6 h 13.4 %; > 8 h 5.9 %; > 12 h 1.55 %; > 24 h 0.11 % (5 planets).
    - By discovery facility: Kepler (2,745) median 3.44 h, P90 7.41 h; TESS (928) median 2.66 h, P90 5.47 h; K2 (492) median 2.81 h, P90 5.13 h.
  - **Window rule (verified, Hippke et al. 2019, AJ 158, 143; arXiv:1906.00966):**
    - §IV.5: "For w/T14 ≳ 2.2, most (≳ 98 %) of the flux integral is preserved" (Gaussian-noise simulation).
    - §IV.6: "the highest minimum (and mean) SDE is achieved for a window of size 3 T14" (100 lowest-S/N Kepler planets).
    - §VI: "the optimal width of the sliding window is about three times the transit duration that is searched for".
  - **Code defaults:**
    - `window_length_days=0.5` in [umi.py:L35](../../torchflat/umi.py#L35), [pipeline.py:L40](../../torchflat/pipeline.py#L40) and [cli.py:L126](../../torchflat/cli.py#L126).
    - W is converted to samples and forced odd ([umi.py:L80-L83](../../torchflat/umi.py#L80)). The window is index-based, so it spans more time across gaps.
    - Fused-kernel limit: `MAX_LOCAL_SIZE = 512` ([umi_kernel.cu:L15](../../torchflat/csrc/umi_kernel.cu#L15)) and `if flux.is_cuda and W <= 512` ([umi.py:L101](../../torchflat/umi.py#L101)).
    - W is forced odd, so the effective cap is 511 samples. At 2-min cadence the fast path therefore allows W ≤ 0.71 d (3× rule: T14 ≤ 5.7 h). At Kepler's 29.4-min long cadence it allows W ≤ 10.4 d (511 × 29.4244 min) (corrected on referee-check; it was "10.6 d", which is neither 512 × 30 min = 10.7 d nor the true value). Larger windows fall back to `torch.sort` on `[B, N_pos, W]` tensors.
  - **3×T14 windows needed** for the percentiles above: P50 → 0.39 d; P90 → 0.83 d; P95 → 1.05 d; P99 → 1.68 d; the longest → 6.7 d.
  - **Stored duration evidence with UMI (re-analysed here):**
    - [`results/hierarchical/injection_recovery.json`](../../results/hierarchical/injection_recovery.json): UMI with paper defaults (α = 2, c = 5, W = 0.5 d), 100 S6 stars, box transits, T14 ~ U(2, 6) h. Median signed depth bias by T14 is in Table E5b. At 1000 ppm: **−6.0 % (2–3 h), −16.0 % (3–4 h), −27.3 % (4–5 h), −32.7 % (5–6 h)**. At 2000 ppm: −5.2 / −7.9 / −16.4 / −20.0 %.
    - [`results/injection_grid_umi.json`](../../results/injection_grid_umi.json): α = 1.5, not the default; metric |median(rec) − d|/d; 500 S6 stars. At 0.1 % depth: 2.1 / 8.8 / 15.3 / 33.3 / 58.4 % for T14 = 1 / 2 / 3 / 5 / 8 h. For 8-h transits the loss is 57–76 % **at every depth up to 5 %**, because W/T14 = 1.5 (Table E7).
    - Known-planet comparison ([`results/known_planet_recovery_all.json`](../../results/known_planet_recovery_all.json), fixed W = 0.5 d for all planets, [rerun_planets.py:L117](../../benchmarks/rerun_planets.py#L117)). Kepler median UMI error rises from 28.8 % (T14 < 3 h) to 62.5 % (≥ 8 h); biweight rises from 32.0 % to 73.9 % (Table E4c). 37 % of the Kepler planets in that test have T14 > 4 h.
  - No UMI test with W ≠ 0.5 d exists. `results/hierarchical/fine_window_sweep.json` covers 0.5–0.7 d for H-UMI only and is excluded. The 1.5-d / 12-h claim (L511) has no data behind it (audit [08-25](../08-paper-manuscript.md), C54).
- **Gap:**
  - The intro gives an ungrounded fixed timescale.
  - §4.2 understates the degradation, which is already −16 % at 3–4 h and 1000 ppm, not only "> 5 h".
  - "2 to 3 times" contradicts the ≈3× criterion.
  - No evidence exists for any longer window.
  - The window is presented as a tuned parameter.
  - The known-planet comparison applies an undersized window to about a third of its planets.
- **Proposed action:**
  1. **Rewrite intro ¶1** ([L59-L67](../../overleaf/v2/preprint.tex#L59)). Coordinate the outlier sentence with the R4 owner.
     ```latex
     The detection of exoplanet transits in photometric time series requires
     removing stellar and instrumental variability (the ``trend'') while
     preserving the transit signal. A filter that follows variations on
     timescales comparable to the transit duration absorbs part of the
     transit into the trend, reducing the apparent depth and potentially
     causing missed detections. For sliding-window filters,
     \citet{hippke2019} found that a window of about three times the transit
     duration $T_{14}$ preserves the transit while still removing variability
     on longer timescales. Observed transit durations are concentrated at
     short values but span a wide range: of the 4,645 confirmed transiting
     planets with a tabulated duration in the NASA Exoplanet Archive Planetary Systems
     Composite Parameters table \citep[accessed 2026 September 22;][]{akeson2013,nea_pscomppars},
     the median duration is 3.1~h, 90\% are shorter than 6.6~h and 99\%
     shorter than 13.3~h, while the longest is 53.6~h. The window length must
     therefore be matched to the longest transit duration of interest
     (Section~\ref{sec:longdur}) rather than fixed at a single timescale.
     % [R4 owner: sentence on cosmic rays and on flares as positive, decaying events]
     ```
     (corrected on referee-check: "4,649 confirmed planets" became "4,645 confirmed transiting planets" and "13.5 h" became "13.3 h". This excludes the 4 `tran_flag=0` rows, such as K2-99 c, whose durations are not observed transits. The median, P90 and maximum are unchanged.)
     New bib entry (DOI verified on the IPAC DOI page):
     ```bibtex
     @misc{nea_pscomppars,
       author       = {{NASA Exoplanet Archive}},
       title        = {Planetary Systems Composite Parameters},
       howpublished = {NASA Exoplanet Science Institute, IPAC},
       year         = {2026},
       note         = {Accessed 2026 September 22},
       doi          = {10.26133/NEA13}
     }
     ```
     Referee-check note: DOI re-verified (`doi.org/10.26133/NEA13` → IPAC page; landing-page title "Planetary Systems Composite Table"). IPAC's recommended BibTeX also carries `version = {Version: 2026-09-22 18:35}` and a footnote giving the row count (6,366 rows returned). Add both so that the query can be reproduced.
  2. **Rewrite §4.2** ([L504-L513](../../overleaf/v2/preprint.tex#L504)). Add `\label{sec:longdur}`. The bracketed numbers come from the new test in step 4; the stored-data numbers are usable as placeholders.
     ```latex
     \subsection{Transit Duration and Window Length}
     \label{sec:longdur}
     Like any sliding-window estimator, UMI preserves a transit only if its
     duration is short compared with the window. With the default 0.5-d
     window the depth deficit grows steadily with $T_{14}$: for 1000-ppm box
     transits injected into TESS light curves (default $\alpha=2$), the
     median signed depth error is $-6\%$ for $T_{14}=2$--3~h, $-16\%$ for
     3--4~h, $-27\%$ for 4--5~h and $-33\%$ for 5--6~h [update from new test].
     The default therefore satisfies the $W\approx3\,T_{14}$ criterion of
     \citet{hippke2019} only for $T_{14}\lesssim4$~h, i.e.\ for about two
     thirds of known transiting planets. We recommend
     $W=\max(0.5\,{\rm d},\,3\,T_{14,\max})$, where $T_{14,\max}$ is the longest
     duration to be searched; with this choice the deficit is [X]\% for
     $T_{14}$ up to [Y]~h (Figure~[new]). Covering 99\% of known durations
     requires $W\approx1.7$~d, and the longest known transits ($\approx$53~h)
     would require $W\approx6.7$~d, i.e.\ half a TESS orbit, where a
     single-sector sliding-window detrending is no longer appropriate and a
     search over several window lengths (or a period-dependent window) is
     preferable. The fused kernel handles windows of up to 511 cadences
     (0.71~d at 2-min cadence, 10.4~d at Kepler's 29.4-min cadence); longer windows use
     the slower sort-based implementation. This limitation is shared by all
     sliding-window methods and is not specific to UMI.
     ```
     (corrected on referee-check: "512 cadences … 10.6~d at 30-min cadence" became "511 cadences … 10.4~d". Over-claim check: the bracketed [X]/[Y] sentence and "Figure~[new]" must be filled from step 4 or deleted. Do not submit the recommendation without the test behind it.)
  3. **Table 4:** add a "Window" column: TESS planet search 0.5 d, valid for T14 ≲ 4 h, otherwise 3 T14,max; Kepler, the same rule. Replace L290–292 "(α, W, c) were tuned" with "only α was tuned; W = 0.5 d and c = 5 are the wotan defaults" (see audit 08-1, owned by the R10/validation cluster).
  4. **New small experiment.** Write `benchmarks/duration_window_test.py` (new; reuse loaders from [validate_kepler_quarters.py:L31-L49](../../benchmarks/validate_kepler_quarters.py#L31) and the injection and measure functions from `injection_recovery.py`, but keep negative recoveries).
     - **Kepler Q5 LC** (local, 30 min, ≈90-d baseline): 300 stars drawn at random with a seed (Kp 12–15). T14 ∈ {1, 2, 3, 4, 6, 8, 12, 16, 24} h. P chosen so that ≥ 3 transits fall inside the quarter and the window never spans two transits (e.g. P = max(3 d, 2 W + T14), ≤ 30 d). W ∈ {0.5 d, 1 d, 2 d, 3·T14}. Depth ∈ {1000, 5000} ppm.
     - **TESS 2-min** (S1 local, or re-downloaded S6; see R7): 300 stars. T14 ∈ {1, 2, 3, 4, 6, 8, 12} h. W ∈ {0.5, 0.71, 1.0, 1.5 d, 3·T14}.
     - Methods: UMI α = 2 and wotan biweight.
     - Output: per-injection JSON with star ID, magnitude, CDPP, T14, W, P and signed recovered depth.
     - Figure: signed deficit against W/T14, one curve per method, with an inset of the NEA duration CDF.
  5. **Known-planet comparison with matched windows.** Re-run [rerun_planets.py](../../benchmarks/rerun_planets.py) with `window_length = max(0.5, 3*duration_h/24)` for all methods (the TESS KP light curves need re-downloading). Report the duration-stratified table (E4c/E4d) alongside it. Coordinate with the R12/Fig. 5 owner.
  6. Optional code change: add a `max_duration_hours` convenience argument that sets W = max(0.5 d, 3 T14). Consider raising `MAX_LOCAL_SIZE`, or add a binning path, so duration-aware windows at 2-min cadence stay on the fused kernel. This needs a speed and occupancy measurement.
- **Proposed stance for the response letter:** Agree and extend. We quote the NEA duration distribution (P90 = 6.6 h, max 53.6 h), replace the fixed 6-h statement with the ≈3 T14 window criterion, and quantify the depth loss as a function of W/T14 with a new injection test that includes windows up to 3× the injected durations (T14 ≤ 24 h, i.e. W ≤ 3 d; corrected on referee-check: it said "3× the longest durations", but the longest known transit, 53.6 h, is not injected). We also now state explicitly that the 0.5-d default is appropriate only for T14 ≲ 4 h.
- **Effort:**
  - Text and bib: S.
  - Duration/window experiment: M. Kepler: 300 × 9 × 4 × 2 = 21,600 injections. UMI runs in < 1 min on the GPU. Biweight takes ≤ 0.25 s per call (the measured TESS value is 253 ms/star, [method_comparison_1k.json](../../results/method_comparison_1k.json); Kepler LCs are ≈4× shorter), i.e. ≤ 1.5 h of CPU, about 8 min on 12 workers. TESS: 300 × 7 × 5 × 2 ≈ 21,000 injections, a similar ≈8 min of CPU on 12 workers, plus the fallback path for W > 511 samples (not measured; estimate ≤ 30 min).
  - Matched-window known-planet re-run: 802 planets × 3 methods, about 10 min including downloads.
  - Referee-check note: the biweight times above were measured at W = 0.5 d. The wotan sliders cost O(N·W), so the W = 1–3 d and 3·T14 arms cost ≈2–6× more per call. Budget ≈30–45 min of 12-worker CPU for each mission, not ≈8 min.
- **Risks / decision points for the author:**
  - (a) The known-planet advantage is concentrated in long transits under the undersized window (E4c/E4d), so matched windows will probably shrink UMI's win rate. This must be reported honestly.
  - (b) Long windows track stellar variability less well. The new test should also report residual RMS.
  - (c) The 512-sample kernel cap makes the recommended windows slow at 2-min cadence. Either say so, or change the code.

### R6 — "light curves" instead of "stars", and the timescale of the 1000-ppm figure

**Referee-check:** ✅ Would satisfy. The replacement sentence says "light curves" and gives every noise figure a timescale. It adopts the referee's own mapping, which was re-verified: the Ricker Fig. 8 / Stassun v1–v3 polynomial gives 1000 ppm in 1 h at T = 12.83 and 203 ppm at T = 10. The SPOC S1 CDPP check was re-run and matches (1000 ppm at T ≈ 12.3–12.5). Two errors in the proposed wording are corrected below.
- It combined −451 ppm (the 10,000-star set) with "≈900 ppm, median T = 9.6", a *model* value for a *different* 1,000-star set, and called the ratio "about half". Cluster B measures the offset as k ≈ 0.40σ, so the wording now follows B.
- The Kepler per-cadence scatter is ≈320–400 ppm, not ≈400 ppm.

Citation flags:
- The σ(T) values come from a polynomial written in I_C (used as a proxy for T), published only in arXiv:1706.00495 v1–v3, not in the AJ version. Cite it as "Ricker et al. (2015, Fig. 8), as parameterised by Stassun et al. (2017, arXiv:1706.00495v3)". Citing \citep{sullivan2015,ricker2015} alone attributes numbers to papers that print neither.
- `ticgen` authorship could not be verified. The Zenodo record 10.5281/zenodo.888217 ("tessgi/ticgen: v1.0.0", 2017-09-10) lists only Tom Barclay as creator, while "Jaffe & Barclay 2017" is the ADS-style citation; ADS was not reachable. It is not proposed for the bib, so no action is needed unless it gets cited.

- **Referee asks:** In §2.4, replace "stars" with "light curves". The 1000-ppm figure must state its timescale. At 1 h, 1000 ppm corresponds to Tmag ≈ 12.8, not 12.
- **Manuscript location:**
  - [preprint.tex:L216-L220](../../overleaf/v2/preprint.tex#L216): "The asymmetry introduces a constant systematic offset of $-451$~ppm on flat TESS-like stars, well below the per-cadence noise floor ($\sim 1000$~ppm for stars at TESS magnitude $\sim$12; the actual noise varies from $\sim$200~ppm at $T \sim 8$ to $\sim$5000~ppm at $T \sim 15$)."
  - The same mapping is reused at:
    - [L232-L233](../../overleaf/v2/preprint.tex#L232) "typical TESS noise ($\sim 1000$~ppm at magnitude $\sim$12)"
    - [L281-L282](../../overleaf/v2/preprint.tex#L281) "below the TESS noise floor ($\sim$1000~ppm)"
    - [L313](../../overleaf/v2/preprint.tex#L313) "TESS per-cadence noise floor ($\sim$1000~ppm)"
    - [L335](../../overleaf/v2/preprint.tex#L335) "Kepler's lower noise floor ($\sim$100~ppm)"
    - [L594-L597](../../overleaf/v2/preprint.tex#L594) "TESS ($\sigma \approx 1000$~ppm) … Kepler ($\sigma \approx 100$~ppm)"
    - the Fig. 2 line labelled "TESS noise floor" ([generate_figures.py:L406-L407](../../figures/generate_figures.py#L406)).
- **Category:** text edit; citation; figure (label).
- **What already exists:**
  - **Published model (verified).** Stassun et al. (arXiv:1706.00495 **v1–v3**, 2017, p. 24–25) give ln σ[ppm] = ln A + B T + C T² + D T³ + E T⁴ + F T⁵ with ln A = 3.29685, B = 0.850021, C = −0.285042, D = 0.0395908, E = −0.00223080, F = 4.73508×10⁻⁵. They describe it as "based on the relationship provided in Figure 8 of Ricker et al. (2015) for I_C magnitudes".
    - The published AJ version (Stassun et al. 2018, AJ 156, 102; arXiv v6) says the CTL precision is "calculated using the methodology of Sullivan et al. (2015)". Sullivan et al. 2015 (ApJ 809, 77) §6.4 and Fig. 14 is the noise model, with a 60 ppm h^1/2 systematic floor.
    - The same polynomial is implemented in `ticgen` (Jaffe & Barclay 2017, doi:10.5281/zenodo.888217).
    - Evaluated ([`_scratch/r6_stassun_model.py`](_scratch/r6_stassun_model.py)):
      - σ₁ₕ = 94 ppm (T = 8), **203 (T = 10)**, 336 (T = 11), 595 (T = 12), 810 (T = 12.5), **983 (T = 12.8)**, 1122 (T = 13), 5190 (T = 15).
      - σ₁ₕ = 1000 ppm at **T = 12.83**; σ₁ₕ = 200 ppm at T = 9.97.
      - The per-2-min equivalent (×√30) reaches 1000 ppm at T = 9.78.
  - **Our SPOC data** ([`_scratch/r6_s1_noise.py`](_scratch/r6_s1_noise.py), Table E2): every 10th of the 15,889 local sector-1 SPOC 2-min files (N = 1,589; `PROCVER=spoc-5.0.10-20200904`, `TIMEDEL=0.001389`).
    - Median `CDPP1_0`: 188 ppm (T 9–10), 294 (10–11), 492 (11–12), 883 (12–12.5), 1192 (12.5–13), 1971 (13–13.5).
    - Running medians: 224 ppm at T = 10 ± 0.25; 1067 ppm at 12.5; 1223 ppm at 12.8.
    - A quadratic fit reaches 1000 ppm at T = 12.3.
    - The S1 relation reaches 1000 ppm ≈0.3–0.5 mag brighter than the pre-launch model. Part of this may be sector-specific systematics; this was not investigated. Both reject "T ~ 12 per cadence".
  - **The paper's samples** ([`_scratch/r11_deficit.py`](_scratch/r11_deficit.py), [`_scratch/r7_kepler_noise.py`](_scratch/r7_kepler_noise.py)):
    - TESS S6 evaluation stars (1,000 TIC IDs recovered from stored per-run records; Tmag from MAST TIC): **median T = 9.60** (IQR 8.53–11.02). The model gives a median σ₁ₕ of 169 ppm, i.e. ≈920 ppm per 2 min.
    - Kepler Q5 evaluation stars (the first 1,000 Q5 files, as in [validate_kepler_quarters.py:L34](../../benchmarks/validate_kepler_quarters.py#L34)): median Kp = 14.64, median `CDPP3_0` = 165 ppm, i.e. ≈405 ppm per 30-min cadence and ≈286 ppm in 1 h under white noise.
    - The measured point-to-point white noise (1.4826·MAD(diff)/√2, PDCSAP, quality = 0) of the ≈200 of these files in the R14 sample is **318 ppm** (corrected on referee-check). CDPP×√6 overstates the per-cadence scatter by ≈25 %, because CDPP3_0 includes 3-h red noise. Quote "≈320–400 ppm".
  - The paper's "~200 ppm at T~8" matches neither the 1-h value (model 94 ppm; S1 89 ppm at T 7–8) nor the per-cadence value (≈490 ppm). "~5000 ppm at T~15" matches the 1-h model.
- **Gap:** Noise is quoted with no timescale and with a wrong magnitude mapping. "Noise floor" is misused (in TESS usage it means the systematic floor). "stars" is used where light curves are meant. The Kepler "~100 ppm" is too optimistic by ≈4× for the sample actually used.
- **Proposed action:**
  1. Replace the §2.4 sentence at L216–220. The offset clause must be harmonised with the R9/R17 owner, who is expected to replace "constant" with a σ-proportional description.
     ```latex
     The asymmetry shifts the estimated trend upward by about 0.4 times the
     local per-cadence scatter of each light curve
     (Section~\ref{sec:false_positive}); on the 10,000 TESS sector~6 light
     curves of Section~\ref{sec:asymmetry_val} the median shift of the
     detrended baseline is $-451$~ppm.
     For reference, the expected TESS photometric precision on a 1-h
     timescale is $\approx$200~ppm at $T=10$ and $\approx$1000~ppm at
     $T\approx12.8$ \citep[][Fig.~8, as parameterised by Stassun et al.\ 2017]{ricker2015}; the SPOC 1-h CDPP of
     our sector~1 light curves reaches 1000~ppm at $T\approx12.3$--12.5.
     ```
     (corrected on referee-check) Three changes were made to this block:
     - "flat" was dropped: the stored config of `asymmetry_10k_stars.json` shows no flatness selection.
     - "about half of their typical per-2-min scatter (≈900 ppm; median T = 9.6)" became "about 0.4 times": the −451 ppm and the T = 9.6 / ≈900 ppm model values come from different star sets, and the offset is k ≈ 0.40σ (cluster B, `B-baseline-bias.md` summary; `systematic_analysis.json` gives −340/800 = 0.43).
     - The citation now names the actual source of the polynomial.

     Before submission, add the per-star measured k and σ from the R7 re-run (TODO).
  2. At L232–233 write "($\approx$1000~ppm per 2-min cadence, typical of our sample at $T\approx$9.6–10)".
  3. At L282, relabel "TESS noise floor" as "median per-2-min scatter of these light curves" (and at [generate_figures.py:L406-L407](../../figures/generate_figures.py#L406)).
  4. At L313 see R11 (the per-star depth uncertainty is the relevant quantity).
  5. At L335 write "Kepler's lower per-cadence scatter (median $\approx$300--400~ppm per 30-min cadence for this sample, median $K_p=14.6$)" (corrected on referee-check; it was "≈400").
  6. At L594–597 use per-cadence values (TESS ≈900–1000 ppm per 2 min, Kepler ≈320–400 ppm per 30 min), so that "a 0.1 % transit is ≈1σ (TESS) and ≈2.5–3σ (Kepler) per cadence" (corrected on referee-check; it was "≈900 / ≈400 ppm, ≈1.1σ / ≈2.5σ"). The TESS ≈900 ppm is the model value at T = 9.6; the S1 CDPP×√30 at T = 9–10 is 1027 ppm. This also fixes audit 08-11's "10σ".
  7. Add bib entries. Verified metadata: Sullivan et al. 2015, ApJ 809, 77 (bibcode 2015ApJ...809...77S; authors Sullivan, P. W., Winn, J. N., Berta-Thompson, Z. K., et al.; doi:10.1088/0004-637X/809/1/77). Optionally Stassun et al. 2018, AJ 156, 102, doi:10.3847/1538-3881/aad050. **TODO:** paste the ADS BibTeX export; the ADS API was not reachable without a token.
     - Referee-check: both DOIs were re-verified via Crossref (title, journal, volume, page, first three authors; Sullivan 13 authors, Stassun 19). Sullivan §VI.4.2 / Fig. 14 (the 60 ppm h^1/2 floor, x-axis I_C) was re-verified on ar5iv. The ADS BibTeX is still TODO.
- **Proposed stance for the response letter:** Agree. We now use "light curves", quote noise with an explicit timescale, and use the Sullivan et al. (2015) / Ricker et al. (2015) relation (1000 ppm per hour at T ≈ 12.8; ≈200 ppm at T = 10), checked against the SPOC CDPP of our own data. We also corrected the per-cadence values used elsewhere in the paper.
- **Effort:** S (< 1 h text; bib export).
- **Risks / decision points for the author:**
  - Per-cadence numbers must be used consistently wherever the argument concerns weights (they act per cadence). 1-h numbers apply only where detectability is discussed.
  - The "−451 ppm is below the noise" framing becomes "≈0.4 times the per-cadence scatter" (corrected on referee-check; it was "about half", which is inconsistent with cluster B's k = 0.40). This supports R9/R17's concern and must be coordinated.

### R7 — A single performance metric for Kepler and TESS; analyse across representative magnitudes

**Referee-check:** ✅ Would satisfy, provided the stratified run is executed and reported as specified. The design has 6 TESS and 5 Kepler magnitude bins of 300 stars each, per-light-curve measured noise and variability, signed errors with paired tests, and a per-cadence d/σ axis. That is exactly the "analysis across representative magnitudes for each survey" requested, and it also addresses the variability half of the comment.

The preliminary known-planet re-binning (E4) would **not** satisfy on its own. It measures against catalogue LD depths with a fixed W = 0.5 d, the Kp bins below 13 are not significant, and the TESS magnitude bins hold only 12, 16 and 50 planets. It should appear only as a labelled preview.

Remaining gaps:
- The TESS bins stop at T = 14. The 2-min target list reaches T ≈ 16, and S1 has ≈380 local files at T > 14, so a 14–16 bin is feasible.
- The R_var split uses PDCSAP, which suppresses long-timescale variability. Say so.
- The stance pre-stated the outcome ("shows where the asymmetric weighting helps (1 ≲ d/σ ≲ 10)") before the run exists. It is reworded below.

- **Referee asks:** One metric is used for both surveys, although noise depends strongly on stellar magnitude and intrinsic variability. An analysis across representative magnitudes for each survey would strengthen the paper.
- **Manuscript location:**
  - [preprint.tex:L297-L303](../../overleaf/v2/preprint.tex#L297): "1,000 real TESS sector~6 stars and 1,000 Kepler quarter~5 stars … The error metric is the median of per-star absolute percentage errors."
  - Tables 1–2 at [L306-L350](../../overleaf/v2/preprint.tex#L306).
  - [L335-L337](../../overleaf/v2/preprint.tex#L335) "Kepler's lower noise floor ($\sim$100~ppm) shifts the noise-to-signal boundary".
  - [L357-L366](../../overleaf/v2/preprint.tex#L357) regime paragraph.
  - [L593-L601](../../overleaf/v2/preprint.tex#L593) "UMI's accuracy advantage over symmetric methods grows with photometric precision".
- **Category:** re-analysis of existing data (preliminary, done); new experiment; figure; text edit.
- **What already exists (verified):**
  - **Which stored outputs can be re-binned by magnitude:**

    | Paper item | Source | Per-star IDs? | Re-binnable? |
    |---|---|---|---|
    | Table 1 UMI (15.8 %, 22.3 %) | [humi_aggressive.json](../../results/hierarchical/humi_aggressive.json) | no (aggregates) | no |
    | Table 1 biweight/Welsch | `bootstrap_ci.py` stdout only (audit 06-11) | no | no |
    | Table 1 5–200 ppm cells, Table 2 baselines | none / hard-coded (audit 08-4, 08-5) | — | no |
    | Table 2 UMI 4.2 % | [kepler_multi_quarter.json](../../results/kepler_multi_quarter.json) | no | no |
    | Fig. 2 | [asymmetry_10k_stars.json](../../results/asymmetry_10k_stars.json) | no | no |
    | Fig. 5 known planets | [known_planet_recovery_all.json](../../results/known_planet_recovery_all.json) | yes (planet name) | **yes, done below** |
    | post-v2, UMI-containing | [injection_recovery.json](../../results/hierarchical/injection_recovery.json) (UMI vs H-UMI; 100 S6 stars) | yes (TIC) | yes (UMI rows only; used in R11) |
    | post-v2 | [fig1_ld_injection.json](../../benchmarks/results/fig1_ld_injection.json) (UMI/biweight/Welsch, 1000 S6 TICs) | yes | **no**: the injected-duration geometry bug makes the metric invalid (audit 11-20) |

  - **Data on disk:**
    - TESS S6 FITS are **gone** (audit 06-1, 13-15).
    - 15,889 SPOC 2-min **sector-1** files remain at `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/` with `TESSMAG` and `CDPP0_5/1_0/2_0` headers. Their Tmag distribution (1/10 sample, ×10) is ≈1,500 at T < 8, 3,050 at 8–9, 4,030 at 9–10, 3,720 at 10–11, 1,800 at 11–12, 740 at 12–13, 550 at 13–14 and 380 at > 14.
    - Kepler Q5/Q9/Q17 LC: 13,673 / 16,474 / 44,604 files in `D:/TorchFlat/data/kepler`, with `KEPMAG` and `CDPP3_0/6_0/12_0`. The Q5 Kp distribution (1/5 sample, ×5) is ≈1,100 below 12, 1,300 at 12–13, 2,900 at 13–14, 2,850 at 14–15 and 5,460 at 15–16.
  - **Evaluation samples as used** (R6): TESS median T = 9.60 (122 stars below 8, 234 at 8–9, 229 at 9–10, 164 at 10–11, 53 at 11–12, 198 at ≥ 12). Kepler Q5 median Kp = 14.64 (57 below 12, 100 at 12–13, 210 at 13–14, 244 at 14–15, 389 at 15–16).
  - **Preliminary magnitude re-binning of the stored known-planet errors** ([`_scratch/r7_known_planets.py`](_scratch/r7_known_planets.py), [`_scratch/r7_known_planets_2d.py`](_scratch/r7_known_planets_2d.py); Tables E4a–E4d):
    - Joins: Kepler through `kepler_name` → NEA KOI cumulative table (`koi_kepmag`, `koi_duration`) plus the `CDPP3_0` header of the file `rerun_planets.py` would have picked (488 Q17, 169 Q5, 69 Q9, 25 Q2-SC). TESS through TOI → the local ExoFOP CSV (`TESS Mag`, `Duration`).
    - 802-planet set, UMI vs biweight, paired:
      - Kepler (721): UMI better in 464/715 (0.65, 95 % Wilson [0.61, 0.68]); median paired difference −3.6 pp [−4.9, −2.3].
      - TESS (81): 46/80 (0.57 [0.47, 0.68]), sign-test p = 0.22; −1.1 pp [−2.6, +0.2].
    - By Kp (751 pairs): win rate 0.63 / 0.61 / 0.69 / 0.62 / 0.66 for < 12 / 12–13 / 13–14 / 14–15 / ≥ 15. **No strong magnitude trend.**
      - Sign-test p = 0.05 / 0.10 / 8×10⁻⁶ / 3×10⁻⁴ / 5×10⁻⁷ (re-run on referee-check). The two brightest bins are therefore not significant, and in Kp 12–13 the median UMI error is higher (39.6 % against 38.1 %).
      - The 751 Kepler records are the 832-record superset in `known_planet_recovery_all.json`, not the paper's 721. Re-bin on the 802-planet set before quoting.
    - By per-point depth/σ (Kepler): < 1: 0.49 (+0.4 pp); 1–3: **0.73 (−7.0 pp)**; 3–10: **0.81 (−6.9 pp)**; ≥ 10: 0.64 (−0.2 pp). This matches the theory that α matters only for dips between ≈3.37σ/α and 3.37σ per point (audit 08-11). It contradicts "advantage grows with precision" (L593).
    - By Tmag (TESS): 9–10: 3/12; 10–11: 7/16; ≥ 11: 33/49 (0.67, p = 0.02).
    - Duration is the dominant factor (see R3 and E4d).
  - **Caveats of this preliminary analysis:**
    - The reference is the catalogue LD-model depth, compared against a box median, so absolute errors are ≈18–40 % for every method (TESS ≈18–21 %, Kepler ≈32–40 %; E4a) (corrected on referee-check; it was "≈30 %"). Only the paired comparison is meaningful.
    - The Kepler per-point σ = CDPP3_0·√6 overstates the white per-cadence scatter by ≈25 % (405 against 318 ppm; see R6), so the true d/σ bin edges are ≈1.25× the nominal ones (added on referee-check).
    - The TESS per-point σ comes from the model, not measured.
    - For 25 Q2 short-cadence files, the S/N formula assumes 30-min cadence.
- **Gap:** No injection-recovery result is stratified by magnitude or noise, and none stores per-star noise. Tables 1–2 must in any case be regenerated, because 32/48 cells have no source (audit 08-4). Intrinsic variability is not separated from noise; see R14, where the paper's "variable" class is really a noise class.
- **Proposed action:** a new script, `benchmarks/stratified_depth_recovery.py`, which also produces new Tables 1–2 and the new Fig. 2 (R11).
  - **Sample:**
    - TESS: 6 Tmag bins (< 9, 9–10, 10–11, 11–12, 12–13, 13–14) × 300 stars, drawn at random with a seed from header `TESSMAG`.
    - Kepler Q5: 5 Kp bins (< 12, 12–13, 13–14, 14–15, 15–16) × 300.
    - Exclude known EBs and planets. Record `CROWDSAP`.
  - **Per-star metadata:** ID, magnitude, SPOC CDPP, measured σ_cad (1.4826·MAD of first differences /√2), measured 1-h RMS of the injection-free detrended flux, and the variability amplitude R_var (5–95 % range of 6.5-h-binned raw PDCSAP; see R14).
  - **Injections:** box transit with P = 3 d and T14 = 3 h (kept for continuity; W/T14 = 4 satisfies the 3× rule). Depths {100, 200, 500, 1000, 2000, 5000, 10000} ppm. One seeded epoch per star.
  - **Methods:** UMI α ∈ {1, 1.5, 2, 2.5, 3} (feeds the R11 figure and tests the α = 3 Kepler recommendation, audit 08-14); UMI aggressive (α = 10, c = 2.5); wotan biweight; wotan Welsch. All use W = 0.5 d.
  - **Metrics:** signed per-star error with negatives kept (fixes audit 08-7), reported as median signed bias, robust scatter and median |err|. Paired UMI − biweight with Wilcoxon and bootstrap CIs, per bin. Plot against d/σ_cad so both missions fall on one axis. Add a 2-D split of noise bin × R_var (< 0.1 %, 0.1–1 %, > 1 %).
  - **Paper changes:**
    - Tables 1–2 become per-magnitude-bin tables, or keep one "all stars" row and add a figure: relative error against depth, one panel per magnitude bin, TESS and Kepler.
    - Rewrite L357–366 and L593–601 around per-cadence d/σ.
    - Add "Stellar magnitude and noise" as a new §3 subsection.
  - **Response-letter preview:** include the known-planet re-binning (E4), clearly labelled as preliminary and against catalogue depths.
- **Proposed stance for the response letter:** Agree. We added an injection–recovery analysis stratified by TESS magnitude (6 bins) and Kepler magnitude (5 bins), with each light curve's measured noise and variability recorded. We report results against per-cadence depth-to-noise ratio, which unifies the two surveys and shows the range of d/σ over which the asymmetric weighting changes the recovered depth [range to be filled from the run; the preliminary known-planet comparison suggests 1 ≲ d/σ ≲ 10 per cadence].
  - (corrected on referee-check) The earlier wording asserted the 1–10 range as a result of a run that has not been done yet. The stance now concerns depth recovery only; it makes no detection claim (R1/R2).
- **Effort:** L (1–2 days including figures and text).
  - Compute, TESS: 1,800 stars × 7 depths = 12,600 injections. Biweight + Welsch at 0.253 + 0.420 s ([method_comparison_1k.json](../../results/method_comparison_1k.json)) is ≈8,500 CPU s, i.e. ≈12 min on 12 workers. UMI, 6 variants × 12,600 × 4 ms, is ≈5 min on the GPU.
  - Compute, Kepler: 1,500 × 7 = 10,500 injections. Wotan on ≈4,400-point LCs is estimated at ≤ 0.1 s per call (not measured), i.e. ≤ 3 min on 12 workers.
  - I/O: ≈3.6 GB of S1 FITS.
  - Total wall-clock ≲ 1 h.
- **Risks / decision points for the author:**
  - (a) **S1 (local) or S6 (re-download ≈1,800 files, ≈3.6 GB from MAST).** S1 is out-of-sample with respect to the α-tuning stars, which repairs audit 08-1, but it changes every TESS number. S6 keeps continuity.
  - (b) The stratified results may show no UMI gain for bright TESS stars and faint Kepler stars (d/σ < 1). The narrative must follow the data.
  - (c) The R2 detection experiment (another cluster) should use the same stratified sample.

### R11 — Figure 2: larger relative error for shallower transits

**Referee-check:** ✅ Would satisfy. The proposal answers the "counterintuitive" point directly, with numbers that were re-verified here (Fig. 2 JSON in ppm; `injection_recovery.json` deficits and Spearman ρ; the E6 simulation re-run reproduces every cell).
- The absolute deficit is roughly constant, ≈90–150 ppm for α = 2 over 0.05–5 %, so the relative error scales as 1/d.
- The deficit scales with each light curve's noise, so it depends on magnitude, which is the referee's own suggestion.
- The new figure against d/σ, with a per-magnitude panel, shows this.

Two statements over-reached and are corrected below.
- "For d ≳ 3σ, biweight and α = 1 converge to 0" holds only for W/T14 ≳ 4. In E6, biweight still loses 13.7 % at 5σ for W/T14 = 3, and 48 % at 20σ for W/T14 = 2.
- "The relative error therefore scales approximately as σ/d" holds only where the floor dominates (d ≳ σ). For d ≲ σ the loss is a roughly constant *fraction*, plus stochastic scatter in the per-star metric.

The figure depends on the R7 run.

- **Referee asks:** Fig. 2 shows a larger depth-recovery error for shallower transits. That is counterintuitive, since shallow transits should perturb the detrender less. Stochastic noise may be a factor, and the TESS noise floor varies with magnitude (≈200 ppm at Tmag = 10 at 1 h).
- **Manuscript location:**
  - Fig. 2 is `fig6_asymmetry.pdf`, [preprint.tex:L274-L285](../../overleaf/v2/preprint.tex#L274). Caption: "Left: depth recovery error versus asymmetry parameter $\alpha$ at 7 depths … The $-451$~ppm bias at $\alpha=2.0$ is below the TESS noise floor ($\sim$1000~ppm)." The x-axis is actually depth, with one line per α ([generate_figures.py:L372-L400](../../figures/generate_figures.py#L372)).
  - Related: Table 1/2 captions at [L312-L315](../../overleaf/v2/preprint.tex#L312) and [L335-L337](../../overleaf/v2/preprint.tex#L335).
- **Category:** re-analysis of existing data (done); figure; text edit; new experiment (shared with R7).
- **What already exists (verified):**
  - **Fig. 2 metric.** It is |median(recovered) − d|/d over 10,000 stars, i.e. the bias of the population median (audit 08-7). The 10k script is not in the repo; the metric is inferred from the 2k script. Per-star stochastic noise therefore largely averages out in Fig. 2, so the rise is **systematic**.
  - **The Fig. 2 data in absolute terms** ([`_scratch/r11_fig2_ppm.py`](_scratch/r11_fig2_ppm.py); ±25 ppm from rounding to 0.1 %). Depth deficit in ppm at 0.05 / 0.1 / 0.3 / 0.5 / 1 / 3 / 5 % depth:
    - α = 1: 102 / 191 / 348 / 150 / 40 / 30 / 0
    - α = 2: **90 / 144 / 150 / 125 / 120 / 120 / 150**
    - α = 3: 73 / 114 / 150 / 155 / 160 / 180 / 200
  - For α ≥ 2 the deficit is roughly constant in ppm, so the relative error scales as 1/d. For α = 1 the deficit peaks near 0.3 % and falls to 0 once dips are fully rejected.
  - [method_comparison_1k.json](../../results/method_comparison_1k.json) (same metric) shows the same pattern:
    - UMI: 127 / 100 / 100 / 100 ppm at 0.1 / 0.5 / 1 / 5 %
    - biweight: 193 / 205 / 40 / 0 ppm
    - Welsch: 169 / 45 / 30 / 0 ppm
  - [humi_aggressive.json](../../results/hierarchical/humi_aggressive.json) UMI default median signed bias: −86 / −127 / −114 / −101 / −102 / −115 ppm at 0.05 / 0.1 / 0.3 / 0.5 / 1 / 5 %.
  - **Noise scaling** ([`_scratch/r11_deficit.py`](_scratch/r11_deficit.py); per-injection UMI α = 2 records of [injection_recovery.json](../../results/hierarchical/injection_recovery.json) joined to MAST Tmag; model σ₂ₘᵢₙ; Table E5):
    - Median deficit 147 / 249 / 245 / 149 / 151 / 166 ppm at 500 / 1000 / 2000 / 5000 / 10000 / 50000 ppm.
    - Deficit/σ₂ₘᵢₙ ≈ 0.08–0.11 for T14 = 2–4 h and 0.20–0.34 for T14 = 4–6 h.
    - Spearman ρ(deficit, σ) = +0.41 to +0.50 for T14 = 2–4 h at depths ≥ 1000 ppm, and +0.49 to +0.53 for T14 = 4–6 h at depths ≥ 2000 ppm (p ≤ 0.004). The exception is 1000 ppm at 4–6 h: ρ = +0.13, p = 0.36.
    - At 1000 ppm the median |err| is 18.2 % (T < 9.5), 26.5 % (9.5–10.5) and 44.3 % (≥ 10.5), a direct magnitude dependence.
  - **Mechanism check** ([`_scratch/r11_sim.py`](_scratch/r11_sim.py) → `r11_sim_run.py`; Table E6). This is a numpy re-implementation of the kernel loop in [umi_kernel.cu:L201-L244](../../torchflat/csrc/umi_kernel.cu#L201) on white noise, σ₂ₘᵢₙ = 1000 ppm, one realisation, paired against a perfect detrender.
    - For d ≲ σ, every method absorbs a roughly fixed fraction: ≈6–10 % at T14 = 2 h and ≈20–30 % at 4–6 h. Shallow dips sit inside the bisquare's non-zero-weight zone, so the trend partly follows them; the absolute loss grows with d, but the relative loss does not shrink.
    - For d ≳ 3σ, biweight and α = 1 converge to ≈0 only when the window is long enough (corrected on referee-check; it said they "converge to 0" without qualification).
      - At T14 = 2 h (W/T14 = 6) both are ≤ 0.2 % from 5σ upward.
      - At W/T14 = 3, α = 1 reaches 0.7 % at 5σ, but wotan biweight still loses 13.7 %.
      - At W/T14 = 2, both lose 41–46 % at 5σ, and biweight still loses 48 % at 20σ.
      - wotan's MAD scale is inflated by long in-transit runs, whereas UMI α = 1 uses the upper-RMS scale. This is probably why UMI does much better than biweight on long transits in undersized windows (R3, E4d), independently of α.
    - UMI α = 2 keeps a floor of ≈0.03σ (2 h), 0.10σ (4 h) and 0.23σ (6 h). The upper-RMS scale is inflated in windows that contain the transit (audit 08-18). That changes the σ-proportional asymmetric offset between in-transit and out-of-transit windows, and the depth is under-estimated by the difference.
  - **Table 1 shallow columns.** The metric is the median of per-star |error|. The per-star box-depth noise for P = 3 d, T14 = 3 h is ≈40–50 ppm (audit 08-7). The 5 / 50 / 100 ppm cells (1052 / 70.8 / 44.8 %) are therefore consistent with pure stochastic noise, which is the referee's "stochastic noise" point.
    - Refined on referee-check: the agreement holds to order of magnitude only. The implied median |err| is 53 / 35 / 45 ppm, against ≈30 ppm (0.674 × 45) for unbiased Gaussian depth noise. The r > 0 truncation (audit 08-7) and a few-ppm absorption account for part of the excess. Say "dominated by", not "consistent with pure". Note that those cells have no source file (audit 08-4).
- **Gap:**
  - The paper does not explain the trend, and its metric hides the mechanism (relative, unsigned, r > 0 truncated).
  - Per-star noise is not stored for Fig. 2, so the error cannot be shown against S/N from existing outputs.
  - The UMI-specific deficit floor is not disclosed.
- **Proposed action:**
  1. **Figure:** regenerate Fig. 2 from the R7 stratified run.
     - Left: median signed deficit Δd/σ_cad against d/σ_cad (log x), one curve per α, with biweight dashed. This shows the three regimes: linear absorption at d ≲ σ, the α-dependent transition at 3.37σ/α to 3.37σ, and the UMI floor.
     - Middle: relative error against injected depth, one curve per Tmag bin at α = 2 (the referee's magnitude point).
     - Right: the baseline offset against α in σ units (shared with R9/R17).
     - Change the `fig6_asymmetry()` inputs ([generate_figures.py:L372-L417](../../figures/generate_figures.py#L372)) to read the new per-star JSON. Drop the "TESS noise floor" line (R6).
  2. **Text** (new paragraph after [L272](../../overleaf/v2/preprint.tex#L272); LaTeX draft):
     ```latex
     The fractional depth error in Figure~\ref{fig:asymmetry} grows toward
     shallow depths because the depth deficit introduced by detrending is
     roughly constant in absolute terms rather than proportional to depth.
     For $\alpha=2$ the median deficit is $\approx$90--150~ppm at all
     injected depths from 0.05\% to 5\%, and it scales with the per-cadence
     scatter $\sigma$ of each light curve ($\approx0.1\,\sigma$ for a 3-h
     transit in a 12-h window). Two effects contribute: transits shallower
     than $\sim\sigma$ per cadence receive non-zero weight and a roughly
     constant fraction of their depth is absorbed by the trend, as for any
     robust smoother; and, for
     $\alpha>1$, the upward offset of the trend differs between windows
     that contain a transit and windows that do not, leaving a residual
     deficit of order $0.1\,\sigma$ even for deep transits. For transits
     deeper than $\sim\sigma$ the relative error therefore scales
     approximately as $\sigma/d$ and, at fixed depth, increases toward
     fainter stars (Figure~[R7]).
     ```
     (corrected on referee-check) Three changes were made to this paragraph:
     - "≈100–150 ppm" became "≈90–150 ppm" (Fig. 2 data: 90 ppm at 0.05 %).
     - The absorption clause now says a roughly constant *fraction* is absorbed.
     - The σ/d scaling is restricted to d ≳ σ; E6 shows a constant fractional loss for d ≲ σ.
  3. Caption fix: "Left: depth recovery error versus injected depth for five values of α". Rename "noise floor" (R6).
  4. Table 1/2 captions ([L312-L315](../../overleaf/v2/preprint.tex#L312)): replace "below the TESS per-cadence noise floor" with "comparable to or smaller than the per-star depth uncertainty (≈40–50 ppm for the median light curve), so these columns measure stochastic noise rather than detrending bias".
- **Proposed stance for the response letter:** Respectfully clarify and agree. The absolute depth deficit (in ppm) does not grow for shallower transits; it is roughly constant and proportional to the light curve's noise. So the fractional error scales as noise/depth and depends on magnitude, as the referee suspects. We now show the signed deficit against per-cadence depth-to-noise ratio and by magnitude, and we disclose the small α-dependent floor that UMI leaves for deep transits.
- **Effort:** M. Text and caption are S. The figure depends on the R7 run: the α sweep adds ≈5 min of GPU time to it.
- **Risks / decision points for the author:**
  - Disclosing the UMI-only floor (≈0.1σ for typical transits, larger for long ones) is necessary: biweight and α = 1 show none, and it links to the R17 offset. It weakens the "deep transits are preserved" message slightly.
  - The numpy mechanism check is a re-implementation run for one realisation. Use it only for the response letter, or re-run it with the shipped kernel.

### R14 — Fraction of Kepler targets with > 1 % variability

**Referee-check:** ✅ Would satisfy. The requested fraction is supplied twice, and both were re-verified here.
- Literature: the McQuillan et al. (2014) VizieR TAP counts were re-queried: 34,030 rows; 9,352 with R_per > 1 %; 18,784 > 0.5 %; the TAP unit is 0.01 ppm, confirmed by the ReadMe range [187, 1,520,000] ppm and the 5th/50th/95th-percentile checks. The ApJS 211, 24 DOI was checked on Crossref.
- Own data: `r14_kepler_var.py` was re-run, and the table matches.

Over-claim check: the proposed text asserts that "stellar variability on timescales comparable to the window adds to this offset". That is not demonstrated yet: the only "variable" evidence is noise-dominated, as this section itself shows. It is reworded below as conditional on the R7 variability split.

Cross-cluster flag: `B-baseline-bias.md` (summary) still says "the offset also grows with stellar variability (paper: −7,240 ppm on variables)". That conflicts with this section's finding that the −7,240 ppm is the same ≈0.43σ noise offset. Harmonise before either text goes into the paper.

- **Referee asks:** In §4.1, state the fraction of Kepler target stars with variability above 1 %.
- **Manuscript location:** [preprint.tex:L490-L502](../../overleaf/v2/preprint.tex#L490): "The default $\alpha = 2.0$ introduces a systematic bias of $-451$~ppm on quiet stars and approximately $-7240$~ppm on stars with intrinsic photometric variability exceeding 1\%. This bias arises because the asymmetric weighting interprets stellar variability dips as transit signals …"
- **Category:** text edit; citation; re-analysis of existing data (done).
- **What already exists (verified):**
  - **Literature: McQuillan, Mazeh & Aigrain 2014** (ApJS 211, 24; VizieR J/ApJS/211/24, ReadMe checked).
    - R_per is the median, over period-length segments, of the 5th–95th percentile range of normalised flux ("as described in Basri et al. (2011)", §4.2).
    - 34,030 of 133,030 main-sequence targets (Teff < 6500 K, excluding EBs and KOIs) have detected periods.
    - Counted via TAP (the TAP `Rper` column is ppm × 100; the scaling was checked against the published median of 5,600 ppm, which gives 49.8 % below, and the 95th percentile of 22,700 ppm, which gives 5.0 % above): **9,352 stars have R_per > 1 %**. That is 27.5 % of the periodic stars and **≥ 7.0 % of all 133,030 MS targets** (a lower limit: non-periodic variables are not counted). R_per > 0.5 %: 18,784 (≥ 14.1 %).
  - **Our measurement** ([`_scratch/r14_kepler_var.py`](_scratch/r14_kepler_var.py)): every 5th of the 13,673 local Q5 LC files (KIC 2,161,393–12,688,477), N = 2,735, median Kp 14.67, PDCSAP with `SAP_QUALITY == 0`. Share above 1 %:

    | Definition | All | log g ≥ 4.0 (N = 2,319) | log g < 3.5 (N = 227) |
    |---|---|---|---|
    | std/median of 30-min flux (the paper's TESS definition) | 2.4 % | 1.9 % | 6.6 % |
    | 5–95 % range, unbinned | 10.6 % | 10.1 % | 14.1 % |
    | **5–95 % range of 6.5-h bins** (suppresses white noise) | **9.9 %** | 9.6 % | 12.8 % |
    | 5–95 % range of 1-d bins | 8.6 % | 8.5 % | 11.9 % |

    Other thresholds for the 6.5-h-bin range: > 0.1 %: 35.8 %; > 0.3 %: 18.1 %; > 0.5 %: 14.9 %; > 2 %: 3.7 %. The median point-to-point noise is 301 ppm, and only 0.6 % of stars have white noise above 1 %.
  - **What the paper's "> 1 % variability" class really is.** [test_systematic.py:L117-L123](../../benchmarks/test_systematic.py#L117) sets `rel_std = np.std(f_v) / np.median(f_v)` on raw TESS S6 2-min PDCSAP flux, over the first ≤ 2,000 sorted files. [systematic_analysis.json](../../results/systematic_analysis.json):

    | Class | n | bias α = 2 (ppm) | detrended std | bias/σ_det |
    |---|---|---|---|---|
    | normal | 200 | −340 | 0.0008 | 0.43 |
    | variable | 100 | −7240 | 0.0169 | 0.43 |
    | EB | 20 | −1473 | 0.0064 | 0.23 |

    After a 0.5-d detrend the "variable" stars still scatter by 1.7 %, so their scatter is short-timescale, mostly white noise from faint stars (σ₂ₘᵢₙ > 1 % at T ≳ 13.7 in the model; corrected on referee-check, it was 13.8). The −7240 ppm is the same ≈0.43σ offset as for quiet stars. It is not evidence about stellar variability (see also audit 14-23 for the H-UMI equivalent). The α = 1 value quoted (−2 ppm) is the 10k-sample value; the variable class gives −41 ppm (audit 08-13).
- **Gap:** The requested fraction is missing. The §4.1 claim attributes a noise-driven offset to variability.
- **Proposed action:**
  1. Replace L492–502. Coordinate the offset wording with R9/R17.
     ```latex
     The default $\alpha=2$ shifts the detrended baseline by about $-0.4$
     times the per-cadence scatter of the light curve
     (Section~\ref{sec:false_positive}): $-340$~ppm for the median quiet
     TESS sector~6 light curve in our sample and $\approx-7200$~ppm for the
     noisiest light curves (raw scatter above 1\%, which after detrending
     is still $\approx$1.7\%, i.e.\ dominated by short-timescale noise).
     Stellar variability on timescales comparable to the window may add to
     this offset, because variability dips are down-weighted like transits
     [replace with the measured effect from the R7 variability split, or
     delete if none is found]. Such variability is common:
     at least 7\% of Kepler main-sequence targets show rotational modulation
     with a 5--95th-percentile amplitude above 1\% \citep[9,352 of 133,030
     stars;][]{mcquillan2014}, and in our sample of 2,735 Kepler quarter~5
     light curves 10\% have a 5--95th-percentile range of 6.5-h-binned
     PDCSAP flux above 1\%. For such targets we recommend $\alpha=1$
     (symmetric bisquare; offset $-41$~ppm on the same noisy light curves)
     or a variability-aware choice of $\alpha$.
     ```
     (corrected on referee-check: "adds to this offset" became "may add to this offset", pending evidence.)
  2. Drop "A bias correction lookup table indexed by variability amplitude" (L500–502); it does not exist (audit 08-13).
  3. Bib: McQuillan, A., Mazeh, T., & Aigrain, S. 2014, ApJS, 211, 24 (bibcode 2014ApJS..211...24M). **TODO:** ADS BibTeX export.
  4. In the R7 run, stratify by R_var of 6.5-h bins, separately from the noise bin, so §4.1 can quote a genuine variability effect.
- **Proposed stance for the response letter:** Agree. We now quote ≥ 7 % (McQuillan et al. 2014 rotational amplitudes) and ≈10 % (our Q5 measurement of the 5–95 % range on 6.5-h bins). While doing this we found that our "variable" class had been selected by raw scatter, which is dominated by photometric noise, so we corrected §4.1 to attribute that offset to noise and added a variability-controlled test.
- **Effort:** S for text and citations. The variability split comes free with the R7 run.
- **Risks / decision points for the author:** The §4.1 numbers change meaning. The corrected narrative strengthens R9/R17's point that the offset is σ-proportional. PDC can attenuate long-timescale astrophysical signals, so these fractions refer to variability that survives PDCSAP; say so in one clause.

### R18 — §4.8: which "bright stars", how many, and on what timescale is 30–50 ppm?

**Referee-check:** ✅ Would satisfy (after the correction made here). The referee asked for three things, and the rewrite now gives each one, with a citation (Rauer et al. 2025, ExA 59(3), 26; DOI checked on Crossref: 846 authors, first Rauer, Aerts, Cabrera):
- the magnitude range: P1 V ≤ 11, with 34 ppm for V < 10;
- the number: ≥ 15,000;
- the timescale: < 50 ppm in 1 h.

The PLATO facts were re-checked against the extracted text: Table 4, §6.1.1, §6.1.3, Table 5 and the "240 ppm … worst of the P5 distribution" sentence.

The proposed paragraph had one substantive error, corrected below. It applied P1's 50 ppm/h to P5's 600-s cadence, giving "≈8σ, already rejected by the symmetric bisquare". P5's own noise is 80 ppm/h (V ≤ 12) to 240 ppm/h (worst case), i.e. ≈200–590 ppm per 600 s. A 0.1 % dip is therefore ≈1.7–5σ per cadence, which is not beyond the 3.37σ rejection threshold for most P5 stars.

It also overstated the field size ("≳250,000 light curves per field"): the 245,000 P5 stars are cumulative over ≥ 2 fields, and ESA's use case allots ≈147,000 on-board 600-s light curves per pointing.

The "most effective in our Kepler tests" phrase rested on the preliminary catalogue-depth re-binning. It is softened and kept to depth only.

- **Referee asks:** Give the magnitude range meant by "bright stars", the number of such targets, and the timescale of the 30–50 ppm noise figure.
- **Manuscript location:**
  - [preprint.tex:L603-L610](../../overleaf/v2/preprint.tex#L603): "The upcoming PLATO mission \citep{rauer2014} is expected to achieve noise levels of 30 to 50~ppm for bright stars, placing even shallow transits at 20 to $30\sigma$. At these signal-to-noise ratios, the asymmetric weight will assign near-zero weight to transit points, providing nearly perfect depth preservation. Moreover, PLATO will monitor hundreds of thousands of stars at 2-minute cadence …"
  - Also [L593-L601](../../overleaf/v2/preprint.tex#L593) and [L636](../../overleaf/v2/preprint.tex#L636).
- **Category:** text edit; citation.
- **What already exists (verified from Rauer et al. 2025, "The PLATO mission", Experimental Astronomy 59(3), 26, doi:10.1007/s10686-025-09985-9; arXiv:2406.05447v2, §6.1, Tables 4–5, §11):**
  - **P1:** ≥ 15,000 F5–K7 dwarfs and subgiants, V ≤ 11, noise < 50 ppm in 1 h. "For the brighter stars in the sample (V < 10 mag) a noise level as low as 34 ppm in 1 hour can be reached." Normal cameras, 25-s cadence, imagettes.
  - **P2:** ≥ 1,000 of the same type with V ≤ 8.5, same noise requirement.
  - **P4:** ≥ 5,000 late-K/M dwarfs with V ≤ 16, 25 s.
  - **P5:** ≥ 245,000 F5–K7 dwarfs and subgiants, V ≤ 13, "cumulative over at least two target fields". Most are on-board light curves with **600-s** sampling; 10 % at 50 s; 9,000 as 25-s imagettes. Performance: 80 ppm in 1 h at V ≈ 12 (Table 5); the worst P5 case is ≈240 ppm/h (V = 13 at the edge of the field).
  - Fast cameras: 300 stars at 2.5 s.
  - `rauer2014` in the bib is the PLATO 2.0 proposal paper.
  - The repo's post-v2 `plato_simulation.py` is H-UMI-era and assumes "50 ppm per point" at 25 s; it is not used here.
- **Gap:**
  - No magnitude, no count and no timescale.
  - "2-minute cadence" is wrong.
  - "20 to 30σ" divides a 0.1 % depth by per-hour noise, but UMI weights act on single cadences.
  - At 50 ppm h^1/2 white noise, the per-cadence scatter is 50·√(3600/25) ≈ **600 ppm at 25 s** (≈410 ppm at 34 ppm h^1/2). A 0.1 % dip in P1 is therefore ≈1.7–2.5σ per point, the same regime as the Kepler sample.
  - P5 light curves are 600-s and have their own noise. Table 5 gives 80 ppm h^1/2 for V ≤ 12, and the §3 text gives 240 ppm h^1/2 for the worst P5 case. That is ≈196 and ≈590 ppm per 600-s cadence, so a 0.1 % dip is ≈5σ and ≈1.7σ per point.
  - Only the brighter P5 stars therefore lie beyond the 3.37σ symmetric rejection threshold (audit 08-11). (Corrected on referee-check: the text said "≈122 ppm at 600 s … ≈8σ", which applied P1's 50 ppm h^1/2 to P5's cadence.)
  - The known-planet re-binning shows no UMI gain at per-point S/N ≥ 10 (R7).
  - At 25 s a 0.5-d window is 1,728 samples, beyond the 512-sample kernel limit ([umi.py:L101](../../torchflat/umi.py#L101)), so the "69× speedup" does not carry over without binning.
- **Proposed action:** replace L603–610 with the text below and add the `rauer2025` bib entry.
  ```latex
  PLATO \citep{rauer2025} will observe at least 15,000 F5--K7 dwarf and
  subgiant stars with $V\le11$ (sample P1) at 25-s cadence, with a
  required noise level below 50~ppm in 1~h (about 34~ppm in 1~h for
  $V<10$), and at least 245,000 such stars with $V\le13$ (sample P5,
  cumulative over at least two fields), most of them as on-board light
  curves with 600-s sampling and noise levels of $\lesssim$80~ppm in 1~h
  for $V\le12$ (up to $\approx$240~ppm in 1~h for the faintest P5 stars).
  Because UMI's weights act on
  individual cadences, the relevant quantity is the per-cadence scatter:
  for white noise, 34--50~ppm in 1~h corresponds to $\approx$400--600~ppm
  per 25-s cadence, and 80--240~ppm in 1~h to $\approx$200--590~ppm per
  600-s cadence, so a 0.1\% transit lies at $\approx1.7$--$2.5\sigma$
  per cadence in P1 and at $\approx1.7$--$5\sigma$ in P5.
  Both samples therefore fall largely within the range of per-cadence
  depth-to-noise ratio over which the asymmetric weighting changed the
  recovered depth in our tests (Section~[R7]); for the brightest P5 stars
  such transits already exceed the $3.4\sigma$ rejection threshold of the
  symmetric bisquare. With $\sim$10$^5$ light curves per pointing, GPU
  detrending remains attractive; at 600-s cadence a 0.5-d window spans
  72 samples and runs on the fused kernel, whereas at 25-s cadence it
  spans 1,728 samples, beyond the 511-sample limit of the fused kernel,
  so either binning or the sort-based implementation would be used.
  ```
  (corrected on referee-check) Four changes were made to this paragraph:
  - The P5 per-cadence S/N was fixed: it was "≈120 ppm … ≈8σ … already rejected by the symmetric bisquare".
  - "≳250,000 light curves per field" became "∼10⁵ per pointing". Rauer et al. 2025 §6.2 gives 147,000 600-s light curves per pointing in use case 1, and 245,000 is cumulative.
  - "most effective in our Kepler tests" became a conditional depth-only statement that points to the R7 run.
  - The kernel cap is now 511 samples.

  None of this wording claims improved detection.
  ```bibtex
  @ARTICLE{rauer2025,
    author  = {{Rauer}, H. and {Aerts}, C. and {Cabrera}, J. and others},
    title   = "{The PLATO mission}",
    journal = {Experimental Astronomy},
    year    = 2025,
    volume  = 59,
    number  = 3,
    eid     = {26},
    pages   = {26},
    doi     = {10.1007/s10686-025-09985-9},
    eprint  = {2406.05447},
    archivePrefix = {arXiv}
  }
  ```
  **TODO:** replace this with the ADS export (full author list, bibcode). The fields above were verified against arXiv and the Springer landing page.
  - Also soften L593 ("advantage grows with photometric precision") into "the advantage depends on the per-cadence depth-to-noise ratio (Section [R7])".
- **Proposed stance for the response letter:** Agree. We now name PLATO's P1 (V ≤ 11, ≥ 15,000 stars, < 50 ppm in 1 h, 25-s cadence) and P5 (V ≤ 13, ≥ 245,000 stars over at least two fields, 600-s light curves, ≲ 80 ppm in 1 h for V ≤ 12) samples, citing Rauer et al. (2025). We correct the cadence, and we replace the per-hour signal-to-noise argument with the per-cadence one relevant to UMI's weights.
- **Effort:** S.
- **Risks / decision points for the author:**
  - The revised paragraph is more modest: the "nearly perfect depth preservation" claim goes.
  - The author might decide to shorten §4.8 to two sentences.

### G1 — Fit the limb-darkened model in tandem with detrending

**Referee-check:** ✅ Would satisfy. The remark is advisory. The proposal agrees, adds an explicit search-versus-characterisation subsection, and reframes the paper's box-depth metric as a search-stage distortion measure. It also documents a masking workflow the code supports.

The code claims were re-verified:
- `umi_kernel.cu:L184-L193` gathers only valid, same-segment cadences.
- `umi.py:L198-L200` writes the trend at every window position.
- `umi.py:L216-L221` NaNs only the returned `detrended`.
- `gaps.detect_gaps` builds segments from time alone, so masked cadences keep their segment.
- wotan 1.10's `running_segment` applies `mask` to biweight (`slider.py:L41-L44`).

Two refinements follow.
- Hippke et al. (2019, §V.4 "Masking known transits", verified on ar5iv) already states that "in a post-detection analysis … it is best practice to mask the in-transit points". Cite it in the new paragraph; it is already in the bib.
- The masking support exists at the `umi_detrend` function level only. `preprocess_track_a` and the CLI have no transit-mask argument, although in-transit cadences could be flagged through `qualities`. The paper should say "the `umi_detrend` function".

The ≈30 % known-planet error figure is corrected below. Nothing in the proposed wording claims detection.

- **Referee asks (general remarks):** The subsequent limb-darkened model fit should be done in tandem with any detrending or filtering, so that detrending does not perturb the transits.
- **Manuscript location:**
  - Depth is measured on detrended data with a box estimator: [preprint.tex:L300-L303](../../overleaf/v2/preprint.tex#L300) "detrended, and the recovered depth was compared to the injected depth. The error metric is the median of per-star absolute percentage errors." The estimator in code is `median(out) − median(in)` (e.g. [rerun_planets.py:L73-L85](../../benchmarks/rerun_planets.py#L73)).
  - The known-planet comparison uses catalogue (model) depths as reference: [L397-L400](../../overleaf/v2/preprint.tex#L397).
  - The only characterisation remark is at [L569-L570](../../overleaf/v2/preprint.tex#L569): "GP modeling should be applied to individual targets of interest for precise parameter estimation."
- **Category:** text edit; citation; optional small experiment.
- **What already exists (verified):**
  - The repo has **no** joint fit-plus-detrend and no transit masking for UMI.
  - [depth_estimator.py](../../torchflat/depth_estimator.py) (untracked, not in the submitted package) fits an LD template *after* detrending, with the baseline fixed at 1.0 ([L66](../../torchflat/depth_estimator.py#L66); audit 02-22 shows a −400 ppm offset shifts depth by +371 ppm). It is used only by the H-UMI phase-3 scripts (`phase3_per_planet_ld_validation.py`, `phase3_gls_uncertainty_bootstrap.py`, `ld_injection_depth.py`), so it is not UMI evidence. The LD-injection result is also invalid (audit 11-20).
  - The only transit masking in the code is H-UMI's internal self-flagging ([hierarchical.py:L839-L858](../../torchflat/hierarchical.py#L839)), which is excluded by the UMI-only decision.
  - **UMI already supports masking through `valid_mask`:**
    - The kernel gathers only valid cadences into each window ([umi_kernel.cu:L184-L193](../../torchflat/csrc/umi_kernel.cu#L184)).
    - The trend is still computed at every position, including masked cadences ([umi.py:L198-L200](../../torchflat/umi.py#L198)).
    - Only the returned `detrended` array is NaN-ed at masked cadences ([umi.py:L216-L221](../../torchflat/umi.py#L216)). Users can divide by the returned `trend`.
  - wotan offers `flatten(..., mask=)` and `wotan.transit_mask` for the comparison (checked in the installed wotan 1.10, `flatten.py:L41, L194-L197`, `helpers.py:L5`).
  - The known-planet errors against catalogue depths are ≈18–40 % for all methods (TESS ≈18–21 %, Kepler ≈32–40 %; E4a) (corrected on referee-check; it was "≈30 %"). Part of that is the box-vs-LD-model definition, which a joint fit would remove.
- **Gap:** The paper does not separate search-stage detrending from characterisation, and it gives no recommended workflow for fitting depths.
- **Proposed action:**
  1. New §4 subsection (after [L570](../../overleaf/v2/preprint.tex#L570)):
     ```latex
     \subsection{Detrending for Search versus Characterisation}
     UMI is intended for the search stage, where transit times are unknown
     and the detrended light curve is passed to a search algorithm such as
     BLS or TLS, to machine-learning classifiers, or to diagnostic plots.
     The depth-recovery metric of Section~\ref{sec:validation} quantifies
     how much a transit is distorted at this stage. Once a candidate's
     ephemeris is known, its parameters---including the limb-darkened
     depth---should be estimated with the transit model fitted
     simultaneously with a model of the baseline, for example a Gaussian
     process \citep{foremanmackey2017,espinoza2019}, so that detrending
     cannot bias the transit shape. If a precomputed trend is used instead,
     the in-transit cadences should be excluded from the trend estimate and
     the baseline level left free in the fit, as recommended by
     \citet[][Section~V.4]{hippke2019}. The \texttt{umi\_detrend} function
     supports the former directly: cadences flagged as invalid are excluded
     from every window, while the trend is still evaluated at them.
     ```
     (corrected on referee-check: the Hippke et al. 2019 §V.4 citation was added, and "UMI supports" became "The `umi_detrend` function supports", because the pipeline and CLI expose no mask argument.)
     Bib: Espinoza, N., Kossakowski, D., & Brahm, R. 2019, MNRAS, 490, 2262 (juliet; bibcode 2019MNRAS.490.2262E, verified). **TODO:** ADS BibTeX export.
  2. §3.2 ([L302-L303](../../overleaf/v2/preprint.tex#L302)): add "Depths are measured with a box estimator, median(out-of-transit) − median(in-transit), on the detrended flux, as a search-stage diagnostic rather than a model fit."
  3. Optional demonstration (recommended if the author wants a quantitative answer): re-run the known-planet or R7 injection sample with in-transit cadences masked (UMI `valid_mask`; wotan `mask=`) and report masked vs unmasked depth ratios per method. This shows the residual detrending distortion vanishes with masking, and exposes the need for a free baseline under the UMI offset.
- **Proposed stance for the response letter:** Agree. UMI is designed for the search stage, and final transit parameters should come from a fit performed together with the baseline model, or at least with in-transit data masked from the trend. We now say this explicitly, describe how to do it with UMI's mask input, and frame our depth metric as a search-stage distortion measure.
- **Effort:** S for text. The optional experiment is M: 802 planets × 2 (masked/unmasked) × 3 methods ≈ 10 min of compute, but the 81 TESS KP light curves must be re-downloaded because the S6–S12 folders are gone.
- **Risks / decision points for the author:** If the masked-fit demonstration is run, it will show that for characterisation all methods converge. That is consistent with "UMI is a search-stage tool", but it limits any claim about final depths.

---

## Evidence appendix

All scripts are in [`_scratch/`](_scratch/). Run them with `D:/TorchFlat/.venv312/Scripts/python.exe <script>` from `D:\TorchFlat\audit\referee\_scratch`. Each takes < 1 min except `r11_sim_run.py` (≈55 s) and `r14_kepler_var.py` (≈50 s).

### E1 — Transit-duration distribution (R3)

Query (2026-09-22 18:35 UTC):
```
curl -s -o pscomppars_trandur.csv "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,hostname,pl_trandur,pl_orbper,tran_flag,disc_facility,sy_tmag,sy_kepmag,pl_trandep,st_rad+from+pscomppars&format=csv"
python r3_durations.py
```
Results: rows 6,366; N(`pl_trandur`) = 4,649.

| Percentile | 10 | 25 | 50 | 75 | 90 | 95 | 97.5 | 99 | 99.9 | max |
|---|---|---|---|---|---|---|---|---|---|---|
| T14 (h) | 1.57 | 2.19 | 3.14 | 4.61 | **6.62** | 8.41 | 10.63 | 13.46 | 23.46 | **53.60** |

| Threshold (h) | 3 | 4 | 5 | 5.68 | 6 | 6.6 | 8 | 10 | 12 | 16 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Share of planets longer | 53.7 % | 33.7 % | 20.7 % | 15.5 % | 13.4 % | 10.2 % | 5.9 % | 3.0 % | 1.55 % | 0.47 % | 0.11 % |

Re-run on referee-check (identical output). Restricted to `tran_flag=1` (N = 4,645): P50 3.14, P90 6.62, P99 **13.33**, max 53.60 h; > 4 h 33.7 %.

The ten longest: EPIC 248847494 b 53.6; K2-99 c 33.6 (`tran_flag=0`, so exclude it from an observed-transit distribution); Kepler-279 e 24.7; TOI-2180 b 24.1; Kepler-849 b 24.0; KIC 9663113 b 23.2; Kepler-1654 b 23.0; Kepler-460 c 21.4; Kepler-1514 b 21.3; KIC 5437945 b 21.3.

### E2 — TESS noise vs Tmag (R6)

`r6_stassun_model.py` gives the Stassun et al. 2017 (v1–v3) / Ricker Fig. 8 polynomial. `r6_s1_noise.py` reads SPOC S1 headers (N = 1,589, every 10th file).

| Tmag bin | N | median CDPP1_0 [16–84 %] (ppm) | CDPP0_5 | CDPP2_0 | ×√30 per 2 min | model σ₁ₕ at bin centre |
|---|---|---|---|---|---|---|
| 7–8 | 80 | 89 [68–141] | 114 | 72 | 486 | 82 (T = 7.5) |
| 8–9 | 305 | 128 [105–165] | 159 | 109 | 704 | 110 |
| 9–10 | 403 | 188 [154–227] | 249 | 145 | 1027 | 162 |
| 10–11 | 372 | 294 [235–372] | 395 | 220 | 1608 | 259 |
| 11–12 | 180 | 492 [396–673] | 660 | 373 | 2692 | 444 |
| 12–12.5 | 38 | 883 [750–1264] | 1193 | 682 | 4837 | 693 |
| 12.5–13 | 36 | 1192 [1045–2118] | 1639 | 883 | 6530 | 952 |
| 13–13.5 | 34 | 1971 [1547–2884] | 2615 | 1492 | 10797 | 1330 |
| 13.5–14 | 21 | 2557 [2177–2999] | 3442 | 1955 | 14008 | 1897 |

Model: σ₁ₕ = 1000 ppm at T = 12.83; 200 ppm at T = 9.97; per-2-min 1000 ppm at T = 9.78. S1 running median: 224 ppm (T = 10), 1067 (T = 12.5), 1223 (T = 12.8).

### E3 — Evaluation-sample demographics (R6, R7)

- **TESS S6** (`r11_deficit.py` part a). 1,000 TIC IDs come from `benchmarks/results/fig1_ld_injection.json` `per_run[].star`: the first 1,000 sorted S6 files with > 1000 valid cadences, which is effectively the Table 1 set (that used > 500). Tmag comes from MAST `Mast.Catalogs.Filtered.Tic` and is saved in `s6_tic_mags.json`.
  - Median 9.60, IQR 8.53–11.02, 5–95 % 5.72–14.10.
  - Counts: < 8: 122; 8–9: 234; 9–10: 229; 10–11: 164; 11–12: 53; ≥ 12: 198.
- **Kepler Q5** (`r7_kepler_noise.py`), first 1,000 Q5 LC files: median Kp 14.64 (IQR 13.52–15.38); median CDPP3_0 165 ppm, i.e. ≈405 ppm per 30 min and ≈286 ppm per 1 h under white noise.
  - The measured point-to-point white noise is ≈318 ppm per 30 min: the first 200 rows of `r14_kepler_var.npy` ≈ the first 1,000 files; 301 ppm for the whole every-5th sample, against 356 ppm from CDPP (added on referee-check). CDPP×√6 overstates the per-cadence scatter by ≈20–25 %.
- Every 5th Q5 file, median CDPP3_0 by Kp:

  | Kp | 8–10 | 10–11 | 11–12 | 12–13 | 13–14 | 14–15 | 15–16 |
  |---|---|---|---|---|---|---|---|
  | CDPP3_0 (ppm) | 53 | 55 | 51 | 57 | 79 | 127 | 222 |
  | per-30-min (ppm) | 130 | 135 | 125 | 139 | 194 | 311 | 545 |

### E4 — Known-planet errors re-binned (R7, R3)

`r7_known_planets.py` and `r7_known_planets_2d.py`. Inputs: [known_planet_recovery_all.json](../../results/known_planet_recovery_all.json); KOI cumulative table (query below, 2,748 confirmed rows); local ExoFOP TOI CSV; FITS headers.
```
curl -s -o koi_cumulative_confirmed.csv "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid,kepoi_name,kepler_name,koi_kepmag,koi_duration,koi_depth,koi_period,koi_model_snr,koi_srad+from+cumulative+where+koi_disposition='CONFIRMED'&format=csv"
```
Errors are |rec − pub|/pub (%) against catalogue depths, with the fixed W = 0.5 d. "Win" means UMI_err < biweight_err (ties excluded). The CI is Wilson 95 %; Δ is the median of the paired (UMI − biweight) difference with a bootstrap 95 % CI.

**E4a. Overall (802-planet paper set).**

| Mission | N | med UMI | med bw | med Welsch | UMI win rate | Δ (pp) |
|---|---|---|---|---|---|---|
| Kepler | 721 | 31.7 | 38.8 | 39.6 | 464/715 = 0.65 [0.61, 0.68] | −3.6 [−4.9, −2.3] |
| TESS | 81 | 18.3 | 20.8 | 18.2 | 46/80 = 0.57 [0.47, 0.68], p = 0.22 | −1.1 [−2.6, +0.2] |

**E4b. By magnitude (751 Kepler / 81 TESS pairs with UMI and biweight non-null).**

| Bin | N | med UMI / bw | win rate [CI] | Δ (pp) |
|---|---|---|---|---|
| Kp < 12 | 61 | 25.2 / 32.5 | 0.63 [0.51, 0.74] | −2.0 [−9.4, 0.0] |
| Kp 12–13 | 62 | 39.6 / 38.1 | 0.61 [0.49, 0.72] | −4.7 [−8.8, +2.5] |
| Kp 13–14 | 146 | 37.3 / 43.5 | 0.69 [0.61, 0.76] | −4.6 [−5.9, −1.7] |
| Kp 14–15 | 238 | 32.1 / 38.6 | 0.62 [0.56, 0.68] | −3.4 [−5.6, −0.9] |
| Kp ≥ 15 | 244 | 34.0 / 39.8 | 0.66 [0.60, 0.72] | −3.6 [−6.0, −1.4] |
| T 9–10 | 12 | 21.2 / 22.5 | 0.25 [0.09, 0.53] | +0.5 |
| T 10–11 | 16 | 15.7 / 16.8 | 0.44 [0.23, 0.67] | +0.2 |
| T ≥ 11 | 50 | 18.1 / 22.5 | 0.67 [0.53, 0.79], p = 0.02 | −2.6 [−6.1, −0.6] |

**E4c. By per-point depth/σ and by duration (Kepler, 751).** Per-point σ = CDPP3_0·√6 from the file header. For TESS, σ comes from the model (E2) ×√30. The CDPP-based σ is ≈25 % above the measured point-to-point σ (E3), so the true d/σ is ≈1.25× the bin labels (noted on referee-check).

| Bin | N | med UMI / bw | win rate | Δ (pp) |
|---|---|---|---|---|
| d/σ < 1 | 264 | 41.5 / 41.4 | 0.49 | +0.4 |
| 1–3 | 318 | 33.5 / 41.7 | 0.73 | −7.0 |
| 3–10 | 86 | 19.6 / 30.5 | 0.81 | −6.9 |
| ≥ 10 | 45 | 12.6 / 14.2 | 0.64 | −0.2 |
| T14 < 3 h | 305 | 28.8 / 32.0 | 0.56 | −0.7 |
| 3–4 h | 166 | 29.6 / 35.3 | 0.63 | −3.2 |
| 4–6 h | 166 | 31.3 / 44.2 | 0.72 | −7.1 |
| 6–8 h | 74 | 45.8 / 57.9 | 0.77 | −13.5 |
| ≥ 8 h | 40 | 62.5 / 73.9 | 0.85 | −14.6 |

TESS by duration: < 3 h: 0.45 (+0.1 pp, N = 39); 3–4 h: 0.65 (−2.6, N = 23); 4–6 h: 0.72 (−10.2, N = 18).

**E4d. Duration × per-point S/N (802 set, Kepler).**

| | d/σ < 1 | 1–3 | ≥ 3 |
|---|---|---|---|
| T14 < 4 h | N = 175, win 0.47, Δ +1.4 | N = 186, 0.68, −4.6 | N = 74, 0.62, −0.5 |
| T14 ≥ 4 h | N = 76, 0.57, −1.5 | N = 119, **0.82, −10.6** | N = 54, **0.92, −19.1** |

### E5 — UMI depth deficit vs depth, noise and duration (R11, R3)

`r11_deficit.py` reads [injection_recovery.json](../../results/hierarchical/injection_recovery.json) (UMI α = 2, c = 5, W = 0.5 d; 100 S6 stars; P ~ U(1, 10) d; T14 ~ U(2, 6) h; negative recoveries kept). Model σ₂ₘᵢₙ uses MAST Tmag.

**E5a. Deficit by depth.**

| Depth (ppm) | 500 | 1000 | 2000 | 5000 | 10000 | 50000 |
|---|---|---|---|---|---|---|
| median signed bias | −29.4 % | −24.9 % | −12.3 % | −3.0 % | −1.5 % | −0.3 % |
| median deficit (ppm) | 147 | 249 | 245 | 149 | 151 | 166 |
| share with rec ≤ 0 | 0.12 | 0.06 | 0.03 | 0.01 | 0 | 0 |

**E5b. Median signed bias by T14 (`r3_injrec_duration.py`).**

| Depth (ppm) | 2–3 h | 3–4 h | 4–5 h | 5–6 h |
|---|---|---|---|---|
| 500 | −12.0 % | −20.4 % | −30.1 % | −39.4 % |
| 1000 | −6.0 % | −16.0 % | −27.3 % | −32.7 % |
| 2000 | −5.2 % | −7.9 % | −16.4 % | −20.0 % |
| 5000 | −0.8 % | −1.6 % | −4.2 % | −3.8 % |
| 10000 | −0.4 % | −0.8 % | −2.1 % | −1.8 % |

**E5c. Noise dependence.**
- Deficit/σ₂ₘᵢₙ, median: 0.085 / 0.112 / 0.102 / 0.080 / 0.081 / 0.098 (T14 2–4 h; depths 500 → 50000 ppm) and 0.214 / 0.336 / 0.333 / 0.203 / 0.213 / 0.216 (4–6 h).
- Spearman ρ(deficit, σ): +0.30 (500 ppm, 2–4 h) to +0.53 (2000 ppm, 4–6 h). p < 0.005 for every depth ≥ 1000 ppm except 1000 ppm at 4–6 h (ρ = +0.13, p = 0.36).
  - The 500 ppm, 4–6 h cell has ρ = −0.10 (p = 0.46), which the range above omitted (corrected on referee-check). Both 500-ppm cells are noise-dominated (12 % of recoveries ≤ 0).
- At 1000 ppm, median |err| by Tmag: 18.2 % (< 9.5, N = 55), 26.5 % (9.5–10.5, N = 24), 44.3 % (≥ 10.5, N = 21).

**E5d. Fig. 2 data converted to ppm** (`r11_fig2_ppm.py`; see the R11 section).

### E6 — Mechanism check (numpy re-implementation; one realisation; R11)

`r11_sim_run.py`, generated from `r11_sim.py`. Setup: white noise σ₂ₘᵢₙ = 1000 ppm, 13.7 d at 2 min, P = 1 d box, W = 361. The paired deficit is measured against a perfect detrender on the same noise.

Re-run on referee-check (output in `_scratch/C_rc/r11_sim.json`): every cell below is reproduced exactly. The script docstring says "P=1.5 d", but the code, and this table, use P = 1 d.

| T14 | W/T14 | d/σ | UMI α = 2 | UMI α = 1 | wotan biweight | UMI α = 2 OOT baseline |
|---|---|---|---|---|---|---|
| 2 h | 6 | 0.2 / 0.5 / 1 / 2 / 5 / 20 | 6.4 / 7.1 / 6.1 / 2.8 / 0.6 / 0.2 % | 9.5 / 9.7 / 8.5 / 5.6 / −0.1 / 0.0 % | 10.4 / 10.1 / 8.7 / 6.2 / 0.2 / 0.0 % | −355 to −385 ppm |
| 4 h | 3 | same | 31.9 / 22.6 / 17.6 / 9.8 / 2.0 / 0.5 % | 22.4 / 21.7 / 19.9 / 18.7 / 0.7 / 0.0 % | 21.6 / 21.7 / 20.2 / 19.2 / 13.7 / 0.0 % | −295 to −382 ppm |
| 6 h | 2 | same | 18.4 / 25.9 / 27.0 / 23.7 / 7.1 / 1.2 % | 15.7 / 27.6 / 30.3 / 34.0 / 45.8 / −0.1 % | 17.8 / 27.7 / 30.4 / 33.2 / 41.3 / 48.0 % | −229 to −367 ppm |

The UMI α = 2 absolute floor at d/σ = 20 is 33 / 103 / 234 ppm (0.03 / 0.10 / 0.23σ) for T14 = 2 / 4 / 6 h. This is consistent with the real-data E5c values.

### E7 — `injection_grid_umi.json`, α = 1.5, |median − d|/d (R3)

`r3_grid.py`: median over periods ≥ 2 d with non-null results.

| T14 (h) | W/T14 | 500 ppm | 1000 | 3000 | 5000 | 10000 | 30000 | 50000 |
|---|---|---|---|---|---|---|---|---|
| 1 | 12 | 2.9 | 2.1 | 0.9 | 0.6 | 0.3 | 0.1 | 0.1 |
| 2 | 6 | 10.5 | 8.8 | 2.8 | 1.6 | 0.9 | 0.3 | 0.2 |
| 3 | 4 | 17.1 | 15.3 | 5.6 | 2.6 | 1.2 | 0.4 | 0.2 |
| 5 | 2.4 | 34.4 | 33.3 | 29.4 | 22.9 | 2.4 | 0.6 | 0.4 |
| 8 | 1.5 | 56.9 | 58.4 | 62.7 | 67.8 | 75.8 | 68.2 | 72.2 |

### E8 — Kepler variability fractions (R14)

`r14_kepler_var.py` (table in the R14 section). McQuillan et al. 2014 counts via VizieR TAP (`Rper` in TAP units = ppm × 100):
```
SELECT COUNT(*) FROM "J/ApJS/211/24/table1" WHERE Rper>1000000   -> 9352   (R_per > 1 %)
SELECT COUNT(*) FROM "J/ApJS/211/24/table1" WHERE Rper>500000    -> 18784  (R_per > 0.5 %)
SELECT COUNT(*) FROM "J/ApJS/211/24/table1" WHERE Rper>2270000   -> 1699   (5.0 %: check against the published 95th pct 22,700 ppm)
SELECT COUNT(*) FROM "J/ApJS/211/24/table1" WHERE Rper<560000    -> 16934  (49.8 %: check against the published median 5,600 ppm)
```
(endpoint `https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync`, `lang=adql`). Denominators: 34,030 periodic / 133,030 main-sequence targets (ReadMe abstract). The table2 (non-periodic) query did not return; that is why the 7.0 % is a lower limit.

### E9 — PLATO facts (R18)

Rauer et al. 2025 (arXiv:2406.05447v2, text extracted to `_scratch/plato2025.txt`): Table 4 (sample requirements), §6.1.1 (P1/P2: "V ≤ 11 mag and a noise level of <50 ppm in 1 h"; "V < 10 mag … 34 ppm in 1 hour"; "25 sec sampling cadence"), §6.1.3 (P5: "At least 245000 dwarf and subgiant stars (F5-K7) with V ≤ 13 mag … final sampling of these light curves will then be 600 sec"), Table 5 (80 ppm/√h at P5 V ≤ 12), and the §3 text ("240 ppm, representing the worst of the P5 distribution (magnitude 13 observed at the edge of the field of view)"). Journal reference verified: Exp. Astron. 59(3), 26 (2025), doi:10.1007/s10686-025-09985-9.

### E10 — Other verified literature and code facts

- Hippke et al. 2019 quotes are from ar5iv 1906.00966, §IV.5, §IV.6 and §VI (see R3).
  - Re-verified on referee-check (`_scratch/C_rc/hippke2019.html`). The "w/T14 ≳ 2.2 … ≳ 98 % of the flux integral" sentence is the Fig. 8 caption, whose float sits in §IV.5; the same statement is repeated in the §IV.6 text. The Gaussian-noise case uses depth = 10σ per point.
  - §V.4 "Masking known transits" supports G1.
- Re-verified via Crossref on referee-check (volume, page and first authors match):
  - Rauer et al. 2025, ExA 59(3), 26;
  - Sullivan et al. 2015, ApJ 809, 77;
  - Stassun et al. 2018, AJ 156, 102;
  - McQuillan et al. 2014, ApJS 211, 24;
  - Espinoza et al. 2019, MNRAS 490, 2262.
- Stassun et al. polynomial: `_scratch/st_v3.txt` (arXiv:1706.00495v3, pp. 24–25). It is absent from the published v6 (`_scratch/stassun2018.txt`), which states the CTL uses "the methodology of Sullivan et al. (2015)". The polynomial is re-verified as present in v1, v2 and v3; its footnote 9 says it is written in I_C, used as a proxy for T.
- `ticgen` (doi:10.5281/zenodo.888217): the Zenodo API record lists **Tom Barclay** as the only creator (v1.0.0, 2017-09-10). "Jaffe & Barclay 2017" could not be verified because ADS returned a captcha. **Unverified author list** (flagged on referee-check).
- Sullivan et al. 2015 (ApJ 809, 77) §6.4 / Fig. 14 has the 60 ppm h^1/2 systematic floor (ar5iv).
- NEA DOIs (IPAC DOI page): PS 10.26133/NEA12; PSCompPars 10.26133/NEA13; KOI cumulative 10.26133/NEA4.
- Kernel/window code facts: [umi.py:L35](../../torchflat/umi.py#L35), [L80-L83](../../torchflat/umi.py#L80), [L101](../../torchflat/umi.py#L101), [L198-L221](../../torchflat/umi.py#L198); [umi_kernel.cu:L15](../../torchflat/csrc/umi_kernel.cu#L15), [L184-L244](../../torchflat/csrc/umi_kernel.cu#L184) (the scale is computed once from the median and fixed during the 5 iterations).
- Scratch outputs: `r6_s1_noise.json`, `s6_tics.json`, `s6_tic_mags.json`, `r7_known_planets.json`, `r11_sim.json`, `r14_kepler_var.npy`, `pscomppars_trandur.csv`, `koi_cumulative_confirmed.csv`.
- Referee-check re-runs (2026-09-23, CPU only) wrote to `_scratch/C_rc/`: `hippke2019.html`, `sullivan2015.html`, `r11_sim.json`, `r14_kepler_var.{json,npy}`, `r6_s1_noise.orig.json`. The original scratch outputs were left in place, except `r6_s1_noise.json`, which was rewritten with identical content.

---

## Referee-check summary

Adversarial re-check, 2026-09-23. Every script-backed number in this file was re-run: `r3_durations`, `r3_injrec_duration`, `r3_grid`, `r6_stassun_model`, `r6_s1_noise`, `r7_kepler_noise`, `r7_known_planets`, `r7_known_planets_2d`, `r11_fig2_ppm`, `r11_deficit`, `r11_sim_run` and `r14_kepler_var`, plus the McQuillan VizieR TAP counts. The results reproduce except where marked "(corrected on referee-check)".

Citations were checked on Crossref, ar5iv, the IPAC DOI page, the VizieR ReadMe and the Zenodo API. The code line references were checked against the working tree. One citation could not be verified: the `ticgen` author list (Zenodo gives Barclay only; ADS was unreachable). It is not proposed for the bib.

| Item | Verdict | Main gap |
|---|---|---|
| R3 | ✅ Would satisfy | Intro text is sufficient. The §4.2 [X]/[Y] window recommendation must be backed by the new duration × window test or deleted. Fixed here: the Kepler kernel cap is 10.4 d, not 10.6 d; the duration statistics now use tran_flag = 1 (P99 13.3 h); the long-window CPU cost is 2–6× the estimate. |
| R6 | ✅ Would satisfy | Fixed here: the offset wording no longer mixes the 10k-star −451 ppm with the model σ of a different sample ("about half" became ≈0.4σ, matching cluster B). The Kepler per-cadence σ is ≈320–400 ppm, not ≈400. Cite the I_C polynomial as Ricker Fig. 8 via Stassun v3, not Sullivan/Ricker alone. The ADS BibTeX is still TODO. |
| R7 | ✅ Would satisfy (if the stratified run is executed) | The known-planet re-binning alone would not satisfy: catalogue-depth reference, fixed W, Kp < 13 not significant, 751-record superset rather than the paper's 721. A T = 14–16 TESS bin is missing, and the PDCSAP caveat on R_var is needed. Fixed here: the stance no longer pre-states the d/σ result. The S1-or-S6 decision is still open. |
| R11 | ✅ Would satisfy | Fixed here: the σ/d scaling is restricted to d ≳ σ, and the unqualified claim that biweight/α = 1 converge to 0 for d ≳ 3σ is withdrawn (false for W/T14 ≤ 3). Deficit is ≈90–150 ppm. Table 1 shallow cells are "dominated by", not "pure", noise. The new Fig. 2 depends on the R7 run. |
| R14 | ✅ Would satisfy | Fixed here: the claim that variability adds to the offset is now conditional on the R7 variability split. T ≳ 13.7 instead of 13.8. Open: harmonise with cluster B, which still attributes the −7,240 ppm to variability. |
| R18 | ✅ Would satisfy (after correction) | Fixed here: P5's 600-s light curves sit at ≈1.7–5σ per cadence for a 0.1 % dip, not ≈8σ, so the claim that such transits are already rejected by the symmetric bisquare is withdrawn. The field size is ∼10⁵ per pointing, not ≳250,000 per field. "Most effective" is softened to a depth-only, R7-conditional statement. The ADS BibTeX for rauer2025 is still TODO. |
| G1 | ✅ Would satisfy | Add Hippke et al. 2019 §V.4 (already in the bib) as support. Say "the `umi_detrend` function supports masking", because the pipeline and CLI have no mask argument. Known-planet errors are ≈18–40 %, not ≈30 %. The optional masked-fit demonstration is not required. |

Cross-cutting over-claim check: none of the proposed LaTeX in this cluster claims improved transit *detection*. The places that stated or implied results not yet in hand have been made conditional:
- R7 stance;
- R14 variability clause;
- R18 "most effective";
- R3 [X]/[Y] window recommendation.

Items that stay open and require the author's input are the new experiments (R3 step 4, R7) and the S1-or-S6 data decision.

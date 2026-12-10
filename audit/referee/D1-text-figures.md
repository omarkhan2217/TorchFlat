# Cluster D1: Text clarifications and figures (R4, R5, R8, R12, R13, R15, R16)

> Scope: triage and revision plan for referee items R4, R5, R8, R12, R13, R15 and R16 on `overleaf/v2/preprint.tex` (the version the referee reviewed). No manuscript, bib, figure or code file was modified. All computations are CPU-only. They use stored results, a few FITS headers, one synthetic light-curve demo run with the library's pure-PyTorch fallback, and matplotlib prototypes written to `audit/referee/_scratch/`. Revision constraint: **UMI only**. H-UMI is not proposed anywhere, and H-UMI-only results are not used as evidence. Date: 2026-09-23.

## Summary

- **Figure numbering.** The v2 figures are numbered in source order: Fig 1 = `fig7_weight_function`, Fig 2 = `fig6_asymmetry`, **Fig 3 = `fig1_accuracy`**, Fig 4 = `fig2_speed`, Fig 5 = `fig5_known_planets`, **Fig 6 = `fig4_multi_mission`**, Fig 7 = `fig3_kepler`.
  - R15's "Figure 3" is therefore `fig1_accuracy.pdf`.
  - No figure literally says "Neptune = 0.5%". The referee's 0.5% refers to the upper edge of the band shaded and labelled "Super-Earths & Sub-Neptunes", which covers 0.05–0.5% ([generate_figures.py:L87–90](../../figures/generate_figures.py#L87)).
- **R5 (`|1`).** In the code this is a **bitwise OR with 1**, which forces W to be odd. It is not a minimum of one cadence, so the referee's reading is wrong, but the referee is right that the notation is obscure.
  - The operation adds a cadence in both paper cases: TESS 2-min gives 0.5 d/Δt = 360.007 → 360 → **361**; Kepler LC gives 24.469 → 24 → **25**. Both were verified on real FITS headers.
  - The library also imposes W ≥ 3 ([umi.py:L80–83](../../torchflat/umi.py#L80)).
  - LaTeX-ready verbal wording is given below.
- **R13/R15: the planet labels in the paper do not fit a Sun-like star, and no single stellar radius makes them all consistent** (corrected on referee-check; the earlier text said they were all consistent with R⋆ ≈ 0.36–0.52 R☉).
  - The super-Earth and sub-Neptune labels imply a small host. "1000 ppm = super-Earth" (Table 1 caption, Fig 4 caption) needs R⋆ = 0.36–0.49 R☉. The Fig 3 band, which puts sub-Neptunes up to 0.5%, needs 0.50–0.52 R☉.
  - The other two labels imply larger hosts. The "5 ppm = exomoon" label fits R☉: a Moon-sized body gives 6.2 ppm across the Sun but 25 ppm across a 0.5 R☉ star. L301's "giant-planet" label for 1000 ppm needs R⋆ ≳ 1.7 R☉ if a giant is taken as ≥ 6 R⊕.
  - "5% = Jupiter → 0.46 R☉" is an illustrative check only. The word "Jupiter" appears nowhere in `preprint.tex` or `generate_figures.py`.
  - For R☉: Earth = 84 ppm, super-Earth (1.25–1.7 R⊕) = 131–243 ppm, Neptune = 0.125–0.127%, Jupiter = 1.06%. 1000 ppm corresponds to **3.4 R⊕** (a sub-Neptune) and 5 ppm to 0.24 R⊕, which is close to the Moon's 6.2 ppm.
  - An indicative sample of TESS 2-min targets has a median R⋆ ≈ 1.3 R☉.
  - The paper's own samples give similar values (added on referee-check). TIC v8 radii for the first 1,000 sorted S6 files, which is effectively the Table 1 set, have a median R⋆ of **1.19 R☉** (922 of 1,000 stars have a radius). The first 1,000 sorted Kepler Q5 files have a median of **0.99 R☉**. See [_scratch/refcheck_d1/r13_sample_radii.out](_scratch/refcheck_d1/r13_sample_radii.out).
  - **Recommendation:** use R☉ as the stated reference, add an R_p row to Tables 1–2 and a top R_p axis to Fig 3, remove the categorical band, and relabel the "super-Earth" captions.
- **R4 (flares).** The rewrite is straightforward. Its central point is honest and verified in code: **UMI's asymmetry acts only on negative residuals**, so positive excursions are treated as in a symmetric bisquare (w = 0 only beyond ≈ +3.4σ).
  - The upper-RMS scale is **inflated by flares**. In a synthetic test (library fallback, 40 realisations), a 10σ flare with a 20-min decay raised the scale ×2.0, against ×1.10 for a MAD. This locally *reduces* UMI's ≈ −0.40σ baseline offset by ≈ 0.17σ within ±0.25 d of the flare.
  - So the paper must not claim flare robustness. It should also tell the R9/R17 owner that the offset is not constant.
  - The existing real-data flare benchmark `tier2_flare.json` includes UMI, but it is **not usable in the paper**: it has a 🔴 transit-duration/window mismatch (audit 10-17), and the sector-6 FITS it needs are no longer on disk.
- **R8 (unfold).** Plain-language wording is drafted and checked against the code and a PyTorch test.
  - `unfold` returns a zero-copy strided view; the fallback's `.contiguous()` makes W copies. For a 50-star batch one float32 window copy is 1.29–1.42 GB at sector-1 lengths. At the paper's sector-6 length (15,678 cadences) it is **1.11 GB** (added on referee-check).
  - The fused kernel instead reads `flux[star, pos:pos+W]` directly in each thread.
  - The paper's "319 MB vs 6.6 GB" still lacks provenance (audit 08 C17).
- **R12.** Rename §3.3 to **"Depth Preservation for Confirmed Planets"**. Also update the intro roadmap (L121–122), the abstract clause (L46), the Fig 5 caption (L414–418) and the Fig 5 figure text. Optionally rename §3.2 as well.
  - Fig 5 **must not be regenerated without the audit 07-1 fix**. The published right panel shows Kepler UMI = 498; the correct value is **390**. "Others" is 416 in that panel; the correct value is **377**. 8 of UMI's 425 wins are exact ties.
  - The per-mission Welsch and biweight counts depend on how ties are broken (corrected on referee-check). The stored left panel (Welsch 179, biweight 160) and the text at L405 ("35 vs 38") use the tie order UMI > biweight > Welsch > SG. That order gives TESS {UMI 35, Welsch 38, biweight 8, SG 0} and Kepler {UMI 390, biweight 152, Welsch 141, SG 38}. The UMI counts and the "others" total are the same under either order.
- **R16 (fonts).** The paper figures print at **3.1–9.5 pt**. The smallest are the Fig 6 legend (3.1 pt), the Fig 4 bar labels (3.8 pt) and the Fig 6 ticks (4.0 pt). The cause is that figures are authored 9–16 in wide and shrunk to 7.1 in.
  - A prototype applies one global rcParams block, draws every figure at its printed width (7.1 in, or 3.39 in for a single column), uses constrained layout and drops suptitles. It renders all 7 paper figures with every glyph ≥ 7 pt: [_scratch/proposed_paper_figures.py](_scratch/proposed_paper_figures.py), with renders in [_scratch/proto/](_scratch/proto/).
  - Fig 1 has **no generator in the repo**, and a new function is included.
  - The inputs for all paper figures are tracked and present. None of the 5 deleted `results/*.json` files is read by a paper figure.
  - Figs 3, 4 and 6 plot hard-coded arrays that no stored JSON reproduces (audit 07-2/07-3), so enlarging their fonts re-publishes unbacked numbers.
- **Environment note.** `.venv312` has no matplotlib. The v2 PDFs were made with Matplotlib 3.10.8, the version in `C:\Python313` that was used here.
- **Decisions for the author:**
  1. The reference star for depth↔radius. R☉ is recommended, with a one-line 0.5 R☉ scaling.
  2. Whether to remove Fig 3's highlight band (recommended) or relabel it.
  3. Whether R4 gets qualitative text only, or also the synthetic flare numbers, which means promoting the demo into `benchmarks/`.
  4. The final LaTeX class. In `openjournal` one-column mode `\columnwidth = \textwidth`, so Fig 7 needs `width=0.5\textwidth`.
  5. Whether to also rename §3.2.
  6. How to describe gap handling in the R5 sentence. The library splits segments at gaps, but the benchmarks behind the paper's numbers did not (audit 06-4/06-31).

---

### R4 — Flares are positive, contiguous, decaying events, not isolated outliers

**Referee-check:** ✅ Would satisfy. The rewrite removes both things the referee objected to: flares called "outliers", and flares said to go "in either direction". It describes flares as strictly positive with a contiguous decaying tail. The optional limitation paragraph states the real behaviour honestly, including that UMI gives no extra flare robustness. Two edits are still needed in that paragraph, both applied below: a wrong cross-reference, and the claim that "the bright core is rejected" goes further than the demo shows.

- **Referee asks:** Flares are always positive (brightenings) and usually appear as a contiguous sequence of decaying points after the initial outburst. The manuscript should not describe them as isolated "outliers".
- **Manuscript location:** The referee's "p. 1 RHS, 3rd line" is almost certainly the ¶2 sentence. Both flare mentions need changing.
  - Verified on referee-check with `pdftotext -layout` on the arXiv v2 PDF ([_scratch/refcheck_d1/p1.txt](_scratch/refcheck_d1/p1.txt)). Line 3 of the right-hand column on page 1 reads "taminating outliers (flares, systematics) can appear in either direction", which is L75–77. The L63–67 sentence is in the first left-hand paragraph, the location the referee gives for R3.
  - [preprint.tex:L63–67](../../overleaf/v2/preprint.tex#L63): "A good detrending method must track slow variations on timescales longer than approximately 6 hours, **reject fast outliers such as flares and cosmic ray hits**, and crucially, not absorb transit dips that occur on timescales of 1 to 8 hours with depths of 0.01 to 5\%."
  - [preprint.tex:L73–78](../../overleaf/v2/preprint.tex#L73): "This is suboptimal for transit detection because transit dips are \emph{always} below the continuum, while **contaminating outliers (flares, systematics) can appear in either direction**."
- **Category:** text edit; citation (optional); optional small re-analysis (synthetic, CPU).
- **What already exists:**
  - **Code: asymmetry is applied to negative residuals only.**
    - [umi.py:L183](../../torchflat/umi.py#L183): `u_eff = torch.where(u < 0, u * asymmetry, u)`.
    - [umi_kernel.cu:L231](../../torchflat/csrc/umi_kernel.cu#L231): `u_abs = u < 0 ? -u * asymmetry : u`.
    - Upward points get w = 0 only for u ≥ 1, i.e. x − μ̂ ≥ c·s = 5 × 0.6745 σ = **+3.37σ** for Gaussian noise. Downward points at α = 2 get w = 0 below **−1.69σ** (see [_scratch/r4_flare_demo.out](_scratch/r4_flare_demo.out)).
  - **Code: the scale is a plain RMS of above-median residuals**, so upward events inflate it ([umi.py:L164–175](../../torchflat/umi.py#L164), [umi_kernel.cu:L206–217](../../torchflat/csrc/umi_kernel.cu#L206)). Audit 02 already flagged this.
  - **Pipeline clipping.** The library pipeline applies a two-sided 5σ clip about a 25-cadence running median before UMI ([pipeline.py:L116](../../torchflat/pipeline.py#L116), [clipping.py:L11–60](../../torchflat/clipping.py#L11)). The paper's benchmarks call the kernel directly without it ([validate_large_sample.py:L68–80](../../benchmarks/validate_large_sample.py#L68)).
  - **New synthetic check** ([_scratch/r4_flare_demo.py](_scratch/r4_flare_demo.py); CPU fallback of `umi_detrend`):
    - Setup: 2-min cadence, σ = 1000 ppm, 40 noise realisations, one flare with a 1-cadence rise and a 20-min e-folding decay. Runtime 96 s.
    - Fidelity check: the demo reproduces UMI's flat-star offset, **−402 ppm (−0.40σ)** at α = 2 and −0.1 ppm at α = 1. This matches the paper's −451 ppm only by inference, because the paper never states the σ behind that number (clarified on referee-check). At −0.40σ, −451 ppm corresponds to σ ≈ 1.1×10³ ppm, which is the same scaling audit 02-2 found (k ≈ −0.41).
    - Results for a 10σ / 20σ flare peak:
      - The upper-RMS scale in the enclosing 0.5-d window grows ×2.00 / ×3.71. A MAD scale grows only ×1.10 / ×1.13.
      - For α = 1 (symmetric), the flare lifts the trend and imprints an artificial dip of −107 / −188 ppm on the surrounding ±0.25 d.
      - For α = 2 (UMI), the inflated scale weakens the asymmetry locally. The trend *drops* and the detrended baseline rises by **+165 / +177 ppm (≈ +0.17σ)**, so the "constant" offset changes near flares.
    - The 5σ rolling clip removes only 3 of 61 (10σ) or 7 of 61 (20σ) flare cadences. The running median follows the flare, which is exactly the referee's point: a flare is not an isolated outlier.
  - **Existing real-data benchmark with UMI:** [tier2_flare.json](../../benchmarks/results/tier2_flare.json) (200 S6 stars, 0.3% transit, 0–50 flares per star; paired re-analysis in [_scratch/r4_tier2_flare_paired.out](_scratch/r4_tier2_flare_paired.out)).
    - Detection rates are flat and indistinguishable. UMI: 79.0% [72.8–84.1] with no flares → 78.5% [72.3–83.6] with 50 flares. Biweight: 78.5% → 78.5%. Exact McNemar p ≥ 0.5 at every level.
    - UMI's median MES falls more: −29.6%, against −19.7% (biweight) and −19.2% (welsch).
    - The share of stars where UMI's depth error beats biweight's falls from 61.5% (no flares) to 45.5% (50 flares).
    - **Caveats that make it unfit for the paper:**
      - The injected T14 is 1.61 h but the measurement window is 3 h (audit 10-17 🔴). Absolute errors of ~50% are artefacts.
      - The transit epoch is re-drawn for each flare level (10-19).
      - The flare shape is not a Davenport template (10-21).
      - The sector-6 FITS it needs are gone from `Celix/data/fits/`, which now holds only `*_s0001.fits`, `k2/` and `kepler/` (verified). It cannot be re-run without a re-download.
  - The repo docstrings and docs claim that asymmetric weighting rejects flares (audit 10-18). The data contradict this, so the revision must not import that claim.
- **Gap:** The text calls flares outliers of either sign. The paper never states how UMI treats positive excursions, or that the one-sided scale is sensitive to them.
- **Proposed action:**
  1. **Replace the flare clause at L64–66.** Coordinate the timescale half of this sentence with the R3 owner; `[R3 wording]` marks their part.
     ```latex
     A good detrending method must track slow stellar and instrumental
     variations [R3 wording on timescales], must not be pulled by
     short-lived brightenings or isolated artefacts---stellar flares,
     which are always positive and typically consist of an impulsive rise
     followed by a contiguous, decaying tail lasting minutes to hours
     \citep{davenport2014,gunther2020}, and single-cadence events such as
     cosmic-ray hits---and, crucially, must not absorb transit dips
     [R3 wording on durations] with depths of 0.01 to 5\%.
     ```
  2. **Replace L73–78.**
     ```latex
     However, the standard biweight treats upward and downward
     deviations symmetrically. This is suboptimal for transit searches
     because transit dips are \emph{always} below the continuum, whereas
     the excursions a detrender must ignore are either strictly positive
     and extended in time (flares) or isolated single-cadence events that
     can have either sign (cosmic-ray hits and some instrumental
     artefacts). A symmetric estimator gives nearly full weight to shallow
     transit dips, causing the trend to partially absorb the transit signal.
     ```
     Referee-check note (a wording suggestion, not an error): a SPOC-savvy referee knows that a cosmic ray hitting the optimal aperture always *adds* flux. Negative single-cadence excursions come from hits on background pixels, which are over-subtracted, and from instrumental events such as momentum dumps. Consider "(e.g.\ cosmic-ray hits, which can produce negative excursions when they strike background pixels, and instrumental artefacts such as momentum dumps)" so the "either sign" claim is justified.
  3. **Add a short limitation paragraph.** Recommended placement is a new §4 subsection after "Variable Stars" (L490–502). A three-sentence version could instead close §2.3 after L191.
     ```latex
     \subsection{Flares and Other Positive Excursions}
     \label{sec:flares}
     UMI's asymmetry acts only on negative residuals: points above the
     trend are weighted exactly as in a symmetric bisquare with the same
     scale and receive zero weight only when they lie more than
     $c\,s \approx 3.4\sigma$ above the trend for Gaussian noise
     (compared with $1.7\sigma$ below the trend for $\alpha = 2$).
     Only the part of a flare that exceeds $c\,s$ is rejected; the
     lower-amplitude part of its decaying tail keeps non-zero weight,
     as it does for any biweight. Moreover, because the upper-RMS scale
     is computed from the above-median residuals, a flare inflates $s$
     in every window that contains it. This raises the rejection
     threshold on both sides, so that part of the flare core can also
     retain weight, and it locally weakens the asymmetry, so that the
     baseline offset described in Section~\ref{sec:theory} is smaller
     near flares. UMI therefore offers no additional protection against
     flares relative to the symmetric biweight, and its scale estimate
     is more sensitive to flares than the MAD used by the standard
     biweight. For flare-active stars (e.g., M dwarfs) we recommend
     masking flares before detrending.
     ```
     Referee-check corrections to this paragraph:
     - **The cross-reference was wrong** (corrected on referee-check). The draft used `\ref{sec:asymmetry}`, which is §2.5 "Asymmetry Parameter Selection" (L226–227). The −451 ppm offset is described in §2.4 "Theoretical Properties" (L208–224), which has no `\label`. Add `\label{sec:theory}` after L208, or coordinate the label name with the R9/R17 owner.
     - **"The bright core of a flare is therefore rejected" overclaimed** (corrected on referee-check). In the E3 demo a 10σ flare doubles the upper-RMS scale, which raises the upward cutoff c·s from ≈3.4σ to ≈6.7σ in windows that contain the flare. Only about the first 4 decay cadences of that flare (10σ·e^(−k/10) > 6.7σ) are then rejected, not the whole bright core.
     - **Added clause** (on referee-check): the scale is more flare-sensitive than the MAD. This is backed by E3, where the scale grew ×2.00 against ×1.10 for a MAD, and the referee asked for exactly this kind of honest limitation.
     **Optional quantitative sentence.** Use it only if the author promotes `_scratch/r4_flare_demo.py` to `benchmarks/flare_scale_inflation.py` so that it writes a JSON: "For a flare with a peak of $10\sigma$ and a 20-min e-folding time, $s$ increases by a factor of $\approx 2$ in the enclosing 0.5-d window (a MAD-based scale by $\approx 10\%$), and the detrended baseline within $\pm0.25$~d rises by $\approx 0.17\sigma$."
  4. **Optional bib entries.** These were verified by DOI content negotiation (Crossref metadata). The ADS export can be swapped in for style consistency. See Evidence E9.
     - Re-verified on referee-check. `doi.org` BibTeX returns Davenport et al. 2014, ApJ 797, 122 and Günther et al. 2020, AJ 159, 60, with the titles and authors as listed. Neither entry is in `overleaf/v2/references.bib` yet.
- **Proposed stance for the response letter:** We agree. We have rewritten the introduction to describe flares as strictly positive, temporally extended events, and have separated them from isolated artefacts such as cosmic rays. We also added a paragraph that states how UMI treats upward excursions and notes a limitation: flares are not down-weighted beyond the symmetric biweight, and they inflate the one-sided scale estimate. We therefore recommend flare masking for active stars.
- **Effort:** S (text, ~1 h). Optional numbers: S–M. That means turning the demo into a benchmark that writes JSON; compute is 96 s on 4 CPU threads for 3 amplitudes × 2 α × 2 clip settings × 40 realisations.
- **Risks / decision points:**
  - Decide between the qualitative paragraph and the quantitative one.
  - Do **not** cite `tier2_flare.json` in the paper (audit 10-17, 10-19, 10-21; the S6 inputs are missing).
  - The flare-modulated offset is new evidence for R9/R17: the offset depends on the local scale, so it is not a constant. Hand this to the R17 cluster.
  - The `[R3 wording]` placeholders must be merged with the R3 owner's rewrite of L63–67.

### R5 — The window-size notation ⌊0.5/Δt⌉ | 1

**Referee-check:** ✅ Would satisfy. The notation is replaced by a verbal rule that defines Δt, the rounding and the odd-length step, with two worked examples checked against real headers. The response letter corrects the "minimum of one cadence" reading politely. The only fix needed is to the edge sentence, which is exact for the reported benchmarks but not for the batched library (see correction below).

- **Referee asks:** The notation "⌊0.5/Δt⌉|1" is obscure, and a verbal explanation would help. The referee reads the second operation as enforcing a minimum of one cadence rather than an odd value, and asks for clarification.
- **Manuscript location:** [preprint.tex:L131–135](../../overleaf/v2/preprint.tex#L131): "For each position in a sliding window of width $W$ samples (default $W = 361$ for TESS 2-minute cadence \citep{ricker2015}, corresponding to a 0.501-day window; $W$ is computed as $\lfloor 0.5 / \Delta t \rceil \,|\, 1$ where $\Delta t$ is the cadence and $|\,1$ ensures an odd value):"
- **Category:** text edit.
- **What already exists:**
  - **Library** ([umi.py:L76–83](../../torchflat/umi.py#L76)):
    1. Δt is the per-star median of intervals between consecutive valid cadences (`masked_median`).
    2. `win = round(window_length_days / Δt)` is computed per star.
    3. W is the median of that value over the batch.
    4. `W = max(W, 3)`.
    5. `W = W | 1`, a **bitwise OR**, which leaves odd numbers unchanged and adds 1 to even ones. The comment reads "ensure odd".
  - **Benchmarks that produced the paper numbers:** `W = int(round(0.5 / cadence)) | 1` with `cadence = np.median(np.diff(t_valid))`. Examples are [validate_large_sample.py:L70–71](../../benchmarks/validate_large_sample.py#L70) and [bench_all_methods.py:L59](../../benchmarks/bench_all_methods.py#L59); the same line appears 10 times across 9 scripts. They have no `max(·, 3)`, which is irrelevant for TESS and Kepler.
  - **Real headers** ([_scratch/r5_r8_code_checks.out](_scratch/r5_r8_code_checks.out)):
    - TESS 2-min: Δt = 2.000 min → 0.5 d/Δt = 360.007 → 360 → `360|1` = **361**, W·Δt = 0.5014 d.
    - Kepler Q5 LC: Δt = 29.425 min → 24.469 → 24 → `24|1` = **25**, W·Δt = 0.5109 d.
    - So `|1` changes W in both of the paper's cases. It never acts as a "minimum of one".
  - **Window placement.** The window is index-based: W consecutive array cadences centred on the output cadence ([umi_kernel.cu:L178](../../torchflat/csrc/umi_kernel.cu#L178), `center = pos + W/2`).
  - **Edges.** The first and last (W−1)/2 cadences get no trend (`trend[:, W//2 : W//2 + N_pos]`, [umi.py:L199–200](../../torchflat/umi.py#L199)).
  - **Gaps differ between library and benchmarks.**
    - The library excludes cadences from a different gap-delimited segment than the centre.
    - The paper benchmarks remove invalid cadences and pass a single segment, so their windows can straddle data gaps (audit 06-4, 06-31).
- **Gap:** The paper's statement is correct but uses programming notation. It does not say what Δt is, what rounding is used, or what happens at the edges.
- **Proposed action:** Replace L131–135 with the following. The final sentence leads into §2.1; delete the trailing colon construction.
  ```latex
  UMI estimates the trend at each cadence from a sliding window of $W$
  consecutive cadences centred on it. The window length is derived from
  a window duration (default 0.5~d) and the median interval $\Delta t$
  between consecutive valid cadences: $0.5~{\rm d}/\Delta t$ is rounded
  to the nearest integer and, if the result is even, increased by one,
  so that $W$ is odd and the window is symmetric about its central
  cadence. For TESS 2-minute data \citep{ricker2015},
  $0.5~{\rm d}/2~{\rm min} = 360$, giving the default $W = 361$
  (0.501~d); for Kepler long-cadence data ($\Delta t = 29.4$~min),
  $0.5~{\rm d}/\Delta t = 24.47$ rounds to 24, giving $W = 25$
  (0.511~d). The first and last $(W-1)/2$ cadences of a light curve
  receive no trend estimate. Within each window, UMI proceeds in three
  phases.
  ```
  **Edge sentence correction (on referee-check).** "The first and last $(W-1)/2$ cadences of a light curve receive no trend estimate" is exact for the benchmarks behind the paper's numbers, which pass one unpadded star and set `trend[W//2 : W//2+N_pos]` ([validate_large_sample.py:L78–80](../../benchmarks/validate_large_sample.py#L78)). It is not exact for the batched library. There the NaN edge falls on the first and last W//2 *array* samples. A star that gets ≥ W//2 samples of padding keeps its last cadences with one-sided windows, and truncated stars lose them (audit 02-6). Two options:
  - Write "In the benchmarks reported here, the first and last $(W-1)/2$ cadences … receive no trend estimate".
  - Or fix 02-6 first.
  Also note that the paper's benchmarks place the first injected transit at `t_v[0]`, inside this NaN edge (audit 06-4); that belongs to the injection cluster.

  Optional addition if the author wants to describe the library's behaviour: "(a minimum of $W = 3$ is enforced, and cadences on the far side of a data gap are excluded from the window)". Only add the gap clause if the benchmarks are re-run with segment IDs, or if it is stated as a library feature that the reported benchmarks did not use (see decision below).
- **Proposed stance for the response letter:** We thank the referee and have replaced the notation with a verbal definition and two worked examples. For clarity, "|1" denoted a bitwise OR with 1. This leaves odd numbers unchanged and adds one to even numbers, so W is always odd: for TESS 2-min data, 360 becomes 361. It is not a minimum-length constraint.
- **Effort:** S (<30 min).
- **Risks / decision points:** Decide the gap-handling statement. The library splits windows at gaps, but the paper's benchmarks did not. State only what produced the reported numbers, or re-run with segments; that belongs to the benchmark-provenance cluster.

### R8 — Explain the "unfold" operation

**Referee-check:** ✅ Would satisfy. The proposed paragraph defines `unfold` in plain language, with no GPU jargon left undefined, explains why materialising it costs memory, and says how the kernel avoids that. It is checked against the code (umi.py L136–152, umi_kernel.cu L171–194, `MAX_LOCAL_SIZE = 512` at L15). One number was corrected: the paper's light curves are sector 6, where one copy is ≈1.1 GB, not 1.3 GB. The unbacked "319 MB vs 6.6 GB" sentence stays with the provenance cluster.

- **Referee asks:** Please describe the "unfold" operation in §2.6 for readers unfamiliar with GPU terminology.
- **Manuscript location:** [preprint.tex:L245–254](../../overleaf/v2/preprint.tex#L245): "Each GPU thread processes one (star, window position) pair, reading directly from the raw $[B, L]$ flux array without intermediate \texttt{unfold} or copy operations. This direct-read approach reduces VRAM usage to 319~MB for a 50-star batch, compared to 6.6~GB for the equivalent unfold approach. […] UMI falls back to a pure-PyTorch \citep{pytorch2019} implementation using \texttt{torch.sort} for median computation, producing identical results at reduced speed."
- **Category:** text edit.
- **What already exists:**
  - **PyTorch semantics, verified** ([_scratch/r5_r8_code_checks.out](_scratch/r5_r8_code_checks.out)): `x.unfold(1, W, 1)` on a `[1, 10]` tensor with W = 5 returns shape `(1, 6, 5)` with strides `(10, 1, 1)`. It shares storage with `x`, so it is a zero-copy view in which window p is `x[p:p+W]`. `.contiguous()` then allocates a new buffer with 30 elements for 10 inputs.
  - **Fallback path.** [umi.py:L136](../../torchflat/umi.py#L136) does `flux_compute.unfold(dimension=1, size=W, step=1).contiguous()`, and the valid and segment masks are unfolded the same way (L138–139). It is followed by `torch.sort` ([L152](../../torchflat/umi.py#L152)), and several `[B, N_pos, W]` intermediates coexist.
  - **Memory arithmetic.** For B = 50, W = 361 and L = 18,210–20,076 (finite or total cadences in a TESS sector-1 2-min file): one float32 `[B, L−W+1, W]` copy is **1.29–1.42 GB**, and `torch.sort`'s int64 indices add 2.6–2.9 GB. The raw `[B, L]` array is 3.6–4.0 MB.
    - Re-verified on referee-check: `tic114890866_s0001.fits` has 18,210 finite PDCSAP cadences out of 20,076.
    - The paper's data are sector 6, whose file has NAXIS2 = 15,678 ([_scratch/s6_head.bin](_scratch/s6_head.bin), TSTART 1468.28, TSTOP 1490.05). There one float32 copy is 50 × 15,318 × 361 × 4 B = **1.11 GB**, and the int64 indices are 2.2 GB (added on referee-check).
  - **Kernel path.** [umi_kernel.cu:L157–240](../../torchflat/csrc/umi_kernel.cu#L157) runs one thread per (star, pos) (L171–178). It gathers `flux[star, pos + i]` for i < W, keeping only valid, same-segment cadences, into a thread-private `buf[512]` (L186–194). It then computes the median, upper-RMS and bisquare steps in that buffer.
  - **Provenance.** "319 MB" and "6.6 GB" exist only in markdown and in one 500-star full-pipeline log peak (audit 08 C17).
  - **Other uses of the word.** The "windowing" step in Table 3 is a separate ML window extraction that also uses `unfold` ([windows.py:L54–57](../../torchflat/windows.py#L54); line range corrected on referee-check from L55–58).
- **Gap:** The paper uses "unfold" as jargon, with no definition and no statement of why it costs memory.
- **Proposed action:** Replace L245–250 up to "…unfold approach." with the following:
  ```latex
  All three phases run in a single fused kernel call. In array
  frameworks such as PyTorch, a sliding-window filter is most simply
  written with the \texttt{unfold} operation, which rearranges a light
  curve of $L$ cadences into an $(L-W+1)\times W$ array whose $p$-th row
  holds cadences $p$ to $p+W-1$, i.e.\ one row per window position.
  \texttt{unfold} itself only creates a new view of the same memory, but
  sorting and weighting the windows requires each row as a separate
  copy, so every cadence ends up stored $W$ times ($W = 361$ for TESS
  2-minute data, or about 1.1~GB in single precision per copy for a batch
  of 50 sector~6 light curves). Our kernel avoids this: each GPU
  thread processes one (light curve, window position) pair and reads its
  $W$ cadences directly from the original $[B, L]$ flux array ($B$ light
  curves of $L$ cadences), holding them in a thread-private buffer for
  the median, scale and bisquare steps.
  ```
  In the paragraph above, "about 1.3 GB … sector-long" became "about 1.1 GB … sector 6" (corrected on referee-check). The paper's light curves are sector 6 (15,678 cadences), and 1.3 GB was a sector-1 figure.
  Then either keep the "319 MB vs 6.6 GB" sentence, if the speed/provenance cluster can back it with a logged measurement of both paths at B = 50, or replace it with "This reduces the peak GPU memory from several GB to a few hundred MB for a 50-star batch (Section~\ref{…})". Also change the fallback sentence to "…implementation that uses \texttt{unfold} and \texttt{torch.sort}…".
- **Proposed stance for the response letter:** We agree and have added a plain-language description of `unfold`: the sliding-window "view" that turns a light curve into one row per window position. We also explain why materialising it multiplies memory by the window length, and how our kernel avoids this by reading each window directly from the original array.
- **Effort:** S (<30 min), plus S for the provenance of the VRAM numbers (another cluster).
- **Risks / decision points:**
  - The "identical results" claim for the fallback (L253–254) is false when invalid cadences carry NaN. Audit 02 found that the fallback propagates NaNs across a whole window. Flag this to the code/claims cluster; it is outside R8, but it is the adjacent sentence.
  - Optionally rename Table 3's "windowing" to "ML window extraction" so it is not confused with the detrending window.

### R12 — The §3.3 title suggests detection, not depth preservation

**Referee-check:** ✅ Would satisfy. The new title, the roadmap sentence ("transit detection itself is not tested in this work"), the caption ("a test of depth preservation, not of detection") and the y-label all remove the detection reading the referee flagged. Two things were corrected below. First, the per-mission numbers proposed for the caption used a different tie-breaking order from the left panel and from the text at L405: TESS Welsch is 38, not 39. Second, the response letter wording about the missing depths was imprecise. A residual over-claim is noted in the abstract clause.

- **Referee asks:** The name of §3.3 ("Known Planet Recovery") may be read as referring to transit detection rather than transit-depth preservation.
- **Manuscript location:**
  - [preprint.tex:L391](../../overleaf/v2/preprint.tex#L391) `\subsection{Known Planet Recovery}`, which has no `\label`.
  - Cross-uses:
    - [L121–122](../../overleaf/v2/preprint.tex#L121): "we present injection-recovery tests, known planet recovery, multi-mission validation, and speed benchmarks".
    - [L45–47](../../overleaf/v2/preprint.tex#L45): "Validation across 802 confirmed exoplanets confirms that UMI's asymmetric weighting most effectively improves recovery at planet-scale transit depths".
    - [L414–418](../../overleaf/v2/preprint.tex#L414): "Known planet recovery on 802 confirmed exoplanets … showing that UMI recovers more planets (425) than all other methods combined (377)".
  - Figure text: suptitle "Known Planet Recovery: 802 Confirmed Exoplanets" and y-label "Planets Won" ([generate_figures.py:L328, L332, L352](../../figures/generate_figures.py#L328)).
  - The §3.2 title "Injection-Recovery: Depth Regime Characterization" ([L287](../../overleaf/v2/preprint.tex#L287)) is ambiguous in the same way.
- **Category:** text edit; figure (text only, plus a mandatory bug fix if regenerated).
- **What already exists:**
  - The section is a pure depth comparison. The "winner" is the method with the smallest |recovered − catalogue| depth ([L398–401](../../overleaf/v2/preprint.tex#L398)).
  - **Data check** ([_scratch/r12_fig5_recount.out](_scratch/r12_fig5_recount.out)):
    - `known_planet_recovery_all.json` has 949 records, 802 of them valid for all four methods. The stored wins are UMI 425, welsch 179, biweight 160, savgol 38; they reproduce with tie order UMI > biweight > welsch > savgol.
    - **8 of UMI's 425 wins are exact ties.**
    - The published right panel (logic at [generate_figures.py:L316–325](../../figures/generate_figures.py#L316)) counts all 949 records with None → 999. That gives Kepler UMI **498** and others **416**. The correct values over the 802 valid planets are TESS {UMI 35, welsch 38, biweight 8, savgol 0} and Kepler {**UMI 390**, biweight 152, welsch 141, savgol 38}, with others **377** (audit 07-1).
      - These values use the stored tie order UMI > biweight > Welsch > SG, which the left panel's 179/160 and the text at L405 ("35 vs 38 wins") also use (corrected on referee-check). The earlier values TESS {35, 39, 7, 0} and Kepler {390, 146, 147, 38} came from the figure's display order, UMI > Welsch > biweight > SG. They would sum to Welsch 185 / biweight 154 and contradict the left panel. Source: [_scratch/refcheck_d1/r12_tie_order.out](_scratch/refcheck_d1/r12_tie_order.out).
      - 147 records have at least one method returning None: 146 Kepler and 1 TESS. In 92 of them every method is None, and the published logic awarded all 92 to UMI (dict order).
      - 14 planets have a tie for the smallest error, 8 of which involve UMI.
- **Gap:** The title and cross-references use detection vocabulary, and the Fig 5 panel is numerically wrong.
- **Proposed action:**
  1. L391:
     ```latex
     \subsection{Depth Preservation for Confirmed Planets}
     \label{sec:known_depth}
     ```
     An alternative title is "Transit-Depth Fidelity for Confirmed Planets".
  2. L287 (recommended for consistency): `\subsection{Depth Preservation of Injected Transits}`.
  3. L120–122:
     ```latex
     In Section~\ref{sec:validation} we present depth-preservation tests
     on injected transits and on confirmed planets, multi-mission
     validation, and speed benchmarks; transit detection itself is not
     tested in this work.
     ```
     The last clause must be harmonised with the R1 cluster's decision.
  4. L46: "improves recovery at planet-scale transit depths" → "improves depth preservation at planet-scale transit depths". Other parts of this abstract sentence may be rewritten by R1/R2.
     - Over-claim flag (on referee-check): even with this change, "Validation across 802 confirmed exoplanets **confirms** that UMI's asymmetric weighting **most effectively** improves …" says more than the test shows. The test is a nearest-to-catalogue count: UMI is closest for 53% of planets and not on TESS, with 8 of its 425 wins being ties. A factual version: "On 802 confirmed planets, UMI yields the depth closest to the catalogue value for 425 (53\%), mostly on Kepler". Hand this to R1/R2.
  5. Fig 5 caption (L414–418):
     ```latex
     \caption{Transit-depth fidelity for 802 confirmed exoplanets (81 TESS,
     721 Kepler): number of planets for which each method yields the
     transit depth closest to the catalogue value. Left: all planets; UMI
     gives the smallest depth error for more planets (425) than all other
     methods combined (377). Right: the same counts by mission (Kepler:
     UMI 390 of 721; TESS: UMI 35 and Welsch 38 of 81). This is a test of
     depth preservation, not of detection. Higher is better.}
     ```
     "Welsch 39" became "Welsch 38" (corrected on referee-check). 38 is the value under the stored tie order and matches L405. 39 would contradict both the text and the left panel.
     Optionally add: "Exact ties (8 of UMI's 425) are assigned in the order UMI, biweight, Welsch, Savitzky--Golay."
  6. Figure text is in the R16 prototype ([_scratch/proposed_paper_figures.py](_scratch/proposed_paper_figures.py), `fig5_known_planets`):
     - The suptitle is removed.
     - The y-label becomes "Planets with smallest depth error".
     - **The 07-1 fix skips planets where any method is None.**
     - The "Others combined" line is dropped from the per-mission panel, where it compared a Kepler-only bar with a both-mission total.
     - The prototype prints the recount. **Correction (on referee-check):** that recount matches the *display-order* numbers (Welsch 39/146, biweight 7/147), not the corrected numbers above.
       - The prototype takes its tie order from `methods = ["UMI", "welsch", "biweight", "savgol"]` ([_scratch/proposed_paper_figures.py:L277–291](_scratch/proposed_paper_figures.py#L277)), while the left panel plots the stored `wins` (179/160).
       - When porting, break per-mission ties in the stored order `["UMI", "biweight", "welsch", "savgol"]`. Better still, recompute both panels from `per_planet` under one stated rule so that the two panels sum consistently.
- **Proposed stance for the response letter:** We agree. The section measures depth preservation on confirmed planets, not detection. We renamed it "Depth Preservation for Confirmed Planets" and updated the introduction, abstract, caption and figure labels to match. While regenerating the figure we also corrected the per-mission panel. It had included 147 planets for which at least one method returned no depth, 92 of them with no depth from any method, and it now counts only the 802 planets with depths from all four methods.
  - This wording was corrected on referee-check. The earlier "planets for which no method returned a depth" covered only the 92.
- **Effort:** S (text 30 min). Figure regeneration takes seconds once the R16 changes are in.
- **Risks / decision points:**
  - The 07-1 correction lowers the headline Kepler bar from ≈498 to 390. The caption's "UMI dominates on Kepler" should become "UMI gives the closest depth for 54% (390/721) of Kepler planets".
  - Tie handling should be stated or randomised; the R10/R12 content owner decides.

### R13 — Table 1: which star makes 1000 ppm a "super-Earth"?

**Referee-check:** ✅ Would satisfy, once the response letter is corrected. The referee asked which star type and size were assumed. The plan answers by stating a reference star (R☉), adding an R_p row, giving the 0.5 R☉ scaling, and removing the inconsistent labels, and all the arithmetic re-computes exactly (E1). The draft letter's claim that "the label assumed an M-dwarf host" was a post-hoc rationalisation; no single host fits all the paper's labels, and it is replaced below with an honest admission. The actual median R⋆ of the paper's samples (1.19 R☉ for TESS S6, 0.99 R☉ for Kepler Q5) was added, which answers "what star" directly.

- **Referee asks:** What star type and size are assumed when Table 1 calls a 1000 ppm depth "super-Earth-scale"? For a Sun-like star, Earth gives 84 ppm, and a 1.25–1.7 R⊕ super-Earth gives at most 243 ppm. The 5 ppm "exomoon" label is fine, since the Moon transiting the Sun gives about 6 ppm.
- **Manuscript location:**
  - [preprint.tex:L308–315](../../overleaf/v2/preprint.tex#L308), Table 1 caption: "…across transit depths from 5~ppm (exomoon-scale) to 1000~ppm (super-Earth-scale)…".
  - Related:
    - [L301](../../overleaf/v2/preprint.tex#L301): "spanning the exomoon-to-giant-planet range (5~ppm to 1000~ppm)". This contradicts L310.
    - [L374](../../overleaf/v2/preprint.tex#L374) (Fig 3 caption): "…0.05 to 0.3\% depth, which corresponds to the super-Earth and sub-Neptune regime".
    - [L386](../../overleaf/v2/preprint.tex#L386) (Fig 4 caption): "accuracy at 0.1\% transit depth (super-Earth regime)".
    - [L627](../../overleaf/v2/preprint.tex#L627): "at exomoon-scale depths ($\leq 50$~ppm)".
    - [L629–630](../../overleaf/v2/preprint.tex#L629): "planet-scale depths (200--1000~ppm on TESS, 100--1000~ppm on Kepler)".
  - Code: fig2 title "Accuracy at Super-Earth Depths" ([generate_figures.py:L170](../../figures/generate_figures.py#L170)).
- **Category:** text edit; small table change.
- **What already exists:** Arithmetic in [_scratch/r13_r15_depths.out](_scratch/r13_r15_depths.out) (Evidence E1). It uses δ = (R_p/R⋆)² with IAU 2015 nominal R☉ = 695,700 km and equatorial R⊕ = 6,378.1 km, so R☉/R⊕ = 109.08.
  - **Sun-like host, reference depths:**
    - Moon: 6.2 ppm.
    - Earth: 84.1 ppm.
    - 1.25 / 1.5 / 1.7 R⊕: 131 / 189 / 243 ppm.
    - 2 R⊕: 336 ppm.
    - 4 R⊕: 1345 ppm.
    - Neptune: 1267 ppm equatorial (24,764 km), or 1253 ppm using the volumetric mean radius (24,622 km); i.e. **0.125–0.127%**.
    - Jupiter: 1.056%.
  - **Radius implied by each Table 1 column for R⋆ = 1 R☉:** 5 ppm → 0.24 R⊕; 50 → 0.77; 100 → 1.09; 200 → 1.54; 500 → 2.44; 1000 → **3.45 R⊕** (a sub-Neptune). For R⋆ = 0.5 R☉ all radii halve, so 1000 ppm → 1.72 R⊕.
  - **R⋆ that makes 1000 ppm a super-Earth:** R⋆ = R_p/√δ = 1.25 / 1.5 / 1.7 R⊕ × 6378.1 km / √10⁻³ = **0.362 / 0.435 / 0.493 R☉**. That is an M-dwarf host.
  - **Typical host.** An indicative sample (TIC `RADIUS` of the first 100 sector-1 2-min SPOC files on disk, 95 with radii) has median R⋆ = 1.28 R☉ (10th–90th percentile 0.42–8.8). Only 16% have R⋆ < 0.6 R☉ ([_scratch/s1_radius_sample.out](_scratch/s1_radius_sample.out)). The paper's own S6 files are no longer on disk, so this is illustrative only.
  - **The paper's actual samples** (added on referee-check; [_scratch/refcheck_d1/r13_sample_radii.py](_scratch/refcheck_d1/r13_sample_radii.py) → [.out](_scratch/refcheck_d1/r13_sample_radii.out)):
    - **TESS S6.** TIC v8 `rad` from MAST for the first 1,000 sorted S6 files ([_scratch/ld1000_tmag.csv](_scratch/ld1000_tmag.csv)). This is effectively the Table 1 set: C-noise-timescales.md notes that Table 1 used a > 500 rather than > 1000 valid-cadence cut.
      - 922 of the 1,000 stars have a radius.
      - Median **1.19 R☉**, with 10th–90th percentiles 0.36–10.9.
      - 22% have R⋆ < 0.6 R☉, and 19% have R⋆ > 3 R☉ (giants).
    - **Kepler Q5.** The first 1,000 sorted files ([_scratch/q5_census.csv](_scratch/q5_census.csv), 997 with a radius) have a median of **0.99 R☉** (10th–90th percentiles 0.72–2.6). Only 3% have R⋆ < 0.6 R☉.
    - At the S6 median, 1000 ppm corresponds to 4.1 R⊕. At the Q5 median it corresponds to 3.4 R⊕.
    - This supports choosing R☉ and could be quoted in the caption: "(the median TIC radius of the TESS sample is 1.2 R☉)".
    - For the ~19% of S6 targets that are giants, even 1000 ppm corresponds to a companion ≳ 10 R⊕. A referee could ask for those stars to be excluded or flagged; that belongs to the R7 cluster.
- **Gap:** No stellar radius is stated anywhere. The labels are mutually inconsistent: 1000 ppm is called both "giant-planet" and "super-Earth". They are correct only for R⋆ ≈ 0.4–0.5 R☉, which is untypical of the sample.
- **Proposed action:** Use R⋆ = 1 R☉ as the stated reference and give a one-line M-dwarf scaling.
  1. Table 1 caption (L308–315). The last two sentences about the noise floor belong to the R6/R11 cluster and are left as `[…]`.
     ```latex
     \caption{Median per-star depth recovery error (\%) on 1,000 TESS
     sector~6 stars for injected box transits with depths of 5--1000~ppm.
     The second header row gives the planet radius corresponding to each
     depth for a Sun-like host, $R_{\rm p} = R_\star\sqrt{\delta}$ with
     $R_\star = 1\,R_\odot$ (for comparison, Earth gives 84~ppm, a
     1.25--1.7\,$R_\oplus$ super-Earth 130--240~ppm, and a Moon-sized body
     6~ppm); for an M dwarf with $R_\star = 0.5\,R_\odot$ all radii are
     halved, so that 1000~ppm then corresponds to a 1.7\,$R_\oplus$
     super-Earth. Lower values indicate better transit depth preservation.
     Bold indicates the best result at each depth. Injection parameters:
     period = 3~days, duration = 3~hours. […R6/R11 noise-floor sentences…]}
     ```
  2. Add a header row to Table 1 (after L319) and Table 2 (after L341):
     ```latex
     $R_{\rm p}$ ($R_\star = R_\odot$) & 0.24\,$R_\oplus$ & 0.77\,$R_\oplus$ & 1.1\,$R_\oplus$ & 1.5\,$R_\oplus$ & 2.4\,$R_\oplus$ & 3.4\,$R_\oplus$ \\
     ```
  3. L300–302: "…were injected at depths from 5 to 1000~ppm (for a Sun-like host, from a Moon-sized body to a $3.4\,R_\oplus$ sub-Neptune; Table~\ref{tab:tess}), detrended, …".
  4. L386: "Right: accuracy at 0.1\% transit depth (a $3.4\,R_\oplus$ planet for $R_\star = 1\,R_\odot$)." Retitle the figure panel in code ([generate_figures.py:L170](../../figures/generate_figures.py#L170)) to "Accuracy at 0.1% depth"; this is done in the prototype.
  5. L627–630: "at the shallowest depths ($\leq 50$~ppm, i.e.\ bodies smaller than $\approx 0.8\,R_\oplus$ around a Sun-like star), all sliding-window methods are noise-limited …. UMI's contribution is concentrated at 200--1000~ppm on TESS and 100--1000~ppm on Kepler ($\approx$1.5--3.4 and 1.1--3.4\,$R_\oplus$ for a Sun-like host) …".
     - Over-claim flag (on referee-check): the radii are right, but "UMI's contribution is concentrated at …" rests on table cells that audit 08-4 found have no source for 32 of 48 entries. Keep this sentence only if the injection cluster re-measures Tables 1–2.
  6. For L374, see R15.
- **Proposed stance for the response letter:** We thank the referee; the label was incorrect. No stellar radius was stated. "Super-Earth" at 1000 ppm would hold only for an M dwarf with R⋆ ≈ 0.36–0.49 R☉, whereas our TESS sample has a median TIC radius of 1.2 R☉. For a Sun-like host, 1000 ppm corresponds to a 3.4 R⊕ sub-Neptune. We now state the reference star explicitly (R⋆ = 1 R☉) in the table captions, add a row giving the corresponding planet radius, give the scaling for M dwarfs, and removed the inconsistent "super-Earth" and "giant-planet" labels. We agree that the 5 ppm column corresponds to a Moon-sized body (6 ppm).
  - This stance was corrected on referee-check. The earlier draft said "The label assumed an M-dwarf host (R⋆ ≈ 0.5 R☉) without saying so". Nothing in the repo records such an assumption. The same manuscript calls 1000 ppm "giant-planet" (L301) and 5 ppm "exomoon", which fit R⋆ ≳ 1.7 R☉ and ≈ 1 R☉, so no single host explains the labels. An expert referee would read the M-dwarf claim as a post-hoc rationalisation.
- **Effort:** S (~45 min).
- **Risks / decision points:**
  - Choose the reference star. R☉ is recommended because the typical 2-min target is Sun-like or larger. Alternatively, quote both R☉ and 0.5 R☉ columns.
  - The non-paper benchmark comments that call 0.3% "super-Earth on a Sun-like star" (`tier2_robustness.py` L48; audit 10-20) are not in the paper and need no action for the referee.

### R15 — Figure 3: state the stellar radius behind the planet-size labels

**Referee-check:** ✅ Would satisfy, with wording fixes. The top R_p axis for R⋆ = 1 R☉ and the caption statement give the referee exactly the stellar radius asked for. The mapping of Figure 3 to `fig1_accuracy` was confirmed on the arXiv v2 PDF, and the plan removes the band. Three errors were corrected below:
- The caption's Jupiter bound was 0.5 R☉ and should be 0.46 R☉.
- The response letter misquoted the referee's 0.12% as "0.13%, as the referee notes".
- The letter repeated the unsupported "M-dwarf host" rationale.

The caption's "UMI … achieves the lowest error at 0.05–0.3%" still re-states hard-coded, unbacked, uncertainty-free numbers (audit 07-3/07-24). That is not an R15 gap, but it is an over-claim risk.

- **Referee asks:** Give the assumed stellar radius for the planet-size labels in Figure 3. For example, a Neptune transiting the Sun is 0.12%, not 0.5%.
- **Manuscript location:**
  - Figure 3 is `fig1_accuracy.pdf`, [preprint.tex:L368–378](../../overleaf/v2/preprint.tex#L368). Its caption says "…UMI achieves the lowest error at 0.05 to 0.3\% depth, which corresponds to the super-Earth and sub-Neptune regime…".
  - The planet label is drawn by [generate_figures.py:L87–90](../../figures/generate_figures.py#L87): `ax.axvspan(-0.3, 3.3, …)` shades the categorical ticks 0.05, 0.1, 0.3 and **0.5%**, and `ax.text(1.5, 53, "Super-Earths & Sub-Neptunes", …)` labels them.
  - No explicit "Neptune = 0.5%" text exists. The rendered band ([figures/fig1_accuracy.png](../../figures/fig1_accuracy.png)) makes 0.5% the upper edge of "sub-Neptunes".
  - The same labelling appears in the non-paper figures fig8, fig1_ld_injection and fig10 (audit 07-6).
- **Category:** figure; text edit.
- **What already exists:** The arithmetic is in Evidence E1.
  - Neptune transiting the Sun: 0.125% (volumetric mean) to 0.127% (equatorial).
  - For R☉ the Fig 3 ticks correspond to 0.05% → 2.4 R⊕, 0.1% → 3.4, 0.3% → 6.0, 0.5% → 7.7, 1% → 10.9 (≈0.97 R_J), and 5% → 24.4 R⊕ (2.2 R_J). The 5% case is comparable to the largest known transiting planets (corrected on referee-check from "larger than any planet"). An Exoplanet Archive `pscomppars` TAP query with `tran_flag=1` and `pl_radj>1.9` returns 14 planets from 1.91 to 2.23 R_J, for example HAT-P-67 b at 2.14 R_J and TOI-1408 b at 2.23 R_J ([_scratch/refcheck_d1/largest_transiting_planets.csv](_scratch/refcheck_d1/largest_transiting_planets.csv)).
  - "Sub-Neptune up to 0.5%" implies R⋆ = 0.50–0.52 R☉ (Neptune or 4 R⊕ at 0.5%). A super-Earth around R☉ (0.013–0.024%) is not on the axis at all.
  - Separately, the band includes 0.5%, where welsch (1.8%) beats UMI (2.4%), while the caption says 0.05–0.3%.
- **Gap:** No stellar radius is given. The band's planet categories are wrong for a Sun-like star, and the band's extent does not match the caption.
- **Proposed action:**
  1. **Code** ([generate_figures.py](../../figures/generate_figures.py) `fig1_accuracy`; implemented and rendered in the prototype, [_scratch/proto/fig1_accuracy.png](_scratch/proto/fig1_accuracy.png)):
     - Delete L87–90 (the band and "Super-Earths & Sub-Neptunes" label) and L82 (the title; the caption carries it).
     - Add an explicit `ax.set_xlim(-0.4, 5.4)` and a secondary top axis:
       ```python
       R_SUN_OVER_R_EARTH = 695_700.0 / 6_378.1          # 109.08 (IAU 2015 nominal)
       ax_top = ax.twiny(); ax_top.set_xlim(ax.get_xlim()); ax_top.set_xticks(x)
       ax_top.set_xticklabels([f"{R_SUN_OVER_R_EARTH*np.sqrt(d/100):.1f}" for d in depths_pct])
       ax_top.set_xlabel(r"$R_{\rm p}$ ($R_\oplus$) for $R_\star = 1\,R_\odot$")
       ```
       This gives top-axis labels 2.4 / 3.4 / 6.0 / 7.7 / 10.9 / 24.4.
     - If the author wants to keep a highlight, use `axvspan(-0.3, 2.3)` (0.05–0.3%, matching the caption) labelled "UMI lowest error", with no planet class. Removal is recommended.
  2. **Caption** (L371–377):
     ```latex
     \caption{Transit depth recovery error across 6 injected depths for UMI
     (default and aggressive modes) versus 5 comparison methods on 1000 real
     TESS stars. The top axis gives the planet radius corresponding to each
     depth for a Sun-like host, $R_{\rm p} = R_\odot\sqrt{\delta}$; for an
     $R_\star = 0.5\,R_\odot$ M dwarf the radii are halved (a 5\% depth
     corresponds to a Jupiter-sized planet only for
     $R_\star \approx 0.46\,R_\odot$). UMI (default or aggressive) achieves
     the lowest error at 0.05--0.3\% depth, i.e.\ planets of
     2.4--6.0\,$R_\oplus$ around a Sun-like star (1.2--3.0\,$R_\oplus$
     around an $R_\star = 0.5\,R_\odot$ M dwarf). The aggressive mode
     ($\alpha=10$, $c=2.5$) further improves shallow-depth accuracy at the
     cost of increased bias. Lower is better.}
     ```
     Referee-check notes on this caption:
     - **Jupiter bound** (corrected on referee-check). "only for $R_\star \lesssim 0.5\,R_\odot$" became "only for $R_\star \approx 0.46\,R_\odot$". From E1, 5% = R_J at R⋆ = 0.460 R☉, and for smaller R⋆ the planet would be smaller than Jupiter.
     - **Performance sentence (over-claim flag).** "UMI … achieves the lowest error at 0.05–0.3%" does match the hard-coded arrays in `fig1_accuracy` (L42–49). At 0.05% UMI-aggressive has 17.7 against biweight 23.5; at 0.1%, 11.3 against 18.5 for Welsch; at 0.3%, 4.3 against 5.9 for Welsch. But those arrays have no stored source (audit 07-3/07-24 🔴) and no uncertainties (07-13). If Tables 1–2 are not re-measured, cut the sentence back to the stellar-radius content, which is all R15 asks for.
  3. Also apply R13's L386 edit (Fig 4), plus the fig2 panel title change.
  4. Copy the regenerated `fig1_accuracy.pdf` (and `fig2_speed.pdf`) into `overleaf/v2/`, which uses bare filenames.
- **Proposed stance for the response letter:** We agree. The shaded "super-Earth & sub-Neptune" band did not state a stellar radius, and its planet classes are wrong for a Sun-like star; they would apply only to R⋆ ≈ 0.5 R☉. We removed it and added a secondary axis giving the planet radius for a Sun-like star. As the referee notes, a Neptune transiting the Sun gives ≈0.12–0.13% (0.125–0.127% depending on the adopted Neptune radius), not 0.5%. The caption now states the assumed radius and the scaling for smaller stars.
  - This stance was corrected on referee-check. The earlier draft said "implicitly assumed an M-dwarf host", which is unsupported (see R13), and "0.13%, as the referee notes", which misquoted the referee's 0.12%.
- **Effort:** S (<1 h including the caption). Rendering takes <5 s on CPU.
- **Risks / decision points:**
  - Choose between removing the band and relabelling it.
  - Fig 3's plotted values are hard-coded and cannot be reproduced from any stored JSON (audit 07-3/07-24). If the injection cluster re-runs the benchmark, the literals in `fig1_accuracy` must be replaced by a JSON load.

### R16 — Increase font sizes in all figures (e.g., Figure 6)

**Referee-check:** ✅ Would satisfy. On referee-check the prototype PDFs measure 511.2 pt (7.10 in) wide, and 244.08 pt (3.39 in) for Fig 7. They contain no Type 3 fonts. The rcParams (8/9/7.5 pt) and `ANNOT = 7` give ≥ 7 pt everywhere by construction, against 3.1 pt now in Fig 6. Every explicit `fontsize` in the prototype is `ANNOT` or 8. Checked by eye: the Fig 6 (`fig4_multi_mission`) and Fig 3 renders are legible with no clipping. Remaining gaps are not about fonts:
- The Fig 5 port must use the stored tie order (see R12 and the correction below).
- The new Fig 1 generator replaces a figure with no source, so its caption must be re-checked.
- The final OJAp class width is still a TODO.

- **Referee asks:** Increase the font size of figure text (legends, axis labels, tick labels), for example in Figure 6.
- **Manuscript location:** All seven figure environments:
  - Fig 1: [L194–206](../../overleaf/v2/preprint.tex#L194) (`fig7_weight_function`).
  - Fig 2: [L274–285](../../overleaf/v2/preprint.tex#L274).
  - Fig 3: [L368–378](../../overleaf/v2/preprint.tex#L368).
  - Fig 4: [L380–389](../../overleaf/v2/preprint.tex#L380).
  - Fig 5: [L411–420](../../overleaf/v2/preprint.tex#L411).
  - Fig 6: [L437–448](../../overleaf/v2/preprint.tex#L437).
  - Fig 7: [L450–458](../../overleaf/v2/preprint.tex#L450).
  - Figs 1–6 are `figure*` at `width=\textwidth`; Fig 7 is `figure` at `width=\columnwidth`.
- **Category:** figure; code change.
- **What already exists:**
  - **Global style** ([generate_figures.py:L14–25](../../figures/generate_figures.py#L14)): `font.size` 10, `axes.labelsize` 11, `axes.titlesize` 12, `legend.fontsize` 8.5, ticks 9, dpi 300. `savefig.pad_inches` 0.05 has no effect without `bbox_inches`.
  - **Figure sizes.** Each function picks a figsize of 6–16 in and saves without cropping. The PDF MediaBox equals figsize, verified for all 7 v2 PDFs (Evidence E7).
  - **Page widths.** `aastex631.cls` sets `\textwidth=7.1in` and `\columnsep=0.3125in`, so `\columnwidth` = 3.39 in in two-column mode. A third-party copy of `openjournal.cls` (2015) sets the same values (Evidence E8).
  - **Printed sizes today** (scale = printed width / authored width; [_scratch/r16_font_table.out](_scratch/r16_font_table.out)):

    | Paper fig | Function (lines) | Explicit sizes in code | Authored (in) | Scale | Printed labels / ticks / legend / smallest text |
    |---|---|---|---|---|---|
    | 1 | none: `fig7_weight_function.pdf` has **no generator** (audit 07-4, 08-34) | — | 10×5.5 | 0.71 | ~8 / ~7 / — / ~5.7 pt (estimated from the render) |
    | 2 | `fig6_asymmetry` L372–419 | suptitle 13 (L382), legend 9 (L398), text 8 (L407, L414) | 12×6 (L381) | 0.59 | 6.5 / 5.3 / 5.3 / 4.7 |
    | 3 | `fig1_accuracy` L34–109 | title 12 (L82), legend 9 (L84), band label 9 (L89), annotations 8/7.5 (L93–104) | 9×**10** (L66) | 0.79 | 8.7 / 7.1 / 7.1 / 5.9 (prints 7.9 in tall) |
    | 4 | `fig2_speed` L115–185 | suptitle 13 (L139), bar labels 8/7.5 (L155–181) | 14×5.5 (L137) | 0.51 | 5.6 / 4.6 / — / **3.8** |
    | 5 | `fig5_known_planets` L303–366 | suptitle 13 (L328), bar numbers 10 (L337), text 8 (L341, L361), legend 9 (L354) | 11×6 (L327) | 0.65 | 7.1 / 5.8 / 5.8 / 5.2 |
    | 6 | `fig4_multi_mission` L234–297 | suptitle 13 (L240), panel titles 12 (L257/273/289), legends **7** (L258/274/290) | 16×7 (L238) | 0.44 | 4.9 / **4.0** / **3.1** / 3.1 |
    | 7 | `fig3_kepler` L191–228 | title 12 (L214), annotation 8 (L223) | 6×4 (L199) | 0.57 | 6.2 / 5.1 / 4.8 / 4.5 |

  - **Input data.**
    - Fig 2 reads [results/asymmetry_10k_stars.json](../../results/asymmetry_10k_stars.json), Fig 5 reads [results/known_planet_recovery_all.json](../../results/known_planet_recovery_all.json), and Fig 7 reads [results/kepler_multi_quarter.json](../../results/kepler_multi_quarter.json). All three are tracked, present and unmodified against HEAD.
    - None of the 5 deleted results files (`asymmetry_validation.json`, `injection_grid.json`, `known_planet_recovery.json`, `known_planet_recovery_4methods.json`, `multisector_validation.json`) is read by a paper figure.
    - Figs 3, 4 and 6 use **hard-coded arrays** with no reproducing JSON (audit 07-2, 07-3). They can be re-rendered, but their provenance is unresolved.
    - Fig 1 cannot be re-rendered without new code.
  - **Current `__main__`** ([L1725–1744](../../figures/generate_figures.py#L1725)): it calls `fig1_ld_injection()` second. That function reads an untracked `benchmarks/results` file, so if the file is missing, the paper figures after it are skipped (audit 07).
  - **Environment.** `.venv312` has no matplotlib. The v2 PDFs report `/Creator Matplotlib v3.10.8`, which is the version in `C:\Python313`.
- **Gap:** Every figure is authored much wider than it prints. The worst text is 3–4 pt (Fig 6 legend and ticks, Fig 4 bar labels), against the ~7–9 pt normally expected. Fig 1 cannot be regenerated.
- **Proposed action:** A minimal, single-point fix. It is prototyped, runs, and was visually checked: [_scratch/proposed_paper_figures.py](_scratch/proposed_paper_figures.py), diff against the current L1–420 in [_scratch/proposed_paper_figures.diff](_scratch/proposed_paper_figures.diff), renders in [_scratch/proto/](_scratch/proto/).
  1. **Replace the rcParams block at L14–25** with:
     ```python
     TEXTWIDTH_IN = 7.1      # figure*  -> width=\textwidth  (aastex631 / openjournal)
     COLUMNWIDTH_IN = 3.39   # figure   -> width=\columnwidth (two-column mode)
     plt.rcParams.update({
         "font.family": "serif", "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
         "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "lines.linewidth": 1.2, "lines.markersize": 4,
         "figure.dpi": 300, "savefig.dpi": 300,
         "figure.constrained_layout.use": True,   # replaces per-figure wspace/left/tight_layout
         "pdf.fonttype": 42,                      # TrueType instead of Type 3 in the PDFs
     })
     ANNOT = 7   # smallest text anywhere (pt)
     ```
     Because every figure is drawn at its printed width, these are the printed sizes. The result is 9 pt labels, 8 pt ticks, 7.5 pt legends and ≥ 7 pt annotations.
  2. **Per-figure edits.** In every function, delete suptitles and titles that duplicate the caption, change explicit `fontsize=7…10` in `text`, `annotate` and `legend` calls to `ANNOT` or remove them, and drop `gridspec_kw` `left`/`wspace` and `tight_layout()`.

     | Function | Change |
     |---|---|
     | `fig1_accuracy` | L66 → `figsize=(TEXTWIDTH_IN, 3.6)`. Thinner lines and markers (L71–72). Plus the R15 changes. |
     | `fig2_speed` | L137 → `(TEXTWIDTH_IN, 3.0)`. Delete L139. L170 title → "Accuracy at 0.1% depth". |
     | `fig3_kepler` | L199 → `(COLUMNWIDTH_IN, 2.4)`. Delete L214. Move the annotation to `xytext=(1.0, 3.4)` so it clears the legend. Legend `ncol=2`, labels "Q2…Q17". |
     | `fig4_multi_mission` | L238 → `(TEXTWIDTH_IN, 2.8)`. Delete L239–240 and L293. Drop `fontsize=12` at L257/273/289. Replace the three `legend(fontsize=7)` calls with one `fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)`. Tick labels "0.05…5.0" with axis label "Transit depth (%)", no rotation. |
     | `fig5_known_planets` | L327 → `(TEXTWIDTH_IN, 3.0)`. Delete L328. Y-label "Planets with smallest depth error" (R12). **The 07-1 fix at L316–325** (skip planets where any method is None). Drop the misleading "Others combined" line from the per-mission panel. |
     | `fig6_asymmetry` | L381 → `(TEXTWIDTH_IN, 2.9)`. Delete L382. Legend/tick labels `rf"$\alpha$={a}"` (the paper uses α, not "a"). Text sizes → `ANNOT`. The "TESS noise floor" wording is left to the R6 owner. |
     | **new** `fig7_weight_function` | About 35 lines: w(u) for α = 1 and 2, the paper's example dip marked at u = −0.3 (w = 0.83 / 0.41), and the α = 2 cutoff at u = −0.5. 7.1×2.6 in. |
  3. **`__main__`.** Call the seven paper functions first, in paper order (`fig7_weight_function, fig6_asymmetry, fig1_accuracy, fig2_speed, fig5_known_planets, fig4_multi_mission, fig3_kepler`), before any H-UMI or exploratory figure.
  4. **Regenerate and copy.** Run with a Python that has Matplotlib 3.10 (`C:\Python313\python.exe figures/generate_figures.py`, or `pip install matplotlib==3.10.8` into `.venv312`). Copy the 7 PDFs into `overleaf/v2/`.
  5. **LaTeX.** No change is needed while the class stays two-column. Fig 3 shrinks from 7.9 in to 3.6 in tall, so check float placement.
  6. **Optional.** Add `"font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix"` to match the body font. This is platform-dependent, so keep DejaVu if in doubt.
- **Verification of the prototype:**
  - All 7 PDFs are exactly 7.10 in wide (Fig 7: 3.39 in), with heights 2.4–3.6 in.
  - Fonts are embedded as TrueType (`CIDFontType2`) instead of Type 3.
  - No clipped text after two small layout fixes (the fig2 panel title and the fig3 annotation), checked by eye on every PNG.
  - The fig5 recount printed by the prototype (TESS UMI 35, welsch 39, biweight 7, savgol 0; Kepler UMI 390, welsch 146, biweight 147, savgol 38; others 377) matches Evidence E6.
    - **Correction (on referee-check):** those per-mission numbers use the display tie order, so they are inconsistent with the prototype's own left panel (stored 179/160) and with text L405. With the stored order the right panel should show TESS {35, Welsch 38, biweight 8, 0} and Kepler {390, biweight 152, Welsch 141, 38}.
    - Fix the tie order in the port (see R12 item 6). UMI's bars and the "others" total of 377 are unaffected.
- **Proposed stance for the response letter:** We agree. All figures are now drawn at their final printed size (7.1 in for two-column figures, 3.4 in for the single-column figure), so the text prints at 7–9 pt; previously it was as small as 3 pt in Figure 6. We also removed in-figure titles that duplicated the captions and merged the three legends of Figure 6 into one.
- **Effort:** M (half-day). Most of it is porting the prototype into `generate_figures.py`, reviewing each figure, and re-checking captions against the redrawn panels. Compute is <10 s total on CPU.
- **Risks / decision points:**
  - **Final class.** OJAp's final format uses `openjournal` (per the Overleaf OJA template, default one-column). In one-column mode `\columnwidth = \textwidth` (7.1 in), so Fig 7 would be magnified ×2.1. Use `width=0.5\textwidth` there, or keep the `twocolumn` option.
  - I could not load `astro.theoj.org/for-authors`; the page returned no body text. The class facts come from the Overleaf template page and a third-party `openjournal.cls` copy. **TODO:** verify against the journal's current class before final submission.
  - **Unbacked numbers.** Enlarging the fonts of Figs 3, 4 and 6 re-publishes hard-coded numbers that no stored result reproduces (audit 07-2: the Kepler and K2 arrays in Fig 6 have no JSON). Coordinate with the injection/provenance cluster: if Tables 1–2 are re-measured, these arrays must be replaced by JSON loads.
  - **Fig 5** must include the 07-1 fix and the stored tie order (see R12; tie order added on referee-check).
  - **Fig 1** is regenerated from new code. Its annotation uses u = −0.3 to match the paper text (w = 0.41). The exact u for a 0.1% dip at σ = 1000 ppm is −0.297, which gives w = 0.42.

---

## Evidence appendix

### E1 — Depth ↔ planet radius (R13/R15)
Script: [_scratch/r13_r15_depths.py](_scratch/r13_r15_depths.py). Output: [_scratch/r13_r15_depths.out](_scratch/r13_r15_depths.out).
Formula: δ = (R_p/R⋆)². Constants: R☉ = 695,700 km, R⊕ (equatorial) = 6,378.1 km, R_J = 71,492 km, Neptune = 24,764 km (equatorial) / 24,622 km (mean), Moon = 1,737.4 km. R☉/R⊕ = 109.08, so for example 1000 ppm → R_p = 109.08 × √0.001 = 3.45 R⊕.

| Body (R⋆ = 1 R☉) | R_p (R⊕) | Depth |
|---|---|---|
| Moon | 0.272 | 6.2 ppm |
| Earth | 1.000 | 84.1 ppm |
| super-Earth 1.25 / 1.5 / 1.7 R⊕ | — | 131 / 189 / 243 ppm |
| 2 R⊕ / 4 R⊕ | — | 336 / 1345 ppm |
| Neptune (equatorial / mean) | 3.883 / 3.860 | 0.1267% / 0.1253% |
| Jupiter | 11.21 | 1.056% |

| Paper depth | R_p for R⋆ = 1 R☉ | R_p for R⋆ = 0.5 R☉ |
|---|---|---|
| 5 ppm | 0.24 R⊕ | 0.12 |
| 50 ppm | 0.77 | 0.39 |
| 100 ppm | 1.09 | 0.55 |
| 200 ppm | 1.54 | 0.77 |
| 500 ppm (0.05%) | 2.44 | 1.22 |
| 1000 ppm (0.1%) | 3.45 | 1.72 |
| 0.3% | 5.97 | 2.99 |
| 0.5% | 7.71 | 3.86 |
| 1% | 10.91 (0.97 R_J) | 5.45 |
| 5% | 24.39 (2.18 R_J) | 12.20 |

R⋆ implied by the paper's labels: 1000 ppm = 1.25 / 1.5 / 1.7 R⊕ → 0.362 / 0.435 / 0.493 R☉; 0.5% = Neptune → 0.503 R☉; 0.5% = 4 R⊕ → 0.519 R☉; 5% = Jupiter → 0.460 R☉.
- Re-run on referee-check: identical output ([_scratch/refcheck_d1/r13_r15_depths.rerun.out](_scratch/refcheck_d1/r13_r15_depths.rerun.out)). The values were also checked by hand; for example (1/109.076)² = 84.05 ppm, and 24,764/695,700 → 1,267 ppm.
- "5% = Jupiter" is not a label in the paper and is included only for illustration. Two paper labels imply larger hosts: "exomoon" at 5 ppm fits R☉, and "giant-planet" at 1000 ppm (L301) needs R⋆ ≳ 1.7 R☉ for R_p ≥ 6 R⊕.

### E2 — Indicative stellar radii of TESS 2-min targets
Script: [_scratch/s1_radius_sample.py](_scratch/s1_radius_sample.py), which reads 100 primary headers of sector-1 files. Output: 95 of 100 have `RADIUS`. The 10/25/50/75/90th percentiles are 0.42 / 0.79 / 1.28 / 1.92 / 8.77 R☉, and the fraction with R⋆ < 0.6 R☉ is 0.158. Tmag percentiles (10/50/90) are 6.93 / 9.33 / 12.57. This is illustrative only: the sample is sorted by TIC and comes from sector 1, not the paper's sector 6, which is no longer on disk.
- **Actual paper samples** (added on referee-check; [_scratch/refcheck_d1/r13_sample_radii.out](_scratch/refcheck_d1/r13_sample_radii.out)):
  ```
  TESS S6 first-1000 (TIC rad): n=922 R* pct10/25/50/75/90 = [0.36 0.68 1.19 2.03 10.87]; frac<0.6=0.222 frac>2=0.256 frac>3=0.188; 1000 ppm at median R* -> 4.10 R_E
  Kepler Q5 first-1000 sorted files (radius): n=997 R* pct10/25/50/75/90 = [0.72 0.84 0.99 1.25 2.62]; frac<0.6=0.030 frac>2=0.127 frac>3=0.098; 1000 ppm at median R* -> 3.40 R_E
  ```

### E3 — Synthetic flare response of UMI (R4)
Script: [_scratch/r4_flare_demo.py](_scratch/r4_flare_demo.py), run with `D:/TorchFlat/.venv312/Scripts/python.exe` (torch 2.4.1+cpu, CPU fallback path of `torchflat.umi.umi_detrend`). Runtime 96 s. Output: [_scratch/r4_flare_demo.out](_scratch/r4_flare_demo.out).
Setup: flat light curve, σ = 1000 ppm white noise, 2-min cadence, L = 2160, W = 361, 40 realisations. The flare has a 1-cadence rise, peak A, an e-folding time of 10 cadences, and is truncated at 6τ (61 cadences). Each realisation is paired with and without the flare. "dip" is the mean change in the detrended flux over non-flare cadences within ±0.25 d. "clip" means `rolling_clip` at 5σ over 25 cadences.

| A/σ | clip | α | s_upper ratio | MAD ratio | max trend lift (ppm) | Δ baseline (ppm) [16–84%] | flare cadences clipped |
|---|---|---|---|---|---|---|---|
| 5 | no | 1 | 1.30 | 1.06 | +90 | −73 [−87, −52] | 0/61 |
| 5 | no | 2 | 1.30 | 1.06 | +2 | +28 [−15, +85] | 0/61 |
| 10 | no | 1 | 2.00 | 1.10 | +132 | −107 [−122, −81] | 0/61 |
| 10 | no | 2 | 2.00 | 1.10 | −104 | **+165** [+118, +220] | 0/61 |
| 10 | yes | 2 | 2.00 | 1.10 | −26 | +115 [+80, +161] | 3/61 |
| 20 | no | 1 | 3.71 | 1.13 | +225 | −188 [−205, −163] | 0/61 |
| 20 | no | 2 | 3.71 | 1.13 | −96 | **+177** [+137, +225] | 0/61 |
| 20 | yes | 2 | 3.71 | 1.13 | −81 | +177 [+137, +229] | 7/61 |

The scale ratios are computed on the unclipped flux. The no-flare offset of the detrended flux is −0.1 ppm at α = 1 and **−401.6 ppm (−0.40σ)** at α = 2. Thresholds for Gaussian noise: upward w = 0 beyond +3.37σ at both α; downward w = 0 beyond −3.37σ (α = 1) or −1.69σ (α = 2).

### E4 — Paired re-analysis of `tier2_flare.json` (R4; supporting only, not for the paper)
Script: [_scratch/r4_tier2_flare_paired.py](_scratch/r4_tier2_flare_paired.py). Output: [_scratch/r4_tier2_flare_paired.out](_scratch/r4_tier2_flare_paired.out). Detection is MES ≥ 7.1 with Wilson 95% intervals. The pairing is within each flare level only, because epochs are re-drawn between levels.

| Flares/star | UMI det. % [95%] | biweight det. % | UMI median MES | biweight median MES | UMI better depth than biweight (% of stars) | McNemar p (UMI vs biweight) |
|---|---|---|---|---|---|---|
| 0 | 79.0 [72.8–84.1] | 78.5 | 36.25 | 33.26 | 61.5 | 1.000 |
| 5 | 78.0 [71.8–83.2] | 79.0 | 34.22 | 32.14 | 59.0 | 0.500 |
| 20 | 77.0 [70.7–82.3] | 78.0 | 30.91 | 31.21 | 48.5 | 0.727 |
| 50 | 78.5 [72.3–83.6] | 78.5 | 25.50 | 26.72 | 45.5 | 1.000 |

Caveats (audit 10): the injected T14 is 1.61 h but the metric window is 3 h (10-17 🔴), epochs are unpaired across levels (10-19), the flare profile is a simplified exponential (10-21), and the sector-6 inputs are gone.

### E5 — Window length and `unfold` checks (R5/R8)
Script: [_scratch/r5_r8_code_checks.py](_scratch/r5_r8_code_checks.py). Output: [_scratch/r5_r8_code_checks.out](_scratch/r5_r8_code_checks.out).
```
tic114890866_s0001.fits  NAXIS2=20076 dt=2.000 min  0.5d/dt=360.007 round=360 |1 -> W=361  W*dt=0.5014 d
kic10136240_q05.fits     NAXIS2= 4492 dt=29.425 min 0.5d/dt= 24.469 round= 24 |1 -> W= 25  W*dt=0.5109 d
bitwise OR examples: 360|1 = 361  361|1 = 361  24|1 = 25  25|1 = 25
unfold shape (1, 6, 5) strides (10, 1, 1) shares storage: True
.contiguous() shares storage: False numel 30 vs 10
B=50, L=18210: one float32 [B, L-W+1, W] = 1.29 GB; torch.sort int64 indices = 2.58 GB; raw [B, L] float32 = 3.6 MB
B=50, L=20076: one float32 [B, L-W+1, W] = 1.42 GB; torch.sort int64 indices = 2.85 GB; raw [B, L] float32 = 4.0 MB
```
Re-run on referee-check: identical output ([_scratch/refcheck_d1/r5_r8_code_checks.rerun.out](_scratch/refcheck_d1/r5_r8_code_checks.rerun.out)). Added: sector 6 (NAXIS2 = 15,678) → one float32 copy 1.11 GB, int64 indices 2.21 GB.

### E6 — Fig 5 recount (R12/R16)
Script: [_scratch/r12_fig5_recount.py](_scratch/r12_fig5_recount.py). Output: [_scratch/r12_fig5_recount.out](_scratch/r12_fig5_recount.out).
```
stored: {'UMI': 425, 'biweight': 160, 'welsch': 179, 'savgol': 38} n_valid 802 n_tess 81 n_kepler 721
records 949 valid (all 4 methods) 802
published logic (all records, None->999): TESS {UMI 35, welsch 39, biweight 7, savgol 1}  Kepler {UMI 498, welsch 161, biweight 162, savgol 46}  others=416
valid only: TESS {UMI 35, welsch 39, biweight 7, savgol 0}  Kepler {UMI 390, welsch 146, biweight 147, savgol 38}  others=377
UMI wins that are exact ties with another method: 8
```
The stored left-panel split (welsch 179 / biweight 160) reproduces with tie order UMI > biweight > welsch > savgol. The figure's display order gives 185 / 154. The total of "others" (377) is the same either way.

**Referee-check addendum.** The "valid only" line above uses the display order (the recount script iterates `["UMI", "welsch", "biweight", "savgol"]`). [_scratch/refcheck_d1/r12_tie_order.py](_scratch/refcheck_d1/r12_tie_order.py) → [.out](_scratch/refcheck_d1/r12_tie_order.out) gives both orders:
```
tie order UMI>biweight>welsch>savgol | total UMI 425, biweight 160, welsch 179, savgol 38 | TESS UMI 35, biweight 8, welsch 38, savgol 0 | Kepler UMI 390, biweight 152, welsch 141, savgol 38
tie order UMI>welsch>biweight>savgol | total UMI 425, welsch 185, biweight 154, savgol 38 | TESS UMI 35, welsch 39, biweight 7, savgol 0 | Kepler UMI 390, welsch 146, biweight 147, savgol 38
planets with a tie for the minimum: 14 (8 involve UMI)
records with >=1 method None: 147  all methods None: 92  by mission (any): tess 1, kepler 146
```
Only the first order is consistent with the stored left panel and with text L405 ("35 vs 38"). The caption and the port use it. The original E6 script re-runs identically ([_scratch/refcheck_d1/r12_fig5_recount.rerun.out](_scratch/refcheck_d1/r12_fig5_recount.rerun.out)).

### E7 — PDF geometry and printed font sizes (R16)
MediaBox read from the `overleaf/v2/*.pdf` bytes (regex on `/MediaBox`). All files currently embed DejaVu Serif as Type 3.
```
fig1_accuracy 648x720 pt   fig2_speed 1008x396   fig3_kepler 432x288   fig4_multi_mission 1152x504
fig5_known_planets 792x432 fig6_asymmetry 864x432 fig7_weight_function 720x396
```
Script for the printed-size table in R16: [_scratch/r16_font_table.py](_scratch/r16_font_table.py) (output [_scratch/r16_font_table.out](_scratch/r16_font_table.out)).
Prototype render command: `C:/Python313/python.exe audit/referee/_scratch/run_proto.py` (Matplotlib 3.10.8). It reads `D:/TorchFlat/results/*.json` read-only and writes [_scratch/proto/](_scratch/proto/). Output sizes: fig1_accuracy 7.10×3.60 in, fig2_speed 7.10×3.00, fig3_kepler 3.39×2.40, fig4_multi_mission 7.10×2.80, fig5_known_planets 7.10×3.00, fig6_asymmetry 7.10×2.90, fig7_weight_function 7.10×2.60. Fonts are TrueType (`CIDFontType2`/`FontFile2`).

### E8 — Printed widths of the LaTeX classes
- `aastex631.cls` (AASJournals/AASTeX60 GitHub, header "Jan 29f, 2021", saved as [_scratch/aastex631.cls](_scratch/aastex631.cls)) L594–595: `\textwidth=7.1in`, `\columnsep=0.3125in`. So `\columnwidth` = (7.1 − 0.3125)/2 = 3.394 in.
- `openjournal.cls`: a third-party copy from the DifferentiableUniverseInitiative/jax-cosmo-paper repo, dated 2015, saved as [_scratch/openjournal.cls](_scratch/openjournal.cls). L312–313 give the same two values. It loads revtex4 with `twocolumn` only when that option is set.
- The Overleaf "Template OJA" page states `\documentclass{openjournal}` and that one-column is the default.
- **TODO:** confirm with the journal's current class (the astro.theoj.org author page could not be read).

### E9 — Optional R4 citations
Both entries were verified via `curl -sL -H "Accept: application/x-bibtex" https://doi.org/<doi>` (Crossref) and reformatted to the `references.bib` style. Replace them with the ADS exports if preferred.
```bibtex
@article{davenport2014,
    author = {Davenport, James R. A. and Hawley, Suzanne L. and Hebb, Leslie and Wisniewski, John P. and Kowalski, Adam F. and Johnson, Emily C. and Malatesta, Michael and Peraza, Jesus and Keil, Marcus and Silverberg, Steven M. and Jansen, Tiffany C. and Scheffler, Matthew S. and Berdis, Jodi R. and Larsen, Daniel M. and Hilton, Eric J.},
    title = {{Kepler} Flares. {II}. The Temporal Morphology of White-light Flares on {GJ} 1243},
    journal = {The Astrophysical Journal},
    volume = {797},
    number = {2},
    pages = {122},
    year = {2014},
    doi = {10.1088/0004-637X/797/2/122}
}

@article{gunther2020,
    author = {G{\"u}nther, Maximilian N. and Zhan, Zhuchang and Seager, Sara and Rimmer, Paul B. and Ranjan, Sukrit and Stassun, Keivan G. and Oelkers, Ryan J. and Daylan, Tansu and Newton, Elisabeth and Kristiansen, Martti H. and Olah, Katalin and Gillen, Edward and Rappaport, Saul and Ricker, George R. and Vanderspek, Roland K. and Latham, David W. and Winn, Joshua N. and Jenkins, Jon M. and Glidden, Ana and Fausnaugh, Michael and Levine, Alan M. and Dittmann, Jason A. and Quinn, Samuel N. and Krishnamurthy, Akshata and Ting, Eric B.},
    title = {Stellar Flares from the First {TESS} Data Release: Exploring a New Sample of {M} Dwarfs},
    journal = {The Astronomical Journal},
    volume = {159},
    number = {2},
    pages = {60},
    year = {2020},
    doi = {10.3847/1538-3881/ab5d3a}
}
```

### E10 — Other verification commands used
- Figure-to-generator map and planet label location: `grep -n "fig7|Neptune|Jupiter|Earth|def |rcParams|figsize" figures/generate_figures.py`. Rendered check: `figures/fig1_accuracy.png` and `figures/fig7_weight_function.png`.
- Paper figure functions are unchanged since HEAD: `git show HEAD:figures/generate_figures.py` has 429 lines, and `git diff --stat HEAD` shows +1315/−0 for this file (all additions come after `fig6_asymmetry`), so L1–419 are unchanged.
- Input files tracked and unmodified: `git ls-files results/`, and `git diff --stat HEAD -- results/asymmetry_10k_stars.json results/known_planet_recovery_all.json results/kepler_multi_quarter.json` (empty).
- Benchmark window formula: `grep -rn "| 1" benchmarks/*.py` gives `W = int(round(0.5 / cadence)) | 1` (10 occurrences in 9 scripts: bench_all_methods ×2, bootstrap_ci, injection_grid, injection_grid_umi, test_systematic, validate_asymmetry, validate_kepler_quarters, validate_large_sample, validate_multisector).
- Missing sector-6 archive: a Python `os.scandir` count of `Celix/data/fits` finds only `k2/`, `kepler/` and 15,889 `*_s0001.fits`.
- Constants: Neptune radii checked by web search (equatorial 24,764 km, mean 24,622 km). The NASA NSSDC fact sheets were unreachable (connection refused).

---

## Referee-check summary

Referee-check performed 2026-09-23, CPU only. It re-ran E1, E2, E5, E6 and the R16 font table, all with identical output. New scratch files are in [_scratch/refcheck_d1/](_scratch/refcheck_d1/): the arXiv v2 PDF text, the Fig 5 tie-order recount, the sample stellar radii, and the largest-planet TAP query. Both flare DOIs were re-resolved. All cited code lines were re-read.

| Item | Verdict | Main gap (after in-place corrections) |
|---|---|---|
| R4 | ✅ Would satisfy | The limitation paragraph cross-referenced the wrong section (`sec:asymmetry` is §2.5; the offset is in §2.4, which has no label) and overclaimed "bright core rejected", because a 10σ flare doubles s and raises the cutoff to ≈6.7σ. Both fixed. Optional: justify the "either sign" wording for cosmic rays. |
| R5 | ✅ Would satisfy | The edge sentence is exact only for the unpadded benchmarks. In the batched library the end edge depends on padding (02-6), so the sentence must be scoped to "the benchmarks reported here". |
| R8 | ✅ Would satisfy | The memory example is ≈1.1 GB for the paper's sector-6 length, not 1.3 GB (fixed). "319 MB vs 6.6 GB" is still unbacked (08 C17). |
| R12 | ✅ Would satisfy | The per-mission caption numbers used the wrong tie order. TESS Welsch is 38, not 39; Kepler is biweight 152 and Welsch 141. The prototype port must use the stored order. The abstract's "confirms … most effectively" is still an over-claim (hand to R1/R2). |
| R13 | ✅ Would satisfy (after letter fix) | The draft letter's "the label assumed an M-dwarf host" is unsupported, because no single host fits the paper's labels; it was rewritten as an admission of error. The actual sample medians were added: 1.19 R☉ for TESS S6 and 0.99 R☉ for Kepler Q5. The L627–630 performance wording rests on unbacked table cells (08-4). |
| R15 | ✅ Would satisfy (after wording fixes) | Jupiter bound 0.5 → 0.46 R☉. The letter had misquoted the referee's 0.12%. "5% = 2.2 R_J is larger than any planet" was false: TOI-1408 b is 2.23 R_J. The caption's "lowest error at 0.05–0.3%" rests on hard-coded, unbacked numbers with no uncertainties (07-3/07-24/07-13). |
| R16 | ✅ Would satisfy | Fonts are fine (≥ 7 pt, TrueType, 7.10/3.39 in verified). Non-font gaps remain: the Fig 5 tie order, a new Fig 1 generator whose caption must be re-checked, the unconfirmed final OJAp class width, and the fact that Figs 3, 4 and 6 re-publish unbacked arrays. |

No citation was left unverified. The Davenport et al. 2014 and Günther et al. 2020 DOIs resolve with matching metadata. The class widths were confirmed from the saved `aastex631.cls` (L594–595) and `openjournal.cls` (L312–313). The OJAp current-class TODO (E8) remains open because the journal page was not readable.

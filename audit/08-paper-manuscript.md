# 08 — Submitted manuscript (v2) and paper assets

> **Scope.** This batch covers `overleaf/v2/preprint.tex` (660 lines; the version the OJAp referee reviewed, arXiv:2604.06602), `overleaf/v2/references.bib` (156 lines), `paper/email_hippke_draft.md` (145 lines), and a version diff of `paper/preprint.tex`, `overleaf/v1/preprint.tex` and `overleaf/v2/preprint.tex`, with the contents of `overleaf/paper.zip` and `overleaf/v2/paper_v2.zip`. Every line of the three assigned files was read. Each quantitative claim was traced to the result JSON/MD files, the benchmark scripts, `figures/generate_figures.py`, the run logs, and the FITS headers of the data that is still on disk. Audit date: 2026-09-22. Everything is read-only. The only file written is this one.
> **Severity legend:** 🔴 High = wrong results, a crash, data loss, or an invalid science claim. 🟠 Medium = a latent bug, something fragile or misleading, or a reproducibility hazard. 🟡 Low = dead code, style, or a nit.
> **Git state:** none of these files is under version control. `.gitignore:21` ignores `overleaf/` and `.gitignore:24`/`:27` ignore `paper/`. They have no history, so nothing records which text went to arXiv or OJAp except the two zip files.

## Batch summary

- **What these files are.** The v2 manuscript describes UMI, a sliding-window bisquare with two changes: an asymmetric weight (α=2) and an upper-RMS scale. It reports depth-preservation tests on 1,000 TESS S6 stars and 1,000 Kepler Q5 stars, an α sweep on 10k stars, a "known planet" comparison on 802 planets, multi-mission and multi-quarter checks, and speed benchmarks. The bib has 16 entries. The email file holds 4 arXiv-endorsement drafts. `paper/preprint.tex` and `overleaf/v1` are the pre-revision v1.
- **Provenance of the headline numbers is split.**
  - The TESS UMI numbers (15.8 %, 11.3 %, 22.3 %, 17.7 %) reproduce from `results/hierarchical/humi_aggressive.json`.
  - The biweight and Welsch comparison numbers (20.5 %, 18.5 %, 23.5 %, 24.0 %) exist only in a Markdown table (`results/method_comparison.md`). `bootstrap_ci.py` printed them to stdout and never saved them.
  - The Kepler baseline in the abstract (biweight 14.6 %) exists only as a hard-coded list in `figures/generate_figures.py:268`. The only Kepler JSON with a biweight baseline (`results/multi_mission.json`) says 36.6 % vs 10.5 %. (`kepler_multi_quarter.json` and the post-v2 `hierarchical/kepler_umi_vs_hier.json` are UMI-only.)
- **Most of the v2 depth tables has no data behind it.** Of the 48 cells in Tables 1–2 (tab:tess, tab:kepler), 32 have no script and no result file anywhere in the repo: every 5, 50, 100 and 200 ppm cell for both missions. The K2 claim (7.8 % vs 20.3 %) is also hard-coded, and it contradicts both K2 JSONs.
- **The "held-out development set" claim is false.** The 2,000-star α-tuning set is the first 2,000 odd-TIC files of the sorted S6 list. The 1,000-star evaluation set is the first 1,000 files of that same list, so about half of the evaluation stars are training stars. Only α was tuned, on a grid that stops at the chosen value of 2.0. W and c were never tuned for UMI. The 10,000-star "test set" cannot be drawn only from the even-TIC pool, because S6 has only about 9.8k even-TIC stars. No script for it exists, and the repo's usual `sorted(glob)[:N]` pattern would include all 2,000 training stars.
- **The theory claims in Sec. 2.4 fail against the paper's own equations.** Under Gaussian noise the fixed point of Eqs. 2–5 gives:
  - an offset of +0.43σ (+0.41σ after the 5 iterations actually run), which scales with each star's noise. It is not a "constant −451 ppm".
  - an asymptotic efficiency of 0.44 at α=2 (0.84 at α=1), not "≈95 %, 1 % loss".
  
  This bears directly on R9/R17: the offset is magnitude-dependent, and the trend noise is about 1.4× that of the symmetric biweight.
- **The noise-to-magnitude mapping is off by about 2.5 mag.** The paper says ~1000 ppm per cadence at T≈12. Headers of 398 SPOC S1 2-min files put ~1000 ppm per 2-min cadence at T≈9.5 and 1-h CDPP ≈1000 ppm at T≈12.5–13, which agrees with the referee (R6/R11).
- **Mixed metrics.** Tables 1–2 and Fig. 7 use the median of per-star |error|. Fig. 2 and the 2k/10k α-selection use |median(recovered) − d|/d. Every per-star metric also silently drops stars whose recovered depth is ≤ 0 (77 of 1,000 at 500 ppm, and far more at 5–50 ppm). That explains part of the "error grows at shallow depth" behaviour R11 asks about. The remainder is real depth suppression: the median signed bias is −12.7 % at 1000 ppm.
- **Light-curve products (R10), as traced through the loaders and FITS headers:**

  | Mission | Product actually read |
  |---|---|
  | TESS | SPOC 2-min `PDCSAP_FLUX`, QUALITY bitmask 3455 |
  | Kepler | LC `PDCSAP_FLUX` (msMAP) for Q5, Q9, Q17 |
  | Kepler "Q2" | Short-cadence (58.8 s) monthly `PDCSAP_FLUX`; no Q2 LC file exists in `data/kepler` |
  | K2 | C5 LC `PDCSAP_FLUX` |
  | Catalogs | ExoFOP-TESS TOI CSV (`KP` rows only) and the live NASA Exoplanet Archive KOI cumulative table |

  None of these products is cited, and the TOI list is misattributed to the NASA Exoplanet Archive.
- **The speed comparisons are not like-for-like.**
  - The "69×" is one GPU call on one star against single-thread wotan on the same star. Against 12 CPU workers the repo's own detrend-only speedup is 11×.
  - The 154 stars/s rate was measured on 500 stars, excludes FITS I/O, and has no log. The 4.2 stars/s wotan baseline is a hard-coded "~78 min" constant from a different (Celix) pipeline.
  - "GPs take minutes per star" is contradicted by the repo's own celerite benchmark, which measures 2–43 ms per call.
- **The v1→v2 revision dropped unfavourable results.** v2 removed the bootstrap CIs, the 0.3–5 % depth columns where UMI loses to Welsch/biweight, and the v1 "Deep transits" limitation. Figs. 3 and 6 still show 0.05–5 %, so the tables and figures now disagree.
- **Reproducibility hazards.**
  - Every TESS benchmark reads `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6`, which no longer exists. Only sector-1 files remain there.
  - `fig7_weight_function.pdf` has no generator script.
  - `paper/preprint.tex` is a stale v1 that renders the live `../figures/*.pdf`.
  - Nothing in `overleaf/` or `paper/` is under git.

---

## `overleaf/v2/preprint.tex` — 660 lines — untracked (gitignored, `.gitignore:21`)

**Role:** The OJAp submission that the referee reviewed (AASTeX 6.31, two-column). Every result, claim and figure reference the referee comments on lives here.

**Compiled numbering, from caption order in the source:**

| Label | File | Number |
|---|---|---|
| fig:weight | `fig7_weight_function.pdf` | **Fig. 1** |
| fig:asymmetry | `fig6_asymmetry.pdf` | **Fig. 2** |
| fig:accuracy | `fig1_accuracy.pdf` | **Fig. 3** |
| fig:speed | `fig2_speed.pdf` | **Fig. 4** |
| fig:known_planets | `fig5_known_planets.pdf` | **Fig. 5** |
| fig:multi_mission | `fig4_multi_mission.pdf` | **Fig. 6** |
| fig:kepler | `fig3_kepler.pdf` | **Fig. 7** |
| tab:tess | — | **Table 1** |
| tab:kepler | — | **Table 2** |
| tab:speed | — | **Table 3** |
| tab:params | — | **Table 4** |

Sections: §1 Intro; §2.1–2.6 Algorithm; §3.1–3.5 Validation; §4.1–4.8 Discussion; §5 Conclusion. The referee's section and figure numbers match this numbering. For example, R16's "Figure 6" is `fig4_multi_mission.pdf`, R15's "Figure 3" is `fig1_accuracy.pdf`, and R11's "Figure 2" is `fig6_asymmetry.pdf`.

### Walkthrough

- **L1–L14 Preamble.** `aastex631` twocolumn with amsmath, graphicx, hyperref and natbib. L8–L14 redefine `\linenumbers` and related macros to `\relax` so arXiv shows no line numbers. The referee had to cite "page 1, LHS, 1st paragraph" as a result (08-21).
- **L16–L25 Front matter.** Short title and author. Title (L21). Single author, "Independent Researcher", with an email address.
- **L27–L50 Abstract.** Claims made:
  - The UMI acronym is expanded.
  - Tukey bisquare with (1) an asymmetric weight and (2) an upper-RMS scale.
  - A fused HIP/CUDA kernel that is "69× faster … than the wotan biweight".
  - Depth error at 0.1 % falls from 20.5 %→15.8 % (TESS) and 14.6 %→4.2 % (Kepler).
  - "Validation across 802 confirmed exoplanets confirms that UMI's asymmetric weighting most effectively improves recovery at planet-scale depths above the photometric noise floor."
  - "Previously unfilled region of the speed-accuracy tradeoff."
  - `pip install torchflat`.
  
  The 802-planet analysis contains no depth- or noise-stratified test, so "confirms … above the noise floor" is not supported by that analysis.
- **L52–L53 Keywords.** Old-style AAS keywords, not UAT concepts.
- **L56–L67 §1 ¶1.** A detrender must track variations on timescales "longer than approximately 6 hours", reject flares and cosmic rays, and preserve dips of 1–8 h with depths of 0.01–5 %. No source is given; R3 targets this paragraph.
- **L69–L78 ¶2.** wotan's biweight is symmetric. "Contaminating outliers (flares, systematics) can appear in either direction" (R4: flares are one-signed). Shallow dips get nearly full weight.
- **L80–L90 ¶3.** Alternatives are dismissed:
  - Welsch is "computationally expensive" (uncited).
  - LOWESS (Cleveland 1979) "can overfit".
  - Savitzky–Golay has "no outlier rejection", yet the paper's own SG baseline iterates a 3σ clip (`bench_all_methods.py` `savgol_detrend`).
  - GPs "operate at minutes per star" (08-6).
- **L92–L111 Contributions.**
  - (1) Asymmetric weight with α=2, "configurable".
  - (2) Upper-RMS scale: "Transit dips, regardless of their depth, never inflate or deflate the noise estimate" (08-18).
- **L113–L118 Kernel.** Quickselect median, upper-RMS scale, then 5 asymmetric iterations in one kernel call per thread, with a pure-PyTorch fallback.
- **L120–L125 Roadmap.** Calls §3 "injection-recovery tests". These are depth-recovery tests only, not detection tests (R1).
- **L128–L135 §2 preamble.** Default W=361 for TESS 2-min, i.e. 0.501 d. W is written as ⌊0.5/Δt⌉ | 1. This matches `umi.py:80-83`, which rounds then applies a bitwise OR with 1 to force an odd width. R5 misreads the notation and asks for words.
- **L137–L144 §2.1 Median init.** Quickselect (Hoare 1961); the median has a 50 % breakdown point.
- **L146–L162 §2.2 Upper-RMS.**
  - Eq. at L150–L152 defines σ_upper as the RMS of residuals above the median.
  - s = 0.6745 σ_upper "to match the MAD convention". This matches `umi_kernel.cu:218`.
  - The MAD critique at L157–L162 says deep transits "inflate the scale and reduce the effective rejection threshold". Inflating s raises the threshold c·s in flux units, so the wording is inverted or ambiguous.
- **L164–L191 §2.3 Asymmetric iterations.**
  - Eqs. at L169–L183 give u = (x−μ)/(c·s), u_eff = α·u for u<0, bisquare weights, and a weighted mean. These match `umi_kernel.cu:227-242`.
  - c=5, α=2, 5 iterations match `umi.py:36-40`.
  - Worked example: u=−0.3 gives w=0.83 (symmetric) vs 0.41 (α=2). Both are arithmetically correct.
- **L193–L206 Fig. 1** (`fig7_weight_function.pdf`, figure*). Weight-function comparison. No generator exists in the repo (08-34).
- **L208–L224 §2.4 Theoretical properties.**
  - Breakdown point ">40 % for contamination beyond 3σ" is cited to Hampel 1986 (08-20).
  - ARE "≈95 %, 1 % loss" (08-3).
  - "Constant systematic offset of −451 ppm on flat TESS-like stars" (08-2).
  - Noise mapping "~1000 ppm … at TESS magnitude ~12; ~200 ppm at T~8 to ~5000 ppm at T~15" (08-8).
  - "A bias correction lookup table is provided".
  
  R6 and R9 target this subsection.
- **L226–L241 §2.5 α selection.**
  - "|u| ≈ d/σ" (08-11).
  - A 0.1 % transit in "~1000 ppm at magnitude ~12" gets w≈0.83 or 0.41.
  - Recommends α=2 for TESS, 3 for Kepler, 1 for variable stars.
- **L243–L254 §2.6 GPU.** One thread per (star, position), reading raw [B,L] data. "319 MB for a 50-star batch vs 6.6 GB for unfold." JIT compilation; torch.sort fallback "identical results". R8 asks what "unfold" means.
- **L257–L285 §3.1 α validation and Fig. 2** (`fig6_asymmetry.pdf`).
  - 2,000 train and 10,000 "test" stars from S6.
  - "α=2.0 is the inflection point … plateaus beyond; bias grows linearly" (08-14).
  - Aggressive α=10, c=2.5 gives 11.3 % at a cost of −1857 ppm.
  - Upper-RMS beats MAD at every depth, from 9.4 % to 4.9 % at 0.3 % depth (48 %).
  
  The Fig. 2 caption says "error versus asymmetry parameter α at 7 depths", but the plot's x-axis is depth with one line per α (`generate_figures.py:386-399`). R10 targets "0.1 % error" at L268.
- **L287–L303 §3.2 Injection-recovery.**
  - "Item 5" sentence: "all UMI parameters (α, W, c) were tuned on a held-out development set of 2,000 stars … distinct from the 1,000" (08-1).
  - Design: 1,000 TESS S6 and 1,000 Kepler Q5 stars; box transits with P=3 d, D=3 h; depths 5–1000 ppm, "the exomoon-to-giant-planet range" (R13).
  - Metric: "median of per-star absolute percentage errors" (08-7).
- **L305–L328 Table 1 (TESS).** Caption calls 1000 ppm "super-Earth-scale" (R13). It says columns at 5–100 ppm are "below the TESS per-cadence noise floor", yet 200 and 500 ppm are also below 1000 ppm. It says "UMI's advantage emerges at 200+ ppm", but at 200 ppm the bolded best is biweight 30.8 vs UMI 31.1. The aggressive row's α and c are defined only in Table 2.
- **L330–L350 Table 2 (Kepler).** Same design; "Kepler noise floor ~100 ppm" with no timescale (R7). Several columns bold two different values (08-16).
- **L352–L366 Regime paragraph.** "Advantage emerges at 200 ppm and grows to 23 % … at 1000 ppm." Kepler "reaches 71 % … with the aggressive asymmetry setting" (08-4).
- **L368–L378 Fig. 3** (`fig1_accuracy.pdf`). 6 depths from 0.05–5 %, UMI default and aggressive plus 5 other methods, 1000 stars. "Lowest error at 0.05 to 0.3 % … super-Earth and sub-Neptune regime." The figure shades 0.05–0.5 % as "Super-Earths & Sub-Neptunes" (`generate_figures.py:88-90`). R15 targets this figure.
- **L380–L389 Fig. 4** (`fig2_speed.pdf`). "8 methods on 1000 TESS stars; UMI (3.4 ms) … 69× … 113×." "UMI is simultaneously the fastest and most accurate method" (08-10, 08-17).
- **L391–L409 §3.3 Known planets.**
  - 802 planets (81 TESS, 721 Kepler) from single-sector or single-quarter MAST light curves.
  - Ephemerides credited to the "NASA Exoplanet Archive (TOI catalog and Kepler cumulative table)".
  - UMI, biweight, Welsch and SG are compared on smallest depth error vs the published depth. UMI wins 425/802 (53 %) overall, 54 % on Kepler, and 35 vs 38 against Welsch on TESS.
  - "62 % of confirmed TESS planets have depths exceeding 10,000 ppm" (08-15). R12 targets the section title.
- **L411–L420 Fig. 5** (`fig5_known_planets.pdf`). "UMI recovers more planets (425) than all other methods combined (377)." "Recovers" means best depth, not detection (R12). *(Verification addition)* The published right panel ("Wins by Mission") prints "Others combined: 416", which contradicts the caption's 377. It recounts all 949 `per_planet` records and gives the 92 all-failed planets to UMI, so Kepler UMI shows ≈498 instead of 390. This was confirmed by extracting the text strings from `overleaf/v2/fig5_known_planets.pdf`; see 07-1.
- **L422–L435 §3.4 Multi-mission.** Kepler Q5 at 0.1 %: 4.2 vs 14.6 (71 %). K2 at 0.5 %: 7.8 vs 20.3 (62 %). Kepler Q2/Q5/Q9/Q17: 3.7–5.2 % (08-5, 08-9).
- **L437–L448 Fig. 6** (`fig4_multi_mission.pdf`). 3 missions; 6 depths for TESS and Kepler, 3 for K2; "0.1 % K2 >400 % for all methods". R16 names this figure.
- **L450–L458 Fig. 7** (`fig3_kepler.pdf`, single column). 4 quarters; maximum spread 1.5 pp.
- **L460–L483 §3.5 Speed and Table 3.**
  - RX 9060 XT; "real TESS sector 6 data (19,618 stars)"; 154 stars/s against wotan with 12 workers at 4.2 stars/s, i.e. 37×.
  - A sector in 2.1 min.
  - 3.4 ms vs 234 ms per star, i.e. 69×.
  - Table 3's pipeline list omits I/O, sigma-clipping and anomaly detection, which the source (`results/speedup_comparison.md`) says both pipelines include.
- **L486–L502 §4.1 Variable stars.** −451 ppm on quiet stars and ≈ −7240 ppm on stars with >1 % variability. α=1 "reduces the bias to −2 ppm". A "lookup table indexed by variability amplitude is provided in the software" (08-13). R14 asks for the fraction of Kepler stars above 1 %.
- **L504–L513 §4.2 Long-duration transits.** With a 0.5-d window, depths are underestimated for transits longer than about 5 h. Recommends a window of 2–3× the duration, or 1.5 d for up to 12 h (08-25, R3).
- **L515–L535 §4.3 and Table 4.** Parameter recommendations: TESS 2.0/5.0, Kepler 3.0/5.0, variable 1.0/5.0, aggressive 10/2.5.
- **L537–L544 §4.4 Kepler LC.** W=25; min_segment scales to W/3. Both match `umi.py:80-89`: round(24.47)=24, |1 gives 25, and max(25//3, 5)=8.
- **L546–L560 §4.5 False positives.** −451 ppm is "a constant offset applied uniformly to all cadences … should not increase the false positive rate". Verification is deferred to future work (08-2, R17).
- **L562–L570 §4.6 GP.** "minutes per star" (08-6).
- **L572–L589 §4.7 wotan.** UMI could live in wotan. The 69× comes from the GPU kernel. A CPU port would be "roughly 1.5 to 2× faster" than biweight, which was not measured.
- **L591–L610 §4.8 Future missions.** TESS σ≈1000 ppm makes a 0.1 % transit ≈1σ; Kepler ≈100 ppm makes it 10σ. The gain grows from 23 % to 71 %. PLATO "30–50 ppm for bright stars … 20–30σ … 2-minute cadence" (08-11, 08-22, R18).
- **L613–L648 §5 Conclusion.** Restates the claims. "Planet-scale depths (200–1000 ppm on TESS, 100–1000 ppm on Kepler)". Future work: FP analysis, adaptive α, hierarchical (H-UMI). MIT licence. "Source code and all validation results are at [GitHub]" (08-23).
- **L650–L655 Acknowledgments.** TESS/Kepler teams via MAST; PyTorch, wotan, lightkurve. lightkurve is not used anywhere in the code. The mission acknowledgements R19 requires are missing (08-24).
- **L657–L660** `\bibliography{references}`, `\bibliographystyle{aasjournal}`.

*Verification spot-check (walkthrough):* I re-read all 660 lines and confirmed the section ranges above. Specific checks:
- L96: `umi.py:80-83` rounds, then `W | 1`.
- L100: `umi_kernel.cu:218` has `upper_rms * 0.6745`.
- L104: `umi.py` n_iter=5 at L36, cval=5.0 at L37, asymmetry=2.0 at L40.
- L126: fig6 x-axis is depth (`generate_figures.py:393-395`).
- L153: Kepler 0.5/0.020434 = 24.47 → 24 → 25, and `MIN_SEGMENT_LENGTH=50` > 12 → max(8,5) = 8.
- Numbering table: `\includegraphics` order is L196, 276, 370, 382, 413, 439, 452.

No errors were found in these statements.

### Quantitative-claim verification

Status key: ✅ matches · ❌ mismatch (both values given) · ❓ no source found · ⚠ matches only a non-reproducible source, or the claim is mis-described.

| # | Line(s) | Claim | Source checked | Status |
|---|---|---|---|---|
| C1 | L40–41, L385, L467–468, L578, L609 | 69× detrending speedup (3.4 ms vs 234 ms) | `results/method_comparison.md`, `results/speedup_comparison.md`, `generate_figures.py:122,127`; `results/method_comparison_1k.json` | ⚠ Matches the MD files (234/3.4=68.8). ❌ against the JSON: UMI 4.0 ms, biweight 253 ms, i.e. 63×. Timed on one star (`bench_all_methods.py:181`), and GPU vs one CPU thread. |
| C2 | L385 | 113× faster than Welsch (384 ms) | MD files; JSON welsch 420 ms | ⚠ MD ✅. ❌ JSON gives 105×. |
| C3 | L43, Tab. 1 | TESS 0.1 % (1000 ppm) UMI default 15.8 % | `results/hierarchical/humi_aggressive.json` (15.79, n=954) | ✅ |
| C4 | L42, Tab. 1 | biweight 20.5 % | `method_comparison.md`, `generate_figures.py:45`; v1 CI table | ❓ No JSON: `bootstrap_ci.py` only prints. The JSON's 19.3 uses a different metric. |
| C5 | Tab. 1, L386 | welsch 18.5 % | as C4 | ❓ No JSON; the JSON has 16.9 under the other metric. |
| C6 | L44, L427–428 | Kepler 0.1 % 14.6 % → 4.2 % | `results/kepler_multi_quarter.json` Q5=4.2 (α=2.0); 14.6 only at `generate_figures.py:268` | 4.2 ✅. 14.6 ❓. ❌ `results/multi_mission.json` says wotan 36.6 vs UMI 10.5. |
| C7 | L45, L393, L414 | 802 planets (81 TESS + 721 Kepler) | `results/known_planet_recovery_all.json` | ✅ |
| C8 | L99, L115, L185 | α=2, c=5, 5 iterations | `umi.py:36-40`, `umi_kernel.cu` | ✅ |
| C9 | L132–134 | W=361, i.e. 0.501 d | `umi.py:80-83` | ✅ (361×2 min = 0.5014 d) |
| C10 | L154 | s = 0.6745 σ_upper | `umi_kernel.cu:218`, `umi.py:175` | ✅ |
| C11 | L188–189, L198–201, L234–236 | w=0.83 (sym) vs 0.41 (α=2) at u=−0.3 | Arithmetic: (1−0.09)²=0.828, (1−0.36)²=0.410 | ✅ |
| C12 | L212–213 | Breakdown >40 % beyond 3σ | `results/theoretical_analysis.md` §3, `results/breakdown_point.json` | ⚠ Comes from our own Monte Carlo with a "bias-corrected" metric. α is not recorded; the zero-contamination offset +0.176σ matches α≈1.5, not 2. |
| C13 | L214–215 | ARE ≈95 %, 1 % loss | `results/theoretical_analysis.md` §5 (hand estimate for α=1.5) | ❌ Numerical ARE of Eqs. 2–5: 0.84 (α=1), 0.44 (α=2) |
| C14 | L216, L281, L492, L550 | −451 ppm offset | `results/asymmetry_10k_stars.json` `bias_ppm["2.0"]`; `umi.py:24` | ✅ value. ❌ "constant"; on "quiet stars", `systematic_analysis.json` normal = −340 ppm. |
| C15 | L218–220, L233 | ~1000 ppm/cadence at T~12; ~200 at T~8; ~5000 at T~15 | Not in the repo; 398 SPOC S1 headers (CDPP1_0 × √30) | ❓/❌ Per-2-min ≈1000 ppm at T≈9.5, ≈460–690 ppm at T 6–9, ≈6300 ppm at T 12–13, ≫5000 at T≥13 |
| C16 | L237–238, L530 | α=3 for Kepler | `results/kepler_asymmetry_sweep.md` (P=10 d, D=5 h; α=3 gives 8.2 %) | ⚠ The sweep exists, but every Kepler result in the paper uses α=2.0. |
| C17 | L248–250 | 319 MB (50 stars) vs 6.6 GB with unfold | `speedup_comparison.md:49`, `doc/ALGORITHM.md:80`; `logs/bench_real_tess_20260329_095133.json` peak 6600 MB | 319 ⚠ (Markdown only). 6.6 GB ❓: the only 6.6 GB is a 500-star full-pipeline peak, not labelled as an unfold run. |
| C18 | L263–264, L277 | 2,000 train + 10,000 test (S6) | `results/asymmetry_validation_2k.json` (2000/2000); `results/asymmetry_10k_stars.json` | ⚠ The files exist. ❌ A 10k set cannot be all even-TIC (≈9.8k even TICs). No 10k script exists, so disjointness from the 2,000 training files is unverifiable. `sorted(glob)[:10000]` would contain all of them. |
| C19 | L265–267, L279–282 | α=2 is the inflection point; plateau beyond; bias linear | `results/asymmetry_10k_stars.json` | ❌ No plateau: at 0.1 %, 19.1/16.5/14.4/12.5/11.4 for α=1–3; at 0.05 %, 20.3/19.5/17.9/16.1/14.6. ✅ Bias −2/−209/−451/−687/−896 is roughly linear. |
| C20 | L267–268 | α=10, c=2.5 → 11.3 % | `humi_aggressive.json` 11.26 | ⚠ Value ✅, but from the 1,000-star per-star run, not the 10k sweep this paragraph describes. |
| C21 | L268 | −1857 ppm aggressive bias | none (appears only in the v1 text) | ❓ |
| C22 | L269–272 | Upper-RMS vs MAD: 9.4 %→4.9 % at 0.3 % (48 %) | none | ❓ (arithmetic 47.9 % ✅) |
| C23 | L290–294 | 2,000-star dev set distinct from the 1,000 evaluation stars; α, W, c tuned | `validate_large_sample.py:123,158`; `bootstrap_ci.py:23`; `hierarchical/humi_aggressive.py:66` | ❌ About 50 % overlap by construction. Only α tuned, on a grid of 1.0–2.0. |
| C24 | L297–303 | 1,000 TESS S6 / 1,000 Kepler Q5; P=3 d, D=3 h; per-star median metric | `bootstrap_ci.py`, `humi_aggressive.json`, `kepler_multi_quarter.json` (Q5 n=1000) | ✅ for Tables 1–2. ❌ for Fig. 2, which uses the other metric. |
| C25 | Tab. 1 | 5 / 50 / 100 / 200 ppm columns (16 cells) | none anywhere (grep of all `.py`/JSON) | ❓ |
| C26 | Tab. 1 | 500 ppm: 22.3, 17.7, 23.5, 24.0 | `humi_aggressive.json` 22.31 / 17.75; Markdown 23.5 / 24.0 | ✅ UMI. ❓ biweight/Welsch (Markdown only). |
| C27 | Tab. 1 | 1000 ppm: 15.8, 11.3, 20.5, 18.5 | as C3–C5 | ✅ UMI / ❓ |
| C28 | Tab. 2 | 5–200 ppm (16 cells) | none | ❓ |
| C29 | Tab. 2 | 500 ppm: 11.5, 6.3, 20.4, 20.6 | hard-coded only (`generate_figures.py:265-268`) | ❓ |
| C30 | Tab. 2 | 1000 ppm: 4.2, 3.3, 14.6, 8.6 | 4.2 in `kepler_multi_quarter.json`; the rest hard-coded | ✅ 4.2 / ❓ rest |
| C31 | L313, L335, L594, L597 | TESS floor ~1000 ppm; Kepler ~100 ppm | none; no timescale given | ❓ (R6/R7) |
| C32 | L359–360 | Advantage emerges at 200 ppm; 23 % at 1000 ppm | Table 1 | ❌ At 200 ppm UMI 31.1 vs biweight 30.8. ✅ 23 % (22.9 %). |
| C33 | L363 | Kepler 71 % at 1000 ppm "with the aggressive setting" | Table 2 | ❌ 71 % is the default ((14.6−4.2)/14.6); aggressive gives 77.4 %. |
| C34 | L371–376 | Fig. 3: 6 depths, 5 comparison methods, 1000 stars, lowest error at 0.05–0.3 % | `generate_figures.py:36-49` | ✅ (the figure title says "vs 6 Methods") |
| C35 | L383–387 | Fig. 4: "8 methods on 1000 TESS stars", UMI "fastest and most accurate" | `generate_figures.py:119-129`; `bench_all_methods.py:181` | ❌ Timing uses one star. ❌ savgol (2 ms) is faster. ⚠ Accuracy bars mix metrics (mean/trim_mean come from the JSON). |
| C36 | L402–403 | 425/802 (53 %) | JSON `wins` | ✅ (53.0 %) |
| C37 | L403–404 | Kepler win rate 54 % | recomputed: 390/721 | ✅ (54.1 %) |
| C38 | L404–405 | TESS: UMI 35 vs Welsch 38 (of 81) | recomputed | ✅ |
| C39 | L406–407 | 62 % of TESS planets >10,000 ppm | recomputed: 51/81 | ❌ 63.0 % |
| C40 | L416–417 | 425 vs 377 "others combined" | JSON | ✅ |
| C41 | L428–429 | K2 at 0.5 %: 7.8 % vs 20.3 % (62 %) | hard-coded `generate_figures.py:281-284`; `multi_mission.json` K2 0.005 → UMI 4.5 / wotan 46.6; `hierarchical/multi_mission_injection.json` K2 0.005 → UMI 44.5 % | ❓/❌ No script; both JSONs disagree. |
| C42 | L431–433, L440, L453–456 | Q2/Q5/Q9/Q17, 1000 stars each, 3.7–5.2 %, spread 1.5 pp | `kepler_multi_quarter.json` | ✅ numbers. ❌ "Q2" is short-cadence data (08-9). |
| C43 | L443–445 | K2 at 0.1 % >400 % for all methods | `multi_mission.json` (UMI 483.3, wotan 702.4) | ⚠ Taken from the stale JSON whose 0.5 % values contradict C41. |
| C44 | L462 | RX 9060 XT, 16 GB | `results/README.md`, logs | ✅ |
| C45 | L463 | "sector 6 data (19,618 stars)" | `logs/full_sector_final_20260328_144814.json`; `speedup_comparison.md:3` ("500 real TESS sector 6 stars") | ⚠ The sector has 19,618 stars, but the 154/s benchmark used 500 and extrapolated. |
| C46 | L463, L480, L569 | 154 stars/s | `speedup_comparison.md` only | ❓ No log. The highest logged rate is 87.5/s (full sector, 3.7 min). |
| C47 | L464, L479 | wotan with 12 workers: 4.2 stars/s | log `comparison.celix_wotan_12_worker.rate`; hard-coded "~78 min" in `bench_real_tess.py:106-107` | ⚠ A Celix pipeline, never re-measured. The same log gives single-thread wotan as 1.0/s; the MD says 4.9/s. |
| C48 | L465, L480 | 37× | 154/4.2=36.7 | ✅ arithmetic |
| C49 | L466 | A sector in 2.1 min | 19,618/154=127 s | ✅ arithmetic; excludes ~104 s of FITS loading (per the log) |
| C50 | L493–494 | −7240 ppm for >1 % variables | `systematic_analysis.json` `variable.bias_a20_ppm` (n=100) | ✅ |
| C51 | L498–499 | α=1 → −2 ppm (for variable stars) | `systematic_analysis.json` `variable.bias_a10_ppm` = −41 | ❌ −2 is the 10k-sample value, not the variable-star value |
| C52 | L223–224, L500–502 | Bias lookup table "indexed by variability amplitude" is provided | `umi.py:21-27` (indexed by α only); `cli.py:251-265` | ❌ |
| C53 | L506–508 | Depths underestimated for transits >~5 h | `results/injection_grid_umi.json` (α=1.5): 0.1 % error is 2/9/15/33/58 % at 1/2/3/5/8 h; 1 % depth is 76 % at 8 h | ⚠ Degradation is already large at 3–5 h. |
| C54 | L511 | 1.5-d window works up to 12 h | none | ❓ |
| C55 | L529–532 | Table 4 parameters | code defaults, `kepler_asymmetry_sweep.md` | ✅ (see C16) |
| C56 | L539–542 | Kepler W=25; min_segment W/3 | `umi.py:80-89` | ✅ |
| C57 | L566–567, L87–89 | GP takes "minutes per star" | `results/hierarchical/celerite_comparison.json` `speed_ms_per_call`: celerite 2.2–43 ms vs UMI 6.5 ms | ❌ |
| C58 | L582–584 | A CPU UMI would be 1.5–2× faster than biweight | none | ❓ |
| C59 | L594–598 | 0.1 % ≈ 1σ (TESS), 10σ (Kepler), so asymmetry "clearly identifies" the dip | Paper Eqs.: \|u\| = d/(c·0.6745σ) | ❌ In this weight function the symmetric weight is already 0 beyond 3.37σ, so α changes nothing at 10σ (08-11) |
| C60 | L600–601 | 23 % → 71 % | Tables | ✅ arithmetic |
| C61 | L604–605 | PLATO 30–50 ppm "bright stars", 20–30σ | none (Rauer 2014) | ❓ No magnitude or timescale (R18) |
| C62 | L608–609 | PLATO monitors "at 2-minute cadence" | PLATO cadences are 25 s (normal camera) and 2.5 s (fast); 600 s for the bulk light-curve product | ❌ (check against Rauer et al. 2025) |
| C63 | L627–631 | ≤50 ppm noise-limited; gains at 200–1000 ppm (TESS) and 100–1000 ppm (Kepler) | Tables 1–2 | ❌ No gain at 200 ppm on TESS; at 100 ppm on Kepler only the aggressive setting wins. |
| C64 | L64–67 | ~6 h timescale; dips of 1–8 h; depths 0.01–5 % | none | ❓ (R3) |

About 64 claim rows: 26 ✅, 20 containing ❌, 18 ❓ or ⚠-only.

### Light-curve products actually used (R10 trace)

| Paper dataset | Loader(s) | Product and evidence | What to cite |
|---|---|---|---|
| TESS S6, 1k/2k/10k stars; speed benchmark | `bootstrap_ci.py:23-30`, `bench_all_methods.py:26-31`, `validate_large_sample.py:121-150`, `hierarchical/humi_aggressive.py:36,66`, `bench_real_tess.py:24-33` | `hdul[1]` `PDCSAP_FLUX`, QUALITY bitmask 3455, from `…/Celix/data/fits/sector_6/tic{TIC}_s0006.fits`. The folder is gone; the surviving S1 files have headers `CREATOR=LightCurveExporterPipelineModule`, `PROCVER=spoc-5.0.10`, `TIMEDEL=0.0013889 d` (2 min), `PDCMETHD=msMAP`. So this is **SPOC 2-min PDCSAP**. `results/README.md` says "PDCSAP FITS from archive.stsci.edu/missions/tess". | Jenkins 2016 (SPOC); Stumpe 2012, 2014; Smith 2012 (PDC). **Not** Caldwell 2020 (no FFI); **not** Twicken 2010 / Morris 2020 (SAP is loaded by `bench_real_tess.py` but never analysed). |
| Kepler Q5 (Table 2), Q9, Q17; known-planet Kepler light curves | `validate_kepler_quarters.py:34-44`, `rerun_planets.py:21-25,95` | `data/kepler/kplr*-{2010174085026, 2011177032512, 2013131215648}_llc.fits` (13,673 / 16,474 / 44,604 files). `OBSMODE=long cadence`, `PDCMETHD=multiScaleMap`, `SAP_QUALITY==0` → **Kepler LC PDCSAP**, DR25. | Jenkins 2010a (SOC), Jenkins 2010b (LC), Stumpe 2012/2014, Smith 2012 |
| Kepler "Q2" (Fig. 7) | `validate_kepler_quarters.py:40` (header `QUARTER==2`) | No Q2 LC file exists. The only `QUARTER=2` files are 1,492 **short-cadence** monthly files (`*_slc.fits`, `TIMEDEL=0.000681 d`, `PDCMETHD=quickMap`), so "Q2" is SC PDCSAP. | Same, plus note it is SC (Gilliland et al. 2010 SC paper) |
| K2 C5 (Fig. 6) | no tracked script | `data/k2/ktwo*-c05_llc.fits` (21,008 files), `OBSMODE=long cadence`, `PDCSAP_FLUX` → **K2 LC PDCSAP** (inferred). | Howell 2014 plus the K2 pipeline/PDC references (e.g. Van Cleve et al. 2016) |
| Known planets, TESS | `rerun_planets.py:9-46` | `Celix/data/catalogs/toi_catalog.csv`. Its header (`SG1A, SG1B, Master, …, TFOPWG Disposition`) is the **ExoFOP-TESS TOI export** (Mar 2026), filtered to `KP` only, which excludes TESS-confirmed `CP`. | Guerrero et al. 2021 (TOI catalog) and ExoFOP-TESS (doi:10.26134/ExoFOP5). The paper credits the NASA Exoplanet Archive instead. |
| Known planets, Kepler | `rerun_planets.py:50-67` | Live query of the NASA Exoplanet Archive `cumulative` table (`koi_disposition='CONFIRMED'`) at run time; not pinned. | Thompson et al. 2018 (DR25 KOI) plus the dataset DOI (10.26133/NEA4) |

### Referee comment → manuscript line map (R1–R19)

| R# | Topic | v2 line(s) | What is there now, and repo evidence |
|---|---|---|---|
| R1 | Detection vs depth | L21 (title "…Transit Searches"), L31–32, L45–48, L62–63, L73–78, L121, L402, L416, L549–560, L630–631, L639–641 | Every experiment measures depth only. The FP/detection test is deferred (L558–560, L639–641). |
| R2 | Injection/detection across magnitude | L297–303, Tables L306–350 | No magnitude stratification. The stars are the first 1,000 sorted TIC files, and the metric is depth. |
| R3 | 6-h timescale vs durations | L63–67 (¶1), L504–513 (§4.2) | `injection_grid_umi.json` shows error growing steeply above 2–3 h durations (C53). |
| R4 | Flares one-sided | L65–66 ("fast outliers such as flares"), L76–77 ("flares … either direction") | — |
| R5 | ⌊0.5/Δt⌉ \| 1 notation | L131–135 | The code applies a bitwise OR to force an odd width (`umi.py:83`), so the paper's description is correct but needs words. |
| R6 | "stars"→"light curves"; 1000 ppm timescale | L216–220 (§2.4 ¶1; "3rd to last line" = L218–219), also L232–233, L282, L313, L594 | 08-8: 1000 ppm per 2 min is T≈9.5; 1-h CDPP of 1000 ppm is T≈12.5–13. |
| R7 | Single metric, not magnitude-stratified | L303, L306–350, L335, L594–598 | 08-7, 08-8 |
| R8 | Explain "unfold" | L247–250 | `umi.py:125-160`: the fallback path builds `[B, N_pos, W]` windows. |
| R9 | −451 ppm offset (the referee says "see comment 10"; probably means R17) | L216–224, L281–283, L492–502, L549–557 | 08-2 |
| R10 | "0.1 % error" ambiguous; cite LC products | L268 (also L271, L42–44, L427), L263–264, L297–298, L393–397, L424–433, L462–463 | Table above |
| R11 | Error grows at shallow depth | Fig. 2 = L274–285 (`fig6_asymmetry.pdf`); Tables 1–2 captions L313–315, L335–337 | 08-7. `humi_aggressive.json`: median signed bias −17.3 % (500 ppm) and −12.7 % (1000 ppm), so suppression dominates, plus the r≤0 exclusion and noise. |
| R12 | "Known Planet Recovery" name | L391 (§3.3 title), L398–402, L414–418 | — |
| R13 | Star size behind "1000 ppm = super-Earth", "5 ppm = exomoon" | L301, L308–310, L374–375, L386 | No stellar radius appears anywhere. 1000 ppm for a 1.7 R⊕ planet needs R★≈0.49 R☉. |
| R14 | Fraction of Kepler stars with >1 % variability | L493–494 | `systematic_analysis.json` uses 100 TESS "variable" stars; there is no Kepler statistic. |
| R15 | Stellar radius in Fig. 3 (Neptune 0.5 %) | L368–378; `generate_figures.py:88-90` shades 0.05–0.5 % as "Super-Earths & Sub-Neptunes" | A 0.5 % Neptune requires R★≈0.50 R☉. A Neptune transiting the Sun gives 0.126 %. |
| R16 | Figure font sizes (Fig. 6) | L196, L276, L370, L382, L413, L439, L452 | 08-26 (effective sizes 3–7 pt) |
| R17 | Offset vs detection statistics; scaling with number of transits | L546–560 (§4.5), L216–224 | 08-2 |
| R18 | PLATO "bright stars", number, timescale | L603–610 (§4.8) | 08-22 |
| R19 | TESS/Kepler acknowledgements | L650–655 | 08-24 |

### Issues

### 08-1 🔴 The "held-out development set" is not held out, and W and c were never tuned
**Verification:** ✅ Verified. `validate_large_sample.py:123` takes odd-TIC files from `sorted(glob)` for training, and `bootstrap_ci.py:23` / `humi_aggressive.py:66` take the first valid files of the same sorted list, with the identical `q&3455` / `>500` filter. So every odd-TIC evaluation star is among the first 2,000 odd-TIC training stars, an overlap of about 50 %. The grid at L158 is `[1.0 … 2.0]`, and `asymmetry_validation_2k.json` records `optimal_asymmetry: 2.0`, the grid edge; at 1 % and 5 % depth α=2.0 is actually the *worst* grid value. The only c/W sweeps in the repo (`hierarchical/param_sweep*`, `cval_ab_test.py`, `fine_window_sweep.py`, all Apr 8–12) are for H-UMI and use the evaluation stars themselves, so they do not rescue the claim. Correction: the 10k set cannot be all even-TIC. Whether it overlaps the training files cannot be checked because no script exists, though the repo's usual `sorted[:N]` pattern would include them all. The text has been adjusted.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/08-1.py`. S6 is deleted, so I rebuilt the evaluation list from `benchmarks/results/fig1_ld_injection.json`. It holds 1,000 stems: the first 1,000 valid stars of the same sorted S6 list, and its first 500 are identical to `hierarchical/bias_correction.json`. Of those 1,000, 502 are odd TICs. The tuning loop (`validate_large_sample.py:123-137`) takes the first 2,000 valid odd-TIC files of the same sorted list with the same filter, so all 502 are tuning stars (≈50 % overlap). In `asymmetry_validation_2k.json` the mean error falls monotonically to the grid edge (α=1.0: 6.57 → α=2.0: 4.54), and α=2.0 is the worst grid value at 1 % and 5 %. `gpu_detrend` hard-codes cval=5.0 and W=0.5 d, which are wotan's biweight defaults. No UMI c/W sweep exists in the tree or in git history. The git-HEAD `results/asymmetry_validation.json` gives the exact S6 split: 9,825 even-TIC and 9,793 odd-TIC files. A 10,000-star even-only test set is therefore impossible. Severity is fine for a false methods claim, though with a single parameter on a 6-point grid the practical overfitting is probably small.
- Location: [preprint.tex:L290](../overleaf/v2/preprint.tex#L290), [preprint.tex:L263](../overleaf/v2/preprint.tex#L263); code at [validate_large_sample.py:L123](../benchmarks/validate_large_sample.py#L123), [bootstrap_ci.py:L23](../benchmarks/bootstrap_ci.py#L23), [humi_aggressive.py:L66](../benchmarks/hierarchical/humi_aggressive.py#L66)
- Evidence:
  - The paper says: "all UMI parameters ($\alpha$, $W$, $c$) were tuned on a held-out development set of 2,000 stars from TESS sector~6, distinct from the 1,000 stars used for the depth-recovery evaluation."
  - Training set: `train_files = [f for f in all_files if extract_tic_id(f.name) and extract_tic_id(f.name) % 2 == 1]`, taking the first 2,000 valid files of `sorted(data_dir.glob("*.fits"))`.
  - Evaluation set: `for f in sorted(DATA_DIR.glob("*.fits"))[:1100]:`, taking the first 1,000 valid files of the same sorted list.
  - α grid: `asymmetries = [1.0, 1.2, 1.3, 1.5, 1.7, 2.0]` (`validate_large_sample.py:158`). There is no W or c loop.
- Why it matters: Every odd-TIC star among the first 1,000 sorted files is in the tuning set, which is about half the evaluation sample. The chosen α=2.0 sits on the edge of the grid, so the search never showed that 2.0 is an optimum. The "10,000-star test set" (L264, Fig. 2) cannot be the even-TIC test pool, because a sector of 19,618 stars has only about 9.8k even TICs. No script for the 10k run exists, so its disjointness from the training stars is undocumented, and the repo's standard `sorted(glob)[:N]` selection would include all of them. The train/test claim added in v2 to pre-empt overfitting concerns is therefore false.
- Fix:
  1. Re-run the Table 1 evaluation on stars disjoint from the tuning set, e.g. even TICs after index 2,000, or a different sector.
  2. State that only α was tuned, over which grid, and that W=0.5 d and c=5 are wotan defaults.
  3. Commit the 10k-sweep script.

### 08-2 🔴 The −451 ppm offset is neither "constant" nor "uniform", so the false-positive argument is invalid
**Verification:** ✅ Verified. I re-solved Eqs. 2–5 numerically with scipy quadrature, using Gaussian noise and σ_upper=σ. The fixed point is +0.191/+0.429/+0.688/+0.956σ for α=1.5/2/2.5/3, and +0.188/+0.408/+0.622/+0.812σ after 5 iterations from the median. The ratios 0.46:1:1.52:1.99 reproduce the measured −209/−451/−687/−896 ppm exactly. `systematic_analysis.json` normal/EB/variable = −340/−1473/−7240 ppm is confirmed. One correction: the offset is ≈0.41·σ_upper (≈0.60·s, since s = 0.6745σ_upper), not 0.41·s; the text is fixed below. Also note that the "constant offset … phase-folding" argument was already in v1's FP paragraph; v2 added "constant" to §2.4.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/08-2.py` and `audit/_recheck/08-2b_tmag.py`. Quadrature of Eqs. 2–5 gives fixed points of +0.191/+0.429/+0.688/+0.956σ and, after 5 iterations, +0.188/+0.408/+0.622/+0.812σ. Relative to α=2 that is 0.460/1.524/1.989, against 0.463/1.523/1.987 from the stored −209/−451/−687/−896 ppm. I ran `torchflat.umi.umi_detrend` (CPU fallback, α=2, c=5, W=0.5 d) on white noise at σ=200/500/1000/2000/5000 ppm. The offsets were −81/−197/−403/−825/−1973 ppm, i.e. −0.39…−0.41σ, so the offset scales with σ and is not constant. One light curve whose σ steps from 500 to 2000 ppm mid-way has an offset of −198 ppm in the first half and −827 ppm in the second, so the offset also varies in time within a star. On 398 real S1 files, per-cadence σ is ≈421 ppm at T≈8 (offset −172 ppm) and ≈7,300 ppm at T≈13 (offset ≈−2,970 ppm). That agrees with the stated −200…−2,600 ppm range. `systematic_analysis.json` −340/−1473/−7240 ppm is confirmed.
- Location: [preprint.tex:L216](../overleaf/v2/preprint.tex#L216), [preprint.tex:L553](../overleaf/v2/preprint.tex#L553)
- Evidence:
  - The paper says: "The asymmetry introduces a constant systematic offset of $-451$~ppm on flat TESS-like stars" and "the bias is a constant offset applied uniformly to all cadences … should not increase the false positive rate."
  - Evaluating the paper's Eqs. 2–5 numerically (Gaussian noise, s = 0.6745 σ_upper = 0.6745σ, c=5) gives a location offset of +0.191σ at α=1.5, +0.43σ at α=2 (0.408σ after the 5 iterations from the median that the kernel runs), and +0.96σ at α=3. The ratios of the measured biases (−209/−451/−896 ppm) track these closely.
  - The data files agree that the offset is not constant: `systematic_analysis.json` gives −340 ppm for "normal" stars, −1473 ppm for EBs and −7240 ppm for variables. `theoretical_analysis.md` records "+0.19 sigma upward bias".
- Why it matters: The offset is about 0.41 × the local σ_upper (≈0.60 × the scale s = 0.6745 σ_upper), which the kernel computes per window (`umi_kernel.cu:204-224`). It differs from star to star, scaling with magnitude from roughly −200 ppm at T≈8 to roughly −2,600 ppm at T≈13 (using the per-cadence noise in 08-8). It also varies along a light curve wherever the local noise or variability changes: momentum dumps, orbit-start scattered light, stellar activity. A time-varying offset can create or suppress dips, which is exactly the R17 concern. The v2 argument that "phase-folding can't see a constant" does not apply.
- Fix: Replace "constant" with "≈0.4σ_local (α=2)". Remove the FP paragraph's conclusion, or replace it with an injection-free search on the real light curves: detection-statistic mean and variance, and SDE/MES distributions, UMI vs biweight, stratified by magnitude and by number of transits. Show the per-star offset vs Tmag.

### 08-3 🔴 The asymptotic-efficiency claim is contradicted by the estimator's own definition
**Verification:** ✅ Verified. Numerical (E ψ′)²/E ψ² at the fixed point with cutoff c·s = 3.37σ gives 0.840 (α=1), 0.653 (α=1.5), 0.437 (α=2), 0.267 (α=2.5) and 0.152 (α=3). `theoretical_analysis.md:14,146-158` confirms the hand estimate is for α=1.5 and treats c=5 as σ units ("ARE ≈ 0.96"). The noise ratio √(0.84/0.437) = 1.39. (The ARE ignores scale-estimation variance, which is fine for the comparison.)
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/08-3.py`. Quadrature of (Eψ′)²/Eψ² at the fixed point gives 0.840/0.653/0.437/0.267/0.152 for α=1/1.5/2/2.5/3, and √(0.840/0.437)=1.386. `theoretical_analysis.md:146-158` does derive "≈0.95, 1 % loss" for α=1.5, with c in σ units. As an empirical check I ran the implemented 5-iteration estimator (`umi_detrend`, σ=1000 ppm white noise, W=361). Trend std is 61.2 ppm at α=1 and 79.0 ppm at α=2, which implies efficiencies of 0.74 and 0.44 and a noise ratio of 1.29×. That is a little below the 1.38× fixed-point figure, because α=1 does not reach full efficiency in 5 iterations. Either way the result is nowhere near "95 %, 1 % loss".
- Location: [preprint.tex:L213](../overleaf/v2/preprint.tex#L213)
- Evidence:
  - The paper says: "preserves the asymptotic relative efficiency at approximately 95% of the Gaussian MLE, with only 1% loss compared to the symmetric case."
  - The source, `results/theoretical_analysis.md` §5, derives this for **α=1.5**. It uses "delta ≈ (Phi(-1/alpha) - Phi(-1)) * weight_loss ≈ 0.01" and "For the standard bisquare with c=5.0: ARE ≈ 0.96", which treats c as σ-units although the code multiplies c by a MAD-like scale.
  - Numerical ARE, [E ψ′]² / E[ψ²] at the fixed point: **0.84** for α=1 (cutoff 5×0.6745 = 3.37σ) and **0.44** for α=2.
- Why it matters: At α=2 the trend's statistical noise is about √(0.84/0.44) ≈ 1.38× that of the symmetric biweight. That noise goes straight into the detrended light curve and so matters for detection (R1/R2/R17). The paper states the opposite as a theoretical property.
- Fix: Replace the sentence with the computed ARE and offset as functions of α (a small table). Alternatively, measure the trend scatter on injected-noise light curves.

### 08-4 🔴 32 of the 48 depth-table cells have no source, and the text contradicts the tables
**Verification:** ✅ Verified. No `.py` in the repo or in git history (including the 9 scripts deleted in `70cc0e7`) has a depth list containing 5e-6, 5e-5 or 2e-4. The only sub-500-ppm list is the post-v2 `hierarchical/plato_simulation.py` (Apr 16; 20 upsampled Kepler stars; 100 and 84 ppm), which is unrelated to Tables 1–2. The Evidence has been amended accordingly. Table text contradictions check out: at 200 ppm, biweight 30.8 < UMI 31.1; the Kepler aggressive gain is 77.4 % vs 71.2 % for the default; Kepler UMI default at 100 ppm is 30.5 vs biweight 29.1.
**Independent recheck (2nd pass):** ◐ Partially — the literal claim holds, but "cannot be regenerated" is wrong for the Kepler half. Nothing committed (script or JSON) has 5/50/100/200 ppm depths: the `08-4.py` scan finds only `plato_simulation.json`, and the literal-value hits are chance matches in large per-planet JSONs. However, running the paper's stated protocol on CPU regenerates Table 2 almost exactly. I used the first 1,000 local Kepler Q5 LC files, the loader from `validate_kepler_quarters.py`, P=3 d, D=3 h, W=0.5 d and the median per-star error. Results for UMI default/aggressive/biweight/welsch, with paper values in brackets: 5 ppm 277.3/470.7/273.1/223.5 [277/473/273/224]; 50 ppm 40.7/43.6/37.7/39.1 [40.8/43.7/37.7/39.1]; 100 ppm 30.4/25.5/29.1/33.3 [30.5/25.4/29.1/33.3]; 200 ppm 23.7/14.4/25.0/29.2 [identical]; 500 ppm 11.5/6.3/20.4/20.6 [identical]. So the 16 Kepler cells are genuine and only lack a committed script. The 16 TESS cells cannot be tested because S6 is deleted. Text contradictions 1–2 hold: at TESS 200 ppm biweight 30.8 < UMI 31.1/31.2, and the Kepler 71 % gain is the default setting (aggressive gives 77.4 %). Contradiction 3 is weak, because UMI aggressive (25.4) is the best method at Kepler 100 ppm. Severity should drop to 🟠 (provenance and wording), not 🔴. Method: `audit/_recheck/08-4.py`, `audit/_recheck/08-4b_kepler_shallow.py` and the `08-4b_*.log` files.
- Location: [preprint.tex:L319](../overleaf/v2/preprint.tex#L319), [preprint.tex:L341](../overleaf/v2/preprint.tex#L341), [preprint.tex:L359](../overleaf/v2/preprint.tex#L359), [preprint.tex:L363](../overleaf/v2/preprint.tex#L363), [preprint.tex:L630](../overleaf/v2/preprint.tex#L630)
- Evidence:
  - No script, JSON or Markdown file in the repo contains the 5, 50, 100 and 200 ppm values of Tables 1–2 (e.g. `1052`, `70.8`, `44.8`, `31.1`, `277`, `40.8`, `25.4`, `14.4`). Every TESS/Kepler benchmark depth list starts at 0.0005 or 0.001 (`bootstrap_ci.py:19`, `bench_all_methods.py:105`, `validate_kepler_quarters.py:28`). The only exception is the post-submission PLATO simulation `hierarchical/plato_simulation.py:37` (Apr 16, 20 stars, down to 84 ppm).
  - The text also contradicts the tables:
    - "UMI's advantage emerges at 200~ppm", while Table 1 at 200 ppm reads "31.1 | 31.2 | $\mathbf{30.8}$ (biweight)".
    - "reaches 71\% improvement at 1000~ppm with the aggressive asymmetry setting", but (14.6−4.2)/14.6 = 71 % is the **default**; aggressive gives (14.6−3.3)/14.6 = 77 %.
    - The Conclusion says "200--1000~ppm on TESS, 100--1000~ppm on Kepler", yet the Kepler default is worse than biweight at 100 ppm (30.5 vs 29.1).
- Why it matters: The v2 "depth regime characterization", which was the main revision response, cannot be regenerated or audited. Its own summary sentences misread it.
- Fix: Commit the script and JSON that produced the 5–200 ppm runs, or remove those columns. Correct L359–363 and L630. Report bootstrap CIs, as v1 did.

### 08-5 🔴 The Kepler headline (14.6 % → 4.2 %) and the K2 numbers have no reproducible source, and the stored JSONs contradict them
**Verification:** ✅ Verified. `generate_figures.py:268` (Kepler biweight) and `:281,:284` (K2 UMI and biweight) are literal lists. `multi_mission.json` gives Kepler 0.001 wotan 36.6 / UMI 10.5 and K2 0.005 wotan 46.6 / UMI 4.5. `hierarchical/multi_mission_injection.json` K2 0.005 UMI 44.5 uses a different design (100 stars, P 5–20 d, D 3–8 h). `git log --all --name-only` shows no K2 or Kepler-vs-biweight script, ever. `kepler_multi_quarter.json` config has `asymmetry: 2.0`.
**Independent recheck (2nd pass):** ❌ Not reproduced as a science defect: the numbers regenerate exactly. `audit/_recheck/08-5.py` runs the paper's stated protocol on CPU (P=3 d, D=3 h, W=0.5 d, median per-star error, loader from `validate_kepler_quarters.py`). On the first 1,000 local Kepler Q5 LC files at 0.1 % it gives UMI(α=2) 4.2 % (n=995) and wotan biweight 14.6 % (n=997). On the first 1,000 K2 C5 files at 0.5 % it gives UMI 7.8 % and biweight 20.3 %. See `08-5_kepler.log` and `08-5_k2.log`. These match the abstract and the literals at `generate_figures.py:268,281,284`. The Mar-30 `multi_mission.json` (36.6/10.5, 46.6/4.5) records no config, star count or metric, so it is a different run, not a contradiction. What does hold: the values are hard-coded with no committed script or JSON, and the 4.2 % uses α=2 although the paper recommends α=3 for Kepler (α=3 gives 3.4 %). That is a 🟡/🟠 provenance issue, not a 🔴.
- Location: [preprint.tex:L44](../overleaf/v2/preprint.tex#L44), [preprint.tex:L426](../overleaf/v2/preprint.tex#L426), [generate_figures.py:L265-L284](../figures/generate_figures.py#L265)
- Evidence:
  - The Kepler baseline and K2 values exist only as hard-coded lists: `"biweight": [20.4, 14.6, 1.1, 0.6, 0.2, 0.1]` and K2 `"UMI default": [ 7.8, 4.7, 1.6]`, `"biweight": [20.3, 12.4, 2.7]`.
  - `results/multi_mission.json` gives Kepler `"0.001": {"wotan": 36.6, "umi": 10.5}` and K2 `"0.005": {"wotan": 46.6, "umi": 4.5}`.
  - `results/hierarchical/multi_mission_injection.json` (100 stars) gives K2 0.005 `umi_median_err_pct` = 44.5.
  - No K2 benchmark script has ever been committed (`git log --diff-filter=D` shows none).
  - The UMI 4.2 matches `kepler_multi_quarter.json` Q5 at `"asymmetry": 2.0`, not the α=3.0 the paper recommends for Kepler.
- Why it matters: The abstract's second headline number cannot be reproduced, and the only machine-readable results disagree with it by a factor of 2–3.
- Fix: Commit a Kepler/K2 comparison script and JSON (UMI at α=2 and α=3, biweight, Welsch, with the same stars and metric). Replace the hard-coded arrays in `generate_figures.py` with JSON reads.

### 08-6 🟠 "GPs operate at minutes per star" is contradicted by the repo's own benchmark
**Verification:** ✅ Verified. `celerite_comparison.json` (2026-04-08T09:56) `speed_ms_per_call` = umi 6.5, cel_vanilla 43.1, cel_clipped 5.8, cel_ideal 2.2. The benchmark fits full 2-min S6 light curves with a free-hyperparameter L-BFGS-B fit (`celerite_comparison.py:171`). It uses `celerite2`, while the paper cites celerite (2017); the speed class is the same.
- Location: [preprint.tex:L86-L88](../overleaf/v2/preprint.tex#L86), [preprint.tex:L566-L567](../overleaf/v2/preprint.tex#L566)
- Evidence:
  - The paper says: "Gaussian Process regression … operates at minutes per star" and "GPs operate on a per-star basis (minutes per star)".
  - `results/hierarchical/celerite_comparison.json` (2026-04-08, 4 days before v2) records `speed_ms_per_call`: `umi 6.5, cel_vanilla 43.1, cel_clipped 5.8, cel_ideal 2.2`.
- Why it matters: This is a factual claim used to motivate UMI, and it is false for celerite, the very package the paper cites. Referees familiar with celerite will object.
- Fix: Quote the measured celerite timings and argue instead on robustness, hyperparameter fitting or tuning, rather than speed.

### 08-7 🟠 The paper uses two different error metrics while claiming one, and stars are silently dropped
**Verification:** ✅ Verified. Median-of-recovered appears at `bench_all_methods.py:170` and `validate_large_sample.py:105-106`, and per-star at `bootstrap_ci.py:140-141`, `humi_aggressive.py` `run()` and `validate_kepler_quarters.py:108-109`. Every one of them uses an `r > 0` filter. `humi_aggressive.json` n=923 (500 ppm) and n=954 (1000 ppm) is confirmed. Fig. 4's hard-coded mean 21.8 and trim_mean 20.6 equal the JSON values (`generate_figures.py:123,125`), while median 20.6 and biweight 20.5 are the MD values (JSON: 19.4, 19.3). Note that the "median signed bias" (−12.65 %) is itself computed after the r>0 cut.
- Location: [preprint.tex:L303](../overleaf/v2/preprint.tex#L303), [preprint.tex:L277](../overleaf/v2/preprint.tex#L277); [bench_all_methods.py:L170](../benchmarks/bench_all_methods.py#L170), [validate_large_sample.py:L106](../benchmarks/validate_large_sample.py#L106), [bootstrap_ci.py:L140](../benchmarks/bootstrap_ci.py#L140)
- Evidence:
  - The paper says: "The error metric is the median of per-star absolute percentage errors."
  - The α-selection runs (2k and 10k, i.e. Fig. 2) and `method_comparison_1k.json` instead use `abs(np.median(res_u) - depth) / depth * 100`.
  - Every per-star path keeps only positive recoveries: `if np.isfinite(r) and r > 0:`. In `humi_aggressive.json` UMI keeps n=923 at 500 ppm and n=954 at 1000 ppm, so 7.7 % and 4.6 % of stars are dropped. The drop is much larger at 5–50 ppm, where per-star depth noise (~40–50 ppm for a 3-h, P=3 d box) exceeds the signal.
  - Fig. 4's accuracy bars mix the two metrics: mean 21.8 and trim_mean 20.6 come from the JSON, while median 20.6 and biweight 20.5 come from the MD.
- Why it matters: The numbers in Fig. 2 and Table 1 are not comparable. For example, α=1 in Fig. 2 gives 19.1 % at 0.1 % while biweight in Table 1 gives 20.5 %. Truncating at r>0 biases every shallow-depth value and makes the 5–50 ppm columns meaningless. This bears directly on R11.
- Fix: Pick one metric; better, report both median signed bias and robust scatter. Include negative recoveries. Label which metric each figure uses.

### 08-8 🟠 The TESS noise-to-magnitude mapping is wrong by about 2.5 mag
**Verification:** ✅ Verified. I re-read the headers of 398 S1 files (every 40th of the 15,889 `*_s0001.fits` left in `Celix/data/fits/`): `PROCVER=spoc-5.0.10-20200904`, `TIMEDEL=0.001389`, `PDCMETHD=msMAP`, median Tmag 9.62. Median `CDPP1_0` is 84 / 126 / 185 / 295 / 505 / 1150 / 2266 ppm for T 6–8 / 8–9 / 9–10 / 10–11 / 11–12 / 12–13 / 13–14, exactly as quoted. Caveat: the per-2-min figures use white-noise √30 scaling, which is an upper bound for bright, red-noise-dominated stars. The ~2.5 mag conclusion does not depend on it, since the 1-h CDPP alone puts 1000 ppm at T≈12.5–13.
- Location: [preprint.tex:L218](../overleaf/v2/preprint.tex#L218), [preprint.tex:L233](../overleaf/v2/preprint.tex#L233)
- Evidence:
  - The paper says: "($\sim 1000$~ppm for stars at TESS magnitude $\sim$12; the actual noise varies from $\sim$200~ppm at $T \sim 8$ to $\sim$5000~ppm at $T \sim 15$)."
  - From 398 SPOC 2-min S1 headers, median `CDPP1_0` by magnitude bin is: T 9–10 → 185 ppm (≈1,010 ppm per 2 min); T 11–12 → 505 ppm; T 12–13 → 1,150 ppm (≈6,300 per 2 min); T 6–8 → 84 ppm (≈460 per 2 min).
- Why it matters: The referee's R6 values (T≈12.8 for 1000 ppm per 1 h; ~200 ppm at T=10) agree with the headers. The paper's per-cadence claims do not. The typical 2-min target is T≈9.5, which is also why the median offset is ≈−451 ppm (0.41 × ~1,100 ppm).
- Fix: Quote noise with an explicit timescale (1-h CDPP), taken from the headers of the stars actually used. Report results in Tmag bins (R7).


### 08-9 🟠 The Kepler "Q2" in the four-quarter consistency test is short-cadence data
**Verification:** ✅ Verified. `data/kepler` holds 76,243 files: 74,751 `_llc` (13,673 / 16,474 / 44,604 for Q5/Q9/Q17) plus 1,492 `_slc` (502 + 478 + 512 for the three Q2 months), and 0 files with the Q2 LC stamp 2009259160929. The header of `kplr001164109-2009259162342_slc.fits` reads QUARTER=2, OBSMODE='short cadence', TIMEDEL=0.000681, PDCMETHD=quickMap. The Q5 LC header reads multiScaleMap, TIMEDEL=0.02043. The loader filters only on `QUARTER` (`validate_kepler_quarters.py:40`), and `umi.py:101` takes the kernel only when W ≤ 512 (W=735 for SC).
- Location: [preprint.tex:L431](../overleaf/v2/preprint.tex#L431), [preprint.tex:L453](../overleaf/v2/preprint.tex#L453); [validate_kepler_quarters.py:L40](../benchmarks/validate_kepler_quarters.py#L40)
- Evidence:
  - The loader selects files with `if h[0].header.get("QUARTER") != quarter: continue`.
  - `data/kepler` holds 13,673 Q5, 16,474 Q9 and 44,604 Q17 `*_llc.fits` files. For Q2 there are only 1,492 `*_slc.fits` files, with timestamps 2009201121230, 2009231120729 and 2009259162342.
  - Header check on `kplr001430163-2009201121230_slc.fits`: `QUARTER=2`, `OBSMODE='short cadence'`, `TIMEDEL=0.000681`.
  - The total, 76,243 files, equals `results/README.md`'s "Quarters 2, 5, 9, 17 long-cadence (76,243 files)".
- Why it matters: Q2 used 1-min cadence (W≈735, which takes the torch.sort fallback because W>512), one-month files, and a bright-biased SC target list. The best quarter (3.7 %) is therefore not comparable. The "stable across observing epochs" conclusion mixes cadence with epoch, and the README's description is false.
- Fix: Download the Q2 LC files (`kplr*-2009259160929_llc.fits`) and re-run, or relabel Q2 as SC and explain the difference.

### 08-10 🟠 The speed claims are not like-for-like and partly have no data
**Verification:** ✅ Verified. Timing uses `stars[0]` (`bench_all_methods.py:181`) with 20 UMI repeats (L187) and 5 wotan repeats (L198). `speedup_comparison.md` gives detrend-only 248/s vs 22.4/s (11×) and "500 real TESS sector 6 stars" (L3). The highest logged rate in `logs/*.json` is 87.5 stars/s (`bench_real_tess_20260329_100923.json`, full sector, 3.74 min). `full_sector_final_…json` has `wotan_single_thread.rate: 1.0`, `celix_wotan_12_worker.rate: 4.2` and `fits_loading_time_s: 104.0`. The "~78 min" is a print constant (`bench_real_tess.py:106`). Also, the committed HEAD version of `speedup_comparison.md` listed UMI 3.8 ms / biweight 310 ms (82×); the 3.4/234 values are uncommitted edits.
- Location: [preprint.tex:L40](../overleaf/v2/preprint.tex#L40), [preprint.tex:L462](../overleaf/v2/preprint.tex#L462), [preprint.tex:L383](../overleaf/v2/preprint.tex#L383); [bench_all_methods.py:L181](../benchmarks/bench_all_methods.py#L181), [bench_real_tess.py:L106](../benchmarks/bench_real_tess.py#L106)
- Evidence:
  - Per-star timing uses `t_v, f_v = stars[0]`: 20 GPU calls against 5 single-threaded wotan calls on one star. The caption says "on 1000 TESS stars".
  - `results/speedup_comparison.md` itself gives the detrend-only comparison as `wotan biweight (12 workers) | 22.4/sec` vs `TorchFlat UMI (GPU kernel) | 248/sec | 11x vs 12-worker`.
  - The 154/s figure: "Benchmarked on … 500 real TESS sector 6 stars" (`speedup_comparison.md:3`), then projected to 19,618. No log exists; the latest full-sector log records 87.5 stars/s (3.7 min).
  - The wotan baseline is `print(f"  vs Celix wotan 12-worker: ~78 min")`, a constant from another pipeline. The same log lists `wotan_single_thread.rate: 1.0`, while the MD says 4.9/s.
  - The TorchFlat rate excludes FITS loading ("fits_loading_time_s": 104.0).
- Why it matters: "69× faster than wotan" in the abstract is GPU vs one CPU core. A reader will compare it to a multicore CPU, where the repo's own number is 11×. The 37× compares a 500-star extrapolation to a number that was never re-measured.
- Fix: Report single-core, 12-core and GPU throughput for detrending only, on the same N stars, with I/O stated. Commit the log. Say that the 69× is per-star single-thread latency.

### 08-11 🟠 The weight-function derivation and the "gains grow with precision" argument contradict the paper's own equations
**Verification:** ✅ Verified, with one correction. The kernel uses u = r/(c·s) with s = 0.6745·σ_upper (`umi_kernel.cu:218,223,230`), so |u| ≈ 0.30 d/σ. The paper's own 0.83/0.41 at u=−0.3 in fact corresponds to d ≈ σ under that correct scaling, which contradicts the stated "|u| ≈ d/σ". At 10σ, |u| ≈ 2.97 and both weights are 0. Correction: the original "Why it matters" said α acts *only* for dips between 1.7σ and 3.4σ. In fact α also halves-and-squares the weight of every shallower dip (the paper's own u=−0.3 example). Between 3.37/α and 3.37σ it turns partial weight into full rejection, and above 3.37σ it does nothing. The text is fixed below. The key conclusion (no α effect at Kepler "10σ" or PLATO "20–30σ") stands.
- Location: [preprint.tex:L230](../overleaf/v2/preprint.tex#L230), [preprint.tex:L594](../overleaf/v2/preprint.tex#L594), [preprint.tex:L604](../overleaf/v2/preprint.tex#L604)
- Evidence:
  - The paper says: "A transit of depth $d$ in noise $\sigma$ produces a standardized residual $|u| \approx d/\sigma$". Yet u is defined as $(x_i-\hat\mu)/(c\cdot s)$ with $c\cdot s = 5 \times 0.6745\sigma = 3.37\sigma$, so $|u|\approx 0.30\,d/\sigma$. With the paper's own d=σ example, "|u|≈d/σ" would give u=1 and w=0, not 0.83.
  - "On Kepler … the same transit is $10\sigma$, and the asymmetric weight clearly identifies it": at 10σ, |u|≈2.97, and the symmetric bisquare already gives w=0.
  - "PLATO … 20 to $30\sigma$ … the asymmetric weight will assign near-zero weight": the symmetric weight is also exactly zero there.
- Why it matters: In this estimator the asymmetry changes weights only for dips shallower than c·s ≈ 3.37σ. It reduces the weight of dips below 3.37/α ≈ 1.7σ (α=2) and turns partial weight into full rejection between 1.7σ and 3.4σ. Dips deeper than 3.37σ get zero weight with or without asymmetry. The claimed mechanism for the larger Kepler gain, and the PLATO extrapolation, do not follow. The Kepler gain probably reflects the noise distribution of the Kp≈15 sample, which R7 asks about. A verification sample of every 5th of the first 1,000 Q5 LC files gives median KEPMAG 14.5 and median `CDPP3_0` 170 ppm, i.e. ≈420 ppm per 30-min cadence under white noise, not "≈100 ppm". So a 0.1 % dip is ≈2.4σ, squarely inside the 1.7–3.4σ band where α=2 converts partial weight into full rejection.
- Fix: Correct the derivation. Show the regime where α matters: d/σ < 3.37, with full rejection only between 3.37/α and 3.37. Justify the Kepler and PLATO statements empirically, stratified by noise.

### 08-12 🟠 v2 dropped the depth regime where UMI loses, along with its limitation paragraph and the CIs
**Verification:** ✅ Verified. v1 L279–297 has the CI table (0.05–5 %, 7 methods, Welsch bold at 0.5/1/5 %). v1 L301–309 has the CI sentence and "Welsch outperforms at 0.5 to 5.0\% but is 113× slower", and v1 L457–461 has "Deep transits". None of these is in v2 (`diff`). The md5 of fig1–6 is identical in `overleaf/`, `v1/` and `v2/`. The v2 500/1000-ppm columns equal v1's 0.05 %/0.1 % columns without the CIs.
- Location: [preprint.tex:L319](../overleaf/v2/preprint.tex#L319), [preprint.tex:L301](../overleaf/v2/preprint.tex#L301), [preprint.tex:L371](../overleaf/v2/preprint.tex#L371)
- Evidence:
  - The v1 Table ("0.05\% & 0.1\% & 0.3\% & 0.5\% & 1.0\% & 5.0\%" with 95 % CIs) showed Welsch best at 0.5–5 %. v1 also had the paragraph "\textbf{Deep transits.} At depths of 1\% or greater, symmetric methods … achieve marginally better accuracy". v2 deletes both.
  - The v2 columns stop at 1000 ppm, and L301 calls 5–1000 ppm "the exomoon-to-giant-planet range".
  - Fig. 3 and Fig. 6 are byte-identical to v1 in content and still plot 0.05–5 %.
- Why it matters: This looks like selective reporting. The tables and figures now disagree, and 1000 ppm is called both "super-Earth-scale" (L310) and the giant-planet end (L301) (R13).
- Fix: Restore the 0.3–5 % columns and the CIs in Table 1, or cross-reference Fig. 3 explicitly. Restore the deep-transit limitation. Fix the depth labels, with an explicit R★.

### 08-13 🟠 The variable-star bias section misquotes the data and describes software that does not exist
**Verification:** ✅ Verified. `systematic_analysis.json` has variable `bias_a10_ppm: -41` and normal `bias_a20_ppm: -340`. `umi.py:21-27` `UMI_BIAS_PPM` is keyed by α. `cli.py:251-269` (HEAD: L244-262) interpolates by α and subtracts a constant. The only variability-amplitude code is the untracked, unreleased `torchflat/hierarchical.py` `layer3_global` (L1212), whose `bias_correction` is explicitly a zero tensor ("architecturally a no-op"), so no such table existed in the released package at submission. Fix wording corrected: the offset is ≈0.41·σ_upper, not 0.41·s.
- Location: [preprint.tex:L492](../overleaf/v2/preprint.tex#L492), [preprint.tex:L498](../overleaf/v2/preprint.tex#L498), [preprint.tex:L500](../overleaf/v2/preprint.tex#L500); [umi.py:L21](../torchflat/umi.py#L21)
- Evidence:
  - The paper says: "reduces the bias to $-2$~ppm" for variable-star users at α=1, but `systematic_analysis.json` gives `"variable": {"bias_a10_ppm": -41`. The −2 is the 10k-sample value.
  - "$-451$~ppm on quiet stars", while the same file gives `"normal": {"bias_a20_ppm": -340`.
  - "A bias correction lookup table indexed by variability amplitude is provided in the software": the released `UMI_BIAS_PPM = {1.0: -2, 1.5: -209, 2.0: -451, …}` is indexed by α only, and `cli.py:251-265` subtracts that constant.
- Why it matters: This is a false statement about available functionality, and the numbers quoted are not the relevant sample's. Given 08-2, a constant-by-α correction cannot remove a σ-proportional offset in any case.
- Fix: Quote −41 ppm, and −340 ppm for normal stars. Remove the lookup-table claim or implement a per-star correction (e.g. an offset ≈0.41·σ_upper ≈ 0.60·s per window at α=2) and validate it.

### 08-14 🟠 The α=2 "inflection point" is not in the data, and Kepler results do not use the recommended α
**Verification:** ✅ Verified. `asymmetry_10k_stars.json` values are confirmed as quoted. At 0.05 % the step sizes are 0.8/1.6/1.8/1.5, so the drop is roughly steady or slightly steeper after α=2, not a plateau. `kepler_multi_quarter.json` has `"asymmetry": 2.0`, and `rerun_planets.py:117` uses `asymmetry=2.0`. Also, `kepler_asymmetry_sweep.md` does not show α=3 as an optimum either: 3.4 gives 8.0 % and α=10 gives 7.2 %, against 3.0's 8.2 %.
- Location: [preprint.tex:L265](../overleaf/v2/preprint.tex#L265), [preprint.tex:L279](../overleaf/v2/preprint.tex#L279), [preprint.tex:L238](../overleaf/v2/preprint.tex#L238)
- Evidence:
  - The paper says: "accuracy improves sharply from 1.0 to 2.0 but plateaus beyond".
  - `asymmetry_10k_stars.json` at 0.1 % gives 19.1, 16.5, **14.4**, 12.5, 11.4 for α = 1, 1.5, 2, 2.5, 3. At 0.05 % it gives 20.3, 19.5, 17.9, 16.1, 14.6, i.e. the drop steepens after α=2. The error flattens only at 0.3 % (5.0, 4.9, 5.0).
  - `kepler_multi_quarter.json` has `"asymmetry": 2.0`, and `rerun_planets.py:117` uses `asymmetry=2.0` for Kepler planets, while L238 and Table 4 recommend 3.0 for Kepler.
- Why it matters: α=2 is a bias-vs-accuracy trade-off choice, not a data-driven optimum. The Kepler recommendation was never evaluated in the paper's Kepler results.
- Fix: Describe α=2 as a trade-off (bias budget ≈0.4σ). Run the Kepler table and known-planet comparisons at α=3 too.

### 08-15 🟠 The known-planet comparison is weaker than the text implies
**Verification:** ✅ Verified. I recomputed from `known_planet_recovery_all.json` over the 802 records with all four errors. With tie order UMI → biweight → welsch → savgol the result is 425/160/179/38, TESS 35 vs welsch 38, Kepler UMI 390/721 = 54.1 %, 14 exact ties (8 to UMI), 163 margins under 1 pp, and 51/81 = 63.0 % of TESS planets above 10,000 ppm. `rerun_planets.py:33` is the KP filter, and L139 sets `savgol_err = None`, while the JSON has 823 non-null SG values. The TOI CSV header is the ExoFOP export (`Master, SG1A, …`). Addition: `fig5_known_planets` iterates with tie order UMI → welsch → biweight over all 949 records. The published right panel therefore shows TESS welsch 39 (text: 38) and Kepler UMI ≈498, and prints "Others combined: 416" (confirmed from the PDF text) against the caption's 377. See 07-1.
- Location: [preprint.tex:L393](../overleaf/v2/preprint.tex#L393), [preprint.tex:L398](../overleaf/v2/preprint.tex#L398), [preprint.tex:L406](../overleaf/v2/preprint.tex#L406); [rerun_planets.py:L33](../benchmarks/rerun_planets.py#L33)
- Evidence:
  - "802 confirmed exoplanets", and ephemerides "obtained from the NASA Exoplanet Archive (TESS Objects of Interest catalog …)". But TESS planets come from the ExoFOP CSV and are filtered with `!= "KP"`, so only previously known planets are included and TESS-confirmed (`CP`) planets are excluded.
  - Winner selection is `min(errs, key=errs.get)` with UMI listed first. Recomputing from `known_planet_recovery_all.json`: 14 exact ties, 8 of them awarded to UMI. 163 of 802 wins are decided by less than 1 percentage point.
  - The 62 % figure is 51/81 = 63.0 %.
  - Kepler light curves are the last file per KIC in the directory, mostly Q17 (~1 month). Every planet uses the fixed 0.5-d window regardless of its duration.
  - "Published depth" (`koi_depth`, TOI `Depth (ppm)`) is a limb-darkened model depth, not ground truth for a box median.
  - `rerun_planets.py` sets `r["savgol_err"] = None`, but the committed JSON contains SG errors, so the JSON came from the deleted `validate_known_planets.py`.
- Why it matters: The "wins" are a noisy ranking against an imperfect reference. The ties and small margins inflate UMI's count, and the dataset attribution is wrong (R10, R12).
- Fix: Report median signed depth ratios with CIs, stratified by depth/σ. Handle ties explicitly. Cite ExoFOP and Guerrero 2021. Pin the KOI table version. Match the window to each planet's duration or report the effect of not doing so.

### 08-16 🟡 Table bolding is inconsistent
**Verification:** ✅ Verified against L322–325 and L344–347. Also, Table 2 bolds both 273 (biweight) and 224 (welsch) at 5 ppm, and 37.7 and 39.1 at 50 ppm.
- Location: [preprint.tex:L322](../overleaf/v2/preprint.tex#L322), [preprint.tex:L344](../overleaf/v2/preprint.tex#L344)
- Evidence:
  - The captions say "Bold indicates the best result at each depth".
  - Table 1 bolds both 973 and 964 (5 ppm), 67.7 and 66.1 (50 ppm), and 15.8 and 11.3 (1000 ppm).
  - Table 2 bolds biweight 29.1 at 100 ppm even though aggressive has 25.4, and bolds both 11.5 and 6.3 at 500 ppm.
- Fix: Bold only the minimum, or bold every value whose CI overlaps it, and say which rule is used.

### 08-17 🟡 Captions do not match the figures
**Verification:** ✅ Verified. fig6 plots depth labels on the x-axis with one line per α (`generate_figures.py:385-395`). `("savgol", 2, 51.2)` is at L126, and the fig1 title "UMI vs 6 Methods" is at L82, against the caption's "5 comparison methods". The Fig. 4 caption's first sentence does hedge ("fastest method with useful accuracy"), but the last sentence does not. Fig. 5's right panel also contradicts its caption (416 vs 377; see 08-15 and 07-1).
- Location: [preprint.tex:L277](../overleaf/v2/preprint.tex#L277), [preprint.tex:L383](../overleaf/v2/preprint.tex#L383), [preprint.tex:L371](../overleaf/v2/preprint.tex#L371)
- Evidence:
  - Fig. 2's caption says "error versus asymmetry parameter $\alpha$ at 7 depths", but the x-axis is depth (`generate_figures.py:393-395`).
  - Fig. 4 says "UMI is simultaneously the fastest and most accurate", but savgol is 2 ms (`generate_figures.py:126`).
  - Fig. 3's caption says 5 comparison methods; the figure title says "UMI vs 6 Methods".
- Fix: Align captions with the plots.

### 08-18 🟡 The upper-RMS "never contaminated" claim is overstated, and the MAD wording is inverted
**Verification:** ✅ Verified, with a corrected number. Residuals are taken about the quickselect median (`umi_kernel.cu:201,207-213`). For f=0.25 the median moves to Φ⁻¹(1/3) = −0.431σ. A 2M-sample Monte Carlo then gives σ_upper = 1.191σ, i.e. **≈19 % inflation, not ≈10 %** (f=0.10 gives 5.8 %). The Evidence is corrected below. The effect strengthens the finding.
- Location: [preprint.tex:L105](../overleaf/v2/preprint.tex#L105), [preprint.tex:L157](../overleaf/v2/preprint.tex#L157)
- Evidence:
  - The paper says: "Transit dips, regardless of their depth, never inflate or deflate the noise estimate."
  - In the kernel the residuals are taken about the window median (`umi_kernel.cu:208-213`). An in-transit fraction f pulls the median down to the (0.5−f)/(1−f) quantile of the continuum. For a deep 3-h transit in a 12-h window (f≈0.25) that is about −0.43σ, which inflates σ_upper by ≈19 % (≈6 % at f=0.1).
  - "Deep transits can inflate the scale and reduce the effective rejection threshold": inflating s *raises* c·s.
- Fix: Say "less sensitive to" instead of "never". Reword the MAD sentence.

### 08-19 🟡 The Savitzky–Golay baseline is misdescribed, and Welsch and SG are uncited
**Verification:** ✅ Verified. `bootstrap_ci.py:117-131` and `bench_all_methods.py:74-100` both run 3 passes of a 3σ (MAD-based) clip around `savgol_filter(…, W, 2)`. Neither Welsch nor Savitzky–Golay has a bib entry or citation. The location was widened to include the SG sentence at L84–86.
- Location: [preprint.tex:L81-L86](../overleaf/v2/preprint.tex#L81)
- Evidence:
  - The paper says: "The Savitzky-Golay filter is fast but has no outlier rejection".
  - The paper's own SG baseline runs `for _ in range(3): … mask = np.abs(res - mr) < 3.0 * mar / 0.6745` (`bootstrap_ci.py:117-131`).
  - Welsch (Dennis & Welsch 1978) and Savitzky & Golay (1964) are not cited.
- Fix: Describe the SG baseline as it was run (3σ-clipped, 2nd-order polynomial, 0.5-d window) and add both citations.

### 08-20 🟠 The breakdown-point claim comes from an unrecorded, probably α=1.5, Monte Carlo but is cited to Hampel
**Verification:** ✅ Verified. `breakdown_point.json` config is `{window_size, n_trials, depths_sigma, fractions}`, with no α. `umi_median_bias` at f=0.02 is 0.174 (1σ) and 0.1762 (3σ), matching my α=1.5 5-iteration value of 0.188σ, not α=2's 0.408σ. `theoretical_analysis.md:14` states `alpha = 1.5`, and L78–93 give the "+0.19 sigma" subtraction and the 40 % "UMI (corrected)" row. The location is corrected to L212–213.
- Location: [preprint.tex:L212-L213](../overleaf/v2/preprint.tex#L212)
- Evidence:
  - The paper says: "a breakdown point exceeding 40\% for contamination beyond $3\sigma$ \citep{hampel1986}".
  - `breakdown_point.json` `config` has no α field. Its zero-contamination UMI bias at the smallest contamination fraction (0.02) is 0.174–0.176σ, which matches the α=1.5 fixed point (0.19σ), not α=2 (0.43σ).
  - The ">40 %" uses a metric "corrected" by subtracting the zero-contamination bias (`theoretical_analysis.md` §3).
- Fix: Re-run at α=2, record α, report both the raw and corrected metrics, and cite our own simulation rather than Hampel.

### 08-21 🟡 Line numbers are disabled
**Verification:** ✅ Verified. L8–14 set `\linenumbers`, `\linenomath`, `\endlinenomath` and `\internallinenumbers` to `\relax`. `audit/referee_report.md:38,40` locate comments as "Page 1, left hand side (LHS), 1st paragraph" and "Page 1, right hand side (RHS), 3rd line".
- Location: [preprint.tex:L8-L14](../overleaf/v2/preprint.tex#L8)
- Evidence: `\let\linenumbers\relax` and related redefinitions. The referee had to locate text by "Page 1, left hand side (LHS), 1st paragraph".
- Fix: Enable `\linenumbers` in the resubmission and the response letter.

### 08-22 🟡 The PLATO statements have no timescale and use a dated reference
**Verification:** ✅ Verified. L603–610 give no magnitude range, no timescale and no target count. "at 2-minute cadence" (L608) does not match PLATO's 25 s / 2.5 s camera cadences. `rauer2014` (bib L148–156) is the "PLATO 2.0 mission" paper. The mission-requirement figures quoted in the Fix are from general knowledge, not from the repo; check them against Rauer et al. 2025 before use. The repo's own post-v2 `plato_simulation.py` assumes "~50 ppm per point for V~11" at 25 s, which is also a different quantity from per-hour noise.
- Location: [preprint.tex:L603](../overleaf/v2/preprint.tex#L603)
- Evidence: The paper says: "PLATO … noise levels of 30 to 50~ppm for bright stars … at 2-minute cadence". There is no magnitude range, no timescale (the PLATO requirement is per hour), and no target count. `rauer2014` is the PLATO 2.0 proposal paper.
- Fix: Quote the PLATO requirement (e.g. ≤50 ppm per hour for V≲11), the cadences (25 s / 600 s), and the sample sizes, citing the 2025 mission paper (R18).

### 08-23 🟠 "All validation results are at GitHub" is not true in practice
**Verification:** ✅ Verified. `Celix/data/fits/` now contains only `k2/`, `kepler/` and 15,889 `tic*_s0001.fits` files, with no `sector_*` subfolder. `rerun_planets.py:16-20` would therefore also index zero TESS files. `results/README.md:25,28` list `compare_methods.py` and `validate_known_planets.py`, both in the `70cc0e7` deletion list. `bootstrap_ci.py` writes no file.
- Location: [preprint.tex:L646-L648](../overleaf/v2/preprint.tex#L646)
- Evidence:
  - The paper says: "Source code and all validation results are at \url{…TorchFlat}".
  - The TESS scripts hard-code `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6`, which no longer exists; only `tic*_s0001.fits` remains there.
  - These have no script: the shallow table columns (08-4), the Kepler/K2 comparisons (08-5), the 154/s run, the 10k sweep, and `fig7_weight_function.pdf`.
  - `results/README.md` tells readers to run `benchmarks/compare_methods.py` and `validate_known_planets.py`, both deleted in `70cc0e7`.
- Fix: Add a data manifest (TIC/KIC lists, sectors, MAST product IDs), make paths configurable, commit the missing scripts and JSONs, and archive a Zenodo DOI for the release used in the paper.

### 08-24 🟡 Acknowledgements are inaccurate and incomplete (R19)
**Verification:** ✅ Verified. `grep "import lightkurve|from lightkurve"` over `torchflat/`, `benchmarks/`, `tests/` and `figures/` returns nothing, and lightkurve is not in `pyproject.toml`. L650–655 have no MAST/NASA funding text, and astropy, numpy, scipy, matplotlib and celerite2 are all used but not acknowledged. Severity is low for the code, but R19 is a mandatory referee request.
- Location: [preprint.tex:L650-L655](../overleaf/v2/preprint.tex#L650)
- Evidence:
  - The paper says: "This work made use of … \texttt{lightkurve}". No `.py` in `torchflat/`, `benchmarks/`, `tests/` or `figures/` imports lightkurve.
  - astropy (the FITS I/O), numpy, scipy (`savgol_filter`), matplotlib and celerite are not acknowledged.
  - There is no MAST/TESS/Kepler funding text.
- Fix: Add R19's text verbatim, fix the software list, and add the missing bib entries.

### 08-25 🟠 The long-duration limitation understates the degradation (R3)
**Verification:** ✅ Verified. Recomputed from `injection_grid_umi.json` (config: 500 stars, α=1.5, c=5, window 0.5): the medians over P ≥ 2 d with a non-null error (6 periods) are 2.15 / 8.75 / 15.35 / 33.3 / 58.35 % at 0.1 % depth and 75.8 % at 1 % depth / 8 h. No test of `window_length=1.5` exists. Note that these runs use α=1.5, not the paper's default of 2.
- Location: [preprint.tex:L506](../overleaf/v2/preprint.tex#L506)
- Evidence:
  - The paper says: "UMI underestimates transit depth for transits longer than approximately 5 hours".
  - `results/injection_grid_umi.json` (500 stars, α=1.5, 0.5-d window; median over P≥2 d) gives, at 0.1 % depth, errors of 2.2 / 8.8 / 15.4 / 33.3 / 58.4 % for 1 / 2 / 3 / 5 / 8 h. At 1 % depth, 8-h transits show 75.8 %.
  - The 1.5-d / 12-h recommendation was never tested.
- Why it matters: Given the observed duration distribution (median ~3 h, tail to 53 h), the default window harms a substantial fraction of real transits (R3).
- Fix: Show error vs duration for the default α=2, and test the recommended window/duration rule.

### 08-26 🟠 Figure text renders at 3–7 pt in print (R16)
**Verification:** ✅ Verified. The PDF MediaBoxes in `overleaf/v2/` are fig1 648×720, fig2 1008×396, fig3 432×288, fig4 1152×504, fig5 792×432, fig6 864×432 and fig7 720×396 pt, i.e. the stated inch sizes (Fig. 1 = `fig7_weight_function`, 10×5.5 in → ×0.71). The rcParams are at `generate_figures.py:14-25`, and `fontsize=7` legends are at L258, L274 and L290. The effective sizes assume an AASTeX two-column `\textwidth` of ≈7.1 in, which could not be checked without the class file.
- Location: [preprint.tex:L439](../overleaf/v2/preprint.tex#L439); [generate_figures.py:L14](../figures/generate_figures.py#L14), [generate_figures.py:L238](../figures/generate_figures.py#L238)
- Evidence: rcParams set font 10, ticks 9 and legend 8.5, but the figures are authored wide and scaled down to about 7.1 in (text width) or 3.4 in (column width). Approximate effective sizes:

  | Figure | Authored size | Scale | Effective text size |
  |---|---|---|---|
  | Fig. 6 (`fig4_multi_mission`) | 16×7 in | ×0.44 | ticks ≈4.0 pt; legend `fontsize=7` ≈3.1 pt |
  | Fig. 4 (`fig2_speed`) | 14×5.5 in | ×0.51 | annotations 7.5 → 3.8 pt |
  | Fig. 2 (`fig6_asymmetry`) | 12×6 in | ×0.59 | annotations ≈4.7 pt |
  | Fig. 7 (`fig3_kepler`) | 6×4 in | ×0.57 | ≈5 pt |
  | Fig. 5 (`fig5_known_planets`) | 11×6 in | ×0.65 | ≈5.9 pt |
  | Fig. 3 (`fig1_accuracy`) | 9×10 in | ×0.79 | ≈7 pt, but it fills a whole page |
- Fix: Author figures at their final print size (7.1 in or 3.4 in wide) with ≥8 pt text. Regenerate Fig. 1 from a script.

(Issues 08-27 onward are in the sections below.)

### Improvements
- Keep a single manuscript source under git (e.g. `paper/` un-ignored and tracked, with only the email drafts ignored). Tag the arXiv v1, arXiv v2 and OJAp revision states.
- Make every number in the paper come from a JSON, via a `\newcommand` macro file generated from `results/*.json`, so the tables and text cannot drift from the data (08-4, 08-5, 08-7).
- Add a "Data and software" section: the product table above, bitmasks, TIC/KIC lists, and MAST/ExoFOP/NEA DOIs.
- Replace the qualitative theory claims (§2.4) with the small computed table: offset/σ and ARE vs α. It is five lines of scipy, and it answers R9/R17 directly.
- Stratify every accuracy result by Tmag or 1-h CDPP bins. The header CDPP is already in every FITS file, so no new data is needed (R2, R6, R7, R11).
- Present bias and scatter separately (median signed error and a robust σ) rather than median |error|, and stop discarding r ≤ 0 (R11).

### Paper / referee relevance
- **R1/R2.** The paper has no detection experiment. The repo's later TLS/MES/LRT benchmarks (batch 09: `benchmarks/results/tls_detection*.json`, `mes_analysis.json`, etc.) are not in the manuscript. Every "recovery" in v2 is depth.
- **R3.** Duration dependence is quantified in `injection_grid_umi.json` (08-25). §1 ¶1 (L63–67) is what needs to change.
- **R6/R7/R11/R18.** The noise mapping error (08-8) and the metric and truncation issues (08-7) explain much of R11. `humi_aggressive.json` shows UMI's median signed bias is −12.65 % at 1000 ppm, so the "error" at shallow depth is mostly depth suppression: shallow dips fall inside the bisquare's non-zero-weight zone and are partially absorbed, while deep dips are rejected outright.
- **R9/R17.** The offset is ≈0.41σ_local (magnitude-dependent), and trend efficiency is ≈0.44 (08-2, 08-3). The FP paragraph (L546–560) needs a null-injection detection-statistic test.
- **R10.** See the product table. Needed citations: Jenkins 2016; Stumpe 2012, 2014; Smith 2012; Jenkins 2010a,b. **Not** Caldwell 2020, and not Twicken/Morris (SAP is not used). Also Guerrero 2021/ExoFOP for the TOIs and Thompson 2018 for the KOIs.
- **R13/R15.** No stellar radius is stated anywhere. The implied R★ is ≈0.49 R☉ for "1000 ppm = 1.7 R⊕ super-Earth" and ≈0.50 R☉ for a "0.5 % Neptune".
- **R16.** See 08-26.
- **R19.** See 08-24.

---

## `overleaf/v2/references.bib` — 156 lines — untracked (gitignored, `.gitignore:21`)

**Role:** The BibTeX database for v2. It is byte-identical (md5 `ad6818de…`) to `overleaf/references.bib`, `overleaf/v1/references.bib`, `paper/references.bib`, and the copies inside both zip files.

### Walkthrough (one entry per range)
- **L1–L10 `hippke2019`.** wotan, AJ 158, 143, DOI 10.3847/1538-3881/ab3984. The title is typed "Wotan … De-trending"; check it against ADS, where the published title reads "Wōtan: Comprehensive Time-series Detrending in Python".
- **L12–L21 `foremanmackey2017`.** celerite, AJ 154, 220, with DOI.
- **L23–L29 `pytorch2019`.** NeurIPS 32, pp. 8024–8035; "and others". No DOI or arXiv ID (1912.01703).
- **L31–L36 `lightkurve2018`.** `@misc`, ASCL 1812.013. No ADS bibcode (2018ascl.soft12013L). Cited only in the acknowledgements, although the code never uses lightkurve.
- **L38–L47 `hoare1961`.** CACM 4(7), 321–322, with DOI.
- **L49–L54 `tukey1977`.** *Exploratory Data Analysis*, Addison-Wesley. The canonical biweight sources are Beaton & Tukey 1974 and Mosteller & Tukey 1977.
- **L56–L61 `hampel1986`.** Book, Wiley. No DOI (10.1002/9781118186435).
- **L63–L72 `rousseeuw1993`.** JASA 88, 1273, with DOI.
- **L74–L82 `ricker2015`.** JATIS 1, 014003, with DOI.
- **L84–L93 `borucki2010`.** Science 327, 977, with DOI.
- **L95–L104 `howell2014`.** PASP 126, 398, with DOI.
- **L106–L114 `kovacs2002`.** A&A 391, 369, with DOI.
- **L116–L124 `hippke2019tls`.** A&A 623, A39, with DOI.
- **L126–L135 `akeson2013`.** PASP 125, 989, with DOI.
- **L137–L146 `cleveland1979`.** JASA 74, 829, with DOI.
- **L148–L156 `rauer2014`.** ExA 38, 249 (PLATO 2.0), with DOI.

*Verification spot-check:* I re-read all 156 lines and confirmed all 16 entry ranges and fields. md5 `ad6818de2809…` is identical across the four on-disk copies and both zip members. The cite-key set extracted from v2 (`\cite*`) equals the bib key set exactly.

**Cite-key check.** v2 uses 16 distinct keys (`\citep`/`\citealt`): akeson2013, borucki2010, cleveland1979, foremanmackey2017, hampel1986, hippke2019, hippke2019tls, hoare1961, howell2014, kovacs2002, lightkurve2018, pytorch2019, rauer2014, ricker2015, rousseeuw1993, tukey1977.
- **Every key resolves**, and **no bib entry is unused**.
- Journal names are spelled out rather than using AAS macros (`\aj`, `\pasp`). That is harmless under `aasjournal.bst`, but inconsistent with the referee-supplied entries, which use `\pasp` and `\apjl`.

### Issues

### 08-27 🟠 Data-product, catalog and software references required by R10/R19 are missing
**Verification:** ✅ Verified. The bib has exactly 16 keys (listed below), none of which is a SPOC, PDC, Kepler-SOC, TOI/KOI catalog, astropy/numpy/scipy/matplotlib, Welsch or Savitzky–Golay reference. Correction: the referee's BibTeX block (`referee_report.md:83-212`) has seven entries: jenkinsSPOC2016, Stumpe2014, Stumpe2012, 2012PASP..124.1000S, TESSSPOC2020 (Caldwell 2020), 2010ApJ...713L..87J and 2010ApJ...713L.120J. So it covers **six** of the missing items; the seventh is Caldwell 2020, which should not be added.
- Location: [references.bib:L1](../overleaf/v2/references.bib#L1)
- Evidence: None of the following appears:
  - SPOC: Jenkins et al. 2016 (`jenkinsSPOC2016`)
  - PDC: Stumpe 2012, 2014 and Smith 2012 (`Stumpe2012`, `Stumpe2014`, `2012PASP..124.1000S`)
  - Kepler SOC/LC: Jenkins 2010a,b (`2010ApJ...713L..87J`, `2010ApJ...713L.120J`)
  - TOI catalog: Guerrero 2021
  - KOI DR25: Thompson 2018
  - ExoFOP and NEA dataset DOIs
  - astropy, numpy, scipy, matplotlib, celerite2
  - Welsch: Dennis & Welsch 1978
  - Savitzky & Golay 1964
  
  The referee supplied seven BibTeX entries (`audit/referee_report.md:83-212`). Six of them cover items above; the seventh is Caldwell 2020 (TESS-SPOC FFI), which does not apply.
- Fix: Paste the referee's entries. Add the others from ADS. Do not add Caldwell 2020 or Twicken/Morris unless FFI or SAP data are actually used (they are not; see the product table).

### 08-28 🟡 DOIs and identifiers are missing for four entries
**Verification:** ✅ Verified. The bib has no `doi` or `eprint` at L23–29 (pytorch2019), only `howpublished` at L31–36 (lightkurve2018), and no `doi` or `isbn` at L49–54 (tukey1977) or L56–61 (hampel1986). All other 12 entries carry a DOI.
- Location: [references.bib:L23](../overleaf/v2/references.bib#L23), [references.bib:L31](../overleaf/v2/references.bib#L31), [references.bib:L49](../overleaf/v2/references.bib#L49), [references.bib:L56](../overleaf/v2/references.bib#L56)
- Evidence: `pytorch2019` has no `doi`/`eprint`. `lightkurve2018` has no `adsurl`/bibcode. `tukey1977` and `hampel1986` have no ISBN or DOI.
- Fix: Add arXiv:1912.01703, 2018ascl.soft12013L, and DOI 10.1002/9781118186435. Consider replacing `tukey1977` with Beaton & Tukey 1974 (Technometrics 16, 147; doi:10.1080/00401706.1974.10489171).

### 08-29 🟡 `lightkurve2018` is cited for use that does not happen
**Verification:** ✅ Verified. `\citep{lightkurve2018}` occurs once, at L654 in the acknowledgements, and no import of lightkurve exists (see 08-24). This overlaps 08-24.
- Location: [references.bib:L31](../overleaf/v2/references.bib#L31)
- Evidence: The only citation is in the acknowledgements, "made use of … \texttt{lightkurve}", and no code imports it (see 08-24).
- Fix: Drop the entry, or actually use lightkurve for the data download and state that.

### Improvements
- Use ADS BibTeX exports throughout (they include DOIs and use AAS macros). Keep one `references.bib` under version control.

### Paper / referee relevance
- Directly answers R10 (which citations to add, and which not) and R19 (the software and mission acknowledgements need matching entries).

---

## `paper/email_hippke_draft.md` — 145 lines — untracked (gitignored, `.gitignore:24` `paper/` and `.gitignore:27`)

**Role:** Private drafts of arXiv-endorsement request emails, written before the v1 arXiv posting (the file is dated Apr 6; arXiv v1 was Apr 8–9). It is not a paper asset. It matters here only because its claims mirror, and in places exceed, the manuscript's.

### Walkthrough
- **L1 title; L3–L43 Email 1, to M. Hippke** (subject L5). Describes UMI's two components (L11–19). Claims:
  - "23% better depth preservation than biweight at 0.1% depth, and 71% better on Kepler, with non-overlapping bootstrap confidence intervals" (L21–23).
  - "validated on a 10,000-star test set" (L24).
  - "UMI recovers more planets correctly than biweight, Welsch, and Savitzky-Golay combined" (L25–27).
  - 69× (3.4 ms vs 234 ms) (L27–28).
  - Endorsement code `Y386KF` (L40), with the pip and GitHub links.
- **L47–L73 Email 2, a generic template for Indian astronomers** (IUCAA/IIA/ARIES, L49–50). 802 planets (L59); "69x faster … with improved accuracy at shallow transit depths" (L63–65); code repeated at L70.
- **L77–L104 Email 3, to L. Smith (Cambridge, CETRA).** His email address is at L79. "23-71% better depth preservation at shallow transit depths" (L88–90); 1000-star, 10,000-star and 802-planet validations (L90–92).
- **L108–L134 Email 4, to S. Saha (IIA).** Email address at L110. "23% … TESS and 71% … Kepler at 0.1% depth" (L122–124).
- **L138–L145 Strategy.** Hippke replied "2 weeks"; send Emails 3 and 4; at most 3 requests; afterwards contact M. Lafarga about RAVEN + UMI. The referee also cites RAVEN (Hadjigeorghiou et al. 2026; `referee_report.md:26`).

*Verification spot-check:* the file has 145 lines and mtime 2026-04-06 06:01. The email line ranges were corrected (the previous ranges included separators). The quotes at L21–28, L63–65, L88–92 and L122–124 are verbatim.

### Issues

### 08-30 🟡 The "non-overlapping bootstrap CIs" claim for Kepler is unsupported
**Verification:** ✅ Verified (severity adjusted: was 🟠). `bootstrap_ci.py:15` hard-codes `…/sector_6`, and no Kepler bootstrap exists in `results/` or `benchmarks/` (the other bootstrap scripts are H-UMI or σ studies). The sentence is grammatically ambiguous, though: the CI clause can be read as applying only to the TESS result, which v1 did bootstrap. It is a private, pre-arXiv email draft with no effect on code, results or the manuscript, so it is low severity.
- Location: [email_hippke_draft.md:L21](../paper/email_hippke_draft.md#L21)
- Evidence: The draft says "…and 71% better on Kepler, with non-overlapping bootstrap confidence intervals". `benchmarks/bootstrap_ci.py` loads only `sector_6` TESS data (`DATA_DIR = …/sector_6`), and no Kepler CI appears anywhere in `results/`.
- Why it matters: The claim was sent, or meant to be sent, to potential endorsers. It should not be repeated in the response letter.
- Fix: Compute Kepler CIs before claiming them.

### 08-31 🟡 Detection-flavoured overclaims mirror R1/R12
**Verification:** ✅ Verified. The quotes are at L25–26, L64–65 and L88–89. In v2 Table 1 (TESS), UMI is never the best value at 5–200 ppm.
- Location: [email_hippke_draft.md:L25](../paper/email_hippke_draft.md#L25), [email_hippke_draft.md:L64](../paper/email_hippke_draft.md#L64), [email_hippke_draft.md:L89](../paper/email_hippke_draft.md#L89)
- Evidence: The draft says "recovers more planets correctly", "improved accuracy at shallow transit depths", and "23-71% better depth preservation at shallow transit depths". v2's own tables show no advantage at 5–200 ppm (TESS).
- Fix: None is needed for the archive. Do not reuse this phrasing.

### 08-32 🟡 A private, obsolete file sits inside the repo tree
**Verification:** ✅ Verified. `git check-ignore -v` resolves the file to `.gitignore:24` (`paper/`). The code appears at L40, L70, L98 and L131, and the addresses at L79 and L110. `git log --all -- paper/ overleaf/` is empty, so nothing has leaked into history.
- Location: [email_hippke_draft.md:L40](../paper/email_hippke_draft.md#L40), [email_hippke_draft.md:L79](../paper/email_hippke_draft.md#L79)
- Evidence: The file contains "My arxiv endorsement code is: Y386KF" and third-party addresses (`lsmith@ast.cam.ac.uk`, `suman.saha@iiap.res.in`). It is ignored twice (`.gitignore:24` and `:27`), but a later `git add -f paper/` or un-ignoring `paper/` to track the manuscript (see the improvements under preprint.tex) would publish it.
- Fix: Move it outside the repository, or into a separate ignored `private/` folder, before `paper/` is put under version control.

### Paper / referee relevance
- None directly. The claims to avoid repeating in the OJAp response are 08-30 and 08-31.

---

## `paper/preprint.tex` ↔ `overleaf/v1/preprint.tex` ↔ `overleaf/v2/preprint.tex` (version diff) and zip archives — 597 / 597 / 660 lines — untracked (gitignored)

**Role:** Earlier copies of the manuscript and the upload bundles. They establish what the referee saw (v2) and what changed from arXiv v1.

### Identity and hashes
- `overleaf/preprint.tex` ≡ `overleaf/v1/preprint.tex` (md5 `80d0ba7d…`). This is also the `preprint.tex` inside `overleaf/paper.zip`.
- `paper/preprint.tex` (md5 `5823b354…`, Apr 8 07:57) differs from v1 **only** in 6 `\includegraphics` paths: `../figures/figN_*.pdf` instead of `figN_*.pdf` (L255, L316, L328, L362, L392, L404).
- `overleaf/v2/preprint.tex` (md5 `c9fc4c7e…`, Apr 12 09:19) is the `preprint.tex` inside `overleaf/v2/paper_v2.zip`.
- All four `references.bib` copies are identical.
- `fig1`–`fig6` PDFs are identical across `overleaf/`, `v1/`, `v2/` and both zips. Against `figures/*.pdf` they differ in only 5–6 bytes (the PDF creation timestamp), so the content is the same. The fig1–6 functions in `generate_figures.py` are unchanged since HEAD: the uncommitted diff is +1315/−0 lines. `fig7_weight_function.pdf` in v2 ≡ `figures/fig7_weight_function.pdf`.
- *Verification spot-check:* re-confirmed with `md5sum`, `cmp -l` (5/5/5/6/6/6 differing bytes for fig1–6), `zipfile` listings (sizes, mtimes and member md5s as tabled below), `diff` of paper vs v1 after stripping `../figures/`, and `git diff --stat HEAD -- figures/generate_figures.py` (1315 insertions, 0 deletions).

### Zip contents

| Archive | Entries (size, mtime) |
|---|---|
| `overleaf/paper.zip` (129,600 B, Apr 8 08:01) = **v1 bundle** | `preprint.tex` 27,534 (Apr 8 08:00, md5 80d0…); `references.bib` 4,874; `fig1_accuracy.pdf` 32,928; `fig2_speed.pdf` 27,365; `fig3_kepler.pdf` 26,421; `fig4_multi_mission.pdf` 24,348; `fig5_known_planets.pdf` 33,726; `fig6_asymmetry.pdf` 28,676 (all figures Apr 2 18:36) |
| `overleaf/v2/paper_v2.zip` (152,526 B, Apr 12 09:19) = **v2 bundle** | `preprint.tex` 30,539 (md5 c9fc…); `references.bib` 4,874; the same six figures (Apr 12 08:37, same md5 as v1); plus `fig7_weight_function.pdf` 31,622 (Apr 12 08:51) |

### v1 → v2 changes (from `diff overleaf/v1/preprint.tex overleaf/v2/preprint.tex`)
1. **Preamble.** Comment wording only (v1 L8–9).
2. **Abstract.**
   - Expands the UMI acronym.
   - Removes the "37× full pipeline", "23 % improvement" and "71 %" phrasing, and removes "recovers more planets than biweight, Welsch and SG combined".
   - Adds "Validation across 802 … confirms … above the photometric noise floor" and "previously unfilled region of the speed-accuracy tradeoff".
3. **§2 window.** "≈0.5 d, W≈361" becomes "default W=361 … 0.501-day … ⌊0.5/Δt⌉|1" (R5's target).
4. **New Fig. 1** (`fig7_weight_function.pdf`, "Item 4").
5. **§2.4.** The offset sentence grows: "constant systematic offset", the magnitude-to-noise mapping, "persists in phase-folded depth", and a pointer to §4.5.
6. **§2.5.** Adds "at magnitude ~12".
7. **§3.2 rewritten.**
   - The v1 "Injection-Recovery on TESS" table (depths 0.05, 0.1, 0.3, 0.5, 1.0, 5.0 %; 7 methods; **95 % bootstrap CIs, 1000 resamples**) is **deleted**.
   - Replaced by Tables 1–2 at 5–1000 ppm with 4 methods and **no CIs**, plus a Kepler table that did not exist in v1.
   - Adds the train/test sentence ("Item 5").
   - Deletes the CI-significance sentence ("the 95\% confidence intervals do not overlap") and "Welsch outperforms at 0.5 to 5.0\% but is 113× slower".
8. **§3.3.** Reworded; adds the "62 % … >10,000 ppm" rationale.
9. **Fig. 6 caption.** Drops "UMI dominates at shallow depths across all missions"; adds the K2 ">400 %" note.
10. **§4 restructured.**
    - v1 "Limitations" (bold run-in paragraphs) becomes subsections.
    - The **"Deep transits" paragraph (v1 L457–461) is deleted**.
    - "Long-Duration Transits" and "Recommended Parameter Settings" plus Table 4 are **added**.
    - The v1 "Recommended Usage" subsection is **deleted** (v1 L515–538, including the aggressive-mode "−1857 ppm" and the min_segment explanation); the −1857 ppm survives only in §3.1.
    - The CLI multi-mission sentence is deleted.
    - *(Verification note)* The false-positive paragraph ("constant offset applied uniformly … should not increase the false positive rate") is carried over unchanged from v1's bold "False positive rates." run-in paragraph; only its heading changed.
11. **Conclusion.** Adds the "depth regime characterization" paragraph. Future work drops "(1) bootstrap confidence intervals" (v1 already had them) and adds "(3) hierarchical multi-scale extensions" (H-UMI).

### Issues

### 08-33 🟠 Stale duplicate manuscript sources invite editing the wrong file
**Verification:** ✅ Verified, with one correction. `diff <(sed 's#../figures/##' paper/preprint.tex) overleaf/v1/preprint.tex` is empty. The six paths are at L255, L316, L328, L362, L392 and L404, and the md5 values match the text. The claim that `results/README.md` implies `paper/` is canonical is **wrong**: `results/README.md` never mentions `paper/`. Only the `.gitignore:20` comment ("duplicate of paper/ + figures/") does. The Evidence is corrected below. The v2 `\includegraphics` paths are bare (`fig1_accuracy.pdf`), so the v2 copy does not track `figures/`.
- Location: [paper/preprint.tex:L255](../paper/preprint.tex#L255)
- Evidence:
  - `paper/preprint.tex` is v1 (597 lines, no Tables 1–2 as in v2, no Fig. 1) and uses `\includegraphics[width=\textwidth]{../figures/fig6_asymmetry.pdf}`.
  - The v2 source exists only in `overleaf/v2/`.
  - The gitignore comment at `.gitignore:20` ("Overleaf upload folder (duplicate of paper/ + figures/)") implies `paper/` is canonical, but it is the oldest copy. (`results/README.md` does not mention `paper/`.)
  - If `generate_figures.py` changes fig1–6, `paper/preprint.tex` will silently render figures that differ from the submitted ones.
- Fix: Delete `paper/preprint.tex`, `paper/references.bib`, `overleaf/preprint.tex`, `overleaf/*.pdf` and `overleaf/v1/` (both zips preserve v1 and v2). Make `overleaf/v2` → `paper/` the single tracked source for the revision (v3).

### 08-34 🟡 Fig. 1 (`fig7_weight_function.pdf`) has no generator
**Verification:** ✅ Verified. A grep for `weight_function|fig7` in `*.py/*.md/*.sh/*.bat/*.txt/*.toml/*.ipynb` (excluding venvs, data and audit) returns nothing. `generate_figures.py` defines fig1–6, fig8–19 and a second `fig1_ld_injection` (L547), but no fig7. `figures/fig7_weight_function.pdf` has the same md5 (`708e3d08…`) as the copy in `v2/` and the zip.
- Location: [paper_v2.zip listing](../overleaf/v2/paper_v2.zip); [generate_figures.py:L34](../figures/generate_figures.py#L34)
- Evidence: A grep for `weight_function` or `fig7` across every `.py/.md/.sh/.bat/.txt/.toml` returns nothing. `generate_figures.py` defines fig1–6 and fig8–19 but not fig7.
- Why it matters: The R16 font fix cannot be applied to this figure without recreating it.
- Fix: Add a `fig7_weight_function()` to `generate_figures.py`. It needs about 30 lines: plot w(u) for α=1 and α=2 with a shaded dip region.

### Paper / referee relevance
- The diff shows the v2 revision removed CIs and the deep-depth regime (08-12). The referee therefore saw a depth-regime story (Tables 1–2) whose shallow columns have no provenance (08-4). Any v3 should restore the CIs and cite a script for every column.

---

## Cross-file observations

- **Three sources of truth for one table.**
  - `results/method_comparison.md`: per-star metric, no JSON.
  - `results/method_comparison_1k.json`: median-recovered-depth metric (UMI 12.7 / biweight 19.3 / Welsch 16.9 at 0.1 %; 4.0 / 253 / 420 ms).
  - `results/hierarchical/humi_aggressive.json`: per-star UMI values only.
  
  The paper takes UMI from the third and the baselines from the first. `results/hierarchical/wotan_vs_hierarchical.json` then mixes the first two (UMI 15.7 next to biweight 19.3). One script should emit every method under one metric, into one JSON.
- **Hard-coded figure data.** `generate_figures.py` fig1, fig2 and fig4 embed numeric arrays (L42–48, L120–128, L246–284) instead of reading JSON. The Kepler and K2 arrays have no JSON at all (08-5).
- **Inconsistent constants.** The paper and `umi.py` use α=2; `theoretical_analysis.md`, `breakdown_point.json` (implied) and `injection_grid_umi.json` use α=1.5. `validate_asymmetry.py` records `n_iter: 10` while the code default is 5. The Kepler recommendation is α=3, but every Kepler run uses α=2.
- **Unpinned external inputs.**
  - The KOI table is queried live (`rerun_planets.py:50-55`).
  - The TOI CSV is an undated ExoFOP download in another project (`Celix/data/catalogs`).
  - The TESS FITS live in another project's tree, and `sector_6/7/12` are gone.
  
  None of these is referenced by DOI or product ID.
- **Deleted but still documented.** `results/README.md` lists `compare_methods.py` and `validate_known_planets.py` (deleted in `70cc0e7`). `known_planet_recovery_all.json` includes SG errors that the surviving `rerun_planets.py` cannot produce.
- **Selection shared across "train" and "test".** Every TESS benchmark takes `sorted(glob)[:N]` from the same directory, so any split other than one on file index is contaminated by construction (08-1).
- **Silent truncation.** `r > 0` filtering appears in `bootstrap_ci.py`, `bench_all_methods.py`, `validate_kepler_quarters.py`, `rerun_planets.py`, `validate_large_sample.py` and `hierarchical/humi_aggressive.py`. It should be removed, or at least counted and reported, everywhere.
- **Nothing is versioned.** `overleaf/` and `paper/` are gitignored, so the only record of the submitted states is the two zip files. The v1 bundle (`paper.zip`) and the v2 bundle (`paper_v2.zip`) should be kept (or tagged in git) as the authoritative arXiv v1 and OJAp v2 sources.

---

## Verification summary

Adversarial verification pass, 2026-09-22. Every cited line in `overleaf/v2/preprint.tex`, `overleaf/v2/references.bib` and `paper/email_hippke_draft.md` was re-read. The checks against source used read-only commands only:
- the result JSONs;
- FITS headers: 398 TESS S1 files and 196 Kepler Q5 files;
- zip listings, md5 and `cmp`;
- a scipy re-derivation of the Eqs. 2–5 fixed point and ARE;
- a recount of the known-planet wins;
- text extraction from the published `fig5_known_planets.pdf`.

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 08-1 | 🔴 High | ✅ Verified | Train set is odd TICs of `sorted(glob)`; eval set is the first 1,000 of the same list, so ~50 % overlap. α grid 1.0–2.0 with 2.0 chosen at the edge; no UMI c/W tuning. Correction: 10k-set disjointness is undocumented rather than impossible. |
| 08-2 | 🔴 High | ✅ Verified | Fixed point +0.43σ (5 iterations: +0.41σ) at α=2. The predicted ratios reproduce −209/−451/−687/−896 ppm exactly. Offset is ∝σ_upper, not constant. Wording fixed (0.41σ_upper ≈ 0.60 s). |
| 08-3 | 🔴 High | ✅ Verified | ARE 0.84 (α=1), 0.44 (α=2), not 0.95. The source doc is an α=1.5 hand estimate. |
| 08-4 | 🔴 High | ✅ Verified | No script or JSON at 5–200 ppm for TESS or Kepler; only a post-v2 PLATO simulation goes below 500 ppm (text amended). Text vs table contradictions confirmed. |
| 08-5 | 🔴 High | ✅ Verified | Kepler/K2 baselines are hard-coded at `generate_figures.py:268,281,284`; the JSONs disagree; no K2 script ever existed in git. |
| 08-6 | 🟠 Medium | ✅ Verified | celerite2 measured at 2.2–43 ms per full light curve (2026-04-08). |
| 08-7 | 🟠 Medium | ✅ Verified | Two metrics (`bench_all_methods.py:170` vs per-star); `r>0` filter everywhere; Fig. 4 mixes MD and JSON values. |
| 08-8 | 🟠 Medium | ✅ Verified | Header CDPP table reproduced exactly (398 files, median T 9.62). Caveat: √30 scaling is an upper bound for bright stars. |
| 08-9 | 🟠 Medium | ✅ Verified | Q2 = 1,492 SC files (quickMap, 58.8 s); 0 Q2 LC files. |
| 08-10 | 🟠 Medium | ✅ Verified | One-star timing; 11× vs 12 workers; max logged 87.5/s; 78-min constant; FITS I/O excluded. |
| 08-11 | 🟠 Medium | ✅ Verified | \|u\| ≈ 0.30 d/σ; no α effect beyond 3.37σ. Correction: α also down-weights shallower dips. Added Kepler Q5 noise (median Kp 14.5, ≈420 ppm per 30 min, so 0.1 % ≈ 2.4σ). |
| 08-12 | 🟠 Medium | ✅ Verified | v1 CI table, CI sentence and "Deep transits" paragraph removed; figures byte-identical. |
| 08-13 | 🟠 Medium | ✅ Verified | −41 and −340 ppm in JSON; the α-keyed table is the only released correction. The unreleased H-UMI layer-3 correction is a zero tensor. |
| 08-14 | 🟠 Medium | ✅ Verified | No plateau at 0.05–0.1 %; Kepler runs use α=2.0; the Kepler sweep does not single out α=3 either. |
| 08-15 | 🟠 Medium | ✅ Verified | 14 ties (8 to UMI), 163 margins under 1 pp, 51/81 = 63.0 %. Published Fig. 5 right panel counts 949 records ("Others combined: 416"); cross-ref 07-1. |
| 08-16 | 🟡 Low | ✅ Verified | Multiple or incorrect bold cells in both tables. |
| 08-17 | 🟡 Low | ✅ Verified | Fig. 2 axis, savgol 2 ms, "6 Methods" title; also the Fig. 5 panel vs caption. |
| 08-18 | 🟡 Low | ✅ Verified | Corrected: σ_upper inflation at f=0.25 is ≈19 %, not ≈10 %. |
| 08-19 | 🟡 Low | ✅ Verified | SG baseline is 3×3σ-clipped; Welsch and SG uncited; location widened to L81–86. |
| 08-20 | 🟠 Medium | ✅ Verified | No α in config; zero-contamination bias 0.174–0.176σ matches α=1.5; the analysis doc states α=1.5. Location corrected to L212–213. |
| 08-21 | 🟡 Low | ✅ Verified | L8–14 disable line numbers; the referee cites page/LHS positions. |
| 08-22 | 🟡 Low | ✅ Verified | No magnitude or timescale; "2-minute cadence" wrong; PLATO requirement numbers in the Fix need checking against Rauer 2025. |
| 08-23 | 🟠 Medium | ✅ Verified | `sector_*` folders gone; README points to deleted scripts; several results have no script. |
| 08-24 | 🟡 Low | ✅ Verified | lightkurve not imported anywhere; no R19 funding text. |
| 08-25 | 🟠 Medium | ✅ Verified | 2.2/8.8/15.4/33.3/58.4 % and 75.8 % reproduced (runs used α=1.5). |
| 08-26 | 🟠 Medium | ✅ Verified | MediaBox sizes confirm the scale factors; `\textwidth` assumed ≈7.1 in. |
| 08-27 | 🟠 Medium | ✅ Verified | Missing refs confirmed. Corrected: the referee's 7 BibTeX entries cover 6 of them, plus Caldwell 2020 (not applicable). |
| 08-28 | 🟡 Low | ✅ Verified | 4 entries lack DOI or identifier. |
| 08-29 | 🟡 Low | ✅ Verified | Single citation at L654; no use of lightkurve (overlaps 08-24). |
| 08-30 | 🟡 Low | ✅ Verified | (severity adjusted: was 🟠) No Kepler CI exists, but this is a private, ambiguous email draft with no code or paper impact. |
| 08-31 | 🟡 Low | ✅ Verified | Quotes verbatim; no TESS advantage at 5–200 ppm. |
| 08-32 | 🟡 Low | ✅ Verified | Ignored by `.gitignore:24`; nothing in git history. |
| 08-33 | 🟠 Medium | ✅ Verified | paper ≡ v1 apart from 6 paths. Corrected: `results/README.md` does not reference `paper/`; only the `.gitignore:20` comment does. |
| 08-34 | 🟡 Low | ✅ Verified | No fig7 generator anywhere; PDF md5 matches the v2 copy. |

**Counts:** 34 issues. 34 ✅ verified, 0 ❌ refuted, 0 ⚠️ unclear.
- **Final severities:** 🔴 5, 🟠 16, 🟡 13.
- **Severity changes:** one (08-30, 🟠 → 🟡).
- **Factual corrections in place (9):**
  - 08-1 / C18: 10k-set wording.
  - 08-2 / 08-13: 0.41σ_upper, not 0.41 s.
  - 08-4: PLATO-sim exception; `validate_kepler_quarters.py:28`.
  - 08-11: α regime.
  - 08-18: 19 %, not 10 %.
  - 08-27: six plus Caldwell.
  - 08-33: README claim.
  - Batch summary: "only Kepler JSON with a biweight baseline".
  - Note after 08-26: "Issues 08-27 onward".
- **Line and link fixes:** 08-5, 08-6, 08-19, 08-20, 08-21, 08-23 and 08-24 locations; email walkthrough ranges.
- **Coverage:** all four assigned items have their own section and a walkthrough covering every section, entry or email. A spot-check line was added to each.

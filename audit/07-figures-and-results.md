# 07 — Figure generation and results/ summaries

> **Scope.** Line-by-line audit of `figures/generate_figures.py` (1744 lines, heavily modified, uncommitted), the seven hand-maintained markdown summaries in `results/` (`README.md`, `theoretical_analysis.md`, `method_comparison.md`, `speedup_comparison.md`, `gpu_tools_comparison.md`, `known_planet_summary.md`, `kepler_asymmetry_sweep.md`), and the ten `results/*.json` files. For the JSON files I checked structure and headline numbers only. Every figure function's input file was checked for existence. The hard-coded annotations and numbers were recomputed from the JSON inputs with short read-only Python one-liners. The theoretical efficiency and bias claims were re-derived numerically: a quadrature plus a 4000-trial Monte Carlo, run in seconds on CPU. Nothing in the repo was modified. Audit date **2026-09-22**. Severity legend: 🔴 High = wrong results / crash / data loss / invalid science claim; 🟠 Medium = latent bug, fragile, misleading, reproducibility hazard; 🟡 Low = dead code, style, nit.

## Batch summary

- **Paper figure map.** Paper v2 (`overleaf/v2/preprint.tex`) has 7 figures, numbered in source order: **Fig 1 = `fig7_weight_function`**, **Fig 2 = `fig6_asymmetry`**, **Fig 3 = `fig1_accuracy`**, **Fig 4 = `fig2_speed`**, **Fig 5 = `fig5_known_planets`**, **Fig 6 = `fig4_multi_mission`**, **Fig 7 = `fig3_kepler`**. The PDFs in `overleaf/v2/` are byte-identical to `figures/` except for `/CreationDate`. `fig8`–`fig19` and `fig1_ld_injection` are H-UMI / detection figures that appear only in `docs/` planning notes, not in the manuscript. This matches the referee's numbering: R11's "Figure 2" is `fig6`, R15's "Figure 3" is `fig1`, and R16's "Figure 6" is `fig4`.
- 🔴 **Published Fig 5 (right panel) is numerically wrong.** `fig5_known_planets` recounts wins over all 949 `per_planet` records, not the 802 valid ones. It maps `None→999`, so the 92 planets on which *every* method failed are awarded to UMI by dict order. The panel shows Kepler UMI ≈ 498 wins; the correct figure is 390. It also shows "Others combined: 416", while the left panel of the same figure says 377.
- 🔴 **Three of the seven paper figures (Figs 3, 4 and 6), plus the non-paper fig8 H-UMI figure, plot hard-coded arrays.** *(Verifier correction: fig8 is not a paper figure; the original text said "four of the seven".)* No saved raw result reproduces them. `results/method_comparison_1k.json`, the only JSON for the same 1000-star, P=3 d, D=3 h experiment, gives UMI 12.7% at 0.1%; the paper and Fig 3 give 15.8%, and v0.9.1 gave 14.7%. (The v0.9.1 figure came from a 200-star run, per `git show ebd7cba:results/method_comparison.md` L3.) The repo's own `add_hier_to_wotan_comparison.py` L309–311 says "we don't know why". `results/multi_mission.json` directly contradicts Fig 6's K2 panel: at 1% depth wotan beats UMI in the JSON (1.2 vs 2.1), while the figure shows UMI 4.7 vs biweight 12.4. (The JSON is dated before the v0.9.2 "Kepler fix", so it is probably stale rather than authoritative. Either way, nothing on disk backs the figure.)
- 🔴 **`theoretical_analysis.md` (and paper §2.5 L213–215) overstate efficiency by ~2×.** They claim an asymptotic relative efficiency (ARE) of ≈0.95. With the implemented scale (c=5 × upper-RMS × 0.6745 ≈ 3.37σ), quadrature and Monte Carlo both give ARE ≈ 0.84 (α=1), 0.65 (α=1.5) and **0.43 (α=2.0)**. The same model reproduces the Monte Carlo bias of +0.19σ at α=1.5, and gives +0.41–0.43σ at α=2.0. That matches the paper's −451 ppm at σ≈1000–1100 ppm. So the "constant −451 ppm offset" is really ≈ −0.43σ per light curve: it scales with each star's noise (R9/R17).
- 🟠 *(Verifier: downgraded from 🔴. Paper §4.2 L504–513 already concedes the >5 h limitation, so this error stays inside `theoretical_analysis.md`.)* **Window-fraction argument is wrong for common transit durations (R3).** `theoretical_analysis.md` says transits occupy "4–17% of the window" and "never" reach the 25–50% breakdown fractions. At 2-min cadence the benchmark's own 3 h transit is 90/361 = 25% of the window, and a 6 h transit is 50%. `injection_grid_umi.json` shows the consequence: median depth errors are 22–33% at 5 h (depth ≤ 0.5%) and **56–78% at 8 h at every depth**.
- 🟠 **Several detection-figure annotations are hard-coded and contradicted by their own inputs.** fig17's "H-UMI leads at every level": H-UMI actually has the *lowest* median MES at c=0, and ranks third of four at c=0.3 (only biweight, at 133.2, is lower). *(Verifier correction: the original said "lowest at c=0 and c=0.3".)* fig13's "+3": it is +2 against the best wotan method, and the MES panel covers 654/651 planets, not "the same 724". fig19's "Detectable" bar is counted per star (22 of 57 KICs), not per planet (27 of 89), and both detectors exceed that ceiling. fig10's title says "724"; the actual n is 654.
- 🟠 **Selective rendering.** The two `fig9_*` functions show wotan/biweight beating H-UMI on TLS SDE (276 vs 233 of 949 real planets; 128 vs 107 at 0.1% injections). They are defined but never called from `__main__`. fig13 instead labels SDE "BIASED" and calls a grid-maximized box LRT "unbiased Neyman-Pearson optimal". None of the detection counts use false-alarm-calibrated thresholds, except fig14.
- 🟠 **R16 fonts.** Figures are drawn at 9–20 in wide with 7–11 pt fonts, then shrunk to 7.1 in (or 3.4 in). Printed sizes in the paper: Fig 6 legend ≈ **3.1 pt**, Fig 4 tick labels ≈ 4.6 pt and bar labels ≈ 3.8 pt, Fig 7 annotation ≈ 4.5 pt.
- 🟠 **R13/R15 planet-size labels have no stellar radius.** The shaded region labelled "Super-Earths & Sub-Neptunes" spans 0.05–0.5% depth. For a Sun-like host that is 2.4–7.7 R⊕; a 1.25–1.7 R⊕ super-Earth is 130–240 ppm, which is not on the axis at all. The same issue appears in `fig2` ("Accuracy at Super-Earth Depths", 0.1% = 3.45 R⊕), `fig8`, `fig1_ld_injection` and `fig10`.
- 🟠 **Reproducibility.** Several results files have no producing script anywhere in the repo: `asymmetry_10k_stars.json` (the source of paper Fig 2 and the `UMI_BIAS_PPM` table in `umi.py`), `multi_mission.json`, `kepler_asymmetry_sweep.md`, and the paper's Fig 1 (`fig7_weight_function`). `results/README.md` points to two scripts that don't exist and two that write files now deleted. Producers read FITS from the external `C:/Users/USER/Desktop/Website/trips-section/Celix/...` archive. All 20 `benchmarks/results/*.json` inputs to fig1_ld and fig9–fig19 are untracked; 17 of them feed functions that `__main__` actually calls. *(Verifier correction: the original count was 16.)*
- **Headline numbers for the paper batch to cross-check** (details under each file): UMI @0.1% TESS = 15.8% (paper) / 12.7% (JSON) / 14.4% (10k sweep, α=2) / 15.7% (fig8). Known planets: 425/802 UMI wins (53%); median |err| UMI 29.3%, biweight 37.0%, welsch 37.8%, savgol 58.0%. Speed: 3.4 ms/star UMI vs 234 ms biweight (69×) and 384 ms welsch (113×); 154 stars/s full pipeline ("37×" against the slowest wotan baseline). Bias at α=2: −451 ppm (flat, 10k), −340 ppm (200 flat), −1473 ppm (EBs), **−7240 ppm (variables)**.

---

## `figures/generate_figures.py` — 1744 lines — modified (uncommitted)

**Role:** A single script that renders every figure: the 7 used in paper v2 (fig1–fig6; fig7 comes from elsewhere) plus 13 H-UMI/detection figures added in April 2026. Some functions read JSON from `results/` or `benchmarks/results/`; others plot numbers typed into the source.

**Uncommitted diff:** `+1315` lines, all appended after `fig6_asymmetry` (L420 onwards): `fig8_humi_comparison`, `fig1_ld_injection`, `fig9_real_planet_tls`, `fig14`–`fig16`, `fig13`, `fig12`, `fig11`, `fig10`, `fig9_tls_detection`, `fig17`–`fig19`, and a rewritten `__main__`. L1–419 (the paper figures) are unchanged since `70cc0e7` (v0.9.2).

**Input-file audit.** Every file read exists in the working tree. None of the 5 JSONs deleted from `results/` (`asymmetry_validation.json`, `injection_grid.json`, `known_planet_recovery*.json`, `multisector_validation.json`) is read here. All 20 `benchmarks/results/*.json` inputs are **untracked** (`??`), from 34 KB to 6.5 MB, about 31.8 MB in total. These are 14 literal names plus `tier1_{4}` and `tier2_{2}`. 17 of them are read by functions that `__main__` calls; the 3 others (`real_planet_tls_recovery`, `tls_detection_merged`, `tls_detection`) are read only by the two uncalled `fig9_*`. *(Verifier correction: the original said 16 files.)*

| Function (lines) | Output | Reads | Paper v2 | In `__main__` |
|---|---|---|---|---|
| — (no code in repo) | `fig7_weight_function` | — | **Fig 1** (`fig:weight`) | no generator |
| `fig6_asymmetry` (L372–419) | `fig6_asymmetry` | `results/asymmetry_10k_stars.json` | **Fig 2** | yes |
| `fig1_accuracy` (L34–109) | `fig1_accuracy` | hard-coded (= `method_comparison.md`) | **Fig 3** | yes |
| `fig2_speed` (L115–185) | `fig2_speed` | hard-coded | **Fig 4** | yes |
| `fig5_known_planets` (L303–366) | `fig5_known_planets` | `results/known_planet_recovery_all.json` | **Fig 5** | yes |
| `fig4_multi_mission` (L234–297) | `fig4_multi_mission` | hard-coded | **Fig 6** | yes |
| `fig3_kepler` (L191–228) | `fig3_kepler` | `results/kepler_multi_quarter.json` | **Fig 7** (column width) | yes |
| `fig8_humi_comparison` (L425–541) | `fig8_humi_comparison` | hard-coded | — | yes |
| `fig1_ld_injection` (L547–599) | `fig1_ld_injection` | `benchmarks/results/fig1_ld_injection.json` | — (docstring: "replaces" fig1) | yes |
| `fig9_real_planet_tls` (L605–706) | `fig9_real_planet_tls` | `benchmarks/results/real_planet_tls_recovery.json` | — | **no** (no file on disk) |
| `fig14_weighted_lrt` (L712–809) | `fig14_weighted_lrt` | `weighted_lrt.json` | — | yes |
| `fig15_multi_sector` (L815–892) | `fig15_multi_sector` | `multi_sector_tess.json` | — | yes |
| `fig16_itls` (L898–965) | `fig16_itls` | `itls_detection.json`, `real_planet_tls_topn.json` | — | yes |
| `fig13_metric_comparison` (L971–1094) | `fig13_metric_comparison` | `real_planet_tls_topn.json`, `mes_analysis.json`, `tls_lrt_blind.json` | — | yes |
| `fig12_tier2_robustness` (L1100–1164) | `fig12_tier2_robustness` | `tier2_flare.json`, `tier2_cosmic.json` | — | yes |
| `fig11_tier1_stress` (L1170–1240) | `fig11_tier1_stress` | `tier1_{long_period,grazing,eccentric,multi_planet}.json` | — | yes |
| `fig10_mes_detection` (L1246–1352) | `fig10_mes_detection` | `mes_analysis.json` | — | yes |
| `fig9_tls_detection` (L1358–1473) | `fig9_tls_detection` | `tls_detection_merged.json` (fallback `tls_detection.json`) | — | **no** |
| `fig17_crowded_field` (L1479–1572) | `fig17_crowded_field` | `crowded_field_blending.json` | — | yes |
| `fig18_crowdsap_kepler` (L1578–1655) | `fig18_crowdsap_kepler` | `crowdsap_kepler.json` | — | yes |
| `fig19_phase1_ld_detector` (L1661–1722) | `fig19_phase1_ld_detector` | `ld_detector.json`, `detection_floor.json` | — | yes |

**Printed font sizes of the paper figures (R16).** Assumes AASTeX `twocolumn`: `\textwidth` ≈ 7.1 in, `\columnwidth` ≈ 3.4 in. Scale = printed width / figsize width. `savefig` is called without `bbox_inches="tight"`, so the PDF page size equals `figsize`. I confirmed this from each PDF's `/MediaBox`.

| Paper fig | file | figsize (in) | scale | axis label | ticks | legend | annotations |
|---|---|---|---|---|---|---|---|
| 1 | fig7_weight_function | 10×5.5 | 0.71 | ~8 pt | ~7 pt | — | ~5.7 pt |
| 2 | fig6_asymmetry | 12×6 | 0.59 | 6.5 | 5.3 | 5.3 | 4.7 |
| 3 | fig1_accuracy | 9×**10** | 0.79 | 8.7 | 7.1 | 7.1 | 5.9–6.3 |
| 4 | fig2_speed | 14×5.5 | 0.51 | 5.6 | 4.6 | — | **3.8** |
| 5 | fig5_known_planets | 11×6 | 0.65 | 7.1 | 5.8 | 5.8 | 5.2 |
| 6 | fig4_multi_mission | 16×7 | 0.44 | 4.9 | 4.0 | **3.1** | — |
| 7 | fig3_kepler | 6×4 | 0.57 | 6.2 | 5.1 | 4.8 | 4.5 |

**Walkthrough:**

- `L1–5` Module docstring. It lists outputs `fig1_accuracy.pdf, fig2_speed.pdf, fig3_kepler_consistency.pdf`. That is stale: the actual output is `fig3_kepler.pdf`, and 19 other figures are produced.
- `L6–12` Imports: `json`, `Path`, `matplotlib` with the `Agg` backend (headless), `pyplot`, `numpy`.
- `L14–25` Global `rcParams`: serif font; `font.size` 10, `axes.labelsize` 11, `axes.titlesize` 12, `legend.fontsize` 8.5, tick labels 9; `figure.dpi` / `savefig.dpi` 300; `savefig.pad_inches` 0.05. `pad_inches` has no effect without `bbox_inches="tight"`. There is no `figure.figsize` default, so each function picks its own size (6–20 in).
- `L27–28` `RESULTS = <repo>/results`, `FIGURES = <repo>/figures`. Later functions rebuild `Path(__file__).parent.parent / "benchmarks" / "results"` locally each time.
- `L34–109` **`fig1_accuracy()` → paper Fig 3.**
  - Hard-coded dict `methods` (L41–49) of median per-star |depth error| (%) at depths [0.05, 0.1, 0.3, 0.5, 1, 5]% for 7 series: UMI default [22.3, 15.8, 4.9, 2.4, 1.2, 0.3], UMI aggressive [17.7, 11.3, 4.3, 2.7, 1.5, 0.4], welsch, biweight, median, lowess, savgol. The values equal `results/method_comparison.md` L10–15.
  - Figure is 9×10 in. UMI series drawn thicker (lw 2.5, ms 9, zorder 10); aggressive dashed.
  - X axis is categorical (`np.arange`), so the depth spacing is not to scale.
  - `ylim(-1, 55)`. Title "UMI vs 6 Methods … 1000 Real TESS Stars, Period=3d, Duration=3h".
  - `axvspan(-0.3, 3.3)` shades 0.05–0.5% and labels it "Super-Earths & Sub-Neptunes" (L88–90).
  - Four hard-coded annotations at 0.1%: 15.8, 11.3, 18.5, 20.5.
  - Saves PDF and PNG.
- `L115–185` **`fig2_speed()` → paper Fig 4.**
  - Hard-coded `(method, ms/star, error at 0.1%)` tuples: lowess 557/36.7, welsch 384/18.5, biweight 234/20.5, trim_mean 144/20.6, median 48/20.6, mean 8/21.8, savgol 2/51.2, UMI default and aggressive both 3.4 ms (15.8 / 11.3).
  - Comment "Cap huber at 550" (L134) is stale: there is no huber row. `min(t, 550)` caps only lowess (557).
  - Suptitle "UMI: Fastest AND Most Accurate…" (L139).
  - Left panel: horizontal bars with speed-up labels `t/3.4` (savgol hard-coded "(0.6x)"; bars ≥500 get white inside-bar text).
  - Right panel: error at 0.1%, bars >45% labelled inside.
  - Colour mapping (L142, L165): *aggressive* = dark red `#d62728`, *default* = light red. That is the inverse of fig1.
- `L191–228` **`fig3_kepler()` → paper Fig 7.**
  - Reads `kepler_multi_quarter.json`; plots `quarters[q].depths[d].median_error_pct` for Q2/5/9/17 at 5 depths (0.1–5%).
  - 6×4 in. `ylim(-0.2, 6.5)`.
  - Hard-coded annotation "Max spread: 1.5 pp at 0.1% depth" at `xy=(0, 5.2)`. The data agree (Q2 3.7, Q17 5.2).
  - UMI only, no comparison method.
- `L234–297` **`fig4_multi_mission()` → paper Fig 6.**
  - Three panels, 16×7 in, with hard-coded arrays for UMI default, UMI aggressive, welsch and biweight.
  - TESS panel: same numbers as fig1.
  - Kepler panel: UMI [11.5, 4.2, 1.1, 0.6, 0.3, 0.1], biweight [20.4, 14.6, 1.1, 0.6, 0.2, 0.1], etc.
  - K2 panel: 0.5/1/5% only. UMI [7.8, 4.7, 1.6], biweight [20.3, 12.4, 2.7].
  - Legend `fontsize=7`. `tight_layout()`. `ylim` 28/24/24.
  - No JSON is read (see 07-2).
- `L303–366` **`fig5_known_planets()` → paper Fig 5.**
  - Reads `known_planet_recovery_all.json`. Left panel: bars of `data["wins"]` (UMI 425, welsch 179, biweight 160, savgol 38), with an "Others combined" line at `sum(counts) - counts[0]`. That assumes UMI is index 0.
  - Right panel: recomputes a per-mission winner over **all** `per_planet` records (949), mapping `None→999` (L316–325; see 07-1). Legend labels use `n_tess` / `n_kepler` (81/721).
  - Suptitle hard-codes "802". The section banner comment at L301 still says "304 confirmed exoplanets" (stale). *(Added by verifier.)*
  - `umi_total` (L357) is computed and never used.
- `L372–419` **`fig6_asymmetry()` → paper Fig 2.**
  - Reads `asymmetry_10k_stars.json`. Left panel: error versus depth for α ∈ {1, 1.5, 2, 2.5, 3} at 7 depths (α=2 bold). `ylim(-0.5, 22)`.
  - Right panel: bars of `-bias_ppm`, labelled "Absolute Bias (ppm)", with a text label `f"{b} ppm"` that prints the *negative* value.
  - Grey line at 1000 ppm labelled "TESS noise floor" (L406–407), with no timescale or magnitude. The text sits at x=4.3, beyond the last bar.
- `L425–541` **`fig8_humi_comparison()`** (not in paper).
  - Left panel: hard-coded 7-method injection errors "from `wotan_vs_hierarchical.md`". H-UMI [16.8, 9.1, …]; UMI 15.7 at 0.1%; welsch 16.9; biweight 19.3. These wotan numbers differ from fig1 for the same stars and geometry (see 07-3, 07-12).
  - Right panel: hard-coded wins [468, 130, 97, 75, 23] over 793 planets, and median errors [21.5, 30.4, 38.2, 37.6, 59.8].
  - Annotations: "wotan combined" line and "TorchFlat methods: 598/793 (75%)".
  - Docstring says "801 (82 TESS + 720 Kepler)"; the panel title says "81 TESS + 712 Kepler".
- `L547–599` **`fig1_ld_injection()`.**
  - Reads `fig1_ld_injection.json` (1000 stars; batman quadratic limb darkening, u1=0.4, u2=0.2).
  - Plots `summary[m][d].median_err_pct` for 4 methods. Depth labels use `.2f` below 1%.
  - Local re-`import json`.
  - The "Super-Earths…" label is placed with a dead conditional `ax.get_ylim()[1]*0.95 if False else 68` (L588). Since the data max is 64.6%, the text lands just above the axes box.
  - `tight_layout()`.
- `L605–706` **`fig9_real_planet_tls()`** (never called).
  - Reads `real_planet_tls_recovery.json`: 8 methods × 949 planets, TLS detections.
  - Sorts methods by detection fraction. Three panels: total, by mission, and by depth regime (<0.1%, 0.1–1%, >1%), each taken from `summary[m][cat] = [det, total]`.
  - Data: biweight 276 > median 268 > welsch 264 > UMI 254 > lowess 242 > **H-UMI 233** > umi_agg 221 > savgol 206.
- `L712–809` **`fig14_weighted_lrt()`.**
  - Reads `weighted_lrt.json` (200 Kepler Q15 planets).
  - Builds MES/LRT arrays: `mes_vals` and `lrt_vals` (L723–725) are unused; the paired arrays are used.
  - Uses the false-alarm-matched LRT threshold `s["lrt_false_alarm_matched_threshold"]` = 5.343 (fallback 7.1) and the `*_matched_thr` counts. Data: both 57, MES-only 8, LRT-only 11, neither 124.
  - Panel A: Venn bars plus a text box, "MES total 65 (32.5%) / LRT total 68 (34.0%) / +3 (+4.6%)".
  - Panel B: LRT vs MES scatter, with the y=x line and both thresholds.
  - The suptitle's "threshold = 7.1" refers only to MES.
  - I verified that the per-planet `lrt` values ≥ 5.343 count to 68, so the scatter is in the same units as the threshold.
- `L815–892` **`fig15_multi_sector()`.**
  - Reads `multi_sector_tess.json` (200 TICs, ≥5 sectors; P = 20/30/50 d; depths 0.3% and 1%). 2×2 grid: detection % and median error % at each depth.
  - Key format `P{p:.0f}d_d{depth*100:.1f}pct`. Missing rows are plotted as 0.
  - The `det_pct` and `median_err_pct` branches (L869–878) are byte-identical.
  - Detection-rate panels use `ylim(85, 101)`, which truncates the bar baseline.
  - Panel D's y-label reads "Median Depth Error at 1.0%", unlike panel C.
- `L898–965` **`fig16_itls()`.**
  - Single-pass SDE detections come from `real_planet_tls_topn.json` (`detections_at_n[m]["1"]`); 3-pass iTLS comes from `itls_detection.json`. 724 planets.
  - Annotates the gains. Data: H-UMI +10 (+5%), UMI +9, biweight +13, welsch +12, consistent with the title's "~5%".
  - The title asserts "biweight still wins on SDE; gap is metric-bound, not removable".
- `L971–1094` **`fig13_metric_comparison()`.**
  - Three panels: TLS SDE@1 (192/208/223/217 of 724), MES at the known period (271/242/222/218 of **654/651/654/654**), and blind LRT (104/98/101/102 of 724, with median MES 7.23/6.54/5.39/5.40).
  - Hard-coded suptitle "Same 724 Kepler Planets" and hard-coded annotation boxes (L1035–1040, L1057–1061, L1084–1089). See 07-9.
  - Unused `bars` assignments.
- `L1100–1164` **`fig12_tier2_robustness()`.**
  - Line plots of `det_pct` versus flare count (0/5/20/50) and cosmic-ray count (0/10/50/200), for 200 TESS stars with a 0.3% limb-darkened transit at P = 3 d.
  - H-UMI values annotated. `ylim(70, 88)` with a reference line at 80.
  - Data range 76.5–82%. On 200 stars the binomial σ ≈ 2.8 pp, so every between-method difference is within ~1σ.
- `L1170–1240` **`fig11_tier1_stress()`.**
  - Four panels: long period (Kepler P = 5/10/15 d), grazing (b = 0.3–0.95), eccentric (e = 0–0.5), and two-planet (3 d + 7 d).
  - Bars of `det_pct` per method. `None` values are plotted as 0 and left unlabelled.
  - The third tuple element (e.g. `["P5d","P10d","P15d"]`) is unused.
  - The docstring says "detection rate + median depth error (two bars per config)", but only detection rate is plotted.
  - Data: H-UMI leads in most configs but is lowest at P = 10 d (92.0 vs 95.5).
- `L1246–1352` **`fig10_mes_detection()`.**
  - Reads `mes_analysis.json`. Sorts 8 methods by `pct`.
  - Panel A: counts. Panel B: TESS (82) and Kepler (572) split. Panel C: depth regimes, with shallow n = 483.
  - Uses `max()` over methods for the totals: 654, while UMI and UMI-agg have 651.
  - The suptitle hard-codes "724 Confirmed Exoplanets" (see 07-10).
  - Data: H-UMI 271 (41.4%), UMI 242, UMI-agg 241, biweight 222, welsch 218, median 213, lowess 196, savgol 172. In the shallow regime H-UMI finds 127 of 483 versus biweight's 84.
- `L1358–1473` **`fig9_tls_detection()`** (never called).
  - 200 TESS stars; depths 0.1/0.3/0.5/1%; TLS SDE ≥ 7 with a 1% period match.
  - Panel A: counts. Biweight has the most detections at every depth (128/154/169/185; at 1% welsch ties it on 185); H-UMI has the fewest (107/149/162/176).
  - Panel B: null false-alarm rate, from 16% (H-UMI) to 24% (biweight). It carries a hard-coded arrow annotation.
  - Panel C: "noise-corrected" = raw − `far * period_tol * n_stars`. That is at most 0.24 × 0.01 × 200 = 0.48 detections, so the panel is identical to A (see 07-11).
- `L1479–1572` **`fig17_crowded_field()`.**
  - Reads `crowded_field_blending.json`: 191 TICs, P = 5 d, true depth 5000 ppm, contamination c ∈ {0, 0.3, 1, 3}. The blend-percentage labels (23/50/75%) are correct.
  - Panel A: `det_pct`, with a truncated `ylim(85, 102)`.
  - Panel B: `median_rel_err_pct`, subtitled "H-UMI 2.3× better at c=3". Data: biweight 10.2 / H-UMI 4.41 = 2.31, correct.
  - Panel C: `median_mes`, subtitled "H-UMI leads at every level", which is false (07-7).
- `L1578–1655` **`fig18_crowdsap_kepler()`.**
  - Reads `crowdsap_kepler.json`: 426 Kepler Q15 planets binned by CROWDSAP. HIGH n = 388, **MED n = 31**, **LOW n = 7**.
  - Panel A: MES detection %, titled "H-UMI leads in every bin". In the LOW bin all four methods are tied at 16.7%.
  - Panel B: median depth error, titled "MED: H-UMI 17.7% vs biweight 40.2% = 2.3×". The data agree, but welsch (34.5%) is the better wotan comparator, and n = 31.
- `L1661–1722` **`fig19_phase1_ld_detector()`.**
  - Reads `ld_detector.json` (89 planets, 57 unique KICs) and `detection_floor.json` (515 planets, 381 KICs).
  - Panel A: box MES 40, LD-LRT 47, and "Detectable (MES_theo ≥ 7.1)", computed per KIC (22). The per-planet count is 27 (07-8).
  - Panel B: box-median depth error 17.5% vs WLS limb-darkened-template depth error 21.1%, with an automatic verdict "WLS WORSE".
  - The title hard-codes "+7 detections, +17.5%"; that matches the data.
- `L1725–1744` **`__main__`.** Calls 18 functions in a fixed order. It omits both `fig9_*` functions and has nothing for `fig7_weight_function`. There is no try/except, so if any `benchmarks/results` file is missing, the paper figures that follow it in call order are skipped.

**Issues:**

### 07-1 🔴 fig5 "Wins by Mission" counts 949 records, awarding all-failed planets to UMI (published Fig 5 is wrong)
**Verification:** ✅ Verified. I re-ran the L316–325 loop on the JSON and got TESS {welsch 39, UMI 35, biweight 7, savgol 1} and Kepler {UMI 498, biweight 162, welsch 161, savgol 46}, others = 416. There are 92 all-`None` records. Over the 802 valid records Kepler UMI is 390. `figures/fig5_known_planets.png` visibly shows ≈498 and "Others combined: 416". `overleaf/v2/fig5_known_planets.pdf` is byte-identical apart from CreationDate, and the caption (preprint L416–418) relies on it.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/07-1.py` runs a verbatim copy of the L316–325 loop on `results/known_planet_recovery_all.json`. There are 949 records (867 Kepler, 82 TESS) against `n_valid` 802. The loop gives Kepler {UMI 498, biweight 162, welsch 161, savgol 46} and TESS {welsch 39, UMI 35, biweight 7, savgol 1}, so 'Others combined' is 416 against 377 in the left panel. All 92 all-None records are Kepler, and `min` gives each of them to UMI as the first key. One refinement: 16 of the 108 extra Kepler UMI wins come from 55 partial-None records. Those records also add welsch +15, biweight +15 and savgol +8 on Kepler, plus a phantom savgol win on TESS (82 bars vs a legend of 81). The valid-only recount is Kepler UMI 390, biweight 147, welsch 146, savgol 38. The rendered `figures/fig5_known_planets.png` does show the ≈498 bar and 'Others combined: 416'. 🔴 is proportionate: the published headline bar is inflated by 28%. The qualitative caption 'UMI dominates on Kepler' still holds on valid data (390 vs 331 for all others).
- Location: [generate_figures.py:L316](../figures/generate_figures.py#L316)
- Evidence:
  ```python
  for p in data["per_planet"]:
      errs = {}
      for m in methods:
          v = p.get(f"{m}_err")
          errs[m] = v if v is not None else 999
      winner = min(errs, key=errs.get)
  ```
  `per_planet` holds 949 records, of which only 802 have all four errors. For the 92 records with every error `None`, all values are 999 and `min` returns the first key, `"UMI"`. Recount: TESS {welsch 39, UMI 35, biweight 7, savgol 1}, Kepler {**UMI 498**, biweight 162, welsch 161, savgol 46}, total 949. The published PNG/PDF shows Kepler UMI ≈ 498 and "Others combined: 416", while the left panel says UMI 425 and others 377. The legend states n = 721 Kepler, but the Kepler bars sum to 867. The paper caption (L416–418), "UMI dominates on Kepler", rests on this panel.
- Why it matters: This is a paper figure with an inflated headline bar: 498 against a correct 390. The right panel contradicts the left panel and `known_planet_summary.md`.
- Fix: Filter to planets where all methods are valid (`if any(p.get(f"{m}_err") is None for m in methods): continue`). Better still, read the per-mission wins that the benchmark itself writes. Break ties explicitly (see 07-32). Regenerate Fig 5.

### 07-2 🔴 fig4 (paper Fig 6) Kepler/K2 comparison numbers are hard-coded, have no backing data, and contradict `multi_mission.json`
**Verification:** ✅ Verified. `kep_data` and `k2_data` sit at L264–285. A grep of `benchmarks/`, `results/` and `docs/` finds no producer. `results/hierarchical/multi_mission_injection.json` has only UMI and H-UMI, with no biweight or welsch. The Q5 JSON gives 0.5% = 0.7, not 0.6. Caveat: `multi_mission.json` (03-30 21:17) predates v0.9.2's "Kepler fix", so it is stale rather than a reliable counter-measurement. The unbacked-literal finding does not depend on it. The same literals also feed paper **Table 2** (`tab:kepler`: 500/1000 ppm columns = 11.5/4.2, 6.3/3.3, 20.4/14.6, 20.6/8.6), the abstract's "14.6% to 4.2% on Kepler" (L44), and §3.4 L426–429.
**Independent recheck (2nd pass):** ◐ Partially — the core finding holds, but the numbers look correct, only unsaved, and the 'contradiction' carries no weight. `audit/_recheck/07-2.py` extracts `kep_data`/`k2_data` (L264/L280) via AST. A co-location scan of all 75 JSONs under `results/` and `benchmarks/results/` finds no file holding any Kepler/K2 welsch, biweight or aggressive row or depth column. The one K2-aggressive hit is a coincidence among TLS SDE/period values. `git grep` over every revision and a search of the Celix `data/results`, `docs` and `scripts` folders also find no producer. `multi_mission.json` is as quoted, but it has no producer, names no specific wotan method, and is plainly broken: K2 0.1% errors are 483–702%, and the K2 5% errors (10.5/17.6) exceed the 1% errors. It is not a meaningful counter-measurement. A CPU rerun on subsets used the `validate_kepler_quarters.py` loader and metric (P = 3 d, D = 3 h, median per-star |err|, CPU UMI fallback, wotan biweight/welsch). Kepler Q5 at 0.1% on the first 400 stars gave UMI 3.9 / biweight 13.7 / welsch 7.3, against the literals 4.2/14.6/8.6. At 0.05% on 110 stars it gave 8.7/18.7/18.4 against 11.5/20.4/20.6. K2 C5 at 0.5% on 80 stars (`07-2_k2_80_d005.out`) gave 9.1/21.0/17.1 against 7.8/20.3/17.2. So the literals behind Fig 6, Table 2 and the abstract's '14.6% → 4.2%' reproduce within subsample noise. What is missing is provenance, not correctness. Severity 🔴 is overstated; 🟠 fits better.
- Location: [generate_figures.py:L264](../figures/generate_figures.py#L264)
- Evidence: `kep_data = {"UMI default": [11.5, 4.2, …], "biweight": [20.4, 14.6, …]}` and `k2_data = {"UMI default": [7.8, 4.7, 1.6], … "biweight": [20.3, 12.4, 2.7]}`. The only multi-mission results file, `results/multi_mission.json`, gives Kepler 0.1%: umi 10.5 / wotan 36.6; K2 0.5%: 4.5 / 46.6; **K2 1%: umi 2.1 vs wotan 1.2**, where wotan is better; K2 5%: 10.5 / 17.6. No script in the repo writes those Kepler/K2 welsch, biweight or aggressive arrays (I grepped `benchmarks/`, `results/` and `results/hierarchical/`). Only the Kepler UMI-default column matches `kepler_multi_quarter.json` Q5, and even there 0.5% is 0.6 in the figure versus 0.7 in the JSON.
- Why it matters: The paper's §3.4 claims ("UMI 4.2% vs 14.6% biweight, 71% improvement"; "K2 7.8% vs 20.3%, 62%") cannot be regenerated. The only saved data disagree in sign at K2 1%.
- Fix: Rerun the Kepler Q5 / K2 C5 four-method comparison with a script that writes JSON, and make `fig4` read that JSON. Delete or clearly mark `multi_mission.json` as superseded (07-42).

### 07-3 🟠 Injection-recovery arrays hard-coded in three functions disagree with each other for the same experiment
**Verification:** ✅ Verified (severity adjusted: was 🔴). The literals at L41–49, L119–129 and L439–447 are as quoted. fig8's wotan values at 0.1/0.5/1/5% equal `method_comparison_1k.json` exactly, and at 0.05/0.3% they equal `method_comparison.md`, via `add_hier_to_wotan_comparison.py` L260–263. The paper-level harm (unbacked Table 1 / Fig 3 / Fig 4 numbers) is the same root cause as 07-24, which keeps 🔴. What this issue adds is that the non-paper fig8 disagrees with fig1, so it is 🟠.
- Location: [generate_figures.py:L41](../figures/generate_figures.py#L41), [L119](../figures/generate_figures.py#L119), [L439](../figures/generate_figures.py#L439)
- Evidence: fig1 (paper Fig 3) has `"welsch": [24.0, 18.5, 5.9, 1.8, 0.7, 0.1]` and `"biweight": [23.5, 20.5, 12.7, 5.1, 0.8, 0.1]`. fig8 has `"welsch": [24.0, 16.9, 5.9, 0.9, 0.3, 0.0]`, `"biweight": [23.5, 19.3, 12.7, 4.1, 0.4, 0.0]` and `"UMI": [22.3, 15.7, …]`. Both claim "1000 real TESS sector 6 stars, P=3d, D=3h". fig2 repeats fig1's values plus a `mean` 21.8 that matches only `method_comparison_1k.json`. No saved JSON reproduces the fig1 row: that JSON has UMI 12.7, welsch 16.9, biweight 19.3, median 19.4 (see 07-24).
- Why it matters: Paper Table 1, Fig 3 and Fig 4 depend on numbers that exist only as literals, and the repo's own H-UMI figure uses a different baseline. A referee who compares the two sees an unexplained 1.2–1.6 pp shift in the wotan baselines.
- Fix: Make one benchmark script write `results/injection_1k.json` containing every method and every depth, per-star arrays included. Load it in fig1, fig2 and fig8, and delete the literal arrays.

### 07-4 🟠 Paper Figure 1 (`fig7_weight_function.pdf`) has no generating code in the repository
**Verification:** ✅ Verified. `git log --all -S weight_function` returns nothing, and no `.py`/`.ipynb` outside `.venv` mentions it. The figure is not in `git ls-files`. `figures/` and `overleaf/v2/` copies have the same md5 (708e3d08…). `/Creator` is Matplotlib v3.10.8 and `/MediaBox` is 720×396 pt (10×5.5 in). I recomputed w(u=d/(5·0.6745σ)) at d = σ: 0.832 for α = 1 and 0.42 for α = 2, so the σ = 1000 ppm assumption holds. Paper L232–235 does state "~1000 ppm" in the text, so the assumption is hidden only inside the figure.
- Location: [generate_figures.py:L1725](../figures/generate_figures.py#L1725)
- Evidence: `__main__` jumps from `fig6_asymmetry()` to `fig8_humi_comparison()`. `git log --all -S weight_function` is empty, and no `.py`/`.ipynb` outside `.venv` mentions `weight_function`. The PDF metadata shows `/Creator (Matplotlib v3.10.8)`, so it was produced by an ad-hoc script. `figures/fig7_weight_function.pdf` and `overleaf/v2/fig7_weight_function.pdf` are identical (same md5) and untracked.
- Why it matters: R16 asks for larger fonts in *all* figures. This one can't be regenerated, and its annotation "Shallow transit (0.1% depth) w=0.83/0.41" hides the assumption σ = 1000 ppm, i.e. u = d/(c·0.6745σ) (R6/R7).
- Fix: Add `fig7_weight_function()`, roughly 25 lines computing `w(u)` for α = 1 and α = 2, and have it print the σ assumption in the caption text ("0.1% depth at σ = 1000 ppm per 2-min cadence").

### 07-5 🟠 Figures are drawn 1.3–2.8× larger than printed, so paper fonts shrink to 3–6 pt (R16)
**Verification:** ✅ Verified. The PDF `/MediaBox` values match figsize: fig4 1152×504 pt = 16×7 in, fig2 1008×396, fig1 648×720, fig6 864×432, fig5 792×432, fig3 432×288. The class is `aastex631` `twocolumn`, with `\textwidth` for figure* and `\columnwidth` for fig3. Arithmetic: 7 pt × 7.1/16 = 3.1 pt; 7.5 × 7.1/14 = 3.8 pt; 8 × 3.4/6 = 4.5 pt. The ~7.1 in / 3.4 in widths are nominal AASTeX values and were not measured from the compiled PDF.
- Location: [generate_figures.py:L14](../figures/generate_figures.py#L14)
- Evidence: `"legend.fontsize": 8.5, "xtick.labelsize": 9` combined with `figsize=(16, 7)` (fig4), `(14, 5.5)` (fig2), `(12, 6)` (fig6) and `(9, 10)` (fig1). Explicit `fontsize=7` for fig4's legend (L258) and `fontsize=7.5` for fig2's bar labels (L157–162). Scale factors and printed sizes are in the table above: Fig 6 legend ≈ 3.1 pt, Fig 4 bar labels ≈ 3.8 pt, Fig 7 annotation ≈ 4.5 pt. Fig 3 is 9×10 in, so at text width it prints ~7.9 in tall.
- Why it matters: Referee R16 explicitly asks for larger fonts ("e.g., see Figure 6").
- Fix: Draw at the printed size: `figsize=(7.1, h)` for `figure*` and `(3.4, h)` for `figure`. Set `rcParams` to ≥ 8 pt for ticks and legends, and 9 pt for labels. Drop suptitles, since captions carry that information. Give Fig 3 a landscape aspect (7.1×3.5 in).

### 07-6 🟠 Planet-size labels with no stellar radius (R13/R15)
**Verification:** ✅ Verified. L88–90, L170, L490–492, L587–590 and L1344 are all as quoted. With Rp = 109.1·√δ R⊕ I get 2.44 / 3.45 / 5.97 / 7.71 R⊕; 1.25–1.7 R⊕ gives 131–243 ppm, and a Neptune gives 0.126%, matching R13/R15. Paper captions L374 and L386 and Table 1's caption (L310, "1000 ppm (super-Earth-scale)") repeat the labels.
- Location: [generate_figures.py:L88](../figures/generate_figures.py#L88)
- Evidence: `ax.axvspan(-0.3, 3.3, …); ax.text(1.5, 53, "Super-Earths & Sub-Neptunes", …)` shades 0.05–0.5% depth. Other instances: fig2 `ax2.set_title("Accuracy at Super-Earth Depths")` for 0.1% (L170); fig8 L490–492 and fig1_ld L587–590 shade 0.05–0.3%; fig10 panel C says "shallow = super-Earths" for depths below 0.1% (L1344). For a 1 R☉ host, Rp = 109.1·√δ R⊕ gives 0.05% → 2.44 R⊕, 0.1% → 3.45, 0.3% → 5.97, 0.5% → 7.71. A 1.25–1.7 R⊕ super-Earth is 130–240 ppm. A Neptune (3.88 R⊕) is 0.126%, as the referee notes.
- Why it matters: These are the exact labels R13 and R15 object to.
- Fix: Remove the categorical labels, or add a secondary top axis giving Rp for stated R⋆ values (e.g., 1.0 and 0.5 R☉) and state the assumption in the caption.

### 07-7 🟠 fig17 annotations contradict the plotted data
**Verification:** ✅ Verified from `crowded_field_blending.json`. Median MES at c=0: H-UMI 144.4 is lowest (biweight 147.4, UMI 149.1, welsch 150.3). At c=0.3, H-UMI's 134.4 is third of four; biweight's 133.2 is below it. Depth error at c=0: H-UMI 6.29 is worst and UMI 4.85 best. UMI is best at c = 0, 0.3 and 1.0. At c=3, H-UMI's detection rate is 93.7 vs UMI 95.3. Non-paper figure.
- Location: [generate_figures.py:L1563](../figures/generate_figures.py#L1563)
- Evidence: Panel C subtitle `"(higher = better, H-UMI leads at every level)"`. Median MES from `crowded_field_blending.json`: c=0: H-UMI 144.4 < biweight 147.4 < UMI 149.1 < welsch 150.3, so H-UMI is *last*. c=0.3: H-UMI 134.4 < UMI 136.5 < welsch 137.7. The suptitle (L1507) says "H-UMI's depth-accuracy advantage widens with contamination", yet at c=0 H-UMI has the *worst* depth error (6.29% vs UMI 4.85%) and UMI is best at c = 0, 0.3 and 1.0. At c=3, H-UMI's detection rate (93.7%) is below UMI's (95.3%).
- Why it matters: The figure text asserts the opposite of its own bars.
- Fix: Compute the annotations from the data (e.g., `leader = max(methods, key=…)`). Replace the claim with the true statement: "H-UMI's depth advantage appears only at c ≥ 1".

### 07-8 🟠 fig19 "Detectable" bar counts stars, not planets, and both detectors exceed it
**Verification:** ✅ Verified. The code's logic gives 22, from 57 KICs. Keying on (kic, round(period, 3)) matches all 89 planets and gives 27 above the floor. Worse, 19 of the 40 box-MES detections are planets the floor model marks `below_floor`, which reinforces the calibration concern.
- Location: [generate_figures.py:L1671](../figures/generate_figures.py#L1671)
- Evidence:
  ```python
  cohort_kics = {r["kic"] for r in ld["per_planet"]}
  floor_by_kic = {r["kic"]: r for r in floor["per_planet"]}
  n_below = sum(1 for k in cohort_kics if floor_by_kic.get(k, {}).get("below_floor", False))
  n_above = len(cohort_kics) - n_below
  ```
  The cohort has 89 planets on 57 KICs. `floor_by_kic` keeps only the last planet per KIC (515 planets on 381 KICs). The code yields 22, a count of stars. Matching on (kic, period) gives **27 planets**. Both box-MES (40) and LD-LRT (47) exceed the "theoretically detectable" 27.
- Why it matters: The grey bar is wrong. Detections exceeding the theoretical ceiling mean either the floor model is wrong or the MES/LRT values are inflated (for example, underestimated σ). That bears directly on R1/R2/R17: detection statistics need null calibration.
- Fix: Key on `(kic, round(period, 3))`. Investigate why detections exceed the floor before showing this panel.

### 07-9 🟠 fig13 has hard-coded, partly wrong annotations and overclaims
**Verification:** ✅ Verified. Blind LRT detections are H-UMI 104, UMI 98, biweight 101, welsch 102, so "+3" is correct only against biweight, and +2 against the best wotan. "+34% median MES" is correct (7.23/5.40). MES totals are 654/651/654/654. `benchmarks/tls_lrt_blind.py` L1–13 confirms an argmax over a (P, T0) grid, i.e. a GLRT with a fixed 7.1 threshold. The "+22%" MES box (L1057) is 271/222 = 1.22, so it is correct.
- Location: [generate_figures.py:L1085](../figures/generate_figures.py#L1085)
- Evidence:
  - `"H-UMI wins on count (+3)\nAND on signal quality\n(+34% median MES)"`: the data give H-UMI 104, welsch 102, biweight 101, so +2 against the best wotan method.
  - Suptitle `"Detection-Metric Comparison on the Same 724 Kepler Planets"` (L1013): the MES panel totals are 654 (H-UMI, biweight, welsch) and 651 (UMI).
  - Panel C title `"(unbiased Neyman-Pearson optimal detector)"` (L1074): a grid-maximized box LRT with unknown (P, T0) is a GLRT, not NP-optimal. Its 7.1 threshold is not calibrated against a per-method null distribution.
  - Panel A labels TLS SDE "BIASED" (L1030) and asserts "SDE penalizes H-UMI for preserving real residual signal" (L1036) without any demonstration.
- Why it matters: A +2/724 difference (0.3%) is far inside Poisson noise (±10). Uncalibrated thresholds let a detrender that under-estimates σ "win" (R17).
- Fix: Compute every annotation from the data. Apply per-method false-alarm-matched thresholds, as fig14 already does. Report binomial or McNemar significance. Drop the "NP-optimal" and "BIASED" wording.

### 07-10 🟡 fig10 suptitle hard-codes "724" but the data cover 654 (651 for UMI variants)
**Verification:** ✅ Verified (severity adjusted: was 🟠). The L1287 title says 724. `mes_analysis.json` totals are 654 (82 + 572), and 651 (82 + 569) for umi and umi_agg. `tot_planets` (L1280) is unused. The denominators differ by only 3 planets, and this is a non-paper figure, so it is a label error rather than a result-changing one.
- Location: [generate_figures.py:L1287](../figures/generate_figures.py#L1287)
- Evidence: `f"MES-based Recovery (Kepler TPS Standard): 724 Confirmed Exoplanets, MES ≥ 7.1\n"`, but `mes_analysis.json` gives totals of 654 (82 TESS + 572 Kepler) and 651 for `umi`/`umi_agg`. Also `tot_planets = max(...)` (L1280) is computed and unused, and the per-method percentages use different denominators.
- Why it matters: The title is wrong, and the methods are not compared on an identical planet set.
- Fix: Restrict to the planets valid for all methods, and title with `len(common)`.

### 07-11 🟠 Detection figures where wotan wins are defined but never rendered; fig9 panel C is a no-op "correction"
**Verification:** ✅ Verified. Neither `fig9_*` is in `__main__` (L1725–1744), and no `figures/fig9*` file exists. `real_planet_tls_recovery.json` gives biweight 276, median 268, welsch 264, umi 254, lowess 242, humi 233, umi_agg 221, savgol 206 of 949. `tls_detection_merged.json` at 0.1% gives biweight 128, welsch 124, umi 122, humi 107. With `period_tolerance` 0.01 and n = 200, the largest `far` (0.24) gives expected_fp = 0.48.
- Location: [generate_figures.py:L1455](../figures/generate_figures.py#L1455)
- Evidence: `fig9_real_planet_tls` (L605) and `fig9_tls_detection` (L1358) are absent from `__main__`, and no `fig9_*.pdf/png` exists. Their data show TLS recovery of 949 real planets: biweight 276, welsch 264, UMI 254, **H-UMI 233**. On 200 injected stars at 0.1%: biweight 128, UMI 122, **H-UMI 107**. In fig9, `expected_fp = far * period_tol * n_stars  # very conservative` gives ≤ 0.48, so panel C equals panel A. It is labelled conservative when it is actually negligible.
- Why it matters: For R1/R2 the complete detection picture matters. Showing only the MES/LRT figures, where H-UMI leads, while suppressing the SDE figures reads as selective reporting. That is especially so for UMI, the paper's actual method, which trails biweight on TLS (254 vs 276).
- Fix: Either render and report `fig9_real_planet_tls` alongside fig13, or delete both functions. Replace the panel C heuristic with a proper null-injection false-alarm calibration.

### 07-12 🟠 fig8 mixes runs, uses stale medians, and has an inconsistent docstring
**Verification:** ✅ Verified. Over the 793 five-method-valid planets (81 TESS + 712 Kepler) the medians are 20.1 / 29.2 / 37.6 / 36.9 / 59.8, and there are 11 exact ties. Wording corrected below: the file's own `methods` list (`["HUMI","biweight","welsch","savgol"]`) puts biweight before welsch and *does* reproduce 97/75. The figure's display order (welsch before biweight) would give 100/72. The docstring's "801" is the file's `n_valid_all5`, which is really the 4-method (UMI-excluded) valid count: 81 TESS + 720 Kepler.
- Location: [generate_figures.py:L510](../figures/generate_figures.py#L510)
- Evidence:
  - `planet_errors = [21.5, 30.4, 38.2, 37.6, 59.8]  # median error %`. Recomputing from `known_planet_recovery_all_methods.json` over the 793 five-method-valid planets gives H-UMI 20.1, UMI 29.2, welsch 37.6, biweight 36.9, savgol 59.8.
  - The wins [468, 130, 97, 75, 23] reproduce only with tie order H-UMI > UMI > biweight > welsch (11 exact ties), which is consistent with the file's `methods` order. With the figure's own welsch-before-biweight order, the counts are welsch 100 and biweight 72. *(Verifier correction: the original text attributed 100/72 to "the file's own method order".)*
  - The docstring (L429–431) says 801 planets (82 + 720); the panel says 793 (81 + 712).
  - The left panel pairs a fresh UMI/H-UMI run with historical wotan numbers (see `add_hier_to_wotan_comparison.py` L253–263).
  - "TorchFlat methods: 598/793 (75%)" (L531) sums two in-house variants against three wotan entries.
- Why it matters: Silent drift between figure literals and the data.
- Fix: Compute wins and medians from the JSON with an explicit tie rule. Report "H-UMI vs best-of-wotan" pairwise instead of combined win shares.

### 07-13 🟠 No uncertainties anywhere; truncated axes exaggerate differences within noise
**Verification:** ✅ Verified. There are no `errorbar`, `fill_between`, `yerr` or `xerr` calls anywhere in the file. Truncated baselines are at L886, L1529 and L1155. fig12 data run from 76.5 to 82.0%, and σ = √(0.8·0.2/200) = 2.8 pp. fig14's discordant pairs are 11 vs 8, with exact McNemar p = 0.648.
- Location: [generate_figures.py:L886](../figures/generate_figures.py#L886)
- Evidence: `ax.set_ylim(85, 101)` (fig15 bars), `axes[0].set_ylim(85, 102)` (fig17 bars, L1529), `ax.set_ylim(70, 88)` (fig12, L1155). None of the 20 figures draws an error bar or confidence interval. In fig12 the between-method range is 1–4 pp with binomial σ ≈ 2.8 pp (n = 200). In fig14 the +3 net gain is 11 vs 8 discordant pairs (McNemar p ≈ 0.65).
- Why it matters: Bar charts with non-zero baselines visually inflate differences that are not significant.
- Fix: Start bar axes at 0, or switch to point-and-interval plots. Add Wilson intervals for rates and bootstrap intervals for medians.

### 07-14 🟠 fig1_ld_injection error floor (~17% at 5% depth for every method) is a metric-definition artifact
**Verification:** ✅ Verified. At 5% the JSON gives humi 16.7, umi 16.6, welsch 17.0 and biweight 17.5. `measure_depth` (L109–122) returns the median in/out difference. The summary (L294–304) computes `|rec − d|/d` against the geometric depth `d`, while the injected model is a quadratic-LD batman curve (L100–105). A method-independent 17% floor at 5% depth, where noise is negligible, can only come from this template mismatch. I did not re-run batman to get the exact value.
- Location: [generate_figures.py:L580](../figures/generate_figures.py#L580)
- Evidence: The x-axis is "Injected Transit Depth (geometric)". The data at 5% depth: H-UMI 16.7, UMI 16.6, welsch 17.0, biweight 17.5. The benchmark's `measure_depth` (`benchmarks/ld_injection_depth.py` L108–122) returns `median(out) − median(in)` of a limb-darkened batman transit, compared against `(Rp/Rs)²`.
- Why it matters: A 17% "error" that is independent of the detrender is a bias between box and limb-darkened depth, not detrending damage. Presenting it as "Depth Recovery Error" misattributes it, which is the same concern as R11.
- Fix: Compare against the injected model's own box-equivalent depth (median of `model` in-transit), or fit the limb-darkened model. Plot the signed bias and the scatter separately.

### 07-15 🟡 fig2 title, colour inversion and stale comment; fig1 title count
**Verification:** ✅ Verified. L139, L134, L142/L165 and L82 are as quoted. Correction to the evidence: the paper's Fig 4 caption says both "fastest method with useful accuracy" (L384) *and* "UMI is simultaneously the fastest and most accurate method at this depth" (L386–387). The second clause repeats the overclaim, and UMI default at 15.8 is not the most accurate at 0.1%, because UMI aggressive has 11.3.
- Location: [generate_figures.py:L139](../figures/generate_figures.py#L139)
- Evidence: `"UMI: Fastest AND Most Accurate at Shallow Transit Depths"`, while savgol is 2 ms against UMI's 3.4 ms (the paper caption correctly says "fastest method with useful accuracy"). `# Cap huber at 550 for display` (L134): there is no huber. Colours at L142/L165 make *aggressive* dark red, whereas fig1 makes *default* dark red. fig1's title "UMI vs 6 Methods" (L82) conflicts with the caption's "5 comparison methods".
- Fix: Retitle the figure and delete the comment. Define one module-level `COLORS`/`LABELS` map, currently duplicated in 13 functions.

### 07-16 🟡 fig6 "TESS noise floor" line has no timescale or magnitude; bias labels have the wrong sign for the axis
**Verification:** ✅ Verified. The line and label are at L406–407, and L412–414 prints `f"{b} ppm"` with negative `b` above positive bars. The "Tmag ≈ 12.8 at 1 h" figure comes from R6 (`audit/referee_report.md` L44).
- Location: [generate_figures.py:L406](../figures/generate_figures.py#L406)
- Evidence: `ax2.axhline(y=1000, …); ax2.text(4.3, 1020, "TESS noise floor", …)` and `f"{b} ppm"` (prints "-451 ppm" on an "Absolute Bias" axis).
- Why it matters: R6/R7 ask for a timescale. 1000 ppm per 2-min cadence corresponds to T ≈ 12, and 1000 ppm per hour to T ≈ 12.8 (per the referee). It is not a "floor".
- Fix: Label it "σ₂ₘᵢₙ ≈ 1000 ppm (T≈12)". Better, plot bias in units of σ, since it is ≈ 0.43σ at α = 2 (see 07-20).

### 07-17 🟡 Stale docstrings, dead code, repeated imports
**Verification:** ✅ Verified. There are 14 `import json` lines (L6 plus 13 local ones). The other items are at L4, L588, L869–878, L1173, L357, L723–725, L1280 and L1179–1187 (the unused 3rd tuple element), all confirmed.
- Location: [generate_figures.py:L1](../figures/generate_figures.py#L1)
- Evidence:
  - The module docstring lists `fig3_kepler_consistency.pdf` and only 3 outputs.
  - `ax.get_ylim()[1] * 0.95 if False else 68` (L588).
  - Identical if/else branches (L869–878).
  - fig11's docstring promises depth-error bars (L1173).
  - Unused `umi_total` (L357), `mes_vals`/`lrt_vals` (L723–725), `tot_planets` (L1280), and the unused third tuple element in fig11's `scenarios`.
  - `import json` repeated inside 13 functions (already imported at L6).
- Fix: Delete them.

**Improvements:**
- Separate what the paper needs from exploration. Keep a lean `paper_figures.py` (7 functions, all reading JSON) and move or delete the H-UMI drafts. Delete `fig9_*` unless they are reported.
- Replace every literal array with a JSON load. Generate every annotation string from data; this alone would have prevented 07-7, 07-9, 07-10 and 07-12.
- Put one `COLORS`, `LABELS`, `MARKERS` and `BENCH` definition at module level. Add one `grouped_bars(ax, xs, series)` helper to replace the ~10 copies of the offset-bar loop.
- Add a `--only figN` CLI flag, and wrap each call so that a missing `benchmarks/results` file does not abort the paper figures.
- Science: plot the signed bias and the robust scatter separately, not just median |error|; this addresses R11. Stratify every injection figure by Tmag (Kepler Kp) bins (R6/R7). Express the bias in σ units. Add a planet-radius secondary axis with a stated R⋆.

**Paper / referee relevance:**
- R16: font table above. The worst cases are paper Fig 6 (`fig4`) and Fig 4 (`fig2`).
- R15/R13: 07-6. Paper Fig 3 (`fig1`) is the figure R15 refers to.
- R11: paper Fig 2 (`fig6`) plots median |error|. For noise-limited depths, |error| ∝ σ_depth/δ, so larger relative error at shallow depth is expected. Show the signed bias and the scatter.
- R7/R6: `fig6`'s "TESS noise floor" (07-16) and fig7's σ = 1000 ppm assumption (07-4).
- R1/R2: fig10–fig19 are real detection experiments. But they have fixed-geometry injections (P = 3 d), no magnitude stratification, no false-alarm-calibrated thresholds (except fig14), and unfavourable SDE results left unrendered (07-11). They concern H-UMI, not the UMI of the paper.
- R9/R17: fig6's right panel is the source of "−451 ppm". See 07-20 and 07-43: it is ≈ −0.43σ and depends on the star type.

---

## `results/README.md` — 72 lines — modified (uncommitted)

**Role:** An index of `results/`: the hardware, software and seed environment, the data sources, the commands to reproduce, and which files are "current".

**Walkthrough:**
- `L1–3` Title; "All results generated on AMD Radeon RX 9060 XT".
- `L5–12` Reproducibility block. Commit "v0.9.21 (current release)", an uncommitted change from "`ebd7cba` (v0.9.1 base) + Phase 1-3 fixes (pending commit)". GPU and ROCm 7.2; CUDA tested on a GTX 1650 Ti; CPU 12-core with 64 GB; "Python 3.13, PyTorch 2.9.1+rocmsdk20260116". Seeds "typically 42 or 12345".
- `L14–17` Data sources, all from MAST:
  - TESS sectors 1 and 6–12, PDCSAP FITS from `archive.stsci.edu/missions/tess/`, i.e. SPOC 2-min target-pixel light curves.
  - Kepler Q2/5/9/17 long cadence: 76,243 files.
  - K2 Campaign 5 long cadence: 21,008 stars.
- `L19–38` "Reproducing Results" commands: `compare_methods.py`, `validate_known_planets.py` (the diff changed "304" to "802"), `validate_kepler_quarters.py`, `validate_asymmetry.py` "(10,000 stars)", `validate_multisector.py` "(sectors 6, 7, 12)".
- `L40` "each script is self-contained, loads data from `data/` directory".
- `L44–54` "Current Results": the 8 accuracy JSONs with one-line descriptions. The diff updates `known_planet_recovery_all.json` from "304 (96 TESS + 208 Kepler)" to "802 (81 + 721)".
- `L56–64` The analysis markdown files (`speedup_comparison.md`: "154/sec full pipeline, 37x vs wotan").
- `L66–68` Example PNGs.
- `L70–72` "All old/superseded result files have been deleted." The diff removed the "Old Results" section that documented the 5 now-deleted JSONs.

**Issues:**

### 07-18 🟠 "Reproducing Results" commands are broken or produce different files
**Verification:** ✅ Verified. `compare_methods.py` and `validate_known_planets.py` are absent from `benchmarks/`. `bench_all_methods.py` L226 writes `method_comparison_1k.json`. `validate_asymmetry.py` L136–137 (500/500) writes `asymmetry_validation.json` (L303). `validate_multisector.py` L34 (500) writes `multisector_validation.json` (L223). `validate_large_sample.py` (N_STARS = 2000) writes both `_2k` files. The Celix paths are as cited; for `test_systematic.py` they are L25–27, with catalogs at L29–30.
- Location: [README.md:L25](../results/README.md#L25)
- Evidence:
  - `python benchmarks/compare_methods.py` does not exist. The real producer of `method_comparison_1k.json` is `benchmarks/bench_all_methods.py` (L226).
  - `python benchmarks/validate_known_planets.py` does not exist. The producer is `benchmarks/rerun_planets.py` (L176), and even that no longer reproduces the file (07-40).
  - `validate_asymmetry.py  # (10,000 stars)` uses `N_TRAIN = 500; N_TEST = 500` and writes the **deleted** `asymmetry_validation.json` (L303). No script writes `asymmetry_10k_stars.json`.
  - `validate_multisector.py` uses `N_STARS = 500` and writes the deleted `multisector_validation.json` (L223). The 2k file comes from `validate_large_sample.py`.
  - L40, "loads data from `data/` directory": `bench_all_methods.py` L23, `rerun_planets.py` L9–10, `validate_large_sample.py` L27–29 and `test_systematic.py` L25–26 read `C:/Users/USER/Desktop/Website/trips-section/Celix/data/...`.
- Why it matters: None of the paper's headline tables can be regenerated by following the README.
- Fix: Replace the list with a verified table mapping each output file to its script, command, seed and data path. Parameterize data paths through a single environment variable.

### 07-19 🟡 Metadata in the README contradicts the files it indexes
**Verification:** ✅ Verified. L7 was changed in the working tree from "`ebd7cba` … (pending commit)" to "v0.9.21". L54 says "(first 2 depths)", but the JSON has 4. L50 says "343 configs", 70 of which are empty. `results/hierarchical/` is untracked and not listed. The Python 3.13 vs `.venv312` point is weak: the results may have been produced in a different environment.
- Location: [README.md:L7](../results/README.md#L7)
- Evidence:
  - "Commit: v0.9.21": `method_comparison_1k.json` and the markdown files are modified and uncommitted, and `results/hierarchical/` (25 files) is untracked and not mentioned.
  - "Python: 3.13": the project venv is `.venv312`.
  - L54 describes `method_comparison_1k.json` as "(first 2 depths)", but it holds 4 depths, and its values conflict with `method_comparison.md` (07-24).
  - L50 describes the injection grid as "343 configs", but 70 of them have `n_valid = 0` (07-38).
- Fix: Correct these lines and add a "known inconsistencies" note until the numbers are regenerated.

**Improvements:** Generate this README from a manifest (a small JSON of file → script → date → commit) instead of maintaining it by hand.

**Paper / referee relevance:** R10: L15–17 are the only place the light-curve products are identified. TESS is SPOC 2-min PDCSAP from `/missions/tess/`; Kepler is long-cadence PDCSAP (`rerun_planets.py` L95 reads `PDCSAP_FLUX`); K2 is C5 long cadence. The paper should state these and cite SPOC (Jenkins et al. 2016), PDC (Smith et al. 2012; Stumpe et al. 2012, 2014) and the Kepler/K2 pipelines. Known-planet "published depths" come from the TOI catalog (TESS) and the KOI cumulative table's `koi_depth` (Kepler) (`rerun_planets.py` L52, L61).

---

## `results/theoretical_analysis.md` — 179 lines — tracked-clean

**Role:** A theory note on the asymmetric bisquare: definition, influence function, breakdown point, Hampel class, asymptotic efficiency and bias. It is the source of paper §2.5, "Theoretical Properties" (L210–224).

**Walkthrough:**
- `L1–26` §1 Weight function. `u = (x−T)/(c·MAD)` with c = 5. Asymmetry via `u_eff = α·u` for u < 0, with **α = 1.5**. Rejection thresholds: upward +5 MAD = +3.37σ; downward −3.33 MAD = −2.25σ. The arithmetic is correct for MAD and α = 1.5, but the code has used upper-RMS × 0.6745 and α = 2.0 since v0.9.1.
- `L28–58` §2 Influence function. `IF(x) = w(u)(x−T)/E[w + w′u]`, piecewise ψ. It is described as bounded and redescending. "Peak positive influence at u ≈ 0.45" is correct (1/√5). "Peak negative at u ≈ −0.30" is correct for α = 1.5; at α = 2 it is −0.22. The IF is evaluated as if T were Fisher-consistent, but the estimator is biased at symmetric F.
- `L60–108` §3 Breakdown point.
  - Claims 50% for the symmetric bisquare.
  - Monte Carlo: 200 trials, N = 361, Gaussian noise; "breaks" means bias > 10% of the contamination depth.
  - A "constant +0.19σ upward bias" is subtracted to give a "corrected" table: 3σ → biweight 25% vs UMI 40%; 5σ 40/40; 10σ 50/50; 50σ > 50%.
  - "Real-world context": a transit is "15–60 points = 4–17% of the window".
- `L110–139` §4 Hampel classification: redescending with asymmetric rejection, continuous at 0. Claims novelty ("to our knowledge… not been applied").
- `L141–159` §5 ARE. "c = 4.685 → 0.95; c = 5.0 → 0.96". `ARE_UMI ≈ ARE_biweight·(1−δ)` with `δ ≈ (Φ(−1/α) − Φ(−1))·weight_loss ≈ 0.01`, giving "ARE_UMI ≈ 0.95".
- `L161–179` §6 Bias. Measured on 200 flat TESS stars: median −208 ppm, **mean −1034 ppm**. Correctable by subtraction. Upper-RMS "improves accuracy at every transit depth without any loss".

**Issues:**

### 07-20 🔴 The ARE claim (≈ 0.95, "1% loss") is wrong by about 2× for the implemented estimator
**Verification:** ✅ Verified independently. My own quadrature (fixed k, biased root of E[ψ] = 0) reproduces every table entry: k = 5σ gives 0.961/0.883/0.735/0.414, and k = 3.373σ gives 0.840/0.653/0.437/0.152, with bias 0/0.191/0.429/0.956σ. My own 4000-trial CPU Monte Carlo of `umi.py` L152–191 (median start, upper-RMS × 0.6745, 5 iterations, N = 361) gives efficiency 0.80/0.55/0.43/0.44 and bias 0.002/0.189/0.407/0.804σ. `umi.py` L175 is confirmed. Paper L213–215 repeats the 95% claim.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/07-20.py` has two parts. (A) Quadrature of ψ = r·w(u_eff) at the biased root. The sanity check k = 4.685σ, α = 1 gives 0.950. k = 5σ gives 0.961/0.883/0.735/0.414. The implemented k = 5·0.6745 = 3.3725σ gives 0.840/0.653/0.437/0.152, with bias 0/0.191/0.429/0.956σ, exactly the auditor's table. (B) A 4000-window Monte Carlo through the real `torchflat.umi.umi_detrend` CPU fallback (W = 361, Gaussian noise) gives variance efficiency 0.817/0.553/0.433/0.463 and bias +0.004/+0.192/+0.410/+0.808σ. At α = 2 the UMI/mean variance ratio is 2.31, and the ratio to symmetric UMI is 1.89. The float32 default path is identical (0.433). k = cval·0.6745·upper_rms is confirmed in both `umi.py` L175 and `csrc/umi_kernel.cu` L218. The document's '1%' was written for α = 1.5, where the truth is 0.653 (a 22% loss against symmetric at the same k), so even that claim is wrong. The paper (L213–215) states it for the α = 2 default. 🔴 is proportionate: it is a false theoretical claim in the paper, off by 2.2× at the default α.
- Location: [theoretical_analysis.md:L146](../results/theoretical_analysis.md#L146)
- Evidence: "For the standard bisquare with c=5.0: ARE ≈ 0.96 … So ARE_UMI ≈ 0.95." But §1 of the same file (L25) says `+5 MAD = +3.37 sigma`, and the code scales with `upper_rms * 0.6745` (`torchflat/umi.py` L175), so the tuning constant is k ≈ 3.37σ, not 5σ. I recomputed ARE = σ²/AV with AV = k²E[ψ²]/E[ψ′]², evaluated at the biased root of E[ψ] = 0 (Gaussian quadrature):

  | α | k = 5σ | k = 3.37σ (implemented) | location bias (k = 3.37σ) |
  |---|---|---|---|
  | 1.0 | 0.961 | **0.840** | 0 |
  | 1.5 | 0.883 | **0.653** | +0.191σ |
  | 2.0 | 0.735 | **0.437** | +0.429σ |
  | 3.0 | 0.414 | **0.152** | +0.956σ |

  A 4000-trial Monte Carlo of the actual code path (N = 361, median start, upper-RMS scale, 5 iterations) gives efficiency 0.82 / 0.56 / **0.43** / 0.44, with bias +0.00 / +0.19 / **+0.41** / +0.81σ. The +0.19σ at α = 1.5 matches the `breakdown_point.json` Monte Carlo (0.174–0.183σ), which validates the model. The δ formula at L156 is not a derivation: `weight_loss` is undefined.
- Why it matters: Paper L213–215 repeats "asymptotic relative efficiency at approximately 95% of the Gaussian MLE, with only 1% loss". In truth the trend estimate's variance at α = 2 is ~2.3× that of a running mean, and ~1.9× that of the symmetric bisquare at the same c. That extra trend noise feeds directly into detection statistics (R17).
- Fix: Replace §5 and the paper sentence with the computed table, or an equivalent Monte Carlo, and state the efficiency cost of α explicitly.

### 07-21 🟠 "Real-world context" understates the fraction of the window a transit occupies (R3)
**Verification:** ✅ Verified (severity adjusted: was 🔴). 90/361 = 25% and 180/361 = 50%. The injection-grid table reproduces exactly: at 5 h, 21.7–33.0% for depths ≤ 0.5%; at 8 h, 56.5–78.0%. That grid ran at α = 1.5 (`injection_grid_umi.py` L61). The wrong "never occurs" statement is only in `theoretical_analysis.md`. Paper §4.2 (L504–513) already says UMI underestimates depth beyond ~5 h and recommends a window of 2–3× the duration. So this is a misleading internal document plus an R3-framing issue, not an invalid published claim. The paper's §2.5 breakdown claim is handled in 07-22. The "6 h ≈ 90th percentile" figure comes from R3's "90% below 6.6 h".
- Location: [theoretical_analysis.md:L103](../results/theoretical_analysis.md#L103)
- Evidence: "A transit in a 361-point window occupies 15-60 points = 4-17% of the window… Neither breaks until 25-50% of the window is contaminated, which never occurs with real transits." At 2-min cadence, 15–60 points is only 0.5–2 h. The benchmarks' own 3 h injection is 90/361 = **25%**. A 6 h transit (roughly the 90th percentile of durations per R3) is **50%**. `injection_grid_umi.json` (0.5 d window) confirms the failure: median |error| at 5 h is 21.7–33.0% for depths ≤ 0.5%, and at 8 h it is 56.5–78.0% at *all* depths, including 5%.
- Why it matters: The paper's R3 response depends on this. The breakdown regime is reached by ordinary transit durations, not "never".
- Fix: Rewrite using the observed duration distribution (the NASA Exoplanet Archive PS table cited by the referee). Quote the injection-grid duration results, and recommend window ≥ 3 × duration.

### 07-22 🟠 Breakdown table does not match its data file (the "corrected" 40% is the raw value)
**Verification:** ✅ Verified. Applying the 10% rule to `breakdown_point.json` gives: biweight 15/25/40/50/>50%; UMI raw 2/40/40/50/>50%; UMI corrected (b₀ = the 2%-fraction bias, 0.174–0.183σ, or 0.19σ) 15/30/40/50/>50%. `test_breakdown.py` L19 (`n_iter=10`), L27–41 (CPU path, scale = c·raw MAD = 3.37σ) and L75–76 (`asym=1.0` vs `1.5`) are confirmed. Paper L211–213 claims ">40% for contamination beyond 3σ".
- Location: [theoretical_analysis.md:L92](../results/theoretical_analysis.md#L92)
- Evidence: `3 (0.3%)  25%  40%  UMI more robust`. Recomputing from `breakdown_point.json` with the stated rule (|bias − b₀|/depth > 10%): at 3σ, UMI breaks at **30%** after correction (b₀ = 0.176σ or 0.19σ), and at 40% only if uncorrected. The 1σ row, omitted from the table, has both methods breaking at 15%. The Monte Carlo used `asym=1.5` and the MAD CPU path (`benchmarks/test_breakdown.py` L19–41, L77), not the α = 2 / upper-RMS default. The JSON has no 0%-contamination point, so the "+0.19σ" baseline is extrapolated. Mapping "3σ" to "0.3%" silently assumes σ = 1000 ppm.
- Why it matters: The paper (L212–213) claims "breakdown point exceeding 40% for contamination beyond 3σ". That is unsupported for α = 2, and not even supported for α = 1.5 once corrected.
- Fix: Rerun `test_breakdown.py` with α = 2.0, the upper-RMS scale, and a 0% fraction. Record α and the scale in the JSON, and regenerate the table from it.

### 07-23 🟠 The document describes the obsolete estimator (α = 1.5, MAD scale), and its bias numbers conflict with the paper
**Verification:** ✅ Verified. The document has L10 `c * MAD`, L14 `alpha = 1.5` and L167–168 −208 / −1034 ppm. `umi.py` L40 has `asymmetry: float = 2.0`, L175 uses upper-RMS, and `UMI_BIAS_PPM[1.5] = −209`. Nuance: §6 (L163, L176) *does* mention the upper-RMS scale, so the document mixes the two estimators rather than being wholly MAD-based.
- Location: [theoretical_analysis.md:L167](../results/theoretical_analysis.md#L167)
- Evidence: "Median bias: -0.021% (-208 ppm) / Mean bias: -0.103% (-1034 ppm)". −208 ppm equals `asymmetry_10k_stars.json`'s α = 1.5 value (−209), whereas the paper and code default α = 2 gives −451. The mean bias, about 5× the median, shows a heavy tail that the paper never mentions. L14 (`alpha = 1.5`) and L10 (`c * MAD`) disagree with `umi.py` (`asymmetry=2.0`, upper-RMS).
- Why it matters: This is the only written derivation behind paper §2.5, and its numbers are for a different estimator.
- Fix: Update to α = 2.0 and upper-RMS. Report the bias as ≈ 0.43σ (07-20) with its per-star distribution: median, mean, 90th percentile.

**Improvements:** Replace the prose derivations with a 30-line notebook or script that computes the IF, the ARE and the bias by quadrature for any (α, c) and writes JSON. The paper can then cite reproducible numbers.

**Paper / referee relevance:**
- R9/R17: the offset is a *location bias of about +0.43σ in the trend* (so −0.43σ in the normalized flux) at α = 2. It is not a constant in ppm, and it grows with each star's noise; see 07-43 for star-type dependence. Any detector that assumes zero-mean residuals without re-centring will see a shifted statistic, and the ~2.3× larger trend variance (07-20) broadens the null.
- R3: 07-21.

---

## `results/method_comparison.md` — 52 lines — tracked-clean

**Role:** The hand-written headline accuracy and speed table: UMI vs 7 methods on 1000 TESS S6 stars. It is the direct source of paper Table 1, Fig 3 and Fig 4.

**Walkthrough:**
- `L1–4` Setup: 1000 TESS S6 stars, P = 3 d, D = 3 h, median per-star error.
- `L6–15` Accuracy table (depth rows 0.05–5%). UMI 22.3 / 15.8 / 4.9 / 2.4 / 1.2 / 0.3; aggressive 17.7 / 11.3 / 4.3 / 2.7 / 1.5 / 0.4; welsch 24.0 / 18.5 / 5.9 / 1.8 / 0.7 / 0.1; biweight 23.5 / 20.5 / 12.7 / 5.1 / 0.8 / 0.1; median 24.9 / 20.6 / 12.4 / 8.2 / 4.2 / 0.8; lowess 38.7 / 36.7 / 26.1 / 3.6 / 0.7 / 0.1; savgol 51.4 / 51.2 / 50.1 / 48.2 / 27.7 / 0.3.
- `L17–18` Parameters: default α = 2, c = 5; aggressive α = 10, c = 2.5.
- `L20–31` Speed per star: UMI 3.4 ms; savgol 2; mean 8; median 48; trim_mean 144; biweight 234 (69×); welsch 384 (113×); lowess 557 (164×). The multipliers are arithmetically correct.
- `L33–41` Rankings at 0.1% ("where most detectable planets live"): aggressive 11.3 "fastest AND most accurate", then default 15.8, welsch, biweight, median, lowess, savgol.
- `L43–52` Key findings: "#1 at 0.05–0.3% (super-Earth/sub-Neptune zone)"; aggressive 29% better (correct: 28.5%); welsch better at 0.5–5%; "biweight 30% worse at 0.1%" (correct: 20.5/15.8 = 1.30); savgol unsuitable.

**Issues:**

### 07-24 🔴 Headline numbers have no saved data behind them, and the only JSON of the same run contradicts them
**Verification:** ✅ Verified. `method_comparison_1k.json` L8–18 gives UMI 12.7, welsch 16.9, biweight 19.3, median 19.4, lowess 36.0, savgol 50.9 at 0.1%, dated 2026-03-31. `add_hier_to_wotan_comparison.py` L308–311 contains the "we don't know why" note. Caveat: the v0.9.1 file's 14.7% came from a **200-star** run (`ebd7cba:results/method_comparison.md` L3), not the same 1000-star experiment. Paper Table 1 (`tab:tess`, L306–327) also includes 5/50/100/200 ppm columns (UMI 1052/70.8/44.8/31.1), which appear in no results file at all. The "23%" is at paper L600.
**Independent recheck (2nd pass):** ◐ Partially — the 'contradiction' is a metric mismatch, and the UMI columns are backed by saved data. `bench_all_methods.py` L170, which writes `method_comparison_1k.json`, stores |median(rec) − d|/d, i.e. the |median bias|. The md's 'median per-star error' matches `bootstrap_ci.py` (L141/L179), which computes median(|rec − d|/d). That script uses the identical 1000-star loader and exactly the md's 6 depths and 7 columns, and it only prints. `audit/_recheck/07-24.py` shows that `results/hierarchical/humi_aggressive.json` (2026-04-09, same 1000 stars, P, D) stores both statistics. UMI default median_err is 22.31/15.79/4.89/2.39/1.19/0.26, which equals the md. Its |median_bias| is 12.65/2.02/1.02/0.23, which equals the 1k JSON's 12.7/2.0/1.0/0.2. UMI aggressive is 17.75/11.26/4.33/2.71/1.46/0.42, which equals the md. `wotan_vs_hierarchical.json` (a fresh run) gives UMI 22.3/15.7/4.9/2.4/1.2/0.3. All 24 shared cells satisfy md ≥ JSON, as median|err| ≥ |median bias| requires. So the auditor's claim that the 0.05%/0.3% rows and all UMI-aggressive values exist only in this file is wrong for the UMI columns. Still true: the wotan/median/lowess/savgol per-star columns (e.g. biweight 20.5 and welsch 18.5 at 0.1%) and paper Table 1's 5/50/100/200 ppm columns (probe: UMI 1052/70.8/44.8/31.1) appear in no saved file. The co-location scan found none. As a result, the '23%' compares a backed UMI value with an unbacked biweight value. The bias-metric lower bound of 19.3 still implies ≥ 18%. Side effect for 07-3: `wotan_vs_hierarchical.json`/fig8 set per-star UMI/H-UMI errors against |median-bias| wotan numbers. Severity 🔴 is overstated; 🟠 fits better (a provenance gap, with no number shown wrong).
- Location: [method_comparison.md:L11](../results/method_comparison.md#L11)
- Evidence: At 0.1% this table (and the paper) gives UMI 15.8, welsch 18.5, biweight 20.5, median 20.6, lowess 36.7, savgol 51.2. `method_comparison_1k.json` (same 1000 stars, P = 3 d, D = 3 h, dated 2026-03-31) gives UMI **12.7**, welsch 16.9, biweight 19.3, median 19.4, lowess 36.0, savgol 50.9. The v0.9.1 version of this file (`ebd7cba`) had UMI **14.7**. `benchmarks/hierarchical/add_hier_to_wotan_comparison.py` L308–311: "The historical UMI number in that file (12.7%) disagrees with the published markdown (15.8%) — we don't know why". The 0.05% and 0.3% rows (and all UMI-aggressive values) exist nowhere except this file and literals copied from it.
- Why it matters: Paper Table 1, Fig 3, Fig 4 and the "23% relative improvement" claim cannot be traced to any saved output.
- Fix: Rerun one script over all methods and depths, save per-star errors, and regenerate this table and the paper table from it. Explain the version history if the numbers move.

### 07-25 🟡 Inconsistent bolding and overclaims
**Verification:** ✅ Verified. L10, L14, L25, L33 and L35 are as quoted. The median depth has been corrected to 479 ppm over the 802 valid planets (488 over all 949); 81.4% of valid Kepler planets are below 1000 ppm.
- Location: [method_comparison.md:L35](../results/method_comparison.md#L35)
- Evidence: "UMI aggressive: 11.3% (fastest AND most accurate)", but savgol is faster (L25). "(where most detectable planets live)" (L33) is unsupported. At 0.05% both UMI entries are bolded although 17.7 < 22.3. At 1.0% biweight 0.8 is bolded next to 0.7 values.
- Fix: Bold only the column minimum. Replace the claims with data, e.g. the depth distribution of `known_planet_recovery_all.json`: median 479 ppm, and 81% of Kepler planets are below 1000 ppm.

**Improvements:** Add a per-star scatter column (MAD of the per-star errors) and n_valid per cell. Add Tmag-bin columns (R6/R7).

**Paper / referee relevance:**
- R13/R15: "super-Earth/sub-Neptune zone" at 0.05–0.3% implies 2.4–6 R⊕ for a Sun-like star.
- R11: the error decreases with depth because |error| is normalized by depth while the noise in the depth estimate is roughly constant.
- The paper's Table 1 relabels these depth rows as 5–1000 ppm columns, so 0.05% = 500 ppm and 0.1% = 1000 ppm; the paper batch should check this mapping. *(Verifier: the mapping checks out. `tab:tess` L322–325 has 500 ppm = 22.3/17.7/23.5/24.0 and 1000 ppm = 15.8/11.3/20.5/18.5, which are this file's 0.05% and 0.1% rows. The table's 5/50/100/200 ppm columns do not appear in this file or in any JSON.)*

---

## `results/speedup_comparison.md` — 49 lines — modified (uncommitted)

**Role:** Speed claims: full-pipeline and detrend-only throughput, per-star times, multi-mission speed and VRAM.

**Walkthrough:**
- `L1–3` Hardware: RX 9060 XT with a 12-core CPU; **500** TESS S6 stars.
- `L5–16` Full-pipeline table (quality filter → Track B anomaly detection): wotan single-thread 4.9/s (66 min per sector of 19,618 stars); wotan 12 workers 4.2/s (78 min, "0.9x"); TorchFlat v0.5.0 59.3/s (14.2×); **v0.8.0 154/s (2.1 min, 37×)**. The arithmetic (19,618/rate) checks out.
- `L18–24` Detrend-only: wotan biweight 1 thread 4.9/s; 12 workers 22.4/s (4.5×); TorchFlat UMI 248/s (11× vs 12 workers).
- `L26–37` Per-star table, "(verified on 1000 TESS stars)". The uncommitted diff replaced UMI 3.8 → **3.4 ms**, biweight 310 → 234, welsch 473 → 384, lowess 521 → 557, median 57 → 48, trim_mean 167 → 144, mean 9 → 8; it added savgol 2 ms and removed huber ~3000 ms.
- `L39–45` Multi-mission: TESS 154 vs 4.2 = 37×; Kepler 564 vs 69.9 = 8.1×; K2 2112 vs 87.5 = 24×. These match `multi_mission.json`'s `speed_*`.
- `L47–49` "319 MB for a 50-star batch. Runs on any GPU with 1+ GB VRAM."

**Issues:**

### 07-26 🟠 The "37×" headline divides by the slowest wotan configuration
**Verification:** ✅ Verified, with one correction. The arithmetic checks: 154/4.2 = 36.7, 154/4.9 = 31.4, 154/22.4 = 6.9, 248/22.4 = 11.1. The table's "Speedup" column is labelled against the single-thread "baseline" row, yet the 37× divides by the 12-worker row, so the column is internally inconsistent. Correction: the paper's **abstract** quotes 69× (the per-star biweight figure; see 07-27), not 37×. The 37× appears in §3.5 (L463–466) and Table `tab:speed` (L478–480).
- Location: [speedup_comparison.md:L14](../results/speedup_comparison.md#L14)
- Evidence: `| wotan full pipeline (12 workers) | 4.2/sec | 78 min | 0.9x |` is *slower* than single-thread (4.9/s), which points to a broken or serialized parallel baseline. 37× = 154/4.2. Against single-thread it is 31×. Against the 12-worker detrend-only rate (22.4/s), the full-pipeline advantage is ~6.9×, and 11× for detrend-only (L24). The multi-mission TESS row (L43) reuses 4.2/s.
- Why it matters: The speedup claim in the paper's §3.5 text and speed table (the abstract uses 69×; see 07-27) rests on a pathological baseline.
- Fix: Report against the best CPU configuration (12-worker detrend-only at 22.4/s → 11×). Explain or fix the 12-worker full-pipeline regression.

### 07-27 🟠 Per-star timing table is unbacked and conflicts with the saved timing data
**Verification:** ✅ Verified, with one correction. The working-tree diff replaced the HEAD set (3.8/310/473/521, huber ~3000) with 3.4/234/384/557 plus savgol 2 ms. `wotan_vs_hierarchical.md` L19–27 gives UMI **3.4** (not 4.0), biweight 253, welsch 420, lowess 473, savgol 6.0, median 55. Only the JSON has UMI 4.0, mean 14 and trim_mean 154. The abstract's "69×" (L40) and the Fig 4 caption (L385) both use the unbacked set.
- Location: [speedup_comparison.md:L26](../results/speedup_comparison.md#L26)
- Evidence: The header (L3) says "500 real TESS sector 6 stars"; the table says "verified on 1000 TESS stars". Three incompatible timing sets exist:
  - this file and `method_comparison.md` / fig2 / the paper: UMI 3.4, biweight 234, welsch 384, lowess 557, savgol 2, median 48, mean 8, trim_mean 144;
  - `method_comparison_1k.json`: UMI 4.0, biweight 253, welsch 420, lowess 473, savgol 6.0, median 55, mean 14, trim_mean 154. `hierarchical/wotan_vs_hierarchical.md` has the same wotan times but UMI 3.4. *(Verifier correction.)*
  - HEAD of this file: 3.8 / 310 / 473 / 521.

  UMI 3.4 ms/star (≈ 294/s) is also inconsistent with the detrend-only 248/s (4.0 ms) in the same file. No raw timing JSON backs 234/384.
- Why it matters: Paper Fig 4's caption ("69× faster than biweight and 113× faster than Welsch") uses the unbacked set.
- Fix: Save the timing runs (per-method, median of N repeats, hardware, batch size) to JSON, and quote them with the GPU batch size. Per-star GPU time is batch-dependent.

**Improvements:** Note that the comparison is batched GPU against a single-threaded CPU per star, and report energy or cost per star if the aim is a fair comparison. Drop "Runs on any GPU with 1+ GB VRAM" unless it has been tested.

---

## `results/gpu_tools_comparison.md` — 52 lines — tracked-clean

**Role:** Positions TorchFlat against related tools, and drafts a related-work paragraph for the paper.

**Walkthrough:**
- `L1–13` Summary table: wotan (direct competitor, CPU); lightkurve ("Basic (SavGol only)"); stella; jaxoplanet; batman; juliet; pycheops.
- `L15–37` Positioning: "TorchFlat is the only tool that performs GPU-accelerated robust … detrending"; UMI extends wotan biweight "running 33x faster"; "jaxoplanet … is the only other GPU-accelerated exoplanet tool"; lightkurve's `flatten()` is Savitzky-Golay.
- `L39–52` Paper paragraph (quoted prose): "none provide GPU-accelerated robust detrending…".

**Issues:**

### 07-28 🟠 Uniqueness claims are unsupported
**Verification:** ✅ Verified. The claims are at L17–18, L24–27 and L41–42. The counterexamples are real published tools: cuvarbase (Hoffman; GPU BLS, LS and PDM) and nuance (Garcia et al. 2024, AJ; JAX-based, detection with correlated stellar variability). lightkurve 2.x ships CBV, PLD, SFF and Regression correctors. The table row "Basic (SavGol only)" is at L8. I checked against my domain knowledge, not the internet.
- Location: [gpu_tools_comparison.md:L24](../results/gpu_tools_comparison.md#L24)
- Evidence: "jaxoplanet … is the only other GPU-accelerated exoplanet tool" and "TorchFlat is the only tool that performs GPU-accelerated robust … detrending". Known counterexamples, which the authors should verify: `cuvarbase` (GPU BLS, Lomb–Scargle and PDM for light curves), and `nuance` (Garcia et al. 2024, AJ; JAX GPU transit search that jointly models correlated stellar variability). The latter directly addresses the same detrend-then-search problem. lightkurve is summarized as "Basic (SavGol only)", but it ships `CBVCorrector`, `PLDCorrector`, `SFFCorrector` and `RegressionCorrector`.
- Why it matters: Absolute priority claims tend to draw referee pushback, and `nuance` is directly relevant to R1/R2 (detection with correlated noise).
- Fix: Soften to "to our knowledge, no GPU implementation of sliding-window robust location estimators". Cite cuvarbase and nuance. Correct the lightkurve row.

### 07-29 🟡 Speed figure inconsistent with the other docs
**Verification:** ✅ Verified. L22 says "33x", `speedup_comparison.md` L16 says 37×, and commit f46d977's subject says "22.8x faster than wotan".
- Location: [gpu_tools_comparison.md:L22](../results/gpu_tools_comparison.md#L22)
- Evidence: "running 33x faster on GPU", versus 37× (`speedup_comparison.md`, README) and 22.8× (v0.8.0 commit message).
- Fix: Quote one sourced number (see 07-26).

---

## `results/known_planet_summary.md` — 54 lines — tracked-clean

**Role:** Summary of the 802-planet "known planet recovery" win count behind paper §3.3 and Fig 5.

**Walkthrough:**
- `L1–3` 802 planets (81 TESS + 721 Kepler), 4 methods.
- `L5–12` Overall: UMI median error 29.3%, 425 wins (53%), 3.4 ms; welsch 37.8% / 179 / 22%; biweight 37.0% / 160 / 20%; savgol 58.0% / 38 / 5%. The medians and win totals reproduce from the JSON.
- `L14–19` By mission: TESS UMI 35, welsch 38, biweight 8, savgol 0; Kepler UMI 390, welsch 141, biweight 152, savgol 38. These reproduce only with tie order UMI > biweight > welsch > savgol.
- `L21–27` Key findings: "more than … combined (377)"; Kepler 54%; TESS tie; "69–113x faster"; "Savgol wins … all on Kepler deep transits".
- `L29–51` "Understanding the 29% median error": (1) dominated by shallow transits, and at 0.5%+ depth UMI error is < 3%; (2) single quarter versus multi-quarter published depths; (3) 21% relative improvement (correct: 1 − 29.3/37.0 = 20.8%); (4) a depth table copied from the injection test.
- `L53–54` Data sectors and quarters; pointer to the JSON.

**Issues:**

### 07-30 🟡 "Savgol wins … all on Kepler deep transits" is false
**Verification:** ✅ Verified (severity adjusted: was 🟠). All 38 savgol wins are Kepler planets, 37 of them below 1000 ppm, with median 289 ppm and minimum 36 ppm. So "all on Kepler" is true and "deep" is false. The sentence does not appear in the paper (grep of `preprint.tex` for savgol/Savitzky shows only L84 and L398), so the harm is limited to this internal summary.
- Location: [known_planet_summary.md:L27](../results/known_planet_summary.md#L27)
- Evidence: Of the 38 savgol wins, 37 are at depths below 1000 ppm; the median is 289 ppm and the minimum 36 ppm. These are noise-dominated shallow planets, where every method has 40–60% error.
- Fix: State the actual depth distribution. Better, report wins only where the winning margin exceeds the depth-measurement uncertainty.

### 07-31 🟠 Injection results are used to explain real-planet errors; real deep planets show a method-independent ~16% floor
**Verification:** ✅ Verified from the 802 valid records. For >10,000 ppm (n = 70): UMI 16.1, biweight 16.1, welsch 15.8. For 1,000–10,000 ppm (n = 139): 18.8 / 30.7 / 25.5. For <300 ppm (n = 276): UMI 36.7, biweight 40.3. The file's L34–36 also claims shallow planets have "15–25% error" for all methods, but the real value is 36–42% below 300 ppm.
- Location: [known_planet_summary.md:L34](../results/known_planet_summary.md#L34)
- Evidence: "At 0.5%+ depth, UMI error drops below 3%" refers to box injections at P = 3 d. For the real planets in the JSON, median |error| at depth > 1% (n = 70) is UMI 16.1, biweight 16.1, welsch 15.8. At 0.1–1% it is UMI 18.8, welsch 25.5, biweight 30.7. At < 0.03% it is UMI 36.7, biweight 40.3.
- Why it matters: A ~16% error on deep planets that doesn't depend on the method points to a metric mismatch: box in/out medians against catalog model depths (limb-darkened fits, dilution, duration), not detrending. That undermines "winner = smallest error" as a detrending metric (R10/R13).
- Fix: Compare against a model-consistent depth (fit the same box or limb-darkened template to an undetrended reference, or use each catalog's Rp/R⋆ with limb darkening). Report the depth-stratified table above instead of item 4.

### 07-32 🟡 Per-mission counts depend on an undocumented tie rule; excluded planets not reported
**Verification:** ✅ Verified. There are 14 ties. Tie order U>b>w>s gives TESS {welsch 38, UMI 35, biweight 8} and Kepler {UMI 390, biweight 152, welsch 141, savgol 38}, which matches L18–19. Tie order U>w>b>s gives TESS 39/7 and Kepler welsch 146 / biweight 147. The failure breakdown has been corrected below.
- Location: [known_planet_summary.md:L18](../results/known_planet_summary.md#L18)
- Evidence: There are 14 exact ties among the 802 planets. Order UMI > biweight > welsch > savgol gives TESS welsch 38 / biweight 8; order UMI > welsch > biweight gives 39 / 7. Ties involving UMI always go to UMI. 147 of 949 planets (15%) are excluded because at least one method failed: 92 because all four failed. Of the 55 partial failures, UMI failed on 18 (alone on 8), and UMI succeeded while another method failed on 37. *(Verifier correction: the original said "UMI alone failed on 18".)*
- Fix: Split ties (0.5 each) or report them. Report per-method failure counts.

**Paper / referee relevance:** Paper §3.3 (L393–409) quotes 425/802, 54% on Kepler, 35 vs 38 on TESS, and "62% of confirmed TESS planets have depths > 10,000 ppm". I verified 0.63 from the JSON. Fig 5 is broken (07-1). Depth provenance is relevant to R10.

---

## `results/kepler_asymmetry_sweep.md` — 34 lines — tracked-clean

**Role:** A Kepler α sweep and per-mission α recommendations, the source of the paper's "α = 3.0 for Kepler".

**Walkthrough:**
- `L1–4` 1000 Kepler stars; 0.1% and 0.5% depth; **P = 10 d, D = 5 h**. This differs from the P = 3 d / 3 h used everywhere else.
- `L6–21` Table for α = 2.0–10.0: 0.1% error falls from 10.7 to 7.2 (non-monotonic: 8.5 at 4–5, 8.2 at 7); 0.5% error rises from 1.1 to 1.8.
- `L23–30` Recommendations: TESS ~1000 ppm → α 2.0, 12.7%, −451 ppm; Kepler ~100 ppm → 3.0, 8.2%, −247 ppm; K2 ~300 ppm → 2.0–2.5 "(not tested)"; PLATO ~50 ppm → 3.0+ "(future)".
- `L32–34` Rationale: higher SNR supports higher α.

**Issues:**

### 07-33 🟠 No producing script or data; TESS row conflicts with the paper; K2 "not tested" conflicts with other results
**Verification:** ✅ Verified. The only `.py` matching "asymmetry_sweep" is `benchmarks/sigma_asymmetry_sweep.py`, which is an unrelated H-UMI σ-calibration sweep writing to `benchmarks/results/`. No JSON holds these rows. L27 has 12.7% and L29 has "(not tested)". The paper's "α = 3.0 for Kepler" (L237–238) rests on this file.
- Location: [kepler_asymmetry_sweep.md:L27](../results/kepler_asymmetry_sweep.md#L27)
- Evidence: No `.py` in the repo references this sweep, and no JSON holds it. The TESS row, `| TESS | ~1000 ppm | 2.0 | 12.7% | -451 ppm |`, uses the 12.7% of `method_comparison_1k.json`, not the 15.8% of the paper. The K2 row says "(not tested)", while `multi_mission.json` and paper Fig 6 contain K2 results.
- Fix: Add the sweep script with JSON output, and reconcile the TESS row.

### 07-34 🟡 "Optimal α = 3.0" is optimal at neither depth; Kepler figures use α = 2.0 anyway; noise levels lack a timescale
**Verification:** ✅ Verified. At 0.1%, α = 3.2 (8.1), 3.4 (8.0) and 10 (7.2) all beat 3.0 (8.2). At 0.5%, α = 2.0 (1.1) is best. `kepler_multi_quarter.json` L115 has `"asymmetry": 2.0`, and `validate_kepler_quarters.py` L67 passes `asymmetry=2.0`.
- Location: [kepler_asymmetry_sweep.md:L15](../results/kepler_asymmetry_sweep.md#L15)
- Evidence: At 0.1%, α = 3.4 (8.0%) and α = 10 (7.2%) beat 3.0 (8.2%). At 0.5%, α = 2.0 is best. The selection criterion is unstated. `kepler_multi_quarter.json` (paper Fig 7) uses `"asymmetry": 2.0` (L115), so the paper's Kepler numbers do not use the recommended α. The "Noise level" column (~1000 / ~100 / ~300 / ~50 ppm) has no timescale.
- Fix: State the criterion (e.g., minimize the sum of normalized errors subject to a bias cap), use it consistently, and give noise as ppm per stated timescale and magnitude.

**Paper / referee relevance:** R6/R7 (noise without a timescale or magnitude). Kepler bias at α = 3 is −247 ppm, against TESS −896 ppm at α = 3; this supports the ∝σ bias scaling (R9/R17).

---

## `results/*.json` (10 files) — structure and headline numbers

### `results/asymmetry_10k_stars.json` — 30 lines — tracked-clean
**Role:** Data for paper Fig 2 and the `UMI_BIAS_PPM` table in `torchflat/umi.py` L21–27. **Structure (L1–30):** `title`, `date` "2026-03-30" (no time), and `config` (10,000 stars, S6, P = 3 d, D = 3 h, c = 5, window 0.5 d, upper-RMS, α ∈ {1, 1.5, 2, 2.5, 3}, 7 depths). `results[α][depth]` holds the median error (%), rounded to 0.1. `bias_ppm` = {1.0: −2, 1.5: −209, 2.0: −451, 2.5: −687, 3.0: −896}. There is also a `conclusion` string. **Headline:** at α = 2, 0.05% → 17.9, 0.1% → 14.4, 0.3% → 5.0, 0.5% → 2.5, 1% → 1.2, 3% → 0.4, 5% → 0.3.

### 07-35 🟠 No producer, and the file's own conclusion is contradicted by its numbers
**Verification:** ✅ Verified. L16–20: at 0.1%, α = 3.0 gives 11.4 vs 14.4 at α = 2. At 0.3%, α = 2.5 gives 4.9 vs 5.0. `validate_asymmetry.py` writes a different file from 500 stars. The only other reference is the `umi.py` L18 comment "Measured on 10,000 real TESS stars". The paper's "plateaus beyond" is at L266 and L280. The "typed by hand" point is an inference.
- Location: [asymmetry_10k_stars.json:L29](../results/asymmetry_10k_stars.json#L29)
- Evidence: `"conclusion": "a=2.0 is the optimal balance: best at 0.1-0.3% …"`. At 0.1%, α = 3.0 is best (11.4 vs 14.4 at α = 2), and at 0.3%, α = 2.5 is best (4.9). The paper says "accuracy … plateaus beyond [2.0]" (L265–267), but at 0.05% and 0.1% error keeps falling roughly linearly (17.9 → 16.1 → 14.6 and 14.4 → 12.5 → 11.4). It plateaus only at 0.3%. No script in the repo writes this file; `validate_asymmetry.py` writes `asymmetry_validation.json` with 500 stars. The compact one-line-per-α formatting and 0.1 rounding suggest the file was typed by hand.
- Fix: Recover or rewrite the 10k-star script and save per-star values. Restate the rationale for α = 2 as a bias/accuracy trade-off, not an "inflection point".

### `results/asymmetry_validation_2k.json` — 72 lines — tracked-clean
**Role:** The train/test α selection behind paper §3.1 "tuned on 2,000 stars". **Structure:** `n_train` 2000, `n_test` 2000, `optimal_asymmetry` 2.0. `train[α][depth]` covers α ∈ {1.0, 1.2, 1.3, 1.5, 1.7, 2.0} and 5 depths; `test[depth]` holds {wotan, umi}. **Headline (test):** 0.1% wotan 19.7 vs UMI 14.3; 0.3% 13.9 vs 4.6; 0.5% 6.1 vs 2.2; **1% 0.39 vs 1.05 and 5% 0.016 vs 0.23 (wotan better)**.

### 07-36 🟡 Selected α sits on the grid boundary; the criterion is unrecorded
**Verification:** ✅ Verified. The train grid is {1.0, 1.2, 1.3, 1.5, 1.7, 2.0}, and L6 has `optimal_asymmetry` 2.0. One wording fix, applied in the evidence below: at 1% and 5% the error rises from α = 1.0 itself, not from 1.2–1.3.
- Location: [asymmetry_validation_2k.json:L6](../results/asymmetry_validation_2k.json#L6)
- Evidence: `"optimal_asymmetry": 2.0` is the largest α tested. Train error at 0.1% and 0.3% is still decreasing at 2.0 (0.3%: 4.76 → 4.58). At 0.5% the minimum is at α = 1.3 (1.72), and at 1% and 5% the error rises monotonically from α = 1.0. The file does not record which loss chose 2.0.
- Fix: Extend the grid past 2.0 and store the selection metric.

### `results/breakdown_point.json` — 307 lines — tracked-clean
**Role:** Monte Carlo breakdown data behind `theoretical_analysis.md` §3. **Structure:** `config` {window_size 361, n_trials 200, depths_sigma [1, 3, 5, 10, 50], fractions [0.02 … 0.5]}. `results[depthσ][fraction]` = {biweight_median_bias, umi_median_bias, *_relative_pct}. **Headline:** the UMI bias at a 2% fraction is +0.174 to +0.183σ at every depth. Breakdown fraction (10% rule): biweight 15/25/40/50/>50%; UMI raw 2/40/40/50/>50%; UMI baseline-corrected 15/**30**/40/50/>50%.

### 07-37 🟡 Config omits the estimator settings actually used
**Verification:** ✅ Verified. The L4–25 config block holds only window_size, n_trials, depths_sigma and fractions. `test_breakdown.py` sets `n_iter=10` (L19) and `asym=1.5` (L76), and picks the kernel or CPU path by `device.type` (L21).
- Location: [breakdown_point.json:L4](../results/breakdown_point.json#L4)
- Evidence: `"config": {"window_size": 361, "n_trials": 200, …}`. There is no α (the script hard-codes `asym=1.5`), no scale (MAD on the CPU path, kernel scale on the GPU path, chosen by device), and no n_iter (10).
- Fix: Record α, the scale, the n_iter and the code path used. Rerun at α = 2 (see 07-22).

### `results/injection_grid_umi.json` — 2440 lines — tracked-clean
**Role:** A period × duration × depth injection grid for UMI. **Structure:** `config` {n_stars 500, periods [0.5, 1, 2, 3, 5, 7, 10, 15, 20, 27] d, durations [1, 2, 3, 5, 8] h, 7 depths, **asymmetry 1.5**, c = 5, window 0.5 d}. `per_config[key]` = {period, duration_h, depth, median_error_pct, n_valid}, with 343 keys (P = 0.5 d × 8 h omitted). **Headline** (median over periods of the per-config median error, %):

| dur \ depth | 0.05% | 0.1% | 0.3% | 0.5% | 1% | 3% | 5% |
|---|---|---|---|---|---|---|---|
| 1 h | 2.9 | 2.1 | 0.9 | 0.6 | 0.2 | 0.1 | 0.1 |
| 2 h | 9.2 | 8.3 | 2.7 | 1.6 | 0.8 | 0.2 | 0.2 |
| 3 h | 17.0 | 15.2 | 5.2 | 2.5 | 1.1 | 0.4 | 0.2 |
| 5 h | 33.0 | 32.1 | 28.4 | 21.7 | 2.2 | 0.6 | 0.3 |
| 8 h | 56.5 | 57.7 | 61.9 | 66.3 | 78.0 | 65.3 | 73.1 |

At P = 3 d, D = 3 h: 0.1% → 15.9% (n_valid 472).

### 07-38 🟠 Grid uses a non-default α, and 70 of 343 configs are empty
**Verification:** ✅ Verified. L34 has `"asymmetry": 1.5`, and the actual kernel call `umi_detrend_direct(..., 5.0, 1.5, 5, 50)` at `injection_grid_umi.py` L61 matches it. 70 configs are null, all at P ∈ {20, 27} d. P = 3 d / 3 h / 0.1% gives 15.9% with n_valid 472.
- Location: [injection_grid_umi.json:L34](../results/injection_grid_umi.json#L34)
- Evidence: `"asymmetry": 1.5` (the default is 2.0). All P = 20 d and P = 27 d configs (70) have `median_error_pct: null, n_valid: 0`, because a single ~27 d sector cannot hold the required transits. README L50 still advertises "343 configs".
- Why it matters: This is the most direct evidence for R3, yet it was run on a different estimator and is not in the paper.
- Fix: Rerun at α = 2 with window 0.5, 1.0 and 1.5 d, drop the impossible periods, and report the duration table in the paper's R3 response.

### `results/kepler_multi_quarter.json` — 118 lines — tracked-clean
**Role:** Data for paper Fig 7. **Structure:** `quarters[q].depths[d]` = {median_error_pct, n_valid} for Q2/5/9/17; `config` {n 1000, P 3 d, D 3 h, depths 0.1–5%, **asymmetry 2.0**, window 0.5 d}; `total_time_sec` 485.4. **Headline** (0.1%): Q2 3.7 (n_valid 974), Q5 4.2, Q9 4.5, Q17 5.2. At 0.3%: 1.1 / 1.1 / 1.1 / 1.6.

### 07-39 🟡 Kepler run uses α = 2.0, not the recommended 3.0; failed stars silently dropped
**Verification:** ✅ Verified. L115 has α = 2.0, and L8 has `n_valid` 974 for Q2 at 0.1%. `n_valid` across quarters and depths ranges from 974 to 1000.
- Location: [kepler_multi_quarter.json:L115](../results/kepler_multi_quarter.json#L115)
- Evidence: `"asymmetry": 2.0`, against the paper's "α = 3.0 for Kepler" (L238). `"n_valid": 974` at Q2 0.1% (L8): 26 stars are excluded from the median with no reason recorded.
- Fix: State in the caption which α was used, and report the failure reasons.

### `results/known_planet_recovery_all.json` — 8554 lines — tracked-clean
**Role:** Data for paper Fig 5 and §3.3. **Structure:** `title` "Known Planet Recovery (umi_detrend wrapper, a=2.0)", `n_tess` 81, `n_kepler` 721, `n_valid` 802, `wins` {UMI 425, biweight 160, welsch 179, savgol 38}. `per_planet` has **949** records {name, mission, depth_ppm, UMI_err, biweight_err, welsch_err, savgol_err}. **Headline:** medians over the 802 valid planets: UMI 29.3, biweight 37.0, welsch 37.8, savgol 58.0. Depth quantiles (ppm) over the 802 valid planets: 10% 117, 50% 479, 90% 8121; over all 949 records: 118 / 488 / 7100. *(Verifier correction: the original gave 117/477/8028.)* 63% of TESS planets are deeper than 10,000 ppm; 81% of Kepler planets are shallower than 1000 ppm. 14 exact ties.

### 07-40 🟠 File cannot be regenerated by its producer, and still carries 147 invalid records
**Verification:** ✅ Verified. `rerun_planets.py` L146–175 uses `methods = ["UMI","biweight","welsch"]`. Recomputing the 3-method valid count from the saved per_planet gives 827, not 802, and the script's `wins` would have no savgol key. The JSON has 949 per_planet records, 147 of them incomplete.
- Location: [known_planet_recovery_all.json:L6](../results/known_planet_recovery_all.json#L6)
- Evidence: `"wins": {"UMI": 425, "biweight": 160, "welsch": 179, "savgol": 38}`. `benchmarks/rerun_planets.py` L147–175 builds `methods = ["UMI", "biweight", "welsch"]`, filters on those 3 only (which would give 827 valid, not 802), and writes `wins` without savgol. So the saved file came from a different, unsaved version of the script. The 147 incomplete records are the root cause of 07-1.
- Fix: Commit the script version that produced the file, or regenerate it. Store `per_planet` with an explicit `valid` flag.

### `results/method_comparison_1k.json` — 70 lines — modified (uncommitted)
**Role:** The only saved 1000-star multi-method comparison. **Structure:** `accuracy[depth][method]` for depths 0.1/0.5/1/5% only, 9 methods plus (uncommitted) `hierarchical`; `speed_ms_per_star`; (uncommitted) `hierarchical_added_date` "2026-04-08T10:11:32". **Headline** (0.1%): UMI 12.7, welsch 16.9, biweight 19.3, median 19.4, trim_mean 20.6, huber 21.0, mean 21.8, lowess 36.0, savgol 50.9, hierarchical 14.9. Speed (ms): UMI 4.0, savgol 6.0, mean 14, median 55, trim_mean 154, biweight 253, welsch 420, lowess 473, huber 4124, hierarchical 16.8 (batched 6.39). **Uncommitted diff:** adds `hierarchical` values at 4 depths, two hierarchical speed keys, and the date field.

### 07-41 🟠 Uncommitted edit merges a stale H-UMI run into a 03-31 file that the paper already contradicts
**Verification:** ✅ Verified. `git diff HEAD` shows 13 insertions and 6 deletions: the `hierarchical` keys, the two speed keys and `hierarchical_added_date`. `wotan_vs_hierarchical.md` L10 gives H-UMI 9.1% at 0.1%. `add_hier_to_wotan_comparison.py` now reads this file (L248–251) and writes only `results/hierarchical/wotan_vs_hierarchical.json` (L295–317), although its docstring (L15) still says it "updates … in place".
- Location: [method_comparison_1k.json:L18](../results/method_comparison_1k.json#L18)
- Evidence: `"hierarchical": 14.9` at 0.1%, while `results/hierarchical/wotan_vs_hierarchical.md` (the later run, and the fig8 source) gives 9.1%. The file now mixes a 2026-03-31 run with a 2026-04-08 run, and its UMI value (12.7) disagrees with the paper's 15.8 (07-24). The current `add_hier_to_wotan_comparison.py` (L246–248) no longer writes here, so nothing will refresh these numbers.
- Fix: Revert the uncommitted merge and keep H-UMI numbers in `results/hierarchical/`. Regenerate this file as part of 07-24.

### `results/multi_mission.json` — 45 lines — tracked-clean
**Role:** The Kepler and K2 accuracy and speed validation listed as current in README L52. **Structure:** `missions.{Kepler,K2}` = {speed_umi, speed_wotan, and per-depth {wotan, umi}}. **Headline:** Kepler speed 563.7 vs 69.9 stars/s; 0.1%: wotan 36.6 / UMI 10.5; 0.5% 1.4 / 1.1; 1% 0.2 / 0.5; 5% 0.0 / 0.1. K2 speed 2111.5 vs 87.5; 0.1% 702.4 / 483.3; 0.5% 46.6 / 4.5; **1% 1.2 / 2.1**; 5% 17.6 / 10.5.

### 07-42 🟠 Orphaned, stale file listed as "current"; it contradicts paper Fig 6
**Verification:** ✅ Verified. K2 1% is at L36–39. The date is 2026-03-30T21:17 and `ebd7cba` was committed at 22:39 the same day. No `.py` references `results/multi_mission.json`. K2 0.1% errors of 702% / 483% match the paper's Fig 6 caption ("exceed 400% for all methods"), so some version of this run did inform the figure.
- Location: [multi_mission.json:L36](../results/multi_mission.json#L36)
- Evidence: `"0.01": {"wotan": 1.2, "umi": 2.1}` for K2, while Fig 6 shows UMI 4.7 vs biweight 12.4 at K2 1%. The file is dated 2026-03-30T21:17, which is before the v0.9.1 commit (22:39) and before v0.9.2's "Kepler fix". No script in the repo writes `results/multi_mission.json`; `benchmarks/hierarchical/multi_mission_injection.py` writes a different file under `results/hierarchical/`. "wotan" does not say which method.
- Fix: Mark it superseded or delete it, and regenerate as part of 07-2. Keep the speed numbers only if they are re-measured.

### `results/multisector_validation_2k.json` — 75 lines — tracked-clean
**Role:** Multi-sector TESS consistency, 2000 stars × sectors 6, 7 and 12. **Structure:** `sectors[s][depth]` = {wotan, umi}; `umi_wins` 9, `total` 15. **Headline** (0.1%): S6 wotan 19.4 / UMI 13.5; S7 18.8 / 13.1; S12 19.3 / 14.3. Wotan wins at 1% and 5% in every sector (e.g., S7 1%: 1.09 vs 1.58). No issues beyond the unnamed "wotan" method, which is presumably biweight (`validate_large_sample.py`).

### `results/systematic_analysis.json` — 36 lines — tracked-clean
**Role:** Bias and noise by star class at α = 1 and α = 2 (`benchmarks/test_systematic.py`). **Structure:** `categories.{normal (200), eclipsing_binary (20), variable (100), flare_test (100)}` with bias in ppm, median std and median skew; flare test `median_max_detrended` 1.0516, `flares_preserved: true`. **Headline** (α = 2 bias): normal −340 ppm, EB −1473 ppm, **variable −7240 ppm** (α = 1: −2 / −231 / −41). Median std is 0.0008 (800 ppm) for normal stars.

### 07-43 🟠 Bias is not a constant −451 ppm: it is −340 to −7240 ppm depending on star type
**Verification:** ✅ Verified, and strengthened. The JSON's own median_std reproduces the ≈0.43σ law: normal 340/800 = 0.43σ and variable 7240/16900 = 0.43σ (EB 1473/6400 = 0.23σ). That matches the 0.41–0.43σ from quadrature and Monte Carlo in 07-20. Paper L216–217 says "constant systematic offset of −451 ppm".
- Location: [systematic_analysis.json:L25](../results/systematic_analysis.json#L25)
- Evidence: `"bias_a20_ppm": -7240` (variables), `-1473` (EBs) and `-340` (normal, n = 200). The paper (L216–217) says "a constant systematic offset of −451 ppm on flat TESS-like stars". Together with 07-20 (bias ≈ 0.43σ), this shows the offset scales with each light curve's scatter and variability.
- Why it matters: R9/R17 ask how the offset affects detection statistics. A per-star offset proportional to σ, not a constant, shifts the null mean of any statistic that does not re-centre, differently from star to star.
- Fix: Report the bias in σ units with its distribution per class, show the per-star correction (subtract ≈ 0.43σ̂ or re-centre the residuals), and demonstrate zero-mean, unit-variance null statistics after correction.

**Improvements (JSON set):** Every JSON should record `git_commit`, `script`, `argv`, `seed`, `alpha`, `cval`, `scale`, `window` and data paths. Store per-star arrays, or at least percentiles, so medians can be bootstrapped. Delete or archive the orphaned `multi_mission.json` and the out-of-date `method_comparison_1k.json`, since both contradict paper figures.

**Paper / referee relevance:** R3 (the `injection_grid_umi` duration table), R9/R17 (`systematic_analysis`, `asymmetry_10k`), R2/R6/R7 (no file stratifies by magnitude; every "noise" statement is a single ppm value with no timescale).

---

## Cross-file observations

- **One experiment, many numbers.** UMI median |error| at 0.1% on TESS S6 (P = 3 d, D = 3 h) appears as: 15.8% (`method_comparison.md`, paper Table 1, fig1/fig2, `known_planet_summary.md`); 12.7% (`method_comparison_1k.json`, `kepler_asymmetry_sweep.md`); 14.7% (v0.9.1 `method_comparison.md`); 15.7% (`wotan_vs_hierarchical.md`, fig8); 14.4% (10k sweep, α = 2); 14.3% (2k test); 13.5 / 13.1 / 14.3% (S6/S7/S12, 2k); 15.9% (injection grid, α = 1.5). Wotan baselines also move: welsch 18.5 vs 16.9, biweight 20.5 vs 19.3. The paper needs one canonical, regenerable run with bootstrap intervals, which would also show whether these spreads are just sample variance.
- **Three timing sets** (07-27): 234/384/557 ms (paper), 253/420/473 ms (JSON and hierarchical docs), 310/473/521 ms (HEAD `speedup_comparison.md`).
- **α actually used per result:** breakdown 1.5; injection grid 1.5; theoretical note 1.5; Kepler quarters 2.0 (the recommendation is 3.0); known planets 2.0; 10k sweep 1–3. The paper presents all of them as properties of the default estimator.
- **The bias scales with noise.** +0.19σ (α = 1.5) and +0.41–0.43σ (α = 2) from the Monte Carlo and quadrature. That is consistent with −209 / −451 ppm at σ ≈ 1.1k ppm, with −340 ppm on the 200-star set (σ ≈ 800 ppm), and with Kepler −247 ppm at α = 3. The `UMI_BIAS_PPM` table in `torchflat/umi.py` L21–27 is a TESS-median constant and will be wrong for bright, faint or variable stars.
- **Orphan results with no producer in the repo:** `asymmetry_10k_stars.json` (feeds paper Fig 2 and the `umi.py` bias table), `multi_mission.json`, `kepler_asymmetry_sweep.md`, `fig7_weight_function.pdf` (paper Fig 1), and the hand-written `method_comparison.md` / `known_planet_summary.md` / `speedup_comparison.md` tables. The paper's MAD-vs-upper-RMS claim ("9.4% → 4.9% at 0.3%", L269–272) has no backing file in `results/`.
- **Scripts write files the working tree has deleted:** `validate_asymmetry.py` → `asymmetry_validation.json`, `validate_multisector.py` → `multisector_validation.json`, `injection_grid.py` → `injection_grid.json`. README still tells users to run the first two.
- **Hard-coded external paths:** `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_*` and `.../catalogs/toi_catalog.csv` in `bench_all_methods.py` L23, `rerun_planets.py` L9–10, `validate_large_sample.py` L27–29 and `test_systematic.py` L25–27 (catalogs L29–30); `D:/TorchFlat/data/kepler` in `rerun_planets.py` L8 and `validate_kepler_quarters.py` L21. None of the paper's results can be rerun on another machine without editing code.
- **Untracked inputs:** all 20 `benchmarks/results/*.json` read by fig1_ld and fig9–fig19 (≈ 31.8 MB; 17 of them used by rendered figures) and all of fig1_ld/fig7–fig19 are untracked. *(Verifier correction: the original said 16 files and ≈ 25 MB.)* A `git clean` would leave `generate_figures.py` unable to run past `fig1_ld_injection()` (the 2nd call), which would also abort the paper figures fig2–fig6 that come after it.
- **Duplication:** the method colour and label maps are redefined in 13 functions; the three-panel "count / by mission / by depth" layout is duplicated verbatim in `fig9_real_planet_tls` and `fig10_mes_detection`; the grouped-bar loop is copied ~10 times.
- **Selection effects are never reported:** per-method failure counts (known planets: 147/949 excluded; Kepler quarters: up to 26/1000; injection grid: 70/343 empty configs) are dropped before computing medians or wins.

---

## Verification summary

Adversarial verification pass on 2026-09-22. For every issue I opened the cited lines. Every quoted number was recomputed from the JSON inputs with read-only Python. The ARE/bias table was re-derived by my own quadrature and a 4000-trial CPU Monte Carlo of the `umi.py` estimator. The published `fig5_known_planets.png` was inspected visually, and the PDF `/MediaBox` and `/Creator` fields and the `overleaf/v2` copies were compared. Paper line references were checked against `overleaf/v2/preprint.tex`. Nothing outside this file was modified.

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 07-1 | 🔴 High | ✅ Verified | Recount gives Kepler UMI 498 (390 over valid records), others 416; the published PNG shows the same |
| 07-2 | 🔴 High | ✅ Verified | No producer for the Kepler/K2 arrays; they also feed paper Table 2 and the abstract. `multi_mission.json` is pre-"Kepler fix" and stale |
| 07-3 | 🟠 Medium | ✅ Verified | Severity adjusted from 🔴; same root cause as 07-24. fig8's wotan values = `method_comparison_1k.json` |
| 07-4 | 🟠 Medium | ✅ Verified | No generator; untracked; identical md5 in both copies; w = 0.83/0.42 recomputed |
| 07-5 | 🟠 Medium | ✅ Verified | MediaBox = figsize; printed pt sizes check out (nominal AASTeX widths) |
| 07-6 | 🟠 Medium | ✅ Verified | Rp values and super-Earth/Neptune depths recomputed |
| 07-7 | 🟠 Medium | ✅ Verified | H-UMI MES is lowest at c=0 and 3rd of 4 at c=0.3; UMI has the best depth error at c ≤ 1 |
| 07-8 | 🟠 Medium | ✅ Verified | 22 per KIC vs 27 per planet; 19 of 40 box detections are "below floor" |
| 07-9 | 🟠 Medium | ✅ Verified | +2 against the best wotan (+3 against biweight); script confirms GLRT |
| 07-10 | 🟡 Low | ✅ Verified | Severity adjusted from 🟠; 654/651 vs "724"; non-paper label |
| 07-11 | 🟠 Medium | ✅ Verified | Both fig9 functions uncalled; SDE counts and expected_fp ≤ 0.48 confirmed |
| 07-12 | 🟠 Medium | ✅ Verified | Medians 20.1/29.2/37.6/36.9 confirmed; tie-order wording corrected |
| 07-13 | 🟠 Medium | ✅ Verified | No error bars anywhere; McNemar p = 0.648; binomial σ 2.8 pp |
| 07-14 | 🟠 Medium | ✅ Verified | ~17% floor at 5% for all methods; geometric vs LD-model depth |
| 07-15 | 🟡 Low | ✅ Verified | Paper Fig 4 caption L386–387 also repeats the "fastest and most accurate" overclaim |
| 07-16 | 🟡 Low | ✅ Verified | L406–414 as quoted; Tmag 12.8 figure from R6 |
| 07-17 | 🟡 Low | ✅ Verified | 14 `import json` lines; each dead-code item confirmed |
| 07-18 | 🟠 Medium | ✅ Verified | Two missing scripts; two write deleted 500-star files; Celix paths |
| 07-19 | 🟡 Low | ✅ Verified | Python 3.13 point is weak; the other items stand |
| 07-20 | 🔴 High | ✅ Verified | Quadrature and MC reproduce 0.84/0.65/0.44 and bias 0.19/0.43σ; paper L213–215 |
| 07-21 | 🟠 Medium | ✅ Verified | Severity adjusted from 🔴; paper §4.2 already concedes >5 h; grid table reproduced (α = 1.5) |
| 07-22 | 🟠 Medium | ✅ Verified | Corrected UMI breakdown at 3σ is 30%, not 40%; MC used α = 1.5 and n_iter 10 |
| 07-23 | 🟠 Medium | ✅ Verified | Doc mixes α = 1.5 / MAD with upper-RMS mentions; −208 ≈ α = 1.5 value |
| 07-24 | 🔴 High | ✅ Verified | 12.7 vs 15.8 confirmed; v0.9.1's 14.7 was a 200-star run; Table 1's 5–200 ppm columns are also unbacked |
| 07-25 | 🟡 Low | ✅ Verified | Median depth corrected to 479 ppm |
| 07-26 | 🟠 Medium | ✅ Verified | Arithmetic confirmed; the abstract uses 69×, not 37× (37× is §3.5 / Table 3) |
| 07-27 | 🟠 Medium | ✅ Verified | Corrected: `wotan_vs_hierarchical.md` has UMI 3.4, and only the JSON has 4.0 |
| 07-28 | 🟠 Medium | ✅ Verified | cuvarbase, nuance and lightkurve correctors exist (domain knowledge) |
| 07-29 | 🟡 Low | ✅ Verified | 33× vs 37× vs 22.8× |
| 07-30 | 🟡 Low | ✅ Verified | Severity adjusted from 🟠; claim is not in the paper; 37/38 savgol wins are shallow |
| 07-31 | 🟠 Medium | ✅ Verified | Depth-stratified medians reproduced (16.1/16.1/15.8 for >1%) |
| 07-32 | 🟡 Low | ✅ Verified | 14 ties confirmed; failure breakdown corrected (UMI failed on 18, alone on 8) |
| 07-33 | 🟠 Medium | ✅ Verified | No producer (`sigma_asymmetry_sweep.py` is unrelated); TESS row uses 12.7 |
| 07-34 | 🟡 Low | ✅ Verified | α = 3.2, 3.4 and 10 beat 3.0 at 0.1%; the Kepler run used α = 2.0 |
| 07-35 | 🟠 Medium | ✅ Verified | Conclusion contradicted at 0.1% and 0.3%; no producer |
| 07-36 | 🟡 Low | ✅ Verified | Boundary optimum; wording on 1–5% corrected |
| 07-37 | 🟡 Low | ✅ Verified | Config lacks α, scale, n_iter and path |
| 07-38 | 🟠 Medium | ✅ Verified | Kernel call uses α = 1.5; 70 null configs at P = 20/27 d |
| 07-39 | 🟡 Low | ✅ Verified | α = 2.0 and n_valid 974–1000 |
| 07-40 | 🟠 Medium | ✅ Verified | 3-method filter gives 827, not 802; script writes no savgol key |
| 07-41 | 🟠 Medium | ✅ Verified | Uncommitted merge; script now writes elsewhere; stale docstring |
| 07-42 | 🟠 Medium | ✅ Verified | Orphaned file predating v0.9.1; its K2 0.1% values match the Fig 6 caption |
| 07-43 | 🟠 Medium | ✅ Verified | bias/std = 0.43σ for normal and variable stars, from the JSON itself |

**Counts:** 43 issues. ✅ Verified 43, ❌ Refuted 0, ⚠️ Unclear 0. Final severities: 🔴 4, 🟠 26, 🟡 13. Four severities were adjusted: 07-3 and 07-21 from 🔴 to 🟠; 07-10 and 07-30 from 🟠 to 🟡.

**Accuracy corrections made in place:**
- Batch summary: "four of seven paper figures" became three (fig8 is not a paper figure); fig17 at c=0.3 is 3rd of 4, not lowest; the benchmarks/results input count went from 16 to 20 (17 used), and the total size from ≈25 to ≈31.8 MB.
- 07-12: tie-order attribution.
- 07-26: the abstract quotes 69×, not 37×.
- 07-27: the hierarchical doc's UMI time is 3.4 ms.
- 07-32: failure breakdown.
- 07-36: wording on the 1–5% trend.
- `known_planet_recovery_all.json`: depth quantiles.
- 07-25: median depth.
- `test_systematic.py` path lines.
- fig5 stale L301 banner added; fig9 1% tie noted.

**Coverage:** all 8 source and document files and all 10 JSONs have their own sections. The `generate_figures.py` walkthrough covers all 20 functions plus `__main__`, and I spot-checked every function line range against the source. Each document's section line ranges and at least three constants per file were spot-checked, as were each JSON's line count and headline numbers.

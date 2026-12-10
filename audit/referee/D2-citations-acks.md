# Cluster D2: Data provenance, citations and acknowledgements (R10, R19, G2, bibliography hygiene)

> **Scope.** Referee items R10 ("0.1 % error" wording; light-curve sources and citations), R19 (TESS/Kepler acknowledgements), G2 (the large searches and classifiers named in the referee's general remarks), and hygiene of `overleaf/v2/references.bib`. The manuscript under revision is [preprint.tex](../../overleaf/v2/preprint.tex) (660 lines) with [references.bib](../../overleaf/v2/references.bib) (156 lines). I edited nothing in the manuscript, bib, figures or code. My helper scripts and their outputs are in [`_scratch/`](_scratch/) (all `d2_*`). Every reference below was checked against Crossref, DataCite or arXiv on 2026-09-23. ADS rejects anonymous requests (HTTP 405), so no field comes from ADS.

## Summary

- **The paper's results use only NASA pipeline PDCSAP flux (`PDCSAP_FLUX`), and no FFI or HLSP products.** Traced through every paper-era loader and checked against FITS headers:
  - **TESS:** SPOC 2-min target light curves (`*-s_lc.fits`, renamed locally to `tic{TIC}_s{NNNN}.fits`). The sector-6 files were deleted. The copy MAST serves today is `spoc-5.0.20-20201120` (header read over HTTP). A surviving S1 file from the same downloader shows `spoc-5.0.10`, 2-min, `msMAP`.
  - **Kepler:** DR25 SOC 9.3 light curves: long cadence (29.4 min) for Q5, Q9 and Q17, and **short cadence** (58.8 s) for the paper's "Q2".
  - **K2:** C5 long cadence.
  - **Consequence for citations:** Caldwell et al. (2020) (TESS-SPOC FFI) is **not** needed. ~~Twicken et al. (2010) and Morris et al. (2020) (SAP) are needed **only** if Table 3 keeps its "full pipeline" timing.~~ **Referee-check:** cite Twicken et al. (2010) and Morris et al. (2020) in every case (corrected on referee-check), because PDCSAP is PDC-corrected SAP photometry (see R10b). The Table 3 timing also ingests `SAP_FLUX` in an optional anomaly-detection track; no accuracy result reads SAP.
- **Required new citations (R10):**
  - Jenkins et al. 2016 (SPOC), plus the MAST dataset DOIs
  - Stumpe et al. 2012, 2014 and Smith et al. 2012 (PDC)
  - Jenkins et al. 2010a,b (Kepler SOC and long cadence)
  - Gilliland et al. 2010 (Kepler short cadence, because "Q2" is SC)
  - Van Cleve et al. 2016 (K2 products)
  - Ricker 2015, Borucki 2010 and Howell 2014 are already in the bib.
  - For the known-planet catalogs: Guerrero et al. 2021 plus the ExoFOP DOI (the TOI list is an **ExoFOP-TESS export**, not the NASA Exoplanet Archive as L395–397 says), and Thompson et al. 2018 plus the NEA KOI-table DOI.
  - All BibTeX is below and verified. The referee's six applicable entries match Crossref author counts, volumes and pages.
- **Correct two provenance errors in the text.** The multi-quarter Kepler test (L431–433, Fig. 7) calls Q2 "1000 stars each" in a "long-cadence" set. It is really 1,000 monthly **short-cadence** light-curve segments of 956 distinct stars. The known-planet Kepler light curves are a mix: 466 Q17 LC, 163 Q5 LC, 67 Q9 LC and 25 Q2 SC (of 721).
- **R10 wording.** The ambiguous phrase is at [L267–268](../../overleaf/v2/preprint.tex#L267). I give replacement text that names the injected depth (0.1 % = 1000 ppm) and defines "depth recovery error" once. Its 11.3 % comes from the 1,000-star per-star run, not the 10k α-sweep that the paragraph describes. It was originally printed by `bootstrap_ci.py` (v1, unsaved), and `humi_aggressive.json` (11.26 %, n=938) is a later stored reproduction (corrected on referee-check). The −1857 ppm and 9.4 %→4.9 % in the same paragraph have no stored source. They must be regenerated (cluster B / C) or dropped.
- **R19.** L650–655 lack every requested mission sentence and credit `lightkurve`, which no code imports. I give a drop-in `acknowledgments` block: the referee's text verbatim, plus K2/MAST, NASA Exoplanet Archive and ExoFOP lines, plus an AASTeX `\software{}` line (PyTorch, NumPy, SciPy, Astropy, astroquery, wotan, Matplotlib).
- **G2.** All named works exist and are verified:
  - Kunimoto et al. 2021 (RNAAS 5, 234) and 2022 (ApJS 259, 33)
  - Roth et al. 2026 (ApJS 284, 19)
  - Yu et al. 2019 (AJ 158, 25) and Tey et al. 2023 (AJ 165, 95)
  - Valizadegan et al. 2022 (ApJ 926, 120), 2023 (AJ 166, 28) and 2025 (AJ 170, 287)

  **Exception:** "Hadjigeorghiou et al. 2026" (RAVEN) is still arXiv:2509.17645 (2025, "submitted to MNRAS"). No journal version is found in Crossref or arXiv. The 2026 RAVEN survey paper is Lafarga et al. 2026, MNRAS 548, stag512. I propose citing both. Insertion points: the end of Intro ¶1 (downstream consumers) and a new paragraph in §4.8 (massive FFI searches), worded as potential benefit only (R1).
- **Bib hygiene.** All 16 `\cite` keys resolve, none is unused, and there are no duplicate keys or DOIs. All 12 DOIs match Crossref. Fixes needed:
  - wotan's title should be "Wōtan … Detrending".
  - `pytorch2019`, `lightkurve2018`, `tukey1977` and `hampel1986` lack identifiers.
  - Welsch and Savitzky–Golay are used as baselines but never cited.
  - The NEA now asks for Christiansen et al. 2025 in place of Akeson 2013.
  - The referee's entries use `\pasp`, `\apjl` and `\procspie`, which `aastex631.cls` defines. `\rnaas` is not defined.
- **Decisions for the author:**
  1. ~~Cite SAP references or not. This depends on how Table 3 is redefined.~~ Referee-check: cite them in every case (corrected on referee-check). Table 3 only decides whether the Track B sentence is needed.
  2. For Q2, either relabel it as short cadence or re-run with Q2 long cadence (about 1,000 downloads plus a ≈2-min GPU run).
  3. Place the data description as an unnumbered paragraph (keeps the referee's section numbers) or as a new `\subsection`.
  4. Remove `lightkurve`.
  5. If cluster A's new magnitude-spanning experiment uses FFI light curves, Caldwell 2020 (TESS-SPOC) or the QLP papers become required.

---

### R10a: "0.1 % error" is ambiguous

**Referee-check:** ✅ Would satisfy. The rewrite names the injected depth (0.1 % = 1000 ppm) wherever "0.1 % error" appeared and defines the metric once, which is exactly what R10 asks for. Before use, apply the three fixes below (corrected on referee-check):
- The cross-reference for the baseline offset pointed at the wrong section.
- The retained "outperforms MAD at every injected depth" sentence is itself unsourced, not only its numbers.
- The aggressive-mode offset is asserted but never measured.

- **Referee asks:** In §3.1 "0.1 % error" is ambiguous. It seems to mean transit depth, and should say so explicitly.
- **Manuscript location:**
  - [preprint.tex:L267–L268](../../overleaf/v2/preprint.tex#L267): "An aggressive setting of $\alpha = 10$, $c = 2.5$ further reduces the 0.1\% error to 11.3\% at the cost of $-1857$~ppm bias."
  - The same construction appears at [L269–L272](../../overleaf/v2/preprint.tex#L269): "…with the largest improvement at 0.3\% depth where the error drops from 9.4\% (MAD) to 4.9\% (upper-RMS)".
  - Weaker variants appear at [L426–L428](../../overleaf/v2/preprint.tex#L426) ("at 0.1\% depth, UMI achieves 4.2\% error"), [L432](../../overleaf/v2/preprint.tex#L432) ("3.7 to 5.2\% error at 0.1\% depth") and [L599–L601](../../overleaf/v2/preprint.tex#L599).
  - The abstract ([L42–L44](../../overleaf/v2/preprint.tex#L42), "depth recovery error at 0.1\% transit depth") is already explicit.
- **Category:** text edit.
- **What already exists:**
  - 11.3 % = UMI aggressive (α=10, c=2.5), median per-star |error| for 1000-ppm injections on the 1,000-star S6 evaluation sample. From [results/hierarchical/humi_aggressive.json](../../results/hierarchical/humi_aggressive.json): `UMI aggressive, depth 0.001, n 938, median_err_pct 11.26, median_bias_pct -7.8`. UMI default is 15.79 % (n=954).
    - **Provenance (corrected on referee-check):** `humi_aggressive.json` (dated 2026-04-09 19:02) is a later *stored reproduction*, not the original source. v1 ([paper/preprint.tex:L245, L291](../../paper/preprint.tex#L245), file date 2026-04-08) already quoted 11.3 % with a bootstrap CI of +1.1/−0.9 %. That value came from `bootstrap_ci.py`, which only printed to stdout ([08 C4](../08-paper-manuscript.md)). The reproduction agrees to rounding (500 ppm: 17.75 against 17.7 in Table 1).
    - **Different subsets (added on referee-check):** 11.26 % (n=938) and 15.79 % (n=954) are medians over different subsets, because light curves with a non-positive recovered depth are dropped. Cluster C must decide whether to disclose this (see R11).
  - The 10k α-sweep that §3.1 describes ([results/asymmetry_10k_stars.json](../../results/asymmetry_10k_stars.json)) has no α=10 row and gives 14.4 % at α=2, depth 0.001.
    - **Metric not documented (corrected on referee-check):** no script in the repo writes `asymmetry_10k_stars.json`. Only [generate_figures.py:L373](../../figures/generate_figures.py#L373) reads it, and [validate_large_sample.py](../../benchmarks/validate_large_sample.py) writes `asymmetry_validation_2k.json`. The metric |median_i(d̂_i) − d|/d at [validate_large_sample.py:L105–L106](../../benchmarks/validate_large_sample.py#L105) is therefore *inferred* for the 10k sweep by analogy with the 2k script, not documented.
  - −1857 ppm and 9.4 %/4.9 % have no stored source ([08 C21, C22](../08-paper-manuscript.md)).
- **Gap:**
  - The sentence names neither the quantity in "0.1 %" (the injected depth) nor the metric.
  - It silently mixes the 1,000-star per-star sample with the 10k-star paragraph.
  - Two of its numbers are unsourced.
- **Proposed action:**
  1. Define the convention once, as the first sentence of §3.1 at [L263](../../overleaf/v2/preprint.tex#L263), or in the new data paragraph (R10b):
     ```latex
     Throughout Section~\ref{sec:validation}, synthetic transits are injected
     with a fractional depth $d$ (for example $d = 0.1\%$, i.e.\ 1000~ppm), and
     the \emph{depth recovery error} is the fractional deviation of the
     recovered depth $\hat{d}$ from the injected depth, $|\hat{d}-d|/d$,
     quoted in percent. An ``error of 15.8\% at 0.1\% depth'' therefore means
     that the depth of a 1000-ppm transit is recovered with a typical
     deviation of 158~ppm.
     ```
     Cluster C (metrics, R11) must decide whether this is the per-light-curve median of |d̂−d|/d or |median d̂ − d|/d, and must use one metric everywhere. The sentence above works for either once the qualifier is added.
  2. Replace L267–L272 with the following. This needs two new labels: `\label{sec:injection}` after `\subsection{Injection-Recovery: Depth Regime Characterization}` at L287, and `\label{sec:theory}` after `\subsection{Theoretical Properties}` at L208.
     - **Label fix (corrected on referee-check):** the draft pointed the offset at `\label{sec:asymmetry}` (L227). That label is §2.5 "Asymmetry Parameter Selection", which does not discuss the offset. The −451 ppm offset is described in §2.4 "Theoretical Properties" (L208–L224, currently unlabelled) and plotted in the Fig. 6 right panel, but only for α ≤ 3.
     ```latex
     An aggressive setting ($\alpha = 10$, $c = 2.5$) further reduces the depth
     recovery error for transits injected at 0.1\% (1000~ppm) depth, to 11.3\%
     on the 1000-light-curve evaluation sample of
     Section~\ref{sec:injection} (15.8\% for the default setting;
     Table~\ref{tab:tess}). Because the baseline offset grows with $\alpha$
     (Section~\ref{sec:theory} and Figure~\ref{fig:asymmetry}, right), this
     setting is expected to carry a larger offset than the default.
     % Keep the next sentence ONLY if regenerated by a stored script; otherwise
     % delete it entirely (corrected on referee-check):
     % We also verified that the upper-RMS scale outperforms the standard MAD at
     % every injected depth; the largest improvement is for transits injected at
     % 0.3\% (3000~ppm) depth, where the depth recovery error drops from 9.4\%
     % (MAD) to 4.9\% (upper-RMS).
     ```
     **TODO:** the −1857 ppm figure is dropped here on purpose. Re-insert it only if cluster B regenerates it.
     - **Over-claiming (corrected on referee-check):**
       - The draft kept "the upper-RMS scale outperforms the standard MAD at every injected depth" as a plain statement. That claim has no stored source either ([08 C22](../08-paper-manuscript.md)), so the whole sentence is now conditional, not only 9.4 %/4.9 %.
       - The draft's "at the cost of a larger baseline offset" asserted an offset that no stored result measures at α=10, c=2.5. `asymmetry_10k_stars.json` stops at α=3 (−896 ppm). The replacement only says it is *expected* from the monotonic trend. Quote a number only if cluster B measures it.
     - **Optional, for R11 (added on referee-check):** the error is predominantly an underestimate. The median signed error at 1000 ppm is −12.65 % (default) and −7.8 % (aggressive) in `humi_aggressive.json`. Saying so in the metric definition pre-empts R11.
  3. Apply the same pattern at L427–L428 ("for transits injected at 0.1\% depth, UMI's depth recovery error on 1000 Kepler Q5 light curves is 4.2\%, versus 14.6\% for the biweight"), at L432 ("3.7 to 5.2\% depth recovery error for 0.1\%-deep transits") and at L600 ("improvement over the biweight for 0.1\%-deep transits"). The 14.6 % itself is unsourced ([08 C6](../08-paper-manuscript.md)) and belongs to cluster C.
- **Proposed stance for the response letter:** Agree. "0.1 %" refers to the injected transit depth (1000 ppm). We now define the depth-recovery-error metric once at the start of §3 and use "error for transits injected at X % depth" throughout.
- **Effort:** S (<1 h) for the text. No compute.
- **Risks / decision points:**
  - The final wording depends on cluster C's single-metric decision and cluster B's bias numbers.
  - Do not requote −1857 ppm or 9.4/4.9 % without a stored source.

### R10b: Cite the light-curve sources (TESS SPOC, PDC, Kepler SOC)

**Referee-check:** ⚠️ Partially. The data paragraph names the product, cadence and flux column and cites SPOC, PDC and Kepler SOC (Jenkins 2010a/b). It also corrects the TOI and Q2 provenance. That covers the core of R10. What is still missing (corrected on referee-check):
1. **SAP citations are only conditional.** Twicken 2010 and Morris 2020 are proposed only if Table 3 keeps Track B. `PDCSAP_FLUX` is the PA-module SAP photometry after PDC correction, and the referee writes that for Kepler "the references for the PDC-SAP and SAP light curves are the same". A SPOC reviewer will expect item (c) as well. Cite both **unconditionally**, and replace the unverified `morris2020` entry with the ADS export.
2. **Q2 in the known-planet text.** The replacement for L393–L397 still calls every Kepler light curve a "quarter", but 25 are one month of Q2 short cadence.
3. **Q2 at L432.** Its "3.7–5.2 %" range starts at the short-cadence Q2 value.

Items 2 and 3 are fixed in the actions below.

- **Referee asks:** Cite the light-curve sources. For TESS, say which of the several products was used. If SPOC, cite Jenkins 2016 (SPOC); Stumpe 2012, 2014 and Smith 2012 (PDC-SAP); Twicken 2010 and Morris 2020 (SAP); and Caldwell 2020 if TESS-SPOC FFI light curves were used. For Kepler, also cite Jenkins 2010a (SOC) and 2010b (long cadence).
- **Manuscript location:** No data section exists. The products are mentioned only implicitly:
  - [L263–L264](../../overleaf/v2/preprint.tex#L263) "2,000 TESS stars … from TESS sector~6"
  - [L297–L298](../../overleaf/v2/preprint.tex#L297) "1,000 real TESS sector~6 stars and 1,000 Kepler quarter~5 stars"
  - [L393–L397](../../overleaf/v2/preprint.tex#L393) "single-sector or single-quarter light curves obtained from the MAST archive. Planet ephemerides were obtained from the NASA Exoplanet Archive \citep{akeson2013} (TESS Objects of Interest catalog and Kepler cumulative table)"
  - [L424–L433](../../overleaf/v2/preprint.tex#L424) (K2; "Multi-quarter Kepler validation (Q2, Q5, Q9, Q17; 1000 stars each)")
  - [L462–L463](../../overleaf/v2/preprint.tex#L462) "real TESS sector~6 data (19,618 stars)"

  Neither `PDCSAP` nor `SPOC` nor any product citation appears anywhere in the file. **Correction (corrected on referee-check):** `cadence` *does* appear. See L132 ("$W = 361$ for TESS 2-minute cadence \citep{ricker2015}"), L539–L540 ("Kepler's 30-minute cadence … TESS 2-minute cadence") and L608. So the 2-min TESS cadence is stated in passing, but no product, pipeline or flux column is.
- **Category:** text edit + citation.
- **What already exists (verified):**

  | Paper dataset | Loader | Product actually read (evidence) |
  |---|---|---|
  | TESS S6: 2k/10k α set, 1k tables, speed | [bootstrap_ci.py:L15–L32](../../benchmarks/bootstrap_ci.py#L15), [validate_large_sample.py:L27–L43](../../benchmarks/validate_large_sample.py#L27), [humi_aggressive.py:L66–L73](../../benchmarks/hierarchical/humi_aggressive.py#L66), [bench_all_methods.py:L23–L31](../../benchmarks/bench_all_methods.py#L23), [bench_real_tess.py:L24–L33](../../benchmarks/bench_real_tess.py#L24) | `hdul[1]["PDCSAP_FLUX"]`, with `(QUALITY & 3455)==0` (bits 1–7, 9, 11, 12). The files came from the Celix downloader (`Celix/celix/data/download.py:41–71`: `obs_collection="TESS"`, `dataproduct_type="timeseries"`, `productSubGroupDescription="LC"`), i.e. the SPOC 2-min `*-s_lc.fits` product, renamed `tic{TIC}_s0006.fits`. The local S6 folder is deleted. MAST's current S6 file (`tess2018349182500-s0006-0000000004351100-0126-s_lc.fits`) has `ORIGIN=NASA/Ames`, `CREATOR=…LightCurveExporterPipelineModule`, `PROCVER=spoc-5.0.20-20201120`, `DATA_REL=42`. A surviving S1 file from the same download has `spoc-5.0.10-20200904`, `TIMEDEL=0.0013889 d` (2 min), `PDCMETHD=msMAP`, and columns `SAP_FLUX`, `PDCSAP_FLUX`. |
  | TESS known planets (82 records, 81 in the 802) | [rerun_planets.py:L14–L47](../../benchmarks/rerun_planets.py#L14) | Same SPOC 2-min PDCSAP. Joining the ExoFOP "Sectors" column bounds the sectors to **S6–S12**: 43 of 82 records have no S6/7/12 coverage, so the JSON is **not** from the deleted S6/7/12-only `validate_known_planets.py`. S1 is never the last-indexed file for any record. One sector per planet. |
  | Kepler Q5 (Table 2), Q9, Q17 | [validate_kepler_quarters.py:L32–L49](../../benchmarks/validate_kepler_quarters.py#L32) | `data/kepler/kplr*-{2010174085026,2011177032512,2013131215648}_llc.fits` (13,673 / 16,474 / 44,604 files). Headers: `TELESCOP=Kepler`, `DATA_REL=25`, `OBSMODE=long cadence`, `TIMEDEL=0.0204336 d` (29.4 min), SOC `9.3.23–9.3.33`. Among the first 1,000 Q5 files: `PDCMETHD` is multiScaleMap 938, regularMap 62. `PDCSAP_FLUX` with `SAP_QUALITY==0`. |
  | Kepler "Q2" (Fig. 7, L431) | same, `QUARTER==2` | **No Q2 long-cadence file exists on disk.** The 1,492 `QUARTER=2` files are monthly **short-cadence** `*_slc.fits` (`TIMEDEL=0.000681 d` = 58.8 s, `PDCMETHD=quickMap` 1000/1000, DR25). The first 1,000 = **956 distinct KICs** (21 KICs contribute 3 months). `results/README.md:L16` counts these in "76,243 … long-cadence" files (13,673+16,474+44,604+1,492 = 76,243). |
  | Kepler known planets (721) | [rerun_planets.py:L22–L25, L49–L67](../../benchmarks/rerun_planets.py#L22) | For each KIC, the last file in directory order, i.e. the latest quarter on disk: **466 Q17 LC, 163 Q5 LC, 67 Q9 LC, 25 Q2 SC**. This assumes the directory was unchanged since the 2026-04-02 run. `kepler_multi_quarter.json` (2026-04-01) already used all four quarters. |
  | K2 C5 (Fig. 6, L428) | no script for the v2 numbers (hard-coded, [08 C41](../08-paper-manuscript.md)); the post-v2 [multi_mission_injection.py:L28–L60](../../benchmarks/hierarchical/multi_mission_injection.py#L28) reads the same folder | `data/k2/ktwo*-c05_llc.fits` (21,008). `OBSMODE=long cadence`, `DATA_REL=31`, `PDCMETHD` robust 899 / noFit 66 / MAP 35 (first 1,000). `PDCSAP_FLUX`, `SAP_QUALITY==0`. |
  | Catalogs | [rerun_planets.py:L9, L29–L34, L50–L55](../../benchmarks/rerun_planets.py#L29) | TESS: `Celix/data/catalogs/toi_catalog.csv` (file date 2026-03-11). Its header (`TIC ID,TOI,Previous CTOI,Master,SG1A,…,TFOPWG Disposition`) is the **ExoFOP-TESS TOI export**, filtered to TESS or TFOPWG disposition `KP`. Kepler: a **live** query of the NASA Exoplanet Archive `cumulative` table (`koi_disposition='CONFIRMED'`), not pinned. |
  | SAP flux | [bench_real_tess.py:L31–L32](../../benchmarks/bench_real_tess.py#L31), [pipeline.py:L269–L286](../../torchflat/pipeline.py#L269), [speedup_comparison.md:L7–L9](../../results/speedup_comparison.md#L7) | `SAP_FLUX` goes only to Track B (FFT high-pass anomaly detection) inside `preprocess_sector`. That track is on by default (`--skip-track-b` unset). `speedup_comparison.md` says the 154/s "full pipeline" includes Track B. **No accuracy result reads SAP.** |

  - No FFI, QLP, TESS-SPOC HLSP, K2SFF or EVEREST product is read anywhere. A grep of `benchmarks/`, `benchmarks/hierarchical/` and `figures/` for `hlsp|qlp|tess-spoc|k2sff|everest|fast-lc|ffi` finds only one prose string (`hierarchical/summarize.py:432`, "…TESS QLP…"), and no product path. `lightkurve` is imported nowhere. TESS downloads used `astroquery.mast`, per the Celix doc "Celix Data Acquisition (Layer 1).md" and `download.py`.
  - The v2 bib has mission papers `ricker2015`, `borucki2010` and `howell2014` ([references.bib:L74–L104](../../overleaf/v2/references.bib#L74)), and no product, pipeline or catalog papers.
  - **Re-verified on referee-check** (scripts `_scratch/d2rc_*`, all CPU):
    - FITS headers of the surviving S1, Q5, Q17, Q2-SC and C5 files match the table (`d2rc_hdr_spot.out`).
    - MAST S6 header, re-read over HTTP: `PROCVER=spoc-5.0.20-20201120`, `DATA_REL=42`, `SECTOR=6`.
    - `tesscurl_sector_6_lc.sh` has 19,995 entries, against 19,618 in the local log.
    - File counts on disk: 13,673 / 16,474 / 44,604 / 1,492 Kepler, 21,008 K2 and 15,889 S1.
    - The first 1,000 Q2 SC files cover 956 KICs (933×1, 2×2, 21×3).
    - Loader lines, the 3455 mask and the `SAP_QUALITY==0` filter are as quoted.
  - **Thompson et al. 2018 is the right KOI citation (verified on referee-check).** A TAP query of the NEA `cumulative` table (`d2rc_koi_prov.csv`) shows `koi_parm_prov = q1_q17_dr25_koi` for 2,731 of 2,748 confirmed KOIs; the rest are 12 `q1_q16_koi` and 5 `q1_q17_dr24_koi`. So `koi_depth`, `koi_period` and the other ephemerides used by `rerun_planets.py` are essentially DR25 values.
  - **The multi-quarter spread is partly a cadence effect (added on referee-check).** `kepler_multi_quarter.json` at 0.1 % depth gives Q2 (SC) 3.7 % (n_valid 974), Q5 4.2 %, Q9 4.5 % and Q17 5.2 %. The low end of L432's "3.7 to 5.2 %" is the short-cadence set, so the long-cadence-only range is 4.2–5.2 %. The "stable across epochs" statement at L433–L435 therefore compares unlike cadences (W=735 for SC against 25 for LC, verified: round(0.5/Δt)|1).
- **Gap:**
  - No sentence says which product, cadence or flux column was used.
  - No SPOC, PDC or SOC citations.
  - The TOI catalog is misattributed to the NEA.
  - "Q2" is described as though it matched the other quarters.
  - The KOI table version is unpinned.
- **Proposed action:**
  1. **Insert a data paragraph** at the start of §3, after [L258](../../overleaf/v2/preprint.tex#L258) and before `\subsection{Asymmetry Parameter Validation}`. As an unnumbered `\paragraph` it keeps the referee's §3.1–3.5 numbering valid for the response letter. Also add `\label{sec:known}` after L391 and `\label{sec:speed}` after L460.
     ```latex
     \paragraph{Data products.}
     All light curves analysed in this paper are public pipeline products
     retrieved from the Mikulski Archive for Space Telescopes (MAST). In every
     case we detrend the Presearch Data Conditioning simple aperture photometry
     flux (\texttt{PDCSAP\_FLUX}), which has been corrected for instrumental
     systematics and for aperture crowding
     \citep{stumpe2012,smith2012,stumpe2014}. For TESS \citep{ricker2015} we
     use the 2-min cadence target light curves produced by the Science
     Processing Operations Center \citep[SPOC;][]{jenkins2016} at NASA Ames
     Research Center \citep{mast_tess_lc}: sector~6 (SPOC release
     \texttt{spoc-5.0.20}) for the injection--recovery and speed tests, and
     one sector between 6 and 12 per planet for the known-planet comparison
     (Section~\ref{sec:known}). Cadences with any of the \texttt{QUALITY}
     bits in the mask 3455 set, or with non-finite flux, are discarded.
     For Kepler \citep{borucki2010} we use Data Release~25 light curves from
     the Kepler Science Operations Center pipeline
     \citep{jenkins2010a,jenkins2010b,mast_kepler_lc}: long-cadence
     (29.4-min) light curves from quarters 5, 9 and 17, and short-cadence
     (58.8-s) light curves \citep{gilliland2010} for quarter~2. For K2
     \citep{howell2014} we use campaign~5 long-cadence light curves
     \citep{vancleve2016,mast_k2_lc}. For Kepler and K2 we keep only cadences
     with \texttt{SAP\_QUALITY}~$=0$. Ephemerides and reference depths for the
     known-planet comparison were taken from the TESS Objects of Interest
     catalog \citep{guerrero2021} as exported from ExoFOP-TESS
     \citep{exofop} on 2026 March~11 (TOIs dispositioned as previously known
     planets), and from the cumulative Kepler Objects of Interest table
     \citep{thompson2018,nea_koi} of the NASA Exoplanet Archive
     \citep{christiansen2025} (confirmed planets), queried on 2026 April~2.
     \label{sec:data}
     ```
     **Conditional sentence:** add it only if Table 3 keeps the "full pipeline" that includes Track B:
     ```latex
     The throughput benchmark of Section~\ref{sec:speed} additionally reads
     the simple aperture photometry flux (\texttt{SAP\_FLUX};
     \citealt{twicken2010,morris2020}) for an optional anomaly-detection
     stage; no accuracy result in this paper uses SAP flux.
     ```
     **TODO** for the author to confirm: the KOI query date (the JSON mtime is 2026-04-02 10:07, and the query is live, [rerun_planets.py:L50](../../benchmarks/rerun_planets.py#L50)), the TOI export date (file mtime 2026-03-11), and whether "spoc-5.0.20" should be stated. It is inferred from MAST's current S6 product, because the local copies are gone.
     - **Referee-check recommendation:** delete "(SPOC release \texttt{spoc-5.0.20})". The version of the deleted local files cannot be demonstrated, and a SPOC referee may check it. "Sector~6 SPOC 2-min light curves retrieved from MAST in March 2026" is safe and still specific.
     - **Make SAP unconditional (corrected on referee-check):** per the verdict above, move the SAP citations into the main paragraph instead of the conditional sentence. For example, change "the Presearch Data Conditioning simple aperture photometry flux (\texttt{PDCSAP\_FLUX})" to "the Presearch Data Conditioning \citep{stumpe2012,smith2012,stumpe2014} version of the simple aperture photometry \citep{twicken2010,morris2020} flux (\texttt{PDCSAP\_FLUX})". Keep the conditional Track B sentence only to explain the SAP read in Table 3.
  2. **Replace [L393–L397](../../overleaf/v2/preprint.tex#L393)** (cluster D1 owns the R12 renaming of this section, so keep the wording neutral):
     ```latex
     We compared the methods on 802 confirmed exoplanets (81 TESS, 721 Kepler),
     each using a single light curve: one TESS sector (between 6 and 12), or
     for Kepler the latest available long-cadence quarter among Q5, Q9 and
     Q17 (696 planets) or, where none was available to us, one month of Q2
     short-cadence data (25 planets; Section~\ref{sec:validation}, Data
     products). Ephemerides and reference
     depths come from the ExoFOP-TESS TOI catalog
     \citep{guerrero2021,exofop} and the NASA Exoplanet Archive cumulative KOI
     table \citep{thompson2018,nea_koi}.
     ```
     (Corrected on referee-check.) The draft said "a single TESS sector or Kepler quarter (for Kepler, the latest of Q2, Q5, Q9 and Q17)". That is inaccurate for the 25 planets whose only on-disk file is one Q2 short-cadence month. The counts 466 + 163 + 67 = 696 LC and 25 SC come from `d2_kepler_planet_products.out`.
  3. **Fix [L431](../../overleaf/v2/preprint.tex#L431)** (and the Fig. 7 caption at [L453–L454](../../overleaf/v2/preprint.tex#L453)). Replace "(Q2, Q5, Q9, Q17; 1000 stars each)" with "(long-cadence Q5, Q9 and Q17 and short-cadence Q2; 1000 light curves each, the Q2 set comprising monthly segments of 956 stars)". The alternative is decision point 2 below.
     - **L432 fix (added on referee-check):** also change "3.7 to 5.2\% error at 0.1\% depth across all four quarters" to "4.2 to 5.2\% for the three long-cadence quarters (3.7\% for the short-cadence Q2 set)". Otherwise the relabelled sentence still pools unlike cadences.
  4. **Add the BibTeX** from "Consolidated BibTeX" below: 6 referee entries (renamed keys), `gilliland2010`, `vancleve2016`, `guerrero2021`, `thompson2018`, `christiansen2025`, 5 dataset entries, and `twicken2010`/`morris2020`, which are now required rather than conditional (corrected on referee-check). Do **not** add `caldwell2020` (TESS-SPOC FFI is not used), unless the new experiment below needs it.
- **Proposed stance for the response letter:** Agree. All results use PDCSAP flux from NASA pipeline products retrieved from MAST:
  - TESS SPOC 2-min target light curves (sector 6, plus sectors 6–12 for the known-planet test)
  - Kepler DR25 long-cadence light curves (Q5, Q9, Q17) and short-cadence light curves (Q2)
  - K2 C5 long cadence

  We added a "Data products" paragraph with the SPOC, PDC, SAP (Twicken et al. 2010; Morris et al. 2020, added on referee-check) and Kepler SOC references the referee lists, plus Gilliland et al. 2010 for the short-cadence data and Van Cleve et al. 2016 for K2. We did not cite Caldwell et al. (2020), because no FFI light curves were used. We also corrected the source of the TOI ephemerides (ExoFOP-TESS) and relabelled the Kepler Q2 set as short cadence.
- **Effort:** M (half a day): paragraph, three text fixes, about 20 bib entries, compiling and checking. No compute. **Optional Q2-LC re-run:** S. Download the ~1,000 Q2 long-cadence files, about 0.4 GB (estimated, not measured), then one GPU run. `kepler_multi_quarter.json` records `total_time_sec 485.4` for all four quarters, so ≈2 min per quarter.
- **Risks / decision points:**
  1. **SAP citations (Twicken 2010, Morris 2020).** ~~They are required only if Table 3 stays "full pipeline with Track B". Whoever redefines Table 3 (speed claims; see [08 C46–C49](../08-paper-manuscript.md)) decides. If Table 3 becomes detrend-only on PDCSAP, omit both.~~ **Referee-check:** cite both in every case (corrected on referee-check). PDCSAP is derived from the SAP photometry of the PA module, and the referee groups the Kepler "PDC-SAP and SAP" references together. Omitting them costs a second-round comment; including them costs two bib entries. Table 3's scope decides only whether the extra Track B sentence is needed.
  2. **Q2 short cadence.** Either keep it and describe it honestly (cite Gilliland 2010), or re-run on Q2 LC so that all four quarters share a cadence and W=25. The W for SC is 0.5 d / 58.8 s → 735 points (vs 25 for LC), so the Q2 point in Fig. 7 is not like-for-like.
  3. **The S6 SPOC version is inferred.** The local folder is gone ([08-23](../08-paper-manuscript.md)). MAST lists 19,995 S6 LC targets against 19,618 in the local folder, so a re-download plus `sorted(glob)[:N]` would not reproduce the exact sample. A manifest must come from stored per-star IDs, if any.
  4. **New experiments.** If cluster A's magnitude-spanning injection/detection test (R2) uses FFI light curves to reach faint stars, add Caldwell et al. 2020 (TESS-SPOC; the referee supplied the BibTeX) or the QLP references (Kunimoto et al. 2021, below). If it uses TLS, `hippke2019tls` is already in the bib. If it uses `batman`, add Kreidberg 2015 (not verified here, TODO).
  5. **Dataset DOIs as bib entries.** This is the AAS convention. OJAp does not require it, but it costs nothing.

### R19: TESS and Kepler acknowledgements

**Referee-check:** ✅ Would satisfy. The first paragraph of the proposed block matches the referee's R19 text exactly: a whitespace-normalised comparison finds 1,057 identical characters. Removing the unused `lightkurve` credit and adding the real software list is correct.

Two corrections (corrected on referee-check):
- The K2 sentence was presented as MAST's own wording, but it is an abridged adaptation. It is now replaced with the MAST text.
- The software versions should come from the recorded results environment, not from `.venv312`.

- **Referee asks:** Include the given TESS/Kepler acknowledgement text (MAST/STScI, NASA SMD funding, TESS Science Office/SPOC, NASA HEC/NAS for SPOC products, Kepler Discovery mission, Kepler SOC and Science Office).
- **Manuscript location:** [preprint.tex:L650–L655](../../overleaf/v2/preprint.tex#L650):
  > "We thank the TESS and Kepler teams for making their data publicly available through MAST. This work made use of \texttt{PyTorch} \citep{pytorch2019}, \texttt{wotan} \citep{hippke2019}, and \texttt{lightkurve} \citep{lightkurve2018}."
- **Category:** text edit + citation.
- **What already exists:**
  - None of the requested sentences.
  - `lightkurve` is credited but never imported. A grep of all `*.py` for `import lightkurve|from lightkurve` finds nothing, and it is not in `pyproject.toml` ([08-24, 08-29](../08-paper-manuscript.md)).
  - Software actually used by the paper's results:
    - `astropy` (all FITS I/O: [bootstrap_ci.py:L10](../../benchmarks/bootstrap_ci.py#L10) etc.)
    - `numpy`
    - `scipy` (`savgol_filter` baseline in `bootstrap_ci.py` / `bench_all_methods.py`)
    - `torch`
    - `wotan` (baselines)
    - `matplotlib` ([generate_figures.py:L9–L11](../../figures/generate_figures.py#L9))
    - `astroquery.mast` (TESS download in the Celix downloader)
  - Current versions in `.venv312`: astropy 7.2.0, astroquery 0.4.11, numpy 2.4.3, scipy 1.17.1, torch 2.4.1, wotan 1.10. These are not necessarily the versions used in April 2026 (TODO: the author should confirm before quoting versions).
    - **Correction (corrected on referee-check):** `.venv312` is *not* the results environment. [results/README.md:L8–L11](../../results/README.md#L8) (the same at `HEAD`) records the environment that produced the results: ROCm 7.2, **Python 3.13, PyTorch 2.9.1+rocmsdk20260116**. Quote PyTorch from there. The other package versions of that environment are not recorded.
  - `aastex631.cls` provides `\software{}` (class line 1641).
- **Gap:** Every requested sentence is missing. The software credits are inaccurate (lightkurve) and incomplete (astropy, numpy, scipy, matplotlib, astroquery). There are no NEA or ExoFOP acknowledgements, although both services were used.
- **Proposed action:** Replace L650–L655 with the block below. The first paragraph is the referee's text **verbatim**. The NEA and ExoFOP sentences are the providers' own wording, re-fetched on referee-check from exoplanetarchive.ipac.caltech.edu/docs/acknowledge.html and exofop.ipac.caltech.edu/tess/ (`_scratch/d2rc_nea_ack.html`, `d2rc_exofop.html`); both match verbatim. Remove the `lightkurve2018` bib entry.
  - **K2 wording (corrected on referee-check):** the draft's K2 sentence was not MAST's wording. MAST's Kepler/K2 text (`_scratch/mast_ack.html`) reads: "This paper includes data collected by the Kepler mission and obtained from the MAST data archive at the Space Telescope Science Institute (STScI). Funding to US Institutions for the Kepler mission was provided by the NASA Science Mission Directorate. STScI is operated by the Association of Universities for Research in Astronomy, Inc., under NASA contract NAS5–26555." The draft dropped the funding sentence. The block below now uses MAST's text with "Kepler" replaced by "K2".
  ```latex
  \begin{acknowledgments}
  This paper made use of data collected by the TESS mission and are publicly
  available from the Mikulski Archive for Space Telescopes (MAST) operated by
  the Space Telescope Science Institute (STScI). Funding for the TESS mission
  is provided by NASA's Science Mission Directorate. We acknowledge the use of
  public TESS data from pipelines at the TESS Science Office and at the TESS
  Science Processing Operations Center. Resources supporting this work were
  provided by the NASA High-End Computing (HEC) Program through the NASA
  Advanced Supercomputing (NAS) Division at Ames Research Center for the
  production of the SPOC data products. Kepler was competitively selected as
  the 10th Discovery mission and funding was provided by NASA's Science
  Mission Directorate. The authors acknowledge the efforts of the Kepler
  Mission team in obtaining the light curve data and data validation products
  used in this publication. These data were generated by the Kepler Mission
  science pipeline through the efforts of the Kepler Science Operations Center
  and Science Office.

  This paper also includes data collected by the K2 mission and obtained from
  the MAST data archive at the Space Telescope Science Institute (STScI).
  Funding to US Institutions for the K2 mission was provided by the NASA
  Science Mission Directorate. STScI is operated by the Association of
  Universities for Research in Astronomy, Inc., under NASA contract
  NAS5--26555. This research has made use of the NASA Exoplanet Archive, which
  is operated by the California Institute of Technology, under contract with
  the National Aeronautics and Space Administration under the Exoplanet
  Exploration Program. This research has made use of the Exoplanet Follow-up
  Observation Program (ExoFOP; DOI: 10.26134/ExoFOP5) website, which is
  operated by the California Institute of Technology, under contract with the
  National Aeronautics and Space Administration under the Exoplanet
  Exploration Program.
  \end{acknowledgments}

  \software{PyTorch \citep{pytorch2019}, NumPy \citep{harris2020},
  SciPy \citep{virtanen2020},
  Astropy \citep{astropy2013,astropy2018,astropy2022},
  astroquery \citep{ginsburg2019}, \texttt{wotan} \citep{hippke2019},
  Matplotlib \citep{hunter2007}}
  ```
- **Proposed stance for the response letter:** Agree. The requested acknowledgements are included verbatim. We also added MAST/K2, NASA Exoplanet Archive and ExoFOP acknowledgements, and a complete software list. We removed an erroneous credit to a package that was not used.
- **Effort:** S (<30 min).
- **Risks / decision points:**
  - The verbatim text says "The authors acknowledge" in a single-author paper. Either keep it verbatim (safest for compliance) or change it to "The author acknowledges" and mention the change in the letter.
  - "Data validation products" were not used. It is harmless, standard Kepler wording, so keep it as the referee asked.
  - If the revision drops the known-planet test, drop the NEA and ExoFOP sentences too.
  - If the new experiments use TLS or batman, add them to `\software{}`.
  - **Optional (added on referee-check):** add `\facilities{TESS, Kepler, K2, MAST, Exoplanet Archive, ExoFOP}` next to `\software{}`. The NEA acknowledgement page asks AASTeX users for `\facility{Exoplanet Archive}` and the ExoFOP keyword.

### G2: Large transit searches and ML classifiers named in the general remarks

**Referee-check:** ✅ Would satisfy. Every work the referee names is cited, and the sources were re-verified:
- Crossref confirms each DOI, author order, volume and page.
- The arXiv abstracts confirm the T16 count (83,717,159) and RAVEN's more than 2.2 M stars.
- Hadjigeorghiou et al. is still an arXiv-only 2025 preprint. Crossref (re-queried) has no journal version, and Lafarga et al. v2 (24 Apr 2026) cites it as "arXiv e-prints".

The benefit is framed as potential (R1). Three wording errors are corrected in place (corrected on referee-check):
- The Faint Star Search magnitude range was misdescribed.
- The claim that RNAAS 5, 234 is the only 2021 Kunimoto QLP paper is false.
- "Detrending throughput matters most" was an unsupported premise.

- **Referee says:** UMI is aimed at preparing light curves for BLS, TLS, and deep-learning classifiers such as Astronet (Yu et al. 2019; Tey et al. 2023) and ExoMiner (Valizadegan et al. 2022, 2023, 2025). Its GPU speed may benefit massive searches such as the Faint Star Search (Kunimoto et al. 2021, 2022), T16 (Roth et al. 2026) and RAVEN (Hadjigeorghiou et al. 2026).
- **Manuscript location:**
  - Downstream consumers: currently only [L549–L552](../../overleaf/v2/preprint.tex#L549) (§4.5: "BLS \citep{kovacs2002} or TLS \citep{hippke2019tls}").
  - Survey-scale motivation: [L591–L610](../../overleaf/v2/preprint.tex#L591) (§4.8, PLATO only) and [L633–L637](../../overleaf/v2/preprint.tex#L633) (Conclusion).
  - Intro ¶1: [L59–L67](../../overleaf/v2/preprint.tex#L59).
- **Category:** citation + text edit.
- **What already exists (every reference verified; DOIs resolve, and the metadata is from Crossref, or from arXiv/DataCite for the preprint):**

  | Referee name | Verified reference | Notes |
  |---|---|---|
  | Kunimoto et al. 2021 | Kunimoto, Huang, Tey, et al. 2021, RNAAS 5(10), 234, "Quick-look Pipeline Lightcurves for 9.1 Million Stars Observed over the First Year of the TESS Extended Mission", doi:10.3847/2515-5172/ac2ef0, arXiv:2110.05542 | ~~This is the only first-author Kunimoto paper from 2021 on TESS FFI light curves.~~ **Corrected on referee-check:** Crossref lists a second 2021 first-author Kunimoto QLP note: Kunimoto, Huang, Tey, et al. 2021, RNAAS 5(10), 250, "QLP Data Release Notes 001: K2 + TESS Analysis", doi:10.3847/2515-5172/ac3419, arXiv:2110.11959. RNAAS 5, 234 is still the better match, because it provides the FFI light curves for 9.1 M stars down to T = 13.5. The Faint Star Search itself was posted to arXiv in Dec 2021 (2112.02176) and published in 2022, so the referee's "2021" may refer to that preprint. Citing both 234 and ApJS 259, 33 is safe. |
  | Kunimoto et al. 2022 | Kunimoto, Daylan, Guerrero, et al. 2022, ApJS 259(2), 33, "The TESS Faint-star Search: 1617 TOIs from the TESS Primary Mission", doi:10.3847/1538-4365/ac5688 | ~~Vets QLP FFI light curves of all stars with T < 13.5 (abstract).~~ **Corrected on referee-check** (arXiv abstract): QLP extracts and searches all stars brighter than T = 13.5. QLP's manual vetting stopped at T = 10.5, and the FSS is an independent vetting pipeline applied to QLP search results for those **fainter** stars (10.5 < T ≤ 13.5). |
  | Roth et al. 2026 | Roth, Hartman, Bakos, et al. 2026, ApJS 284(1), 19, "The T16 Planet Hunt: 10,000 New Planet Candidates from TESS Cycle 1…", doi:10.3847/1538-4365/ae5b6c, arXiv:2604.18579 | 83,717,159 Cycle-1 FFI light curves down to T=16 (abstract). |
  | Hadjigeorghiou et al. 2026 | **Only found as** Hadjigeorghiou, Armstrong, Cui, et al. 2025, "RAVEN: RAnking and Validation of ExoplaNets", arXiv:2509.17645 (doi:10.48550/arXiv.2509.17645), comment "Submitted to MNRAS" | Crossref has no Hadjigeorghiou-first-author 2026 article. Lafarga et al. (2026, arXiv v2 of April 2026) still cite it as "Hadjigeorghiou et al. (2025), arXiv e-prints". The 2026 RAVEN search paper is **Lafarga, Armstrong, Cui, Hadjigeorghiou, et al. 2026, MNRAS 548(3), stag512**, doi:10.1093/mnras/stag512 (more than 2.2 million stars in TESS-SPOC FFIs, S1–55). **TODO:** before resubmission, re-check ADS for an MNRAS version of 2509.17645. **Referee-check:** re-queried 2026-09-23. The arXiv record has no journal_ref, and a Crossref author search finds only Lafarga et al. 2026 and Cui, Armstrong, Hadjigeorghiou, et al. 2026, MNRAS 546(2), stag022, "Demographics of close-in TESS exoplanets orbiting FGK main-sequence stars" (FYI only; not needed). |
  | Yu et al. 2019 | Yu, Vanderburg, Huang, et al. 2019, AJ 158(1), 25, "Identifying Exoplanets with Deep Learning. III. Automated Triage and Vetting of TESS Candidates", doi:10.3847/1538-3881/ab21d6 | Astronet-Triage/Vetting |
  | Tey et al. 2023 | Tey, Moldovan, Kunimoto, et al. 2023, AJ 165(3), 95, "…V. Improved Light-curve Classification for TESS Full-frame Image Observations", doi:10.3847/1538-3881/acad85 | Astronet-Triage-v2 |
  | Valizadegan et al. 2022 | ApJ 926(2), 120, "ExoMiner: A Highly Accurate and Explainable Deep Learning Classifier That Validates 301 New Exoplanets", doi:10.3847/1538-4357/ac4399 | |
  | Valizadegan et al. 2023 | AJ 166(1), 28, "Multiplicity Boost of Transit Signal Classifiers: Validation of 69 New Exoplanets using the Multiplicity Boost of ExoMiner", doi:10.3847/1538-3881/acd344 | |
  | Valizadegan et al. 2025 | AJ 170(5), 287, "ExoMiner++: Enhanced Transit Classification and a New Vetting Catalog for 2-minute TESS Data", doi:10.3847/1538-3881/ae03a4 | |
  | (optional, related work) | Kunimoto, Tey, Fong, Hesse & Shporer 2022, RNAAS 6(11), 235, "QLP Data Release Notes 002: Improved Detrending Algorithm", doi:10.3847/2515-5172/aca157 | This is a survey-pipeline detrending method that the intro's related-work paragraph (L80–L90) could mention. |

- **Gap:** None of these is cited. §4.8 motivates speed only through PLATO. The downstream uses the referee lists (ML vetting, diagnostic plots) are absent.
- **Proposed action:**
  1. Insert a new paragraph after [L67](../../overleaf/v2/preprint.tex#L67), at the end of Intro ¶1. Cluster D1 is rewriting ¶1 for R3/R4, so merge the two.
     ```latex
     The detrended light curve is the common input to matched-filter transit
     searches such as box least squares \citep[BLS;][]{kovacs2002} and transit
     least squares \citep[TLS;][]{hippke2019tls}, to machine-learning vetting
     classifiers such as Astronet \citep{yu2019,tey2023} and ExoMiner
     \citep{valizadegan2022,valizadegan2023,valizadegan2025}, and to the
     folded and unfolded light-curve plots used in manual vetting, so
     distortions introduced at this stage propagate to all of these
     downstream products.
     ```
  2. Add a paragraph at the end of §4.8, after [L610](../../overleaf/v2/preprint.tex#L610). It is worded as potential benefit, consistent with R1.
     ```latex
     A fast detrender may also benefit searches of full-frame-image light
     curves of millions of stars. Examples are the TESS Faint Star Search,
     which vets Quick-Look Pipeline transit-search results for stars fainter
     than $T = 10.5$, down to the pipeline's $T = 13.5$ limit
     \citep{kunimoto2021,kunimoto2022}; the T16 project, which
     produced 83.7 million Cycle~1 full-frame-image light curves down to
     $T = 16$ \citep{roth2026}; and the RAVEN pipeline
     \citep{hadjigeorghiou2025}, which has been applied to TESS-SPOC
     full-frame-image light curves of more than 2.2 million stars
     \citep{lafarga2026}. In such searches detrending is only one of the
     per-star costs, alongside the period search and vetting. Our timings
     were measured on 2-min cadence data, whereas full-frame-image light
     curves have fewer cadences per sector, so we do not quantify the
     saving here. Whether UMI's depth preservation also improves the
     detection yield of such searches is not tested here
     (Section~\ref{sec:false_positive}).
     ```
     The final clause should be updated if cluster A's detection experiment lands.
     - **Wording fixes (corrected on referee-check):**
       - The draft opened with "Detrending throughput matters most for …". That is an unsupported premise: in BLS/TLS searches the period search and vetting are also per-star costs, and no stored result compares them. The paragraph now claims only a *possible* benefit, and says so.
       - The FSS clause misdescribed the magnitude range (see the table above).
     - **Optional (added on referee-check):** Astronet and ExoMiner were trained on light curves detrended by their own pipelines (QLP splines; SPOC PDCSAP plus the classifier's own preprocessing). If the intro paragraph in action 1 is extended to suggest feeding UMI output to them, add "(which would require retraining)", so that no drop-in benefit is implied.
  3. Optionally, cite `kunimoto2022qlp` in the related-work paragraph (L80–L90). ~~"…and survey pipelines use their own iterative spline or biweight detrending (e.g.\ \citealt{kunimoto2022qlp})".~~ **Corrected on referee-check** (arXiv:2211.04387 abstract): the note describes adding spacecraft quaternion data to QLP's detrending to remove short-timescale systematics. It says nothing about a biweight. Safer wording: "…and survey pipelines use their own detrending, e.g.\ the Quick-Look Pipeline's, which also regresses against spacecraft quaternions to remove short-timescale systematics \citep{kunimoto2022qlp}".
  4. Add the BibTeX from the consolidated block.
- **Proposed stance for the response letter:** Agree. We now name BLS, TLS, Astronet and ExoMiner as downstream consumers of the detrended light curves in the introduction. In §4.8 we cite the Faint Star Search, T16 and RAVEN as the kind of massive FFI searches whose throughput a GPU detrender could benefit. We state explicitly that the benefit for detection yield is untested.
- **Effort:** S (<1 h).
- **Risks / decision points:**
  - The RAVEN year: cite arXiv 2025 unless a journal version appears before resubmission. Tell the referee this politely ("we cite the arXiv version, as we could not locate a 2026 journal version").
  - The Kunimoto 2021 identity: the RNAAS QLP light-curve release is the best match.
  - Avoid any speed multiplier in this paragraph until the speed numbers are re-sourced ([08 C1, C46–C47](../08-paper-manuscript.md)).

### Bibliography hygiene (no referee number; cross-check of audit batch 08)

**Referee-check:** ✅ Would satisfy. This is not a referee item, but it is needed for a clean compile. Every factual claim here was re-verified:
- `d2_bibcheck.py` re-run: output identical.
- The `wotan` title "Wōtan … Detrending" and the Ricker online date of 2014-10-24 match Crossref.
- The Hampel DOI is the 2005 Wiley e-ISBN 9781118186435.
- The PyTorch arXiv entry has 21 authors, and ASCL `2018ascl.soft12013L` is correct.
- In `aastex631.cls` v6.3.1f, `\software` is at L1641, and `\aj`/`\psj`/`\apj`/`\apjl`/`\apjs`/`\aap`/`\mnras`/`\pasp`/`\procspie` are at L1838/1839/1841/1842/1843/1846/1855/1862/1886. `\rnaas` is not defined.

No corrections were needed.

- **Referee asks:** Nothing explicit. This is needed so that the R10/R19/G2 additions compile cleanly.
- **Manuscript location:** [references.bib](../../overleaf/v2/references.bib) (16 entries); `\bibliographystyle{aasjournal}` at [L658](../../overleaf/v2/preprint.tex#L658).
- **Category:** citation.
- **What already exists (re-verified by `_scratch/d2_bibcheck.py`):**
  - 16 distinct `\cite*` keys in the tex and 16 bib entries. **Every key resolves; no entry is unused; no duplicate keys; no duplicate DOIs.** This agrees with [08 §references.bib](../08-paper-manuscript.md).
  - Cite counts: tukey1977 4, hippke2019 4, borucki2010 3, hampel1986 3, ricker2015 3, and so on. `lightkurve2018`, `akeson2013`, `cleveland1979`, `howell2014`, `kovacs2002` and `hippke2019tls` are cited once each.
  - 12 of 16 entries have DOIs, and all 12 match Crossref in first author, year, volume and first page. Mismatches found:
    - `hippke2019` title: the bib has "Wotan: … De-trending"; the publisher has "Wōtan: Comprehensive Time-series Detrending in Python".
    - `ricker2015` title adds "({TESS})", which is not in the official title "Transiting Exoplanet Survey Satellite". Crossref dates the online version 2014, but JATIS volume 1 is 2015, so keep 2015.
    - `howell2014` and `akeson2013` give only the first page. That is acceptable.
  - No identifiers: `pytorch2019` (no DOI/eprint), `lightkurve2018` (only `howpublished`), `tukey1977` and `hampel1986` (no DOI/ISBN).
  - Methods used as baselines but never cited: Welsch (L81, L299, Tables 1–2) and Savitzky–Golay (L84; Figs. 3–4).
  - The NEA acknowledgement page now asks users to cite **Christiansen et al. 2025** (PSJ 6(8), 186, doi:10.3847/PSJ/ade3c2), which replaces Akeson et al. 2013.
  - `rauer2014` is the PLATO 2.0 proposal. The mission paper is Rauer et al. 2025, Experimental Astronomy 59(3), 26, doi:10.1007/s10686-025-09985-9 (Crossref). R18 is cluster C's.
  - The referee's entries use `\pasp`, `\apjl` and `\procspie`. The copy of `aastex631.cls` in `_scratch/` defines all three (class lines 1862, 1842, 1886), as well as `\aj` (1838), `\psj` (1839), `\apj` (1841), `\apjs` (1843), `\aap` (1846) and `\mnras` (1855). It does **not** define `\rnaas`.
  - The referee BibTeX transcribed in [referee_report.md:L82–L212](../referee_report.md#L82) is pure ASCII: a non-ASCII scan found only lines 1, 18, 42 and 75, all outside the block. There are no curly quotes to fix in this copy. If the entries are re-copied from the original PDF/email, re-check `"` and `'`.
- **Gap:** There are identifier gaps, a title error, two missing method citations, the outdated NEA citation, and the referee keys use a style inconsistent with the rest of the bib.
- **Proposed action:**
  1. `hippke2019`: `title = {W{\=o}tan: Comprehensive Time-series Detrending in Python}`.
  2. `ricker2015`: `title = {Transiting Exoplanet Survey Satellite}` (optional).
  3. `pytorch2019`: add `eprint = {1912.01703}, archivePrefix = {arXiv}`, and optionally the full author list (21 authors per arXiv).
  4. Delete `lightkurve2018` (R19). If the author keeps it for some reason, add `eprint = {1812.013}` and the ASCL bibcode `2018ascl.soft12013L` (verified on ascl.net).
  5. `hampel1986`: add `doi = {10.1002/9781118186435}`. Note that this DOI resolves to the Wiley Series online edition, which Crossref dates 2005. Leaving it without a DOI is also acceptable for a 1986 book.
  6. The biweight's original reference: add `beaton1974` next to `tukey1977` at L34, L71, L167 and L211.
  7. Cite Welsch and Savitzky–Golay at first mention, L81 ("The Welsch estimator \citep{dennis1978}…") and L84 ("The Savitzky-Golay filter \citep{savitzky1964}…"). Also cite Welsch at L299 ("\texttt{wotan} biweight and Welsch \citep{dennis1978} implementations \citep{hippke2019}").
  8. Replace `\citep{akeson2013}` at L396 with `\citep{christiansen2025}`, or keep both. After R10b the TOI attribution moves to ExoFOP in any case.
  9. Rename the referee keys to the file's author-year style: `jenkins2016`, `stumpe2012`, `smith2012`, `stumpe2014`, `jenkins2010a`, `jenkins2010b` (and `caldwell2020` if needed). `aasjournal.bst` labels the two Jenkins 2010 papers "2010a/b" automatically.
  10. Use full journal names where AASTeX has no macro (RNAAS, Nature Methods, Technometrics, and so on). If the revision ever moves from `aastex631` to another class, define `\pasp`, `\apjl`, `\apjs`, `\aj`, `\apj`, `\aap`, `\mnras`, `\psj` and `\procspie` in the preamble.
- **Proposed stance for the response letter:** No response needed. Mention "we also corrected and completed the bibliography" in the summary of changes.
- **Effort:** S–M (1–2 h including a clean compile and a BibTeX-warning check).
- **Risks / decision points:** None beyond R10b decision 1 (SAP) and the keep-or-drop of `lightkurve2018`.

---

## Consolidated BibTeX (paste into `references.bib`)

**Referee-check:** all 39 DOIs in this block were re-resolved (`_scratch/d2rc_doicheck.py`, `d2rc_authors.py`): 33 on Crossref, 5 DataCite datasets and 1 arXiv DataCite DOI. The Crossref DOIs agree on year, volume, issue and first page. The datasets agree on title, publisher and year. The arXiv DOI of Hadjigeorghiou et al. resolves. Author order agrees for every entry; the only differences are name-particle spellings: Crossref gives "Cleve" for Van Cleve, "The Astropy Collaboration", and DataCite gives "Magro" for Lafarga Magro. The one entry that cannot be verified is `morris2020`, which has no DOI and could not be checked against ADS, which rejects anonymous requests. Given the R10b verdict it is now **required**, so replace it with the ADS export before use. Change `twicken2010` and `morris2020` from "CONDITIONAL" to required (corrected on referee-check).

The referee-supplied entries are reproduced with only the keys renamed (the original key is in a comment) and `month` normalised. Every other entry is built from Crossref, DataCite or arXiv metadata retrieved on 2026-09-23 (raw exports in [`_scratch/bib/`](_scratch/bib/)). I omitted `adsurl` wherever I could not verify it. Long author lists are truncated with `and others`. If full lists are wanted, replace these with ADS exports; the bibcodes were not verified.

```bibtex
% ===================== R10: SPOC / PDC / Kepler SOC (referee-supplied) =====================
% referee key: jenkinsSPOC2016
@INPROCEEDINGS{jenkins2016,
  author = {{Jenkins}, J.~M. and {Twicken}, J.~D. and {McCauliff}, S. and
    {Campbell}, J. and {Sanderfer}, D. and {Lung}, D. and {Mansouri-Samani}, M. and
    {Girouard}, F. and {Tenenbaum}, P. and {Klaus}, T. and {Smith}, J.~C. and
    {Caldwell}, D.~A. and {Chacon}, A.~D. and {Henze}, C. and {Heiges}, C. and
    {Latham}, D.~W. and {Morgan}, E. and {Swade}, D. and {Rinehart}, S. and
    {Vanderspek}, R.},
  title = "{The TESS science processing operations center}",
  booktitle = {Software and Cyberinfrastructure for Astronomy IV},
  year = 2016, series = {\procspie}, volume = 9913, month = aug,
  eid = {99133E}, pages = {99133E}, doi = {10.1117/12.2233418},
  adsurl = {https://ui.adsabs.harvard.edu/abs/2016SPIE.9913E..3EJ}
}
% referee key: Stumpe2012
@ARTICLE{stumpe2012,
  author = {{Stumpe}, Martin C. and {Smith}, Jeffrey C. and {Van Cleve}, Jeffrey E. and
    {Twicken}, Joseph D. and {Barclay}, Thomas S. and {Fanelli}, Michael N. and
    {Girouard}, Forrest R. and {Jenkins}, Jon M. and {Kolodziejczak}, Jeffery J. and
    {McCauliff}, Sean D. and {Morris}, Robert L.},
  title = "{Kepler Presearch Data Conditioning I{\textemdash}Architecture and Algorithms for Error Correction in Kepler Light Curves}",
  journal = {\pasp}, year = 2012, month = sep, volume = {124}, number = {919},
  pages = {985}, doi = {10.1086/667698},
  archivePrefix = {arXiv}, eprint = {1203.1382}, primaryClass = {astro-ph.IM},
  adsurl = {https://ui.adsabs.harvard.edu/abs/2012PASP..124..985S}
}
% referee key: 2012PASP..124.1000S
@ARTICLE{smith2012,
  author = {{Smith}, J.~C. and {Stumpe}, M.~C. and {Van Cleve}, J.~E. and
    {Jenkins}, J.~M. and {Barclay}, T.~S. and {Fanelli}, M.~N. and
    {Girouard}, F.~R. and {Kolodziejczak}, J.~J. and {McCauliff}, S.~D. and
    {Morris}, R.~L. and {Twicken}, J.~D.},
  title = "{Kepler Presearch Data Conditioning II - A Bayesian Approach to Systematic Error Correction}",
  journal = {\pasp}, year = 2012, month = sep, volume = 124, pages = {1000},
  doi = {10.1086/667697},
  archivePrefix = {arXiv}, eprint = {1203.1383}, primaryClass = {astro-ph.IM},
  adsurl = {http://adsabs.harvard.edu/abs/2012PASP..124.1000S}
}
% referee key: Stumpe2014
@ARTICLE{stumpe2014,
  author = {{Stumpe}, M.~C. and {Smith}, J.~C. and {Catanzarite}, J.~H. and
    {Van Cleve}, J.~E. and {Jenkins}, J.~M. and {Twicken}, J.~D. and
    {Girouard}, F.~R.},
  title = "{Multiscale Systematic Error Correction via Wavelet-Based Bandsplitting in Kepler Data}",
  journal = {\pasp}, year = 2014, month = jan, volume = 126, pages = {100},
  doi = {10.1086/674989},
  adsurl = {http://adsabs.harvard.edu/abs/2014PASP..126..100S}
}
% referee key: 2010ApJ...713L..87J
@ARTICLE{jenkins2010a,
  author = {{Jenkins}, Jon M. and {Caldwell}, Douglas A. and {Chandrasekaran}, Hema and {Twicken}, Joseph D. and {Bryson}, Stephen T. and {Quintana}, Elisa V. and {Clarke}, Bruce D. and {Li}, Jie and {Allen}, Christopher and {Tenenbaum}, Peter and {Wu}, Hayley and {Klaus}, Todd C. and {Middour}, Christopher K. and {Cote}, Miles T. and {McCauliff}, Sean and {Girouard}, Forrest R. and {Gunter}, Jay P. and {Wohler}, Bill and {Sommers}, Jeneen and {Hall}, Jennifer R. and {Uddin}, AKM K. and {Wu}, Michael S. and {Bhavsar}, Paresh A. and {Van Cleve}, Jeffrey and {Pletcher}, David L. and {Dotson}, Jessie A. and {Haas}, Michael R. and {Gilliland}, Ronald L. and {Koch}, David G. and {Borucki}, William J.},
  title = "{Overview of the Kepler Science Processing Pipeline}",
  journal = {\apjl}, year = 2010, month = apr, volume = {713}, number = {2},
  pages = {L87-L91}, doi = {10.1088/2041-8205/713/2/L87},
  archivePrefix = {arXiv}, eprint = {1001.0258}, primaryClass = {astro-ph.EP},
  adsurl = {https://ui.adsabs.harvard.edu/abs/2010ApJ...713L..87J}
}
% referee key: 2010ApJ...713L.120J
@ARTICLE{jenkins2010b,
  author = {{Jenkins}, Jon M. and {Caldwell}, Douglas A. and {Chandrasekaran}, Hema and {Twicken}, Joseph D. and {Bryson}, Stephen T. and {Quintana}, Elisa V. and {Clarke}, Bruce D. and {Li}, Jie and {Allen}, Christopher and {Tenenbaum}, Peter and {Wu}, Hayley and {Klaus}, Todd C. and {Van Cleve}, Jeffrey and {Dotson}, Jessie A. and {Haas}, Michael R. and {Gilliland}, Ronald L. and {Koch}, David G. and {Borucki}, William J.},
  title = "{Initial Characteristics of Kepler Long Cadence Data for Detecting Transiting Planets}",
  journal = {\apjl}, year = 2010, month = apr, volume = {713}, number = {2},
  pages = {L120-L125}, doi = {10.1088/2041-8205/713/2/L120},
  archivePrefix = {arXiv}, eprint = {1001.0256}, primaryClass = {astro-ph.EP},
  adsurl = {https://ui.adsabs.harvard.edu/abs/2010ApJ...713L.120J}
}
% NOT NEEDED unless a TESS-SPOC FFI product is added (referee key: TESSSPOC2020):
% @ARTICLE{caldwell2020, ... take verbatim from referee_report.md:L159-L176 ... }

% ===================== R10: additional product / catalog papers (Crossref-verified) =====================
@ARTICLE{gilliland2010,
  author = {{Gilliland}, Ronald L. and {Jenkins}, Jon M. and {Borucki}, William J. and
    {Bryson}, Stephen T. and {Caldwell}, Douglas A. and {Clarke}, Bruce D. and
    {Dotson}, Jessie L. and {Haas}, Michael R. and {Hall}, Jennifer and {Klaus}, Todd and
    {Koch}, David and {McCauliff}, Sean and {Quintana}, Elisa V. and
    {Twicken}, Joseph D. and {van Cleve}, Jeffrey E.},
  title = "{Initial Characteristics of Kepler Short Cadence Data}",
  journal = {\apjl}, year = 2010, volume = {713}, number = {2},
  pages = {L160-L163}, doi = {10.1088/2041-8205/713/2/L160}
}
@ARTICLE{vancleve2016,
  author = {{Van Cleve}, Jeffrey E. and {Howell}, Steve B. and {Smith}, Jeffrey C. and
    {Clarke}, Bruce D. and {Thompson}, Susan E. and {Bryson}, Stephen T. and
    {Lund}, Mikkel N. and {Handberg}, Rasmus and {Chaplin}, William J.},
  title = "{That's How We Roll: The NASA K2 Mission Science Products and Their Performance Metrics}",
  journal = {\pasp}, year = 2016, volume = {128}, number = {965},
  pages = {075002}, doi = {10.1088/1538-3873/128/965/075002}
}
@ARTICLE{guerrero2021,
  author = {{Guerrero}, Natalia M. and {Seager}, S. and {Huang}, Chelsea X. and
    {Vanderburg}, Andrew and others},
  title = "{The TESS Objects of Interest Catalog from the TESS Prime Mission}",
  journal = {\apjs}, year = 2021, volume = {254}, number = {2}, pages = {39},
  doi = {10.3847/1538-4365/abefe1}
}
@ARTICLE{thompson2018,
  author = {{Thompson}, Susan E. and {Coughlin}, Jeffrey L. and {Hoffman}, Kelsey and
    {Mullally}, Fergal and others},
  title = "{Planetary Candidates Observed by Kepler. VIII. A Fully Automated Catalog with Measured Completeness and Reliability Based on Data Release 25}",
  journal = {\apjs}, year = 2018, volume = {235}, number = {2}, pages = {38},
  doi = {10.3847/1538-4365/aab4f9}
}
@ARTICLE{christiansen2025,
  author = {{Christiansen}, Jessie L. and {McElroy}, Douglas L. and {Harbut}, Marcy and
    {Ciardi}, David R. and others},
  title = "{The NASA Exoplanet Archive and Exoplanet Follow-up Observing Program: Data, Tools, and Usage}",
  journal = {\psj}, year = 2025, volume = {6}, number = {8}, pages = {186},
  doi = {10.3847/PSJ/ade3c2}
}
% ---- datasets (DataCite-verified DOIs)
@MISC{mast_tess_lc,
  author = {{TESS Team}}, title = {TESS Light Curves - All Sectors},
  howpublished = {STScI/MAST}, year = 2021, doi = {10.17909/T9-NMC8-F686}
}
@MISC{mast_kepler_lc,
  author = {{STScI}}, title = {Kepler LC+SC, Q0-Q17},
  howpublished = {STScI/MAST}, year = 2016, doi = {10.17909/T98304}
}
@MISC{mast_k2_lc,
  author = {{STScI}}, title = {K2 Light Curves (all)},
  howpublished = {STScI/MAST}, year = 2016, doi = {10.17909/T9WS3R}
}
@MISC{nea_koi,
  author = {{NASA Exoplanet Archive}}, title = {Kepler Objects of Interest Cumulative Table},
  howpublished = {IPAC}, year = 2019, doi = {10.26133/NEA4},
  note = {accessed 2026 April 2}   % TODO confirm access date
}
@MISC{exofop,
  author = {{NExScI}}, title = {Exoplanet Follow-up Observing Program Web Service},
  howpublished = {IPAC}, year = 2022, doi = {10.26134/ExoFOP5}
}
% ---- REQUIRED (corrected on referee-check; was "CONDITIONAL: only if SAP flux stays in the Table 3 timing")
@INPROCEEDINGS{twicken2010,
  author = {{Twicken}, Joseph D. and {Clarke}, Bruce D. and {Bryson}, Stephen T. and
    {Tenenbaum}, Peter and {Wu}, Hayley and {Jenkins}, Jon M. and
    {Girouard}, Forrest and {Klaus}, Todd C.},
  title = "{Photometric analysis in the Kepler Science Operations Center pipeline}",
  booktitle = {Software and Cyberinfrastructure for Astronomy},
  editor = {{Radziwill}, Nicole M. and {Bridger}, Alan},
  series = {\procspie}, volume = {7740}, year = 2010, pages = {774023},
  doi = {10.1117/12.856790}
}
% No DOI exists. Fields from the ADS listing (bibcode 2020ksci.rept....6M) as quoted in
% arXiv:2312.07903; replace with the ADS export if possible.
@MISC{morris2020,
  author = {{Morris}, Robert L. and {Twicken}, Joseph D. and {Smith}, Jeffrey C. and
    {Clarke}, Bruce D. and {Jenkins}, Jon M. and {Bryson}, Stephen T. and
    {Girouard}, Forrest and {Klaus}, Todd C.},
  title = "{Kepler Data Processing Handbook: Photometric Analysis}",
  howpublished = {Kepler Science Document KSCI-19081-003, id.~6, ed.\ J.~M.~Jenkins},
  year = 2020
}

% ===================== R19: software =====================
@ARTICLE{astropy2013,
  author = {{Astropy Collaboration} and {Robitaille}, Thomas P. and {Tollerud}, Erik J. and others},
  title = "{Astropy: A community Python package for astronomy}",
  journal = {\aap}, year = 2013, volume = {558}, pages = {A33},
  doi = {10.1051/0004-6361/201322068}
}
@ARTICLE{astropy2018,
  author = {{Astropy Collaboration} and {Price-Whelan}, A.~M. and {Sip{\H{o}}cz}, B.~M. and others},
  title = "{The Astropy Project: Building an Open-science Project and Status of the v2.0 Core Package}",
  journal = {\aj}, year = 2018, volume = {156}, number = {3}, pages = {123},
  doi = {10.3847/1538-3881/aabc4f}
}
@ARTICLE{astropy2022,
  author = {{Astropy Collaboration} and {Price-Whelan}, Adrian M. and {Lim}, Pey Lian and others},
  title = "{The Astropy Project: Sustaining and Growing a Community-oriented Open-source Project and the Latest Major Release (v5.0) of the Core Package}",
  journal = {\apj}, year = 2022, volume = {935}, number = {2}, pages = {167},
  doi = {10.3847/1538-4357/ac7c74}
}
@ARTICLE{harris2020,
  author = {{Harris}, Charles R. and {Millman}, K. Jarrod and {van der Walt}, St{\'e}fan J. and others},
  title = "{Array programming with NumPy}",
  journal = {Nature}, year = 2020, volume = {585}, number = {7825}, pages = {357-362},
  doi = {10.1038/s41586-020-2649-2}
}
@ARTICLE{virtanen2020,
  author = {{Virtanen}, Pauli and {Gommers}, Ralf and {Oliphant}, Travis E. and others},
  title = "{SciPy 1.0: fundamental algorithms for scientific computing in Python}",
  journal = {Nature Methods}, year = 2020, volume = {17}, number = {3}, pages = {261-272},
  doi = {10.1038/s41592-019-0686-2}
}
@ARTICLE{hunter2007,
  author = {{Hunter}, John D.},
  title = "{Matplotlib: A 2D Graphics Environment}",
  journal = {Computing in Science \& Engineering}, year = 2007, volume = {9}, number = {3},
  pages = {90-95}, doi = {10.1109/MCSE.2007.55}
}
@ARTICLE{ginsburg2019,
  author = {{Ginsburg}, Adam and {Sip{\H{o}}cz}, Brigitta M. and {Brasseur}, C.~E. and others},
  title = "{astroquery: An Astronomical Web-querying Package in Python}",
  journal = {\aj}, year = 2019, volume = {157}, number = {3}, pages = {98},
  doi = {10.3847/1538-3881/aafc33}
}

% ===================== G2: large searches and classifiers =====================
@ARTICLE{kunimoto2021,
  author = {{Kunimoto}, Michelle and {Huang}, Chelsea and {Tey}, Evan and {Fong}, Willie and
    {Hesse}, Katharine and {Shporer}, Avi and {Guerrero}, Natalia and
    {Fausnaugh}, Michael and {Vanderspek}, Roland and {Ricker}, George},
  title = "{Quick-look Pipeline Lightcurves for 9.1 Million Stars Observed over the First Year of the TESS Extended Mission}",
  journal = {Research Notes of the American Astronomical Society},
  year = 2021, volume = {5}, number = {10}, pages = {234},
  doi = {10.3847/2515-5172/ac2ef0}, archivePrefix = {arXiv}, eprint = {2110.05542}
}
@ARTICLE{kunimoto2022,
  author = {{Kunimoto}, Michelle and {Daylan}, Tansu and {Guerrero}, Natalia and
    {Fong}, William and {Bryson}, Steve and {Ricker}, George R. and
    {Fausnaugh}, Michael and {Huang}, Chelsea X. and {Sha}, Lizhou and
    {Shporer}, Avi and {Vanderburg}, Andrew and {Vanderspek}, Roland K. and {Yu}, Liang},
  title = "{The TESS Faint-star Search: 1617 TOIs from the TESS Primary Mission}",
  journal = {\apjs}, year = 2022, volume = {259}, number = {2}, pages = {33},
  doi = {10.3847/1538-4365/ac5688}, archivePrefix = {arXiv}, eprint = {2112.02176}
}
@ARTICLE{roth2026,
  author = {{Roth}, Joshua T. and {Hartman}, Joel D. and {Bakos}, G{\'a}sp{\'a}r {\'A}. and
    {Yee}, Samuel W. and {Bouma}, Luke G. and {Galarza}, Jhon Yana and
    {Teske}, Johanna K. and {Butler}, R.~P. and {Crane}, Jeffrey D. and
    {Shectman}, Steve and {Osip}, David and {Vissapragada}, Shreyas and
    {Beletsky}, Yuri and {Kanodia}, Shubham and {Gaibor}, Yadira},
  % name split for "Jhon Yana Galarza" as given by Crossref; ADS may list "Yana Galarza, J." (check)
  title = "{The T16 Planet Hunt: 10,000 New Planet Candidates from TESS Cycle 1 and the Confirmation of a Hot Jupiter around TIC 183374187}",
  journal = {\apjs}, year = 2026, volume = {284}, number = {1}, pages = {19},
  doi = {10.3847/1538-4365/ae5b6c}, archivePrefix = {arXiv}, eprint = {2604.18579}
}
@MISC{hadjigeorghiou2025,
  author = {{Hadjigeorghiou}, Andreas and {Armstrong}, David J. and {Cui}, Kaiming and
    {Lafarga Magro}, Marina and {Nieto}, Luis Agust{\'i}n and {D{\'i}az}, Rodrigo F. and
    {Doyle}, Lauren and {Kunovac}, Vedad},
  title = "{RAVEN: RAnking and Validation of ExoplaNets}",
  howpublished = {arXiv e-prints}, year = 2025, note = {submitted to MNRAS},
  archivePrefix = {arXiv}, eprint = {2509.17645}, primaryClass = {astro-ph.EP},
  doi = {10.48550/arXiv.2509.17645}
}
@ARTICLE{lafarga2026,
  author = {{Lafarga}, M. and {Armstrong}, D.~J. and {Cui}, K. and {Hadjigeorghiou}, A. and
    {Kunovac}, V. and {Doyle}, L. and {Bryant}, E.~M. and {D{\'i}az}, R.~F. and
    {Nieto}, L.~A. and {Osborn}, A.},
  title = "{Automatic search for transiting planets in TESS-SPOC FFIs with RAVEN: over 100 newly validated planets and over 2000 vetted candidates}",
  journal = {\mnras}, year = 2026, volume = {548}, number = {3}, pages = {stag512},
  doi = {10.1093/mnras/stag512}, archivePrefix = {arXiv}, eprint = {2603.22597}
}
@ARTICLE{yu2019,
  author = {{Yu}, Liang and {Vanderburg}, Andrew and {Huang}, Chelsea and
    {Shallue}, Christopher J. and {Crossfield}, Ian J.~M. and {Gaudi}, B. Scott and
    {Daylan}, Tansu and {Dattilo}, Anne and {Armstrong}, David J. and
    {Ricker}, George R. and {Vanderspek}, Roland K. and {Latham}, David W. and
    {Seager}, Sara and {Dittmann}, Jason and {Doty}, John P. and {Glidden}, Ana and
    {Quinn}, Samuel N.},
  title = "{Identifying Exoplanets with Deep Learning. III. Automated Triage and Vetting of TESS Candidates}",
  journal = {\aj}, year = 2019, volume = {158}, number = {1}, pages = {25},
  doi = {10.3847/1538-3881/ab21d6}
}
@ARTICLE{tey2023,
  author = {{Tey}, Evan and {Moldovan}, Dan and {Kunimoto}, Michelle and
    {Huang}, Chelsea X. and {Shporer}, Avi and {Daylan}, Tansu and
    {Muthukrishna}, Daniel and {Vanderburg}, Andrew and {Dattilo}, Anne and
    {Ricker}, George R. and {Seager}, S.},
  title = "{Identifying Exoplanets with Deep Learning. V. Improved Light-curve Classification for TESS Full-frame Image Observations}",
  journal = {\aj}, year = 2023, volume = {165}, number = {3}, pages = {95},
  doi = {10.3847/1538-3881/acad85}
}
@ARTICLE{valizadegan2022,
  author = {{Valizadegan}, Hamed and {Martinho}, Miguel J.~S. and {Wilkens}, Laurent S. and
    {Jenkins}, Jon M. and {Smith}, Jeffrey C. and {Caldwell}, Douglas A. and
    {Twicken}, Joseph D. and {Gerum}, Pedro C.~L. and {Walia}, Nikash and
    {Hausknecht}, Kaylie and {Lubin}, Noa Y. and {Bryson}, Stephen T. and {Oza}, Nikunj C.},
  title = "{ExoMiner: A Highly Accurate and Explainable Deep Learning Classifier That Validates 301 New Exoplanets}",
  journal = {\apj}, year = 2022, volume = {926}, number = {2}, pages = {120},
  doi = {10.3847/1538-4357/ac4399}
}
@ARTICLE{valizadegan2023,
  author = {{Valizadegan}, Hamed and {Martinho}, Miguel J.~S. and {Jenkins}, Jon M. and
    {Caldwell}, Douglas A. and {Twicken}, Joseph D. and {Bryson}, Stephen T.},
  title = "{Multiplicity Boost of Transit Signal Classifiers: Validation of 69 New Exoplanets using the Multiplicity Boost of ExoMiner}",
  journal = {\aj}, year = 2023, volume = {166}, number = {1}, pages = {28},
  doi = {10.3847/1538-3881/acd344}
}
@ARTICLE{valizadegan2025,
  author = {{Valizadegan}, Hamed and {Martinho}, Miguel J.~S. and {Jenkins}, Jon M. and
    {Twicken}, Joseph D. and {Caldwell}, Douglas A. and others},
  title = "{ExoMiner++: Enhanced Transit Classification and a New Vetting Catalog for 2-minute TESS Data}",
  journal = {\aj}, year = 2025, volume = {170}, number = {5}, pages = {287},
  doi = {10.3847/1538-3881/ae03a4}
}
% optional related-work citation (QLP detrending)
@ARTICLE{kunimoto2022qlp,
  author = {{Kunimoto}, Michelle and {Tey}, Evan and {Fong}, Willie and {Hesse}, Katharine and {Shporer}, Avi},
  title = "{QLP Data Release Notes 002: Improved Detrending Algorithm}",
  journal = {Research Notes of the American Astronomical Society},
  year = 2022, volume = {6}, number = {11}, pages = {235},
  doi = {10.3847/2515-5172/aca157}, archivePrefix = {arXiv}, eprint = {2211.04387}
}

% ===================== bib hygiene: missing method citations =====================
@ARTICLE{dennis1978,
  author = {{Dennis}, John E. and {Welsch}, Roy E.},
  title = "{Techniques for nonlinear least squares and robust regression}",
  journal = {Communications in Statistics - Simulation and Computation},
  year = 1978, volume = {7}, number = {4}, pages = {345-359},
  doi = {10.1080/03610917808812083}
}
@ARTICLE{savitzky1964,
  author = {{Savitzky}, Abraham and {Golay}, M.~J.~E.},
  title = "{Smoothing and Differentiation of Data by Simplified Least Squares Procedures}",
  journal = {Analytical Chemistry}, year = 1964, volume = {36}, number = {8},
  pages = {1627-1639}, doi = {10.1021/ac60214a047}
}
@ARTICLE{beaton1974,
  author = {{Beaton}, Albert E. and {Tukey}, John W.},
  title = "{The Fitting of Power Series, Meaning Polynomials, Illustrated on Band-Spectroscopic Data}",
  journal = {Technometrics}, year = 1974, volume = {16}, number = {2}, pages = {147-185},
  doi = {10.1080/00401706.1974.10489171}
}
% optional (cluster C, R18): PLATO mission paper
@ARTICLE{rauer2025,
  author = {{Rauer}, H. and {Aerts}, C. and others},
  title = "{The PLATO mission}",
  journal = {Experimental Astronomy}, year = 2025, volume = {59}, number = {3}, pages = {26},
  doi = {10.1007/s10686-025-09985-9}
}
```

Edits to existing entries (bib hygiene 1–5): `hippke2019` title, `ricker2015` title, `pytorch2019` eprint, delete `lightkurve2018`, `hampel1986` DOI (optional).

---

## Evidence appendix

All scripts are in [`_scratch/`](_scratch/) and use `D:/TorchFlat/.venv312/Scripts/python.exe`, CPU only. Each ran in under 1 min, except `d2_pdcmethd.py` at about 1–2 min (3,000 header reads).

### E1. FITS headers (`d2_headers.py` → `d2_headers.out`)

| Product | File | TELESCOP / ORIGIN | PROCVER | DATA_REL | Cadence (TIMEDEL) | PDCMETHD | Flux columns |
|---|---|---|---|---|---|---|---|
| TESS S1 (surviving; same downloader as S6) | `tic114890866_s0001.fits` | TESS / NASA/Ames | spoc-5.0.10-20200904 | 42 | 0.0013889 d = 2 min | msMAP | SAP_FLUX, PDCSAP_FLUX |
| TESS S6 (MAST, byte range 0–8639 of primary header) | `tess2018349182500-s0006-0000000004351100-0126-s_lc.fits` | TESS / NASA/Ames | spoc-5.0.20-20201120 | 42 | n/a | n/a | n/a |
| Kepler Q5 LC | `kplr002161393-2010174085026_llc.fits` | Kepler / NASA/Ames | SOC 9.3.23 | 25 | 0.0204336 d = 29.4 min | multiScaleMap | SAP_FLUX, PDCSAP_FLUX |
| Kepler Q9 LC | `kplr005193659-2011177032512_llc.fits` | Kepler | SOC 9.3.27 | 25 | 29.4 min | multiScaleMap | same |
| Kepler Q17 LC | `kplr000757076-2013131215648_llc.fits` | Kepler | SOC 9.3.33 | 25 | 29.4 min | regularMap | same |
| Kepler "Q2" (3 monthly SC) | `kplr001430163-2009201121230_slc.fits` etc. | Kepler, `OBSMODE=short cadence`, `QUARTER=2` | SOC 9.3.46 | 25 | 0.000681 d = 58.8 s | quickMap | same |
| K2 C5 | `ktwo200008644-c05_llc.fits` | Kepler, `CAMPAIGN=5`, long cadence | SOC 9.3.100 | 31 | 29.4 min | noFit / robust | same |

The S6 header check used `curl -r 0-8639 "https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:TESS/product/tess2018349182500-s0006-0000000004351100-0126-s_lc.fits"`. The file name came from `https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_6_lc.sh`, which lists **19,995** S6 LC targets. The local full-sector log ([logs/full_sector_final_20260328_144814.json](../../logs/full_sector_final_20260328_144814.json)) has 19,618.

### E2. Header tallies over the samples actually drawn (`d2_pdcmethd.py` → `d2_pdcmethd.out`)

```
Kepler Q5 LC: n=1000 PDCMETHD={'multiScaleMap': 938, 'regularMap': 62} DATA_REL={25: 1000} OBSMODE={'long cadence': 1000}
Kepler Q2 SC: n=1000 PDCMETHD={'quickMap': 1000} DATA_REL={25: 1000} OBSMODE={'short cadence': 1000}
K2 C5 LC: n=1000 PDCMETHD={'noFit': 66, 'robust': 899, 'MAP': 35} DATA_REL={31: 1000} OBSMODE={'long cadence': 1000}
```

### E3. Files on disk per product (`ls | sed | uniq -c`; `d2_mtimes.py`)

| Product | Files | Note |
|---|---:|---|
| Kepler Q2 SC (M1/M2/M3) | 502 / 478 / 512 = 1,492 | 1,328 distinct KICs; the first 1,000 sorted files = 956 KICs (`d2_q2.out`: 933 with 1 file, 2 with 2, 21 with 3) |
| Kepler Q5 LC | 13,673 | |
| Kepler Q9 LC | 16,474 | |
| Kepler Q17 LC | 44,604 | total with Q2 SC = 76,243 = the "long-cadence" count in `results/README.md:L16` |
| K2 C5 LC | 21,008 | |
| TESS S1 (Celix) | 15,889 | `sector_*` folders deleted |

The file mtimes are the MAST server timestamps (2015-11 to 2016-08 for Kepler, 2019-03 for K2), so they do not date the downloads. Result timestamps: `kepler_multi_quarter.json` 2026-04-01 07:43 and `known_planet_recovery_all.json` 2026-04-02 10:07.

### E4. Known-planet light-curve products

`d2_kepler_planet_products.py` replicates [rerun_planets.py:L22–L25](../../benchmarks/rerun_planets.py#L22) and joins by `kepler_name` with a TAP export of the NEA cumulative table (`koi_confirmed.csv`, fetched 2026-09-23 from `https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid,kepler_name,koi_disposition+from+cumulative+where+koi_disposition+like+'CONFIRMED'&format=csv`, 2,748 rows):

```
all Kepler records: n=867 unmatched=0 -> {'Q17 LC': 588, 'Q5 LC': 181, 'Q9 LC': 72, 'Q2 SC (M3)': 15, 'Q2 SC (M2)': 9, 'Q2 SC (M1)': 2}
802-sample Kepler records: n=721 unmatched=0 -> {'Q17 LC': 466, 'Q5 LC': 163, 'Q9 LC': 67, 'Q2 SC (M3)': 14, 'Q2 SC (M2)': 9, 'Q2 SC (M1)': 2}
```

`d2_tess_planet_sectors.py` joins the 82 TESS records with the ExoFOP CSV `Sectors` column, intersected with the on-disk sectors {1, 6–12}:

```
TESS records: 82 unmatched: 0
records with >=1 of sectors {6,7,12}: 39
(6,) 14  (7,) 14  (10,) 13  (11,) 11  (9,) 9  (8,) 4  (10, 11) 4  (1, 6..12) 3  (6, 7) 3  (12,) 3  (1, 7, 11) 1  (7, 9) 1  (8, 9) 1  (9, 10) 1
```

Because `rerun_planets.py` keeps the last-iterated sector directory (alphabetical: sector_1, sector_10, sector_11, sector_12, sector_6, …, sector_9), S1 is never the final choice for the 4 records that could have used it. So the TESS planets use **one sector among 6–12**.

### E5. Bibliography check (`d2_bibcheck.py` → `d2_bibcheck.out`)

```
bib entries: 16 duplicate keys: []
distinct cite keys in tex: 16   unresolved: []   unused bib entries: []
duplicate DOIs: []
hippke2019 CR 'Wōtan : Comprehensive Time-series Detrending in Python' | BIB 'Wotan: Comprehensive Time-series De-trending in Python'
ricker2015 CR 2014 (online) 'Transiting Exoplanet Survey Satellite' | BIB 2015 'Transiting Exoplanet Survey Satellite ({TESS})'
(all other DOI entries: first author / volume / first page / year match Crossref)
no DOI: pytorch2019, lightkurve2018, tukey1977, hampel1986
```

### E6. Verification sources for new references

| Key | Verified via | Key fields confirmed |
|---|---|---|
| referee six (`jenkins2016`, `stumpe2012`, `smith2012`, `stumpe2014`, `jenkins2010a/b`) | Crossref `/works/{doi}` | author counts 20/11/11/7/30/18; vol/pages as in the entries |
| twicken2010 | doi.org BibTeX (Crossref) | SPIE 7740, 774023; 8 authors; eds. Radziwill & Bridger |
| morris2020 | ADS listing as quoted in arXiv:2312.07903 references; Google Scholar lookup URL (author list) | no DOI; KSCI-19081-003, id. 6, ed. J. M. Jenkins; ADS page itself returned HTTP 405 |
| gilliland2010, vancleve2016, guerrero2021, thompson2018, christiansen2025 | doi.org BibTeX | as in the entries |
| mast_tess_lc, mast_kepler_lc, mast_k2_lc, nea_koi, exofop | DataCite `/dois/{doi}` + doi.org BibTeX | titles, publisher, year |
| kunimoto2021/2022, roth2026, lafarga2026, yu2019, tey2023, valizadegan2022/2023/2025, kunimoto2022qlp | doi.org BibTeX + Crossref; arXiv API abstracts | as in the entries; T16 83,717,159 light curves; RAVEN search >2.2 M stars; FSS T < 13.5 |
| hadjigeorghiou2025 | arXiv API (`id_list=2509.17645`: no journal_ref, comment "Submitted to MNRAS"); Crossref author search (no 2026 first-author article); Lafarga et al. arXiv v2 reference list | arXiv only |
| astropy2013/2018/2022, harris2020, virtanen2020, hunter2007, ginsburg2019, dennis1978, savitzky1964, beaton1974, rauer2025 | Crossref | as in the entries |
| Acknowledgement wording | MAST mission-acknowledgements page (curl, text extracted); NEA `docs/acknowledge.html`; ExoFOP-TESS page | quoted verbatim in R19 block |

### E7. Commands

```bash
cd /d/TorchFlat/audit/referee/_scratch
PY=D:/TorchFlat/.venv312/Scripts/python.exe
$PY d2_headers.py                 > d2_headers.out
$PY d2_pdcmethd.py                > d2_pdcmethd.out
$PY d2_q2.py                      > d2_q2.out
$PY d2_mtimes.py                  > d2_mtimes.out
curl -s "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid,kepler_name,koi_disposition+from+cumulative+where+koi_disposition+like+'CONFIRMED'&format=csv" -o koi_confirmed.csv
$PY d2_kepler_planet_products.py  > d2_kepler_planet_products.out
$PY d2_tess_planet_sectors.py     > d2_tess_planet_sectors.out
PYTHONIOENCODING=utf-8 $PY d2_bibcheck.py > d2_bibcheck.out   # queries api.crossref.org
# BibTeX exports: curl -sL -H "Accept: application/x-bibtex; charset=utf-8" https://doi.org/<DOI>  (saved in bib/)
# Dataset DOIs:   curl -s https://api.datacite.org/dois/<DOI>
# arXiv status:   curl -s "https://export.arxiv.org/api/query?id_list=2509.17645,2603.22597,2604.18579"
```

---

## Referee-check summary

| Item | Verdict | Main gap |
|---|---|---|
| R10a ("0.1 % error") | ✅ Would satisfy | The ambiguity is fixed. Three internal fixes are applied in the text: (1) the offset cross-reference now points to §2.4, not §2.5; (2) the "upper-RMS beats MAD at every depth" sentence is unsourced and is now conditional as a whole; (3) the aggressive-mode offset is unmeasured and is now worded as expected, not demonstrated. |
| R10b (light-curve sources) | ⚠️ Partially | Twicken 2010 and Morris 2020 (SAP) were proposed only conditionally. They must be cited unconditionally, because PDCSAP is PDC-corrected SAP and the referee groups them. `morris2020` BibTeX is still unverified and needs the ADS export. The Q2-SC relabel must also reach L393–L397 (25 planets) and L432 (the 3.7 % minimum is the SC set). |
| R19 (acknowledgements) | ✅ Would satisfy | The referee text is verbatim (diff-checked). The K2 sentence was an abridged MAST adaptation and is now replaced with MAST's wording. Software versions must come from `results/README.md:L11` (PyTorch 2.9.1+ROCm, Python 3.13), not `.venv312`. |
| G2 (surveys and classifiers) | ✅ Would satisfy | All nine named works are verified, and Lafarga 2026 is added. RAVEN is still arXiv-2025 only, so the plan cites it alongside Lafarga 2026. Corrected in place: the FSS is 10.5 < T ≤ 13.5 vetting of QLP results; a second 2021 Kunimoto QLP note exists (RNAAS 5, 250); the "matters most" premise is softened to a possible benefit. |
| Bibliography hygiene | ✅ Would satisfy | None. All 39 new DOIs and 12 existing DOIs match Crossref/DataCite. Only `morris2020` (no DOI) is unverifiable. |

**Over-claiming check.** None of the proposed wording claims a detection improvement. The G2 and §4.8 text says the benefit to detection yield is "not tested here" (R1-compliant). The two statements that went beyond the evidence were the unsourced MAD claim and the unmeasured α=10 offset in R10a, and the "throughput matters most" premise in G2. All three are corrected above.

**Referee-check evidence** (all in `_scratch/`, CPU only, each under 1 min):
- `d2rc_doicheck.py/.out`: Crossref/DataCite field check of every DOI in the BibTeX block.
- `d2rc_authors.py/.out`: author-order check.
- `d2rc_hdr_spot.py/.out`: 5 FITS headers.
- `d2rc_s6hdr.bin`: MAST S6 primary header, byte range.
- `d2rc_tesscurl_s6.sh`: 19,995 S6 targets.
- `d2rc_koi_prov.csv`: KOI `koi_parm_prov` tally.
- `d2rc_arxiv_abs.xml`: FSS, T16, RAVEN and QLP abstracts.
- `d2rc_raven_crossref.json`, `d2rc_hadj.json`, `d2rc_kunimoto.json`: Crossref searches.
- `d2rc_nea_ack.html`, `d2rc_exofop.html`: acknowledgement wording.
- `d2rc_bibcheck_rerun.out`: identical to `d2_bibcheck.out`.

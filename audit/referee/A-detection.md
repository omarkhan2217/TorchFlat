# Cluster A: detection-performance claims (R1, R2)

> **Scope.** Referee comments R1 (detection claims must be stated as potential) and R2 (injection/recovery *detection* experiments across the survey magnitude range). This file triages both comments and lays out a revision plan. Nothing in the manuscript, bib, figures or code was changed. Every number below was recomputed on 2026-09-23 from stored results or cached arrays by the scripts in `_scratch/`, which are listed in the Evidence appendix. No GPU code ran and no benchmark was re-run. Audit findings are cited as leads (for example [09-1](../09-benchmarks-detection.md)), and each one used here was re-checked against the source.
> **Author decision already made:** the revision stays UMI-only. H-UMI numbers appear below only where a stored file lists them next to UMI. They are never used as evidence.

## Summary

- **No stored result shows UMI improving blind transit detection. In every blind search, UMI ties wotan biweight or trails it slightly.**
  - **TESS injections** (200 S6 stars, box transits, P = 3 d, 3 h, 1000–10,000 ppm, TLS SDE ≥ 7 with a 1 % period match):
    - UMI detects 122/151/167/181; biweight detects 128/154/169/185.
    - Pooled paired difference: **−1.9 pp** (star-bootstrap 95 % CI [−3.4, −0.5]). No single depth is significant.
    - With each method's threshold set to a 5 % false-alarm rate on its own null runs, at 1000 ppm UMI finds 109 and biweight 117. The discordant pairs split 1 vs 9 (p = 0.02).
    - *(corrected on referee-check)* That 5 % point is not robust. With only 200 nulls, rank-based thresholds are noisy, and the sign of the pooled UMI − BW difference flips with the chosen FAP: +2.1 pp at 1 % (19 vs 2 discordant), +19 pp at 2 % (an artefact: BW's 5th-highest null is 14.9), −0.25 pp at 3 %, and −2.6 pp at 5 % ([_scratch/A_rc_thresholds.out](_scratch/A_rc_thresholds.out)). The robust statements are these:
      - At a *common* SDE ≥ 9, the null false alarms are almost equal (18 vs 19 of 200). There UMI is −2.0 pp [−3.4, −0.9] (3 vs 19 discordant, p = 9×10⁻⁴).
      - The empirical ROC ([_scratch/A_rc_roc.out](_scratch/A_rc_roc.out)) has UMI ≈ biweight at ≤ 7/200 null false alarms (for example 559 vs 559 detections at 5 false alarms each) and UMI about 2 pp lower at 10–48 false alarms.
      - Quote the ROC or the SDE ≥ 9 result, not the single 5 % point.
  - **Real planets, blind TLS:**
    - Kepler: UMI 184, biweight 205 of 867 rows. Discordant 7 vs 28, p = 5×10⁻⁴. *(corrected on referee-check: this is at the loose SDE ≥ 7. At SDE ≥ 9 the Kepler rows give 173 vs 180, discordant 14 vs 21, p = 0.31, so the Kepler deficit depends on the threshold. There are no nulls for these stars.)*
    - TESS: 70 vs 71 of 82.
    - The top-1-peak and iterative-TLS variants give the same ranking (3 vs 18 and 4 vs 23 discordant).
- **UMI wins on only one statistic: the white-noise box S/N at the catalogue ephemeris ("MES").** There it scores 242 vs 222 of 651, with discordant pairs 30 vs 10. That statistic re-measures depth preservation. It is not a detection test and must not be described as one ([09-15](../09-benchmarks-detection.md)).
- **Why UMI does not detect better (mechanism, from the cached arrays of the same 200 stars):**
  - UMI does preserve depth better. At 1000 ppm its median per-star depth error is **15.5 % vs 21.7 %** for biweight. That is close to the paper's 15.8 vs 20.5 % on the 1000-star superset, not an exact reproduction (corrected on referee-check).
  - But its residual noise on 3-hour timescales is **11 % higher**. UMI is noisier on 173 of 200 S6 stars and on 400 of 426 Kepler Q17 light curves, while its per-cadence σ is identical.
  - This matches the lower statistical efficiency of the α = 2 estimator: ARE 0.44 vs 0.84 ([07-20](../07-figures-and-results.md); re-derived by quadrature on referee-check as 0.437 vs 0.840, [_scratch/A_rc_are.out](_scratch/A_rc_are.out)). A variance-addition estimate predicts a noise ratio of 1.10. **The manuscript says the opposite at [L214–215](../../overleaf/v2/preprint.tex#L214-L215): "ARE ≈ 95 % … only 1 % loss compared to the symmetric case". That line must be corrected in the same revision, or the new mechanism text contradicts §2.4 (added on referee-check).**
  - The net red-noise-aware S/N ratio, UMI over biweight, is **0.91**.
  - Two harness artefacts also work against UMI: no gap segmentation ([09-1](../09-benchmarks-detection.md)), and the first half-transit falling in UMI's NaN edge ([09-2](../09-benchmarks-detection.md)), which costs 8 % of in-transit points.
- **The stored data are consistent with R2's reasoning.** (Corrected on referee-check from "borne out by". The April harness has the flaws 09-1 and 09-2, so it cannot confirm R2's reasoning.)
  - At expected S/N ≥ 25, both methods recover ≥ 99 %: UMI 494 and biweight 497 of 497 injections (corrected on referee-check from "both recover everything").
  - Differences appear only for 7.1 ≤ S/N < 25: 125 vs 136 of 160, discordant 5 vs 16 (p = 0.03).
  - The fitted S/N at half-efficiency is 9.4 [8.4, 10.2] for UMI and 8.6 [8.0, 9.3] for biweight.
  - Analytically, the asymmetric weight barely changes the transit-point weights at threshold S/N (0.92 vs 0.98 for 2-min data). The depth gain appears only where detection is already certain.
- **Manuscript (R1).** 15 locations state or imply a detection benefit, or use detection vocabulary for depth tests. The must-fix ones are:
  - the abstract, [L44–48](../../overleaf/v2/preprint.tex#L44-L48);
  - "suboptimal for transit detection", [L73–75](../../overleaf/v2/preprint.tex#L73-L75);
  - "injection-recovery" used for depth tests, [L121](../../overleaf/v2/preprint.tex#L121), [L287](../../overleaf/v2/preprint.tex#L287), [L297](../../overleaf/v2/preprint.tex#L297);
  - the Fig. 5 caption "UMI recovers more planets", [L415–416](../../overleaf/v2/preprint.tex#L415-L416);
  - "Maximum shallow sensitivity", [L532](../../overleaf/v2/preprint.tex#L532);
  - "regime most relevant to … surveys", [L630–631](../../overleaf/v2/preprint.tex#L630-L631);
  - the future-work item (1), [L639–641](../../overleaf/v2/preprint.tex#L639-L641).

  Replacement text for each is given below.
- **Magnitudes can be recovered for every existing sample, even though no result file stores them:**

  | Sample | How the magnitude was recovered | Range | Median |
  |---|---|---|---|
  | 200 injection stars | TIC v8 via MAST | Tmag 2.1–15.9 | 9.5 |
  | Paper's 1000-star TESS depth sample | TIC v8 via MAST | Tmag 2.1–15.9 | 9.6 |
  | 82 TESS planets | TOI CSV | Tmag 5.1–14.8 | 11.4 |
  | 642 Kepler planet light curves | FITS KEPMAG | Kp 8.2–17.1 | 14.6 |
  | Kepler Q5 1000-star sample | FITS KEPMAG | Kp 6.7–16.0 | 14.6 |

  The S6 FITS files are gone, but the local TESS **sector-1** archive (15,889 SPOC 2-min files) and the Kepler Q5 archive (13,673 files) carry TESSMAG/KEPMAG and CDPP in their headers. Both are censused below.
- **Proposed new experiment (R2).**
  - **Data:** local S1, 8 Tmag bins from 7 to 15 with 200 dwarfs each (known TOI hosts and EBs excluded).
  - **Injections:** 3 batman limb-darkened injections per star with physical durations, S/N-targeted into the threshold regime, plus 1 null run per star.
  - **Methods:** UMI (α = 2) vs biweight, both at 0.5 d with matched gap handling and a common cadence mask.
  - **Search and thresholds:** TLS, with thresholds matched to the null false-alarm rate (1 % and 5 %).
  - **Compute:** 12,800 TLS runs, **≈ 6 h wall** on this 12-thread machine (corrected on referee-check from "≈ 4–6 h at 36–55 runs/min").
    - The 55 runs/min rate was measured on the real-planet run, where 91 % of rows are Kepler light curves of 1.5–4.4k points. It does not apply to TESS 2-min light curves of 14.6–18.3k points.
    - The only TESS 2-min measurement is 36 runs/min.
    - A single-thread spot timing on 2026-09-23 gave 32–35 s per run on S1 and 36–58 s on S6 ([_scratch/A_rc_tls_timing.out](_scratch/A_rc_tls_timing.out); the machine was at 76 % load from other jobs). So S1 costs no more per run than S6. Run a 50-run pilot before committing.
  - **Kepler Q5 arm:** 5 Kp bins, 8,000 runs, ≈ 3.7–7.4 h at 36 runs/min with the ×2 allowance below (corrected on referee-check).
  - **Cheaper fallback:** astropy BLS at 0.5–1.5 s per run (measured), under 1 h for everything.
  - **Two cheap add-ons:**
    - re-run the blind search on the 724 cached real-planet light curves with the fixed harness (≈ 1,450 runs, under 1 h, no FITS needed);
    - optionally, re-download the original 200 S6 files (~0.4 GB) to separate harness artefacts from estimator behaviour.
- **Likely outcome and framing.** The stored evidence predicts "neutral to slightly negative" for detection. Plan the text so that it:
  - states detection as not improved, or as a potential benefit;
  - repositions UMI on depth fidelity (radius accuracy, vetting and classifier inputs) plus throughput (G2);
  - gives each outcome its own wording (drafts below).
- **Decisions for the author:**
  - **D1.** Run the new experiment (strongly recommended: R2 asks for it explicitly, and a text-only answer would be weak).
  - **D2.** Use S1 (local) vs re-download S6 (continuity with the paper's sector).
  - **D3.** Report the April blind-search results (recommended, after a harness-fixed re-run; see Risks).
  - **D4.** Add the α = 1 and 1.0-d-window ablations. If they recover parity, decide whether to recommend different UMI settings for search vs depth measurement.
  - **D5.** Include the Kepler arm or keep the experiment TESS-only.
  - **D6.** Use TLS or BLS as the primary search statistic.

---

### R1 — Detection claims must be stated as potential, not realized

**Referee-check:** ⚠️ Partially — The rewording list covers every detection claim; an independent grep of preprint.tex found no missed *detection* claim, so the text edits meet R1 as written. Two things still stop it from being clean:
1. The draft abstract (#1) keeps "a gain in detection yield remains a potential … benefit" whatever the outcome. Once §3.x reports a neutral or negative detection result, that sentence would itself be an unsupported claim. R1 asks for "potential" wording only while no test exists.
2. The proposed mechanism sentence ("lower statistical efficiency (Section 2.4)") contradicts §2.4 itself. [L214–215](../../overleaf/v2/preprint.tex#L214-L215) claims ARE ≈ 95 % "with only 1 % loss"; the correct values are 0.44 vs 0.84. That line is missing from the edit list (added below as #16).

**Referee-check notes (over-claiming, balance):**
- **#1 abstract:** make the last sentence depend on the outcome:
  - A: "we find no measurable change in detection efficiency (|Δ| < X pp at 95 %)";
  - B: "UMI (α = 2) is X pp less efficient near threshold";
  - C: the regime-limited statement.

  Do not keep "potential" once the experiment is in the paper.
- **#14:** "the regime that matters for measuring the depths, and hence radii" goes against the referee's general comment that the limb-darkened fit should be done jointly with detrending. Write "first-pass depth (and radius) estimates, S/N-based triage and vetting inputs" instead.
- **Balance of the plan's own evidence:** the plan reports three results that favour biweight but omits three neutral ones. The response letter must not look cherry-picked in either direction, so add the neutral results:
  - Kepler Q17 CBV mode, TLS: UMI 32, BW 31, welsch 31 of 199 (a tie);
  - S6 at SDE ≥ 9, which is naturally FAR-matched;
  - the low-FAP part of the S6 ROC (a tie).

  All three are corrected in place below.

- **Referee asks:** The paper shows that UMI preserves transit depths better than the Tukey biweight. Any improvement in transit *detection* is speculative without injection–recovery detection experiments. Claims of improved detection must be rephrased as potential rather than realized.
- **Manuscript location.** Every place that states or implies a detection benefit, or uses detection vocabulary for depth-only tests, is listed below. Found by grepping `detect|detection|yield|recover|sensitiv|find|search|false positive|improv|advantage|survey|relevant|shallow` and reading each hit in context.

  | # | Line(s) | Current text (quoted) | Problem | Priority |
  |---|---|---|---|---|
  | 1 | [L44–48](../../overleaf/v2/preprint.tex#L44-L48) | "Validation across 802 confirmed exoplanets confirms that UMI's asymmetric weighting most effectively improves recovery at planet-scale transit depths above the photometric noise floor, occupying a previously unfilled region of the speed-accuracy tradeoff for transit detrending." | "improves recovery" reads as detection recovery; the 802-planet test ranks depth error only | must |
  | 2 | [L59–63](../../overleaf/v2/preprint.tex#L59-L63) | "This detrending step is critical because an overly aggressive estimator absorbs the transit into the trend, reducing the apparent depth and potentially causing missed detections." | Sets up "depth loss → missed detections", which R2 disputes for readily detectable transits | should |
  | 3 | [L73–75](../../overleaf/v2/preprint.tex#L73-L75) | "However, the standard biweight treats upward and downward deviations symmetrically. This is suboptimal for transit detection because transit dips are \emph{always} below the continuum" | States a detection deficit of the biweight, which the data do not show | must |
  | 4 | [L121–122](../../overleaf/v2/preprint.tex#L121-L122) | "we present injection-recovery tests, known planet recovery, multi-mission validation, and speed benchmarks." | In exoplanet usage "injection-recovery" means detection efficiency; the referee read it that way | must |
  | 5 | [L159–162](../../overleaf/v2/preprint.tex#L159-L162) | "…reduce the effective rejection threshold, paradoxically making the estimator less sensitive to the very signals it should preserve." | "sensitive" is detection vocabulary | nice |
  | 6 | [L287](../../overleaf/v2/preprint.tex#L287) | `\subsection{Injection-Recovery: Depth Regime Characterization}` | Same as #4 | must |
  | 7 | [L297](../../overleaf/v2/preprint.tex#L297) | "We performed injection-recovery tests on 1,000 real TESS sector~6 stars…" | Same as #4 | must |
  | 8 | [L386–387](../../overleaf/v2/preprint.tex#L386-L387) | "UMI is simultaneously the fastest and most accurate method at this depth." | "accurate" is ambiguous; should say depth accuracy | nice |
  | 9 | [L391](../../overleaf/v2/preprint.tex#L391) | `\subsection{Known Planet Recovery}` | Also R12; "recovery" reads as detection | must (coordinate with R12) |
  | 10 | [L415–416](../../overleaf/v2/preprint.tex#L415-L416) | "Left: overall win count, showing that UMI recovers more planets (425) than all other methods combined (377)." | An explicit detection-sounding claim for a depth-error ranking. The printed panel also disagrees with the caption ([07-1](../07-figures-and-results.md)) | must |
  | 11 | [L529](../../overleaf/v2/preprint.tex#L529) | "TESS planet search (default)" | Implies α = 2 is best for searching, which is untested (and the April data suggest otherwise) | should |
  | 12 | [L532](../../overleaf/v2/preprint.tex#L532) | "Maximum shallow sensitivity" | "sensitivity" = detection | must |
  | 13 | [L558–560](../../overleaf/v2/preprint.tex#L558-L560) | "A systematic verification using matched-filter detection on detrended light curves without injected transits would confirm this reasoning and is planned for future work." | Null runs now exist (see R17 cluster); the section should report them, not defer | must (R17 owns the content) |
  | 14 | [L629–631](../../overleaf/v2/preprint.tex#L629-L631) | "UMI's contribution is concentrated at planet-scale depths (200--1000~ppm on TESS, 100--1000~ppm on Kepler), which is the regime most relevant to current and upcoming transit surveys." | Implies survey (detection) relevance | must |
  | 15 | [L639–641](../../overleaf/v2/preprint.tex#L639-L641) | "Future work will focus on three areas: (1) a systematic false positive analysis to quantify the effect of asymmetric bias on downstream transit detection," | Deferral that R1/R17 now require in this paper | must |
  | 16 *(added on referee-check)* | [L213–215](../../overleaf/v2/preprint.tex#L213-L215) | "The asymmetric modification preserves the asymptotic relative efficiency at approximately 95\% of the Gaussian MLE, with only 1\% loss compared to the symmetric case." | Wrong (ARE 0.44 at α = 2 vs 0.84 symmetric; [07-20](../07-figures-and-results.md), re-derived in [_scratch/A_rc_are.out](_scratch/A_rc_are.out)). It is the cause of the detection result, and the new §3.x text cites §2.4 for it | must (coordinate with the cluster owning 07-20) |
  | 17 *(added on referee-check)* | [L237–239](../../overleaf/v2/preprint.tex#L237-L239) | "We recommend $\alpha = 2.0$ for TESS, $\alpha = 3.0$ for Kepler … (higher SNR)" | Same issue as #11. It is an unqualified recommendation for TESS use, and the April data suggest α = 2 is not the best choice for blind searches | should (tie to D4) |
  | 18 *(added on referee-check)* | [L543–544](../../overleaf/v2/preprint.tex#L543-L544) | "Despite this, UMI still outperforms biweight on Kepler data" | "outperforms" is unqualified. Say "in depth recovery", because the Kepler blind search is where UMI trails (184 vs 205 at SDE ≥ 7) | nice |

  Not changed:
  - The title ([L21](../../overleaf/v2/preprint.tex#L21), "…Photometric Detrending in Exoplanet Transit Searches") names the application, not a result.
  - The keyword "planets and satellites: detection" ([L52](../../overleaf/v2/preprint.tex#L52)) is a subject keyword.
  - Both can stay (optional retitle under Risks).
  - Depth-only statements (L42–44, L357–366, L593–601, L616–623) are already depth-worded. Their numbers belong to other clusters.

- **Category:** text edit; re-analysis of existing data; new experiment (via R2).
- **What already exists:**
  - **Every experiment in the submitted paper measures depth only** ([08-paper-manuscript.md](../08-paper-manuscript.md), claims table and R1 map). The detection experiments in the repo are the untracked April-2026 scripts ([09-benchmarks-detection.md](../09-benchmarks-detection.md)). I recomputed all of their UMI-vs-biweight comparisons paired, with Wilson CIs, exact McNemar tests, and false-alarm-matched thresholds where null runs exist.

  | Experiment (stored file) | Statistic | UMI | biweight | welsch | Paired UMI vs biweight (only-UMI / only-BW, exact p) | Blind search? |
  |---|---|---|---|---|---|---|
  | TESS S6 injection, 200 stars, 1000 ppm ([tls_detection_merged.json](../../benchmarks/results/tls_detection_merged.json)) | TLS SDE ≥ 7, \|ΔP\|/P < 1 % | 122/200 = 61.0 % [54.1, 67.5] | 128/200 = 64.0 % [57.1, 70.3] | 124 | 3 / 9, p = 0.146 | yes |
  | same, 3000 ppm | same | 151 (75.5 %) | 154 (77.0 %) | 152 | 0 / 3, p = 0.25 | yes |
  | same, 5000 ppm | same | 167 (83.5 %) | 169 (84.5 %) | 166 | 2 / 4, p = 0.69 | yes |
  | same, 10,000 ppm | same | 181 (90.5 %) | 185 (92.5 %) | 185 | 0 / 4, p = 0.125 | yes |
  | same, pooled 4 depths | same | 621/800 | 636/800 | — | 5 / 20; star-bootstrap Δ = −1.88 pp [−3.38, −0.50]; per-star sign test 5 vs 17, p = 0.017 | yes |
  | same, **null FAR matched at 5 %** (thresholds from each method's own 200 nulls: UMI SDE > 10.58, BW > 9.96) | TLS | 109/142/157/177 | 117/147/161/181 | 116/147/160/181 | 1000 ppm: 1 / 9, **p = 0.021** | yes |
  | same, null FAR matched at 10 % (UMI > 8.14, BW > 8.42) | TLS | 118/150/164/180 | 123/153/167/184 | 121/150/166/183 | 1000 ppm: 1 / 6, p = 0.125 | yes |
  | *(added on referee-check)* same, null FAR matched at 1 % (UMI > 16.13, BW > 16.64; 2 of 200 nulls) | TLS | 2/53/96/132 | 0/47/89/130 | — | pooled 19 / 2, p = 2×10⁻⁴ (**UMI better**); at 2 % FAR the pooled split is 157 / 2, at 3 % it is 7 / 9 | yes, but the threshold rests on the 3rd–7th highest null: **unstable, do not use** ([_scratch/A_rc_thresholds.out](_scratch/A_rc_thresholds.out)) |
  | *(added on referee-check)* same, common SDE ≥ 9 (null FA 18 vs 19 = 9.0 vs 9.5 %, so naturally FAR-matched) | TLS | 115/146/162/179 | 118/153/164/183 | — | pooled 3 / 19, p = 9×10⁻⁴; Δ = −2.0 pp [−3.4, −0.9] | yes. **The most defensible matched-FAR comparison in the stored data** |
  | Real planets, 949 planet rows ([real_planet_tls_recovery.json](../../benchmarks/results/real_planet_tls_recovery.json)) — TESS 82 | TLS SDE ≥ 7, 1 % | 70 (85.4 %) | 71 (86.6 %) | 71 | 0 / 1, p = 1 | yes (search range uses P_pub, [09-35](../09-benchmarks-detection.md)) |
  | — Kepler 867 rows | same | 184 (21.2 % [18.6, 24.1]) | 205 (23.6 % [20.9, 26.6]) | 193 | **7 / 28, p = 5×10⁻⁴** | yes |
  | — Kepler per light curve (642, any listed planet) | same | 184 | 205 | 193 | 6 / 27, p < 10⁻³; Δ = −3.27 pp [−5.14, −1.56] | yes |
  | Top-1 TLS peak, 724 LCs ([real_planet_tls_topn.json](../../benchmarks/results/real_planet_tls_topn.json)) | SDE ≥ 7, 1 % | 208 | 223 | 217 | 3 / 18, p = 0.001 | yes |
  | Iterative TLS, 3 passes, 724 LCs ([itls_detection.json](../../benchmarks/results/itls_detection.json)) | same | 217 | 236 | 229 | 4 / 23, p < 10⁻³ | yes |
  | Kepler Q17 subset, 199 planets ([tier3_cbv_kepler.json](../../benchmarks/results/tier3_cbv_kepler.json), raw mode) | TLS SDE ≥ 7 | 35 | 39 | 36 | — (overlaps the row above) | yes |
  | *(added on referee-check)* same file, CBV-corrected mode | TLS SDE ≥ 7 | 32 | 31 | 31 | — | yes (a tie; omitted in the original table) |
  | Known-ephemeris box S/N ([mes_analysis.json](../../benchmarks/results/mes_analysis.json)), 651 common planets | white-noise "MES" ≥ 7.1 | 242 | 222 | 218 | **30 / 10, p = 0.002** (UMI better) | **no**: ephemeris given; σ = per-cadence MAD, so it rewards depth retention only ([09-15](../09-benchmarks-detection.md)) |
  | Multi-sector TESS, crowding, Tier 1/2 stress files | known-ephemeris MES ≥ 7.1 | ≈ equal (e.g. multi-sector P = 50 d, 0.3 %: 187 vs 182 of 200) | | | not computed | **no**; Tier 1/2 also have the duration/window mismatch ([10-10](../10-benchmarks-stress-tiers.md)) |
  | "Blind LRT" grid ([tls_lrt_blind.json](../../benchmarks/results/tls_lrt_blind.json)) | 500 P × 40 phases | 98 | 101 | 102 | — | invalid grid ([09-21](../09-benchmarks-detection.md)); do not use |

  - **Were thresholds false-alarm-matched?** Not in any stored experiment. Every one uses a fixed SDE ≥ 7 or MES ≥ 7.1.
    - The S6 injection run is the only one with null (no-injection) runs: 200 per method.
    - Its null SDE distributions are UMI 6.15 ± 2.16 (median 5.63, p95 10.59) and biweight 6.35 ± 2.28 (median 5.81, p95 9.99).
    - The false-alarm rates at SDE ≥ 7 are 17.5 % [12.9, 23.4] and 24.0 % [18.6, 30.4]. So SDE ≥ 7 is a loose threshold on real TESS light curves. (Corrected on referee-check: the wotan paper did **not** use SDE ≥ 9. It states "We have not applied a threshold, as we are not interested in absolute, but relative performances". SDE = 9 ↔ FAP 0.01 % for white noise is the TLS convention it mentions. At SDE ≥ 9 the S6 null FARs are 9.0 % and 9.5 %; see R2.)
    - The matched-threshold rows above are my post-hoc recomputation.
    - The null runs include real stellar signals, because the sample was not vetted against TOIs or EBs ([09-4](../09-benchmarks-detection.md)).
    - The real-planet and MES runs have no nulls at all.
  - **Regime where UMI's statistics look better:** only statistics evaluated at the known ephemeris with white-noise σ (MES +20). In paired TLS SDE at 10,000 ppm UMI is higher by a median of +0.71 (135/200 stars, Wilcoxon p = 10⁻¹²). That regime is already 100 % detected by both methods, and at 1000 and 3000 ppm UMI's SDE is *lower* (median −0.37 and −0.29, p = 3×10⁻⁸ and 3×10⁻⁶).
- **Gap:**
  - The text still implies a detection benefit that no experiment shows.
  - The one detection-type experiment in the repo (April) points the other way and is not in the paper.
  - The paper has no detection experiment of its own (R2).
- **Proposed action:**
  1. Apply the replacements below. LaTeX-ready; `\ref{sec:detection}` is the new subsection from R2.

     ```latex
     % #1 abstract, replace L44-48 ("Validation across 802 ... transit detrending.")
     Comparing measured and catalogue depths for 802 confirmed exoplanets
     shows that the depth-preservation gain is concentrated at depths well
     above the photometric noise floor. In a blind transit search (TLS) of
     limb-darkened transits injected into TESS light curves spanning
     $T\approx7$--15, UMI-detrended light curves yield a detection efficiency
     [OUTCOME: consistent with / X percentage points below / X points above]
     that of the \texttt{wotan} biweight at a matched false-alarm rate. UMI's
     demonstrated benefits for transit surveys are therefore depth fidelity
     and throughput; a gain in detection yield remains a potential, not a
     demonstrated, benefit.
     % (corrected on referee-check) The last clause must follow the outcome:
     %  A: "...throughput; we find no measurable change in detection
     %      efficiency ($|\Delta| < X$ percentage points at 95\% confidence)."
     %  B: "...throughput; near the detection threshold UMI ($\alpha=2$) is
     %      $X$ points less efficient than the biweight."
     %  C: keep the regime-limited gain only.
     %  Keep "potential" only if the detection experiment is NOT in the paper.

     % #2 L61-63
     This detrending step is critical because an overly aggressive estimator
     absorbs the transit into the trend, biasing the measured depth (and hence
     the inferred planet radius) low and, for signals near the detection
     threshold, lowering the detection statistic.

     % #3 L74-75
     This is suboptimal for preserving transit depths because transit dips are
     \emph{always} below the continuum, ...

     % #4 L121-122
     In Section~\ref{sec:validation} we present depth-preservation injection
     tests, a transit-detection injection--recovery experiment across stellar
     magnitude (Section~\ref{sec:detection}), depth measurements of known
     planets, multi-mission validation, and speed benchmarks.

     % #5 L161-162
     ... paradoxically making the estimator less able to exclude the very
     signals it should preserve.

     % #6 L287
     \subsection{Depth-Preservation Injection Tests}

     % #7 L297
     We performed depth-preservation injection tests on ...

     % #8 L386-387
     ... UMI is simultaneously the fastest method and the one with the smallest
     depth error at this depth.

     % #9 L391 (coordinate wording with the R12 cluster)
     \subsection{Depth Fidelity for Known Planets}

     % #10 Fig. 5 caption L414-418 (the numbers are for the figure/R12 cluster to fix)
     Depth fidelity for 802 confirmed exoplanets (81 TESS, 721 Kepler). Left:
     number of planets for which each method gives the depth closest to the
     catalogue value. Right: the same, by mission. These counts rank depth
     error only; they are not detection counts.

     % #11-12 Table 4 rows L529, L532
     TESS light curves (default) & 2.0 & 5.0 \\
     Maximum depth preservation & 10.0 & 2.5 \\
     % (if the R2 ablation shows alpha = 1 matches biweight detection, add a row:
     %  Blind transit search & 1.0 & 5.0 \\  -- decision D4)

     % #14 L629-631
     ... UMI's contribution is concentrated at planet-scale depths
     (200--1000~ppm on TESS, 100--1000~ppm on Kepler), the regime that matters
     for measuring the depths, and hence radii, of planets found by current
     and upcoming surveys.
     % (corrected on referee-check) prefer: "the regime that matters for
     % first-pass depth and radius estimates, S/N-based triage and vetting
     % inputs; final parameters should come from a limb-darkened fit performed
     % jointly with the detrending" (referee's general comment). In a blind search this depth gain did not translate
     into a higher detection efficiency at a matched false-alarm rate
     (Section~\ref{sec:detection}).
     % (adjust the last sentence to the outcome; see the framing table under R2)

     % #15 L639-641
     Future work will focus on three areas: (1) end-to-end completeness
     measurements with production search pipelines and machine-learning
     vetters, ...
     ```

  2. Replace #13 (§4.5, [L546–560](../../overleaf/v2/preprint.tex#L546-L560)) with the null-run results. The R17 cluster owns the wording; it needs the null SDE numbers above and the new experiment's nulls.
  3. Add the new subsection from R2, with its figure and table.
  4. For consistency, though the referee does not require it: the README's "recovers more planets" wording ([15-1](../15-docs-core.md)) should get the same treatment, so the paper and the software page do not contradict each other.
- **Proposed stance for the response letter:** Agree. The submitted manuscript demonstrated depth preservation only. We have rephrased every statement that stated or implied a detection gain (listed in the response), renamed the depth tests so that "injection–recovery" refers only to detection, and added the detection injection–recovery experiment the referee requested (new Section 3.x; see R2). UMI's detection benefit is now stated as [not demonstrated / potential].
- **Effort:** S (about 1–2 h) for the text edits. The final numbers in #1 and #14 depend on R2.
- **Risks / decision points for the author:**
  - **Under-correction.** Keeping "potentially causing missed detections" (#2) and the Table 4 row "TESS planet search (default)" (#11) invites the same comment again. The April data suggest α = 2 is *not* the best setting for blind searches.
  - **Over-correction.** The title can stay; it names the use case. Optional retitle, if the outcome is clearly negative: "…Asymmetric Robust Estimator for Depth-Preserving Photometric Detrending".
  - **Selective reporting.** The repo already holds blind-search results that include UMI and are unfavourable to it: Kepler 184 vs 205, p = 5×10⁻⁴. v2 already dropped unfavourable depth columns ([08-12](../08-paper-manuscript.md)). Presenting the known-ephemeris "MES" win without the blind-search results would be misleading. Recommendation (D3): report detection from the new, harness-fixed experiment. Either also report the real-planet blind search re-run from cache (R2, action E2), or state explicitly why the April runs are superseded.

---

### R2 — Test detectability directly with injection/recovery across the survey magnitude range

**Referee-check:** ⚠️ Partially — If E1 is actually run as specified, it is the experiment R2 asks for and would satisfy it: TESS T = 7–15 in 1-mag bins, S/N-targeted limb-darkened injections, matched gap handling, a common cadence mask, per-method nulls, and paired tests. Nothing has been run yet. E2 alone would **not** satisfy R2, because it has no injections and no magnitude control. The design still lacks four things:
1. **A robust false-alarm calibration.** With one null per star, rank-based FAP thresholds are unstable. On the stored S6 data the pooled UMI − BW sign flips between FAP 1 %, 2 %, 3 % and 5 % (+2.1, +19, −0.25, −2.6 pp). So:
   - make the primary metric the ROC or partial AUC over FAP 0.5–5 %, or common thresholds at near-equal null FAP;
   - re-derive the thresholds inside every bootstrap resample;
   - add null-only stars, so there are ≥ 2 nulls per injected star.
2. **A survey-yield view.** S/N-targeting gives every Tmag bin the same S/N mix. That tests how noise *character* changes with magnitude, but not how many planets a survey gains or loses per magnitude bin, which is R2's "full magnitude of a transit survey". Add a small arm with Rp and P drawn from a fixed physical distribution independent of Tmag, or reweight the recorded injections to such a distribution where it overlaps the S/N 4–40 range.
3. **The bright end T < 7.** It is dropped without comment (879 S1 stars, 95 dwarfs), yet that is where UMI's depth gain is largest. Include it, or state the exclusion.
4. **The compute estimate.** It used a rate measured on Kepler-LC workloads (corrected below).

**Referee-check notes (over-claiming in the drafts):**
- **Outcome-A wording:** "without a detection penalty" is too strong. Write "without a detectable penalty (Δ ≥ −X pp at 95 %)".
- **Classifier benefits:** "Depth fidelity matters for … vetters/classifiers (Astronet, ExoMiner)" is untested, so phrase it as a potential benefit.
- **Outcome-B wording:** "because its lower statistical efficiency increases residual noise by ≈ 10 %" states a cause. Write "consistent with …" unless ablation (a) (α = 1) closes the gap, which would be the causal test.
- **Response-letter stance:** "This is why the depth advantage does not translate into detection" presupposes the E1 outcome. Keep it only if E1's decomposition (v) confirms it.

- **Referee asks:** There are reasons to expect UMI will not change detectability much. It preserves the depth of *readily detectable* transits better, and a small depth loss on a readily detectable transit should not prevent detection. The question should be settled with injection-and-detection experiments over a sample spanning the survey's full magnitude range and its magnitude-dependent noise.
- **Manuscript location:**
  - the injection setup, [L297–303](../../overleaf/v2/preprint.tex#L297-L303): "Synthetic box transits (period 3~days, duration 3~hours) were injected at depths spanning … (5~ppm to 1000~ppm), detrended, and the recovered depth was compared to the injected depth.";
  - Tables 1–2, [L306–350](../../overleaf/v2/preprint.tex#L306-L350): a single metric, no magnitude axis;
  - the regime paragraph, [L357–366](../../overleaf/v2/preprint.tex#L357-L366);
  - [L593–601](../../overleaf/v2/preprint.tex#L593-L601): "UMI's accuracy advantage … grows with photometric precision";
  - the noise-magnitude statement, [L216–220](../../overleaf/v2/preprint.tex#L216-L220), which belongs to R6.

  The new subsection would go after §3.3 ([L391–420](../../overleaf/v2/preprint.tex#L391-L420)) or after §3.2.
- **Category:** new experiment; re-analysis of existing data; figure; text edit; code change (new benchmark script and fixes to reused helpers).
- **What already exists:**
  - **Existing detection data by S/N and magnitude.** Recomputed from [tls_detection_merged.json](../../benchmarks/results/tls_detection_merged.json) and the 3,200 cached arrays in [tls_detection/cache](../../benchmarks/results/tls_detection/cache).
    - Magnitudes come from MAST TIC v8 for the 200 TICs in the star names. The FITS files are gone, but the IDs survive.
    - Expected S/N = injected depth × √(N_in/90) / σ_3h, where σ_3h is the robust 3-hour-binned noise of the *biweight* null residual. This is a biweight-referenced difficulty scale, not a strictly method-agnostic one (corrected on referee-check).
    - The 7.1–25 result survives other references ([_scratch/A_rc_decomp.out](_scratch/A_rc_decomp.out)):
      - UMI-referenced σ_3h: discordant 4 / 15, p = 0.019;
      - geometric-mean σ_3h: 5 / 15, p = 0.041;
      - time-based rather than index-based 3-h bins, BW-referenced: 5 / 16, p = 0.027, with n = 157 rather than 160.

    | Expected S/N | n injections | UMI detected | biweight detected | only-UMI / only-BW (p) |
    |---|---|---|---|---|
    | < 5 | 109 | 0 | 0 | — |
    | 5–7.1 | 34 | 2 | 3 | 0 / 1 |
    | 7.1–10 | 33 | 16 (48 % [33, 65]) | 18 (55 % [38, 70]) | 3 / 5 (0.73) |
    | 10–15 | 56 | 44 (79 % [66, 87]) | 49 (88 % [76, 94]) | 2 / 7 (0.18) |
    | 15–25 | 71 | 65 (92 %) | 69 (97 %) | 0 / 4 (0.125) |
    | ≥ 25 | 497 | 494 | 497 | 0 / 3 |
    | **7.1–25 combined** | 160 | 125 | 136 | **5 / 16 (p = 0.027)** |

    - Logistic fit of efficiency vs log S/N, with a star-bootstrap 95 % interval on the S/N at half-efficiency: **UMI 9.43 [8.41, 10.24]**, **biweight 8.61 [7.99, 9.32]**, welsch 9.23 [8.45, 10.00].
    - 78 % of the stored injections sit at S/N ≥ 10, so most of the April experiment tests "readily detectable" transits. That is exactly R2's point.
    - By Tmag at 1000 ppm (bins <8 / 8–9 / 9–10 / 10–11 / ≥11, with n = 32/45/45/29/49), UMI detects 23/34/35/23/7 and biweight 25/35/36/24/8. The deficit is small and has the same sign in every bin. With n ≈ 30–50 per bin, it is not resolved per bin.
  - **Mechanism (same stars, cached arrays).**

    | Quantity at 1000 ppm (median over 200 stars) | UMI | biweight | Ratio / note |
    |---|---|---|---|
    | Depth retention (out-of-transit median − in-transit median) / depth | 0.865 | 0.801 | UMI higher on 156/200 |
    | Median per-star \|depth error\| | 15.5 % | 21.7 % | close to the paper's 15.8 % vs 20.5 % on the 1000-star superset; not an exact reproduction (corrected on referee-check) |
    | Per-cadence σ (MAD) of null residual | 1041 ppm | 1021 ppm | ratio 1.001 |
    | 3-h binned σ of null residual | 188 ppm | 178 ppm | **ratio 1.111; UMI higher on 173/200** |
    | Red-noise factor β = σ_3h / (σ_1/√90) | 1.19 | 1.07 | welsch 1.20 |
    | In-transit cadences available | 540 | 585 | UMI loses the half-transit at t[0] to its 180-cadence NaN edge ([09-2](../09-benchmarks-detection.md)) |
    | Known-ephemeris S/N, white σ (UMI/BW) | | | 1.019 |
    | Known-ephemeris S/N, 3-h σ (UMI/BW) | | | **0.906** (0.897 / 0.878 / 0.876 at 3000 / 5000 / 10,000 ppm) |

    - The same noise excess appears in every real-planet group ([tls_real/cache](../../benchmarks/results/tls_real/cache)):

      | Group | σ_3h ratio, UMI/BW | UMI noisier on |
      |---|---|---|
      | TESS | 1.108 | 69/82 |
      | Kepler Q17 LC | 1.124 | 400/426 |
      | Kepler Q5/Q9 LC | 1.110 | 194/196 |
      | Kepler SC | 1.083 | 19/20 |

      Per-cadence σ ratios are 0.997–1.003 throughout.

      These ratios depend on the binning (checked on referee-check with time-based 3-h bins, [_scratch/A_rc_real_noise.out](_scratch/A_rc_real_noise.out)):

      | Group | σ_3h ratio, UMI/BW | UMI noisier on |
      |---|---|---|
      | TESS | 1.101 | 71/82 |
      | Kepler Q17 | 1.114 | 385/426 |
      | Kepler Q5/Q9 | 1.103 | 194/196 |
      | Kepler SC | 1.126 | 19/20 |

      On the S6 injection stars the same check gives 1.128 (173/200). Quote the effect as "≈ 10–13 % higher", not to three decimals.
    - The blind-TLS deficit is concentrated in Kepler Q17 (79 vs 94; 4 vs 19, p = 0.003), with Q5/Q9 at 91 vs 97 (p = 0.11).
    - **Explanation.**
      - The implemented α = 2 estimator has asymptotic efficiency 0.43–0.44, against 0.80–0.84 for the symmetric bisquare with the same tuning ([07-20](../07-figures-and-results.md), which verified this by quadrature and Monte Carlo).
      - Adding the trend-estimate variance σ²/(W·ARE) to the 3-h white variance predicts σ_3h ratios of 1.099 (TESS, W = 361) and 1.096 (Kepler LC, W = 25). The measured values are 1.11–1.12.
      - This is an approximation: it ignores the covariance between a point and its own trend. It is nonetheless consistent with the lower efficiency being the dominant cause.
      - Missing gap segmentation cannot explain it, because the Kepler Q17 light curves show the same ratio.
  - **Why the depth gain is small at threshold (analytic).**
    - At S/N = 7.1 with 5 transits of 3 h at 2-min cadence (N_in = 450), the per-point depth is d/σ = 7.1/√450 = 0.33.
    - With the paper's c·s = 5 × 0.6745 σ = 3.37σ, u = −0.099. The transit points get weight 0.98 under the symmetric bisquare and 0.92 at α = 2.
    - The trend therefore absorbs almost the same fraction of the dip under both weights; retention is about 0.75 vs 0.77 for a 3-h transit in a 12-h window. UMI's retention gain at threshold is about 1–2 %, while its noise penalty is about 10 %.
    - The large depth gains in Tables 1–2 appear where per-point d/σ ≳ 1, i.e. where detection is already certain.
    - This is an order-of-magnitude argument, and it supports R2.
  - **Magnitudes of existing samples.** None of the loaders ([tls_detection_comparison.py:load_stars L62–79](../../benchmarks/tls_detection_comparison.py#L62-L79), [bench_all_methods.py L26–38](../../benchmarks/bench_all_methods.py#L26-L38), [validate_kepler_quarters.py:load_quarter_stars L31–48](../../benchmarks/validate_kepler_quarters.py#L31-L48), [real_planet_tls_recovery.py:load_planets L58–123](../../benchmarks/real_planet_tls_recovery.py#L58-L123)) keeps header keywords, and no result stores a magnitude ([09-7](../09-benchmarks-detection.md)). Recovered:

    | Sample | Source of magnitude | Range | p10 / median / p90 | Per-bin counts |
    |---|---|---|---|---|
    | 200 S6 injection stars | MAST TIC v8 (`Mast.Catalogs.Filtered.Tic`) | T 2.14–15.86 | 6.85 / 9.50 / 13.60 | <8: 32, 8–9: 45, 9–10: 45, 10–11: 29, ≥11: 49 |
    | Paper's 1000-star S6 depth sample (same first-1000 rule as `bench_all_methods.py`; star list from [fig1_ld_injection.json](../../benchmarks/results/fig1_ld_injection.json)) | MAST TIC v8 | T 2.14–15.86 | 7.61 / 9.60 / 13.42 | <8: 122, 8–9: 234, 9–10: 229, 10–11: 164, 11–12: 53, 12–13: 63, ≥13: 135 |
    | 82 TESS real planets (S6–S12) | TOI CSV `TESS Mag` | T 5.05–14.80 | 9.63 / 11.36 / 13.32 | — |
    | 642 Kepler real-planet LCs | `KEPMAG`, local FITS primary header | Kp 8.22–17.06 | 12.55 / 14.60 / 15.69 | <12: 45, 12–13: 58, 13–14: 131, 14–15: 189, 15–16: 217, ≥16: 2 |
    | Kepler Q5, first 1000 files (≈ Table 2 sample) | `KEPMAG` | Kp 6.72–16.00 | 12.50 / 14.64 / 15.69 | <12: 57, 12–13: 100, 13–14: 210, 14–15: 244, 15–16: 389 |

    For the 1000-star TESS sample, "first 1000 sorted" gives a bright-weighted sample: 59 % of stars have T < 10.
  - **Headers checked:**
    - S1: `TESSMAG`, `TEFF`, `LOGG`, `RADIUS` in the primary header; `CDPP0_5`, `CDPP1_0`, `CDPP2_0`, `CROWDSAP`, `PDCMETHD=msMAP` in extension 1; `PROCVER=spoc-5.0.10-20200904`.
    - Kepler: `KEPMAG`, `TEFF`, `RADIUS`; `CDPP3_0`, `CDPP6_0`, `CDPP12_0`, `CROWDSAP`.
  - **Data available now for a new experiment:**
    - **TESS S1:** 15,889 SPOC 2-min files (Celix `data/fits/tic*_s0001.fits`, about 2 MB each). This is the only TESS sector on disk ([17-24](../17-infra-config.md)).

      | Tmag bin | Stars (R★ < 1.5 R☉) | Median 1-h CDPP |
      |---|---|---|
      | 7–8 | 806 (245) | 85 ppm |
      | 8–9 | 3161 (786) | 129 ppm |
      | 9–10 | 3856 (2423) | 186 ppm |
      | 10–11 | 3659 (3030) | 291 ppm |
      | 11–12 | 1590 (1333) | 491 ppm |
      | 12–13 | 747 (655) | 1110 ppm |
      | 13–14 | 689 (624) | 2192 ppm |
      | 14–15 | 298 (254) | 4276 ppm |

      The 1-h CDPP of about 1000 ppm at T ≈ 12.5–13 agrees with R6. 193 of the S1 stars are TOI hosts and 299 are in the TESS EB catalog (both CSVs are in Celix `data/catalogs`).
    - **Kepler Q5 LC:** 13,673 files (`data/kepler/*2010174085026_llc.fits`).

      | Kp bin | Stars (R★ < 1.5 R☉) | Median 3-h CDPP |
      |---|---|---|
      | < 12 | 1009 (219) | 51–58 ppm |
      | 12–13 | 1313 (604) | 57 ppm |
      | 13–14 | 2976 (1875) | 81 ppm |
      | 14–15 | 3116 (3052) | 127 ppm |
      | 15–16 | 5190 (5178) | 222 ppm |

    - **Real planets:** raw, quality-filtered PDCSAP flux for all 724 real-planet light curves is cached as `tls_real/cache/flux_*.npy` (float64, un-normalised). That includes the 82 TESS S6–S12 light curves whose FITS files are gone, so the real-planet blind search can be re-run with a fixed harness without any FITS.
    - **S6 injection experiment:** its raw injected fluxes were deleted by `stage1_detrend` ([09 walkthrough](../09-benchmarks-detection.md), L262–268). Only detrended arrays remain, so that experiment cannot be re-detrended.
  - **Transit-duration distribution (for injection realism).** From the NASA Exoplanet Archive `pscomppars` (TAP, queried 2026-09-23, 4,645 transiting planets with `pl_trandur`), T14 percentiles are:

    | p10 | p25 | p50 | p75 | p90 | p95 | p99 | max |
    |---|---|---|---|---|---|---|---|
    | 1.57 h | 2.19 h | 3.14 h | 4.61 h | 6.62 h | 8.4 h | 13.3 h | 53.6 h |

    13.4 % have T14 > 6 h and 5.9 % have T14 > 8 h. These match the referee's R3 figures (90 % below 6.6 h, longest 53 h).
  - **Precedent.** The wotan paper (Hippke et al. 2019, AJ, doi:10.3847/1538-3881/ab3984), which established the biweight as the default, ranked detrenders by TLS recovery of real and injected planets. Per the fetched full text:
    - it accepted a detection when the TLS period matched within 1 % and was the strongest peak;
    - it **applied no SDE threshold**: "We have not applied a threshold, as we are not interested in absolute, but relative performances". It notes only that SDE = 9 gives a false-alarm probability of 0.01 % for white noise, which is the TLS convention of Hippke & Heller 2019 (corrected on referee-check);
    - it injected 0.5 R_Jup, b = 0 transits with P drawn from [1, 15] d into 316 TESS young-star FFI light curves (eleanor);
    - its main samples were real planets: 100 K2 candidates and the 100 lowest-S/N Kepler planets;
    - it recommended a window of about 3·T14.

    Mirroring these choices makes the UMI evaluation directly comparable to the evidence behind the biweight default. (Re-checked on referee-check by grepping the full ar5iv text directly, [_scratch/A_rc_wotan_ar5iv.txt](_scratch/A_rc_wotan_ar5iv.txt), rather than through a model summary. Check section numbers against the journal PDF, AJ 158, 143, before quoting.)
  - **Measured compute** (for estimates):
    - **TLS throughput on this 12-thread machine**, from result-file creation and last-write times (PowerShell `CreationTime`/`LastWriteTime`):

      | Stage (file) | Runs | Wall time | Throughput | Script default workers |
      |---|---|---|---|---|
      | S6 injection, biweight/welsch ([tls_detection_progress.json](../../benchmarks/results/tls_detection_progress.json)) | 1,950 | 54.1 min | **36.1 runs/min** | 6 |
      | Real planets ([tls_real_progress.json](../../benchmarks/results/tls_real_progress.json)) | 7,403 | 135.2 min | **54.7 runs/min** | 10 |
      | Top-N re-run | 2,796 | 50.9 min | 54.9 runs/min | 10 |

      The worker count actually used was not recorded, so the defaults are listed.
    - **astropy `BoxLeastSquares`** (measured here, single process, on one cached 14,614-point S6 light curve; 18,087 periods × 7 durations): 1.50 s. With `frequency_factor=3`: 0.51 s. Binned to 10 min: 0.69 / 0.20 s.
    - **wotan biweight:** about 0.23 s per star (the paper's figure; not re-measured).
    - **UMI on the GPU:** negligible.
- **Gap:**
  - There is no detection experiment in the paper.
  - The April experiment tests only one period (3 d), one duration (3 h), box shapes, depths of 1000 ppm or more (mostly readily detectable), and 200 unvetted stars without magnitude stratification.
  - Its harness is not like-for-like: UMI ran without gap segments (09-1) and lost the t[0] half-transit (09-2).
  - Its thresholds are not false-alarm-calibrated.
  - Nothing spans the faint end of the magnitude range with enough stars per bin.
  - There is no Kepler injection-detection arm at all.
- **Proposed action.** Two experiments, E1 and E2, plus an optional E3 bridge.

  **E1. New injection–recovery *detection* experiment (TESS core; Kepler arm optional).** New script `benchmarks/detection_injection_magnitude.py`, plus `benchmarks/_detection_common.py` for the shared helpers ([09 cross-file observations](../09-benchmarks-detection.md) already recommends this refactor).

  | Element | Specification |
  |---|---|
  | **Stars (TESS)** | S1 SPOC 2-min PDCSAP, local. Stratify by header `TESSMAG` into 8 bins [7,8) … [14,15). Draw **200 stars per bin** with a seeded RNG (seed recorded). Filters: dwarfs (`RADIUS` < 1.5 R☉ or `LOGG` ≥ 4.0); exclude TOI hosts (`toi_catalog.csv` `TIC ID`) and TESS EBs (`eb_catalog.csv` `tess_id`); ≥ 12,000 valid cadences after `(QUALITY & TESS_QUALITY_BITMASK) == 0`. Total 1,600 stars. Store tic, Tmag, Teff, logg, R★, M★, CDPP0.5/1/2 h, CROWDSAP and file for every star. Optional 9th bin [15,16) has only 111 dwarfs; the 118 figure is for T ≥ 15 (corrected on referee-check). After the TOI/EB exclusion, [7,8) has only 238 dwarfs, before the cadence filter, so 200 draws nearly exhaust it ([_scratch/A_rc_mags.out](_scratch/A_rc_mags.out)). *(Referee-check: also say what happens to T < 7, where there are 95 dwarfs.)* |
  | **Stars (Kepler arm)** | Q5 LC, local. 5 bins by `KEPMAG`: <12 (219 dwarfs, so take all dwarfs or relax to include subgiants), 12–13, 13–14, 14–15, 15–16. 200 stars per bin, 1,000 total. `SAP_QUALITY == 0`. Exclude KOI hosts (NEA TAP `cumulative`, pinned snapshot). |
  | **Injections per star** | **3 injections + 1 null.** Physical model with batman quadratic limb darkening (Kreidberg 2015, doi:10.1086/683602), multiplicative on the raw PDCSAP flux. |
  | Period | log-uniform in [1, 13] d for TESS (≥ 2 transits in about 27 d); [1, 30] d for Kepler Q5 (≥ 3 transits in about 89 d). Redraw the epoch until ≥ 2 (TESS) or ≥ 3 (Kepler) transits have ≥ 50 % valid coverage. |
  | Epoch | uniform in [t_start, t_start + P), recorded. This fixes the t[0] artefact of [09-2](../09-benchmarks-detection.md). |
  | Geometry → duration | b ~ U(0, 0.9). M★ from `LOGG` and `RADIUS` (M = gR²/G), so ρ★ is physical. a/R★ from Kepler's third law, and T14 follows from the geometry. This gives a realistic duration distribution (median ≈ 2–3 h on dwarfs) and avoids the fixed-a/R★ mismatch of [10-10](../10-benchmarks-stress-tiers.md). Record T14 from the model (`model < 1`). |
  | Depth (S/N-targeted) | Draw a target S/N_exp log-uniform in [4, 40]. Set the transit depth δ = S/N_exp · σ(T14)/√N_tr, where σ(T14) is the header CDPP interpolated in log–log between 0.5/1/2 h (TESS) or 3/6/12 h (Kepler). Solve for Rp/R★ so that the batman model's mean in-transit depth equals δ, and record k, δ, and Rp = k·R★ in R⊕. This puts about 55 % of injections in the 7.1–25 regime where differences can appear, while still spanning "readily detectable". |
  | Limb darkening | Claret (2017) TESS quadratic coefficients (A&A 600, A30, doi:10.1051/0004-6361/201629705) interpolated at the header Teff and logg with [M/H] = 0. Claret & Bloemen (2011) (A&A 529, A75, doi:10.1051/0004-6361/201116451) for Kepler. If the tables are not wired in, fall back to the constants already in the repo: (0.4, 0.2) for TESS and (0.6, 0.2) for Kepler ([tier1_stress_tests.py L40–41](../../benchmarks/tier1_stress_tests.py#L40-L41)). The detrender comparison is insensitive to this choice. |
  | Kepler integration time | `batman.TransitModel(..., supersample_factor=15, exp_time=0.02043)` (29.4-min LC; the omission is noted in [10-11](../10-benchmarks-stress-tiers.md)). |
  | **Methods (matched window)** | **UMI**: α = 2, c = 5, 5 iterations, `window_length_days=0.5`. **wotan biweight**: `flatten(method='biweight', window_length=0.5)`. Both use the **same gap definition**: UMI gets `segment_id` from `torchflat.gaps.detect_gaps(t, v, gap_threshold=0.25 d / cadence)` (fixes [09-1](../09-benchmarks-detection.md)); wotan gets `break_tolerance=0.25` and `edge_cutoff=0`. Welsch is optional (+50 % compute); it is included in the paper tables, but the referee names only wotan's default. |
  | Cadence set | **Primary analysis on a common cadence mask**: the union of each method's NaNs per light curve, applied to every method before the search. This removes UMI's 6-h global edges from the comparison. Secondary analysis on the native outputs, so the edge loss is reported as a property of the method. |
  | Normalisation | Divide each detrended light curve by its median before searching, as every April worker did. This removes UMI's baseline offset, which otherwise breaks TLS ([16-5](../16-docs-humi-and-specs.md)). State this in the paper (R17 cluster). |
  | **Search** | TLS (pinned; record `transitleastsquares.__version__`, 1.32 as installed), `period_min=0.5`, `period_max = baseline/2` (≈ 13.5 d for S1, ≈ 44 d for Q5), the same for every method and independent of the injected period (fixes [09-35](../09-benchmarks-detection.md)), `use_threads=1`. Store SDE, period, T0, duration, depth, snr and the top-5 peaks. |
  | **Detection criterion** | The top peak's SDE ≥ threshold **and** \|P − P_inj\|/P_inj < 1 % (as in the wotan paper) **and** the phase-folded \|ΔT0\| < 0.5·T14. Report aliases (P/2, 2P, P/3, 3P within 1 %) separately; they are not detections. |
  | **Thresholds** | **False-alarm-matched per method** from that method's own null runs on the same 1,600 stars: the threshold at null FAP = 1 % (16 exceedances) and 5 %. Also report fixed SDE 7 (continuity with April) and SDE 9 (the TLS white-noise FAP 0.01 % convention; the wotan paper applied no threshold, corrected on referee-check), and the full ROC (efficiency vs null FAP). Check whether the null FAP at each threshold varies with the Tmag bin, which is also an R17 deliverable. **Added on referee-check:** single rank-based FAP points are unstable. On S6 with 200 nulls the sign flips between FAP 1/2/3/5 %. Therefore: (a) pre-register the primary metric as the paired efficiency difference integrated over FAP 0.5–5 % (partial ROC), or at common thresholds with near-equal null FAP; (b) re-derive the thresholds inside each star-bootstrap resample, so the CI includes threshold noise; (c) add about 1,600 null-only stars, which costs 3,200 runs or ≈ 1.5 h. |
  | **Outputs** | One JSON row per (star, injection k, method): all injection parameters, S/N_exp, the TLS outputs, the detected flag, plus the per-star metadata and the git SHA, TLS/wotan/torch versions and seed ([17-21](../17-infra-config.md)). Resume by the natural key (star, k, method), not by an ordinal ([09-5](../09-benchmarks-detection.md)). Never overwrite a non-empty result with an empty one ([09-6](../09-benchmarks-detection.md)). Keep seeds, not raw arrays; the injections are regenerable. |
  | **Analysis** | (i) Detection efficiency with Wilson 95 % CIs vs Tmag bin, per method, at FAP 1 %, in two S/N_exp ranges (7.1–25 and all). (ii) Paired difference UMI − biweight per Tmag bin, with a star-cluster bootstrap CI and exact McNemar on the discordant pairs. (iii) Efficiency vs S/N_exp (log bins), with a logistic fit and S/N₅₀ per method with a bootstrap CI. (iv) Efficiency vs T14 (≤ 3, 3–6, > 6 h) and vs Rp. (v) Diagnostic decomposition: depth retention at the injected ephemeris, σ at T14 from null residuals, and their ratio per method (as in [_scratch/inj_decomp.py](_scratch/inj_decomp.py)). Report the per-bin tests with a Holm correction across the 8 bins. |
  | **Figures** | **Fig. D1**: efficiency vs Tmag (upper panel, both methods, Wilson bars) and paired difference vs Tmag (lower panel, bootstrap bars, zero line). **Fig. D2**: efficiency vs S/N_exp with logistic fits. **Fig. D3**: ROC curves. Optionally a table with, per bin: N, efficiency ± CI per method, discordant pairs, p. Draw at print size with ≥ 8 pt text (R16). New functions in [generate_figures.py](../../figures/generate_figures.py) modelled on `fig9_tls_detection` (L1358), which reads `tls_detection_merged.json`. |

  **Optional arms.** Each can also run in the BLS variant at about 1/10 of the cost.
  - **(a) Ablation, α = 1.** UMI with α = 1: upper-RMS scale only, symmetric weights. This separates the effect of the asymmetry from the effect of the scale estimator.
  - **(b) Efficiency-matched window.** UMI and biweight both at W = 1.0 d. The trend variance ∝ 1/(W·ARE) predicts that UMI at about 0.95 d matches biweight's trend noise at 0.5 d. Arm (b) tests whether UMI can match or beat the biweight when the window compensates.
  - **(c) Duration arm, which also serves R3.** 400 stars (50 per bin) with T14 forced to {1, 3, 6, 9, 12} h by solving a/R★ at b = 0.3, S/N_exp = 12. Two windows: 0.5 d, and 3·T14 for both methods.

  **Reuse map** (file:function → what changes):
  - **Loader:** [tls_detection_comparison.py:load_stars L62–79](../../benchmarks/tls_detection_comparison.py#L62-L79). Parameterise `DATA_DIR`, read the header keywords, apply the stratified seeded selection from [_scratch/s1_census.py](_scratch/s1_census.py), use `torchflat._utils.TESS_QUALITY_BITMASK`, and raise if too few stars load (09-6).
  - **Kepler loader:** [validate_kepler_quarters.py:load_quarter_stars L31–48](../../benchmarks/validate_kepler_quarters.py#L31-L48) and [tier1_stress_tests.py:load_kepler L65–86](../../benchmarks/tier1_stress_tests.py#L65-L86). Add the KEPMAG/CDPP headers and filter by the Q5 filename stamp.
  - **Injection:** [ld_injection_depth.py:inject_ld_transit L61–107](../../benchmarks/ld_injection_depth.py#L61-L107). Keep the batman call. Replace the fixed a/R★ = 15 and approximate b-solver with the ρ★-derived a/R★ and a drawn b, and add a random epoch and Kepler supersampling. Do *not* reuse [tier1_stress_tests.py:inject_transit L88–116](../../benchmarks/tier1_stress_tests.py#L88-L116) (10-10).
  - **Detrenders:** [tls_detection_comparison.py:detrend_umi L109–119](../../benchmarks/tls_detection_comparison.py#L109-L119). Replace `segment_id = 0` with `detect_gaps`, add `asymmetry`/`window` arguments, and batch all stars in one `[B, L]` call. [tls_detection_comparison.py:detrend_wotan L135–138](../../benchmarks/tls_detection_comparison.py#L135-L138): make `break_tolerance` and `edge_cutoff` explicit. `_wotan_worker` L156–172 and `stage1_detrend` L175–271 can be reused, but drop the cleanup that deletes the raw injections, or regenerate them from seeds.
  - **Search:** [tls_detection_comparison.py:tls_worker L277–324](../../benchmarks/tls_detection_comparison.py#L277-L324). Keep the median normalisation; add the fixed period range, the T0/duration/snr/top-peak outputs and the epoch match. `stage2_tls` L354–390: resume by natural key; write per-method files, never a partial canonical file (09-3).
  - **Statistics:** [_scratch/common.py](_scratch/common.py) (`wilson`, `mcnemar_exact`), the FAR-matching block in [_scratch/inj_detection.py](_scratch/inj_detection.py) (section E), [_scratch/inj_curve.py](_scratch/inj_curve.py) (logistic S/N₅₀ with star bootstrap) and [_scratch/paired_ci.py](_scratch/paired_ci.py) (cluster bootstrap).
  - **BLS fallback:** astropy `BoxLeastSquares(t, f, dy)` with `objective='snr'`, durations {1, 1.5, 2, 3, 4, 6, 8, 12} h, `autoperiod(minimum_period=0.6, maximum_period=baseline/2, frequency_factor=1)`, dy = 1.4826·MAD. See [_scratch/bls_timing.py](_scratch/bls_timing.py).

  **Compute estimate** (measured rates: TLS 36 runs/min conservative, 55 runs/min optimistic; BLS 1.5 s per run per core):

  | Arm | TLS runs | Wall time at 36–55 runs/min | BLS variant, 10 workers |
  |---|---|---|---|
  | E1 TESS core: 1,600 stars × (3 inj + 1 null) × 2 methods | 12,800 | **≈ 5.9 h** at 36 runs/min (corrected on referee-check: the 55 runs/min rate comes from mostly Kepler-LC runs of 1.5–4.4k points and does not transfer to 18k-point S1 light curves; confirm with a pilot) | ≈ 32 min unbinned, ≈ 10 min binned |
  | E1 Kepler arm: 1,000 × 4 × 2 | 8,000 | 3.7 h at 36 runs/min, 2.4 h at 55; the per-run cost on an 89-d, 4,400-point light curve was not measured, so allow ×2 (up to ≈ 7.4 h) | ≈ 15 min |
  | Ablation (a) or (b), per arm: 1,600 × 4 × 1–2 methods | 6,400–12,800 | 1.9–5.9 h | ≈ 15–30 min |
  | Duration arm (c): 400 × 5 × 2 windows × 2 methods + nulls | ≈ 9,600 | 2.9–4.4 h | ≈ 25 min |
  | Detrending | — | wotan: 12,800 LCs × 0.23 s / 10 workers ≈ 5 min; UMI on GPU: seconds (the CPU fallback also works, because the harness passes only valid cadences, avoiding [01-19](../01-core-pipeline.md)) | — |

  Core TESS plus Kepler is **about 8–13 h unattended** (corrected on referee-check from 6–10 h: 5.9 h plus 2.4–7.4 h). Everything with ablations is about 15–25 h. Human effort: about 1 day to write and test the harness, and 0.5–1 day for analysis and figures.

  **Statistical power** (core TESS, from the April discordance rate):
  - About 13 % of injections in the 7.1–25 regime were discordant (21/160). With about 2,600 transition-regime pairs, expect about 340 discordant pairs.
  - The 95 % CI half-width on the paired efficiency difference is then about ±1.4 pp in the transition regime (±0.75 pp over all 4,800 injections).
  - Per Tmag bin it is about ±4 pp (about 330 transition pairs, about 43 discordant).
  - The April-sized effect (−6.9 pp in the transition regime) would therefore be detected at high significance overall. A null result would bound any detection gain to under about 1.5 pp.
  - *(Added on referee-check.)* The half-widths above were re-checked (√(0.13/2640) → ±1.37 pp; √(0.072/4800) → ±0.76 pp; per bin ±3.9 pp). They ignore two things: the uncertainty in FAP-matched thresholds, which the stored S6 ROC shows can dominate, and the clustering of 3 injections per star. Treat them as lower bounds.

  **E2. Real-planet blind search re-run from cache** (cheap; strongly recommended). Re-detrend the 724 cached raw light curves (`tls_real/cache/flux_*.npy`, `time_*.npy`) with UMI and biweight using the fixed harness: matched gap segmentation and a fixed search range 0.5 d → baseline/2. Score per light curve as "any listed planet recovered" (fixes 09-33). Use thresholds of SDE ≥ 9 and the E1 null-matched ones, and join magnitudes from [_scratch/real_mag_map.json](_scratch/real_mag_map.json). Cost: 1,448 TLS runs ≈ 30–40 min. This gives the paper a real-data detection check on 82 TESS and 642 Kepler planets across Tmag 5–15 and Kp 8–17.

  **E3 (optional bridge).** Re-download the original 200 S6 files (≈ 0.4 GB from MAST; TIC list in [_scratch/inj_tics.txt](_scratch/inj_tics.txt)) and re-run the April configuration changing only 09-1 (segments) and 09-2 (random epoch). About 2,000 runs, ≈ 40–55 min. This quantifies how much of the April deficit was harness artefact and how much comes from the estimator.

  **Draft LaTeX skeleton for the new subsection** (place after §3.3, [L420](../../overleaf/v2/preprint.tex#L420)):

  ```latex
  \subsection{Transit Detection: Injection--Recovery Across Magnitude}
  \label{sec:detection}
  Depth preservation does not by itself imply better detection: a detrender
  that retains more of the transit depth but leaves more correlated noise on
  the transit timescale can lower the search statistic. We therefore
  measured detection efficiency directly. We selected [1,600] dwarf stars
  ($R_\star<1.5\,R_\odot$) from the TESS sector~1 SPOC 2-minute PDCSAP light
  curves \citep{jenkinsSPOC2016}, 200 in each 1-mag bin of $T$ from 7 to 15,
  excluding known TOI hosts and eclipsing binaries. Into each we injected three
  limb-darkened transits \citep{kreidberg2015} with periods log-uniform in
  1--13~d, impact parameters uniform in 0--0.9, durations set by the stellar
  density, and depths chosen to give an expected signal-to-noise ratio
  log-uniform between 4 and 40, and we kept one uninjected copy as a null.
  Each light curve was detrended with UMI ($\alpha=2$) and with the
  \texttt{wotan} biweight, both with a 0.5-d window and identical gap handling,
  evaluated on a common set of cadences, and searched with TLS
  \citep{hippke2019tls} over 0.5~d to half the baseline. A signal counts as
  recovered if the highest peak exceeds the method's own SDE threshold for a
  [1\%] false-alarm probability, measured on its null light curves, and its
  period (within 1\%) and epoch match the injection
  \citep[following][]{hippke2019}.
  [RESULTS: Figure~\ref{fig:det_mag} shows efficiency versus $T$; Figure~\ref{fig:det_snr}
  versus expected S/N. For S/N $\gtrsim 25$ both methods recover
  $\approx$100\%. In the threshold regime ($7\lesssim$ S/N $<25$) the paired
  difference UMI$-$biweight is $X$ [$\pm$CI] percentage points ($p=\dots$);
  S/N$_{50}$ is $A$ for UMI and $B$ for the biweight.] [MECHANISM sentence: UMI
  retains a median $R$\% more of the injected depth but leaves $Q$\% more
  residual noise on 3-h timescales, consistent with its lower statistical
  efficiency (Section~2.4).] [Same test on 724 known-planet light curves:
  \dots]
  ```

  *(Added on referee-check.)*
  - The "(Section~2.4)" pointer only works if L213–215 is corrected to the true ARE (0.44 at α = 2 vs 0.84 symmetric). §2.4 is "Theoretical Properties", and it currently says ≈ 95 % with 1 % loss (R1 table #16).
  - Because the light curves are SPOC PDCSAP, the new subsection should also cite the PDC papers the referee lists in R10b (Smith et al. 2012; Stumpe et al. 2012, 2014), not only `jenkinsSPOC2016`.
  - State that injections are made post-PDC, so PDC's own effect on transits is not tested. Both methods see identical inputs, so the comparison is unaffected.

  Every citation key above except `jenkinsSPOC2016` (supplied by the referee) and the existing `hippke2019` / `hippke2019tls` is new. Verified BibTeX from Crossref for `kreidberg2015`, `claret2017`, `claret2011` and `christiansen2020` is in the Evidence appendix. For the G2 citations (Kunimoto, Roth, Hadjigeorghiou) see the cluster that owns the general remarks. Only Kunimoto et al. 2022 was verified here.

- **Proposed stance for the response letter:** Agree-and-extend. We agree with the referee's reasoning and tested it directly with an injection–recovery detection experiment spanning T ≈ 7–15 (and Kp ≈ 11–16), using false-alarm-matched thresholds from null light curves. [Outcome sentence from the table below.] We also report the mechanism: UMI's depth gain at threshold S/N is small, while its lower statistical efficiency adds correlated noise on the transit timescale. This is why the depth advantage does not translate into detection. *(Referee-check: keep the last two sentences only if E1's decomposition (v) reproduces the ≈ 10 % σ_3h excess and a ≤ 2 % retention gain at threshold. Otherwise write "consistent with". Note too that on the stored S6 data UMI has the higher SDE for deep transits, +0.71 median at 10,000 ppm, and ties at low FAP, so the mechanism is S/N-regime dependent.)*

  **Outcome-dependent framing.** Decide the wording only after the run; draft all three now.

  | Outcome of E1/E2 (paired CI at FAP 1 %) | Paper wording (abstract, §3.x, conclusion) | Response letter (R1/R2) | Positioning |
  |---|---|---|---|
  | **A. Neutral**: CI includes 0 and lies within about ±2 pp overall and in every bin (plausible after the harness fixes) | "At a matched false-alarm rate, UMI and the biweight give statistically indistinguishable detection efficiencies across $T=7$–15 (difference $X\pm Y$ pp); the depth gain does not change detectability, as the referee anticipated." | "Confirmed: no significant change in detectability; UMI's benefits are depth fidelity and throughput." | UMI = the fast GPU detrender with better depth fidelity. It can be used for survey-scale first passes (G2: Faint Star Search, T16, RAVEN scale) without a detectable detection penalty (Δ ≥ −X pp at 95 %; corrected on referee-check from "without a detection penalty"). Depth fidelity matters for S/N-based triage, folded-light-curve inputs to vetters/classifiers (Astronet, ExoMiner) and first-pass radii. Final parameters should come from a limb-darkened fit done jointly with detrending (G1). |
  | **B. UMI slightly worse**: CI below 0, most likely given the April data (−1.9 pp pooled; Kepler −3.3 pp) | "In a blind search UMI ($\alpha=2$) recovers $X$ pp fewer threshold-level transits than the biweight, consistent with its lower statistical efficiency, which increases residual noise on transit timescales by $\approx$10\% (corrected on referee-check from "because"; write "because" only if ablation (a) shows α = 1 closes the gap). [If ablation (a) or (b) recovers parity:] With $\alpha=1$ [or a 1-d window] UMI matches the biweight's detection efficiency while retaining the GPU speed-up; we therefore recommend $\alpha=1$ for blind searches and $\alpha=2$ for depth measurement of detected candidates." | "The experiment shows the referee's concern was well founded, and slightly stronger: at threshold S/N the asymmetric weighting costs ~X pp of efficiency. We now state this limitation, explain its origin, and give use-case-specific settings." | UMI α = 2 is repositioned as a depth-measurement and characterization detrender, and a symmetric UMI (α = 1) as a search detrender with GPU throughput. Table 4 gets separate rows for search and depth measurement (decision D4). |
  | **C. UMI better in some regime**: CI above 0 in some bins | Report only the regime and size with CIs: "UMI recovers $X$ pp more transits at $T=a$–$b$ and S/N $c$–$d$; elsewhere the methods are indistinguishable." Keep "potential" for other surveys and cadences. | "We find a modest, regime-limited gain (…); we do not generalise it beyond the tested data." | Same as A, plus the regime-limited gain. |

- **Effort:**
  - **L** (1–3 days) for E1 TESS core + E2: harness about 1 day, compute about 5–7 h unattended, analysis, figures and text about 1 day.
  - **XL** (more than 3 days) with the Kepler arm, ablations (a)/(b), the duration arm (c) and E3. Compute for those is about 15–25 h unattended.
  - BLS-only fallback: M (half a day), including about 1 h of compute.
- **Risks / decision points for the author:**
  - **D1 (run it).** A text-only reply ("detection is future work") would not meet R2, which asks for the experiment explicitly. E2 alone (under 1 h of compute, cached data) is the minimum credible response. It has no magnitude-controlled injections, though, so E1 is still needed. *(Referee-check: E2 alone would not satisfy R2 as written, which asks for injection **and** detection-recovery experiments across the magnitude range. Treat E1 as required, not optional.)*
  - **Expected result is not favourable.** Every stored blind search puts UMI at or below the biweight, and the noise mechanism is intrinsic to α = 2 at W = 0.5 d. Harness fixes will narrow the gap by about 4 % in S/N (the t[0] edge loss) and possibly more (gap segments). They are unlikely to reverse it. Prepare framing B, and decide D4 (ablations and use-case settings) before running, so that the arms are in the same run. *(Referee-check: the S6 ROC shows a tie at ≤ 3.5 % null FAP and a deficit of about 2 pp only at looser thresholds. Outcome A is therefore about as likely as B at the proposed FAP-1 % operating point. Draft both with equal care.)*
  - **D2 (sector).** S1 is local, and its census and header magnitudes are ready. S6 matches the paper's depth tables and the April experiment but must be re-downloaded (about 2 MB per star, about 3.2 GB for 1,600 stars). Recommended: S1 for E1, plus the small E3 re-download for continuity. Note in the paper that the detection experiment uses a different sector from the depth tables.
  - **D3 (April results).** They include UMI and may be reused. They also carry known harness flaws (09-1, 09-2, 09-4, 09-33, 09-35). Recommended: supersede them with E1/E2 and say so in the response letter. Do not cite the known-ephemeris "MES" win as detection evidence.
  - **D5 (Kepler arm).** R2 says "a transit survey"; TESS alone answers it. The paper's strongest depth claim is Kepler (14.6 → 4.2 %), however, and the April Kepler blind search is where UMI is significantly worse (p = 5×10⁻⁴). Running E2 covers Kepler cheaply. The Q5 injection arm is optional.
  - **D6 (statistic).** TLS gives continuity with the April runs and the wotan paper; BLS is about 10× cheaper. Recommended: TLS primary, BLS for the ablation arms. The two must not be mixed within one comparison.
  - **Environment hazards** ([17](../17-infra-config.md)):
    - The paper numbers came from a Celix ROCm venv. `.venv312` is CPU-only torch 2.4.1.
    - Before the run, check that the UMI kernel and the fallback give identical outputs on 10 stars, and pin torch, wotan, TLS and batman.
    - Record provenance (git SHA, versions, seed) in every JSON.
    - `batman` is imported but undeclared in the package ([17-8](../17-infra-config.md)), so add it to the benchmark extras.
  - **Null contamination.** Even after excluding TOIs and EBs, some nulls contain real signals (rotation, unknown EBs). They inflate both methods' thresholds equally, but report the excluded counts and the per-bin null FAP.
  - **Multiplicity.** With 8 bins × 2 FAP levels, use Holm-adjusted p-values for per-bin claims and base the headline on the pooled transition-regime difference.

---

## Evidence appendix

All computations ran from `D:\TorchFlat\audit\referee\_scratch` with `D:/TorchFlat/.venv312/Scripts/python.exe <script>` (numpy 2.4.3, scipy 1.17.1, astropy 7.2.0) on 2026-09-23, CPU only. Each run took under 1 minute. Inputs were read only.

### A1. S6 TLS injection experiment: rates, paired tests, nulls, FAR matching ([_scratch/inj_detection.py](_scratch/inj_detection.py))

Source: [tls_detection_merged.json](../../benchmarks/results/tls_detection_merged.json) (4,000 rows, 0 errors; 200 stars; P = 3 d; T = 3 h; box; TLS 0.5–20 d; detected = SDE ≥ 7 and \|ΔP\|/P < 1 %).

| Method | 1000 ppm | 3000 ppm | 5000 ppm | 10,000 ppm | Null SDE mean ± sd (median, p95) | Null FAR at SDE ≥ 7 |
|---|---|---|---|---|---|---|
| UMI | 122 = 61.0 % [54.1, 67.5] | 151 = 75.5 % [69.1, 80.9] | 167 = 83.5 % [77.7, 88.0] | 181 = 90.5 % [85.6, 93.8] | 6.15 ± 2.16 (5.63, 10.59) | 35 = 17.5 % [12.9, 23.4] |
| biweight | 128 = 64.0 % [57.1, 70.3] | 154 = 77.0 % [70.7, 82.3] | 169 = 84.5 % [78.8, 88.9] | 185 = 92.5 % [88.0, 95.4] | 6.35 ± 2.28 (5.81, 9.99) | 48 = 24.0 % [18.6, 30.4] |
| welsch | 124 = 62.0 % | 152 = 76.0 % | 166 = 83.0 % | 185 = 92.5 % | 6.39 ± 2.75 (5.66, 9.88) | 43 = 21.5 % |

- **Paired exact McNemar, UMI vs biweight** (both / only-UMI / only-BW / neither):

  | Depth | Both | Only UMI | Only BW | Neither | p |
  |---|---|---|---|---|---|
  | 1000 ppm | 119 | 3 | 9 | 69 | 0.146 |
  | 3000 ppm | 151 | 0 | 3 | 46 | 0.250 |
  | 5000 ppm | 165 | 2 | 4 | 29 | 0.688 |
  | 10,000 ppm | 181 | 0 | 4 | 15 | 0.125 |

- **UMI vs welsch:** discordant pairs 5/7, 0/1, 4/3 and 0/4; all p ≥ 0.125.
- **Paired SDE, UMI − biweight** (median; stars where UMI is higher; Wilcoxon p):

  | Depth | Median ΔSDE | UMI higher on | Wilcoxon p |
  |---|---|---|---|
  | 1000 ppm | −0.37 | 59/200 | 3×10⁻⁸ |
  | 3000 ppm | −0.29 | 67/200 | 2.8×10⁻⁶ |
  | 5000 ppm | +0.11 | 108/200 | 0.05 |
  | 10,000 ppm | +0.71 | 135/200 | 10⁻¹² |

- **Paired null runs:**
  - SDE: median ΔSDE −0.16 (Wilcoxon p = 0.019).
  - False alarms: only-UMI 8, only-BW 21 (p = 0.024).
- **FAR-matched thresholds.** Each method's threshold is its null SDE at rank k + 1 (strict >):

  | Null FAR | Threshold UMI / BW | Detected UMI | Detected BW | 1000 ppm discordant (p) |
  |---|---|---|---|---|
  | 5 % | 10.58 / 9.96 | 109/142/157/177 | 117/147/161/181 | 1 / 9 (0.021) |
  | 10 % | 8.14 / 8.42 | 118/150/164/180 | 123/153/167/184 | 1 / 6 (0.125) |
  | 20 % | 6.77 / 7.15 | 123/151/168/181 | 126/154/168/185 | 3 / 6 (0.51) |
  | 1 % *(added on referee-check)* | 16.13 / 16.64 | 2/53/96/132 | 0/47/89/130 | 2 / 0 (0.5); pooled 19 / 2 (UMI better) |
  | 2 % *(added on referee-check)* | 12.36 / 14.86 | 90/140/151/171 | 21/102/128/146 | pooled 157 / 2: an artefact of BW's sparse null tail |
  | 3 % *(added on referee-check)* | 11.26 / 12.21 | 101/141/155/176 | 100/142/155/178 | pooled 7 / 9 (0.80) |
  | common SDE ≥ 9 *(added on referee-check)* | 9 / 9 (null FA 18 / 19) | 115/146/162/179 | 118/153/164/183 | pooled 3 / 19 (9×10⁻⁴); Δ −2.0 pp [−3.4, −0.9] |

  *Referee-check:* all rows above were reproduced independently ([_scratch/A_rc_verify_inj.out](_scratch/A_rc_verify_inj.out), [_scratch/A_rc_thresholds.out](_scratch/A_rc_thresholds.out)). The rank-based rows are unstable because each threshold sits on the 3rd–11th highest of only 200 nulls. The common-threshold ROC ([_scratch/A_rc_roc.out](_scratch/A_rc_roc.out)) is the robust summary: at matched null false-alarm counts of 5 and 7, UMI and BW detect 559 / 559 and 581 / 583 of 800.

- **Pooled over the 4 depths** ([_scratch/paired_ci.py](_scratch/paired_ci.py)):
  - Discordant pairs: only-UMI 5, only-BW 20.
  - Star-bootstrap (5,000 resamples) Δ = −1.88 pp [−3.38, −0.50]. (Referee-check: an independent bootstrap with a different seed gave an upper bound of −0.62. The bound moves by about ±0.1 pp with the seed.)
  - Per-star sign test: 5 vs 17, p = 0.017.
  - Per-depth bootstrap Δ: −3.0 [−6.5, 0.0], −1.5 [−3.5, 0.0], −1.0 [−3.5, +1.5] and −2.0 [−4.0, −0.5] pp.
- **By Tmag bin.** TIC v8 via MAST ([_scratch/mast_tic.py](_scratch/mast_tic.py) → [_scratch/inj_tics_tmag.csv](_scratch/inj_tics_tmag.csv)). Detections UMI/BW at 1000 / 3000 / 5000 / 10,000 ppm, and null false alarms:

  | Tmag bin | n | 1000 ppm | 3000 ppm | 5000 ppm | 10,000 ppm | Null FA |
  |---|---|---|---|---|---|---|
  | < 8 | 32 | 23/25 | 25/25 | 26/27 | 29/29 | 12/11 |
  | 8–9 | 45 | 34/35 | 37/39 | 42/42 | 44/45 | 7/14 |
  | 9–10 | 45 | 35/36 | 39/39 | 39/39 | 41/42 | 10/13 |
  | 10–11 | 29 | 23/24 | 27/28 | 28/29 | 28/29 | 4/6 |
  | ≥ 11 | 49 | 7/8 | 23/23 | 32/32 | 39/40 | 2/4 |

### A2. Decomposition and S/N curve from cached arrays ([_scratch/inj_decomp.py](_scratch/inj_decomp.py), [_scratch/inj_curve.py](_scratch/inj_curve.py), [_scratch/inj_depth_vs_mag.py](_scratch/inj_depth_vs_mag.py))

Inputs: `tls_detection/cache/{time,null_*,inj_*}_*.npy`. The in-transit mask reproduces `inject_box_transit` (epoch t[0]). σ_3h is 1.4826·MAD of contiguous 90-cadence bin means over out-of-transit null cadences, with ≥ 60 finite cadences per bin.

| Depth | Retention UMI / BW / welsch (median) | Median per-star \|error\| UMI / BW / welsch | 3-h S/N UMI / BW (median) | S/N ratio, 3-h σ | S/N ratio, white σ |
|---|---|---|---|---|---|
| 1000 ppm | 0.865 / 0.801 / 0.820 | 15.5 / 21.7 / 19.5 % | 10.8 / 11.5 | 0.906 | 1.019 |
| 3000 ppm | 0.964 / 0.887 / 0.961 | 5.1 / 11.9 / 5.5 % | 35.5 / 36.7 | 0.897 | 0.987 |
| 5000 ppm | 0.980 / 0.963 / 0.988 | 2.6 / 4.5 / 2.2 % | 63.2 / 66.8 | 0.878 | 0.959 |
| 10,000 ppm | 0.990 / 0.995 / 0.996 | 1.2 / 1.0 / 0.9 % | 128.8 / 141.0 | 0.876 | 0.958 |

- **Noise ratios:**
  - Per-cadence σ ratio (UMI/BW): median 1.001.
  - σ_3h ratio: 1.111; UMI higher on 173/200.
  - Median NaN cadences: UMI 360, others 0.
- **Noise and error by Tmag at 1000 ppm** (bins <8, 8–9, 9–10, 10–11, ≥11):

  | Tmag bin | σ_3h ratio | Depth error UMI / BW |
  |---|---|---|
  | < 8 | 1.097 | 5.9 / 10.6 % |
  | 8–9 | 1.097 | 8.5 / 20.0 % |
  | 9–10 | 1.106 | 15.3 / 20.9 % |
  | 10–11 | 1.160 | 18.4 / 23.1 % |
  | ≥ 11 | 1.137 | 51.7 / 49.0 % |

- **Logistic fit** (plateau × logistic in log₁₀ S/N_exp; 200 star-bootstrap resamples):

  | Method | S/N₅₀ [95 %] | Plateau |
  |---|---|---|
  | UMI | 9.43 [8.41, 10.24] | 0.995 |
  | biweight | 8.61 [7.99, 9.32] | 1.000 |
  | welsch | 9.23 [8.45, 10.00] | 1.000 |

- **Share of injections at S/N_exp ≥ 15 and ≥ 10:** 71 % and 78 %.
- **Variance-addition estimate:**
  - TESS: √[(1/90 + 1/(361·0.44)) / (1/90 + 1/(361·0.84))] = 1.099.
  - Kepler LC (6-cadence bins, W = 25): √[(1/6 + 1/(25·0.44)) / (1/6 + 1/(25·0.84))] = 1.096.
  - The ARE values are taken from [07-20](../07-figures-and-results.md).

### A3. Real planets: paired blind TLS, magnitudes, groups, thresholds ([_scratch/real_mags.py](_scratch/real_mags.py), [_scratch/real_detection.py](_scratch/real_detection.py), [_scratch/real_noise.py](_scratch/real_noise.py), [_scratch/real_thresholds.py](_scratch/real_thresholds.py))

- **Magnitude join:**
  - TESS: `TESS Mag` from Celix `data/catalogs/toi_catalog.csv`, first value per TIC; 82/82 matched.
  - Kepler: `KEPMAG` from the primary header of any `data/kepler/kplr{KIC}*.fits`; 642/642 matched.
- **Per planet row:**
  - TESS: 70/82 vs 71/82 (0/1).
  - Kepler: 184/867 vs 205/867 (7/28, p = 5.1×10⁻⁴).
  - All: 254 vs 276 (7/29).
- **Per light curve (any planet):**
  - Kepler: 184/642 vs 205/642 (6/27, p < 10⁻³); Δ −3.27 pp [−5.14, −1.56].
  - TESS: Δ −1.22 pp [−3.66, 0].
- **Kepler per LC by Kp bin** (UMI/BW; discordant):

  | Kp bin | n | UMI / BW | Discordant (p) |
  |---|---|---|---|
  | < 12 | 45 | 20/21 | 1/2 |
  | 12–13 | 58 | 10/15 | 0/5 (0.06) |
  | 13–14 | 131 | 34/39 | 2/7 |
  | 14–15 | 189 | 58/62 | 2/6 |
  | 15–16 | 217 | 62/68 | 1/7 (0.07) |

- **TESS per Tmag bin:** discordant pairs 0/0 in every bin except 11–12 (0/1).
- **By data group**, with σ ratios from the cached detrended arrays (3-h bins; per-cadence ratio 0.997–1.003):

  | Group | n | TLS detections UMI / BW | Discordant (p) | σ_3h ratio | UMI higher on |
  |---|---|---|---|---|---|
  | TESS | 82 | 70/71 | 0/1 | 1.108 | 69 |
  | Kepler Q17 | 426 | 79/94 | 4/19 (0.003) | 1.124 | 400 |
  | Kepler Q5/Q9 | 196 | 91/97 | 2/8 (0.11) | 1.110 | 194 |
  | Kepler SC | 20 | 14/14 | 0/0 | 1.083 | 19 |

- **Kepler threshold sensitivity** (867 rows):

  | Threshold | UMI / BW | Discordant | p |
  |---|---|---|---|
  | SDE ≥ 8 | 179/192 | 11/24 | 0.041 |
  | SDE ≥ 9 | 173/180 | 14/21 | 0.31 |
  | S6-null 10 % FAR thresholds | 178/188 | 12/22 | 0.12 |
  | S6-null 5 % FAR thresholds | 153/165 | 8/20 | 0.036 |

  The null thresholds come from different stars and are indicative only.
- **Kepler by expected white S/N** (catalogue depth × √n_in / biweight σ, for the 572 rows present in `mes_analysis.json`):

  | Expected S/N | n | UMI / BW |
  |---|---|---|
  | < 7.1 | 293 | 2/7 |
  | 7.1–15 | 151 | 51/55 |
  | 15–30 | 54 | 31/34 |
  | 30–60 | 30 | 17/19 |
  | ≥ 60 | 44 | 37/37 |

- **Top-1 peak** ([real_planet_tls_topn.json](../../benchmarks/results/real_planet_tls_topn.json)): 208 vs 223 (3/18, p = 0.001). **iTLS:** 217 vs 236 (4/23).
- **Known-ephemeris MES** (651 common): 242 vs 222 (30/10, p = 0.002). Median MES 5.08 vs 4.63; UMI higher on 403/651; median σ ratio 0.998.

### A4. Other stored files that include UMI (summaries only)

All of these use a known-ephemeris white-noise box S/N ≥ 7.1 and are **not** detection tests.

| File | Configuration | UMI / BW / welsch detections |
|---|---|---|
| [multi_sector_tess.json](../../benchmarks/results/multi_sector_tess.json) (200) | P 20/30/50 d × 0.3 %/1.0 % | 187/185/185, 197/198/198, 182/181/181, 196/194/194, 187/182/182, 197/196/195 |
| [crowded_field_blending.json](../../benchmarks/results/crowded_field_blending.json) (191) | c = 0 / 0.3 / 1 / 3 | 189/188/188, 188/187/188, 187/187/187, 182/180/178 |
| [tier1_long_period.json](../../benchmarks/results/tier1_long_period.json) | P5 / P10 / P15 d | 128/127/127, 189/191/190, 191/192/192 |
| [tier2_flare.json](../../benchmarks/results/tier2_flare.json) | none / 5 / 20 / 50 flares | 158/157/153, 156/158/156, 154/156/157, 157/157/155 |
| [tier2_cosmic.json](../../benchmarks/results/tier2_cosmic.json) | none / 10 / 50 / 200 spikes | 159/157/158, 158/157/154, 157/155/154, 155/155/153 |

The Tier 1/2 files also have the duration/window mismatch ([10-10](../10-benchmarks-stress-tiers.md)). [tier3_cbv_kepler.json](../../benchmarks/results/tier3_cbv_kepler.json) raw TLS: UMI 35, BW 39, welsch 36 of 199.

### A5. Sample magnitudes and local archive census

- **Magnitude queries:**
  - [_scratch/mast_tic.py](_scratch/mast_tic.py) posts `Mast.Catalogs.Filtered.Tic` (columns ID, Tmag, Teff, rad, contratio) to `https://mast.stsci.edu/api/v0/invoke`. It returned 200/200 for [_scratch/inj_tics.txt](_scratch/inj_tics.txt) and 1000/1000 for [_scratch/ld1000_tics.txt](_scratch/ld1000_tics.txt), all TIC version 20190415.
  - The 1000-star list comes from `fig1_ld_injection.json`, whose loader ([ld_injection_depth.py:load_stars L41–56](../../benchmarks/ld_injection_depth.py#L41-L56)) uses the same "first n sorted S6 files" rule as `bench_all_methods.py` L26–38 and `bootstrap_ci.py` L23–35. It contains all 200 injection stars.
- **Kepler Q5, first 1000 sorted files:** [_scratch/kep_q5_mags.py](_scratch/kep_q5_mags.py). Median `CDPP3_0` is 165 ppm.
- **S1 census:** [_scratch/s1_census.py](_scratch/s1_census.py) → [_scratch/s1_census.csv](_scratch/s1_census.csv) (15,889 rows: tic, tmag, teff, radius, cdpp1h, cdpp2h, crowdsap, file). Tmag 1.94–17.9, median 9.82.

  | Tmag bin | n | R★ < 1.5 | Median CDPP1h (ppm) |
  |---|---|---|---|
  | < 7 | 879 | 95 | 56 |
  | 7–8 | 806 | 245 | 85 |
  | 8–9 | 3161 | 786 | 129 |
  | 9–10 | 3856 | 2423 | 186 |
  | 10–11 | 3659 | 3030 | 291 |
  | 11–12 | 1590 | 1333 | 491 |
  | 12–13 | 747 | 655 | 1110 |
  | 13–14 | 689 | 624 | 2192 |
  | 14–15 | 298 | 254 | 4276 |
  | ≥ 15 | 204 | 118 | 12,713 |

  Cross-match: 193 TOI hosts and 299 TESS-EB-catalog stars among the S1 files.
- **Q5 census:** [_scratch/q5_census.py](_scratch/q5_census.py) → [_scratch/q5_census.csv](_scratch/q5_census.csv) (13,673 rows). Kp median 14.62.

  | Kp bin | n | R★ < 1.5 | Median CDPP3h (ppm) |
  |---|---|---|---|
  | < 11 | 366 | 57 | 51 |
  | 11–12 | 643 | 162 | 58 |
  | 12–13 | 1313 | 604 | 57 |
  | 13–14 | 2976 | 1875 | 81 |
  | 14–15 | 3116 | 3052 | 127 |
  | 15–16 | 5190 | 5178 | 222 |
  | ≥ 16 | 69 | 55 | 422 |

### A6. Timings and external facts

- **TLS throughput.** PowerShell `Get-ChildItem … | Select Name, CreationTime, LastWriteTime` on `benchmarks/results`:

  | Progress file | Created | Last write | Runs counted | Save interval (script line) |
  |---|---|---|---|---|
  | `tls_detection_progress.json` | 2026-04-21 20:25:28 | 21:19:32 | 1,950 after the first save | every 50 |
  | `tls_real_progress.json` | 14:15:55 | 16:31:09 | 7,592 − 189 | `save_every = max(100, n//40)`, [real_planet_tls_recovery.py:L383](../../benchmarks/real_planet_tls_recovery.py#L383) |
  | `tls_topn_progress.json` | 17:07:58 | 17:58:50 | 2,896 − 100 | [tls_topn_rerun.py:L188](../../benchmarks/tls_topn_rerun.py#L188) |

  The iTLS run made 4,021 TLS calls in 71 min.
- **BLS:** [_scratch/bls_timing.py](_scratch/bls_timing.py), one cached S6 light curve, recovered P = 3.004 d with SNR 29.7.
- **Transit durations:** `curl "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,pl_trandur,pl_orbper,disc_facility,sy_tmag+from+pscomppars+where+tran_flag=1+and+pl_trandur+is+not+null&format=csv"` → [_scratch/nea_trandur.csv](_scratch/nea_trandur.csv) (4,645 planets; percentiles quoted under R2). TESS-discovered planets (928) have median T14 2.66 h and p90 5.47 h.
- **Wotan paper methodology:** WebFetch of `https://ar5iv.labs.arxiv.org/html/1906.00966` (Hippke et al. 2019). Quoted through a model summary, so check against the journal PDF before citing specifics. *(Referee-check: re-fetched with curl and grepped directly, [_scratch/A_rc_wotan_ar5iv.txt](_scratch/A_rc_wotan_ar5iv.txt). The paper applied **no** SDE threshold; it only mentions SDE = 9 ↔ FAP 0.01 % for white noise. The 1 % / strongest-peak criterion, the [1, 15] d young-star injections and the 3·T14 window are confirmed. DOI 10.3847/1538-3881/ab3984 (AJ 158, 143) was confirmed via Crossref.)*
- **Kunimoto et al. 2022** (ApJS 259, 33): *(corrected on referee-check)* QLP searches all stars brighter than T = 13.5. The Faint-star Search is an independent vetting pipeline for the QLP signals on the *fainter* stars (10.5 < T ≤ 13.5) that QLP's manual vetting did not cover. Verified from the arXiv:2112.02176 abstract and the Crossref record for DOI 10.3847/1538-4365/ac5688.

### A7. Verified BibTeX (Crossref content negotiation, `curl -LH "Accept: application/x-bibtex" https://doi.org/<doi>`)

The keys were renamed to the manuscript's style; the fields are as returned.

```bibtex
@article{kreidberg2015, title={batman: BAsic Transit Model cAlculatioN in Python}, volume={127}, DOI={10.1086/683602}, number={957}, journal={Publications of the Astronomical Society of the Pacific}, author={Kreidberg, Laura}, year={2015}, pages={1161--1165}}
@article{claret2017, title={Limb and gravity-darkening coefficients for the TESS satellite at several metallicities, surface gravities, and microturbulent velocities}, volume={600}, DOI={10.1051/0004-6361/201629705}, journal={Astronomy \& Astrophysics}, author={Claret, A.}, year={2017}, pages={A30}}
@article{claret2011, title={Gravity and limb-darkening coefficients for the Kepler, CoRoT, Spitzer, uvby, UBVRIJHK, and Sloan photometric systems}, volume={529}, DOI={10.1051/0004-6361/201116451}, journal={Astronomy \& Astrophysics}, author={Claret, A. and Bloemen, S.}, year={2011}, pages={A75}}
@article{christiansen2020, title={Measuring Transit Signal Recovery in the Kepler Pipeline. IV. Completeness of the DR25 Planet Candidate Catalog}, volume={160}, DOI={10.3847/1538-3881/abab0b}, number={4}, journal={The Astronomical Journal}, author={Christiansen, Jessie L. and Clarke, Bruce D. and Burke, Christopher J. and Jenkins, Jon M. and Bryson, Stephen T. and Coughlin, Jeffrey L. and Mullally, Susan E. and Twicken, Joseph D. and Batalha, Natalie M. and Catanzarite, Joseph and Uddin, AKM Kamal and Zamudio, Khadeejah and Smith, Jeffrey C. and Henze, Christopher E. and Campbell, Jennifer}, year={2020}, pages={159}}
@article{kunimoto2022, title={The TESS Faint-star Search: 1617 TOIs from the TESS Primary Mission}, volume={259}, DOI={10.3847/1538-4365/ac5688}, number={2}, journal={The Astrophysical Journal Supplement Series}, author={Kunimoto, Michelle and Daylan, Tansu and Guerrero, Natalia and Fong, William and Bryson, Steve and Ricker, George R. and Fausnaugh, Michael and Huang, Chelsea X. and Sha, Lizhou and Shporer, Avi and Vanderburg, Andrew and Vanderspek, Roland K. and Yu, Liang}, year={2022}, pages={33}}
```

- `christiansen2020` is the canonical reference for pipeline injection–recovery completeness and can be cited in the new subsection's motivation.
- *(Referee-check: all five DOIs above, plus `jenkinsSPOC2016` 10.1117/12.2233418 and wotan 10.3847/1538-3881/ab3984, were re-resolved via Crossref on 2026-09-23; titles, volumes and pages match. The keys `hippke2019` and `hippke2019tls` exist in `overleaf/v2/references.bib`, at L1 and L116.)*
- **Not verified here (TODO):** Kunimoto et al. 2021, Roth et al. 2026, Hadjigeorghiou et al. 2026, Yu et al. 2019, Tey et al. 2023 and Valizadegan et al. 2022/2023/2025 (G2; owned elsewhere).

### A8. Scratch files

Everything is in `D:\TorchFlat\audit\referee\_scratch\` and can be deleted after the revision.

- **Scripts:** `common.py`, `inspect_keys.py`, `inspect2.py`, `inj_detection.py`, `inj_decomp.py`, `inj_curve.py`, `inj_depth_vs_mag.py`, `paired_ci.py`, `mast_tic.py`, `real_mags.py`, `real_detection.py`, `real_noise.py`, `real_thresholds.py`, `kep_q5_mags.py`, `s1_census.py`, `q5_census.py`, `bls_timing.py`, `hdr.py`.
- **Outputs:** `inj_tics.txt`, `inj_tics_tmag.csv`, `inj_tmag_map.json`, `inj_decomp.json`, `ld1000_tics.txt`, `ld1000_tmag.csv`, `real_mag_map.json`, `real_noise.json`, `s1_census.csv`, `q5_census.csv`, `nea_trandur.csv`.
- **Referee-check scripts** (independent re-derivations; each read-only and under 1 min, except the TLS timing at about 3 min). Each script's output is the `.out` file of the same name:
  - `A_rc_verify_inj.py`: rates, McNemar, nulls and FAR matching;
  - `A_rc_thresholds.py`: FAR 1/2/3/5 % and SDE 9;
  - `A_rc_roc.py`: the common-threshold ROC;
  - `A_rc_decomp.py`: time-binned noise, retention, and alternative S/N references;
  - `A_rc_are.py`: ARE, bias and threshold weights by quadrature;
  - `A_rc_real.py`: real-planet, top-1, iTLS and MES recounts;
  - `A_rc_real_noise.py`: time-binned real-planet noise;
  - `A_rc_mags.py`: magnitude tables, census, and TOI/EB-excluded dwarfs;
  - `A_rc_tls_timing.py`: TLS on S1 vs S6.

  The ar5iv text of the wotan paper is saved as `A_rc_wotan_ar5iv.html` and `A_rc_wotan_ar5iv.txt`.

---

## Referee-check summary

Role-played as the OJAp referee plus an adversarial fact-checker on 2026-09-23, CPU only. Every stored-result number in R1 and R2 was recomputed independently in the `A_rc_*` scratch scripts; the numbers reproduced unless noted below. The manuscript line references were re-read in `overleaf/v2/preprint.tex`, and the code line references were checked against `benchmarks/*.py`. External facts were re-fetched: the wotan paper full text, the Kunimoto 2022 abstract, 7 DOIs via Crossref, and the NEA T14 percentiles.

| Item | Verdict | Main gap |
|---|---|---|
| R1 (state detection as potential) | ⚠️ Partially | The rewording list is complete for detection claims, but two fixes are needed. First, the draft abstract keeps "potential" whatever the outcome; it must report the measured result once §3.x exists. Second, §2.4 [L213–215](../../overleaf/v2/preprint.tex#L213-L215) claims ARE ≈ 95 % with 1 % loss, which contradicts the new mechanism text; the true values are 0.44 vs 0.84 (now #16). |
| R2 (injection/detection across magnitude) | ⚠️ Partially | If E1 is run, it answers R2; E2 alone would not. Four gaps remain: (1) FAP thresholds from one null per star are unstable (the S6 sign flips across FAP 1–5 %), so make the partial ROC the primary metric, bootstrap the thresholds, and add null-only stars; (2) S/N-targeting gives no survey-yield-vs-magnitude view, so add a fixed-physical-population arm or reweighting; (3) the T < 7 bin is excluded without comment; (4) the compute time was under-estimated (≈ 6 h, not 4–6 h, for the TESS core). |

**Corrections made in place** (each is marked "corrected on referee-check" or "added on referee-check"):
1. **Wotan paper:** it applied *no* SDE threshold. SDE 9 ↔ FAP 0.01 % is only mentioned, as the TLS white-noise convention. The plan had said "used SDE = 9 as the threshold" (3 places).
2. **Kunimoto 2022:** QLP searches T < 13.5, and the Faint-star Search vets the fainter 10.5 < T ≤ 13.5 stars. The plan had said FSS "searches stars brighter than 13.5".
3. **FAR-matched headline:** the 5 % point (1 vs 9, p = 0.02) is one point on an unstable curve. At 1 % FAR UMI leads (19 vs 2 pooled), and at 3 % the two tie. The robust statements are:
   - common SDE ≥ 9 (null FA 18 vs 19): Δ −2.0 pp [−3.4, −0.9];
   - the ROC: a tie at ≤ 3.5 % FAP, and about −2 pp at looser thresholds.
4. **Kepler blind-search deficit:** it is threshold-dependent. At SDE ≥ 9 it is 173 vs 180, p = 0.31.
5. **Tier3 CBV mode** (UMI 32, BW 31) was omitted and is now added.
6. **[15,16) dwarfs:** 111, not 118 (118 is the T ≥ 15 count). The [7,8) bin has 238 dwarfs after the TOI/EB exclusion.
7. **Compute:** the 55 runs/min rate comes from Kepler-LC workloads. The TESS core is ≈ 5.9 h, and core plus Kepler is ≈ 8–13 h, not 6–10 h.
8. **Wording:**
   - "reproduces the paper's 15.8/20.5 %" became "close to";
   - "method-agnostic" S/N became "biweight-referenced" (the result is robust to the choice);
   - "R2's reasoning borne out" became "consistent with";
   - "both recover everything" became "≥ 99 %".
9. **σ_3h ratios** are binning-dependent (1.10–1.13); quote them as ≈ 10–13 %.

**Verified unchanged:**
- S6 counts, Wilson CIs, McNemar p-values, paired SDE Wilcoxon tests, null statistics, and the 5/10/20 % FAR rows;
- depth retention and errors, the per-cadence σ ratio, the NaN-edge loss (540 vs 585), and the S/N-regime table;
- ARE 0.437 / 0.840, the threshold weights 0.98 / 0.92, and the toy retention 0.75 / 0.77;
- the real-planet 70/71, 184/205, top-1 3/18, iTLS 4/23 and MES 30/10 results;
- the A4 stress-file counts, and all magnitude and census tables;
- the NEA T14 percentiles and the 928-planet TESS subset;
- the TLS 1.32 version, file timestamps and rates, the code function line ranges, and the power calculation, which is a lower bound because it ignores threshold noise.

**Not independently re-run:** the BLS timings, the Kepler SDE ≥ 8 row, the Kepler expected-S/N table, and the Kepler Q17 group split of TLS detections (79/94).

**Over-claiming flagged in drafts:**
- the abstract's unconditional "potential";
- "hence radii" in #14 (the referee's joint-fit comment);
- "without a detection penalty";
- the causal "because" in framing B;
- the classifier/vetter benefit, which is untested;
- the letter's "This is why…", which presupposes the E1 result.

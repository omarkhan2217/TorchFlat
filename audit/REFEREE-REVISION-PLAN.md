# Referee revision plan: UMI paper (OJAp, arXiv:2604.06602)

> **For:** Omar. **Date:** 2026-09-23. **Manuscript under revision:** [overleaf/v2/preprint.tex](../overleaf/v2/preprint.tex) (660 lines) + [references.bib](../overleaf/v2/references.bib). **Referee report:** [referee_report.md](referee_report.md) (R1–R19, plus general remarks G1 = joint limb-darkened fit, G2 = large surveys and classifiers).
> **What this is:** the synthesis of five cluster plans, each re-checked adversarially ("referee-check"):
> - [A: detection, R1/R2](referee/A-detection.md)
> - [B: baseline offset and detection statistics, R9/R17](referee/B-baseline-bias.md)
> - [C: timescales, magnitudes, noise, variability, R3/R6/R7/R11/R14/R18/G1](referee/C-noise-timescales.md)
> - [D1: text and figures, R4/R5/R8/R12/R13/R15/R16](referee/D1-text-figures.md)
> - [D2: provenance, citations, acknowledgements, R10/R19/G2](referee/D2-citations-acks.md)
>
> Every number below comes from those files, which were verified against stored results, FITS headers, archive queries or Crossref, or from the one new check listed in the Evidence appendix. Nothing in the manuscript, bib, figures or code was changed. **Scope decision already made:** the revision covers UMI only. H-UMI is not proposed, and H-UMI-only results are not used as evidence.
> **Reconciled with the second-pass recheck** ([18-high-severity-recheck.md](18-high-severity-recheck.md), 2026-09-23). The cluster analyses ran before those corrections were written into the batch files. Where the recheck changed a conclusion, an inline *2nd pass* note is added: the Kepler/K2 headline numbers and the Fig. 6 arrays reproduce, and the α = 2 breakdown point is ≈40 %. The TLS failure mode quoted in §1 (SDE 0 at −0.41σ) is consistent with the recheck, which found SDE 0 from about −0.3σ.
> **Conventions:** "pp" means percentage points. Line links point into v2. X1–X13 are the consolidated experiments in section 3; the cluster files give their original numbers (A-E1, B-E1, and so on). DP1–DP26 are the author decisions in section 6.

---

## 1. Bottom line

- **What the referee wants.** The report is positive about the method and the open code, but it asks for four things of substance:
  1. Stop implying that UMI improves transit *detection*, or demonstrate it with injection-and-detection experiments across a survey's magnitude range (R1, R2).
  2. Characterise the baseline offset properly and quantify its effect on detection statistics, including how it scales with the number of transits (R9, R17).
  3. Ground the noise, timescale, magnitude and variability statements in real distributions (R3, R6, R7, R11, R14, R18).
  4. Fix presentation and provenance: flares, notation, unfold, section naming, planet-size labels, fonts, light-curve products, citations and acknowledgements (R4, R5, R8, R10, R12, R13, R15, R16, R19, G1, G2).

  Items 1 and 2 require new experiments. Everything else is text, figures and citations, plus a moderate, magnitude-stratified depth re-run (X4) and two small re-runs (X5 duration × window; X6 known planets from cache).
- **Detection: no stored result shows UMI detecting transits better than the wotan biweight. It ties or trails slightly** ([A summary](referee/A-detection.md#summary)).
  - **TESS sector-6 injections** (200 stars, box transits at P = 3 d and 3 h, 1000–10,000 ppm, blind TLS):
    - At SDE ≥ 7, pooled UMI − biweight is −1.9 pp [−3.4, −0.5].
    - At a common SDE ≥ 9, where null false alarms are 18 vs 19 of 200, it is −2.0 pp [−3.4, −0.9].
    - The empirical ROC shows a tie at ≤ 3.5 % null false-alarm probability.
  - **Real planets, blind TLS:**
    - Kepler: 184 vs 205 of 867 at SDE ≥ 7 (p = 5×10⁻⁴), but 173 vs 180 at SDE ≥ 9 (p = 0.31).
    - TESS: 70 vs 71 of 82.
  - **UMI's only "win"** is the white-noise box S/N at the *known* ephemeris (242 vs 222 of 651). That statistic re-measures depth, so it is not a detection test.
  - **Likely mechanism:** UMI does preserve depth better (15.5 % vs 21.7 % error at 1000 ppm on the same stars). At α = 2, however, its asymptotic efficiency is 0.44 against 0.84 for the symmetric bisquare, and its 3-h residual noise is ≈10–13 % higher. At threshold S/N its depth gain is only ≈1–2 %.
  - The stored data therefore agree with the referee's R2 reasoning.
  - **Caveat:** the April harness had two flaws that worked against UMI: no gap segmentation, and the first half-transit fell inside UMI's blanked edge. A fixed re-run is needed before anything is quoted.
- **The "constant −451 ppm" offset is not constant. It is about −0.40 σ per light curve** ([B summary](referee/B-baseline-bias.md#summary)).
  - **The coefficient:** k = 0.408 for α = 2, c = 5 and 5 iterations. Measured values are 0.387–0.403, where σ is each light curve's per-cadence noise.
  - **Range in ppm:** from ≈ −40 on bright Kepler stars to −8,451 at T = 14–16. The −451 ppm figure is a population median; 200 S6 null light curves give −444 ppm.
  - **The "−7240 ppm on variables" is not a variability effect.** It is the same noise law, applied to faint stars that the raw-scatter cut picked up.
  - **Effect on detection statistics:**
    - BLS and median-referenced statistics are exactly unaffected.
    - Matched filters that assume a baseline of 1 gain a null mean of k·√(N_tr·n_d). All 200 S6 null light curves exceed 7.1.
    - TLS 1.32 fits no transit shallower than ≈ kσ√(P/T14), about 2σ; at an offset of −0.41σ a 1000-ppm transit at σ = 1000 ppm gives SDE 0.
  - **Why the stored results are clean:** every April benchmark divided by the median before searching. That removes the global part of the offset but not its time-variable part (a noise step leaves a ≈600 ppm step; a synthetic 1 % rotator gives a spurious search peak of 54 against 29 for biweight).
  - **Other wrong claims:** the §4.5 argument ("should not increase the false-positive rate") is wrong for these statistics, and the "lookup table indexed by variability amplitude" (L500–502) does not exist.
- **The minor comments uncovered real problems that the revision must fix:**
  - **R3:** the 0.5-d default window satisfies the ≈3·T14 rule only for T14 ≲ 4 h, and 33.7 % of known transiting planets have longer transits. A large part of the Fig. 5 known-planet advantage comes from transits whose window is too short for them.
  - **R6:** the TESS noise–magnitude mapping is ≈2 mag off.
  - **R13/R15:** the planet-size labels are wrong for a Sun-like host: 1000 ppm corresponds to 3.4 R⊕, and the samples' median stellar radii are 1.19 R☉ (TESS S6) and 0.99 R☉ (Kepler Q5).
  - **R12:** the Fig. 5 per-mission panel is numerically wrong (Kepler UMI 498 should be 390).
  - **R16:** figure text is as small as 3.1 pt.
- **Integrity issues outside the report sit in sentences that are being rewritten anyway. Fix them in the same pass** (section 5, items marked "N"):
  - §2.4 claims an efficiency of ≈95 % with 1 % loss; the correct values are 0.44 at α = 2 and 0.84 for the symmetric bisquare.
  - 32 of the 48 cells in Tables 1–2 have no stored source. The Kepler half re-generates almost exactly on CPU (e.g. 470.7 vs the printed 473 at 5 ppm, [08-4](08-paper-manuscript.md) recheck); the TESS half cannot, because the S6 files are deleted.
  - The "held-out" tuning set overlaps the evaluation set by ≈50 %.
  - The speed figures (69×, 154 stars/s) are not like-for-like, and some have no log.
  - Fig. 1 has no generating script.
- **Strategic decision 1: framing (DP1, DP4).** Run the detection experiment X1, and pre-register how it will be reported.
  - The realistic outcomes are "neutral" and "slightly worse at threshold" (about equally likely at a false-alarm probability of 1 %).
  - The paper should therefore be positioned as a **fast, depth-preserving detrender for the search stage**, with honestly stated costs (efficiency, offset, flare sensitivity), not as a detection improvement. Draft wording for all three outcomes exists ([A, R2 outcome table](referee/A-detection.md#r2--test-detectability-directly-with-injectionrecovery-across-the-survey-magnitude-range)).
- **Strategic decision 2: the offset fix and the data it is tested on (DP2, DP3).**
  - **Recommended fix:** by default, correct the offset inside the estimator (`location −= k·σ_upper`) and then renormalise each segment by its median.
    - A CPU prototype of this fix leaves a median residual of −0.02σ, removes the noise-step and rotator artefacts, and costs 1.3–2.6 points of recovered depth when depth ≈ σ.
    - Because the fix changes UMI's depth numbers, it forces a re-run of every UMI table and figure.
  - **Recommended data:** run all new and re-generated TESS work on the **local sector-1 archive**. It has 15,889 SPOC 2-min files with TESSMAG and CDPP in the headers, and it is out-of-sample for the α tuning.
  - Decide both before the long runs start: the fix defines the estimator under test.
- **Effort.**
  - A complete response takes about **12–15 working days** (≈2.5–3 weeks) plus **≈10–18 h of unattended compute** for the core experiments. The optional arms add ≈10–18 h with the X7 ablations in BLS mode, or ≈18–33 h if every arm runs in TLS (section 3).
  - A reduced package (text, X2, a BLS-mode X1, X3 box statistics, X4) takes about 8–10 working days, but it only partly meets R2: a BLS-only X1 is the "minimal fallback" of section 3.
  - The known-planet re-runs (X6, and G1's X10) need **no downloads**: the 724 cached raw light curves reproduce the stored Fig. 5 errors to rounding (≤ 0.2 pp; Evidence §E1).
  - Those caches, and the 800 S6 null light curves, exist in one uncommitted copy only. **Back them up first.**

---

## 2. Triage table

Verdicts are the cluster referee-checks: would the planned response satisfy the referee once it is carried out as corrected? "Partially" means a gap remains; the gap is named in the action column.

| Item | Topic | Category | Effort | Evidence already in repo? | Referee-check | Action (short) | Detail |
|---|---|---|---|---|---|---|---|
| R1 | Detection claims → "potential"/measured | text; re-analysis | S (1–2 h) + outcome sentence after X1 | Yes. All April blind searches that include UMI: ties or −2 pp. No detection test in the paper | **Partially.** Abstract must report the X1 outcome, not "potential"; L213–215 efficiency claim must be fixed | Reword the 18 listed locations; fix efficiency line; report X1 result | [A §R1](referee/A-detection.md#r1--detection-claims-must-be-stated-as-potential-not-realized) |
| R2 | Injection/detection across magnitudes | new experiment; figure; text; code | L (TESS core + X2) / XL (all arms) | Partly. 200-star S6 TLS run (one P/T14, box, ≥ 1000 ppm, unvetted); real-planet TLS. S6 FITS gone. S1 and Q5 censuses ready | **Partially.** Not run yet. Needs ROC-based false-alarm calibration with ≥ 2 nulls per star, a survey-yield view, the T < 7 bin addressed, and a realistic compute budget | Run X1 (plus X2); new §3.x with Figs D1–D3 | [A §R2](referee/A-detection.md#r2--test-detectability-directly-with-injectionrecovery-across-the-survey-magnitude-range) |
| R3 | Timescales vs duration distribution | text; citation; small experiment | S text + M experiment | NEA duration statistics; stored UMI depth loss vs T14; no test with W ≠ 0.5 d | Would satisfy. §4.2 "[X]/[Y]" must come from X5 or be deleted | Rewrite intro ¶1 and §4.2; window column in Table 4; X5; X6 | [C §R3](referee/C-noise-timescales.md#r3--detrending-timescale-vs-the-observed-transit-duration-distribution) |
| R4 | Flares are positive, extended | text; citation | S (~1 h) | Code facts; synthetic flare demo (scratch). `tier2_flare.json` is unusable | Would satisfy | Rewrite L63–67 and L73–78; new flare-limitation subsection | [D1 §R4](referee/D1-text-figures.md#r4--flares-are-positive-contiguous-decaying-events-not-isolated-outliers) |
| R5 | "⌊0.5/Δt⌉ \| 1" notation | text | S (< 30 min) | Verified on headers: 360 → 361 (TESS), 24 → 25 (Kepler) | Would satisfy (scope the edge sentence) | Verbal rule plus two worked examples | [D1 §R5](referee/D1-text-figures.md#r5--the-window-size-notation-05δt--1) |
| R6 | "light curves"; timescale of 1000 ppm | text; citation | S | Published noise polynomial evaluated; S1 CDPP by Tmag | Would satisfy | Replace the L216–220 noise clause; fix L232–233, L282, L313, L335, L594–597 | [C §R6](referee/C-noise-timescales.md#r6--light-curves-instead-of-stars-and-the-timescale-of-the-1000-ppm-figure) |
| R7 | Metric vs magnitude and variability | new experiment; figure; text | L (1–2 d) | Only a preliminary known-planet re-binning | Would satisfy **if X4 is run** | Run X4; per-bin tables and figure vs per-cadence d/σ | [C §R7](referee/C-noise-timescales.md#r7--a-single-performance-metric-for-kepler-and-tess-analyse-across-representative-magnitudes) |
| R8 | Explain `unfold` | text | S (< 30 min) | Code and memory arithmetic (≈1.1 GB per copy, 50 S6 stars) | Would satisfy | Plain-language paragraph; "319 MB vs 6.6 GB" remains unbacked | [D1 §R8](referee/D1-text-figures.md#r8--explain-the-unfold-operation) |
| R9 | "Constant −451 ppm" | text; figure; code | S text; S–M figure | Offset law measured (k ≈ 0.40), by magnitude | Would satisfy | Replace "constant" with the −kσ law everywhere; new Fig. 2 right panel; delete lookup-table claim | [B §R9](referee/B-baseline-bias.md#r9-constant-systematic-offset-of-451-ppm) |
| R10 | "0.1 % error"; light-curve sources | text; citation | S + M | Products traced: PDCSAP only; SPOC 2-min; Kepler DR25; "Q2" is short cadence; TOI list from ExoFOP | (a) Would satisfy. **(b) Partially:** SAP references must be unconditional; `morris2020` needs the ADS export | Define the metric once; data paragraph; ≈20 bib entries | [D2 §R10a](referee/D2-citations-acks.md#r10a-01--error-is-ambiguous), [§R10b](referee/D2-citations-acks.md#r10b-cite-the-light-curve-sources-tess-spoc-pdc-kepler-soc) |
| R11 | Fig. 2: larger error at shallow depth | re-analysis; figure; text | M | Fig. 2 data in ppm: deficit ≈90–150 ppm, scales with noise | Would satisfy | Explanatory paragraph; new Fig. 2 from X4 | [C §R11](referee/C-noise-timescales.md#r11--figure-2-larger-relative-error-for-shallower-transits) |
| R12 | §3.3 title reads as detection | text; figure | S (30 min) | Fig. 5 recount (bug 07-1) | Would satisfy | Rename; new caption; fix Fig. 5 right panel | [D1 §R12](referee/D1-text-figures.md#r12--the-33-title-suggests-detection-not-depth-preservation) |
| R13 | "1000 ppm = super-Earth" | text; table | S (~45 min) | Depth ↔ radius arithmetic; sample stellar radii | Would satisfy (after the letter fix) | State R☉ as reference; add an R_p row; remove inconsistent labels | [D1 §R13](referee/D1-text-figures.md#r13--table-1-which-star-makes-1000-ppm-a-super-earth) |
| R14 | Share of Kepler targets > 1 % variable | text; citation | S | McQuillan counts (≥ 7.0 %); Q5 measurement (≈10 %) | Would satisfy | Quote both; correct the §4.1 "variable" class | [C §R14](referee/C-noise-timescales.md#r14--fraction-of-kepler-targets-with--1--variability) |
| R15 | Fig. 3 stellar radius | figure; text | S (< 1 h) | Arithmetic; prototype render | Would satisfy | Remove the band; add a top R_p axis; new caption | [D1 §R15](referee/D1-text-figures.md#r15--figure-3-state-the-stellar-radius-behind-the-planet-size-labels) |
| R16 | Figure font sizes | figure; code | M (half-day) | Prototype renders all 7 figures at ≥ 7 pt | Would satisfy | Port the prototype; fix Fig. 5 tie order; add a Fig. 1 generator | [D1 §R16](referee/D1-text-figures.md#r16--increase-font-sizes-in-all-figures-eg-figure-6) |
| R17 | Offset vs detection statistics; scaling with N_tr | re-analysis (done); experiment; code; text; figure | L | Analytic law, 200 S6 nulls, synthetic TLS runs | **Partially.** Needs a unit-variance test (duration-matched normalisation), renormalisation by default, SD vs N_tr, and the null run itself | Code fix C1–C3; X3; rewrite §4.5; null table and figure | [B §R17](referee/B-baseline-bias.md#r17-bias-vs-detection-statistics-and-scaling-with-number-of-transits) |
| R18 | PLATO "bright stars", number, timescale | text; citation | S | Rauer et al. 2025 facts (P1, P5) | Would satisfy (after correction) | Rewrite the §4.8 PLATO paragraph; add `rauer2025` | [C §R18](referee/C-noise-timescales.md#r18--48-which-bright-stars-how-many-and-on-what-timescale-is-3050-ppm) |
| R19 | TESS/Kepler acknowledgements | text; citation | S (< 30 min) | — | Would satisfy | Drop-in block (referee text verbatim); remove lightkurve | [D2 §R19](referee/D2-citations-acks.md#r19-tess-and-kepler-acknowledgements) |
| G1 | Fit limb-darkened model with detrending | text; citation; optional experiment | S (+M) | `valid_mask` already supports masking in `umi_detrend` | Would satisfy | New "search vs characterisation" subsection; optional X10 | [C §G1](referee/C-noise-timescales.md#g1--fit-the-limb-darkened-model-in-tandem-with-detrending) |
| G2 | Massive searches and ML classifiers | text; citation | S (< 1 h) | All named works verified (RAVEN is arXiv-2025 only) | Would satisfy | Intro paragraph plus a §4.8 paragraph, framed as potential benefit | [D2 §G2](referee/D2-citations-acks.md#g2-large-transit-searches-and-ml-classifiers-named-in-the-general-remarks) |
| — | Bibliography hygiene (not a referee item) | citation | S–M (1–2 h) | Bib check: 16/16 keys resolve; 12 DOIs match | Would satisfy | Title fixes, identifiers, method citations, Christiansen 2025 | [D2 §Bib](referee/D2-citations-acks.md#bibliography-hygiene-no-referee-number-cross-check-of-audit-batch-08) |

---

## 3. New experiments

The clusters proposed overlapping experiments. They are merged here so that one sample and one harness serve R2, R7, R9, R11, R13 and R17. **Every experiment runs the estimator chosen in DP2**, so the code fix (section 4, C1–C3) comes first.

### X0: prerequisites (not an experiment; about 0.5 day)

- **Back up the only copies.** Copy these outside the repo:
  - `benchmarks/results/tls_real/cache/`: 724 raw light curves plus 8 detrended versions each, 7,240 files;
  - `benchmarks/results/tls_detection/cache/`: 4,200 files, including the 800 S6 null light curves;
  - the untracked April scripts and results.

  Whether any of it is committed or pushed is your call ([00-OVERVIEW §7](00-OVERVIEW.md), [17-25](17-infra-config.md)).
- **Master sample from the existing censuses.**
  - TESS: [s1_census.csv](referee/_scratch/s1_census.csv), with TOI hosts and TESS EBs excluded.
  - Kepler: [q5_census.csv](referee/_scratch/q5_census.csv), with KOI hosts excluded.
  - Draw with a recorded seed and save a manifest (TIC/KIC, magnitude, Teff, log g, R★, CDPP, CROWDSAP, file).
- **Pin the environment.** The paper's numbers came from the ROCm environment (PyTorch 2.9.1+ROCm, Python 3.13; [results/README.md](../results/README.md)). `.venv312` is CPU-only torch 2.4.1 without matplotlib.
  - Pin torch, wotan, TLS 1.32 and batman, and add batman to the benchmark extras ([17-8](17-infra-config.md)).
  - Check that the kernel and the fallback agree on 10 stars.
- **Pre-register the primary metrics** before looking at the results (DP4):
  - detection: the paired partial-ROC difference over null false-alarm probability 0.5–5 %, in the transition regime S/N 7.1–25;
  - depth: signed per-star error.

### X1: detection injection–recovery across magnitude (A-E1) → R2, R1; thresholds feed R17

- **Design** ([full specification](referee/A-detection.md#r2--test-detectability-directly-with-injectionrecovery-across-the-survey-magnitude-range)):
  - **Stars:** S1 SPOC 2-min PDCSAP dwarfs, 8 Tmag bins [7,8) … [14,15), 200 stars per bin (1,600).
    - Say what happens to T < 7 (95 dwarfs) and to [15,16) (111 dwarfs): include them as small bins, or state the exclusion.
    - [7,8) holds only 238 dwarfs after the TOI/EB cut.
  - **Injections:** 3 batman limb-darkened injections plus 1 null per star.
    - P log-uniform in 1–13 d; b ~ U(0, 0.9); T14 from the stellar density; random epoch.
    - Depth set for an expected S/N log-uniform in 4–40, using the header CDPP.
  - **Methods:** UMI (the DP2 estimator, α = 2) vs wotan biweight, both with a 0.5-d window, identical gap segmentation and a common cadence mask. Median-normalise before searching.
  - **Search:** TLS 1.32 over 0.5 d to baseline/2.
  - **Detection criterion:** top peak above threshold, |ΔP|/P < 1 %, and epoch match.
- **Referee-check additions:**
  - **Primary metric:** the partial ROC. Rank thresholds from one null per star flipped sign across false-alarm probabilities of 1/2/3/5 % on the S6 data.
  - **Threshold uncertainty:** re-derive thresholds inside every bootstrap resample.
  - **Nulls:** add about 1,600 null-only stars (≥ 2 nulls per injected star). In [7,8), top up with segment-scrambled copies. **Inverted light curves are not a valid null** for an asymmetric estimator ([B, R17 action 3(v)](referee/B-baseline-bias.md#r17-bias-vs-detection-statistics-and-scaling-with-number-of-transits)).
  - **Survey-yield view:** reweight the recorded injections to a fixed physical (Rp, P) population, or add a small fixed-population arm.
- **Harness hazards** (verified audit findings, not in cluster A):
  - Pass only valid, finite cadences. Otherwise the fallback turns masked cadences into NaN trends ([01-19](01-core-pipeline.md)).
  - Call `detect_gaps` on valid-only times, and assert that there is more than one segment per S1 light curve. On raw SPOC time arrays with NaN rows it returns a single segment ([01-7](01-core-pipeline.md)).
  - Avoid padding-dependent edge behaviour in batched calls: process per star or in equal-length batches, or rely on the common cadence mask ([02-6](02-umi-and-kernels.md)).
  - Never overwrite a non-empty result, and resume by natural key ([09-5, 09-6](09-benchmarks-detection.md)).
- **Reuse:**
  - Loaders, detrenders and the TLS worker from [tls_detection_comparison.py](../benchmarks/tls_detection_comparison.py) (L62–79, L109–138, L277–324).
  - Injection from [ld_injection_depth.py:L61–107](../benchmarks/ld_injection_depth.py#L61-L107), with the fixed a/R★ replaced by a value derived from the stellar density.
  - Statistics from [_scratch/common.py](referee/_scratch/common.py), [inj_curve.py](referee/_scratch/inj_curve.py) and [paired_ci.py](referee/_scratch/paired_ci.py).
  - The full reuse map is in [A §R2](referee/A-detection.md#r2--test-detectability-directly-with-injectionrecovery-across-the-survey-magnitude-range).
- **Compute:**
  - TESS core: 12,800 TLS runs. That is **5.9 h** at the April-measured 36 runs/min, and up to **≈10.7 h** if the single-thread spot timing (32–35 s per S1 run, measured under background load) holds with 11 processes (Evidence §E3).
  - Null-only stars: +3,200 runs, 1.5–2.7 h.
  - Detrending: minutes.
  - **Run a 50-run pilot first.**
- **Outputs:**
  - Fig. D1: efficiency and paired difference vs Tmag.
  - Fig. D2: efficiency vs expected S/N, with a logistic fit and S/N at 50 % efficiency.
  - Fig. D3: ROC.
  - A per-bin table: N, efficiency ± CI, discordant pairs, Holm-adjusted p.
  - A decomposition: depth retention and σ at T14.
- **Optional arms** (TESS arms re-costed at this plan's 20–36 runs/min; cluster A's 1.9–5.9 h and 2.9–4.4 h used 36–55 runs/min, and the 55 runs/min rate does not transfer to 2-min light curves, Evidence §E3):
  - X7: α = 1 ablation (6,400 runs, UMI only) +3.0–5.3 h, and 1.0-d window ablation (12,800 runs, both methods) +5.9–10.7 h in TLS; or 15–30 min each in BLS.
  - X8: Kepler Q5 arm; 8,000 runs, 3.7–7.4 h.
  - A duration arm (≈9,600 runs); 4.4–8.0 h. It overlaps X5.
- **Minimal fallback:** the same design with astropy BLS (0.5–1.5 s per run, under 1 h in total), plus X2. **BLS-only or X2-only does not fully meet R2.** State the statistic and never mix TLS and BLS within one comparison.

### X2: real-planet blind search re-run from cache (A-E2) → R2 (supporting), R1 (supersedes April)

- **Design:**
  - Re-detrend the 724 cached raw light curves (82 TESS S6–S12, 642 Kepler) with the fixed harness: matched gap segmentation and a fixed period range from 0.5 d to baseline/2.
  - Score "any listed planet recovered" per light curve.
  - Use SDE ≥ 9 and the X1 null-matched thresholds.
  - Join magnitudes from [real_mag_map.json](referee/_scratch/real_mag_map.json).
- **Compute:** 1,448 TLS runs, ≈30–40 min. No FITS files needed.
- **Output:** a real-data detection check across Tmag 5–15 and Kp 8–17. It replaces the April numbers (Kepler 184 vs 205).

### X3: null statistics and offset scaling (B-E1) → R17, R9

- **Data:** the null copies from X1 plus the null-only stars (TESS), and 1,000 non-KOI Kepler Q5 stars. Add the same stars in Q9 and Q17 so that N_tr reaches 10²–10³; those quarters are on disk.
- **Variants:** UMI raw; UMI with median renormalisation; UMI corrected and renormalised (the DP2 default); biweight. Welsch is optional.
- **Statistics:** generalise [B_c_null_boxstat.py](referee/_scratch/B_c_null_boxstat.py) to per-segment handling and a file list.
  - (i) Per-trial fixed-baseline (raw and normalised) and BLS moments, P ∈ {0.5, 1, 2, 3, 5, 7, 10} d and D ∈ {1, 3, 6} h. Plot the mean **and SD** against √(N_tr·n_d).
  - (ii) Search maxima and the false-alarm fraction at 7.1, with a paired McNemar test.
  - (iii) The TLS null on raw output for about 300 stars, to demonstrate the failure mode. The corrected and biweight TLS nulls come free from X1.
  - (iv) Offset k vs Tmag and Kp, for the new Fig. 2 right panel.
  - (v) The empirical threshold ratio, UMI over biweight, at a fixed false-alarm fraction.
  - (vi) **Duration-matched normalisation** (out-of-transit RMS of the T14-binned light curve, or CDPP), which is the only way to test "unit variance".
  - (vii) A variability split using the biweight 3-h residual RMS.
- **Compute:**
  - Detrending: GPU under 1 min; wotan ≈10 min.
  - Box statistics: ≈10–20 min on 11 processes.
  - Raw-output TLS subset: ≈0.3–0.5 h.
- **Outputs:** `tab:null` and `fig:null`, specified in [B §R17 action 4](referee/B-baseline-bias.md#r17-bias-vs-detection-statistics-and-scaling-with-number-of-transits).
- **Minimal fallback:** box statistics only, with no TLS. The analytic law and the synthetic TLS runs already exist.

### X4: magnitude-stratified depth recovery (C-R7) → R7, R11, R13 (tables), R14 (variability split), R9 (panel data)

- **Design:**
  - Reuse the X1 master sample, injection-free copies. For TESS use 6–8 Tmag bins including 14–16; for Kepler Q5, 5 Kp bins of 300 stars.
  - Box transits at P = 3 d and T14 = 3 h (W/T14 = 4), depths {100, 200, 500, 1000, 2000, 5000, 10000} ppm, with a seeded epoch.
  - Methods: UMI with α ∈ {1, 1.5, 2, 2.5, 3}, UMI aggressive (α = 10, c = 2.5), wotan biweight and wotan Welsch, all with W = 0.5 d.
  - Record per star: σ_cad, the 1-h residual RMS, and R_var (5–95 % range of 6.5-h bins).
  - Metric: signed per-star error, with negatives kept.
- **Script:** new `benchmarks/stratified_depth_recovery.py` ([C §R7](referee/C-noise-timescales.md#r7--a-single-performance-metric-for-kepler-and-tess-analyse-across-representative-magnitudes)).
- **Compute:** ≲ 1 h wall-clock, plus ≈3.6 GB of reads (≈1–1.5 h with the coverage extension below).
- **Outputs:**
  - New Tables 1–2: an "all stars" row with an R_p row, plus per-bin detail.
  - New Fig. 2, three panels ([C §R11](referee/C-noise-timescales.md#r11--figure-2-larger-relative-error-for-shallower-transits)).
  - The data for Figs. 3, 4 and 6, replacing their hard-coded arrays (needs the coverage extension below).
  - A variability split for §4.1.
  - The α = 3 test for the Kepler recommendation.
- **Coverage gap (found in the final check).** The design above does not cover everything the figures and tables it replaces show ([generate_figures.py:L34–49, L115–129, L234–285](../figures/generate_figures.py#L34-L49)):
  - Figs. 3 and 6 plot 0.05/0.1/0.3/0.5/1/5 % depths, but the grid has no 3000 or 50,000 ppm.
  - Fig. 3 also plots median, LOWESS and Savitzky–Golay, and Fig. 4's accuracy axis adds trim_mean and mean. None of these is in the method list.
  - Fig. 6 has a K2 C5 panel; X4 has no K2 arm (21,008 local C5 files).
  - Tables 1–2 have 5 and 50 ppm columns that the grid drops (acceptable, as C-R11 shows they are noise-dominated), so D1's R_p row must be recomputed for the new columns.

  **Recommended:** add 3000 and 50,000 ppm, the extra wotan/scipy methods on TESS, and a 1,000-star K2 C5 arm. This adds roughly 0.5 h of CPU; LOWESS at ≈0.56 s per call dominates. **Otherwise** redraw Figs. 3, 4 and 6 with only the X4 depths and methods, and say so in the letter. The "upper-RMS beats MAD" sentence (§5.4) would also need a UMI-with-MAD-scale variant, which is not in this list.
- **Minimal fallback:** 3 bins per mission. Do **not** keep the unsourced TESS table cells.

### X5: duration × window test (C-R3 step 4) → R3

- **Design:**
  - Kepler Q5: 300 stars, T14 ∈ {1, 2, 3, 4, 6, 8, 12, 16, 24} h, W ∈ {0.5 d, 1 d, 2 d, 3·T14}.
  - TESS S1: 300 stars, T14 up to 12 h, W ∈ {0.5, 0.71, 1.0, 1.5 d, 3·T14}.
  - UMI α = 2 vs biweight; depths 1000 and 5000 ppm.
  - Report the signed deficit vs W/T14, plus the residual RMS.
- **Compute:** ≈30–45 min of 12-worker CPU per mission, plus the sort-based fallback for W > 511 samples (≤ 30 min, estimated).
- **Output:** fills §4.2's [X]/[Y] and a new small figure. **Without X5, delete the window recommendation sentence.**

### X6: known-planet depth comparison with matched windows (C-R3 step 5; D1-R12) → R3, R12, R7

- **Design:**
  - Re-detrend the 724 cached light curves at W = max(0.5 d, 3·T14) for every method.
  - Report fixed-window and matched-window counts side by side, together with the duration-stratified table ([C E4c/E4d](referee/C-noise-timescales.md#e4--known-planet-errors-re-binned-r7-r3)).
  - Apply the 07-1 fix and the stored tie order.
- **Correction to cluster C:** no re-download is needed. The cached light curves reproduce the stored Fig. 5 errors: 843 of 845 biweight and 838 of 839 UMI planets agree to ≤ 0.15 pp, and the largest difference is 0.2 pp, i.e. rounding (Evidence §E1).
- **Compute:** ≈10 min.
- **Risk:** UMI's win rate will probably shrink, because a large part of it comes from T14 ≥ 4 h.

### Optional experiments

| # | Experiment | Answers | Compute | Recommendation |
|---|---|---|---|---|
| X7 | α = 1 and W = 1.0 d ablations inside X1 | R2 framing B; which component carries the effect | +3.0–5.3 h (α = 1) and +5.9–10.7 h (W = 1.0 d) in TLS, or 15–30 min each in BLS | α = 1 at least in BLS mode. It separates the asymmetry from the upper-RMS scale, which cluster C suspects is behind UMI's tolerance of too-short windows ([C E6](referee/C-noise-timescales.md#e6--mechanism-check-numpy-re-implementation-one-realisation-r11)) |
| X8 | Kepler Q5 detection arm | R2 (Kepler headline) | 3.7–7.4 h | If compute allows |
| X9 | S6 bridge: re-download the 200 April stars ([inj_tics.txt](referee/_scratch/inj_tics.txt), ≈0.4 GB) and re-run with only the harness fixed | R1/R2 (April vs fixed harness) | ≈2,000 runs, ≈1–1.7 h at 20–36 runs/min (cluster A: 40–55 min at 36–55 runs/min) | Optional |
| X10 | G1 masked vs unmasked depths, from cache | G1 | ≈10 min | Optional |
| X11 | Promote the flare demo to `benchmarks/` | R4 quantitative sentence | 96 s | Only if the numbers are quoted |
| X12 | Q2 long-cadence re-run | R10b (Fig. 7 like-for-like) | ≈1,000 downloads (≈0.4 GB, estimated) + ≈2 min GPU | Optional; relabelling is enough |
| X13 | Speed re-benchmark with a committed script (not a referee item) | Abstract, §3.5, G2, R18 | GPU, minutes | Recommended; otherwise soften the 69×/154 s⁻¹ claims |

**Compute total, core** (X1 TESS with nulls, X2, X3, X4, X5, X6): **≈10–18 h unattended**, dominated by X1's TLS.

**Compute total, optional** (X7, X8, duration arm, X9): **≈10–18 h** with X7 in BLS mode (X7 0.5–1 h, X8 3.7–7.4 h, duration arm 4.4–8.0 h, X9 ≈1–1.7 h), or **≈18–33 h** with X7 in TLS.

---

## 4. Code changes

Keep each change minimal. File:line references were verified by clusters B and D1 against the working tree.

| # | Change | Where | Test |
|---|---|---|---|
| C1 | **In-estimator offset correction.** Replace the ppm table with `UMI_BIAS_K = {1.0: 0, 1.5: 0.188, 2.0: 0.408, 2.5: 0.622, 3.0: 0.812}` (c = 5, 5 iterations), or compute k(α, c, n_iter) by quadrature (`k_population` in [B_d_synthetic_offset_fix.py](referee/_scratch/B_d_synthetic_offset_fix.py)). Add `bias_correct=True`. After the loop, `location −= k·upper_rms`. | Python: [umi.py:L18–27](../torchflat/umi.py#L18-L27), [L30–41](../torchflat/umi.py#L30-L41), keep `upper_rms` at [L176](../torchflat/umi.py#L176), correct after [L191](../torchflat/umi.py#L191), kernel call [L120–123](../torchflat/umi.py#L120-L123). CUDA: [umi_kernel.cu:L157–170](../torchflat/csrc/umi_kernel.cu#L157-L170) (new `bias_k` argument), [L244](../torchflat/csrc/umi_kernel.cu#L244) (`out_loc = location − bias_k·scale/0.6745`), wrapper [L294–338](../torchflat/csrc/umi_kernel.cu#L294-L338), [umi_ext.cpp:L9–17](../torchflat/csrc/umi_ext.cpp#L9-L17). HIP copy: **the hand-maintained [umi_kernel_hip.cpp:L110–165](../torchflat/csrc/build/umi_kernel_hip.cpp#L110-L165)**, wrapper L167–187. | `test_null_median_unbiased`: α ∈ {1, 1.5, 2, 3}, σ ∈ {1e-4, 1e-3, 1e-2}; \|median − 1\| < 0.03σ. `test_null_median_kepler_cadence`: W = 25. `test_bias_correct_false_reproduces_legacy`: bit-for-bit. Extend the kernel/fallback parity test in [tests/test_kernel.py](../tests/test_kernel.py) to `bias_correct=True`. The existing [test_umi.py:L58–71](../tests/test_umi.py#L58-L71) tolerance hides a 0.4σ offset; tighten it. |
| C2 | **Per-segment median renormalisation as the default final step** (`renormalize="segment"`). The C1 residual (−0.02σ median) would otherwise grow as √n_in in fixed-baseline statistics. | `umi_detrend` output path, [umi.py:L216–221](../torchflat/umi.py#L216-L221) | `test_sigma_step_no_offset_step`: σ steps from 5e-4 to 2e-3; each half's median within 0.05σ of 1. Optional: TLS on a UMI null gives a finite SDE > 0. |
| C3 | Remove the constant-ppm `--bias-correct` path, or route it to C1 | [cli.py:L133–136](../torchflat/cli.py#L133-L136), [L250–269](../torchflat/cli.py#L250-L269) | CLI smoke test |
| C4 | **New benchmark harness** shared by X1–X6 | `benchmarks/_detection_common.py`, `detection_injection_magnitude.py`, `stratified_depth_recovery.py`, `duration_window_test.py`, plus a generalised null box-statistic script | The hazards listed under X1 (01-19, 01-7, 02-6, 09-5/6). Store the git SHA, versions and seed in every JSON. Add an assertion that S1 light curves get more than one segment. |
| C5 | **Figures** ([D1 §R16](referee/D1-text-figures.md#r16--increase-font-sizes-in-all-figures-eg-figure-6)). Port [proposed_paper_figures.py](referee/_scratch/proposed_paper_figures.py): one rcParams block (8/9/7.5 pt, TrueType), figures drawn at 7.1 in (Fig. 7 at 3.39 in), no suptitles. | Style block [generate_figures.py:L14–25](../figures/generate_figures.py#L14-L25). Fig. 5: **07-1 fix** at [L316–325](../figures/generate_figures.py#L316-L325), tie order UMI > biweight > Welsch > SG. Fig. 3: remove the band at [L87–90](../figures/generate_figures.py#L87-L90), add a top R_p axis. Fig. 2: [L372–417](../figures/generate_figures.py#L372-L417) reads X3/X4 JSON; right panel k(α) in σ units. New `fig7_weight_function`. Replace the hard-coded arrays in Figs. 3, 4 and 6 with X4 JSON loads. `__main__` order [L1725–1744](../figures/generate_figures.py#L1725-L1744). | Re-run [r16_font_table.py](referee/_scratch/r16_font_table.py) (all text ≥ 7 pt). Assert that the Fig. 5 panels sum consistently (425 / 377 overall; Kepler UMI 390). Render with Matplotlib 3.10.8 (`C:\Python313`). |
| C6 (optional) | `max_duration_hours` convenience argument (W = max(0.5 d, 3·T14)). Raising `MAX_LOCAL_SIZE = 512` or adding a binning path needs a speed and occupancy measurement first. | [umi.py:L35](../torchflat/umi.py#L35), [L101](../torchflat/umi.py#L101); [umi_kernel.cu:L15](../torchflat/csrc/umi_kernel.cu#L15) | Parity for W > 511 on both paths |
| C7 (hygiene) | Reference `ld_detector` to the out-of-transit median. Flag the `pipeline.py` default α = 1.5 against the paper's 2.0. Align the README's "recovers more planets" wording ([15-1](15-docs-core.md)). | [ld_detector.py:L95](../torchflat/ld_detector.py#L95), [pipeline.py:L44](../torchflat/pipeline.py#L44) | — |

---

## 5. Manuscript change checklist

Tags: **[Rk]/[Gk]** = referee item; **N** = not requested but required for correctness (audit finding); **(Xn)** = needs that experiment's numbers. Lines are v2.

### 5.0 Merge rules (where clusters disagree, this list wins)

1. **§2.4 offset paragraph** ([L216–224](../overleaf/v2/preprint.tex#L216-L224)).
   - Base it on [B's R9 block](referee/B-baseline-bias.md#r9-constant-systematic-offset-of-451-ppm): Variant A if DP2 adopts the correction, Variant B otherwise. Append C's noise-reference sentence ([C R6 block](referee/C-noise-timescales.md#r6--light-curves-instead-of-stars-and-the-timescale-of-the-1000-ppm-figure)).
   - **Drop C's clause "the median shift … is −451 ppm on the 10,000 … light curves"**: no script writes `asymmetry_10k_stars.json`. If a population number is quoted, use −444 ppm (200 S6 nulls) or the X3 value.
   - The IRLS system is Eqs. (2)–(4), not (3)–(5). Add `\label`s to those equations.
2. **§4.1** ([L490–502](../overleaf/v2/preprint.tex#L490-L502)): use merged draft M4 below.
   - Cluster C's flag that B blames −7240 ppm on variability is **resolved**: B's referee-check already rewrote it as the noise law.
   - Keep "may add"/"can add" wording for real stars until the X4 variability split exists. The rotator result is labelled synthetic.
3. **Intro ¶1 and ¶2** ([L59–78](../overleaf/v2/preprint.tex#L59-L78)): four clusters edit these lines (A#2/#3, C-R3, D1-R4, D2-G2). Use merged drafts M1–M2.
   - Use "suboptimal for preserving transit depths", not "… for transit searches" (R1).
4. **Roadmap** ([L120–125](../overleaf/v2/preprint.tex#L120-L125)): use A's #4 (depth tests plus a detection experiment) if X1 is in the paper. Use D1's "transit detection itself is not tested in this work" only if X1 is dropped (not recommended).
5. **Titles and labels:**
   - §3.2 becomes "Depth Preservation of Injected Transits" with `\label{sec:injection}`.
   - §3.3 becomes "Depth Preservation for Confirmed Planets" with `\label{sec:known}`. Use D2's `sec:known`, not D1's `sec:known_depth`.
   - New labels: `sec:theory` (§2.4, needed by D1-R4 and D2-R10a), `sec:data`, `sec:detection`, `sec:variable`, `sec:longdur`, `sec:flares`, `sec:speed`, `tab:null`, `fig:null`, `fig:det_mag`, `fig:det_snr`.
6. **Citation keys:** use D2's renamed referee keys (`jenkins2016`, not A's `jenkinsSPOC2016`; `stumpe2012`, `smith2012`, `stumpe2014`, `jenkins2010a/b`). Cite the NEA as `christiansen2025` (optionally with `akeson2013`); C's R3 block used `akeson2013` only.
7. **B's §4.5 draft has an internal inconsistency.** It still says thresholds should be calibrated "e.g. on inverted light curves", which B's own referee-check rules invalid for an asymmetric estimator. Replace that with "on transit-free light curves (and segment-scrambled copies)".
8. **B's letter sentence** "UMI does not improve detection at matched false-alarm rate" pre-states X1. Make it conditional on the outcome, as A's framing table does.
9. **One figure for Fig. 2:** C's three panels (left: Δd/σ vs d/σ; middle: relative error by Tmag; right: offset k(α) in σ units, which is B's panel). One script, reading X3/X4 JSON.
10. **Data paragraph** (D2) must also name the sector-1 SPOC 2-min light curves used by X1/X3/X4/X5. Their `PROCVER=spoc-5.0.10-20200904` can be shown from the local headers. Do **not** state a SPOC version for the deleted S6 files.
11. **One depth metric everywhere** (D2-R10a, C-R7, audit 08-7): signed per-star error. Report the median signed bias and the median |err|, and state how non-positive recoveries are handled (15.79 % and 11.26 % come from different subsets).

### 5.1 Front matter and abstract

- [L21](../overleaf/v2/preprint.tex#L21) title, [L52](../overleaf/v2/preprint.tex#L52) keywords: no change. Optional retitle under outcome B (DP4).
- [L40–44](../overleaf/v2/preprint.tex#L40-L44): replace the numbers (69×; 20.5 → 15.8 %; 14.6 → 4.2 %) with X4/X13 values. **N**: 69× is 63× in the stored JSON; the TESS cells have no source; Kepler 4.2 % used α = 2 although α = 3 is recommended. **(X4, X13)** *(2nd pass, [18](18-high-severity-recheck.md)): the Kepler 4.2 vs 14.6 % and K2 7.8 vs 20.3 % headlines regenerate exactly from the stated protocol on the local files ([_recheck/08-5.py](_recheck/08-5.py)). They need a committed script that saves per-star rows, not new values; only the TESS cells are unverifiable.)*
- [L44–48](../overleaf/v2/preprint.tex#L44-L48) **[R1, R12]**: use merged draft M6. Drop "confirms … most effectively" and "previously unfilled region". **(X1, X6)**

### 5.2 §1 Introduction

- [L59–67](../overleaf/v2/preprint.tex#L59-L67) **[R3, R4, R1, G2]**: merged draft M1. It adds `nea_pscomppars`, `christiansen2025`, `davenport2014`, `gunther2020`, `yu2019`, `tey2023`, `valizadegan2022/2023/2025`, and it also cites `kovacs2002` and `hippke2019tls`, which are already in the bib.
- [L73–78](../overleaf/v2/preprint.tex#L73-L78) **[R1, R4]**: merged draft M2.
- [L80–90](../overleaf/v2/preprint.tex#L80-L90): cite Welsch (`dennis1978`) at L81 and Savitzky–Golay (`savitzky1964`) at L84. Optionally add QLP detrending (`kunimoto2022qlp`, with D2's corrected wording). **N** ([08-6](08-paper-manuscript.md)): "GPs … minutes per star" at L86–88 is contradicted by the repo's own benchmark, so soften it.
- [L104–110](../overleaf/v2/preprint.tex#L104-L110) and [L157–162](../overleaf/v2/preprint.tex#L157-L162): **N** ([08-18](08-paper-manuscript.md)) "never contaminate" is overstated. **[R1]** A#5: "less able to exclude the very signals it should preserve".
- [L120–125](../overleaf/v2/preprint.tex#L120-L125) **[R1, R12]**: roadmap per merge rule 4.

### 5.3 §2 Algorithm

- [L131–135](../overleaf/v2/preprint.tex#L131-L135) **[R5]**: D1's verbal rule, with the edge sentence scoped to "the benchmarks reported here". Describe gap handling for what produced each number (DP19).
- [L194–206](../overleaf/v2/preprint.tex#L194-L206) Fig. 1 **[R16]**: new generator (C5); re-check the caption against the redrawn panels. **N** ([08-34](08-paper-manuscript.md)): the current figure has no source.
- §2.4 [L208–224](../overleaf/v2/preprint.tex#L208-L224): add `\label{sec:theory}`.
  - **N** ([08-20](08-paper-manuscript.md)): the breakdown-point claim at L210–213 comes from an unrecorded α = 1.5 Monte Carlo. Replace it with M3a.
    - *2nd pass ([06-22](06-benchmarks-paper-era.md), [18](18-high-severity-recheck.md)):* the shipped α = 2 estimator, offset-corrected, does break down at ≈40 %. The claim is unsupported, not false. An alternative to deleting it is to keep it, backed by a committed version of [_recheck/06-22b.py](_recheck/06-22b.py) with the breakdown metric defined net of the intrinsic offset. M3a (deletion) remains the fallback.
  - **[R1] #16 / N** ([07-20](07-figures-and-results.md)): efficiency at L213–215; use M3b.
  - **[R9, R6]**: offset and noise at L216–224, per merge rule 1. Delete "A bias correction lookup table is provided" unless C1/C3 make it true.
- §2.5 [L229–241](../overleaf/v2/preprint.tex#L229-L241):
  - **[R6]** L232–233: "≈1000 ppm per 2-min cadence, typical of our sample at T ≈ 9.6–10".
  - **[R1] #17** L237–239: qualify the recommendation (Table 4, DP5).
  - **[R9]** L239: "where the variability-dependent offset (Section 4.1) matters".
  - **N** ([08-11](08-paper-manuscript.md)): L230–231 says "|u| ≈ d/σ"; by the definition of u in §2.3 (the line above Eq. 2) it is u ≈ d/(c·s) ≈ d/(3.4σ). The quoted weights 0.83 and 0.41 are correct for d = σ (u = 0.297 gives w = 0.832 and 0.420 in [A_rc_are.out](referee/_scratch/A_rc_are.out)).
- §2.6 [L245–254](../overleaf/v2/preprint.tex#L245-L254) **[R8]**: D1's `unfold` paragraph. **N**: "319 MB vs 6.6 GB" has no source (re-measure or soften). "Identical results" for the fallback is false when NaNs are passed in ([02-1](02-umi-and-kernels.md)); write "identical on valid cadences".

### 5.4 §3 Validation

- **New `\paragraph{Data products.}` after [L258](../overleaf/v2/preprint.tex#L258)** **[R10b]**: D2's draft, with these changes:
  - cite SAP (`twicken2010`, `morris2020`) unconditionally;
  - drop "spoc-5.0.20";
  - add the S1 sentence (merge rule 10);
  - use Gilliland 2010 for Q2 short cadence, Van Cleve 2016 for K2, `guerrero2021` + `exofop` for TOIs, `thompson2018` + `nea_koi` for KOIs, and the MAST dataset DOIs.
  - TODO: confirm the KOI query date (2026-04-02) and the TOI export date (2026-03-11).
- §3.1 [L263–272](../overleaf/v2/preprint.tex#L263-L272) **[R10a]**: D2's metric definition and rewrite.
  - Drop "−1857 ppm" unless X3 measures it. B's analytic alternative is sourced and may be used instead: "an offset of 1.6σ after five iterations" (k = 1.636 for Gaussian noise; [B §R9 action 3](referee/B-baseline-bias.md#r9-constant-systematic-offset-of-451-ppm)).
  - Keep the "upper-RMS beats MAD" sentence (9.4 → 4.9 %) only if a UMI-with-MAD-scale variant is added to X4 and regenerates it. That variant is not in the current X4 design, so by default delete the sentence.
  - **N** ([08-1](08-paper-manuscript.md)): the "2,000 train / 10,000 test" framing has no committed script. Describe the α sweep that now produces Fig. 2 (X4). **(X4)**
- Fig. 2 [L274–285](../overleaf/v2/preprint.tex#L274-L285) **[R11, R9, R6]**: new three-panel figure and caption. Drop the "noise floor" line. Fix the caption, whose left panel actually plots error against injected depth with one line per α, not error against α (C-R11 action 3). **(X3, X4)**
- §3.2 [L287–303](../overleaf/v2/preprint.tex#L287-L303) **[R1, R12, R13, G1, N]**:
  - new title (merge rule 5);
  - L290–295 becomes "only α was tuned; W = 0.5 d and c = 5 are the wotan defaults". If S1 is used, add "disjoint from the tuning stars";
  - L297 "depth-preservation injection tests";
  - L300–302: radii for a Sun-like host (D1-R13);
  - add G1's box-estimator sentence.
- Tables 1–2 [L306–350](../overleaf/v2/preprint.tex#L306-L350) **[R7, R13, R11, R6, N]**:
  - regenerate from X4 with committed scripts (**N**, [08-4](08-paper-manuscript.md));
  - add an R_p row (R☉ reference);
  - captions per D1-R13, with C-R11's "per-star depth uncertainty (≈40–50 ppm)" replacing "noise floor";
  - Kepler scatter ≈320–400 ppm per 30 min, not "~100 ppm". **(X4)**
- [L352–366](../overleaf/v2/preprint.tex#L352-L366) regime paragraph **[R7, R11, N]**: rewrite around per-cadence d/σ. The current text contradicts the tables ([08-4](08-paper-manuscript.md)). **(X4)**
- Fig. 3 [L368–378](../overleaf/v2/preprint.tex#L368-L378) **[R15, R13, R16]**: D1's caption, with the Jupiter bound at 0.46 R☉. Keep "lowest error at 0.05–0.3 %" only if X4 reproduces it. **(X4)**
- Fig. 4 [L380–389](../overleaf/v2/preprint.tex#L380-L389) **[R13, R1]**: "(a 3.4 R⊕ planet for R★ = 1 R☉)"; "smallest depth error" (A#8). **N**: re-source 69×/113× (X13).
- §3.3 [L391–420](../overleaf/v2/preprint.tex#L391-L420) **[R12, R10b, R3, R1]**:
  - new title and label;
  - L393–397: D2's replacement (ExoFOP TOIs; 696 LC + 25 Q2 SC Kepler planets);
  - L402–409: numbers from X6, reporting fixed and matched windows;
  - Fig. 5 caption: D1's version (425 / 377; Kepler 390 of 721; TESS 35 vs 38; "a test of depth preservation, not of detection");
  - regenerate the figure with the 07-1 fix. **(X6)**
- **New §3.x "Transit Detection: Injection–Recovery Across Magnitude"** after [L420](../overleaf/v2/preprint.tex#L420) **[R2, R1]**:
  - use A's skeleton with keys renamed, plus the PDC citations, a note that injections are made post-PDC, and outcome wording from the A/B/C table;
  - cite `kreidberg2015`, `claret2017`, `claret2011` and `christiansen2020` (verified BibTeX in [A §A7](referee/A-detection.md#a7-verified-bibtex-crossref-content-negotiation-curl--lh-accept-applicationx-bibtex-httpsdoiorgdoi));
  - if a S6 bridge is not run, report X2 and say the April runs are superseded (DP-A3). **(X1, X2)**
- §3.4 [L422–435](../overleaf/v2/preprint.tex#L422-L435) **[R10a, R10b]**:
  - "for transits injected at 0.1 % depth" wording;
  - L431–435: Q2 is short cadence (956 stars); "4.2–5.2 % for the long-cadence quarters (3.7 % for short-cadence Q2)".
  - Fig. 6 [L437–448](../overleaf/v2/preprint.tex#L437-L448): regenerate from X4. **N** ([07-2](07-figures-and-results.md)): the current arrays are hard-coded. *(2nd pass: the literals reproduce on independent Kepler Q5 and K2 C5 subsets, e.g. Q5 at 0.1 %: 3.9/13.7/7.3 vs 4.2/14.6/8.6, so this is a provenance fix, not a correction. `multi_mission.json` is stale; do not cite it.)*
  - Fig. 7 caption [L453–456](../overleaf/v2/preprint.tex#L453-L456): Q2 cadence.
- §3.5 [L460–483](../overleaf/v2/preprint.tex#L460-L483) **N** ([08-10](08-paper-manuscript.md)): 154 stars/s has no log (the highest logged rate is 87.5); the comparison is not like-for-like. Re-measure (X13) or soften. The Table 3 "full pipeline" includes the SAP-based Track B; keep D2's Track B sentence only if that timing is kept.

### 5.5 §4 Discussion

- §4.1 [L490–502](../overleaf/v2/preprint.tex#L490-L502) **[R14, R9]**: merged draft M4; `\label{sec:variable}`; add `mcquillan2014` (ADS export TODO). **(X4 variability split)**
- **New subsection "Flares and Other Positive Excursions"** after L502 **[R4]**: D1's paragraph as corrected (cross-reference `sec:theory`; "only the part above c·s is rejected"; the scale is more flare-sensitive than the MAD). Optionally quote the synthetic numbers (X11).
- §4.2 [L504–513](../overleaf/v2/preprint.tex#L504-L513) **[R3]**: C's "Transit Duration and Window Length" rewrite (511-cadence cap: 0.71 d at 2 min, 10.4 d at Kepler long cadence), with [X]/[Y] from X5 or deleted. **(X5)**
- §4.3 Table 4 [L521–535](../overleaf/v2/preprint.tex#L521-L535) **[R1, R3, R9]**: merged draft M5.
- §4.4 [L543–544](../overleaf/v2/preprint.tex#L543-L544) **[R1]**: "outperforms biweight in depth recovery".
- §4.5 [L546–560](../overleaf/v2/preprint.tex#L546-L560) **[R17, R9, R1]**: B's "Baseline Offset and Detection Statistics" block, with merge rules 7–8, the X3 values in place of [TBD], and `tab:null` / `fig:null`.
  - Add `jenkins2002`, `jenkins2002b` and optionally `jenkins2010tps`. **TODO:** the 7.1σ wording in Jenkins, Caldwell & Borucki (2002) is not yet verified against the full text. **(X1, X3)**
- §4.6 [L562–570](../overleaf/v2/preprint.tex#L562-L570) **[G1]**: add C's "Detrending for Search versus Characterisation" subsection after L570: Hippke et al. 2019 §V.4; "the `umi_detrend` function supports masking"; `espinoza2019` (ADS export TODO). **N**: the GP speed claim ([08-6](08-paper-manuscript.md)).
- §4.7 [L572–589](../overleaf/v2/preprint.tex#L572-L589) **N**: "69×" (X13); "accuracy improvement" becomes "depth-preservation improvement".
- §4.8 [L591–610](../overleaf/v2/preprint.tex#L591-L610) **[R18, G2, R6, N]**:
  - L593–601: per-cadence argument ("advantage depends on per-cadence d/σ"; TESS ≈900–1000 ppm per 2 min, Kepler ≈320–400 ppm per 30 min). "Grows with precision" is contradicted by [C E4c](referee/C-noise-timescales.md#e4--known-planet-errors-re-binned-r7-r3).
  - L603–610: C's corrected PLATO paragraph (`rauer2025`).
  - Append D2's G2 paragraph (Faint Star Search 10.5 < T ≤ 13.5; T16; RAVEN via `hadjigeorghiou2025` + `lafarga2026`; "not tested here" updated to point at §3.x).

### 5.6 §5 Conclusion, acknowledgements, bibliography

- [L616–623](../overleaf/v2/preprint.tex#L616-L623): check "require no additional computational cost" against the efficiency cost; add one sentence on the offset and efficiency trade-off.
- [L625–631](../overleaf/v2/preprint.tex#L625-L631) **[R1, R13]**: A#14 (corrected) plus D1's radii. Keep the regime numbers only if X4 regenerates them. **(X4)**
- [L633–637](../overleaf/v2/preprint.tex#L633-L637): `rauer2014` → `rauer2025`.
- [L639–644](../overleaf/v2/preprint.tex#L639-L644) **[R1, R17]**: delete future-work item (1); use A#15 ("end-to-end completeness with production pipelines and ML vetters"). Item (3), hierarchical extensions, is a neutral future-work mention. Keep it only as that one clause, with no H-UMI description or results (UMI-only scope), or drop it.
- [L646–648](../overleaf/v2/preprint.tex#L646-L648) **N** ([08-23](08-paper-manuscript.md)): "all validation results are at GitHub" is not true today. Make it true (commit the X-scripts and results) or reword.
- Acknowledgements [L650–655](../overleaf/v2/preprint.tex#L650-L655) **[R19]**: D2's block (referee text verbatim; K2 in MAST's wording; NEA; ExoFOP). Add `\software{}` (PyTorch, NumPy, SciPy, Astropy, astroquery, wotan, Matplotlib; plus TLS and batman if X1 runs); optionally `\facilities{}`. Remove `lightkurve`.
- **Bibliography** ([consolidated BibTeX](referee/D2-citations-acks.md#consolidated-bibtex-paste-into-referencesbib), plus the A, B, C and D1 appendices):
  - **R10:** `jenkins2016`, `stumpe2012`, `smith2012`, `stumpe2014`, `jenkins2010a`, `jenkins2010b`, `gilliland2010`, `vancleve2016`, `guerrero2021`, `thompson2018`, `christiansen2025`, `twicken2010`, `morris2020` (**ADS export required; the only unverifiable entry**), `mast_tess_lc`, `mast_kepler_lc`, `mast_k2_lc`, `nea_koi`, `exofop`. **Not** `caldwell2020`: no FFI data is used.
  - **R19:** `astropy2013/2018/2022`, `harris2020`, `virtanen2020`, `hunter2007`, `ginsburg2019`.
  - **G2:** `kunimoto2021`, `kunimoto2022`, `roth2026`, `hadjigeorghiou2025`, `lafarga2026`, `yu2019`, `tey2023`, `valizadegan2022/2023/2025`; optionally `kunimoto2022qlp`.
  - **R2:** `kreidberg2015`, `claret2017`, `claret2011`, `christiansen2020`.
  - **R17:** `jenkins2002`, `jenkins2002b`; optionally `jenkins2010tps`.
  - **R3:** `nea_pscomppars`.
  - **R6:** `sullivan2015` and optionally `stassun2018`. **TODO:** an arXiv entry for Stassun et al. 2017, arXiv:1706.00495v3 (the noise polynomial exists only in v1–v3; BibTeX not yet exported).
  - **R14:** `mcquillan2014`. **R18:** `rauer2025`. **G1:** `espinoza2019`. **R4:** `davenport2014`, `gunther2020`.
  - **Methods:** `dennis1978`, `savitzky1964`, `beaton1974`.
  - **Fixes to existing entries:** `hippke2019` title ("W{\=o}tan … Detrending"); `ricker2015` title; `pytorch2019` eprint; delete `lightkurve2018`; `hampel1986` DOI (optional).
  - **ADS BibTeX exports still TODO:** `morris2020`, `sullivan2015`, `mcquillan2014`, `rauer2025`, `espinoza2019`. ADS rejected anonymous requests.

### 5.7 Merged LaTeX drafts

These resolve cross-cluster overlaps. All facts are cluster-verified.

**M1: Intro ¶1 plus a new ¶1b** (replaces [L59–67](../overleaf/v2/preprint.tex#L59-L67); from C-R3, D1-R4, A#2 and D2-G2):

```latex
The detection of exoplanet transits in photometric time series requires
removing stellar and instrumental variability (the ``trend'') while
preserving the transit signal. A filter that follows variations on
timescales comparable to the transit duration absorbs part of the transit
into the trend, biasing the measured depth low and, for signals near the
detection threshold, lowering the detection statistic. A good detrending
method must also not be pulled by short-lived brightenings or isolated
artefacts---stellar flares, which are always positive and typically consist
of an impulsive rise followed by a contiguous, decaying tail lasting minutes
to hours \citep{davenport2014,gunther2020}, and single-cadence events such
as cosmic-ray hits---and, crucially, must not absorb transit dips with
depths of 0.01 to 5\%. For sliding-window filters, \citet{hippke2019} found
that a window of about three times the transit duration $T_{14}$ preserves
the transit while still removing variability on longer timescales. Observed
transit durations are concentrated at short values but span a wide range:
of the 4,645 confirmed transiting planets with a tabulated duration in the
NASA Exoplanet Archive Planetary Systems Composite Parameters table
\citep[accessed 2026 September 22;][]{christiansen2025,nea_pscomppars}, the
median duration is 3.1~h, 90\% are shorter than 6.6~h and 99\% shorter than
13.3~h, while the longest is 53.6~h. The window length must therefore be
matched to the longest transit duration of interest
(Section~\ref{sec:longdur}) rather than fixed at a single timescale.

The detrended light curve is the common input to matched-filter transit
searches such as box least squares \citep[BLS;][]{kovacs2002} and transit
least squares \citep[TLS;][]{hippke2019tls}, to machine-learning vetting
classifiers such as Astronet \citep{yu2019,tey2023} and ExoMiner
\citep{valizadegan2022,valizadegan2023,valizadegan2025}, and to the folded
and unfolded light-curve plots used in manual vetting, so distortions
introduced at this stage propagate to all of these downstream products.
```

**M2: L73–78** (from A#3 and D1-R4, with D1's optional cosmic-ray justification):

```latex
However, the standard biweight treats upward and downward deviations
symmetrically. This is suboptimal for preserving transit depths because
transit dips are \emph{always} below the continuum, whereas the excursions a
detrender must ignore are either strictly positive and extended in time
(flares) or isolated single-cadence events that can have either sign (e.g.\
cosmic-ray hits, which can produce negative excursions when they strike
background pixels, and instrumental artefacts such as momentum dumps). A
symmetric estimator gives nearly full weight to shallow transit dips,
causing the trend to partially absorb the transit signal.
```

**M3: §2.4, first two sentences** (replaces [L210–215](../overleaf/v2/preprint.tex#L210-L215). The efficiency values are from the quadrature in [A_rc_are.out](referee/_scratch/A_rc_are.out), with a Monte Carlo of the 5-iteration code giving 0.82 and 0.43 ([07-20](07-figures-and-results.md)). No cluster had drafted this text.)

```latex
% M3a (breakdown claim removed: its source is an unrecorded alpha=1.5 simulation, audit 08-20)
UMI inherits the bounded influence function and redescending behaviour of
the Tukey bisquare \citep{tukey1977,hampel1986}.
% M3b (replaces the ``approximately 95%'' efficiency sentence)
The asymmetry has a cost in statistical efficiency. With $c=5$ and
$s=0.6745\,\hat\sigma_{\rm upper}$, i.e.\ a rejection threshold of
$\approx3.4\sigma$ for Gaussian noise, the asymptotic relative efficiency of
the location estimate at the Gaussian model is $\approx0.84$ for the
symmetric bisquare ($\alpha=1$) but $\approx0.44$ for $\alpha=2$, so at a
given window length the UMI trend is noisier than the biweight trend
(Section~\ref{sec:detection} tests whether this affects detection).
% then: B's R9 offset block (Variant A or B) + C's R6 noise-reference sentence (merge rule 1)
```

**M4: §4.1** (replaces [L490–502](../overleaf/v2/preprint.tex#L490-L502); from C-R14 and B-R9 action 6):

```latex
\subsection{Variable Stars}
\label{sec:variable}
The default $\alpha=2$ shifts the detrended baseline by about $-0.4$ times
the per-cadence scatter of each light curve (Section~\ref{sec:theory}). The
``variable'' class of our original analysis, selected by a raw scatter
above 1\%, still scatters by $\approx$1.7\% after detrending, i.e.\ it is
dominated by short-timescale noise from faint stars, and its median offset
($\approx-7200$~ppm, against $-340$~ppm for the quiet light curves) follows
the same noise-proportional law. Residual stellar variability inside the
window can add a further, time-dependent offset, because variability dips
are down-weighted like transits: for a synthetic light curve with
$\sigma=1000$~ppm and 1\% sinusoidal modulation at $P_{\rm rot}=2$~d, the
median level is $-1671$~ppm at $\alpha=2$ (compared with $-399$~ppm without
modulation and $-156$~ppm at $\alpha=1$), and $-413$~ppm after the
in-estimator correction [Variant A only]. [Measured effect on real light
curves from the variability split of Section~X; delete if none is found.]
Such variability is common: at least 7\% of Kepler main-sequence targets
show rotational modulation with a 5--95th-percentile amplitude above 1\%
\citep[9,352 of 133,030 stars;][]{mcquillan2014}, and in our sample of 2,735
Kepler quarter~5 light curves 10\% have a 5--95th-percentile range of
6.5-h-binned PDCSAP flux above 1\% (PDC can attenuate long-timescale
astrophysical signals, so these fractions refer to variability that
survives PDC). For such targets we recommend $\alpha=1$ (symmetric
bisquare), or a variability-aware choice of $\alpha$.
```

**M5: Table 4** (replaces [L525–534](../overleaf/v2/preprint.tex#L525-L534); from A#11/#12, C-R3 and B-R9):

```latex
\begin{tabular}{lccl}
\hline
Use case & $\alpha$ & $c$ & Window \\
\hline
TESS light curves (default)   & 2.0 & 5.0 & 0.5~d if $T_{14}\lesssim4$~h, else $3\,T_{14,\max}$ \\
Kepler / high-precision data  & [2.0 or 3.0: X4] & 5.0 & same rule \\
Variable stars                & 1.0 & 5.0 & same rule \\
Maximum depth preservation    & 10.0 & 2.5 & same rule \\
% only if X7 shows alpha = 1 matches the biweight's detection efficiency (DP5):
% Blind transit search        & 1.0 & 5.0 & same rule \\
\hline
\end{tabular}
```

**M6: abstract, from "Implemented as…"** (replaces [L39–48](../overleaf/v2/preprint.tex#L39-L48); from A#1 corrected, D1-R12 and 08-C1):

```latex
Implemented as a fused HIP/CUDA GPU kernel, UMI detrends [N]$\times$ faster
than the \texttt{wotan} biweight implementation \citep{hippke2019} [X13],
while reducing the depth recovery error for transits injected at 0.1\%
depth from [a]\% to [b]\% on TESS \citep{ricker2015} and from [c]\% to [d]\%
on Kepler \citep{borucki2010} [X4]. On [802] confirmed planets UMI yields
the depth closest to the catalogue value for [425 (53\%)] [X6]. In a blind
transit search (TLS) of limb-darkened transits injected into TESS light
curves spanning $T\approx7$--15, UMI-detrended light curves yield a
detection efficiency [OUTCOME A: statistically indistinguishable from /
B: $X$ percentage points below / C: regime-limited statement] that of the
biweight at matched false-alarm rates [X1]; its benefits for transit
surveys are therefore depth fidelity and throughput. [Use ``potential''
only if X1 is not in the paper.]
```

---

## 6. Decision points and risks

### 6.1 Decisions (recommendation in bold)

| # | Decision | Options | Recommendation | Blocks | Cluster ref |
|---|---|---|---|---|---|
| DP1 | Run new experiments | text-only / X2 only / X1 core + X2–X6 | **X1 TESS core + X2 + X3 + X4 + X5 + X6.** R2 explicitly asks for injection **and** detection; X2 alone does not satisfy it | everything in §3.x and §4.5 | A-D1 |
| DP2 | Offset fix | V2 (in-estimator k·σ_upper) + renormalisation / renormalisation only / neither | **V2 + per-segment renormalisation, default on.** It is the only tested variant that removes the global offset, the σ-step and the rotator artefacts. Cost: 1.3–2.6 points of depth at d ≈ σ, and every UMI table and figure must be re-generated | C1–C3; all X runs | B-D1/D2 |
| DP3 | TESS data | S1 local / re-download S6 | **S1 for all new and re-generated TESS results** (local, header magnitudes, disjoint from α tuning). The headline numbers then change and must be explained in the letter. Optional: X9 (200-star S6 bridge). Re-downloading the exact 1,000-star S6 list (IDs recoverable from `fig1_ld_injection.json`, ≈2 GB) only for strict Table 1 continuity; MAST now serves spoc-5.0.20, so an exact reproduction is not guaranteed | X1, X3, X4, X5 | A-D2, B-D5, C-1 |
| DP4 | Framing and pre-registration | decide after the run / pre-register now | **Pre-register the primary metric and write outcome A/B/C text now**; drop "potential" once X1 is in the paper | abstract, §3.x, conclusion, letter | A (framing table) |
| DP5 | α = 1 and 1-d window ablations; use-case settings | none / BLS-mode / TLS | **α = 1 in BLS mode at minimum.** If it matches the biweight, recommend α = 1 for blind search and α = 2 for depth measurement (Table 4 row) | Table 4, outcome-B text | A-D4, B-D3 |
| DP6 | Kepler detection arm | TESS only / plus Q5 arm | TESS core required. **Q5 arm if compute allows** (the Kepler headline is the strongest depth claim); X2 covers Kepler real planets regardless | — | A-D5 |
| DP7 | Search statistic | TLS / BLS | **TLS primary, BLS for ablations**; never mix within one comparison | X1 | A-D6 |
| DP8 | Iterations | 5 (k = 0.408) / converge (k = 0.429) | **Keep 5 as shipped**; state k for n_iter = 5; note that aggressive mode is far from convergence (1.64 vs 9.48) | C1 constants | B-D4 |
| DP9 | α = 2 default for variables | keep / change | **Keep α = 2 for quiet stars; recommend α = 1 for variables**; revisit after the X4 split | §4.1, Table 4 | B-D3 |
| DP10 | Known-planet windows | fixed only / matched as well | **Report both** (X6, from cache) | §3.3, Fig. 5 | C-2 |
| DP11 | Fig. 2 redesign | keep / three-panel | **Three-panel (d/σ, Tmag, k(α))** | C5 | C-3 |
| DP12 | Kernel window cap (511) | lift / bin / state | **State it now**; change code after the revision | §4.2, §4.8 | C-4 |
| DP13 | §4.8 length | keep / shorten | **C's rewrite + G2 paragraph**; drop "nearly perfect depth preservation" | §4.8 | C-5 |
| DP14 | Reference star | R☉ / 0.5 R☉ / both | **R☉, with a one-line 0.5 R☉ scaling** | Tables 1–2, Fig. 3 | D1-1 |
| DP15 | Fig. 3 band | remove / relabel | **Remove**; add a top R_p axis | C5 | D1-2 |
| DP16 | Flare text | qualitative / quantitative | **Qualitative**; quantitative only with X11 | §4 flare subsection | D1-3 |
| DP17 | LaTeX class | aastex631 two-column / openjournal | **Check OJAp's current class before final layout** (TODO). In one-column `openjournal`, Fig. 7 needs `width=0.5\textwidth` | layout | D1-4 |
| DP18 | Rename §3.2 | yes / no | **Yes** | titles | D1-5 |
| DP19 | Gap handling in the R5 sentence | describe library / describe benchmarks | **Describe what produced each reported number**; the new X runs use segments | §2 | D1-6 |
| DP20 | SAP citations | conditional / always | **Always** (resolved on referee-check) | bib | D2-1 |
| DP21 | Kepler "Q2" | relabel as SC / re-run LC | **Relabel**, and quote the long-cadence-only range (4.2–5.2 %) | §3.4, Fig. 7 | D2-2 |
| DP22 | Data description placement | `\paragraph` / new subsection | **Unnumbered `\paragraph`** (keeps the referee's section numbers valid) | §3 | D2-3 |
| DP23 | "The authors" in the verbatim acknowledgement | verbatim / singular | Verbatim is safest; singular with a note is also fine | ack | D2 (R19) |
| DP24 | KOI and TOI dates | — | **Confirm 2026-04-02 (KOI) and 2026-03-11 (TOI export)** | data paragraph | D2 TODO |
| DP25 | Single depth metric | per-star median \|err\| / \|median − d\|/d / signed | **Signed per-star error; report median signed bias and median \|err\|** | Tables 1–2, Fig. 2 | C-R7, D2-R10a |
| DP26 | Speed claims (N) | re-measure / soften | **Re-measure with a committed script (X13)**; otherwise remove the multipliers from the abstract and G2 text | abstract, §3.5, §4.7–4.8 | 08-10 |

### 6.2 Framing if detection is null or negative

- **Outcome A (neutral; CI within about ±2 pp).** Write "no detectable penalty (Δ ≥ −X pp at 95 %)", not "no penalty". UMI is then the fast, depth-preserving detrender that survey-scale first passes can use.
- **Outcome B (UMI slightly worse near threshold).** The April fixed-threshold results point this way, but at the pre-registered FAP ≈ 1 % it is about as likely as A (the S6 ROC ties at ≤ 3.5 % FAP; see the bottom line). Report the size.
  - Write "consistent with the lower efficiency (≈10 % more 3-h noise)". Write "because" only if the α = 1 ablation closes the gap.
  - Reposition α = 2 as the setting for depth measurement and characterisation. If X7 shows parity, recommend α = 1 (symmetric bisquare with upper-RMS scale) for blind searches.
  - Optional retitle: "…Asymmetric Robust Estimator for Depth-Preserving Photometric Detrending".
- **Outcome C (gain in some regime).** Report only that regime, with CIs, and do not generalise.
- **In every case:**
  - Present the known-ephemeris MES "win" only as a depth statistic.
  - Report the April blind-search results as superseded, not hidden (selective-reporting risk; v2 already dropped unfavourable depth columns, [08-12](08-paper-manuscript.md)).
  - The ML-vetter benefit (Astronet, ExoMiner) is untested, and those classifiers would need retraining. Keep it as potential only.
- **What the paper can still claim with evidence:**
  - GPU throughput, once re-sourced;
  - better depth retention, most clearly at a per-cadence depth-to-noise ratio of ≈1–10. That range is preliminary: it comes from the known-planet re-binning against catalogue depths ([C E4c](referee/C-noise-timescales.md#e4--known-planet-errors-re-binned-r7-r3)). Quote a range only after X4 measures it (C-R7 referee-check);
  - tolerance of undersized windows. Cluster C's simulation suggests this comes partly from the upper-RMS scale rather than from α; X7 would test it;
  - an honest characterisation of the costs: efficiency, offset, flare-inflated scale.

### 6.3 Where to push back, respectfully and with evidence

- **R5.** "|1" is a bitwise OR that makes W odd (360 → 361, 24 → 25). It is not a minimum of one cadence. Agree that the notation was obscure, and replace it.
- **R11.** Clarify that the *absolute* deficit is roughly constant (≈90–150 ppm for α = 2 over 0.05–5 %), so the relative error scales as 1/d. It is not counter-intuitive once stated in ppm. Agree with the referee's noise and magnitude point.
- **R17.**
  - BLS and median-referenced statistics are *exactly* invariant to a constant offset. So the original intuition held for those, and only for the global part.
  - Agree fully for fixed-baseline filters, TLS on raw output, and the time-variable part.
  - On "zero-mean, unit-variance": the design goal applies to whitened matched filters. With a white per-cadence σ, *no* detrender gives unit variance on real light curves (SD 1.1–1.3; ≈40 % of stars exceed 7.1). Hence the duration-matched arm (X3 vi) and empirical thresholds.
- **R10(d).** Caldwell et al. 2020 is not cited because no FFI light curves are used.
- **G2.** "Hadjigeorghiou et al. 2026" exists only as arXiv:2509.17645 (2025); cite it together with Lafarga et al. 2026 (MNRAS 548, stag512).
- **R2 scope.** The "full magnitude range" is covered for the SPOC 2-min target population (T ≈ 7–15, with optional <7 and 15–16 bins). Fainter FFI-only stars are outside the products this paper uses. Say so rather than silently omitting them.
- **R3 (mild).** Clarify that the default window is 0.5 d (W = 361), so "timescales longer than approximately 6 hours" in the introduction was a loose statement rather than a property of the filter. Agree with the substance: the window must scale with the longest transit duration searched.

### 6.4 Risks

- **Data loss.** The caches that X2, X3 and X6 need exist in one uncommitted copy (X0). Several April scripts overwrite results with empty files when re-run ([10-12](10-benchmarks-stress-tiers.md), [12-2](12-hier-benchmarks-1.md), [14-1](14-hier-benchmarks-3.md)). Do not re-run them in place.
- **Compute uncertainty.** TLS throughput is uncertain by about 2× (5.9–10.7 h for the X1 core). Pilot first, and schedule overnight.
- **Kernel drift.** The HIP source is a hand-maintained copy. C1 must be made in both copies, and the parity tests must pass on the ROCm machine before any GPU run.
- **Headline numbers move.** DP2 and DP3 change Table 1, Fig. 3 and the abstract. Explain this in the letter's "other changes" section.
- **Known-planet advantage may shrink** under matched windows (X6).
- **The correction adds a little noise.** C1 adds per-window noise (the median time-variable part rose from 0.69 to 0.73 of the white 3-h error on TESS in the prototype). It could slightly reduce X1 efficiency, which X1 will measure.
- **Unverified items:**
  - the 7.1σ wording in Jenkins et al. 2002;
  - SPOC TPS behaviour under a constant offset (avoid "TPS-style" wording);
  - `morris2020`;
  - ADS exports;
  - OJAp's current LaTeX class.
- **Second-round exposure.** Any number left without a committed script (Tables 1–2 TESS cells, the Fig. 3/4/6 arrays, 154 stars/s, 319 MB, −1857 ppm) is a target. The audit recommends a `\newcommand` macro file generated from `results/*.json` ([08 improvements](08-paper-manuscript.md)).

---

## 7. Suggested order of work

| Phase | Days (working) | Work | Compute running |
|---|---|---|---|
| 0: safeguard and decide | 0.5 | X0 backups; decide DP1–DP5, DP25; pin the environment; write the pre-registration note | — |
| 1: code and quick wins | 1–3 | **Code:** C1–C3 plus tests and kernel parity on ROCm; C4 harness plus a 50-run TLS pilot. **In parallel, text that needs no new numbers:** R4, R5, R6, R8, R10a/b, R12, R13, R14 (except the X4 sentence), R15, R18, R19, G1, G2, bibliography, efficiency fix (M3), merged intro (M1–M2), R1 wording except the outcome sentences. Port the figure style (C5) and the code that does not need new numbers (Fig. 1 generator; Fig. 5 code with the 07-1 fix and stored tie order, re-rendered from X6 in phase 3) | pilot; X6 and X2 (≤ 1 h, from cache) once C1–C3 and parity pass, since every X run uses the DP2 estimator |
| 2: long runs | 3–6 | Launch X1 TESS core plus null-only stars (overnight), then X3, X4, X5; optional X7/X8 on the second night | ≈10–18 h core; +10–18 h optional with X7 in BLS (≈18–33 h all-TLS) |
| 3: analysis | 6–9 | Efficiency, ROC and S/N₅₀ figures; null table and figure; new Tables 1–2 and Fig. 2; Figs. 3, 4 and 6 from JSON; fill every [TBD]; choose outcome wording A/B/C | reruns only if needed |
| 4: integrate | 9–12 | §3.x, §4.5, §4.1, §4.2, abstract and conclusion; compile; clean BibTeX warnings; numbers-from-JSON pass; response letter from the skeleton below | — |
| 5: self-review | 12–14 | Referee-style re-check of the revised PDF against this plan; verify every number has a script; OJAp class check | — |

Commits, pushes and resubmission are your decisions at each step.

---

## 8. Response-letter skeleton (headings and one-line stances only)

- **Opening and summary of changes.** Thank the referee. Major changes:
  1. transit-detection injection–recovery experiment across TESS magnitudes;
  2. baseline offset characterised as ≈ −0.4σ and removed inside the estimator [DP2 Variant B: removed by renormalisation], with a null-statistics analysis;
  3. magnitude-stratified depth analysis;
  4. corrected text and figures;
  5. data products, citations and acknowledgements.
- **General remark: joint limb-darkened fit (G1).** Agree. UMI is a search-stage detrender; final parameters should come from a joint fit, or with transits masked from the trend. New subsection, and masking via `umi_detrend`.
- **General remark: massive searches and classifiers (G2).** Agree. BLS, TLS, Astronet and ExoMiner are now cited as downstream consumers, and the Faint Star Search, T16 and RAVEN as potential beneficiaries of throughput. Detection-yield benefit is stated as untested (RAVEN cited as arXiv 2025 plus Lafarga et al. 2026).
- **R1.** Agree. Every statement implying a detection gain was rephrased (list given), and "injection–recovery" now refers only to detection. The new detection experiment reports [outcome].
- **R2.** Agree and extend. Tested directly: T ≈ 7–15, limb-darkened injections, false-alarm-matched thresholds from null light curves. [Outcome.] [Outcome A or B only:] The result is consistent with the referee's reasoning: the depth gain at threshold S/N is small, while the lower efficiency adds noise on transit timescales [keep this clause only if the X1 decomposition confirms it].
- **R3.** Agree. The NEA duration distribution is quoted (P90 6.6 h, max 53.6 h), and the ≈3·T14 window rule adopted. The window–duration trade-off is quantified, and the 0.5-d default is stated as appropriate for T14 ≲ 4 h.
- **R4.** Agree. Flares are described as positive, extended events; a limitation paragraph says UMI adds no flare robustness and that flares inflate its scale estimate.
- **R5.** Thank the referee. The notation is replaced by a verbal rule with worked examples. Clarify that "|1" was a bitwise OR that makes W odd, not a minimum length.
- **R6.** Agree. "Light curves" is used; every noise figure now has a timescale (1000 ppm per hour at T ≈ 12.8; ≈200 ppm at T = 10), checked against our SPOC CDPP.
- **R7.** Agree. Depth recovery is now stratified by TESS and Kepler magnitude, with per-light-curve noise and variability, and shown against per-cadence depth-to-noise ratio.
- **R8.** Agree. Plain-language description of `unfold` and why materialising it multiplies memory.
- **R9.** Agree; "constant" was wrong. The offset is ≈ −0.41σ of each light curve's noise, and the old figure was a population median (reproduced as −444 ppm). It is now removed inside the estimator [or: renormalised].
- **R10.** Agree. "0.1 %" is the injected depth, and the metric is defined once. A data-products paragraph cites SPOC, PDC, SAP and Kepler SOC (plus short cadence and K2). No FFI data, so Caldwell et al. 2020 is not cited. TOI provenance is corrected to ExoFOP, and Q2 relabelled as short cadence.
- **R11.** Respectfully clarify and agree. The absolute deficit is roughly constant and scales with noise, so the fractional error scales as noise/depth and depends on magnitude. The figure is redrawn, and UMI's small deep-transit floor is disclosed.
- **R12.** Agree. Renamed "Depth Preservation for Confirmed Planets"; the caption and labels were updated and a counting error in the per-mission panel corrected.
- **R13.** Agree; the label was incorrect. The reference star is R☉ (1000 ppm = 3.4 R⊕), with an R_p row and an M-dwarf scaling. The 5 ppm column is confirmed as Moon-sized.
- **R14.** Agree. ≥ 7 % (McQuillan et al. 2014) and ≈10 % (our Q5 measurement). Our former "variable" class was noise-selected; this is corrected.
- **R15.** Agree. The band is removed and an R_p axis added for R☉; as the referee notes, a Neptune transiting the Sun gives ≈0.12–0.13 % (0.125–0.127 % depending on the adopted Neptune radius), not 0.5 %.
- **R16.** Agree. All figures are redrawn at print size, so text is 7–9 pt (previously as small as 3 pt).
- **R17.** Agree, with one clarification: BLS-type statistics are invariant to a constant offset. The offset does bias fixed-baseline statistics as k√(N_tr·n_d), and TLS on raw output. It is now corrected, and a null analysis reports mean and dispersion against N_tr under both normalisations; thresholds are calibrated empirically. [Outcome sentence conditional on X1/X3.]
- **R18.** Agree. PLATO P1 (V ≤ 11, ≥ 15,000 stars, < 50 ppm in 1 h, 25 s) and P5 (V ≤ 13, ≥ 245,000 stars, 600 s) are named from Rauer et al. 2025. The cadence is corrected, and the argument is made per cadence.
- **R19.** Agree. The requested acknowledgements are included verbatim, plus K2/MAST, NEA, ExoFOP and a software list; the unused `lightkurve` credit is removed.
- **Other changes made for correctness (transparency list):**
  - efficiency statement corrected (0.44, not 0.95);
  - Tables 1–2 and Figs. 3, 4 and 6 re-generated with committed scripts;
  - α-tuning description corrected (overlap, and which parameters were tuned);
  - Fig. 5 counting error fixed;
  - speed figures re-measured [or softened];
  - "noise floor" terminology;
  - bibliography completed.

---

## Evidence appendix

### E1. New check for this plan: the cached planet light curves are the Fig. 5 light curves

- **Question.** Can X6 (matched-window known-planet re-run) and X10 (G1 masking test) run without MAST downloads? Cluster C assumed the TESS known-planet light curves must be re-downloaded.
- **Method.** [final_kp_cache_identity.py](referee/_scratch/final_kp_cache_identity.py) does three things:
  1. It rebuilds the planet list with the shared loader logic of [rerun_planets.py](../benchmarks/rerun_planets.py) and [real_planet_tls_recovery.py](../benchmarks/real_planet_tls_recovery.py): TOI "KP" rows (first row per TIC) and KOI CONFIRMED rows. Both scripts share the same quality mask (bitmask 3455 or `SAP_QUALITY == 0`), and both call `wotan.flatten(method='biweight', window_length=0.5)`.
  2. It recomputes the stored depth metric, median(out) − median(in), on the cached `det_biweight_*` and `det_umi_*` arrays.
  3. It compares the result with `results/known_planet_recovery_all.json`.

  The KOI ephemerides come from an NEA TAP query run on 2026-09-23: [final_koi_ephem.csv](referee/_scratch/final_koi_ephem.csv), 2,748 rows.
- **Result** ([.out](referee/_scratch/final_kp_cache_identity.out)):

```
records 949  rebuilt planets 949  unmatched names 0
cached TESS LCs 82  cached Kepler LCs 642
biweight: compared 845, |diff|<=0.15 pp: 843 (99.8%), median |diff| 0.00 pp, p90 0.00 pp, max 0.2 pp
UMI     : compared 839, |diff|<=0.15 pp: 838 (99.9%), median |diff| 0.00 pp, p90 0.00 pp, max 0.2 pp
```

- **Conclusion.** The cache holds the exact light curves behind Fig. 5, so X6 and X10 need no downloads.
- **Commands:**

```bash
cd /d/TorchFlat/audit/referee/_scratch
curl -s -o final_koi_ephem.csv "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid,kepler_name,koi_period,koi_duration,koi_time0bk,koi_depth+from+cumulative+where+koi_disposition='CONFIRMED'&format=csv"
D:/TorchFlat/.venv312/Scripts/python.exe final_kp_cache_identity.py | tee final_kp_cache_identity.out   # CPU, < 1 min
```

### E2. Cache inventory (the only copies)

```
benchmarks/results/tls_real/cache: 7240 files = 724 flux + 724 time + 8 methods x 724 det
  (flux_tess_* 82, flux_kepler_* 642; det_{biweight,humi,lowess,median,savgol,umi,umi_agg,welsch} 724 each)
benchmarks/results/tls_detection/cache: 4200 files (200 S6 stars; time, null_*, inj_* arrays)
```

The command was `ls | wc -l` and `ls det_* | sed … | uniq -c`; no `du` was run on `data/`. The H-UMI detrended arrays in the cache are not used.

### E3. TLS throughput range used in the compute estimates

- **April scripts.** They ran TLS single-threaded per run (`use_threads=1`, [tls_detection_comparison.py:L309](../benchmarks/tls_detection_comparison.py#L309), [real_planet_tls_recovery.py:L339](../benchmarks/real_planet_tls_recovery.py#L339)) with default pools of 6 and 10 workers; the actual worker count was not logged. The measured wall rates were 36.1 runs/min for the S6 2-min light curves and 54.7 runs/min for the Kepler-dominated real-planet runs ([A §A6](referee/A-detection.md#a6-timings-and-external-facts)).
- **Spot timing.** [A_rc_tls_timing.out](referee/_scratch/A_rc_tls_timing.out), taken under 76 % background load:

```
S6 tic100478849_s0006: N=14614 n_periods=1902 SDE=8.41 wall=35.7s (1 thread)
S6 tic100479262_s0006: N=14614 n_periods=1902 SDE=5.15 wall=57.9s (1 thread)
S1 147112674: N=18210 n_periods=2543 SDE=4.96 wall=34.6s (1 thread)
S1 38964363: N=18277 n_periods=2554 SDE=6.91 wall=32.2s (1 thread)
```

- **Range for the X1 TESS core:**
  - 12,800 runs at 36 runs/min is 356 min, ≈5.9 h.
  - With 11 single-thread processes at ≈33 s per run, the rate is 11 × 60 / 33 ≈ 20 runs/min, and 12,800 / 20 = 640 min, ≈10.7 h.
  - Null-only stars: 3,200 runs take 1.5 h (36 runs/min) to 2.7 h (20 runs/min).
- **Totals.** The core total of ≈10–18 h adds this to X2 (0.5–0.7 h), X3 (≈0.5–1 h), X4 (≤ 1 h; about +0.5 h with the coverage extension, within the rounding of the range), X5 (1–1.5 h plus ≤ 0.5 h fallback) and X6 (≈0.2 h), using the cluster estimates cited in section 3.
- **Optional arms at the same 20–36 runs/min** (added in the final check; cluster A's figures used 36–55 runs/min):
  - X7 α = 1: 6,400 runs, 3.0–5.3 h.
  - X7 W = 1.0 d: 12,800 runs, 5.9–10.7 h.
  - Duration arm: ≈9,600 runs, 4.4–8.0 h.
  - X9: ≈2,000 runs, 0.9–1.7 h.
  - X8 (Kepler, shorter light curves) keeps cluster A's 3.7–7.4 h, which includes a ×2 allowance.
  - In BLS mode each X7 arm takes 15–30 min.

### E4. Key stored-result numbers quoted in the bottom line (verbatim excerpts)

These are from cluster A's referee-check outputs, re-read for this plan.

[A_rc_thresholds.out](referee/_scratch/A_rc_thresholds.out):

```
fixed SDE>=7: ... null FA U 35 B 48 | ... pooled 621 vs 636 disc 5/20 p=0.00408 | delta -1.88 pp boot95 [-3.38, -0.5]
fixed SDE>=9: ... null FA U 18 B 19 | ... pooled 602 vs 618 disc 3/19 p=0.000855 | delta -2.00 pp boot95 [-3.38, -0.88]
FAR 1% (k=2): ... pooled 283 vs 266 disc 19/2 ... delta +2.12 pp   <- unstable rank threshold (A referee-check)
FAR 3% (k=6): ... pooled 573 vs 575 disc 7/9 p=0.804 | delta -0.25 pp
FAR 5% (k=10): ... pooled 585 vs 606 disc 1/22 p=5.72e-06 | delta -2.62 pp
```

[A_rc_are.out](referee/_scratch/A_rc_are.out):

```
alpha=1.0: location bias +0.000 sigma, ARE 0.840
alpha=2.0: location bias +0.429 sigma, ARE 0.437
```

All other numbers are quoted from the cluster files at the linked sections. Each cluster re-ran its own scripts during its referee-check (the `A_rc_*`, `B_rc*` and `d2rc_*` scripts, and the `C_rc/` and `refcheck_d1/` folders).

### E5. Cross-cluster consistency checks made for this plan

- **B vs A, matched false alarms.** B's "118 vs 123 at 20/200 matched false alarms, 0.1 % depth" equals A's 10 % false-alarm row at 1000 ppm (118/150/164/180 vs 123/153/167/184). Consistent.
- **C's R14 flag.** C said "B still attributes −7240 ppm to variability". This is already resolved in B's referee-checked summary: "−7240 ppm is 0.43 × its median detrended std … the same k·σ law" and "0.40σ on 25 S6 nulls" (`B_rc2`). Merge rule 2.
- **B's §4.5 draft vs B's own caveat.** The draft calls for inverted-light-curve calibration, which B's referee-check rules invalid. Merge rule 7.
- **C's R6 block vs B's provenance finding.** C's block quotes −451 ppm from the unreproducible 10k file. Merge rule 1.
- **Duplicate labels and keys.** Label and key conflicts across A, C, D1 and D2 are resolved in merge rules 5–6.
- **C's statement that the TESS known-planet light curves must be re-downloaded** is superseded by E1.
- **Link anchors.** The detail links use GitHub-style heading slugs, computed from the cluster files' headings with a small script (lower-case; punctuation other than `-`/`_` removed; spaces → `-`).

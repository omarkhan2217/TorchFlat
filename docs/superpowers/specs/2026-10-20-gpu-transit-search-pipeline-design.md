# TorchFlat search pipeline: design

Date: 2026-10-20. Branch: `umi` (work is uncommitted). Status: design, not yet approved.

**User decisions (2026-10-20):**
- Primary claim vs **plain wotan + TLS** (option a), with the matched-stage comparison reported alongside.
- **Accuracy beats speed**, so G3 is a target, not a gate.
- **v1 covers 2-min targets only.**
- Work happens on branch `pipeline`.

## 1. Intent

Produce a **ranked transit-candidate list for a whole TESS sector** that finds **more planets at the same false-alarm rate** than the field-standard wotan biweight + TLS. It must also be **much faster**.

The pipeline is the product. UMI's role is a fast GPU flattener and an accurate depth estimator; it is not a competitor to the biweight.

### Why this direction

These experiments are paired on the same TESS sector-1 stars and injections. Δ is the partial-ROC difference over FAP 0.5–5 %:

| Finding | Evidence (scratch files under the session scratchpad unless noted) |
|---|---|
| No flattener beats the biweight at blind detection. UMI α=2 −1.6 pp, UMI α=1 −0.7 pp, H-UMI −17 pp (−10 symmetric), GP search NO-GO. | `benchmarks/results/x1_detection_meannorm*/`, `gp_search_v2/VERDICT.md`, `humi_spike/` |
| UMI α=1 is statistically a GPU biweight: 3-h noise ratio 1.000, depth retention 0.864 vs 0.862. | `x1_detection_meannorm_a1/VERDICT.md` |
| Gains come from the search stage, and each also helps wotan. | spikes 1, 2, 3b below |
| Per-noise-group thresholds (4 groups by β3h): +1.4 pp, +4.6 at S/N 3–10. | `spike1_group_thresholds.py` |
| Literature vetting (model-shift + sine, published thresholds): +4.6 pp, +9.0 at S/N 3–10; 2 true detections lost. | `spike2_vetting.py`, `spike2_analyze.log` |
| Sinusoid prewhitening before TLS: +8.8 pp on red-noise stars, −1.5 on quiet stars (so it must be gated). | `spike3b_prewhiten.py` |
| Our GPU fold search with TLS's SDE recipe and limb-darkened template is at parity with TLS: −0.01 pp [−0.79, +0.94]. | `spike4_gpu_vs_tls.py` |
| Replacing SDE with MES as the ranking statistic costs 15–18 pp. | `.superpowers/sdd/detection-research/RESULTS.md` |

All of these spike results are **post hoc on sector 1**. None is a claim until it is confirmed on an independent sector (§7).

UMI's specific value is speed. A GPU flattener plus a GPU search makes affordable the expensive things that improve detection: hundreds of null searches per star, mask-and-repeat loops, and multi-window flattening. With wotan + TLS at about 7 s per search, these are impractical at sector scale.

## 2. Goals, non-goals, anti-goals

**Goals**
- **G1.** For one TESS sector of 2-min SPOC light curves, output a ranked candidate table with:
  - P, T0, T14, depth, Rp;
  - a per-star false-alarm probability;
  - vetting flags;
  - a known/new cross-match;
  - one diagnostic plot per candidate.
- **G2. Accuracy.** Higher detection efficiency than wotan biweight + TLS at matched false-alarm probability. The primary metric is pROC over FAP 0.5–5 % with a star bootstrap, the same as X1/E1.
- **G3. Speed (target, not a gate).** Report end-to-end wall time for a full 2-min sector (about 20k stars) on one GPU (RX 9060 XT), against wotan + TLS on the same machine. Aim for about 1 h, but accuracy wins every trade-off: per-star nulls stay in even if they cost GPU-hours.
- **G4.** Every claim confirmed on a sector not used for development, under a written pre-registration.

**Non-goals (v1)**
- Making the flattener itself beat the biweight. That direction is closed.
- Our own photometry from full-frame images. Reuse existing light-curve products instead (FFIs are v2).
- Training ML vetters.
- Multi-sector stitching (v2).

**Anti-goals** (failure even if it "works")
- Comparing a vetted pipeline against an unvetted baseline. Every stage must be measured against wotan + TLS **with the same stage added** where that is possible, and the report must separate "pipeline gain" from "stage that wotan would also get".
- Tuning on the evaluation sector, or presenting sector-1 spike numbers as results.
- Losing real bright detections to vetting: the V2 per-event veto killed about 60, so it is excluded.
- Hiding failure modes. v1 of the GP search silently dropped crashed jobs, so every run reports missing and error keys.

## 3. Pipeline (stages, owner, build/reuse)

**Principle.** Stages that touch **every star** decide speed and accuracy, so they run on the GPU and are built in torchflat. Stages that touch only **candidates** (~1 % of stars) reuse proven CPU tools.

| # | Stage | Runs on | Decision | Current state | Notes |
|---|---|---|---|---|---|
| 0 | Download light curves + TIC/Gaia stellar parameters | candidates/all, CPU | **Reuse** lightkurve / astroquery | not handled | Cache to disk; record the data release. |
| 1 | Load, quality mask, gap segmentation, flare clip | all, CPU→GPU | **Keep** (`cli._load_fits`, `quality`, `gaps`, `clipping`) | in torchflat | Fix the audit bugs that block use (CLI `--method`, Track B zeros) only if the pipeline touches them. |
| 2 | Batch to GPU | all | **Keep** (`batching`) | in torchflat | |
| 3 | Flatten, search mode | all, GPU | **Improve** UMI | α=1 exists | (a) Add a **wotan-exact mode**: MAD scale, iterate to convergence, time-based window. Target: noise ratio 1.000 and pROC parity with biweight (CI within ±1 pp). (b) Add a per-segment **mean** normalisation option (`search.normalize_segments` currently uses the median, which is wrong for TLS-style χ²). (c) Spike a multi-window mode (window ≈ 3 × T14 per duration group). |
| 4 | Noise profile + gated prewhitening | all, GPU | **Build** | script only | σ and β3h per star. If β3h ≥ 1.2 (gate fixed in advance), iteratively remove ≤ 5 sinusoids at P 0.1–1.5 d with LS FAP < 1e-3 (the spike-3b rules). Batched GPU Lomb–Scargle plus least squares. |
| 5 | Regular grid | all, GPU | **Keep** (`search.bin_to_grid`) | in torchflat | 10 min in v1; 2 min as an improvement (§3.1). |
| 6 | GPU search | all, GPU | **Build into torchflat** (from spike 4) | box fold in torchflat; TLS-parity version in a script | Limb-darkened matched filter, TLS period grid (oversampling 3) and per-period duration fractions, χ²(P) = N − max(MES,0)², TLS `spectra()` SDE. **Acceptance:** parity with TLS on E1 (pROC CI within ±1 pp), as already shown in the spike. |
| 7 | Mask-and-repeat loop | all, GPU | **Build** | not handled | While the top SDE ≥ floor: record the candidate, mask its transits (±1 T14), re-flatten with UMI with those cadences excluded, and search again. At most 3 iterations per star in v1. |
| 8 | Per-star false-alarm calibration | all, GPU | **Build** | 4-group version in a script | For each star, run N null searches on transit-free surrogates of its own residual and report the candidate p-value. The surrogate recipe is open (§8). Fallback if surrogates prove biased: noise-group thresholds (+1.4 pp, measured). |
| 9a | Cheap vetting statistics (sine, model-shift, odd/even, duration plausibility) | top ~5 peaks of all stars, GPU | **Port** | CPU scripts (`vet_probe.py`, `vetostats.py`) | Validate the port against **exovetter** (reference implementation). Thresholds are the published ones (model-shift Robovetter DR25; QLP sine). |
| 9b | Deeper vetting (centroids, secondary eclipse, contamination) | candidates, CPU | **Reuse** exovetter / LEO-vetter / lightkurve TPFs | not handled | v1 may report flags only; it does not veto on them. |
| 10a | Depth / Rp | candidates, GPU | **Keep** UMI α=2 on the light curve with transits masked; Rp from TIC R★ | in torchflat | This is where UMI genuinely beats the biweight (depth error 9 % vs 19 % at 0.1 % depth). H-UMI stays out of v1 until the audit bugs 03-2/03-3 are fixed. |
| 10b | Transit fit, false-positive probability | top candidates, CPU | **Reuse** batman + juliet/exoplanet; TRICERATOPS | not handled | Optional in v1 (top-N only). |
| 11 | Cross-match | candidates, CPU | **Reuse** ExoFOP TOI table, TESS EB catalog, NASA Exoplanet Archive via astroquery | not handled | Match on TIC and period/epoch. |
| 12 | Candidate table + plots | candidates | **Build** (small) | not handled | CSV/FITS plus a PNG per candidate. |

Tool availability, versions and licences for every "Reuse" entry must be verified at planning time. They are named from memory.

### 3.1 Search improvements past TLS (ordered by expected value)

1. **Per-star false-alarm calibration** (stage 8).
2. **Vetting inside the search** (stage 9a) on the top few peaks, not just the top one.
3. **Gated prewhitening** (stage 4).
4. **Mask-and-repeat** (stage 7).
5. **Finer resolution:** 2-min phase grid, and templates over impact parameter. A few percent of S/N on short transits.
6. **Multi-window flattening** (stage 3c).

Each is adopted only if its incremental gain over the previous configuration has a 95 % lower bound above 0 on the development sector, and is then confirmed on the evaluation sector.

## 3.2 What H-UMI contributes (reuse map)

H-UMI as a search flattener is out. Blind detection was −17 pp, or −10 pp with symmetric weights, because it leaves 1.6–1.75× more noise on transit timescales. Several of its parts fit pipeline stages, though. All are on branch `h-umi`; port them, never merge the branch wholesale.

| H-UMI part (`h-umi:torchflat/…`) | Pipeline use | Notes |
|---|---|---|
| `_batched_lomb_scargle_peak`, `_fit_sinusoid`, `_detect_and_fit_rotation` (`hierarchical.py`) | **Stage 4.** GPU batched periodogram and sinusoid fit for gated prewhitening | Must reproduce the spike-3b rules (≤ 5 sinusoids, P 0.1–1.5 d, FAP < 1e-3). The audit (03-20) found its LS "SNR" differs from astropy, so validate against astropy LombScargle. |
| `layer1_informed(…, transit_flags=…)` and the flagged-cadence handling | **Stage 7.** Re-flatten with candidate transits excluded | UMI's valid mask may already do this; use whichever keeps the published path untouched. |
| Full H-UMI detrend with **search-derived** masks | **Stage 10a, depth mode.** Best depth accuracy (9 % vs UMI 16 % vs biweight 19 % at 0.1 % depth). The oracle-mask test shows masking closes 71 % of the remaining gap. | Fix audit 03-2 (batch-dependent cascade gate) and 03-3 (−0.6σ offset; renormalise) first. Adopt only if it beats UMI α=2 on candidate depth error (spike). |
| Per-point σ with calibration, `CorrelationStructure`, `depth_estimator.wls_depth_fit` / `gls_depth_fit` | **Stage 10a.** Depth error bars for candidates | The 1.279 calibration factor was measured in April; re-check it. |
| `ld_detector.ld_template` / `ld_matched_filter` | **Stage 6/10.** Reference LD template | Spike 4 already has a template; use this as a cross-check. |
| `cbv.py` (SVD cotrender) | **v2 (FFIs).** PDCSAP 2-min data is already cotrended | Out of v1. |
| Layer 2 IRLS polynomial chunks, Layer 3 | — | Not reused. Layer 3 is an identity copy (audit 03-15). |

## 4. Speed design

- All every-star stages (3–9a) stay on the GPU and are batched across stars. The search kernel must process many stars per call, as UMI's fused kernel does. The spike handled one light curve per call.
- Measure per stage and report wall time per sector against wotan + TLS run on the same machine. A wotan + TLS sector time can be extrapolated from E1 timings (about 13–16 s per light curve per arm).
- Budget for G3 (estimate):
  - flatten ~3 ms/star;
  - search ≤ 50 ms/star batched;
  - nulls N × search, so N = 100 means ≤ 5 s/star (this is the dominant cost; reduce with shared folds or a smaller N with a tail fit);
  - loop ×3.
- If the nulls are slow, keep them (the user chose accuracy over speed). Reduce their cost only where accuracy is unchanged, e.g. shared folds, or a smaller N with a fitted tail checked against large N.

## 5. Data and environments

- **Development sector:** sector 1 2-min (local; the E1 sample and injections).
- **Evaluation sector:** one later sector with no target overlap (to be chosen and downloaded; §8).
- **Python:** the Celix venv (torch 2.9.1+ROCm, wotan, TLS 1.32, batman, celerite2, astropy) at `C:/Users/USER/Desktop/Website/trips-section/Celix/.venv/Scripts/python.exe`. The CPU venv `.venv312` is for unit tests without GPU.
- The GPU code must also run on CUDA (the library already supports both).

## 6. Constraints

- Never modify or overwrite anything under `benchmarks/results/`; new runs get new folders.
- No commits or pushes without the user's explicit instruction in the same turn. Commits use the identity `omarkhan2217 <ok.66677788@gmail.com>`, with no AI co-author lines.
- TDD for library code. Every long run has a pre-registration written before it starts, with honest timestamps.
- The OJAp revision of the UMI paper continues separately (UMI-only). This pipeline is a follow-up paper. At most one sentence about it goes into the revision.

## 7. Validation (how we know it is better)

1. **Development (sector 1).** For each stage, paired injection–recovery against wotan + TLS with the E1 harness. Thresholds come from the nulls, with a star bootstrap. Ablations: each stage on and off, and each stage added to the wotan + TLS baseline where applicable.
2. **Evaluation (independent sector).** The primary baseline is plain wotan + TLS (user decision a). Freeze the code (SHA-256) and configuration and write a pre-registration first. Then run:
   - about 1,600 injection stars × 3 plus about 3,000 nulls;
   - recall of the sector's known TOIs and confirmed planets;
   - candidate count and purity against the SPOC TCE and QLP lists for that sector.
   - **Primary claim:** full pipeline − (wotan + TLS) pROC with a 95 % lower bound above 0.
   - **Secondary:** the same with wotan placed inside our pipeline, which separates the pipeline gain from the flattener; and sector wall time.
3. Report every missing or error key against a 2 % stop rule.

## 8. Open questions

**For the user** (they change what gets built):
- **Q1. v1 scope.** *Answered:* 2-min targets only.
- **Q2. Main goal** (default stands unless the user says otherwise). Finding planets that SPOC/QLP missed, or demonstrating faster and more complete lists? This decides whether stages 9b, 10b and 11 are core or optional. *Default (my call): demonstrate first; flag new candidates as a by-product.*

**For the builder** (settle during planning; record as rulings):
- Choice of evaluation sector.
- Surrogate recipe for the per-star nulls (inversion, cyclic segment shifts, phase-scrambled residual) and how to keep injected or real transits out of them.
- Re-flatten with a mask in the loop: UMI's valid mask already supports excluding cadences; check the kernel path.
- Exact wotan-exact parameters (wotan defaults for `biweight`: `edge_cutoff`, `break_tolerance`, convergence criterion).

## 8b. Rulings (calls made by Claude, not the user; reviewable)

- **R1. Counting with several candidates per light curve.**
  - An injection counts as detected if **any** reported candidate matches it (period within 1 %, epoch within T14/2).
  - A light curve's score is the **best** score among its candidates. A null is a false alarm if that score passes the threshold.
  - Our arms sweep thresholds on −log10(p) once stage 8 exists, and on SDE before that. The baseline sweeps SDE.
  - Any arm labelled "wotan inside our pipeline" gets the same loop and the same counting.
- **R2. Vetting loss cap.** Stage 9a may veto at most 1 % of true FAP-1 % detections overall, and at most 3 % within any Tmag bin (Tmag 7–9 is the known risk). This is in addition to the pROC gate.
- **R3. Development gating uses fresh injections.** Stage gates on sector 1 use new injection seeds on the same stars, never the E1 injections that produced the spike results.
- **R4. Evaluation failures are reported, not dropped.**
  - The evaluation pipeline is frozen before the run, and the claim is that frozen pipeline as is.
  - A per-stage ablation on the evaluation sector is reported as secondary. A stage that fails there is flagged in the paper, not removed post hoc.
- **R5. Code layout.**
  - New stages go in new modules and functions.
  - The published UMI path (`umi_detrend` defaults and kernel) stays bit-identical; the wotan-exact mode is a new option or function.
  - `torchflat/search.py` keeps `bin_to_grid` and `fold_search` (the GP verdict and tests depend on them). The TLS-parity search is added alongside them, and the masked-baseline `single_event_stat` is marked superseded.
  - Branching and commits wait for the user's instruction.

## 9. Suggested order of work (for the plan)

1. Library search core: stage 6 into torchflat (from spike 4), plus the mean-normalisation option. Acceptance: TLS parity on E1.
2. Wotan-exact UMI mode (stage 3a). Acceptance: parity with wotan.
3. Stage 9a GPU vetting statistics, validated against exovetter; stage 4 gated prewhitening.
4. Stage 8 per-star nulls; stage 7 loop.
5. Development-sector ablation study (§7.1) of the stacked pipeline. Up to here this is the core paper result.
6. Sector driver: download (stage 0), table and plots (stage 12), cross-match (stage 11), with the reused tools.
7. Evaluation-sector pre-registration and run (§7.2).
8. v2: FFIs, multi-sector.

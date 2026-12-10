# 00 — TorchFlat audit overview

> **For:** Omar, returning after about five months. Last commit 2026-04-09, last file touched 2026-04-25, audit date 2026-09-22.
> **What this is:** a synthesis of the 17-batch, line-by-line audit in this folder. Each batch file gives a walkthrough of every file, then numbered issues, each re-checked by an adversarial verifier. Every claim below cites an issue ID (for example [02-2][02]) or a batch file. Open that file for the evidence, line numbers and fixes.
> **Ground rules:** read-only audit. Nothing in the repo was changed, committed or pushed. Severities are High (wrong results, crash, data loss, invalid science claim), Medium (latent bug, fragile, misleading, reproducibility hazard) and Low (dead code, style, nit).
> **Companion:** the referee triage and revision plan is a separate document, `REFEREE-REVISION-PLAN.md`, which does not exist yet. Section 8 gives only the audit facts for R1–R19.

## At a glance

- **570 issues, 569 verified, 1 partly refuted, 0 unclear.** By severity: 70 High, 304 Medium, 196 Low (section 9). (2nd pass: of the 70 High, 53 reproduced by execution, 15 partly, 1 by reading only and 1 not at all (08-5); 13 look Medium, see [18][18].)
- **The UMI idea is sound, and its depth-preservation advantage is real in the stored data.** The strongest single comparison: on 793 known planets, UMI's median depth error is 29.2% against biweight's 36.9%, and UMI wins 504–282 head to head ([16-18][16]). The algorithm in the code matches the paper's equations ([08][08] walkthrough, claims C8–C11).
- **Many paper numbers are not backed by saved data, or are contradicted by it.** (2nd pass: "contradicted" is overstated for the headline tables. The Kepler/K2 headline and the 16 Kepler shallow cells regenerate from the stated protocol on local data, and the "contradicting" JSONs are stale or use another metric ([08-5][08], [08-4][08], [07-24][07]). The offset, efficiency and held-out findings below stand.)
  - 32 of the 48 depth-table cells have no source ([08-4][08]). (2nd pass: the 16 Kepler cells regenerate on CPU; only the 16 TESS cells cannot be tested.)
  - The biweight baselines exist only in Markdown or as hard-coded values ([06-11][06], [08-5][08]). (2nd pass: the Kepler 14.6% and K2 20.3% baselines reproduce exactly when re-run.)
  - The "−451 ppm" offset is not constant. It is about −0.41σ per light curve ([02-2][02], [08-2][08]).
  - The asymptotic efficiency is about 0.44, not about 0.95 ([07-20][07]).
  - The "held-out" set overlaps the evaluation set ([08-1][08]).
  - The speed baselines are not like-for-like ([08-10][08], [17-20][17]).
- **Detection, which is what the referee cares about (R1/R2/R17): in every blind search, UMI trails biweight slightly.**
  - Real planets, TLS: 254 vs 276 of 949 runs.
  - Injections at 0.1% depth: 122 vs 128 of 200.
  - UMI wins only when the ephemeris is given, or when TLS candidates are re-scored with the same white-noise box S/N (168 vs 160 of 724) ([09][09]).
  - Its null SDE is not inflated, but only because every script renormalises by the median first. Without that step TLS returns SDE 0 or an inflated SDE, depending on offset/σ ([09][09], [16-5][16]).
- **The pipeline around UMI has real data bugs on real SPOC files.** None of them touched the paper's numbers, because the paper benchmarks bypass the pipeline.
  - NaN poisoning in the CPU/fallback path ([01-19][01], [02-1][02]).
  - No gap segmentation ([01-7][01]).
  - The tail of every real light curve is truncated: 1,076 cadences (~1.5 d) on the S1 star tested ([01-13][01]). (2nd pass: every TESS S1 star tested, 40/40, but none of 12 Kepler/K2 files.)
  - Transits are clipped before detrending ([01-10][01]).
  - Track B output is all zeros ([01-17][01]).
  - The CLI crashes on documented usage ([01-23][01], [01-24][01], [01-25][01]).
- **The biggest operational risk is data loss.** About 24k lines of April work (H-UMI, the detection benchmarks, 41 MB of results) exist only in one working tree ([17-25][17]). So do 11,440 gitignored cache arrays (~430 MB), including the 800 null light curves that R17 needs, and a git backup would skip them. The TESS FITS behind every TESS number are gone from disk, though they can be re-downloaded from MAST ([17-24][17]). Re-running many scripts now overwrites the only copies of results with empty files ([10-12][10], [12-2][12], [14-1][14]).
- **CI goes red on the next push even without code changes**, because ruff is unpinned ([17-7][17]). Committing the April work adds 5 failing tests and an undeclared `batman` dependency ([17-8][17]).

---

## 1. What TorchFlat is trying to do

### The scientific problem

Transit searches (BLS, TLS, and ML vetters such as Astronet and ExoMiner) need light curves in which slow stellar variability and instrumental trends are removed, while transit dips of 1–8 hours are left intact.

The standard tool is a sliding-window robust location estimator. wotan's Tukey biweight is the reference ([08][08] walkthrough, L56–L90). It has two weaknesses the project targets:

- **Depth suppression.** A symmetric bisquare gives shallow dips almost full weight, so the trend sags into the transit and the recovered depth is biased low.
- **Cost.** A sector has about 20k stars (19,618 in TESS S6) of about 20k cadences each, and wotan takes about 234 ms per star on one CPU thread ([08][08] claim C1).

### The product

- **Origin.** TorchFlat began in March 2026 (v0.5) as a GPU port of the preprocessing stage of the author's own Celix transit pipeline. The design doc promised "identical .npy outputs to celix's preprocess_star() but 10–50× faster" ([15][15], TORCHFLAT-DESIGN §6).
- **The library** (`pip install torchflat`) provides:
  - `umi_detrend`, the core detrender;
  - a batched GPU preprocessing pipeline, `preprocess_sector`, with two outputs:
    - **Track A:** PDCSAP → UMI → multi-scale windows.
    - **Track B:** SAP → FFT high-pass → robust z-score.
- **The CLI:** `torchflat umi_detrend | benchmark | plot` ([01][01], `cli.py`).
- **Release state:** published on PyPI as 0.9.22 ([17-1][17]).

### The UMI paper

"UMI: GPU-Accelerated Asymmetric Robust Estimator for Photometric Detrending in Exoplanet Transit Searches" is arXiv:2604.06602, submitted to OJAp. The referee report arrived 2026-09-22 and asks for a revision; it is saved in `referee_report.md`. The manuscript the referee reviewed is `overleaf/v2/preprint.tex`, which is gitignored ([08][08]).

The headline claims:
- 69× faster detrending than wotan biweight;
- depth error at 0.1% depth cut from 20.5% to 15.8% on TESS and from 14.6% to 4.2% on Kepler;
- 425 of 802 known planets "won" on depth error;
- 154 stars/s for the full pipeline, 37× faster than 12-worker wotan.

### The UMI estimator

Implemented in `umi.py` and `csrc/umi_kernel.cu`, audited in [02][02].

1. **Window.** W = round(0.5 d / cadence), then max(W, 3), then bitwise OR with 1. That gives 361 for TESS 2-min and 25 for Kepler LC. One W is used per batch. Each window uses only points that are valid and in the same segment as the window centre.
2. **Location start.** The exact median: quickselect in the kernel, `torch.sort` in the fallback.
3. **Upper-RMS scale.** s = 0.6745 × RMS of the residuals *above* the median. Transit points sit below the median, so they cannot inflate the noise estimate.
4. **Asymmetric bisquare.** 5 IRLS steps by default, with no convergence test. Five steps reach only about 96% of the M-estimator's fixed point ([02-4][02]):
   - u = (x−μ)/(c·s) with c = 5;
   - for u < 0, u_eff = α·u with α = 2;
   - w = (1−u_eff²)², and μ = Σwx/Σw.

   Points below the trend are therefore rejected about twice as fast. At u = −0.3 the weight is 0.41 instead of 0.83 ([08][08] claim C11).
5. **Output.** `detrended = flux/trend`. The first and last W//2 samples are NaN.

**Why it should help, and the limits the audit found:**
- **Asymmetry keeps the trend out of the dip, so depth is preserved.**
  - The price is that on pure noise the location sits about 0.41σ *above* the true centre, so the detrended baseline is offset by about −0.41σ. The paper's "−451 ppm" is this offset at σ ≈ 1,100 ppm ([02-2][02], [05][05], [07-20][07]).
  - The efficiency is about 0.44 at α = 2, so the trend is noisier than the symmetric biweight's ([07-20][07], [08-3][08]).
  - α only matters for dips shallower than about 3.37σ per point (c × 0.6745). Deeper dips already get zero weight under the symmetric bisquare ([08-11][08]). That is exactly the marginal-detection regime the referee's R2 questions.
- **Upper-RMS keeps transits out of the scale.** But flares inflate it, and in the stress tests UMI was the *least* flare-robust method ([10-18][10]).
- **The fused kernel** runs one thread per (star, position) and indexes `flux[star, pos:pos+W]` directly. The fallback instead materialises a `[B, N_pos, W]` unfold, which costs W× the memory. That difference is the speed and VRAM story, and the answer to R8 ([02][02] batch summary).

### The later H-UMI line (untracked, April 2026)

H-UMI ("hierarchical UMI") was planned as a second paper. The design doc is dated 2026-04-06 ([16][16]), and the implementation is `hierarchical.py` (2,112 lines) with `hierarchical_kernel.cu` (1,084 lines) ([03][03]). It runs as a cascade:

1. **Layer 1:** per-point asymmetric bisquare, 0.65-d window (W = 469 at TESS 2-min, 33 at Kepler LC), cval 3.
2. **Layer 3a:** Lomb–Scargle rotation fit.
3. **Layer 2:** degree-2 IRLS polynomial per 5-hour chunk, with transit flags.
4. **Layer 3:** now an identity copy.
5. **Informed Layer-1 pass**, then a TESS-only adaptive cascade.

It also returns a per-point σ calibrated by a hard-coded 1.279, and a diagonal `CorrelationStructure` that feeds `depth_estimator.py` (WLS/GLS depth) and `ld_detector.py` (batman matched filter). The user has decided the revision stays UMI-only (`RESUME.md`).

## 2. How it is built

### Module map

The working tree has about 3.0k lines of library code tracked in git and 3.7k untracked ([01][01], [02][02], [03][03], [17-25][17]).

| Layer | Files (lines) | State | Role |
|---|---|---|---|
| Entry | `__init__.py` (23), `cli.py` (542) | modified | Public API: 8 names in the working tree, 5 at HEAD. Console script with 3 subcommands. |
| Pipeline | `pipeline.py` (326), `batching.py` (238), `quality.py` (30), `gaps.py` (132), `clipping.py` (85), `normalize.py` (52), `windows.py` (87), `highpass.py` (145), `_utils.py` (97) | tracked-clean | Track A and Track B orchestration: prescan, bucket, batch, filter, detrend, normalise, window. |
| UMI | `umi.py` (230), `csrc/umi_kernel.cu` (339), `csrc/umi_ext.cpp` (19), `csrc/build/umi_kernel_hip.cpp` (187, force-tracked) | `umi.py` modified | Detrender, fused kernel, hand-hipified copy. |
| Build | `_kernel_loader.py` (520) | modified (+93) | JIT compile and cache of the UMI and H-UMI kernels. |
| H-UMI | `hierarchical.py` (2,112), `csrc/hierarchical_kernel.cu` (1,084), `csrc/hierarchical_ext.cpp` (30), `csrc/build/hierarchical_kernel_hip.cpp` (1,089, gitignored) | untracked | Hierarchical detrender with 3 fused kernels. |
| Estimators | `depth_estimator.py` (234), `ld_detector.py` (101), `cbv.py` (115) | untracked | WLS/GLS depth, LD matched filter, SVD cotrender. |

### Data flow

```mermaid
flowchart LR
  F["FITS: SPOC 2-min / Kepler LC"] --> L["cli._load_fits (HDU 1)"]
  L --> P["pipeline.preprocess_sector"]
  P --> A0["Track A: PDCSAP"]
  P --> B0["Track B: SAP"]
  A0 --> A1["cpu_prescan, bucket_stars, assemble_batch (fill gaps of 4 or fewer cadences)"]
  A1 --> A2["quality_filter (bitmask 3455)"] --> A3["detect_gaps (segments)"] --> A4["rolling_clip (25 samples, 5 sigma)"]
  A4 --> U{"umi_detrend: CUDA tensor, W 512 or less, kernel loaded?"}
  U -- yes --> K["fused kernel umi_detrend_direct"]
  U -- no --> FB["unfold + torch.sort fallback"]
  K --> A5["normalize_track_a (x/median - 1)"]
  FB --> A5
  A5 --> A6["extract_windows (4 scales, 256 to 8192)"]
  B0 --> B1["conservative_clip (10 sigma)"] --> B2["fft_highpass (5 d brick wall)"] --> B3["robust z-score, pad to 20,000"]
```

Source for the flow: [01][01] batch summary. There is no detrender switch. The pipeline hard-codes `umi_detrend`, and the uncommitted `--method hierarchical` flag crashes ([01-23][01]). The PyPI 0.9.22 wheel ships that same crashing flag ([17-1][17]).

### CPU vs GPU dispatch

- `umi_detrend` uses the kernel only if the tensor is on CUDA, W ≤ 512 and `_get_umi_kernel()` returned a module. Otherwise it uses the fallback, with a one-time warning that is misleading when the real cause is W > 512 ([02-5][02]).
- `compute_max_batch` gives CPU a batch of 1 unless it is overridden ([01][01]).
- H-UMI Layer 1 follows the same rule. For W > 512 it drops to a per-position Python loop, even though its kernel buffer supports W ≤ 1025 ([03-19][03]).
- **Kernel and fallback are not numerically identical**, although the paper says "identical results":
  - NaN handling differs ([02-1][02]).
  - Summation order differs, sequential in the kernel and pairwise in torch ([02-3][02]). The all-zero-weight difference that 02-3 also lists is reachable only in empty windows, which are masked anyway (verifier correction).
  - CUDA uses `--use_fast_math` and HIP does not ([02-3][02]).
  - H-UMI differs in its median convention and its LS "SNR" ([03-13][03], [03-20][03]).

### Kernel build and load (`_kernel_loader.py`, [02][02])

- **No kernel:** `None` is returned when CUDA is unavailable or `TORCHFLAT_NO_KERNEL=1`, and all code falls back to PyTorch.
- **NVIDIA:** `torch.utils.cpp_extension.load(umi_ext.cpp, umi_kernel.cu, -O3 --use_fast_math)`, cached in the torch extensions directory with torch's own source hashing.
- **AMD, Windows only:** the loader finds `amdclang++.exe` in the pip ROCm 7.2 SDK. It compiles the hand-hipified copy in `csrc/build/`, hard-coded to `--offload-arch=gfx1200` ([02-11][02]), and caches a `.pyd` inside the package with no source-hash check. A stale `.pyd` still exports the removed `umi_detrend` ([02-13][02]).
- **AMD, Linux:** never compiles ([02-12][02], [17-18][17]).
- **H-UMI:** a near-copy loader, `_get_hierarchical_kernel`. On AMD it needs the gitignored `hierarchical_kernel_hip.cpp` ([02-14][02], [03-28][03]).

### Public API and CLI

- **API:** `umi_detrend`, `preprocess_sector`, `preprocess_track_a`, `preprocess_track_b`, `DEFAULT_WINDOW_SCALES`. The working tree adds `hierarchical_detrend`, `hierarchical_detrend_batch` and `CorrelationStructure` ([01][01]).
- **CLI:** `umi_detrend` (FITS in, FITS or npz out), `benchmark`, and `plot`.
- **CLI flags that do nothing:** `--cval`, `--cutoff-days` and the Kepler/K2 bitmask are parsed but never applied ([01-26][01]).
- **Default drift:** `preprocess_track_a` defaults to α 1.5 with 10 iterations. Everything else uses 2.0 with 5, and the speed benchmark times the 1.5/10 configuration ([01-20][01]).

---

## 3. State of the repo

### Committed v0.9.22 vs uncommitted April work

Sources: [17-25][17] and the git walkthrough in [17][17].

| | Committed (HEAD `116b9ec`, 2026-04-09, 13 commits, **no tags**) | Uncommitted (mtimes 2026-04-07 → 04-25) |
|---|---|---|
| Library | 13 modules, `py.typed` and 3 kernel sources, **3,052 lines** | 6 untracked files, **3,676 lines** (H-UMI, estimators, CBV); `hierarchical_kernel_hip.cpp` (1,089 lines) is gitignored |
| Docs | `README.md` and `doc/` (ALGORITHM, API, QUICKSTART), unchanged since v0.9.22 | none (the planning docs are gitignored; see the last row) |
| Tests | 16 files | 6 untracked files, **1,610 lines** (all H-UMI and estimators) |
| Benchmarks | 12 paper-era scripts | 32 + 31 untracked scripts, **18,949 lines** |
| Results | `results/` (5 JSONs deleted in the working tree) | `benchmarks/results/` (38 files) + `results/hierarchical/` (26 files), **about 41 MB** |
| Figures | fig1–fig6 | 26 files, 13 PDF + 13 PNG: `fig1_ld_injection`, fig7, fig8 and fig10–fig19 (no fig9 file exists). `fig7_weight_function` is **paper Fig 1**, so a paper figure is untracked and has no generator ([07-4][07]) |
| Tracked files changed | — | 14 files (9 modified, 5 deleted), +1,500/−4,567, including `figures/generate_figures.py` (+1,315) and the `umi.py` VRAM workaround ([02-7][02]) |
| Never committed (gitignored) | — | `overleaf/v2/` (the reviewed manuscript), `paper/` (stale v1 source, email drafts), `docs/` (14 files, 5,589 lines of H-UMI design and findings), `logs/`, `TODO.md`, the design docs ([17-11][17]). Also 11,440 benchmark cache `.npy` files (~430 MB) under `benchmarks/results/tls_detection/cache` and `tls_real/cache`. They hold the only copy of the detrended light curves behind the TLS detection results, including the 800 null runs ([17][17] git state, critic check) |

- **Total:** 165 untracked files (about 47 MB) and **24,235 lines of code** ([17-25][17]).
- **Partial-commit trap:** the working-tree `__init__.py` imports the untracked `hierarchical.py`, so `git commit -a` alone would break `import torchflat` on main.
- **Version drift:** the working-tree `__version__` is 0.9.21, pyproject says 0.9.22, and both local editable installs report 0.1.0 ([17-2][17]).

### Tests (`_state/pytest_cpu.txt`, CPU, `TORCHFLAT_NO_KERNEL=1`)

The result is **191 passed, 5 failed, 33 skipped in 444.5 s**. All 5 failures are in untracked H-UMI tests:

- `test_transit_flagging` uses a stale API and raises a TypeError ([05-23][05]). (2nd pass: without `flux=`, Layer 2 flags 0 of 60 cadences of a 2-h, 1% dip, which may deserve its own issue.)
- Three correlation tests still expect the old model; the diagonal/σ² ratio is 1.636 ([05-34][05]).
- `test_cpu_constant_flux` fails too. For three 800-point, zero-noise stars, every detrended value comes back NaN (`finite.any()` is False at `test_hierarchical_batch.py:L188`). The audit did not trace the root cause.

The 33 skips are GPU-only tests.

What the suite does not do:
- **It never exercises the fused UMI kernel.** `test_kernel.py` compares `torch.sort` with itself ([05-6][05]).
- **Every core-pipeline input is a clean synthetic star.** As a result, the six verified pipeline defects all pass ([04][04]). One example: a pipeline that returns `None` for every star passes all 10 pipeline tests ([04-19][04]).

### What CI exercises (`.github/workflows/ci.yml`, [17][17])

- **Tests:** pytest on {ubuntu, windows} × Python {3.10, 3.12, 3.13} with CPU torch. Only fallback code runs:
  - 0 of 17 kernel tests would run ([05-7][05]);
  - no job compiles `.cu` code ([17-10][17]);
  - there is no build check and no publish job.
- **Lint:** `ruff check torchflat/ tests/` with **unpinned** ruff and no config.
- **Last run:** 24168669053 on 2026-04-09, green.

### Lint (`_state/ruff.txt`)

- **ruff 0.16.8:** 131 findings (RUF059 74, I001 21, BLE001 8, F841 7, and others). **33 are in tracked-clean files**, so CI lint fails on HEAD today.
- **ruff 0.15.8:** HEAD is clean. Its 28 findings (17 E702, 7 F841, 4 F401) are all in untracked April files ([17-7][17], [05-20][05]).

### Packaging

The PyPI 0.9.22 wheel and sdist are byte-identical to `dist/`, but they were built from a dirty tree. They ship working-tree `cli.py` and `_kernel_loader.py`, an early untracked `hierarchical.py`, and scratch `.cpp` files ([17-1][17]). The dependency and metadata problems:

- scipy is required, but only the untracked `hierarchical.py` uses it, and optionally. The CLI needs astropy and matplotlib, but they are not runtime dependencies: astropy is only in the `dev` extra and matplotlib is declared nowhere. batman is declared nowhere ([17-3][17]), nor is celerite2 ([12-25][12]).
- package-data globs a gitignored directory ([17-5][17]).
- The license metadata is deprecated ([17-6][17]).

### Reproducibility hazards

- **Inputs are gone.** The TESS S6/S7/S12 FITS are no longer on disk: the external Celix folder now holds only sector 1. The files are public on MAST, so this is a local gap, not permanent loss. About 86 hard-coded absolute paths remain, and there is no manifest ([17-24][17], [06-1][06]).
- **Kepler and K2 inputs are still local**, in the gitignored `data/`: 76,243 Kepler files (Q5, Q9 and Q17 long cadence, plus 1,492 Q2 short-cadence files) and 21,008 K2 C5 files. Kepler and K2 runs can still be regenerated here, apart from the live catalog fetches ([17][17] data layout).
- **Re-runs destroy results.** Many scripts now silently write empty JSONs over the only untracked copies of their results ([10-12][10], [12-2][12], [14-1][14], [14-13][14], [14-28][14]).
- **No provenance.** No result records a git SHA or configuration ([17-21][17], [12][12] cross-file).
- **Environment drift.** The paper numbers came from an external Celix venv (torch 2.9.1+rocm). That machine's Python now has torch 2.11, `.venv312` has torch 2.4.1+cpu, and there is no lockfile ([17][17] cross-file, [16][16] §6.3 check).
- **Live catalogs.** Catalog fetches go to the live NASA Exoplanet Archive (a deprecated `nstedAPI` endpoint in the April scripts) and are not snapshotted ([10-6][10], [09-16][09], [06][06]). Period and duration can come from different catalog rows ([09-20][09]).
- **Nondeterminism.** H-UMI uses float atomics ([03-27][03], [11-27][11]).
- **Hardware-only checks.** Five items need a GPU to settle:
  - the symptom of [02-11][02] on non-gfx1200 GPUs;
  - the root cause of [02-7][02];
  - the root cause of [12-21][12];
  - the runtime symptom of [01-29][01];
  - how far the 2F bug in [14-29][14] moves the printed errors. (2nd pass: settled on CPU: 3–17 ppm downward on quiet stars, at most 1.7 pts at 0.1% depth.)

---

## 4. Research trajectory and results

### Timeline

Sources: [17][17] logs and git, [16][16].

- **2026-03-28/29:** v0.5 biweight plus Track A/B pipeline; the 35 `logs/*.json` date from here. These logs predate UMI ([17-21][17]).
- **2026-03-30:** v0.8.0, UMI with the fused kernel. v0.9.1 added upper-RMS and multi-mission support. v0.9.2 added the Kepler fix, CI and the 802-planet validation. v0.9.22 (2026-04-09) added the arXiv link.
- **2026-04-06 → 04-14:** H-UMI design, implementation and "Phase 3" validation (`PHASE-3-SUMMARY.md` 9 Apr, `HUMI-VALIDATION.md` 14 Apr).
- **2026-04-21 → 04-25:** detection experiments (TLS SDE, known-ephemeris "MES", blind LRT, iterative TLS, weighted LRT), stress Tiers 1–5, σ-calibration and LD-detector phases, all logged in `docs/HUMI-NEW-FINDINGS.md`.
- Nothing since, until the referee report on 2026-09-22.

### UMI paper claims vs the stored evidence

| Claim | Status | Evidence |
|---|---|---|
| TESS 0.1%: UMI 15.8% (aggressive setting 11.3%) | **Reproduces** from `humi_aggressive.json` (15.79, n = 954) | [08][08] C3, [13][13] |
| TESS biweight 20.5% / Welsch 18.5% | **No saved data.** `bootstrap_ci.py` only prints. The only JSON of the run (a different metric) gives UMI 12.7% vs biweight 19.3%. (2nd pass: that JSON is a different run and statistic and is consistent with the table; the UMI columns are backed by `humi_aggressive.json`.) | [06-11][06], [06-2][06], [07-24][07], [12-10][12] |
| Kepler 0.1%: 4.2% vs 14.6% | 4.2 **reproduces** (`kepler_multi_quarter.json` Q5, at α = 2, not the α = 3 the paper recommends for Kepler). 14.6 is **hard-coded** in `generate_figures.py`. `multi_mission.json` says 10.5 vs 36.6, but it predates the v0.9.2 Kepler fix and may be stale. (2nd pass: a CPU re-run of the stated protocol on 1,000 local Q5 files gives 4.2 vs 14.6 exactly, so 14.6 is unsaved, not wrong.) | [08-5][08], [07-2][07] |
| K2 0.5%: 7.8% vs 20.3% | **Hard-coded**, and both K2 JSONs contradict it. (2nd pass: a re-run on 1,000 local C5 files gives 7.8 vs 20.3 exactly; the JSONs are other runs, and `multi_mission.json` is stale and broken.) | [08-5][08] |
| Tables 1–2 at 5/50/100/200 ppm | **32 of 48 cells have no source**. (2nd pass: the 16 Kepler cells regenerate on CPU from the stated protocol; the 16 TESS cells cannot be tested.) | [08-4][08] |
| 802 planets, UMI wins 425 | **Reproduces** from the JSON. The committed script produces 827 planets with 3 methods. There are 14 ties and 163 margins under 1 pp. Eight ties are broken in UMI's favour by dict order, so UMI has 417 outright wins. "Wins" means lowest depth error, not detection. The published Fig 5 right panel is wrong (Kepler UMI 498 shown vs 390 correct). (2nd pass: the committed script does compute Welsch, and its 3-method rule gives a similar 54% UMI share, so 06-18 is provenance, not a wrong result.) | [06-18][06], [06-20][06], [08-15][08], [07-1][07] |
| α = 2 tuned on a held-out set; plateau beyond 2 | **False.** About 50% of the evaluation stars overlap the training set. Only α was tuned, on a grid ending at 2.0, and there is no plateau | [08-1][08], [06-33][06], [06-34][06], [08-14][08] |
| "Constant −451 ppm" offset | **About −0.41σ** per light curve. By star class: −340 (normal), −1,473 (EBs), −7,240 ppm (variables) | [02-2][02], [08-2][08], [06-24][06] |
| Efficiency about 95%; breakdown above 40% at 3σ | **ARE 0.44** at α = 2. Breakdown about 30%. (2nd pass: about 30% holds only for the obsolete MAD/α 1.5 estimator. The shipped α 2 estimator, offset-corrected, breaks at about 40%, so the paper figure is roughly right but has no committed evidence.) | [07-20][07], [08-3][08], [06-22][06] |
| 69×; 154 stars/s; 37× vs 12-worker wotan | **69×** is one star on GPU against one CPU thread; against 12 workers, detrend-only, it is 11×. **154 stars/s** has no log (best logged 87.5/s). **4.2/s** is a hard-coded Celix figure; the logs hold wotan rates of 1.0, 4.2, 6.2 and 73.5/s | [08-10][08], [06-8][06], [07-26][07], [17-20][17], [01-31][01] |
| GPs take "minutes per star" | Repo measures **2.2–43 ms** | [08-6][08], [12][12] |
| About 1000 ppm per cadence at T≈12 | About **T≈9.5** per 2-min cadence. A 1-h CDPP of 1000 ppm is at T≈12.5–13 | [08-8][08] |
| Kepler Q2/Q5/Q9/Q17 consistency | Numbers reproduce, but "Q2" is **short-cadence** data | [08-9][08], [06-30][06] |

**Solid:**
- The implementation matches the paper's equations.
- The UMI TESS numbers and the Kepler 4.2% reproduce.
- The fresh UMI row in `wotan_vs_hierarchical.json` reproduces the paper ([12][12]).
- UMI preserves depth better than biweight across independent stored runs ([16-18][16], [09][09] MES).

**Shaky or unbacked:** every comparison baseline, the shallow table columns, the theory numbers in §2.4, the speed ratios, and the tuning story.

### The April detection work (SDE vs MES vs LRT)

Sources: [09][09], [10][10], [16][16].

| Experiment | UMI | H-UMI | biweight | welsch |
|---|---|---|---|---|
| Injection, TLS SDE ≥ 7, depth 0.1/0.3/0.5/1.0% (of 200 S6 stars) | 122/151/167/181 | 107/149/162/176 | **128/154/169/185** | 124/152/166/185 |
| Null runs with SDE ≥ 7 (of 200) | 35 | 32 | 48 | 43 |
| Real planets, TLS SDE ≥ 7 (of 949 runs) | 254 | 233 | **276** | 264 |
| Real planets, top-1 peak / iterative TLS (of 724) | 208 / 217 | 192 / 202 | **223 / 236** | 217 / 229 |
| Kepler Q17, 199 planets, blind TLS | 35 | 30 | **39** | 36 |
| TLS candidates re-scored by white-noise box S/N (of 724) | **168** | 153 | 160 | 158 |
| Known-ephemeris box S/N ("MES") ≥ 7.1 (of about 652) | 242 | **271** | 222 | 218 |

- **Blind search: UMI is slightly behind biweight everywhere.** At 0.1% depth the paired injection split is 3 vs 9 (McNemar p ≈ 0.15), so the two are statistically indistinguishable.
- **UMI wins only at a known ephemeris,** or when TLS candidates are re-scored with the same white-noise statistic (+8, [09][09]). That "MES" is a white-noise box S/N, not Kepler TPS MES ([09-15][09]). Per-cadence σ is equal between the two (ratio 0.998), and UMI's depth is +15 ppm higher.
- **Duration:** planets with T14 > 6 h are almost never recovered (UMI 4 of 92, biweight 4 of 92) ([09][09]).
- **Null SDE:** UMI 6.15 ± 2.15 vs biweight 6.35 ± 2.27. The null false-alarm rate at SDE ≥ 7 is 16–24% for every method, so SDE ≥ 7 is not a clean threshold on these light curves ([09][09], [16][16]).
- **Flaws in the experiments themselves:**
  - UMI and H-UMI ran without gap segments while wotan split at gaps ([09-1][09]).
  - H-UMI ran at a 29.4-min cadence on 1-min files ([09-32][09]).
  - The "gold-standard" blind LRT grid is invalid ([09-21][09]).
  - The weighted LRT is set by a hand-picked constant, and its generating code is missing ([09-28][09], [09-29][09]). (2nd pass: true for the shared-7.1 counts. fig14 panel A's counts cancel the constant, but its threshold is not null-calibrated, and a null-matched one turns its "+3 LRT" into LRT 60 vs MES 65.)
  - In the stress tiers, the injected duration does not match the measurement window ([10-10][10], [10-17][10]).
  - Kepler multi-planet hosts are not de-duplicated. The 949 real-planet runs cover 724 light curves, and each is scored against one TLS peak, so the denominators mix per-planet and per-light-curve counts ([09-33][09], [10-3][10], [11-1][11]).
  - Every "Kepler Q15" in the April scripts and docs is actually **Q17**, a 31.8-d quarter. Planets with P > 16 d are then almost undetectable by construction ([10-2][10], [16-13][16]).
  - The null runs are real stars, not signal-free light curves, so the "false-alarm rate" mixes astrophysical signals with detrending artefacts ([09-4][09]).
  - H-UMI runs at a 0.65-d window with cval 3, against 0.5 d for UMI and wotan ([10-14][10], [13-14][13]).
- **Stress tiers 1–2** (grazing, eccentric, multi-planet, long-period, flares, cosmic rays): UMI and biweight detection rates are within ±3 pp. On known-ephemeris S/N, UMI loses the most to flares and spikes ([16][16], [10-18][10]).

### H-UMI results

- **Positive:**
  - Depth accuracy is genuinely better in stored runs: at 0.1% depth, by duration bin, H-UMI 6.3/10.4/8.2/13.3% vs UMI 11.9/16.8/27.3/32.7% ([16][16]).
  - H-UMI wins 468 of 793 planets in the five-way comparison ([16-18][16]).
- **Caveats:**
  - Parameters were tuned on the evaluation stars. The same 1,000-star metric went 14.9 → 12.0 → 9.1% within a week ([16-20][16]).
  - Part of the depth gain may come from the longer window, not the architecture: moving H-UMI from 0.5 d to 0.65 d alone gains 5.3 points at 1000 ppm ([13-14][13]).
  - The residual RMS is 17% higher, and this was never reported. It was measured about 1.0 over unequal point sets, so part of it is H-UMI's larger baseline offset ([14-25][14], [16-19][16]).
  - The baseline offset is about −0.6σ and `bias_correction` is always 0 ([03-3][03]).
  - The cascade diverges ([12-6][12]).
  - Blind detection is worse than UMI (233 vs 254) ([09][09]).
- **Headline H-UMI claims refuted by the stored data:**
  - The SDE-paradox examples are the cadence bug ([16-6][16]).
  - "+34% signal quality" is a median over non-detections ([16-7][16]). (2nd pass: it is a median over all 724 runs, mostly non-detections. On the 87 planets both detect, H-UMI's median is higher, 52.7 vs 43.9.)
  - The "decorrelation discovery" is an i.i.d. bootstrap artefact, while the repo's own Monte Carlo gives lag-1 ρ of 0.84–0.96 ([16-17][16], [13-1][13], [12-29][12]).
  - Gate G6 does not test uncertainty calibration. It compares trends with and without an injected transit, which are identical away from the transit ([16-24][16]).
  - The "false-alarm-matched" thresholds are median-ratio rescalings. Applied consistently, the LD detector's "+17.5%" becomes +5% ([16-9][16]).
  - PHASE-3-SUMMARY was hand-edited, and its gates were cherry-picked ([14-15][14], [14-16][14], [14-17][14], [15-38][15]).

### Negative results worth keeping as one-paragraph notes (then delete the code)

- **Tier 4a/4b options:**
  - Tier 4a (shape-aware): A is a structural no-op, B regresses, C was abandoned ([03-12][03], [11-10][11]).
  - Tier 4b (AR(1) whitening): A is catastrophic (MES detections 41 → 19), B regresses, C was abandoned. That result is partly built in, because the whitened output is scored with unwhitened box metrics ([11-16][11], [16][16] table).
- **CBV cotrending:** negative and methodologically weak ([10][10] 10-22 to 10-29, [02-29][02]).
- **CROWDSAP stratification:** under-powered (LOW bin n = 6), and "confirmed" is unsupported ([10-37][10]).
- **σ calibration 1.279:** analytic, not empirical ([03-4][03], [11-4][11]). Per-star σ cannot change results by construction ([11-8][11]), and its validation is circular ([11-7][11]).
- **LD matched filter:** p = 0.092 ([11-18][11]). The Phase-1 "negative" gate is partly a unit mismatch: WLS gives (Rp/R★)², and ×1.2 gives 15.9% vs box 17.5% ([11-17][11], [16-28][16]).
- **Phase-3 GLS uncertainty:** target failed, bootstrap ratio 0.71 ([11-23][11]).

---

## 5. Top verified problems, ranked

**Verification outcome:**
- 570 issues: 569 verified, **1 partly refuted** ([01-3][01]: `py.typed` *is* shipped; only the type-annotation nit stands), 0 unclear.
- Within verified issues, **6 sub-claims were refuted and corrected in place**: [02-14][02] (wheel part), [03-4][03], [03-24][03], [11-5][11], [15-35][15] and [16-21][16].
- Verifiers changed **19 severities**: 1 up ([17-16][17]) and 18 down. (2nd pass: an executed recheck of the 70 High issues suggests 13 more High → Medium, see [18][18].)

### Correctness (code)

1. **High — NaN poisoning in the fallback path.** One masked NaN erases W trend values. On a real TESS star only 12,726 of 17,508 valid cadences get a finite value on the CPU path. This covers CPU users, W > 512 and any GPU without a kernel ([01-19][01], [02-1][02]).
2. **High — gap and segment detection fails on real files.** `detect_gaps` returns a NaN cadence and no segments because of NaN-TIME rows ([01-7][01]). Padded stars with 360–500 valid points come back all-NaN but are not reported as skipped ([04-6][04]). (2nd pass: the trigger is raw length ≤ half the pad length, so larger buckets fail too, for example a clean 1,000-cadence star.)
3. **High — silent truncation.** Every real light curve loses its tail, because padding is sized from the compacted length but data are copied on the raw grid. On the S1 star tested that was the last 1,076 cadences (about 1.5 d, 5.4%) ([01-13][01], [04-13][04]). (2nd pass: every TESS S1 star tested (40/40 and 200/200), but none of 12 Kepler/K2 files.)
4. **High — transits clipped before UMI sees them.** The 25-sample symmetric clip deletes transits at 30-min cadence, and transits under about 26 min at 2-min cadence ([01-10][01], [04-10][04]).
5. **High — Track B broken on real data.** DC ringing, all-zero output today and all-NaN once 01-7 is fixed, plus the first star's cadence applied to the whole batch ([01-16][01], [01-17][01], [04-15][04], [04-16][04], [04-17][04]). (2nd pass: 01-16's mechanism holds, but its evidence numbers were corrected (std ≈ 1,665, not 455–1,010), and on SPOC input it is currently hidden behind 01-7/01-17.)
6. **High — CLI and documented examples crash.** `--method hierarchical`, the default FITS output, the CPU fallback and the QUICKSTART ([01-23][01], [01-24][01], [01-25][01], [15-2][15], [15-28][15]).
7. **High and Medium — kernel portability and safety.**
   - gfx1200 is hard-coded ([02-11][02]).
   - Linux ROCm cannot compile ([02-12][02]).
   - Kernel launches are unchecked ([02-18][02]).
   - There is no W ≤ 512 guard, so the per-thread buffer can overflow ([02-19][02], [01-29][01]).
8. **High — H-UMI correctness.** Layer 2 extrapolates across segments ([03-1][03]). The cascade gate is pooled per batch, so a star's output depends on its batch-mates ([03-2][03]). The batch API also drops segmentation and NaN guards, and returns `None` for failed stars without logging ([03-7][03], Medium).
9. **Medium — estimators assume a baseline of exactly 1.** A −450 ppm offset makes a 1000 ppm WLS depth +45% too deep ([02-22][02], [05-17][05], [02-27][02]).
10. **High — bugs that invalidate stored benchmark results.**
    - The baseline is added twice in the varstar scripts ([14-29][14], [14-31][14]). (2nd pass: real, but depth moves only 0–17 ppm on quiet stars, downward, and these scripts save nothing, so Medium.)
    - LombScargle coefficients are unpacked in the wrong order ([10-1][10]).
    - The injected duration does not match the window ([10-10][10], [10-17][10], [11-20][11]).
    - H-UMI cadence is wrong on short-cadence files ([09-32][09]).

### Science validity (paper and docs claims)

1. **High — the offset is σ-proportional, not constant.**
   - It breaks TLS unless the flux is renormalised: at −0.2σ, SDE drops to 0 ([16-5][16]). The verifier confirmed the mechanism from the TLS source but did not re-run the synthetic SDE numbers. (2nd pass re-ran them: at −0.2σ SDE was *inflated* to 18.7–21.2 in 4 realisations, and SDE 0 appeared from −0.3σ on. The switch sits near √duty × depth ≈ 0.21σ, so which side −0.2σ falls on depends on the setup. Inflation at small offsets and erasure at larger ones both hold.)
   - It shifts the matched-filter null by ≈0.41·√N_in ([05-21][05]).
   - The paper's §4.5 false-positive argument is therefore invalid ([02-2][02], [08-2][08], [16-3][16], [01-27][01]).
2. **High — unbacked or contradicted headline numbers.** [08-4][08], [08-5][08], [07-2][07], [07-24][07], [06-11][06]. (2nd pass: all five look Medium. None of these numbers was shown wrong: the 08-5 Kepler/K2 values, the 16 Kepler cells of 08-4 and the 07-2 literals regenerate from the stated protocol, and the "contradicting" JSONs are stale or use another metric. What remains is missing provenance.) The merged UMI-vs-wotan table sets two error metrics side by side and hard-codes two rows ([12-10][12]).
3. **High — the "held-out" set is not held out** ([08-1][08], [06-33][06]).
4. **High — the theory numbers are wrong.** ARE ([07-20][07], [08-3][08], [15-22][15]); breakdown ([06-22][06]); an α table with invented values and a fake plateau ([15-21][15], [08-14][08]). (2nd pass: ARE and the α table hold. The breakdown number is unsupported rather than wrong, because the shipped estimator breaks at about 40%; 06-22 looks Medium.)
5. **High — "recovers more planets" means depth wins.** TLS detection ranks UMI below biweight ([15-1][15], [16-8][16]). Even the depth-win count breaks 8 ties in UMI's favour ([06-20][06], Medium).
6. **High — the published Fig 5 right panel is numerically wrong** ([07-1][07]).
7. **Medium — speed claims are not like-for-like.** [08-10][08], [06-8][06], [07-26][07], [17-20][17].
8. **Medium — assorted factual errors.** Noise mapping off by 2.5 mag ([08-8][08]); GP speed ([08-6][08]); Q2 is short cadence ([08-9][08]); v2 dropped the unfavourable regime and the CIs ([08-12][08]).
9. **High, H-UMI only — findings-doc claims.** [16-6][16], [16-7][16], [16-17][16], [16-24][16], [13-1][13], [13-6][13], [14-20][14]. Also:
   - The "ρ ≈ 0 at lags 1–300" behind the diagonal noise model is never measured at those lags ([12-29][12]).
   - The per-star σ "validation" is circular ([11-7][11]).
   - "WLS loses to box" is a unit mismatch ([11-17][11]).
   - The "adaptive bias correction" check measures depth bias, not the baseline offset, and validates a correction that is identically zero ([12-16][12]).

### Reproducibility

1. **High — a single copy of 24k lines**, and a partial commit breaks import ([17-25][17]).
2. **High — inputs gone, and re-runs overwrite results with empty files.** [17-24][17], [06-1][06], [10-12][10], [12-2][12], [14-1][14], [14-13][14], [14-28][14]. (2nd pass: all reproduce. 10-12 looks Medium, because it needs a manual re-run and S6–S12 can be re-downloaded.)
   - The documented multisector regeneration command reports "UMI wins 0/15" on any fresh build. It swallows the error from a removed kernel entry point ([06-36][06]).
   - A filtered TLS run overwrites the canonical `tls_detection.json` with zero UMI detections, and `generate_figures` falls back to that file ([09-3][09], Medium).
3. **High — the committed script cannot reproduce the committed JSON** (827 vs 802 planets) ([06-18][06]). (2nd pass: the committed script does compute Welsch; only savgol has no committed producer. The 3-method result gives a similar 54% UMI share, so Medium.)
4. **Medium — the PyPI build matches no commit, and version sources disagree** ([17-1][17], [17-2][17]).
5. **Medium — the manuscript, design docs and logs were never committed** ([17-11][17]).
6. **Medium — missing generators and hand-edited reports.** Fig 1 and `asymmetry_10k_stars.json` have no generator ([07-4][07], [08-34][08], [07][07]). `PHASE-3-SUMMARY.md` flips its conclusions when regenerated ([14-16][14]).
7. **Medium — no provenance, and mixed metrics across scripts** ([12][12] cross-file, [06-2][06], [08-7][08]).

### Maintainability

1. **Medium, with High parts — CI will go red.** Ruff drift today. Once the April work lands, 5 tests fail and batman is undeclared ([17-7][17], [17-8][17], [05-16][05], [05-23][05], [05-34][05]). (2nd pass: all reproduce, but 05-16, 05-23 and 05-34 look Medium, not High: they are test/CI failures, and no library result is wrong.)
2. **Medium — no kernel test, and CI never compiles or runs kernels** ([05-6][05], [05-7][05], [17-10][17]).
3. **Medium — vacuous tests, and dead code under test** ([04-19][04], [04-23][04], [04-1][04], [04-7][04]).
4. **Medium — massive helper duplication across about 60 benchmark scripts** (section 6).
5. **Medium — duplicated implementations.** Three median implementations, two kernel loaders, and two copies of each kernel source (`.cu` and hand-hipified) ([02][02] cross-file).
6. **Medium — dependencies and package-data are wrong** ([17-3][17], [17-5][17]).
7. **Medium — both setup scripts are broken.** `setup_cuda.bat` aborts at L32 on every run ([17-16][17], [17-14][17], [17-15][17], [17-18][17]).
8. **Medium — docs drift from the code** (section 6).

---

## 6. Where it can be improved

### Code quality (small, local fixes)

- **NaN handling.** Mask flux with `torch.where(valid, flux, 0)` once, at the `umi_detrend` entry, and do the same in `fft_highpass`. That fixes [01-19][01], [02-1][02] and the NaN half of [01-17][01].
- **`detect_gaps`.** Use only finite, valid time, and take boundaries from the previous valid sample ([01-7][01]).
- **Padding.** Size `pad_length` from the raw length ([01-13][01]).
- **Quality mask.** Add bit 128 (Manual Exclude) to the TESS bitmask, or stop interpolating across flagged cadences ([01-5][01]).
- **Defaults.** Keep one set: α 2.0 with 5 iterations everywhere ([01-20][01]).
- **Kernel safety.** Check W ≤ 512 and error-check launches inside the C++ wrapper, so every caller is protected ([02-19][02], [02-18][02], [01-29][01]).
- **CLI.** Wire or delete `--cval`, `--cutoff-days` and the mission bitmask. Remove `--method hierarchical` until it is wired ([01-26][01], [01-23][01]).
- **Offset.** Replace the constant `UMI_BIAS_PPM` table and `--bias-correct` with median renormalisation, which every benchmark already applies ([01-27][01], [02-2][02], [16-5][16]).

### Dead code and experiments to delete

Commit everything once to a private WIP branch first (section 7, item 1), so the history keeps what you delete.

- **Library:**
  - `gaps.interpolate_small_gaps` and its 7 tests, plus the unused conftest fixtures ([04-7][04], [04-1][04]);
  - `umi_median_mad` ([02][02]);
  - the H-UMI Tier 4a/4b options, about 300 lines ([03-12][03]);
  - `_irls_poly_fit`, `_select_poly_degree`, `flux_derot`, most of `layer3_global`, and the always-zero `bias_correction` plumbing ([03-15][03], [03-3][03]).
- **Track B, if nothing consumes it.** Its output has been all zeros on real SPOC data without anyone noticing ([01-17][01]).
- **Scratch and duplicates:**
  - `csrc/build/test_*.cpp` and the orphan binaries ([17-5][17], [02-31][02]);
  - `TORCHFLAT-DESIGN (1).md`, `overleaf/preprint.tex` and the top-level PDFs, `paper/preprint.tex` ([17-23][17], [08-33][08]);
  - the `refs/original` ref, `benchmarks/.gitkeep` and `.benchmarks/` ([17-26][17]).
- **Setup scripts:** delete both, or replace them with a roughly 20-line `torchflat diagnose` ([17-14][17] to [17-19][17]).
- **Invalid or superseded experiments** (keep a note of each conclusion):
  - blind LRT ([09-21][09]) and weighted LRT ([09-28][09]);
  - `tier3_core_variants` (broken, [10-26][10]);
  - `accuracy_combos` (no-ops, [12-1][12]);
  - PLATO simulation ([14-6][14]);
  - the varstar 2F scripts ([14-29][14]);
  - the CBV tiers ([10][10]).
- **Logs:** move `logs/` to an archive. All 35 predate UMI, and none backs a paper number ([17-21][17]).

### Duplicated benchmark helpers

Counts come from the cross-file sections of each batch:

| Helper | Copies | Batch |
|---|---|---|
| FITS or star loader (`load_stars`, `load_lc`) | about 10 in paper-era, 10 in H-UMI set 1, 9 in set 2, 3+ in the tiers | [06][06], [12][12], [13][13], [10][10] |
| Depth measurement (`rd`, `measure_depth`, `measure_recovered_depth`) | 9, 10, 7 | [06][06], [12][12], [13][13] |
| Box injection or `inject_transit` | 8 (H-UMI set 2), 4 (tiers) | [13][13], [10][10] |
| Known-ephemeris box S/N ("MES") | 4 (detection), 9 (tiers) | [09][09], [10][10] |
| TLS worker; planet or KOI catalog loader | 4 + 4; 6 + 5 | [09][09], [10][10] |
| UMI/H-UMI tensor wrappers; `_get_device` | 5; 7 | [09][09], [10][10] |

- **The copies have drifted.** They disagree on minimum valid points, the flux-error filter, float32 vs float64, first vs last catalog row, median/MAD vs mean/std, and whether segments are used.
- **UMI is reached three different ways**, including a removed kernel entry ([06][06]).
- **The quality mask 3455 is inlined** instead of importing `_utils.TESS_QUALITY_BITMASK`: 11 times in the 9 paper-era scripts ([06][06]), and 44 times in 42 files across `benchmarks/` and `figures/` (critic grep).
- **Fix:** one `benchmarks/_common.py` of about 100–150 lines, containing:
  - `load_lc` that returns TESSMAG/KEPMAG/CDPP metadata;
  - `inject`, with a duration that is actually honoured;
  - a signed `measure_depth`;
  - `detrend(method, ...)`, which always passes real segments;
  - `box_snr` and `tls_run`;
  - a `save_results` that records the git SHA and config and refuses to write when zero stars loaded.

  The batches estimate that this removes about 400 lines ([12][12]), about 400 ([13][13]) and about 800 ([09][09]), and it would have stopped several bugs from spreading ([10][10]).

### Test gaps

- **Real-shaped input.** Add one small committed fixture in real SPOC shape: NaN-TIME rows, NaN flux, quality flags and an orbit gap. It would have caught [01-7][01], [01-13][01], [01-17][01] and [01-19][01] ([04][04]).
- **Kernel parity.** A kernel-vs-fallback test marked `gpu` ([05-6][05]).
- **Offset.** A test that the baseline offset is about −0.41σ at α = 2 ([05-2][05]).
- **Pipeline tests that can fail.** They must assert non-`None` results ([04-19][04]). Add a CLI smoke test ([04-21][04]). Make the determinism test real ([04-23][04]).
- **Injection tests.** Run them at the paper's α 2.0 with 5 iterations and a tighter tolerance ([05-10][05], [05-11][05]).
- **Suite runtime.** Mark the 7-minute H-UMI CPU tests `slow` ([17-8][17]).

### Performance

- **Fallback memory.** The fallback materialises `[B, N_pos, W]` (W× memory), and W > 512 silently falls back to it ([02-5][02]). Either raise the kernel limit, as the H-UMI kernel already supports W ≤ 1025, or chunk the fallback.
- **H-UMI memory.** The σ refinement is O(B·L·W), over 10 GB at the batch defaults ([03-9][03]). A dense [k,k] matrix is built only to compute a diagonal sum ([03-10][03]).
- **H-UMI W > 512.** Layer 1 falls back to a per-position Python loop ([03-19][03]).
- **Gap filling.** It is a Python loop in `assemble_batch` ([01][01], [04-7][04]). It was about 25% of pipeline time in the March timing logs ([17][17] logs).
- **Speed numbers.** Re-measure with a committed script before quoting any figure ([17-20][17]).

### Docs drift

- **README:** "recovers more planets" ([15-1][15]), crashing commands ([15-2][15]), wrong parameter table ([15-7][15]), broken reproduction commands ([07-18][07], [15-8][15]), and 1.5-d window advice that forces the slow NaN-poisoned path ([15-10][15]).
- **ALGORITHM.md:** invented α table ([15-21][15]); efficiency and bias statements ([15-22][15]). (2nd pass: the efficiency error holds. −122 ppm has no source but is plausible (a fresh −148 to −158 ppm on Kepler Q16), and the breakdown statement holds at α = 2.)
- **QUICKSTART:** crashes ([15-28][15]).
- **PROMOTION-PLAN outreach drafts:** they repeat claims the repo contradicts. Hold them during the revision ([15-30][15]).
- **TODO.md:** stale, and its R-labels collide with the referee's ([15-13][15], [15-14][15]).
- **H-UMI:** the public docs never mention it, although `__init__` exports it ([15][15]). The H-UMI docs and specs are frozen drafts ([16][16]).

---

## 7. What we could change

Efforts are rough, for one person. Deletion and simplification are preferred. Nothing here has been done. Items 1 and 12 publish or commit, so they need your explicit go-ahead.

### Now (this week; each under about a day)

| # | Change | Effort | Evidence |
|---|---|---|---|
| 1 | **Back up the April work.** Fix `.gitignore` L44 first, then put everything on a private WIP branch or remote, including `hierarchical_kernel_hip.cpp`, `tls_detection_umi_humi.json`, `docs/`, `overleaf/v2/` and `logs/`. Archive the gitignored `benchmarks/results/*/cache/` arrays (11,440 files, ~430 MB) outside git, because item 7 needs them | 30 min | [17-25][17], [17-11][17], [17-12][17], [02-14][02] |
| 2 | Before running anything, copy `benchmarks/results/` (including its gitignored caches) and `results/hierarchical/` aside, or add a zero-stars guard | 15 min | [10-12][10], [12-2][12], [14-1][14], [14-13][14] |
| 3 | Make CI green on HEAD: pin `ruff==0.15.8`, add `[tool.ruff.lint] select = ["E4","E7","E9","F"]`, and bump the actions to their Node-24 majors | 15 min | [17-7][17], [17-9][17] |
| 4 | One version source (dynamic from `__init__`), and reinstall the editable installs | 15 min | [17-2][17] |
| 5 | Re-download the TESS S6/S7/S12 SPOC 2-min files from MAST, commit manifests (file, TIC, md5), and add one `TORCHFLAT_DATA` env var | half a day (mostly download) | [17-24][17], [06-1][06] |
| 6 | Fix the three pipeline data bugs, each with one real-shaped test: NaN masking, `detect_gaps`, pad length. These gate any R1/R2 run through the pipeline | 1 day | [01-19][01], [02-1][02], [01-7][01], [01-13][01], [04][04] |

### Next (the revision window, 1–3 weeks)

| # | Change | Effort | Evidence |
|---|---|---|---|
| 7 | **R17 null analysis** from the 800 cached null light curves: mean and variance of SDE and box S/N per method, with and without renormalisation, and offset vs σ. CPU only | 1–2 days | [09][09], [16-5][16], [05-21][05], [02-2][02] |
| 8 | **R1/R2 detection experiment:** injections plus blind TLS, stratified by magnitude, on restored S6 and Kepler Q5, with segments, correct cadence and honoured durations. The design doc's Tier 3 plan is the template | 1–2 weeks | [09-1][09], [09-32][09], [10-10][10], [15-16][15] |
| 9 | **Regenerate the tables from saved JSON:** `bootstrap_ci.py` saves per-star rows, one metric, source or drop the 32 unsourced cells, re-run the Kepler/K2 baselines. (2nd pass: CPU re-runs in `_recheck/` (07-2, 08-4b, 08-5) already reproduce the Kepler/K2 values and the 16 Kepler cells; committing such a script would source them.) | 3–5 days | [06-11][06], [06-2][06], [08-4][08], [08-5][08] |
| 10 | **Figures:** fix Fig 5, fix fonts (draw at print size), and add a Fig 1 generator | 1 day | [07-1][07], [07-5][07], [07-4][07] |
| 11 | **Speed table:** one committed script, the same stars and I/O boundary, wotan with `Pool(12)`, detrend-only and full-pipeline rates reported separately | 1 day | [17-20][17], [06-8][06], [08-10][08] |
| 12 | **Release hygiene:** tag-triggered publish from a clean tree; fix the dependencies (drop scipy; `cli` and `ld` extras); explicit package-data; `python -m build` in CI | half a day | [17-1][17], [17-3][17], [17-5][17] |
| 13 | **Delete the bias table and `--bias-correct`,** and document renormalisation instead | 2 h | [01-27][01], [02-2][02] |
| 14 | **`benchmarks/_common.py`** for every script written or kept for the revision | 1 day | section 6 |
| 15 | **Tests:** kernel parity (gpu), offset, non-`None` pipeline results, real-shaped fixture, CLI smoke test | 1 day | [05-6][05], [05-2][05], [04-19][04], [04-21][04] |

### Later (after the revision)

| # | Change | Effort | Evidence |
|---|---|---|---|
| 16 | Decide Track B and the pre-detrend clip: delete them if unused, otherwise make them time-based and NaN-safe | 2 h (delete) or 1 day (fix) | [01-10][01], [01-16][01], [01-17][01] |
| 17 | Kernel portability: Linux ROCm through `cpp_extension.load` with the arch taken from `gcnArchName`; an `nvcc -c` compile job in CI; W > 512 support | 2–3 days | [02-11][02], [02-12][02], [17-10][17], [02-5][02] |
| 18 | H-UMI to main in reviewable pieces behind green CI. First fix segments, the batch gate and the offset; delete Tier 4a/4b; fix the correlation model; re-validate on held-out stars before any second paper | 1–2 weeks | [03-1][03], [03-2][03], [03-3][03], [03-12][03], [13-1][13], [16-20][16] |
| 19 | Delete or archive invalid experiments, logs, setup scripts, duplicates and cruft (section 6) | half a day | [09-21][09], [17-21][17], [17-23][17], [17-26][17] |
| 20 | Depth and LD estimators: fit a baseline term; use observed depth rather than (Rp/R★)²; account for impact parameter and supersampling | 2–3 days | [02-22][02], [02-23][02], [02-25][02], [02-26][02] |
| 21 | One results location, with a git SHA and config in every JSON | 1 day | [17-21][17], [12][12] |

---

## 8. Bridge to the referee revision (R1–R19): audit facts only

The manuscript line map for every comment is in [08][08] ("Referee comment → manuscript line map"). The revision plan itself will be in a separate document.

| R | Topic | What the audit established | Evidence |
|---|---|---|---|
| R1 | Detection claims are speculative | Every paper experiment measures depth only. The repo's own blind searches put UMI slightly behind biweight: TLS 254 vs 276 of 949; injections at 0.1% 122 vs 128 of 200 (p ≈ 0.15); iterative TLS 217 vs 236; Q17 35 vs 39. UMI leads only at a known ephemeris, or by 8 of 724 when TLS candidates are re-scored with white-noise box S/N. The README's "recovers more planets" means depth wins | [08][08] map, [09][09], [10][10], [15-1][15], [16-8][16] |
| R2 | Injection/detection across magnitude | The main detection injection set is 200 S6 stars, one P/D, depths ≥ 1000 ppm, no magnitude recorded, and the FITS are gone. The Tier 1/2 stress injections have a duration/window mismatch ([10-10][10]). Join keys exist: TIC/KIC map to TOI `TESS Mag` and `koi_kepmag`, and the headers carry TESSMAG, KEPMAG and CDPP. The design doc's 64,000-injection Tier 3 plan was never run. Several pipeline and benchmark bugs must be fixed first | [09][09], [17-24][17], [15-16][15], [01-10][01], [01-13][01], [01-19][01], [09-1][09] |
| R3 | 6-h timescale vs durations | UMI 0.5-d window, α 1.5: median depth error 0.4/1.2/1.6/8.6/64% at 1/2/3/5/8 h. At 0.1% depth UMI goes from 11.9% (2–3 h) to 32.7% (5–6 h). T14 > 6 h recovered in 4 of 92 (confounded with 32-d Q17). The 1.5-d advice forces W = 1081 onto the slow path. The pre-clip is 25 samples (50 min on TESS), whatever the window. The "4–17% of the window" argument in `results/theoretical_analysis.md` (not in the paper) is wrong: a 3-h transit fills 25% of W = 361 and a 6-h transit fills 50% | [06][06], [16][16], [09][09], [15-10][15], [02-5][02], [01-10][01], [07][07] |
| R4 | Flares are one-sided | UMI is the least flare-robust method: MES −30% vs biweight −20% (50 flares), −14% vs −3% (200 spikes). Asymmetry penalises downward residuals, and upward events inflate the upper-RMS scale | [10-18][10] |
| R5 | `⌊0.5/Δt⌉ \| 1` notation | The code rounds, takes max(·,3), then applies bitwise OR 1 to force an odd width (360 → 361). The referee's "minimum of one cadence" reading is not what it does; it needs words | [08][08] map, [02][02] (`umi.py` L73–L83) |
| R6 | "light curves"; 1000 ppm timescale | 1000 ppm per 2-min cadence is T≈9.5. A 1-h CDPP of 1000 ppm is T≈12.5–13 (the referee says 12.8). Median Tmag of 398 S1 headers is 9.62 | [08-8][08] |
| R7 | Single metric, no magnitude split | Two metrics are mixed (error of the median vs median per-star error), and recoveries ≤ 0 are dropped (77 of 1000 at 500 ppm). The "variable" quartile is really faint stars. Kepler Q5 median Kp is 14.5 | [06-2][06], [08-7][08], [14-23][14], [08-11][08] |
| R8 | Explain "unfold" | Ready text: a strided `[B, N_pos, W]` view, row p = `flux[p:p+W]`, materialised by `.contiguous()` at W× memory; the kernel indexes directly. The "6.6 GB" figure is a full-pipeline peak, not an unfold measurement | [02][02] summary, [08][08] C17 |
| R9 | −451 ppm offset | About −0.41σ per light curve: −40 ppm at σ = 100, −2,032 ppm at σ = 5,000. By class: −340 / −1,473 / −7,240 ppm. Cached nulls: median −444 ppm, IQR 1,582. The "variability-indexed table" does not exist. α = 1 gives −41 ppm for variables, not −2. Track A windows remove the offset; `detrended` keeps it | [02-2][02], [06-24][06], [16-3][16], [01-27][01], [08-13][08], [01][01] |
| R10 | "0.1% error"; cite LC products | TESS: SPOC 2-min PDCSAP, bitmask 3455, which omits bit 128. Kepler: LC PDCSAP Q5/Q9/Q17 plus short-cadence "Q2". K2: C5 LC PDCSAP. The TOI list comes from ExoFOP (Guerrero 2021), not NEA. Six of the referee's seven BibTeX entries apply; Caldwell 2020 does not (no FFI) | [08][08] product table, [08-27][08], [17-24][17], [01-5][01] |
| R11 | Error larger for shallow transits | Dropping recoveries ≤ 0 inflates the shallow columns. Signed bias is −17.3% at 500 ppm and −12.7% at 1000 ppm. UMI's absolute depth deficit is roughly constant, about −150 to −250 ppm, so relative error scales as 1/depth; the GP oracle is about −10 ppm | [08-7][08], [16][16], [12][12] |
| R12 | Section title | "Known Planet Recovery" is lowest depth error: 14 ties, 163 margins under 1 pp. The published Fig 5 right panel is wrong | [08-15][08], [07-1][07], [15-1][15] |
| R13 | Star size behind "super-Earth" | No stellar radius appears anywhere. 1000 ppm for a 1.7 R⊕ planet needs R★ ≈ 0.49 R☉; 0.1% on a Sun-like star is 3.45 R⊕. The docs call 500–3000 ppm "super-Earth" | [08][08] map, [07][07], [16][16] |
| R14 | Kepler fraction with > 1% variability | No Kepler statistic exists. The only proxy is TESS: 15 of 100 S6 stars have raw IQR/median > 1%, noise-inflated. It is computable from `data/kepler` Q5 (13,673 files) | [14][14], [08][08] map, [17][17] data layout |
| R15 | Stellar radius in Fig 3 | 0.05–0.5% is shaded "Super-Earths & Sub-Neptunes", which is 2.4–7.7 R⊕ for a Sun-like star. A 0.5% Neptune needs R★ ≈ 0.50 R☉; Neptune/Sun is 0.126% | [07][07], [08][08] map |
| R16 | Figure fonts | Printed at 3–6 pt: Fig 6 legend 3.1 pt, Fig 4 ticks 4.6 pt. Figures are drawn 1.3–2.8× larger than printed. Fig 1 has no generator | [07-5][07], [08-26][08], [07-4][07] |
| R17 | Offset vs detection statistics; scaling with transits | The offset is σ-proportional. TLS assumes a baseline of 1: −0.2σ gives SDE 0, and −0.1σ inflates SDE to 10.33, against 7.72 at zero offset and 8.09 after renormalisation (a synthetic audit check whose mechanism the verifier confirmed from the TLS source; 2nd pass: at −0.2σ, 4 fresh realisations gave an inflated SDE of 18.7–21.2 instead of 0, and SDE 0 appeared from −0.3σ). The matched-filter null shifts by ≈0.41·√N_in (+4.6 at P = 50 d, +9.0 at 27 d), which is the requested scaling with the number of transits. After median renormalisation the null SDE is not inflated (6.15 vs 6.35), and false alarms are 35 vs 48 of 200. 800 null caches exist (gitignored; see section 7, item 1); there are no MES or LRT null runs | [16-5][16], [05-21][05], [02-27][02], [09][09] |
| R18 | PLATO "bright stars" | No magnitude or timescale is given. "2-minute cadence" is wrong for PLATO (25 s / 2.5 s / 600 s). The reference is dated | [08-22][08], [08][08] C61–C62 |
| R19 | Acknowledgements | No MAST/NASA text. lightkurve is thanked but never used. astropy, numpy, scipy, matplotlib and celerite2 are used but not acknowledged | [08-24][08], [08-29][08] |

---

## 9. Index

| Batch | Scope | Issues | Verified / refuted / unclear | High / Med / Low |
|---|---|---:|---|---|
| [01][01] | Core package: pipeline, preprocessing, CLI (12 files) | 33 | 32 / 1 partly / 0 | 8 / 16 / 9 |
| [02][02] | UMI, kernel loader, CUDA/HIP kernel, depth/LD/CBV estimators | 32 | 32 / 0 / 0 | 3 / 16 / 13 |
| [03][03] | H-UMI `hierarchical.py` and its kernel | 29 | 29 / 0 / 0 | 2 / 14 / 13 |
| [04][04] | Core-pipeline tests | 23 | 23 / 0 / 0 | 5 / 8 / 10 |
| [05][05] | UMI, kernel, injection and H-UMI tests | 39 | 39 / 0 / 0 | 3 / 23 / 13 |
| [06][06] | Paper-era benchmark scripts | 37 | 37 / 0 / 0 | 6 / 23 / 8 |
| [07][07] | `generate_figures.py`, `results/` summaries and JSONs | 43 | 43 / 0 / 0 | 4 / 26 / 13 |
| [08][08] | Submitted manuscript v2, bib, number cross-check, R1–R19 line map | 34 | 34 / 0 / 0 | 5 / 16 / 13 |
| [09][09] | April detection benchmarks (TLS, MES, LRT, iTLS) | 40 | 40 / 0 / 0 | 3 / 19 / 18 |
| [10][10] | Stress tiers 1–5, CBV, crowding, multi-sector | 40 | 40 / 0 / 0 | 4 / 23 / 13 |
| [11][11] | σ calibration, LD detector, GLS phases | 29 | 29 / 0 / 0 | 3 / 16 / 10 |
| [12][12] | H-UMI benchmarks, part 1 | 31 | 31 / 0 / 0 | 4 / 18 / 9 |
| [13][13] | H-UMI benchmarks, part 2 | 24 | 24 / 0 / 0 | 2 / 12 / 10 |
| [14][14] | H-UMI benchmarks, part 3 (sweeps, summaries, variable stars) | 35 | 35 / 0 / 0 | 6 / 16 / 13 |
| [15][15] | README, `doc/`, TODO, design doc, phase plans | 40 | 40 / 0 / 0 | 5 / 23 / 12 |
| [16][16] | H-UMI docs, validation reports, April specs and plans | 35 | 35 / 0 / 0 | 6 / 21 / 8 |
| [17][17] | Packaging, CI, `.gitignore`, setup scripts, logs, `dist/`, data, git state | 26 | 26 / 0 / 0 | 1 / 14 / 11 |
| **Total** | | **570** | **569 / 1 partly / 0** | **70 / 304 / 196** |

Other files in this folder:
- `PLAN.md`: batch plan and scope.
- `RESUME.md`: workflow state and your earlier decisions (UMI-only revision, nothing committed).
- `referee_report.md`: the OJAp report, verbatim, numbered R1–R19.
- `_state/pytest_cpu.txt` and `_state/ruff.txt`: the test and lint runs cited above.

## Audit coverage & caveats

**Files audited line by line (about 165 in total):**

| Batch | Files |
|---|---|
| 01 | 12 core-package files (1,757 lines) |
| 02 | 8 sources (`umi.py`, `_kernel_loader.py`, `umi_kernel.cu`, `umi_ext.cpp`, `hierarchical_ext.cpp`, `depth_estimator.py`, `ld_detector.py`, `cbv.py`) plus 6 handwritten files in `csrc/build/` (`umi_kernel_hip.cpp` diffed against the `.cu`) |
| 03 | `hierarchical.py` and `hierarchical_kernel.cu`; `hierarchical_kernel_hip.cpp` as a diff only |
| 04 | 13 core-pipeline test files |
| 05 | 9 UMI, kernel, injection and H-UMI test modules (2,248 lines) |
| 06 | 12 paper-era benchmark scripts |
| 07 | `generate_figures.py` and the 7 `results/*.md` summaries |
| 08 | `overleaf/v2/preprint.tex`, `references.bib` and `paper/email_hippke_draft.md`, plus a v1/v2 version diff |
| 09 / 10 / 11 | 12 detection scripts / 9 stress, CBV and crowding scripts / 11 σ, LD and GLS scripts |
| 12 / 13 / 14 | 10 / 10 / 11 scripts in `benchmarks/hierarchical/` |
| 15 | 12 docs: README, TODO, design doc, `doc/` ×3, PROMOTION-PLAN, `docs/phases/` ×5 |
| 16 | 11 H-UMI docs, reports, plans and specs |
| 17 | 6 config files: pyproject, `ci.yml`, `.gitignore`, both setup scripts, `.claude/settings.json` |

**Checked for structure and headline numbers only:**
- the result JSONs in `results/`, `results/hierarchical/` and `benchmarks/results/`;
- the 35 `logs/*.json` (read in full, but documented as one group);
- the `dist/` wheel and sdist, and the egg-info;
- the `data/` layout and the FITS headers used for spot checks;
- the git state.

**Skipped:**
- `.venv312/` and the raw FITS in `data/`;
- the ~11.4k cache arrays under `benchmarks/results/*/cache` (read only for the recomputations quoted in batches 09 and 16);
- compiled binaries in `torchflat/csrc/build/`;
- PNG/PDF figures (opened only to confirm specific issues, such as Fig 5);
- byte-identical duplicates: `TORCHFLAT-DESIGN (1).md`, `overleaf/preprint.tex`, `overleaf/v1/*` and `overleaf/*.bib`.

**Models:** batches 01–10 were audited on Opus 5. Batches 11–17, plus all verification of batches 01–17, ran on Opus 5.5.

**Verification verdict totals:** `{"verified":569,"refuted":1,"unclear":0}`. The one refutation is partial (01-3). 6 sub-claims were corrected in place and 19 severities changed (section 5).

**Caveats:**
- All verification was read-only and CPU-only. Five items still need a GPU (section 3). (2nd pass: four, since the 14-29 effect was measured on CPU.)
- The verifier confirmed the mechanism of 16-5's synthetic TLS SDE values but did not re-run them. (2nd pass re-ran them; the −0.2σ value did not reproduce, see [18][18].)
- **Second pass (2026-09-23):** all 70 High issues were re-checked independently, mostly by running scratch scripts in `_recheck/`. 53 reproduced, 15 partly reproduced, 1 was confirmed by reading only (02-11, needs AMD hardware) and 1 did not reproduce (08-5, whose numbers regenerate exactly). 13 look Medium rather than High (70 → 57 High if adopted). Details, and the list of notes added to this overview, are in [18-high-severity-recheck.md][18].
- "All 6 CI cells fail" (17-8) is inferred from deterministic failures, not run.
- The root cause of the `test_cpu_constant_flux` failure is untraced.
- Batch 11 keeps the scripts' "Q15" label for what are Q17 files (10-2).
- No stored JSON records a git SHA, and `hierarchical.py` changed after most H-UMI JSONs were written. Recomputed numbers therefore describe the stored outputs, not the current code.
- **Critic pass (2026-09-23)** checked these directly against the source and stored results:
  - window, defaults and `UMI_BIAS_PPM` in `umi.py`, and the pipeline defaults;
  - the `__init__` exports and version;
  - the kernel-loader flags and the H-UMI constants;
  - all line, file and size counts in section 3, and the diffstat;
  - `humi_aggressive.json`, `multi_mission.json` and the known-planet wins, ties and margins;
  - the TLS injection, real-planet and null-SDE counts, and McNemar 3 vs 9 (p = 0.146);
  - the CI workflow, pyproject, and the pytest and ruff logs;
  - a fresh CPU run of the UMI offset: −0.406σ, −0.401σ and −0.403σ at σ = 100, 1,000 and 5,000 ppm.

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
[18]: 18-high-severity-recheck.md

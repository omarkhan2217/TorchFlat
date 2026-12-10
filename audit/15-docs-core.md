# 15 — Core documentation, design doc, TODO, phase plans

> **Scope.** This batch covers twelve documentation files: `README.md` (253 lines), `TODO.md` (266), `TORCHFLAT-DESIGN.md` (1280), `doc/ALGORITHM.md` (187), `doc/API.md` (188), `doc/QUICKSTART.md` (119), `docs/PROMOTION-PLAN.md` (129), `docs/phases/README.md` (50) and `docs/phases/PHASE-1…4` (335/388/339/282). I read every line and went section by section. Every checkable claim was compared against the code (`torchflat/cli.py`, `umi.py`, `pipeline.py`, `gaps.py`, `_kernel_loader.py`, `hierarchical.py`, `csrc/*.cu`), the result files (`results/*.json|md`, `results/hierarchical/*`, `benchmarks/results/*`), the installed `wotan` 1.10 source, and the manuscript (`overleaf/v2/preprint.tex`). I also used the earlier batch reports 01, 02, 07, 08, 09 and 10 and cite them where they already hold the proof. I ran only read-only commands: grep, git metadata, JSON-structure one-liners, and one CPU-only torch check of big-endian conversion. Audit date **2026-09-22**. Severity legend: 🔴 High = wrong results, a crash, data loss or an invalid science claim; 🟠 Medium = a latent bug, or something fragile, misleading or hard to reproduce; 🟡 Low = dead code, style or a nit.
>
> **Git state.** `README.md` and `doc/*.md` are tracked and unmodified; they were last changed in 116b9ec (v0.9.22) and 70cc0e7. `TODO.md`, `TORCHFLAT-DESIGN.md` and everything under `docs/` are **untracked because they are gitignored**: `.gitignore:9` `TODO.md`, `.gitignore:8` `TORCHFLAT-DESIGN*.md`, `.gitignore:7` `docs/`. Their history, and the design decisions they record, are therefore not versioned. `TORCHFLAT-DESIGN (1).md` is byte-identical to `TORCHFLAT-DESIGN.md` (md5 `b6ec16c1…`).

## Batch summary

- **What these files are.** Two groups:
  - The *public* docs are the README and `doc/{ALGORITHM,API,QUICKSTART}.md`. They are shipped on GitHub, and the README is the PyPI long description (`pyproject.toml` `readme = "README.md"`).
  - The *private planning* docs are `TODO.md`, `TORCHFLAT-DESIGN.md`, `docs/PROMOTION-PLAN.md`, and a four-phase plan for H-UMI in `docs/phases/`.

  The public docs describe UMI v0.9.x and do not mention H-UMI at all, even though `torchflat/__init__.py` now exports `hierarchical_detrend`. The planning docs are frozen snapshots from 2026-03-28 to 2026-04-09, and none of them was updated after the work they plan was done.
- **The repo's own data contradict several headline public claims.**
  - The README and promotion drafts say UMI "recovers more planets (425) than biweight, Welsch, and Savitzky-Golay combined". Those 425 are wins on depth error. In the repo's own TLS detection run on the same 949 planet runs, UMI detects **254** while biweight detects **276** (`real_planet_tls_recovery.json`; 15-1).
  - The ALGORITHM.md α-grid table has values at α ≠ 2 that match **neither** result file. The invented values produce a "plateau beyond 2.0" that the data do not show: at 0.1 % depth the error goes 14.4 → 12.5 → 11.4 % (15-21).
  - The "~95 % efficiency" claim is wrong, as is "−122 ppm on Kepler" (15-22).
  - "8 TESS sectors" and "all results with 95 % bootstrap CIs" have no support in the repo (15-5).
- **Several copy-paste examples crash.**
  - `doc/QUICKSTART.md`'s single-star example fails on its first tensor line: `torch.tensor` on a big-endian FITS column raises `ValueError`, which I verified on torch 2.4.1. Its next line mixes CPU and CUDA tensors (15-28).
  - The first CLI command in the README and QUICKSTART crashes at the FITS-write step whenever Track B is on (01-24).
  - On a CUDA-less machine the default `--device cuda` prints "falling back to CPU" and then crashes, because `_build_kwargs` still forwards `args.device` (01-25). *(Verifier correction: an explicit `--device cpu` is forwarded as `"cpu"` and does not crash; `compute_max_batch` returns 1 on CPU.)* `--cval`, `--cutoff-days` and the Kepler/K2 bitmask are documented but never applied (15-2, 15-26).
- **The documented defaults are not the defaults the main API uses.** The README "Key Parameters" table lists `asymmetry 2.0`, `n_iter 5` and `cval 5.0` under the `preprocess_sector` entry point. `preprocess_track_a` actually defaults to `asymmetry=1.5` and `biweight_iter=10`, and it has no `cval` parameter (15-7, 01-20).
- **Noise and bias statements repeat the paper's problems (R6/R9/R11/R17).** Every doc gives the noise as a bare "~1000 ppm" with no timescale, and the design doc says "~500 ppm" at T=12. Every doc calls the α=2 offset a constant −451 ppm. The repo's own analyses give ≈−0.43σ per light curve, and −340, −1473 and −7240 ppm for normal stars, EBs and variables respectively (15-9, 15-17, 15-22).
- **Transit durations (R3).** ALGORITHM.md (and paper L64–67) says transits last 1–8 h and trends are removed on timescales longer than 6 h. The README says UMI "fail[s] on transits longer than ~5 hours". The README's fix, `--window-length 1.5`, gives W = 1081 > 512. That silently forces the slow `torch.sort` fallback, which is NaN-poisoned (15-10, 15-24).
- **TODO.md reports "DONE" items that are not true in the submitted v2.** v2 contains no bootstrap CIs and no `\FloatBarrier` (placeins is not used in any version). "R8 false-positive analysis, deferred" is out of date: TLS null runs now exist and show UMI's false-alarm count is *lower* than biweight's, 35/200 against 48/200 (batch 09). TODO's own "R1–R9" labels collide with the OJAp referee's R1–R19 (15-13, 15-14).
- **The design doc planned the experiment the referee is now asking for.** Its Tier 3 plan (64,000 injections, detection rate, SNR ratio, and pass/fail criteria such as "detection rate drop > 2 %") was never run. The paper shipped with depth-error metrics only. That plan is a ready-made answer skeleton for R1/R2 (15-16).
- **The H-UMI phase plans were never maintained, and their gates were relaxed after the fact.**
  - The plan files contain 127 test items; the phase README says 95. All 127 checkboxes are still unchecked.
  - `results/hierarchical/PHASE-3-SUMMARY.md` reports "7/7 gates passing". The plan defined 10 gates. The summary drops G1, G9 and G10 and rewords G4, whose ">30 %" target became "+25.5 %".
  - Three CI-coverage tests (T3.5.1, T3.5.3, T3.5.5) fail against the summary's own numbers (15-38).
  - The plans cite numbers "from the UMI paper" that are not in it: an IQR of 1186 ppm and a bias-versus-amplitude table (15-33, 15-39).
- **The promotion drafts are not suitable while the paper is under OJAp major revision.** They repeat the contradicted claims, including "Bootstrap confidence intervals confirm statistical significance". They also quote unverified facts about a named researcher's pipeline (15-30, 15-31).
- **R10 (light-curve products).** The docs pin these down:
  - TESS: SPOC `PDCSAP_FLUX` (SAP for Track B), with `QUALITY & 3455` (API.md L176, QUICKSTART L48–53).
  - Kepler and K2: `PDCSAP_FLUX` and `SAP_QUALITY & 8191`. That mask is applied only by `torchflat plot` (01-26).
  - No doc mentions FFI products, and the Kepler "Q2" validation used short-cadence files (08-9).

---

## `README.md` — 253 lines — tracked-clean

**Role:** The GitHub landing page and PyPI long description. It gives the headline speed and accuracy numbers, the algorithm summary, install and quick start, CLI usage, the validation index, the API summary, limitations and the citation. It is the most-read document in the repo and the one a referee or user checks first.

**Walkthrough:**
- `L1–L10` Title and tagline. Badges for arXiv 2604.06602, CI, MIT and Python 3.10+. The intro calls UMI "(Unified Median Iterative), a novel asymmetric robust location estimator … to detrend light curves faster and more accurately than existing methods." "More accurately" is unqualified, but UMI loses to Welsch and biweight at depths ≥ 0.5 % (see the L26–L33 table, and `multisector_validation_2k.json`, where UMI loses all six 1 % and 5 % cells).
- `L12–L20` **Performance** on an RX 9060 XT with "real TESS sector 6 data (19,618 stars)".

  | Method | Rate | Full sector | Speedup |
  |---|---|---|---|
  | Celix wotan 12-worker | 4.2 stars/s | ~78 min | baseline |
  | v0.5.0 hybrid | 59.3 stars/s | 5.5 min | 14.2× |
  | UMI kernel | 154 stars/s | 2.1 min | 37× |

  The arithmetic is consistent: 19618/154 = 127 s and 154/4.2 = 36.7. However, the 4.2 stars/s baseline is a hard-coded "~78 min" constant from the external Celix pipeline (`cli.py:L392`, 01-31). The S6 FITS directory no longer exists (08, 10), and the v0.5.0 hybrid pipeline has been removed (TODO T4).
- `L22–L37` **Accuracy table**: 1000 TESS stars, median per-star error at 6 depths.
  - Values: biweight 23.5/20.5/12.7/5.1/0.8/0.1; welsch 24.0/18.5/5.9/1.8/0.7/0.1; UMI 22.3/15.8/4.9/2.4/1.2/0.3.
  - The depth labels are "Earth-size", "super-Earths", "sub-Neptunes", "Neptunes" and "hot Jupiters" (15-3).
  - The 5 % row's "Winner: both perfect" means biweight and welsch, and hides that UMI is 3× worse there.
  - These values match `figures/generate_figures.py` `fig1_accuracy` (hard-coded) and `results/method_comparison.md`. *(Verifier correction: a JSON with biweight and welsch rows does exist, `results/method_comparison_1k.json`, but it disagrees with this table. At 0.1 % it gives UMI 12.7, biweight 19.3 and welsch 16.9 instead of 15.8, 20.5 and 18.5, and it has no 0.05 % or 0.3 % rows. So no saved JSON produces the README values (08).)*
  - L35: "more accurate at the transit depths where most detectable planets live (0.05-0.3%)" (15-4). "69x faster (3.4ms vs 234ms)" is per star, GPU against single-thread wotan (15-11).
- `L39–L43` **Known Planet Recovery.** "802 confirmed exoplanets (81 TESS + 721 Kepler)". This matches `known_planet_recovery_all.json` `n_tess`/`n_kepler`. The sentence "UMI recovers more planets (425) than … combined (377)" is 15-1. Fig 5 is broken (07-1).
- `L45–L49` Speed figure, then "Validated on 8 TESS sectors, 4 Kepler quarters (Q2, Q5, Q9, Q17), K2, and 10,000-star parameter validation. All results with 95% bootstrap confidence intervals." (15-5).
- `L51–L63` **The UMI algorithm.**
  - Three phases: quickselect median; upper-RMS scale ("tighter and more accurate … than standard MAD"); and asymmetric bisquare with "2x" dip penalty.
  - L61 says "5 iterations happen per-thread with zero global memory traffic between steps". The per-thread `buf[MAX_LOCAL_SIZE=512]` (`umi_kernel.cu:L15`, 2 KB per thread) can only live in local memory, which is backed by device DRAM. So "zero global memory traffic" is not literally true (15-12).
  - L63 describes the torch.sort fallback, which is correct (`umi.py:L124–L191`).
- `L65–L80` **Installation.** `pip install torchflat` or `pip install -e .`. Requirements are listed as torch ≥ 2.1, numpy ≥ 1.24 and scipy ≥ 1.10, which matches `pyproject.toml:L25–L29`. The CLI also needs astropy and matplotlib, which are not declared (01-32). "The UMI kernel compiles automatically on first use via JIT".
- `L82–L124` **Quick Start.**
  - `preprocess_sector(star_data, device="cuda")` on dicts of `time/pdcsap_flux/sap_flux/quality` arrays, reading `result["windows_2048"]` and `result["trend"]`. The keys exist (`pipeline.py:L132–L139`). The example runs at the pipeline defaults, α=1.5 and 10 iterations (15-7).
  - Standalone `umi_detrend(flux, time, valid_mask, segment_id, window_length_days=0.5, asymmetry=2.0)`. The signature matches `umi.py:L30–L41`.
- `L126–L143` **Architecture.** Track A is quality → gap interpolation → clipping → UMI → normalize → windows. Track B is quality → gaps → conservative clip → FFT high-pass → MAD normalize → pad. This matches `pipeline.py:L111–L125` and `L208–L217` (interpolation happens in `assemble_batch`). The kernel description in L135–L141 matches `umi_kernel.cu`. "VRAM usage: 319 MB for a 50-star batch" comes only from `results/speedup_comparison.md:L49` and has no log. "Compiles via JIT on first import" is wrong: `_get_umi_kernel` is lazy and runs on the first CUDA `umi_detrend` call.
- `L145–L158` **Validation index.** All six files exist in `results/`, but four row descriptions are wrong (15-6). L158 "135/135 unit tests passing" is out of date (15-12).
- `L160–L177` **CLI examples**: `umi_detrend --input dir/`, `--input star.fits --output-format fits`, `--mission kepler`, `plot --fits … --save`, and `benchmark --n-stars 500`. All the subcommands and flags exist (`cli.py:L404–L429`), but see 15-2.
- `L179–L195` **Benchmarks.** Commands for `bench_real_tess.py --data-dir … --n-stars 19618`, `validate_asymmetry.py`, `validate_known_planets.py` and `validate_multisector.py` (15-8). The L195 note says to set `TORCHFLAT_NO_KERNEL=0` "to enable the UMI kernel". The default is already `"0"` (`_kernel_loader.py:L130`), so the note implies the kernel is off by default (15-12).
- `L197–L217` **API Reference.** Four entry points, with the signatures matching the code. The "Key Parameters" table mixes `umi_detrend` and `preprocess_*` parameters (15-7). The `asymmetry` row says "3.0 (Kepler)", but the CLI default is 2.0 for every mission and all Kepler results in the repo and paper use α=2 (08-14).
- `L219–L226` **Limitations.**
  - AMD RX 9060 XT on ROCm 7.2, and "GTX 1650 Ti (CUDA 12.8)". The CUDA claim is echoed only in `results/README.md:L9` and has no log.
  - Fallback "20x slower, 44x more VRAM". This matches the `_kernel_loader.py` messages but contradicts API.md's "6x".
  - Bias −451 ppm (15-9).
  - Variable stars −7240 ppm, which matches `systematic_analysis.json`.
  - Kepler W=25 and `min_segment_points` → W//3. This matches `umi.py:L88–L89`: `if min_segment_points > W // 2: min_segment_points = max(W // 3, 5)`. It then says "Validated on Quarters 2, 5, 9, 17 (4000 stars)", but Q2 is short-cadence (15-6).
  - "8-hour transits" (15-10).
- `L228–L235` **Development**: `pip install -e ".[dev]"; pytest tests/ -v`. On the current working tree that gives 191 passed, **5 failed** (all H-UMI) and 33 skipped (`audit/_state/pytest_cpu.txt`).
- `L237–L249` **Citation.** A BibTeX `@article` with journal "arXiv preprint arXiv:2604.06602". The title matches `preprint.tex:L21`.
- `L251–L253` MIT licence.

**Issues:**

### 15-1 🔴 "UMI recovers more planets" is a depth-error win count, and the repo's own detection run ranks UMI *below* biweight
**Verification:** ✅ Verified. I recomputed the wins from `known_planet_recovery_all.json`: UMI 425, biweight 160, welsch 179, savgol 38 (377 combined), with 14 exact ties of which 8 go to UMI. `real_planet_tls_recovery.json` `summary` gives biweight 276, median 268, welsch 264 and UMI 254 of 949 detected, and 133/124/122/113 of the 702 shallow planets. One caveat: the TLS harness passes an all-zero `segment_id` to UMI (09), which may handicap UMI. So "ranks below" is what the data say, but the size of the gap is confounded. The core defect, "recovers" used for a depth-error win count, holds either way.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/15-1.py` (recounts `per_planet` of `results/known_planet_recovery_all.json` with the producer's rule `min(errs, key=errs.get)`, `benchmarks/rerun_planets.py:L156`, and recounts `per_run` of `benchmarks/results/real_planet_tls_recovery.json`); wins UMI 425 / biweight 160 / welsch 179 / savgol 38 (others 377) over 802 planets, 14 exact ties with 8 going to UMI; TLS recount biweight 276, median 268, welsch 264, UMI 254 of 949 (depth < 1000 ppm: 133/124/122/113 of 702), and paired per planet there are 29 biweight-only vs 7 UMI-only detections. The depth-error run also feeds UMI an all-zero `segment_id` (`rerun_planets.py:L116`, same as the TLS harness L163), so the segment caveat does not favour the 425 figure over the TLS ranking. 🔴 proportionate (headline public science claim).
- Location: [README.md:L41](../README.md#L41), [README.md:L152](../README.md#L152)
- Evidence:
  - The README says: "UMI recovers more planets (425) than biweight, Welsch, and Savitzky-Golay combined (377)" and "UMI wins 425/802 confirmed planets (53%), more than all others combined".
  - `known_planet_recovery_all.json` `wins` counts the method with the smallest |depth error| per planet (`min(errs, key=errs.get)`). There are 14 exact ties, 8 of them awarded to UMI because it is listed first (08-15). Fig 5 is internally inconsistent (07-1).
  - Actual *recovery* in the repo's own blind TLS search on the same planet set, `benchmarks/results/real_planet_tls_recovery.json` `summary` (SDE ≥ 7, period within 1 %):

    | Method | Detected (of 949 runs) | Shallow planets detected (of 702) |
    |---|---|---|
    | biweight | **276** | **133** |
    | median | 268 | 124 |
    | welsch | 264 | 122 |
    | UMI | 254 | 113 |
- Why it matters: This is the README's most prominent science claim, and it is the claim referee R1/R2 contest. "Recovers" is read as "detects". On detection, the repo's own experiment shows the opposite ranking, including at the shallow depths where UMI is marketed as best.
- Fix: Reword to "has the smallest depth error on 425/802 planets (ties broken arbitrarily)". Add, or at least do not contradict, the detection result. Do not use "recover" for depth-error comparisons anywhere (also in PROMOTION-PLAN, 15-30).

### 15-2 🔴 The documented CLI invocations crash or silently misbehave
**Verification:** ✅ Verified. The output format defaults to `fits` (cli.py L408). Track A gives 1-D `trend`/`detrended` of length L (pipeline.py L132–L133), while Track B gives 20,000-long `track_b_curve`/`track_b_mask` (L225–L229, L297–L298). Running `Table({... 3-long, ... 4-long})` reproduces `ValueError: Inconsistent data column lengths`. `quality_filter` defaults to the TESS mask (`quality.py` L14), and the bitmask is read only at cli.py L453. The fallback bug is at L224–L227 together with L168.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/15-2.py` (log `audit/_recheck/15-2.out.txt`) drives `torchflat.cli.main()` on tiny synthetic big-endian SPOC-like FITS files; README L164 verbatim on the CPU-only venv prints "Warning: CUDA not available, falling back to CPU" then dies with `AssertionError: Torch not compiled with CUDA enabled` (`_build_kwargs` forwards `args.device`, cli.py L168/L243); with `--device cpu`, both L164 and L167 raise `ValueError: Inconsistent data column lengths: {20000, 3599}` at `Table(table_data)` (L293) after the `star_*.npy` files were already written; `--skip-track-b` succeeds; npz outputs are bit-identical for `--cval 5` vs `1` and `--cutoff-days 5` vs `0.5`; `--mission kepler` keeps all 14 bit-128 cadences (in 8191, not in 3455) through `quality_filter` (0 with 8191), and the 25-sample `rolling_clip` drops 30/30 in-transit points of a 1 %/3 h transit at 30-min cadence; with the astropy import blocked, `umi_detrend` and `benchmark` fail with ModuleNotFoundError (`plot` fails first on the also-undeclared matplotlib here). 🔴 proportionate (crash of the first documented command).
- Location: [README.md:L164](../README.md#L164), [README.md:L167](../README.md#L167), [README.md:L170](../README.md#L170)
- Evidence:
  - `torchflat umi_detrend --input /path/to/fits/` and `--input star.fits --output-format fits` both run with Track B on and the FITS output default. `Table(table_data)` then gets columns of length n (`trend`) and 20,000 (`track_b_curve`) and raises `Inconsistent data column lengths`. This happens after all processing, and after the `.npy` files are already written (01-24).
  - `--mission kepler` switches only the column names. `MISSION_PRESETS["kepler"]["bitmask"]` (8191) is used only by `cmd_plot`, so the pipeline filters Kepler data with the TESS mask 3455 (01-21, 01-26).
  - Track A's fixed 25-sample rolling clip removes transits at 30-min cadence (01-10).
  - On a machine without CUDA the CLI prints "falling back to CPU" and then crashes (01-25).
  - After a plain `pip install torchflat`, every subcommand fails with `ModuleNotFoundError: astropy` (01-32).
- Why it matters: A user who copies the first README command gets a traceback after a full sector run. Kepler users silently get the wrong quality mask and clipped transits.
- Fix: Fix 01-24 (use two HDUs, or make npz the default), 01-25 and 01-21. Until then, add `--skip-track-b` or `--output-format npz` to the examples and a "Kepler support is experimental" note. Add a CLI smoke test (`tests/test_cli.py`, tiny synthetic FITS, `--device cpu`) so the README commands are exercised in CI.

### 15-3 🟠 The planet-size labels on transit depths assume no stellar radius and are 2–6× too small for a Sun-like host (R13/R15)
**Verification:** ✅ Verified. Using R⊙ = 109.1 R⊕, the implied radii are 2.44, 3.45, 5.98, 7.71 and 10.9 R⊕ (≈0.97 R_J). Earth gives 84 ppm and Neptune (3.88 R⊕) gives 1265 ppm. The labels are at README L28–L32. The quotes match referee R13 and R15 verbatim.
- Location: [README.md:L28-L32](../README.md#L28)
- Evidence: The labels are "0.05% (Earth-size)", "0.1% (super-Earths)", "0.3% (sub-Neptunes)", "0.5% (Neptunes)" and "1.0% (hot Jupiters)". With (R_p/R_⊙)², the implied radii for a Sun-like host are:

  | Depth | Implied radius | Label |
  |---|---|---|
  | 500 ppm | 2.4 R⊕ | "Earth-size" (Earth is 84 ppm) |
  | 1000 ppm | 3.4 R⊕ | "super-Earths" |
  | 3000 ppm | 6.0 R⊕ | "sub-Neptunes" |
  | 5000 ppm | 7.7 R⊕ | "Neptunes" (Neptune is ≈1260 ppm) |
  | 10,000 ppm | ≈1 R_J | "hot Jupiters" (correct) |
- Why it matters: The referee raised exactly this against the paper (R13: "An Earth-sized transit of a Sun-sized star is 84 ppm"; R15: "a Neptune transit of the Sun would be 0.12%, not 0.5%"). The README repeats the error in public.
- Fix: Drop the labels, or state the host radius and give R_p for R★ = 1 R_⊙ and 0.5 R_⊙. Apply the same correction in the paper, `generate_figures.py` annotations and PROMOTION-PLAN.

### 15-4 🟠 "Where most detectable planets live (0.05–0.3%)" is contradicted by the repo's own planet sample, and "more accurately" is unqualified
**Verification:** ✅ Verified. I recomputed the split over the 949 `per_planet` depths: 51.0 % < 500 ppm, 34.6 % in 500–3000 ppm and 14.4 % > 3000 ppm, with median 488 ppm. In `multisector_validation_2k.json`, UMI loses all six 1 % and 5 % cells; S6 at 1 % is 1.05 against 0.40, and `umi_wins` is 9/15. The phrase comes from the `conclusion` string of `asymmetry_10k_stars.json`.
- Location: [README.md:L35](../README.md#L35), [README.md:L10](../README.md#L10)
- Evidence:
  - Of the 949 `per_planet` depths in `known_planet_recovery_all.json`, **51 %** are shallower than 500 ppm, 35 % fall in 500–3000 ppm, and 14 % are deeper. So the majority of known planets in the repo's own sample lie *below* the table's shallowest depth.
  - L10 says UMI detrends "more accurately than existing methods". UMI loses at ≥ 0.5 % in the L31–L33 rows, and it loses every 1 % and 5 % cell in `multisector_validation_2k.json` (for example S6 at 1 %: UMI 1.0 vs wotan 0.4).
- Why it matters: This is misleading framing for a paper under revision. The depth range where UMI wins is not "where most planets live" in the repo's own data.
- Fix: State the depth range and the depth/noise regime where UMI wins, and where it loses. If a population argument is kept, compute it from a cited catalogue in units of depth over noise.

### 15-5 🟠 "8 TESS sectors" and "All results with 95% bootstrap confidence intervals" have no support in the repo
**Verification:** ✅ Verified, with a correction to the "8 sectors" half. The CI half is solid: no tracked `results/` file at HEAD, including the four deleted in the working tree, contains a CI or bootstrap field, and `overleaf/v2/preprint.tex` has 0 matches for `bootstrap|^{+` against 11 in v1. The "8 sectors" half is weaker than stated. The tracked `results/README.md:L15` lists "TESS: Sectors 1, 6, 7, 8, 9, 10, 11, 12" as downloaded data, and `rerun_planets.py` L10–L18 globs every `sector*` directory for the TESS known-planet hosts. The 81 TESS planets may therefore come from up to 8 sectors. Still, no per-sector validation beyond S6/7/12 exists, and the planet JSON records no sector.
- Location: [README.md:L49](../README.md#L49)
- Evidence:
  - The only multi-sector TESS result committed alongside this README is `multisector_validation_2k.json`, which covers sectors **6, 7, 12**. `results/README.md:L36` says "Multi-sector TESS (sectors 6, 7, 12)". Grepping the repo finds "8 TESS sectors" only on this line. *(Verifier: the probable source is the data-source list at `results/README.md:L15`, which names 8 downloaded sectors. That supports "data from 8 sectors", not "validated on 8 sectors".)*
  - No JSON in `results/` contains a CI. `bootstrap_ci.py` printed its intervals and never saved them (08).
  - The submitted v2 manuscript contains no CIs either: no `bootstrap` and no `^{+` in `overleaf/v2/preprint.tex`, although v1 had 11 matches.
  - "4 Kepler quarters (Q2 …)" mixes cadences: Q2 is 1-min SC (08-9).
- Why it matters: These are unsupported quality claims in the public summary, and a referee can check them.
- Fix: Replace the sentence with the actual inventory: "TESS S6/7/12 (2,000 stars each); Kepler Q5/Q9/Q17 LC plus Q2 SC; K2 C5; no confidence intervals in the committed results". Otherwise, save the bootstrap outputs and link them.

### 15-6 🟠 Four rows of the validation index misdescribe their files or cherry-pick
**Verification:** ✅ Verified.
- `asymmetry_validation_2k.json` has `n_train 2000, n_test 2000` and a grid of 1.0–2.0. The only writer is `validate_large_sample.py` L192, and nothing writes `asymmetry_10k_stars.json`.
- The K2 block in `multi_mission.json` is exactly as quoted. The paper L427–L429 gives 4.2 against 14.6 and 7.8 against 20.3.
- The Q2 files in `data/kepler` are `_slc` (timestamps 2009201/231/259; 1,492 files). The first 1,000 in sorted order, which `validate_kepler_quarters.py` L34–L47 selects, cover 956 unique KICs (recomputed).
- Location: [README.md:L151](../README.md#L151), [README.md:L154](../README.md#L154), [README.md:L155](../README.md#L155), [README.md:L225](../README.md#L225)
- Evidence:
  - L151 says "validated on 2000+10,000 stars → `asymmetry_validation_2k.json`". That file has `n_train 2000, n_test 2000`, and its train grid is `[1.0, 1.2, 1.3, 1.5, 1.7, 2.0]`, which stops at the chosen value. The 10k numbers are in a different file, `asymmetry_10k_stars.json`, which no script produces (07).
  - L154 gives Kepler at 0.1 % and K2 at 0.5 % from `multi_mission.json`. The same file's K2 block is `{"0.001": {"wotan": 702.4, "umi": 483.3}, "0.005": {"wotan": 46.6, "umi": 4.5}, "0.01": {"wotan": 1.2, "umi": 2.1}, "0.05": {"wotan": 17.6, "umi": 10.5}}`. The quoted depth is the only one with a large UMI advantage. The 0.1 % errors of 480–700 % and the 5 % error being larger than the 1 % error show the K2 measurement is broken.
  - The paper quotes different Kepler and K2 numbers (Kepler 14.6 → 4.2 %, K2 20.3 → 7.8 %; 08). The README and the paper therefore disagree about the same experiment names.
  - L155 and L225 ("Kepler long-cadence … Validated on Quarters 2, 5, 9, 17 (4000 stars)"): the Q2 files are 1-min short-cadence `_slc` files. They cover 956 unique stars, and at W≈735 they run the fallback, not the kernel (08-9, 06-30).
- Why it matters: The index is where a reader goes to verify claims, and it points to files that say something different.
- Fix: Correct each row: 2k and 10k are separate files and sets; show all K2 depths or drop K2; label Q2 as SC; reconcile with the paper's Tables 1–2.

### 15-7 🟠 The "Key Parameters" table documents `umi_detrend` defaults under the `preprocess_*` entry points, whose real defaults differ
**Verification:** ✅ Verified. `pipeline.py` L42 has `biweight_iter: int = 10` and L44 has `asymmetry: float = 1.5`. `preprocess_track_a` has no `cval` or `n_iter`, and L117–L121 never pass `cval`. `umi.py` L175 has `scale = upper_rms * 0.6745`. `UMI_BIAS_PPM[1.5] = -209`.
- Location: [README.md:L206-L217](../README.md#L206)
- Evidence:
  - The table lists `asymmetry` `2.0`, `n_iter` `5`, `cval` `5.0` "Rejection threshold in MAD units", `skip_track_b`, `window_scales` and `dtype` together, directly under `preprocess_sector`, `preprocess_track_a` and `preprocess_track_b`.
  - The code has `preprocess_track_a(..., biweight_iter: int = 10, ..., asymmetry: float = 1.5, ...)` (`pipeline.py:L42`, `L44`). There is no `n_iter` or `cval` parameter, and `cval` is never forwarded, so it is always 5.0.
  - The scale unit is `upper_rms*0.6745` ("MAD-equivalent"), not MAD (`umi.py:L175`).
- Why it matters: Python users following the README get α=1.5 and 10 iterations, which is a different estimator from the one the paper validates. Per `UMI_BIAS_PPM`, the offset is −209 ppm instead of −451 ppm (01-20). `bench_real_tess.py` uses these defaults for the speed benchmark.
- Fix: Split the table into two, one for `umi_detrend(...)` and one for `preprocess_*`. Better, fix 01-20 so the pipeline inherits `umi_detrend`'s defaults.

### 15-8 🟠 The "Benchmarks" commands do not reproduce the cited results
**Verification:** ✅ Verified, with a history correction. `validate_asymmetry.py` L136–L137 give `N_TRAIN = N_TEST = 500` and L303 writes `asymmetry_validation.json`. `validate_multisector.py` L34 gives `N_STARS = 500` and L223 writes `multisector_validation.json`. The `_2k` files come from the undocumented `validate_large_sample.py` (L192, L234). `bench_real_tess.py` L106–L107 hard-code the 78-minute baseline. The Celix `data/fits/` folder now holds only S1 files (15,889 `*_s0001.fits`) and no `sector_6/` directory.
- Location: [README.md:L183-L192](../README.md#L183)
- Evidence:
  - `benchmarks/validate_known_planets.py` does not exist. It was deleted in commit 70cc0e7. *(Verifier correction: 70cc0e7 did not add the README line. The README has listed this command since f46d977 (v0.8.0, L146), and 70cc0e7 deleted the 262-line script while leaving the README line in place.)*
  - `validate_asymmetry.py` sets `N_TRAIN = 500; N_TEST = 500` and writes `asymmetry_validation.json`, which is deleted in the working tree (`git status`: ` D results/asymmetry_validation.json`). It does not write the cited `_2k` or `10k` files.
  - `validate_multisector.py` sets `N_STARS = 500` and writes the deleted `multisector_validation.json`, not `_2k`.
  - `bench_real_tess.py` needs the S6 FITS directory, which is gone (08, 10). It prints a hard-coded 78-min baseline.
- Why it matters: None of the four documented reproduction commands regenerates a file in the validation table. This is a reproducibility problem for the OJAp revision.
- Fix: Restore the scripts as they were actually run, with the sample size as a CLI argument, or remove the section. Document where the FITS data come from (MAST product and sector list, R10).

### 15-9 🟠 The bias limitation understates the problem: not constant, compared with noise that has no timescale, and `--bias-correct` applies one TESS number everywhere (R6/R9/R17)
**Verification:** ✅ Verified. `systematic_analysis.json` gives `bias_a20_ppm` of −340, −1473 and −7240 for the three classes. The ≈0.43σ law is confirmed in 07-20 and 07-43 (340/800 and 7240/16900). cli.py L250–L269 subtract one α-indexed constant from every star, whatever the mission, window or `n_iter`. The −122 and −247 ppm Kepler figures are as quoted. Adding 451 ppm to a variable star that is biased by −7240 ppm leaves ≈6800 ppm uncorrected.
- Location: [README.md:L223](../README.md#L223)
- Evidence:
  - The README says "introduces a -451 ppm bias on flat stars. This is below TESS noise (~1000 ppm) … Use `--bias-correct` to remove it".
  - The offset is ≈ −0.43σ of each light curve: −340 ppm on normal stars, −1473 ppm on EBs and −7240 ppm on variables (07-20, 07-43).
  - "~1000 ppm" has no timescale. SPOC headers give ≈1000 ppm per 2-min cadence at T≈9.5, and 1-h CDPP ≈1000 ppm at T≈12.5–13 (08).
  - `--bias-correct` subtracts the TESS S6 α-table value (`UMI_BIAS_PPM`) from every star, whatever the mission, window or noise level (01-27). ALGORITHM.md itself quotes −122 ppm for Kepler, and `kepler_asymmetry_sweep.md` gives −247 ppm at α=3.
  - Comparing a *systematic* offset with *random* per-cadence noise is the wrong comparison, because the offset does not average down with more transits (R17).
- Why it matters: This is the README version of the referee's R9/R17 concern. The documented fix over-corrects Kepler light curves by ~200–330 ppm and under-corrects variables by ~6800 ppm.
- Fix: State the bias as a fraction of each light curve's robust σ. Implement the correction per light curve (for example subtract `k·σ_upper`, with k calibrated), or remove `--bias-correct`. Give noise figures with a timescale and a magnitude.

### 15-10 🟠 The long-transit advice is untested and forces the slow, NaN-poisoned fallback (R3)
**Verification:** ✅ Verified, with a correction. At 2-min cadence, 1.5/(2/1440) = 1080, which `|1` makes 1081, well above 512. `umi.py` L101 therefore selects the fallback, and the NaN poisoning is confirmed in 02-1 and 01-19. No result tests a 1.5 d window. The correction is that a wotan duration grid *does* exist: `results/injection_grid.json` is tracked at HEAD (deleted in the working tree). It runs wotan and UMI at α=1.5 over 1–8 h. At 8 h the wotan median errors are 58–100 % and the UMI errors 57–78 %, so "both fail" is supported by committed data. At 5 h, errors are 34–37 % for wotan and 21–33 % for UMI at depths ≤ 0.5 %.
- Location: [README.md:L226](../README.md#L226)
- Evidence:
  - The README says "Both UMI and wotan fail on transits longer than ~5 hours with the default 0.5-day window. Use `--window-length 1.5`".
  - The only duration grid in the *working tree's* `results/` is `injection_grid_umi.json`. It is UMI-only, at α=1.5 rather than the default, and has 56–78 % median error at 8 h (07). *(Verifier correction: the HEAD-tracked `results/injection_grid.json`, deleted in the working tree, does include wotan, also at UMI α=1.5, and shows wotan failing at 8 h too. The "both fail" statement is supported. What is untested is the 1.5 d remedy, and the default α=2.)*
  - At 2-min cadence, a 1.5 d window gives W = 1081. `umi.py:L101` uses the kernel only `if flux.is_cuda and W <= 512`, so this runs the torch.sort fallback. That path loses a ~12 h stretch around every masked NaN (02-1, 01-19), in addition to "20x slower, 44x more VRAM".
  - No result file tests a 1.5 d window.
- Why it matters: This is the practical answer to R3 (the 53 h maximum duration, 90 % below 6.6 h), and it points users to an untested and degraded code path.
- Fix: Raise `MAX_LOCAL_SIZE` or tile the kernel. Run the duration × window grid at α=2, and document the recommended window as ≥ 3 × T14.

### 15-11 🟠 The speed claims compare unlike things
**Verification:** ✅ Verified. cli.py L389–L393 and `bench_real_tess.py` L106–L107 hard-code 78 minutes. `results/speedup_comparison.md` L24 (the committed text, unchanged in the working-tree diff) reads "248/sec | 1.3 min | 11x vs 12-worker". The 69× comes from the per-star table, 234 ms against 3.4 ms, with wotan single-threaded. TORCHFLAT-DESIGN.md L28 gives about 65 minutes.
- Location: [README.md:L14-L20](../README.md#L14), [README.md:L35](../README.md#L35)
- Evidence:
  - "37x" compares the full GPU pipeline against a hard-coded "~78 min" constant from a different code base, Celix (`cli.py:L389–L393`). TORCHFLAT-DESIGN.md:L28 gives the same baseline as "~65 min/sector".
  - "69x faster (3.4ms vs 234ms)" is one GPU call against single-thread wotan on one star.
  - The repo's own table says **11×** "vs 12-worker" for detrend-only (`results/speedup_comparison.md:L24`: "248/sec | 1.3 min | 11x vs 12-worker").
  - The "v0.5.0 (hybrid)" row cannot be reproduced.
- Why it matters: The speedup factor changes 3–6× depending on which baseline is used, and the README never says which.
- Fix: Report one like-for-like number: the same stars, the same machine, and wotan run in-process with N workers. Keep 69× only with the qualifier "single-thread, detrend-only".

### 15-12 🟡 Stale or incorrect details
**Verification:** ✅ Verified.
- `_state/pytest_cpu.txt` reports "5 failed, 191 passed, 33 skipped".
- `_kernel_loader.py` L130 defaults `TORCHFLAT_NO_KERNEL` to `"0"`.
- `__init__.py` does not call `_get_umi_kernel`; the kernel loads lazily from `umi.py` L101–L103.
- Every `_kernel_loader` message says "20x slower", while API.md L188 says "6x".
- `__version__` is 0.9.21 and pyproject is 0.9.22.

Nuance on "zero global memory traffic": `buf[MAX_LOCAL_SIZE]` is in the CUDA *local* address space, not the *global* one, so the README wording is defensible, although local memory is DRAM-backed. It stays a low nit.
- Location: [README.md:L158](../README.md#L158), [README.md:L195](../README.md#L195), [README.md:L143](../README.md#L143), [README.md:L61](../README.md#L61), [README.md:L222](../README.md#L222), [README.md:L78](../README.md#L78)
- Evidence:
  - "135/135 unit tests passing". The current tree has 229 tests (191 pass, 5 fail, 33 skipped).
  - `TORCHFLAT_NO_KERNEL=0` "to enable". The default is already `"0"`.
  - "compiles via JIT on first import". It actually compiles lazily on the first CUDA call.
  - "zero global memory traffic". The 2 KB per-thread buffer lives in local memory.
  - The fallback is "20x slower" here and "6x slower" in API.md:L188. Neither has a measurement in `results/`.
  - The requirements omit astropy and matplotlib (01-32).
  - H-UMI (`hierarchical_detrend`, `--method hierarchical`, which crashes, 01-23) is exported but not documented, and `__version__` = 0.9.21 disagrees with pyproject 0.9.22 (01-1).
- Fix: Update or remove each of these. Generate the test count from CI instead of hard-coding it.

**Improvements:**
- Replace the accuracy table with one generated from a saved JSON, with n, metric definition and seed in the caption. Add the TLS detection table next to it.
- Delete the "Winner" column. It invites cherry-picking and hides the ≥ 0.5 % losses.
- Add a "Data products" line (R10): SPOC 2-min `PDCSAP_FLUX` with QUALITY bitmask 3455; Kepler LC `PDCSAP_FLUX` with `SAP_QUALITY`. Add the SPOC and Kepler citations the referee lists.
- Shrink the README by linking the API table to `doc/API.md` rather than duplicating it. Two copies have already drifted apart (15-7, 15-12).

**Paper / referee relevance:**
- **R1/R2:** The README's "recovers more planets" and "more accurately" claims are the realized-detection claims R1 asks to soften, and the repo's TLS results contradict them (15-1).
- **R3:** The README (L226) and ALGORITHM (L15–L17) disagree about supported durations (15-10, 15-24).
- **R6/R11/R18:** Noise is given without a timescale (L223).
- **R9/R17:** The bias is described as constant and correctable with one number (15-9).
- **R10:** Products are named only implicitly (`pdcsap_flux`/`sap_flux` keys).
- **R13/R15:** Size labels (15-3).

---

## `TODO.md` — 266 lines — untracked (gitignored, `.gitignore:9`)

**Role:** The pre-arXiv roadmap: tool fixes, paper fixes and an internal "paper review" checklist. It records what the author considered done by 2026-04-02 (mtime) and one deferred item (false-positive analysis).

**Walkthrough:**
- `L1–L4` Header "TorchFlat v0.9.1 - Roadmap to Publication". Self-ratings "Tool 95/100, Paper 92/100". Speed line: 154 stars/s, 2.1 min, 319 MB, 37×.
- `L8–L37` **Tool fixes T1–T5 (all "DONE").**
  - T1: compile-error messages.
  - T2: `setup_cuda.bat` and `setup_rocm.sh`, both present.
  - T3: `_auto_detect_cuda_home` and `_auto_detect_rocm_home`, present at `_kernel_loader.py:L39` and `L66`.
  - T4: `test_mean_numba.py` deleted (confirmed absent); "135/135 tests pass".
  - T5: CI on Python 3.10/3.12/3.13 × Ubuntu/Windows plus ruff. This matches `.github/workflows/ci.yml:L15–L16` and `L47–L51`.
- `L41–L103` **Paper fixes P1–P10 (all "DONE").**
  - P1: the α theory, "weight from 0.83 to 0.41", and the α=3 recommendation for Kepler.
  - P2: the "29% median error" section in `known_planet_summary.md`, which exists at L29.
  - P3: the GP section, "minutes/star".
  - P4: the variable-star warning.
  - P5: Q2/5/9/17, "76,243 files", the W//3 fix, "Documented in … ALGORITHM.md".
  - P6: the "combined" reframing.
  - P7: three figures.
  - P8: the preprint draft with "304 planets" (superseded by 802).
  - P9: `results/README.md` reproducibility.
  - P10: the email to Hippke.
- `L109–L170` **"Paper review fixes" R1–R9.** This is an internal review, not the OJAp report.
  - R1: bootstrap CIs "Table 1 updated with asymmetric 95% CIs (e.g. $15.8^{+1.5}_{-1.0}$%)", with "UMI 15.8% [14.8, 17.3] vs biweight 20.5% [19.8, 21.1]" from a 121-min run.
  - R2: aggressive row (a=10, c=2.5), present at `preprint.tex:L323`.
  - R3: 16 citations.
  - R4: 802, not 827.
  - R5: abstract.
  - R6: §2.5 split.
  - R7: `\usepackage{placeins}` and `\FloatBarrier`.
  - R8: false-positive analysis, **not done**, "Defer to v2 or follow-up paper".
  - R9: text expansion.
- `L174–L189` Priority list. Everything is struck through except R8, "Deferred to v2".
- `L193–L228` **Completed** list:
  - Bugs B4–B9: B6 "warns once" matches `umi.py:L107–L113`; B9 is the W//3 fix.
  - Docs D1–D4.
  - Validation: CUDA on GTX 1650 Ti; multi-sector 6/7/12; 802 planets; "Injection grid (343 configs, 500 stars)", which matches the 343 keys, but it ran at α=1.5 (07); "Method comparison (9 algorithms)"; the systematic analysis; the theory note.
  - Features: "Published on PyPI", "135 tests passing".
- `L232–L266` Priority order, phases 1–5, with R8 still open at item 23.

**Issues:**

### 15-13 🟠 The status header, test and lint claims and the R8 status are out of date; the "R1–R9" labels collide with the OJAp referee's numbering
**Verification:** ✅ Verified.
- TODO L1 says v0.9.1, L3 says "Paper 92/100", L32 says "135/135 tests pass", L36 says "fixed 17 lint errors", L156–L163 have R8 "Defer", and L228 says "135 tests passing".
- `_state/ruff.txt` has 131 findings (74 under `tests/`, 57 under `torchflat/`), and `ci.yml` L51 runs `ruff check torchflat/ tests/`.
- The null-run false-alarm counts 35/32/48/43 are in batch 09.
- `referee_report.md` uses R1–R19.
- Location: [TODO.md:L1-L4](../TODO.md#L1), [TODO.md:L32](../TODO.md#L32), [TODO.md:L36](../TODO.md#L36), [TODO.md:L156-L163](../TODO.md#L156), [TODO.md:L228](../TODO.md#L228)
- Evidence:
  - "v0.9.1" against package 0.9.22. "Paper 92/100" against an OJAp report asking for new detection experiments.
  - "135/135 tests pass" and "fixed 17 lint errors". The current tree has 5 failing H-UMI tests (`_state/pytest_cpu.txt`) and 131 ruff findings, all under `torchflat/` and `tests/`, the exact paths CI lints (`ci.yml:L51`). So CI would be red on both jobs if the working tree were pushed.
  - R8 "Run BLS/TLS on detrended light curves (no injection) to measure false positive rate … Deferred". The untracked April work has done this: 200 null TLS runs per method, with SDE ≥ 7 false alarms of UMI 35, H-UMI 32, biweight 48 and welsch 43 (batch 09).
  - TODO's "R1…R9" are internal labels. `audit/referee_report.md` uses R1–R19 for the OJAp report, so "R8" and "R9" mean different things in the two documents.
- Why it matters: This is the only project-status file, and it is gitignored and wrong. The label collision will cause mistakes when mapping revision tasks.
- Fix: Retire this file, or rename its items (for example `IR1–IR9` for "internal review"). Start a revision tracker keyed to the OJAp R-numbers. Record R8 as "data exist (batch 09), needs write-up".

### 15-14 🟠 Several "DONE" items are not true in the submitted v2 manuscript or the repo
**Verification:** ✅ Verified.
- `FloatBarrier|placeins` has 0 hits in `overleaf/v2`, `overleaf/v1`, `overleaf/preprint.tex` and `paper/preprint.tex`, and `bootstrap|^{+` has 0 hits in v2.
- `doc/ALGORITHM.md` never mentions `min_segment_points` or W//3; only API.md L120 and README L225 do.
- `celerite_comparison.json` `speed_ms_per_call` gives cel_vanilla 43.1, cel_clipped 5.8 and cel_ideal 2.2 ms.
- The Q2 files are `_slc`.
- Location: [TODO.md:L111-L116](../TODO.md#L111), [TODO.md:L151-L154](../TODO.md#L151), [TODO.md:L69-L74](../TODO.md#L69), [TODO.md:L56-L60](../TODO.md#L56)
- Evidence:
  - R1 says "Table 1 updated with asymmetric 95% CIs". v2 has none: `grep -c "bootstrap\|\^{+"` gives 0 for `overleaf/v2/preprint.tex` and 11 for v1. The CI numbers exist only in the v1 TeX, because `bootstrap_ci.py` never saved them (08).
  - R7 says "Added \usepackage{placeins} and \FloatBarrier". `FloatBarrier` occurs 0 times in `overleaf/v2`, `overleaf/v1` and `paper/preprint.tex`.
  - P5 says "Documented in API.md, README limitations, ALGORITHM.md". ALGORITHM.md has no mention of `min_segment_points` or W//3.
  - P5 says "Downloaded Quarters 2, 5, 9, 17". Q2 exists only as short-cadence (08-9).
  - P3 says "GP (minutes/star per-target)". `results/hierarchical/celerite_comparison.json` `speed_ms_per_call` gives 2.2–43 ms, including a free ML hyperparameter fit (`"vanilla": "free ML hyperparameter fit"`).
- Why it matters: The checklist gives false assurance. A reviser relying on it would assume the CIs are in the paper.
- Fix: Re-audit every checked item against v2 and the repo, then reopen R1 (CIs) with a requirement to save JSON.

**Improvements:**
- Delete TODO.md, or move it under version control. A gitignored roadmap cannot serve as a decision record.
- Carry the still-valid open items (false-positive analysis, magnitude stratification) into the OJAp revision plan.

**Paper / referee relevance:** R17 and the TODO's own R8 are the same question. The data to answer it exist (batch 09): the null SDE distributions are 6.15 ± 2.15 for UMI against 6.35 ± 2.27 for biweight. The TODO's R1 (CIs) fits naturally into R7/R11 (stratified metrics with uncertainties).

---

## `TORCHFLAT-DESIGN.md` — 1280 lines — untracked (gitignored, `.gitignore:8`)

**Role:** The original (March 2026) design for a *pure-PyTorch* batched wotan-biweight preprocessing pipeline: architecture, tensor algorithm, VRAM budget, testing tiers, benchmark plan, package layout and publication angle. UMI and the fused kernels replaced most of it. A byte-identical copy exists as `TORCHFLAT-DESIGN (1).md`.

**Walkthrough:**
- `L1–L9` Title "TORCHFLAT v0.5.0 — Design Document". The tagline promises to replace quality filtering → windowing "via pure PyTorch tensor operations", processing "15,000+ stars in minutes".
- `L13–L42` **§1 Motivation.**
  - The CPU chain is NumPy, SciPy CubicSpline, Python-loop clipping, wotan ("Hippke et al. 2019, ~400 citations"), and NumPy windowing.
  - Baseline "12 parallel workers … ~65 min/sector, ~7.5 hours for 7 sectors".
  - Two levels of parallelism, across stars and across positions.
  - Target 10–50× on an RX 9060 XT.
- `L46–L82` **§2 Scope.**
  - In scope (v0.1.0): the GPU equivalent of each CPU step, including linear-only gap fill for ≤ 4 cadences, `unfold`+`topk` rolling median, and an FFT brick-wall in place of Butterworth.
  - Out of scope: custom CUDA/HIP kernels ("portability over micro-optimisation"), multi-GPU, non-biweight methods, FITS I/O.
  - Science constraints: linear gap fill is "robust", and the brick-wall is "preferable" for anomaly detection.
- `L86–L171` **§3 Architecture.**
  - A CPU pre-scan (quality count, gap scan, post-filter length, `MIN_POINTS=100`) feeds 1000-point length buckets.
  - The GPU runs steps 1–7 of Track A, with Track B forking after step 2 (10σ clip, 5-day FFT, MAD normalize, pad to 20,000).
  - Output is CPU `.npy`.
  - A shared `QUALITY_BITMASK` constant, which exists at `_utils.py:L16`.
  - The data flow uses `[B, L_padded]` tensors with a `valid_mask` and a `segment_id`.
- `L175–L425` **§4 Core algorithm (GPU biweight).**
  - 4.1: M = median, S = MAD, u = (x−M)/(c·S) with c=5, Tukey weights, T = Σwx/Σw. "Iterate: Replace M with T, recompute from step 2", with fixed 10 iterations; "wotan uses Newton-Raphson to FTOL=1e-6" (15-18).
  - 4.2: tensor recipe with contiguous `unfold`, a window mask by segment, a topk masked median with the numpy even-n convention, MAD, a 10-iteration loop, mapping back, then `flux/trend`.
  - 4.3: topk masked median chosen over `nanmedian` and approximate medians; "2× per iteration × 10 iterations = 20 calls".
  - 4.4: W = round(0.5/cadence) ≈ 360.
  - 4.5: segment awareness replaces wotan's `break_tolerance`; `MIN_SEGMENT_LENGTH=50`.
  - 4.6: complexity, ≈ 48M operations per star.
  - 4.7: four degenerate cases (too few valid points, zero MAD, sub-window segments, an all-degenerate bucket) with `skipped_stars` reason codes.
- `L428–L708` **§5 Supporting modules.**
  - 5.1: quality filter.
  - 5.2: gap detection by `diff`→`cumsum` at ≥ 5 cadences, small gaps where 1.5 < ratio < 5, pre-expanded on CPU ("Approach A").
  - 5.3: 25-point rolling median plus MAD σ-clip.
  - 5.4: Track A median-divide and clamp ±0.5; Track B robust z with 1.4826.
  - 5.5: `DEFAULT_WINDOW_SCALES = [(256,128),(512,256),(2048,512),(8192,2048)]`, extracted one scale at a time.
  - 5.6: per-segment tapered FFT high-pass (Tukey α=0.1, next power of two, brick-wall at 1/5 d⁻¹); taper rationale (15-19).
  - 5.7: 1000-point buckets; a VRAM table of seven `[B, N_pos, W]` tensors ≈ 169 MB/star at L=20,000, W=360; a 12 GB budget giving ≈ 70 stars/batch and ≈ 215 batches per sector; and an `_estimate_peak_vram` sketch (15-20). *(Verifier: implemented, with a revised formula, as the public `estimate_peak_vram` at `batching.py:L192`.)*
  - The constants I checked match the code: `MIN_POINTS=100`, `GAP_THRESHOLD=5.0`, `MIN_SEGMENT_LENGTH=50`, the window scales, clamp ±0.5, 1.4826.
- `L712–L797` **§6 Orchestration.** Signatures for `preprocess_track_a_gpu`, `preprocess_track_b_gpu` and `preprocess_sector_gpu`. The implemented names drop `_gpu` and use `vram_budget_gb=None`. The docstring promises "identical .npy outputs to celix's preprocess_star() but 10-50× faster".
- `L801–L1057` **§7 Accuracy and testing.**
  - 7.1 lists divergence sources: float32 against float64, linear against cubic gap fill, fixed against converged iterations, the median convention, and brick-wall against Butterworth.
  - 7.2 is a three-tier plan:
    - Tier 1, kernel against `wotan.flatten`: relative error < 1e-4 per point at the 99th percentile.
    - Tier 2, pipeline against Celix: a compounding error budget of ≤ 1.2e-4, "4× below the noise floor" of "~500 ppm" at 12th mag (15-17).
    - Tier 3, science injection–recovery: depths 0.1/0.5/1/5 %, P 1.5–13.5 d, durations 1–8 h, box or trapezoid, 64,000 injections. Requirements: depth error < 2 %, SNR ratio > 0.98, detection rate ≥ celix − 1 %. Failure criteria: "Detection rate drop > 2% at any depth" (15-16).
  - 7.3 is the wotan/celix comparison matrix.
  - 7.4 is a planned test tree (`test_biweight.py`, `test_injection.py::test_snr_comparison`, `test_detection_rate_comparison`, …).
- `L1061–L1110` **§8 Benchmark plan.** `benchmarks/bench_vs_wotan.py` (absent). An estimate table ends with "15,000 stars ~65 min → ~2-4 min (16–33×)".
- `L1114–L1149` **§9 Package structure.** `biweight.py`, `test_biweight.py` and `bench_vs_wotan.py` are none present. "~1,200-1,400 lines", while `hierarchical.py` alone is 2,112 today.
- `L1153–L1166` **§10 Dependencies.** torch and numpy required; pytest, pytest-benchmark, wotan and scipy for tests. SciPy is now a core dependency and wotan is a test extra that no test imports: `grep -l wotan tests/*.py` finds nothing.
- `L1170–L1197` **§11 ROCm notes.** topk performance on non-power-of-2 sizes (ROCm#5442), rocFFT, no fp16, `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`, launch overhead.
- `L1201–L1247` **§12 Publication angle.**
  - Venue "Astronomy & Computing (Elsevier) or JOSS"; title "torchflat: GPU-accelerated photometric preprocessing…".
  - Claims include "first GPU implementation of Tukey's biweight", three-tier validation, and "ROCm + CUDA compatible (PyTorch-native, no custom kernels)".
  - Seven planned figures, including float32 against float64, VRAM scaling, and 500k-star FFI projection.
- `L1251–L1275` **§13 Open questions.** float32 against float64, `torch.compile`, streaming, multi-GPU.
- `L1277–L1280` Footer "Document version: v0.1.1-draft · Last updated: March 2026".

**Issues:**

### 15-15 🟠 The design is superseded but carries no "superseded" banner; its version tags disagree and most named artifacts do not exist
**Verification:** ✅ Verified, with one correction. L1 says "v0.5.0" and L1279 says "v0.1.1-draft". L63 puts custom kernels out of scope, and L1225 says "no custom kernels". `biweight.py`, `test_biweight.py` (planned at L1125 and L1138) and `bench_vs_wotan.py` (L1146) are all absent. The two files are byte-identical (md5 `b6ec16c1…`). The correction: the VRAM estimator *was* implemented, as the public `estimate_peak_vram` at `batching.py:L192`, which `compute_max_batch` L234 calls. Only the underscored name is missing.
- Location: [TORCHFLAT-DESIGN.md:L1](../TORCHFLAT-DESIGN.md#L1), [TORCHFLAT-DESIGN.md:L63](../TORCHFLAT-DESIGN.md#L63), [TORCHFLAT-DESIGN.md:L1123-L1146](../TORCHFLAT-DESIGN.md#L1123), [TORCHFLAT-DESIGN.md:L1225](../TORCHFLAT-DESIGN.md#L1225), [TORCHFLAT-DESIGN.md:L1279](../TORCHFLAT-DESIGN.md#L1279)
- Evidence:
  - The title says "v0.5.0" and the footer says "v0.1.1-draft".
  - It says "Custom CUDA/HIP kernels (pure PyTorch only …)" is out of scope, and "ROCm + CUDA compatible (PyTorch-native, no custom kernels)". The package now depends on `umi_kernel.cu` and `hierarchical_kernel.cu`.
  - `torchflat/biweight.py`, `tests/test_biweight.py` and `benchmarks/bench_vs_wotan.py` do not exist. *(Verifier correction: `_estimate_peak_vram` exists as `estimate_peak_vram` at `batching.py:L192`, with a revised formula that accounts for int64 indices.)*
  - One relic survives in code: `preprocess_track_a(biweight_iter=10)` keeps the design's "fixed 10 iterations" default, while UMI uses 5 (01-20).
- Why it matters: A reader, reviewer or future agent will take this as the current architecture. It contradicts the README, the paper (5 iterations, upper-RMS scale, fused kernel) and the code.
- Fix: Add a top banner: "Historical v0.1 design (pure-PyTorch biweight), superseded by UMI (doc/ALGORITHM.md) and H-UMI (docs/HIERARCHICAL-DETRENDING.md)". Delete the duplicate `TORCHFLAT-DESIGN (1).md`. Rename `biweight_iter` in the code.

### 15-16 🟠 The planned Tier 3 detection validation, the experiment R1/R2 now ask for, was never run, and the release went ahead without its acceptance criteria
**Verification:** ✅ Verified. L928–L960 hold the plan as quoted, with 64,000 injections, the detection-rate requirement and the failure criteria. L1034–L1039 plan `test_snr_comparison` and `test_detection_rate_comparison`. `tests/test_injection.py` defines only `test_depth_recovery_box` (L99), `test_no_systematic_bias` (L135), `test_flat_lc_no_false_signal` (L179) and `test_shallow_transit_survives_clipping` (L203). Context: those criteria were written for a biweight port checked for equivalence with Celix, not for UMI. "Release went ahead without its criteria" is therefore partly anachronistic. The missing detection experiment is the real finding.
- Location: [TORCHFLAT-DESIGN.md:L928-L960](../TORCHFLAT-DESIGN.md#L928), [TORCHFLAT-DESIGN.md:L1034-L1039](../TORCHFLAT-DESIGN.md#L1034)
- Evidence:
  - The plan says "The only test that ultimately matters", with 64,000 injections (4 depths × 4 periods × 4 durations of 1/2/4/8 h × box or trapezoid × 500 stars).
  - Its recovery metrics include "Detection rate … above a fixed SNR threshold (e.g., SNR > 7) — Requirement: detection_rate_tf ≥ detection_rate_celix - 0.01". Its failure criteria include "Detection rate drop > 2% at any depth".
  - The planned tests `test_snr_comparison` and `test_detection_rate_comparison` do not exist. `tests/test_injection.py` has only `test_depth_recovery_box`, `test_no_systematic_bias`, `test_flat_lc_no_false_signal` and `test_shallow_transit_survives_clipping`.
  - The shipped paper reports depth error only. The later TLS work (batch 09) uses one period (3 d) and one duration (3 h), which is far from this grid.
- Why it matters: The design's own "must fix before release" gate was never evaluated. Referee R1/R2 ask for exactly this experiment, across magnitudes.
- Fix: Use §7.2 Tier 3 as the skeleton for the R1/R2 response. Keep the depth × period × duration grid, add a Tmag-stratified star sample, and compare detection rate at a matched false-alarm rate. Pre-register the acceptance criteria as the design did.

### 15-17 🟡 The noise floor used to justify the error budget ("12th magnitude ~500 ppm") contradicts every other doc and has no timescale (R6/R11)
**Verification:** ✅ Verified (severity adjusted: was 🟠 Medium). L924–L926 and L813–L815 are as quoted. The number sits only in a superseded, gitignored design doc whose error budget no longer applies to UMI, so it cannot mislead a user or the paper; the R6/R11 substance is carried by 15-9 and 15-23. One correction: paper v2 L217–L218 *does* tie its number to a timescale ("per-cadence noise floor (~1000 ppm … T~12)"). That figure is then wrong by several times, since 2-min noise at T=12 is far above 1000 ppm. README L223 and ALGORITHM L104 give no magnitude or timescale at all.
- Location: [TORCHFLAT-DESIGN.md:L924-L926](../TORCHFLAT-DESIGN.md#L924), [TORCHFLAT-DESIGN.md:L813-L815](../TORCHFLAT-DESIGN.md#L813)
- Evidence:
  - This doc says "TESS photometric noise floor for a 12th magnitude star is ~500 ppm = 5e-4. The pipeline error is 4× below the noise floor", and elsewhere "~100 ppm for bright stars".
  - README L223 and ALGORITHM L104 say "~1000 ppm", with no magnitude. Paper v2 L217–L218 and L232–L233 say "~1000 ppm at T~12", and L217 calls it a per-cadence floor.
  - SPOC headers give ≈1000 ppm per 2-min cadence at T≈9.5, and 1-h CDPP ≈1000 ppm at T≈12.5–13 (08). At T=12, per-2-min noise is several thousand ppm.
- Why it matters: The same magnitude is assigned three different noise levels across the docs, and none is tied to a cadence or duration. That is the core of R6, R11 and R18.
- Fix: Replace every bare noise number with a table of noise at 2 min and 1 h for Tmag 8, 10, 12 and 14, computed from the SPOC `CDPP*_0` header keywords of the stars actually used.

### 15-18 🟡 The wotan-equivalence description has the MAD update and the terminology wrong
**Verification:** ✅ Verified. L179 says "biweight midcorrelation", and L190–L192 say "recompute from step 2". The installed `wotan-1.10` `location_estimates.py` L20–L21 computes `median_data` and `mad` once, before the `while abs(delta_center) > FTOL` loop at L33. The design's own §4.2 Step 5 (L256–L261) also keeps `mad` fixed.
- Location: [TORCHFLAT-DESIGN.md:L179](../TORCHFLAT-DESIGN.md#L179), [TORCHFLAT-DESIGN.md:L190-L192](../TORCHFLAT-DESIGN.md#L190), [TORCHFLAT-DESIGN.md:L309-L311](../TORCHFLAT-DESIGN.md#L309)
- Evidence:
  - The doc says "Tukey's biweight midcorrelation estimates a robust location". The biweight midcorrelation is a correlation coefficient; the location estimator is the *biweight location*.
  - It says "Iterate: Replace M with T, recompute from step 2" (step 2 is the MAD) and "masked_median 2× per iteration × 10 iterations = 20 calls".
  - Installed wotan 1.10 `location_estimates.py:L20–L29` computes `mad = median(abs(data - median_data))` **once**, then iterates only the centre while `abs(delta_center) > FTOL`. The design's own §4.2 Step 5 pseudo-code also keeps the MAD fixed, so the doc contradicts itself.
- Why it matters: The design's Tier 1 goal of "numerical equivalence to wotan" could not have been met with the §4.1 algorithm. Readers comparing UMI with wotan may carry the error over.
- Fix: If the doc is kept, correct §4.1 to "MAD computed once from the initial median".

### 15-19 🟡 The Track B taper rationale is false: the tapered zone is 4× larger than any edge-NaN zone, and Track B has no biweight
**Verification:** ✅ Verified. L606–L609 read as quoted. Track B (`pipeline.py` L212–L219) runs quality → gaps → `conservative_clip` → `fft_highpass` → normalise, with no detrender, so no biweight edge-NaN zone exists there. The arithmetic checks: 750 − 180 = 570 points × 2 min ≈ 19 h.
- Location: [TORCHFLAT-DESIGN.md:L606-L609](../TORCHFLAT-DESIGN.md#L606)
- Evidence:
  - The doc says "For a 15,000-point segment, ~750 points are tapered on each end — within the edge NaN zone that biweight detrending already produces, so no science data is lost."
  - The biweight/UMI edge zone is W//2 = 180 points, and it belongs to Track A. Track B (SAP → FFT) never runs the biweight, so about 570 points (≈19 h) at each segment end are attenuated.
  - In the implementation, the taper spans the padded batch length and is never undone (01-18).
- Fix: Correct the rationale, or taper only the padding region. Document that Track B edges are down-weighted.

### 15-20 🟡 Nits: dead assignment in the VRAM sketch, inconsistent baselines and citation counts, stale venue
**Verification:** ✅ Verified. L704 is overwritten by L706. L28 says "~65 min/sector", L18 says "~400 citations" against PROMOTION L129 "~300", and L1203 names "Astronomy & Computing (Elsevier) or JOSS".
- Location: [TORCHFLAT-DESIGN.md:L704-L706](../TORCHFLAT-DESIGN.md#L704), [TORCHFLAT-DESIGN.md:L28](../TORCHFLAT-DESIGN.md#L28), [TORCHFLAT-DESIGN.md:L18](../TORCHFLAT-DESIGN.md#L18), [TORCHFLAT-DESIGN.md:L1203](../TORCHFLAT-DESIGN.md#L1203)
- Evidence:
  - `peak = base + 3 * window_tensor + 4 * window_tensor` is immediately overwritten by the next line.
  - The Celix baseline is "~65 min/sector" here and "~78 min" in the README and CLI.
  - wotan is "~400 citations" here and "~300 citations" in PROMOTION-PLAN L129.
  - The venue is "Astronomy & Computing or JOSS", but the paper went to OJAp.
- Fix: Leave these as they are under a historical banner (15-15), or fix them.

**Improvements:**
- Keep this file only as history. Its §7.2 Tier 3 plan and §4.7 degenerate-case catalogue are its most reusable parts. The Tier 3 plan feeds the R1/R2 experiment, and several §4.7 degenerate cases have tests (`test_degenerate.py`).
- Drop `wotan` from the `test` extra (pyproject) or add the Tier 1 comparison it was meant for. Right now it is an unused test dependency.

**Paper / referee relevance:**
- **R1/R2:** The Tier 3 design (15-16) is the blueprint for the detection experiment.
- **R3:** The planned durations of 1–8 h were never paired with a window sweep.
- **R6/R11:** The contradictory noise floor (15-17).

---

## `doc/ALGORITHM.md` — 187 lines — tracked-clean

**Role:** The public algorithm description. It covers UMI's three phases, the kernel, parameters, the justification for α, the variable-star warning, the GP comparison, the wotan comparison and "theoretical properties". Paper §2 closely mirrors it.

**Walkthrough:**
- `L1–L8` Overview: robust location estimator, fused kernel plus PyTorch fallback.
- `L10–L21` **Problem.** "Track slow variations (timescale > 6 hours)", "Reject fast outliers (flares, cosmic rays)", "Not absorb transit dips (timescale 1-8 hours, depth 0.01-5%)". These are the same sentences as `preprint.tex:L64–L67` (15-24).
- `L23–L66` **Algorithm.**
  - W ≈ 361 for 0.5 d.
  - Phase 1: quickselect exact median.
  - Phase 2: `upper_rms = sqrt(mean((x - median)^2 for x > median))`, `scale = upper_rms * 0.6745`. This matches `umi.py:L163–L175` and `umi_kernel.cu:L206–L218`.
  - Phase 3: u = (x−loc)/(c·scale), u_eff = α·u for u < 0, bisquare, n_iter = 5.
  - Example at u = −0.3: biweight 0.83, and "UMI (asymmetry=1.5): weight 0.64". Checked: (1−0.45²)² = 0.636. The example uses α=1.5, not the default 2.0 (weight 0.41).
- `L68–L81` **Direct GPU kernel.** One thread per (star, position), the five steps, "(in local buffer, no memory traffic)", "319 MB for a full 50-star batch". A local buffer is in device memory (15-12).
- `L83–L90` **Parameters:** asymmetry 2.0, cval 5.0 "in MAD units", n_iter 5 "sufficient for convergence", window 0.5. `umi_detrend` stops after 5 steps with no convergence test (02).
- `L92–L131` **"Why asymmetry = 2.0?"**
  - Physical reasoning (15-23).
  - TESS "~1000 ppm" and Kepler "~100 ppm".
  - Grid table on "2,000 TESS stars (train), validated on 10,000 stars (test)" (15-21).
  - "inflection point … plateaus … bias doubles with each step above 2.0 … below the TESS single-cadence noise floor".
  - Recommendation: 2.0 for TESS, 3.0 for Kepler, 1.0 for variables.
- `L133–L141` **Variable-star warning.** −7240 ppm at > 1 % variability, and "near-zero bias (-2 ppm)" at α=1. Both match `systematic_analysis.json` (variables are selected by `rel_std > 0.01`, `test_systematic.py:L117–L123`). The α=1 variable-star bias is −41 ppm there; −2 ppm is the flat-star value.
- `L143–L163` **"Why not GPs?"** A table: UMI 154 stars/s against GP "~1-10 min per star (CPU)", with a full sector at 2.1 min against "~30-100 hours". Suggested workflow: UMI for the survey, GP for follow-up (15-25).
- `L165–L176` **Comparison to wotan.**
  - Speed "4.2 stars/sec (12 workers)" against 154.
  - Accuracy at 0.1 %: 20.5 → 15.8 ("23% better", correct: 22.9 %). At 0.3 %: 12.7 → 4.9 ("61% better", correct).
  - "Wins 425/802".
  - Bias 0 against −451.
- `L178–L187` **Theoretical properties.** Bounded influence; redescending; asymmetric; "Breakdown point: 40%+ … (matches biweight)"; "Asymptotic efficiency: ~95%"; "Bias: -451 ppm on TESS, -122 ppm on Kepler (scales with data noise)". Points to `results/theoretical_analysis.md` (15-22).

**Issues:**

### 15-21 🔴 The α-grid table's values at α ≠ 2 match neither source file and manufacture the "plateau"; the bias arithmetic is also wrong
**Verification:** ✅ Verified. I re-read both JSONs, and every value in the audit's comparison table is correct.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/15-21.py` parses doc/ALGORITHM.md L119–L123 and compares it with `results/asymmetry_10k_stars.json`, `results/asymmetry_validation_2k.json` and `git show HEAD:results/asymmetry_validation.json`: doc 18.2/10.1, 16.0/7.2, 14.0/4.6, 14.2/4.7 vs 10k 19.1/11.6, 16.5/5.9, 12.5/4.9, 11.4/5.0 (2k train 19.2/10.9, 16.4/5.3, no 2.5/3.0; HEAD 500-star 19.2/11.7, 16.3/6.9); only α=2 (14.4/5.0) and the bias column match; bias ratios 1.52 and 1.30 (steps −207/−242/−236/−209, i.e. linear as the paper says, not doubling); no asymmetry result file in the tree or in any of the 15 commits holds the doc's α≠2 values (the only other co-occurrences are coincidental numbers in large per-planet/TLS JSONs). Nuance: at 0.3 % the 10k data do plateau (5.0/4.9/5.0); the invented plateau is at 0.05–0.1 % (17.9→16.1→14.6, 14.4→12.5→11.4), where fig6 (built from the 10k JSON) contradicts paper L265–L266. 🔴 proportionate.
- I also checked the HEAD-tracked `results/asymmetry_validation.json` (deleted in the working tree; 500 train stars, `n_iter` 10, α=1.0 → 19.2/11.7). It does not match either.
- A repo-wide grep and a search of every commit's `results/` find the values 18.2/10.1, 16.0/7.2, 14.0/4.6 and 14.2/4.7 only in ALGORITHM.md L119–L123.
- Bias ratios: 687/451 = 1.52 and 896/687 = 1.30.
- Paper v2 L265–L266 and L279–L280 repeat "inflection point … plateaus".
- Location: [doc/ALGORITHM.md:L114-L128](../doc/ALGORITHM.md#L114)
- Evidence: The doc's table is:

  | α | 0.1 % | 0.3 % | bias |
  |---|---|---|---|
  | 1.0 | 18.2 % | 10.1 % | −2 |
  | 1.5 | 16.0 % | 7.2 % | −209 |
  | 2.0 | 14.4 % | 5.0 % | −451 |
  | 2.5 | 14.0 % | 4.6 % | −687 |
  | 3.0 | 14.2 % | 4.7 % | −896 |

  The two data files give (0.1 %, 0.3 %):

  | α | `asymmetry_10k_stars.json` | `asymmetry_validation_2k.json` train |
  |---|---|---|
  | 1.0 | 19.1, 11.6 | 19.2, 10.9 |
  | 1.2 | — | 17.9, 7.4 |
  | 1.3 | — | 17.4, 6.5 |
  | 1.5 | 16.5, 5.9 | 16.4, 5.3 |
  | 1.7 | — | 15.5, 4.8 |
  | 2.0 | 14.4, 5.0 | 14.4, 4.6 |
  | 2.5 | 12.5, 4.9 | — |
  | 3.0 | 11.4, 5.0 | — |

  - Only the α=2.0 row, and the bias column, match a file.
  - The doc says "Grid search over [1.0, 1.5, 2.0, 2.5, 3.0] on 2,000 TESS stars". The 2k grid never tested 2.5 or 3.0.
  - "accuracy … plateaus beyond [2.0]" is false at 0.1 %, where the error keeps falling 14.4 → 12.5 → 11.4.
  - "The bias doubles with each step above 2.0" is false: −451 → −687 → −896 is ×1.52 then ×1.30.
- Why it matters: This is the public justification for the default α, and the table does not come from any saved run. The paper repeats the "inflection point … plateaus" claim (L265–L266, L279–L280; 08-14, 07). The actual data show a bias-against-accuracy trade-off, not an optimum.
- Fix: Regenerate the table from `asymmetry_10k_stars.json`, after recovering the script that produced it (07). Describe α=2 as a chosen bias budget (≈0.4σ). Drop "inflection point" here and in the paper.

### 15-22 🔴 The "Theoretical properties" list contains wrong or unsourced numbers: efficiency ~95 %, −122 ppm on Kepler, and a breakdown point that "matches biweight"
**Verification:** ✅ Verified for efficiency and −122 ppm. The breakdown sub-point is weak.
**Independent recheck (2nd pass):** ◐ Partially — the efficiency and sourcing defects hold, but the Kepler figure is plausible for α=2 and the breakdown sub-claim is not wrong — `audit/_recheck/15-22.py` (log `audit/_recheck/15-22.out.txt`) runs the library `umi_detrend` fallback on 4000 Gaussian W=361 windows: efficiency 0.82 (α=1), 0.56 (α=1.5), **0.43 (α=2, n_iter 5)**, and converged fixed-scale quadrature gives 0.84/0.65/0.44 (sanity check: c=4.685σ bisquare gives 0.950), so "~95 %" (repeated in paper v2 L213–L215) is wrong by about 2×; "−122" appears in no committed file except ALGORITHM.md (git grep over all revisions), but a fresh flat-star measurement on 244–391 local Kepler Q16 stars gives −148 to −158 ppm at α=2 (−0.40σ, so "scales with noise" holds) and −267 to −285 ppm at α=3, the recommended Kepler α (compare −247 in `kepler_asymmetry_sweep.md`); a downward-contamination Monte Carlo at α=2 with the current code withstands 30–40 % at 3σ, 40 % at 5σ and > 50 % at 10σ, at least the stored biweight 25/40/50 %, so "40 %+ … matches biweight" is at worst borderline at exactly 3σ. 🔴 proportionate because of the efficiency claim.
- ALGORITHM L184 says "~95%", and 07-20 verified efficiency ≈0.43 at α=2 by quadrature and Monte Carlo.
- No Kepler-level −122 exists. The near-matches are unrelated: `tier1_improvements.json` has −122.135 (a depth-bias field, April 23), and `results/hierarchical/bias_correction.json` L2440 has `umi_bias_ppm: -122.26` for a single TESS S6 star (`tic118868181_s0006`, written 2026-04-08, after ALGORITHM.md's last commit on 2026-04-04).
- On breakdown: `theoretical_analysis.md` L97–L99 says UMI "matches **or exceeds** biweight's breakdown point" (40/40 % at 5σ, 40 against 25 % at 3σ). "(matches biweight)" is therefore an understatement, not a false claim. The stronger objection is that the whole cited analysis is at **α=1.5** (L14, L24; the breakdown Monte Carlo bias of +0.174σ is the α=1.5 value), not the default α=2.
- Location: [doc/ALGORITHM.md:L183-L185](../doc/ALGORITHM.md#L183), [doc/ALGORITHM.md:L176](../doc/ALGORITHM.md#L176)
- Evidence:
  - "Asymptotic efficiency: ~95% at the Gaussian model". With the implemented scale (c·0.6745·upper-RMS ≈ 3.37σ), quadrature and a 4000-trial Monte Carlo give 0.84 at α=1, 0.65 at α=1.5 and **0.43 at α=2** (07-20).
  - "-122 ppm on Kepler". No committed file contains a Kepler bias of −122. `kepler_asymmetry_sweep.md` gives −247 ppm at α=3. The −122.1 in the untracked `tier1_improvements.json` is an unrelated depth-bias field. *(Verifier: so is the single-star TESS value −122.26 at `results/hierarchical/bias_correction.json:L2440`.)*
  - "Breakdown point: 40%+ … (matches biweight)". The cited `results/theoretical_analysis.md:L92–L99` says "UMI actually withstands 40% contamination vs biweight's 25%", which is not a match. *(Verifier: the same file says "matches or exceeds", so this is an understatement. The real issue is that the analysis is for α=1.5, not the default 2.0.)*
  - "Bias on flat stars … -451 ppm (below TESS noise floor)" states a constant. It is −0.43σ per light curve (15-9).
- Why it matters: These are the numbers a statistician referee will check first. The efficiency error means UMI's trend is ≈2× noisier than stated, which feeds straight into detection statistics (R17).
- Fix: Replace the list with the computed efficiency and bias table as a function of α. Cite the script that produced it and drop the unsourced Kepler number.

### 15-23 🟠 The "physical reasoning" mixes σ units with c·scale units, and its Kepler conclusion does not follow
**Verification:** ✅ Verified. At |u_eff| = 2.0 the rule at ALGORITHM L54–L55 gives w = 0. With c·scale = 5 × 0.6745σ = 3.37σ (for Gaussian noise the upper-RMS equals σ), u = 0.297 gives w = 0.832, and u_eff = 0.593 gives w = 0.420 (the doc says 0.41). The L64 example at α=1.5 gives (1 − 0.45²)² = 0.636. `kepler_multi_quarter.json` `config.asymmetry` = 2.0. The d/σ = 1 argument for Kepler is sound.
- Location: [doc/ALGORITHM.md:L99-L112](../doc/ALGORITHM.md#L99), [doc/ALGORITHM.md:L62-L64](../doc/ALGORITHM.md#L62)
- Evidence:
  - The doc says "A 0.1% (1000 ppm) transit produces |u| ~ 1.0 sigma … At asymmetry=2.0, the effective residual doubles (|u_eff| ~ 2.0), giving weight ~0.41". If |u_eff| were 2.0 the weight would be **0**, since |u_eff| ≥ 1 is rejected.
  - The quoted weights 0.83 and 0.41 correspond to u = 1σ/(5·0.6745σ) = 0.297 and u_eff = 0.593 in c·scale units.
  - For Kepler it says "0.01% (100 ppm) transits need asymmetry=3.0 to gain the same rejection benefit". A 100 ppm dip in 100 ppm noise has the same d/σ = 1 as the TESS example, so by the doc's own argument α=2 gives the same benefit.
  - The Kepler results actually published use α=2 anyway (`kepler_multi_quarter.json` `"asymmetry": 2.0`; 08-14).
  - The illustration at L62–L64 uses α=1.5, not the default.
- Why it matters: The argument is quoted as the "theoretical justification" (TODO P1, paper §2.5). As written, it is internally inconsistent.
- Fix: Express everything in c·scale units (u = d/(c·0.6745σ)). Justify α=3 for Kepler from `kepler_asymmetry_sweep.md` (8.2 % against 10.7 %) or drop the recommendation. Use α=2 in the example.

### 15-24 🟠 The stated duration scope (1–8 h transits, trends > 6 h) contradicts the README and the injection grid (R3); flares are called "fast outliers" (R4)
**Verification:** ✅ Verified. ALGORITHM L15–L17 are identical in content to paper v2 L63–L67. In `injection_grid_umi.json`, the per-depth medians at 5 h are 22–33 % for depths ≤ 0.5 % (but ≤ 2.6 % at ≥ 1 %), and at 8 h they are 56–78 % across all depths. README L226 and paper L507–L508 say "longer than ~5 hours". The flare point is reasoning, not a measurement. `systematic_analysis.json` `flare_test` reports `flares_preserved: true` (median max 1.05), so the stronger claim that "flares pull the trend up" is untested.
- Location: [doc/ALGORITHM.md:L15-L17](../doc/ALGORITHM.md#L15)
- Evidence:
  - The doc says "Track slow variations (timescale > 6 hours) … Not absorb transit dips (timescale 1-8 hours …)". With a 12-h window, the 5-h and 8-h rows of `injection_grid_umi.json` show 22–33 % and 56–78 % median error (07). README L226 says UMI fails above ~5 h.
  - It lists "Reject fast outliers (flares, cosmic rays)". Referee R4 notes that flares are positive, contiguous and decaying, not isolated outliers. UMI's asymmetry actually *favours* keeping upward points (u > 0 is not penalised), so flares pull the trend up.
- Why it matters: The same wording is in paper L64–L67, which R3 challenges directly.
- Fix: State the supported range as T14 ≲ window/3 (≈4 h at 0.5 d), and quote the duration grid. Treat flares separately; `tier2_flare.json` exists (batch 10).

### 15-25 🟠 The GP comparison contradicts the repo's own celerite benchmark, and the wotan speed row compares whole pipelines
**Verification:** ✅ Verified. `celerite_comparison.json` gives `speed_ms_per_call` umi 6.5, hier 19.4, cel_vanilla 43.1, cel_clipped 5.8 and cel_ideal 2.2, on 100 stars with SHOTerm. `speedup_comparison.md` labels 4.2/s as "wotan full pipeline (12 workers)"; biweight alone runs at 22.4/s with 12 workers. One caveat: `PHASE-3-SUMMARY.md` L167 notes that the "ideal" 2.2 ms excludes a prior BLS pass (~30 s/star). Even so, the vanilla free-fit variant (43 ms) is about 1,000–10,000 times faster than "~1–10 min per star".
- Location: [doc/ALGORITHM.md:L149-L155](../doc/ALGORITHM.md#L149), [doc/ALGORITHM.md:L172](../doc/ALGORITHM.md#L172)
- Evidence:
  - The table says GP speed is "~1-10 min per star (CPU)" and a full sector takes "~30-100 hours".
  - `results/hierarchical/celerite_comparison.json` `speed_ms_per_call` is `cel_vanilla` 43.1 (free ML hyperparameter fit), `cel_clipped` 5.8 and `cel_ideal` 2.2 ms, against `umi` 6.5 ms. That is 100 TESS stars with a SHOTerm kernel.
  - "wotan biweight … 4.2 stars/sec (12 workers)" is the full Celix preprocessing pipeline (the design doc's baseline), not wotan's biweight alone.
- Why it matters: The paper repeats "GPs take minutes per star" (08). The repo's own measurement puts celerite in the same ms/star range as UMI, which removes a stated motivation.
- Fix: Quote the measured celerite numbers. Reframe the case against GPs around automation and robustness, which the celerite benchmark supports (its "vanilla" variant has worse depth error), not speed.

**Improvements:**
- Merge the duplicated content (parameters, kernel description, wotan comparison) with the README and paper §2 into one source.
- Add a "Known limitations" section: fixed 5 iterations and no convergence test; W ≤ 512 kernel cap; fallback not identical on NaN data (02-1).

**Paper / referee relevance:**
- **R3/R4:** 15-24.
- **R9/R17:** The bias is presented as constant and the efficiency as 95 % (15-22).
- **R6:** "~1000 ppm" and "~100 ppm" with no timescale (L104, L110).
- **R14:** The ">1% variability" threshold defines the variable-star warning, but the fraction of Kepler targets above it is never given.

---

## `doc/API.md` — 188 lines — tracked-clean

**Role:** The reference for the three CLI subcommands, the two main Python functions, `UMI_BIAS_PPM`, the mission presets and the environment variables.

**Walkthrough:**
- `L1–L55` **`torchflat umi_detrend`.** Flag tables:
  - I/O: `--input/-i`, `--output/-o` (default `<input>/../torchflat_output`, which matches `cli.py:L206` for directories; single files use `<dir>/torchflat_output`, `L197`), `--output-format` fits/npz (default fits), `--n-stars/-n`.
  - Mission: `--mission`, `--col-time/flux/quality`.
  - UMI: `--asymmetry 2.0`, `--window-length 0.5`, `--cval 5.0` "in scale units", `--n-iter 5`, `--bias-correct`.
  - Performance: `--device`, `--max-batch`, `--vram-budget`.
  - Pipeline: `--clip-sigma 5.0`, `--skip-track-b`, `--cutoff-days 5.0`, `--window-scales`.

  Every flag exists in `cli.py:L93–L151`. The `--method {umi,hierarchical}` flag (`cli.py:L120`) is not documented.
- `L56–L64` **`benchmark`.** "Same flags as umi_detrend except --output and --output-format". Its default `--n-stars 500` is set by mutating `_actions` (`cli.py:L415–L418`).
- `L66–L82` **`plot`.** `--fits/-f`, `--mission`, `--asymmetry`, `--device` and `--save/-s`; three panels. The `--col-*` overrides that exist (`cli.py:L424–L426`) are not listed. The plot ignores gaps and fixes the window at 0.5 d (01-30).
- `L86–L126` **`umi_detrend`.** The signature and defaults match `umi.py:L30–L41` exactly. `min_segment_points` "Auto-scales to W//3 if larger than W//2" matches `umi.py:L88–L89` (with a floor of 5). Returns: detrended = flux/trend (NaN where invalid) and trend (NaN at edges).
- `L128–L157` **`preprocess_sector`.** Arguments `star_data`, `device`, `skip_track_b` and `progress_callback`. Input dtypes are float64 time, float32 fluxes and int32 quality. Returns `trend`, `detrended`, `windows_*` and `track_b_curve` plus `skipped`. The docs omit `output_dir` (which writes `.npy` files), `track_b_mask`, and the `**kwargs` forwarded to Track A with their different defaults (15-26).
- `L159–L168` **`UMI_BIAS_PPM`** = `{1.0: -2, 1.5: -209, 2.0: -451, 2.5: -687, 3.0: -896}`. This matches `umi.py:L21–L27`. The umi.py comment says "Measured on 10,000 real TESS stars", and no script produces it (07).
- `L170–L180` **Mission presets.**

  | Mission | Columns | Quality | Mask |
  |---|---|---|---|
  | TESS | TIME / PDCSAP_FLUX / SAP_FLUX | QUALITY | 3455 |
  | Kepler | same | SAP_QUALITY | 8191 |
  | K2 | same | SAP_QUALITY | 8191 |

  This matches `MISSION_PRESETS` (`cli.py:L30–L52`). Custom column example provided.
- `L182–L188` **Environment.** `TORCHFLAT_NO_KERNEL`, default `0`, "Set to `1` to disable … (uses torch.sort fallback, 6x slower)".

**Issues:**

### 15-26 🟠 API.md documents flags that are silently ignored or crash, a quality bitmask the pipeline never applies, and incomplete `preprocess_sector` semantics
**Verification:** ✅ Verified, with two corrections. `_build_kwargs` (cli.py L165–L181) omits `cval` and `cutoff_days`. The bitmask is read only at L453. `preprocess_track_a` (pipeline.py L32–L46) has no `**kwargs`, so `preprocess_sector(..., cutoff_days=…)` raises TypeError. The default FITS output crash is confirmed (15-2). The corrections:
1. Only `cval` is printed (L238) and saved (L322). `cutoff_days` is neither printed nor saved; it is simply dropped.
2. An explicit `--device cpu` does not crash. It is forwarded as `"cpu"`, and `compute_max_batch` returns 1 (batching.py L231–L232). The crash comes from the *default* `--device cuda` on a CUDA-less host (01-25).
- Location: [doc/API.md:L35](../doc/API.md#L35), [doc/API.md:L53](../doc/API.md#L53), [doc/API.md:L43](../doc/API.md#L43), [doc/API.md:L17](../doc/API.md#L17), [doc/API.md:L174-L178](../doc/API.md#L174), [doc/API.md:L130-L157](../doc/API.md#L130)
- Evidence:
  - `--cval` and `--cutoff-days` are absent from `_build_kwargs` (`cli.py:L165–L181`) and cannot reach the pipeline. `cval` is still printed (L238) and saved to `summary.json` (L322) as if it had been applied (01-26). *(Verifier: `cutoff_days` is silently dropped, not reported.)*
  - The "Bitmask 8191" in the presets table is used only in `cmd_plot` (`cli.py:L453`). `umi_detrend` and `benchmark` filter with TESS 3455 (01-21).
  - The documented `--device` default `cuda` crashes on a CUDA-less host after printing "falling back to CPU" (01-25). *(Verifier correction: the original line said "`--device cpu` … crashes". An explicit `--device cpu` works.)*
  - The default `--output-format fits` crashes whenever Track B is on (01-24).
  - `preprocess_sector` silently runs Track A at `asymmetry=1.5, biweight_iter=10` unless the caller overrides them, and API.md does not mention these kwargs. `preprocess_sector(..., cutoff_days=…)` raises TypeError because `**kwargs` go only to Track A (01-21).
- Why it matters: The reference documents behaviour the code does not have. Users tuning `--cval` or Kepler masks get unreported, unchanged results.
- Fix: Mark each ignored flag "(not yet applied)", or fix the forwarding. Document every `preprocess_track_a` kwarg with its real default. Document `output_dir` and `track_b_mask`.

### 15-27 🟡 Smaller inaccuracies: fallback slowdown, `cval` units, `plot` flags, `UMI_BIAS_PPM` scope
**Verification:** ✅ Verified. API L188 says "6x slower", while `_kernel_loader.py` L133/L177/L186/L198/L235 say "20x slower, 44x more VRAM". API L35 and L119 say "scale units", while cli.py L129 and `umi.py` L58 say "MAD units". The `--col-*` plot flags exist at cli.py L424–L426 but are missing from API L74–L80. The `UMI_BIAS_PPM` comment (umi.py L18–L20) says "10,000 real TESS stars … flat (no-transit) stars".
- Location: [doc/API.md:L188](../doc/API.md#L188), [doc/API.md:L35](../doc/API.md#L35), [doc/API.md:L74-L80](../doc/API.md#L74), [doc/API.md:L161-L168](../doc/API.md#L161)
- Evidence:
  - "6x slower" here against "20x slower, 44x more VRAM" in the README and every `_kernel_loader.py` message, with no benchmark for either.
  - `--cval` is "in scale units" here but the CLI help says "in MAD units" (`cli.py:L129`). The true unit is 0.6745 × upper-RMS.
  - The plot table omits `--col-time`, `--col-flux` and `--col-quality`.
  - `UMI_BIAS_PPM` is presented as a general "bias correction" table. It is valid only for TESS S6, W = 0.5 d, n_iter = 5 and c = 5 on flat stars (01-27, 15-9).
- Fix: Use one measured slowdown figure, one unit definition, the complete flag list, and a note on where the bias table applies.

**Improvements:** Generate the CLI tables from `argparse` (for example `torchflat umi_detrend --help` pasted by a script) so they cannot drift.

**Paper / referee relevance:** **R10.** The presets table is the clearest statement of the products used: SPOC 2-min LC `PDCSAP_FLUX`/`SAP_FLUX` with `QUALITY & 3455`, and Kepler/K2 LC `PDCSAP_FLUX` with `SAP_QUALITY & 8191` (not applied in the pipeline). The paper should cite these and the SPOC and Kepler pipeline papers.

---

## `doc/QUICKSTART.md` — 119 lines — tracked-clean

**Role:** A copy-paste tutorial: install; CLI detrend, benchmark and skip Track B; single-star Python from a FITS file; whole-sector Python; α choices; checking the kernel.

**Walkthrough:**
- `L1–L11` Install from git. "Requires: PyTorch >= 2.1.0, NumPy, SciPy". astropy is imported at L40 and L68 but not listed.
- `L13–L31` CLI commands: `umi_detrend --input sector_6/ --output ./results/`, `benchmark --n-stars 500`, `--skip-track-b`. Run from the repo root, the first writes into the tracked `results/` folder. It also hits 01-24 when Track B is on.
- `L33–L62` **Single star.**
  - Opens a FITS file.
  - `time = torch.tensor(d["TIME"], dtype=torch.float64).unsqueeze(0).cuda()`, and the same for `PDCSAP_FLUX`.
  - `valid[0] = torch.tensor((quality & 3455) == 0) & torch.isfinite(flux[0])`.
  - `seg_id, cadence = detect_gaps(time, valid)`; the signature matches `gaps.py:L10–L14`.
  - `umi_detrend(flux, time, valid, seg_id)` (15-28).
- `L64–L91` **Sector.** Builds `star_data` with `.astype(...)`, which makes native-endian copies, so this example avoids the endianness problem. Calls `preprocess_sector(star_data, device="cuda")`, which runs at α=1.5 and 10 iterations (15-7), and reads `r["trend"]` and `r["windows_2048"]`.
- `L93–L104` **Asymmetry.** α=2.0 for TESS ("optimal for ~1000 ppm noise"); 3.0 for Kepler ("~100 ppm"); 1.0 for variables "(zero bias, same as wotan biweight)" (15-29).
- `L106–L119` **Kernel check.** `from torchflat._kernel_loader import _get_umi_kernel` (exists, `L114`). Troubleshooting ends with "The fallback (torch.sort) produces identical results, just slower" (15-29).

**Issues:**

### 15-28 🔴 The single-star example crashes on real FITS data, and even once patched it silently loses segment awareness
**Verification:** ✅ Verified. On the repo venv (torch 2.4.1+cpu), `torch.tensor(np.array([1.0], dtype='>f8'), dtype=torch.float64)` reproduces `ValueError: given numpy array has byte order different from the native byte order`. L53 builds a CPU tensor with `torch.tensor(...)` and combines it with the CUDA `torch.isfinite(flux[0])`. `detect_gaps` on a time row containing one NaN returned `median_cadence = nan` and all-zero segment IDs (reproduced on CPU).
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/15-28.py` on real SPOC S1 files from the Celix folder (`tic114890866_s0001.fits` and others, CPU-only torch 2.4.1): QUICKSTART L47 raises `ValueError: given numpy array strides not a multiple of the element byte size` (strided `>f8` FITS column; L48's `>f4` column gives the byte-order ValueError), so it fails before `.cuda()`; the L53 CPU/CUDA mix could not be run without CUDA, but the same cross-device check fires with a `meta` tensor (`RuntimeError: Tensor on device meta is not on the expected device cpu!`); after native-endian casting, all 40 files tested have NaN-TIME rows, and `detect_gaps` (gaps.py L36, raw `torch.median`) returns cadence NaN and 1 segment (2 after dropping NaN-time rows); on the fallback path 14,529 of 18,210 valid points get a NaN trend (290 when masked flux is zero-filled), far more than "~12 h around each" in aggregate. 🔴 proportionate (crash).
- Location: [doc/QUICKSTART.md:L47-L48](../doc/QUICKSTART.md#L47), [doc/QUICKSTART.md:L53](../doc/QUICKSTART.md#L53), [doc/QUICKSTART.md:L56](../doc/QUICKSTART.md#L56)
- Evidence:
  - FITS columns read by astropy are big-endian (`>f8`/`>f4`). On torch 2.4.1 (the repo venv), `torch.tensor(np.array([1.0], dtype='>f8'), dtype=torch.float64)` raises `ValueError: given numpy array has byte order different from the native byte order.` I verified this on CPU.
  - L53, `torch.tensor((quality & 3455) == 0) & torch.isfinite(flux[0])`, combines a **CPU** bool tensor with a **CUDA** tensor, which raises "Expected all tensors to be on the same device".
  - If both are fixed, `detect_gaps(time, valid)` still uses `torch.median` over raw `dt`. SPOC files contain NaN-TIME rows, so the cadence becomes NaN and every point gets segment 0 (01-7). Masked cadences also keep NaN flux, which poisons ~12 h of trend around each one if the fallback runs (02-1).
- Why it matters: The first Python example new users try does not run. Once "fixed" by casting, it silently runs without gap awareness.
- Fix: Use `np.asarray(d["TIME"], dtype=np.float64)` (native order), build `valid` on the target device, drop NaN-time rows first, and zero-fill masked flux. Better, expose a public `torchflat.load_lightcurve(path, mission)` helper and make the Quickstart use it. Add the example as a doctest or CI smoke test with a tiny FITS fixture.

### 15-29 🟠 The Quickstart's reassurances are false: "identical results", "same as wotan biweight", and unlisted dependencies
**Verification:** ✅ Verified. QUICKSTART L119 and L102 read as quoted. `_kernel_loader.py` L418 and L432 pass `--use_fast_math`. The fallback keeps NaN flux in `flux_windows` (umi.py L136 and L190), while the kernel skips invalid points (02-1). wotan 1.10 L20–L33 computes the MAD once and iterates to FTOL. `systematic_analysis.json` gives variable-star `bias_a10_ppm` = −41. L11 lists only PyTorch, NumPy and SciPy, although L40 and L68 import astropy. L18 has neither `--skip-track-b` nor `npz`.
- Location: [doc/QUICKSTART.md:L119](../doc/QUICKSTART.md#L119), [doc/QUICKSTART.md:L102](../doc/QUICKSTART.md#L102), [doc/QUICKSTART.md:L11](../doc/QUICKSTART.md#L11), [doc/QUICKSTART.md:L18](../doc/QUICKSTART.md#L18)
- Evidence:
  - "The fallback (torch.sort) produces identical results, just slower". The two paths differ on NaN-containing data (one masked NaN erased 361 trend values in 02-1) and on Σw ≈ 0 windows. The CUDA build uses `--use_fast_math`, and no test compares them (02-3).
  - "Variable stars (zero bias, same as wotan biweight)" for α=1. UMI at α=1 still uses the upper-RMS scale with a fixed 5 iterations, while wotan uses a once-computed MAD iterated to FTOL = 1e-6 (`wotan/location_estimates.py:L20–L33`). The bias on the variable-star set at α=1 is −41 ppm, not zero (`systematic_analysis.json`).
  - The requirements omit astropy, which the examples import, and matplotlib, which `plot` needs.
  - The L18 CLI example crashes at the output stage (01-24).
- Fix: Change these to "numerically close on NaN-free data" and "symmetric, like wotan's biweight but with an upper-RMS scale". List `astropy` (and `matplotlib` for `plot`). Add `--skip-track-b` or `--output-format npz` to L18 until 01-24 is fixed.

**Improvements:** Merge the Quickstart into the README's Quick Start. Two copies of the same examples have already diverged (the README uses `.npy` inputs, the Quickstart uses FITS).

**Paper / referee relevance:** **R10.** The example hard-codes `PDCSAP_FLUX` and `QUALITY & 3455` for TESS (SPOC 2-min LC files named `tic…_s0006.fits`).

---

## `docs/PROMOTION-PLAN.md` — 129 lines — untracked (gitignored, `.gitignore:7`)

**Role:** A post-arXiv outreach plan: README badge, a Reddit post, a Twitter thread, a cold email to a named researcher, forums, monitoring, "What NOT to do", and adoption notes. Its mtime (2026-04-09 09:32) is shortly after the arXiv README commit (116b9ec, 07:34).

**Walkthrough:**
- `L1–L8` **Day 1 README.** Add the arXiv link and badge (done: README L5 and L241–L248). Check that `pip install` works.
- `L10–L47` **Reddit draft** for r/exoplanets, r/astrophysics and r/astronomy. Claims:
  - "69x faster detrending than wotan biweight (3.4ms vs 234ms per star)".
  - "23% more accurate on TESS, 71% on Kepler at 0.1% transit depth".
  - "Validated on 802 confirmed exoplanets".
  - "Bootstrap confidence intervals confirm statistical significance".
  - Three feedback questions.
- `L49–L77` **Twitter thread.** "69x faster", "23-71% better depth preservation", "802 confirmed exoplanets validated"; fig1 "UMI beats 6 other methods at shallow transit depths (0.05-0.3%) where most undiscovered super-Earths live"; fig5 "recovers more planets correctly than … combined (425 vs 377)".
- `L79–L102` **Email to Marina Lafarga (Warwick, RAVEN).** "She processes 2.2 million TESS stars with wotan", "69x faster … 23-71% better depth preservation".
- `L104–L115` Weeks 1–2: Astropy Discourse, Lightkurve Discussions, Slack; then monitor citations, stars and downloads.
- `L117–L122` "What NOT to do". It includes "Don't overstate results (stick to verified numbers)" and "Don't post before the arxiv ID is live".
- `L124–L129` Adoption drivers: "Wotan got ~300 citations by being pip installable".

Nothing in the repo records whether steps 2–5 were carried out.

**Issues:**

### 15-30 🟠 The outreach drafts repeat claims the repo contradicts, which breaks the plan's own "don't overstate" rule during an active major revision
**Verification:** ✅ Verified. The quoted text is at PROMOTION L24–L27, L56–L58, L68–L69 and L74–L76, and L120 says "Don't overstate". The Kepler biweight 14.6 is hard-coded in `generate_figures.py` at HEAD L268, and (14.6 − 4.2)/14.6 = 71 %. One nuance: `fig1_accuracy` plots UMI default plus six other series, UMI (aggressive) being one of them. "Beats 6 other methods" is therefore wrong partly because UMI-aggressive beats UMI-default at 0.05–0.3 %.
- Location: [docs/PROMOTION-PLAN.md:L24-L27](../docs/PROMOTION-PLAN.md#L24), [docs/PROMOTION-PLAN.md:L56-L58](../docs/PROMOTION-PLAN.md#L56), [docs/PROMOTION-PLAN.md:L68-L76](../docs/PROMOTION-PLAN.md#L68), [docs/PROMOTION-PLAN.md:L88-L91](../docs/PROMOTION-PLAN.md#L88), [docs/PROMOTION-PLAN.md:L120](../docs/PROMOTION-PLAN.md#L120)
- Evidence:
  - "Bootstrap confidence intervals confirm statistical significance". The submitted v2 has no CIs and no CI JSON exists (15-5, 15-14).
  - "recovers more planets correctly … (425 vs 377)". These are depth-error wins. In the repo's TLS detection run, UMI detects fewer planets than biweight (254 against 276; 15-1).
  - "69x faster than wotan" is single-thread per star. Against 12 workers the repo reports 11× (15-11).
  - "71% on Kepler" uses a Kepler biweight baseline (14.6 %) that exists only hard-coded in `generate_figures.py` (08).
  - "beats 6 other methods". `fig1_accuracy` plots 5 other methods plus "UMI (aggressive)".
  - "where most undiscovered super-Earths live" repeats the depth-to-size error (15-3).
- Why it matters: Referee R1 asks that detection claims be stated as "potential". Public posts that go further than the paper, while it is under revision, create a record that is hard to retract.
- Fix: Hold all outreach until the revision is accepted. Rewrite the drafts from the revised paper's numbers, and have each claim cite a saved result file.

### 15-31 🟡 Unverified third-party facts in drafts aimed at named people
**Verification:** ✅ Verified as a sourcing gap. L80 and L93 state "2.2 million TESS stars" with no citation in the file, and L129 says "~300" against design L18 "~400". I did not check the external fact itself (no web access used); the finding is only that the file cites no source.
- Location: [docs/PROMOTION-PLAN.md:L80-L81](../docs/PROMOTION-PLAN.md#L80), [docs/PROMOTION-PLAN.md:L129](../docs/PROMOTION-PLAN.md#L129)
- Evidence:
  - "She processes 2.2 million TESS stars with wotan" has no source cited in the file.
  - "Wotan got ~300 citations" disagrees with TORCHFLAT-DESIGN.md:L18 ("~400 citations").
- Fix: Verify and cite (paper and figure) before any email. Drop the citation counts.

---

## `docs/phases/README.md` — 50 lines — untracked (gitignored, `.gitignore:7`)

**Role:** The index for the four-phase H-UMI plan (prototype → GPU kernel → validation → paper), with gates, test counts and headline targets. Written 2026-04-06, with the linked design `docs/HIERARCHICAL-DETRENDING.md` (batch 16).

**Walkthrough:**
- `L1–L3` Title and link to `../HIERARCHICAL-DETRENDING.md`, which exists.
- `L5–L16` Phase table:

  | Phase | Duration | Gate |
  |---|---|---|
  | 1 | 1–2 wk | matches or beats UMI on 100 stars |
  | 2 | 2–3 wk | < 5 ms/star and numerical match |
  | 3 | 1–2 wk | calibrated uncertainties |
  | 4 | 1–2 wk | submitted |

  Total "~5-9 weeks". In practice, `results/hierarchical/PHASE-3-SUMMARY.md` is dated 2026-04-09, three days later.
- `L18–L27` Linear gating: "No phase can be skipped".
- `L29–L39` Test summary: 25/24/28/18 = 95 tests (15-32).
- `L41–L50` Key targets:
  - Speed < 5 ms/star TESS, < 2 ms Kepler.
  - Accuracy ≤ UMI at 0.1 %.
  - 95 % CI coverage 92–98 %.
  - |bias| < 200 ppm "(vs UMI's -451 ppm)".
  - ≥ UMI on 802+ planets.
  - > 30 % reduction in residual variability.

**Issues:**

### 15-32 🟡 The test counts are wrong and no status is maintained
**Verification:** ✅ Verified. Counting `^- [ ] **T` gives 30, 32, 39 and 26 (127), and `^- [x]` gives 0 in all four files. The phases README L35–L39 says 25/24/28/18 = 95. `PHASE-3-SUMMARY.md` L85 gives "UMI 7.44 ms/star, Hier 7.18 ms/star", and L130 gives UMI at −182 ppm.
- Location: [docs/phases/README.md:L33-L39](../docs/phases/README.md#L33), [docs/phases/README.md:L45-L48](../docs/phases/README.md#L45)
- Evidence:
  - The table says 25, 24, 28 and 18 tests. Counting the `- [ ] **T…**` items in the phase files gives **30, 32, 39 and 26 (127 total)**, and 0 of the 127 are checked.
  - The speed target is "<5ms per star". `PHASE-3-SUMMARY.md` §3.4 measured H-UMI at 7.18 ms/star (TESS) with UMI at 7.44.
  - The bias target is anchored to "UMI's -451 ppm". The same summary's §3.6 measured UMI at −182 ppm on its own test set.
- Fix: Add a status column (planned, done or failed, with a link to the result file). Correct the counts, and anchor targets to baselines measured in the same experiment.

---

## `docs/phases/PHASE-1-PROTOTYPE.md` — 335 lines — untracked (gitignored, `.gitignore:7`)

**Role:** The Phase-1 spec for the pure-PyTorch H-UMI prototype. It defines Layer 1 (per-point local UMI with uncertainty), Layer 2 (chunked asymmetric IRLS polynomials), Layer 3 (global model and bias correction), a second Layer 1 pass on residuals, integration, a UMI comparison and 8 gates.

**Walkthrough:**
- `L1–L11` Goal, 1–2 weeks, gate.
- `L13–L59` **§1.1 Layer 1** `layer1_local(flux, time, valid, window_size=361)`. Per-point windows including partial edge windows, quickselect median, upper-RMS scale, 5 asymmetric iterations with α=2, and weighted SE `sqrt(Σw(x−trend)²/Σw)/sqrt(Σw)` (15-35). A table of differences from UMI (per-point, no NaN edges, extra outputs). A fallback to the median if fewer than 10 valid points. Tests T1.1.1–5, including "Interior agreement … within 1 ppm" of UMI.

  The implemented `layer1_local` exists (`hierarchical.py:L223`), but the H-UMI defaults drifted to `window_length_days=0.65, cval=3.0` (`hierarchical.py:L1676–L1685`). So the T1.1.2 "matches UMI within 1 ppm" premise no longer holds.
- `L61–L132` **§1.2 Layer 2** `layer2_supervisor`.
  - Chunk duration `max(5 hours, 15 * cadence_minutes / 60 hours)`, implemented identically at `hierarchical.py:L494–L500`.
  - 10–20-point overlaps.
  - Degree 2 if ≥ 50 points, degree 1 if ≥ 15, otherwise median (`_select_poly_degree`, `L503–L509`).
  - IRLS: Vandermonde, then (XᵀWX)⁻¹XᵀWy with the 2× dip penalty.
  - Linear blending, with an example of "overlap = 5" and 6 weights.
  - Tests T1.2.1–6. T1.2.1 says "Kepler … ~24 points/chunk" (15-34).
- `L134–L190` **§1.3 Layer 3** `layer3_global`. Concatenation, optional Lomb-Scargle (implemented: `_batched_lomb_scargle_peak`, `_detect_and_fit_rotation`), amplitude, bias = f(amplitude). The "Bias Correction Model … From the UMI paper" (15-33). Tests T1.3.1–5.
- `L192–L231` **§1.4 Informed Layer 1** on `flux − expected_flux`; `final_trend = expected + local − bias`. Tests T1.4.1–5.
- `L233–L292` **§1.5 End-to-end** `hierarchical_detrend(flux, time, valid, segments, cadence_minutes=2.0)`. Integration into `__init__` (done) and `cli.py --method hierarchical` (present but crashes, 01-23). Tests T1.5.1–5.
- `L294–L316` **§1.6 Comparison against UMI** on 100 TESS stars with 0.1 % and 1 % injections. Tests T1.6.1–4.
- `L318–L335` **Exit gates G1–G8**, all to pass before Phase 2.

**Issues:**

### 15-33 🟠 The bias-versus-amplitude model is attributed to "the UMI paper", but those numbers are not in it and contradict the repo's measurements
**Verification:** ✅ Verified, with a nuance. `proportional|amplitude` has no hits in `paper/preprint.tex` (the draft current on 2026-04-06, when the phase plans were written) or in v1. The numbers 2000/400/200 ppm appear nowhere. The nuance: paper v2 L500–L502 (written later, 2026-04-12) does say "a bias correction lookup table indexed by variability amplitude is provided in the software", and it gives −451 (quiet) against −7240 (> 1 %). So an amplitude dependence is asserted qualitatively. However, no such table exists in UMI (01-27), and the specific numbers remain unsourced.
- Location: [docs/phases/PHASE-1-PROTOTYPE.md:L161-L175](../docs/phases/PHASE-1-PROTOTYPE.md#L161)
- Evidence:
  - The doc says "From the UMI paper, the asymmetric estimator introduces bias proportional to variability amplitude: 0.5% … ~2000 ppm bias, 0.1% … ~400 ppm, 0.01% … ~200 ppm (dominated by noise)".
  - `overleaf/v2/preprint.tex` contains no such table and no "proportional" statement. Its flat-star value is −451 ppm, more than the "~200 ppm" given here for near-flat stars.
  - The repo's own class-level measurement (`systematic_analysis.json`) is −340 ppm (normal), −1473 ppm (EB) and −7240 ppm (rel_std > 1 %).
  - The bias actually scales with each light curve's σ (07-20), not with its variability amplitude alone.
- Why it matters: Layer 3's bias correction was designed around an invented relation. The later "per-star bias correction" gate (Phase 3 T3.6) is anchored to it.
- Fix: Remove the attribution. Calibrate the correction against measured quantities, such as σ_upper and amplitude, from a saved injection run (compare `benchmarks/hierarchical/calibrate_bias_slope.py`, batch 12).

### 15-34 🟡 The chunk-size spec contradicts itself for Kepler, and 5-h chunks are shorter than many transits (R3)
**Verification:** ✅ Verified. `_compute_chunk_params` (`hierarchical.py` L494–L500) computes `max(5.0, 15*30/60) = 7.5 h`, which gives `round(7.5*60/30) = 15` points for Kepler and 150 for TESS. PHASE-1 L127 says "~24 points/chunk", and PHASE-3 L175–L176 say "chunk=24 pts".
- Location: [docs/phases/PHASE-1-PROTOTYPE.md:L72](../docs/phases/PHASE-1-PROTOTYPE.md#L72), [docs/phases/PHASE-1-PROTOTYPE.md:L127](../docs/phases/PHASE-1-PROTOTYPE.md#L127)
- Evidence:
  - The formula `max(5 hours, 15 * cadence_minutes / 60 hours)` gives 7.5 h = **15 points** at 30-min cadence. The code does the same (`hierarchical.py:L496–L497`).
  - T1.2.1 says "Kepler 30-min cadence -> ~24 points/chunk", and PHASE-3 L175 says "chunk=24 pts".
  - At TESS 2-min cadence the chunks are 5 h long with quadratic fits. A 3–6 h transit fills most of a chunk, so a degree-2 IRLS fit can bend into it. The plan has no long-duration test.
- Fix: Make the plan and tests agree with the formula. Add a transit-duration sweep (T14 = 1–13 h) to the Layer 2 tests.

### 15-35 🟡 The per-point uncertainty formula is not the weighted-mean standard error and ignores overlap between windows
**Verification:** ✅ Verified for the math, with one piece of evidence refuted. Since w ≤ 1 gives Σw² ≤ Σw, σ̂·sqrt(Σw²)/Σw ≤ σ̂/sqrt(Σw), so the plan's formula does overstate the SE. However, the code no longer uses this formula. `hierarchical.py` L362–L382 replaced "the standard error of the weighted mean (w_var.sqrt() / w_sum.sqrt())" with the *predictive* upper-RMS scatter of the residuals, so the Phase-3 coverage figures cannot be attributed to the plan's formula. The finding is a stale-plan nit.
- Location: [docs/phases/PHASE-1-PROTOTYPE.md:L51](../docs/phases/PHASE-1-PROTOTYPE.md#L51)
- Evidence:
  - The doc gives `sqrt(sum(w * (x - trend)^2) / sum(w)) / sqrt(sum(w))`. For a weighted mean, SE = σ̂·sqrt(Σw²)/Σw, which equals σ̂/sqrt(Σw) only when w ∈ {0,1}. With bisquare weights (w ≤ 1), the plan's formula *overstates* the SE.
  - ~~The Phase-3 result agrees~~ *(Verifier: not attributable, because the implementation replaced this formula; see above.)* Raw 68 % CI coverage is **91.3 %** (target 68 %), while 99 % coverage is only 95.5 % (`PHASE-3-SUMMARY.md` L115–L117). The shipped uncertainty is too wide at the core and too narrow in the tails, which is a calibration problem of the implemented predictive σ (see 15-38).
  - Neighbouring per-point estimates share W−1 samples, so the per-point errors are strongly correlated, which matters for any in-transit sum.
- Fix: Use the Kish effective n, (Σw)²/Σw², and report the correlation length explicitly. The later `CorrelationStructure` class addresses the correlation (batch 03).

**Paper / referee relevance:** **R3.** 5-h Layer 2 chunks and a 0.65-d Layer 1 window are both comparable to common transit durations (15-34).

---

## `docs/phases/PHASE-2-GPU-KERNEL.md` — 388 lines — untracked (gitignored, `.gitignore:7`)

**Role:** The Phase-2 spec for porting H-UMI to CUDA/HIP. It covers a three-launch architecture, the Layer 1 kernel, a fused Layer 2+3 kernel, pipeline assembly, JIT loader integration, speed benchmarks and 9 gates.

**Walkthrough:**
- `L1–L11` Goal < 5 ms/star, 2–3 weeks.
- `L13–L65` **§2.1 Architecture.** Launch 1 is Layer 1 (one thread per point). Launch 2 is Layers 2+3 (one block per chunk). Launch 3 is Layer 1 on residuals. The file layout is `hierarchical_kernel.cu`, `build/hierarchical_kernel_hip.cpp` and `hierarchical_ext.cpp`, all present. Thread mapping: Layer 1 grid `(B, ceil(L/256))`; Layer 2+3 grid `(B, C)`, with "block 0 per star aggregates all chunk results". Tests T2.1.1–3, including VRAM < 500 MB for B=50 and shared memory ≤ 48 KB.
- `L67–L137` **§2.2 Layer 1 kernel.** Signature, edge windows, cooperative shared-memory loading, a fallback to the median below 10 points with `LARGE_UNCERTAINTY`. Tests T2.2.1–6, including < 2 ms for B=50, L=14,000. Implemented as `hierarchical_layer1_kernel` (`hierarchical_kernel.cu:L119`).
- `L139–L223` **§2.3 Layer 2+3 kernel.** A `hierarchical_layer23_kernel` with a cooperative IRLS in shared memory, thread-0 Cramer's rule for a 3×3 system (~50 FLOPs), a residual < −3σ transit flag, then `__syncthreads(); if (chunk == 0) { … read all chunk polynomial evaluations … blend … bias … }` (15-36). Tests T2.3.1–6.

  The implementation differs: it uses separate `layer2_fused_kernel` (`L350`) and `layer3a_fused_kernel` (`L663`) launches, with time centred and scaled in the kernel (`L411–L467`). No `hierarchical_layer23` symbol exists.
- `L225–L301` **§2.4 Assembly.** `hierarchical_detrend_gpu` pseudo-code with Numba-style `kernel[grid, block](…)` launches. `local_corr` and `scale_l1b` are never allocated. A memory table puts `time` at 4 bytes per point, about 23 MB for B=50. Tests T2.4.1–6.
- `L303–L339` **§2.5 JIT and loader.** `_get_hierarchical_kernel()`, present at `_kernel_loader.py:L242`. Exports and `--method hierarchical`. Tests T2.5.1–5, including T2.5.3 "CLI `--method hierarchical` produces output file with uncertainty column".
- `L341–L370` **§2.6 Speed benchmark** covering UMI, H-UMI and celerite on B = 1–100. Tests T2.6.1–6, including T2.6.4 "Hierarchical >100x faster than celerite on 10 stars".
- `L372–L388` Gates G1–G9.

**Issues:**

### 15-36 🟠 The Layer 2+3 kernel design has a cross-block race and omits the time normalisation that the 3×3 Cramer solve needs
**Verification:** ✅ Verified. PHASE-2 L158–L159 map a block to (star, chunk). L179 is `__syncthreads()`, and L182 is `if (chunk == 0) { // Read all chunk polynomial evaluations`, which is a grid-level dependency inside one launch. L151 has `const float* time` and L280 stores time as 4-byte floats, with nothing about centring. The built kernel has separate `layer2_fused_kernel` (L350) and `layer3a_fused_kernel` (L663) launches, and `t_center`/`t_half_span`/`t_norm` at L411–L467. The flaw exists only in the doc; the shipped code avoids it.
- Location: [docs/phases/PHASE-2-GPU-KERNEL.md:L179-L188](../docs/phases/PHASE-2-GPU-KERNEL.md#L179), [docs/phases/PHASE-2-GPU-KERNEL.md:L194-L202](../docs/phases/PHASE-2-GPU-KERNEL.md#L194), [docs/phases/PHASE-2-GPU-KERNEL.md:L280](../docs/phases/PHASE-2-GPU-KERNEL.md#L280)
- Evidence:
  - The design says "`__syncthreads();` … `// --- Phase 2: Global aggregation (block 0 per star only) --- if (chunk == 0) { // 6. Read all chunk polynomial evaluations`". `__syncthreads()` synchronises only the threads of one block. Block `(star, 0)` has no guarantee that blocks `(star, c>0)` have run, let alone written their results, within the same launch. A grid-wide dependency needs a separate launch or cooperative groups.
  - The Cramer's rule step with `X = [1, t, t^2]` on raw time is badly conditioned. BTJD ≈ 1400–3000, so t² ≈ 10⁶–10⁷ in float32. The memory table stores `time` as "4 bytes" (float32).
  - The implementation avoided both problems: separate `layer2_fused_kernel` and `layer3a_fused_kernel` launches, and `t_norm = (t − t_center)/t_half_span` at `hierarchical_kernel.cu:L411–L467`. The document was never corrected.
- Why it matters: As a design reference, the doc describes a kernel that would give racy, order-dependent results. Anyone re-deriving or porting it from the doc (for example a CUDA-only rewrite) would reintroduce the bug.
- Fix: Update §2.3 to the two-kernel design as built and state the time normalisation requirement. Otherwise, mark the doc superseded by the code and batch 03.

### 15-37 🟡 Pseudo-code that cannot run, and gates whose outcomes were never recorded (some fail)
**Verification:** ✅ Verified.
- L252, L257 and L264 use `kernel[grid, block](...)` launches.
- `local_corr`, `scale_l1b` and `unc_final` are not allocated in the L244–L249 block. The memory table at L288–L289 lists `local_corr` and `unc_final`, but not `scale_l1b`.
- `detrend_method` makes `--method hierarchical` raise TypeError (01-23).
- `hier` runs at 19.4 ms against cel_clipped 5.8 and cel_ideal 2.2 ms, but the summary's caveat applies: the ideal variant needs a BLS pass first.
- H-UMI takes 7.18 ms/star (summary L85).
- Location: [docs/phases/PHASE-2-GPU-KERNEL.md:L252-L266](../docs/phases/PHASE-2-GPU-KERNEL.md#L252), [docs/phases/PHASE-2-GPU-KERNEL.md:L337](../docs/phases/PHASE-2-GPU-KERNEL.md#L337), [docs/phases/PHASE-2-GPU-KERNEL.md:L368](../docs/phases/PHASE-2-GPU-KERNEL.md#L368), [docs/phases/PHASE-2-GPU-KERNEL.md:L383](../docs/phases/PHASE-2-GPU-KERNEL.md#L383)
- Evidence:
  - The pseudo-code uses `hierarchical_layer1_kernel[grid1, block1](...)`, a Numba syntax that does not apply to torch C++ extensions. `local_corr`, `scale_l1b` and `unc_final` are used but never allocated.
  - T2.5.3 and G6 require the CLI `--method hierarchical` to work. It always raises TypeError (01-23).
  - T2.6.4 requires ">100x faster than celerite". `celerite_comparison.json` measures `hier` at 19.4 ms per call against celerite at 2.2–43.1 ms, so H-UMI is *slower* than two of the three celerite variants.
  - T2.6.1 requires "<5ms per star". §3.4 of the summary reports 7.18 ms.
- Fix: Record the gate outcomes (pass or fail, with links), or state that Phase 2 did not pass G6 or T2.6.x.

---

## `docs/phases/PHASE-3-VALIDATION.md` — 339 lines — untracked (gitignored, `.gitignore:7`)

**Role:** The Phase-3 validation protocol for H-UMI: injection–recovery (with BLS recovery rate), known planets, a variable-star stress test, multi-mission runs, uncertainty calibration, per-star bias, a comparison table and 10 exit gates. Its outcomes are reported in `results/hierarchical/PHASE-3-SUMMARY.md` (batch 16).

**Walkthrough:**
- `L1–L11` Goal, 1–2 weeks.
- `L13–L63` **§3.1 Injection–recovery.**
  - 1000 TESS stars "random sample from TOI catalog field"; 6 depths from 0.05 % to 5 %; durations 2–6 h; "Mandel & Agol (2002) limb-darkened"; 1–3 epochs; UMI, H-UMI and celerite (100-star subset).
  - Metrics: median error, MAD, **recovery_rate = BLS > 3σ**, and bias.
  - Tests T3.1.1–6. The summary §3.1 used **100** stars, not 1000, and reports no BLS recovery rate.
- `L65–L107` **§3.2 Known planets.** "TESS: TOI catalog confirmed planets (~400 stars), Kepler … (~400 stars), Total: 802+". BLS period recovery, binned by depth, variability, mission and size. Tests T3.2.1–6, including "No false positive inflation".
- `L109–L162` **§3.3 Variable stars.** 50 EBs, 20 RR Lyrae, 50 McQuillan rotators and 20 LPVs, with EB, RR Lyrae, rotation and LPV metrics. Tests T3.3.1–5, including T3.3.3 "residual variability RMS reduced by >30% vs UMI".
- `L164–L192` **§3.4 Multi-mission** parameters. TESS W=361, chunk 150 pts, degree 2, overlap 10. Kepler and K2 W=25, "chunk=24 pts", degree 1, overlap 5. Tests T3.4.1–6.
- `L194–L252` **§3.5 Calibration.** Coverage at 68, 95 and 99 %, and a `calibration_test()` sketch that calls an undefined `find_factor` and compares the estimate with a "true_trend" that exists only for injections. Tests T3.5.1–8: 68 % in [63, 73], 95 % in [92, 98], 99 % in [97, 100], factor < 2, and all three passing after calibration.
- `L254–L289` **§3.6 Bias.** 500 stars, 0.1 % injections. "UMI: bias = -451 ppm (fixed), IQR = 1186 ppm (from UMI paper)". Tests T3.6.1–5.
- `L291–L320` **§3.7 Comparison table** template. UMI "3.4 ms/star" and "294 stars/sec"; celerite "~300,000 ms/star", "~0.003 stars/sec". Tests T3.7.1–3.
- `L322–L339` **Exit gates G1–G10.** G1: all T3 pass. G4: > 30 % residual-variability improvement. G9: "No regressions". G10: "`python benchmarks/run_hierarchical_validation.py`".

**Issues:**

### 15-38 🟠 The exit gates were later relaxed or dropped, and several tests fail against the reported numbers, yet the summary claims "7/7 gates passing"
**Verification:** ✅ Verified.
- PHASE-3 L328–L337 define G1–G10. `PHASE-3-SUMMARY.md` L318–L326 list G2–G8 and "Total: 7/7".
- L320 has G4 "+25.5% avg", which is a depth-error average from T3.3.5 (L69), not residual RMS.
- Coverage (L115–L117): 68 % → 91.3/92.0 and 99 % → 95.5/96.1, which fails T3.5.1/3/5 (L245–L249).
- L71 admits the quiet-star regression. `benchmarks/run_hierarchical_validation.py` is absent.
- §3.1 used 100 stars (L17), and `bls|recovery rate` finds no computed BLS recovery rate in the summary.
- Location: [docs/phases/PHASE-3-VALIDATION.md:L324-L337](../docs/phases/PHASE-3-VALIDATION.md#L324), [docs/phases/PHASE-3-VALIDATION.md:L245-L249](../docs/phases/PHASE-3-VALIDATION.md#L245), [docs/phases/PHASE-3-VALIDATION.md:L160](../docs/phases/PHASE-3-VALIDATION.md#L160), [docs/phases/PHASE-3-VALIDATION.md:L44](../docs/phases/PHASE-3-VALIDATION.md#L44)
- Evidence:
  - The plan defines 10 gates. `results/hierarchical/PHASE-3-SUMMARY.md` "Phase 3 Exit Criteria Status" lists G2–G8 only and says "Total: 7/7 gates passing". Of the dropped gates:
    - **G1** ("All T3.x.x tests pass") is missing.
    - **G9** ("does not perform WORSE than UMI on any major metric") is missing, although the summary itself notes "at 0.2-1.0% depths, hier regresses" on quiet stars (2.3 → 2.9, 0.9 → 1.1, 0.5 → 0.6 %).
    - **G10** is missing, and `benchmarks/run_hierarchical_validation.py` does not exist (only `benchmarks/hierarchical/run_all.py`).
  - **G4** changed from ">30% improvement in residual variability" (T3.3.3) to "Variable stars: hier improves over UMI — PASS (+25.5% avg)". That figure measures depth error, not residual RMS, and is below 30 %.
  - T3.5.1 requires 68 % coverage in [63, 73] %; the summary reports 91.3 % raw and 92.0 % after calibration. **Fail.**
  - T3.5.3 requires 99 % coverage in [97, 100] %; the summary reports 95.5 % and 96.1 %. **Fail.**
  - T3.5.5 ("all three CI levels pass simultaneously"): **Fail.**
  - The BLS `recovery_rate` metric (L44) and tests T3.1.2 and T3.2.6 (false positives) were never computed. The summary uses depth error and "wins" only.
- Why it matters: Pre-registered acceptance criteria were weakened after the results came in. If any H-UMI paper cites "validated against a pre-defined protocol", this is the first thing a referee will find. The user has decided H-UMI goes in a separate paper, so this matters there.
- Fix: Publish the plan-versus-outcome table honestly, with every T and G item marked pass, fail or not run, or revise the plan with a dated changelog explaining each change. Do not call Phase 3 passed.

### 15-39 🟠 Wrong or unsourced baseline facts in the protocol: planet counts, "UMI paper" IQR, speed and celerite cost
**Verification:** ✅ Verified. PHASE-3 L75–L77 give ~400/~400, against 81 + 721 in `known_planet_recovery_all.json` and 82 + 867 in summary L33. `1186` appears only in `benchmarks/hierarchical/bias_correction.py:L241` and PHASE-3 (L278, L286, L309), and not in `preprint.tex`. Summary L130 gives UMI −182/182/271 ppm. PHASE-3 L302–L303 give 3.4 ms/294 per second and ~300,000 ms/~0.003 per second. L175 says chunk=24.
- Location: [docs/phases/PHASE-3-VALIDATION.md:L75-L77](../docs/phases/PHASE-3-VALIDATION.md#L75), [docs/phases/PHASE-3-VALIDATION.md:L278](../docs/phases/PHASE-3-VALIDATION.md#L278), [docs/phases/PHASE-3-VALIDATION.md:L302-L303](../docs/phases/PHASE-3-VALIDATION.md#L302), [docs/phases/PHASE-3-VALIDATION.md:L175](../docs/phases/PHASE-3-VALIDATION.md#L175)
- Evidence:
  - "TESS: … (~400 stars), Kepler: … (~400 stars), Total: 802+". The UMI set is 81 TESS plus 721 Kepler (`known_planet_recovery_all.json`). The H-UMI run used 82 TESS plus 867 Kepler (summary §3.2).
  - "UMI: bias = -451 ppm (fixed), IQR = 1186 ppm (from UMI paper)". No "1186" or IQR appears in `preprint.tex`. The only source is a hard-coded print in `benchmarks/hierarchical/bias_correction.py:L241` ("Reference (UMI paper): bias=-451 ppm, IQR=1186 ppm"). The summary's own measurement is UMI −182 ppm with IQR 271 ppm.
  - The comparison template gives UMI "3.4 ms/star" and "294 stars/sec". 294 = 1000/3.4 is detrend-only; the documented end-to-end rate is 154 stars/s.
  - It gives celerite "~300,000 ms/star". The measured values are 2.2–43 ms (15-25).
  - Kepler "chunk=24 pts": the formula and code give 15 (15-34).
- Fix: Replace every "from UMI paper" number with a measured value from the same experiment, and fix the counts.

**Improvements:** For the H-UMI paper, add magnitude-stratified samples (R2/R7) and a proper detection threshold. BLS "> 3σ" is far below the SDE ≥ 7 or MES ≥ 7.1 used elsewhere in the repo. Replace "true_trend" coverage on real stars with injection-only coverage, as the summary actually did (out-of-transit points of injected stars).

**Paper / referee relevance:** This file concerns H-UMI, which is out of scope for the UMI-only revision by the user's decision. Its unexecuted BLS-recovery and false-positive tests (T3.1.2, T3.2.6) are the same kind of evidence R1, R2 and R17 ask for on UMI.

---

## `docs/phases/PHASE-4-PAPER.md` — 282 lines — untracked (gitignored, `.gitignore:7`)

**Role:** The plan for the H-UMI paper: title, journal, outline, figures, writing rules, reproducibility package and submission checklist.

**Walkthrough:**
- `L1–L9` Goal, 1–2 weeks, depends on Phase 3.
- `L11–L111` **§4.1 Structure.** Title "Hierarchical Multi-Scale Asymmetric Detrending for Photometric Time Series". Target "Astronomy and Computing (primary) or The Astronomical Journal (AJ)". A ~250-word abstract promising "GP-like accuracy with uncertainty at UMI-like speed". Introduction; Method §3.1–3.7 (including a "Factored correlation structure"); Results §4.1–4.6; Discussion (PLATO); Conclusion; appendix. Tests T4.1.1–3.
- `L113–L180` **§4.2 Figures.** Eight figures: architecture, method illustration, injection, known planets, variable stars, calibration reliability diagram, bias versus amplitude, speed. Tests T4.2.1–5 (consistent colours, labels, 300 DPI). There is no font-size criterion.
- `L182–L213` **§4.3 Writing.** Claim-to-test map, "All numbers from Phase 3 results (never estimated/projected)", "Be honest about limitations: this is NOT a GP". Tests T4.3.1–4.
- `L215–L249` **§4.4 Reproducibility package.** `benchmarks/run_hierarchical_validation.py`, `injection_recovery.py`, `known_planet_recovery.py`, `variable_star_test.py`, `uncertainty_calibration.py`, `bias_correction_test.py`; `results/injection_recovery.json` and similar. Tests T4.4.1–5.
- `L251–L265` **§4.5 Submission checklist.** T4.5.1 "All co-author approvals obtained" through T4.5.9 acknowledgments.
- `L267–L282` Exit gates G1–G8.

**Issues:**

### 15-40 🟡 The reproducibility layout and checklist do not match the repo or the project's situation
**Verification:** ✅ Verified.
- PHASE-4 L228 (`run_hierarchical_validation.py`), L233 (`bias_correction_test.py`) and L237 (`results/injection_recovery.json`) do not exist.
- Four of the planned script names do exist under `benchmarks/hierarchical/`: `injection_recovery.py`, `known_planet_recovery.py`, `variable_star_test.py` and `uncertainty_calibration.py`. The layout is misplaced rather than wholly missing.
- T4.5.1 is at L257, T4.2.1–5 at L176–L180 have no font-size item, and the abstract claim is at L27.
- Location: [docs/phases/PHASE-4-PAPER.md:L221-L241](../docs/phases/PHASE-4-PAPER.md#L221), [docs/phases/PHASE-4-PAPER.md:L257](../docs/phases/PHASE-4-PAPER.md#L257), [docs/phases/PHASE-4-PAPER.md:L174-L180](../docs/phases/PHASE-4-PAPER.md#L174), [docs/phases/PHASE-4-PAPER.md:L26](../docs/phases/PHASE-4-PAPER.md#L26)
- Evidence:
  - The planned `benchmarks/run_hierarchical_validation.py`, `bias_correction_test.py` and `results/injection_recovery.json` do not exist. The actual files are `benchmarks/hierarchical/run_all.py`, `benchmarks/hierarchical/bias_correction.py` and `results/hierarchical/*.json`, and all are untracked.
  - "All co-author approvals obtained" does not fit a single-author paper.
  - The figure tests have no minimum font size, which is exactly what R16 flags for the UMI paper.
  - The planned abstract claim "GP-like accuracy … at UMI-like speed" is written before any result. The repo's celerite run shows H-UMI slower than two of the three celerite variants (15-37).
- Fix: Update the file map to the real paths and put them under git. Add "figure text ≥ 8 pt at final column width". Draft the abstract only from Phase 3 numbers, as §4.3 itself requires.

**Paper / referee relevance:** **R16.** Add a font-size requirement to both papers' figure checklists. The §4.3 rule "every claim maps to a saved result" is the discipline the UMI revision needs (08).

---

## Cross-file observations

- **One claim, many copies, all drifting apart.** The same headline facts are restated in the README, ALGORITHM, API, QUICKSTART, TODO, PROMOTION, the phase plans, the paper and the code comments, and they already disagree:
  - Speed baseline: 65 min against 78 min.
  - Fallback slowdown: 6× against 20×.
  - Noise at T≈12: 500 ppm against 1000 ppm, with no timescale anywhere.
  - wotan citations: ~300 against ~400.
  - Kepler bias: −122 against −247 ppm.
  - Kepler α: recommended 3.0, used 2.0.
  - Pipeline default α: 2.0 in the docs, 1.5 in `pipeline.py`.

  Keep **one** machine-generated numbers file, for example `results/headline.json` written by the scripts, and have the README and paper tables generated from it. Deleting duplicated prose (QUICKSTART into the README, the API tables from argparse) removes most of the drift.
- **The public docs never mention H-UMI, and the H-UMI docs are not public.** `torchflat/__init__.py` exports `hierarchical_detrend` (and importing the package now requires the untracked `hierarchical.py`, 01-2). The CLI offers `--method hierarchical`, which crashes (01-23). All H-UMI planning lives under the gitignored `docs/`. Before any release, either document H-UMI as experimental in the README and API, or keep it out of `__init__` and the CLI.
- **The planning documents are gitignored.** `.gitignore:7–9` excludes `docs/`, `TODO.md` and `TORCHFLAT-DESIGN*.md`. The H-UMI protocol, its gates and the changes to them (15-38), the R8 deferral, and the α rationale therefore have no history. The same applies to `overleaf/` and `paper/` (08). For a paper under revision, the decision record should be versioned. Remove `docs/` from `.gitignore`, and delete `TORCHFLAT-DESIGN (1).md`.
- **Reproducibility hazards the docs point readers into:**
  - The S6 FITS source (`C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6`) is gone, and README/QUICKSTART give no MAST product or sector list.
  - The README's reproduction commands point to deleted or mis-sized scripts (15-8).
  - The speedup is computed against a hard-coded Celix constant (15-11).
  - `asymmetry_10k_stars.json` (the source of the α table and `UMI_BIAS_PPM`) has no producer script (07).
  - The phase plans cite a `run_hierarchical_validation.py` that never existed.
- **Invented or unsourced numbers attributed to "the paper" or to results:**
  - ALGORITHM's α table at α ≠ 2 (15-21).
  - "−122 ppm on Kepler" (15-22).
  - PHASE-1's "from the UMI paper" bias-versus-amplitude table (15-33).
  - PHASE-3's "IQR = 1186 ppm (from UMI paper)" (15-39).
  - PROMOTION's "Bootstrap CIs confirm significance" (15-30).

  These should be purged before anything is shared with the referee or the public.
- **Unused and missing dependencies.**
  - `wotan` is a `test` extra, but no test imports it. The design's Tier 1 wotan-equivalence tests were never written.
  - astropy and matplotlib are needed by the CLI and the Quickstart but are not declared (01-32).
- **The test status the docs claim is not the test status that exists.** README and TODO say "135/135 tests passing". The working tree has 229 tests with 5 H-UMI failures and 131 ruff findings in CI scope, so CI would fail if pushed.

## Paper / referee cross-reference (this batch)

| Referee | What these docs say or show | Items |
|---|---|---|
| R1/R2 | README and PROMOTION claim realized "recovery" gains, but the repo's TLS run ranks UMI below biweight (254 against 276 of 949). The design's unexecuted Tier 3 is the ready-made detection protocol. | 15-1, 15-16, 15-30 |
| R3 | 1–8 h transits against "fails > 5 h" against `--window-length 1.5` (fallback path). 5-h H-UMI chunks. | 15-10, 15-24, 15-34 |
| R4 | Flares called "fast outliers". | 15-24 |
| R6/R7/R11/R18 | Bare "~1000 ppm", "~500 ppm", "~100 ppm" with no timescale or magnitude. No stratification anywhere. | 15-9, 15-17, 15-23 |
| R9/R17 | "Constant −451 ppm", `--bias-correct` with one TESS number. Null-SDE data exist (batch 09). | 15-9, 15-13, 15-22 |
| R10 | Products: SPOC 2-min `PDCSAP_FLUX`/`SAP_FLUX`, `QUALITY & 3455`; Kepler/K2 `PDCSAP_FLUX`, `SAP_QUALITY & 8191` (not applied); Kepler "Q2" is SC. | 15-6, 15-26, 15-28 |
| R13/R15 | Depth-to-size labels with no stellar radius ("0.05 % Earth-size", "0.5 % Neptunes"). | 15-3, 15-30 |
| R16 | No font-size criterion in any figure checklist. | 15-40 |

## Verification summary

This was an adversarial verification pass on 2026-09-22. For every issue I re-opened the cited lines in the docs, code, result JSONs, the HEAD-tracked result files deleted in the working tree, git history, the installed wotan 1.10 source and `overleaf/v2/preprint.tex`. I ran only read-only commands and CPU one-liners: the astropy column-length error, big-endian `torch.tensor`, `detect_gaps` with a NaN time value, and recomputing the win, tie, depth and grid statistics.

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 15-1 | 🔴 High | ✅ Verified | Recomputed 425/160/179/38 wins, 14 ties (8 to UMI); TLS detected biweight 276, UMI 254. Caveat: the TLS harness gives UMI zero segment IDs (09). |
| 15-2 | 🔴 High | ✅ Verified | FITS `Table` length mismatch reproduced; TESS mask used for Kepler; CUDA→CPU fallback crash. |
| 15-3 | 🟠 Medium | ✅ Verified | Implied radii 2.4/3.4/6.0/7.7/10.9 R⊕ for R★ = R⊙. |
| 15-4 | 🟠 Medium | ✅ Verified | 51 % of 949 planet depths are < 500 ppm; UMI loses all six 1 %/5 % multi-sector cells. |
| 15-5 | 🟠 Medium | ✅ Verified | No CI in any result or in v2. **Correction:** `results/README.md:L15` lists 8 downloaded sectors, and the known-planet loader globs all of them, so "8 sectors" has partial grounding. |
| 15-6 | 🟠 Medium | ✅ Verified | 2k≠10k; K2 cherry-picked; README≠paper; Q2 is `_slc` (956 unique KICs in the first 1,000 files). |
| 15-7 | 🟠 Medium | ✅ Verified | `pipeline.py` L42/L44 defaults are 10 iterations and α=1.5; no `cval`. |
| 15-8 | 🟠 Medium | ✅ Verified | Scripts write 500-star files, not `_2k`/10k. **Correction:** the README has listed `validate_known_planets.py` since f46d977; 70cc0e7 only deleted the script. |
| 15-9 | 🟠 Medium | ✅ Verified | −340/−1473/−7240 ppm by class; `--bias-correct` subtracts one constant. |
| 15-10 | 🟠 Medium | ✅ Verified | W = 1081 > 512 forces the fallback; the 1.5 d window is untested. **Correction:** the HEAD-tracked `injection_grid.json` does contain a wotan duration grid, which shows both methods fail at 8 h. |
| 15-11 | 🟠 Medium | ✅ Verified | Hard-coded 78 minutes; the repo's own detrend-only figure is 11× vs 12 workers. |
| 15-12 | 🟡 Low | ✅ Verified | Stale counts, env note, lazy JIT, 20×/6×, versions. "Zero global memory traffic" is defensible (local ≠ global address space). |
| 15-13 | 🟠 Medium | ✅ Verified | Header v0.9.1; 135 tests; 131 ruff findings in CI scope; R8 data exist; label collision. |
| 15-14 | 🟠 Medium | ✅ Verified | 0 FloatBarrier and 0 CIs in v2; ALGORITHM lacks W//3; celerite takes 2–43 ms. |
| 15-15 | 🟠 Medium | ✅ Verified | No banner; v0.5.0 vs v0.1.1; missing modules. **Correction:** `estimate_peak_vram` exists (`batching.py` L192). |
| 15-16 | 🟠 Medium | ✅ Verified | The Tier-3 detection tests were never written. The criteria targeted a biweight port, so "release gate" is partly anachronistic. |
| 15-17 | 🟡 Low | ✅ Verified | (severity adjusted: was Medium) Superseded private doc. **Correction:** paper L217 does say "per-cadence". |
| 15-18 | 🟡 Low | ✅ Verified | wotan computes the MAD once (L20–L21, loop at L33); the design's own §4.2 agrees with wotan. |
| 15-19 | 🟡 Low | ✅ Verified | Track B has no detrender; 570 extra tapered points ≈ 19 h. |
| 15-20 | 🟡 Low | ✅ Verified | Dead L704; 65/78 minutes; 300/400 citations; venue. |
| 15-21 | 🔴 High | ✅ Verified | Table values at α≠2 found nowhere in the repo or its history (the HEAD `asymmetry_validation.json` was checked too); plateau false; bias ratios ×1.52 and ×1.30. |
| 15-22 | 🔴 High | ✅ Verified | Efficiency ≈0.43, not 95 %; no Kepler −122 source. The breakdown sub-point is weak ("matches or exceeds"), and the cited analysis uses α=1.5. |
| 15-23 | 🟠 Medium | ✅ Verified | u = 0.297/0.593 gives w = 0.83/0.42; |u_eff| = 2 gives w = 0; Kepler argument sound. |
| 15-24 | 🟠 Medium | ✅ Verified | 1–8 h scope against grid failures at 5–8 h (depths ≤ 0.5 % at 5 h). The flare effect is unmeasured. |
| 15-25 | 🟠 Medium | ✅ Verified | celerite 2.2–43 ms/call against "1–10 min"; 4.2/s is the whole pipeline. The ideal variant needs BLS first. |
| 15-26 | 🟠 Medium | ✅ Verified | Ignored `cval`/`cutoff_days`, bitmask, `preprocess_sector` TypeError. **Corrections:** only `cval` is reported; an explicit `--device cpu` works. |
| 15-27 | 🟡 Low | ✅ Verified | 6× against 20×; scale vs MAD units; missing `--col-*`. |
| 15-28 | 🔴 High | ✅ Verified | Big-endian ValueError reproduced on torch 2.4.1; CPU/CUDA mix; NaN cadence reproduced. |
| 15-29 | 🟠 Medium | ✅ Verified | fast-math, NaN handling differs; α=1 variable-star bias −41 ppm; astropy not listed. |
| 15-30 | 🟠 Medium | ✅ Verified | Drafts repeat CI, "recovers", 69×, 71 % and size-label claims. |
| 15-31 | 🟡 Low | ✅ Verified | Unsourced in the file (external fact not checked). |
| 15-32 | 🟡 Low | ✅ Verified | 127 items (30/32/39/26), 0 checked; 7.18 ms; UMI −182 ppm. |
| 15-33 | 🟠 Medium | ✅ Verified | Numbers are not in any paper version; v2 asserts only an amplitude-indexed LUT qualitatively. |
| 15-34 | 🟡 Low | ✅ Verified | The code gives Kepler chunks of 15 points; the plan says 24. |
| 15-35 | 🟡 Low | ✅ Verified | Math correct. **Evidence refuted:** the implementation replaced this SE with a predictive upper-RMS (hierarchical.py L362–L382), so the 91.3 % coverage cannot be attributed to it. |
| 15-36 | 🟠 Medium | ✅ Verified | Cross-block dependency after `__syncthreads`; raw float32 time. Doc only; the code is fixed. |
| 15-37 | 🟡 Low | ✅ Verified | Numba-style launches; unallocated buffers; T2.5.3, T2.6.1 and T2.6.4 fail. |
| 15-38 | 🟠 Medium | ✅ Verified | 10 gates reduced to "7/7"; G4 reworded; T3.5.1/3/5 fail; no BLS rate. |
| 15-39 | 🟠 Medium | ✅ Verified | ~400/~400; IQR 1186 comes only from a script print; 294/s; ~300,000 ms; chunk=24. |
| 15-40 | 🟡 Low | ✅ Verified | Planned paths missing (four exist under `benchmarks/hierarchical/`); co-author item; no font-size criterion. |

**Counts:** 40 issues. 40 verified (9 with factual corrections: 15-5, 15-8, 15-10, 15-15, 15-17, 15-22, 15-26, 15-35 and 15-12's nuance), 0 refuted, 0 unclear. One severity was adjusted: 15-17 went from Medium to Low. Final severities: 🔴 5 (15-1, 15-2, 15-21, 15-22, 15-28), 🟠 23, 🟡 12.

**Walkthrough spot-check corrections made in place:**
1. README L22–L37: `method_comparison_1k.json` does exist and *disagrees* with the README table.
2. Design §5.7: `estimate_peak_vram` is implemented.
3. Batch summary: the `--device cpu` wording.

Other spot-checks passed:
- README: arithmetic, key names, pyproject deps, citation title at v2 L21.
- TODO: `_auto_detect_*` at L39/L66, setup scripts present, `known_planet_summary.md` L29.
- Design: `MIN_POINTS`, `GAP_THRESHOLD`, `MIN_SEGMENT_LENGTH`, window scales, clamp, 1.4826, and the 169 MB/70-star figures.
- ALGORITHM: weight examples, 23 %/61 %, −2/−41 ppm.
- API: flag defaults, output-dir rules, `UMI_BIAS_PPM`.
- QUICKSTART: `_get_umi_kernel` at L114.
- PHASE-1/2: `hierarchical.py` L223/L494/L1676, `hierarchical_kernel.cu` L119/L350/L663.

**Coverage:** all 12 assigned files have their own section, with a walkthrough covering every top-level section. Nothing was missing.

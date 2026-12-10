# 10 — Stress / robustness / CBV / multi-sector / crowding benchmarks

> Scope: line-by-line audit of `benchmarks/tier1_improvements.py`, `benchmarks/tier1_stress_tests.py`, `benchmarks/tier2_robustness.py`, `benchmarks/tier3_cbv_kepler.py`, `benchmarks/tier3_core_variants.py`, `benchmarks/tier5_cbv_validation.py`, `benchmarks/multi_sector_tess.py`, `benchmarks/crowded_field_blending.py`, `benchmarks/crowdsap_kepler_validation.py`, plus the structure and summary numbers of their outputs in `benchmarks/results/` (`tier1_*.json`, `tier2_*.json`, `tier3_*.json`, `tier5_cbv.json`, `multi_sector_tess.json`, `crowded_field_blending.json`, `crowdsap_kepler.json`; `tier4a/4b` are listed for completeness only because another batch owns their scripts). All nine scripts and all result files are **untracked** in git. I checked the callees `torchflat/umi.py`, `torchflat/hierarchical.py` (signature L1676–1697), `torchflat/cbv.py`, `torchflat/gaps.py` and the astropy/wotan sources in `.venv312`. Nothing was run except read-only JSON/FITS-header inspection. Audit date 2026-09-22. Severity legend: 🔴 High = wrong results / crash / data loss / invalid science claim; 🟠 Medium = latent bug, fragile, misleading, reproducibility hazard; 🟡 Low = dead code, style, nit.

## Batch summary

- These nine scripts are the April-2026 "tiered" H-UMI evaluation. Tier 1 covers wrapper improvements and injected stress scenarios, Tier 2 covers flares and cosmic rays, Tiers 3/5 cover CBV cotrending and cascade variants, and the rest cover multi-sector TESS stitching, synthetic blending and real-data CROWDSAP stratification. Their outputs feed the headline claims in `docs/HUMI-NEW-FINDINGS.md` (§3, §4, §5.2, §8, items 5–13 of the summary list).
- **Every Kepler "Q15" label is wrong.** `Q15_DATE = "2013131215648"` is **Kepler Quarter 17**. The FITS header says `QUARTER = 17`, the data span 31.8 d (BKJD 1559.2–1591.0), and the quarter was cut short by the reaction-wheel failure. As a result, 37/100 planets in the Tier-1/3/5 cohort have P > 16 d and **none** of them is TLS-detected by any variant. The "13.5 d = 93 d/7 quarterly systematic" story that motivates variants G/`kepler_prefit` assumes a 93-d quarter that is not in the data (10-2, 10-4).
- **🔴 Injected transit duration ≠ measurement window** in `tier1_stress_tests.py`, `tier2_robustness.py` and `multi_sector_tess.py`. Their `inject_transit` ignores `duration_h`: a/R★ = max(5, 15(P/3)^{2/3}) implies ρ★ ≈ 5 ρ☉, so the injected T14 is 1.61 h at P = 3 d (0.70 h at b = 0.95; ≈0.93 h at e = 0.5) and 3.0–4.1 h at P = 20–50 d. The in-transit window, however, is 3–5 h. The "median depth error" values of 48–94% (all methods) and the non-monotonic MES versus period (P = 5 d MES 8.8 < P = 10 d MES 25) are window-fill artefacts, not detrender behaviour. `crowded_field_blending.py` computes T14 correctly (1.94 h) and is the pattern to copy (10-10, 10-17, 10-31). After verification, 10-31 is 🟠: in multi-sector, re-scoring against the model-based observable gives H-UMI 14.8% vs biweight 42.3% at P = 50 d (≈2.9×, not 4×), so the ordering survives.
- **🔴 LombScargle coefficient order bug** in Tier-1 variant A. astropy returns `[offset, sin, cos]` but the script unpacks `(offset, cos, sin)`, so A/AG/ABG subtract a phase-mirrored sinusoid whenever LS power ≥ 0.05 (it changed MES for 25/89 planets). The "A is a no-op" conclusion in docs §8.1 does not hold (10-1).
- **🔴 Data-loss hazard:** the TESS inputs for sectors 6–12 (`C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_N`) no longer exist; that folder now holds only sector-1 files. Re-running tier1 (TESS scenarios), tier2, multi_sector or crowded_field silently produces `n_stars = 0` JSONs that overwrite the only, untracked copies of the results. `tier3_core_variants.py` has the same problem because the `n_harmonics`/`kepler_prefit` kwargs were removed from `hierarchical_detrend` (10-12, 10-26).
- **Unequal comparison settings, cross-file.** H-UMI runs at its default 0.65-d window and cval 3.0, while UMI, biweight and welsch run at 0.5 d (UMI cval 5). All UMI/H-UMI calls pass `segment_id = zeros`, so their index windows straddle orbit, downlink and sector gaps, while wotan splits at gaps > 0.25 d (10-13, 10-14).
- **Flares (R4) and cosmic rays: UMI is the *least* robust method here.** Its asymmetry penalises downward residuals and its upper-RMS scale is inflated by upward events. Median MES drops: 200 spikes UMI −14% vs biweight −3%, welsch −5%, H-UMI −5%; 50 flares UMI −30% vs biweight −20%. Detection rates are flat for all methods. The docstring and docs claim that "symmetric biweight gets its trend pulled up by flares" is not supported (biweight 78.5% → 78.5%) (10-18).
- **The only blind detection test in this batch favours biweight.** In the TLS (SDE ≥ 7, 1% period match) run on 199 real Q17 planets (`tier3_cbv_kepler.json`, raw), the detection counts are biweight 39, welsch 36, UMI 35, H-UMI 30. The known-ephemeris box "MES" gives the reverse ranking (H-UMI 64, UMI 58, biweight 47, welsch 44). This is directly relevant to R1/R2: "MES at known period" is not a detection experiment.
- **CBV experiments (Tiers 3 and 5) are negative and methodologically weak.** They cotrend PDCSAP (already PDC-cotrended). They use unscreened trainers with no variance normalisation. The coarse "de-drift" median filter window (2000 cadences = 40.8 d) is longer than the 31.8-d quarter. The OLS fit has no transit masking. Tier 5 also has a TLS-result key collision for multi-planet hosts (10-22…10-29).
- **Crowding claims.** The synthetic test measures bias against rp²/(1+c) instead of the limb-darkened observable (≈1.12 rp² median over T14). Correcting the reference actually favours H-UMI at low c, and the c = 3 2.3× ratio survives, so the problem is the absolute bias numbers, not the ranking. The real-data CROWDSAP test stratifies PDCSAP, which is already crowding-corrected. Its H-UMI/biweight depth-error ratio is 1.8× in the uncrowded HIGH bin (n = 342) and 2.3× in MED (n = 28), with n = 6 in LOW. The docs statement "synthetic prediction confirmed on real data" is therefore unsupported (10-34, 10-37).
- **Cohort hygiene.** The "100 planets" are 61 host stars (39 are siblings in multi-planet systems, and TLS reports only the top peak). Cohorts are "first N files by sorted name", with no magnitude stratification (R2/R7). Detection-rate differences of 1–6 points on n = 100–200 are inside binomial noise (σ ≈ 3–5 points) and no paired test is used.

---

## `benchmarks/tier1_improvements.py` — 560 lines — untracked

**Role:** Tests six H-UMI "wrapper" variants on the first 100 confirmed-KOI rows that have a local Kepler "Q15" (actually Q17) file: baseline, LS multi-harmonic post-subtraction (A), transit-aware iterative masking (B), fixed-period "quarterly" pre-fit (G), and the combinations AG and ABG. Each variant is scored by known-ephemeris box MES and blind TLS. Output: `results/tier1_improvements.json`.

**Walkthrough:**
- `L1–20` Module docstring: variant list, output path, run with `<celix-python>`, i.e. the external Celix venv (the repo `.venv312` has CPU-only torch per docs §6.3).
- `L21–50` Imports and constants. `warnings.filterwarnings("ignore")` is global (L38). `NUMEXPR_MAX_THREADS=2` (L39). `KEPLER_DIR` is hard-coded to `D:/TorchFlat/data/kepler` (L41). `RESULTS_DIR` is created at import (L42–43). `Q15_DATE = "2013131215648"` is really Q17 (L44). `METHOD_VARIANTS` (L46–47). `MES_THRESHOLD = 7.1` (L48). `TESS_BJD_OFFSET` is unused (L49).
- `L55–63` `_get_device()` lazily caches `cuda` if available, else `cpu`.
- `L66–79` `humi_detrend(t, f, valid_mask=None)`: builds `[1, L]` tensors (flux float32, time float64, valid bool, segment int32 **zeros**) and calls `hierarchical_detrend(..., cadence_minutes=29.4)` with library defaults (window 0.65 d, cval 3.0, asymmetry 2.0). It returns a numpy detrended array, NaN wherever `valid_mask` is False (hierarchical.py L1353–1356 via `layer1_informed`).
- `L85–123` `lombscargle_top_peaks(t, f, n_peaks=3, period_min=0.5, period_max=30.0, sep_frac=0.05)`: drops non-finite points and subtracts the median; needs ≥ 50 points. It evaluates a linear grid of 4000 frequencies from 1/30 to 2 d⁻¹ (Δf ≈ 4.9×10⁻⁴ d⁻¹, about 64× oversampling of 1/31.8 d = 0.0315 d⁻¹; *verification: corrected from "22×"*) with astropy `LombScargle(normalization="standard")`. Peaks are taken in descending power, rejecting ones within 5% in period of an accepted peak. Each accepted peak stores `(period, power, ls.model_parameters(1/p))`.
- `L126–131` `subtract_sinusoid(t, f, period, coef)`: the docstring states `coef = (offset, cos_amp, sin_amp)` and the model is built as `offset + cos_amp·cos + sin_amp·sin`. **Wrong order** (10-1).
- `L134–160` `variant_A`: detrends if needed and normalises to median 1. Up to `n_peaks=3` times, it takes the single top LS peak, stops if power < 0.05, and otherwise subtracts it. It then rescales. `protected_periods` is unused, and the transit-protection heuristic is explicitly skipped (L157–158).
- `L166–197` `is_transit_like(t, detrended, period)`: folds from the first timestamp into 20 bins of medians, requires a negative minimum, and computes duty = fraction of bins below half the minimum. Returns True if duty < 0.15 (the docstring says < 10%).
- `L200–236` `variant_B(t, raw_flux, max_iters=2)`: each iteration runs H-UMI with the current mask and takes the top-2 LS peaks. It skips a peak if power < 0.1 or if it is transit-like. Otherwise it folds into 40 bins, finds the minimum phase and masks ±0.10 in phase (20% of cadences per peak). A final H-UMI call uses the accumulated mask. `flux_work` is never modified (L203). Masked cadences come back as NaN (10-5).
- `L242–262` `fit_and_subtract_sinusoid_at_period`: OLS of `[1, cos ωt, sin ωt]` on median-subtracted finite data; subtracts `basis @ coef` (constant included) from the full array.
- `L265–270` `variant_G`: sequentially subtracts fixed sinusoids at (13.5, 6.75, 3.375) d, then runs H-UMI.
- `L276–294` `variant_AG` / `variant_ABG`: repeat the G loop inline (constants duplicated at L279/L289). ABG = G → `variant_B` → `variant_A(detrended=...)`.
- `L297–304` `VARIANT_FNS` lambda table.
- `L310–335` `compute_mes_at_known(t, flux, period, duration_h, epoch)`: normalises by median and folds at the KOI epoch (BKJD, consistent with Kepler `TIME`). In-transit means |phase·P| < T14/2. Requires ≥ 3 in-transit and ≥ 50 out-of-transit points. Depth = median_out − median_in; σ = 1.4826·MAD(out); MES = depth·√n_in/σ. This is a white-noise box SNR at the known ephemeris, not Kepler TPS MES. Returns ppm values.
- `L338–360` `tls_blind_detection`: median-normalises and runs TLS with `period_min=0.5`, `period_max=max(20, 1.5P)`, one thread, stdout silenced. Detected ⇔ SDE ≥ 7 and |P_rec − P|/P < 1%. Any exception returns `(None, None, False)`. `contextlib` and `io` are re-imported locally.
- `L366–394` `load_kepler_planets(max_n)`: indexes local "Q15" files by KIC (`kplr001234567-…` → `"1234567"`) and live-fetches the confirmed-KOI table from the legacy `nph-nstedAPI` endpoint. It takes the first `max_n` rows in archive order that have a local file. Multiple KOIs per host are kept (100 rows = 61 hosts).
- `L397–405` `load_lc`: `PDCSAP_FLUX`, `SAP_QUALITY == 0`, finite.
- `L411–414` `_tls_worker` wrapper.
- `L417–556` `main()`: `--n-planets 100`, `--tls-workers 10`. For each planet it loads the light curve (skips < 500 points) and, for each variant, times the detrend with `perf_counter`. There is no GPU warm-up, so the first baseline call includes kernel compile. It records the MES row and queues a TLS job whose index stays aligned with `results` because both are appended together. TLS runs in a spawn Pool (`imap_unordered`, chunksize 2) and results are fused back by index. The summary gives total, MES/TLS counts and percentages, median MES, median (depth_rec − koi_depth) and average ms. JSON is written with `indent=2` and a `default` lambda (10-9). The printed table would raise `TypeError` if any summary field is `None`.

**Issues:**

### 10-1 🔴 LombScargle `model_parameters` unpacked in the wrong order (variants A/AG/ABG subtract a mis-phased sinusoid)
**Verification:** ✅ Verified. astropy `core.py` L493 documents θ = [offset, sin, cos] and `mle.py` L41–45 appends sin before cos. A toy test (pure 5-d sinusoid, BKJD 1559–1591) leaves residual RMS 6.6e-3 with the script's unpacking (input 7.0e-3), compared with 1e-15 with the correct order. The JSON shows A changed MES for 25/89 planets. The impact is limited to an internal negative experiment, not a paper claim.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/10-1.py` (imports the script's own `lombscargle_top_peaks`/`subtract_sinusoid`/`variant_A`, passing `detrended=` so no H-UMI call; astropy 7.2.0 `mle.design_matrix` builds `[1, sin, cos]`, and `_trel` is the raw t for float input, so only the column order is wrong); for a pure 3e-3 sinusoid on a Q17 grid, the residual RMS after one script subtraction is 4.03e-3/2.30e-3/2.00e-3/2.77e-3 (phase 0/0.7/π/4/2.0; input ≈2.1e-3), compared with ≈6e-6 when unpacked as `(offset, sin, cos)` or evaluated with `ls.model`; the full 3-peak `variant_A` on sine plus 2e-4 noise takes the RMS from 2.13e-3 to 9.31e-3 (fixed version: 1.97e-4); on 40 real Q17 PDCSAP curves the script's `variant_A` output RMS exceeds the corrected version in 34/40 (median ratio 2.08, max 41); a JSON recount confirms A changed MES for 25/89 planets while MES/TLS counts stay at 41/21. 🔴 is proportionate per the legend (wrong results for A/AG/ABG, and the docs §8.1 "why they failed" rests on it), although the claim appears only in internal docs, not the preprint.
- Location: [tier1_improvements.py:L129](../benchmarks/tier1_improvements.py#L129) (docstring L127, caller L117)
- Evidence: `"""coef from LombScargle.model_parameters = (offset, cos_amp, sin_amp)."""` … `offset, cos_amp, sin_amp = coef` … `model = offset + cos_amp * np.cos(omega * t) + sin_amp * np.sin(omega * t)`. astropy's `design_matrix` (`.venv312/.../lombscargle/implementations/mle.py` L38–45) builds its columns as `[ones, sin(2πft), cos(2πft)]`, so `model_parameters` returns `(offset, sin_amp, cos_amp)`.
- Why it matters: the true model is a·sin + b·cos, but the script subtracts a·cos + b·sin. That is the same amplitude with the phase reflected (φ → π/2 − φ), so the subtraction adds variance unless a ≈ b. Variant A changed MES for 25/89 planets, and AG/ABG inherit the bug. The docs' §8.1 conclusion that "A (multi-harmonic LS post-processing) … identical to baseline / wrappers fail" rests on a broken implementation. The offset term also excludes the `center_data` mean (astropy core L518–519), which is harmless here but shows that the coefficients were never checked.
- Fix: use `ls.model(t, 1/p)` (astropy evaluates the fitted model itself), or unpack `offset, sin_amp, cos_amp = coef`. Add a unit test that injects a pure sinusoid and asserts the residual RMS falls. Then re-run A/AG/ABG or drop them from the docs.

### 10-2 🟠 "Q15" is actually Kepler Q17 (31.8-d quarter) — mislabelled throughout this batch
**Verification:** ✅ Verified. The `kplr000757076-2013131215648_llc.fits` primary header has `QUARTER = 17` and `DATA_REL = 25`. It holds 1,556 cadences over BKJD 1559.23–1591.00 (31.78 d). `preprint.tex` L431/L453 says "Q17". Local file counts are 44,604 (Q17), 16,474 (Q9 `2011177032512`) and 13,673 (Q5 `2010174085026`). All cited constant lines are correct.
- Location: [tier1_improvements.py:L44](../benchmarks/tier1_improvements.py#L44) (also [tier3_cbv_kepler.py:L49](../benchmarks/tier3_cbv_kepler.py#L49), [tier3_core_variants.py:L38](../benchmarks/tier3_core_variants.py#L38), [tier5_cbv_validation.py:L39](../benchmarks/tier5_cbv_validation.py#L39), [crowdsap_kepler_validation.py:L36](../benchmarks/crowdsap_kepler_validation.py#L36), and `results/tier3_cache/cbv_q15_k5.npz`)
- Evidence: `Q15_DATE = "2013131215648"`. The header of `data/kepler/kplr000757076-2013131215648_llc.fits` reads `QUARTER 17`, span 31.8 d, t0 = BKJD 1559.2. The paper itself calls this quarter Q17 (`overleaf/v2/preprint.tex` L431, "Q2, Q5, Q9, Q17").
- Why it matters: every docs statement about "Kepler Q15" (HUMI-NEW-FINDINGS §3.1, §5.2, §7.2, §8) is mislabelled. A 31.8-d baseline puts a hard ceiling on blind detection: 37/100 cohort planets have P > 16 d and 0 of them are TLS-detected by any variant (11 have P > 45 d, so at most one transit). The median known-ephemeris MES is only 5.9. The "13.5 d (93 d/7) quarterly residual" narrative (docs §7.2) assumes a ~93-d quarter. Q17 is also atypical because it ended with the reaction-wheel-4 failure.
- Fix: rename the constant `Q17_DATE` and relabel docs and JSON. For a representative Kepler test, use a full quarter (Q5/Q9 are present locally: 13,673 and 16,474 files) or multi-quarter stitching, and restrict cohorts to P < span/2.

### 10-3 🟠 Cohort mixes sibling planets and periods longer than the baseline; denominators include structurally undetectable cases
**Verification:** ✅ Verified. In `tier1_improvements.json` there are 100 rows and 61 unique KICs (5436502 ×5, 4139816 ×4, 5880320 ×4). 37 rows have P > 16 d and 11 have P > 45 d. 11 baseline rows have `mes: None`, and no variant TLS-detects any row with P > 16 d. The loop at L377–393 does no deduplication.
- Location: [tier1_improvements.py:L377](../benchmarks/tier1_improvements.py#L377) (selection loop L377–393)
- Evidence: the `for row in csv.DictReader(...)` loop keeps every CONFIRMED KOI row with a local file. The JSON shows 100 rows but only 61 unique `planet_id` values (e.g. KIC 5436502 ×5, 4139816 ×4). Of the 100, 37 have P > 16 d and 11 return `mes: None`, yet all count in `total = 100`.
- Why it matters: TLS reports only the strongest peak, so at most one sibling per host can ever be "detected". Planets with fewer than two transits in the 31.8-d window cannot be detected at all. The 21% TLS rate is dominated by these ceilings, which compresses real differences between variants.
- Fix: one planet per host, or mask known siblings' transits before searching. Restrict to P ≤ span/2 (or require ≥ 2 transits in the data). Report the denominators actually searchable.

### 10-4 🟠 Variant G's fixed "Kepler quarterly" periods are physically unmotivated
**Verification:** ✅ Verified. The code is at L265/L279/L289 as cited. One figure is corrected: in `tier1_improvements.json`, G loses 2 MES and 2 TLS detections versus baseline (41/21 → 39/19), and AG/ABG lose 2 and 3 (39/18). Docs §8.2 quotes "−2 MES, −2 TLS" for fixed G. The "−3 TLS" in the text below applies only to AG/ABG.
- Location: [tier1_improvements.py:L265](../benchmarks/tier1_improvements.py#L265) (duplicated at L279, L289)
- Evidence: `def variant_G(t, raw_flux, kepler_periods=(13.5, 6.75, 3.375)):` with the docstring "subtract sinusoids at known systematic periods".
- Why it matters: Kepler has no documented 13.5-d systematic. Its known cadences are ~3-d momentum dumps, ~monthly downlinks and ~93-d rolls; 13.7 d is the **TESS** orbital period. On a 31.8-d series a 13.5-d sinusoid (2.4 cycles) is degenerate with stellar rotation. The 3.375-d and 6.75-d terms absorb transit power for planets near those periods. The measured effect (G: −2 MES and −2 TLS detections, as docs §8.2 also states; AG/ABG: −2 MES and −3 TLS) is what one would expect from signal removal.
- Fix: drop G, or derive systematic periods from the data (a CBV/ensemble periodogram). Never hard-code them.

### 10-5 🟠 Variant B's "masking" deletes data from the output instead of just excluding it from the trend fit
**Verification:** ✅ Verified. `layer1_informed` (hierarchical.py L1286; NaN assignment at L1353–1357) returns NaN wherever `valid_mask` is False, and `hierarchical_detrend` returns that array at L1820/L1953. The mask at L229–231 is ±0.10 in phase at a non-planet period, so each accepted peak NaNs about 20% of all cadences, including in-transit ones.
- Location: [tier1_improvements.py:L231](../benchmarks/tier1_improvements.py#L231) (final call L236)
- Evidence: `valid_mask = valid_mask & (~new_mask_points)` followed by `return humi_detrend(t, flux_work, valid_mask=valid_mask)`. `hierarchical_detrend` sets `detrended = NaN` wherever `valid_mask` is False (hierarchical.py L1353–1356).
- Why it matters: each non-transit-like peak removes ±10% in phase (20% of cadences), up to 2 peaks × 2 iterations. Any transit falling in those phases disappears from the MES and TLS input, so B is biased low by construction.
- Fix: run H-UMI with the mask to get the trend, then divide the *unmasked* flux by an interpolated trend (or add a "fit-mask" argument separate from the validity mask).

### 10-6 🟠 Results depend on a live query of a legacy archive endpoint with no snapshot
**Verification:** ✅ Verified. The `nph-nstedAPI` URL is at tier1_improvements L370, tier3_cbv_kepler L284, tier3_core_variants L130, tier5_cbv_validation L52 and crowdsap_kepler_validation L62. None of the five scripts persists the fetched CSV, and none of the result JSONs stores the catalog rows or a fetch date beyond `generated`.
- Location: [tier1_improvements.py:L370](../benchmarks/tier1_improvements.py#L370) (same pattern in tier3_cbv_kepler L284, tier3_core_variants L130, tier5_cbv_validation L52, crowdsap_kepler_validation L62)
- Evidence: `url = ("https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/nph-nstedAPI?table=cumulative&where=koi_disposition=%27CONFIRMED%27...")`, with `planets[:max_n]` taken in archive row order.
- Why it matters: cohort membership, ordering, ephemerides and dispositions change with archive updates. The legacy nstedAPI is being superseded by TAP. None of the scripts saves the fetched CSV, so no Tier-1/3/5 or CROWDSAP result can be reproduced exactly.
- Fix: fetch once via TAP, commit `benchmarks/data/koi_confirmed_<date>.csv` (or store it in the result JSON), and load from disk.

### 10-7 🟡 Baseline timing includes GPU warm-up/compile
**Verification:** ✅ Verified. The timer starts at L447 and the call is at L449, with no warm-up anywhere in `main`. The JSON gives `avg_detrend_ms` 21.66 for baseline and 2.69 for G. `tier3_core_variants.py` warms up at L180–182 and reports 2.39 ms for the same baseline, which is consistent with a one-off ≈1.9 s first-call cost.
- Location: [tier1_improvements.py:L447](../benchmarks/tier1_improvements.py#L447)
- Evidence: `t0 = time.perf_counter(); det = fn(t, f)` with no warm-up. JSON `avg_detrend_ms`: baseline 21.66 vs G 2.69 (and 2.39 for baseline in `tier3_core_variants.py`, which warms up at L180–182).
- Why it matters: the per-variant cost table is misleading (baseline looks 8× slower than G, which itself runs H-UMI).
- Fix: do one warm-up call before timing, as tier3_core_variants does.

### 10-8 🟡 Dead code and doc/code mismatches
**Verification:** ✅ Verified. The code confirms every item: `TESS_BJD_OFFSET` (L49) is never referenced, `protected_periods` (L135) is never read, L341 re-imports modules, `flux_work` (L203) is only read, L515 duplicates L506, and the docstring at L169 says "<10%" while the code at L197 uses `0.15`.
- Location: [tier1_improvements.py:L49](../benchmarks/tier1_improvements.py#L49)
- Evidence: `TESS_BJD_OFFSET = 2457000.0` (unused); `protected_periods` parameter unused (L135); `import contextlib, io as io_mod` duplicates the top-level imports (L341); `flux_work = raw_flux.copy()` never modified (L203); `n_done` equals `total` (L515); `is_transit_like` docstring says `(<10%)` but the code uses `duty < 0.15` (L169 vs L197).
- Fix: delete, and align the docstring with the code.

### 10-9 🟡 The `json.dump(default=...)` NaN guard is a no-op (all nine scripts)
**Verification:** ✅ Verified by test. `json.dumps({'a': float('nan')}, default=<lambda>)` emits `NaN`. `np.float32(1.0)` and `np.float32('nan')` both raise `ValueError: Circular reference detected`. The same lambda appears once in each of the nine scripts, and none of the 13 result JSONs contains a `NaN` or `Infinity` token.
- Location: [tier1_improvements.py:L539](../benchmarks/tier1_improvements.py#L539)
- Evidence: `default=lambda x: None if isinstance(x, float) and not np.isfinite(x) else x`. `json` calls `default` only for non-serialisable objects. Python floats, including NaN, serialise natively as `NaN` (invalid JSON), and the `else x` branch returns the same unserialisable object, which raises `ValueError: Circular reference detected`.
- Why it matters: it gives a false sense of safety. The current files contain no `NaN` only because every NaN path happens to return `None` first.
- Fix: `json.dump(..., allow_nan=False)` plus explicit sanitisation, or `default=lambda o: o.item() if hasattr(o, "item") else str(o)`.

**Improvements:**
- Replace `subtract_sinusoid` and `fit_and_subtract_sinusoid_at_period` with `LombScargle(...).model()`; delete the duplicated G loops (L279–280, L289–290) by calling `variant_G`'s pre-fit helper.
- Move `load_lc`, `compute_mes_at_known`, `tls_blind_detection` and `load_kepler_planets` into a shared `benchmarks/_common.py` (the same code is copied in 4 other scripts).
- Add a paired significance test (McNemar on per-planet detections) before calling a ±1–2 detection difference a "win" or a "loss".

**Paper / referee relevance:** R1/R2 — TLS blind detection on real planets is the right kind of experiment, but here it is confined to a 31.8-d quarter and a sibling-contaminated cohort, and it does not include UMI (the paper's method) or wotan. R3 — 13/100 cohort planets have T14 > 6.6 h (max 18.5 h); nobody stratified results by duration. R10 — inputs are Kepler LC PDCSAP DR25, Quarter 17 (not Q15).

---

## `benchmarks/tier1_stress_tests.py` — 460 lines — untracked

**Role:** Injects batman limb-darkened transits into 200 real light curves per scenario and compares H-UMI, UMI, biweight and welsch on known-period depth recovery and box-MES detection. The scenarios are long-period (Kepler), grazing, eccentric and two-planet (TESS). Output: `results/tier1_<scenario>.json`.

**Walkthrough:**
- `L1–13` Docstring: four scenarios; "Kepler long-cadence stars (Q15)" (see 10-2).
- `L14–41` Imports and constants. `DATA_TESS` is the external Celix `sector_6` folder (L30, **no longer exists**). `DATA_KEPLER` is hard-coded (L31). `OUT_DIR` and `TMP = results/tier1_tmp` are created at import (L32–35). `METHODS` (L37). Generic quadratic LD: TESS [0.4, 0.2], Kepler [0.6, 0.2] (L40–41).
- `L45–62` `load_tess(n)`: sorted glob, first `n` files with > 1000 valid cadences, using `PDCSAP_FLUX` and `(QUALITY & 3455) == 0`. The 3455 bitmask is undocumented.
- `L65–82` `load_kepler(n)`: sorted glob of **all** `*.fits` (any quarter or cadence) with `SAP_QUALITY == 0`. In `tier1_long_period.json`, 199 of the 200 stars are Q17 LC files and 1 is a Q2 **short-cadence** file (`…-2009259162342_slc`, 1-min cadence). `run_scenario` nevertheless passes `cadence_minutes=29.4` to H-UMI for every Kepler star, so for that star H-UMI's window is 33 samples ≈ 33 min instead of 0.65 d (verification addition).
- `L88–109` `inject_transit(t, f, period, duration_h, depth, epoch, b, e, w, ld_coeffs)`: `rp = √depth`, `a = max(5, 15(P/3)^{2/3})` (L98), `inc = arccos(b/a)` (the circular-orbit relation), quadratic LD. **`duration_h` is never used** (10-10). On a batman exception it silently returns un-injected flux (L104–108).
- `L115–123` `_get_device`. `L126–137` `detrend_umi(t, f, asymmetry=2.0, cval=5.0)`: window 0.5 d, segment ids zeros. `L140–150` `detrend_humi(t, f, cadence_minutes=2.0)`: library defaults (0.65 d, cval 3). `L153–156` `detrend_wotan`: `flatten(window_length=0.5)` (wotan's default `break_tolerance` is window/2 = 0.25 d).
- `L159–169` `_wotan_worker`: loads `.npy` files, detrends and computes metrics inline; `"det_path": None` is vestigial.
- `L175–213` `compute_metrics(detrended, t, meta)`: for each planet in `meta["planets"]` computes the same box-MES quantities as 10-1's `compute_mes_at_known`, with `rel_err = |depth_rec − depth_true|/depth_true` and `depth_true` = rp² (0.003). Sibling transits are not masked in the multi-planet case.
- `L219–327` `run_scenario(...)`: clears TMP. For each star and config it injects each planet sequentially (epoch = t[0] + `epoch_offset`, default P/2), saves `t`/`f` `.npy` and builds GPU tasks (H-UMI, UMI serially via immediately-invoked lambdas) and CPU tasks (biweight, welsch in a spawn Pool of 6). It then cleans TMP, aggregates, and writes JSON.
- `L330–357` `aggregate`: per config, planet and method it reports n, median |rel err| %, median MES, and count with MES ≥ 7.1.
- `L363–403` Scenario builders. Long: P 5/10/15 d, 4 h, 0.3%. Grazing: b 0.3/0.7/0.85/0.95, P 3 d, 3 h. Eccentric: e 0/0.3/0.5, ω = 90°. Multi: P 3 d (3 h) + 7 d (4 h), both 0.3%.
- `L407–456` `main`: CLI `--n-stars 200`, `--n-wotan-workers 6`, `--scenarios long,grazing,eccentric,multi`; loads each cohort lazily. `L459–460` entry point.

**Issues:**

### 10-10 🔴 Injected transit duration is set by a/R★ (ρ★ ≈ 5 ρ☉), not by `duration_h`, yet metrics use `duration_h` as the in-transit window
**Verification:** ✅ Verified. `duration_h` is only a parameter of `inject_transit` (L88–109). I recomputed with batman at 2-min cadence. At P = 3 d, b = 0, T14 is 1.60 h, and the median model depth inside the 3-h window is only 0.49 rp². At b = 0.95 and at e = 0.5, the in-window median model depth is **0** (T14 0.67 h and 0.87 h). The grazing and eccentric "depth recovery" and MES numbers therefore contain almost no transit signal in the median. ρ★ = 3π(15)³/(GP²) ≈ 7.1 g cm⁻³ ≈ 5.0 ρ☉. All JSON numbers quoted match.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/10-10.py` (runs the script's own `inject_transit`/`compute_metrics`/config builders on real Q17 and TESS s0001 time grids with an IDENTITY detrender, i.e. flux = 1); batman T14 = 1.91/2.41/2.76 h for P = 5/10/15 d (4 h window), 1.55/1.21/0.96/0.70 h for b = 0.3–0.95, 1.61/1.18/0.93 h for e = 0–0.5 and 2.14 h for P = 7 d; ρ★ = 7.09 g cm⁻³ = 5.03 ρ☉. A *perfect* noiseless detrender already scores 100/18.7/0.6 % depth error for P5/P10/P15 (JSON H-UMI 79.5/23.4/5.5 %), 71.5 % at b = 0.3, 100 % for b ≥ 0.7 and e ≥ 0.3 (JSON H-UMI 57.8–93.3 %) and 33 % at e = 0. With 300 ppm white noise it gives MES 4.3/30.0/27.3 (JSON 8.8/25.4/23.1), so the non-monotonic MES and the grazing/eccentric trends are artefacts of the metric. Using the true T14 as the window cuts the identity error to 5–24 %; what remains is limb darkening (10-11). Minor: the in-window median model depth at b = 0, P = 3 d is 0.49 rp² on a uniform 2-min grid but 0.67 rp² on real quality-masked s0001 grids (a knife-edge: q45 = 0, q55 = 0.89 rp²).
- Location: [tier1_stress_tests.py:L98](../benchmarks/tier1_stress_tests.py#L98) (window at L191–194)
- Evidence: `params.a = max(5.0, 15.0 * (period / 3.0) ** (2.0 / 3.0))`, while `duration_h` appears only in the signature. The implied T14 = (P/π)·asin((1+rp)/a) is 1.61 h at P = 3 d (window 3 h), 1.91/2.40/2.75 h at P = 5/10/15 d (window 4 h), 2.14 h at P = 7 d (window 4 h), about 0.70 h at b = 0.95 and about 0.93 h at e = 0.5, ω = 90° (window 3 h). a/R★ = 15 at 3 d implies ρ★ = 3π(a/R★)³/(GP²) ≈ 7.1 g cm⁻³ ≈ 5 ρ☉.
- Why it matters: when the window is 2–4× longer than the transit, the in-window median is mostly out-of-transit flux. That explains `median_err_pct` of 48% (e0.0), 79–84% (P5d), 93–95% (b0.95) for **all** methods, and the non-monotonic MES (P5d 8.8 < P10d 25.4). The "+43% relative at b = 0.95" and "H-UMI wins every eccentricity" statements (docs §3.2–3.3) compare noise-dominated statistics. The grazing and eccentric trends are driven by geometry (shorter, shallower transits) rather than by detrender behaviour.
- Fix: compute T14 from the batman parameters (as `crowded_field_blending.compute_t14_hours` does, generalised for b and e), or solve for a/R★ from the requested duration. Better still, define the in-transit set as `model < 1`.

### 10-11 🟠 Depth reference rp² ignores limb darkening and grazing/eccentric geometry
**Verification:** ✅ Verified. With u = (0.4, 0.2), batman gives a central depth of 1.20 rp² and a median over T14 of 1.12 rp². At b = 0.95 the maximum depth is 0.73 rp². The model is discarded at L250. One addition: the Kepler scenario calls `batman.TransitModel(params, t)` without `supersample_factor`/`exp_time`, so 29.4-min LC integration smearing is not modelled either.
- Location: [tier1_stress_tests.py:L208](../benchmarks/tier1_stress_tests.py#L208)
- Evidence: `"rel_err": abs(depth_rec - depth_true) / depth_true` with `depth_true = p["depth"] = 0.003` while `params.rp = np.sqrt(depth)`. The `model` returned by `inject_transit` is discarded (`f_inj, _ = inject_transit(...)`, L250).
- Why it matters: with u = (0.4, 0.2) the central depth is 1.2 rp² and the median over T14 is about 1.13 rp². A b = 0.95 transit is physically much shallower than rp². The error metric therefore mixes injection physics into "detrender error".
- Fix: set the reference to `median(1 − model)` over the same in-window cadences. The model is already computed.

### 10-12 🔴 External TESS inputs no longer exist; a re-run silently overwrites the only (untracked) results with empty ones
**Verification:** ✅ Verified. `Celix/data/fits/` holds 15,891 entries: 15,889 `tic*_s0001.fits` files plus the `k2/` and `kepler/` directories, with no `sector_N` directories. Tracing the code with no inputs, tier1 and tier2 build empty task lists and write `n_stars: 0` with all-`None` summaries. `multi_sector_tess.py` and `crowded_field_blending.py` skip missing sector dirs (L54/L79) and write `n_tics: 0`. `benchmarks/results/` is untracked in git.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/10-12.py` runs the real `load_tess` + `run_scenario` paths (tier1 grazing/eccentric/multi, tier2 flare/cosmic) and the `main()` of `multi_sector_tess`/`crowded_field_blending` with their original input paths, but with outputs redirected to `audit/_recheck/10-12_out/`. `sector_6` does not exist and no `sector_6..12` directory is present: Celix `data/fits` holds 15,889 `tic*_s0001.fits` plus `k2/` and `kepler/`, and the only S6 remnants are `data/wotan_test/tic*_s0006` npy files, not FITS. Every script exits 0 after printing `saved …` and writes `n_stars`/`n_tics` = 0, 0 non-None summary entries and `per_run` = []. `benchmarks/results/` is untracked (`?? benchmarks/results/`, no git history, no other copy under D:/TorchFlat or Celix), and the real JSON hashes were unchanged after the run. Severity nuance: the loss needs a user re-run (tier1's default `main()` also re-runs `long`, which still works on local Kepler data), and SPOC S6–S12 light curves are public at MAST, so regeneration is possible after a re-download and a GPU re-run. That makes this a latent reproducibility/data-loss hazard, and 🟠 is more proportionate than 🔴.
- Location: [tier1_stress_tests.py:L30](../benchmarks/tier1_stress_tests.py#L30) (same for [tier2_robustness.py:L39](../benchmarks/tier2_robustness.py#L39), [multi_sector_tess.py:L36](../benchmarks/multi_sector_tess.py#L36), [crowded_field_blending.py:L42](../benchmarks/crowded_field_blending.py#L42))
- Evidence: `DATA_TESS = Path("C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6")`. That directory now contains only flat `tic*_s0001.fits` (15,889 sector-1 files) plus `k2/` and `kepler/`; no `sector_6`…`sector_12`. `load_tess` then returns `[]`, `run_scenario` runs with zero tasks, and the script writes `tier1_grazing.json` etc. with `n_stars: 0` and all-`None` summaries (multi_sector writes `n_tics: 0`).
- Why it matters: results cannot be regenerated, and an innocent re-run destroys the existing (untracked) evidence behind docs claims §3–4, 11, 13.
- Fix: fail fast (`if not stars: raise SystemExit(...)`), never overwrite an existing result without `--force`, record the input file list and hashes in the JSON, and commit or archive the result JSONs. Relocate inputs under a configurable `TORCHFLAT_DATA` root.

### 10-13 🟠 UMI/H-UMI are run without gap segmentation while wotan splits at gaps (all scripts in this batch)
**Verification:** ✅ Verified. The UMI window is index-based (umi.py L80–83) and restricted only by `seg_windows == center_seg` (L139 area). H-UMI's Layer 1 uses `segment_id` the same way and does no internal gap detection. wotan `flatten.py` L185–186 sets `break_tolerance = window_length/2`. `torchflat/pipeline.py` L115/L213 calls `detect_gaps`, so the benchmarks do not match the library's own pipeline configuration.
- Location: [tier1_stress_tests.py:L147](../benchmarks/tier1_stress_tests.py#L147) (also L134; every `detrend_umi`/`detrend_humi` copy)
- Evidence: `st = torch.zeros(1, L, dtype=torch.int32, device=dev)`. `umi_detrend`'s window is index-based (`W = window/median_cadence`, umi.py L80–83) and only breaks at `segment_id` changes. wotan's `flatten` defaults `break_tolerance = window_length/2` (wotan/flatten.py L185–186).
- Why it matters: near TESS orbit gaps, Kepler downlink gaps and (in multi_sector/crowded) ~1-d sector joins, UMI/H-UMI windows mix data from both sides of the gap, including post-gap thermal ramps. wotan treats the segments separately. The comparison is therefore not like-for-like, and it is not the configuration the TorchFlat pipeline uses.
- Fix: `segment_id, _ = torchflat.gaps.detect_gaps(tt, vt)` in every detrend helper.

### 10-14 🟠 H-UMI is compared at a 30% longer window (0.65 d, cval 3) than UMI/biweight/welsch (0.5 d)
**Verification:** ✅ Verified. The `hierarchical_detrend` signature has `window_length_days=0.65` at L1681 and `cval=3.0` at L1684, and W is derived from these at L1756–1758. The `umi_detrend` defaults are 0.5 d and cval 5.0 (umi.py L33/L35). Docs §6.4 does state "consistent comparison with H-UMI's 0.5d default".
- Location: [tier1_stress_tests.py:L149](../benchmarks/tier1_stress_tests.py#L149) (all `detrend_humi` copies; default at hierarchical.py L1681/L1684)
- Evidence: `hierarchical_detrend(ft, tt, vt, st, cadence_minutes=cadence_minutes)` uses the defaults `window_length_days: float = 0.65`, `cval: float = 3.0`; `detrend_umi(..., window_length_days=0.5)`; `flatten(..., window_length=0.5)`. Docs §6.4 wrongly states wotan 0.5 d is "consistent with H-UMI's 0.5d default".
- Why it matters: for 2–4 h transits a longer window preserves more depth, so part of H-UMI's depth-error advantage (multi-sector P50: 9.5% vs biweight 38%) may be a window effect.
- Fix: pass `window_length_days=0.5` to H-UMI, or run all methods at matched windows (and ideally a window sweep).

### 10-15 🟡 Cohorts are "first N files by sorted name", with no magnitude information recorded
**Verification:** ✅ Verified, with one correction. The odd Kepler file is a Q2 **short-cadence** file (`2009259162342_slc`), not a Q2 LC file. H-UMI is run on it with `cadence_minutes=29.4` (L234), which gives a ≈33-min window on 1-min data. Only 1 of the 200 stars is affected, so the severity stays Low.
- Location: [tier1_stress_tests.py:L48](../benchmarks/tier1_stress_tests.py#L48) (and L68)
- Evidence: `for f in sorted(DATA_TESS.glob("*.fits")): if len(stars) >= n: break`. The Kepler glob is not restricted to one quarter.
- Why it matters: the sample is not random, not stratified by Tmag/Kp, and not documented (R2/R7). The docstring's "(Q15)" is also wrong: 199/200 of the Kepler cohort are Q17 LC files and 1/200 is a Q2 short-cadence file, which H-UMI then detrends with a 29.4-min cadence assumption.
- Fix: select a random, seeded, magnitude-stratified sample and save TESSMAG/KEPMAG per star in `meta`.

### 10-16 🟡 Silent injection failure and vestigial fields
**Verification:** ✅ Verified. `try` is at L104 and `except Exception: return f.copy(), np.ones_like(f)` at L107–108. `"det_path": None` is at L164. `ld_coeffs=LD_TESS` is a mutable default and is copied with `list()` at L102.
- Location: [tier1_stress_tests.py:L104](../benchmarks/tier1_stress_tests.py#L104)
- Evidence: `except Exception: return f.copy(), np.ones_like(f)`, so an un-injected star is still scored as if it held a transit. `"det_path": None` (L164). `ld_coeffs=LD_TESS` is a mutable default (harmless because it is copied with `list()`).
- Fix: re-raise, or mark the row `injected: False` and exclude it.

**Improvements:**
- Replace the four near-identical `inject_transit` copies with one helper that takes (P, rp, b, e, ω, ρ★ or a/R★, LD) and returns the model and the true T14.
- Report per-star paired differences between methods (same star, same injection) rather than marginal medians.
- Add a long-duration scenario (T14 = 6–15 h with ρ★ ≈ 0.3–1 ρ☉), which is what R3 asks about.

**Paper / referee relevance:** R3 — no scenario injects T14 > 4 h, and the actual injected durations are 0.7–2.75 h, so these tests say nothing about long transits versus the 0.5-d window. R2/R7 — no magnitude stratification. R13/R15 — the implicit star is ρ★ ≈ 5 ρ☉ (a late-K/M dwarf), not Sun-like. Any depth ↔ planet-size statement drawn from these runs needs that caveat. R10 — TESS SPOC 2-min PDCSAP (sector 6; cadence 2 min is passed explicitly) and Kepler LC PDCSAP.

---

## `benchmarks/tier2_robustness.py` — 393 lines — untracked

**Role:** Injects a 0.3%-depth, P = 3 d LD transit into 200 TESS sector-6 stars, then adds upward flares (5/20/50 per star) or single-cadence cosmic-ray spikes (10/50/200). It compares depth error and box-MES detection for H-UMI, UMI, biweight and welsch. Outputs: `results/tier2_flare.json`, `results/tier2_cosmic.json`.

**Walkthrough:**
- `L1–22` Docstring: flares with "Davenport-style" profiles, amplitude 0.2–3%, τ 2–15 cadences; spikes of 0.5–3%. "Expected behavior: asymmetric (UMI/H-UMI) should be robust because they specifically downweight upward excursions" (10-18).
- `L23–51` Imports and constants: `DATA_TESS` external (L39, missing; see 10-12), `TMP = tier2_tmp`, `METHODS`, `LD_TESS`. `TRANSIT_PERIOD = 3.0` d, `TRANSIT_DURATION_H = 3.0`, `TRANSIT_DEPTH = 0.003` with the comment "roughly super-Earth on a Sun-like star" (10-20).
- `L55–72` `load_tess(n)`: copy of the tier1 loader.
- `L78–104` `inject_flares(t, f, rng, n_flares, amp_range, tau_range)`: each flare has a peak index drawn uniformly over cadences, amplitude U(0.2%, 3%)×median and τ U(2, 15) cadences (4–30 min at 2-min cadence). The profile is a 1-cadence linear pre-peak rise (`d = −1 → 0.5·amp`) followed by `amp·exp(−d/τ)` out to 6τ. A `flare_mask` (val > 0.3 amp) is returned but discarded by the caller.
- `L107–119` `inject_cosmic_rays`: `rng.choice` of unique cadences, each + U(0.5%, 3%)×median.
- `L122–137` `inject_transit`: same a/R★ formula as tier1 (L129), with no try/except.
- `L143–194` Device, detrenders (UMI 0.5 d/asym 2/cval 5; H-UMI 2-min defaults; wotan 0.5 d) and the CPU worker.
- `L197–227` `compute_metrics`: box MES with global constants; `rel_err_pct` vs 0.003.
- `L231–345` `run_scenario`: `rng = default_rng(42)`. For each star × config: `epoch = t0 + U(0.5, min(P, span))` is **drawn per config**; the transit is injected first, then contamination (so flares can land in transits). It saves `.npy` files, runs the GPU loop and CPU pool (6), cleans up, aggregates (n, median err, median MES, detections at MES ≥ 7.1) and writes JSON.
- `L349–364` Config builders (baseline + three levels each). `L368–389` `main` (substring test on `--scenarios`). `L392–393` entry.

**Issues:**

### 10-17 🔴 Same duration/window mismatch as 10-10: 3 h window over a 1.61 h injected transit
**Verification:** ✅ Verified. `TRANSIT_DURATION_H` is passed to `inject_transit` at L244 but is unused there (L122–137), and it defines the window at L208. With about 54% window fill, the in-window median sits at the in/out-of-transit boundary (median model depth 0.49 rp²). The statistic is therefore unstable and noise-sensitive. The `none`-level errors quoted (H-UMI 49.2%, biweight 52.7%) match the JSON. Cross-level comparisons are less affected than absolute values.
**Independent recheck (2nd pass):** ◐ Partially — the core claim holds, but the MES sub-claim is wrong. The 3 h window does not rescale MES by ≈√(n_window/n_transit) = √(3/1.61) = 1.36 (an inflation). Because the in-window median depth collapses, the net effect is a deflation to ≈0.69× the true-window MES — `audit/_recheck/10-17.py` (runs the script's own `load_tess` pointed at s0001 grids, plus its `inject_transit`, `compute_metrics` and epoch draw, over 20 stars × 10 epochs with an identity detrender); batman T14 = 1.61 h (54 % window fill). A perfect noiseless detrender already gives a median rel_err of 51.8 % (IQR 41–62 %), and 47.4 % with 1000 ppm noise, compared with 4.7 % for a 1.61 h window. The JSON `none` floor (H-UMI 49.2, UMI 51.6, biweight 52.7, welsch 52.2 %) is therefore almost entirely a metric artefact. MES is 42.6 with the 3 h window and 62.4 with the true window.
- Location: [tier2_robustness.py:L50](../benchmarks/tier2_robustness.py#L50) (a/R★ at L129, window at L208–212)
- Evidence: `TRANSIT_DURATION_H = 3.0` is used only in `compute_metrics`. `params.a = max(5.0, 15.0 * (period / 3.0) ** (2.0 / 3.0))` gives a/R★ = 15, so T14 ≈ 1.61 h.
- Why it matters: at zero contamination every method already shows about 50% depth error (H-UMI 49.2%, biweight 52.7%). Contamination effects are measured on top of an artefact floor, and the MES scale is distorted by roughly √(n_window/n_transit).
- Fix: as in 10-10.

### 10-18 🟠 The stated mechanism is backwards, and the data show UMI is the least robust method to upward contamination
**Verification:** ✅ Verified, with one wording correction. umi.py L183 (and hierarchical.py L356/L569/L637) multiply only `u < 0` by `asymmetry`, so they down-weight **downward** points. The upper-RMS scale is at umi.py L164–175. The JSON MES changes are H-UMI −24.3%, UMI −29.6%, biweight −19.7%, welsch −19.2% (flares) and −4.7/−14.3/−2.7/−5.3% (spikes). The correction: preprint L65–78 lists flare rejection as a requirement but motivates asymmetry by transit dips. It does not say asymmetry helps with flares, so the unsupported claims are the docstring and docs §4.1.
- Location: [tier2_robustness.py:L15](../benchmarks/tier2_robustness.py#L15)
- Evidence: docstring L15–17: "asymmetric (UMI/H-UMI) should be robust because they specifically downweight upward excursions; symmetric (biweight/welsch) have their trend pulled up by flares". In `umi.py` L183 `u_eff = torch.where(u < 0, u * asymmetry, u)` penalises **downward** residuals, and the scale is the upper-RMS (L164–175), which upward events inflate. Median MES change from `none` to the worst level:

  | Contamination | H-UMI | UMI | biweight | welsch |
  |---|---|---|---|---|
  | 50 flares | −24% | −30% | −20% | −19% |
  | 200 spikes | −5% | −14% | −3% | −5% |

  Detection rates barely move for any method (biweight 78.5 → 78.5% with flares).
- Why it matters: docs §4.1 ("Asymmetric bisquare + Layer 2 outlier flagging explicitly reject upward excursions … Symmetric biweight gets its trend pulled up by flares, slightly masking the transit") is not supported by this experiment. For UMI the effect goes the other way. Preprint L65–78 only says a detrender must "reject fast outliers such as flares" and motivates asymmetry by transit dips. Any revision text implying that the asymmetric weighting itself confers flare robustness would be contradicted by these data.
- Fix: correct the docstring and docs. Report MES and depth changes, not just detection rates (which saturate). Consider a variant with a MAD or lower-RMS scale for flare-heavy stars.

### 10-19 🟠 Contamination levels are not paired: each level gets a different transit epoch
**Verification:** ✅ Verified. The epoch is drawn at L242 inside the config loop, and the same `rng` also drives the contamination draws. Star-0 epochs are 1470.71/1469.87/1469.34/1470.17 in `tier2_flare.json` and 1470.71/1469.87/1471.20/1468.99 in `tier2_cosmic.json`.
- Location: [tier2_robustness.py:L242](../benchmarks/tier2_robustness.py#L242)
- Evidence: `epoch = float(t[0] + rng.uniform(0.5, min(TRANSIT_PERIOD, t[-1] - t[0])))` sits inside `for ci, cfg in enumerate(configs)`. In `tier2_flare.json` star 0 has epochs 1470.71 / 1469.87 / 1469.34 / 1470.17 for the four levels.
- Why it matters: between-level differences include transit-phase variance (gap coverage, momentum dumps), which weakens a comparison of 1–3 percentage points.
- Fix: draw the epoch once per star, outside the config loop (common random numbers), and use a separate RNG stream for the contamination.

### 10-20 🟠 "Super-Earth on a Sun-like star" for 3000 ppm is wrong by about ×3 in radius
**Verification:** ✅ Verified. The comment is at L48. √0.003 × 109.1 = 5.98 R⊕, and (1.7/109.1)² = 243 ppm. It is only a code comment, but it repeats the R13/R15 error, so Medium stands.
- Location: [tier2_robustness.py:L48](../benchmarks/tier2_robustness.py#L48)
- Evidence: `# Fixed transit params (roughly super-Earth on a Sun-like star)` with `TRANSIT_DEPTH = 0.003`. Rp = √0.003 × 109.1 R⊕ ≈ 6.0 R⊕ (sub-Saturn). A super-Earth (1.25–1.7 R⊕) on a Sun-like star gives ≲ 243 ppm (R13).
- Why it matters: this repeats exactly the error the referee flagged (R13/R15), and it could leak into the paper text.
- Fix: correct the comment and state R★ explicitly wherever depth is mapped to size.

### 10-21 🟡 The flare profile is not Davenport (2014) and the comment misstates the rise
**Verification:** ✅ Verified. The comment at L97 says "Linear rise 2 cadences", but `idxs` starts at `peak_idx − 1` (L93), so only d = −1 gets 0.5·amp (d = −2 would give 0 anyway). The decay is a single exponential (L100). The mask is discarded at L248.
- Location: [tier2_robustness.py:L97](../benchmarks/tier2_robustness.py#L97)
- Evidence: `# Linear rise 2 cadences` but `idxs` starts at `peak_idx - 1`, so there is one rise cadence. The decay is a single exponential, not the Davenport polynomial rise plus double-exponential decay. `flare_mask` is computed and discarded (L248 `f_inj, _ =`).
- Fix: use the Davenport template (or `altaipony`/`llamaradas` shapes), draw FWHM in minutes rather than cadences, and use the mask to report flare/transit overlap.

**Improvements:** reuse the loaders, detrenders and metrics from a shared module. Add a "flare inside transit" subset. Stratify by star variability and magnitude.

**Paper / referee relevance:** R4 — this is the only experiment in the repo with realistic contiguous decaying flares (as R4 describes). It shows no detection advantage for UMI/H-UMI, and a larger MES loss for UMI than for biweight/welsch. The paper's flare-robustness narrative should be revised or backed by a corrected experiment. R13/R15 — see 10-20. R10 — TESS SPOC 2-min PDCSAP, sector 6, quality bitmask 3455.

---

## `benchmarks/tier3_cbv_kepler.py` — 511 lines — untracked

**Role:** Builds 5 SVD "CBVs" from 500 Kepler Q17 (labelled Q15) stars and regresses them out of 200 confirmed-planet light curves. It then compares TLS and box-MES detections with and without the CBV pre-pass for H-UMI, UMI, biweight and welsch. Output: `results/tier3_cbv_kepler.json` plus the cache `results/tier3_cache/cbv_q15_k5.npz`.

**Walkthrough:**
- `L1–21` Docstring: pipeline, "Q15 (44k files) … 13.5d quarterly systematic".
- `L22–54` Imports and constants: `KEPLER_DIR`, `CACHE = tier3_cache`, `METHODS`, `Q15_DATE` (Q17), `N_CBV = 5` and `N_CBV_TRAINING = 500` (both unused; argparse duplicates them), `SDE_THRESHOLD 7.0`, `PERIOD_TOL 0.01`, `MES_THRESHOLD 7.1`.
- `L58–72` `load_kepler_file`: PDCSAP with `SAP_QUALITY == 0`, needs ≥ 1000 valid points; returns `(t, f)` (the docstring says `(t, f, q)`).
- `L75–80` `coarse_detrend(f, window_cad=2000)`: `scipy.ndimage.median_filter(size=2000, mode="reflect")` subtracted.
- `L83–131` `build_cbvs`: takes the first `n_stars` loadable files in sorted order and normalises each to median 1. The reference grid is the first star's time array. `M[i] = interp(coarse-detrended residual)` with 0 outside the range. `np.linalg.svd(M)`, keep `Vt[:n_cbv]`. No per-row scaling.
- `L134–153` `apply_cbv_regression`: interpolates the CBVs onto the target grid, adds a constant column, runs OLS (`lstsq`) on `f/med − 1` over **all** cadences, subtracts and rescales.
- `L159–199` Device and detrenders (UMI 0.5 d; H-UMI 29.4-min cadence; wotan 0.5 d). `L202–211` `_wotan_worker` saves detrended arrays as float32 into CACHE.
- `L217–277` `tls_worker`: loads t and detrended flux, median-normalises, computes box MES at the KOI ephemeris, runs blind TLS (0.5 d to max(20, 1.5P)) and applies the same detection rule as 10-1's `tls_blind_detection`.
- `L281–310` `load_kepler_catalog`: live nstedAPI fetch (10-6); every confirmed KOI with a local Q17 file (siblings included).
- `L314–507` `main`: builds or reuses CBVs (`--skip-build`), takes `planets[:200]`, and writes raw and CBV flux `.npy` files per planet. Stage 1 runs GPU H-UMI/UMI and saves detrended arrays. Stage 2 runs the CPU wotan pool (6). Stage 3 runs TLS and MES jobs keyed by a unique `rid` in a Pool of 10. It then summarises each mode × method, computes the CBV − raw delta, writes JSON, deletes the cache `.npy` files and prints a table.

**Issues:**

### 10-22 🟠 CBVs are fitted to PDCSAP flux that PDC has already cotrended
**Verification:** ✅ Verified. `load_kepler_file` (L65) reads `PDCSAP_FLUX` and is used for both trainers (L96) and targets (L351). The JSON deltas are MES −10/−16/−15/−11 and TLS −2/−3/−8/−5, and docs §5.2 concedes "CBV-on-CBV".
- Location: [tier3_cbv_kepler.py:L65](../benchmarks/tier3_cbv_kepler.py#L65)
- Evidence: `fl = np.array(d["PDCSAP_FLUX"], dtype=np.float64)` is used for both the training set and the targets. Docs §5.2 concedes this afterwards ("CBV-on-CBV").
- Why it matters: the experiment cannot answer its stated question (does cotrending help H-UMI?). The uniformly negative deltas (−10 to −16 MES detections) come from overfitting on a second pass, not from any property of H-UMI.
- Fix: build CBVs from and apply them to `SAP_FLUX`, or use the MAST-published Kepler CBVs for Q17 and fit them with `lightkurve.CBVCorrector` with transit masking.

### 10-23 🟠 The "de-drift" median filter is longer than the whole quarter, and the SVD is dominated by the most variable, unscreened stars
**Verification:** ✅ Verified, with one nuance. The size-2000 reflected median filter on about 1,500 valid Q17 cadences is not exactly constant. Each output is the median of the whole series plus a mirrored part, so a linear drift survives only as a strongly attenuated ramp (≈⅓ of the slope), and the de-drift largely fails as stated. Rows of `M` are unscaled relative-flux residuals (L117–119), and trainers are the first 500 sorted files (L335) with no screening.
- Location: [tier3_cbv_kepler.py:L117](../benchmarks/tier3_cbv_kepler.py#L117) (filter at L75–80, training selection L93–101, SVD L126–129)
- Evidence: `resid = coarse_detrend(f, window_cad=2000)`. 2000 cadences × 29.4 min = 40.8 d, but Q17 has about 1,560 cadences (31.8 d), so the reflected median filter reduces to roughly a constant and the stated "remove long-timescale astrophysical drift" does not happen. Training uses the first 500 sorted files (hosts, EBs and pulsators included), and `M` rows are not variance-normalised before `np.linalg.svd(M)`.
- Why it matters: the leading singular vectors track the highest-amplitude individual stars (EBs, rotators) rather than common-mode systematics, so regressing targets on them injects or removes astrophysical signal.
- Fix: normalise each row by a robust σ, select quiet and highly correlated trainers (as PDC-MAP does), exclude KOI hosts (tier5 does), and use a filter window shorter than the span, or none.

### 10-24 🟠 Unregularised OLS over the full light curve with no transit masking
**Verification:** ✅ Verified. `np.linalg.lstsq(basis.T, f_norm)` at L150 uses every cadence with no weights, mask or prior.
- Location: [tier3_cbv_kepler.py:L150](../benchmarks/tier3_cbv_kepler.py#L150)
- Evidence: `coef, *_ = np.linalg.lstsq(basis.T, f_norm, rcond=None)` covers all cadences, in-transit included.
- Why it matters: this is the classic noise-injection and signal-removal failure that PDC-MAP's Bayesian priors were introduced to fix. The transits themselves pull the fit.
- Fix: mask known or flagged transits during the fit, and add a prior or ridge (or robust IRLS).

### 10-25 🟡 Cache key ignores `--n-training`; cleanup logic is dead; duplicate hosts cause redundant work
**Verification:** ✅ Verified. The cache name at L329 has no trainer count. The glob at L487 is `*.npy`, while the CBV file is `.npz` (L338). The JSON has 199 raw H-UMI rows over 129 KICs, 41 of which repeat. Sibling files share names because the tag is `f"{pl['id']}_{mode}"`. Sibling detrended arrays are identical, so the overwrites are redundant rather than corrupting. TLS jobs stay per planet, so there is no result collision here (unlike 10-28).
- Location: [tier3_cbv_kepler.py:L329](../benchmarks/tier3_cbv_kepler.py#L329)
- Evidence: `cbv_path = CACHE / f"cbv_q15_k{args.n_cbv}.npz"`, so `--skip-build` silently reuses CBVs built with any number of trainers. The cleanup loop `if npy.name.startswith("cbv_")` only looks at `*.npy`, but the CBV file is `.npz` (L487–491). Among the 199 planets, 41 KICs appear more than once. Their `t_/f_/det_` files are re-written with identical content, possibly by concurrent workers (L360–372, L207–208).
- Fix: include the trainer count and quarter in the cache name, dedupe by KIC before detrending, and delete the dead branch.

**Improvements:** delete `N_CBV`/`N_CBV_TRAINING` or use them as the argparse defaults. Reuse `torchflat.cbv` (tier5) instead of a second CBV implementation. Report per-planet paired changes.

**Paper / referee relevance:** R1/R2 — the raw-mode results are the cleanest **blind** detection comparison in this batch, and they favour biweight in TLS: biweight 39/199, welsch 36, UMI 35, H-UMI 30. The box-MES ranking (H-UMI 64, UMI 58, biweight 47, welsch 44) comes from the known-ephemeris statistic. R3 — stratifying the raw results by KOI T14 gives:

| T14 | n | H-UMI MES / TLS | UMI MES / TLS | biweight MES / TLS | welsch MES / TLS |
|---|---|---|---|---|---|
| < 3 h | 75 | 29 / 21 | 27 / 25 | 27 / 26 | 25 / 25 |
| 3–6.6 h | 100 | 29 / 9 | 25 / 10 | 15 / 13 | 17 / 11 |
| > 6.6 h | 24 | 6 / 0 | 6 / 0 | 5 / 0 | 2 / 0 |

No method TLS-detects any long-duration planet on this 31.8-d quarter, and 71/199 planets have P > 16 d with 0 TLS detections for any method. R10 — Kepler LC PDCSAP DR25, Quarter 17.

---

## `benchmarks/tier3_core_variants.py` — 303 lines — untracked

**Role:** Scores four H-UMI configurations on the 100-planet "Q15" cohort: baseline, `n_harmonics=3`, `kepler_prefit=True`, and both combined. Each is scored by box MES and blind TLS. Output: `results/tier3_core_variants.json`.

**Walkthrough:**
- `L1–15` Docstring. `L16–47` Imports and constants: `KEPLER_DIR`, `RESULTS_DIR` (no `mkdir`), `Q15_DATE` (Q17), `MES_THRESHOLD`, and `VARIANT_KWARGS` mapping to `{"n_harmonics": 3}`, `{"kepler_prefit": True}` and both.
- `L53–58` `_get_device`. `L61–73` `detrend(t, f, variant_kwargs)`: `hierarchical_detrend(..., cadence_minutes=29.4, **variant_kwargs)`, segment ids zeros.
- `L76–100` `compute_mes` (copy of 10-1's `compute_mes_at_known`). `L103–124` `_tls_worker` (copy; SDE ≥ 7 and 1% period match). `L127–152` `load_planets` (copy; live fetch). `L155–163` `load_lc` (copy).
- `L166–299` `main`: GPU warm-up on the first planet (L180–182). It loops planets × variants with timing, MES and TLS job queuing (index-aligned). Then it runs the TLS Pool (10), summarises, writes JSON and prints a table (which breaks if any field is `None`).
- `L302–303` entry point.

**Issues:**

### 10-26 🟠 The script no longer runs its variants: the kwargs were removed from `hierarchical_detrend`, the errors are swallowed, and a re-run overwrites the saved result
**Verification:** ✅ Verified. The signature at hierarchical.py L1676–1697 has no `n_harmonics` or `kepler_prefit` and no `**kwargs`. A repo-wide grep (excluding `.venv`) finds both names only in this script. The `except Exception` at L203–205 skips both the row and the TLS job, so the summary and JSON would be baseline-only. The stored JSON (2026-04-24 10:28) shows A = baseline (41/21) and G 40/20 with median MES 6.21.
- Location: [tier3_core_variants.py:L44](../benchmarks/tier3_core_variants.py#L44) (swallowed at L203–205)
- Evidence: `"A_multi_harmonic": {"n_harmonics": 3}` and `"G_kepler_prefit": {"kepler_prefit": True}`, but the current signature (hierarchical.py L1676–1697) has neither parameter, and the repo contains no other reference to them. Docs §8.2 says "All Tier 3 changes have been reverted." `except Exception as e: print(f"  {variant} fail ..."); continue`.
- Why it matters: the stored JSON (A identical to baseline; G: 40 MES, 20 TLS, median MES 6.21) cannot be regenerated. Running the script today would write a baseline-only JSON over it. The docs still cite the script and artifact as evidence.
- Fix: archive the script alongside a git ref or patch of the reverted code, or delete it and mark the JSON as historical. At minimum, fail on `TypeError`.

### 10-27 🟡 Fourth copy of the load/MES/TLS helpers; no `RESULTS_DIR.mkdir`
**Verification:** ✅ Verified. L37 has no `mkdir`. The helpers are functional copies of tier1_improvements L310–405 but not byte-identical: `compute_mes` drops `n_in`, and `_tls_worker` inlines `tls_blind_detection`.
- Location: [tier3_core_variants.py:L37](../benchmarks/tier3_core_variants.py#L37)
- Evidence: `RESULTS_DIR = Path(__file__).parent / "results"` with no `mkdir`, unlike the sibling scripts. `compute_mes`, `_tls_worker`, `load_planets` and `load_lc` are verbatim copies of tier1_improvements L310–405.
- Fix: import them from a shared module.

**Improvements:** if the experiment is kept, turn the variants into feature flags in the library behind a test so the result stays reproducible.

**Paper / referee relevance:** none directly (H-UMI internals). The cohort caveats in 10-2 and 10-3 apply.

---

## `benchmarks/tier5_cbv_validation.py` — 397 lines — untracked

**Role:** Uses the library prototype `torchflat.cbv` (SVD basis from 200 random non-host Q17 trainers, K = 8) as a pre-pass to H-UMI on the 100-planet cohort. It compares box MES, TLS SDE and depth error against plain H-UMI. Output: `results/tier5_cbv.json`.

**Walkthrough:**
- `L1–13` Docstring ("N quiet Kepler Q15 trainer stars"). `L14–46` Imports: **module-level `import torch`**, `KEPLER_DIR`, `RESULTS_DIR.mkdir`, `Q15_DATE` (Q17), thresholds, `N_TRAINERS 200`, `K_BASIS 8`, `SEED 20260425`.
- `L49–74` `load_planets` (live fetch; `kepid.lstrip("0")`). `L77–85` `load_lc`.
- `L88–102` `pick_trainer_files`: `list(KEPLER_DIR.glob(...))` (not sorted), `random.Random(seed).shuffle`, excludes the cohort's host KICs, takes the first 200.
- `L105–142` `build_basis_from_trainers`: loads trainers (≥ 1000 points) and uses the longest time grid as reference. Each trainer is interpolated only within its own [t0, t−1] range, and those cadences are marked valid, including cadences interpolated across internal quality gaps. The matrix goes to `cuda` and into `build_cbv_basis(k=8)` (cbv.py: median-normalise, mean-centre, NaN → 0, `torch.linalg.svd`, top-k rows of Vh; no variance normalisation).
- `L145–153` `detrend_baseline`: H-UMI at 29.4 min, device hard-coded to `"cuda"`.
- `L156–182` `detrend_cbv_then_humi`: `np.interp` of each basis row onto the target grid (edge values extrapolated), `cotrend` (normal equations + 1e-8 ridge, no constant column, all finite cadences), then H-UMI.
- `L185–208` `compute_mes` (copy). `L211–233` `_tls_worker` (loads `.npy`, TLS 0.5 d to max(20, 1.5P)).
- `L236–393` `main`: builds the basis, then Stage 1 runs per planet: save `t_<kic>.npy`, run both variants (MES, save `det_<variant>_<kic>.npy`, queue a TLS job keyed `"<variant>::<kic>"`). Stage 2 runs the TLS Pool (8). Results are attached by that key, summarised (MES/SDE counts over `len(per_planet)`, median |depth − koi_depth|/koi_depth %) and written to JSON; the cache is cleaned; a table and deltas are printed.
- `L396–397` entry point.

**Issues:**

### 10-28 🟠 TLS results collide for multi-planet hosts; a planet can be scored with a sibling's search grid
**Verification:** ✅ Verified. The key `f"{vname}::{pl['id']}"` (L294) uses the KIC, and results are written at L311 and read at L319–320. `tier5_cbv.json` has 100 rows, 61 unique KICs and 39 duplicate rows. No host has more than one distinct `baseline_tls_period`. KIC 3832474 (P = 143.21/60.32/29.16 d) shows 10.027 d (baseline) and 10.044 d (cbv) for all three siblings.
- Location: [tier5_cbv_validation.py:L294](../benchmarks/tier5_cbv_validation.py#L294) (stored at L311, read at L319–320)
- Evidence: `tls_jobs.append((f"{vname}::{pl['id']}", pl["period"], ...))` and `tls_results[r["pid"]] = r`. `pl['id']` is the KIC; the cohort has 61 unique KICs for 100 planets. `per_max = max(20.0, period_pub * 1.5)` (L224) differs per sibling. In the JSON every sibling shares one `baseline_tls_period`; for example KIC 3832474 (P = 143.2, 60.3 and 29.2 d) all show 10.027 d, from whichever job finished last.
- Why it matters: a planet whose own period is outside the stored run's `period_max` is counted as missed regardless of detrender. TLS work is also duplicated (39 redundant searches per variant).
- Fix: key by row index. Better, run TLS once per star with a common `period_max` and score each sibling against it (or mask siblings, 10-3).

### 10-29 🟠 "Quiet trainers" is not implemented; the basis is again built from unscreened PDCSAP with no variance normalisation
**Verification:** ✅ Verified. `pick_trainer_files` (L88–102) applies only a host-KIC exclusion. `build_cbv_basis` (cbv.py L49–59) median-normalises, mean-centres and zero-fills, with no σ scaling. `valid[i, valid_t] = True` (L136) spans each trainer's full [t0, t−1] range. `list(KEPLER_DIR.glob(...))` is unsorted before the seeded shuffle (L91–93).
- Location: [tier5_cbv_validation.py:L3](../benchmarks/tier5_cbv_validation.py#L3) (selection L88–102, interpolation L130–136)
- Evidence: docstring "Builds a non-iterative SVD-based CBV basis from N quiet Kepler Q15 trainer stars", but `pick_trainer_files` shuffles all Q17 files with no variability cut. `build_cbv_basis` only median-normalises and mean-centres (cbv.py L49–59). `valid[i, valid_t] = True` covers cadences interpolated across quality gaps. The unsorted `glob` order also makes the seeded shuffle filesystem-dependent.
- Why it matters: the same objections as 10-22 and 10-23 apply. The negative result (MES 41 → 36, SDE 21 → 18, depth error 16.7% → 20.8%) is not evidence that cotrending cannot help.
- Fix: select trainers by low robust RMS and high mutual correlation, normalise rows by σ, use SAP flux, mark gap-interpolated cadences invalid, and `sorted()` before shuffling.

### 10-30 🟡 Hard-coded `"cuda"` device and top-level torch import
**Verification:** ✅ Verified. `device="cuda"` appears at L137–138, L148–151 and L171–180, and `import torch` is at module level (L31). Because the TLS pool uses `spawn`, each of the 8 workers also re-imports torch when it re-imports the main module, which adds start-up time and memory.
- Location: [tier5_cbv_validation.py:L137](../benchmarks/tier5_cbv_validation.py#L137) (also L31, L148–151, L171–180)
- Evidence: `flux_t = torch.tensor(flux_matrix, device="cuda")`. The repo `.venv312` torch is CPU-only (docs §6.3), so the script crashes there, unlike the siblings that use `_get_device()`.
- Fix: reuse `_get_device()`.

**Improvements:** add a transit-masked, iterative CBV fit (the `cbv.py` docstring already defers it). Compare against the MAST CBVs as an oracle.

**Paper / referee relevance:** none directly. If cotrending is mentioned in revision, cite the Kepler PDC papers and state that PDCSAP is already cotrended.

---

## `benchmarks/multi_sector_tess.py` — 362 lines — untracked

**Role:** Stitches the first 200 TICs (by TIC string) observed in ≥ 5 of TESS sectors 6–12 (5–7 sectors, 155–185 d span). It injects a b = 0 LD transit at P = 20/30/50 d with depth 0.3% or 1% and compares H-UMI, UMI, biweight and welsch on depth error and box-MES detection. Output: `results/multi_sector_tess.json`.

**Walkthrough:**
- `L1–16` Docstring: "Tests … Depth recovery accuracy, MES-based detection, TLS detection" (TLS is never run; 10-32).
- `L17–46` Constants: external `BASE_DIR` (missing; 10-12), `SECTORS` "6"–"12", `METHODS`, `DEPTHS [0.003, 0.01]`, `PERIODS [20, 30, 50]`, `DURATION_H = 5.0`, LD [0.4, 0.2], `MES_THRESHOLD 7.1`.
- `L49–63` `find_multi_sector_tics(n_target, min_sectors=5)`: parses the TIC from the file stem, keeps TICs with ≥ `min_sectors` files, sorts lexicographically and takes the first `n_target`.
- `L66–96` `load_stitched_lc`: per sector applies the 3455 quality mask, requires ≥ 500 points, divides by the per-sector median, then concatenates and time-sorts. There is no segment bookkeeping.
- `L99–114` `inject_transit`: inc = 90°, same a/R★ formula (T14 = 3.04/3.47/4.12 h at P = 20/30/50 d for rp² = 0.003).
- `L117–168` Device, detrenders (H-UMI 2-min defaults; UMI 0.5 d; wotan 0.5 d) and the CPU worker.
- `L171–200` `compute_metrics`: box MES with a 5-h window; `rel_err_pct` vs rp².
- `L203–358` `main`: for each TIC it stitches (skips < 1000 points), skips `period > 0.6·span` (never triggers), sets `epoch = t0 + 0.3P` and injects both depths (silent `except … continue`). It saves `t_{tag}` and `f_{tag}` per task (`t` duplicated 6× per TIC), runs the GPU loop and CPU pool, cleans `multi_sector_tmp`, aggregates by (P, depth, method), writes JSON and prints.
- `L361–362` entry point.

**Issues:**

### 10-31 🟠 5-h window vs 3.0–4.1 h injected transits: the headline P = 50 d depth advantage is partly a window-fill artefact (severity adjusted: was 🔴)
**Verification:** ✅ Verified mechanism; severity reduced to 🟠. batman gives in-window (5 h) median model depths of 0.89/1.00/1.08 rp² at P = 20/30/50 d. Re-scoring `per_run.depth_rec` against those references gives 0.3%-depth errors for H-UMI 25.8/22.2/14.8% and biweight 47.0/45.1/42.3%, against the stored rp²-referenced 33.8/22.1/9.5% and 52.8/45.0/38.0%. The P-trend is partly artificial, and "4× lower than biweight at P = 50 d" is really ≈2.9×. The qualitative H-UMI > UMI > welsch > biweight ordering survives, so this is an overstated ratio, not an invalid claim. The residual confound is the window mismatch in 10-14.
- Location: [multi_sector_tess.py:L44](../benchmarks/multi_sector_tess.py#L44) (a/R★ L106, window L180–184)
- Evidence: `DURATION_H = 5.0` with `params.a = max(5.0, 15.0 * (period / 3.0) ** (2.0 / 3.0))`, giving window-fill fractions of about 61% (P20), 69% (P30) and 82% (P50). H-UMI's 0.3%-depth error falls 33.8 → 22.1 → 9.5% across P20 → P50, tracking the fill fraction. Docs item 11 says "depth error 4× lower than biweight at P=50d".
- Why it matters: absolute errors are not interpretable, and cross-method ratios mix detrender behaviour with how much out-of-transit flux sits in the window. The H-UMI 0.65-d vs 0.5-d window mismatch (10-14) and missing gap segmentation across ~1-d sector joins (10-13) also bear directly on this comparison.
- Fix: use the model-derived T14 or in-transit set (see 10-10) and matched windows, and pass `detect_gaps` segment ids.

### 10-32 🟠 Docstring promises TLS detection; the script only computes known-ephemeris box MES
**Verification:** ✅ Verified. There is no `transitleastsquares` import or call; `contextlib` and `io` are imported (L20–21) but unused. One correction: spans are 155.6–184.6 d, so the number of transits is about 8–9 at P = 20 d, 5–6 at P = 30 d and **3–4 at P = 50 d**, not "6–9". Detection rates at 0.3% depth are 90.5–95.5%.
- Location: [multi_sector_tess.py:L8](../benchmarks/multi_sector_tess.py#L8)
- Evidence: L8–11 "Tests whether H-UMI works correctly on stitched multi-sector data: … MES-based detection, TLS detection". There is no TLS import or call anywhere in the file.
- Why it matters: readers of the docs (item 11, "H-UMI wins every long-period shallow cell") may take these as blind detections. At known ephemeris with 3–9 transits (3–4 at P = 50 d), the detection rates saturate at 90–99% for all methods.
- Fix: add a blind TLS/BLS search with a period grid out to span/2, or correct the docstring.

### 10-33 🟡 Ineffective guard and silent injection failures
**Verification:** ✅ Verified. The guard at L232 needs span < 83 d to trigger at P = 50 d, but the minimum span is 155.6 d. The `except Exception as e: continue` is at L240–241, and L245 saves `t_stitched` for each of the 6 (P, depth) tasks.
- Location: [multi_sector_tess.py:L232](../benchmarks/multi_sector_tess.py#L232)
- Evidence: `if period > span * 0.6: continue` never triggers (span 155–185 d), and it would not guarantee two transits in the data anyway because of gaps. `except Exception as e: continue` (L240–241) hides batman errors. `t_stitched` is saved once per (P, depth) task.
- Fix: count the in-data transits from the model; log failures; save `t` once per TIC.

**Improvements:** share `load_stitched_lc` with `crowded_field_blending.py` (identical code). Record TESSMAG and CDPP per TIC.

**Paper / referee relevance:** R3 — the injected durations (3.0–4.1 h) are ordinary. This test addresses long *periods*, not long *durations*. R2/R7 — the cohort is the first 200 TIC strings near the southern CVZ, with no magnitude record. R10 — TESS SPOC 2-min PDCSAP, sectors 6–12, per-sector median-normalised.

---

## `benchmarks/crowded_field_blending.py` — 443 lines — untracked

**Role:** A synthetic crowding test. It pairs each multi-sector target with another TIC observed in the same sector set, injects a 0.5% LD transit at P = 5 d into the target and blends in `c ×` the neighbour flux (c = 0, 0.3, 1, 3). It measures recovered depth versus the diluted expectation for the four methods. Output: `results/crowded_field_blending.json` (191 targets).

**Walkthrough:**
- `L1–23` Docstring: blend model `f_obs = (f_t + c·f_n)/(1+c)`, contamination levels 0/23/50/75% ("TESS-bulge-like").
- `L24–53` Constants: external `BASE_DIR` (10-12), `SECTORS`, `METHODS`, `CONTAMINATION`, `PERIOD 5.0`, `DEPTH_TRUE 0.005`, LD, `MES_THRESHOLD`, `RNG_SEED 20260424`.
- `L56–59` `a_over_rstar(P)`: the shared a/R★ formula (21.09 at 5 d). `L62–68` `compute_t14_hours(P, depth, a_rs)`: b = 0 first-to-last contact. `L71` `T14_H` = 1.94 h, used consistently as the window (the correct approach, unlike 10-10).
- `L74–93` `find_multi_sector_tics`: groups by sector-set key and takes the first `n_target` by TIC string.
- `L96–124` `load_stitched_lc` (verbatim copy of multi_sector).
- `L127–142` `pair_targets_with_neighbors`: seeded `random.Random`, a partner with an identical sector key (only among the 200-TIC pool; 9 targets have no partner).
- `L145–159` `inject_transit` (b = 0). `L162–167` `blend_flux`.
- `L170–221` Device, detrenders and worker (copies).
- `L224–259` `compute_metrics`: window T14; `depth_expected = depth_true/(1+c)`; relative error, signed bias (ppm) and MES.
- `L262–439` `main`: for each pair it loads both light curves, interpolates the neighbour onto the target grid (median fill outside), sets `epoch = t0 + P·U(0.1, 0.4)` (seeded) and injects into the target. For each c it blends, saves `.npy` and creates tasks. It then runs the GPU and CPU stages, cleans up, aggregates (n, detections, median MES, median signed/absolute bias, median rel err, expected depth), writes JSON and prints (raises `TypeError` if `median_rel_err_pct` is `None`, L437).
- `L442–443` entry point.

**Issues:**

### 10-34 🟠 "Expected depth" is rp²/(1+c), not the limb-darkened observable, so signed bias and rankings depend on the reference
**Verification:** ✅ Verified, with corrected magnitudes. batman gives a median in-T14 model depth of 1.112 rp² and 1.119 rp² over the T14 window (≈5,600 ppm), not 1.13 rp²/5,650 ppm. I re-scored `per_run` against 5,595/(1+c) ppm. At c = 0 the median signed losses are H-UMI −290, UMI −428, biweight −498 and welsch −379 ppm, and the median relative errors are 5.2/7.7/8.9/6.8%. At c = 3 they are 8.7/16.2/19.8/19.1%. The low-c ranking flips **in H-UMI's favour**, and the c = 3 ratio of 2.3× survives unchanged. The docs' "absolute bias 4× lower (32 vs 124 ppm)" becomes ≈2.3× (−117 vs −273 ppm).
- Location: [crowded_field_blending.py:L249](../benchmarks/crowded_field_blending.py#L249)
- Evidence: `depth_expected = meta["depth_true"] / (1.0 + meta["c"])` with `depth_true = 0.005 = rp²`. For u = (0.4, 0.2), b = 0, the in-transit median depth is about 1.12 rp² (≈ 5,600 ppm). At c = 0 the JSON gives median bias +305 (H-UMI), +167 (UMI), +97 (biweight) and +216 ppm (welsch). Against the true observable, **every** method loses ≈ 290–500 ppm, and biweight's "smallest bias" is actually the largest depth loss.
- Why it matters: the docs' "2.3× better depth recovery than biweight at 75% contamination" compares errors against an offset reference. The sign and ranking at low c flip once the reference is corrected (at c = 3 the ratio survives: about 9% vs 20%).
- Fix: compute the reference from the injected model (`median(1 − model)` over the window) / (1 + c).

### 10-35 🟠 The blend model does not scale neighbour noise with brightness, and the label "TESS-bulge-like" is unsupported
**Verification:** ✅ Verified. `blend_flux` (L162–167) blends median-normalised PDCSAP of an arbitrary partner, and the docstring L20 says "TESS-bulge-like". Sectors 6–12 are southern ecliptic fields (the cohort is CVZ-adjacent), not the bulge. No CROWDSAP-style correction step exists.
- Location: [crowded_field_blending.py:L167](../benchmarks/crowded_field_blending.py#L167) (docstring L20)
- Evidence: `return (f_target + c * f_neighbor) / (1.0 + c)`, where `f_neighbor` is another star's median-normalised PDCSAP (already crowding-corrected by SPOC). Its relative noise is whatever that star has, not ∝ 1/√(c·F).
- Why it matters: the blended relative noise is √(σt² + c²σn²)/(1+c) rather than the photon-limited value. At c = 3 this mostly tests variability contamination by a random star, not realistic dilution. The real pipeline would also apply CROWDSAP correction, which this model omits.
- Fix: state that it is a variability-contamination test. Alternatively scale the neighbour's residual noise by 1/√c and add a correction step using a mis-estimated CROWDSAP.

### 10-36 🟡 Fragile print and a restricted neighbour pool
**Verification:** ✅ Verified (pool part). The print crash is theoretical only: `rel_err_vs_expected_pct` is `None` only if `depth_expected <= 0`, which cannot happen (0.005/(1+c) > 0), and `summary[key][m]` is already `None`-guarded at L432–434. The neighbour-pool restriction is confirmed. All 200 multi-sector TICs loaded in `multi_sector_tess.json`, and the 9 missing from `crowded_field_blending.json` have sector sets that no other TIC in the pool shares. All 191 neighbours are drawn from the same 200.
- Location: [crowded_field_blending.py:L437](../benchmarks/crowded_field_blending.py#L437)
- Evidence: `f"{s['median_rel_err_pct']:>8.1f}%"` raises if the value is `None`. Neighbours come only from the same first-200 TIC pool (L93, L136), so 9/200 targets are dropped.
- Fix: guard the format; draw neighbours from all TICs with the same sector key.

**Improvements:** `compute_t14_hours` and `a_over_rstar` should become the shared injection helper for every script in this batch. Report per-target paired bias differences.

**Paper / referee relevance:** if crowding robustness enters the revision, the reference-depth issue (10-34) must be fixed first. R13/R15 — the 5000-ppm injection with a/R★ = 21 at 5 d again implies a dense star (ρ★ ≈ 5 ρ☉). R10 — TESS SPOC 2-min PDCSAP, sectors 6–12.

---

## `benchmarks/crowdsap_kepler_validation.py` — 268 lines — untracked

**Role:** Re-stratifies cached detrended arrays from `real_planet_tls_recovery.py` (`results/tls_real/cache/`) by the Kepler Q17 `CROWDSAP` header value into HIGH (≥ 0.95), MED (0.85–0.95) and LOW (< 0.85) bins. It computes known-ephemeris box MES and depth error per method. Output: `results/crowdsap_kepler.json` (426 hosts).

**Walkthrough:**
- `L1–19` Docstring: "724 confirmed-planet KICs from Section 2 (Kepler Q15 cohort)" and "cleanest test of the Section 9.4 synthetic-contamination claim on real targets".
- `L20–44` Constants: `CACHE`, `RESULTS_DIR`, `KEPLER_DIR`, `Q15_DATE` (Q17), `METHODS`, `MES_THRESHOLD`, `BINS` (HIGH upper edge 1.01).
- `L47–84` `load_planet_metadata`: reads the KIC set from `real_planet_tls_recovery.json` (`mission == "kepler"`: 642 hosts, 867 planets), live-fetches the KOI table and keeps the **first** KOI per KIC (`if kic in meta: continue`).
- `L87–100` `lookup_crowdsap(kic)`: finds the Q17 file only and reads `CROWDSAP` from the extension-1 header (the correct HDU).
- `L103–139` `compute_mes_from_cache`: loads `time_kepler_<kic>.npy` and `det_<method>_kepler_<kic>.npy`, then applies the box-MES formula.
- `L142–264` `main`: optional `--max-planets`. For each host with a CROWDSAP value it computes MES and depth per method, bins the results, computes the CROWDSAP distribution percentiles (crashes if there are no rows), writes JSON and prints.
- `L267–268` entry point.

**Issues:**

### 10-37 🟠 Stratifying PDCSAP by CROWDSAP does not test dilution, and the "confirmation" claim does not follow from the numbers
**Verification:** ✅ Verified. The JSON bins are HIGH 388 (342 with MES), MED 31 (28) and LOW 7 (6). H-UMI/biweight depth errors are 21.2/38.1, 17.7/40.2 and 31.4/34.3%. Docs §9.4.1 adds that MED "exactly match[es] the synthetic prediction at c≈0.3", but the synthetic c = 0.3 row is a tie (H-UMI 5.9% vs biweight 5.8%; with the corrected reference, 5.7% vs 9.7%). The claimed match does not hold under either reference.
- Location: [crowdsap_kepler_validation.py:L13](../benchmarks/crowdsap_kepler_validation.py#L13) (bins L40–44)
- Evidence: the cached arrays are H-UMI/wotan outputs of PDCSAP flux, which PDC has already corrected for crowding using CROWDSAP/FLFRCSAP. The results:

  | Bin | n | H-UMI depth error | biweight depth error | Ratio |
  |---|---|---|---|---|
  | HIGH | 342 | 21.2% | 38.1% | 1.8× |
  | MED | 28 | 17.7% | 40.2% | 2.3× |
  | LOW | 6 | 31.4% | 34.3% | 1.1× |

  Docs item 13 nevertheless reads the MED bin as "the same 2.3× advantage … synthetic prediction confirmed on real data".
- Why it matters: the advantage is present without crowding and shows no trend with CROWDSAP. The LOW bin has no statistical power. The depth error is measured against `koi_depth` (model depth at minimum), not an observable box depth. The claim should be withdrawn.
- Fix: test the residual effect of crowding (e.g. SAP flux with vs without the CROWDSAP correction), report bootstrap confidence intervals per bin, and compare ratios across bins.

### 10-38 🟠 Silent cohort attrition and a wrong docstring count
**Verification:** ✅ Verified. `real_planet_tls_recovery.json` has 642 unique Kepler KICs (867 planets; 152 multi-planet hosts) and 724 hosts in total with TESS. All 642 have cached `time_kepler_<kic>.npy`. The 216 without a Q17 FITS file have cached t0 between 169.5 and 809.6 BKJD, so they come from Q2 SC, Q5 or Q9. The 426 with a Q17 file all start at BKJD 1559.2. Docs §9.4.1 misattributes the drop to missing cached arrays.
- Location: [crowdsap_kepler_validation.py:L89](../benchmarks/crowdsap_kepler_validation.py#L89) (also L58–59, L73–74)
- Evidence: `candidates = list(KEPLER_DIR.glob(f"kplr{int(kic):09d}*{Q15_DATE}*.fits"))`. The source cohort has 642 Kepler hosts; 724 is the Kepler + TESS total. 216 hosts' cached arrays come from Q2/Q5/Q9 (t0 ≈ 170–810 BKJD), so they have no Q17 file and are silently dropped, leaving n = 426. Only the first KOI per host is kept (152 hosts have more than one planet).
- Why it matters: one third of the cohort is lost without a log line, and the output is not the "724-planet" set the docstring advertises.
- Fix: read CROWDSAP from the same quarter as the cached array (look it up from the time range), count and report the drops, and keep one row per planet or state the host-level selection.

### 10-39 🟡 No uncertainties, fragile empty-case handling, n = 6 LOW bin
**Verification:** ✅ Verified. `BINS` is at L40–44, and `cs_arr.min()` at L212 raises `ValueError` on an empty array. The LOW bin has 7 planets, 6 of them with MES, and every method detects 1. The `mp` shadowing is cosmetic because this script never imports `multiprocessing`.
- Location: [crowdsap_kepler_validation.py:L43](../benchmarks/crowdsap_kepler_validation.py#L43) (also L210–212)
- Evidence: `("LOW", 0.0, 0.85)` holds 7 planets (6 with MES). `cs_arr.min()` raises on an empty cohort. The local variable `mp` in the print loop (L258) shadows the conventional `multiprocessing` alias.
- Fix: binomial or bootstrap CIs, merge MED and LOW, and guard the empty case.

**Improvements:** read period, epoch and duration from the source JSON (extend it to store them) instead of re-querying the archive.

**Paper / referee relevance:** R2/R7 — cross-matching the 426 hosts with the Q17 `KEPMAG` header (median Kp 14.6) gives box-MES detection counts by magnitude:

| Kp | n with MES | H-UMI | UMI | biweight | welsch |
|---|---|---|---|---|---|
| < 13 | 57 | 29 | 24 | 23 | 20 |
| 13–14 | 76 | 31 | 23 | 20 | 17 |
| 14–15 | 120 | 41 | 32 | 29 | 27 |
| ≥ 15 | 123 | 34 | 30 | 27 | 27 |

The ordering holds in every magnitude bin, but it is a known-ephemeris statistic, not blind detection (compare the TLS ranking in 10-22's relevance note). R10 — Kepler LC PDCSAP DR25, Q17. The dropped third uses Q2 (short-cadence, 1-min; verified from the cached time arrays), Q5 and Q9.

---

## Result files in `benchmarks/results/` (structure and summary numbers only) — all untracked

| File | Generator | Generated | Top-level keys | Records |
|---|---|---|---|---|
| `tier1_improvements.json` (280 KB) | tier1_improvements.py | 2026-04-23 17:59 | generated, n_planets = 100, mes_threshold, variants, summary, per_run | 600 (100 × 6) |
| `tier1_long_period.json` (1.7 MB) | tier1_stress_tests.py | 2026-04-22 18:26 | generated, scenario, n_stars = 200, injection_configs, methods, summary, per_run | 2400 |
| `tier1_grazing.json` (2.2 MB) | same | 18:28 | same | 3200 |
| `tier1_eccentric.json` (1.7 MB) | same | 18:30 | same | 2400 |
| `tier1_multi_planet.json` (0.9 MB) | same | 18:30 | same | 800 |
| `tier2_flare.json` / `tier2_cosmic.json` (1.3 MB each) | tier2_robustness.py | 2026-04-22 18:41 / 18:43 | + transit, configs | 3200 each |
| `tier3_cbv_kepler.json` (644 KB) | tier3_cbv_kepler.py | 2026-04-22 19:34 | + q15_date, n_training_stars = 500, n_cbvs = 5, sde_threshold, delta_cbv_minus_raw | 1592 (199 × 2 × 4; one planet failed to load) |
| `tier3_core_variants.json` (167 KB) | tier3_core_variants.py (code since reverted) | 2026-04-24 10:28 | as tier1_improvements | 400 |
| `tier5_cbv.json` (57 KB) | tier5_cbv_validation.py | 2026-04-25 08:53 | n_planets = 100, n_trainers = 200, k_basis = 8, summary, per_planet | 100 |
| `multi_sector_tess.json` (2.4 MB) | multi_sector_tess.py | 2026-04-24 11:40 | n_tics = 200, min_sectors, periods, depths, duration_h = 5, … | 4800 |
| `crowded_field_blending.json` (1.8 MB) | crowded_field_blending.py | 2026-04-24 12:47 | n_tics = 191, contamination_levels, t14_h = 1.940, a_over_rstar = 21.09, … | 3056 |
| `crowdsap_kepler.json` (180 KB) | crowdsap_kepler_validation.py | 2026-04-25 08:38 | n_planets = 426, bins, crowdsap_distribution, summary, per_planet | 426 |
| `tier4a_shape_aware.json`, `tier4b_autocorr.json` | shape_aware_validation.py, autocorr_penalty_validation.py (other batch) | 2026-04-24 | per_planet-style | 100 each |

None of the files contain `NaN` or `Infinity` tokens.

**Summary numbers:**
- **tier1_improvements**: MES detections / TLS detections / median MES:
  - baseline 41 / 21 / 5.88
  - A 41 / 21 / 5.88 (MES differs for 25/89 planets; 10-1)
  - B 40 / 20 / 5.81
  - G 39 / 19 / 6.01
  - AG 39 / 18 / 6.01
  - ABG 39 / 18 / 6.01

  Median depth bias vs koi_depth is −95 to −122 ppm. `avg_detrend_ms` baseline 21.7 includes warm-up (10-7). Of the 37 planets with P > 16 d, none is TLS-detected.
- **tier1_long_period** (Kepler Q17), detection % at MES ≥ 7.1 / median error %:

  | P | H-UMI | UMI | biweight | welsch |
  |---|---|---|---|---|
  | 5 d | 69.5 / 79.5 | 64.0 / 80.5 | 63.5 / 82.6 | 63.5 / 84.1 |
  | 10 d | 92.0 / 23.4 | 94.5 / 26.0 | 95.5 / 29.7 | 95.0 / 28.2 |
  | 15 d | 96.0 / 5.5 | 95.5 / 5.7 | 96.0 / 6.0 | 96.0 / 5.4 |
- **tier1_grazing**, detection % (b = 0.30 → 0.95):

  | Method | b 0.30 | b 0.70 | b 0.85 | b 0.95 |
  |---|---|---|---|---|
  | H-UMI | 82.5 | 78.5 | 68.5 | 29.5 |
  | UMI | 78.0 | 74.0 | 65.0 | 24.0 |
  | biweight | 79.5 | 73.5 | 62.5 | 21.0 |
  | welsch | 78.0 | 73.5 | 64.0 | 22.5 |

  Median errors rise from 58–62% to 93–95% for all methods (10-10).
- **tier1_eccentric**: detection 82.5/81.0/74.5% (H-UMI) and 79.5/76.0/69.5% (biweight) for e = 0/0.3/0.5. Median errors 48–52% → 85–87%.
- **tier1_multi_planet**: inner planet H-UMI 83.5%, biweight 80.5%; outer planet 80.0% vs 78.0%.
- **tier2_flare**: detection % for none → 50 flares is H-UMI 80.5 → 80.5, UMI 79.0 → 78.5, biweight 78.5 → 78.5, welsch 76.5 → 77.5. Median MES falls H-UMI 36.8 → 27.9, UMI 36.2 → 25.5, biweight 33.3 → 26.7, welsch 35.0 → 28.3.
- **tier2_cosmic**: detection % for none → 200 spikes is H-UMI 82.0 → 80.0, UMI 79.5 → 77.5, biweight 78.5 → 77.5, welsch 79.0 → 76.5. Median MES falls UMI 35.9 → 30.8 and biweight 34.4 → 33.5.
- **tier3_cbv_kepler** (TLS / MES detections of 199):

  | Mode | H-UMI | UMI | biweight | welsch |
  |---|---|---|---|---|
  | raw | 30 / 64 | 35 / 58 | 39 / 47 | 36 / 44 |
  | cbv | 28 / 54 | 32 / 42 | 31 / 32 | 31 / 33 |
- **tier3_core_variants**:
  - baseline 41 MES / 21 TLS, 2.39 ms
  - A identical to baseline
  - G 40 / 20, median MES 6.21, 14.6 ms
  - AG 40 / 20
- **tier5_cbv**: baseline 41 MES, 21 SDE, median depth error 16.7%. cbv_humi 36 MES, 18 SDE, 20.8%.
- **multi_sector_tess** (median error %, 0.3% depth, H-UMI / UMI / biweight / welsch): P20 33.8 / 41.1 / 52.8 / 44.4; P30 22.1 / 31.5 / 45.0 / 36.5; P50 9.5 / 20.9 / 38.0 / 29.2. At 1% depth all methods are within 4–18% error and 97–99% detection. At 0.3% depth detection is 90.5–95.5% for all methods.
- **crowded_field_blending**, median signed bias (ppm):

  | c | H-UMI | UMI | biweight | welsch |
  |---|---|---|---|---|
  | 0 | +305 | +167 | +97 | +216 |
  | 3 | +32 | −73 | −124 | −115 |

  Median rel err at c = 3: H-UMI 4.4%, UMI 6.6%, biweight 10.2%, welsch 9.7%. Detection 93–99% throughout.
- **crowdsap_kepler**: CROWDSAP median 0.998; 8.9% of hosts below 0.95 and 1.6% below 0.85. Bin sizes HIGH 388, MED 31, LOW 7. MES detection in HIGH: H-UMI 36.3%, UMI 29.2%, biweight 26.6%, welsch 24.6%.

**Issues:**

### 10-40 🟡 Leftover scratch directories and misnamed cache artefact
**Verification:** ✅ Verified. `results/tier1_tmp/` and `results/tier2_tmp/` exist and are empty. `results/tier3_cache/cbv_q15_k5.npz` (54 KB, 2026-04-22 19:26) is the only file in its directory.
- Location: [results/tier3_cache/cbv_q15_k5.npz](../benchmarks/results/tier3_cache/cbv_q15_k5.npz)
- Evidence: empty `results/tier1_tmp/` and `results/tier2_tmp/` directories remain. The CBV cache is named `q15` but holds Q17 vectors built with the flawed pipeline of 10-22/10-23.
- Fix: delete the empty dirs and the stale cache, or rename it `q17` with the trainer count.

---

## Cross-file observations

- **Massive duplication.** The following are copy-pasted:
  - `_get_device` (7×; all scripts except tier5 and crowdsap. *Verification: corrected from 8×*)
  - `detrend_umi` / `detrend_humi` / `detrend_wotan` / `_wotan_worker` (5×, plus H-UMI-only variants in tier1_improvements, tier3_core_variants and tier5. *Corrected from 6×*)
  - the box-MES block (9×: `compute_metrics`, `compute_mes`, `compute_mes_at_known`, the MES block inside `tls_worker`, `compute_mes_from_cache`)
  - the TLS worker (4×)
  - the live KOI loader (5×)
  - `load_lc` (3×, plus `load_kepler_file` in tier3_cbv_kepler), `load_tess` (2×), `load_stitched_lc` (2×)
  - `inject_transit` with the a/R★ formula (4×)

  One `benchmarks/_common.py` with (a) loaders, (b) `detrend(method, t, f, window, cadence)` using `detect_gaps`, (c) `inject(P, rp, b, e, ω, ρ★, LD) → (flux, model, T14)` and (d) `box_snr(t, f, in_mask)` would remove several hundred lines. It would also have prevented 10-1, 10-10, 10-13 and 10-14 from spreading.
- **Inconsistent settings across compared methods:** H-UMI 0.65 d / cval 3.0 vs UMI 0.5 d / cval 5 vs wotan 0.5 d (10-14); segment ids zeros vs wotan break_tolerance 0.25 d (10-13); generic LD (TESS 0.4/0.2, Kepler 0.6/0.2); the TESS quality bitmask 3455 is undocumented in every copy.
- **"MES" naming.** Every script calls median_out − median_in × √n_in / (1.4826·MAD) at the known ephemeris "MES" and uses Kepler's 7.1σ threshold. It is a white-noise box SNR with no red-noise term and no search, so it is not comparable to Kepler TPS MES and is not a detection. Rename it (e.g. `snr_known`) and pair it with blind searches and false-alarm calibration.
- **Hard-coded external paths:** `D:/TorchFlat/data/kepler` (6 scripts); `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_{6..12}` (4 scripts, **now missing**); the `<celix-python>` venv (docs §6.3). Combined with results that are all untracked, every TESS-based number in this batch is currently unregenerable (10-12).
- **Live catalog dependence** (5 scripts, 10-6) with no stored snapshot.
- **Seeds:** stochastic parts are seeded (tier2 `default_rng(42)`, crowded `20260424`, tier5 `20260425`). tier5's shuffle depends on unsorted `glob` order. Deterministic selection everywhere else uses "first N sorted", which is reproducible but not random or representative.
- **Statistics:** no script reports confidence intervals or paired tests. With n = 100–200, a binomial σ is about 3–5 percentage points, so most "wins" of 1–6 points in docs §3–4, 8 are within noise. Per-star pairing (McNemar, or the Wilcoxon signed-rank test on MES) is available and cheap.
- **Mislabelled quarter** (10-2) propagates into docs, figure captions (`fig11_tier1_stress`, `fig12_tier2_robustness` via docs) and cache names.
- **Output overwrite semantics:** every script writes a fixed path unconditionally. A failed or empty run clobbers prior evidence (10-12, 10-26).
- **Dead or obsolete scripts:** `tier3_core_variants.py` (API reverted); `tier3_cbv_kepler.py` is superseded by `tier5_cbv_validation.py` plus `torchflat/cbv.py`; tier1 variants A/B/G are negative, and A is buggy. Keep them only as archived negative results with their caveats.

**Paper / referee relevance (batch-level):**
- **R1/R2:** these benchmarks do not provide the magnitude-spanning blind injection–recovery the referee asks for. The one blind experiment (TLS on 199 real Q17 planets) ranks biweight ≥ welsch ≥ UMI > H-UMI.
- **R3:** no injected duration exceeds 4.1 h. Among real planets with T14 > 6.6 h, no method achieves a TLS detection on Q17.
- **R4:** UMI is the least robust method to upward contamination here (10-18).
- **R9/R17:** all depth and MES metrics here are differential (median_out − median_in, after median normalisation), so a constant −451 ppm baseline offset cancels in them. None of these scripts tests the effect of the offset on a normalised detection statistic.
- **R10:** TESS SPOC 2-min PDCSAP (sectors 1 and 6–12; the Celix sector-1 header shows `spoc-5.0.10`, TIMEDEL 2 min) and Kepler PDCSAP DR25 (LC Q17 "2013131215648" and LC Q5/Q9 elsewhere; the local "Q2" files are **short-cadence** `_slc` only).
- **R13/R15:** 3000 ppm is labelled "super-Earth on a Sun-like star" (≈ 6 R⊕ in reality), and the a/R★ scaling implies ρ★ ≈ 5 ρ☉ rather than a Sun-like star.

---

## Verification summary

Adversarial verification on 2026-09-22 (read-only). Every cited line was re-read in the source. The JSON summary numbers were recomputed from `benchmarks/results/*.json`. The FITS headers checked were Q17 `QUARTER`/`KEPMAG`/`CROWDSAP` and TESS `PROCVER`/`TIMEDEL`. The astropy/wotan/torchflat call sites were inspected, and two numerical checks were run on toy inputs: the astropy LombScargle coefficient order, and batman in-window median depths. No GPU code, detrenders or benchmarks were run.

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 10-1 | 🔴 High | ✅ Verified | astropy θ = [offset, sin, cos]. The toy test shows the script's subtraction leaves most of the sinusoid (RMS 6.6e-3 of 7.0e-3). |
| 10-2 | 🟠 Medium | ✅ Verified | FITS `QUARTER = 17`, 31.78 d, 1,556 cadences. Preprint L431 says Q17. |
| 10-3 | 🟠 Medium | ✅ Verified | 100 rows / 61 KICs; 37 with P > 16 d, none TLS-detected. |
| 10-4 | 🟠 Medium | ✅ Verified | Figure corrected: G is −2/−2 (docs agree); only AG/ABG are −2/−3. |
| 10-5 | 🟠 Medium | ✅ Verified | `layer1_informed` NaNs `~valid_mask` (L1353–1357). |
| 10-6 | 🟠 Medium | ✅ Verified | 5 scripts use a live nstedAPI query with no snapshot. |
| 10-7 | 🟡 Low | ✅ Verified | 21.66 ms (no warm-up) vs 2.39 ms (with warm-up) for the same baseline. |
| 10-8 | 🟡 Low | ✅ Verified | All dead items and the docstring mismatch confirmed. |
| 10-9 | 🟡 Low | ✅ Verified | Tested: Python NaN emits `NaN`; `np.float32` raises "Circular reference". |
| 10-10 | 🔴 High | ✅ Verified | batman in-window median depth is 0 at b = 0.95 and e = 0.5, and 0.49 rp² at P = 3 d, b = 0. |
| 10-11 | 🟠 Medium | ✅ Verified | Median over T14 is 1.12 rp². Also no LC exposure-time supersampling for Kepler. |
| 10-12 | 🔴 High | ✅ Verified | Celix has no `sector_N` dirs. Traced: tier1/tier2 write `n_stars: 0`; multi_sector/crowded write `n_tics: 0`. |
| 10-13 | 🟠 Medium | ✅ Verified | Index windows with zero segment ids; wotan `break_tolerance` 0.25 d; `pipeline.py` itself uses `detect_gaps`. |
| 10-14 | 🟠 Medium | ✅ Verified | Defaults 0.65 d / cval 3.0 (L1681/L1684) vs 0.5 d everywhere else. |
| 10-15 | 🟡 Low | ✅ Verified | Corrected: the odd file is a Q2 **short-cadence** file detrended by H-UMI with a 29.4-min cadence assumption. |
| 10-16 | 🟡 Low | ✅ Verified | Silent `except` returns un-injected flux (L104–108). |
| 10-17 | 🔴 High | ✅ Verified | 54% window fill puts the median at the in/out boundary. Absolute values are invalid; cross-level deltas are less affected. |
| 10-18 | 🟠 Medium | ✅ Verified | MES drops confirmed (UMI −29.6% flares, −14.3% spikes). Wording corrected: the preprint does not claim asymmetry helps with flares; the docs §4.1 claim is the unsupported one. |
| 10-19 | 🟠 Medium | ✅ Verified | Epoch drawn inside the config loop; star-0 epochs differ per level. |
| 10-20 | 🟠 Medium | ✅ Verified | √0.003·109.1 = 5.98 R⊕. |
| 10-21 | 🟡 Low | ✅ Verified | One rise cadence; single-exponential decay; mask discarded. |
| 10-22 | 🟠 Medium | ✅ Verified | PDCSAP used for trainers and targets; docs concede "CBV-on-CBV". |
| 10-23 | 🟠 Medium | ✅ Verified | Nuance: the filter output is a heavily attenuated ramp, not exactly constant. No row scaling or trainer screening. |
| 10-24 | 🟠 Medium | ✅ Verified | Unmasked, unweighted `lstsq` over all cadences. |
| 10-25 | 🟡 Low | ✅ Verified | 41 of 129 KICs repeat; overwrites are identical and results do not collide. |
| 10-26 | 🟠 Medium | ✅ Verified | Removed kwargs cause a `TypeError`, which is swallowed; a re-run would write a baseline-only JSON. |
| 10-27 | 🟡 Low | ✅ Verified | No `mkdir`. The helpers are functional, not byte-identical, copies. |
| 10-28 | 🟠 Medium | ✅ Verified | 39 duplicate keys; every sibling group shares a single TLS period. |
| 10-29 | 🟠 Medium | ✅ Verified | No quiet-trainer cut; unsorted glob; gap-interpolated cadences marked valid. |
| 10-30 | 🟡 Low | ✅ Verified | Hard-coded `"cuda"` and a module-level torch import, which is re-imported in each spawn worker. |
| 10-31 | 🟠 Medium (was 🔴) | ✅ Verified | Re-scored against the model observable: P50 is 14.8% vs 42.3% (≈2.9×, not 4×). The ordering survives. |
| 10-32 | 🟠 Medium | ✅ Verified | No TLS in the script. Corrected: 3–4 transits at P = 50 d (not 6–9). |
| 10-33 | 🟡 Low | ✅ Verified | Guard needs span < 83 d but the minimum span is 155.6 d. |
| 10-34 | 🟠 Medium | ✅ Verified | Numbers corrected (1.12 rp², losses 290–500 ppm). The corrected reference favours H-UMI; the c = 3 2.3× ratio survives; "4× lower bias" becomes ≈2.3×. |
| 10-35 | 🟠 Medium | ✅ Verified | Neighbour noise is not scaled with brightness; the sectors are not bulge fields. |
| 10-36 | 🟡 Low | ✅ Verified | Pool restriction confirmed (9 unique sector keys). The print crash is unreachable. |
| 10-37 | 🟠 Medium | ✅ Verified | HIGH 1.8×, MED 2.3×, LOW 1.1×. The synthetic c = 0.3 row is a tie, so the "exact match" claim fails. |
| 10-38 | 🟠 Medium | ✅ Verified | 216 of 642 hosts have Q2 SC/Q5/Q9 cache and no Q17 file; the 426 kept are all Q17. |
| 10-39 | 🟡 Low | ✅ Verified | LOW bin n = 7 (6 with MES); `cs_arr.min()` raises on an empty array. |
| 10-40 | 🟡 Low | ✅ Verified | Empty tmp dirs and the q15-named `.npz` exist. |

**Counts:** 40 issues. 40 ✅ Verified, 0 ❌ Refuted, 0 ⚠️ Unclear. Final severity: 🔴 4 (10-1, 10-10, 10-12, 10-17), 🟠 23, 🟡 13. One severity adjustment: 10-31 from 🔴 to 🟠.

**Spot-check corrections made in place:**
- LS grid oversampling is ≈64×, not 22× (tier1_improvements walkthrough).
- The odd tier1 long-period Kepler star is Q2 short cadence (walkthrough and 10-15).
- 10-4 figures: G is −2 MES and −2 TLS.
- 10-32: number of transits.
- 10-34: LD reference is 1.12 rp²; losses are 290–500 ppm.
- tier1_long_period table: welsch P5 is 84.1 and UMI P10 is 26.0.
- tier2_flare: UMI "none" median MES is 36.2.
- Cross-file duplication counts: `_get_device` 7×, detrenders 5×, `load_lc` 3×.
- R10 lines: Q2 files are SC.
- 10-18: preprint attribution.

I also re-checked about 5 walkthrough statements per file (line ranges, defaults, constants and behaviour) and found them correct apart from these. Line counts (560/460/393/511/303/397/362/443/268) are correct. Every function and top-level constant in all nine scripts is covered by a walkthrough entry.

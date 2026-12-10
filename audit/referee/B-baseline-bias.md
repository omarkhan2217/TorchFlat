# Cluster B: Baseline offset and detection statistics (R9, R17)

> Scope: referee items **R9** and **R17** (R9's "comment 10" is the Section 4.5 comment, which is R17 here). Manuscript: `overleaf/v2/preprint.tex`, the version the referee reviewed. This is triage plus a revision plan. No manuscript, bib, figure or code file was changed. Every number below was recomputed on 2026-09-23 with CPU-only scripts in [`_scratch/`](_scratch/) (prefix `B_`), using stored April caches and synthetic data. The exact commands are in the Evidence appendix. Audit findings 02-2, 02-22, 02-27, 06-24, 08-2, 08-3 and 16-5 were used as leads and then re-verified here.

## Summary

- **The "−451 ppm constant offset" is really ≈ −0.40 σ per light curve.** Here σ is that light curve's per-cadence noise. The offset is set by the estimator, so it is not a fixed number. The asymmetric weights put the IRLS fixed point above the centre of the noise distribution. The Gaussian offset coefficient at α = 2, c = 5 and 5 iterations is k = 0.408 (0.429 when converged). Measured values: k = 0.403 on 200 TESS S6 null light curves, 0.399 on 82 TESS hosts and 0.387 on 642 Kepler hosts. On TESS S6 the log–log slope of |offset| against σ is 0.995 [0.979, 1.004]. In ppm the offset runs from about −40 (bright Kepler) through −209 (T < 9) and −483 (T = 10–11) to −8,450 (T = 14–16). The paper's −451 ppm is a **population median**: the S6 null median here is −444 ppm. The offset also grows with residual stellar variability inside the window (synthetic 1 % rotator at σ = 1000 ppm: −1671 ppm vs −399 ppm with no variability; on S6, a quarter of light curves have k > 0.5 and a tenth k > 1.8 relative to the white noise) and changes along a light curve wherever σ changes. The paper's "−7,240 ppm on variables" is **not** evidence of a variability effect: that class is selected by raw std/median > 1 % ([test_systematic.py:L117-L123](../../benchmarks/test_systematic.py#L117)), which faint stars pass on white noise alone, and −7240 ppm is 0.43 × its median detrended std of 16,900 ppm, i.e. the same k·σ law. On the 200 S6 nulls, the 25 light curves whose biweight-detrended std exceeds 1 % (22 of them from white noise) have a median offset of −7412 ppm = 0.40σ (`B_rc2`) (corrected on referee-check).
- **The library applies no correction.** `umi_detrend` returns `flux/trend` without renormalising it. The only "lookup table" is a constant keyed by α (`UMI_BIAS_PPM`), used only by the opt-in `cli --bias-correct`. The manuscript says it is "indexed by variability amplitude"; it is not. Every repo detection benchmark silently divides by the global median before TLS, MES or LRT. That is why the stored detection results are clean and why the April log reports "TLS silently fails".
- **Effect on detection statistics depends on whether the search fits the baseline** (verified analytically and numerically):
  - **BLS** (Kovács; astropy) and **median-referenced MES** are exactly invariant to the global offset.
  - **Fixed-baseline matched filters** (any SES/MES computed on y − 1 without re-estimating the baseline, e.g. `torchflat.ld_detector`; not SPOC TPS as such, which median-normalises and whitens the flux first, so the global part would be removed there; TPS internals not verified, see TODO) (corrected on referee-check) acquire an H0 mean of **k·√(N_tr·n_d)**, which grows as √(number of transits). Measured on raw UMI output: 9.66 at P = 3 d, T14 = 3 h (predicted 9.72) and 23.7 at P = 0.5 d. In a search, 200 of 200 stars exceed 7.1, against 79 of 200 for biweight.
  - **TLS 1.32** (default dy = std(y)) ties its χ² to a baseline of exactly 1, so transits shallower than ≈ k·σ·√(P/T14) (≈ 2.0σ at k = 0.41, P = 3 d, T14 = 3 h) are never fitted and SDE becomes uncalibrated (corrected on referee-check). A 1000 ppm transit at σ = 1000 ppm gives SDE 8.2 at no offset, 10.8 at −0.1σ, 19.8 at −0.2σ and **0 / NaN at −0.41σ** (one synthetic realisation per cell). Null runs return SDE = 0 once the offset reaches 0.1σ (and in 1 of 2 seeds at 0.05σ).
- **After global renormalisation the UMI null is zero-mean, but it is not unit-variance, and it is wider than biweight's.** The per-trial box-statistic SD is 5–11 % larger than biweight's (paired medians 1.055 / 1.090 / 1.114 at P = 1 / 3 / 7 d). Null search maxima are +0.45 to +0.54 higher (Wilcoxon p = 5.5e-12 and 9.8e-16) (corrected on referee-check). False alarms at 7.1 are not significantly different at n = 200 (86 vs 81 of 200; 6 vs 1 discordant, McNemar p = 0.13), a test with little power for a 5–11 % SD difference; separately, red noise dominates the false-alarm rate for every method: about 40 % of stars exceed 7.1 with a white-noise σ (corrected on referee-check: the earlier "because" was a causal over-reach). The TLS SDE null (median-normalised) is **not** inflated: 6.15 ± 2.16 for UMI against 6.35 ± 2.28 for biweight, with SDE ≥ 7 in 17.5 % vs 24.0 % (McNemar p = 0.024).
- **Global renormalisation does not remove the time-variable part.** A σ step from 500 to 2000 ppm leaves a 590–640 ppm step. On a rotating variable, the offset is phase-coherent and creates spurious box signals at P_rot and its harmonics. The search maximum is **54 vs 29 for biweight** at 1 % amplitude with P_rot = 2 d, and 14.2 vs 7.6 at P_rot = 4.3 d.
- **Proposed fix, prototyped and validated on CPU:** inside the estimator, after the IRLS loop, set `location −= k(α,c,n_iter)·σ_upper`, using the upper-RMS the kernel already computes. The CPU replica reproduces the cached GPU output to 2e-6. Results with the fix:
  - It removes most of the global offset: the median residual is −0.02σ on 70 real TESS/Kepler light curves (per-star p10…p90 −0.05σ…+0.04σ) and ≤ 0.011σ on synthetic data. For fixed-baseline statistics this residual still grows as 0.02–0.05·√n_in, so a final median renormalisation is still needed (corrected on referee-check).
  - It removes the σ-step artefact (≤ 30 ppm).
  - It removes the variability-induced spurious signals in the synthetic rotator test: 30.7 vs biweight 28.8.
  - It slightly increases the typical time-variable part on real data (median 3-h RMS 0.69 → 0.73 of the white 3-h error on TESS, 0.43 → 0.51 on Kepler) while reducing its p90 (`B_e`) (added on referee-check).
  - Cost: about 1.3–2.6 points of depth preservation at depth ≈ σ (recovered fraction 0.831 → 0.805 in `B_d2`, 0.887 → 0.870 in `B_d`; biweight 0.786) (corrected on referee-check: 0.831 → 0.805 is 2.6 points, not 1.5–2). The fix still needs a unit test, kernel changes (CUDA plus the hand-maintained HIP copy) and a GPU null experiment.
- **Decisions for the author:**
  - **D1.** Fix strategy: in-estimator k·σ_upper (recommended) vs per-segment median renormalisation only.
  - **D2.** Whether the corrected estimator becomes the default. If it does, every UMI table and figure must be regenerated, because the paper's depth metric shifts by about 1–3 points under the local correction (corrected on referee-check) and not at all under renormalisation alone.
  - **D3.** Whether to keep α = 2 as the default given the variable-star behaviour.
  - **D4.** Whether to describe UMI as the 5-iteration estimator (k = 0.408) or iterate to convergence (k = 0.429). The aggressive mode (α = 10, c = 2.5) is far from converged at 5 iterations (k = 1.64, vs 9.02 after 200 iterations and 9.48 at true convergence after ≈1,800 iterations; `B_rc3`) (corrected on referee-check).
  - **D5.** Where the new null experiment runs. The S6 FITS used for the paper are gone. Sector 1 (15,889 local SPOC 2-min files, with TESSMAG and CDPP in their headers) and local Kepler Q5 are available. `D:/TorchFlat/data/kepler` also holds Q9 and Q17 long-cadence files (13,673 / 16,474 / 44,604 files for Q5 / Q9 / Q17, checked via the `QUARTER` header), which allows a multi-quarter arm for the N_tr scaling (added on referee-check).

---

### R9: "constant systematic offset of −451 ppm"

**Referee-check:** ✅ Would satisfy — replacing "constant −451 ppm" with the −kσ law (k = 0.408 analytic, reproduced by independent quadrature in `B_rc3`; 0.39–0.40 measured on TESS and Kepler), giving it by magnitude, deleting the nonexistent variability-indexed table and redrawing Fig. 6 in σ units fully answers R9 (which only points to R17's characterisation). This holds provided the corrections made below are carried into the text: the paper's "−7240 ppm on variables" is the same noise law on faint stars and must not be presented as a variability effect; the equation numbers are (2)–(4); the post-correction residual is 0.02σ median, not "< 0.03σ" per star. The new Fig. 6 panel must also come from a committed script.

- **Over-claim check (referee-check):** (i) The proposed §4.1 rewrite attributed −7240 ppm to variability; fixed in action 6. (ii) Variant A's "residual offset is below $0.03\sigma$" holds only for the median, since the per-star p10 is −0.05σ; fixed. (iii) The response-letter line "was the median over our TESS sample" asserts a provenance that cannot be reproduced (no script writes `bias_ppm`); fixed. (iv) Otherwise the wording makes no detection claims.
- **Referee asks:** R9 points to the Section 4.5 comment (R17) about UMI introducing "a constant systematic offset of −451 ppm into the detrended light curves". It implicitly asks us to justify or correct that characterisation wherever it appears.
- **Manuscript location** (all v2):
  - [preprint.tex:L216-L224](../../overleaf/v2/preprint.tex#L216) (§2.4): "The asymmetry introduces a constant systematic offset of $-451$~ppm on flat TESS-like stars, well below the per-cadence noise floor ($\sim 1000$~ppm for stars at TESS magnitude $\sim$12 …). This offset persists in phase-folded depth measurements and may affect absolute depth estimates … A bias correction lookup table is provided in the software."
  - [preprint.tex:L239](../../overleaf/v2/preprint.tex#L239): "$\alpha = 1.0$ for variable star surveys where bias matters."
  - [preprint.tex:L266-L268](../../overleaf/v2/preprint.tex#L266): "while bias grows linearly. An aggressive setting of $\alpha = 10$, $c = 2.5$ … at the cost of $-1857$~ppm bias."
  - [preprint.tex:L280-L283](../../overleaf/v2/preprint.tex#L280) (Fig. 6 caption): "Right: systematic bias increases linearly with $\alpha$. The $-451$~ppm bias at $\alpha=2.0$ is below the TESS noise floor ($\sim$1000~ppm)."
  - [preprint.tex:L375-L376](../../overleaf/v2/preprint.tex#L375) (Fig. 1 caption): "at the cost of increased bias."
  - [preprint.tex:L492-L502](../../overleaf/v2/preprint.tex#L492) (§4.1): "$-451$~ppm on quiet stars and approximately $-7240$~ppm on stars with intrinsic photometric variability exceeding 1\% … reduces the bias to $-2$~ppm … A bias correction lookup table indexed by variability amplitude is provided in the software for intermediate cases."
  - [preprint.tex:L549-L560](../../overleaf/v2/preprint.tex#L549) (§4.5; see R17).
  - [preprint.tex:L639-L641](../../overleaf/v2/preprint.tex#L639) (Conclusion, future work item 1).
- **Category:** text edit; figure (Fig. 6 right panel); code change (shared with R17); re-analysis of existing data (done here).
- **What already exists:**
  - *Source of −451 ppm.* The only source is `bias_ppm` in [results/asymmetry_10k_stars.json](../../results/asymmetry_10k_stars.json) (`{"1.0": -2, "1.5": -209, "2.0": -451, "2.5": -687, "3.0": -896}`), which was committed in `ebd7cba`. No script in the repo writes this file ([02-umi-and-kernels.md](../02-umi-and-kernels.md), 02-2 verification). [benchmarks/validate_asymmetry.py:L207-L226](../../benchmarks/validate_asymmetry.py#L207) computes the same quantity (median over stars of `median(det) − 1`), but the saved [asymmetry_validation_2k.json](../../results/asymmetry_validation_2k.json) has no `bias_check` block. The number is **plausible as a population median**: 200 S6 no-injection UMI light curves give a median of **−444 ppm** (p10…p90: −5,230…−156 ppm; `B_b`). The −1857 ppm figure (L268) equals the 5-iteration k = 1.636 for α = 10, c = 2.5 times the same typical σ ≈ 1.1×10³ ppm, and −451 = 0.408 × 1.1×10³. So every "bias" number in the paper is k(α)·σ_typ.
  - *−7240 / −2 ppm.* Category medians in [results/systematic_analysis.json](../../results/systematic_analysis.json): normal −340, EB −1473, variable −7240 at α = 2; α = 1 gives −2 (normal) and −41 (variable). The "−2 ppm" in L499 is the quiet-star value, not the variable-star value (06-24). The paper's "−451 ppm on quiet stars" (L492) also disagrees with the file's own quiet-star value of −340 ppm (n = 200). *Referee-check correction:* the "variable" class (n = 100) is defined as raw std/median > 1 % ([test_systematic.py:L117-L123](../../benchmarks/test_systematic.py#L117)), not as intrinsic variability. Its median detrended std is 1.69 % (0.43σ law: 7240/16,900 = 0.43, see 07-43), which is the white-noise level of T ≳ 14 targets (σ_cad ≈ 21,000 ppm at T = 14–16 in `B_i`). On the 200 S6 nulls, the 25 light curves with biweight-detrended std > 1 % (22 of them with white p2p noise > 1 %) have a median offset of −7412 ppm and offset/std = 0.40 (`B_rc2`). So −7240 ppm is the noise-proportional offset of faint stars, not a variability-specific one (corrected on referee-check).
  - *Mechanism in code.* The fallback is at [torchflat/umi.py:L164-L191](../../torchflat/umi.py#L164). It uses the median start, s = 0.6745·upper-RMS, u_eff = α·u for u < 0, and 5 bisquare IRLS steps, with no tolerance and **no correction or renormalisation**. It returns `flux / trend` at [L216-L221](../../torchflat/umi.py#L216). The fused kernel is identical: [torchflat/csrc/umi_kernel.cu:L202-L244](../../torchflat/csrc/umi_kernel.cu#L202), plus the hand-maintained HIP copy compiled on ROCm, [torchflat/csrc/build/umi_kernel_hip.cpp:L135-L164](../../torchflat/csrc/build/umi_kernel_hip.cpp#L135) (corrected on referee-check: the IRLS loop closes at L163 and the output is written at L164) (loader: [_kernel_loader.py:L206](../../torchflat/_kernel_loader.py#L206)). The CPU replica reproduces cached GPU `det_umi` to 1.6e-6 (TESS) and 4e-7 (Kepler) (`B_e`), so the conclusions apply to the kernel used for the paper. The working-tree diff of `umi.py` changes memory handling only.
  - *Sign.* Downward residuals are cut at −c·s/α = −1.69σ and upward residuals at +3.37σ. The weighted mean therefore sits **above** the centre, the trend is too high, and `flux/trend` sits **below** 1.
  - *Magnitude and scaling* (`B_d` §A–B, `B_b`, `B_i`). Population k (Gaussian, c = 5, 5 iterations; converged in brackets): α = 1.5 → 0.188 (0.191), 2 → 0.408 (0.429), 2.5 → 0.622 (0.688), 3 → 0.812 (0.956); α = 10, c = 2.5 → 1.636 (9.48 at true convergence; the 9.02 in `B_d` is after 200 iterations, `B_rc3`) (corrected on referee-check). Finite-window white noise at 2-min (W = 361) gives k = 0.399–0.406 for σ = 100 to 10,000 ppm, so it is strictly proportional to σ. Kepler 30-min (W = 25) gives k = 0.381. Real data:

    | Sample | n | Median offset (UMI rel. to biweight) | Median k = −offset/σ_cad | Slope of log\|offset\| vs log σ |
    |---|---:|---:|---:|---:|
    | TESS S6 null | 200 | −439 ppm | 0.403 | 0.995 [0.979, 1.004] |
    | TESS hosts | 82 | −880 ppm | 0.399 | 1.025 |
    | Kepler hosts | 642 | −118 ppm | 0.387 | 0.950 |

    By magnitude (TESS S6 null, Tmag from MAST TIC): T 6–9: σ_cad 470 ppm, offset −209 ppm; T 9–10: 779, −333; T 10–11: 1199, −483; T 11–12: 2565, −1127; T 12–13: 5211, −2116; T 13–14: 10,143, −4092; T 14–16: 21,055, −8451. Every bin has k = 0.39–0.41. Kepler Kp 8–11: −41 ppm; Kp 15–16: −185 ppm.
  - *Existing "lookup table".* [torchflat/umi.py:L18-L27](../../torchflat/umi.py#L18) holds `UMI_BIAS_PPM`, keyed by α only. It is used only in [torchflat/cli.py:L250-L269](../../torchflat/cli.py#L250) (corrected on referee-check: the subtraction is at L267–L269), behind the opt-in `--bias-correct` flag ([cli.py:L134](../../torchflat/cli.py#L134)). It adds +451 ppm to every star. That over-corrects a bright star (true offset about −40 to −200 ppm) and leaves most of the offset on a faint one (about −4000 ppm at T ≈ 13.5).
  - *Figure code.* The Fig. 6 right panel plots the hand-typed `bias_ppm` against a "TESS noise floor" line at 1000 ppm: [figures/generate_figures.py:L372-L415](../../figures/generate_figures.py#L372), specifically L379 and L402–L407.
- **Gap:** every appearance of "constant" / "−451 ppm" / "well below the noise floor" is wrong or misleading. The offset is 0.4σ per cadence, which is large once summed over a transit (see R17). The claimed variability-indexed table does not exist. Fig. 6 (right) shows a population number that cannot be regenerated.
- **Proposed action:**
  1. Replace [L216-L224](../../overleaf/v2/preprint.tex#L216) with the text below. Variant A applies if the in-estimator correction (R17, D1) is adopted; variant B if the author only renormalises.

     ```latex
     Because downward residuals are down-weighted more strongly than upward
     ones, the fixed point of Equations~(2)--(4) lies above the centre of a
     symmetric noise distribution, so the uncorrected detrended light curve
     sits below unity. For Gaussian noise the offset is
     $\Delta = -k(\alpha, c, n_{\rm iter})\,\sigma$, where $\sigma$ is the
     per-cadence noise; with $c=5$ and five iterations from the median,
     $k = 0.188$, $0.408$, $0.622$ and $0.812$ for $\alpha = 1.5$, $2$, $2.5$
     and $3$ ($k = 0.429$ at convergence for $\alpha=2$; $k=0$ for $\alpha=1$).
     The offset is therefore not constant: it scales with each star's noise
     (we measure $k = 0.40$ on TESS and $0.39$ on Kepler light curves, i.e.
     $\approx -200$~ppm at $T<9$ to $\approx -8500$~ppm at $T=14$--16, and
     $\approx -30$ to $-190$~ppm for Kepler planet hosts), it varies along a
     light curve wherever the noise level changes, and it grows with stellar
     variability (Section~\ref{sec:variable}).
     % Variant A (correction adopted):
     UMI removes it inside the estimator by subtracting
     $k\,\hat\sigma_{\rm upper}$ from the final location in every window,
     and divides each segment by its median; before that renormalisation
     the residual offset is $\approx -0.02\sigma$ (median; 10--90\% range
     $-0.05\sigma$ to $+0.04\sigma$) on real light curves
     (Section~\ref{sec:false_positive}).
     % Variant B (renormalisation only):
     \texttt{torchflat} divides each light-curve segment by its median after
     detrending, which removes the global part of the offset; the
     consequences of the remaining time-variable part for transit searches
     are quantified in Section~\ref{sec:false_positive}.
     ```

     *Referee-check corrections to this block:* the manuscript has only four numbered equations (L150 σ_upper, L169 u_eff, L175 w_i, L181 μ̂ update), so the IRLS system is Equations (2)–(4), not (3)–(5). Better still, add `\label`s and use `\eqref`. The magnitude range is −8451 ppm at T = 14–16 and −30…−185 ppm for Kepler hosts (`B_i`). Variant A now states the measured median residual rather than a per-star bound it does not meet, and makes renormalisation part of the default (see the R17 referee-check) (corrected on referee-check).

  2. [L239](../../overleaf/v2/preprint.tex#L239): replace "where bias matters" with "where the variability-dependent offset (Section~\ref{sec:variable}) matters". Add `\label{sec:variable}` to §4.1.
  3. [L266-L268](../../overleaf/v2/preprint.tex#L266): replace "while bias grows linearly … at the cost of $-1857$~ppm bias" with "while the offset coefficient $k$ grows approximately linearly (Section~2.4) … at the cost of an offset of $1.6\sigma$ after five iterations".
  4. Fig. 6 right panel ([generate_figures.py:L402-L415](../../figures/generate_figures.py#L402)): plot k(α) in units of σ. Show three series: analytic 5-iteration (0, 0.188, 0.408, 0.622, 0.812), measured on real light curves (median and IQR of per-star k), and **after correction** (≈ 0). Drop the "TESS noise floor" line. New caption, right panel: "Right: baseline offset in units of the per-cadence noise, $-k\sigma$, versus $\alpha$ (analytic Gaussian value, and median/IQR over N TESS light curves); after the in-estimator correction the median offset is $\approx0.02\sigma$ (10--90\%: $-0.05$ to $+0.04\sigma$)." (corrected on referee-check) Data for the panel come from the `B_d` §A table and a GPU re-run on the new null set (R17, E1). This retires the unreproducible `asymmetry_10k_stars.json:bias_ppm`.
  5. [L375-L376](../../overleaf/v2/preprint.tex#L375): replace "at the cost of increased bias" with "at the cost of a larger baseline offset before correction ($k=1.6$ vs.\ $0.41$)".
  6. §4.1 [L492-L502](../../overleaf/v2/preprint.tex#L492): rewrite it. *Referee-check correction:* the earlier draft sentence ("variability adds a further … offset: the median detrended level is −7240 ppm for [N] sector-6 stars with >1 % variability") repeated the paper's mislabelling. The paper's "variable" class is raw scatter > 1 % (n = 100), and its −7240 ppm follows the same 0.4σ noise law (see *−7240 / −2 ppm* above and `B_rc2`). Proposed replacement: "Residual stellar variability inside the window adds a further, time-dependent offset on top of the noise-proportional one. For a synthetic light curve with $\sigma=1000$~ppm and 1\% sinusoidal modulation at $P_{\rm rot}=2$~d, the median level is $-1671$~ppm at $\alpha=2$ (compared with $-399$~ppm without modulation and $-156$~ppm at $\alpha=1$), and $-413$~ppm after the in-estimator correction. On 200 sector-6 light curves, a quarter have offsets above $0.5\sigma$ of their white noise." Also: delete "lookup table indexed by variability amplitude"; correct "−2 ppm", which is the quiet-star value; and replace "−451 ppm on quiet stars" (the file gives −340 ppm) with the kσ law (corrected on referee-check).
  7. Code (shared with R17): replace `UMI_BIAS_PPM` with `UMI_BIAS_K = {1.0: 0.0, 1.5: 0.188, 2.0: 0.408, 2.5: 0.622, 3.0: 0.812}` for c = 5 and 5 iterations, or compute k(α, c, n_iter) once by quadrature. Remove the constant-ppm `--bias-correct` path, or route it to the new estimator.
- **Proposed stance for the response letter:** "We agree, and thank the referee: 'constant' was incorrect. The offset is a fixed fraction of each light curve's per-cadence noise (−0.41σ at α = 2), so it scales with magnitude and varies along a light curve. The −451 ppm we quoted was a population median over TESS sector-6 light curves; we reproduce −444 ppm on 200 of them, and the value in each magnitude range is now given (corrected on referee-check: provenance of the original 10k-star number cannot be reproduced). UMI now removes the offset inside the estimator [Variant B: the software now renormalises the output], and Section 2.4, Fig. 6 and Section 4.1 have been rewritten."
- **Effort:** text S (< 1 h). Fig. 6 panel S–M (analytic values are in hand; measured values come from the R17 E1 run). Code shared with R17.
- **Risks / decision points:**
  - D1/D2: the Variant A/B choice fixes the wording.
  - The "held-out 10k" provenance of Fig. 6 is itself unsupported (08-1). The replacement panel should be generated by a committed script.
  - If the author keeps the uncorrected estimator, the text must say that TLS and fixed-baseline filters need renormalised input (R17).

### R17: bias vs detection statistics, and scaling with number of transits

**Referee-check:** ⚠️ Partially — the analytic k√(N_tr·n_d) law, the BLS/median-referenced invariance, the TLS failure mode and the 200-star S6 null already answer "how does the bias affect detection statistics and how does it scale with the number of periods". Four things are still missing before the zero-mean, unit-variance part is answered.
  1. **Unit variance.** Every statistic here is normalised by the white per-cadence σ, which gives SD 1.1–1.3 and about 40 % false alarms at 7.1 for every detrender. That shows only relative inflation (5–11 %). E1 needs an arm normalised by a duration-matched noise estimate, such as the out-of-transit RMS of the T14-binned light curve or the SPOC CDPP at that duration, or by a whitened matched filter, so that "unit variance" can be tested.
  2. **Residual offset after correction.** The residual is −0.02σ median and −0.05σ at p10 (`B_e`). For fixed-baseline statistics it still gives ⟨T⟩ ≈ 0.02–0.05·√n_in: ≈ 1.4–3.0 at P = 0.5 d in one sector, and ≈ 2–5 for 13-sector TESS or 17-quarter Kepler at P = 3 d. Per-segment renormalisation must be the default, and the text must state the residual instead of claiming "zero-mean, independent of N_tr".
  3. **Scaling of the SD.** The dispersion of the statistic must be reported against N_tr, not only its mean. The corrected estimator raises the typical time-variable part (`B_e` medians), and phase-coherent residuals grow with N_tr.
  4. **E1 has not been run,** so every [TBD] is open. The proposed inverted-light-curve threshold calibration is not a valid null for an asymmetric estimator (see action 3(v)).

- **Over-claim check (referee-check):**
  - (i) "on a star with 1 % rotational modulation" described a synthetic sinusoid. Fixed.
  - (ii) "proportional to … the local curvature of the stellar signal" is not demonstrated: only amplitude was varied at one P_rot. Fixed.
  - (iii) The TLS threshold formula was wrong. Fixed; see item 1.
  - (iv) "zero-mean … independent of $N_{\rm tr}$" pre-empts E1, and for the BLS convention the mean is zero by construction. The claim is meaningful only for fixed-baseline or median-referenced statistics. Qualified.
  - (v) "[TBD; 5–11 %]" was measured on the uncorrected, renormalised estimator. The corrected estimator may differ. Flagged.
  - (vi) The lower UMI null TLS false-alarm rate (17.5 % vs 24.0 %) must not be read as a detection advantage. At a matched null false-alarm count, UMI still recovers fewer injections (0.1 % depth: 118 vs 123 of 200; see Risks). The §4.5 text should say so next to the null numbers.
  - (vii) The "TPS-style" label for fixed-baseline filters is not verified against TPS. Removed.
- **Referee asks:** UMI's baseline bias may raise false positives unless the threshold is adjusted. The paper should estimate how the bias affects detection statistics and how that effect scales with the number of orbital periods. A variable bias would complicate the interpretation of significance. Optimal detectors are built to give zero-mean, unit-variance statistics on transit-free light curves, and UMI output may break this.
- **Manuscript location:** §4.5 [preprint.tex:L546-L560](../../overleaf/v2/preprint.tex#L546): "However, the bias is a constant offset applied uniformly to all cadences, not a periodic signal … a constant offset shifts the entire baseline equally without creating the periodic structure that triggers a detection. The bias therefore affects absolute flux calibration but should not increase the false positive rate. A systematic verification using matched-filter detection on detrended light curves without injected transits would confirm this reasoning and is planned for future work." Also [L216-L224](../../overleaf/v2/preprint.tex#L216) (R9) and [L639-L641](../../overleaf/v2/preprint.tex#L639) (future work item 1).
- **Category:** re-analysis of existing data (done here); new experiment (GPU null run with the corrected estimator); code change; text edit; figure (new null-statistic figure or table).
- **What already exists** (all verified here):
  1. **Analytic effect of an offset δ = −kσ** (white noise, box of n_in = N_tr·n_d in-transit cadences, statistics signed so that a dip is positive):
     - *Fixed-baseline matched filter.* T = Σ_in (1 − y_i)/(σ√n_in). This covers any statistic that is linear in (y − 1) without a fitted or re-estimated baseline: a matched-filter SES/MES computed as a correlation of y − 1 with a template (the generic form; Jenkins 2002), and `torchflat.ld_detector.ld_matched_filter`. It does not automatically cover SPOC TPS, which median-normalises and whitens the flux before correlating; not verified (corrected on referee-check) ([ld_detector.py:L95](../../torchflat/ld_detector.py#L95), `np.sum(d * (f - 1.0) * inv_var)`). Under H0, **E[T] = k√(N_tr·n_d)** and Var[T] = 1. The bias grows with the square root of the number of transits and of the cadences per transit. For a σ-proportional offset k is the same at every magnitude, so in σ units the bias does not depend on magnitude. A constant-ppm offset δ would instead give E[T] = |δ|√n_in/σ, which is larger for bright stars. The bias alone crosses 7.1 once n_in > (7.1/0.40)² ≈ 315 cadences (`B_j`):

       | Survey | Case | E[T] |
       |---|---|---|
       | TESS, 1 sector | P = 1 / 3 / 10 d, T14 = 3 h | 18.8 / 10.9 / 6.0 |
       | TESS, 13 sectors | P = 10 / 100 d | 21.5 / 6.8 |
       | Kepler, 17 quarters, T14 = 6 h | P = 3 / 30 / 365 d | 29.4 / 9.3 / 2.7 |

     - *BLS.* Kovács, Zucker & Mazeh (2002) and astropy `BoxLeastSquares` fit the out-of-transit level, with depth = ȳ_out − ȳ_in, so they are **exactly invariant** to an additive offset (`B_g`: identical power, depth and SNR for y and y − 1000 ppm). The same holds for the repo's median-referenced MES ([tls_mes_analysis.py:L129-L141](../../benchmarks/tls_mes_analysis.py#L129)) and weighted LRT ([weighted_lrt.py:L110-L123](../../benchmarks/weighted_lrt.py#L110)). None of these grows with N_tr through the global part.
     - *TLS 1.32.* This is the installed version; the Celix venv and `.venv312` copies are identical. TLS fixes the baseline at exactly 1. The out-of-transit χ² is `Σ(1 − y)²/dy²` ([core.py:L80-L84](../../.venv312/Lib/site-packages/transitleastsquares/core.py#L80)), and the model is `1 − depth·shape` ([core.py:L68-L69](../../.venv312/Lib/site-packages/transitleastsquares/core.py#L68)) (corrected on referee-check: the residual about `1 - sigi` is on L69). By default dy = std(y) ([validate.py:L39-L40](../../.venv312/Lib/site-packages/transitleastsquares/validate.py#L39)). A trial is accepted only if its χ² beats N (`summed_residual_in_rows = datapoints`, [core.py:L46](../../.venv312/Lib/site-packages/transitleastsquares/core.py#L46)). With an offset, the no-transit χ² is N(1 + k²). *Corrected on referee-check:* std(y) is taken about the mean, so it contains the transit variance d²f(1 − f) (f = n_in/N) but not the offset. The best trial fits the in-transit level, which leaves χ² ≈ N[1 + (1 − f)k²]σ²/std(y)². That is below N only if **d²f > k²σ², i.e. d/σ > k·√(N/n_in) ≈ k·√(P/T14)**: about 2.0σ at P = 3 d, T14 = 3 h and k = 0.41, not 1.6σ. The earlier formula k(√(N/n_in) − 1) left out the transit's own contribution to the χ² and to std(y). Check with TLS 1.32 (`B_rc1`, same set-up as `B_f`, f = 0.046, 2 seeds): transits of 1.6σ and 1.8σ are never fitted (SDE 0, P NaN), while 2.2σ and 2.5σ are recovered at P = 2.998 d. If the user passes dy, TLS rescales it to unit mean ([validate.py:L18](../../.venv312/Lib/site-packages/transitleastsquares/validate.py#L18)), the χ² < N test is then never binding, and the offset instead biases the fitted depths; this case is untested. Shallower transits vanish, and null runs give "No transit were fit", SDE = 0 and P = NaN ([main.py:L203-L205](../../.venv312/Lib/site-packages/transitleastsquares/main.py#L203)). Periods where no trial is accepted are pinned at χ² = N, which compresses the spread of the signal residue (SR) and inflates SDE. The only guard is a warning when mean(y) falls outside [0.99, 1.01] ([validate.py:L25](../../.venv312/Lib/site-packages/transitleastsquares/validate.py#L25)), which UMI's offset rarely triggers. Measured (`B_f`; synthetic, 9720 two-minute cadences, σ = 1000 ppm, P = 3 d, T14 = 3 h):

       | Offset | Null SDE | SDE, 1000 ppm | SDE, 3000 ppm |
       |---|---|---|---|
       | 0 | 4.9, 4.3 | 8.18 | 9.46 |
       | −0.05σ | 0 (NaN), 4.5 | 9.00 | 9.54 |
       | −0.10σ | 0, 0 | 10.82 | 9.78 |
       | −0.20σ | 0, 0 | 19.76 | 10.60 |
       | −0.41σ | 0, 0 | **0 (NaN)** | 14.18 |
       | −0.41σ, median-renormalised | 5.04 | 8.53 | 9.52 |

       Each transit cell is a single realisation (seed 1) and each null cell has two seeds, so the SDE values are illustrative, not distributions (noted on referee-check). The April log already records this failure ([docs/HUMI-NEW-FINDINGS.md:L251-L259](../../docs/HUMI-NEW-FINDINGS.md#L251): "TLS silently fails on non-normalized flux … Fix: median-normalize in the TLS worker"). The workaround is at [tls_detection_comparison.py:L297-L301](../../benchmarks/tls_detection_comparison.py#L297).
  2. **Every stored detection result used median-normalised input:**
     - [tls_detection_comparison.py:L297-L301](../../benchmarks/tls_detection_comparison.py#L297)
     - [real_planet_tls_recovery.py:L328-L330](../../benchmarks/real_planet_tls_recovery.py#L328)
     - [tls_mes_analysis.py:L188-L190](../../benchmarks/tls_mes_analysis.py#L188)
     - [tls_lrt_detection.py:L91-L93](../../benchmarks/tls_lrt_detection.py#L91)
     - [tls_lrt_blind.py:L68-L70](../../benchmarks/tls_lrt_blind.py#L68)
     - [weighted_lrt.py:L140-L143](../../benchmarks/weighted_lrt.py#L140)
     - [itls_detection.py:L64-L66](../../benchmarks/itls_detection.py#L64)

     The library does the same only in the window extractor ([normalize.py:L25-L26](../../torchflat/normalize.py#L25), [pipeline.py:L122](../../torchflat/pipeline.py#L122)). The per-star `"detrended"` array returned by `preprocess_track_a` ([pipeline.py:L131-L134](../../torchflat/pipeline.py#L131)) is not renormalised.
  3. **Stored null runs** (200 TESS S6 stars, 2-min SPOC PDCSAP; `tls_detection/cache/null_*.npy` holds 200 × 4 methods plus time arrays; [tls_detection_merged.json](../../benchmarks/results/tls_detection_merged.json)).
     - *TLS SDE, median-normalised input* (`B_a`):

       | Method | Mean ± SD | Median | p95 | p99 | SDE ≥ 7 (Wilson 95 %) |
       |---|---|---|---|---|---|
       | UMI | 6.15 ± 2.16 | 5.63 | 10.6 | 16.1 | 35/200 = 17.5 % [12.9, 23.4] |
       | biweight | 6.35 ± 2.28 | 5.81 | 10.0 | 16.7 | 48/200 = 24.0 % [18.6, 30.4] |
       | welsch | 6.39 ± 2.75 | 5.66 | 9.9 | 17.5 | 43/200 = 21.5 % [16.4, 27.7] |

       Paired UMI − biweight: median ΔSDE = −0.16 (Wilcoxon p = 0.019). False alarms: 8 UMI-only vs 21 biweight-only (exact McNemar p = 0.024). The null false alarms cluster at short periods (median P ≈ 1.2 d, 34–37 % below 1 d) for all methods.
     - *Box statistics on the same 200 light curves* (`B_c`, `B_c2`, `B_c3`). Three conventions: FIX_RAW (baseline 1, raw output), FIX_NORM (baseline 1 after y/median), BLS (fitted baseline). σ is 1.4826·MAD per light curve. T0 is stepped in D/3; values are medians over stars of per-star moments.

       | Case | UMI FIX_RAW mean (pred k√n_in) | UMI FIX_NORM mean / SD | UMI BLS mean / SD | bw FIX_NORM mean / SD | bw BLS mean / SD |
       |---|---|---|---|---|---|
       | P 0.5 d, 3 h, n_in 3564 | **23.69** (23.80) | −0.19 / 1.08 | 0.00 / 1.25 | −0.54 / 1.05 | 0.00 / 1.22 |
       | P 1 d, 3 h, n_in 1782 | **16.75** (16.83) | −0.14 / 1.20 | 0.00 / 1.28 | −0.38 / 1.12 | 0.00 / 1.20 |
       | P 3 d, 1 h, n_in 198 | **5.58** (5.61) | −0.05 / 1.15 | 0.00 / 1.16 | −0.13 / 1.11 | 0.00 / 1.12 |
       | P 3 d, 3 h, n_in 594 | **9.66** (9.72) | −0.08 / 1.26 | 0.00 / 1.28 | −0.22 / 1.10 | 0.00 / 1.12 |
       | P 3 d, 6 h, n_in 1188 | **13.67** (13.74) | −0.11 / 1.21 | 0.00 / 1.26 | −0.31 / 0.87 | 0.00 / 0.91 |
       | P 10 d, 3 h, n_in 178 | **5.26** (5.32) | −0.05 / 1.24 | 0.00 / 1.25 | −0.13 / 1.08 | 0.00 / 1.08 |

       - Per-star regression of the UMI FIX_RAW mean on √n_in: slope 0.398 (p10 0.364, p90 0.665), against a per-star k of 0.399.
       - Paired SD(UMI)/SD(biweight), BLS convention: 1.055 / 1.090 / 1.114 at P = 1 / 3 / 7 d. Skew is indistinguishable (−0.04 vs −0.05). Both tails are heavier: P(T > 3) is 0.089 vs 0.082.
       - Search maximum over P = 0.5–13 d, T14 = 3 h, T0 step 1 h (share ≥ 7.1 with Wilson 95 %; median maximum in brackets):
         - UMI FIX_RAW: **200/200** [98.1, 100] % (26.1)
         - UMI FIX_NORM: 84/200 (5.58)
         - UMI BLS: 86/200 [36.3, 49.9] % (5.75)
         - biweight FIX_RAW: 79/200 (4.77)
         - biweight BLS: 81/200 [33.9, 47.4] % (5.16)
         - welsch BLS: 82/200 (5.39)
       - Paired BLS maxima: UMI − biweight median +0.45 (Wilcoxon p = 5.5e-12). False alarms at 7.1: 6 UMI-only vs 1 biweight-only (McNemar p = 0.125).
  4. **Time-variable offset** (`B_b`, `B_d` §C–D, `B_d2`):
     - On real data, the 3-hour-binned (UMI/biweight − 1), after its median is removed, has a median RMS of 0.49σ_3h (TESS null), 0.56 (TESS hosts) and 0.45 (Kepler). The p90 values are 9.0 / 1.44 / 2.0. This metric also includes UMI's higher trend noise (08-3), so it is an upper bound on offset variation.
     - Synthetic σ step from 500 to 2000 ppm: after global median renormalisation the halves sit at +123 and −468 ppm (+121 / −514 in a second realisation). The in-estimator correction reduces this to +6 / +30 ppm. Biweight gives +4 / +3 ppm.
     - Sinusoidal variable with 1000 ppm white noise, no transit, BLS-type search maximum (P = 0.5–10 d, T14 = 3 h, mean of 3 seeds):

       | Case | UMI raw or renormalised | UMI + local k·σ_upper | UMI + smoothed k·σ | biweight |
       |---|---|---|---|---|
       | P_rot 2 d, A 1 % | **54.1** (peak at 1.00 d = P_rot/2) | **30.7** | 54.2 | 28.8 |
       | P_rot 4.3 d, A 1 % | **14.2** | **7.5** | 13.2 | 7.6 |
       | P_rot 2 d, A 0.3 % | 9.5 | 8.9 | 9.5 | 10.9 |
       | white noise only | 4.07 / 4.45 | 4.20 / 4.81 | 4.05 / 4.56 | 3.51 / 3.92 |

       At A = 1 % (σ = 1000 ppm, P_rot = 2 d) the total median offset is −1671 ppm uncorrected (−399 ppm of it is the noise part, seen at A = 0), −413 ppm corrected and −156 ppm at α = 1 (`B_d` §D) (corrected on referee-check: the earlier text called the whole −1671 ppm "variability-driven"). The rotator runs are a mean of 3 seeds of one synthetic configuration per cell.
  5. **Prototype fix on real data** (`B_e`; raw PDCSAP from `tls_real/cache`, 30 TESS + 40 Kepler light curves, CPU replica with `location −= 0.408·σ_upper`). The offset relative to biweight went from 0.408σ to **−0.023σ** (TESS; p10…p90 −0.051…+0.014) and from 0.387σ to **−0.020σ** (Kepler). The p90 of the time-variable part fell from 1.41 to 1.31 (TESS) and from 2.73 to 1.25 (Kepler). Its median rose, from 0.69 to 0.73 (TESS) and from 0.43 to 0.51 (Kepler), which is consistent with the extra noise of a per-window k·σ̂_upper term (added on referee-check).
  6. **Depth side-effects** (`B_d2` §a; box with P = 3 d, T14 = 3 h, 5 seeds; recovered/true on the paper metric median(out) − median(in) and on the fixed-baseline metric 1 − mean(in)):

     | σ / depth | Raw UMI | Renormalised | + local k·σ | + smoothed k·σ | wotan biweight |
     |---|---|---|---|---|---|
     | 1000 / 1000 ppm | 0.831 / 1.205 | 0.832 / 0.792 | 0.805 / 0.773 | 0.829 / 0.794 | 0.786 / 0.752 |
     | 300 / 1000 ppm | 0.962 / 1.083 | 0.962 / 0.948 | 0.943 / 0.939 | 0.959 / 0.957 | 0.877 / 0.863 |
     | 3000 / 1000 ppm | 0.716 / **1.962** | 0.716 / 0.753 | 0.737 / 0.748 | 0.721 / 0.737 | 0.701 / 0.718 |

     The paper's depth metric (06: every accuracy script uses median(out) − median(in)) is unaffected by the global offset and by renormalisation. Depths measured against a baseline of 1, such as TLS `depth` or `ld_detector`, are inflated by about kσ on raw output, up to 2× in the last row. This contradicts the "offset persists in phase-folded depth" wording in L220–221 only for the paper's own metric.
- **Gap:**
  - The §4.5 argument is wrong on three counts: the offset is not constant; statistics that assume a baseline of 1 (including TLS) are biased by k√n_in or break; and the time-variable part creates periodic structure on variable stars.
  - No null analysis exists in the paper.
  - The library ships no correction, and no test catches the offset. The existing [tests/test_umi.py:L58-L71](../../tests/test_umi.py#L58) tolerates a 2 × 10⁻³ trend error at σ = 10⁻³, which hides a 0.4σ offset.
  - Null statistics with the corrected estimator, magnitude-stratified null distributions and TLS-on-raw-output numbers from real light curves have not yet been measured.
- **Proposed action:**
  1. **Code change** (recommended variant V2, "local k·σ_upper"; M):
     - [torchflat/umi.py:L18-L27](../../torchflat/umi.py#L18): replace the ppm table with `UMI_BIAS_K`, or a cached quadrature `_bias_k(alpha, cval, n_iter)`. The 5-line scipy routine is in [`_scratch/B_d_synthetic_offset_fix.py`](_scratch/B_d_synthetic_offset_fix.py), `k_population`.
     - [umi.py:L30-L41](../../torchflat/umi.py#L30): add `bias_correct: bool = True`.
     - Fallback: keep `upper_rms` (do not `del` it at [L176](../../torchflat/umi.py#L176)), and after the loop at [L191](../../torchflat/umi.py#L191) add `location = location - k * upper_rms` when `bias_correct` is set.
     - Kernel call at [L120-L123](../../torchflat/umi.py#L120): pass `float(k)`.
     - [umi_kernel.cu:L157-L170](../../torchflat/csrc/umi_kernel.cu#L157): add `const scalar_t bias_k`. At [L244](../../torchflat/csrc/umi_kernel.cu#L244) write `out_loc[tid] = location - bias_k * (scale / static_cast<scalar_t>(0.6745));`. When n_above = 0 this is negligible (≈ 1.5e-10·k, because `scale` is clamped to 1e-10 at L219–L223) rather than exactly zero (corrected on referee-check). Update the launch wrapper at [L294-L338](../../torchflat/csrc/umi_kernel.cu#L294) and [umi_ext.cpp:L9-L17](../../torchflat/csrc/umi_ext.cpp#L9). Make the identical change in the ROCm copy, [csrc/build/umi_kernel_hip.cpp:L110-L165](../../torchflat/csrc/build/umi_kernel_hip.cpp#L110) (output written at L164) and its wrapper at L167–L187 (corrected on referee-check: was L110–L162 and L167–L180).
     - Also add a per-segment median renormalisation (`renormalize="segment"`) as a guaranteed final step. *Referee-check:* make it the **default**, not optional. The in-estimator correction leaves a −0.02σ median residual (p10 −0.05σ) that a fixed-baseline statistic accumulates as √n_in (corrected on referee-check).
     - Remove the constant-ppm path in [cli.py:L133-L136](../../torchflat/cli.py#L133) and [L250-L269](../../torchflat/cli.py#L250) (corrected on referee-check), or make it set `bias_correct=True`.
     - Library hygiene outside the paper: [ld_detector.py:L95](../../torchflat/ld_detector.py#L95) should reference an out-of-transit median rather than 1.0 (02-22, 02-27).
     - Flag for the author: [pipeline.py:L44](../../torchflat/pipeline.py#L44) defaults to `asymmetry=1.5`, while the paper default is 2.0.
  2. **Unit tests** (S), in `tests/test_umi.py`:
     - `test_null_median_unbiased`: parametrise α ∈ {1, 1.5, 2, 3} and σ ∈ {1e-4, 1e-3, 1e-2}, with L = 14,400 at 2-min cadence and seed fixed. Assert `abs(nanmedian(det) - 1) < 0.03*sigma`. The prototype gives ≤ 0.011σ; the statistical error of the median is about 0.01σ.
     - `test_null_median_kepler_cadence`: W = 25, σ = 3e-4, tolerance 0.03σ. The prototype gives −0.009σ.
     - `test_sigma_step_no_offset_step`: σ from 5e-4 to 2e-3 at the midpoint. Assert each half's median is within 0.05σ_half of 1. The prototype gives +6 / +30 ppm.
     - `test_bias_correct_false_reproduces_legacy`: bit-for-bit match with the current output.
     - Extend the GPU/fallback parity test in [tests/test_kernel.py](../../tests/test_kernel.py) to `bias_correct=True`.
     - Optional, skipped without TLS: run TLS on a UMI null light curve and assert that SDE is finite and > 0.
  3. **New experiment E1: null detection statistics** (L; GPU for detrending, CPU for searches).
     - *Data.* TESS sector 1 SPOC 2-min (15,889 local files at `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/*_s0001.fits`; headers carry `TESSMAG`, `CDPP1_0`, `PROCVER` spoc-5.0.10). Draw 400 stars in each Tmag bin 7–9 / 9–11 / 11–13 / 13–15 (1,600 total), excluding TOIs. Kepler Q5 LC from `D:/TorchFlat/data/kepler`: 1,000 non-KOI stars in Kp bins.
     - *Detrenders* (0.5-d window): UMI uncorrected, UMI uncorrected with segment renormalisation, UMI corrected, wotan biweight. Welsch is optional.
     - *Statistics, reusing `B_c_null_boxstat.py` generalised to a file list and per-segment handling:*
       - (i) Per-trial FIX_RAW / FIX_NORM / BLS moments at P ∈ {0.5, 1, 2, 3, 5, 7, 10} d and D ∈ {1, 3, 6} h. Report mean against √(N_tr n_d): this is the scaling with the number of transits that the referee asks for.
       - (ii) Per-star search maxima and false-alarm fractions at 7.1, with Wilson CIs and paired McNemar against biweight.
       - (iii) TLS 1.32 on a 300-star subset per detrender, both on raw output and on corrected output, giving the SDE null and the SDE ≥ 7 fraction.
       - (iv) Offset k against Tmag / Kp, which replaces the Fig. 6 right panel.
       - (v) An empirical-threshold check: the per-detrender threshold at a fixed false-alarm fraction, and the ratio UMI/biweight. On the S6 null maxima this ratio is 1.03–1.30, depending on the target false-alarm fraction and the convention (BLS 1.025 / 1.093 / 1.304 and FIX_NORM 1.120 / 1.176 / 1.289 at a false-alarm fraction of 0.10 / 0.40 / 0.20; `B_c2`) (corrected on referee-check: was 1.09–1.30). *Referee-check caveat:* inverted light curves (2 − y) are not a symmetric null for an asymmetric estimator. Inverting before detrending turns flares into dips that UMI preferentially preserves; inverting after detrending samples the other tail of a distribution that α ≠ 1 makes asymmetric. Calibrate on the transit-free ensemble directly (the TOI/EB-cleaned S1 and Kepler nulls), and add scrambled-segment light curves as in Kepler DR25 (Thompson et al. 2018, ApJS 235, 38, DOI 10.3847/1538-4365/aab4f9, checked via Crossref) if more trials are needed.
       - (vi) *Added on referee-check:* the same statistics normalised by a duration-matched noise estimate (out-of-transit RMS of the T14-binned light curve, or header CDPP at the nearest duration) instead of the white per-cadence σ. This is the only way to test "unit variance". Report mean and SD against √(N_tr n_d) for each detrender. For fixed-baseline statistics, include the corrected estimator both with and without the final renormalisation, to show the residual 0.02–0.05σ·√n_in term.
       - (vii) *Added on referee-check:* a multi-quarter Kepler arm (the same stars in Q5, Q9 and Q17, which are available locally) so that N_tr reaches the 10²–10³ range where the √N_tr growth of any residual matters.
     - *Variability arm.* Stratify by the biweight 3-hour-binned residual RMS, or by the S1 variability flag if available, to reproduce the rotator effect on real stars.
     - *Compute.* UMI GPU at 3.4 ms/star (paper Table/Fig. 2) is under 1 min for 2,600 × 3 variants. Wotan biweight at 234 ms/star is about 10 min on one core. The numpy box search is about 0.5 s per light curve per variant: 200 × 3 took under 2 min on 11 processes here, so about 10 min for 2,600 × 4. TLS takes roughly 1–2 core-min per full-sector run. That figure is extrapolated from the synthetic runs here (23 runs of 9,720 cadences, 1–6 d, 47 s wall on 12 processes); a real-length run was not timed because the machine was shared. For 1,200 runs this is about 2–4 h on 11 cores. Total wall time is about 0.5 day including scripting.
  4. **Manuscript.** Replace §4.5 ([L546-L560](../../overleaf/v2/preprint.tex#L546)) with the text below; TBD numbers come from E1.

     ```latex
     \subsection{Baseline Offset and Detection Statistics}
     \label{sec:false_positive}

     Uncorrected, the asymmetric estimator leaves the detrended baseline at
     $1-k\sigma$ with $k\approx0.4$ for $\alpha=2$ (Section~2.4). Whether
     this matters depends on the detection statistic. Box least squares
     \citep{kovacs2002} and median-referenced multiple-event statistics fit
     or subtract the out-of-transit level and are exactly invariant to a
     constant offset. Statistics that assume a baseline of exactly unity are
     not: for a matched filter
     $T=\sum_{i\in{\rm in}}(1-y_i)/(\sigma\sqrt{n_{\rm in}})$ in white noise,
     the expectation under the null hypothesis becomes
     $\langle T\rangle = k\sqrt{N_{\rm tr}\,n_{\rm d}}$, which grows with the
     square root of the number of transits $N_{\rm tr}$ and of in-transit
     cadences per transit $n_{\rm d}$ \citep[cf.][]{jenkins2002}. On 200
     sector-6 light curves without injected signals we measure
     $\langle T\rangle = 9.7$ at $P=3$~d and $T_{14}=3$~h and $23.7$ at
     $P=0.5$~d (predicted 9.7 and 23.8), so every light curve would exceed a
     $7.1\sigma$ threshold \citep{jenkins2002b}. TLS \citep{hippke2019tls}
     also references its $\chi^2$ to a baseline of unity (with its default
     uncertainties $\sigma_y={\rm std}(y)$): in our synthetic tests offsets
     of $0.1$--$0.2\sigma$ inflated the SDE of an injected transit, and
     larger offsets prevent any fit of transits shallower than
     $\approx k\sigma\sqrt{P/T_{14}}$ ($\approx2\sigma$ for $k=0.41$,
     $P=3$~d, $T_{14}=3$~h). We therefore remove the
     offset inside the estimator (Section~2.4) and renormalise each segment
     by its median. The offset is proportional to
     the local noise and grows with residual stellar variability inside the
     window, so it
     also varies within a light curve. A single renormalisation by the median
     removes only its global part; on a synthetic light curve with
     $\sigma=1000$~ppm and 1\% sinusoidal modulation ($P_{\rm rot}=2$~d)
     the residual phase-coherent structure produced a spurious
     box-search peak of 54 (biweight: 29) at half the rotation period,
     which the in-estimator correction reduces to 31.

     With the correction and renormalisation, the null distributions of the
     fixed-baseline box statistic on
     [N] TESS sector-1 and [N] Kepler light curves without known transits
     have mean [TBD] at all $N_{\rm tr}$ tested (Table~\ref{tab:null};
     Figure~\ref{fig:null}); without the final renormalisation the residual
     offset of $\approx0.02\sigma$ would contribute
     $\approx0.02\sqrt{N_{\rm tr}n_{\rm d}}$. Their dispersion exceeds that of the
     biweight by [TBD; 5--11\% on sector 6 for the uncorrected, renormalised
     estimator] because the asymmetric location
     estimate is statistically less efficient, and neither detrender yields
     unit variance on real light curves, whose correlated noise makes
     [TBD; $\approx$40\%] of stars exceed $7.1\sigma$ when $\sigma$ is the
     white per-cadence noise. Detection thresholds should therefore be
     calibrated empirically for each detrender, e.g.\ on inverted light
     curves; at equal false-alarm fraction the UMI threshold is [TBD] times
     that of the biweight. The TLS SDE, which is normalised by its own
     periodogram, shows no inflation: SDE$\,\geq7$ occurs for [TBD]\%
     (UMI) and [TBD]\% (biweight) of the null light curves (sector 6:
     17.5\% and 24.0\%). This does not translate into higher sensitivity:
     at a matched null false-alarm fraction UMI recovers [TBD] injected
     transits against [TBD] for the biweight (sector 6, 0.1\% depth: 118
     and 123 of 200).
     ```

     *Referee-check changes to this block* (corrected on referee-check):
     - TLS threshold formula: kσ√(P/T14), from `B_rc1`.
     - The "star" is a synthetic light curve.
     - "Local curvature" removed, because it was not demonstrated.
     - The zero-mean claim is restricted to the fixed-baseline statistic and left as TBD. For the BLS convention the mean is zero by construction (the fitted baseline is the mean), so it is not a test.
     - The 5–11 % is labelled as measured on the uncorrected estimator.
     - Matched-false-alarm sensitivity added next to the null numbers, so that the lower UMI null rate is not read as a detection gain (R1/R2).
     - The unit-variance sentence should report the duration-matched normalisation arm (E1 (vi)) once run.

     - Add `\label{tab:null}`, a table with rows = detrender and columns = mean/SD of the per-trial statistic at 3 values of N_tr, the search-maximum median and the false-alarm fraction at 7.1 with CI.
     - Add `\label{fig:null}`, a 2-panel figure: (a) mean of the per-trial statistic against √(N_tr n_d) for uncorrected / renormalised / corrected UMI and biweight, with the k√n line; (b) null search-maximum CDFs.
     - Add the new bib entries `jenkins2002`, `jenkins2002b` and optionally `jenkins2010tps` (appendix). `kovacs2002` and `hippke2019tls` already exist.
     - Conclusion [L639-L641](../../overleaf/v2/preprint.tex#L639): delete future-work item (1), which is now done.
     - §2.4 text: see R9.
     - Fig. 6: see R9.
     - If the correction is the default (D2): re-run Tables 1–2, Figs 1/3/4 and the known-planet numbers with the corrected estimator. Local correction shifts the paper metric by about −1.3 to −2.6 points at depth ≈ σ, and by +2 points at σ = 3·depth (0.716 → 0.737) (above) (corrected on referee-check); it is unchanged under renormalisation only. Coordinate with Cluster A, which is re-running the depth and detection experiments.
- **Proposed stance for the response letter:** "We agree. The statement in Section 4.5 was incorrect. The offset is proportional to each light curve's noise and varies with time and variability. It does bias statistics that assume a baseline of unity: by k√(N_tr n_d), i.e. with the square root of the number of transits, and TLS in particular. It does not bias baseline-fitting statistics such as BLS. We now remove it inside the estimator, renormalise the output, and add a null-hypothesis analysis on [N] TESS and Kepler light curves. This analysis reports the mean and dispersion of the detection statistic against N_tr, normalised both by the white noise and by the noise on the transit timescale. [Result: mean …; dispersion [TBD] % wider than the biweight's], and any excess must be absorbed by an empirically calibrated threshold. UMI does not improve detection at matched false-alarm rate." (corrected on referee-check: the earlier draft asserted E1 outcomes, zero mean independent of N_tr and 5–11 %, before E1 is run)
- **Effort:**
  - Code plus tests: M (half a day to 1 day, including the CUDA/HIP rebuild and parity tests in the Celix ROCm venv).
  - E1 scripting and runs: L (1–2 days). Compute is about 1 h GPU/CPU for detrending and box searches, plus 2–4 h on 11 cores for the TLS subset.
  - §4.5, table and figure: M.
  - Regenerating the depth tables with the corrected default: L; shared with Cluster A.
- **Risks / decision points:**
  - **D1 (fix variant).**
    - V2 (local k·σ_upper) is the only tested variant that removes the global offset, the σ-step artefact and the variability-induced spurious signals.
    - V1 (renormalisation only) leaves the depth tables untouched but keeps the σ-step and rotator artefacts, and the §4.5 text must then concede them.
    - V3 (smoothed σ) preserves depth but does not fix variability.
    - An untested alternative is computing σ_upper about the final IRLS location rather than the median, which might avoid the depth cost.
  - **D2 (default on).** The prototype costs 1.3–2.6 points of recovered depth at depth ≈ σ (0.831 → 0.805 at σ = d = 1000 ppm in `B_d2`, 0.887 → 0.870 in `B_d`; still above wotan's 0.786) (corrected on referee-check). The headline "20.5 % → 15.8 %" will move and must be re-derived. It is also unreproducible today (08-4).
  - **D3.** The uncorrected, renormalised α = 2 estimator widens the null dispersion by 5–11 %; the corrected one is untested. On synthetic rotators, corrected UMI is comparable to biweight (A = 1 %: 30.7 vs 28.8; A = 0.3 %: 8.9 vs 10.9, lower is better), while uncorrected UMI is much worse at A = 1 % (54 vs 29) (corrected on referee-check: the earlier sentence contradicted itself). The author may prefer to recommend α = 1 for variable stars more strongly, or to add a variability-adaptive α; the latter is future work.
  - **D4.** The 5-iteration estimator is not converged: k = 0.408 vs 0.429 at α = 2, and 1.64 vs 9.48 for the aggressive mode (9.02 was the 200-iteration value) (corrected on referee-check). The correction must use the k for the exact n_iter. The aggressive mode's variability behaviour is untested.
  - **Data.** The S6 FITS behind the paper are gone ([10-benchmarks-stress-tiers.md](../10-benchmarks-stress-tiers.md), 10-12). E1 on S1/Kepler Q5 is a different sample from Tables 1–2 unless Cluster A re-runs on the same sample.
  - **Consistency with Cluster A.** The stored injection results show UMI slightly behind biweight both at SDE ≥ 7 and at a matched null false-alarm count ([09-benchmarks-detection.md](../09-benchmarks-detection.md)). At 0.1 % depth and SDE ≥ 7 the counts are 122 vs 128 of 200, with 3 stars detected only by UMI and 9 only by biweight (McNemar p = 0.15). At 20/200 matched false alarms they are 118 vs 123 (corrected on referee-check: 3 vs 9 is the SDE ≥ 7 comparison, not the matched-false-alarm one). The R17 answer must not imply a detection gain.
  - **G1** (joint limb-darkened fit with detrending): a joint fit with a free baseline absorbs the global offset but not the time-variable part. If the author adds a G1 paragraph, mention it there.

## Evidence appendix

All scripts are in `D:\TorchFlat\audit\referee\_scratch\`. Run them from that directory with `D:/TorchFlat/.venv312/Scripts/python.exe <script>` (CPU only; numpy 2.4.3, scipy 1.17.1, astropy 7.2.0, torch 2.4.1+cpu, TLS 1.32, wotan). Outputs are saved next to each script as `*.out`.

| Script | What it does | Runtime |
|---|---|---|
| [`B_a_tls_null_sde.py`](_scratch/B_a_tls_null_sde.py) → `.out` | TLS null SDE per method (from `tls_detection_merged.json`), Wilson CIs, paired Wilcoxon/McNemar, false-alarm periods, injection McNemar | 2 s |
| [`B_b_offset_scaling.py`](_scratch/B_b_offset_scaling.py) → `.out` | per-star offset, σ_p2p, σ_upper, k, σ-quartiles, 3-h time-variable part; S6 null + TESS/Kepler hosts | ~40 s |
| [`B_c_null_boxstat.py`](_scratch/B_c_null_boxstat.py) `200 --part2` → `.out`, `B_c_part2_max.npy` | per-trial FIX_RAW/FIX_NORM/BLS moments; search maxima | ~2.5 min on 11 processes |
| [`B_c2_null_tail.py`](_scratch/B_c2_null_tail.py) → `.out` | paired SD ratio, skew, tails; paired maxima; equal-false-alarm thresholds | ~30 s |
| `B_c3_fa_wilson.out` | Wilson CIs of search-maximum false-alarm fractions (inline `-c` script over `B_c_part2_max.npy`) | 1 s |
| [`B_d_synthetic_offset_fix.py`](_scratch/B_d_synthetic_offset_fix.py) → `.out` | analytic k(α,c,n_iter); finite-W k vs σ; σ-step; rotators; injected-box depth; replica vs `torchflat.umi` (max diff 2.6e-6) | 92 s |
| [`B_d2_fix_variants.py`](_scratch/B_d2_fix_variants.py) → `.out` | fix variants V0–V3 vs wotan: depth, σ-step, rotator search maxima | 132 s |
| [`B_e_real_fix.py`](_scratch/B_e_real_fix.py) → `.out` | CPU replica vs cached GPU `det_umi`; V2 on 30 TESS + 40 Kepler raw light curves | 34 s |
| [`B_f_tls_offset.py`](_scratch/B_f_tls_offset.py) → `.out` | TLS 1.32 on synthetic light curves with offsets 0…−0.41σ, depths 0/1000/3000 ppm, with/without renormalisation | 47 s on 12 processes |
| [`B_g_astropy_bls_invariance.py`](_scratch/B_g_astropy_bls_invariance.py) → `.out` | astropy BLS: y vs y/median vs y − 1000 ppm | 5 s |
| [`B_h_tic_tmag.py`](_scratch/B_h_tic_tmag.py) → `B_h_tic_tmag.json` | MAST TIC query (`Mast.Catalogs.Filtered.Tic`) for the 200 S6 TICs; 200/200 returned | 3 s |
| [`B_i_offset_vs_mag.py`](_scratch/B_i_offset_vs_mag.py) → `.out` | offset by Tmag (TIC; TOI catalog) and Kp (NASA Exoplanet Archive TAP, `cumulative.koi_kepmag`) | ~20 s |
| [`B_j_scaling_table.py`](_scratch/B_j_scaling_table.py) → `.out` | predicted k√(N_tr n_d) table | <1 s |
| `B_k_tls_timing.py` | one real-length TLS run with 12 threads: **killed at 175 s** because the host was shared with other audit jobs; no timing recorded | — |
| [`B_rc1_tls_accept_threshold.py`](_scratch/B_rc1_tls_accept_threshold.py) → `.out` | *referee-check:* TLS 1.32 at offset −0.41σ, depths 1.6/1.8/2.2/2.5σ (2 seeds), plus the analytic χ²/N at the true window; discriminates k(√(N/n_in) − 1) (1.51σ) from k√(N/n_in) (1.92σ) | ~1 min on 8 processes |
| [`B_rc2_variable_class.py`](_scratch/B_rc2_variable_class.py) → `.out` | *referee-check:* S6 nulls with biweight-detrended std > 1 % (the paper's "variable" cut): count, white-noise share, offset in σ | 5 s |
| [`B_rc3_k_quadrature.py`](_scratch/B_rc3_k_quadrature.py) → `.out` | *referee-check:* independent quadrature of k(α, c, n_iter), with a convergence trace for α = 10, c = 2.5 | 20 s |

**Key tables** (verbatim from the outputs):

```
B_d §A  population k (Gaussian, c=5 unless noted; 5 iter / converged)
  a=1.0: 0.000/0.000  a=1.5: 0.188/0.191  a=2.0: 0.408/0.429  a=2.5: 0.622/0.688  a=3.0: 0.812/0.956  a=10,c=2.5: 1.636/9.018
B_d §B  finite W=361, alpha=2: k = 0.405, 0.406, 0.399, 0.406, 0.401 at sigma = 100, 300, 1000, 3000, 10000 ppm;
        after kcorr: -0.0010, +0.0022, -0.0110, -0.0003, -0.0073.  Kepler W=25: k=0.381 -> -0.009 after kcorr.

B_i  TESS S6 null by Tmag: bin  n  sigma_cad[ppm]  offset[ppm]  k
  6-9 61 470 -209 0.411 | 9-10 45 779 -333 0.394 | 10-11 29 1199 -483 0.399 | 11-12 14 2565 -1127 0.402
  12-13 7 5211 -2116 0.405 | 13-14 13 10143 -4092 0.403 | 14-16 15 21055 -8451 0.401
  Kepler hosts by Kp: 8-11 17 88 -41 0.441 | 11-12 28 68 -30 0.423 | 12-13 58 95 -44 0.430 | 13-14 131 151 -61 0.391
  14-15 189 276 -107 0.377 | 15-16 217 476 -185 0.376

B_j  E[T|H0] = 0.40*sqrt(N_tr*n_d), duty 0.9
  TESS 1 sector, 3 h: P=1d 18.8, 3d 10.9, 10d 6.0 ; 6 h: 26.6, 15.4, 8.4
  TESS 13 sectors, 3 h: P=3d 39.2, 10d 21.5, 30d 12.4, 100d 6.8
  Kepler 17 q, 6 h: P=3d 29.4, 10d 16.1, 30d 9.3, 100d 5.1, 365d 2.7   (threshold 7.1 crossed at n_in > 315)
```

*Referee-check notes on the key tables:* the "converged" column of `B_d` §A is `k_population(…, 200)`. That is converged for α ≤ 3 (reproduced to 3 decimals by `B_rc3` with a 1e-10 tolerance), but not for α = 10, c = 2.5, where the value is 9.02 after 200 iterations and 9.48 at convergence. The `B_c` output header says "mean over stars", but the script aggregates with `np.median` ([B_c_null_boxstat.py:L124-L128](_scratch/B_c_null_boxstat.py#L124)), so the "medians over stars" wording in R17 item 3 is correct. The other numbers quoted in this file were checked against the `.out` files and match to the stated precision.

**Source lines verified** (TLS 1.32 at `D:/TorchFlat/.venv312/Lib/site-packages/transitleastsquares/`, identical to the Celix venv copy per `diff -rq`):

- `validate.py`: L25 (mean warning only), L39–L40 (dy = std(y)).
- `core.py`: L46 (`summed_residual_in_rows = datapoints`), L58 (`mean[i] > transit_depth_min`), L68–L69 (model referenced to 1) (corrected on referee-check), L80–L84 (out-of-transit χ² about 1), L167 (`mean = 1 - running_mean`).
- `main.py`: L203–L205 ("No transit were fit").
- `stats.py`: L105–L107 (SR/SDE).
- `TRANSIT_DEPTH_MIN = 10 ppm` (`tls_constants.py:L28`).

**Literature** (BibTeX from Crossref via `curl -LH "Accept: application/x-bibtex" https://doi.org/<doi>`; prefer an ADS export for the journal style):

```bibtex
@article{jenkins2002,
  author  = {{Jenkins}, J.~M.},
  title   = {The Impact of Solar-like Variability on the Detectability of Transiting Terrestrial Planets},
  journal = {\apj}, year = 2002, month = aug, volume = 575, number = 1, pages = {493--505},
  doi     = {10.1086/341136}
}
@article{jenkins2002b,
  author  = {{Jenkins}, J.~M. and {Caldwell}, D.~A. and {Borucki}, W.~J.},
  title   = {Some Tests to Establish Confidence in Planets Discovered by Transit Photometry},
  journal = {\apj}, year = 2002, month = jan, volume = 564, number = 1, pages = {495--507},
  doi     = {10.1086/324143}
}
@inproceedings{jenkins2010tps,
  author    = {{Jenkins}, J.~M. and {Chandrasekaran}, H. and {McCauliff}, S.~D. and {Caldwell}, D.~A. and
               {Tenenbaum}, P. and {Li}, J. and {Klaus}, T.~C. and {Cote}, M.~T. and {Middour}, C.},
  title     = {Transiting planet search in the Kepler pipeline},
  booktitle = {Software and Cyberinfrastructure for Astronomy}, series = {\procspie}, volume = 7740,
  year      = 2010, month = jul, pages = {77400D}, doi = {10.1117/12.856764}
}
```

Kovács, Zucker & Mazeh (2002; DOI 10.1051/0004-6361:20020802, checked) and Hippke & Heller (2019) are already in `references.bib` as `kovacs2002` / `hippke2019tls`.

**TODO before citing:**

- Confirm in the paper text that Jenkins, Caldwell & Borucki (2002) is the right source for the 7.1σ threshold rationale. The DOI and metadata are verified; I did not read the paper's wording. *Referee-check:* all four DOIs (10.1086/341136, 10.1086/324143, 10.1117/12.856764, 10.1051/0004-6361:20020802) were re-resolved through the Crossref API, and titles, authors, volumes and pages match the BibTeX above. The JCB 2002 abstract confirms that the paper is about setting detection thresholds for surveys of tens of thousands of stars. The specific 7.1σ wording is still **not verified** against the full text. A fallback is the referee-supplied `2010ApJ...713L..87J` (Jenkins et al. 2010, Kepler pipeline overview), also unverified for the 7.1σ statement.
- Confirm the TPS description ("correlation of whitened data with whitened template") against Jenkins (2002) / Jenkins et al. (2010) before paraphrasing it. My statements here are about the generic fixed-baseline matched filter, not about TPS internals. *Referee-check:* **unverified**. Because TPS median-normalises and whitens the flux, it probably removes the global offset. For that reason, "TPS-style" was removed from the fixed-baseline wording in the Summary and in R17.
- *Referee-check:* Thompson et al. (2018, ApJS 235, 38; DOI 10.3847/1538-4365/aab4f9) is suggested for scrambled/inverted-light-curve false-alarm calibration. DOI and metadata were verified via Crossref; the paper's use of inverted and scrambled light curves is from memory and was not re-read.

**Not done / limitations:**

- No GPU run and no re-run of any benchmark.
- The corrected estimator exists only as a CPU replica in `_scratch/`.
- The TESS null set is the first 200 sorted S6 files, as the April script chose them. They skew bright (61 stars at T < 9) and include variables; that sample was not re-drawn.
- The time-variable metric in `B_b` / `B_e` includes UMI's extra trend noise and is an upper bound on offset variation.
- The real-length TLS timing could not be measured on the shared machine.

## Referee-check summary

| Item | Verdict | Main gap |
|---|---|---|
| R9 (constant −451 ppm offset) | ✅ Would satisfy | The action is sound once the corrections are carried in. The paper's "−7240 ppm on variables" is the same 0.4σ noise law on faint stars (raw-std > 1 % cut), not a variability effect, so the §4.1 rewrite was changed. Also fixed: the equation numbers ((2)–(4), not (3)–(5)), the post-correction residual (0.02σ median, not "< 0.03σ" per star), and the aggressive-mode converged k (9.48, not 9.0). The new Fig. 6 panel must come from a committed script. |
| R17 (bias vs detection statistics, scaling with N_orbits) | ⚠️ Partially | Scaling (k√(N_tr n_d)), BLS invariance and the TLS failure mode are answered; the TLS threshold is corrected to kσ√(P/T14) ≈ 2σ and verified with TLS. Missing: (1) a duration-matched or whitened normalisation, without which "unit variance" cannot be tested (white σ gives SD 1.1–1.3 for every detrender); (2) the corrected estimator still leaves −0.02σ median (−0.05σ p10), i.e. 0.02–0.05·√n_in for fixed-baseline statistics, so renormalisation must be the default and the text must not claim "zero-mean independent of N_tr" before E1; (3) SD against N_tr, not only the mean; (4) E1 not run, and inverted light curves are an invalid null for an asymmetric estimator. The lower UMI null false-alarm rate must be paired with the matched-false-alarm sensitivity, where UMI is behind: 118 vs 123. |

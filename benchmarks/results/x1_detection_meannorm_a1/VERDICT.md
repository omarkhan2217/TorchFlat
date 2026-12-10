# E1-a1 verdict: UMI α = 1 vs biweight (blind TLS)

Analyzed on 2026-10-19 with `analysis.md` / `analysis.json`.

- **Sample.** The run finished on 2026-09-28 at 02:46. The 4 `skip_few_valid` stars were replaced by spares in a second pass on 2026-10-19, as in E1.
- **Pairing.** Exact: the same 8,647 (tic, k) keys as E1, with 0 injection, common-mask or bin mismatches.
- **Comparison data.** UMI α=1 rows from this run; biweight rows from E1. The biweight results are deterministic.

## Pre-registered primary (pROC over FAP 0.5–5 %, star bootstrap)

| Selection | UMI α=1 − biweight | UMI α=2 − biweight (E1, for reference) |
|---|---|---|
| All core injections | **−0.66 pp [−1.27, −0.27]** | −1.62 [−2.43, −1.00] |
| Expected S/N 3–10 | **−0.77 pp [−1.46, −0.23]** | −2.39 [−3.24, −1.65] |

**Reading: deficit.** The CI lies entirely below 0. It is not parity, although the deficit is about 60 % smaller than at α = 2.

## Secondary

- **FAP 1 %.** Efficiency is 42.4 % for α=1 vs 43.2 % for the biweight. The thresholds are SDE 12.58 vs 12.33; the FAP-5 % thresholds are equal (9.11). Discordant pairs: 1 (α=1 only) vs 40 (biweight only). The S/N at 50 % efficiency is 9.47 vs 9.26.
- **Mechanism.** The 3-h null noise ratio is 1.000 (UMI higher on 49 % of nulls), and depth retention is 0.864 vs 0.862. Noise and depth now match the biweight, so the remaining deficit comes from a slightly heavier null SDE tail at FAP of about 1 %.
- **By noise stratum** (from `../gp_search_v2/`):
  - red/mid stars (β3h ≥ 1.2): −2.14 pp [−2.68, −0.61];
  - quiet stars: +0.03 [−0.20, +0.20].
  The deficit sits on the red/variable stars.
- **DP5.** The "Blind transit search: α = 1" row in the recommendation table stays out, because its condition (parity) is not met.

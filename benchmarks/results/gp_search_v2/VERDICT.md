# GP-search v2 verdict: NO-GO

Analyzed on 2026-10-19; per-comparison files are `{red,quiet}_*_vs_*.md/json`.

- **Completion.** The run finished on 2026-09-28 at 02:30. All 2,317 jobs are ok, with 0 missing or error keys in either stratum.
- **Refit skips.** The refit was skipped (mask over 1/3 of cells) in 208 arm-results in the red stratum and 2 in the quiet stratum.
- **Veto rates.**

| Stratum | Injections (bwgp / umigp) | Nulls (bwgp / umigp) |
|---|---|---|
| Red | 64 / 70 | 82 / 92 |
| Quiet | 9 / 8 | 10 / 8 |

## Pre-registered decision

| Rule | Result | Pass? |
|---|---|---|
| Red stratum: bwgp − biweight(TLS) pROC CI excludes 0 on the positive side | **+2.92 pp [−0.0007, +6.60]** | no, by a hair |
| Quiet control: pROC point estimate ≥ −1 pp | **−1.17 pp** [−5.90, +5.77] | no |

The verdict is **NO-GO**: the GP-whitened search does not beat biweight + TLS.

## Secondary

- **Red stratum, S/N 3–10:** bwgp −3.59 pp [−6.16, −0.88] and umigp −3.93 [−6.43, −1.26]. At FAP 1 %, efficiency is 0.4 % against 3.7 % for the biweight, with discordant pairs 2 vs 17. The GP search does worse near the threshold. Any gain is at higher S/N: S/N at 50 % efficiency is 15.2 vs 15.7.
- **umigp − biweight(TLS):** red +2.25 [−0.38, +5.82]; quiet −1.30 [−6.02, +5.89].
- **umigp − UMI α=1 (TLS):** red +4.39 [+1.09, +7.43]. The GP search helps UMI α=1 on red stars, from a lower TLS baseline.
- **UMI α=1 (TLS) − biweight(TLS):** red −2.14 [−2.68, −0.61]; quiet +0.03 [−0.20, +0.20].
- **Caveat.** The quiet control has 300 injections and 300 nulls, so its FAP thresholds are noisy and its CIs span about ±6 pp.

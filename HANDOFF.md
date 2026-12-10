# Handoff: where the work stands (2026-12-10)

For a new Claude session picking this up. Read this first, then the ledger.

## Rules the user set (keep them)
- **Never `git commit` or `git push` without an explicit request in the current turn.** A request earlier in the conversation does not carry over to later changes.
- **Commit as the user**, using the repo-local identity `omarkhan2217`. Never add `Co-Authored-By: Claude` or "Generated with Claude Code" lines to commits or PR bodies.
- **No subagents for the pipeline work.** Execution is inline, and the final review is a self-review.
- **Pre-register before every run.** Write `PREREGISTRATION.md` in the results folder before any outcome exists, and log every ruling or deviation in the ledger.

## Two threads

### 1. GPU transit-search pipeline (active)
Goal: a GPU pipeline that finds more planets than plain wotan + TLS. v1 covers 2-minute targets only and favours accuracy over speed. The earlier goal of making UMI beat the biweight was dropped: no flattener beats the biweight, and UMI α=1 is effectively a GPU biweight at −0.7 pp.

- Spec: `docs/superpowers/specs/2026-10-20-gpu-transit-search-pipeline-design.md` (rulings R1–R5 in §8b).
- Plan: `docs/superpowers/plans/2026-10-20-gpu-search-pipeline-phase1.md` (Tasks 1–11).
- **Ledger** (every ruling and deviation): `.superpowers/sdd/2026-10-20-gpu-search-pipeline-phase1/progress.md`.
- Code: `torchflat/{biweight,tls_grid,gpu_search,prewhiten,vetting,nulls,characterize,search_pipeline}.py`. The harness is `benchmarks/pipeline_eval.py`.
- Results: `benchmarks/results/pipeline/{parity,nullcal,dev_ablation}/`.

State:
- Tasks 1–10 are done; the full test suite gave 250 passed.
- Task 5, the parity gate: **PASS**. pROC −0.01 [−0.74, +0.95]; see `parity/VERDICT.md`.
- Task 8, the real-null calibration: **FAILED**. The p-values are not calibrated probabilities for variable stars, so −log10 p is used only as a ranking score; see `nullcal/VERDICT.md`.
- **Task 11, the dev ablation: the run finished on 2026-10-20 (7552/7552 jobs, 7847 rows) and has NOT been analyzed.** The first ~285 rows also carry the S4u arm; S4u was then dropped from the main pass (see the deviation in `dev_ablation/PREREGISTRATION.md`).

**Next steps (plan Task 11, Steps 3–5):**
1. Analyze:
   `X1_NORM=mean <gpu-python> benchmarks/pipeline_eval.py analyze-dev --config dev_ablation`
   This writes one `<A>_vs_<B>.json/.md` per pair, plus `summary.json` (veto kills, which is rule R2, and seconds per star).
2. Write `dev_ablation/REPORT.md`:
   - per-arm pROC, FAP-1 % efficiency and the S/N 3–10 table;
   - each increment with its CI;
   - R2 kill counts per Tmag bin;
   - wall time extrapolated to a 20k-star sector;
   - an honest reading against the pre-registered gates. Primary: S4 − tls_bw, claimed only if the 95 % lower bound is > 0. Adoption gates: S1−S0, S2−S1, S3−S2, S4−S3.
3. Run the S4u − S4 flattener comparison on a seeded star subset (config `dev_s4u`, already registered in `CONFIGS`). Write its pre-registration first, then:
   `plan --config dev_s4u --star-order --limit N`, then `run --config dev_s4u --workers 8`.
4. Self-review `REPORT.md` and the harness. Then hand the decision on which stages enter the frozen pipeline to the user, and write the Phase 2 plan. Phase 2 scope is listed at the top of the plan.

### 2. OJAp referee revision of the UMI paper (paused)
- The paper has been under revision since 2026-09-22. Decision: UMI only.
- Start from `audit/REFEREE-REVISION-PLAN.md`: §6.1 holds the open decisions (DP1–DP26) and §7 the order of work.
- **E1 (X1 with mean normalisation)** is in `benchmarks/results/x1_detection_meannorm/`. UMI α=2 is worse: pROC −1.6 pp [−2.4, −1.0].
- **α=1 blind TLS** is in `x1_detection_meannorm_a1/VERDICT.md`. Deficit: −0.66 pp [−1.27, −0.27], all of it on red/variable stars. The DP5 "blind search α=1" table row stays out.
- **GP-whitened search v2** is in `gp_search_v2/VERDICT.md`: NO-GO.
- `audit/referee_report.md` (the referee's verbatim report) is not in git; it stays on the original machine.

## Environment notes
- GPU / reference Python (ROCm torch, wotan, TLS): `C:/Users/USER/Desktop/Website/trips-section/Celix/.venv/Scripts/python.exe`. Plain tests run under `.venv312`.
- Set `X1_NORM=mean` for every `pipeline_eval.py` and `x1_detection.py` run (the E1 convention).
- The light curves (`data/`, FITS) are gitignored. Analysis needs only the committed `runs.jsonl`; new runs need the data on disk.
- Per-star dumps (`benchmarks/results/*/nulls/`, `tls_*/cache/`) and `audit/_scratch`, `_recheck`, `_state` are not committed.
- On this machine the system `python` writes cp1252. Pass `encoding="utf-8"` when writing non-ASCII text.
- Uncommitted fix in `torchflat/umi.py`: the fallback path frees its intermediates and empties the CUDA cache. This guards against silent tensor corruption near the VRAM limit on AMD HIP + Windows with ≥1000 stars.

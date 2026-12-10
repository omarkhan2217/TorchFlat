# Audit resume state

> **STATUS 2026-09-23: everything is complete.** The deliverables are `00-OVERVIEW.md`, batch files `01`–`17`, `18-high-severity-recheck.md` and `REFEREE-REVISION-PLAN.md`, with the cluster details in `referee/`. The plan has been reconciled with the second-pass recheck. Nothing has been committed. The notes below are kept for history.

## History: stopped 2026-09-22 ~22:47 to update to Opus 5.5

> **Update:** the audit resumed on Opus 5.5 as workflow run `wf_c4194395-bfc`, which covers every step in "What remains" except the referee plan. If this run is interrupted, check which batch files carry `**Verification:**` lines, and which of 11–17 and `00-OVERVIEW.md` exist, before re-running anything.
>
> **Update 2:** by 2026-09-23 00:00, all 17 batches were audited and verified, `00-OVERVIEW.md` was written, and its critic pass was still running. The referee triage then started as workflow run `wf_0581bd5b-ff0`. That run writes `audit/referee/{A-detection,B-baseline-bias,C-noise-timescales,D1-text-figures,D2-citations-acks}.md` and then `audit/REFEREE-REVISION-PLAN.md`.

In a new session, say **"resume the audit"** and point Claude to this file.

## What's done

- `PLAN.md` holds the batch plan (17 batches), and `referee_report.md` holds the verbatim OJAp report with comments numbered R1–R19.
- Batches **01–10 are written and complete.** Each file has a section for every assigned file plus the cross-file section:

| File | Lines | Issues |
|------|------:|-------:|
| 01-core-pipeline.md | 860 | 33 |
| 02-umi-and-kernels.md | 526 | 32 |
| 03-hierarchical-core.md | 456 | 29 |
| 04-tests-core.md | 581 | 23 |
| 05-tests-umi-hierarchical.md | 762 | 39 |
| 06-benchmarks-paper-era.md | 860 | 37 |
| 07-figures-and-results.md | 695 | 43 |
| 08-paper-manuscript.md | 718 | 34 |
| 09-benchmarks-detection.md | 720 | 40 |
| 10-benchmarks-stress-tiers.md | 613 | 40 |

- **None of 01–10 has been verified yet.** No issue carries a `**Verification:**` line.
- `_state/pytest_cpu.txt` holds the CPU test run (same config as CI, `TORCHFLAT_NO_KERNEL=1`): 191 passed, 5 failed, 33 skipped. All 5 failures are in the H-UMI tests.
- `_state/ruff.txt` holds the ruff 0.15.x lint run: 131 findings.
- `_state/audit-workflow.js` is the original workflow script. It has the batch definitions, prompts, and schemas.

## What remains

1. **Verify** batches 01–10. That is the adversarial verifier stage from the script, run on the existing files; they do not need re-auditing.
2. **Audit and then verify** batches 11–17. Their definitions are in `_state/audit-workflow.js`:
   - 11-benchmarks-sigma-ld
   - 12, 13, 14: hier-benchmarks-1/2/3
   - 15-docs-core
   - 16-docs-humi-and-specs
   - 17-infra-config
3. **Write the overview** (`00-OVERVIEW.md`), then run the **critic** pass over it. In the prompts, change the pytest/ruff paths to `audit/_state/`.
4. **Then** produce `REFEREE-REVISION-PLAN.md`. The user chose a triage plus revision plan only, with the paper kept UMI-only and no manuscript edits yet.

## Decisions already made by the user

- Scope: all authored files. Result JSONs and logs get a structural check only.
- Output goes to `audit/`. Nothing gets committed.
- Referee deliverable: triage plus revision plan. Keep the revision UMI-only and leave H-UMI for a separate paper.

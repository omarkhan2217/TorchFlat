# TorchFlat codebase audit plan

Started 2026-09-22. Read-only audit: only files under `audit/` get written. Nothing is committed.

## Scope

**In scope (~150 authored files):** every `.py`/`.cu`/`.cpp` source file, all tests, all benchmark scripts, all docs and MD files, the submitted manuscript (`overleaf/v2/preprint.tex` + bib), and config/CI/setup scripts.

**Checked for structure and key numbers only (not read line by line):** result JSONs under `results/` and `benchmarks/results/`, plus `logs/`. Several of these are multi-MB, so each benchmark batch inspects the output files of its own scripts.

**Skipped:**

- `.venv312/`, `data/` (raw FITS; only the layout gets noted)
- `benchmarks/results/*/cache` (~11.4k cache files)
- compiled artifacts in `torchflat/csrc/build/` (`.o`, `.pyd`, `.lib`, `.exp`)
- `dist/`, `*.egg-info` (only the packaging contents get checked)
- PNG/PDF figures
- byte-identical duplicates: `TORCHFLAT-DESIGN (1).md`, `overleaf/preprint.tex`, `overleaf/v1/*`, `overleaf/*.bib`

## Per-file documentation format

Each file gets:

1. its role
2. a section-by-section walkthrough with line ranges, covering every function and class
3. issues, each with severity and a clickable `file:line`
4. concrete improvement ideas
5. relevance to the paper or the referee report, where there is any

After a batch is written, a second agent re-checks every issue claimed in it and marks each one ✅ verified, ❌ refuted, or ⚠️ unclear.

## Batches (in audit order)

| # | File | Contents |
|---|------|----------|
| 01 | `01-core-pipeline.md` | `torchflat/`: `__init__`, `py.typed`, `_utils`, `quality`, `normalize`, `gaps`, `windows`, `clipping`, `batching`, `highpass`, `pipeline`, `cli` |
| 02 | `02-umi-and-kernels.md` | `umi.py`, `_kernel_loader.py`, `csrc/umi_kernel.cu`, `csrc/umi_ext.cpp`, `csrc/hierarchical_ext.cpp`, `depth_estimator.py`, `ld_detector.py`, `cbv.py`, and the handwritten scratch sources in `csrc/build/` |
| 03 | `03-hierarchical-core.md` | `hierarchical.py` (2.1k lines), `csrc/hierarchical_kernel.cu` (1.1k lines), and a diff against the hipified copy |
| 04 | `04-tests-core.md` | `tests/`: `__init__`, `conftest`, `test_utils`, `test_quality`, `test_normalize`, `test_gaps`, `test_windows`, `test_clipping`, `test_batching`, `test_highpass`, `test_pipeline`, `test_degenerate`, `test_determinism` |
| 05 | `05-tests-umi-hierarchical.md` | `test_umi`, `test_kernel`, `test_injection`, `test_depth_estimator`, `test_ld_detector`, `test_hierarchical`, `test_hierarchical_batch`, `test_hierarchical_correlation`, `test_hierarchical_kernel` |
| 06 | `06-benchmarks-paper-era.md` | `bench_all_methods`, `bench_real_tess`, `bootstrap_ci`, `injection_grid`, `injection_grid_umi`, `rerun_planets`, `test_breakdown`, `test_systematic`, `validate_asymmetry`, `validate_kepler_quarters`, `validate_large_sample`, `validate_multisector` |
| 07 | `07-figures-and-results.md` | `figures/generate_figures.py`, `results/*.md` (7 files), `results/*.json` (10 files, structure and key numbers only) |
| 08 | `08-paper-manuscript.md` | `overleaf/v2/preprint.tex` (the submitted version the referee reviewed), `references.bib`, `paper/email_hippke_draft.md`, a version diff (paper/, v1, v2), and a cross-check of every number in the manuscript against its source |
| 09 | `09-benchmarks-detection.md` | `tls_detection_comparison`, `tls_diagnostic`, `tls_topn_rerun`, `merge_tls_results`, `tls_mes_analysis`, `tls_lrt_detection`, `tls_lrt_blind`, `itls_detection`, `weighted_lrt`, `real_planet_tls_recovery`, `planet_recovery_all_methods`, `detection_floor_analysis`, plus their outputs |
| 10 | `10-benchmarks-stress-tiers.md` | `tier1_improvements`, `tier1_stress_tests`, `tier2_robustness`, `tier3_cbv_kepler`, `tier3_core_variants`, `tier5_cbv_validation`, `multi_sector_tess`, `crowded_field_blending`, `crowdsap_kepler_validation`, plus their outputs |
| 11 | `11-benchmarks-sigma-ld.md` | `sigma_asymmetry_sweep`, `sigma_calibration_test`, `sigma_constant_sweep`, `sigma_per_star_calibration`, `sigma_per_star_detection_impact`, `shape_aware_validation`, `autocorr_penalty_validation`, `ld_detector_validation`, `ld_injection_depth`, `phase3_gls_uncertainty_bootstrap`, `phase3_per_planet_ld_validation`, plus their outputs |
| 12 | `12-hier-benchmarks-1.md` | `benchmarks/hierarchical/`: `accuracy_combos`, `accuracy_npass`, `accuracy_options`, `add_hier_to_wotan_comparison`, `bench_batched`, `bias_correction`, `bottleneck_decomposition`, `calibrate_bias_slope`, `celerite_comparison`, `correlation_bootstrap` |
| 13 | `13-hier-benchmarks-2.md` | `correlation_mc`, `cval_ab_test`, `depth_uncertainty_bootstrap`, `fine_window_sweep`, `humi_aggressive`, `injection_recovery`, `kepler_cascade_sweep`, `kepler_umi_vs_hier`, `known_planet_recovery`, `multi_mission_injection` |
| 14 | `14-hier-benchmarks-3.md` | `param_sweep_batched`, `plato_simulation`, `profile_layer2`, `run_all`, `summarize`, `uncertainty_calibration`, `variable_star_test`, `variant_sweep`, `varstar_layer3_combos`, `varstar_layer3_options`, `window_variable_regression` |
| 15 | `15-docs-core.md` | `README.md`, `TODO.md`, `TORCHFLAT-DESIGN.md`, `doc/ALGORITHM.md`, `doc/API.md`, `doc/QUICKSTART.md`, `docs/PROMOTION-PLAN.md`, `docs/phases/*` (5 files) |
| 16 | `16-docs-humi-and-specs.md` | `docs/HIERARCHICAL-DETRENDING.md`, `docs/HUMI-NEW-FINDINGS.md`, `results/hierarchical/*.md` (3 files), `docs/superpowers/plans/*`, `docs/superpowers/specs/*` (5 files) |
| 17 | `17-infra-config.md` | `pyproject.toml`, `ci.yml`, `.gitignore`, `setup_cuda.bat`, `setup_rocm.sh`, `.claude/settings.json`, `logs/` (35 JSONs as a group), duplicate checks, `dist/` and egg-info contents, `data/` layout, git working-tree state |

## Synthesis

- **`00-OVERVIEW.md`**: what TorchFlat is trying to do, how it is built, where it can be improved, and what could change. It is built from all 17 batch files.
- **`REFEREE-REVISION-PLAN.md`**: triage of the OJAp referee report (text saved in `referee_report.md`). Each comment is mapped to the manuscript lines, code, and results that already exist, and to the work still needed. The revision stays UMI-only.

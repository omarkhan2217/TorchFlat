# 17 — Packaging, CI, setup scripts, logs, repo hygiene

> **Scope.** Line-by-line audit of the repository infrastructure: `pyproject.toml`, `.github/workflows/ci.yml`, `.gitignore`, `setup_cuda.bat`, `setup_rocm.sh` and `.claude/settings.json`. The 35 files in `logs/*.json` (1,336 lines) are all read, but documented as one group. Also covered: duplicate checks by md5, the `dist/` wheel and sdist contents compared against HEAD, the working tree and PyPI, `torchflat.egg-info/SOURCES.txt`, the `data/` layout (from `ls` only), and the git working-tree state. Callees were read only as far as needed to judge correctness: `_kernel_loader.py`, `cli.py`, `quality.py`, `bench_real_tess.py`, `merge_tls_results.py`, and the deleted `profile_pipeline.py` and `timing_report.py` from git history. Other evidence: `audit/_state/ruff.txt`, `audit/_state/pytest_cpu.txt`, the last GitHub Actions run (`gh run view 24168669053`) and the PyPI JSON API, all read-only. Audit date **2026-09-22**. Severity legend: 🔴 High = wrong results, crash, data loss or an invalid science claim. 🟠 Medium = latent bug, fragile, misleading, or a reproducibility hazard. 🟡 Low = dead code, style or nit.

## Batch summary

- **The published package cannot be rebuilt from git.** `dist/torchflat-0.9.22-*.whl` and `.tar.gz` are byte-identical to PyPI's 0.9.22 files (sha256 `de3e6a7c…` and `47b90783…`). They were built from an **uncommitted working tree**:
  - `_kernel_loader.py` and `cli.py` in the wheel match the current working tree, not the tagged commit `116b9ec`.
  - The wheel ships a 1,486-line **untracked** H-UMI prototype (`hierarchical.py`) plus its `.cu`, `.cpp` and HIP sources.
  - It also ships three dead scratch `.cpp` files, and the sdist ships untracked H-UMI tests.
  - Six versions are on PyPI (0.8.0 to 0.9.22), but git has **no tags** and no GitHub releases. (17-1)
- **Five version sources disagree.** pyproject says 0.9.22. The working-tree `__init__` says **0.9.21**. Both local environments hold a stale editable install that reports **0.1.0** and declares only `numpy, torch`. `results/README.md` says "v0.9.21 (current release)". (17-2)
- **Declared dependencies don't match imports.**
  - scipy is required, but no tracked module imports it.
  - astropy and matplotlib are needed by the `torchflat` console script and are not declared.
  - batman is needed by the untracked `ld_detector.py` and its tests.
  - The `test` extra installs pytest-benchmark and wotan, which no test imports.
  - The benchmark stack (wotan, TLS, batman, celerite2) is in no extra. (17-3, 17-4)
- **CI is red-on-next-push even without code changes.** ruff is installed unpinned and the repo has no ruff config. With ruff 0.16.8 the CI command reports 131 findings, **33 of them in tracked-clean files**. The last green run (2026-04-09) used an older ruff. Separately, committing the April work fails the test job: 5 H-UMI CPU failures, plus batman missing. (17-7, 17-8)
- **CI actions are past a platform deadline.** `actions/checkout@v4` and `setup-python@v5` run on Node 20. GitHub's own annotation on the last run says Node 20 was removed from runners on 2026-09-16. (17-9)
- **About 24k lines of April code are uncommitted** (last commit 2026-04-09, five and a half months ago):
  - 165 untracked files (~47 MB), 9 modified tracked files, 5 deleted.
  - Also never committed, because gitignored: the submitted manuscript (`overleaf/`), the H-UMI design docs (`docs/`, 14 files, 5,589 lines), the logs, and the HIP source the loader needs.
  - A plain `git commit -a` would commit the new `__init__.py`, which imports the untracked `hierarchical.py`, so `import torchflat` would crash on main. (17-25, 17-11)
- **The TESS inputs behind the paper are gone from this machine.** More than 40 hard-coded paths point to `…/Celix/data/fits/sector_6|7|12`, and none of those directories exists any more. The Celix FITS folder was rewritten on 2026-07-05 and now holds 15,889 sector-1 files. Kepler (76,243 files) and K2 (21,008 files) data remain under `data/`. (17-24)
- **Both setup scripts are broken or misleading.**
  - *(Verifier addition.)* `setup_cuda.bat` **aborts on every run at L32** with `. was unexpected at this time.`, because of the unescaped `)` in `(Turing).` at L33. A stubbed replica (python calls replaced, run in `cmd.exe` with both LF and CRLF endings) confirms it. Everything after the GPU probe never runs. Only `CUDA_HOME`/`CUDA_PATH` get set (17-16).
  - Once L33 is escaped, `setup_cuda.bat` expands `%FOUND_VCVARS%` at parse time, so the Visual Studio auto-load calls `call "" x64`. The replica confirms this too.
  - It picks the CUDA toolkit by lexicographic order.
  - `setup_rocm.sh` configures a Linux toolchain the loader never uses.
  - Both print "Setup complete!" even when the kernel failed. (17-14 … 17-19)
- **The logs back no paper number.** All 35 date from 2026-03-28/29, before UMI existed (v0.8.0 is 2026-03-30). Their generators were deleted. They also hold **three inconsistent wotan baselines**. The paper's "4.2 stars/s (12 workers)" is the slowest *12-worker* figure (the other is a 73.5/s projection), and it is slower than the 6.2/s single-thread rate logged the same day. *(Verifier correction: it is not the slowest overall, because `full_sector_final` also logs a 1.0/s single-thread rate.)* (17-20, 17-21)
- **Hygiene.**
  - Byte-identical duplicates: `TORCHFLAT-DESIGN (1).md`, three copies of the v1 `.tex`, and four `.bib` files plus two more inside zips.
  - A `refs/original` filter-branch backup ref is still present.
  - `.gitignore` has dead and duplicated rules.
  - `.gitignore` ignores a *final* TLS result that `merge_tls_results.py` needs, while real progress files are not ignored. (17-12, 17-13, 17-23, 17-26)

---

## `pyproject.toml` — 56 lines — tracked-clean

**Role:** The only packaging and build configuration. It uses the setuptools backend and defines metadata, dependencies, extras, the console script, package-data for the CUDA/HIP sources, and the pytest testpath. It was last changed in `116b9ec` (a version bump only).

**Walkthrough:**
- `L1–L3` `[build-system]`: `requires = ["setuptools>=68.0", "wheel"]` with backend `setuptools.build_meta`. `wheel` has not been needed since setuptools 70.1, which ships `bdist_wheel`. There is no upper bound.
- `L5–L12` `[project]` core:
  - name `torchflat`, `version = "0.9.22"` (static, maintained by hand).
  - description "GPU-accelerated photometric preprocessing with UMI detrending…".
  - `readme = "README.md"`. The README's images use absolute `raw.githubusercontent.com` URLs, so they render on PyPI.
  - `license = {text = "MIT"}`, which is the deprecated table form.
  - one author; `requires-python = ">=3.10"`.
- `L13–L23` Classifiers: Beta, Science/Research, the **license classifier** (deprecated under PEP 639), Python 3, 3.10, 3.11, 3.12, 3.13, and Astronomy. Python 3.11 is classified but never tested in CI. 3.14 is neither classified nor tested.
- `L24` Keywords.
- `L25–L29` `dependencies`: `torch>=2.1.0`, `numpy>=1.24.0`, `scipy>=1.10.0`. I grepped all `torchflat/*.py`:
  - `scipy` appears only in the untracked `hierarchical.py:L1487` (`from scipy.signal import savgol_filter`, inside `try/except ImportError: return detrended`). HEAD never imports scipy.
  - `astropy` is imported by `cli.py:L63`, `L284` and `L447`; `matplotlib` by `cli.py:L446`. Both are needed by the console script and neither is declared.
  - `batman` is imported by the untracked `ld_detector.py:L41`.
  - No API newer than the lower bounds is used. I grepped for `np.trapezoid`, `torch.compile`, `custom_op`, `except*`, `typing.Self` and similar: 0 hits.
- `L31–L32` `[project.scripts] torchflat = "torchflat.cli:main"`.
- `L34–L36` URLs to GitHub.
- `L38–L47` optional dependencies:
  - `test = ["pytest>=7.0", "pytest-benchmark", "wotan"]`. **No test imports wotan or uses the `benchmark` fixture** (grep over `tests/*.py`: 0 hits).
  - `dev = ["torchflat[test]", "astropy"]`. It has no batman, transitleastsquares, celerite2 or matplotlib. Import counts across `benchmarks/` and `figures/`: astropy 65 sites, wotan 14 scripts, TLS 9, batman 5 (6 counting `torchflat/ld_detector.py`), celerite2 1 script (2 sites). *(Verifier: TLS, batman and celerite2 counts corrected; the audit had 10, 6 and 2.)*
- `L49–L50` `packages.find include = ["torchflat*"]`. `torchflat.csrc` has no `__init__.py`, so its sources travel only through package-data.
- `L52–L53` `package-data torchflat = ["csrc/*.cu", "csrc/*.cpp", "csrc/build/*.cpp"]`. The last glob points into a **gitignored scratch directory** (`.gitignore:L49`). What a build ships therefore depends on untracked local files (see the `dist/` section).
- `L55–L56` `[tool.pytest.ini_options] testpaths = ["tests"]`. No markers are registered and no timeout is set.
- **Not present:** `[tool.ruff]` (so the lint rule set drifts with the ruff version), a dynamic version, `license-files`, and a `bench`/`paper` extra or lockfile.

**Issues:**

### 17-1 🟠 PyPI 0.9.22 was built from an uncommitted working tree and matches no commit
**Verification:** ✅ Verified. I re-hashed `dist/`: `de3e6a7c…` and `47b90783…`, identical to the PyPI JSON (uploaded 2026-04-09T02:12). CRLF-normalised md5 of the extracted wheel: `_kernel_loader.py` and `cli.py` equal the working tree, not HEAD; `umi.py` and `__init__.py` equal HEAD. `git log --all` never touches `hierarchical*` files. `git tag -l` and `gh release list` are empty, and PyPI lists 0.8.0 through 0.9.22. One addition: the wheel pairs the working-tree `cli.py` (`--method {umi,hierarchical}`) with HEAD's `pipeline.py`, so the published `torchflat run --method hierarchical` fails with `TypeError: … unexpected keyword argument 'detrend_method'` (see 01).
- Location: [pyproject.toml:L7](../pyproject.toml#L7), [pyproject.toml:L53](../pyproject.toml#L53)
- Evidence:
  - `dist/torchflat-0.9.22-py3-none-any.whl` has sha256 `de3e6a7ccb14c82f…` and the `.tar.gz` has `47b90783b4317924…`. These are identical to the PyPI JSON for 0.9.22, uploaded 2026-04-09T02:12.
  - Per-file md5 comparison (CRLF-normalised) of the wheel against `git show HEAD:<path>`:
    - `_kernel_loader.py`: wheel differs from HEAD and **equals the working tree**.
    - `cli.py`: wheel differs from HEAD and equals the working tree.
    - `umi.py`: wheel equals HEAD and differs from the working tree.
    - `hierarchical.py` (60,529 B, 1,486 lines, "Hierarchical Multi-Scale Asymmetric Detrending"), `csrc/hierarchical_ext.cpp`, `csrc/hierarchical_kernel.cu` (9,458 B; it is 40,546 B now) and `csrc/build/hierarchical_kernel_hip.cpp` are **in no commit**.
    - `csrc/build/test_combined.cpp`, `test_error_check.cpp` and `test_kernel.cpp` are also in no commit.
  - The sdist also ships `tests/test_hierarchical*.py` (untracked; 5 of them fail on CPU today).
  - `git tag -l`, `git ls-remote --tags origin` and `gh release list` are all empty, although PyPI lists 0.8.0, 0.9.0, 0.9.1, 0.9.2, 0.9.21 and 0.9.22.
- Why it matters:
  - The paper cites the software (arXiv:2604.06602), and a referee or reader who runs `pip install torchflat==0.9.22` gets code that no git revision contains. That includes an undocumented early H-UMI module (reachable as `torchflat.hierarchical`) that no test in git covers.
  - There is no way to map a PyPI version to the source that produced the published numbers.
- Fix:
  - Build releases only from a clean, tagged checkout. For example, add a `release.yml` job triggered on `v*` tags that runs `git status --porcelain` (and fails if it prints anything), then `python -m build`, then Trusted Publishing.
  - Retro-tag `116b9ec` as `v0.9.22-src`, and note in the release text that the wheel diverges.
  - Yank or supersede 0.9.22 once a reproducible 0.9.23 exists.

### 17-2 🟠 Five disagreeing version sources; the local editable installs report 0.1.0
**Verification:** ✅ Verified. pyproject L7 is 0.9.22 and HEAD `__init__` is 0.9.22. The working-tree `__init__.py:L3` is 0.9.21. `pip show` in both `.venv312` and `C:\Python313` gives `Version: 0.1.0`, `Editable project location: D:\TorchFlat`, `Requires: numpy, torch`; the Python 3.13 copy is in the user site, `AppData\Roaming\Python\Python313\site-packages`. `results/README.md:L7` and `cli.py:L310` are as quoted. The five sources hold three distinct values.
- Location: [pyproject.toml:L7](../pyproject.toml#L7), [__init__.py:L3](../torchflat/__init__.py#L3)
- Evidence:
  - pyproject `version = "0.9.22"`. HEAD `__init__` has `0.9.22`. The working-tree `__init__` has `__version__ = "0.9.21"` (the uncommitted diff moves it *backwards*; see 01-1).
  - `pip show torchflat` in `.venv312` gives `Version: 0.1.0 … Editable project location: D:\TorchFlat … Requires: numpy, torch`. `C:\Python313` gives the same `torchflat 0.1.0 D:\TorchFlat`.
  - `results/README.md:L7` says "Commit: v0.9.21 (current release)".
  - `cli.py:L310` writes `"version": torchflat.__version__` into every output's metadata.
- Why it matters:
  - Every output produced from the working tree is labelled 0.9.21, which is neither the released version nor any commit.
  - `importlib.metadata.version("torchflat")` returns 0.1.0 in both environments that produced results.
  - The stale metadata also hides the scipy requirement, so the environments never re-resolve dependencies.
- Fix:
  - Keep one source of truth: `dynamic = ["version"]` with `[tool.setuptools.dynamic] version = {attr = "torchflat.__version__"}`.
  - Reinstall both environments with `pip install -e .`.
  - Record the git SHA, and a dirty flag, in `cli.py` metadata and in every benchmark JSON.

### 17-3 🟠 Runtime dependencies are wrong in both directions
**Verification:** ✅ Verified. `git grep scipy HEAD -- torchflat/` finds nothing, and the published wheel contains no `scipy` import either. The only use is the working-tree `hierarchical.py:L1486–L1489` (`try`/`except ImportError: return detrended`). `cli.py` L63, L284 and L447 import astropy and L446 imports matplotlib, all lazily inside the command functions, so `torchflat --help` works but `run` and `plot` fail. `ld_detector.py:L41` imports batman lazily inside `ld_template`. Note that `README.md:L78` also lists "SciPy >= 1.10.0" as a requirement.
- Location: [pyproject.toml:L25-L29](../pyproject.toml#L25)
- Evidence:
  - `"scipy>=1.10.0"` is required, but the only import is untracked and optional (`hierarchical.py:L1486-L1489`: `try: from scipy.signal import savgol_filter / except ImportError: return detrended`).
  - The console script (`[project.scripts]`, L32) runs `from astropy.io import fits as pyfits` (`cli.py:L63`, `L447`) and `import matplotlib.pyplot as plt` (`cli.py:L446`), but astropy is only in `dev` and matplotlib is declared nowhere (01-32).
  - batman is needed by `ld_detector.py:L41` (untracked) and is declared nowhere (05-16).
- Why it matters:
  - `pip install torchflat; torchflat run …` fails with `ModuleNotFoundError: astropy` on a clean machine.
  - Meanwhile every user downloads scipy (~40 MB) for no reason.
  - Once the April work lands, `torchflat.ld_detector` is importable but unusable without undocumented packages.
- Fix: `dependencies = ["torch>=2.1", "numpy>=1.24"]`, plus extras `cli = ["astropy", "matplotlib"]`, `ld = ["batman-package"]` and `humi = ["scipy"]`. Have `cli.main` print "pip install torchflat[cli]" on ImportError.

### 17-4 🟡 The `test` extra installs unused packages; the benchmark stack is undeclared
**Verification:** ✅ Verified. No file in `tests/*.py` imports wotan or takes a `benchmark` fixture; the only "wotan"/"benchmark" hits are comments in `test_hierarchical_kernel.py`. None of the benchmark packages is in any extra. The per-package counts were slightly off and are corrected below: TLS 9 (not 10), batman 5 (not 6), celerite2 1 script with 2 sites.
- Location: [pyproject.toml:L39-L47](../pyproject.toml#L39)
- Evidence:
  - `test = ["pytest>=7.0", "pytest-benchmark", "wotan"]`, but grep over `tests/*.py` finds no `wotan` import and no `benchmark` fixture.
  - Scripts in `benchmarks/` and `figures/` import `wotan` (14 scripts), `transitleastsquares` (9), `batman` (5), `celerite2` (1 script, 2 sites), `astropy` (65 import sites) and `matplotlib` (4 sites in 2 files). None of these is in any extra.
- Why it matters:
  - CI installs wotan and its numba dependency on 6 matrix cells for nothing.
  - The environment behind every paper and April number exists only as a local site-packages. `.venv312` has torch 2.4.1 plus torch-directml. `C:\Python313` now has torch **2.11.0**, while the logs record `2.9.1+rocmsdk20260116`.
- Fix:
  - `test = ["pytest>=7"]`.
  - Add `bench = ["wotan==1.10", "transitleastsquares==1.32", "batman-package==2.5.3", "astropy==7.2.0", "matplotlib", "celerite2", "scipy==1.17.1"]` (pinned to the versions currently installed).
  - Commit a `requirements-paper.txt` from `pip freeze` of the environment that produced the paper numbers.

### 17-5 🟠 package-data globs a gitignored scratch directory
**Verification:** ✅ Verified. `git ls-files torchflat/csrc` lists only `umi_ext.cpp`, `umi_kernel.cu` and `build/umi_kernel_hip.cpp`. The wheel and sdist both carry all 5 `csrc/build/*.cpp`, and `_kernel_loader.py:L301` needs the ignored `hierarchical_kernel_hip.cpp`. One correction: only `test_kernel.cpp` declares `masked_median_cuda` (L24). `test_combined.cpp` and `test_error_check.cpp` are standalone HIP fill-kernel smoke tests.
- Location: [pyproject.toml:L53](../pyproject.toml#L53)
- Evidence:
  - `"csrc/build/*.cpp"`, together with `.gitignore:L49` `torchflat/csrc/build/`.
  - `torchflat.egg-info/SOURCES.txt` lists `csrc/build/{hierarchical_kernel_hip,test_combined,test_error_check,test_kernel,umi_kernel_hip}.cpp`. Only `umi_kernel_hip.cpp` is tracked (force-added).
  - The three `test_*.cpp` files are March 28 scratch files. `test_kernel.cpp:L24` declares `masked_median_cuda` from a kernel deleted in `ebd7cba` (see batch 02). `test_combined.cpp` and `test_error_check.cpp` are HIP `fill_value`/`fill_42` smoke tests.
  - `hierarchical_kernel_hip.cpp`, which `_kernel_loader.py:L301` needs on ROCm, is ignored (02-14).
- Why it matters:
  - A build from a clean clone silently lacks the hierarchical HIP source, so the ROCm hierarchical kernel cannot compile.
  - A build from the author's tree ships dead scratch code.
  - Either way, wheel contents depend on untracked disk state.
- Fix: move the two hand-hipified sources to a tracked `torchflat/csrc/hip/` and list package-data files explicitly (`csrc/*.cu`, `csrc/*.cpp`, `csrc/hip/*.cpp`). Delete the scratch `test_*.cpp`.

### 17-6 🟡 Deprecated license metadata and a superfluous build requirement
**Verification:** ✅ Verified. I applied `setuptools.config.pyprojecttoml.apply_configuration` to a scratchpad copy of the pyproject. Both setuptools 81.0.0 (`C:\Python313`) and 82.0.1 (`.venv312`) emit "`project.license` as a TOML table is deprecated" and "License classifiers are deprecated". The built METADATA shows `License: MIT` plus the classifier.
- Location: [pyproject.toml:L2](../pyproject.toml#L2), [pyproject.toml:L10](../pyproject.toml#L10), [pyproject.toml:L16](../pyproject.toml#L16)
- Evidence: `license = {text = "MIT"}` and `"License :: OSI Approved :: MIT License"`. setuptools ≥ 77 (PEP 639) deprecates both. The local setuptools is 82.0.1, and `requires` has no upper bound. `"wheel"` in build requires.
- Why it matters: The build emits deprecation warnings, and a future setuptools release will reject the old form. Combining an SPDX `license` string with a License classifier is already an error.
- Fix: `license = "MIT"`, `license-files = ["LICENSE"]`, drop the classifier, and `requires = ["setuptools>=77"]`.

**Improvements:**
- Use a dynamic version (17-2).
- Add `[tool.ruff.lint] select = ["E4","E7","E9","F"]`, or an explicit wider set, so lint results stop depending on the ruff release (17-7).
- Add `[tool.pytest.ini_options] markers = ["gpu", "slow"]` and mark the 7-minute H-UMI CPU tests `slow`.
- Add a `CITATION.cff` and a Zenodo DOI. OJAp expects citable software, and the paper cites only a GitHub URL.

**Paper / referee relevance:**
- Code availability: the paper points readers at `pip install torchflat` / GitHub. The PyPI 0.9.22 artefact is not reproducible from GitHub (17-1).
- A revision should state the exact tagged commit and environment used for every table.

---

## `.github/workflows/ci.yml` — 51 lines — tracked-clean

**Role:** The only CI workflow. It runs a CPU-only test matrix and a ruff lint on pushes and PRs to `main`. The last run (24168669053, 2026-04-09) was green on all 7 jobs.

**Walkthrough:**
- `L1–L7` Name `CI`. Triggers on `push` and `pull_request` to `main`.
- `L9–L35` `test` job:
  - `L11–L16` Matrix `os: [ubuntu-latest, windows-latest]` × `python-version: ["3.10","3.12","3.13"]` (6 cells), `fail-fast: false`. There is no 3.11 (classified) and no macOS.
  - `L19` `actions/checkout@v4`. `L21–L24` `actions/setup-python@v5`.
  - `L26–L30` `pip install --upgrade pip`, then `pip install torch --index-url https://download.pytorch.org/whl/cpu` (unpinned, CPU wheel), then `pip install -e ".[test]"`. Because torch is already satisfied, pip does not replace it with the CUDA wheel.
  - `L32–L35` `pytest tests/ -v --tb=short` with `TORCHFLAT_NO_KERNEL: "1"`. On CPU runners `_get_umi_kernel()` returns `None` at `torch.cuda.is_available()` (`_kernel_loader.py:L128-129`) before it ever reads the variable, so the variable is redundant. `test_kernel.py` is skipped entirely (05).
- `L37–L51` `lint` job: ubuntu, Python 3.12, `pip install ruff` (**unpinned**), `ruff check torchflat/ tests/`. The repo has no ruff config, so the rule set is whatever the installed ruff release selects by default. It does not lint `benchmarks/` or `figures/`.
- **Not present:** `permissions:`, `concurrency:`, pip caching, `timeout-minutes`, a build or sdist check, and a release/publish job.

**Issues:**

### 17-7 🟠 Unpinned ruff with no config: lint fails on the current HEAD with today's ruff
**Verification:** ✅ Verified by re-running both ruff versions read-only with `--no-cache`. There is no user-level ruff config (`%APPDATA%\ruff`, `~/.config/ruff`) and no parent `pyproject`, so the rule sets are ruff's own defaults.
  - The scratchpad ruff 0.16.8, run on `torchflat/ tests/`, gives 131 errors. Run only on the 25 tracked-clean `.py` files in `torchflat/` and `tests/`, it gives exactly **33 errors** (I001, RUF059, RUF046, C408). The 17 findings in modified files and 81 in untracked files also check out (33 + 17 + 81 = 131). The F841 lines in `hierarchical.py` and `cbv.py` are exact.
  - `C:\Python313` ruff 0.15.8 gives 28 errors (17 E702, 7 F841, 4 F401), and all of them are in untracked files. So HEAD passes on 0.15.8, and the drift to 0.16 is what breaks it.
  - Fix amended: the 17 E702 findings (E7 is in the 0.15 default set) must be fixed too, not only the 11 F-rule findings.
- Location: [ci.yml:L47-L51](../.github/workflows/ci.yml#L47)
- Evidence:
  - `run: pip install ruff`, then `run: ruff check torchflat/ tests/`.
  - `audit/_state/ruff.txt` (ruff 0.16.8, same command, no config) ends with `Found 131 errors. … exit=1`. Of those 131, **33 are in tracked-clean files**, for example:
    - `torchflat/batching.py:65 RUF046`
    - `torchflat/gaps.py:28 RUF059` (`B, L = time.shape`)
    - `torchflat/highpass.py:73`
    - `torchflat/pipeline.py:3 I001` and `:115 RUF059`
    - `tests/conftest.py:3 I001`
    - `tests/test_umi.py` (9 findings) and `tests/test_pipeline.py` (5 findings).
  - A further 17 are in modified files and 81 in untracked files.
  - `.ruff_cache/` holds both `0.15.8` and `0.16.8` directories. Run 24168669053 (2026-04-09) passed lint with the ruff available then.
- Why it matters:
  - The next push to `main`, even a README typo fix, fails CI, and the public CI badge in `README.md:L6` turns red.
  - Even with ruff pinned at 0.15.8 (defaults E4/E7/E9/F), committing the April work fails lint. Four `F401` and seven `F841` findings sit in untracked files (`tests/test_hierarchical*.py`, `torchflat/hierarchical.py:L1265/L1432/L1591/L1619/L1777`, `cbv.py:L79`), plus E702 (05-20).
- Fix: `pip install ruff==0.15.8`, add `[tool.ruff.lint] select = ["E4","E7","E9","F"]` to pyproject, then fix the 11 real F-rule findings and the 17 E702 findings (all 28 are in the April files). Widen the rule set deliberately later, in its own PR.

### 17-8 🟠 Committing the April work turns the test job red on all 6 cells
**Verification:** ✅ Verified. `audit/_state/pytest_cpu.txt` ends `5 failed, 191 passed, 33 skipped, 1 warning in 444.54s`, and the TypeError text matches. `gh run view 24168669053` shows jobs taking 1m10s–3m9s. `tests/test_ld_detector.py` and `test_depth_estimator.py` call `ld_template`, which does `import batman` lazily. Without batman those tests therefore **fail** at call time with `ModuleNotFoundError` rather than erroring at collection. "All 6 cells" is inferred, because the failures are deterministic (a signature mismatch and fixed-seed numerics).
- Location: [ci.yml:L30-L35](../.github/workflows/ci.yml#L30)
- Evidence:
  - `audit/_state/pytest_cpu.txt` (same configuration as CI) reports `5 failed, 191 passed, 33 skipped … in 444.54s`. The failures are `test_hierarchical.py::TestLayer2Supervisor::test_transit_flagging` (`TypeError: layer2_supervisor() got an unexpected keyword argument 'flux'`), `test_hierarchical_batch.py::TestBatchedCPU::test_cpu_constant_flux`, and 3 in `test_hierarchical_correlation.py`.
  - Locally `batman` is installed. In CI (`.[test]`) it is not, so `test_depth_estimator.py` and `test_ld_detector.py` error as well (05-16).
  - The suite takes 444 s locally, against 1–3 min per job in the last green run.
- Why it matters: The H-UMI code cannot be merged without either breaking CI or silently deleting tests. Five of the failures show that the API drifted: tests were written against an older `hierarchical.py` signature.
- Fix: repair or `xfail(reason=…)` the 5 tests, add `batman-package` to `test` (or use `pytest.importorskip("batman")`), and mark the long H-UMI CPU tests `slow`, running them only on one matrix cell.

### 17-9 🟡 Actions pinned to Node-20 majors past GitHub's removal date
**Verification:** ✅ Verified (severity adjusted: was 🟠 Medium). `gh run view 24168669053` shows exactly this annotation on all 7 jobs, and ci.yml L19, L22, L40 and L43 use `checkout@v4` and `setup-python@v5`. However, the same annotation says the runner *forces* these actions onto Node 24 from 2026-06-02 rather than failing them. No breakage has been demonstrated, so this is housekeeping, not a latent failure.
- Location: [ci.yml:L19](../.github/workflows/ci.yml#L19), [ci.yml:L22](../.github/workflows/ci.yml#L22), [ci.yml:L40-L43](../.github/workflows/ci.yml#L40)
- Evidence: `uses: actions/checkout@v4` and `uses: actions/setup-python@v5`. The annotation on run 24168669053 reads: "Node.js 20 actions are deprecated … Actions will be forced to run with Node.js 24 by default starting June 2nd, 2026. Node.js 20 will be removed from the runner on September 16th, 2026." Today is 2026-09-22.
- Why it matters: The workflow now depends on forced Node-24 compatibility of old action majors, a configuration GitHub no longer supports.
- Fix: `actions/checkout@v5` and `actions/setup-python@v6` (the Node-24 majors). Consider Dependabot for `github-actions`.

### 17-10 🟡 The matrix does not match the metadata, and the GPU paths are never exercised
**Verification:** ✅ Verified. ci.yml L16 is `["3.10", "3.12", "3.13"]` and pyproject L19 classifies 3.11. `_get_umi_kernel` and `_get_hierarchical_kernel` both return at `torch.cuda.is_available()` (L128/L255) before they read `TORCHFLAT_NO_KERNEL` (L130/L257). `tests/test_kernel.py:L16` skips the whole module without a GPU. Nothing in ci.yml invokes nvcc or hipcc. The "has already happened" example (gfx1200 hard-coded) is a portability limit, not a compile failure, but the point stands.
- Location: [ci.yml:L16](../.github/workflows/ci.yml#L16), [ci.yml:L33-L34](../.github/workflows/ci.yml#L33)
- Evidence:
  - `python-version: ["3.10", "3.12", "3.13"]`, while `pyproject.toml:L19` classifies 3.11 and Python 3.14 is untested.
  - `TORCHFLAT_NO_KERNEL: "1"` is a no-op on CPU runners.
  - No CI job ever compiles `umi_kernel.cu` or `hierarchical_kernel.cu`, not even a syntax-only `nvcc -c` in a CUDA container.
- Why it matters: The fused kernels behind every speed and accuracy number have zero CI coverage (05). A kernel that fails to compile ships unnoticed. That has already happened: the ROCm path is hard-coded to `gfx1200` (02).
- Fix: Add 3.11, or drop its classifier. Add a cheap job that runs `nvidia/cuda:*-devel` and compiles both `.cu` files with `nvcc -c` (no GPU needed). Delete the redundant env var, or add a comment explaining why it is there.

**Improvements:**
- Add `permissions: contents: read`, `concurrency: {group: ci-${{ github.ref }}, cancel-in-progress: true}`, `cache: pip` on setup-python, and `timeout-minutes: 20`.
- Add a `python -m build && twine check dist/*` step. It would have caught 17-5 and made 17-1 impossible if paired with a tag-only publish job.

---

## `.gitignore` — 255 lines — modified (uncommitted)

**Role:** It decides what is in git. A project-specific header (L1–L55) is prepended to the stock GitHub Python template (L57–L255).

**Walkthrough:**
- `L1–L4` Byte-compiled files: `__pycache__/`, `*.py[codz]`, `*$py.class`.
- `L6–L9` "Internal docs and design files": `docs/`, `TORCHFLAT-DESIGN*.md`, `TODO.md`. `doc/` (the public docs) is *tracked*, while `docs/` (private) is ignored. The two names differ by one letter. Commit `7357a41` ("Remove docs and design files from history") added these rules after a `filter-branch`.
- `L11–L12` `.venv*/`. `L14–L15` `data/` (raw FITS). `L17–L18` `logs/`.
- `L20–L21` `overleaf/` ("duplicate of paper/ + figures/"). `L23–L24` `paper/` ("lives on arxiv, not GitHub"). `L26–L27` `paper/email_hippke_draft.md`, which is redundant because L24 already covers it.
- `L29–L30` `.benchmarks/` (pytest-benchmark cache; the directory exists and is empty).
- `L32–L38` **Uncommitted addition:** `benchmarks/results/**/cache/`, `**/_inj_tmp/`, `tier1_tmp/`, `tier2_tmp/` and a global `*.npy`. These cover the 4,200 + 7,240 cache files under `tls_detection/cache` and `tls_real/cache`.
- `L40–L44` **Uncommitted addition:** "Incremental progress files": `tls_detection_progress*.json`, `tls_real_progress*.json`, `tls_topn_progress*.json`, **and `tls_detection_umi_humi.json`**, which is a final result, not a progress file.
- `L46` An orphan comment ("Keep PNGs for GitHub README rendering…") with no rule after it.
- `L48–L52` `torchflat/csrc/build/`, `*.o`, `*.so`, `*.pyd`. `L54–L55` `*.so` again.
- `L57–L255` The stock template: distribution (`build/`, `dist/`, `lib/`, `*.egg-info/`…), PyInstaller, installer logs, coverage, translations, Django (`*.log`), Flask, Scrapy, Sphinx (`docs/_build/`, redundant with L7), PyBuilder, Jupyter, IPython, pyenv, pipenv, UV, poetry, pdm, pixi, PEP 582, Celery, Sage, env dirs, Spyder, Rope, mkdocs, mypy, Pyre, pytype, Cython, PyCharm, Abstra, VS Code, ruff, `.pypirc`, Cursor and Marimo.
- **Effect today:** `git status --ignored` lists `data/`, `logs/`, `docs/`, `overleaf/`, `paper/`, `dist/`, `torchflat.egg-info/`, `TODO.md`, both `TORCHFLAT-DESIGN*.md`, 40 files in `csrc/build/` (41 entries minus the force-tracked `umi_kernel_hip.cpp`, including `hierarchical_kernel_hip.cpp`), `benchmarks/results/tls_detection/`, `tls_real/`, and 5 progress/umi_humi JSONs (`tls_detection_progress`, `tls_detection_progress_umi_humi`, `tls_detection_umi_humi`, `tls_real_progress`, `tls_topn_progress`). *(Verifier: the audit's counts of 44 and 4 corrected to 40 and 5 from `git status --ignored --untracked-files=all`.)* `.claude/` and `audit/` are neither tracked nor ignored.

**Issues:**

### 17-11 🟠 The manuscript under revision, its evidence logs and the H-UMI design docs have never been committed
**Verification:** ✅ Verified. `.gitignore` L7, L18, L21 and L24 are as quoted, and `git log --all -- docs paper overleaf` is empty. `docs/` holds 14 files and 5,589 lines, and `overleaf/v2/preprint.tex` has 660 lines. Two corrections:
  - The 4.2 stars/s figure is also restated, without provenance, in the tracked `README.md:L18`, `results/speedup_comparison.md:L14/L43` and `doc/ALGORITHM.md:L172`. The log is the only *dated record with a hardware block*, not the only mention.
  - The manuscript is not solely on this disk: arXiv:2604.06602 and the Overleaf project hold submitted sources. The data-loss risk is real for `docs/` and `logs/`. For the manuscript, the real loss is the ability to diff and track the revision.
- Location: [.gitignore:L7](../.gitignore#L7), [.gitignore:L18](../.gitignore#L18), [.gitignore:L21](../.gitignore#L21), [.gitignore:L24](../.gitignore#L24)
- Evidence:
  - `docs/`, `logs/`, `overleaf/` and `paper/` are ignored. `git log --all -- docs paper overleaf` is empty.
  - `docs/` holds 14 files and 5,589 lines: `HIERARCHICAL-DETRENDING.md`, `HUMI-NEW-FINDINGS.md`, `PROMOTION-PLAN.md`, `phases/*` and `superpowers/{plans,specs}`, dated 2026-04-06 to 04-25.
  - `overleaf/v2/preprint.tex` is the version the OJAp referee reviewed. The only copies are that file and `paper_v2.zip` next to it.
  - `logs/full_sector_final_20260328_144814.json` is the only dated record, with a hardware block, of the "4.2 stars/s" baseline in Table 3 (17-20). Tracked docs restate the number but give no source.
- Why it matters:
  - One disk failure, or one `git clean -fdx`, loses the submitted manuscript source, the provenance of a headline number, and the whole H-UMI design history.
  - The revision (R1–R19) cannot be diffed against the submitted version.
- Fix: Keep private material in a **private** remote: a second repo, or a private `paper` branch, or Overleaf's git sync for `overleaf/v2`. Move the logs that back paper claims into `results/` and commit them. Keep `docs/` out of the public repo if intended, but back it up.

### 17-12 🟠 A final result is ignored as if it were "progress", while real progress and cache files are not
**Verification:** ✅ Verified. `.gitignore:L44` is as quoted. `merge_tls_results.py:L13` opens `tls_detection_umi_humi.json`, L15 opens `tls_detection.json`, and L64 writes `tls_detection_merged.json`. `git status` lists `?? benchmarks/results/itls_progress.json`, `?? …/tls_lrt_blind_progress.json` and `?? …/tier3_cache/cbv_q15_k5.npz` as untracked and not ignored.
- Location: [.gitignore:L44](../.gitignore#L44), [.gitignore:L34](../.gitignore#L34)
- Evidence:
  - `benchmarks/results/tls_detection_umi_humi.json` sits under the comment "Incremental progress files (… only final JSON matters)". But `benchmarks/merge_tls_results.py:L13` does `with open(RESULTS / "tls_detection_umi_humi.json") as f: d_umi = json.load(f)` to build `tls_detection_merged.json`.
  - Meanwhile `benchmarks/results/itls_progress.json` and `tls_lrt_blind_progress.json` are *untracked, not ignored*. `benchmarks/results/tier3_cache/cbv_q15_k5.npz` escapes `benchmarks/results/**/cache/`, because the directory is `tier3_cache`, not `cache`.
- Why it matters:
  - Once the April work is committed, `tls_detection_merged.json` (the UMI/H-UMI/biweight/Welsch TLS detection comparison, the closest thing to the R1/R2 detection experiment) cannot be regenerated from the repo.
  - A `git add -A` would sweep progress and cache files in.
- Fix: Delete L44, or better, commit the merged file only and make the merge script's inputs explicit. Replace L41–L43 with `benchmarks/results/*progress*.json`. Add `benchmarks/results/*_cache/`.

### 17-13 🟡 Dead, duplicate and trap rules
**Verification:** ✅ Verified. L27 is `paper/email_hippke_draft.md` under L24 `paper/`. `*.so` appears at L51 and L55, L46 is an orphan comment, and L120 is `docs/_build/`. `git ls-files` tracks `torchflat/csrc/build/umi_kernel_hip.cpp` inside the ignored L49 directory and tracks `doc/{ALGORITHM,API,QUICKSTART}.md`. `git check-ignore` does not match `.claude/settings.json` or `audit/`.
- Location: [.gitignore:L27](../.gitignore#L27), [.gitignore:L46](../.gitignore#L46), [.gitignore:L49](../.gitignore#L49), [.gitignore:L55](../.gitignore#L55), [.gitignore:L120](../.gitignore#L120)
- Evidence:
  - `paper/email_hippke_draft.md` is already covered by `paper/`.
  - `*.so` appears twice (L51, L55).
  - The orphan comment at L46.
  - `docs/_build/` is covered by `docs/`.
  - L49 ignores `torchflat/csrc/build/`, yet `git ls-files` shows `torchflat/csrc/build/umi_kernel_hip.cpp` force-tracked.
  - `doc/` (tracked) versus `docs/` (ignored).
  - `.claude/` and `audit/` are neither ignored nor tracked.
- Why it matters: A force-tracked file inside an ignored directory is exactly how the hierarchical HIP source ended up uncommitted (02-14). The one-letter `doc`/`docs` split invites putting public docs in the ignored folder.
- Fix: Delete L26–L27, L46 and L54–L55. Move the hipified sources out of `build/` (17-5). Rename `docs/` to `private-notes/` or similar. Add `.claude/settings.local.json` and, if the audit is private, `audit/`.

**Improvements:**
- Add a `.gitattributes` with `* text=auto`, `*.bat text eol=crlf` and `*.sh text eol=lf`. `git ls-files --eol` shows `setup_cuda.bat` stored as `i/lf w/lf`, and every `git diff` prints "LF will be replaced by CRLF" warnings.
- Collapse the 200-line template to the ~25 rules that apply (Python, venv, build, caches, IDE). Most of it is Django, Flask, Scrapy, Celery, Sage and similar.

---

## `setup_cuda.bat` — 87 lines — tracked-clean

**Role:** An optional Windows helper, last touched in `ebd7cba`. It locates the CUDA toolkit and MSVC, sets `CUDA_HOME`, `CUDA_PATH` and `TORCH_CUDA_ARCH_LIST` for the current cmd session, and test-compiles the UMI kernel. The README never mentions it (grep for `setup_cuda`: 0 hits). `_kernel_loader.py` already auto-detects `CUDA_HOME`/`CUDA_PATH` (`_auto_detect_cuda_home`, `L39–L63`). It has an MSVC loader (`_setup_msvc_env`, `L485`), but that runs **only on the HIP path** (its sole caller is `_compile_hip_rocm72`, L351).

*(Verifier correction.)* On the CUDA path, `_check_compiler_available()` (L79–L98) needs `cl` on PATH or `VSINSTALLDIR`; otherwise the kernel is skipped. The loader does not auto-load MSVC for CUDA, so this script's MSVC block is the only auto-load mechanism there.

*(Verifier.)* **In practice the script aborts at L32** on every run (17-16), after setting only `CUDA_HOME`/`CUDA_PATH`.

**Walkthrough:**
- `L1–L3` `@echo off` and REM header. There is no `setlocal`, on purpose, so the variables persist in the calling cmd. They do not reach a PowerShell parent.
- `L5–L7` Banner.
- `L9–L15` `set "FOUND_CUDA="`, then `for /d %%d in ("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*")`. Each directory that has `bin\nvcc.exe` overwrites `FOUND_CUDA`, so the **lexicographically last** `v*` wins. An existing `CUDA_PATH` is ignored.
- `L17–L26` If found, echo the path and set `CUDA_HOME` and `CUDA_PATH`. Otherwise print install instructions (with `^>` and `(local^)` correctly escaped) and `exit /b 1`.
- `L28–L38` GPU arch:
  - `L31` runs `python -c "…get_device_capability()…" 2>nul` to probe; its output goes to the console.
  - `L32–L34` if the probe fails, echo "Defaulting to compute 7.5 (Turing)." and set `TORCH_CUDA_ARCH_LIST=7.5`. The `)` there is **unescaped** inside a block. *(Verifier: this is a fatal parse error. cmd.exe prints `. was unexpected at this time.` and ends the batch before evaluating the condition, whatever the probe returned.)*
  - `L35–L37` otherwise `for /f` re-runs the probe and assigns the result.
  - `L38` echo.
- `L40–L69` Compiler:
  - `where cl`. If it is missing, reset `FOUND_VCVARS` and loop `2025 2022 2019` × `Community Professional Enterprise BuildTools` × `Program Files` and `Program Files (x86)`. Each hit overwrites the previous one, so the **oldest** year found wins.
  - `L57–L60` `if defined FOUND_VCVARS (echo Found: %FOUND_VCVARS% … call "%FOUND_VCVARS%" x64)`. Both expansions are **inside the same parenthesised block** that assigned the variable.
  - `L61–L66` otherwise error and exit.
- `L71–L79` `python -c "from torchflat._kernel_loader import _get_umi_kernel; k = _get_umi_kernel(); print('Kernel:', 'LOADED' if k else 'FAILED')"`, then `if %ERRORLEVEL% neq 0` → "Kernel compilation failed".
- `L81–L87` Prints "Setup complete!" and the three variables, and tells the user to make them permanent.

**Issues:**

### 17-14 🟠 `%FOUND_VCVARS%` is expanded at block-parse time, so the MSVC auto-load never works
**Verification:** ✅ Verified. The block runs L43–L69, and the file has no `setlocal EnableDelayedExpansion`. I ran a stubbed replica of the script in the scratchpad (python and `where cl` replaced by `cmd /c exit`, L33 escaped) in `cmd.exe`. It printed `Found: ` with an empty value, then `Loading MSVC environment...`, which means it executed `call "" x64`.
  - The bug is currently **masked**: execution never gets past L32 (17-16). It becomes live once L33 is fixed.
  - Fix corrected: "the loader's `_setup_msvc_env` already does it" is true only for HIP. For CUDA the loader requires `cl` on PATH (`_check_compiler_available`), so deleting the block would lose the only MSVC auto-load.
- Location: [setup_cuda.bat:L58](../setup_cuda.bat#L58), [setup_cuda.bat:L60](../setup_cuda.bat#L60)
- Evidence: `set "FOUND_VCVARS=…"` (L50, L53) and `call "%FOUND_VCVARS%" x64 >nul 2>nul` (L60) are all inside the block that opens at L43 `if %ERRORLEVEL% neq 0 (` and closes at L69. cmd.exe substitutes `%VAR%` once, when it parses the whole block, and the file has no `setlocal EnableDelayedExpansion`.
- Why it matters:
  - In a fresh shell the script prints "Found: " with nothing after it and runs `call "" x64`. It never loads MSVC.
  - The kernel test then fails for lack of `cl.exe`.
  - Only a second run in the same session "works", because the first run left the variable set.
  - This is the exact scenario the block exists for: a user without a Developer Prompt.
- Fix: Either move the search into the loader (call `_setup_msvc_env` on the CUDA path too; today it is HIP-only, L351), or use `vswhere.exe -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath` and a `goto`-based flow outside parenthesised blocks. `setlocal EnableDelayedExpansion` with `!FOUND_VCVARS!` also works, but it would scope away the exported variables.

### 17-15 🟠 The CUDA toolkit is picked by string order and never matched to torch's CUDA
**Verification:** ✅ Verified. The replica, with the glob pointed at `C:\Windows\Sys*`, picked `SysWOW64` over `System32`: the alphabetically last match wins. L19–L20 overwrite both variables. Unlike 17-14 this bug is **live**, because L11–L26 run before the L32 abort and there is no `setlocal`, so the wrong `CUDA_HOME`/`CUDA_PATH` persist in the calling cmd session. The loader then honours them (`_auto_detect_cuda_home` checks `CUDA_HOME`/`CUDA_PATH` first, L41–L44). The loader's own fallback (L49, `sorted(..., reverse=True)`) has the same lexicographic ordering.
- Location: [setup_cuda.bat:L11-L15](../setup_cuda.bat#L11), [setup_cuda.bat:L19-L20](../setup_cuda.bat#L19)
- Evidence: `for /d %%d in ("…\CUDA\v*") do ( if exist "%%d\bin\nvcc.exe" ( set "FOUND_CUDA=%%d" ) )`, then `set "CUDA_HOME=%FOUND_CUDA%"` and `set "CUDA_PATH=%FOUND_CUDA%"`.
- Why it matters:
  - `for /d` enumerates alphabetically, so with `v12.10` and `v12.4` installed it picks `v12.4`, and with `v13.0` installed it picks 13.0.
  - It overwrites the `CUDA_PATH` the NVIDIA installer set.
  - `torch.utils.cpp_extension` refuses a toolkit whose **major** version differs from `torch.version.cuda` ("The detected CUDA version … mismatches …"). A machine with CUDA 13 next to a cu12x torch wheel therefore fails, even though a matching toolkit is installed.
- Fix: Read `python -c "import torch;print(torch.version.cuda)"`, then prefer `%CUDA_PATH_V<major>_<minor>%` or `…\CUDA\v<major>.<minor>`, and fall back to the existing `CUDA_PATH`. Or delete the block, since `_auto_detect_cuda_home` already exists.

### 17-16 🟠 An unescaped `)` inside a block, and Visual Studio search order and folder names
**Verification:** ✅ Verified (severity adjusted: was 🟡 Low). The audit understated it. This is not "parses differently than written": it is a **fatal syntax error on every run**. A stubbed replica run in `cmd.exe` with LF endings (as the file is stored, `i/lf w/lf`) and again with CRLF endings prints `Detecting GPU...` and then `. was unexpected at this time.`, and the batch ends. The error fires even when the probe succeeds (`cmd /c exit 0`). With `(Turing^).` escaped, the same replica runs through to the end.
  - So L35–L87 (arch, MSVC, the kernel test and "Setup complete!") are unreachable, and the script's only effect is 17-15.
  - The VS ordering claims check out from the code: in the L47 loop 2019 overwrites 2022, and "2025" is not a VS folder name.
- Location: [setup_cuda.bat:L33](../setup_cuda.bat#L33), [setup_cuda.bat:L47](../setup_cuda.bat#L47)
- Evidence:
  - `echo Could not detect GPU. Defaulting to compute 7.5 (Turing).` is inside `if … ( … ) else ( … )`. The author escaped `(local^)` at L24 but not this line, and an unescaped `)` in `echo` text terminates the enclosing block.
  - `for %%v in (2025 2022 2019)`: later iterations overwrite, so 2019 beats 2022. Visual Studio has no "2025" folder, and VS 2026 installs under `…\Microsoft Visual Studio\18\…`, so it is never found.
  - `TORCH_CUDA_ARCH_LIST` equal to the detected capability is also what `cpp_extension` does by default. The "7.5" fallback only fires when torch cannot even be imported, in which case the kernel test fails anyway.
- Why it matters: On every machine the script dies at L32, so it never sets `TORCH_CUDA_ARCH_LIST`, never loads MSVC and never tests the kernel (verifier correction: the audit said this happened only on the no-GPU/no-torch path). Once that is fixed, on machines with several VS versions the script loads the oldest toolchain.
- Fix: Escape `^)` or drop the parentheses. Use vswhere (17-14). Remove the arch block.

### 17-17 🟡 Both setup scripts report success when the kernel failed
**Verification:** ✅ Verified (severity adjusted: was 🟠 Medium). `_get_umi_kernel` returns `None` on every compile or preflight failure (L128–L239), so `python -c …` exits 0. `setup_rocm.sh` L46–L49 never checks the result.
  - The branch is not strictly dead: it fires if `import torchflat`/`torch` itself fails.
  - In the `.bat` this code is unreachable today (17-16).
  - The user is not misled silently: both scripts print `Kernel: FAILED` on the line just before "Setup complete!", and the loader logs a warning. What remains is a wrong exit status and a contradictory banner, which is Low.
- Location: [setup_cuda.bat:L74-L79](../setup_cuda.bat#L74), [setup_rocm.sh:L46-L49](../setup_rocm.sh#L46)
- Evidence: `print('Kernel:', 'LOADED' if k else 'FAILED')`. `_get_umi_kernel()` catches every failure and returns `None` (`_kernel_loader.py:L128-L239`); it never raises. The interpreter therefore exits 0, the `if %ERRORLEVEL% neq 0` branch is dead, and "Setup complete!" is printed. `setup_rocm.sh` does not check at all.
- Why it matters: The user believes the fused kernel is active and then runs the torch.sort fallback. That path is "20× slower, 44× more VRAM" (per the loader's own warning) and has different NaN handling (02-1), so results differ silently.
- Fix: `…; import sys; sys.exit(0 if k else 1)` and branch on it in both scripts.

**Improvements:**
- Delete the script and replace it with `python -m torchflat.diagnose`. That would be a ~20-line module printing `torch.version.cuda`, the detected `CUDA_HOME`, `where cl` and the kernel status, with a non-zero exit on failure. The loader already does all the detection.
- If the script stays, mention it in the README "Installation" section and store it with CRLF (`.gitattributes`).

---

## `setup_rocm.sh` — 53 lines — tracked-clean

**Role:** A Linux helper meant to be `source`d. It finds ROCm, `hipcc` and a C++ compiler, then test-compiles the UMI kernel. The README never mentions it.

**Walkthrough:**
- `L1–L3` Shebang and "Run: source setup_rocm.sh".
- `L5–L7` Banner.
- `L9–L19` If `/opt/rocm` exists, `export ROCM_HOME=/opt/rocm` (this silently overrides a user-set `ROCM_HOME`). Else use `$ROCM_HOME` if it is a directory. Else print an error and `return 1 2>/dev/null || exit 1`, which works both sourced and executed.
- `L21–L29` Use `hipcc` if it is on PATH; else prepend `$ROCM_HOME/bin`; else warn "Kernel compilation may use pip ROCm SDK instead."
- `L31–L41` Require `g++` or `clang++`, else return or exit 1.
- `L43–L46` The same `python -c` kernel probe as the `.bat`.
- `L48–L53` Print "Setup complete!" and the `export` hint.

**Issues:**

### 17-18 🟠 The script configures a toolchain the loader never uses; Linux ROCm always falls back
**Verification:** ✅ Verified. On HIP, `_get_umi_kernel` returns `None` if `_find_rocm72_sdk()` is `None` (L170–L179). That function returns a path only if `…/lib/llvm/bin/amdclang++.exe` exists (L479). Even when a Linux `_rocm_sdk_core` is importable (L473–L474), the `.exe` suffix never matches. `_compile_hip_rocm72` also hard-codes `.pyd`, `--offload-arch=gfx1200` and `_setup_msvc_env`. `ROCM_HOME` is set (L151–L155) but never read by any compile step. The one exception, a pre-existing cached `.so` in `csrc/build/` (L157), cannot arise on Linux because nothing builds it.
- Location: [setup_rocm.sh:L10-L29](../setup_rocm.sh#L10)
- Evidence:
  - On HIP, `_get_umi_kernel` only proceeds if `_find_rocm72_sdk()` returns a path. That function looks for `…/_rocm_sdk_core/lib/llvm/bin/amdclang++.exe` under `sys.prefix/Lib/site-packages` or `%APPDATA%` (`_kernel_loader.py:L464-L482`). It then compiles with `--offload-arch=gfx1200` (`L377`).
  - `ROCM_HOME`, `/opt/rocm` and `hipcc` are never used for compilation.
  - L28's "may use pip ROCm SDK instead" is false on Linux: the pip SDK path is Windows-only (`.exe`, `Lib/site-packages`).
- Why it matters: Every Linux AMD user who follows this script ends with "Kernel: FAILED" (after 17-17, it would at least say so). They then run the fallback path, even though the README (L80, L221) advertises ROCm support. Same root cause as 02-12.
- Fix: On Linux ROCm torch, use `torch.utils.cpp_extension.load` (it hipifies `.cu` automatically, the same as the CUDA branch) with `--offload-arch` taken from `torch.cuda.get_device_properties(0).gcnArchName`. Then this script can be deleted. Otherwise delete it now and document "ROCm: Windows + pip SDK + gfx1200 only".

### 17-19 🟡 `/opt/rocm` overrides an explicit `ROCM_HOME`; `python` may not exist
**Verification:** ✅ Verified. L10–L11 check `/opt/rocm` first and `export` over any user value, and L13 is reached only when `/opt/rocm` is absent. L46 calls bare `python`. This matters only outside a venv or conda, where `python` usually exists. It is also moot for compilation, because the loader never reads `ROCM_HOME` for building (17-18).
- Location: [setup_rocm.sh:L10-L15](../setup_rocm.sh#L10), [setup_rocm.sh:L46](../setup_rocm.sh#L46)
- Evidence: `if [ -d "/opt/rocm" ]; then export ROCM_HOME="/opt/rocm"` runs before the `$ROCM_HOME` check. `python -c …`: many distributions ship only `python3`.
- Why it matters: A user with ROCm 6.x in `/opt/rocm` and 7.x at a custom `ROCM_HOME` gets the wrong one. On Debian and Ubuntu without `python-is-python3`, the probe fails with "command not found".
- Fix: Check `${ROCM_HOME:-}` first, and use `"${PYTHON:-python3}"`.

---

## `.claude/settings.json` — 6 lines — untracked

**Role:** Project-level Claude Code settings. The file was created 2026-09-22 21:49, when this audit session was set up.

**Walkthrough:**
- `L1–L6` `{"enabledPlugins": {"skill-creator@claude-plugins-official": true, "claude-md-management@claude-plugins-official": true}}`. It enables two official plugins. It has no permissions, hooks, env or secrets.

**Issues:** None. It is harmless and contains no secrets.

**Improvements:** Decide explicitly: either commit it (team-shared settings) or add `.claude/` to `.gitignore`. As it stands it will be swept into any `git add -A`, together with `audit/`.

---

## `logs/*.json` — 35 files, 1,336 lines — gitignored (a few early ones exist only in the `refs/original` filter-branch backup)

**Role:** Machine- and hand-written performance records from the v0.5 "biweight + Track A/B pipeline" era (2026-03-28 12:30 to 03-29 10:09) on an AMD RX 9060 XT (16 GB) with torch `2.9.1+rocmsdk20260116` under Windows 11. They predate UMI: v0.8.0 is `f46d977`, 2026-03-30 05:17.

**Walkthrough (by family):**

- **`bench_real_tess_*.json` ×18 (10 lines each).**
  - Written by `benchmarks/bench_real_tess.py:L109-L121` (tracked). Keys: `timestamp`, `n_stars_loaded`, `n_processed`, `n_skipped`, `elapsed_s`, `stars_per_sec`, `device` (always `"cuda"`, which is torch's name for the HIP device), `peak_vram_mb`, and `sector_projection_min`, which is 19,618 / rate / 60 (hard-coded `total_stars = 19618`, sector 6).
  - The logs record no method, window, batch cap, kernel on/off, commit or torch version.
  - Headline runs, all with 0 stars skipped:

    | stamp | N | rate (stars/s) | peak VRAM (MB) | proj. min |
    |---|---:|---:|---:|---:|
    | 03-28 13:40 | 500 | 29.2 | 11,167 | 11.2 |
    | 03-28 13:42 / 13:51 | 1,000 | 32.8 / 32.7 | 11,167 | 10.0 |
    | 03-28 14:30 / 14:44 / 15:04 | 19,618 | 35.6 / 35.8 / 36.5 | 11,168 | 9.2 / 9.1 / 9.0 |
    | 03-28 20:36 / 20:45 / 21:04 | 1,000 | 29.8 / 31.5 / 29.4 | 11,167 | 11.0 / 10.4 / 11.1 |
    | 03-29 03:13 / 03:16 / 03:17 | 1,000 | 25.5 / 26.7 / 32.5 | 11,170 / 11,170 / 11,167 | 12.8 / 12.2 / 10.1 |
    | 03-29 09:48 / 09:53 / 09:58 | 500 | 8.2 / 8.4 / 8.5 | 14,018 | 39.7 / 39.0 / 38.5 |
    | 03-29 09:51 / 10:03 | 500 | 78.4 / 70.4 | 6,600 | 4.2 / 4.6 |
    | **03-29 10:09** | **19,618** | **87.5** | 6,600 | **3.74** |

  - The best logged full sector is **87.5 stars/s** (224.3 s). The paper claims 154 stars/s (01, 06, 08).
- **`profile_*.json` ×6 (57 lines each).**
  - Written by `benchmarks/profile_pipeline.py` (added in `87721af`, deleted in `70cc0e7`; last present in `ebd7cba`). Synthetic data, 20 stars × 18,000 points.
  - `pipeline.steps` gives per-step seconds and `total_time`. The total fell from 19.18 s (`interpolate_small_gaps` 13.8 s) to 3.75 s and then **2.97 s**, and later regressed to 5.10–5.74 s when `fft_highpass` took 2.9–3.6 s.
  - `biweight_internals`: window tensor `[20, 17640, 361]` float32 = 485.8 MB. `single_topk` 0.08–0.20 s against `single_sort` 0.037–0.054 s, which motivated switching topk to sort.
- **`timing_report_*.json` ×3 (105 lines each).**
  - Written by `benchmarks/timing_report.py` (deleted in `70cc0e7`). Config `B=50, L=15000, W_biweight=361, W_clip=25, N_pos=14640`.
  - Totals 2.653 / 2.642 / 2.526 s, i.e. 18.8 / 18.9 / 19.8 stars/s. Peak 9,620 MB.
  - Breakdown: `interpolate_gaps` ~25 %, `clip: MAD+threshold` ~21 %, `bw: 5_iterations` ~21 %, `bw: initial_median` ~11 %. "3 unfold+contiguous copies, 1008MB each" (50 × 14,640 × 361 × 4 B = 1,008 MiB).
- **`kernel_batch_sweep_20260329_035419.json` (89 lines) and `kernel_vs_sort_detail_20260329_032740.json` (99 lines).** No generator exists anywhere in git history.
  - The sweep ran on 500 stars. SORT versus the old masked-median HIP KERNEL at batch caps 30–150. The best is SORT at batch 30 (37.7/s, 5.8 GB), with SORT at batch 50 close behind (37.5/s, 9.6 GB). Throughput already halves at batch 70 (17.8/s, 13.5 GB peak) and keeps falling to 7.0/s at batch 150. The peaks above the 16 GB card (17.3–28.9 GB) imply spill to shared memory. KERNEL is slower than SORT at every cap except 70. *(Verifier: "collapses past 16 GB" corrected, since the drop starts at 13.5 GB.)*
  - The detail run is B=58: sort 3.27 s (17.7/s) against kernel 2.55 s (22.7/s), per step.
- **Narrative summaries ×6.** These are hand-written: prose `summary`, `finding`, `root_cause` and `decision` keys, with no generator.
  - `benchmark_final_20260328_130108` (82 lines): the optimisation list; the 20-star profile (6.73/s); scaling for 10–500 stars (wotan 5.5–6.2/s against GPU 3.3–7.6/s); a **projection for 15,000 stars: wotan sequential 40.5 min, "wotan_12workers_min 3.4"**, TorchFlat GPU 33.1 min; precision checks.
  - `full_sector_final_20260328_144814` (68 lines): sector 6, 19,618 stars, `fits_dir` = the Celix `sector_6` path; 548.7 s processing plus 104 s FITS loading; 35.8/s; batch cap 90; **"wotan_single_thread" 1.0/s (327 min)** and **"celix_wotan_12_worker" 4.2/s (78 min)**; hardware block; "tests 135 passed".
  - `kernel_analysis_final_20260329_033051` (44 lines): the quickselect kernel is 2.26× faster in isolation (`[90,15318,361]`, bit-identical) but slower in the pipeline. "Kernel disabled by default."
  - `kernel_multirow_analysis_20260329_034352` (33 lines): the `ROWS_PER_THREAD=8` variant; 3.02× faster in isolation; slower across batches (allocator fragmentation). "Kernel disabled by default (TORCHFLAT_USE_KERNEL=1 to enable)".
  - `batch_optimization_20260329_040354` (54 lines): batch cap 50, 38.2/s, 8.6 min per sector, 9,625 MB, "9.1x faster" than Celix.
  - `final_analysis_20260329_043141` (30 lines): the dummy-alloc experiment. Final figures: GPU-only 38.5/s (8.5 min), hybrid 59.3/s (5.5 min, "14.2x vs Celix"). "tests 152 passed". The "14.2x" is the v0.5.0 commit title (`d4b1e71`).

**Issues:**

### 17-20 🟠 The logs hold three mutually inconsistent wotan baselines; the paper uses the slowest 12-worker one
**Verification:** ✅ Verified, with a wording correction.
  - `full_sector_final` L23–L32 has 1.0/s (327 min) and 4.2/s (78 min). `benchmark_final` L61–L65 has 6.2/s at 500 stars, and L67–L71 has 40.5 and 3.4 min for 15,000 stars (15,000 / 204 s = 73.5/s). The paper text is at `overleaf/v2/preprint.tex` L464–L465 and L479.
  - Correction: 4.2/s is the slowest *12-worker* figure, not the slowest overall; 1.0/s single-thread is slower.
  - Addition: the tracked `results/speedup_comparison.md` (HEAD) adds two more wotan figures, "single-thread 4.9/sec" and "wotan biweight (12 workers) 22.4/sec" (detrend-only). In that file the 12-worker full pipeline (4.2/s, "0.9x") is *slower* than the single thread (4.9/s), which makes the inconsistency worse.
- Location: [full_sector_final_20260328_144814.json:L23-L32](../logs/full_sector_final_20260328_144814.json#L23), [benchmark_final_20260328_130108.json:L61-L71](../logs/benchmark_final_20260328_130108.json#L61), [results/speedup_comparison.md:L13-L24](../results/speedup_comparison.md#L13)
- Evidence:
  - `full_sector_final` has `"wotan_single_thread": {"rate": 1.0, "sector_time_min": 327}` and `"celix_wotan_12_worker": {"rate": 4.2, "sector_time_min": 78}`.
  - `benchmark_final`, written 1 h 47 min earlier the same day, has `"scaling": {"500_stars": {"wotan_rate": 6.2, …}}` and `"sector_projection_15000_stars": {"wotan_sequential_min": 40.5, "wotan_12workers_min": 3.4}`. 3.4 min is 40.5 / 12, an ideal-scaling projection equal to about 73.5 stars/s.
  - The paper (`overleaf/v2/preprint.tex:L463-L480`) says "4.2 stars per second for wotan with 12 CPU workers, a factor of 37 improvement".
  - Neither summary log has a generator script, and `bench_real_tess.py:L106-L107` hard-codes `~78 min`.
- Why it matters:
  - The 37× headline rests on the slowest 12-worker "wotan" figure. That figure is a Celix full-pipeline wall time, in which 12 workers (4.2/s) are slower than one thread in the other log (6.2/s) and in `results/speedup_comparison.md` (4.9/s).
  - Against the other logged numbers the factor ranges from 154/73.5 ≈ 2× to 154/1.0 = 154×.
  - This extends 06-8 and 08-10 with log-level evidence.
- Fix: Re-measure wotan biweight with the same window, the same I/O boundary, and `multiprocessing.Pool(12)` on the same 19,618 stars, using a committed script. Report detrend-only and full-pipeline rates separately. Delete the hard-coded 78 min.

### 17-21 🟡 The logs carry no provenance, predate UMI, and record stale decisions
**Verification:** ✅ Verified. `bench_real_tess.py` L110–L120 writes only the 9 keys listed, and `final_analysis` L16 and `kernel_multirow_analysis` L33 carry the `TORCHFLAT_USE_KERNEL=1` decision. Grep finds `TORCHFLAT_USE_KERNEL` nowhere in code, docs or CI. `full_sector_final:L8` is the gone Celix path. Of the 11 families, only bench_real_tess (tracked) and profile/timing_report (deleted in `70cc0e7`, recoverable from history) have generators, which leaves 8 without one. All log timestamps are 2026-03-28/29, before `f46d977` (2026-03-30 05:17).
- Location: [bench_real_tess_20260329_100923.json:L1-L10](../logs/bench_real_tess_20260329_100923.json#L1), [final_analysis_20260329_043141.json:L16](../logs/final_analysis_20260329_043141.json#L16), [full_sector_final_20260328_144814.json:L8](../logs/full_sector_final_20260328_144814.json#L8)
- Evidence:
  - The bench logs record neither method (biweight versus UMI) nor window, batch cap, kernel mode, git SHA or torch version. The 8.2/s and 78.4/s runs, both 500 stars on 03-29, are otherwise indistinguishable.
  - `"decision": "Kernel disabled by default (TORCHFLAT_USE_KERNEL=1 to enable)…"`. That variable exists nowhere in the current code; the current opt-out is `TORCHFLAT_NO_KERNEL`.
  - `"fits_dir": "C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6"` no longer exists (17-24).
  - 8 of the 11 families have no generator in git.
- Why it matters: None of the 35 logs can support a number in the UMI paper, and a reader could take them for evidence.
- Fix:
  - Move the logs to `archive/v0.5-logs/` with a README saying they predate UMI, or delete them.
  - Have `bench_real_tess.py` record `git rev-parse HEAD`, a dirty flag, `torch.__version__`, the GPU name, the method, `window_length`, the batch cap and the kernel status.

### 17-22 🟡 Per-step kernel-versus-sort "speed-ups" are timing-attribution artefacts
**Verification:** ✅ Verified. `kernel_vs_sort_detail` L5 has 0.11279 s and L20 has 0.000357 s, a ratio of 316. `kernel_analysis_final` L34–L35 states "282x" and "153x". `quality.py` L27–L29 are three elementwise ops. `assemble_batch` shows the same 25× swing (0.108 vs 0.0043 s), and it contains no median either, which supports a warm-up or sync-attribution artefact. The deleted `timing_report.py` has a `synchronize` call (1 hit in `ebd7cba`).
- Location: [kernel_vs_sort_detail_20260329_032740.json:L5](../logs/kernel_vs_sort_detail_20260329_032740.json#L5), [kernel_vs_sort_detail_20260329_032740.json:L20](../logs/kernel_vs_sort_detail_20260329_032740.json#L20), [kernel_analysis_final_20260329_033051.json:L34-L35](../logs/kernel_analysis_final_20260329_033051.json#L34)
- Evidence:
  - `quality_filter` takes 0.1128 s in sort mode and 0.000357 s in kernel mode (316×). `interpolate_gaps` takes 0.5967 s and 0.00387 s. `kernel_analysis_final` states "quality_filter: Kernel makes it 282x faster".
  - `quality.py` is three elementwise ops (`(quality & bitmask) == 0`, `isfinite` × 2) and calls no median. A median kernel cannot speed it up.
- Why it matters: This is most likely asynchronous work, or first-call allocation, being charged to whichever step synchronises next. The per-step conclusions in these logs ("153x", "282x") are not real. It matters only if anyone reuses them.
- Fix: None needed for the archive. Future profilers should `torch.cuda.synchronize()` before and after each step and discard a warm-up batch. The deleted `timing_report.py` did sync; this ad-hoc run evidently did not.

**Paper / referee relevance:**
- Table 3 and L463–L468 (154 stars/s, 37×, 2.1 min per sector, 3.4 ms against 234 ms): no log in `logs/` supports 154/s, and the baseline is inconsistent (17-20).
- A revision should replace the speed table with a committed, re-run benchmark, or drop the "×" claims against CPU and give absolute rates with hardware and I/O boundaries.

---

## Duplicate check (md5)

| Group | Files | md5 | Verdict |
|---|---|---|---|
| Design doc | `TORCHFLAT-DESIGN.md`, `TORCHFLAT-DESIGN (1).md` (both 59,308 B, 1,280 lines, gitignored) | `b6ec16c1…` both | byte-identical duplicate |
| Manuscript v1 | `overleaf/preprint.tex`, `overleaf/v1/preprint.tex`, `preprint.tex` inside `overleaf/paper.zip` (597 lines) | `80d0ba7d…` all three | identical |
| Manuscript (paper/) | `paper/preprint.tex` (597 lines) | `5823b354…` | v1 with 6 `\includegraphics{../figures/…}` path changes only (L255, L316, L328, L362, L392, L404), per `diff` |
| Manuscript v2 (submitted) | `overleaf/v2/preprint.tex` (660 lines), `preprint.tex` inside `overleaf/v2/paper_v2.zip` | `c9fc4c7e…` both | the only v2 copies |
| Bibliography | `overleaf/references.bib`, `overleaf/v1/…`, `overleaf/v2/…`, `paper/…` (156 lines each), plus the copies in both zips | `ad6818de…` all six | identical |
| Figures fig1–fig6 | `overleaf/`, `overleaf/v1/`, `overleaf/v2/`, both zips | identical within the group | they differ from `figures/fig*.pdf` only by PDF timestamps (5–6 bytes, see 08) |
| fig7 | `figures/fig7_weight_function.pdf` (untracked), `overleaf/v2/fig7_weight_function.pdf` | `708e3d08…` both | identical. No generator exists (07). |

### 17-23 🟡 Byte-identical duplicates invite edit drift during the revision
**Verification:** ✅ Verified. I re-ran md5.
  - Design doc: `b6ec16c1…` ×2, both 59,308 B.
  - v1 tex: `80d0ba7d…` for `overleaf/`, `overleaf/v1/` and inside `paper.zip`. `paper/preprint.tex` is `5823b354…`, and its `diff` hunks are exactly L255, L316, L328, L362, L392 and L404.
  - v2 tex: `c9fc4c7e…` for the file and inside `paper_v2.zip`.
  - bib: `ad6818de…` for all 4 files and both zip copies.
  - fig7: `708e3d08…` ×3, including the zip. fig1–fig6 match across `overleaf/`, `v1/`, `v2/` and both zips, and differ from `figures/` by 5–6 bytes.
- Location: [TORCHFLAT-DESIGN (1).md](../TORCHFLAT-DESIGN%20(1).md), [overleaf/preprint.tex](../overleaf/preprint.tex), [paper/preprint.tex](../paper/preprint.tex)
- Evidence: See the table above. There are three identical v1 `.tex` files, plus a fourth that differs only in paths, and six identical `.bib` files. `.gitignore:L20` calls `overleaf/` a "duplicate of paper/ + figures/", but `paper/` has no v2.
- Why it matters: The R1–R19 revision will edit one copy. The stale copies (`paper/`, `overleaf/` top level) look current and are the ones the `.gitignore` comment describes as authoritative.
- Fix: Delete `TORCHFLAT-DESIGN (1).md`, `overleaf/preprint.tex` and the top-level PDFs, `overleaf/references.bib` and `paper/preprint.tex`. Keep `overleaf/v2/` as the single source (under version control, per 17-11) and make `figures/` its figure source.

---

## `dist/` and `torchflat.egg-info/SOURCES.txt` — build outputs (gitignored), 2026-04-09 07:38

**Role:** Leftover output of the 0.9.22 release build. Both files are byte-identical to what is on PyPI (17-1).

**Walkthrough:**
- **Wheel** `torchflat-0.9.22-py3-none-any.whl` (67,733 B), 30 entries:
  - 14 `.py` modules plus `py.typed` (`__init__`, `_kernel_loader`, `_utils`, `batching`, `cli`, `clipping`, `gaps`, **`hierarchical`**, `highpass`, `normalize`, `pipeline`, `quality`, `umi`, `windows`).
  - `csrc/{hierarchical_ext.cpp, hierarchical_kernel.cu, umi_ext.cpp, umi_kernel.cu}`.
  - `csrc/build/{hierarchical_kernel_hip.cpp, test_combined.cpp, test_error_check.cpp, test_kernel.cpp, umi_kernel_hip.cpp}`.
  - `dist-info` (LICENSE, METADATA, WHEEL, entry_points, top_level, RECORD).
  - **No `.pyd`/`.so`**, which is correct for a `py3-none-any` wheel. Kernels are JIT-compiled at first use. On ROCm the loader writes the `.pyd` into the installed package's `csrc/build/`, which needs write access to site-packages. On CUDA it goes to the torch extensions cache.
  - The wheel's `__init__.py` equals HEAD: 0.9.22, with no H-UMI exports. So `hierarchical` is shipped but not advertised.
  - Not shipped: `cbv.py`, `depth_estimator.py` and `ld_detector.py`, which were created after 04-09.
- **sdist** `torchflat-0.9.22.tar.gz` (88,447 B): LICENSE, PKG-INFO, README.md, pyproject.toml, an auto-generated setup.cfg, **18 `tests/test_*.py`** (including the 4 untracked `test_hierarchical*.py`; there is no `conftest.py` or `__init__.py`, which is harmless because no test uses the conftest fixtures), the same package files, and `torchflat.egg-info/*`.
- **`SOURCES.txt`** (51 entries): LICENSE, README.md, pyproject.toml, the 18 test files, 15 package files, 6 egg-info files, 4 `csrc` sources and 5 `csrc/build/*.cpp`. It is consistent with the sdist.
- `requires.txt` has `torch>=2.1.0`, `numpy>=1.24.0`, `scipy>=1.10.0` and the `[dev]`/`[test]` extras. `entry_points.txt` has `torchflat = torchflat.cli:main`. PKG-INFO is Metadata-Version 2.4, License MIT.

**Issues:** Covered by 17-1 (not reproducible from git) and 17-5 (scratch and ignored sources in package-data).

**Improvements:** Delete `dist/` and `torchflat.egg-info/` from the working tree after each release, since they are stale and misleading. Build in CI (17-10).

---

## `data/` layout (`ls` only)

**Role:** The local raw-FITS archive for Kepler and K2 (gitignored). The TESS data lived outside the repo, in the Celix project.

**Walkthrough:**
- `data/kepler/`: **76,243** files for 61,323 unique KIC IDs, grouped by MAST timestamp:
  - long-cadence `_llc.fits`: `2010174085026` (Q5) 13,673, `2011177032512` (Q9) 16,474, `2013131215648` (Q17) 44,604.
  - short-cadence `_slc.fits` Q2 M1/M2/M3 (`2009201121230`/`2009231120729`/`2009259162342`): 502 / 478 / 512.
  - A header check on one Q17 file gives ORIGIN `NASA/Ames`, SOC `release/9.3.33`, `TIMEDEL` 0.0204 d (29.4 min), columns `SAP_FLUX`/`PDCSAP_FLUX`, `KEPMAG` present. This is the DR25-era long-cadence product.
  - There is **no Q2 long cadence**. The "Q2" sample in `validate_kepler_quarters.py` is 1-min short cadence (see 06).
- `data/k2/`: **21,008** `ktwo*-c05_llc.fits` (Campaign 5 long cadence, SOC `9.3.100`, PDCSAP from the Kepler pipeline, not EVEREST/K2SFF).
- **TESS (external):** `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/`, last modified **2026-07-05**. It now holds 15,889 `tic*_s0001.fits` files plus `kepler/` (30 files) and an empty `k2/`. A header check on one file gives `spoc-5.0.10-20200904`, `TIMEDEL` = 2 min, and `SAP_FLUX`/`PDCSAP_FLUX`/`TESSMAG` columns: SPOC 2-min light curves renamed `tic{TIC}_s{NNNN}.fits`. The directories `sector_6`, `sector_7` and `sector_12` are **absent**. The catalogs (`toi_catalog.csv`, `eb_catalog.csv`, `exoplanet_archive.csv`) are still present.

### 17-24 🟠 The TESS FITS behind the paper's TESS results no longer exist on this machine, and no manifest is committed
**Verification:** ✅ Verified. `ls …/Celix/data/fits/sector_*` fails. The folder has 15,891 entries (15,889 `tic*_s0001.fits` plus `kepler/`, which holds 30, and an empty `k2/`), with mtime 2026-07-05 16:28. The catalogs are still present. There are 36 `fits/sector_6` literals, i.e. 35 directory references plus the one `tic100478849_s0006.fits` path in `hierarchical/profile_layer2.py:L10`. There are also 3 `sector_7`, 3 `sector_12` and 7 root references.
  - Location fixed: `bench_real_tess.py` takes `--data-dir` and has no hard-coded path. Its L103 is the hard-coded `total_stars = 19618`. The tracked hard-coded path is at, for example, `bench_all_methods.py:L23`.
  - The files are public on MAST, so this is a local reproducibility gap, not irrecoverable loss. Medium is right.
- Location: [bench_all_methods.py:L23](../benchmarks/bench_all_methods.py#L23), [bench_real_tess.py:L103](../benchmarks/bench_real_tess.py#L103), [full_sector_final_20260328_144814.json:L8](../logs/full_sector_final_20260328_144814.json#L8)
- Evidence:
  - Grep over the `.py` files finds 35 literal references to `"…/Celix/data/fits/sector_6"`, 3 to `sector_7`, 3 to `sector_12`, 7 to the `fits` root and 1 to a specific `tic100478849_s0006.fits`.
  - `ls …/Celix/data/fits/sector_6` finds nothing. `ls …/fits | sed … | uniq -c` shows `15889 s0001`.
  - The repo holds no list of the 19,618 sector-6 TIC IDs, nor the 2,000 × 3-sector sample used by `multisector_validation_2k.json`.
- Why it matters:
  - None of the TESS numbers in the paper can be regenerated here without re-downloading: speed, the 1k-star method comparison, injection grids, the TESS part of the 802-planet recovery, and multisector.
  - The exact star sample cannot be reconstructed, because scripts take "the first N files in sorted order" of a directory that no longer exists.
  - The new R1/R2 detection experiments need exactly this data.
- Fix:
  - Re-download sectors 6, 7 and 12 SPOC 2-min light curves from MAST, for example with the bulk `curl` scripts.
  - Commit `data/manifests/{tess_s06,tess_s07,tess_s12,kepler_q*,k2_c05}.csv` (filename, TIC/KIC/EPIC, md5), and have every benchmark select stars by manifest.
  - Replace the hard-coded paths with one `TORCHFLAT_DATA` environment variable.

**Paper / referee relevance:**
- **R10 (data products).** From the files on disk and the loaders:
  - TESS: **SPOC 2-min PDCSAP** (`PDCSAP_FLUX`, `QUALITY`, bitmask 3455, `cli.py:L31-L37`). This is inferred for sector 6 from the surviving sector-1 file's provenance, because the sector-6 files are gone.
  - Kepler: **long-cadence PDCSAP** (Q5/Q9/Q17, SOC 9.3), plus Q2 **short cadence**.
  - K2: **C5 long-cadence PDCSAP** from the Kepler pipeline.
  - All should be cited with their MAST DOIs.
- **R6/R7/R11/R18 (stratify by magnitude).** Every file carries `TESSMAG` or `KEPMAG` in its primary header, so stratification needs no external catalog, only the files and a manifest.
- **R1/R2.** Detection experiments need the sector-6/7/12 data restored first (17-24).

---

## Git working-tree state

**Walkthrough:**
- **History.** 13 commits. The last is `116b9ec`, 2026-04-09 07:34 +0530 ("v0.9.22: Updated README with arXiv link"). `refs/original/refs/heads/main` still holds the pre-`filter-branch` history (`5a8fc83`, `7d5a73c`, `c56d606`), which contains some early `logs/*.json`. There are no tags.
- **Modified (9)**, diffstat +1,500 / −4,567 including deletions:
  - `.gitignore` (+14)
  - `figures/generate_figures.py` (+1,315)
  - `results/README.md` (drops the "Old results" list; 304 → 802 planets; "Commit: v0.9.21")
  - `results/method_comparison_1k.json` (19 lines)
  - `results/speedup_comparison.md` (18 lines)
  - `torchflat/__init__.py` (+H-UMI exports; `__version__` goes to 0.9.21)
  - `torchflat/_kernel_loader.py` (+93: the hierarchical kernel loader)
  - `torchflat/cli.py` (`--method {umi,hierarchical}`)
  - `torchflat/umi.py` (+34/−2: `del` of every intermediate plus `torch.cuda.empty_cache()`. It is commented as a workaround for "silent tensor corruption near the VRAM limit" on HIP/Windows with ≥1000 stars; see 02 for what that implies about earlier results).
- **Deleted (5):** `results/asymmetry_validation.json`, `injection_grid.json`, `known_planet_recovery.json`, `known_planet_recovery_4methods.json` and `multisector_validation.json`, all marked "OLD" in HEAD's README. The tracked `benchmarks/injection_grid.py`, `validate_asymmetry.py` and `validate_multisector.py` still write to those names.
- **Untracked (165 files excluding `audit/` and `.claude/`; ~47 MB; mtimes 2026-04-07 → 04-25):**
  - `torchflat/`: `cbv.py`, `depth_estimator.py`, `hierarchical.py`, `ld_detector.py`, `csrc/hierarchical_ext.cpp`, `csrc/hierarchical_kernel.cu`. **3,676 lines.**
  - `tests/`: `test_depth_estimator.py`, `test_hierarchical{,_batch,_correlation,_kernel}.py`, `test_ld_detector.py`. **1,610 lines.**
  - `benchmarks/*.py`: 32 scripts (TLS/LRT/iTLS detection, tiers 1–5, sigma/LD sweeps, crowding, multi-sector). **9,567 lines.**
  - `benchmarks/hierarchical/`: 31 scripts. **9,382 lines.**
  - `benchmarks/results/`: 38 files (JSON plus one `.npz`). `results/hierarchical/`: 26 files (23 JSON + 3 MD). Together about **41 MB**; the largest is `fig1_ld_injection.json` at 6.5 MB.
  - `figures/`: 26 files (13 PDF + 13 PNG): `fig1_ld_injection`, `fig7`–`fig19`, `fig8_humi_comparison`.
  - **24,235 lines of code in total.**
- **Ignored and never committed (April-relevant):** `docs/` (14 files, 5,589 lines), `overleaf/v2/` (the submitted manuscript), `torchflat/csrc/build/hierarchical_kernel_hip.cpp` (required by the loader on ROCm), `benchmarks/results/tls_detection_umi_humi.json` (input to the merge), and 11,440 cache `.npy` files (correctly ignored).

### 17-25 🔴 About 24k lines of April work exist only in one working tree, and a partial commit would crash `import torchflat`
**Verification:** ✅ Verified. The working-tree `__init__.py` L6–L10 import `torchflat.hierarchical`, which `git status` shows as `??`. I recounted every group: 165 untracked (6 package, 6 test, 32 + 31 benchmark scripts, 38 + 26 results, 26 figures), 47.0 MB (41.3 MB of results). The line counts are 3,676 + 1,610 + 9,567 + 9,382 = 24,235. mtimes run from 2026-04-07 to 04-25. Diffstat: 14 files, +1,500/−4,567. The last commit is 2026-04-09.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/17-25.py` (.venv312, TORCHFLAT_NO_KERNEL=1) copies the working-tree content of the 17 tracked `torchflat/` files, which is what `git commit -a` would record, into a scratch tree with no untracked files, then imports it in a fresh interpreter. The import raises `ModuleNotFoundError: No module named 'torchflat.hierarchical'` at `__init__.py` line 6, and `import torchflat.cli` fails the same way. The control (the same tree plus the 6 untracked package files) imports cleanly. Caveat: the stale editable `torchflat 0.1.0` in .venv312 (its `_EditableFinder` maps `torchflat` to `D:\TorchFlat\torchflat`) hides the crash on this machine, because it pulls `hierarchical.py` from the working tree (rc = 0 until that finder is removed). A partial commit would therefore pass local tests and break CI (`pip install -e ".[test]"` on a fresh checkout) and every clone. Counts recomputed exactly: 165 untracked files (excluding audit/ and .claude/), 46.96 MB, and 3,676 + 1,610 + 9,567 + 9,382 = 24,235 code lines. mtimes run 2026-04-07 → 04-25; the last commit is 2026-04-09. There is no stash, no other branch or worktree, and `git log --all -- torchflat/hierarchical.py` is empty. `dist/` 0.9.22 wheel has a 1,486-line `hierarchical.py` against 2,112 lines in the working tree. 🔴 is proportionate: a single copy of 24k lines, plus an import crash hidden locally.
  - Severity kept High for the data-loss exposure of the H-UMI code, tests, benchmarks and results. Nothing else holds a current copy; PyPI 0.9.22 has only an early 1,486-line `hierarchical.py`.
  - The manuscript part is mitigated by the arXiv and Overleaf copies (see 17-11).
- Location: [__init__.py:L6-L10](../torchflat/__init__.py#L6)
- Evidence:
  - The working-tree `__init__.py` (modified) has `from torchflat.hierarchical import (hierarchical_detrend, hierarchical_detrend_batch, CorrelationStructure,)`, while `git status` shows `?? torchflat/hierarchical.py`.
  - `git commit -a` (tracked changes only) would publish an `__init__` that raises `ModuleNotFoundError: No module named 'torchflat.hierarchical'` on every import, in CI and for every user of `main`.
  - The rest of the April work (see the counts above) has been uncommitted for five and a half months. Last commit 2026-04-09; newest untracked file 2026-04-25.
- Why it matters:
  - Data loss: a single disk holds the only copy of the H-UMI implementation, its tests, the ~60 detection and stress benchmarks that bear on R1/R2, their 41 MB of results, and (17-11) the manuscript and design docs.
  - A crash: the obvious "commit what's modified" path breaks the package.
- Fix: Today, push a private backup branch (`git switch -c wip/april-humi && git add -A && git commit`, after fixing 17-12 so the needed inputs are included), with the user's explicit go-ahead. Then land it on `main` in reviewable pieces. The pieces should follow the UMI-only paper decision:
  1. UMI-relevant fixes: the `umi.py` memory fix, `_kernel_loader` and CLI.
  2. Detection benchmarks plus results that bear on R1/R2.
  3. H-UMI (module, kernel, tests) behind a green CI (17-7, 17-8).

### 17-26 🟡 Leftover repository cruft
**Verification:** ✅ Verified. `git for-each-ref` lists `refs/original/refs/heads/main` → `5a8fc83`. Its history (`5a8fc83`, `7d5a73c`, `c56d606`) holds `logs/*.json`, 9 of them in `5a8fc83`. `git ls-files benchmarks` shows `.gitkeep` plus 12 scripts. `.benchmarks/` is empty. `injection_grid.py:L224`, `validate_asymmetry.py:L303` and `validate_multisector.py:L223` write the deleted names.
- Location: [benchmarks/.gitkeep](../benchmarks/.gitkeep)
- Evidence:
  - `git for-each-ref` lists `refs/original/refs/heads/main` (a `filter-branch` backup that still reaches pre-rewrite commits containing `logs/`).
  - `benchmarks/.gitkeep` is tracked although `benchmarks/` holds 12 tracked scripts.
  - Tracked scripts write to the 5 deleted result names.
  - `.benchmarks/` is an empty pytest-benchmark directory.
- Why it matters: This is minor. The backup ref defeats the purpose of the history rewrite locally, and inflates `git log --all` (it is how the `logs/` history above was found).
- Fix: `git update-ref -d refs/original/refs/heads/main`, `git rm benchmarks/.gitkeep`, delete `.benchmarks/`, and point the three tracked scripts at `_2k`/`_umi` filenames or delete them.

---

## Cross-file observations

- **Hard-coded absolute paths (reproducibility).** 86 literal paths in `benchmarks/` and `figures/`:
  - 35 × `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/sector_6` (gone), 3 × `sector_7`, 3 × `sector_12`, 7 × the Celix `fits` root.
  - 8 × the Celix `toi_catalog.csv` and 1 × `eb_catalog.csv` (both still present).
  - 27 × `D:/TorchFlat/data/kepler` and 1 × `D:/TorchFlat/data/k2`.
  - One `TORCHFLAT_DATA`/`TORCHFLAT_CATALOGS` environment variable, read in a 10-line `benchmarks/_paths.py`, would replace all of them.
- **Environment drift.**
  - The logs record torch `2.9.1+rocmsdk20260116` on Python 3.13.
  - `C:\Python313` now has torch **2.11.0** with rocm-sdk 7.2.0.dev0.
  - `.venv312` has torch 2.4.1 plus `torch-directml`.
  - Both environments hold a stale editable `torchflat 0.1.0`.
  - No lockfile or `pip freeze` exists anywhere, so the environment that produced the paper's numbers cannot be reconstructed (17-2, 17-4).
- **Three results locations.** Tracked `results/` (paper era), untracked `benchmarks/results/` (April detection and stress work), and untracked `results/hierarchical/` (H-UMI). The gitignored `logs/` is a fourth. Pick one: `results/<topic>/`, with small summary JSONs committed and multi-MB per-star records attached to a GitHub release or Zenodo.
- **Inconsistent defaults and constants across infrastructure.**
  - The sector size 19,618 is hard-coded in `bench_real_tess.py` and the logs.
  - The Celix "78 min" baseline is hard-coded in `bench_real_tess.py:L106` and in the console script (`cli.py:L392`, "vs Celix wotan 12-worker: ~78 min", verifier addition). It reappears in the paper as 4.2/s.
  - Kernel opt-in (`TORCHFLAT_USE_KERNEL`, logs) versus opt-out (`TORCHFLAT_NO_KERNEL`, code and CI).
  - CUDA ≥ 12.8 (README L221) versus "any `v*`" (setup_cuda.bat).
- **Undocumented helpers.** Neither setup script is mentioned in the README. Both duplicate detection logic that already lives in `_kernel_loader.py`, and both misreport failures (17-17). `setup_cuda.bat` does not even run to completion, because of the L33 syntax error (17-16). Its MSVC block is the one piece the loader lacks on the CUDA path. Replacing both with a `torchflat diagnose` subcommand deletes about 140 lines of shell and batch.
- **Release discipline.** Six PyPI releases, zero tags, a wheel built from a dirty tree, and a CI that neither builds nor publishes. A tag-triggered publish job plus a `git status --porcelain` guard fixes 17-1 permanently.
- **What CI would say today.**
  - HEAD, as is: lint fails (ruff drift, 17-7) and tests pass. Checkout/setup-python are old Node-20 majors, which the runner now forces onto Node 24 (17-9).
  - HEAD plus the April work: lint fails even with ruff pinned (4 F401, 7 F841, 17 E702), tests fail (5 H-UMI failures plus batman, 17-8), and a partial commit crashes on import (17-25).

---

## Verification summary

Adversarial pass, 2026-09-22. I opened every cited line in the six config files and in their callees (`_kernel_loader.py`, `cli.py`, `pipeline.py`, `quality.py`, `bench_real_tess.py`, `merge_tls_results.py`). I also checked:

- the evidence I could re-derive read-only: sha256 of `dist/` against the PyPI JSON, the extracted wheel against HEAD and the working tree, `tar -tzf` of the sdist, `git status`/`ls-files`/`for-each-ref`/`tag`, `gh run view`, and `gh release list`;
- ruff 0.16.8 and 0.15.8, both run with `--no-cache` so the repo cache is untouched;
- setuptools config validation on a scratchpad copy of the pyproject, md5 of every duplicate including zip members, all 35 logs parsed with Python, and `ls | wc -l` of `data/` and the Celix folder;
- a **stubbed replica of `setup_cuda.bat`** run in `cmd.exe` from the scratchpad, with python, nvcc and `where cl` replaced by `cmd /c exit` and no GPU code.

No repo file except this one was modified.

| ID | Severity | Verdict | Note |
|----|----------|---------|------|
| 17-1 | 🟠 Medium | ✅ Verified | Hashes match PyPI. The wheel has working-tree `cli.py`/`_kernel_loader.py` and uncommitted `hierarchical*`. No tags or releases. Added: the published `--method hierarchical` crashes with TypeError. |
| 17-2 | 🟠 Medium | ✅ Verified | 0.9.22 / 0.9.21 / 0.1.0 (both editables, `Requires: numpy, torch`) / "v0.9.21" in results README. |
| 17-3 | 🟠 Medium | ✅ Verified | No scipy import in HEAD or the wheel. astropy/matplotlib are lazy CLI imports. batman is lazy in `ld_template`. README L78 also lists SciPy. |
| 17-4 | 🟡 Low | ✅ Verified | Counts corrected: TLS 9, batman 5, celerite2 1 script. |
| 17-5 | 🟠 Medium | ✅ Verified | Corrected: only `test_kernel.cpp` references `masked_median_cuda`. The other two are HIP fill smoke tests. |
| 17-6 | 🟡 Low | ✅ Verified | setuptools 81 and 82 both emit both deprecation warnings. |
| 17-7 | 🟠 Medium | ✅ Verified | Re-ran: 131 findings in total and 33 on tracked-clean files with 0.16.8; HEAD is clean on 0.15.8, where 28 findings, all in untracked files, include 17 E702 (fix amended). |
| 17-8 | 🟠 Medium | ✅ Verified | pytest_cpu.txt matches. The batman tests *fail* at call time (lazy import) rather than error. |
| 17-9 | 🟡 Low (was 🟠) | ✅ Verified | The annotation is confirmed, but GitHub forces these majors onto Node 24 instead of failing them. No breakage shown. |
| 17-10 | 🟡 Low | ✅ Verified | No 3.11 cell, the env var is a no-op on CPU (L128 before L130), and no nvcc/hipcc anywhere in CI. |
| 17-11 | 🟠 Medium | ✅ Verified | Wording fixed: 4.2/s is restated in tracked docs, and the manuscript also exists on arXiv and Overleaf. The risk is real for `docs/` and `logs/`. |
| 17-12 | 🟠 Medium | ✅ Verified | Merge L13/L15/L64. Two progress JSONs and one `tier3_cache` `.npz` are unignored. |
| 17-13 | 🟡 Low | ✅ Verified | All line numbers are exact (L27, L46, L49, L51/L55, L120). |
| 17-14 | 🟠 Medium | ✅ Verified | Replica prints `Found: ` (empty) and calls `""`. Currently masked by 17-16. The fix is corrected because `_setup_msvc_env` is HIP-only. |
| 17-15 | 🟠 Medium | ✅ Verified | Replica picks the alphabetically last match. The bug is live, since it runs before the L32 abort and the variables persist with no `setlocal`. |
| 17-16 | 🟠 Medium (was 🟡) | ✅ Verified | **Understated.** `. was unexpected at this time.` aborts the script at L32 on every run (LF and CRLF), making L35–L87 unreachable. |
| 17-17 | 🟡 Low (was 🟠) | ✅ Verified | Exit 0 on failure is confirmed, but `Kernel: FAILED` is printed just before the banner. Unreachable in the `.bat` today. |
| 17-18 | 🟠 Medium | ✅ Verified | `amdclang++.exe`-only SDK lookup, `.pyd`, gfx1200 and MSVC. `ROCM_HOME` is never used to compile. |
| 17-19 | 🟡 Low | ✅ Verified | `/opt/rocm` is checked first, and `python` is bare. |
| 17-20 | 🟠 Medium | ✅ Verified | "Slowest" corrected to "slowest 12-worker" (1.0/s single-thread is slower). Tracked `results/speedup_comparison.md` adds 4.9/s and 22.4/s. |
| 17-21 | 🟡 Low | ✅ Verified | 9 keys only. `TORCHFLAT_USE_KERNEL` appears nowhere in code. 8 of 11 families have no generator. |
| 17-22 | 🟡 Low | ✅ Verified | 316× is recomputed. `assemble_batch` (no median) shows the same 25× swing, which supports the artefact reading. |
| 17-23 | 🟡 Low | ✅ Verified | Every md5 in the table was reproduced, including the zip members. |
| 17-24 | 🟠 Medium | ✅ Verified | Sector dirs are absent and the Celix folder now holds sector 1. Location fixed to `bench_all_methods.py:L23`, because `bench_real_tess.py` takes `--data-dir`. |
| 17-25 | 🔴 High | ✅ Verified | 165 files, 24,235 lines and 47.0 MB recounted. `__init__` imports untracked `hierarchical.py`. |
| 17-26 | 🟡 Low | ✅ Verified | Backup ref reaches 9 early logs. `.gitkeep` plus 12 scripts. Three writers of deleted names. |

**Counts:** 26 issues. 26 ✅ verified, 0 ❌ refuted, 0 ⚠️ unclear. Final severities: 🔴 1, 🟠 14, 🟡 11. Three severities were adjusted: 17-16 went up (Low to Medium), and 17-9 and 17-17 went down (Medium to Low).

**Corrections made in place:**
- **Batch summary:** the `setup_cuda.bat` L32 abort was added, and the "slowest baseline" wording was fixed.
- **pyproject walkthrough:** the import counts were fixed.
- **`setup_cuda.bat` Role:** it wrongly said the loader auto-loads MSVC for CUDA; it does so only for HIP.
- **`.gitignore` Effect:** the ignored `csrc/build` files are 40, not 44, and the ignored JSONs are 5, not 4.
- **Logs:** `kernel_batch_sweep` throughput drops from batch 70 (13.5 GB), not "past 16 GB".
- **Git state:** the `umi.py` diffstat is +34/−2, not +36.
- **Cross-file:** `cli.py:L392` also hard-codes "~78 min".
- **Issue locations and wording:** 17-5, 17-7, 17-11, 17-14, 17-20 and 17-24.

**Spot checks (≥3 per documented item):**
- pyproject: L2, L7, L10, L16, L19, L25–29 and L53 match. README images use raw.githubusercontent URLs.
- ci.yml: the 51 lines, the matrix, L29–L30 and L34 match. The run durations match `gh run view`.
- `.gitignore`: 255 lines, with the L32–L44 additions, the L46 orphan comment and L120. Commit `7357a41` added the `docs/` rule.
- `setup_cuda.bat`: 87 lines, L11–L15, the L24 escapes, the L43–L69 block and the L74 probe.
- `setup_rocm.sh`: 53 lines, L10–L19, L28 and L46.
- `.claude/settings.json`: 6 lines, mtime 21:49.
- logs: 35 files and 1,336 lines. All 18 bench rows match the table. Profile totals are 19.18/3.75/2.97/5.10/5.74/5.17 s. timing_report config and totals match, and so do the batch-sweep rows.
- `dist/`: 30 wheel entries, 18 sdist tests, no `conftest.py`, SOURCES.txt has 51 entries, and requires.txt matches.
- `data/`: 76,243 / 21,008 files, 61,323 KICs, and the per-timestamp counts all match.
- git: 13 commits, 9 M / 5 D / 165 untracked, and 14 files +1,500/−4,567.

**Coverage:** every assigned item has its own section: pyproject, ci.yml, `.gitignore`, both setup scripts, `.claude/settings.json`, the logs (all 11 families), the duplicate check, `dist/` plus SOURCES.txt, `data/`, and the git working tree. Each code file's walkthrough covers every block or section. Nothing needed adding beyond the verifier notes above.

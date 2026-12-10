# 01 — Core package: pipeline, preprocessing, CLI

> **Scope.** Line-by-line audit of the 12 files on TorchFlat's end-to-end preprocessing path, 1,757 lines in total: `torchflat/__init__.py`, `py.typed`, `_utils.py`, `quality.py`, `normalize.py`, `gaps.py`, `windows.py`, `clipping.py`, `batching.py`, `highpass.py`, `pipeline.py`, `cli.py`.
>
> **Callees read only far enough to judge correctness:** `umi.py`, `csrc/umi_kernel.cu`, `hierarchical.py` (signatures only), `benchmarks/bench_real_tess.py`, `pyproject.toml`, and the paper's speed section.
>
> **How suspected bugs were checked:** small in-memory CPU runs on synthetic data and on real SPOC files:
> - TESS sector-1 `tic*_s0001.fits`, from the external Celix archive (20,076 rows each);
> - Kepler Q17 `kplr*_llc.fits`, from `data/kepler`.
>
> The repo was not modified. Audit date: **2026-09-22**.
>
> **Paper line numbers** (e.g. "paper L185", "Table L530", "preprint L216–L223") refer to `overleaf/v2/preprint.tex`, the manuscript the referee reviewed. In `paper/preprint.tex` the same passages are at L184, L215/L519–L520 and L200–L202/L453–L455. *(Verifier note.)*
>
> **Severity legend:**
> - 🔴 **High**: wrong results, crash, data loss, or an invalid science claim.
> - 🟠 **Medium**: latent bug, fragile or misleading code, or a reproducibility hazard.
> - 🟡 **Low**: dead code, style, nit.

## Batch summary

- **How Track A flows.**
  1. `cli._load_fits` reads HDU 1 (`PDCSAP_FLUX`, `SAP_FLUX`, `QUALITY`/`SAP_QUALITY`) and hands off to `preprocess_sector`, which calls `preprocess_track_a`.
  2. `cpu_prescan` runs in numpy, one star at a time. It counts valid points and small-gap insertions, finds the longest segment, and flags degenerate stars.
  3. `bucket_stars` pads each star up to the next multiple of 1000.
  4. `compute_max_batch` sizes batches from a VRAM heuristic. The cap is 50, but it does not apply to an explicit `max_batch` override. CPU gets 1 unless `max_batch` or `vram_budget_gb` is given. *(Verifier correction: the original said "CPU always gets 1".)*
  5. `assemble_batch` copies the raw cadence grid, fills holes of ≤4 cadences by linear interpolation in a Python loop, and copies to the device.
  6. Then, in order: `quality_filter`, `detect_gaps`, and `rolling_clip` (25-sample rolling median, symmetric 5σ).
  7. `umi_detrend` uses the fused HIP/CUDA kernel if the tensor is on CUDA and W ≤ 512. Otherwise it uses the torch.sort fallback.
  8. `normalize_track_a` computes x/median − 1 and clamps to ±0.5.
  9. `extract_windows` cuts windows at 4 scales.
- **How Track B flows.** Same front end, applied to SAP flux, followed by `conservative_clip` (global 10σ), `fft_highpass` (5-day brick wall), `normalize_track_b` (robust z-score), then pad or truncate to 20,000 samples.
- **Detrending method selection:** there is none. The pipeline hard-codes `umi_detrend`. The new, uncommitted `--method hierarchical` CLI flag is not wired to anything and crashes (01-23).
- **CPU vs GPU:** the only device-dependent branches are inside `umi_detrend` (kernel vs fallback) and in `compute_max_batch` (CPU means batch size 1). The pipeline passes raw NaN flux at masked cadences, and the two UMI paths handle that very differently. On a real TESS star the CPU/fallback path returns a finite value for only 12,726 of 17,508 valid cadences (01-19).
- **Real SPOC files break three assumptions:**
  - The files contain NaN-TIME rows (815 of 20,076 in TESS S1; 255 of 1,556 in Kepler Q17). `detect_gaps` therefore returns a NaN cadence and **no segments** for every real star (01-7). Every **Track B curve comes out all zeros** (01-17).
  - The raw grid is longer than the compacted length used for padding, so the **last ~1,076 cadences (~1.5 d, ~5 % of a sector) are silently truncated** (01-13).
  - Masked NaNs poison the torch fallback (01-19).
  - *(Verifier addendum)* Masked NaNs also poison Track B's FFT. `fft_highpass` "zeroes" by multiplying with the mask, and NaN × 0 = NaN. Once 01-7 is fixed and the cadence is finite, every real Track B curve becomes **all NaN** instead of all zeros (reproduced: 19,000 of 19,000 NaN). See 01-17.
- **Transits removed before UMI sees them:** Track A's symmetric 25-sample rolling clip deletes transit points whenever the transit spans fewer than ~13 cadences. At Kepler/K2 29.4-min cadence, all 165 in-transit points of a 3 h / 2,000 ppm transit were clipped (01-10).
- **Track B filter artefact:** Track B high-passes SAP flux without centring it. The DC level, multiplied by the zero-fill and the taper, rings through the brick-wall filter. In a synthetic test the output std was 455–1,010 against white noise of 20, and a pure-noise star produced \|z\| up to 9.5 (01-16).
- **CLI crashes on documented usage:**
  - `--method hierarchical` raises a TypeError (01-23).
  - The default `--output-format fits` with Track B on hits an astropy column-length ValueError (01-24).
  - The "falling back to CPU" message never changes the device actually passed to the pipeline (01-25).
- **CLI options that do nothing:** `--cval` and `--cutoff-days` are parsed, printed and written to `summary.json`, but never applied. `--mission` switches column names but not the quality bitmask (01-26).
- **Default drift:**
  - `preprocess_track_a` defaults to asymmetry 1.5 and 10 iterations. `umi_detrend`, the CLI, the README and the paper all use 2.0 and 5.
  - `benchmarks/bench_real_tess.py`, the full-pipeline speed benchmark, uses the pipeline defaults (01-20).
  - None of the 18 `logs/bench_real_tess_*.json` shows the paper's 154 stars/s. The best full-sector run is 87.5 stars/s, and no log records its configuration.
- **Tuned in samples for TESS 2-min, not in days:**
  - Clip window 25.
  - Prescan `window_samples=360`.
  - VRAM heuristic `win=360`.
  - Window scales 256–8192.
  - The TESS bitmask is hard-coded inside `assemble_batch`.
  - This undercuts the multi-mission claims.
- **Working-tree hazards:** `__init__.py` imports the **untracked** `hierarchical.py`. `__version__` went backwards to 0.9.21, while pyproject and HEAD say 0.9.22.

---

## `torchflat/__init__.py` — 23 lines — modified (uncommitted)

**Role:** Package entry point. Defines the version string and re-exports the public API: UMI, hierarchical, pipeline entry points and default window scales.

**Walkthrough:**
- `L1` Module docstring.
- `L3` `__version__ = "0.9.21"`, maintained by hand. The uncommitted diff changes it **from 0.9.22 to 0.9.21**.
- `L5` `from torchflat.umi import umi_detrend`.
- `L6–L10` *(uncommitted addition)* Eager import of `hierarchical_detrend`, `hierarchical_detrend_batch` and `CorrelationStructure` from `torchflat/hierarchical.py`, which is 2,112 lines long and **untracked** (`?? torchflat/hierarchical.py`).
- `L11` `preprocess_sector`, `preprocess_track_a`, `preprocess_track_b` from `pipeline`.
- `L12` `DEFAULT_WINDOW_SCALES` from `windows`.
- `L14–L23` `__all__` with 8 names; the diff added the 3 hierarchical names.
- **Uncommitted diff, in summary:** adds the hierarchical imports and exports, and downgrades the version string.
- *Verifier spot-check:* the following were confirmed against the source and `git diff HEAD`:
  - L3 version;
  - L6–L10 import;
  - `__all__` with 8 names;
  - the diff contents.

**Issues:**

### 01-1 🟠 `__version__` regressed to 0.9.21 and disagrees with packaging metadata
**Verification:** ✅ Verified. Working-tree L3 is `"0.9.21"`, and `git diff HEAD` shows `-__version__ = "0.9.22"`. `pyproject.toml` L7 and the `__init__.py` inside the local `dist/torchflat-0.9.22-py3-none-any.whl` both say 0.9.22. The CLI prints the version at cli.py L215 and writes it at L310.
- Location: [__init__.py:L3](../torchflat/__init__.py#L3)
- Evidence:
  - Working tree: `__version__ = "0.9.21"`.
  - `git diff HEAD` shows `-__version__ = "0.9.22"`.
  - `pyproject.toml` L7: `version = "0.9.22"`.
- Why it matters:
  - The CLI prints `TorchFlat v{torchflat.__version__}` and writes it to `summary.json` ([cli.py:L310](../torchflat/cli.py#L310)). Every run from this tree therefore records the wrong provenance.
  - `importlib.metadata` for an installed wheel reports 0.9.22.
- Fix: keep one source of truth. Use `__version__ = importlib.metadata.version("torchflat")` with a fallback for source checkouts, or a dynamic version in pyproject.

### 01-2 🟠 Package import now depends on an untracked 2,112-line module
**Verification:** ✅ Verified. L6–L10 import from `torchflat/hierarchical.py` (2,112 lines, listed as `??` by `git status`; not in `git ls-files`). *Verifier addendum:* the local `dist/torchflat-0.9.22-py3-none-any.whl` already bundles the untracked `hierarchical.py`, `csrc/hierarchical_kernel.cu`, `csrc/hierarchical_ext.cpp`, `csrc/build/hierarchical_kernel_hip.cpp` and `csrc/build/test_*.cpp`. It was built from a dirty tree, so an upload of that wheel would not match the v0.9.22 git commit either.
- Location: [__init__.py:L6-L10](../torchflat/__init__.py#L6)
- Evidence: `from torchflat.hierarchical import (hierarchical_detrend, hierarchical_detrend_batch, CorrelationStructure,)`, while `git status` shows `?? torchflat/hierarchical.py`.
- Why it matters:
  - If this `__init__.py` is committed without `hierarchical.py`, or combined with a HEAD checkout, `import torchflat` raises ImportError. That breaks UMI-only users and the CLI too.
  - The eager import also makes every UMI user pay hierarchical's import cost and exposes them to its import-time failures.
- Fix: commit both files together. Alternatively, expose hierarchical lazily with a PEP 562 module `__getattr__`, so the UMI path never imports it.

**Improvements:**
- Use lazy imports for heavy optional submodules.
- Derive the version from a single source.
- Write `torchflat.__version__` plus `git rev-parse HEAD` into every result JSON.

**Paper / referee relevance:** The paper advertises `pip install torchflat`. The released version must match the code that produced the results, and today the version string cannot be trusted to show that.

---

## `torchflat/py.typed` — 0 lines — tracked-clean

**Role:** PEP 561 marker that tells type checkers the package ships inline type hints.

**Walkthrough:**
- The file is empty (0 bytes), which is what PEP 561 requires.
- *Verifier spot-check:* `wc -l` gives 0. The file is tracked (`git ls-files`) and is present in `dist/torchflat-0.9.22-py3-none-any.whl` and the sdist.

**Issues:**

### 01-3 🟡 PEP 561 marker probably not shipped, and some hints are not valid types
**Verification:** ❌ Refuted in part. The main claim is wrong: `torchflat/py.typed` **is** inside both `dist/torchflat-0.9.22-py3-none-any.whl` and the sdist, and `torchflat.egg-info/SOURCES.txt` lists it. Setuptools ≥ 69 packages `py.typed` automatically, and the build environment has 82.0.1. Only the `callable | None` annotation nit is correct (pipeline.py L45 and L247; mypy reports `valid-type`, but it is harmless at runtime because of `from __future__ import annotations`).
- Location: [py.typed](../torchflat/py.typed), [pyproject.toml:L52-L53](../pyproject.toml#L52)
- Evidence:
  - ~~`[tool.setuptools.package-data] torchflat = ["csrc/*.cu", "csrc/*.cpp", "csrc/build/*.cpp"]`, and there is no `MANIFEST.in`. As a result, `py.typed` is not packaged into the wheel.~~ *(Refuted: the built wheel contains `torchflat/py.typed`. Listing it in package-data explicitly is still harmless and removes any dependence on the setuptools version.)*
  - [pipeline.py:L45](../torchflat/pipeline.py#L45) annotates `progress_callback: callable | None = None`. `callable` is a builtin function, not a type, so mypy rejects the annotation for downstream users.
- Fix:
  - Add `"py.typed"` to package-data.
  - Annotate the callback as `Callable[[int, int], None] | None`.

---

## `torchflat/_utils.py` — 97 lines — tracked-clean

**Role:** Shared constants (quality bitmasks, point and segment thresholds) and two tensor helpers: `masked_median` and `pad_to_length`.

**Walkthrough:**
- `L1–L5` Docstring, `from __future__ import annotations`, `import torch`.
- `L11–L16` Quality bitmasks:
  - `TESS_QUALITY_BITMASK = 0b0000110101111111` equals 3,455 = bits 1, 2, 4, 8, 16, 32, 64, 256, 1024, 2048. This covers AttitudeTweak through ApertureCosmic, plus Discontinuity, CollateralCosmic and Straylight. It **excludes 128 (ManualExclude)**, 512, 4096 and 8192.
  - `KEPLER_QUALITY_BITMASK = 0b0001111111111111` equals 8,191 (bits 0–12).
  - `QUALITY_BITMASK` is set to the TESS value.
  - No provenance is given for 3,455.
- `L18` `MIN_POINTS = 100`: minimum valid points per star, used by the prescan.
- `L19` `GAP_THRESHOLD = 5.0`: a gap of at least 5 median cadences is a segment boundary.
- `L20` `MIN_SEGMENT_LENGTH = 50`: minimum valid points per UMI window. `umi.py` L88–L89 rescales it for small W; nothing else does.
- `L27–L66` `masked_median(x, mask) -> Tensor[...]`:
  1. Returns NaN for an empty last dimension (L41–L43).
  2. Clones `x` and writes +inf where `~mask` (L47–L48).
  3. Computes `n_valid = mask.sum(-1)` (L50).
  4. Runs a full `torch.sort` along the last dimension, O(N log N) (L53).
  5. Gathers indices `(n−1)//2` and `n//2` and averages them, matching numpy's even-length convention (L56–L61).
  6. Returns NaN where `n_valid == 0` (L64).
  - Dtype and device are preserved. NaN or +inf values *at mask=True positions* still count as valid (see 01-4).
- `L73–L97` `pad_to_length(tensors, target_len, pad_value=0.0)`:
  - Right-pads a list of 1-D tensors into a `[B, target_len]` tensor, using the first tensor's dtype and device.
  - An empty list raises IndexError. Any input longer than `target_len` raises a shape error.
- *Verifier spot-check:* the following were confirmed against the source:
  - 3455 = bits {1, 2, 4, 8, 16, 32, 64, 256, 1024, 2048};
  - 8191 = bits 0–12;
  - L18–L20 constants;
  - `masked_median` steps at L41–L64;
  - `pad_to_length` behaviour.

**Issues:**

### 01-4 🟠 `masked_median` counts NaN values at mask=True positions, which biases the median upward
**Verification:** ✅ Verified. L48/L50 count every mask=True value, and `torch.sort` puts NaN last. On tic114890866_s0001 (CPU fallback), `masked_median(detrended, valid)` = 1.000230 while the median of the finite values is 0.999831. The reported value sits at the 0.688 quantile of the finite values, which reproduces the "~0.69-quantile" figure. Minor correction: the trend is NaN in the **last** W//2 cadences of the copied row as well as the first.
- Location: [_utils.py:L47-L50](../torchflat/_utils.py#L47)
- Evidence:
  - Code: `working[~mask] = float("inf")` and then `n_valid = mask.sum(dim=-1)`.
  - `torch.sort` places NaN after +inf. A NaN at a valid position therefore increases `n_valid` while sorting beyond every finite value.
  - Reproduced: `x=[1,2,nan,3,inf]`, `mask=[T,T,T,T,F]` returns **2.5**, while the median of the finite valid values is 2.0.
- Why it matters:
  - `normalize_track_a` calls this on `detrended`. That array is NaN wherever the trend is NaN but `valid_mask` is still True: the first W//2 = 180 cadences of every star, plus thousands of NaN-poisoned cadences on the fallback path (01-19).
  - On a real star processed through the fallback, the Track A "median" is effectively about the 0.69-quantile, which shifts every normalized window.
- Fix: add `mask = mask & torch.isfinite(x)` at the top of the function. That one line also protects the other callers (`umi.py` L78, `hierarchical.py`).

### 01-5 🟠 The TESS bitmask 3455 omits bit 128 (Manual Exclude), so the pipeline interpolates SPOC-excluded cadences back in
**Verification:** ✅ Verified. 3455 = 0b110101111111 has no bit 7. On tic114890866_s0001, `assemble_batch` turned 304 NaN cadences finite, and 301 of them passed `quality_filter`, all with `QUALITY == 128`. 963 NaN-PDCSAP rows carry bit 128. The hazard is specific to the interpolating pipeline: scripts that compact with `isfinite(PDCSAP)` (e.g. many benchmarks using `q & 3455`) drop those cadences anyway, because SPOC stores them as NaN.
- Location: [_utils.py:L12](../torchflat/_utils.py#L12), consumed at [batching.py:L157-L169](../torchflat/batching.py#L157)
- Evidence:
  - Code: `TESS_QUALITY_BITMASK: int = 0b0000110101111111  # = 3455`. Bit 7 (128) is not set.
  - On three real TESS S1 SPOC stars, `assemble_batch` interpolated 304 cadences per star, and 301 of them survived `quality_filter`.
  - All 301 have `QUALITY == 128`. In the raw file, 963 NaN-PDCSAP cadences carry bit 128.
- Why it matters:
  - SPOC deliberately NaNs manually excluded cadences. The pipeline linearly re-creates them (for runs of ≤4) and then treats them as measurements in `detrended`, in the windows and in Track B.
  - That fabricates data, lowers the apparent scatter, and can paper over ingress or egress.
  - lightkurve's default TESS mask includes ManualExclude, and the source of 3455 is not documented anywhere.
- Fix:
  - Document where 3455 comes from and state it in the paper (R10).
  - Add bit 128, and consider 4096 and 8192 for later sectors.
  - Do not interpolate across cadences that are NaN in the input product. At minimum, return an `interpolated` mask.

### 01-6 🟡 `pad_to_length` is dead code in the package
**Verification:** ✅ Verified. A repo-wide grep (excluding venvs) finds callers only in `tests/test_utils.py`. `assemble_batch` pads with its own `torch.zeros`.
- Location: [_utils.py:L73-L97](../torchflat/_utils.py#L73)
- Evidence: grep finds callers only in `tests/test_utils.py`. `assemble_batch` does its own padding with `torch.zeros`.
- Fix: delete the function and its test, or use it inside `assemble_batch`.

**Improvements:**
- Replace the bitmask constants and `cli.MISSION_PRESETS` with one `MISSION_BITMASK = {"tess": 3455, "kepler": 8191, "k2": 8191}`, with a provenance comment per bit.
- `torch.nanquantile` would handle NaNs natively. However, `torch.quantile` has an input-size limit (about 16M elements), which the `[B, N_pos, 25]` rolling-clip tensors exceed. Keep the sort-based helper and just add the `isfinite` guard.

**Paper / referee relevance:** R10 — the paper should state the quality bitmask (3,455 for TESS, 8,191 for Kepler) and say that holes of ≤4 cadences are linearly interpolated.

---

## `torchflat/quality.py` — 30 lines — tracked-clean

**Role:** Vectorized good-data mask combining the quality bitmask with finite-value checks.

**Walkthrough:**
- `L1–L7` Docstring and imports; the default is `QUALITY_BITMASK` (TESS).
- `L10–L30` `quality_filter(flux, time, quality, bitmask=QUALITY_BITMASK) -> bool[B, L]` returns `(quality & bitmask) == 0`, ANDed with `isfinite(flux)` and `isfinite(time)`.
  - Works on any device. `quality` must be an integer dtype.
  - It knows nothing about padding. The padded tail (flux 0, time 0, quality 0) evaluates to **True**, so callers must AND in the padding mask. The pipeline does this at L114 and L212.
- *Verifier spot-check:* the following were confirmed against the source:
  - L27–L29 expressions;
  - default `bitmask=QUALITY_BITMASK` (L14);
  - pipeline L114 and L212 AND in the padding mask.

**Issues:** None in the file itself. The bitmask it receives is always the TESS default (see 01-21 and 01-26).

**Improvements:** Note in the docstring that padding evaluates as valid, or accept an optional length or padding mask.

---

## `torchflat/normalize.py` — 52 lines — tracked-clean

**Role:** Final per-star normalization: relative flux for Track A, robust z-score for Track B.

**Walkthrough:**
- `L1–L7` Imports (`masked_median`).
- `L10–L29` `normalize_track_a(flux, valid_mask)`:
  1. `med = masked_median(flux, valid_mask)` gives one median per star, shape `[B]`.
  2. Computes `flux / med − 1`, clamps to `[−0.5, 0.5]`, and zeroes invalid positions.
  - `torch.clamp` propagates NaN, so NaN at valid positions (trend edges, fallback poisoning) survives into the windows (01-9).
  - Because it divides by each star's median, it also removes a constant per-star offset such as UMI's −451 ppm, **from the windows only**. The `detrended` output keeps the offset.
- `L32–L52` `normalize_track_b(flux, valid_mask)`:
  1. Center = masked median; MAD = masked median of absolute deviations.
  2. `scale = (1.4826·MAD).clamp(min=1e-8)`, then z = (x − center) / scale.
  3. Invalid positions are set to 0.
  - This costs two full sorts over `[B, L]`.
- *Verifier spot-check:* the following were confirmed against the source:
  - L25–L29 (median, clamp ±0.5, zeroing);
  - L45–L52 (1.4826 factor, clamp 1e-8, zeroing).

**Issues:** None specific to this file; NaN propagation is tracked in 01-4 and 01-9.

**Improvements:**
- Return an effective mask, `valid_mask & isfinite(flux)`, so downstream steps see where values are really usable.
- The ±0.5 clamp silently saturates eclipses deeper than 50 %; document it.
- The code writes the same constant as `1.4826` here and as `/0.6745` in clipping.py; use one named constant.

**Paper / referee relevance:** R9/R17 — Track A windows are median-normalized per star, so the constant UMI offset is removed there. It persists in `detrended`, which is the array a user would pass to BLS or TLS.

---

## `torchflat/gaps.py` — 132 lines — tracked-clean

**Role:** Segment labelling from time jumps, used by the clip, UMI, high-pass and window steps. It also contains a vectorized GPU small-gap interpolator that the package never calls.

**Walkthrough:**
- `L1–L7` Imports and `GAP_THRESHOLD`.
- `L10–L52` `detect_gaps(time, valid_mask, gap_threshold=5.0) -> (segment_id int32 [B, L], median_cadence [B])`:
  1. `dt` is the difference of the **raw** time grid, shape `[B, L−1]` (L31).
  2. `torch.median(dt, dim=-1)` runs over all of `dt` (L36). That includes padding zeros, the negative jump into the padding, and any NaN. torch's median takes the lower middle for even lengths.
  3. Clamp to 1e-10 (L39), then `gap_ratio >= threshold` marks a boundary (L42).
  4. `cumsum` with a leading 0 produces the segment IDs (L44–L50).
  - `valid_mask` and `L` are never used.
- `L55–L132` `interpolate_small_gaps(flux, time, valid_mask, max_gap=4)`:
  1. Returns early if nothing is invalid (L82–L83).
  2. Finds the nearest valid index on each side: `cummax` for the left neighbour, flipped `cummin` for the right (L90–L100).
  3. `gap_size = right − left − 1`. A position qualifies if it has both neighbours and its gap is at most `max_gap` (L103–L108).
  4. Gathers the neighbour values and interpolates linearly by index fraction (L115–L126).
  5. Writes the filled values and marks them valid (L129–L130).
  - `time` is never read, and no package code calls this function.
- *Verifier spot-check:* the following were confirmed against the source:
  - L31 `dt` on the raw grid;
  - L36 `torch.median`;
  - L39 clamp 1e-10;
  - L44–L50 cumsum;
  - L82–L83, L90–L100 and L129–L130 in `interpolate_small_gaps`.

**Issues:**

### 01-7 🔴 On real SPOC light curves, `detect_gaps` returns a NaN cadence and no segments; it also ignores `valid_mask`
**Verification:** ✅ Verified. On tic114890866_s0001, `detect_gaps` returned `median_cadence = nan` and 1 segment. All three S1 files have 815 NaN-TIME rows, and the Kepler Q17 files have 255. *Verifier addendum:* in S1 the NaN-TIME rows (indices 9524–10338, `QUALITY=8`) **are** the orbit gap, so across the raw grid no finite `dt` exceeds 5 cadences (0 boundaries even with `nanmedian`). A NaN-safe cadence alone does not restore segmentation. The second fix bullet (boundaries from the time since the previous *valid* sample) is required.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/01-7.py` and `audit/_recheck/01-7_impact.py` (CPU, TORCHFLAT_NO_KERNEL=1; real FITS through `cpu_prescan`→`assemble_batch`→`quality_filter`→`detect_gaps`). tic114890866, tic114916975 and tic114917400 (S1) each have 815 NaN-TIME rows: contiguous idx 9524–10338, all `QUALITY=8`, which is the orbit gap. Each gives `median_cadence = nan` and 1 segment. 3 Kepler Q17 files (255 NaN-TIME rows of 1,556) also give nan and 1 segment. The valid-pair cadence is 2.000 min. Raw-grid finite `dt` gives 0 boundaries, while valid-only times give 43 (44 segments, largest gap 1.135 d), so the valid-based boundary fix is confirmed as necessary. Synthetic: 1 NaN time plus a 2-d jump gives nan and 1 segment (2 without the NaN); a 4.2-d flagged run with finite times gives 1 segment, so the mask is unused. Consequence (b) holds: `fft_highpass` on the S1 SAP batch returns 0 nonzero samples. Consequence (a) is measurable too: UMI with valid-based segments (NaN-safe flux) changes 1,490 valid points by >100 ppm (max 2,265 ppm). 🔴 is proportionate.
- Location: [gaps.py:L31-L36](../torchflat/gaps.py#L31), [gaps.py:L12](../torchflat/gaps.py#L12)
- Evidence:
  - Code: `dt = time[:, 1:] - time[:, :-1]` and `median_cadence = torch.median(dt, dim=-1).values`.
  - SPOC LC files contain NaN-TIME rows (TESS S1: 815 of 20,076; Kepler Q17: 255 of 1,556), and `assemble_batch` copies them unchanged.
  - Unlike `nanmedian`, `torch.median` returns NaN if any input is NaN. `median_cadence` is then NaN, every `gap_ratio >= threshold` comparison is False, and `segment_id` is all zeros.
  - Reproduced:
    - One NaN time plus an inserted 2-day gap gives "median cadence nan, n segments 1".
    - A 4.2-day run of flagged cadences with finite times also gives 1 segment, because `valid_mask` is never read.
- Why it matters:
  - **(a)** On real data, segment awareness is switched off throughout the pipeline. The UMI kernel, `extract_windows` and `fft_highpass` all see one segment per sector. The paper's speed table still lists "gap handling" as part of what was timed.
  - **(b)** The NaN cadence reaches `fft_highpass`. Its `if cadence > 0` guard fails silently, so **every Track B curve is zero**. Running `preprocess_sector` on two real S1 stars gave 0 nonzero samples in `track_b_curve` (see 01-17).
  - **(c)** This function segments on the raw grid, and only at time jumps. `cpu_prescan` segments on valid-only times, at runs of 5 cadences. The pipeline therefore uses two different definitions of a segment.
- Fix:
  - Compute the cadence on valid pairs: `masked_median(dt, valid[:, 1:] & valid[:, :-1])`. `umi.py` L76–L78 already does this.
  - Place boundaries on the time elapsed since the previous *valid* sample: forward-fill valid indices with `cummax`, then gather. That way long flagged or NaN runs split segments.
  - Add a unit test with NaN-time rows.

### 01-8 🟡 `interpolate_small_gaps` is dead code with an unused `time` argument
**Verification:** ✅ Verified. It is called only in `tests/test_gaps.py`. `time` (L57) is never read in the body (L75–L132).
- Location: [gaps.py:L55-L60](../torchflat/gaps.py#L55)
- Evidence: only `tests/test_gaps.py` calls it. The pipeline interpolates in a Python loop inside `assemble_batch` instead, with the comment "faster than GPU cummax/cummin". `time` is never read; the interpolation uses index fractions.
- Fix: delete it together with its tests, or make it the single implementation (see 01-15) and drop the `time` parameter.

**Improvements:** Return a cadence computed on valid pairs from one helper and share it with UMI (`umi.py` L76–L78), the high-pass and the prescan, which currently each compute cadence their own way.

**Paper / referee relevance:** The speed table's "gap handling" is not actually exercised on SPOC data. Any timing of the "full pipeline" measured a code path with segmentation disabled.

---

## `torchflat/windows.py` — 87 lines — tracked-clean

**Role:** Track A step that extracts fixed-length multi-scale windows for ML.

**Walkthrough:**
- `L7–L12` `DEFAULT_WINDOW_SCALES = [(256,128), (512,256), (2048,512), (8192,2048)]`, given in **samples**.
  - At TESS 2-min cadence that is 8.5 h, 17 h, 2.8 d and 11.4 d.
  - At Kepler long cadence it is 5.2 d, 10.5 d, 41.8 d and 167 d.
- `L15–L40` Signature and docstring. Returns a dict keyed by window size. Each value holds CPU tensors: `windows [N, w]`, `window_times [N, 2]` (start and end time) and `star_indices [N]`.
- `L41–L52` If L < win, return empty tensors for that scale.
- `L54–L58` `unfold` views (no copies) of flux, segment, mask and time, each `[B, N_win, w]`.
- `L60–L62` A window is valid if every point shares the first point's segment and every point is valid.
- `L65–L76` `nonzero`, then a boolean-index gather (this copies), then `.cpu()`. Start and end times are the first and last samples. The star index is column 0 of `nonzero`, which is row-major and so matches the boolean-mask order.
- `L78–L85` `del` of the views, then store. The `del` frees nothing because the views alias the input, so the comment "Free GPU memory" overstates it.
- *Verifier spot-check:* the following were confirmed against the source:
  - scales at L7–L12 (8.5 h / 17 h / 2.8 d / 11.4 d at 2 min; 5.2 / 10.5 / 41.8 / 167 d at 29.4 min);
  - L45 short-L guard;
  - L61–L62 validity test;
  - L76 star index from `nonzero` column 0.

**Issues:**

### 01-9 🟠 "Valid" windows can contain NaN
**Verification:** ✅ Verified. L60–L62 never check finiteness. Reproduced **24 of 104** `windows_256` rows containing NaN on tic114890866_s0001 (CPU, pipeline defaults α=1.5 and 10 iterations). NaN edges occur at both ends of the copied row, not only the first 180 cadences.
- Location: [windows.py:L60-L62](../torchflat/windows.py#L60)
- Evidence:
  - Code: `window_valid = (seg_windows == seg_windows[:, :, 0:1]).all(dim=-1)` then `window_valid &= mask_windows.all(dim=-1)`. Finiteness is never checked.
  - `normalized` is NaN wherever the UMI trend is NaN but `valid_mask` is True. That covers:
    - the first W//2 = 180 cadences of every star;
    - windows with fewer than `min_segment_points` valid samples;
    - the fallback NaN poisoning from 01-19.
  - Two real S1 stars run through `preprocess_sector(device="cpu")`: **24 of 104** and **18 of 88** `windows_256` rows contain NaN.
- Why it matters: NaN windows fed to an ML model poison a batch (NaN loss) or are silently mis-scored.
- Fix: add `window_valid &= torch.isfinite(windows_gpu).all(dim=-1)`. Better still, have the pipeline set `valid_mask &= torch.isfinite(detrended)` right after detrending, so every later step sees the true mask.

**Improvements:**
- Remove the no-op `del` statements and the misleading comment.
- Define the scales in days and convert them with the cadence, so windows are comparable across missions.
- Index with `valid_indices` directly (`windows_gpu[vi[:,0], vi[:,1]]`) instead of computing both the boolean mask and `nonzero`.

---

## `torchflat/clipping.py` — 85 lines — tracked-clean

**Role:** Outlier rejection before detrending: a rolling clip for Track A and a global clip for Track B.

**Walkthrough:**
- `L1–L8` Imports (`torch.nn.functional`, `masked_median`).
- `L11–L60` `rolling_clip(flux, valid_mask, segment_id, sigma=5.0, window_size=25)`:
  1. `unfold` gives `[B, L−24, 25]` (L34–L35).
  2. Masked median per window, using a full sort (L36).
  3. Replicate-pad 12 samples on each side (L39–L41), with a length fix for even window sizes (L44–L47).
  4. Absolute residuals (L51).
  5. Invalid positions are set to +inf, then `torch.median` runs over the whole star (L52–L54).
  6. Threshold is `sigma·MAD/0.6745`, with MAD clamped to at least 1e-10 (L57).
  7. Keeps points with `residuals <= threshold`. This is **symmetric**: both tails are clipped (L59–L60).
  - `segment_id` is unused ("reserved"). The window crosses segment boundaries and is measured in **samples**.
- `L63–L85` `conservative_clip(flux, valid_mask, sigma=10.0)`: global masked median and masked MAD; threshold `sigma·MAD/0.6745` (**no clamp**); symmetric.
- *Verifier spot-check:* the following were confirmed against the source:
  - `window_size=25` (L16);
  - replicate pad of `25//2 = 12` (L39–L41);
  - +inf masking then `torch.median` (L53–L54);
  - `mad.clamp(min=1e-10)` (L57);
  - `conservative_clip` has no clamp (L84).

**Issues:**

### 01-10 🔴 Track A's symmetric 25-sample rolling clip deletes transits at long cadence, and short transits at 2-min cadence
**Verification:** ✅ Verified. L59–L60 clip symmetrically, and the window is 25 samples. An independent synthetic run (90 d span, P = 10 d, σ=5) reproduced the mechanism:
- 29.4-min cadence, 3 h / 2,000 ppm / 200 ppm: **54 of 54** in-transit points clipped.
- 29.4-min cadence, 6 h / 1,000 ppm / 100 ppm: 96 of 109 clipped.
- 2-min cadence, 3 h: 0 of 270 clipped.
- A 13-sample (26 min) 2-min transit survives, consistent with the ≥13-sample threshold.

Counts differ from the table only because the span and period differ.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/01-10.py` and `01-10_debug.py`. `rolling_clip` at its defaults on synthetic box transits clips these in-transit points: 29.4 min, 3 h/2,000/200 ppm → 55/55; 29.4 min, 6 h/1,000/100 ppm → 84/110; 29.4 min, 10 h → 0/183; 2 min, 3 h → 0/267; 2 min, 20 min (10 samples) → 92/92; 2 min, 26 min (13 samples) → 0/117; 0 out-of-transit points in every case. End to end, `preprocess_track_a(device="cpu")` on real Kepler Q17 kplr000757076 with an injected 3 h, P = 5 d box: at 5,000 and 10,000 ppm, **0 of 32** in-transit cadences are finite in `detrended`, against 30/32 with the clip disabled. The 2,000 ppm transit survives on this star (28/32) only because the inflated MAD (01-11: 324 vs 179 ppm) lifts the threshold to about 2,400 ppm. Loss therefore starts once the depth exceeds about 5× the (inflated) rolling-residual scale. 🔴 is proportionate: hot-Jupiter-class transits are erased at Kepler/K2 cadence.
- Location: [clipping.py:L15-L16](../torchflat/clipping.py#L15), [clipping.py:L59-L60](../torchflat/clipping.py#L59)
- Evidence:
  - Code: `window_size: int = 25`, in samples rather than days, and `clip_mask = residuals <= threshold`, which clips both tails.
  - A rolling median only follows a dip that fills at least half its window, about 13 samples. A shorter dip leaves residuals of roughly its full depth.
  - Synthetic check with white noise, box transits and `sigma=5`:

    | Cadence | Transit | Noise | In-transit points clipped |
    |---|---|---|---|
    | 2 min | 3 h, 5,000 ppm | 200 ppm | 0 of 89 (fine) |
    | 29.4 min (Kepler/K2 LC) | 3 h, 2,000 ppm | 200 ppm | **165 of 165** |
    | 29.4 min | 6 h, 1,000 ppm | 100 ppm | **249 of 330** |

  - At 2-min cadence the same mechanism removes transits shorter than about 25 min (USPs around M dwarfs) whenever per-point SNR exceeds 5.
- Why it matters:
  - Clipped points become `valid_mask=False`. `umi_detrend` then writes NaN for them (`detrended` is masked by `valid_mask`), and every window that contains them is dropped.
  - `torchflat umi_detrend --mission kepler|k2` therefore strips most high-SNR transits from its output.
  - This happens *before* UMI and contradicts UMI's purpose, which is to preserve dips.
- Fix:
  - Clip upward outliers only in Track A (`flux - rolling_med <= threshold`, keep dips), which matches UMI's asymmetric design.
  - Express the window in days, at least 3× the longest transit of interest, and convert it with the cadence.
  - Add an injection test at Kepler cadence.

### 01-11 🟠 The rolling clip's "MAD" is an inflated quantile, not a masked median
**Verification:** ✅ Verified. L53–L54 put +inf at invalid positions and take `torch.median` over the full row. On tic114890866_s0001 the result was 13.7734 against a masked MAD of 12.4258 (+11 %), matching the audit exactly.
- Location: [clipping.py:L49-L54](../torchflat/clipping.py#L49)
- Evidence:
  - Code: `res_masked[~valid_mask] = float("inf")` then `mad = torch.median(res_masked, dim=-1).values`.
  - If a fraction f of the row is invalid (flagged, NaN or bucket padding), this returns the 0.5/(1−f) quantile of the valid residuals.
  - When f ≥ 0.5 it returns +inf, and nothing is clipped at all.
  - On a real S1 star: **13.77**, against a masked MAD of **12.43** (+11 %).
  - The comment says the code does this "to avoid padding/NaN affecting the result", which is the opposite of what happens.
- Fix: `mad = masked_median(residuals, valid_mask)`. The helper is already imported.

### 01-12 🟡 `conservative_clip` lacks a MAD floor; `rolling_clip` takes an unused `segment_id`
**Verification:** ✅ Verified. L84 has no clamp, whereas `rolling_clip` L57 clamps at 1e-10. `segment_id` (L14) is documented as "reserved" and never read.
- Location: [clipping.py:L84](../torchflat/clipping.py#L84), [clipping.py:L14](../torchflat/clipping.py#L14)
- Evidence:
  - `threshold = (sigma * mad / 0.6745)` has no `.clamp`. With MAD = 0 (quantized or saturated flux), only points exactly equal to the median survive.
  - `segment_id` is documented as "reserved for future use".
- Fix: clamp the MAD as `rolling_clip` does. Drop `segment_id`, or use it to stop the rolling window crossing segment boundaries.

**Improvements:**
- Use one named constant instead of `1/0.6745` here and `1.4826` in normalize.py.
- A NaN-filled `unfold` followed by `torch.nanmedian(dim=-1)` is simpler than a masked full sort over `[B, L, 25]`.

**Paper / referee relevance:**
- R3 (timescales): because this clip is defined in samples, the protected timescale is 25 cadences: 50 min on TESS, 12 h on Kepler. That is independent of the documented 0.5-day UMI window.
- The paper never mentions this pre-clip, yet it is part of the timed "full pipeline" (Table `tab:speed`).

---

## `torchflat/batching.py` — 238 lines — tracked-clean

**Role:** CPU pre-scan, length bucketing, batch assembly (padding, interpolation, host-to-device copy) and VRAM-based batch sizing.

**Walkthrough:**
- `L1–L13` Imports; `logging.getLogger("torchflat")`.
- `L20–L94` `cpu_prescan(times, fluxes, qualities, bitmask=QUALITY_BITMASK, gap_threshold=5.0, min_points=100, window_samples=360)`. A Python loop over stars that, for each one:
  1. Builds the valid mask (L38). With `n_valid < 2` the star is degenerate (L41–L51).
  2. Computes `dt` on **valid-only** times and its median cadence, forcing ≤0 to 1e-10 (L53–L57).
  3. Counts small gaps, 1.5 < ratio < 5, as `n_insertions += round(gr) − 1`, with an inner Python loop (L62–L65).
  4. Splits segments at ratio ≥ 5 on valid-only times and finds the longest (L68–L71).
  5. Sets `post_filter_length = n_valid + n_insertions` (L73).
  6. Marks the star degenerate if `n_valid < 100` or `max_segment < 360` (L75–L82).
- `L101–L121` `bucket_stars(prescan, bucket_width=1000)`: bucket key = `floor(pfl/1000)·1000 + 1000`, which is always greater than pfl; buckets are returned sorted by key.
- `L128–L185` `assemble_batch(star_indices, times, fluxes, qualities, pad_length, device)`:
  1. Allocates zero tensors: time float64, flux float32, quality int32, lengths, valid.
  2. For each star, sets **`n = min(len(t), pad_length)`** (L153–L154). The **raw** arrays are copied without compaction.
  3. A Python `while` loop over *every cadence* linearly interpolates invalid runs of ≤4 cadences. It uses the **hard-coded TESS bitmask**; the interpolated mask `v` is discarded afterwards (L157–L171).
  4. Copies t, f and q into the row; `valid_mask[j, :n] = True` marks padding only (L173–L177).
  5. Calls `.to(device)` on each tensor.
- `L192–L209` `estimate_peak_vram(L, win, dtype_bytes=4)`: bytes per star for the old unfold/sort path.
  - Base is 17 B per point. Windows cost 4+4+1 B × N_pos·win, plus 4 per-iteration window tensors and int64 indices.
  - Not representative of the direct kernel path, which allocates only `[B, L]` and `[B, N_pos]`.
- `L212–L238` `compute_max_batch(pad_length, win=360, device, vram_budget_gb, max_batch_override, safety_factor=0.8)`:
  - Priority: explicit override, then the budget, then `total_memory − 4 GiB`. CPU returns 1, but only when neither an override nor `vram_budget_gb` is given (L231–L232).
  - The budget and auto-detect results are capped with `min(max_batch, 50)`. The override path returns `max(1, override)` uncapped (L221–L222). *(Verifier correction.)*
- *Verifier spot-check:* the following were confirmed against the source:
  - `bucket_stars` key formula (L112);
  - `n = min(L, pad_length)` (L154);
  - `base = L * 17` (L204);
  - `headroom = 4 GiB` (L229).

**Issues:**

### 01-13 🔴 `assemble_batch` silently truncates every real light curve
**Verification:** ✅ Verified. Reproduced on tic114890866_s0001: 20,076 raw rows, prescan `n_valid` 18,210 + 313 insertions = pfl 18,523, bucket 19,000, `lengths = 19000`, so the last 1,076 rows are dropped. Neither `cli._load_fits` nor `benchmarks/bench_real_tess.py::load_tess_lc` compacts the arrays, so both the CLI and the speed benchmark truncate.
**Independent recheck (2nd pass):** ◐ Partially — "every real light curve" is overstated. Truncation happens only when the raw row count exceeds the 1000-wide bucket above the compacted length. It holds for TESS S1: 40/40 stars go from 20,076 raw rows to 19,000, dropping 852–992 valid cadences (1.49 d), and `preprocess_sector` returns length-19,000 `trend`/`detrended` for tic114890866. But 12 Kepler (Q7/Q10/Q17) and K2 C5 files are **not** truncated: raw 4,634/4,768/1,556/3,663 < pad 5,000/5,000/2,000/4,000, with 0 valid cadences dropped. Checked with `audit/_recheck/01-13.py` and `audit/_recheck/01-13_other_missions.py`; the loaders `cli._load_fits` L80–L86 and `bench_real_tess.load_tess_lc` L29–L34 copy raw columns. 🔴 is still proportionate: about 1.5 d of every TESS sector is silently lost.
- Location: [batching.py:L73](../torchflat/batching.py#L73), [batching.py:L112](../torchflat/batching.py#L112), [batching.py:L153-L154](../torchflat/batching.py#L153)
- Root cause: the pad length is derived from the compacted length, but the data are copied on the raw grid.
- Evidence:
  - The prescan's `post_filter_length = n_valid + n_insertions` counts only valid cadences plus small-gap fills.
  - `assemble_batch` then copies the *raw* arrays, flagged and NaN rows included: `L = len(t)` then `n = min(L, pad_length)`.
  - Real S1 SPOC star: 20,076 raw rows, pfl 18,523, pad length 19,000. **The last 1,076 cadences (~1.5 d, 5.4 % of the sector) are dropped** from both Track A and Track B, with no warning. The returned `trend` and `detrended` have length 19,000.
  - Synthetic: 20,000 rows with 3,000 flagged gives a pad length of 18,000, so 2,000 rows are lost.
- Why it matters:
  - Transits in the final ~1.5 days of every sector are never seen.
  - The output arrays no longer line up with the input time array.
  - An injection–recovery run through this pipeline would under-recover.
- Fix:
  - Bucket on `len(t)`, the length actually copied (`post_filter_length = len(t)`), or genuinely compact the arrays to valid plus interpolated samples, as the prescan assumes.
  - Assert or warn when `n < len(t)`.
  - Add a test with a flagged mid-sector gap.

### 01-14 🟠 TESS 2-min assumptions are hard-wired in batching
**Verification:** ✅ Verified. The four cited literals are at L27, L157, L214 and L238. The Q17 Kepler files in `data/kepler` still pass the prescan (longest valid segment ≈ 1,000 > 360), so the `segment_too_short` consequence is conditional, as the audit states. Also, the cap of 50 is bypassed when `max_batch` is given (L221–L222).
- Location: [batching.py:L27](../torchflat/batching.py#L27), [batching.py:L157](../torchflat/batching.py#L157), [batching.py:L214](../torchflat/batching.py#L214), [batching.py:L238](../torchflat/batching.py#L238)
- Evidence:
  - `window_samples: int = 360` is 0.5 d at 2 min, regardless of `window_length_days` or the actual cadence.
  - `v = ((q[:n] & QUALITY_BITMASK) == 0)` ignores the `bitmask` the prescan accepts.
  - `win: int = 360`.
  - `return max(1, min(max_batch, 50))`.
- Why it matters:
  - At 20-s cadence, 360 samples is only 2 h, so short segments pass the prescan.
  - At Kepler long cadence or 30-min FFI cadence, 360 samples is about 7.5 d. Stars whose longest segment is shorter are marked `segment_too_short`, although UMI needs only about 25 samples there.
  - Kepler data are interpolated using the TESS bitmask.
  - On the kernel path, where memory use is tiny, the undocumented cap of 50 is what actually limits throughput.
- Fix:
  - Thread `bitmask` through.
  - Compute `window_samples = round(window_length_days / cadence)` per star.
  - Pass the real W to `compute_max_batch`.
  - Expose the cap as a parameter.

### 01-15 🟡 The per-cadence Python interpolation loop is slow, duplicates existing code and leaves no flag
**Verification:** ✅ Verified. L158–L171 is a per-cadence Python `while`, and the updated `v` is discarded. This verifier timed the whole `assemble_batch` call on one real S1 star at ≈2.3 ms, including tensor copies. That is the same order as the audit's 1.4 ms for the loop and a material share of the paper's 6.5 ms per star.
- Location: [batching.py:L156-L171](../torchflat/batching.py#L156)
- Evidence:
  - `while i < n: if not v[i]: ...` walks all ~19,000 cadences in Python for every star.
  - Measured **1.4 ms per star** on a real S1 star. That is about 28 s per 19,618-star sector, and it runs once for Track A and again for Track B. For scale, the paper's 154 stars/s is 6.5 ms per star in total.
  - The post-interpolation mask `v` is thrown away.
  - The logic duplicates `gaps.interpolate_small_gaps`.
- Fix:
  - Vectorize with numpy (`np.maximum.accumulate` run-length logic) or call the existing GPU function.
  - Return the interpolated mask so outputs can flag synthetic points.
  - Run the prescan and assembly once for both tracks; their time and quality inputs are identical.

**Improvements:**
- `lengths.to(device)` followed by a per-star `.item()` forces one sync per star. Keep lengths on the CPU.
- `estimate_peak_vram` models an obsolete path. Either model the kernel path or drop the heuristic in favour of an explicit batch size.

**Paper / referee relevance:**
- R1/R2: any detection or injection experiment run through `preprocess_sector` misses the last ~1.5 days of every TESS sector.
- The speed table is affected too: the 1,076 dropped cadences cut the work per star by about 5 %.

---

## `torchflat/highpass.py` — 145 lines — tracked-clean

**Role:** Track B per-segment FFT brick-wall high-pass that removes periods longer than `cutoff_days`.

**Walkthrough:**
- `L10–L35` `_tukey_window(n, alpha, device, dtype)`:
  - n ≤ 1 or alpha ≤ 0 returns ones.
  - alpha ≥ 1 returns a Hann window.
  - Otherwise builds cosine ramps of `int(alpha·n/2)` samples at each end, mirrored.
- `L38–L42` `_next_power_of_2`.
- `L45–L72` Signature: `flux [B, L]`, `valid`, `segment_id`, `median_cadence_days [B]`, `cutoff_days=5.0`, `taper_alpha=0.1`.
- `L73–L80` Allocates a zero output and marks stars as single-segment when `segment_id.max() == 0`.
- `L83–L105` **Fast path**, shared by all single-segment stars:
  1. `cadence = median_cadence_days[single_indices[0]].item()`, i.e. the first star's cadence, used for all of them.
  2. Skips everything unless `cadence > 0`.
  3. Zeroes invalid samples **without subtracting the mean**. It does this by multiplying with the mask, so NaN flux at masked cadences stays NaN (NaN × 0 = NaN) and poisons the whole FFT; see the 01-17 addendum. *(Verifier note.)*
  4. Applies a Tukey taper over the full padded length L.
  5. `rfft` with `n = next_pow2(L)`, e.g. 32,768 for L = 19,000.
  6. Keeps `freqs >= 1/cutoff`, then `irfft` and crops to L.
- `L107–L143` **Slow path**, a Python loop over multi-segment stars with `.item()` syncs:
  1. For each unique segment, takes the span from its first to its last valid index.
  2. Zeroes invalid samples, tapers, and runs `rfft`/`irfft` at the segment's native length.
  3. Writes the result back.
- In both paths, invalid positions are **not** re-zeroed after filtering, although the L71 docstring says they are 0.
- *Verifier spot-check:* the following were confirmed against the source:
  - `taper_len = int(alpha·n/2)` (L28);
  - `_next_power_of_2` gives 32,768 for L = 19,000;
  - `cadence > 0` guard (L86);
  - slow path `.item()` calls (L110, L111, L125, L126).

**Issues:**

### 01-16 🔴 No mean removal before zero-filling and tapering: the DC level rings through the brick-wall filter
**Verification:** ✅ Verified. L90/L94 and L131/L134 multiply raw SAP flux by the mask and the taper with no centring. An independent synthetic run (level 2×10⁴, σ = 20, one 10-sample hole) gave output std **1,667** uncentred against **19.3** centred. On tic114890866_s0001 SAP (zero-filled, with a finite cadence supplied) the std was 2,888 uncentred against 70 centred. **The fix below has been corrected by the verifier:** `(flux − med) · valid` still yields NaN at masked cadences (NaN × 0 = NaN, see the 01-17 addendum), so use `torch.where`.
**Independent recheck (2nd pass):** ◐ Partially — the mechanism reproduces, but the Evidence numbers do not: with the stated setup (level 2×10⁴, σ = 20, one 10-sample hole, 2-min cadence, NaN-safe zero-fill) the output std is **1,663–1,668 uncentred vs 19.4–19.5 centred**, not 455–1,010. The taper alone is enough to cause it (1,666 with no hole; 2,615 with an 815-sample hole). A pure-noise star reaches max |z| of **6.2–6.6**, not 9.5, but has 570–690 samples at |z| > 5, against 0 when centred — `audit/_recheck/01-16.py` and `audit/_recheck/01-16_zscore.py` (`fft_highpass` + `normalize_track_b`); real tic114890866 SAP with a finite cadence supplied gives std 2,604 vs 76. On shipped SPOC input the effect is currently masked, because `preprocess_track_b` returns 0 of 20,000 nonzero samples (01-7/01-17); it applies to any input with finite times. 🔴 is acceptable: Track B output is wrong whenever the FFT runs.
- Location: [highpass.py:L88-L94](../torchflat/highpass.py#L88), [highpass.py:L129-L134](../torchflat/highpass.py#L129)
- Evidence:
  - Code: `batch_flux = batch_flux * batch_valid.float()` then `tapered = batch_flux * taper.unsqueeze(0)`, applied to raw SAP flux. In the S1 sample, medians ranged from 163 to 840,722 e⁻/s.
  - Zeroed gaps and the taper ramps turn the DC level into broadband steps, and the brick wall converts those into sinc ringing.
  - Synthetic test: level 2×10⁴, white noise σ = 20, one 10-sample hole. Output std was **455–1,010** without centring and **19–21** after subtracting the median first.
  - A pure-noise star reached max \|z\| = 9.5 after `normalize_track_b` without centring, versus 4.9 with it. Track B would report spurious "anomalies".
- Why it matters: Track B's output reflects the flux level and the gap pattern rather than the star's variability.
- Fix:
  - Subtract the masked median per star or segment before zeroing and tapering: `x = torch.where(valid, flux − med, 0)`. *(Verifier correction: the original `(flux − med) · valid` propagates NaN from masked SAP cadences.)*
  - Consider a smooth roll-off (for example a Butterworth-shaped gain) instead of a brick wall.

### 01-17 🟠 The fast path uses the first star's cadence for the whole batch, and a NaN or ≤0 cadence silently returns all zeros
**Verification:** ✅ Verified. Reproduced on real S1 SAP flux: `median_cadence = nan` gives 0 nonzero samples in the `fft_highpass` output. **Verifier addendum (new defect, same lines):** with a finite cadence supplied, as it would be once 01-7 is fixed, the output becomes **all NaN (19,000 of 19,000)**. L90 `batch_flux * batch_valid.float()` leaves NaN × 0 = NaN at the 878 masked NaN-SAP cadences, and one NaN poisons the whole FFT. The slow path does the same at L131. Fixing 01-7 alone therefore turns Track B from all-zero into all-NaN. Zero-fill with `torch.where` before the FFT.
- Location: [highpass.py:L85-L86](../torchflat/highpass.py#L85)
- Evidence:
  - Code: `cadence = median_cadence_days[single_indices[0]].item()` then `if cadence > 0:`.
  - `detect_gaps` produces a NaN cadence on SPOC data (01-7), and `nan > 0` is False. No FFT runs, and `output` stays zero for **every** single-segment star.
  - Confirmed on real S1 stars: `track_b_curve` has 0 nonzero samples.
  - A bucket that mixes cadences (20 s with 2 min, or FFI 200/600/1,800 s) gets the wrong cutoff frequency for most stars.
- Fix: build a per-star frequency mask `[N, n_freq]` from a cadence vector, and raise or log on a non-finite cadence instead of returning zeros.

### 01-18 🟡 The taper spans the padded batch length and is never undone; the docstring's "invalid positions are 0" is false
**Verification:** ✅ Verified. L93 tapers over the padded L, with `taper_len = int(0.1·L/2)`, i.e. 5 % per end. L105 and L143 write filtered values at every position, which contradicts the L71 docstring.
- Location: [highpass.py:L93](../torchflat/highpass.py#L93), [highpass.py:L71](../torchflat/highpass.py#L71)
- Evidence:
  - `taper = _tukey_window(L, ...)` uses the bucket pad length L.
    - The right-hand ramp falls on the padding, so real data that end at n < L still hit a hard step to zero.
    - The first and last 5 % of L are attenuated by the taper, which damps anomalies there.
  - `output[single_indices] = filtered` writes filtered values into invalid positions as well. `normalize_track_b` masks them later, but the docstring is wrong.
- Fix: taper over each star's actual span, from the first to the last valid sample. Multiply the output by the valid mask. Document the edge attenuation.

**Improvements:**
- Once 01-7 is fixed, every TESS star will have at least 2 segments (two orbits), so the per-star, per-segment Python slow path becomes the normal case. Build a batched segment path (pad segments to a common length) *before* fixing 01-7, or throughput will collapse.
- Pass `device=` directly to `torch.fft.rfftfreq` instead of calling `.to(device)`.

**Paper / referee relevance:** Track B is not in the paper, but the speed benchmark runs it unless `--skip-track-b` is given. On SPOC data its FFT never executes (01-17), so any timing with Track B "enabled" under-counts its cost.

---

## `torchflat/pipeline.py` — 326 lines — tracked-clean

**Role:** Orchestrates Track A (PDCSAP → UMI → windows) and Track B (SAP → high-pass → anomaly curve), and provides the combined `preprocess_sector` entry point with optional `.npy` dumps.

**Walkthrough:**
- `L1–L25` Imports. UMI is hard-wired (L17); there is no hierarchical option.
- `L32–L46` `preprocess_track_a(times, fluxes, qualities, device="cuda", vram_budget_gb=None, max_batch=None, window_scales=DEFAULT, window_length_days=0.5, clip_sigma=5.0, biweight_iter=10, dtype=float32, asymmetry=1.5, progress_callback=None)`.
- `L54–L59` Converts a string device; an empty input returns `([], [])`.
- `L62–L76` `cpu_prescan` with its defaults (TESS bitmask, 360 samples). Builds the skipped list and logs one warning per skipped star.
- `L79–L87` Buckets, info log, and a results list pre-filled with None.
- `L89–L99` For each bucket, `compute_max_batch` (its `win` defaults to 360).
- `L101–L111` Assembles each sub-batch (CPU interpolation, host-to-device copy).
- `L114` `quality_filter(...) & valid_mask`, using the TESS bitmask.
- `L115` `detect_gaps`. Its `median_cadence` output is unused in Track A.
- `L116` `rolling_clip(sigma=clip_sigma)`.
- `L117–L121` `umi_detrend(flux, time_t, valid_mask, segment_id, window_length_days, n_iter=biweight_iter, dtype, asymmetry)`.
  - `flux` still contains the **raw NaNs at masked cadences**.
  - `cval` and `min_segment_points` are not exposed.
- `L122` `normalize_track_a`.
- `L123–L125` `extract_windows`.
- `L128–L141` Per star: `trend[j, :L]` and `detrended[j, :L]` with L = n (the possibly truncated length), plus that star's windows via `star_indices == j`.
- `L143–L145` `progress_callback(done, n_processable)`; it recounts results for every batch.
- `L154–L164` `preprocess_track_b(times, sap_fluxes, qualities, device, vram_budget_gb, max_batch, cutoff_days=5.0, clip_sigma=10.0, output_length=20000)`.
- `L172–L191` Same prescan; skipped stars are not logged.
- `L193–L219` Per batch: `quality_filter`, `detect_gaps`, `conservative_clip`, `fft_highpass(median_cadence)`, `normalize_track_b`.
- `L221–L230` Pads or truncates each curve and mask to `output_length`; the mask is float32.
- `L239–L249` `preprocess_sector(star_data, output_dir=None, device="cuda", vram_budget_gb, max_batch, window_scales, skip_track_b=False, progress_callback, **kwargs)`.
- `L268–L271` Splits the input dicts into lists. The `"sap_flux"` key is required even when `skip_track_b=True`.
- `L273–L278` Track A receives `**kwargs`.
- `L280–L287` Track B runs unless skipped, and **receives no kwargs**.
- `L290–L299` Merges per-star dicts; `entry if entry else {}` is redundant.
- `L302–L307` De-duplicates the skipped lists by index; Track A's reason wins.
- `L310–L317` With `output_dir` set, calls `np.save(out/f"star_{i:05d}_{key}.npy")` for every array of every star.
- `L319–L324` Logs and returns.
- *Verifier spot-check:* the following were confirmed against the source:
  - defaults `biweight_iter=10` (L42) and `asymmetry=1.5` (L44);
  - L62 prescan with default arguments;
  - L114–L125 step order;
  - Track B kwargs at L284–L287;
  - `np.save` at L317.

**Issues:**

### 01-19 🔴 Masked cadences reach UMI as raw NaN; the torch fallback turns them into NaN trends, so CPU and GPU diverge
**Verification:** ✅ Verified. Reproduced exactly on tic114890866_s0001 (CPU): 1,478 NaN flux values at masked cadences; 17,508 valid after clip; **12,726** finite `detrended` at valid positions, rising to **17,149** after zero-filling. In `umi.py` (working tree), L171 and L187–L190 multiply by masks, `clamp` propagates NaN into `safe_scale`, and the kernel (umi_kernel.cu L189–L193) copies only `v[idx]` samples.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/01-19.py` (CPU fallback; real FITS through assemble→`quality_filter`→`detect_gaps`→`rolling_clip`→`umi_detrend`). tic114890866 has 1,478 NaN flux values at masked cadences and 17,508 valid cadences. Finite `detrended` is **12,726** with raw input vs **17,149** zero-filled. That holds for both α=1.5/10 iterations and α=2.0/5 iterations, and values are bit-identical wherever both are finite. tic114916975 gives 12,718 vs 17,144 of 17,503. Minimal synthetic: one masked NaN yields 361 interior NaN trend values (idx 1320–1680). Kernel immunity was confirmed by reading umi_kernel.cu L189–L193 (`if (v[idx] && s[idx] == center_seg) buf[n++] = f[idx]`); the GPU was not run. Minor nuance: the loss caused by this bug is 4,423/17,508 = 25 %; the rest of the "27 %" is the W//2 edge cadences, which both paths lose. 🔴 is proportionate.
- Location: [pipeline.py:L108](../torchflat/pipeline.py#L108), [pipeline.py:L117-L121](../torchflat/pipeline.py#L117). Callees: [umi.py:L171](../torchflat/umi.py#L171), [umi.py:L187-L190](../torchflat/umi.py#L187)
- Evidence:
  - `flux = batch["flux"]` still holds PDCSAP NaNs at flagged cadences (1,478 on one S1 star). Only `valid_mask` marks them.
  - In the fallback:
    - `upper_sq = ((residuals ** 2) * above_f).sum(dim=-1)` and `location = (flux_windows * weights).sum(dim=-1) / w_sum` both evaluate NaN·0 = NaN.
    - Every 361-sample window that touches a masked NaN therefore gets a NaN trend.
  - Real S1 star on CPU: only **12,726 of 17,508** valid cadences get a finite `detrended`. Zero-filling the masked flux first raises that to **17,149**.
  - The CUDA/HIP kernel copies only valid samples into its buffer (`if (v[idx] && s[idx] == center_seg) buf[n++] = f[idx]`), so it is immune.
  - The two paths therefore disagree, contradicting umi.py's docstring "Both paths produce identical results".
- Why it matters:
  - These runs lose about 27 % of their data, scattered across the light curve:
    - CPU users;
    - GPU users without a compiled kernel;
    - any run with W > 512, for example `window_length_days > 0.71` at 2-min cadence (which a longer-window answer to R3 would need) or 20-s data.
  - The results also depend on which path ran.
- Fix:
  - In the pipeline, add one line right after `quality_filter`: `flux = torch.where(valid_mask, flux, torch.zeros_like(flux))`.
  - In umi.py, replace the multiply-by-mask expressions with `torch.where`.
  - Add a kernel-vs-fallback equality test on inputs that contain NaNs.

### 01-20 🟠 Pipeline defaults (asymmetry 1.5, 10 iterations) disagree with `umi_detrend`, the CLI, the README and the paper (2.0, 5); the speed benchmark uses the pipeline defaults
**Verification:** ✅ Verified. The defaults disagree as described:
- pipeline.py L42/L44: 10 iterations, α = 1.5;
- umi.py L36/L40: 5 iterations, α = 2.0;
- CLI L124/L130: α = 2.0, 5 iterations;
- README L212–L213: α = 2.0, 5 iterations;
- `overleaf/v2/preprint.tex` L185 (L184 in `paper/preprint.tex`): α = 2.0, 5 iterations.

`bench_real_tess.py` L81–L86 passes neither α nor the iteration count, and the README API example (L100–L103) does not either. `UMI_BIAS_PPM[1.5] = -209`.
- Location: [pipeline.py:L42](../torchflat/pipeline.py#L42), [pipeline.py:L44](../torchflat/pipeline.py#L44)
- Evidence:
  - Pipeline: `biweight_iter: int = 10`, `asymmetry: float = 1.5`.
  - Everywhere else uses 2.0 and 5:
    - `umi_detrend(n_iter=5, asymmetry=2.0)`;
    - CLI `--n-iter 5 --asymmetry 2.0`;
    - README table: "`asymmetry` `2.0` … `n_iter` `5`";
    - paper L185: "We use c = 5.0, α = 2.0 (TESS default), and 5 iterations".
  - Callers that rely on the pipeline defaults:
    - `benchmarks/bench_real_tess.py` L81–L86: `torchflat.preprocess_sector(star_data, device=device, window_scales=[(256,128),(2048,512)], skip_track_b=...)`;
    - the README's main API example.
- Why it matters:
  - Python-API users get a different estimator from the one the paper validates. Per `UMI_BIAS_PPM`, α = 1.5 gives a −209 ppm offset instead of −451 ppm, and they also run twice as many iterations.
  - The paper's "full pipeline" speed number, if it came from this script, was measured at a different configuration.
- Fix: inherit defaults from `umi_detrend`, e.g. `asymmetry: float | None = None` and forward only when set, or keep one `DEFAULTS` dict. Rename `biweight_iter` to `n_iter`.

### 01-21 🟠 Parameters stop at Track A: Track B options, `cval` and the mission bitmask never reach the code that uses them
**Verification:** ✅ Verified. `preprocess_track_a` has no `cutoff_days`, `cval`, `min_segment_points` or `**kwargs`, so an unknown kwarg raises TypeError (confirmed with `detrend_method`). L62 and L114 use the default bitmask. The Kepler Q17 counts reproduced: 3455 keeps 1,284 cadences on both stars; 8191 keeps 1,195 and 1,247.
- Location: [pipeline.py:L62](../torchflat/pipeline.py#L62), [pipeline.py:L114](../torchflat/pipeline.py#L114), [pipeline.py:L273-L287](../torchflat/pipeline.py#L273)
- Evidence:
  - The docstring says `**kwargs: Forwarded to preprocess_track_a`, and Track B is called as `preprocess_track_b(times, sap, qualities, device=..., vram_budget_gb=..., max_batch=...)`.
  - `preprocess_sector(..., cutoff_days=3)` therefore raises TypeError inside Track A.
  - `cval` and `min_segment_points` are not parameters of Track A.
  - `cpu_prescan(times, fluxes, qualities)` and `quality_filter(flux, time_t, quality_t)` always use the TESS bitmask.
  - Kepler Q17 check: bitmask 3455 keeps 1,284 cadences, while 8191 keeps 1,195 and 1,247 on the two stars.
- Fix:
  - Pass explicit `track_a_kwargs` / `track_b_kwargs` (or explicit parameters).
  - Thread a `bitmask` argument through prescan, assembly and `quality_filter`.
  - Forward `cval` to `umi_detrend`.

### 01-22 🟡 `preprocess_sector` I/O and API rough edges
**Verification:** ✅ Verified. The code matches each bullet:
- L270 indexes `s["sap_flux"]` unconditionally.
- L163 sets `output_length=20000`.
- L317 calls `np.save` per key: 10 Track A keys at 4 scales plus 2 Track B keys, i.e. 12 files per star, or ≈235k for 19,618 stars.
- The results carry no `time` or mask.
- Location: [pipeline.py:L270](../torchflat/pipeline.py#L270), [pipeline.py:L163](../torchflat/pipeline.py#L163), [pipeline.py:L310-L317](../torchflat/pipeline.py#L310), [pipeline.py:L131-L134](../torchflat/pipeline.py#L131)
- Evidence:
  - `sap = [s["sap_flux"] for s in star_data]` raises KeyError when SAP is absent, even with `skip_track_b=True`.
  - `output_length: int = 20000` silently truncates Track B for TESS 20-s data (~120k cadences) and for long sectors.
  - `np.save(out / f"star_{i:05d}_{key}.npy", val)` writes about 12 files per star, roughly 235k files per sector.
  - Per-star results carry neither `time` nor the final mask, so downstream code cannot re-align the output or tell interpolated or clipped points apart.
- Fix:
  - Use `s.get("sap_flux")` when Track B is skipped.
  - Write one `np.savez` per star.
  - Include `time[:L]` and the final valid mask in the results.

**Improvements:**
- Share one prescan and assembly between the two tracks.
- If hierarchical is meant to be selectable, which the CLI assumes, add a `detrend_fn` parameter instead of a string flag.
- Return the effective configuration together with the results.

**Paper / referee relevance:**
- **Speed claim** (Table `tab:speed`: "full pipeline (quality filtering, gap handling, detrending, normalization, windowing)", 154 stars/s, 2.1 min per sector): this is the function that was timed.
  - On SPOC data:
    - gap handling is disabled (01-7);
    - about 5 % of cadences are truncated (01-13);
    - the Track B FFT never runs (01-17);
    - the defaults are α = 1.5 with 10 iterations (01-20).
  - None of the 18 `logs/bench_real_tess_*.json` files shows 154 stars/s. The maximum is 87.5 stars/s for 19,618 stars, and every log is dated 2026-03-28/29, before the UMI/direct-kernel commits of 2026-03-30.
  - The logs record neither the configuration nor the git hash.
  - Either re-measure after the fixes with the configuration logged, or report the `umi_detrend`-only timing.
- **R10:** this path uses SPOC `PDCSAP_FLUX` (HDU 1) for Track A/UMI and `SAP_FLUX` for Track B, with quality bitmask 3455. The paper should say so and cite the products.
- **R1/R2:** if new detection experiments go through `preprocess_sector`, fix 01-10, 01-13 and 01-19 first. Otherwise recovery will be biased low for reasons unrelated to UMI.

---

## `torchflat/cli.py` — 542 lines — modified (uncommitted)

**Role:** The `torchflat` console script, with three subcommands:
- `umi_detrend`: FITS directory in, detrended products out;
- `benchmark`: throughput measurement;
- `plot`: a 3-panel figure for one star.

**Walkthrough:**
- `L1–L6` Docstring with usage lines.
- `L8–L15` Imports: stdlib and numpy at module level; torch and astropy are imported lazily inside functions.
- `L18–L26` `_progress_bar(done, total)`: a 40-character `#` bar that prints a newline on completion.
- `L30–L52` `MISSION_PRESETS`: column names per mission.
  - tess: `QUALITY` with bitmask 3455. kepler and k2: `SAP_QUALITY` with 8191.
  - The `bitmask` values are used **only by `cmd_plot`**.
- `L55–L90` `_load_fits(fits_dir, n_stars, mission, col_time, col_flux, col_flux_raw, col_quality)`:
  - Reads a sorted, non-recursive `*.fits` glob; `.fits.gz` is not matched. Keeps the first n files.
  - Reads HDU 1 columns into float64 time, float32 fluxes and int32 quality, and records `filename`.
  - Skips a file with a stderr warning on KeyError, ValueError or OSError. SAP_FLUX is always required.
- `L93–L151` `_add_common_args`:
  - I/O and device: `--input/-i` (required), `--n-stars/-n` (0 = all), `--device` (cuda).
  - Data format: `--mission`, `--col-time`, `--col-flux`, `--col-quality`.
  - Memory: `--max-batch`, `--vram-budget`.
  - Method: **`--method {umi, hierarchical}`** (new).
  - UMI: `--asymmetry 2.0`, `--window-length 0.5`, `--cval 5.0`, `--n-iter 5`, `--bias-correct`.
  - Clipping and Track B: `--clip-sigma 5.0`, `--skip-track-b`, `--cutoff-days 5.0`.
  - Windows: `--window-scales`.
- `L154–L162` `_parse_window_scales`: turns `"a:b,c:d"` into a list of tuples, without validation.
- `L165–L181` `_build_kwargs`:
  - Forwards `device=args.device`, `max_batch`, `vram_budget_gb`, `skip_track_b`, `window_length_days`, `clip_sigma`, `biweight_iter=n_iter`, `asymmetry`, `progress_callback`, and optionally `window_scales`.
  - **Does not forward** `cval`, `cutoff_days`, the mission bitmask or `method`.
- `L184–L330` `cmd_detrend`:
  1. Checks that the input exists.
  2. **Single-file mode loads the whole parent directory, then filters by filename** (L195–L203). Directory mode loads up to `n_stars` files (L204–L213).
  3. Prints the version and the input/output paths; exits if nothing loaded.
  4. The CUDA check reassigns a *local* `device` variable (L224–L227), then reports the kernel status (L229–L233).
  5. Resolves `method` (L235, new) and prints the config (L237–L238).
  6. Builds kwargs, adds `output_dir` and `detrend_method` (L243–L247, new), then calls `preprocess_sector`.
  7. Bias correction: linear interpolation in `UMI_BIAS_PPM`, subtracted from `r["detrended"]` (L250–L269).
  8. Prints stats and saves each star as FITS (an astropy Table of all 1-D arrays) or as npz (L276–L306).
  9. Writes `summary.json` (L309–L330).
- `L333–L393` `cmd_benchmark`:
  - Loads data, checks the device (again only in a local variable), prints kernel status and runs `preprocess_sector`.
  - Reports rate and peak VRAM, then projects to 19,618 stars against a hard-coded "Celix wotan 12-worker ~78 min".
- `L396–L440` `main`: defines three subparsers.
  - `umi_detrend`: common args plus `--output` and `--output-format` (**default `fits`**).
  - `benchmark`: common args; the `n_stars` default is changed to 500 by editing `_actions`.
  - `plot`: `--fits`, `--mission`, column overrides, `--asymmetry 2.0`, `--device`, `--save`.
  - Dispatches on the subcommand, else prints help.
- `L443–L538` `cmd_plot`:
  1. Loads one file and compacts it to valid points using the preset bitmask.
  2. Sets `W = round(0.5/cad) | 1` and `min_valid = min(50, W//2)`.
  3. With the kernel: calls `umi_detrend_direct(ft, vt, st=0, W, 5.0, asym, 5, min_valid)` directly. Otherwise calls `umi_detrend` on the CPU.
  4. Computes detrended = f / trend.
  5. Draws 3 panels: raw flux + trend; detrended with ±5σ limits; residual in ppm with limits ±5,000. Then saves or shows.
- `L541–L542` `__main__` guard.
- **Uncommitted diff, in summary:** adds `--method` (L119–L121), prints the method in the config line (L235–L238), and sets `kwargs["detrend_method"]` (L245–L246).
- *Verifier spot-check:* the following were confirmed against the source:
  - `git diff HEAD` gives +8/−1, matching these three hunks;
  - `--output-format` default `"fits"` (L408);
  - `W = round(0.5/cad) | 1` and `min_valid = min(50, W//2)` (L480, L482);
  - hard-coded `19618` / `~78 min` (L389–L393).

**Issues:**

### 01-23 🔴 `--method hierarchical` always crashes with a TypeError
**Verification:** ✅ Verified. Calling `preprocess_track_a(..., detrend_method='hierarchical')` reproduces `TypeError: preprocess_track_a() got an unexpected keyword argument 'detrend_method'`. `detrend_method` appears only at cli.py L246. The crash comes after every FITS file has been loaded.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/01-23.py` calls `cli.main()` with `umi_detrend --input <Celix S1 dir> -n 1 --device cpu --method hierarchical`. After loading, it raises `TypeError: preprocess_track_a() got an unexpected keyword argument 'detrend_method'` at pipeline.py:273 ← cli.py:247. `benchmark --method hierarchical` completes and silently runs UMI. The kwarg is added regardless of the data, so every non-empty run crashes. 🔴 is proportionate (a crash), although the flag is uncommitted.
- Location: [cli.py:L245-L247](../torchflat/cli.py#L245)
- Evidence:
  - Code: `if method == "hierarchical": kwargs["detrend_method"] = "hierarchical"`, followed by `torchflat.preprocess_sector(star_data, **kwargs)`.
  - `preprocess_sector` forwards `**kwargs` into `preprocess_track_a(...)`, whose signature has no `detrend_method` and no `**kwargs`.
  - Grepping for `detrend_method` finds only this line.
  - On the `benchmark` subcommand, the same flag is parsed and then silently ignored.
- Fix: add real dispatch in the pipeline (for example a `detrend_fn` choosing `umi_detrend` or a wrapper around `hierarchical_detrend_batch`) with a test, or remove the choice until that exists.

### 01-24 🔴 The default `umi_detrend` invocation crashes when writing FITS output
**Verification:** ✅ Verified. `Table({... 19000-long, ... 20000-long})` reproduces `ValueError: Inconsistent data column lengths: {19000, 20000}`. The output format defaults to `"fits"` (L408). Track A lengths are ≤ pad length, which never equals 20,000 except by coincidence.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/01-24.py` calls `cli.main()` with the default `--output-format fits`, Track B on and `--device cpu`. TESS S1 raises `ValueError: Inconsistent data column lengths: {19000, 20000}` at cli.py:293, after 12 `.npy` files have been written and before `summary.json`; Kepler Q17 (`--mission kepler`) raises it with `{20000, 1556}`; `--skip-track-b` writes the `.fits` without error. Track A length over 400 S1 stars is 19,000 (388 stars), 18,000 (11) or 16,000 (1), never 20,000, so every S1 star crashes. 🔴 is proportionate.
- Location: [cli.py:L408](../torchflat/cli.py#L408), [cli.py:L286-L295](../torchflat/cli.py#L286)
- Evidence:
  - `--output-format` defaults to `"fits"`, and the code puts every 1-D array into one `Table(table_data)`.
  - `trend` and `detrended` have length n (19,000 on real S1 stars). `track_b_curve` and `track_b_mask` have length 20,000.
  - astropy raises `ValueError: Inconsistent data column lengths: {19000, 20000}` (reproduced). Only `--skip-track-b` or `--output-format npz` avoids it.
  - The crash comes after all processing, and after `preprocess_sector` has already written its `.npy` files.
  - The README's first CLI example, `torchflat umi_detrend --input /path/to/fits/`, hits it.
- Fix: write the Track A columns, plus TIME, to one BinTable HDU and the Track B columns to a second; or make npz the default. Add a CLI smoke test.

### 01-25 🔴 The "falling back to CPU" path does not change the device, so CPU-only machines crash
**Verification:** ✅ Verified. L224–L227 rebind only the local `device`, and `_build_kwargs` L168 forwards `args.device`. `compute_max_batch` (batching.py L227) or `assemble_batch` (L180) then touches CUDA. Correction: `summary.json` is never written in this scenario because the crash comes first. Only the printed "falling back" message is misleading.
**Independent recheck (2nd pass):** ✅ Reproduced — `audit/_recheck/01-25.py` on a CPU-only torch 2.4.1+cpu build (`cuda.is_available() = False`) with the default `--device cuda`. `umi_detrend` prints "Warning: CUDA not available, falling back to CPU", then raises `AssertionError: Torch not compiled with CUDA enabled` in `compute_max_batch` (batching.py:227). With `--max-batch 4` it fails instead at the `.to(device)` in `assemble_batch` (batching.py:180). `benchmark` crashes the same way, without printing any warning. `summary.json` is not written. 🔴 is acceptable: the default invocation crashes on CPU-only machines, although `--device cpu` works around it.
- Location: [cli.py:L224-L227](../torchflat/cli.py#L224), [cli.py:L168](../torchflat/cli.py#L168), [cli.py:L354-L356](../torchflat/cli.py#L354)
- Evidence:
  - `device = "cpu"` is assigned to a local variable only. `_build_kwargs` passes `"device": args.device`, which is still `"cuda"`.
  - `compute_max_batch` then calls `torch.cuda.get_device_properties(device)` and `assemble_batch` calls `.to("cuda")`; both raise.
  - Meanwhile the user sees "Warning: CUDA not available, falling back to CPU". `summary.json` would record `"device": "cpu"`, but the crash comes before it is written. *(Verifier correction.)*
  - `cmd_benchmark` repeats the same pattern.
- Fix: set `args.device = device` after the check, or pass `device` into `_build_kwargs`.

### 01-26 🟠 Flags that are parsed and reported but never applied; `summary.json` misstates the run
**Verification:** ✅ Verified. `_build_kwargs` (L165–L181) omits `cval`, `cutoff_days`, the bitmask and `method`. L238 prints `cval` and L322 records it. `cmd_benchmark` never reads `method`, `bias_correct` or `cutoff_days`. The CLI has no `--col-flux-raw`, although `_load_fits` accepts the parameter.
- Location: [cli.py:L128-L129](../torchflat/cli.py#L128), [cli.py:L145-L146](../torchflat/cli.py#L145), [cli.py:L104-L105](../torchflat/cli.py#L104), [cli.py:L319-L326](../torchflat/cli.py#L319)
- Evidence:
  - `--cval` ("Rejection threshold in MAD units") and `--cutoff-days` are missing from `_build_kwargs`, and the pipeline could not receive them anyway (01-21).
  - Yet `print(f"... cval={args.cval} ...")` and `"config": {"cval": args.cval, ...}` report `cval` as if it had been applied.
  - `--mission` changes only the column names. `MISSION_PRESETS[...]["bitmask"]` reaches only `cmd_plot`, so Kepler and K2 are filtered with the TESS mask.
  - `benchmark` accepts `--method`, `--bias-correct` and `--cutoff-days` and ignores all three.
  - There is no `--col-flux-raw`, so any file without `SAP_FLUX` is skipped outright.
- Fix: forward each flag or delete it. Record in `summary.json` only settings that were actually applied, and add mission, bitmask, method, window_scales, bias_correct, kernel vs fallback, and the git hash.

### 01-27 🟠 `--bias-correct` subtracts one population-median constant from every star, and only after uncorrected copies are already on disk
**Verification:** ✅ Verified. L250–L269 subtract one α-indexed constant; the table is at umi.py L21–L27; `preprocess_sector` saves the `.npy` files (pipeline.py L310–L317) before the correction runs. *Verifier addendum:* `overleaf/v2/preprint.tex` L500–L502 describes "a bias correction lookup table **indexed by variability amplitude**", but `UMI_BIAS_PPM` and the CLI are indexed by α only. Only the untracked `hierarchical.py` has a per-star layer, so the paper describes a UMI feature that does not exist.
- Location: [cli.py:L250-L269](../torchflat/cli.py#L250), [cli.py:L244](../torchflat/cli.py#L244), table at [umi.py:L18-L27](../torchflat/umi.py#L18)
- Evidence:
  - Code: `bias = UMI_BIAS_PPM[asym] / 1e6` … `r["detrended"] = r["detrended"] - bias`, with `UMI_BIAS_PPM = {1.0: -2, 1.5: -209, 2.0: -451, 2.5: -687, 3.0: -896}` described as the "median shift on flat (no-transit) stars".
  - For an asymmetric M-estimator the offset scales with each star's own noise and variability. The README itself reports −7,240 ppm on variable stars, against −451 ppm on flat stars.
  - The table was measured at the default window, `n_iter` and `cval`, but the CLI applies it for any `--window-length` or `--n-iter`.
  - Because `kwargs["output_dir"]` is set, `preprocess_sector` writes `star_XXXXX_detrended.npy` **before** the correction. The same folder then holds corrected (fits/npz) and uncorrected (npy) versions of the same star.
- Fix:
  - Correct each star individually: subtract `median(detrended) − 1` per star (effectively what `normalize_track_a` does), or scale the offset by the star's upper-RMS σ.
  - Apply the correction before anything is saved.
  - Warn when window, `n_iter` or `cval` differ from the calibration settings.

### 01-28 🟠 Output is duplicated in two formats, and single-file mode reads the whole directory
**Verification:** ✅ Verified. L244 sets `output_dir`, which makes `preprocess_sector` write `.npy` files, and L294/L297 then write fits or npz as well. Single-file mode calls `_load_fits(fits_dir, 0, ...)` at L199 and filters by name at L203.
- Location: [cli.py:L244](../torchflat/cli.py#L244), [cli.py:L199-L203](../torchflat/cli.py#L199)
- Evidence:
  - `kwargs["output_dir"] = str(output_dir)` makes `preprocess_sector` write about 12 `.npy` files per star, named by index. `cmd_detrend` then writes `{stem}_detrended.{fits,npz}` into the same folder.
  - Single-file input runs `star_data = _load_fits(fits_dir, 0, ...)`, then `[s for s in star_data if s.get("filename") == input_path.name]`. That opens every FITS file in the directory (about 20k in a sector folder) to process one.
- Fix: do not pass `output_dir` from the CLI, which already saves its own files. Let `_load_fits` accept a list of paths, so single-file mode opens one file.

### 01-29 🟠 `cmd_plot` calls the kernel without the W ≤ 512 guard, and the C++ wrapper has no check, so its fixed buffer overflows
**Verification:** ✅ Verified by reading the code; the runtime symptom was not exercised because that needs a GPU. The guard is missing at every level:
- cli.py L480/L484–L488 have no W guard.
- umi_kernel.cu L187–L192 fill a buffer of `MAX_LOCAL_SIZE = 512` (L15).
- `umi_detrend_direct_cuda` (L294–L313) checks only `is_cuda` and `dim`, unlike `umi_median_mad_cuda` at L260.
- The HIP build (`csrc/build/umi_kernel_hip.cpp` L167–L171) has no W check either.
- Location: [cli.py:L480](../torchflat/cli.py#L480), [cli.py:L484-L488](../torchflat/cli.py#L484). Callee: [umi_kernel.cu:L187-L194](../torchflat/csrc/umi_kernel.cu#L187), [umi_kernel.cu:L294-L313](../torchflat/csrc/umi_kernel.cu#L294)
- Evidence:
  - `W = int(round(0.5 / cad)) | 1`, then `kern.umi_detrend_direct(ft, vt, st, W, ...)` runs whenever the kernel loaded.
  - `umi_detrend` itself uses the kernel only `if flux.is_cuda and W <= 512`.
  - The kernel copies up to W valid samples into `scalar_t buf[MAX_LOCAL_SIZE]`, where `MAX_LOCAL_SIZE = 512`.
  - `umi_median_mad_cuda` has `TORCH_CHECK(W <= MAX_LOCAL_SIZE, ...)`, but `umi_detrend_direct_cuda` does not.
  - For TESS 20-s data W = 2,161. That is an out-of-bounds write into per-thread local memory: a garbage trend or a device fault.
- Fix: have `cmd_plot` call `umi_detrend`, which already chooses between kernel and fallback. Add the `TORCH_CHECK` to `umi_detrend_direct_cuda`.

### 01-30 🟡 `cmd_plot` does not match the library: no gap handling, a different `min_valid` rule, a fixed 0.5-day window and a clipped y-axis
**Verification:** ✅ Verified. Every mismatch is in the code:
- L466–L467 compact the data. `st` is all zeros on both the kernel path (L487) and the CPU path (L499).
- L482 uses `min(50, W//2)`, which gives 12 for Kepler W = 25, whereas umi.py L88–L89 give 8.
- L480 hard-codes 0.5 d.
- L530 fixes the y-axis at ±5,000 ppm.
- Location: [cli.py:L466-L467](../torchflat/cli.py#L466), [cli.py:L482](../torchflat/cli.py#L482), [cli.py:L487](../torchflat/cli.py#L487), [cli.py:L530](../torchflat/cli.py#L530)
- Evidence:
  - The data are compacted to valid points (`t_v, f_v = t[v], fl[v]`) and `st = torch.zeros(...)`. A 361-point window next to the ~1-day downlink gap or the orbit gap therefore mixes samples from both sides.
  - `min_valid = min(50, W // 2)`, whereas `umi_detrend` uses `max(W // 3, 5)` whenever 50 > W//2. For Kepler W = 25 that gives 12 in the plot but 8 in the library.
  - There is no `--window-length` option.
  - `axes[2].set_ylim(-5000, 5000)` hides transits deeper than 5,000 ppm.
- Fix: build `segment_id` with the (fixed) `detect_gaps` on `t_v`, go through `umi_detrend`, and add `--window-length`.

### 01-31 🟠 The benchmark's "speedup" is computed against a hard-coded Celix/wotan constant, and runs log no configuration
**Verification:** ✅ Verified. The constant is at cli.py L389–L393 and again at `bench_real_tess.py` L103–L107. None of the 18 `logs/bench_real_tess_*.json` records α, `n_iter`, kernel status or git hash: their keys are timestamp, counts, elapsed, rate, device, peak VRAM and projection. The best full-sector rate is 87.46 stars/s (2026-03-29 10:09).
- Location: [cli.py:L389-L393](../torchflat/cli.py#L389)
- Evidence:
  - `total_stars = 19618`, then `print("  vs Celix wotan 12-worker: ~78 min")` and `print(f"  Speedup: {78 * 60 / projected:.1f}x")`.
  - The baseline came from another code base (Celix), on another machine and configuration. It is never measured here.
  - The same block is copy-pasted in `benchmarks/bench_real_tess.py` L103–L107.
  - Neither records asymmetry, `n_iter`, Track B on/off, kernel vs fallback, or the git hash.
- Fix: time wotan in the same process on the same stars, or drop the speedup line. Save the full configuration and `git rev-parse HEAD` alongside every timing.

### 01-32 🟠 The console script needs astropy and matplotlib, but neither is a declared dependency
**Verification:** ✅ Verified. pyproject L25–L29 lists only torch, numpy and scipy; astropy appears only in the `dev` extra and matplotlib nowhere. The astropy import at L63 sits outside the `try`, so `ModuleNotFoundError` propagates. `torchflat --help` still works because the imports are lazy.
- Location: [cli.py:L63](../torchflat/cli.py#L63), [cli.py:L446](../torchflat/cli.py#L446), [pyproject.toml:L25-L29](../pyproject.toml#L25)
- Evidence:
  - Every subcommand imports `from astropy.io import fits as pyfits`, and `plot` also imports `matplotlib.pyplot`.
  - pyproject declares only `dependencies = ["torch>=2.1.0", "numpy>=1.24.0", "scipy>=1.10.0"]`. astropy appears only in the `dev` extra.
  - After `pip install torchflat`, `torchflat umi_detrend ...` fails with ModuleNotFoundError.
- Fix: add a `cli` extra containing `astropy` and `matplotlib`, and catch the ImportError with an install hint. Alternatively, make astropy a core dependency.

### 01-33 🟡 CLI nits
**Verification:** ✅ Verified. L415–L418 edit `_actions`. L36/L43/L50 repeat the bitmask literals. L124 sets `--asymmetry` to 2.0 for every mission, while `overleaf/v2/preprint.tex` L238 and Table L530 recommend 3.0 for Kepler. `Path('star.fits').glob('*.fits')` yields nothing, so the run prints `inf` min and a 0.0x speedup. The banner at L215 prints after loading.
- Location: [cli.py:L415-L418](../torchflat/cli.py#L415), [cli.py:L30-L52](../torchflat/cli.py#L30), [cli.py:L124-L125](../torchflat/cli.py#L124), [cli.py:L338-L341](../torchflat/cli.py#L338)
- Evidence:
  - `for action in p_bench._actions: ... action.default = 500` reaches into a private argparse attribute; `p_bench.set_defaults(n_stars=500)` does the same thing.
  - `MISSION_PRESETS` re-declares the `_utils` bitmask literals.
  - `--asymmetry` defaults to 2.0 for every mission, although the README and paper (Table L530) recommend 3.0 for Kepler.
  - `benchmark --input star.fits` globs inside a file path and loads 0 stars, then prints "inf min" and "0.0x".
  - In directory mode, the version banner is printed only after loading.
- Fix: use `set_defaults`; import the constants from `_utils`; put per-mission asymmetry in the presets (still overridable).

**Improvements:**
- Factor `cmd_detrend` and `cmd_benchmark` into one shared load-and-resolve-device helper.
- Make npz the default output.
- Always include `time` and the final mask in saved products.
- Add a `tests/test_cli.py` smoke test (tiny synthetic FITS, `--device cpu`) that would have caught 01-23, 01-24 and 01-25.

**Paper / referee relevance:**
- **R10:** the CLI reads HDU 1 `PDCSAP_FLUX` for Track A/UMI and `SAP_FLUX` for Track B, with `QUALITY & 3455` for TESS or `SAP_QUALITY & 8191` for Kepler/K2. The Kepler/K2 mask is not actually applied in the pipeline (01-26). The paper should name the products (SPOC 2-min LC; Kepler LC PDCSAP) and the bitmask.
- **R9/R17:** `--bias-correct` is the "bias correction lookup table provided in the software" cited in the paper (preprint L216–L223). It applies one constant per α, but the offset depends on each star's noise and variability. The paper should not present it as a fix for detection statistics. A per-star offset, or per-star σ normalization, is what is needed for zero-mean, unit-variance detection statistics.
- **R16:** `cmd_plot` uses legend fontsize 9 at figsize 14×8 and marker size 0.5. This matters only if its output is used in the paper.

---

## Cross-file observations

- **Three incompatible definitions of "segment" or "gap":**
  - `cpu_prescan` uses valid-only times and a ratio ≥ 5; it drives the pad length and skip decisions.
  - `detect_gaps` uses the raw time grid, breaks on NaN and ignores the mask.
  - The UMI kernel and fallback use `segment_id` from `detect_gaps` combined with the valid mask.
  - Consequences: pad length and real data length disagree (01-13), and segmentation is dead on SPOC data (01-7). One helper should serve all three.
- **Constants in samples, tuned to TESS 2-min:** rolling-clip window 25, prescan 360, VRAM `win` 360, window scales 256–8,192, and `MIN_SEGMENT_LENGTH` 50 (only umi rescales it). The advertised Kepler/K2 support therefore runs through code that is not cadence-aware (01-10, 01-14).
- **Quality bitmasks** are defined twice (`_utils` constants and `cli.MISSION_PRESETS`). They are applied in three places (`cpu_prescan`, `assemble_batch`, `quality_filter`), and never with the mission's value; `assemble_batch` does not even read its own parameter (01-14, 01-21, 01-26).
- **Gap interpolation** is implemented twice: `gaps.interpolate_small_gaps` is vectorized but unused, while `assemble_batch` uses a slow Python loop (01-8, 01-15). Neither produces an "interpolated" flag.
- **Default drift:**
  - asymmetry: 1.5 in the pipeline, 2.0 in umi, the CLI, the README and the paper;
  - iterations: 10 in the pipeline, 5 elsewhere;
  - the MAD factor appears both as `1.4826` and as `/0.6745`;
  - Kepler asymmetry: 3.0 in the README and paper, not applied by `--mission`.
- **CPU vs GPU divergence:**
  - The kernel and fallback differ on inputs containing NaN (01-19), and there is no test comparing them on realistic input.
  - `tests/test_pipeline.py` uses synthetic data with no NaN times and no raw-grid gaps. So the truncation, NaN-cadence and NaN-poisoning bugs are all untested.
  - There are **no CLI tests at all**; the three crash paths (01-23, 01-24, 01-25) would each fail a basic smoke test.
- **Reproducibility hazards:**
  - An external data path, `C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits/...`, is used by `benchmarks/bench_all_methods.py` L23. The TESS files used in this audit also live only in that archive.
  - A hard-coded Celix wotan baseline appears in `cli.py` L392 and `bench_real_tess.py` L106.
  - Benchmark logs record neither the configuration nor the git hash, and the paper's 154 stars/s appears in no saved log (only in `results/speedup_comparison.md` and the README).
  - The version string is inconsistent (01-1), and `__init__` depends on an untracked module (01-2).
- **Undescribed steps in the timed pipeline:** the paper's speed table times the "full pipeline", which includes the rolling clip, gap interpolation and bitmask. The paper never describes those steps or their parameters. Either describe them, or time `umi_detrend` alone for the headline number.

---

## Verification summary

Adversarial verification, 2026-09-22. Every cited line was re-read in the working tree, callers were grepped, and the numeric claims were re-run on CPU with small inputs: real SPOC `tic114890866_s0001` and `tic114916975_s0001`, Kepler Q17 files from `data/kepler`, and synthetic arrays. No source files were modified.

| ID | Severity | Verdict | Note |
|---|---|---|---|
| 01-1 | 🟠 Medium | ✅ Verified | Working tree 0.9.21; HEAD, pyproject and the dist wheel say 0.9.22 |
| 01-2 | 🟠 Medium | ✅ Verified | Untracked `hierarchical.py` imported eagerly; local dist wheel also bundles untracked files |
| 01-3 | 🟡 Low | ❌ Refuted (in part) | `py.typed` **is** in the wheel and sdist; only the `callable` annotation nit stands |
| 01-4 | 🟠 Medium | ✅ Verified | Real star: median at the 0.688 quantile of finite values (1.000230 vs 0.999831) |
| 01-5 | 🟠 Medium | ✅ Verified | 304 interpolated, 301 kept, all `QUALITY=128` |
| 01-6 | 🟡 Low | ✅ Verified | Only tests call `pad_to_length` |
| 01-7 | 🔴 High | ✅ Verified | NaN cadence, 1 segment; NaN-TIME rows are the orbit gap, so the valid-based boundary fix is required |
| 01-8 | 🟡 Low | ✅ Verified | Only tests call it; `time` unused |
| 01-9 | 🟠 Medium | ✅ Verified | 24 of 104 `windows_256` rows contain NaN |
| 01-10 | 🔴 High | ✅ Verified | Kepler cadence: 54/54 and 96/109 in-transit points clipped (independent run) |
| 01-11 | 🟠 Medium | ✅ Verified | 13.77 vs 12.43 reproduced |
| 01-12 | 🟡 Low | ✅ Verified | No MAD floor; unused `segment_id` |
| 01-13 | 🔴 High | ✅ Verified | 20,076 → 19,000 rows; the CLI and bench loaders do not compact |
| 01-14 | 🟠 Medium | ✅ Verified | Hard-coded literals confirmed; override bypasses the cap of 50 |
| 01-15 | 🟡 Low | ✅ Verified | Per-cadence Python loop; ≈2.3 ms per `assemble_batch` call |
| 01-16 | 🔴 High | ✅ Verified | Synthetic std 1,667 vs 19.3; proposed fix corrected to use `torch.where` |
| 01-17 | 🟠 Medium | ✅ Verified | All-zero output reproduced; **new:** all-NaN once the cadence is finite (NaN × 0) |
| 01-18 | 🟡 Low | ✅ Verified | Taper over padded L; docstring wrong |
| 01-19 | 🔴 High | ✅ Verified | 12,726 vs 17,149 of 17,508 reproduced exactly |
| 01-20 | 🟠 Medium | ✅ Verified | α 1.5 and 10 iterations vs 2.0 and 5 everywhere else; bench uses the pipeline defaults |
| 01-21 | 🟠 Medium | ✅ Verified | TypeError on extra kwargs; Kepler 1,284 vs 1,195/1,247 reproduced |
| 01-22 | 🟡 Low | ✅ Verified | KeyError, 20k truncation, 12 `.npy` files per star, no `time` |
| 01-23 | 🔴 High | ✅ Verified | TypeError reproduced |
| 01-24 | 🔴 High | ✅ Verified | astropy ValueError {19000, 20000} reproduced |
| 01-25 | 🔴 High | ✅ Verified | Local-only device rebind; `summary.json` is never reached (text corrected) |
| 01-26 | 🟠 Medium | ✅ Verified | `cval`, `cutoff_days`, bitmask and `method` never forwarded |
| 01-27 | 🟠 Medium | ✅ Verified | α-only constant; paper v2 claims a variability-indexed table that UMI lacks |
| 01-28 | 🟠 Medium | ✅ Verified | Duplicate outputs; single-file mode loads the whole directory |
| 01-29 | 🟠 Medium | ✅ Verified | No W ≤ 512 check in the direct wrapper (CUDA or HIP) or in `cmd_plot` |
| 01-30 | 🟡 Low | ✅ Verified | `st = 0`; `min_valid` 12 vs 8; fixed 0.5 d; ±5,000 ppm y-axis |
| 01-31 | 🟠 Medium | ✅ Verified | Hard-coded 78 min; logs carry no configuration; best rate 87.46 stars/s |
| 01-32 | 🟠 Medium | ✅ Verified | astropy and matplotlib not in core dependencies |
| 01-33 | 🟡 Low | ✅ Verified | Paper refs are to `overleaf/v2/preprint.tex` (L238, Table L530) |

**Counts:**
- 33 issues: 32 ✅ verified, 1 ❌ refuted in part (01-3), 0 ⚠️ unclear.
- Final severities: 🔴 High 8, 🟠 Medium 16, 🟡 Low 9.
- Severity adjustments: none.

**Corrections made in place:**
- Batch summary step 4 and the `compute_max_batch` walkthrough: the cap of 50 does not apply to an override, and CPU gets 1 only without an override or budget.
- 01-16 fix: `torch.where` instead of multiplying by the mask.
- 01-25: `summary.json` is never written in the crash path.
- Header: paper line numbers refer to `overleaf/v2/preprint.tex`.

**New defects found during verification:**
- Track B NaN × 0 poisoning (01-17 addendum and batch summary).
- The local dist wheel bundles untracked modules (01-2).
- The paper's "variability-indexed" bias table does not exist in the UMI code (01-27).
- The NaN-TIME rows form the orbit gap, so a `nanmedian` cadence alone does not restore segmentation (01-7).

**Coverage:** all 12 assigned files have their own section, and every function and class is walked through (`_utils` 2, `quality` 1, `normalize` 2, `gaps` 2, `windows` 1, `clipping` 2, `batching` 5, `highpass` 3, `pipeline` 3, and all 10 top-level definitions in `cli`). Each walkthrough now carries a verifier spot-check line.

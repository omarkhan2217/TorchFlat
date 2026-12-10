# Masked-Baseline Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and evaluate "UMI-search". It is a transit search whose local baseline is fitted *around* each trial transit window, whose dips are whitened per duration, and whose statistic is folded over trial periods. The aim is to beat the wotan biweight in blind detection on the X1 benchmark while keeping UMI's depth advantage.

**Architecture:** There is one new pure-torch module, `torchflat/search.py`, which works on one light curve per call. It covers:
- grid binning onto a regular 10-min grid;
- the masked robust-polynomial baseline;
- whitening;
- the known-ephemeris fold `fold_at`;
- the blind fold `fold_search`.

The evaluation script `benchmarks/mbs_eval.py` reuses X1's loader, injections and seeds, so every light curve is identical to X1. X1's paired analysis is generalised to arbitrary statistic fields and reused. The work runs in stages: tune on a disjoint set, then E0 (the headroom gate, where a human decides), then the blind fold, then E1.

**Tech Stack:** Python 3.12, PyTorch (CPU for tests; ROCm GPU for evaluation), numpy, astropy, wotan and batman (via the X1 helpers), pytest.

**Spec:** `docs/superpowers/specs/2026-09-25-masked-baseline-search-design.md`

## Global Constraints

- **Branch and commits.**
  - Work on branch `umi`.
  - **No `git commit` without the user's explicit OK in that turn** (global CLAUDE.md).
  - If the user approves a commit, the author must be `omarkhan2217 <ok.66677788@gmail.com>` (repo-local config is already set), with **no Claude co-author or "Generated with" lines**.
  - Never push `umi` anywhere without an explicit request.
- **Environments.**
  - Tests use the CPU venv `D:\TorchFlat\.venv312\Scripts\python.exe` (torch 2.4.1, pytest 9.0.2).
  - GPU parity and evaluation use the Celix venv `C:\Users\USER\Desktop\Website\trips-section\Celix\.venv\Scripts\python.exe` (torch 2.9.1+ROCm, wotan, TLS 1.32, batman, pytest).
- **Protected files.** Do not modify `torchflat/umi.py`, the kernels, or anything under `benchmarks/results/x1_detection/`.
- **Outputs.**
  - New results go in `benchmarks/results/mbs/`.
  - Result files are append-only JSONL, resumable by natural key, and never overwritten with empty output.
  - `params.json` is write-once.
- **Grid step:** δ = 10 min = `10/1440` d.
- **E1 durations:** {1, 1.5, 2, 3, 4, 6, 8, 12} h.
- **Robust fit:** bisquare with c = 5 × MAD (unscaled MAD, as wotan and UMI use) and 5 IRLS iterations.
- **Tuning.** Tune only on the tuning set (spares disjoint from X1's evaluation sample), then freeze `params.json` before E0 or E1.
- **E0 gate.** E1 runs only if the E0 gate passes: masked+whitened known-ephemeris S/N ≥ 1.05 × biweight-unwhitened, as a median over injections with expected S/N 3–10. **Stop after E0 and report to the user** either way.
- **E1 pre-registration.** Write `benchmarks/results/mbs/PREREGISTRATION.md` before the E1 run.

## Review Focus

The input classes and failure modes most likely to bite, each pinned by a test in the task that owns the code:

1. **A light curve with no valid cells.** Typical cases are saturated or fully flagged stars. `bin_to_grid` must raise `ValueError`, and callers must record a status instead of crashing. Test in Task 1.
2. **Constant or zero-scatter flux** (MAD = 0, so σ = 0). SES must not produce `inf`, and `fold_search` must return `no_events`. Test in Task 4.
3. **Flare-like positive spikes inside the baseline region.** The robust fit must reject them, so the baseline moves by less than 0.2σ. Test in Task 2.
4. **Trial durations shorter than one grid cell** (for example 6 min). The window must become 1 cell and `dur_eff` must equal `step`. Test in Task 2.
5. **Light curves too short for 2 events at any period** (t_span/2 ≤ period_min). `fold_search` must return `no_events` without error. Test in Task 4.

---

## File Structure

| File | Responsibility |
|---|---|
| `torchflat/search.py` (create) | All search math: normalisation, binning, windows, robust fit, single-event statistic, `fold_at`, `period_grid`, `fold_search` |
| `tests/test_search.py` (create) | Unit tests for `search.py`, CPU; one GPU-parity test is skipped without CUDA |
| `benchmarks/x1_detection.py` (modify) | Generalise `_tables`/`analyze` to take arms as `(label, stat_field)` and an output name, with no behaviour change for X1 |
| `benchmarks/mbs_eval.py` (create) | Subcommands `tune`, `headroom`, `run`, `analyze`. Reuses X1 helpers and writes to `benchmarks/results/mbs/` |

---

### Task 1: Normalisation, grid binning, window helper

**Files:**
- Create: `torchflat/search.py`
- Test: `tests/test_search.py`

**Interfaces:**
- Produces:
  - `normalize_segments(flux: Tensor[L], valid: BoolTensor[L], segment_id: LongTensor[L]) -> Tensor[L] float64` (NaN where invalid);
  - `bin_to_grid(time, flux, valid, segment_id, step: float) -> (grid_time [G] f64, grid_flux [G] f64 NaN-empty, grid_seg [G] int64, -1 where empty)`, which raises `ValueError` when there are no valid points;
  - `_windows(x: Tensor[G], half: int, fill) -> Tensor[G, 2*half+1]`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_search.py
import math

import numpy as np
import pytest
import torch

from torchflat import search as S

STEP = 10 / 1440


def synth(days=12.0, cadence=2 / 1440, sigma=1e-3, seed=0, gap=None):
    """White-noise light curve at 2-min cadence; optional (start, end) gap that starts segment 1."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, days, cadence)
    f = 1.0 + sigma * rng.standard_normal(t.size)
    valid = np.ones(t.size, bool)
    seg = np.zeros(t.size, np.int64)
    if gap is not None:
        a, b = gap
        valid &= ~((t > a) & (t < b))
        seg[t >= b] = 1
    return torch.tensor(t), torch.tensor(f), torch.tensor(valid), torch.tensor(seg)


def box(t, period, t0, dur, depth):
    ph = ((t - t0 + period / 2) % period) - period / 2
    return torch.where(ph.abs() < dur / 2, 1.0 - depth, 1.0)


def test_normalize_segments_unit_median_per_segment():
    t, f, v, s = synth(gap=(5.0, 6.0))
    f = torch.where(s == 1, f * 3.0, f * 2.0)
    out = S.normalize_segments(f, v, s)
    for k in (0, 1):
        assert abs(float(out[v & (s == k)].median()) - 1.0) < 1e-12
    assert torch.isnan(out[~v]).all()


def test_bin_to_grid_means_cells_and_marks_empty():
    t, f, v, s = synth(days=2.0, gap=(0.5, 1.0))
    gt, gf, gs = S.bin_to_grid(t, f, v, s, STEP)
    assert abs(float(gt[1] - gt[0]) - STEP) < 1e-12
    assert abs(float(gt[0]) - (float(t[v].min()) + STEP / 2)) < 1e-12
    # 5 cadences of 2 min per 10-min cell -> cell 0 mean equals mean of first 5 points
    assert abs(float(gf[0]) - float(f[:5].mean())) < 1e-12
    gap_cells = (gt > 0.51) & (gt < 0.99)
    assert torch.isnan(gf[gap_cells]).all() and (gs[gap_cells] == -1).all()
    assert (gs[gt > 1.01] == 1).all()


def test_bin_to_grid_ignores_invalid_rows_even_with_nan_time():
    t, f, v, s = synth(days=1.0)
    t = t.clone(); t[10] = float("nan"); v = v.clone(); v[10] = False
    gt, gf, _ = S.bin_to_grid(t, f, v, s, STEP)
    assert torch.isfinite(gt).all() and torch.isfinite(gf[:5]).all()


def test_bin_to_grid_raises_without_valid_points():
    t, f, v, s = synth(days=1.0)
    with pytest.raises(ValueError):
        S.bin_to_grid(t, f, torch.zeros_like(v), s, STEP)


def test_windows_shape_and_padding():
    x = torch.arange(5, dtype=torch.float64)
    w = S._windows(x, 2, float("nan"))
    assert w.shape == (5, 5)
    assert torch.equal(w[2], x)
    assert torch.isnan(w[0, :2]).all() and float(w[0, 2]) == 0.0
```

- [ ] **Step 2: Run the tests and check they fail**

Run: `.venv312\Scripts\python.exe -m pytest tests/test_search.py -q`
Expected: FAIL with `ImportError: cannot import name 'search'`.

- [ ] **Step 3: Write the minimal implementation**

```python
# torchflat/search.py
"""Masked-baseline transit search (UMI-search).

The local baseline at each trial transit window is fitted *around* the window,
so a transit never drags down its own baseline. Each dip is whitened by the
running robust scatter of the dip series at that duration. The dips are then
folded over trial periods with inverse-variance weights, in the spirit of Kepler
TPS (Jenkins 2002) but with robust local baselines.

Spec: docs/superpowers/specs/2026-09-25-masked-baseline-search-design.md
"""
from __future__ import annotations

import math

import torch

MAD_TO_SIGMA = 1.4826


def normalize_segments(flux, valid, segment_id):
    """Divide each segment by its median over valid points; invalid points become NaN."""
    out = torch.full(flux.shape, float("nan"), dtype=torch.float64, device=flux.device)
    for s in torch.unique(segment_id[valid]):
        m = valid & (segment_id == s)
        x = flux[m].double()
        out[m] = x / x.median()
    return out


def bin_to_grid(time, flux, valid, segment_id, step):
    """Mean-bin one light curve onto a regular grid of width `step` days.

    Cell 0 starts at the first valid time. Returns cell-centre times [G] (float64),
    the mean flux per cell [G] (NaN where empty) and the segment id per cell [G]
    (-1 where empty). Raises ValueError if there are no valid points.
    """
    if int(valid.sum()) == 0:
        raise ValueError("bin_to_grid: no valid points")
    t = time[valid].double()
    f = flux[valid].double()
    s = segment_id[valid].long()
    t0 = t.min()
    cell = torch.floor((t - t0) / step).long()
    G = int(cell.max()) + 1
    dev = t.device
    cnt = torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, cell, torch.ones_like(f))
    tot = torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, cell, f)
    seg = torch.full((G,), -1, dtype=torch.long, device=dev).scatter_reduce_(0, cell, s, reduce="amax")
    grid_flux = torch.where(cnt > 0, tot / cnt.clamp(min=1), torch.full_like(tot, float("nan")))
    grid_time = t0 + (torch.arange(G, dtype=torch.float64, device=dev) + 0.5) * step
    return grid_time, grid_flux, seg


def _windows(x, half, fill):
    """[G] -> [G, 2*half+1] windows centred on each cell, padded with `fill`."""
    pad = torch.full((half,), fill, dtype=x.dtype, device=x.device)
    return torch.cat([pad, x, pad]).unfold(0, 2 * half + 1, 1)
```

- [ ] **Step 4: Run the tests and check they pass**

Run: `.venv312\Scripts\python.exe -m pytest tests/test_search.py -q`
Expected: 5 passed.

- [ ] **Step 5: Checkpoint.** Show `git status --short` and the diff summary. Commit only if the user explicitly approves: `git add torchflat/search.py tests/test_search.py && git commit -m "search: grid binning and segment normalisation"`, as the configured author, with no attribution lines.

---

### Task 2: Masked robust baseline, dips and whitening (`single_event_stat`)

**Files:**
- Modify: `torchflat/search.py` (append)
- Test: `tests/test_search.py` (append)

**Interfaces:**
- Consumes: `bin_to_grid` and `_windows` from Task 1.
- Produces:
  - `single_event_stat(grid_time, grid_flux, grid_seg, durations, *, step, baseline="masked", baseline_floor=1.0, baseline_mult=3.0, poly_order=1, whiten_window=2.0, cval=5.0, n_iter=5, min_side_frac=0.25, min_side_cells=3, min_whiten_cells=20) -> dict`.
  - The returned dict has keys `dur_eff` [K] f64 (days), and `dip`, `sigma`, `ses`, `baseline`, `m_in`, each [K, G] f64 with NaN where undefined.
  - Durations are given in days. Each duration becomes `n_k = max(1, round(D/step)) | 1` cells.
  - `whiten_window=None` means one global robust scatter per duration.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_search.py`)

```python
def _grid(t, f, v, s):
    return S.bin_to_grid(t, S.normalize_segments(f, v, s), v, s, STEP)


def test_masked_baseline_is_invariant_to_dip_inside_window():
    t, f, v, s = synth(days=6.0, seed=1)
    gt, gf, gs = _grid(t, f, v, s)
    j = 300
    dur = 18.8 * STEP                                   # inside the 19-cell window; edges avoid sample times
    dipped = f * box(t, 100.0, float(gt[j]), dur, 5e-3)
    gt2, gf2, gs2 = _grid(t, dipped, v, s)
    a = S.single_event_stat(gt, gf, gs, [dur], step=STEP)
    b = S.single_event_stat(gt2, gf2, gs2, [dur], step=STEP)
    assert abs(float(a["baseline"][0, j] - b["baseline"][0, j])) < 1e-12
    assert abs(float(b["dip"][0, j] - a["dip"][0, j]) - 5e-3) < 2e-4


def test_detrended_mode_dip_is_one_minus_window_mean():
    t, f, v, s = synth(days=4.0, seed=2)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [3 / 24], step=STEP, baseline="detrended")
    fin = torch.isfinite(out["dip"][0])
    assert torch.allclose(out["dip"][0][fin], 1.0 - out["m_in"][0][fin])


def test_white_noise_ses_is_unit_variance_with_long_whitening():
    vals = []
    for seed in range(8):
        t, f, v, s = synth(days=60.0, seed=100 + seed)
        gt, gf, gs = _grid(t, f, v, s)
        ses = S.single_event_stat(gt, gf, gs, [3 / 24], step=STEP, whiten_window=5.0)["ses"][0]
        pick = ses[::150]                                # cells >= ~1 d apart
        vals.append(pick[torch.isfinite(pick)])
    x = torch.cat(vals)
    assert x.numel() > 300
    assert abs(float(x.mean())) < 0.15
    assert 0.9 < float(x.std()) < 1.1


def test_gap_cells_and_one_sided_edges_are_nan():
    t, f, v, s = synth(days=8.0, gap=(3.0, 4.0), seed=3)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [3 / 24], step=STEP)
    in_gap = (gt > 3.01) & (gt < 3.99)
    assert torch.isnan(out["dip"][0][in_gap]).all()
    near_edge = ((gt > 2.95) & (gt < 3.0)) | ((gt > 4.0) & (gt < 4.05))
    assert torch.isnan(out["dip"][0][near_edge]).all()
    assert torch.isfinite(out["dip"][0][(gt > 1.0) & (gt < 2.0)]).all()


def test_flare_spikes_in_baseline_are_rejected():
    t, f, v, s = synth(days=6.0, seed=4)
    gt, gf, gs = _grid(t, f, v, s)
    j = 300
    spiky = f.clone()
    near = (t > float(gt[j]) + 0.2) & (t < float(gt[j]) + 0.22)   # ~15 points, 2 cells, +20 sigma
    spiky[near] += 0.02
    gt2, gf2, gs2 = _grid(t, spiky, v, s)
    a = S.single_event_stat(gt, gf, gs, [3 / 24], step=STEP)
    b = S.single_event_stat(gt2, gf2, gs2, [3 / 24], step=STEP)
    sigma_cell = 1e-3 / math.sqrt(5)
    assert abs(float(a["baseline"][0, j] - b["baseline"][0, j])) < 0.2 * sigma_cell


def test_duration_shorter_than_a_cell_becomes_one_cell():
    t, f, v, s = synth(days=3.0, seed=5)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [6 / 1440], step=STEP)
    assert abs(float(out["dur_eff"][0]) - STEP) < 1e-15


def test_unknown_baseline_mode_raises():
    t, f, v, s = synth(days=2.0)
    gt, gf, gs = _grid(t, f, v, s)
    with pytest.raises(ValueError):
        S.single_event_stat(gt, gf, gs, [0.1], step=STEP, baseline="bogus")
```

- [ ] **Step 2: Run the tests and check they fail**

Run: `.venv312\Scripts\python.exe -m pytest tests/test_search.py -q`
Expected: the 7 new tests FAIL with `AttributeError: module 'torchflat.search' has no attribute 'single_event_stat'`.

- [ ] **Step 3: Implement** (append to `torchflat/search.py`)

```python
def _robust_poly_centre(y, offs, mask, order, cval, n_iter):
    """Robust bisquare IRLS polynomial fit per row, evaluated at offset 0.

    y [G, W] values (anything where mask is False), offs [W] offsets in days,
    mask [G, W] marks the points to fit. Returns [G] (NaN where under-determined).
    """
    X = torch.stack([offs ** p for p in range(order + 1)], dim=-1)          # [W, P]
    y0 = torch.where(mask, y, torch.zeros_like(y))
    w = mask.to(y.dtype)
    ridge = torch.eye(order + 1, dtype=y.dtype, device=y.device) * 1e-12
    for it in range(n_iter + 1):
        XtW = X.T.unsqueeze(0) * w.unsqueeze(1)                              # [G, P, W]
        beta = torch.linalg.solve(XtW @ X + ridge, (XtW @ y0.unsqueeze(-1)).squeeze(-1))
        if it == n_iter:
            break
        r = torch.where(mask, y0 - beta @ X.T, torch.full_like(y0, float("nan")))
        med = torch.nanmedian(r, dim=-1, keepdim=True).values
        mad = torch.nanmedian((r - med).abs(), dim=-1, keepdim=True).values
        u = (y0 - beta @ X.T) / (cval * mad.clamp(min=1e-12))
        w = torch.where(mask & (u.abs() < 1), (1 - u ** 2) ** 2, torch.zeros_like(u))
    ok = w.sum(-1) >= order + 2
    return torch.where(ok, beta[:, 0], torch.full_like(beta[:, 0], float("nan")))


def _robust_scatter(dip, n_cells, whiten_window, step, min_cells):
    """1.4826*MAD of the dip series: running over +-whiten_window days, excluding cells
    within one duration of the centre, or one global value if whiten_window is None."""
    nan = float("nan")
    if whiten_window is None:
        x = dip[torch.isfinite(dip)]
        if x.numel() < min_cells:
            return torch.full_like(dip, nan)
        return torch.full_like(dip, float(MAD_TO_SIGMA * (x - x.median()).abs().median()))
    Hw = max(n_cells + min_cells, round(whiten_window / step))
    xw = _windows(dip, Hw, nan).clone()
    offs = torch.arange(-Hw, Hw + 1, device=dip.device)
    xw[:, offs.abs() <= n_cells] = nan
    med = torch.nanmedian(xw, dim=-1, keepdim=True).values
    mad = torch.nanmedian((xw - med).abs(), dim=-1).values
    ok = (torch.isfinite(xw).sum(-1) >= min_cells) & torch.isfinite(dip)
    return torch.where(ok, MAD_TO_SIGMA * mad, torch.full_like(mad, nan))


def single_event_stat(grid_time, grid_flux, grid_seg, durations, *, step,
                      baseline="masked", baseline_floor=1.0, baseline_mult=3.0,
                      poly_order=1, whiten_window=2.0, cval=5.0, n_iter=5,
                      min_side_frac=0.25, min_side_cells=3, min_whiten_cells=20):
    """Dip, noise and single-event statistic for each trial duration and grid cell.

    durations are in days; each becomes an odd window of n = max(1, round(D/step)) | 1 cells.
    baseline="masked": robust polynomial fit to cells outside the window, within
      +-max(baseline_floor, baseline_mult*D)/2, in the centre's segment, and requiring
      enough cells on both sides.
    baseline="detrended": the input is already detrended, so the baseline is 1.
    whiten_window: half-width in days of the running robust scatter, or None for a global value.
    """
    if baseline not in ("masked", "detrended"):
        raise ValueError(f"baseline must be 'masked' or 'detrended', got {baseline!r}")
    nan = float("nan")
    dev = grid_flux.device
    finite = torch.isfinite(grid_flux)
    keys = ("dip", "sigma", "ses", "baseline", "m_in")
    acc = {k: [] for k in keys}
    dur_eff = []
    for D in durations:
        n = max(1, round(D / step)) | 1
        h = n // 2
        fw = _windows(grid_flux, h, nan)
        sw = _windows(grid_seg, h, -1)
        same = torch.isfinite(fw) & (sw == grid_seg.unsqueeze(1))
        cnt = same.sum(-1)
        m_in = torch.where(same, fw, torch.zeros_like(fw)).sum(-1) / cnt.clamp(min=1)
        m_in = torch.where((cnt >= (n + 1) // 2) & finite, m_in, torch.full_like(m_in, nan))
        if baseline == "detrended":
            b = torch.ones_like(m_in)
        else:
            H = max(h + min_side_cells, round(max(baseline_floor, baseline_mult * D) / (2 * step)))
            yw = _windows(grid_flux, H, nan)
            segw = _windows(grid_seg, H, -1)
            offs = torch.arange(-H, H + 1, device=dev)
            mask = torch.isfinite(yw) & (segw == grid_seg.unsqueeze(1)) & (offs.abs() > h).unsqueeze(0)
            need = max(min_side_cells, math.ceil(min_side_frac * (H - h)))
            left = (mask & (offs < 0)).sum(-1)
            right = (mask & (offs > 0)).sum(-1)
            b = _robust_poly_centre(yw, offs.double() * step, mask, poly_order, cval, n_iter)
            b = torch.where((left >= need) & (right >= need) & finite, b, torch.full_like(b, nan))
        dip = b - m_in
        sigma = _robust_scatter(dip, n, whiten_window, step, min_whiten_cells)
        ses = torch.where(sigma > 0, dip / sigma, torch.full_like(dip, nan))
        for k, v in zip(keys, (dip, sigma, ses, b, m_in)):
            acc[k].append(v)
        dur_eff.append(n * step)
    out = {k: torch.stack(v) for k, v in acc.items()}
    out["dur_eff"] = torch.tensor(dur_eff, dtype=torch.float64, device=dev)
    return out
```

- [ ] **Step 4: Run the tests and check they pass**

Run: `.venv312\Scripts\python.exe -m pytest tests/test_search.py -q`
Expected: 12 passed. The 60-day, 8-seed test may take roughly 10–30 s on CPU; that is acceptable.

- [ ] **Step 5: Checkpoint.** Show the diff summary. Commit only if the user explicitly approves (`search: masked baseline, dips and whitening`).

---

### Task 3: Known-ephemeris fold (`fold_at`)

**Files:**
- Modify: `torchflat/search.py` (append)
- Test: `tests/test_search.py` (append)

**Interfaces:**
- Consumes: the `single_event_stat` output (`dip`, `sigma` [K, G]) and `grid_time`.
- Produces: `fold_at(grid_time, dip, sigma, k: int, period: float, t0: float, min_events=2) -> (mes: float, depth: float, n_events: int)`.
  - Events are at t0 + nP inside the grid, each mapped to its nearest cell.
  - The statistic is Σ(d/σ²)/√Σ(1/σ²), and the depth is Σ(d/σ²)/Σ(1/σ²).
  - It returns `(nan, nan, n)` when there are fewer than `min_events` valid events.

- [ ] **Step 1: Write the failing test**

```python
def test_fold_at_recovers_depth_at_true_ephemeris():
    t, f, v, s = synth(days=20.0, seed=6)
    period, t0, depth = 350 * STEP, (100 + 0.5) * STEP, 1.5e-3      # events land on cell centres
    dur = 18.8 * STEP                                   # window is 19 cells; edges avoid sample times
    f = f * box(t, period, t0, dur, depth)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [19 * STEP], step=STEP)
    mes, d_hat, n_ev = S.fold_at(gt, out["dip"], out["sigma"], 0, period, t0)
    assert n_ev >= 7 and mes > 7
    se = d_hat / mes
    assert abs(d_hat - depth * 18.8 / 19) < 3 * se


def test_fold_at_needs_min_events():
    t, f, v, s = synth(days=3.0, seed=7)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [0.1], step=STEP)
    mes, d_hat, n_ev = S.fold_at(gt, out["dip"], out["sigma"], 0, 10.0, 1.5)
    assert math.isnan(mes) and n_ev < 2
```

- [ ] **Step 2: Run the tests and check they fail**

Run: `.venv312\Scripts\python.exe -m pytest tests/test_search.py -q -k fold_at`
Expected: FAIL with `AttributeError: ... 'fold_at'`.

- [ ] **Step 3: Implement** (append)

```python
def fold_at(grid_time, dip, sigma, k, period, t0, min_events=2):
    """Inverse-variance fold of duration index k at a known ephemeris.

    Returns (mes, depth, n_events), with (nan, nan, n) if fewer than min_events are valid.
    """
    step = float(grid_time[1] - grid_time[0])
    tmin, tmax = float(grid_time[0]), float(grid_time[-1])
    n0 = math.ceil((tmin - t0) / period)
    n1 = math.floor((tmax - t0) / period)
    tc = t0 + period * torch.arange(n0, n1 + 1, dtype=torch.float64, device=dip.device)
    idx = torch.round((tc - tmin) / step).long().clamp(0, dip.shape[1] - 1)
    d, s = dip[k, idx], sigma[k, idx]
    ok = torch.isfinite(d) & torch.isfinite(s) & (s > 0)
    n_ok = int(ok.sum())
    if n_ok < min_events:
        return float("nan"), float("nan"), n_ok
    a = (d[ok] / s[ok] ** 2).sum()
    bsum = (1.0 / s[ok] ** 2).sum()
    return float(a / bsum.sqrt()), float(a / bsum), n_ok
```

- [ ] **Step 4: Run the tests and check they pass**

Run: `.venv312\Scripts\python.exe -m pytest tests/test_search.py -q`
Expected: 14 passed.

- [ ] **Step 5: Checkpoint.** Commit only with the user's explicit approval (`search: known-ephemeris fold`).

---

### Task 4: Blind fold (`period_grid`, `fold_search`)

**Files:**
- Modify: `torchflat/search.py` (append)
- Test: `tests/test_search.py` (append)

**Interfaces:**
- Consumes: `single_event_stat` output and `fold_at`.
- Produces:
  - `period_grid(t_span, step, period_min=0.5, period_max=None) -> Tensor[P] f64`. The grid is geometric with ratio 1 + step/(2 t_span), and it is empty when period_max ≤ period_min.
  - `fold_search(grid_time, dip, sigma, dur_eff, *, period_min=0.5, period_max=None, min_events=2, chunk=256, n_top=5) -> dict`. On success it has `status="ok"`, plus `period`, `t0`, `duration`, `k`, `mes`, `depth`, `n_events`, `sde`, `top` (a list of `[period, power]`), and `periods` and `power` (CPU tensors). Otherwise it has `status="no_events"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_fold_search_recovers_injected_period_and_epoch():
    t, f, v, s = synth(days=12.0, seed=8)
    period, t0, depth, dur = 2.371, 0.913, 2.5e-3, 3 / 24
    f = f * box(t, period, t0, dur, depth)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [2 / 24, 3 / 24, 4 / 24], step=STEP)
    res = S.fold_search(gt, out["dip"], out["sigma"], out["dur_eff"], period_max=4.0)
    assert res["status"] == "ok"
    assert abs(res["period"] - period) / period < 0.01
    dt = ((res["t0"] - t0 + period / 2) % period) - period / 2
    assert abs(dt) < dur / 2
    assert res["mes"] > 10 and res["sde"] > 5


def test_fold_search_short_light_curve_returns_no_events():
    t, f, v, s = synth(days=0.9, seed=9)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [0.1], step=STEP, baseline="detrended")
    assert S.fold_search(gt, out["dip"], out["sigma"], out["dur_eff"])["status"] == "no_events"


def test_constant_flux_gives_no_events_not_inf():
    t, f, v, s = synth(days=6.0, sigma=0.0)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [0.1], step=STEP)
    assert not torch.isinf(out["ses"]).any()
    assert S.fold_search(gt, out["dip"], out["sigma"], out["dur_eff"])["status"] == "no_events"


def test_period_grid_spacing_and_empty_case():
    p = S.period_grid(20.0, STEP, 0.5, 10.0)
    ratio = float(p[1] / p[0])
    assert abs(ratio - (1 + STEP / 40.0)) < 1e-12 and float(p[-1]) <= 10.0
    assert S.period_grid(0.8, STEP, 0.5).numel() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cpu_gpu_parity():
    t, f, v, s = synth(days=8.0, seed=10)
    f = f * box(t, 1.9, 0.4, 3 / 24, 2e-3)
    gt, gf, gs = _grid(t, f, v, s)
    cpu = S.single_event_stat(gt, gf, gs, [3 / 24], step=STEP)
    gpu = S.single_event_stat(gt.cuda(), gf.cuda(), gs.cuda(), [3 / 24], step=STEP)
    a, b = cpu["ses"][0], gpu["ses"][0].cpu()
    both = torch.isfinite(a) & torch.isfinite(b)
    assert torch.equal(torch.isfinite(a), torch.isfinite(b))
    assert float((a[both] - b[both]).abs().max()) < 1e-4
    rc = S.fold_search(gt, cpu["dip"], cpu["sigma"], cpu["dur_eff"], period_max=4.0)
    rg = S.fold_search(gt.cuda(), gpu["dip"], gpu["sigma"], gpu["dur_eff"], period_max=4.0)
    assert abs(rc["period"] - rg["period"]) < 1e-9 and abs(rc["mes"] - rg["mes"]) < 1e-6
```

- [ ] **Step 2: Run the tests and check they fail**

Run: `.venv312\Scripts\python.exe -m pytest tests/test_search.py -q`
Expected: the 4 new CPU tests FAIL (no `fold_search` / `period_grid`), and the GPU test is SKIPPED.

- [ ] **Step 3: Implement** (append)

```python
def period_grid(t_span, step, period_min=0.5, period_max=None):
    """Geometric grid in which neighbouring periods move the last event by <= step/2."""
    period_max = t_span / 2 if period_max is None else period_max
    if period_max <= period_min:
        return torch.empty(0, dtype=torch.float64)
    ratio = 1 + step / (2 * t_span)
    n = int(math.floor(math.log(period_max / period_min) / math.log(ratio))) + 1
    return period_min * ratio ** torch.arange(n, dtype=torch.float64)


def fold_search(grid_time, dip, sigma, dur_eff, *, period_min=0.5, period_max=None,
                min_events=2, chunk=256, n_top=5):
    """Blind inverse-variance fold over periods, phases (one per grid cell) and durations."""
    dev = dip.device
    K, G = dip.shape
    step = float(grid_time[1] - grid_time[0])
    t_span = float(grid_time[-1] - grid_time[0])
    periods = period_grid(t_span, step, period_min, period_max).to(dev)
    ok = torch.isfinite(dip) & torch.isfinite(sigma) & (sigma > 0)
    if periods.numel() == 0 or int(ok.sum()) == 0:
        return {"status": "no_events"}
    zero = torch.zeros(K, 1, dtype=torch.float64, device=dev)
    safe_sig = torch.where(ok, sigma, torch.ones_like(sigma))
    A = torch.cat([torch.where(ok, dip / safe_sig ** 2, torch.zeros_like(dip)), zero], 1)   # col G = sentinel
    B = torch.cat([torch.where(ok, 1.0 / safe_sig ** 2, torch.zeros_like(dip)), zero], 1)
    V = torch.cat([ok.double(), zero], 1)
    ninf = torch.tensor(float("-inf"), dtype=torch.float64, device=dev)
    power = torch.full((periods.numel(),), float("-inf"), dtype=torch.float64, device=dev)
    best_i = torch.zeros(periods.numel(), dtype=torch.long, device=dev)
    best_k = torch.zeros_like(best_i)
    for c0 in range(0, periods.numel(), chunk):
        P = periods[c0:c0 + chunk]
        n_ph = torch.ceil(P / step).long()
        n_ev = int(math.floor(t_span / float(P[0]))) + 2
        i = torch.arange(int(n_ph.max()), device=dev)
        n = torch.arange(n_ev, dtype=torch.float64, device=dev)
        idx = i.view(1, -1, 1) + torch.round(n.view(1, 1, -1) * P.view(-1, 1, 1) / step).long()
        idx = torch.where(idx < G, idx, torch.full_like(idx, G))
        sa, sb, cnt = A[:, idx].sum(-1), B[:, idx].sum(-1), V[:, idx].sum(-1)      # [K, C, I]
        mes = torch.where((cnt >= min_events) & (sb > 0), sa / sb.clamp(min=1e-300).sqrt(), ninf)
        mes = torch.where(i.view(1, 1, -1) < n_ph.view(1, -1, 1), mes, ninf)
        m_k, arg_i = mes.max(dim=2)                                                # [K, C]
        m, arg_k = m_k.max(dim=0)                                                  # [C]
        power[c0:c0 + chunk] = m
        best_k[c0:c0 + chunk] = arg_k
        best_i[c0:c0 + chunk] = arg_i.gather(0, arg_k.view(1, -1)).squeeze(0)
    fin = torch.isfinite(power)
    if not bool(fin.any()):
        return {"status": "no_events"}
    j = int(torch.argmax(power))
    k, i0 = int(best_k[j]), int(best_i[j])
    period = float(periods[j])
    t0 = float(grid_time[0]) + i0 * step
    mes, depth, n_events = fold_at(grid_time, dip, sigma, k, period, t0, min_events)
    pw = power[fin]
    sde = float((power[j] - pw.mean()) / pw.std()) if pw.numel() > 1 else float("nan")
    p = torch.where(fin, power, ninf)
    is_peak = torch.zeros_like(fin)
    is_peak[1:-1] = (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:])
    peaks = torch.nonzero(is_peak).squeeze(1)
    top = peaks[torch.argsort(p[peaks], descending=True)[:n_top]]
    return {"status": "ok", "period": period, "t0": t0, "duration": float(dur_eff[k]), "k": k,
            "mes": mes, "depth": depth, "n_events": n_events, "sde": sde,
            "top": [[float(periods[q]), float(power[q])] for q in top],
            "periods": periods.cpu(), "power": power.cpu()}
```

- [ ] **Step 4: Run the tests and check they pass (CPU)**

Run: `.venv312\Scripts\python.exe -m pytest tests/test_search.py -q`
Expected: 18 passed, 1 skipped.

- [ ] **Step 5: Run the GPU parity test**

Run: `C:\Users\USER\Desktop\Website\trips-section\Celix\.venv\Scripts\python.exe -m pytest tests/test_search.py -q -k parity`
Expected: 1 passed.

- [ ] **Step 6: Checkpoint.** Commit only with the user's explicit approval (`search: blind fold`).

---

### Task 5: Generalise X1's paired analysis (no behaviour change)

**Files:**
- Modify: `benchmarks/x1_detection.py` (`_tables`, `analyze`)

**Interfaces:**
- Produces: `analyze(out_dir, rows=None, arms=(("umi", "sde"), ("biweight", "sde")), out_name="analysis")`.
  - `rows=None` reads X1 `runs.jsonl`.
  - `arms` is an ordered pair `(label, stat_field)` taken from `row["methods"][label][stat_field]`. The difference reported is always arm 0 − arm 1.
  - It writes `<out_name>.json` and `<out_name>.md` to `out_dir`.
  - The decomposition block runs only if every arm has `retention` and `sigma_T14` fields.
- Also produces: `_tables(rows, arms)`, which returns the same tuple as before, keyed by arm label.

- [ ] **Step 1: Save the current X1 analysis output for the regression check**

Run: `copy benchmarks\results\x1_detection\analysis.json %TEMP%\x1_analysis_before.json`

- [ ] **Step 2: Edit `_tables`**

Change `def _tables(rows):` to `def _tables(rows, arms):`. Replace its `sde_i`, `sde_n` and `match` comprehensions with:

```python
    labels = [a for a, _ in arms]
    field = dict(arms)
    sde_i = {m: np.array([r["methods"][m][field[m]] or 0.0 for r in inj]) for m in labels}
    sde_n = {m: np.array([r["methods"][m][field[m]] or 0.0 for r in nul]) for m in labels}
```

In the `match` loop, change `for m in METHODS:` to `for m in labels:`. Everything else is unchanged.

- [ ] **Step 3: Edit `analyze`**

Change the signature to `def analyze(out_dir, rows=None, arms=(("umi", "sde"), ("biweight", "sde")), out_name="analysis"):`. Replace the first line that reads the runs with:

```python
    all_rows = [r for r in (_read_runs() if rows is None else rows) if r["status"] == "ok"]
```

Add `labels = [a for a, _ in arms]` after it, and pass `arms` to both `_tables(...)` calls.

Then, inside `analyze` only (the global stays for backward compatibility):
- replace every `METHODS` with `labels`;
- replace every literal `"umi"` with `labels[0]` and every literal `"biweight"` with `labels[1]`, including the edge-bin, efficiency, bootstrap and markdown blocks.

Wrap the decomposition block:

```python
    have = all(r["methods"][m].get("retention") is not None for r in rows[:50] for m in labels)
    if have:
        ...existing decomposition code...
    else:
        res["decomposition"] = None
```

Change the two output paths to `out_dir / f"{out_name}.json"` and `out_dir / f"{out_name}.md"`. Change the markdown header to `f"# Paired detection analysis: {labels[0]} vs {labels[1]} ({datetime.now():%Y-%m-%d %H:%M})"`, and the column headers to use `labels[0]` and `labels[1]`.

- [ ] **Step 4: Regression check.** The output must be numerically identical to the saved one.

Run:
```
C:\Users\USER\Desktop\Website\trips-section\Celix\.venv\Scripts\python.exe -c "import sys,json;sys.path.insert(0,'benchmarks');import x1_detection as X;X.analyze(X.OUT,out_name='analysis_regression');a=json.load(open(X.OUT/'analysis_regression.json'));b=json.load(open(r'%TEMP%\x1_analysis_before.json'));a.pop('decomposition');b.pop('decomposition');print('IDENTICAL' if a==b else 'DIFFERENT')"
```
Expected: `IDENTICAL`. Then delete `analysis_regression.*` from the X1 results folder, which is a derived file. That is the only deletion allowed there.

- [ ] **Step 5: Checkpoint.** Commit only with the user's explicit approval (`x1: generalise paired analysis arms`).

---

### Task 6: Evaluation core and `tune`

**Files:**
- Create: `benchmarks/mbs_eval.py`

**Interfaces:**
- Consumes, from `x1_detection` (imported as `X`): `load_lc`, `make_injection`, `detrend_umi`, `detrend_biweight`, `seg_renorm`, `build_sample`, `SEED`, `N_INJ`, `OUT`. From `torchflat.search` (imported as `S`): `normalize_segments`, `bin_to_grid`, `single_event_stat`, `fold_at`, `fold_search`.
- Produces:
  - `prepare(star, k, seed_base) -> dict | None`. The dict has `t`, `valid`, `seg`, `common` (np arrays), `inj` (dict or None), and `grids`, which maps `"raw"`, `"umi"` and `"biweight"` to `(gt, gf, gs)` torch tensors on the common cadence mask.
  - `known_snr(grid, inj, cfg, baseline, whiten, rng, n_rand=200) -> dict` with `mes`, `depth`, `n_events`, `rand_mean`, `rand_sd`, `snr`, `retention`.
  - `CFG_DEFAULT` (dict) and `load_params() -> dict`.
  - CLI: `python benchmarks/mbs_eval.py tune [--workers 11]`, which writes `tune.jsonl` and then `params.json` (write-once).

- [ ] **Step 1: Write the script with `prepare`, `known_snr`, and `tune`**

```python
"""Evaluation of the masked-baseline search (UMI-search) on the X1 benchmark.

Spec: docs/superpowers/specs/2026-09-25-masked-baseline-search-design.md
Plan: docs/superpowers/plans/2026-09-25-masked-baseline-search.md

Usage (Celix ROCm venv):
  python benchmarks/mbs_eval.py tune          # tuning set only -> params.json (write-once)
  python benchmarks/mbs_eval.py headroom      # E0 known-ephemeris S/N + gate
  python benchmarks/mbs_eval.py run           # E1 blind search (only after the gate passes)
  python benchmarks/mbs_eval.py analyze       # E1 paired analysis vs X1 TLS arms
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import x1_detection as X  # noqa: E402

OUT = HERE / "results" / "mbs"
STEP = 10 / 1440
TUNE_SEED = 20260925
E1_DURATIONS_H = (1, 1.5, 2, 3, 4, 6, 8, 12)
CFG_DEFAULT = {"baseline_floor": 1.0, "baseline_mult": 3.0, "poly_order": 1, "whiten_window": 2.0}
GRID = {"baseline_floor": (0.75, 1.0, 1.5), "baseline_mult": (2.0, 3.0, 4.0),
        "poly_order": (0, 1, 2), "whiten_window": (1.0, 2.0, 4.0)}


def _torch_grid(t, f, valid, seg):
    import torch
    from torchflat import search as S
    tt, ff = torch.tensor(t), torch.tensor(f)
    vv, ss = torch.tensor(valid), torch.tensor(seg.astype(np.int64))
    return S.bin_to_grid(tt, S.normalize_segments(ff, vv, ss), vv, ss, STEP)


def prepare(star, k, seed_base):
    """X1-identical light curve (and injection for k < N_INJ) on X1's common cadence mask, gridded."""
    t, f, valid, seg = X.load_lc(star["file"])
    if valid.sum() < X.MIN_VALID:
        return None
    inj = None
    if k < X.N_INJ:
        inj, model = X.make_injection(star, t, valid, np.random.default_rng([seed_base, star["tic"], k]))
        if inj is None:
            return None
        f = f * model
    umi = X.detrend_umi(t, f, valid, seg)
    bw = X.detrend_biweight(t, f, valid)
    common = valid & np.isfinite(umi) & np.isfinite(bw)
    grids = {"raw": _torch_grid(t, f, common, seg),
             "umi": _torch_grid(t, X.seg_renorm(umi, seg, common), common, seg),
             "biweight": _torch_grid(t, X.seg_renorm(bw, seg, common), common, seg)}
    return {"t": t, "valid": valid, "seg": seg, "common": common, "inj": inj, "grids": grids}


def known_snr(grid, inj, cfg, baseline, whiten, rng, n_rand=200):
    """Fold at the true ephemeris (D = T14) and compare with random phases on the same light curve."""
    from torchflat import search as S
    gt, gf, gs = grid
    out = S.single_event_stat(gt, gf, gs, [inj["t14_h"] / 24], step=STEP, baseline=baseline,
                              whiten_window=cfg["whiten_window"] if whiten else None,
                              baseline_floor=cfg["baseline_floor"], baseline_mult=cfg["baseline_mult"],
                              poly_order=cfg["poly_order"])
    mes, depth, n_ev = S.fold_at(gt, out["dip"], out["sigma"], 0, inj["P"], inj["t0"])
    D, P = float(out["dur_eff"][0]), inj["P"]
    rand = []
    if P > 3 * D:
        for sh in rng.uniform(D, P - D, n_rand):
            r = S.fold_at(gt, out["dip"], out["sigma"], 0, P, inj["t0"] + sh)[0]
            if np.isfinite(r):
                rand.append(r)
    rand = np.array(rand)
    ok = len(rand) >= 30 and np.isfinite(mes)
    return {"mes": mes, "depth": depth, "n_events": n_ev,
            "rand_mean": float(rand.mean()) if ok else None, "rand_sd": float(rand.std()) if ok else None,
            "snr": float((mes - rand.mean()) / rand.std()) if ok and rand.std() > 0 else None,
            "retention": depth / inj["depth"] if np.isfinite(depth) else None}


def _append(path, row):
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def _read(path):
    if not path.exists():
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _provenance(cmd, extra=None):
    import subprocess
    import torch
    sha = subprocess.run(["git", "-C", str(HERE.parent), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(HERE.parent), "status", "--porcelain", "--", "torchflat"],
                           capture_output=True, text=True).stdout.strip()
    return {"cmd": cmd, "started": datetime.now(timezone.utc).isoformat(), "git_sha": sha,
            "torchflat_dirty": bool(dirty), "torch": torch.__version__, "argv": sys.argv, **(extra or {})}


# ---------------------------------------------------------------- tune
def tuning_stars():
    """~200 spares disjoint from X1's evaluation sample (spec §5.3)."""
    rows = X.build_sample()
    rng = np.random.default_rng(TUNE_SEED)
    by_bin = {}
    for r in rows:
        if r["role"] == "spare":
            by_bin.setdefault(r["bin"], []).append(r)
    pick = []
    for b in [f"core[{m},{m + 1})" for m in range(7, 14)]:
        cand = by_bin.get(b, [])
        pick += [cand[i] for i in rng.permutation(len(cand))[:25]]
    extra = by_bin.get("edge[15,16)", [])
    pick += extra
    faint = [r for r in by_bin.get("core[13,14)", []) if r not in pick]
    pick += faint[: max(0, 200 - len(pick))]
    return pick


def _tune_job(args):
    star, k = args
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng([TUNE_SEED, star["tic"], k, 1])
    try:
        p = prepare(star, k, TUNE_SEED)
        if p is None or not (3 <= p["inj"]["snr_exp_realised"] < 15):
            return {"tic": star["tic"], "k": k, "status": "skip"}
        ref = known_snr(p["grids"]["biweight"], p["inj"], CFG_DEFAULT, "detrended", False, rng, 100)
        combos = {}
        for vals in itertools.product(*GRID.values()):
            cfg = dict(zip(GRID.keys(), vals))
            r = known_snr(p["grids"]["raw"], p["inj"], cfg, "masked", True, rng, 100)
            combos[json.dumps(cfg, sort_keys=True)] = r["snr"]
        return {"tic": star["tic"], "k": k, "status": "ok", "snr_exp": p["inj"]["snr_exp_realised"],
                "ref_snr": ref["snr"], "combos": combos}
    except Exception as e:  # recorded, never silently dropped
        return {"tic": star["tic"], "k": k, "status": "error", "error": f"{type(e).__name__}: {e}"[:300]}


def cmd_tune(args):
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "params.json").exists():
        raise SystemExit("params.json exists (frozen); refusing to re-tune")
    done = {(r["tic"], r["k"]) for r in _read(OUT / "tune.jsonl")}
    jobs = [(s, k) for s in tuning_stars() for k in range(X.N_INJ) if (s["tic"], k) not in done]
    _append(OUT / "provenance.jsonl", _provenance("tune", {"n_jobs": len(jobs)}))
    print(f"tune: {len(jobs)} jobs", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_tune_job, jobs, chunksize=1), 1):
            _append(OUT / "tune.jsonl", res)
            if i % 25 == 0 or i == len(jobs):
                print(f"[{datetime.now():%H:%M:%S}] {i}/{len(jobs)}", flush=True)
    rows = [r for r in _read(OUT / "tune.jsonl") if r["status"] == "ok" and r["ref_snr"]]
    if len(rows) < 50:
        raise SystemExit(f"only {len(rows)} usable tuning injections; not freezing params")
    score = {}
    for key in rows[0]["combos"]:
        ratios = [r["combos"][key] / r["ref_snr"] for r in rows if r["combos"].get(key) and r["ref_snr"] > 0]
        score[key] = float(np.median(ratios)) if ratios else float("-inf")
    best = max(score, key=score.get)
    params = {**json.loads(best), "tune_median_gain": score[best], "n_tune_injections": len(rows),
              "frozen": datetime.now(timezone.utc).isoformat()}
    (OUT / "params.json").write_text(json.dumps(params, indent=1))
    ranked = sorted(score.items(), key=lambda kv: -kv[1])[:10]
    print("top combos (median masked-whitened / biweight S/N):")
    for k_, v_ in ranked:
        print(f"  {v_:.4f}  {k_}")
    print(f"frozen -> {OUT / 'params.json'}")


def load_params():
    p = OUT / "params.json"
    if not p.exists():
        raise SystemExit("run `tune` first: params.json missing")
    cfg = json.loads(p.read_text())
    return {k: cfg[k] for k in CFG_DEFAULT}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "headroom", "run", "analyze"])
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--n-nulls", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="pilot: only the first N jobs")
    args = ap.parse_args()
    {"tune": cmd_tune}[args.cmd](args)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke-test `prepare` and `known_snr` on 2 X1 stars.** They must regenerate X1's injection exactly.

Run:
```
C:\Users\USER\Desktop\Website\trips-section\Celix\.venv\Scripts\python.exe -c "import sys,json,numpy as np;sys.path.insert(0,'benchmarks');import mbs_eval as M,x1_detection as X;runs={(r['tic'],r['k']):r for r in X._read_runs() if r['status']=='ok'};s=[r for r in X.build_sample() if r['role']=='inj'][:2]
for st in s:
  p=M.prepare(st,0,X.SEED);ref=runs[(st['tic'],0)]['inj'];print(st['tic'],abs(p['inj']['P']-ref['P'])<1e-12,abs(p['inj']['t0']-ref['t0'])<1e-12, M.known_snr(p['grids']['raw'],p['inj'],M.CFG_DEFAULT,'masked',True,np.random.default_rng(0),50))"
```
Expected: two lines, each `<tic> True True {...}`, with finite `snr` for injections of reasonable S/N. If P or t0 don't match, stop: that means the harness is not X1-identical.

- [ ] **Step 3: Run `tune`.** This is about 600 injections × 81 combinations. Expect about 20–40 min on 11 workers.

Run: `C:\Users\USER\Desktop\Website\trips-section\Celix\.venv\Scripts\python.exe benchmarks/mbs_eval.py tune`
Expected: progress lines, a top-10 table, and `frozen -> ...params.json`. Report the chosen parameters and the tuning median gain to the user.

- [ ] **Step 4: Checkpoint.** Commit only with the user's explicit approval (`mbs: evaluation core and tuning`).

---

### Task 7: E0 headroom and gate (then STOP for the user)

**Files:**
- Modify: `benchmarks/mbs_eval.py`

**Interfaces:**
- Consumes: `prepare`, `known_snr`, `load_params`, and X1 `runs.jsonl`.
- Produces:
  - `headroom.jsonl`: one row per `(tic, k)`, holding per-estimator `known_snr` dicts for injections and SES moments for nulls.
  - `headroom.md`, which contains the summary and the gate verdict.

- [ ] **Step 1: Add the E0 code** (insert before `def main()`)

```python
# ---------------------------------------------------------------- E0 headroom
ESTIMATORS = {  # name: (grid, baseline mode, whitened)
    "umi": ("umi", "detrended", False),
    "biweight": ("biweight", "detrended", False),
    "masked": ("raw", "masked", False),
    "masked_whitened": ("raw", "masked", True),
    "biweight_whitened": ("biweight", "detrended", True),
}


def _x1_rows():
    return [r for r in X._read_runs() if r["status"] == "ok" and r["bin"].startswith("core")]


def _headroom_job(args):
    star, k, cfg = args
    import torch
    from torchflat import search as S
    torch.set_num_threads(1)
    rng = np.random.default_rng([X.SEED, star["tic"], k, 2])
    try:
        p = prepare(star, k, X.SEED)
        if p is None:
            return {"tic": star["tic"], "k": k, "status": "skip"}
        if k < X.N_INJ:
            est = {name: known_snr(p["grids"][g], p["inj"], cfg, mode, wh, rng)
                   for name, (g, mode, wh) in ESTIMATORS.items()}
            return {"tic": star["tic"], "k": k, "status": "ok", "snr_exp": p["inj"]["snr_exp_realised"],
                    "depth_inj": p["inj"]["depth"], "est": est}
        mom = {}
        for name in ("masked_whitened", "biweight_whitened"):
            g, mode, wh = ESTIMATORS[name]
            gt, gf, gs = p["grids"][g]
            ses = S.single_event_stat(gt, gf, gs, [3 / 24], step=STEP, baseline=mode,
                                      whiten_window=cfg["whiten_window"], baseline_floor=cfg["baseline_floor"],
                                      baseline_mult=cfg["baseline_mult"], poly_order=cfg["poly_order"])["ses"][0]
            x = ses[::144]
            x = x[torch.isfinite(x)]
            mom[name] = {"n": int(x.numel()), "mean": float(x.mean()) if x.numel() else None,
                         "sd": float(x.std()) if x.numel() > 1 else None}
        return {"tic": star["tic"], "k": k, "status": "ok", "null_moments": mom}
    except Exception as e:
        return {"tic": star["tic"], "k": k, "status": "error", "error": f"{type(e).__name__}: {e}"[:300]}


def cmd_headroom(args):
    cfg = load_params()
    OUT.mkdir(parents=True, exist_ok=True)
    sample = {r["tic"]: r for r in X.build_sample()}
    x1 = _x1_rows()
    inj = [(r["tic"], r["k"]) for r in x1 if r["k"] < X.N_INJ and 3 <= r["inj"]["snr_exp_realised"] < 15]
    nul = [(r["tic"], r["k"]) for r in x1 if r["k"] == X.N_INJ]
    nul = [nul[i] for i in np.random.default_rng(X.SEED).permutation(len(nul))[: args.n_nulls]]
    done = {(r["tic"], r["k"]) for r in _read(OUT / "headroom.jsonl") if r["status"] != "error"}
    jobs = [(sample[t], k, cfg) for t, k in inj + nul if (t, k) not in done]
    if args.limit:
        jobs = jobs[: args.limit]
    _append(OUT / "provenance.jsonl", _provenance("headroom", {"n_jobs": len(jobs), "params": cfg}))
    print(f"headroom: {len(jobs)} jobs ({len(inj)} injections, {len(nul)} nulls planned)", flush=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_headroom_job, jobs, chunksize=1), 1):
            _append(OUT / "headroom.jsonl", res)
            if i % 100 == 0 or i == len(jobs):
                el = time.perf_counter() - t0
                print(f"[{datetime.now():%H:%M:%S}] {i}/{len(jobs)} eta {(len(jobs) - i) * el / i / 60:.0f} min", flush=True)
    summarize_headroom()


def summarize_headroom():
    rows = [r for r in _read(OUT / "headroom.jsonl") if r["status"] == "ok"]
    inj = [r for r in rows if "est" in r]
    nul = [r for r in rows if "null_moments" in r]
    L = [f"# E0 headroom ({datetime.now():%Y-%m-%d %H:%M})", "",
         f"{len(inj)} injections (expected S/N 3-15), {len(nul)} null light curves.", "",
         "| estimator | median S/N ratio vs biweight, all | ... S/N 3-10 | median retention, all | ... S/N 3-10 |",
         "|---|---|---|---|---|"]
    gate = None
    for name in ESTIMATORS:
        def ratios(sel):
            return [r["est"][name]["snr"] / r["est"]["biweight"]["snr"] for r in inj if sel(r)
                    and r["est"][name]["snr"] and r["est"]["biweight"]["snr"] and r["est"]["biweight"]["snr"] > 0]
        def rets(sel):
            return [r["est"][name]["retention"] for r in inj if sel(r) and r["est"][name]["retention"] is not None]
        all_, reg = (lambda r: True), (lambda r: 3 <= r["snr_exp"] < 10)
        ra, rr = np.median(ratios(all_)), np.median(ratios(reg))
        L.append(f"| {name} | {ra:.3f} | {rr:.3f} | {np.median(rets(all_)):.3f} | {np.median(rets(reg)):.3f} |")
        if name == "masked_whitened":
            gate = rr
    pred = np.log(gate) / np.log(15) * 100 if gate and gate > 0 else float("nan")
    L += ["", f"Predicted efficiency gain on the X1 S/N mix: ln(g)/ln(15) = {pred:+.1f} pp", ""]
    for name in ("masked_whitened", "biweight_whitened"):
        m = [r["null_moments"][name] for r in nul if r["null_moments"][name]["n"]]
        if m:
            L.append(f"Null SES ({name}, D = 3 h, cells >= 1 d apart): median mean {np.median([x['mean'] for x in m]):+.3f}, "
                     f"median SD {np.median([x['sd'] for x in m if x['sd']]):.3f} over {len(m)} light curves")
    verdict = "PASS" if gate is not None and gate >= 1.05 else "FAIL"
    L += ["", f"**Gate G0 (masked_whitened / biweight, median, S/N 3-10 >= 1.05): {gate:.3f} -> {verdict}**"]
    (OUT / "headroom.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
```

Register the command: change the dispatch in `main()` to `{"tune": cmd_tune, "headroom": cmd_headroom}[args.cmd](args)`.

- [ ] **Step 2: Pilot 30 jobs**

Run: `C:\Users\USER\Desktop\Website\trips-section\Celix\.venv\Scripts\python.exe benchmarks/mbs_eval.py headroom --limit 30`
Expected: 30 rows in `headroom.jsonl` with no `status: error`, and a printed summary table. Nulls may be absent this early.

- [ ] **Step 3: Full E0 run.** Expect about 1 h (2,820 injections plus 1,000 nulls on 11 workers).

Run: `C:\Users\USER\Desktop\Website\trips-section\Celix\.venv\Scripts\python.exe benchmarks/mbs_eval.py headroom`
Expected: `headroom.md`, ending with the G0 verdict.

- [ ] **Step 4: STOP and report to the user.** Report the table, the gate verdict and the null calibration. Tasks 8–9 run only if the gate passes **and** the user says to continue.

- [ ] **Step 5: Checkpoint.** Commit only with the user's explicit approval (`mbs: E0 headroom`).

---

### Task 8: E1 blind search (only after the gate passes and the user says go)

**Files:**
- Modify: `benchmarks/mbs_eval.py`
- Create: `benchmarks/results/mbs/PREREGISTRATION.md`

**Interfaces:**
- Consumes: `prepare`, `load_params`, `S.single_event_stat`, `S.fold_search`, and X1 `runs.jsonl`.
- Produces: `e1.jsonl`, one row per `(tic, k)`. Each row has `methods.dfull` and `methods.dnomask`, each with keys `mes`, `sde`, `period`, `t0`, `duration`, `depth`, `n_events`, `top`, `status`, plus `inj` copied from X1.

- [ ] **Step 1: Write `PREREGISTRATION.md`** before any E1 row exists. It holds the frozen `params.json` values, the arms, the data and detection criteria (spec §5.2), the primary metric (paired D-full − X1 TLS-biweight, averaged over FAP 0.5–5 %, all core plus S/N 3–10, star bootstrap with thresholds re-derived), the secondary metrics, and success criteria 1–3 from spec §2.

- [ ] **Step 2: Add the E1 code** (insert before `main()`)

```python
# ---------------------------------------------------------------- E1 blind search
def _e1_prep(args):
    star, k = args
    import torch
    torch.set_num_threads(1)
    try:
        p = prepare(star, k, X.SEED)
        if p is None:
            return star, k, None, "skip"
        return star, k, {"raw": p["grids"]["raw"], "biweight": p["grids"]["biweight"]}, "ok"
    except Exception as e:
        return star, k, None, f"error: {type(e).__name__}: {e}"[:300]


def _search(grid, mode, cfg, dev):
    from torchflat import search as S
    gt, gf, gs = (x.to(dev) for x in grid)
    ses = S.single_event_stat(gt, gf, gs, [h / 24 for h in E1_DURATIONS_H], step=STEP, baseline=mode,
                              whiten_window=cfg["whiten_window"], baseline_floor=cfg["baseline_floor"],
                              baseline_mult=cfg["baseline_mult"], poly_order=cfg["poly_order"])
    r = S.fold_search(gt, ses["dip"], ses["sigma"], ses["dur_eff"])
    r.pop("periods", None)
    r.pop("power", None)
    return r


def cmd_run(args):
    import torch
    if not (OUT / "PREREGISTRATION.md").exists():
        raise SystemExit("write benchmarks/results/mbs/PREREGISTRATION.md before E1")
    cfg = load_params()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample = {r["tic"]: r for r in X.build_sample()}
    x1 = {(r["tic"], r["k"]): r for r in _x1_rows()}
    done = {(r["tic"], r["k"]) for r in _read(OUT / "e1.jsonl") if not r["status"].startswith("error")}
    keys = [key for key in x1 if key not in done]
    if args.limit:
        keys = keys[: args.limit]
    _append(OUT / "provenance.jsonl", _provenance("run", {"n_jobs": len(keys), "params": cfg, "device": str(dev)}))
    print(f"E1: {len(keys)} light curves on {dev}", flush=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        it = pool.imap_unordered(_e1_prep, [(sample[t], k) for t, k in keys], chunksize=1)
        for i, (star, k, grids, status) in enumerate(it, 1):
            ref = x1[(star["tic"], k)]
            row = {"tic": star["tic"], "k": k, "bin": ref["bin"], "role": ref["role"], "tmag": ref["tmag"],
                   "inj": ref["inj"], "status": status if grids is None else "ok", "methods": {}}
            if grids is not None:
                try:
                    row["methods"]["dfull"] = _search(grids["raw"], "masked", cfg, dev)
                    row["methods"]["dnomask"] = _search(grids["biweight"], "detrended", cfg, dev)
                except Exception as e:
                    row["status"] = f"error: {type(e).__name__}: {e}"[:300]
            _append(OUT / "e1.jsonl", row)
            if i % 50 == 0 or i == len(keys):
                el = time.perf_counter() - t0
                print(f"[{datetime.now():%H:%M:%S}] {i}/{len(keys)} eta {(len(keys) - i) * el / i / 60:.0f} min", flush=True)
```

Register the command: add `"run": cmd_run` to the dispatch dict.

- [ ] **Step 3: Pilot 20 light curves; check timing and sanity**

Run: `C:\Users\USER\Desktop\Website\trips-section\Celix\.venv\Scripts\python.exe benchmarks/mbs_eval.py run --limit 20`
Expected:
- 20 rows, all `ok`.
- The recovered periods of high-S/N injections match `inj.P` within 1 %.
- The seconds per light curve are reported, and the extrapolated full-run time is given to the user.

- [ ] **Step 4: Full E1 run, launched detached** (as X1 was).

Launch it with PowerShell `Start-Process` on the Celix python with `-u benchmarks\mbs_eval.py run`, logging to `benchmarks\results\mbs\run.log` and `run.err`. It is resumable by `(tic, k)`.

- [ ] **Step 5: Checkpoint.** Commit only with the user's explicit approval (`mbs: E1 blind search`).

---

### Task 9: E1 analysis

**Files:**
- Modify: `benchmarks/mbs_eval.py`

**Interfaces:**
- Consumes: `X.analyze(out_dir, rows, arms, out_name)` from Task 5, plus `e1.jsonl` and X1 `runs.jsonl`.
- Produces: `e1_dfull_vs_biweight.{json,md}`, `e1_dfull_vs_dnomask.{json,md}` and `e1_depth.md` in `benchmarks/results/mbs/`.

- [ ] **Step 1: Add `analyze`**

```python
# ---------------------------------------------------------------- E1 analysis
def cmd_analyze(args):
    e1 = {(r["tic"], r["k"]): r for r in _read(OUT / "e1.jsonl") if r["status"] == "ok"}
    merged = []
    for r in _x1_rows():
        e = e1.get((r["tic"], r["k"]))
        if e is None:
            continue
        m = dict(r["methods"])
        for arm in ("dfull", "dnomask"):
            x = e["methods"][arm]
            mes = x.get("mes") if x.get("status") == "ok" else None
            m[arm] = {"period": None, "t0": None, **x,
                      "mes": mes if mes is not None and np.isfinite(mes) else 0.0}
        merged.append({**r, "methods": m})
    print(f"merged {len(merged)} light curves (X1 core rows with an E1 result)")
    X.analyze(OUT, rows=merged, arms=(("dfull", "mes"), ("biweight", "sde")), out_name="e1_dfull_vs_biweight")
    X.analyze(OUT, rows=merged, arms=(("dfull", "mes"), ("dnomask", "mes")), out_name="e1_dfull_vs_dnomask")
    # success criterion 2: depth error at the recovered ephemeris vs UMI (known-ephemeris depth from E0 where available)
    head = {(r["tic"], r["k"]): r for r in _read(OUT / "headroom.jsonl") if r["status"] == "ok" and "est" in r}
    pairs = []
    for r in merged:
        if r["k"] >= X.N_INJ:
            continue
        x, p = r["methods"]["dfull"], r["inj"]
        h = head.get((r["tic"], r["k"]))
        if x.get("status") != "ok" or h is None or h["est"]["umi"]["depth"] is None:
            continue
        if abs(x["period"] - p["P"]) / p["P"] < 0.01:
            pairs.append((abs(x["depth"] / p["depth"] - 1), abs(h["est"]["umi"]["depth"] / p["depth"] - 1)))
    if pairs:
        a = np.array(pairs)
        txt = (f"# E1 depth check\n\n{len(a)} recovered injections with an E0 UMI depth.\n\n"
               f"Median |depth error|: D-full {100 * np.median(a[:, 0]):.1f} %, UMI (known ephemeris) {100 * np.median(a[:, 1]):.1f} %; "
               f"D-full better on {100 * np.mean(a[:, 0] < a[:, 1]):.0f} % of pairs.\n")
        (OUT / "e1_depth.md").write_text(txt, encoding="utf-8")
        print(txt)
```

Register the command: add `"analyze": cmd_analyze` to the dispatch dict.

- [ ] **Step 2: Run the analysis**

Run: `C:\Users\USER\Desktop\Website\trips-section\Celix\.venv\Scripts\python.exe benchmarks/mbs_eval.py analyze`
Expected: the three reports. Present to the user:
- the primary metric (D-full − TLS-biweight, both selections, with CIs) and the success verdict for criteria 1–3;
- the masking contribution (D-full − D-nomask);
- the null calibration.

- [ ] **Step 3: Checkpoint.** Commit only with the user's explicit approval (`mbs: E1 analysis`).

---

## Self-review notes

- **Spec coverage:**

  | Spec section | Plan task |
  |---|---|
  | §4.1 grid | Task 1 |
  | §4.2 single-event statistic | Task 2 |
  | §4.3 fold | Tasks 3–4 |
  | §4.4 tuning ranges | Task 6 (`GRID`) |
  | §5.1 E0 | Task 7 |
  | §5.2 E1 | Tasks 8–9 |
  | §5.3 tuning set | Task 6 (`tuning_stars`) |
  | §5.4 real planets | Deferred by the spec ("if E1 succeeds"); not in this plan |
  | §7 error handling | Status rows in Tasks 6–8; `no_events` in Task 4 |
  | §8 tests 1–6 | Tasks 1–4 |
  | Review Focus 1–5 | Tasks 1, 2 and 4 |

- **Type consistency:**
  - `single_event_stat` returns `dur_eff`, `dip`, `sigma`, `ses`, `baseline` and `m_in`, and these are used consistently in Tasks 3, 4, 6, 7 and 8.
  - `fold_at` returns `(mes, depth, n_events)` everywhere.
  - The `fold_search` keys match Task 8's row fields and Task 9's `mes` field.

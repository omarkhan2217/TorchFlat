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


def normalize_segments(flux, valid, segment_id, how="median"):
    """Divide each segment by its median (default) or mean over valid points; invalid points become NaN.

    TLS-style chi2 assumes a baseline of exactly 1 = the mean, so use how="mean" before such a search."""
    if how not in ("median", "mean"):
        raise ValueError(f"how must be 'median' or 'mean', got {how!r}")
    out = torch.full(flux.shape, float("nan"), dtype=torch.float64, device=flux.device)
    for s in torch.unique(segment_id[valid]):
        m = valid & (segment_id == s)
        x = flux[m].double()
        out[m] = x / (x.mean() if how == "mean" else x.median())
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

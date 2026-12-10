"""Batched GPU transit search that reproduces TLS' detection statistic on a regular 10-min grid.

Per star: limb-darkened matched filter at ``N_CELLS`` box lengths (white noise, sigma = std of the residual),
inverse-variance fold over TLS' own period grid and per-period duration limits, chi2(P) = N - max(MES, 0)^2,
and TLS' SDE recipe (``tls_grid.sde_spectrum``). Validated against TLS on E1 (spike 4: pROC -0.01 pp [-0.79, +0.94]).
Every star in a call shares one ``grid_time`` axis; empty cells are NaN. Results do not depend on the batch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from torchflat import search as _search
from torchflat import tls_grid

STEP = 10 / 1440
N_CELLS = (3, 5, 7, 9, 13, 19, 25, 37, 49, 73)        # box lengths 30 min .. 12.2 h
MIN_SPAN_D = 1.0


@dataclass
class SearchResult:
    sde: float = 0.0
    period: float = float("nan")
    t0: float = float("nan")
    duration: float = float("nan")
    mes: float = 0.0
    depth: float = float("nan")
    peaks: list = field(default_factory=list)          # (period, power, t0, duration), strongest first
    power: np.ndarray | None = None


def ld_template(n: int, u=(0.4, 0.2)) -> np.ndarray:
    """Quadratic limb-darkened chord profile (b = 0) sampled at n cell centres; u = (0, 0) gives a box."""
    x = np.linspace(-1, 1, n + 2)[1:-1]
    mu = np.sqrt(np.clip(1 - x ** 2, 0, 1))
    return 1 - u[0] * (1 - mu) - u[1] * (1 - mu) ** 2


def grid_residual(t: np.ndarray, y: np.ndarray, common: np.ndarray, seg: np.ndarray):
    """10-min grid of y on the ``common`` cadences keeping cells with >= 3 cadences (as TLS' binning in E1),
    minus each segment's mean. Returns ``(cell_times, residual (NaN = empty), segment_id)``."""
    gt, gf, gs = (a.numpy() for a in _search.bin_to_grid(torch.tensor(t), torch.tensor(y), torch.tensor(common),
                                                         torch.tensor(seg.astype(np.int64)), STEP))
    tv = t[common]
    cnt = np.bincount(np.floor((tv - tv.min()) / STEP).astype(int), minlength=gt.size)[:gt.size]
    r = np.where(cnt >= 3, gf, np.nan)
    for s in np.unique(gs[np.isfinite(r)]):
        m = np.isfinite(r) & (gs == s)
        r[m] -= r[m].mean()
    return gt, r, gs


def matched_filter(resid: torch.Tensor, n_cells=N_CELLS, template: str = "ld"):
    """``resid`` [B, G] (NaN = empty) -> ``(dip [B,K,G], sigma [B,K,G], n_finite [B])``.

    dip is the fitted template amplitude (positive = dip), sigma its white-noise error. A window needs at least
    half of the template's weight on finite cells."""
    r = resid.double()
    fin = torch.isfinite(r)
    nf = fin.sum(1)
    cnt = nf.clamp(min=1).double()
    r0 = torch.where(fin, r, torch.zeros_like(r))
    mean = r0.sum(1) / cnt
    sig = (torch.where(fin, (r - mean[:, None]) ** 2, torch.zeros_like(r)).sum(1) / cnt).sqrt()
    x, f = r0[:, None, :], fin.double()[:, None, :]
    B, G = r.shape
    dip = torch.full((B, len(n_cells), G), float("nan"), dtype=torch.float64, device=r.device)
    sg = torch.full_like(dip, float("nan"))
    for k, n in enumerate(n_cells):
        m = torch.tensor(ld_template(n) if template == "ld" else np.ones(n), dtype=torch.float64, device=r.device)
        num = F.conv1d(x, m.view(1, 1, -1), padding=n // 2)[:, 0]
        den = F.conv1d(f, (m ** 2).view(1, 1, -1), padding=n // 2)[:, 0]
        ok = fin & (den >= 0.5 * (m ** 2).sum())
        dip[:, k] = torch.where(ok, -num / den.clamp(min=1e-300), torch.full_like(num, float("nan")))
        sg[:, k] = torch.where(ok, sig[:, None] / den.clamp(min=1e-300).sqrt(), torch.full_like(num, float("nan")))
    return dip, sg, nf


def fold_power(dip, sigma, step, periods, frac_lo, frac_hi, durations, span, min_events=2, budget=20_000_000):
    """Max MES per trial period over phases (one per grid cell) and durations allowed by TLS' limits.

    ``periods`` [B, P] (rows padded by repeating the last value), ``frac_lo/hi`` [B], ``durations`` [K] in days.
    Returns ``(power [B,P], best_k [B,P], best_phase_cell [B,P])`` (tensors)."""
    B, K, G = dip.shape
    dev = dip.device
    ok = torch.isfinite(dip) & torch.isfinite(sigma) & (sigma > 0)
    z = torch.zeros(B, K, 1, dtype=torch.float64, device=dev)
    ss = torch.where(ok, sigma, torch.ones_like(sigma))
    S = torch.cat([torch.cat([torch.where(ok, dip / ss ** 2, torch.zeros_like(dip)), z], 2),
                   torch.cat([torch.where(ok, 1 / ss ** 2, torch.zeros_like(dip)), z], 2),
                   torch.cat([ok.double(), z], 2)], 1)                               # [B, 3K, G+1]; col G = sentinel
    ninf = torch.tensor(float("-inf"), dtype=torch.float64, device=dev)
    Pn = periods.shape[1]
    power = torch.full((B, Pn), float("-inf"), dtype=torch.float64, device=dev)
    bk = torch.zeros((B, Pn), dtype=torch.long, device=dev)
    bi = torch.zeros_like(bk)
    c0, C = 0, 64
    while c0 < Pn:
        while True:
            P = periods[:, c0:c0 + C]
            n_ph = torch.ceil(P / step).long()
            I = int(n_ph.max())
            E = int(math.floor(span / float(P.min()))) + 2
            C2 = max(1, min(C, budget // (B * 3 * K * I * E)))
            if C2 == C or C == 1:
                break
            C = C2
        Cc = P.shape[1]
        i = torch.arange(I, device=dev)
        n = torch.arange(E, dtype=torch.float64, device=dev)
        idx = i.view(1, 1, -1, 1) + torch.round(n.view(1, 1, 1, -1) * P.view(B, Cc, 1, 1) / step).long()
        idx = torch.where(idx < G, idx, torch.full_like(idx, G)).reshape(B, 1, -1).expand(B, 3 * K, -1)
        g = S.gather(2, idx).reshape(B, 3 * K, Cc, I, E).sum(-1)                      # [B, 3K, Cc, I]
        sa, sb, cnt = g[:, :K], g[:, K:2 * K], g[:, 2 * K:]
        mes = torch.where((cnt >= min_events) & (sb > 0), sa / sb.clamp(min=1e-300).sqrt(), ninf)
        mes = torch.where(i.view(1, 1, 1, -1) < n_ph.view(B, 1, Cc, 1), mes, ninf)
        fr = durations.view(1, K, 1) / P.view(B, 1, Cc)
        allowed = (fr >= frac_lo.view(B, 1, 1)) & (fr <= frac_hi.view(B, 1, 1))
        mes = torch.where(allowed.unsqueeze(-1), mes, ninf)
        mk, ai = mes.max(dim=3)                                                       # [B, K, Cc]
        m, ak = mk.max(dim=1)                                                         # [B, Cc]
        power[:, c0:c0 + Cc] = m
        bk[:, c0:c0 + Cc] = ak
        bi[:, c0:c0 + Cc] = ai.gather(1, ak.unsqueeze(1)).squeeze(1)
        c0 += Cc
    return power, bk, bi


def _depth_at(dip_k: np.ndarray, sig_k: np.ndarray, i0: int, period: float, step: float) -> float:
    n_ev = int(math.floor(len(dip_k) * step / period)) + 2
    idx = i0 + np.round(np.arange(n_ev) * period / step).astype(int)
    idx = idx[idx < len(dip_k)]
    d, s = dip_k[idx], sig_k[idx]
    ok = np.isfinite(d) & np.isfinite(s) & (s > 0)
    return float(np.sum(d[ok] / s[ok] ** 2) / np.sum(1 / s[ok] ** 2)) if ok.any() else float("nan")


def gpu_tls_search(grid_time, resid, period_max, template: str = "ld", n_peaks: int = 5, period_min: float = 0.5,
                   keep_power: bool = False, step: float = STEP) -> list[SearchResult]:
    """TLS-equivalent search of every row of ``resid`` [B, G] on the shared ``grid_time`` [G].

    ``period_max``: float or [B]. Stars with fewer than ``max(N_CELLS)`` finite cells or a span under 1 d get an
    empty ``SearchResult`` (sde = 0, period = NaN) and never affect other stars."""
    B, G = resid.shape
    dev = resid.device
    gt = grid_time.double().cpu().numpy()
    fin = torch.isfinite(resid).cpu().numpy()
    n_fin = fin.sum(1)
    pmax = np.broadcast_to(np.asarray(period_max.cpu() if torch.is_tensor(period_max) else period_max, float), (B,))
    out = [SearchResult() for _ in range(B)]
    act, grids, lims, spans = [], [], [], []
    for b in range(B):
        if n_fin[b] < max(N_CELLS):
            continue
        ii = np.nonzero(fin[b])[0]
        span = gt[ii[-1]] - gt[ii[0]]
        if span < MIN_SPAN_D:
            continue
        p = tls_grid.period_grid(span, period_min, float(pmax[b]))
        act.append(b)
        grids.append(p)
        lims.append(tls_grid.duration_fraction_limits(p))
        spans.append(span)
    if not act:
        return out
    Pn = max(len(p) for p in grids)
    periods = torch.tensor(np.stack([np.concatenate([p, np.full(Pn - len(p), p[-1])]) for p in grids]), device=dev)
    dip, sg, nf = matched_filter(resid[act], template=template)
    durations = torch.tensor([n * step for n in N_CELLS], dtype=torch.float64, device=dev)
    lo = torch.tensor([l[0] for l in lims], dtype=torch.float64, device=dev)
    hi = torch.tensor([l[1] for l in lims], dtype=torch.float64, device=dev)
    power, bk, bi = fold_power(dip, sg, step, periods, lo, hi, durations, float(gt[-1] - gt[0]))
    power, bk, bi, nf = power.cpu().numpy(), bk.cpu().numpy(), bi.cpu().numpy(), nf.cpu().numpy()
    for a, b in enumerate(act):
        n_p = len(grids[a])
        pw = power[a, :n_p]
        mes = np.where(np.isfinite(pw), np.maximum(pw, 0.0), 0.0)
        try:
            spec, sde = tls_grid.sde_spectrum(nf[a] - mes ** 2, 3)
        except Exception:
            continue
        if not np.isfinite(sde):
            continue
        j = int(np.argmax(spec))
        k, i0, P = int(bk[a, j]), int(bi[a, j]), float(grids[a][j])
        is_peak = np.zeros(n_p, bool)
        is_peak[1:-1] = (spec[1:-1] > spec[:-2]) & (spec[1:-1] >= spec[2:])
        top = np.nonzero(is_peak)[0][np.argsort(spec[is_peak])[::-1][:n_peaks]]
        r = out[b]
        r.sde, r.period, r.mes = float(sde), P, float(mes[j])
        r.t0, r.duration = float(gt[0] + i0 * step), float(N_CELLS[k] * step)
        r.depth = _depth_at(dip[a, k].cpu().numpy(), sg[a, k].cpu().numpy(), i0, P, step)
        r.peaks = [(float(grids[a][q]), float(spec[q]), float(gt[0] + bi[a, q] * step), float(N_CELLS[bk[a, q]] * step))
                   for q in top]
        r.power = spec if keep_power else None
    return out

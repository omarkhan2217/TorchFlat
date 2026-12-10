"""Batched GPU sliding-window biweight that reproduces ``wotan.flatten(method="biweight")``.

Matches wotan's rules exactly (wotan 1.x, ``slider.running_segment`` / ``location_estimates.location_iter``):
  * a window is half-open in time, ``[t - w/2, t + w/2)``, over the valid points of the same segment;
  * wotan's slice quirk: the last valid point of every segment never enters a window;
  * location: Newton iteration from the median with scale ``MAD = median|x - median|`` (no 1.4826 factor),
    weights ``(1 - (d / (c * MAD))^2)^2`` inside ``|d| < c * MAD``, stopped when the step is <= ``FTOL`` (absolute);
  * ``MAD == 0`` returns the median; a trend of exactly 0 becomes NaN.
Unlike ``umi_detrend`` the window is counted in *time*, so gaps and invalid cadences shorten it as in wotan.
Speed (2026-10-20, RX 9060 XT, 24 real sector-1 stars, float64): 127 ms/star batched vs wotan 557 ms/star (4.4x).
Rows of ``time`` must be non-decreasing (padding: repeat the last time, with ``valid = False``).
"""
from __future__ import annotations

import torch

FTOL = 1e-6          # wotan.constants.FTOL, an absolute tolerance on the flux scale


def _median_of_finite(x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Median over the last dim where entries that do not count are +inf; ``n`` = number that count."""
    s = torch.sort(x, dim=-1).values
    lo = ((n - 1) // 2).clamp(min=0).unsqueeze(-1)
    hi = (n // 2).clamp(min=0).unsqueeze(-1)
    m = 0.5 * (s.gather(-1, lo) + s.gather(-1, hi)).squeeze(-1)
    return torch.where(n > 0, m, torch.full_like(m, float("nan")))


def _last_valid_of_segment(valid: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
    """[B, L] bool: True at the last valid cadence of each segment."""
    B, L = valid.shape
    pos = torch.arange(L, device=valid.device).expand(B, L)
    key = torch.where(valid, pos, torch.full_like(pos, L))
    suffix_min = torch.flip(torch.cummin(torch.flip(key, [1]), 1).values, [1])
    nxt = torch.cat([suffix_min[:, 1:], torch.full((B, 1), L, device=valid.device, dtype=pos.dtype)], 1)
    nxt_seg = seg.gather(1, nxt.clamp(max=L - 1))
    return valid & ((nxt >= L) | (nxt_seg != seg))


def biweight_detrend(
    flux: torch.Tensor,
    time: torch.Tensor,
    valid_mask: torch.Tensor,
    segment_id: torch.Tensor,
    window_length_days: float = 0.5,
    cval: float = 5.0,
    max_iter: int = 100,
    dtype: torch.dtype = torch.float64,
    max_elems: int = 12_000_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(detrended, trend)``, both ``[B, L]``; NaN at invalid cadences and where the trend is undefined."""
    B, L = flux.shape
    dev = flux.device
    flux = flux.to(dtype)
    tm = time.to(torch.float64)
    half = window_length_days / 2
    lo = torch.searchsorted(tm.contiguous(), (tm - half).contiguous(), right=False)
    hi = torch.searchsorted(tm.contiguous(), (tm + half).contiguous(), right=False)
    last = _last_valid_of_segment(valid_mask, segment_id)
    count_ok = valid_mask & ~last                                  # points allowed inside windows
    wmax = max(1, int((hi - lo).max().item()))
    ar = torch.arange(wmax, device=dev)
    inf = torch.tensor(float("inf"), dtype=dtype, device=dev)
    trend = torch.full((B, L), float("nan"), dtype=dtype, device=dev)
    step = max(1, max_elems // max(1, B * wmax))
    for c0 in range(0, L, step):
        sl = slice(c0, min(L, c0 + step))
        idx = lo[:, sl].unsqueeze(-1) + ar                          # [B, S, W]
        inb = idx < hi[:, sl].unsqueeze(-1)
        idc = idx.clamp(max=L - 1).reshape(B, -1)
        ok = (inb & count_ok.gather(1, idc).reshape(inb.shape)
              & (segment_id.gather(1, idc).reshape(inb.shape) == segment_id[:, sl].unsqueeze(-1)))
        vals = torch.where(ok, flux.gather(1, idc).reshape(inb.shape), inf)
        n = ok.sum(-1)
        med = _median_of_finite(vals, n)
        mad = _median_of_finite(torch.where(ok, (vals - med.unsqueeze(-1)).abs(), inf), n)
        center = med.clone()
        active = (mad > 0) & (n > 0)
        cmad = 1.0 / (cval * mad)
        for _ in range(max_iter):
            if not bool(active.any()):
                break
            d = torch.where(ok, vals - center.unsqueeze(-1), torch.zeros_like(vals))
            dm = d * cmad.unsqueeze(-1)
            w = torch.where(ok & (dm.abs() < 1), (1 - dm ** 2) ** 2, torch.zeros_like(vals))
            delta = (d * w).sum(-1) / w.sum(-1)
            center = torch.where(active, center + delta, center)
            active = active & (delta.abs() > FTOL)
        trend[:, sl] = center
    trend = torch.where(valid_mask & (trend != 0), trend, torch.full_like(trend, float("nan")))
    det = flux / trend
    return det, trend

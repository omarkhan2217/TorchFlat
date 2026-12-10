"""UMI weight-function variants for the detection/depth trade-off probe (the "C probe").

This is a copy of the CPU (fallback) path of torchflat.umi.umi_detrend. Only the asymmetric
weight is made a parameter:

    u_eff = u                           for u >= -u0
    u_eff = -u0 + alpha * (u + u0)      for u <  -u0

u0 = 0 reproduces UMI exactly (alpha applies to every negative residual), and alpha = 1 is the
symmetric bisquare with UMI's upper-RMS scale. torchflat/umi.py and the GPU kernel are not
modified. ponytail: this is a probe copy, not a second implementation; fold the winning variant
into umi.py only if the probe justifies it.
"""
from __future__ import annotations

import numpy as np
import torch

from torchflat._utils import MIN_SEGMENT_LENGTH, masked_median


def u_eff(u, alpha, u0):
    """Effective bisquare argument: symmetric for u >= -u0, slope alpha below -u0 (continuous)."""
    if u0 == 0.0:
        return torch.where(u < 0, u * alpha, u)          # identical expression to torchflat.umi
    return torch.where(u < -u0, -u0 + alpha * (u + u0), u)


def umi_variant_detrend(flux, time, valid_mask, segment_id, window_length_days=0.5, n_iter=5,
                        cval=5.0, min_segment_points=MIN_SEGMENT_LENGTH, dtype=torch.float32,
                        asymmetry=2.0, u0=0.0):
    """torchflat.umi.umi_detrend (CPU fallback path) with the weight function of u_eff()."""
    B, L = flux.shape
    device = flux.device
    dt = time[:, 1:] - time[:, :-1]
    dt_valid = valid_mask[:, 1:] & valid_mask[:, :-1]
    median_cadence = masked_median(dt, dt_valid)
    win_samples = (window_length_days / median_cadence.clamp(min=1e-10)).round().long()
    W = int(win_samples.median().item())
    W = max(W, 3)
    W = W | 1
    if min_segment_points > W // 2:
        min_segment_points = max(W // 3, 5)
    if L < W:
        nan_tensor = torch.full((B, L), float("nan"), dtype=flux.dtype, device=device)
        return nan_tensor, nan_tensor.clone()
    N_pos = L - W + 1

    flux_compute = flux.to(dtype)
    flux_windows = flux_compute.unfold(dimension=1, size=W, step=1).contiguous()
    valid_windows = valid_mask.unfold(dimension=1, size=W, step=1).contiguous()
    seg_windows = segment_id.unfold(dimension=1, size=W, step=1).contiguous()
    center_seg = seg_windows[:, :, W // 2: W // 2 + 1]
    window_valid = valid_windows & (seg_windows == center_seg)
    valid_f = window_valid.to(dtype)
    n_valid = valid_f.sum(dim=-1).clamp(min=1)
    working = flux_windows.clone()
    working[~window_valid] = float("inf")
    n_valid_long = n_valid.long()
    sorted_vals = torch.sort(working, dim=-1).values
    mid_lo = ((n_valid_long - 1) // 2).clamp(min=0)
    mid_hi = (n_valid_long // 2).clamp(min=0)
    val_lo = sorted_vals.gather(-1, mid_lo.unsqueeze(-1)).squeeze(-1)
    val_hi = sorted_vals.gather(-1, mid_hi.unsqueeze(-1)).squeeze(-1)
    location = (val_lo + val_hi) / 2.0

    residuals = flux_windows - location.unsqueeze(-1)
    above_f = ((residuals > 0) & window_valid).to(dtype)
    n_above = above_f.sum(dim=-1).clamp(min=1)
    upper_sq = ((residuals ** 2) * above_f).sum(dim=-1)
    upper_rms = (upper_sq / n_above).sqrt()
    scale = upper_rms * 0.6745
    safe_scale = (cval * scale.clamp(min=1e-10)).unsqueeze(-1)

    for _ in range(n_iter):
        u = (flux_windows - location.unsqueeze(-1)) / safe_scale
        u_abs = u_eff(u, asymmetry, u0).abs()
        weights = ((1.0 - u_abs ** 2) ** 2) * (u_abs < 1.0).to(dtype) * valid_f
        w_sum = weights.sum(dim=-1).clamp(min=1e-10)
        location = (flux_windows * weights).sum(dim=-1) / w_sum

    trend = torch.full((B, L), float("nan"), dtype=dtype, device=device)
    offset = W // 2
    trend[:, offset: offset + N_pos] = location
    insufficient = window_valid.sum(dim=-1) < min_segment_points
    trend[:, offset: offset + N_pos] = torch.where(
        insufficient, torch.tensor(float("nan"), dtype=dtype, device=device), trend[:, offset: offset + N_pos])
    trend_out = trend.to(flux.dtype)
    detrended = torch.where((trend_out > 0) & valid_mask & torch.isfinite(trend_out), flux / trend_out,
                            torch.tensor(float("nan"), dtype=flux.dtype, device=device))
    return detrended, trend_out


def detrend(t, f, valid, seg, alpha, u0):
    """numpy convenience wrapper matching x1_detection.detrend_umi (invalid flux filled with the median)."""
    torch.set_num_threads(1)
    fill = np.where(valid, f, np.median(f[valid]))
    det, _ = umi_variant_detrend(torch.tensor(fill[None], dtype=torch.float32),
                                 torch.tensor(t[None], dtype=torch.float64),
                                 torch.tensor(valid[None]), torch.tensor(seg[None]),
                                 asymmetry=alpha, u0=u0)
    return det[0].numpy().astype(np.float64)

"""Per-star noise profile and gated sinusoid prewhitening of short-period stellar variability (pipeline stage 4).

Spike 3b (sector 1, post hoc): removing up to 5 significant sinusoids at P = 0.1-1.5 d before TLS gave +8.8 pp pROC on
red-noise stars but -1.5 pp on quiet ones, so it is applied only to stars whose ``beta3h`` is at least ``BETA_GATE``.
The Lomb-Scargle power (floating mean, 'standard' normalisation) and Baluev (2008) false-alarm probability reproduce
astropy's; the batched periodogram follows the idea of ``hierarchical._batched_lomb_scargle_peak`` (h-umi branch).
"""
from __future__ import annotations

import math

import numpy as np
import torch

BETA_GATE = 1.2


def _mad(x: np.ndarray) -> float:
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def noise_profile(grid_time, resid: torch.Tensor) -> dict:
    """Per star ``sigma`` (robust, 1.4826 MAD of the finite cells) and ``beta3h``: the MAD of means of consecutive
    18 finite cells divided by its white-noise expectation ``sigma / sqrt(18)`` (NaN with fewer than 11 blocks)."""
    r = resid.double().cpu().numpy()
    B = r.shape[0]
    sig, beta = np.full(B, np.nan), np.full(B, np.nan)
    for b in range(B):
        x = r[b][np.isfinite(r[b])]
        if x.size < 18 * 11:
            continue
        sig[b] = _mad(x)
        nb = x.size // 18
        means = x[: nb * 18].reshape(nb, 18).mean(1)
        beta[b] = _mad(means) / (sig[b] / math.sqrt(18)) if sig[b] > 0 else np.nan
    dev = resid.device
    return {"sigma": torch.tensor(sig, device=dev), "beta3h": torch.tensor(beta, device=dev)}


def frequency_grid(grid_time, pmin: float, pmax: float, samples_per_peak: int = 10) -> np.ndarray:
    g = np.asarray(grid_time, float)
    df = 1.0 / (samples_per_peak * (g[-1] - g[0]))
    return np.arange(1.0 / pmax, 1.0 / pmin + df / 2, df)


def lomb_scargle(grid_time: torch.Tensor, resid: torch.Tensor, freqs: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Standard-normalised floating-mean Lomb-Scargle power ``[B, F]`` of every row over the finite cells."""
    T = grid_time.double()
    y = resid.double()
    fin = torch.isfinite(y)
    W = fin.double()
    N = W.sum(1).clamp(min=1)
    mean = torch.where(fin, y, torch.zeros_like(y)).sum(1) / N
    yc = torch.where(fin, y - mean[:, None], torch.zeros_like(y))
    yy = (yc ** 2).sum(1) / N
    out = []
    for c0 in range(0, len(freqs), chunk):
        arg = 2 * math.pi * freqs[c0:c0 + chunk, None].double() * T[None, :]
        c, s = torch.cos(arg), torch.sin(arg)
        cb, sb = (c @ W.T) / N, (s @ W.T) / N                               # [Fc, B]
        cc = ((c * c) @ W.T) / N - cb ** 2
        ss = ((s * s) @ W.T) / N - sb ** 2
        cs = ((c * s) @ W.T) / N - cb * sb
        yc_ = (c @ yc.T) / N
        ys_ = (s @ yc.T) / N
        p = (yc_ ** 2 * ss + ys_ ** 2 * cc - 2 * yc_ * ys_ * cs) / (yy * (cc * ss - cs ** 2))
        out.append(p.T)
    return torch.cat(out, 1)


def baluev_fap(power: float, n: int, time_var: float, fmax: float) -> float:
    """Baluev (2008) false-alarm probability of the highest peak, 'standard' normalisation (as astropy)."""
    nh, nk = n - 1, n - 3
    gamma = math.sqrt(2 / nh) * math.exp(math.lgamma(nh / 2) - math.lgamma((nh - 1) / 2))
    w = fmax * math.sqrt(4 * math.pi * time_var)
    z = float(power)
    tau = gamma * w * (1 - z) ** (0.5 * (nk - 1)) * math.sqrt(0.5 * nh * z)
    fap_single = (1 - z) ** (0.5 * nk)
    return float(-math.expm1(-tau) + fap_single * math.exp(-tau))


def prewhiten(grid_time, resid: torch.Tensor, gate: torch.Tensor, max_sin: int = 5, pmin: float = 0.1,
              pmax: float = 1.5, fap: float = 1e-3, samples_per_peak: int = 10):
    """Remove up to ``max_sin`` significant sinusoids (LS false-alarm probability < ``fap``) from the gated rows.

    Each sinusoid is fitted (sin and cos terms, least squares) on all finite cells of the star at the strongest
    peak and subtracted; ungated stars are returned untouched. Returns ``(resid_pw [B, G], removed)`` where
    ``removed[b]`` lists ``(period, amplitude)``."""
    T = grid_time.double()
    out = resid.double().clone()
    B = out.shape[0]
    removed: list[list] = [[] for _ in range(B)]
    freqs = frequency_grid(T.cpu().numpy(), pmin, pmax, samples_per_peak)
    F = torch.tensor(freqs, device=out.device)
    fmax = 1.0 / pmin
    active = [b for b in range(B) if bool(gate[b])]
    for _ in range(max_sin):
        if not active:
            break
        power = lomb_scargle(T, out[active], F)
        keep = []
        for a, b in enumerate(active):
            fin = torch.isfinite(out[b])
            n = int(fin.sum())
            if n < 20:
                continue
            j = int(torch.argmax(torch.nan_to_num(power[a], nan=-1.0)))
            tt = T[fin]
            if baluev_fap(float(power[a, j]), n, float(tt.var(unbiased=False)), fmax) >= fap:
                continue
            w = 2 * math.pi * float(F[j])
            sn, cs = torch.sin(w * tt), torch.cos(w * tt)
            yv = out[b, fin]
            a11, a22, a12 = (sn * sn).sum(), (cs * cs).sum(), (sn * cs).sum()
            r1, r2 = (sn * yv).sum(), (cs * yv).sum()
            det = a11 * a22 - a12 ** 2                           # closed-form 2x2 least squares (no MAGMA on ROCm)
            c1, c2 = (a22 * r1 - a12 * r2) / det, (a11 * r2 - a12 * r1) / det
            out[b, fin] = yv - (c1 * sn + c2 * cs)
            removed[b].append((1.0 / float(F[j]), float(torch.hypot(c1, c2))))
            keep.append(b)
        active = keep
    return out.to(resid.dtype), removed

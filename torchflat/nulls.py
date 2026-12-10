"""Per-star false-alarm calibration (pipeline stage 8).

A candidate's SDE is compared with the SDE distribution of searches on transit-free surrogates of the *same star's*
residual, so a variable star's own false-alarm tail sets its threshold. The surrogate recipe:
  1. cells in ``mask`` (the star's candidate transits) become NaN;
  2. upward 5-sigma outliers (flares) and the next cell become NaN;
  3. the series is inverted (remaining dips become bumps, which a dip search ignores);
  4. the finite values of every segment are cyclically shifted by an independent random offset (destroys
     periodicity; keeps the gap and coverage pattern and the noise level).
"""
from __future__ import annotations

import numpy as np
import torch

from torchflat import gpu_search as GS


def surrogates(resid: np.ndarray, seg: np.ndarray, mask: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` surrogate residual series ``[n, G]`` (see module docstring)."""
    base = np.array(resid, float)
    base[mask] = np.nan
    fin = np.isfinite(base)
    if fin.sum() > 10:
        med = np.median(base[fin])
        sig = 1.4826 * np.median(np.abs(base[fin] - med))
        hot = np.zeros(base.size, bool)
        hot[fin] = base[fin] > med + 5 * sig
        hot[1:] |= hot[:-1].copy()
        base[hot] = np.nan
    base = -base
    out = np.full((n, base.size), np.nan)
    for s in np.unique(seg[np.isfinite(base)]):
        idx = np.nonzero(np.isfinite(base) & (seg == s))[0]
        vals = base[idx]
        for i in range(n):
            out[i, idx] = np.roll(vals, int(rng.integers(0, len(vals))))
    return out


def null_sdes(grid_time, resid, seg, mask, n: int = 200, seed: int = 0, period_max: float | None = None,
              device: str | torch.device | None = None, batch: int = 50) -> np.ndarray:
    """SDEs of ``n`` TLS-equivalent searches on the star's surrogates."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    s = surrogates(np.asarray(resid, float), np.asarray(seg), np.asarray(mask, bool), n, rng)
    fin = np.isfinite(np.asarray(resid, float))
    gt = np.asarray(grid_time, float)
    pm = period_max if period_max is not None else (gt[fin].max() - gt[fin].min()) / 2
    T = torch.tensor(gt, device=dev)
    sde = []
    for c0 in range(0, n, batch):
        res = GS.gpu_tls_search(T, torch.tensor(s[c0:c0 + batch], device=dev), pm)
        sde += [r.sde for r in res]
    return np.array(sde)


def pvalue(sde_obs: float, sde_null: np.ndarray, tail_fraction: float = 0.2, floor: float = 1e-6) -> float:
    """Empirical ``(1 + #{null >= obs}) / (n + 1)``. Beyond the null maximum, a generalized Pareto fit to the top
    ``tail_fraction`` of the nulls extrapolates (floored at ``floor``)."""
    null = np.asarray(sde_null, float)
    null = null[np.isfinite(null)]
    n = len(null)
    emp = (1 + np.sum(null >= sde_obs)) / (n + 1)
    if sde_obs <= null.max() or n < 20:
        return float(emp)
    from scipy.stats import genpareto
    u = np.quantile(null, 1 - tail_fraction)
    exc = null[null > u] - u
    if len(exc) < 8:
        return float(emp)
    try:
        c, _, scale = genpareto.fit(exc, floc=0)
        p = (len(exc) / n) * genpareto.sf(sde_obs - u, c, loc=0, scale=scale)
    except Exception:
        return float(emp)
    return float(min(emp, max(p, floor))) if np.isfinite(p) else float(emp)

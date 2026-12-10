"""Candidate vetting statistics on the regular 10-min residual grid (pipeline stage 9a).

Veto rules use the published thresholds, untuned (spike 2, sector 1, post hoc: +4.6 pp pROC, 2 true detections lost):
  * model-shift uniqueness MS1 > 1, MS2 > 2, MS3 > 4 (Coughlin 2017; Robovetter DR25, Thompson+ 2018 eq. A4-A8)
  * QLP sine test: sinusoid at P/2, P or 2P with amplitude significance > 15 (Kunimoto+ 2022)
Odd/even depth difference (> 3 sigma) and duration plausibility (> 1.5 x the maximum T14 for the TIC star) are
computed and flagged but are NOT part of ``vetoed`` until they are shown to respect ruling R2 (<= 1 % of true detections).
Port of ``.superpowers/sdd/detection-research/lit/vet_probe.py`` (``vet``) and ``veto/vetostats.py`` (``t14max``);
phase windows use cumulative sums over phase-sorted data instead of a per-position loop. NumPy: candidates are few.
"""
from __future__ import annotations

import numpy as np
from scipy.special import erfcinv

N_SEARCH = 7847            # number of searches used in the Robovetter FA1 normalisation (E1 core: 4800 + 3047)
G_CGS, RSUN_CM, MSUN_G = 6.674e-8, 6.957e10, 1.989e33
STEP = 10 / 1440


def _mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def t14_max(period, depth, radius_rsun, logg):
    """Maximum central-transit duration (days) for the TIC star, as in ``vetostats.t14max``."""
    R = radius_rsun * RSUN_CM
    M = float(np.clip(10 ** logg * R ** 2 / G_CGS / MSUN_G, 0.1, 2.5)) * MSUN_G
    a_rs = (G_CGS * M * (period * 86400) ** 2 / (4 * np.pi ** 2)) ** (1 / 3) / R
    k = np.sqrt(max(0.0, depth))
    return period / np.pi * np.arcsin(min(1.0, (1 + k) / a_rs))


def _window_stats(ph, x, centres, q):
    """Mean of x and its count in |wrapped(ph - c)| < q/2 for every centre (ph in [-0.5, 0.5))."""
    o = np.argsort(ph)
    ph_s, x_s = ph[o], x[o]
    ph3 = np.concatenate([ph_s - 1, ph_s, ph_s + 1])
    cs = np.concatenate([[0.0], np.cumsum(np.concatenate([x_s, x_s, x_s]))])
    lo = np.searchsorted(ph3, centres - q / 2, side="right")
    hi = np.searchsorted(ph3, centres + q / 2, side="left")
    n = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n >= 2, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)
    return mean, n


def _vet_one(t, x, P, t0, D, depth, radius, logg, n_search):
    out = {"ok": False, "MS1": np.nan, "MS2": np.nan, "MS3": np.nan, "sine_sig": np.nan, "oddeven_sigma": np.nan,
           "dur_ratio": np.nan, "ms": False, "sine": False, "oddeven": False, "dur": False}
    if radius is not None and logg is not None and np.isfinite(depth):
        tm = t14_max(P, depth, radius, logg)
        out["dur_ratio"] = float(D / tm) if tm > 0 else np.nan
        out["dur"] = bool(out["dur_ratio"] > 1.5)
    ph = ((t - t0) / P + 0.5) % 1.0 - 0.5
    q = D / P
    intr = np.abs(ph) < q / 2
    if (~intr).sum() <= 20:
        return out
    sw = _mad(x[~intr])
    ok = x > -5 * sw                                    # drop brightening spikes (flares) only
    t, x, ph, intr = t[ok], x[ok], ph[ok], intr[ok]
    centres = np.arange(-0.5, 0.5, q / 4)
    dep, n = _window_stats(ph, x, centres, q)
    sig = dep / (sw / np.sqrt(np.maximum(n, 1)))
    dist = lambda c0: np.abs(((centres - c0) + 0.5) % 1.0 - 0.5)  # noqa: E731
    near_p = dist(0.0) < q / 2
    pri = np.nanmax(sig[near_p]) if near_p.any() and not np.all(np.isnan(sig[near_p])) else np.nan
    excl = dist(0.0) < 1.5 * q
    s2 = np.where(excl, np.nan, sig)
    if np.all(np.isnan(s2)):
        return out
    i_sec = int(np.nanargmax(s2))
    sec = s2[i_sec]
    s3 = np.where(excl | (dist(centres[i_sec]) < 1.5 * q), np.nan, sig)
    ter = np.nanmax(s3) if not np.all(np.isnan(s3)) else np.nan
    pos = -np.nanmin(s2)
    keep = ~(excl | (dist(centres[i_sec]) < 1.5 * q))
    idx = np.where(keep & np.isfinite(sig))[0][::4]
    fred = float(np.std(sig[idx])) if len(idx) > 5 else np.nan
    fred = max(fred, 1.0) if np.isfinite(fred) else 1.0
    fa1 = np.sqrt(2) * erfcinv(q / n_search)
    fa2 = np.sqrt(2) * erfcinv(q)
    out.update(ok=True, MS1=float(fa1 - pri / fred), MS2=float(fa2 - (pri - ter)), MS3=float(fa2 - (pri - pos)))
    out["ms"] = bool(out["MS1"] > 1 or out["MS2"] > 2 or out["MS3"] > 4)
    best = 0.0
    for Pk in (P / 2, P, 2 * P):
        A = np.column_stack([np.sin(2 * np.pi * t / Pk), np.cos(2 * np.pi * t / Pk), np.ones_like(t)])
        coef, *_ = np.linalg.lstsq(A, x, rcond=None)
        res = x - A @ coef
        cov = np.linalg.inv(A.T @ A) * np.var(res, ddof=3)
        amp = np.hypot(coef[0], coef[1])
        s_amp = np.sqrt(coef[0] ** 2 * cov[0, 0] + coef[1] ** 2 * cov[1, 1] + 2 * coef[0] * coef[1] * cov[0, 1]) / max(amp, 1e-30)
        best = max(best, amp / s_amp)
    out["sine_sig"] = float(best)
    out["sine"] = bool(best > 15)
    # odd/even: weighted mean depth of events with the same parity
    ep = np.round((t - t0) / P).astype(int)
    exp_n = q * P / STEP
    ev = []
    for e in np.unique(ep[intr]):
        m = intr & (ep == e)
        if m.sum() >= 0.5 * exp_n:
            ev.append((e, m.sum(), x[m].mean()))
    if ev:
        e_, n_, d_ = (np.array(a, float) for a in zip(*ev))
        err = sw * fred / np.sqrt(n_)
        par = (e_.astype(int) % 2 == 0)
        if par.any() and (~par).any():
            w = 1 / err ** 2
            dm = [np.sum(w[s] * d_[s]) / np.sum(w[s]) for s in (par, ~par)]
            em = [1 / np.sqrt(np.sum(w[s])) for s in (par, ~par)]
            out["oddeven_sigma"] = float(abs(dm[0] - dm[1]) / np.hypot(*em))
            out["oddeven"] = bool(out["oddeven_sigma"] > 3)
    return out


def vet(grid_time, resid, cands, star_radius=None, star_logg=None, n_search: int = N_SEARCH):
    """``resid`` [B, G] (mean-subtracted; positive flux dips are negative) and ``cands[b]`` = list of
    ``{"period", "t0", "duration", "depth"}`` -> same-shaped list of statistic/flag dicts."""
    t = np.asarray(grid_time.cpu() if hasattr(grid_time, "cpu") else grid_time, float)
    r = np.asarray(resid.cpu() if hasattr(resid, "cpu") else resid, float)
    out = []
    for b, cs in enumerate(cands):
        fin = np.isfinite(r[b])
        tb, xb = t[fin], -r[b][fin]
        rad = star_radius[b] if hasattr(star_radius, "__len__") else star_radius
        lg = star_logg[b] if hasattr(star_logg, "__len__") else star_logg
        out.append([_vet_one(tb, xb, c["period"], c["t0"], c["duration"], c.get("depth", np.nan), rad, lg, n_search)
                    for c in cs])
    return out


def vetoed(d: dict) -> bool:
    """The veto used by the pipeline: model-shift or sine (odd/even and duration are reported only)."""
    return bool(d["ok"] and (d["ms"] or d["sine"]))

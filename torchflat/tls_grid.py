"""Period grid, duration limits and SDE recipe of Transit Least Squares 1.32, ported without the numba/TLS dependency.

Source: transitleastsquares (Hippke & Heller 2019, A&A 623, A39), MIT licence: ``grid.period_grid``,
``grid.duration_grid``, ``grid.T14``, ``stats.spectra`` and ``helpers.running_median``.
Tests compare every function against the installed TLS.
"""
from __future__ import annotations

import numpy as np

G = 6.673e-11              # tls_constants
R_SUN = 695508000
R_JUP = 69911000
M_SUN = 1.989e30
SECONDS_PER_DAY = 86400
R_STAR_MIN, R_STAR_MAX, M_STAR_MIN, M_STAR_MAX = 0.13, 3.5, 0.1, 1.0
DURATION_GRID_STEP = 1.1
FRACTIONAL_TRANSIT_DURATION_MAX = 0.12
MINIMUM_PERIOD_GRID_SIZE = 100
SDE_MEDIAN_KERNEL_SIZE = 30


def period_grid(time_span: float, period_min: float, period_max: float, R_star: float = 1.0, M_star: float = 1.0,
                oversampling_factor: float = 3, n_transits_min: int = 2) -> np.ndarray:
    """Ofir (2014) optimal period sampling, as in TLS. Ascending, in days. Like TLS, a selection with fewer than
    100 periods falls back to the default (R = M = 1, no period cut) grid for max(time_span, 5 d)."""
    R = R_star * R_SUN
    M = M_star * M_SUN
    span_s = time_span * SECONDS_PER_DAY
    f_min = n_transits_min / span_s
    f_max = 1.0 / (2 * np.pi) * np.sqrt(G * M / (3 * R) ** 3)
    A = ((2 * np.pi) ** (2.0 / 3) / np.pi * R / (G * M) ** (1.0 / 3) / (span_s * oversampling_factor))
    C = f_min ** (1.0 / 3) - A / 3.0
    n_opt = (f_max ** (1.0 / 3) - f_min ** (1.0 / 3) + A / 3) * 3 / A
    x = np.arange(n_opt) + 1
    periods = 1 / ((A / 3 * x + C) ** 3) / SECONDS_PER_DAY
    sel = (periods > period_min) & (periods <= period_max)
    if sel.sum() < MINIMUM_PERIOD_GRID_SIZE:
        return period_grid(max(time_span, 5.0), 0.0, float("inf"))
    return np.sort(periods[sel])                 # TLS returns them descending


def _t14(R_s: float, M_s: float, P: float, small: bool) -> float:
    """Maximum transit duration as a fraction of P (TLS ``T14``)."""
    P_s = P * SECONDS_PER_DAY
    R = R_SUN * R_s
    M = M_SUN * M_s
    if small:
        t = R * ((4 * P_s) / (np.pi * G * M)) ** (1 / 3)
    else:
        t = (R + 2 * R_JUP) * ((4 * P_s) / (np.pi * G * M)) ** (1 / 3)
    return min(t / P_s, FRACTIONAL_TRANSIT_DURATION_MAX)


def duration_fraction_limits(periods: np.ndarray, n_points: int = 0) -> tuple[float, float]:
    """(shortest, longest) transit duration TLS tries, as fractions of the period.

    ``n_points`` is accepted for symmetry with TLS' ``shortest=1/len(t)``, which TLS itself ignores."""
    lo = _t14(R_STAR_MIN, M_STAR_MIN, float(np.max(periods)), small=True)
    hi = _t14(R_STAR_MAX, M_STAR_MAX, float(np.min(periods)), small=False)
    return lo, hi                                       # TLS' duration list is [lo, geometric steps..., hi]


def _running_median(data: np.ndarray, kernel: int) -> np.ndarray:
    idx = np.arange(kernel) + np.arange(len(data) - kernel + 1)[:, None]
    med = np.median(data[idx.astype(np.int64)], axis=1)
    missing = len(data) - len(med)
    front = int(missing * 0.5)
    return np.append(np.append(np.full(front, med[0]), med), np.full(missing - front, med[-1]))


def sde_spectrum(chi2: np.ndarray, oversampling_factor: float = 3) -> tuple[np.ndarray, float]:
    """TLS ``spectra``: ``(power, SDE)`` from the chi2(P) spectrum (the median-detrended 'power' and its SDE)."""
    sr = np.min(chi2) / chi2
    sde_raw = (1 - np.mean(sr)) / np.std(sr)
    power_raw = (sr - np.mean(sr)) * (sde_raw / np.max(sr - np.mean(sr)))
    kernel = oversampling_factor * SDE_MEDIAN_KERNEL_SIZE
    if kernel % 2 == 0:
        kernel += 1
    if len(power_raw) > 2 * kernel:
        power = power_raw - _running_median(power_raw, kernel)
        power = power - np.mean(power)
        sde = float(np.max(power / np.std(power)))
        return power * (sde / np.max(power)), sde
    return power_raw, float(sde_raw)

"""Sanity tests for benchmarks/gp_spike.py (SPIKE: GP matched filter at the known ephemeris)."""
import sys
from pathlib import Path

import numpy as np
import pytest

celerite2 = pytest.importorskip("celerite2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import gp_spike as G  # noqa: E402

STEP = 10 / 1440


def _grid(days=20.0, seed=0, sigma=4e-4, red=None):
    """Regular 10-min grid; red = (amplitude, rho_days) adds SHO-like correlated noise via celerite2."""
    rng = np.random.default_rng(seed)
    t = (np.arange(int(days / STEP)) + 0.5) * STEP
    y = sigma * rng.standard_normal(t.size)
    if red is not None:
        amp, rho = red
        k = celerite2.terms.SHOTerm(sigma=amp, rho=rho, Q=1 / np.sqrt(2))
        gp = celerite2.GaussianProcess(k, mean=0.0)
        gp.compute(t, diag=np.full(t.size, 1e-12))
        np.random.seed(seed + 1)
        y += gp.sample()
    seg = np.zeros(t.size, int)
    return t, y, seg


def _inject(t, y, period, t0, n_cells, depth):
    tm = G.box_template(t, period, t0, n_cells, STEP)
    return y - depth * tm


def test_white_noise_gp_matches_box_and_depth_unbiased():
    t, y, seg = _grid(seed=1)
    P, t0, n, d = 2.3, 0.7, 19, 1.2e-3
    gp = G.fit_gp(t, y)                              # noise model from noise-only data (oracle)
    y = _inject(t, y, P, t0, n, d)
    snr, depth = G.matched_filter(gp, t, y, [G.box_template(t, P, t0, n, STEP)])
    se = depth[0] / snr[0]
    assert abs(depth[0] - d) < 3 * se
    box_snr = d * np.sqrt(G.box_template(t, P, t0, n, STEP).sum()) / 4e-4
    assert 0.85 < snr[0] / box_snr < 1.15


def test_red_noise_random_phase_snr_is_calibrated_and_depth_unbiased():
    t, y, seg = _grid(seed=2, red=(1.5e-3, 1.0))
    P, t0, n, d = 3.1, 1.1, 19, 2e-3
    gp = G.fit_gp(t, y)                              # noise model from noise-only data (oracle)
    y = _inject(t, y, P, t0, n, d)
    rng = np.random.default_rng(3)
    shifts = rng.uniform(0.3, P - 0.3, 200)
    tmpl = [G.box_template(t, P, t0 + s, n, STEP) for s in shifts]
    snr_r, _ = G.matched_filter(gp, t, y, tmpl)
    assert 0.75 < np.std(snr_r) < 1.35
    snr, depth = G.matched_filter(gp, t, y, [G.box_template(t, P, t0, n, STEP)])
    assert abs(depth[0] - d) < 3 * depth[0] / snr[0]


def test_box_template_cells_match_event_windows():
    t = (np.arange(1000) + 0.5) * STEP
    m = G.box_template(t, 2.0, t[100], 19, STEP)
    idx = np.nonzero(m)[0]
    assert idx[0] == 91 and idx[18] == 109              # 19 cells centred on cell 100
    assert m.sum() == 19 * len(range(0, int((t[-1] - t[100]) // 2.0) + 1))

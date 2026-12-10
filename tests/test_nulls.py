"""Task 8: per-star null calibration (surrogates, null SDE distribution, p-values)."""
import numpy as np
import pytest
import torch
from scipy.stats import kstest

from torchflat import gpu_search as GS
from torchflat import nulls as NL

STEP = GS.STEP


def grid(days):
    return (np.arange(int(days / STEP)) + 0.5) * STEP


def white(g, seed, sigma=1e-3):
    return sigma * np.random.default_rng(seed).standard_normal(g.size)


def add_flares(y, seed, n=3, amp=20e-3):
    rng = np.random.default_rng(seed)
    y = y.copy()
    for c in rng.choice(y.size - 8, n, replace=False):
        y[c:c + 6] += amp * np.exp(-np.arange(6) / 1.5)
    return y


def test_transit_masked_from_surrogates():
    g = grid(6.0)
    y = white(g, 0)
    seg = np.zeros(g.size, int)
    mask = np.zeros(g.size, bool)
    mask[200:260] = True
    s = NL.surrogates(y, seg, mask, 5, np.random.default_rng(1))
    assert s.shape == (5, g.size) and np.isnan(s[:, 200:260]).all()


def test_surrogates_clip_flares_and_invert_and_keep_coverage():
    g = grid(6.0)
    y = add_flares(white(g, 2), 3)
    y[100:130] = np.nan
    seg = np.zeros(g.size, int)
    s = NL.surrogates(y, seg, np.zeros(g.size, bool), 4, np.random.default_rng(2))
    assert np.nanmax(s) < 8e-3                           # the +20 sigma flares were removed (inverted they would be -20 sigma)
    assert np.isnan(s[:, 100:130]).all()
    assert (np.isfinite(s).sum(1) <= np.isfinite(y).sum()).all()


def test_pvalue_empirical_and_tail():
    null = np.linspace(4, 8, 100)
    assert NL.pvalue(6.0, null) == pytest.approx((1 + 51) / 101, abs=0.02)
    assert NL.pvalue(7.9, null) > 0.0
    p_far = NL.pvalue(30.0, null)
    assert 1e-6 <= p_far < 1 / 101


def _pvals(device, with_flares, n_stars=40, n_null=100):
    g = grid(6.0)
    T = torch.tensor(g, device=device)
    out = []
    for s in range(n_stars):
        y = white(g, 100 + s)
        if with_flares:
            y = add_flares(y, 500 + s)
        obs = GS.gpu_tls_search(T, torch.tensor(y[None], device=device), 3.0)[0].sde
        nul = NL.null_sdes(g, y, np.zeros(g.size, int), np.zeros(g.size, bool), n=n_null, seed=s, period_max=3.0,
                           device=device)
        out.append(NL.pvalue(obs, nul))
    return np.array(out)


def test_pvalues_uniform_on_white_noise(device):
    p = _pvals(device, False)
    assert kstest(p, "uniform").pvalue > 0.01


def test_flares_do_not_create_small_pvalues(device):
    p = _pvals(device, True)
    assert (p < 0.05).mean() <= 0.15


def test_injected_transit_gets_small_pvalue(device):
    g = grid(8.0)
    y = white(g, 7)
    ph = ((g - 0.9 + 1.55) % 3.1) - 1.55
    y = y - 3.5e-3 * (np.abs(ph) < 1.25 / 24)
    T = torch.tensor(g, device=device)
    r = GS.gpu_tls_search(T, torch.tensor(y[None], device=device), 4.0)[0]
    mask = np.abs(((g - r.t0 + r.period / 2) % r.period) - r.period / 2) <= 1.0 * r.duration
    nul = NL.null_sdes(g, y, np.zeros(g.size, int), mask, n=100, seed=1, period_max=4.0, device=device)
    assert NL.pvalue(r.sde, nul) < 0.005

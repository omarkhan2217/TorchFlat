"""Tests for benchmarks/gp_search.py: GP-whitened blind transit search (prototype)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

celerite2 = pytest.importorskip("celerite2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import gp_search as GS  # noqa: E402

STEP = 10 / 1440


def _grid(days=16.0, seed=0, sigma=4e-4, red=None):
    rng = np.random.default_rng(seed)
    t = (np.arange(int(days / STEP)) + 0.5) * STEP
    y = sigma * rng.standard_normal(t.size)
    if red is not None:
        k = celerite2.terms.SHOTerm(sigma=red[0], rho=red[1], Q=1 / np.sqrt(2))
        gp = celerite2.GaussianProcess(k, mean=0.0)
        gp.compute(t, diag=np.full(t.size, 1e-12))
        np.random.seed(seed + 1)
        y += gp.sample()
    return t, y


def _box(t, period, t0, dur):
    ph = ((t - t0 + period / 2) % period) - period / 2
    return (np.abs(ph) < dur / 2).astype(float)


def test_gp_ses_depth_unbiased_and_white_noise_sigma_matches_box():
    t, y = _grid(seed=1)
    fit = GS.fit_noise(t, y)                               # noise-only fit
    P, t0, n = 2.3, (200 + 0.5) * STEP, 19
    y2 = y - 1.2e-3 * _box(t, P, t0, n * STEP)
    dip, sig = GS.gp_ses(fit, t, y2, [n])                  # [K, G]
    c = 200
    se = float(sig[0, c])
    assert abs(float(dip[0, c]) - 1.2e-3) < 4 * se
    assert 0.85 < se / (4e-4 / np.sqrt(n)) < 1.15         # white noise: sigma of a 19-cell mean


def test_blind_search_recovers_period_and_epoch_on_red_noise():
    t, y = _grid(days=16.0, seed=2, red=(1.2e-3, 1.0))
    P, t0, dur = 2.71, 0.83, 3 / 24
    y = y - 2.0e-3 * _box(t, P, t0, dur)
    res = GS.search(t, y, np.zeros(t.size, int), n_cells=(13, 19, 25), period_max=6.0)
    assert res["status"] == "ok"
    assert abs(res["period"] - P) / P < 0.01
    dt = ((res["t0"] - t0 + P / 2) % P) - P / 2
    assert abs(dt) < dur / 2
    assert res["veto"]["single_event"] is False


def test_single_event_veto_flags_one_dominant_event():
    shares = np.array([0.8, 0.05, 0.05, 0.05, 0.05])
    assert GS.single_event_veto(shares) is True
    assert GS.single_event_veto(np.array([0.3, 0.25, 0.25, 0.2])) is False
    assert GS.single_event_veto(np.array([0.9, 0.1])) is True         # 2-event peaks are vetoed too (v1 flare artefacts)
    assert GS.single_event_veto(np.array([0.55, 0.45])) is False
    assert GS.single_event_veto(np.array([1.0])) is False              # a lone event is not a periodic candidate anyway


def _flare(y, c, amp):
    y = y.copy()
    y[c:c + 6] += amp * np.exp(-np.arange(6) / 1.5)                   # impulsive rise, decaying tail
    return y


def test_fit_noise_raises_instead_of_crashing_on_too_few_cells():
    t, y = _grid(seed=3)
    use = np.zeros(t.size, bool)
    use[:5] = True
    with pytest.raises(ValueError):
        GS.fit_noise(t, y, use=use)


def test_fit_noise_clips_flares_inside_the_excluded_region():
    t, y = _grid(seed=4)
    y = _flare(y, 500, 40 * 4e-4)
    use = np.ones(t.size, bool)
    use[480:520] = False                                              # e.g. the pass-2 mask around a candidate
    fit = GS.fit_noise(t, y, use=use)
    assert fit["clip"][500:503].all()


def test_fit_noise_keeps_earlier_clips():
    t, y = _grid(seed=5)
    clip0 = np.zeros(t.size, bool)
    clip0[[100, 900]] = True
    fit = GS.fit_noise(t, y, clip0=clip0)
    assert fit["clip"][[100, 900]].all()


def test_search_skips_refit_when_pass1_mask_would_cover_most_cells(monkeypatch):
    t, y = _grid(days=8.0, seed=6)
    calls = []
    real_fold = GS._fold

    def fake_fold(t_, dip, sig, n_cells, period_max):
        calls.append(1)
        if len(calls) == 1:                                           # pass 1: short P, long D (P <= 3 D)
            return {"status": "ok", "period": 0.6, "t0": 0.3, "duration": 73 * STEP, "mes": 5.0, "k": 0}
        return real_fold(t_, dip, sig, n_cells, period_max)

    monkeypatch.setattr(GS, "_fold", fake_fold)
    res = GS.search(t, y, np.zeros(t.size, int), n_cells=(7, 73), period_max=3.0)
    assert res["status"] == "ok" and res["refit"] is False


def test_shortest_box_is_at_most_30_minutes():
    assert min(GS.N_CELLS) * STEP * 1440 <= 30 + 1e-9


def test_grid_residual_drops_sparse_cells_and_zeroes_segment_means():
    rng = np.random.default_rng(7)
    t = np.arange(3000) * (2 / 1440)                                  # 2-min cadence, 5 per 10-min cell
    y = 1 + 1e-3 * rng.standard_normal(t.size)
    common = np.ones(t.size, bool)
    common[50:53] = False                                             # cell 10 keeps only 2 cadences
    seg = (t > 2.0).astype(int)
    gt, r, gs = GS.grid_residual(t, y, common, seg)
    assert np.isnan(r[10])
    for s in (0, 1):
        m = (gs == s) & np.isfinite(r)
        assert abs(r[m].mean()) < 1e-12


def test_gp_ses_matches_explicit_box_solves_with_gaps_and_clips():
    import gp_spike as GP
    t, y = _grid(days=6.0, seed=8, red=(8e-4, 0.7))
    y[300:340] = np.nan                                               # a data gap
    y[::97] = np.nan                                                  # scattered empty cells
    fit = GS.fit_noise(t, y)
    fit["clip"][[150, 151, 600]] = True
    n_list = [3, 13]
    dip, sig = GS.gp_ses(fit, t, y, n_list)
    idx = np.nonzero(np.isfinite(y) & ~fit["clip"])[0]
    gp = GP._make_gp(fit["logp"], t[idx])
    z = gp.apply_inverse(y[idx])
    for k, n in enumerate(n_list):
        for c in (idx[0], 149, 299, 341, 500, 601, idx[-1]):
            j = np.searchsorted(idx, c)
            if j >= idx.size or idx[j] != c:
                continue
            m = ((idx >= c - n // 2) & (idx <= c + n // 2)).astype(float)
            if m.sum() < (n + 1) // 2:
                assert np.isnan(dip[k, c]); continue
            den = m @ gp.apply_inverse(m)
            assert abs(sig[k, c] - den ** -0.5) < 1e-9 * den ** -0.5
            assert abs(dip[k, c] + (m @ z) / den) < 1e-9 * abs((m @ z) / den) + 1e-12

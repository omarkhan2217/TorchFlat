"""Task 2: GPU biweight that reproduces wotan.flatten(method="biweight") exactly."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

wotan = pytest.importorskip("wotan")
from torchflat.biweight import biweight_detrend  # noqa: E402

CAD = 2 / 1440


def make_lc(days=5.0, seed=0, scale=5000.0):
    """2-min grid with two >0.25 d gaps (new segments) and scattered isolated invalid cadences."""
    rng = np.random.default_rng(seed)
    t = 1325.0 + np.arange(0.0, days, CAD)
    f = scale * (1 + 4e-3 * np.sin(2 * np.pi * t / 1.7) + 6e-4 * rng.standard_normal(t.size))
    valid = np.ones(t.size, bool)
    valid &= ~((t > t[0] + 1.3) & (t < t[0] + 1.7))
    valid &= ~((t > t[0] + 3.2) & (t < t[0] + 3.6))
    valid[rng.choice(t.size, 40, replace=False)] = False
    return t, f, valid


def segments(t, valid, brk=0.25):
    tv = t[valid]
    seg_v = np.concatenate([[0], np.cumsum(np.diff(tv) > brk)])
    idx = np.maximum(np.cumsum(valid) - 1, 0)
    return seg_v[idx].astype(np.int32)


def wotan_trend(t, f, valid):
    from wotan import flatten
    out = np.full(t.size, np.nan)
    _, trend = flatten(t[valid], f[valid], method="biweight", window_length=0.5,
                       break_tolerance=0.25, edge_cutoff=0, return_trend=True)
    out[valid] = trend
    return out


def run(t, f, valid, device):
    seg = segments(t, valid)
    det, trend = biweight_detrend(torch.tensor(f[None], dtype=torch.float64, device=device),
                                  torch.tensor(t[None], dtype=torch.float64, device=device),
                                  torch.tensor(valid[None], device=device),
                                  torch.tensor(seg[None], device=device))
    return det[0].cpu().numpy(), trend[0].cpu().numpy()


def test_matches_wotan_synthetic(device):
    t, f, valid = make_lc()
    det, trend = run(t, f, valid, device)
    ref = wotan_trend(t, f, valid)
    assert np.array_equal(np.isnan(trend), np.isnan(ref))
    ok = np.isfinite(ref)
    assert np.max(np.abs(trend[ok] - ref[ok])) / np.median(ref[ok]) < 1e-7
    assert np.max(np.abs(det[ok] - f[ok] / ref[ok])) < 1e-7
    assert np.isnan(det[~valid]).all()


def test_matches_wotan_real_lc(device):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    try:
        import x1_detection as X
        star = [r for r in X.build_sample() if r["role"] == "inj"][0]
        t, f, valid, seg = X.load_lc(star["file"])
    except Exception as e:                                   # no local sector-1 data
        pytest.skip(f"no real light curve: {e}")
    det, trend = biweight_detrend(torch.tensor(f[None], dtype=torch.float64, device=device),
                                  torch.tensor(t[None], dtype=torch.float64, device=device),
                                  torch.tensor(valid[None], device=device),
                                  torch.tensor(seg[None], device=device))
    ref = wotan_trend(t, f, valid)
    trend = trend[0].cpu().numpy()
    assert np.array_equal(np.isnan(trend), np.isnan(ref))
    ok = np.isfinite(ref)
    assert np.max(np.abs(trend[ok] - ref[ok])) / np.median(ref[ok]) < 1e-7


def test_batch_independent(device):
    t, f, valid = make_lc(seed=1)
    t2, f2, valid2 = make_lc(days=3.0, seed=2)
    _, alone = run(t, f, valid, device)
    n = t.size
    pad = lambda a, fill: np.concatenate([a, np.full(n - a.size, fill, a.dtype)])  # noqa: E731
    T = np.stack([t, pad(t2, t2[-1] + 1)])
    F = np.stack([f, pad(f2, 1.0)])
    V = np.stack([valid, pad(valid2, False)])
    S = np.stack([segments(t, valid), pad(segments(t2, valid2), 0)])
    _, trend = biweight_detrend(torch.tensor(F, dtype=torch.float64, device=device),
                                torch.tensor(T, dtype=torch.float64, device=device),
                                torch.tensor(V, device=device), torch.tensor(S, device=device))
    both = trend[0].cpu().numpy()
    assert np.array_equal(np.isnan(both), np.isnan(alone))
    ok = np.isfinite(alone)
    assert np.max(np.abs(both[ok] - alone[ok])) < 1e-9 * np.median(alone[ok])

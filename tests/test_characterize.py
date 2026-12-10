"""Task 10: candidate depth / radius (UMI alpha = 2 with the candidate's transits masked out of the trend)."""
import numpy as np
import torch

from torchflat import characterize as CH

CAD = 2 / 1440


def lc(seed, depth, P=2.5, t0=1326.1, D=2.5 / 24, sigma=1.5e-3, days=14.0):
    rng = np.random.default_rng(seed)
    t = 1325.0 + np.arange(0.0, days, CAD)
    f = 5000.0 * (1 + sigma * rng.standard_normal(t.size))
    f *= 1 - depth * (np.abs(((t - t0 + P / 2) % P) - P / 2) < D / 2)
    return t, f


def run(items, device, cands):
    t = torch.tensor(np.stack([a for a, _ in items]), dtype=torch.float64, device=device)
    f = torch.tensor(np.stack([b for _, b in items]), dtype=torch.float64, device=device)
    v = torch.ones(f.shape, dtype=torch.bool, device=device)
    s = torch.zeros(f.shape, dtype=torch.int32, device=device)
    return CH.characterize(t, f, v, s, cands, [1.0] * len(items))


def test_depth_unbiased_and_errors_calibrated(device):
    depth = 1e-3
    cand = {"period": 2.5, "t0": 1326.1, "duration": 2.5 / 24}
    est, err = [], []
    for chunk in range(4):
        items = [lc(1000 + 50 * chunk + i, depth) for i in range(50)]
        for r in run(items, device, [[dict(cand)] for _ in items]):
            est.append(r[0]["depth"]); err.append(r[0]["depth_err"])
    est, err = np.array(est), np.array(err)
    assert abs(np.median(est) - depth) / depth < 0.05
    cover = np.mean(np.abs(est - depth) < err)
    assert 0.58 < cover < 0.78, cover                       # 68 % +- 10 %


def test_masked_trend_finite_inside_transit(device):
    t, f = lc(1, 1e-3)
    out = run([(t, f)], device, [[{"period": 2.5, "t0": 1326.1, "duration": 2.5 / 24}]])[0][0]
    assert np.isfinite(out["depth"]) and np.isfinite(out["depth_err"]) and out["n_in"] > 20


def test_radius_scales_with_sqrt_depth(device):
    t, f = lc(2, 4e-3)
    r = run([(t, f)], device, [[{"period": 2.5, "t0": 1326.1, "duration": 2.5 / 24}]])[0][0]
    assert abs(r["rp_earth"] - np.sqrt(r["depth"]) * 109.08) < 1e-6

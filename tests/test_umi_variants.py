"""Tests for benchmarks/umi_variants.py (C probe: UMI weight-function variants)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import umi_variants as V  # noqa: E402

from torchflat.umi import umi_detrend  # noqa: E402


def _lc(days=10.0, sigma=1e-3, seed=0, depth=0.0, period=2.0, dur=0.125):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, days, 2 / 1440)
    f = 1.0 + sigma * rng.standard_normal(t.size) + 2e-3 * np.sin(2 * np.pi * t / 4.0)
    ph = ((t - 0.5 + period / 2) % period) - period / 2
    intr = np.abs(ph) < dur / 2
    f[intr] -= depth
    valid = np.ones(t.size, bool)
    valid[500:520] = False                         # a masked stretch
    seg = np.zeros(t.size, np.int32)
    seg[t > 6.0] = 1                               # two segments
    return t, f, valid, seg, intr


def _tensors(t, f, valid, seg):
    fill = np.where(valid, f, np.median(f[valid]))
    return (torch.tensor(fill[None], dtype=torch.float32), torch.tensor(t[None], dtype=torch.float64),
            torch.tensor(valid[None]), torch.tensor(seg[None]))


def test_u0_zero_reproduces_torchflat_umi_exactly():
    t, f, v, s, _ = _lc(depth=1.5e-3)
    args = _tensors(t, f, v, s)
    ref, _ = umi_detrend(*args, asymmetry=2.0)
    got, _ = V.umi_variant_detrend(*args, asymmetry=2.0, u0=0.0)
    assert torch.equal(torch.isfinite(ref), torch.isfinite(got))
    fin = torch.isfinite(ref)
    assert torch.equal(ref[fin], got[fin])


def test_u_eff_is_identity_for_alpha_one():
    u = torch.linspace(-2, 2, 401)
    assert torch.equal(V.u_eff(u, 1.0, 0.0), u)
    assert torch.allclose(V.u_eff(u, 1.0, 0.6), u)


def test_u_eff_symmetric_zone_and_continuity():
    u = torch.linspace(-2, 2, 4001, dtype=torch.float64)
    ue = V.u_eff(u, 2.0, 0.6)
    inside = u >= -0.6
    assert torch.equal(ue[inside], u[inside])                     # symmetric for u >= -u0
    below = u < -0.6
    assert torch.allclose(ue[below], -0.6 + 2.0 * (u[below] + 0.6))
    eps = 1e-9
    left = V.u_eff(torch.tensor([-0.6 - eps], dtype=torch.float64), 2.0, 0.6)
    assert abs(float(left) + 0.6) < 1e-8                          # continuous at -u0


def test_depth_protection_orders_as_designed():
    """Per-cadence depth ~1.5 sigma: alpha=2 (u0=0) keeps more depth than u0=0.6 and alpha=1."""
    t, f, v, s, intr = _lc(days=20.0, depth=1.5e-3, seed=3)
    args = _tensors(t, f, v, s)

    def retention(alpha, u0):
        det, _ = V.umi_variant_detrend(*args, asymmetry=alpha, u0=u0)
        d = det[0].numpy()
        ok = np.isfinite(d)
        return (np.median(d[ok & ~intr]) - np.mean(d[ok & intr])) / 1.5e-3

    r_a2, r_c6, r_a1 = retention(2.0, 0.0), retention(2.0, 0.6), retention(1.0, 0.0)
    assert r_a2 > r_c6 + 0.02
    assert r_a2 > r_a1 + 0.02

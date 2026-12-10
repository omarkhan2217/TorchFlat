"""Task 9: orchestrator with the mask-and-repeat loop."""
import numpy as np
import pytest
import torch

from torchflat import gpu_search as GS
from torchflat.biweight import biweight_detrend
from torchflat.search import normalize_segments
from torchflat import search_pipeline as SP

CAD = 2 / 1440


def lc(seed, days=12.0, sigma=1.5e-3, planets=()):
    rng = np.random.default_rng(seed)
    t = 1325.0 + np.arange(0.0, days, CAD)
    f = 5000.0 * (1 + sigma * rng.standard_normal(t.size))
    for P, t0, t14, depth in planets:
        ph = ((t - t0 + P / 2) % P) - P / 2
        f *= 1 - depth * (np.abs(ph) < t14 / 2)
    return t, f


def batch(items, device):
    L = max(len(t) for t, _ in items)
    pad = lambda a, v: np.concatenate([a, np.full(L - a.size, v, a.dtype)])  # noqa: E731
    T = torch.tensor(np.stack([pad(t, t[-1]) for t, _ in items]), dtype=torch.float64, device=device)
    F = torch.tensor(np.stack([pad(f, 1.0) for _, f in items]), dtype=torch.float64, device=device)
    V = torch.tensor(np.stack([pad(np.ones(t.size, bool), False) for t, _ in items]), device=device)
    S = torch.zeros(V.shape, dtype=torch.int32, device=device)
    pm = torch.tensor([(t[-1] - t[0]) / 2 for t, _ in items], dtype=torch.float64, device=device)
    return T, F, V, S, pm


def match(c, P, t0, t14):
    dt = ((c.t0 - t0 + P / 2) % P) - P / 2
    return abs(c.period - P) / P < 0.01 and abs(dt) < t14 / 2


OFF = dict(prewhiten=False, vetting=False, nulls=0)


def test_two_planets_found_in_order(device):
    planets = [(2.1, 0.7, 2.5 / 24, 3e-3), (5.3, 1.9, 3 / 24, 2.5e-3)]
    T, F, V, S, pm = batch([lc(1, planets=[(p[0], p[1] + 1325.0, p[2], p[3]) for p in planets])], device)
    out = SP.search_stars(T, F, V, S, pm, SP.PipelineConfig(**OFF))[0]
    assert len(out) >= 2
    assert match(out[0], 2.1, 0.7 + 1325.0, 2.5 / 24) and out[0].iteration == 1
    assert match(out[1], 5.3, 1.9 + 1325.0, 3 / 24) and out[1].iteration == 2
    assert len(out) <= 3 and all(c.sde >= 7.0 for c in out)


def test_null_stars_rarely_yield_candidates(device):
    T, F, V, S, pm = batch([lc(100 + s) for s in range(6)], device)
    out = SP.search_stars(T, F, V, S, pm, SP.PipelineConfig(**OFF))
    assert sum(len(c) > 0 for c in out) <= 1


def test_batch_independence(device):
    a = lc(3, planets=[(2.9, 1325.4, 2 / 24, 3.5e-3)])
    b = lc(4, days=8.0)
    cfg = SP.PipelineConfig(**OFF, max_planets=1)
    alone = SP.search_stars(*batch([a], device), cfg)[0]
    both = SP.search_stars(*batch([a, b], device), cfg)[0]
    assert len(alone) == len(both) and alone[0].period == both[0].period and abs(alone[0].sde - both[0].sde) < 1e-9


def test_config_off_switches_equals_plain_search(device):
    t, f = lc(5, planets=[(3.3, 1325.8, 2.2 / 24, 3.5e-3)])
    T, F, V, S, pm = batch([(t, f)], device)
    got = SP.search_stars(T, F, V, S, pm, SP.PipelineConfig(**OFF, max_planets=1))[0][0]
    det, _ = biweight_detrend(F, T, V, S)
    common = V & torch.isfinite(det)
    y = normalize_segments(det[0], common[0], S[0].long(), how="mean").cpu().numpy()
    gt, r, _ = GS.grid_residual(t, y, common[0].cpu().numpy(), np.zeros(t.size, int))
    ref = GS.gpu_tls_search(torch.tensor(gt, device=device), torch.tensor(r[None], device=device), float(pm[0]))[0]
    assert got.period == ref.period and abs(got.sde - ref.sde) < 1e-9 and abs(got.t0 - ref.t0) < 1e-9


def test_umi_a1_flattener_option_runs(device):
    planets = [(2.4, 1325.5, 2.5 / 24, 4e-3)]
    out = SP.search_stars(*batch([lc(6, planets=planets)], device), SP.PipelineConfig(**OFF, flattener="umi_a1", max_planets=1))[0]
    assert out and match(out[0], 2.4, 1325.5, 2.5 / 24)


def test_vetting_and_nulls_populate_fields(device):
    planets = [(2.4, 1325.5, 2.5 / 24, 5e-3)]
    cfg = SP.PipelineConfig(prewhiten=True, vetting=True, nulls=20, max_planets=1)
    c = SP.search_stars(*batch([lc(7, planets=planets)], device), cfg, star_params=[{"radius": 1.0, "logg": 4.4}])[0][0]
    assert c.vet is not None and "MS1" in c.vet and 0 < c.pvalue <= 1 and c.score == pytest.approx(-np.log10(c.pvalue))

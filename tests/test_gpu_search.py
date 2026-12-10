"""Task 4: batched GPU TLS-equivalent search."""
import numpy as np
import pytest
import torch

from torchflat import gpu_search as GS

STEP = GS.STEP


def ld_transit(t, period, t0, t14, depth, u=(0.4, 0.2)):
    """Analytic quadratic-LD chord profile (b = 0) as a flux multiplier; `depth` is the central depth."""
    ph = ((t - t0 + period / 2) % period) - period / 2
    x = np.clip(ph / (t14 / 2), -1, 1)
    mu = np.sqrt(1 - x ** 2)
    prof = 1 - u[0] * (1 - mu) - u[1] * (1 - mu) ** 2
    return 1 - depth * np.where(np.abs(ph) < t14 / 2, prof, 0.0)


def grid(days=10.0):
    return (np.arange(int(days / STEP)) + 0.5) * STEP


def noise(g, seed, sigma=1e-3):
    return sigma * np.random.default_rng(seed).standard_normal(g.size)


def test_ld_template_shape():
    m = GS.ld_template(15)
    assert m.shape == (15,) and m.argmax() == 7 and m.min() > 0.3 and m[0] < m[7]
    assert np.allclose(GS.ld_template(7, (0.0, 0.0)), 1.0)


def test_recovers_injected_ld_transit(device):
    g = grid(12.0)
    P, t0 = 3.21, 0.83
    y = noise(g, 0) + (ld_transit(g, P, t0, 2.5 / 24, 4e-3) - 1)
    r = GS.gpu_tls_search(torch.tensor(g, device=device), torch.tensor(y[None], device=device), period_max=6.0)[0]
    assert abs(r.period - P) / P < 1e-3
    dt = ((r.t0 - t0 + P / 2) % P) - P / 2
    assert abs(dt) < (2.5 / 24) / 2
    assert r.sde > 9 and r.mes > 15                       # null maxima on this grid: SDE ~7, MES ~5.3
    assert abs(r.depth - 4e-3) / 4e-3 < 0.05


def test_null_sde_is_modest(device):
    g = grid(10.0)
    Y = np.stack([noise(g, s) for s in range(20)])
    res = GS.gpu_tls_search(torch.tensor(g, device=device), torch.tensor(Y, device=device), period_max=5.0)
    sde = np.array([r.sde for r in res])
    assert sde.max() < 9.5 and np.median(sde) < 7.5


def test_short_and_empty_segments_return_no_candidate(device):
    g = grid(10.0)
    ok = noise(g, 1) + (ld_transit(g, 2.3, 0.4, 2 / 24, 2e-3) - 1)
    short = np.full(g.size, np.nan)
    short[:60] = noise(g, 2)[:60]                       # fewer than 73 finite cells
    empty = np.full(g.size, np.nan)
    res = GS.gpu_tls_search(torch.tensor(g, device=device), torch.tensor(np.stack([short, ok, empty]), device=device),
                            period_max=5.0)
    assert res[0].sde == 0 and np.isnan(res[0].period)
    assert res[2].sde == 0 and np.isnan(res[2].period)
    assert res[1].sde > 5 and abs(res[1].period - 2.3) / 2.3 < 0.01


def test_batch_independent(device):
    g = grid(10.0)
    a = noise(g, 3) + (ld_transit(g, 1.9, 0.5, 2 / 24, 3e-3) - 1)
    b = noise(g, 4)
    b[g > 6.0] = np.nan                                  # shorter second star
    T = torch.tensor(g, device=device)
    alone = GS.gpu_tls_search(T, torch.tensor(a[None], device=device), period_max=5.0)[0]
    both = GS.gpu_tls_search(T, torch.tensor(np.stack([a, b]), device=device), period_max=5.0)[0]
    assert abs(alone.sde - both.sde) < 1e-9 and alone.period == both.period and alone.t0 == both.t0
    assert abs(alone.mes - both.mes) < 1e-9


def test_cpu_gpu_parity():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    g = grid(8.0)
    y = noise(g, 5) + (ld_transit(g, 2.7, 0.9, 2 / 24, 2.5e-3) - 1)
    c = GS.gpu_tls_search(torch.tensor(g), torch.tensor(y[None]), period_max=4.0)[0]
    d = GS.gpu_tls_search(torch.tensor(g, device="cuda"), torch.tensor(y[None], device="cuda"), period_max=4.0)[0]
    assert abs(c.sde - d.sde) < 1e-6 and abs(c.period - d.period) < 1e-9 and abs(c.mes - d.mes) < 1e-6


def test_grid_residual_drops_sparse_cells_and_zeroes_segment_means():
    rng = np.random.default_rng(7)
    t = np.arange(3000) * (2 / 1440)                    # 2-min cadence, 5 per 10-min cell
    y = 1 + 1e-3 * rng.standard_normal(t.size)
    common = np.ones(t.size, bool)
    common[50:53] = False                               # cell 10 keeps only 2 cadences
    seg = (t > 2.0).astype(int)
    gt, r, gs = GS.grid_residual(t, y, common, seg)
    assert np.isnan(r[10])
    for s in (0, 1):
        m = (gs == s) & np.isfinite(r)
        assert abs(r[m].mean()) < 1e-12

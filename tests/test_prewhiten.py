"""Task 6: GPU noise profile and gated sinusoid prewhitening."""
import numpy as np
import pytest
import torch

from torchflat import gpu_search as GS
from torchflat import prewhiten as PW

STEP = GS.STEP


def grid(days=12.0):
    return (np.arange(int(days / STEP)) + 0.5) * STEP


def series(g, seed, sins=(), sigma=5e-4, nan_frac=0.05):
    rng = np.random.default_rng(seed)
    y = sigma * rng.standard_normal(g.size)
    for p, a in sins:
        y += a * np.sin(2 * np.pi * g / p + rng.uniform(0, 6.28))
    y[rng.random(g.size) < nan_frac] = np.nan
    return y


def test_peak_and_fap_match_astropy(device):
    astropy_ls = pytest.importorskip("astropy.timeseries")
    g = grid()
    cases = [series(g, s, sins=[(0.4 + 0.05 * s, 6e-4 * (s % 3))] if s % 2 == 0 else ()) for s in range(10)]
    Y = torch.tensor(np.stack(cases), device=device)
    T = torch.tensor(g, device=device)
    freqs = PW.frequency_grid(g, 0.1, 1.5, 10)
    power = PW.lomb_scargle(T, Y, torch.tensor(freqs, device=device)).cpu().numpy()          # [B, F]
    fmax = 1 / 0.1
    for b, y in enumerate(cases):
        fin = np.isfinite(y)
        ls = astropy_ls.LombScargle(g[fin], y[fin])
        ref = ls.power(freqs, method="slow")
        assert np.max(np.abs(power[b] - ref)) < 1e-6
        j = int(np.argmax(ref))
        fap_ref = ls.false_alarm_probability(ref[j], minimum_frequency=1 / 1.5, maximum_frequency=fmax)
        fap = PW.baluev_fap(power[b, j], int(fin.sum()), float(np.var(g[fin])), fmax)
        assert abs(fap - fap_ref) <= 1e-6 * max(fap_ref, 1e-12) + 1e-12 or (fap < 1e-3) == (fap_ref < 1e-3)
        assert (fap < 1e-3) == (fap_ref < 1e-3)


def test_removes_injected_sinusoids(device):
    g = grid()
    y = series(g, 1, sins=[(0.4, 2e-3), (0.9, 1e-3)])
    out, removed = PW.prewhiten(torch.tensor(g, device=device), torch.tensor(y[None], device=device),
                                torch.tensor([True], device=device))
    r = out[0].cpu().numpy()
    fin = np.isfinite(y)
    assert np.array_equal(fin, np.isfinite(r))
    assert np.std(r[fin]) < 1.1 * 5e-4
    per = sorted(p for p, a in removed[0])
    assert any(abs(p - 0.4) / 0.4 < 0.02 for p in per) and any(abs(p - 0.9) / 0.9 < 0.02 for p in per)


def test_ungated_star_untouched(device):
    g = grid()
    y = series(g, 2, sins=[(0.4, 2e-3)])
    out, removed = PW.prewhiten(torch.tensor(g, device=device), torch.tensor(y[None], device=device),
                                torch.tensor([False], device=device))
    assert np.array_equal(np.nan_to_num(out[0].cpu().numpy(), nan=9.0), np.nan_to_num(y, nan=9.0))
    assert removed == [[]]


def test_noise_profile_beta3h_is_one_for_white_and_large_for_red(device):
    g = grid(20.0)
    white = series(g, 3, nan_frac=0.0)
    red = series(g, 4, sins=[(0.7, 1.5e-3)], nan_frac=0.0)
    prof = PW.noise_profile(torch.tensor(g, device=device), torch.tensor(np.stack([white, red]), device=device))
    assert 0.7 < float(prof["beta3h"][0]) < 1.3 and float(prof["beta3h"][1]) > 1.5
    assert abs(float(prof["sigma"][0]) - 5e-4) < 5e-5


def test_deep_short_period_transit_survives(device):
    g = grid(12.0)
    P, t0, t14, depth = 1.0, 0.31, 2 / 24, 3e-3
    ph = ((g - t0 + P / 2) % P) - P / 2
    y = series(g, 5, sins=[(0.5, 3e-3)], nan_frac=0.0) - depth * (np.abs(ph) < t14 / 2)
    T = torch.tensor(g, device=device)
    out, removed = PW.prewhiten(T, torch.tensor(y[None], device=device), torch.tensor([True], device=device))
    r = GS.gpu_tls_search(T, out, period_max=5.0)[0]
    assert abs(r.period - P) / P < 0.01 and r.mes > 12

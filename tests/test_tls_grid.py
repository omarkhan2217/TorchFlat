"""Task 3: ports of TLS 1.32 period grid, duration limits and SDE recipe must agree with TLS itself."""
import numpy as np
import pytest

tls = pytest.importorskip("transitleastsquares")
from transitleastsquares import grid as tls_grid  # noqa: E402
from transitleastsquares import stats as tls_stats  # noqa: E402

from torchflat import tls_grid as G  # noqa: E402


@pytest.mark.parametrize("span", [13.0, 27.4])
def test_period_grid_matches_tls(span):
    ref = np.sort(np.asarray(tls_grid.period_grid(R_star=1.0, M_star=1.0, time_span=span, period_min=0.5,
                                                  period_max=span / 2, oversampling_factor=3, n_transits_min=2)))
    mine = G.period_grid(span, 0.5, span / 2)
    assert mine.shape == ref.shape
    assert np.allclose(mine, ref, rtol=1e-12, atol=0)
    assert np.all(np.diff(mine) > 0)


def test_period_grid_short_span_falls_back_like_tls():
    ref = np.sort(np.asarray(tls_grid.period_grid(R_star=1.0, M_star=1.0, time_span=1.2, period_min=0.5,
                                                  period_max=0.6, oversampling_factor=3, n_transits_min=2)))
    assert np.allclose(G.period_grid(1.2, 0.5, 0.6), ref, rtol=1e-12)


def test_duration_limits_match_tls():
    periods = G.period_grid(27.4, 0.5, 13.7)
    ref = tls_grid.duration_grid(periods, shortest=1 / 18000)
    lo, hi = G.duration_fraction_limits(periods, 18000)
    assert np.isclose(lo, ref[0], rtol=1e-12) and np.isclose(hi, ref[-1], rtol=1e-12)


def test_sde_matches_tls_spectra():
    rng = np.random.default_rng(3)
    chi2 = 1000 + 5 * rng.standard_normal(2500)
    chi2[1200:1210] -= 40
    _, _, power_ref, _, sde_ref = tls_stats.spectra(chi2, 3)
    power, sde = G.sde_spectrum(chi2, 3)
    assert abs(sde - sde_ref) < 1e-10 and np.max(np.abs(power - power_ref)) < 1e-10

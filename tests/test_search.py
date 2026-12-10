import math

import numpy as np
import pytest
import torch

from torchflat import search as S

STEP = 10 / 1440


def synth(days=12.0, cadence=2 / 1440, sigma=1e-3, seed=0, gap=None):
    """White-noise light curve at 2-min cadence; optional (start, end) gap that starts segment 1."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, days, cadence)
    f = 1.0 + sigma * rng.standard_normal(t.size)
    valid = np.ones(t.size, bool)
    seg = np.zeros(t.size, np.int64)
    if gap is not None:
        a, b = gap
        valid &= ~((t > a) & (t < b))
        seg[t >= b] = 1
    return torch.tensor(t), torch.tensor(f), torch.tensor(valid), torch.tensor(seg)


def box(t, period, t0, dur, depth):
    ph = ((t - t0 + period / 2) % period) - period / 2
    return torch.where(ph.abs() < dur / 2, 1.0 - depth, 1.0)


def test_normalize_segments_unit_median_per_segment():
    t, f, v, s = synth(gap=(5.0, 6.0))
    f = torch.where(s == 1, f * 3.0, f * 2.0)
    out = S.normalize_segments(f, v, s)
    for k in (0, 1):
        assert abs(float(out[v & (s == k)].median()) - 1.0) < 1e-12
    assert torch.isnan(out[~v]).all()


def test_bin_to_grid_means_cells_and_marks_empty():
    t, f, v, s = synth(days=2.0, gap=(0.5, 1.0))
    gt, gf, gs = S.bin_to_grid(t, f, v, s, STEP)
    assert abs(float(gt[1] - gt[0]) - STEP) < 1e-12
    assert abs(float(gt[0]) - (float(t[v].min()) + STEP / 2)) < 1e-12
    # 5 cadences of 2 min per 10-min cell -> cell 0 mean equals mean of first 5 points
    assert abs(float(gf[0]) - float(f[:5].mean())) < 1e-12
    gap_cells = (gt > 0.51) & (gt < 0.99)
    assert torch.isnan(gf[gap_cells]).all() and (gs[gap_cells] == -1).all()
    assert (gs[gt > 1.01] == 1).all()


def test_bin_to_grid_ignores_invalid_rows_even_with_nan_time():
    t, f, v, s = synth(days=1.0)
    t = t.clone(); t[10] = float("nan"); v = v.clone(); v[10] = False
    gt, gf, _ = S.bin_to_grid(t, f, v, s, STEP)
    assert torch.isfinite(gt).all() and torch.isfinite(gf[:5]).all()


def test_bin_to_grid_raises_without_valid_points():
    t, f, v, s = synth(days=1.0)
    with pytest.raises(ValueError):
        S.bin_to_grid(t, f, torch.zeros_like(v), s, STEP)


def test_windows_shape_and_padding():
    x = torch.arange(5, dtype=torch.float64)
    w = S._windows(x, 2, float("nan"))
    assert w.shape == (5, 5)
    assert torch.equal(w[2], x)
    assert torch.isnan(w[0, :2]).all() and float(w[0, 2]) == 0.0


def _grid(t, f, v, s):
    return S.bin_to_grid(t, S.normalize_segments(f, v, s), v, s, STEP)


def test_masked_baseline_is_invariant_to_dip_inside_window():
    # Raw flux (already ~1): per-segment renormalisation would rescale the dipped copy and mask the property.
    t, f, v, s = synth(days=6.0, seed=1)
    gt, gf, gs = S.bin_to_grid(t, f, v, s, STEP)
    j = 300
    dur = 18.8 * STEP                                   # inside the 19-cell window; edges avoid sample times
    dipped = f * box(t, 100.0, float(gt[j]), dur, 5e-3)
    gt2, gf2, gs2 = S.bin_to_grid(t, dipped, v, s, STEP)
    a = S.single_event_stat(gt, gf, gs, [dur], step=STEP)
    b = S.single_event_stat(gt2, gf2, gs2, [dur], step=STEP)
    assert abs(float(a["baseline"][0, j] - b["baseline"][0, j])) < 1e-12
    assert abs(float(b["dip"][0, j] - a["dip"][0, j]) - 5e-3) < 2e-4


def test_detrended_mode_dip_is_one_minus_window_mean():
    t, f, v, s = synth(days=4.0, seed=2)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [3 / 24], step=STEP, baseline="detrended")
    fin = torch.isfinite(out["dip"][0])
    assert torch.allclose(out["dip"][0][fin], 1.0 - out["m_in"][0][fin])


def test_white_noise_ses_is_unit_variance_with_long_whitening():
    vals = []
    for seed in range(8):
        t, f, v, s = synth(days=60.0, seed=100 + seed)
        gt, gf, gs = _grid(t, f, v, s)
        ses = S.single_event_stat(gt, gf, gs, [3 / 24], step=STEP, whiten_window=5.0)["ses"][0]
        pick = ses[::150]                                # cells >= ~1 d apart
        vals.append(pick[torch.isfinite(pick)])
    x = torch.cat(vals)
    assert x.numel() > 300
    assert abs(float(x.mean())) < 0.15
    assert 0.9 < float(x.std()) < 1.1


def test_gap_cells_and_one_sided_edges_are_nan():
    t, f, v, s = synth(days=8.0, gap=(3.0, 4.0), seed=3)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [3 / 24], step=STEP)
    in_gap = (gt > 3.01) & (gt < 3.99)
    assert torch.isnan(out["dip"][0][in_gap]).all()
    near_edge = ((gt > 2.95) & (gt < 3.0)) | ((gt > 4.0) & (gt < 4.05))
    assert torch.isnan(out["dip"][0][near_edge]).all()
    assert torch.isfinite(out["dip"][0][(gt > 1.0) & (gt < 2.0)]).all()


def test_flare_spikes_in_baseline_are_rejected():
    t, f, v, s = synth(days=6.0, seed=4)
    gt, gf, gs = _grid(t, f, v, s)
    j = 300
    spiky = f.clone()
    near = (t > float(gt[j]) + 0.2) & (t < float(gt[j]) + 0.22)   # ~15 points, 2 cells, +20 sigma
    spiky[near] += 0.02
    gt2, gf2, gs2 = _grid(t, spiky, v, s)
    a = S.single_event_stat(gt, gf, gs, [3 / 24], step=STEP)
    b = S.single_event_stat(gt2, gf2, gs2, [3 / 24], step=STEP)
    sigma_cell = 1e-3 / math.sqrt(5)
    assert abs(float(a["baseline"][0, j] - b["baseline"][0, j])) < 0.2 * sigma_cell


def test_duration_shorter_than_a_cell_becomes_one_cell():
    t, f, v, s = synth(days=3.0, seed=5)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [6 / 1440], step=STEP)
    assert abs(float(out["dur_eff"][0]) - STEP) < 1e-15


def test_unknown_baseline_mode_raises():
    t, f, v, s = synth(days=2.0)
    gt, gf, gs = _grid(t, f, v, s)
    with pytest.raises(ValueError):
        S.single_event_stat(gt, gf, gs, [0.1], step=STEP, baseline="bogus")


def test_fold_at_recovers_depth_at_true_ephemeris():
    t, f, v, s = synth(days=20.0, seed=6)
    period, t0, depth = 350 * STEP, (100 + 0.5) * STEP, 1.5e-3      # events land on cell centres
    dur = 18.8 * STEP                                   # window is 19 cells; edges avoid sample times
    f = f * box(t, period, t0, dur, depth)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [19 * STEP], step=STEP)
    mes, d_hat, n_ev = S.fold_at(gt, out["dip"], out["sigma"], 0, period, t0)
    assert n_ev >= 7 and mes > 7
    se = d_hat / mes
    assert abs(d_hat - depth * 18.8 / 19) < 3 * se


def test_fold_at_needs_min_events():
    t, f, v, s = synth(days=3.0, seed=7)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [0.1], step=STEP)
    mes, d_hat, n_ev = S.fold_at(gt, out["dip"], out["sigma"], 0, 10.0, 1.5)
    assert math.isnan(mes) and n_ev < 2


def test_fold_search_recovers_injected_period_and_epoch():
    t, f, v, s = synth(days=12.0, seed=8)
    period, t0, depth, dur = 2.371, 0.913, 2.5e-3, 3 / 24
    f = f * box(t, period, t0, dur, depth)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [2 / 24, 3 / 24, 4 / 24], step=STEP)
    res = S.fold_search(gt, out["dip"], out["sigma"], out["dur_eff"], period_max=4.0)
    assert res["status"] == "ok"
    assert abs(res["period"] - period) / period < 0.01
    dt = ((res["t0"] - t0 + period / 2) % period) - period / 2
    assert abs(dt) < dur / 2
    assert res["mes"] > 10 and res["sde"] > 5


def test_fold_search_short_light_curve_returns_no_events():
    t, f, v, s = synth(days=0.9, seed=9)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [0.1], step=STEP, baseline="detrended")
    assert S.fold_search(gt, out["dip"], out["sigma"], out["dur_eff"])["status"] == "no_events"


def test_constant_flux_gives_no_events_not_inf():
    t, f, v, s = synth(days=6.0, sigma=0.0)
    gt, gf, gs = _grid(t, f, v, s)
    out = S.single_event_stat(gt, gf, gs, [0.1], step=STEP)
    assert not torch.isinf(out["ses"]).any()
    assert S.fold_search(gt, out["dip"], out["sigma"], out["dur_eff"])["status"] == "no_events"


def test_period_grid_spacing_and_empty_case():
    p = S.period_grid(20.0, STEP, 0.5, 10.0)
    ratio = float(p[1] / p[0])
    assert abs(ratio - (1 + STEP / 40.0)) < 1e-12 and float(p[-1]) <= 10.0
    assert S.period_grid(0.8, STEP, 0.5).numel() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cpu_gpu_parity():
    t, f, v, s = synth(days=8.0, seed=10)
    f = f * box(t, 1.9, 0.4, 3 / 24, 2e-3)
    gt, gf, gs = _grid(t, f, v, s)
    cpu = S.single_event_stat(gt, gf, gs, [3 / 24], step=STEP)
    gpu = S.single_event_stat(gt.cuda(), gf.cuda(), gs.cuda(), [3 / 24], step=STEP)
    a, b = cpu["ses"][0], gpu["ses"][0].cpu()
    both = torch.isfinite(a) & torch.isfinite(b)
    assert torch.equal(torch.isfinite(a), torch.isfinite(b))
    assert float((a[both] - b[both]).abs().max()) < 1e-4
    rc = S.fold_search(gt, cpu["dip"], cpu["sigma"], cpu["dur_eff"], period_max=4.0)
    rg = S.fold_search(gt.cuda(), gpu["dip"], gpu["sigma"], gpu["dur_eff"], period_max=4.0)
    assert abs(rc["period"] - rg["period"]) < 1e-9 and abs(rc["mes"] - rg["mes"]) < 1e-6



def test_normalize_segments_mean_gives_unit_mean_per_segment():
    rng = np.random.default_rng(0)
    f = torch.tensor(1.0 + np.abs(rng.normal(0, 1e-3, 1000)))          # positively skewed: mean != median
    s = torch.tensor(np.repeat([0, 1], 500))
    f = torch.where(s == 1, f * 1.5, f)
    v = torch.ones(1000, dtype=torch.bool)
    out = S.normalize_segments(f, v, s, how="mean")
    for k in (0, 1):
        x = out[s == k]
        assert abs(float(x.mean()) - 1.0) < 1e-12
        assert abs(float(x.median()) - 1.0) > 1e-5


def test_normalize_segments_rejects_unknown_how():
    t, f, v, s = synth()
    with pytest.raises(ValueError):
        S.normalize_segments(f, v, s, how="mode")

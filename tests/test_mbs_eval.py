"""Tests for benchmarks/mbs_eval.py fixes from the whole-branch review (E0 harness)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
X1_RUNS = ROOT / "benchmarks" / "results" / "x1_detection" / "runs.jsonl"

import mbs_eval as M  # noqa: E402
from tests.test_search import STEP, box, synth  # noqa: E402

from torchflat import search as S  # noqa: E402


def _grid(t, f, v, s):
    return S.bin_to_grid(t, S.normalize_segments(f, v, s), v, s, STEP)


def _inj(period=2.5, t0=0.7, t14_h=3.0, depth=1e-3):
    return {"P": period, "t0": t0, "t14_h": t14_h, "depth": depth}


@pytest.mark.skipif(not X1_RUNS.exists(), reason="needs local X1 results")
def test_tuning_set_disjoint_from_x1_runs():
    import x1_detection as X
    used = {r["tic"] for r in X._read_runs()}
    assert not ({s["tic"] for s in M.tuning_stars()} & used)


def test_known_snr_uses_the_given_shifts():
    t, f, v, s = synth(days=15.0, seed=11)
    inj = _inj()
    f = f * box(t, inj["P"], inj["t0"], inj["t14_h"] / 24, inj["depth"])
    grid = _grid(t, f, v, s)
    shifts = M.draw_shifts(inj, np.random.default_rng(0), 100)
    a = M.known_snr(grid, inj, M.CFG_DEFAULT, "masked", True, np.random.default_rng(1), shifts=shifts)
    b = M.known_snr(grid, inj, M.CFG_DEFAULT, "masked", True, np.random.default_rng(2), shifts=shifts)
    assert a["rand_mean"] == b["rand_mean"] and a["rand_sd"] == b["rand_sd"]


def test_known_snr_reports_noise_from_null_light_curve():
    t, f0, v, s = synth(days=15.0, seed=12)
    inj = _inj()
    f = f0 * box(t, inj["P"], inj["t0"], inj["t14_h"] / 24, inj["depth"])
    shifts = M.draw_shifts(inj, np.random.default_rng(0), 100)
    r = M.known_snr(_grid(t, f, v, s), inj, M.CFG_DEFAULT, "masked", True, None,
                    shifts=shifts, null_grid=_grid(t, f0, v, s))
    assert r["snr_null"] is not None and np.isfinite(r["snr_null"]) and r["snr_null"] > 5


def test_ratio_stats_bootstrap_ci_brackets_median():
    rng = np.random.default_rng(3)
    tics = np.repeat(np.arange(200), 2)
    ratios = np.exp(rng.normal(0.05, 0.1, tics.size))
    med, lo, hi = M.ratio_stats(ratios, tics, np.random.default_rng(4), n_boot=300)
    assert lo < med < hi
    assert abs(med - float(np.median(ratios))) < 1e-12
    assert hi - lo < 0.05


def test_paired_diff_stats_brackets_median_and_covers_zero_for_null():
    rng = np.random.default_rng(5)
    tics = np.repeat(np.arange(300), 2)
    a = rng.normal(0, 1, tics.size)
    med, lo, hi = M.paired_diff_stats(a + 0.5, a, tics, np.random.default_rng(6), n_boot=300)
    assert abs(med - 0.5) < 1e-12 and lo <= med <= hi
    balanced = np.tile([-0.1, 0.1], 300)             # every star has one +0.1 and one -0.1 difference
    med0, lo0, hi0 = M.paired_diff_stats(a + balanced, a, tics, np.random.default_rng(7), n_boot=300)
    assert abs(med0) < 1e-12 and lo0 <= 0 <= hi0


def test_predicted_change_paired_matches_constant_ratio_and_is_zero_at_unity():
    w = (-5.0, 2.0)
    snr = np.exp(np.linspace(np.log(3), np.log(10), 40))
    assert abs(M.predicted_change_paired(w, snr, np.ones(40))) < 1e-12
    assert abs(M.predicted_change_paired(w, snr, np.full(40, 1.07)) - M.predicted_gain(w, snr, 1.07)) < 1e-12
    g = np.ones(40)
    g[0] = -0.5                                       # variant S/N below zero on a noise-dominated injection
    val = M.predicted_change_paired(w, snr, g)
    assert np.isfinite(val) and val < 0


def test_mean_baseline_retention_removes_random_phase_offset():
    est = {"mes": 10.0, "depth": 1e-3, "rand_mean": 1.0}
    assert abs(M.retention_mean_baseline(est, 1e-3) - 0.9) < 1e-12
    assert M.retention_mean_baseline({"mes": None, "depth": 1e-3, "rand_mean": 1.0}, 1e-3) is None


def test_predicted_gain_is_zero_at_unity_and_increasing():
    w = (-5.0, 2.0)                           # logistic in ln(S/N): 50 % at S/N = e^2.5
    snr = np.exp(np.linspace(np.log(3), np.log(10), 50))
    assert abs(M.predicted_gain(w, snr, 1.0)) < 1e-12
    assert 0 < M.predicted_gain(w, snr, 1.05) < M.predicted_gain(w, snr, 1.10)

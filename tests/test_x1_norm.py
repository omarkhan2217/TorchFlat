"""E1 (normalisation-corrected X1): seg_renorm must support mean normalisation; median stays the default."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import x1_detection as X  # noqa: E402


def _skewed():
    rng = np.random.default_rng(0)
    x = 1.0 + np.abs(rng.normal(0, 1e-3, 1000))          # positively skewed: mean != median
    seg = np.repeat([0, 1], 500)
    x[500:] *= 1.5
    return x, seg, np.ones(1000, bool)


def test_default_is_median():
    assert X.NORM == "median"
    x, seg, m = _skewed()
    y = X.seg_renorm(x, seg, m)
    for s in (0, 1):
        assert abs(np.median(y[seg == s]) - 1) < 1e-12


def test_defaults_alpha_two_and_both_methods():
    assert X.ALPHA == 2.0 and X.TLS_METHODS == ("umi", "biweight")


def test_methods_filter_skips_tls_but_keeps_common_mask(monkeypatch, tmp_path):
    """With X1_METHODS=umi the biweight arm is still detrended (for the common mask) but not searched."""
    star = [r for r in X.build_sample() if r["role"] == "inj"][0]      # read sample.csv before redirecting OUT
    monkeypatch.setattr(X, "TLS_METHODS", ("umi",))
    monkeypatch.setattr(X, "OUT", tmp_path)            # job() saves null arrays under OUT: never into results/
    calls = []
    monkeypatch.setattr(X, "run_tls", lambda t, f, pmax: calls.append(1) or {"sde": 1.0, "period": 1.0, "t0": 0.0,
                                                                              "duration_d": 0.1, "depth": 0.0, "snr": 1.0, "top5": []})
    res = X.job((star, 3))
    assert res["status"] == "ok" and list(res["methods"]) == ["umi"] and len(calls) == 1


def test_mean_mode_gives_unit_mean_per_segment(monkeypatch):
    monkeypatch.setattr(X, "NORM", "mean")
    x, seg, m = _skewed()
    y = X.seg_renorm(x, seg, m)
    for s in (0, 1):
        assert abs(np.mean(y[seg == s]) - 1) < 1e-12
        assert abs(np.median(y[seg == s]) - 1) > 1e-5      # and it is not the median normalisation

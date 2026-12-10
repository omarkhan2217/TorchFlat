"""Task 7: vetting statistics (model-shift MS1-3, QLP sine, odd/even, duration plausibility) on the 10-min grid."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from torchflat import gpu_search as GS
from torchflat import vetting as VT

REPO = Path(__file__).resolve().parents[1]
STEP = GS.STEP


def grid(days=20.0):
    return (np.arange(int(days / STEP)) + 0.5) * STEP


def box(g, P, t0, D, depth):
    ph = ((g - t0 + P / 2) % P) - P / 2
    return -depth * (np.abs(ph) < D / 2)


def cand(P, t0, D, depth):
    return {"period": P, "t0": t0, "duration": D, "depth": depth}


def test_clean_box_transit_passes():
    g = grid()
    y = 1e-3 * np.random.default_rng(0).standard_normal(g.size) + box(g, 3.1, 0.7, 2.5 / 24, 4e-3)
    d = VT.vet(g, y[None], [[cand(3.1, 0.7, 2.5 / 24, 4e-3)]], 1.0, 4.4)[0][0]
    assert not VT.vetoed(d) and not d["sine"] and not d["ms"]


def test_flags_sinusoid_as_sine():
    g = grid()
    rng = np.random.default_rng(1)
    y = 5e-4 * rng.standard_normal(g.size) + 3e-3 * np.sin(2 * np.pi * g / 0.8)
    d = VT.vet(g, y[None], [[cand(0.8, 0.1, 0.1, 2e-3)]], 1.0, 4.4)[0][0]
    assert d["sine"] and VT.vetoed(d)


def test_duration_ratio_flags_impossible_duration():
    g = grid()
    y = 1e-3 * np.random.default_rng(2).standard_normal(g.size)
    d = VT.vet(g, y[None], [[cand(1.0, 0.3, 0.30, 1e-3)]], 1.0, 4.4)[0][0]      # 7 h at P = 1 d, sun-like star
    assert d["dur_ratio"] > 1.5 and d["dur"]
    d2 = VT.vet(g, y[None], [[cand(1.0, 0.3, 2 / 24, 1e-3)]], 1.0, 4.4)[0][0]
    assert d2["dur_ratio"] < 1.5 and not d2["dur"]


def test_oddeven_flags_alternating_depths():
    g = grid()
    P, t0, D = 2.0, 0.5, 2.5 / 24
    ev = np.round((g - t0) / P).astype(int)
    y = 5e-4 * np.random.default_rng(3).standard_normal(g.size) + box(g, P, t0, D, 4e-3) * np.where(ev % 2 == 0, 1.0, 0.3)
    d = VT.vet(g, y[None], [[cand(P, t0, D, 2.5e-3)]], 1.0, 4.4)[0][0]
    assert d["oddeven_sigma"] > 3 and d["oddeven"]


def _load_reference():
    p = REPO / ".superpowers" / "sdd" / "detection-research" / "lit"
    if not (p / "vet_probe.py").exists():
        pytest.skip("reference vet_probe.py not present")
    sys.path.insert(0, str(p))
    sys.path.insert(0, str(REPO / "benchmarks"))
    import vet_probe
    return vet_probe


def test_matches_reference_on_dev_lcs(monkeypatch):
    pytest.importorskip("wotan")
    vp = _load_reference()
    import x1_detection as X
    monkeypatch.setattr(X, "NORM", "mean")
    e1 = REPO / "benchmarks" / "results" / "x1_detection_meannorm" / "runs.jsonl"
    if not e1.exists():
        pytest.skip("no E1 results")
    rows = [r for r in map(json.loads, open(e1)) if r["status"] == "ok" and r["bin"].startswith("core")
            and r["methods"]["biweight"]["period"] and r["methods"]["biweight"]["depth"]]
    rng = np.random.default_rng(0)
    pick = [rows[i] for i in rng.choice(len(rows), 40, replace=False)]
    sample = {r["tic"]: r for r in X.build_sample()}
    flag_agree, ms1_diff, n = 0, [], 0
    for r in pick:
        star = sample[r["tic"]]
        t, f, valid, seg = X.load_lc(star["file"])
        if r["k"] < X.N_INJ:
            inj, model = X.make_injection(star, t, valid, np.random.default_rng([X.SEED, star["tic"], r["k"]]))
            f = f * model
        bw = X.detrend_biweight(t, f, valid)
        common = valid & np.isfinite(bw) & np.isfinite(X.detrend_umi(t, f, valid, seg))
        y = X.seg_renorm(bw, seg, common)
        m = r["methods"]["biweight"]
        tb, fb = X.bin_lc(t[common], y[common], seg[common])
        ref = vp.vet(tb, fb, m["period"], m["t0"], m["duration_d"])
        gt, res, _ = GS.grid_residual(t, y, common, seg)
        mine = VT.vet(gt, res[None], [[cand(m["period"], m["t0"], m["duration_d"], 1 - m["depth"])]],
                      star["radius"], star["logg"])[0][0]
        if ref is None:
            continue
        n += 1
        fr = vp.flags(ref)
        flag_agree += ((fr["MS"] or fr["SINE"]) == VT.vetoed(mine))
        ms1_diff.append(abs(ref["MS1"] - mine["MS1"]))
    assert n >= 35
    assert flag_agree / n >= 0.95, (flag_agree, n)
    assert np.nanmedian(ms1_diff) < 0.3


def test_matches_exovetter():
    pytest.importorskip("exovetter")
    pytest.skip("exovetter cross-check is informational; run manually when exovetter is installed")

"""Task 11 support: derive S1/S2/S3/S4 from one S4 pass, and the R2 veto-kill report."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import pipeline_eval as PE  # noqa: E402

INJ = {"P": 3.0, "t0": 1.0, "t14_h": 2.4, "snr_exp_realised": 8.0}


def c(it, sde, p, vetoed, period=3.0, t0=1.0):
    return {"iteration": it, "sde": sde, "pvalue": p, "vetoed": vetoed, "period": period, "t0": t0, "duration": 0.1,
            "score": 0.0 if vetoed else -np.log10(p) if p else sde}


def test_derive_stage_views_from_one_s4_pass():
    cands = [c(1, 9.0, 1e-3, False, period=7.7, t0=0.3), c(2, 12.0, 1e-5, True)]
    d = PE.derive_stages({"candidates": cands})
    assert [x["score"] for x in d["S1"]["candidates"]] == [9.0]                       # iteration 1, SDE
    assert [x["score"] for x in d["S2"]["candidates"]] == [9.0]                       # not vetoed
    assert d["S3"]["candidates"][0]["score"] == np.float64(3.0)                       # -log10(p)
    assert [x["score"] for x in d["S4"]["candidates"]] == [3.0, 0.0]                  # all iterations, veto -> 0
    d2 = PE.derive_stages({"candidates": [c(1, 9.0, None, True)]})
    assert d2["S2"]["candidates"][0]["score"] == 0.0 and d2["S3"]["candidates"][0]["score"] == 0.0


def test_collapse_over_derived_views_uses_any_matching_candidate():
    d = PE.derive_stages({"candidates": [c(1, 9.0, 1e-3, False, period=7.7, t0=0.3), c(2, 10.0, 1e-4, False)]})
    got = PE.collapse({"k": 0, "inj": INJ, **d["S4"]})
    assert got["period"] == 3.0 and got["score"] == 4.0
    got1 = PE.collapse({"k": 0, "inj": INJ, **d["S1"]})
    assert got1["period"] == 7.7                                                     # S1 only has iteration 1: no match


def test_veto_kill_report_counts_true_detections_per_bin():
    rows = []
    for i in range(40):                                                              # 40 injections, all detected at S1
        rows.append({"tic": i, "k": 0, "bin": "core[7,8)" if i < 20 else "core[8,9)", "inj": INJ,
                     "candidates": [c(1, 20.0, 1e-4, vetoed=(i in (3, 25, 26)))]})
    for i in range(100, 300):                                                        # nulls with SDE 3..8
        rows.append({"tic": i, "k": 3, "bin": "core[7,8)", "inj": None,
                     "candidates": [c(1, 3 + 5 * (i - 100) / 200, 0.5, False)]})
    rep = PE.veto_kills(rows)
    assert rep["overall"] == (3, 40) and rep["by_bin"]["core[7,8)"] == (1, 20) and rep["by_bin"]["core[8,9)"] == (2, 20)


def test_star_order_keeps_each_stars_keys_together_and_is_seeded():
    keys = [(t, k) for t in range(1, 21) for k in range(4)]
    a, b = PE.star_order(keys, seed=1), PE.star_order(keys, seed=1)
    assert a == b and sorted(a) == sorted(keys) and a != keys
    stars = [t for t, _ in a]
    assert all(stars[i] == stars[i - 1] or stars[i] not in stars[:i] for i in range(1, len(stars)))   # contiguous blocks


def test_analysis_universe_is_the_completed_star_prefix():
    keys = PE.star_order([(t, k) for t in range(1, 11) for k in range(2)], seed=2)
    rows = [{"tic": t, "k": k, "status": "ok"} for t, k in keys[:7]] + [{"tic": keys[8][0], "k": keys[8][1], "status": "ok"}]
    u = PE.analysis_universe(keys, rows)
    assert u == keys[:6]                                  # stars 0-2 complete; star 3 has one key done, one missing

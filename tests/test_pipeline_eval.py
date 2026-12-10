"""Task 5: pipeline evaluation harness (benchmarks/pipeline_eval.py)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import pipeline_eval as PE  # noqa: E402
import x1_detection as X  # noqa: E402

INJ = {"P": 3.0, "t0": 1.0, "t14_h": 2.4, "snr_exp_realised": 8.0}


def cand(score, period, t0, duration=0.1):
    return {"score": score, "period": period, "t0": t0, "duration": duration}


def test_match_uses_one_percent_period_and_half_t14_epoch():
    assert PE.matches(INJ, 3.02, 1.04)             # +0.7 % in P, 0.04 d < T14/2 = 0.05 d
    assert not PE.matches(INJ, 3.05, 1.0)          # 1.7 % off
    assert not PE.matches(INJ, 3.0, 1.06)          # epoch off by more than T14/2
    assert PE.matches(INJ, 3.0, 1.0 + 3.0 + 0.02)  # epoch is modulo the period
    assert not PE.matches(INJ, None, None)


def test_collapse_counts_any_candidate_match_for_injections():
    """R1: a lower-scoring second candidate that matches makes the injection detectable at its own score."""
    row = {"k": 0, "inj": INJ, "candidates": [cand(30.0, 7.7, 0.3), cand(12.0, 3.0, 1.0)]}
    c = PE.collapse(row)
    assert c["score"] == 12.0 and c["period"] == 3.0 and c["t0"] == 1.0
    row2 = {"k": 0, "inj": INJ, "candidates": [cand(30.0, 7.7, 0.3), cand(12.0, 5.0, 1.0)]}
    c2 = PE.collapse(row2)
    assert c2["score"] == 30.0 and c2["period"] == 7.7           # nothing matches: the top candidate


def test_collapse_null_score_is_best_candidate():
    row = {"k": 3, "inj": None, "candidates": [cand(5.0, 1.0, 0.0), cand(9.0, 2.0, 0.0)]}
    assert PE.collapse(row)["score"] == 9.0
    assert PE.collapse({"k": 3, "inj": None, "candidates": []})["score"] == 0.0


def test_missing_keys_reported():
    keys = [(i, 0) for i in range(10)]
    rows = [{"tic": i, "k": 0, "status": "ok"} for i in range(8)]
    rep = PE.missing_report(keys, rows)
    assert rep["missing"] == [(8, 0), (9, 0)] and rep["frac"] == pytest.approx(0.2) and rep["stop"]
    rows.append({"tic": 8, "k": 0, "status": "error", "error": "boom"})
    rep = PE.missing_report(keys, rows)
    assert rep["errors"] == [(8, 0)] and rep["missing"] == [(9, 0)]
    ok = PE.missing_report(keys, [{"tic": i, "k": 0, "status": "ok"} for i in range(10)])
    assert ok["frac"] == 0 and not ok["stop"]


def test_plan_uses_fresh_seeds(tmp_path, monkeypatch):
    monkeypatch.setitem(PE.CONFIGS, "t", ["tls_bw"])
    PE.plan("t", tmp_path, keys=[(1, 0), (1, 3)])
    j = json.loads((tmp_path / "t" / "jobs.json").read_text())
    assert j["seed"] == PE.SEED_DEV != X.SEED and j["keys"] == [[1, 0], [1, 3]] and j["arms"] == ["tls_bw"]
    assert PE.rng_for(1, 0).random() != np.random.default_rng([X.SEED, 1, 0]).random()
    assert PE.rng_for(1, 0).random() == PE.rng_for(1, 0).random()


def test_refuses_existing_results(tmp_path, monkeypatch):
    monkeypatch.setitem(PE.CONFIGS, "t", ["tls_bw"])
    PE.plan("t", tmp_path, keys=[(1, 0)])
    with pytest.raises(RuntimeError):
        PE.plan("t", tmp_path, keys=[(1, 0)])

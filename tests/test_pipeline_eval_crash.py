"""Review Focus 5: a natively crashed worker must not hang the run or vanish silently."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import pipeline_eval as PE  # noqa: E402
import x1_detection as X  # noqa: E402


def test_worker_crash_becomes_missing_key_and_stops_analysis(tmp_path, monkeypatch):
    if not PE.E1_RUNS.exists():
        pytest.skip("no E1 results")
    plugin = tmp_path / "crash_arm.py"
    plugin.write_text("import os\nimport pipeline_eval as PE\n\n@PE.arm('crash_arm')\ndef _a(ctx):\n"
                      "    if ctx['star']['tic'] == int(os.environ['PE_CRASH_TIC']):\n        os._exit(1)\n"
                      "    return PE.one(1.0, 1.0, 1.0, 0.1)\n")
    keys = PE.e1_keys()
    stars = list(dict.fromkeys(t for t, _ in keys))[:4]
    sel = [(t, 3) for t in stars if (t, 3) in set(keys)][:4]
    assert len(sel) >= 3
    monkeypatch.setitem(PE.CONFIGS, "crash", ["crash_arm"])
    monkeypatch.setenv("X1_NORM", "mean")
    monkeypatch.setattr(X, "NORM", "mean")
    monkeypatch.setenv("PE_ARM_PLUGIN", "crash_arm")
    monkeypatch.setenv("PE_CRASH_TIC", str(sel[1][0]))
    monkeypatch.syspath_prepend(str(tmp_path))                     # spawned workers inherit the parent sys.path
    PE.plan("crash", tmp_path, keys=sel)
    PE.run("crash", tmp_path, workers=2, timeout=40)              # must return, not hang
    rows = PE.read_rows(tmp_path / "crash" / "runs.jsonl")
    assert len(rows) == len(sel) - 1 and sel[1] not in {(r["tic"], r["k"]) for r in rows}
    with pytest.raises(SystemExit):
        PE.analyze("crash", tmp_path)
    rep = json.loads((tmp_path / "crash" / "missing_keys.json").read_text())
    assert rep["missing"] == [list(sel[1])] and rep["stop"]

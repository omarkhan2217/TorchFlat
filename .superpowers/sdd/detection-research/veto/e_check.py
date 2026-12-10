import sys; sys.path.insert(0,'.')
import numpy as np
from analysis import *
import vetostats as V
sample = V.load_sample()
rows = [r for r in X._read_runs() if r["status"]=="ok" and r["bin"].startswith("core")]
for m in M_:
    ri, rn = [], []
    for r in rows:
        x = r["methods"][m]
        if x["period"] is None or x["duration_d"] is None: continue
        ratio = x["duration_d"] / V.t14max(x["period"], 1 - (x["depth"] or 1), sample[r["tic"]])
        if r["k"] < 3 and match_of(x["period"], x["t0"], r["inj"]) and x["sde"] >= 7: ri.append(ratio)
        if r["k"] == 3 and x["sde"] >= 9: rn.append(ratio)
    ri, rn = np.array(ri), np.array(rn)
    print(m, f"matched SDE>=7 inj n={len(ri)} dur>1.5max {100*np.mean(ri>1.5):.1f}%  pctl50/95 {np.percentile(ri,[50,95]).round(2)} | nulls SDE>=9 n={len(rn)} dur>1.5max {100*np.mean(rn>1.5):.1f}%")

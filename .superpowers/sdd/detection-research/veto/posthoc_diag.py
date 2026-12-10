import sys; sys.path.insert(0,'.')
import numpy as np
from analysis import *
x1 = {(r["tic"], r["k"]): r for r in X._read_runs() if r["status"]=="ok" and r["bin"].startswith("core")}
si = read(HERE/"stats_inj.jsonl"); sn = read(HERE/"stats_nulls.jsonl")
def cov_chi(st, cmin):
    if st.get("mes") is None or not st.get("ev_err"): return None
    err = np.array(st["ev_err"]); d = np.array(st["ev_d"])
    n = (st["beta"]*st["sigma1"]/err)**2; cov = np.minimum(1, n/st["n_exp"])
    k = cov >= cmin
    if k.sum() < 2: return None
    w = 1/err[k]**2; db = np.sum(w*d[k])/np.sum(w)
    return np.sum((d[k]-db)**2*w)/(k.sum()-1), np.sum((d[k]-db)**2*w), k.sum()-1
for m in M_:
    t1 = X._threshold(np.array([x1[(r["tic"],3)]["methods"][m]["sde"] or 0 for r in sn]), 0.01)
    tru = [r["methods"][m]["top"] for r in si if (x1[(r["tic"],r["k"])]["methods"][m]["sde"] or 0) >= t1 and match_of(x1[(r["tic"],r["k"])]["methods"][m]["period"], x1[(r["tic"],r["k"])]["methods"][m]["t0"], x1[(r["tic"],r["k"])]["inj"])]
    nul = [r["methods"][m]["top"] for r in sn if (x1[(r["tic"],3)]["methods"][m]["sde"] or 0) >= 9]
    for lab, S in (("true det", tru), ("nulls SDE>=9", nul)):
        fb = [s for s in S if flags_v1(s)["b"]]
        still = [cov_chi(s, 0.75) for s in fb]
        still = [c for c in still if c is not None and c[0] > 3]
        mes = np.array([s["mes"] for s in fb]) if fb else np.array([np.nan])
        print(f"{m:8s} {lab:13s} n={len(S)} V1-b flagged {len(fb)}; median MES of flagged {np.nanmedian(mes):.1f}; still chi2/dof>3 with cov>=0.75 events only: {len(still)}")

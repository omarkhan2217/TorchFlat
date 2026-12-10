import sys, json, time
sys.path.insert(0, '.')
import numpy as np
import vetostats as V, x1_detection as X
sample = V.load_sample()
rows = [r for r in X._read_runs() if r["status"]=="ok" and r["bin"].startswith("core") and r["k"]==3]
rows = sorted(rows, key=lambda r: -r["methods"]["biweight"]["sde"])
t0=time.perf_counter()
for r in rows[:6] + rows[1500:1503]:
    res = V.null_job((r["tic"], r, sample[r["tic"]]))
    for m in ("biweight",):
        tp = res["methods"][m]["top"]
        print(r["tic"], m, "sde %.1f P %.3f D %.3f" % (tp["sde"], tp["P"], tp["D"]), "chk %.6f" % res["methods"][m]["sigma1_check"],
              {k: (round(tp[k],2) if isinstance(tp.get(k), float) else tp.get(k)) for k in ("beta","n_events","n_good","n_usable","mes","dominance","chi2","dof","mes_loo","oddeven","dur_ratio")},
              "snr_tls %.1f" % r["methods"][m]["snr"], "others", [(round(o["P"],2), round(o["sde"],1), round(o.get("mes") or 0,1)) for o in res["methods"][m]["others"]])
print("sec/lc", (time.perf_counter()-t0)/9)

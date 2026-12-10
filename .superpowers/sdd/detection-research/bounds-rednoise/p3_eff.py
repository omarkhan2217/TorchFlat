"""Upper-bound efficiency gain if every X1 injection's S/N were multiplied by its star's Wiener bound (at its T14),
via the X1 logistic (TLS-biweight, FAP 1 %). Also: the part attributable to beta>=1.5 stars only."""
import sys, json
import numpy as np
sys.path.insert(0, "D:/TorchFlat/benchmarks")
import x1_detection as X
B = {r["tic"]: r for r in json.load(open("p23_beta.json")) if "error" not in r}
rows = [r for r in X._read_runs() if r["status"] == "ok" and r["bin"].startswith("core")]
sde_i, sde_n, match, meta, tic_n = X._tables(rows, (("umi", "sde"), ("biweight", "sde")))
w = np.array([-10.22253435, 4.2088498])
lg = lambda x: 1 / (1 + np.exp(-(w[0] + w[1] * x)))
x = np.log(meta["snr"])
ns = np.array([30, 90, 180])
gain = np.array([np.exp(np.interp(np.log(t14 * 30), np.log(ns), np.log([B[t]["wiener"][str(n)] for n in ns])))
                 for t, t14 in zip(meta["tic"], meta["t14"])])
b3 = np.array([B[t]["beta"]["3"] for t in meta["tic"]])
reg = (meta["snr"] >= 3) & (meta["snr"] < 10)
for lab, g in [("wiener all stars", gain), ("wiener only beta3h>=1.5 stars", np.where(b3 >= 1.5, gain, 1.0)),
               ("wiener only beta3h<1.5 stars", np.where(b3 < 1.5, gain, 1.0)), ("wiener capped at 1.5", np.minimum(gain, 1.5))]:
    d = lg(x + np.log(g)) - lg(x)
    print(f"{lab:32s}: predicted eff gain all {100*d.mean():+.1f} pp, S/N3-10 {100*d[reg].mean():+.1f} pp; median g {np.median(g):.3f}")
print("injections on beta3h>=1.5 stars:", int((b3 >= 1.5).sum()), "of", len(b3), "; their FAP-1% eff now",
      round(100 * ((sde_i['biweight'] >= 14.952) & match['biweight'])[b3 >= 1.5].mean(), 1), "% vs others",
      round(100 * ((sde_i['biweight'] >= 14.952) & match['biweight'])[b3 < 1.5].mean(), 1), "%")

import sys; sys.path.insert(0,'.')
import numpy as np
from astropy.io import fits
from analysis import *
s = X.build_sample()[0]
d = fits.getdata(s["file"], 1)
q = np.array(d["QUALITY"]); t = np.array(d["TIME"])
dt = t[(q & 32) > 0]; dt = dt[np.isfinite(dt)]
grp = dt[np.concatenate([[True], np.diff(dt) > 0.1])]
print("desat (bit 32) times:", np.round(grp, 2), "spacing", np.round(np.diff(grp), 3))
rows = [r for r in X._read_runs() if r["status"]=="ok" and r["bin"].startswith("core") and r["k"]==3]
for m in M_:
    P = np.array([r["methods"][m]["period"] or 0 for r in rows]); sde = np.array([r["methods"][m]["sde"] or 0 for r in rows])
    sp = np.median(np.diff(grp))
    for lab, sel in (("SDE>=9", sde >= 9), ("SDE<7", sde < 7)):
        x = P[sel] / sp
        near = np.min(np.abs(x[:, None] - np.array([0.5, 1, 2, 3, 4, 5])[None]) / np.array([0.5, 1, 2, 3, 4, 5])[None], axis=1) < 0.01
        print(f"{m:8s} {lab:7s} n={sel.sum():4d} frac P within 1% of (0.5,1..5)x dump spacing {sp:.3f} d: {100*near.mean():.1f}%")

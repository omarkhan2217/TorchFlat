import sys; sys.path.insert(0,'.')
import numpy as np
from analysis import *
import vetostats as V
sample = V.load_sample()
rows = [r for r in X._read_runs() if r["status"]=="ok" and r["bin"].startswith("core")]
inj = [r for r in rows if r["k"] < 3]; nul = [r for r in rows if r["k"] == 3]
tic_i = np.array([r["tic"] for r in inj]); tic_n = np.array([r["tic"] for r in nul])
snr = np.array([r["inj"]["snr_exp_realised"] for r in inj]); REG = (snr >= 3) & (snr < 10); ALL = np.ones(len(inj), bool)
rng = np.random.default_rng(X.SEED)
def ratio(r, m):
    x = r["methods"][m]
    if x["period"] is None or x["duration_d"] is None: return np.inf
    return x["duration_d"] / V.t14max(x["period"], 1 - (x["depth"] or 1), sample[r["tic"]])
res = {}
for m in M_:
    sde_i = np.array([r["methods"][m]["sde"] or 0 for r in inj]); sde_n = np.array([r["methods"][m]["sde"] or 0 for r in nul])
    match = np.array([match_of(r["methods"][m]["period"], r["methods"][m]["t0"], r["inj"]) for r in inj])
    ei = np.array([ratio(r, m) for r in inj]) > 1.5; en = np.array([ratio(r, m) for r in nul]) > 1.5
    base = (sde_i, match, sde_n); ev = (np.where(ei, NEG, sde_i), match, np.where(en, NEG, sde_n))
    res[m] = ev
    for fap in (0.01, 0.05):
        d0, t0 = eff_table(*base, fap); d1, t1 = eff_table(*ev, fap)
        b_, c_ = int((d1 & ~d0).sum()), int((~d1 & d0).sum())
        print(f"{m:8s} FAP{fap:.2f} thr {t0:.2f}->{t1:.2f}  eff all {100*d0.mean():.1f}->{100*d1.mean():.1f}  S/N3-10 {100*d0[REG].mean():.1f}->{100*d1[REG].mean():.1f}  +{b_}/-{c_} McN p {mcnemar(b_,c_):.2g}")
    for fap in (0.01, 0.05):
        for lab, sel in (("all", ALL), ("reg", REG)):
            p = boot_diff([ev, base], tic_i, tic_n, sel, fap, rng, 500)
            print(f"   boot e-only minus X1, FAP{fap:.2f} {lab}: {p[0]:+.1f} [{p[1]:+.1f},{p[2]:+.1f}] pp")
    print(f"   true matched SDE>=thr1 killed by (e): {100*np.mean(ei[(sde_i>=eff_table(*base,0.01)[1]) & match]):.2f}%  nulls SDE>=thr1 killed: {100*np.mean(en[sde_n>=eff_table(*base,0.01)[1]]):.1f}%")
for lab, sel in (("all", ALL), ("reg", REG)):
    p = boot_diff([res["umi"], res["biweight"]], tic_i, tic_n, sel, 0.01, rng, 500)
    print(f"UMI - BW after (e), FAP1 {lab}: {p[0]:+.1f} [{p[1]:+.1f},{p[2]:+.1f}]")

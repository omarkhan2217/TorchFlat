import sys; sys.path.insert(0, '.')
import numpy as np
from analysis import *
rows = [r for r in X._read_runs() if r["status"] == "ok" and r["bin"].startswith("core")]
inj = [r for r in rows if r["k"] < 3]; nul = [r for r in rows if r["k"] == 3]
print(len(inj), len(nul))
tic_i = np.array([r["tic"] for r in inj]); tic_n = np.array([r["tic"] for r in nul])
snr = np.array([r["inj"]["snr_exp_realised"] for r in inj]); reg = (snr >= 3) & (snr < 10)
g = lambda rs, m, k: np.array([(r["methods"][m][k] if r["methods"][m][k] is not None else NEG) for r in rs])
rng = np.random.default_rng(1)
for m in M_:
    sde_i, sde_n, s_i, s_n = g(inj, m, "sde"), g(nul, m, "sde"), g(inj, m, "snr"), g(nul, m, "snr")
    match = np.array([match_of(r["methods"][m]["period"], r["methods"][m]["t0"], r["inj"]) for r in inj])
    print(f"--- {m}: null frac SDE>=7 {np.mean(sde_n>=7):.3f}; among those TLS snr median {np.median(s_n[sde_n>=7]):.2f}; "
          f"null snr pctl 50/90/99 {np.percentile(s_n,[50,90,99]).round(2)}; matched inj snr median {np.median(s_i[match]):.2f}")
    rules = {"SDE (X1)": (sde_i, sde_n),
             "h1 TLS-snr alone": (s_i, s_n),
             "h2 SDE>=7 & snr>=t": (np.where(sde_i >= 7, s_i, NEG), np.where(sde_n >= 7, s_n, NEG)),
             "h3 snr>=7.1 & SDE>=t": (np.where(s_i >= 7.1, sde_i, NEG), np.where(s_n >= 7.1, sde_n, NEG))}
    for fap in (0.01, 0.05):
        base = None
        for name, (si, sn) in rules.items():
            det, t = eff_table(si, match, sn, fap)
            if base is None: base = det
            b_, c_ = int((det & ~base).sum()), int((~det & base).sum())
            line = f"FAP{fap:.2f} {name:22s} thr {t:7.2f}  eff all {100*det.mean():5.1f}  S/N3-10 {100*det[reg].mean():5.1f}  gained/lost vs SDE {b_}/{c_} McN p {mcnemar(b_, c_):.2g}"
            if name != "SDE (X1)" and fap == 0.01:
                pa = boot_diff([(si, match, sn), (sde_i, match, sde_n)], tic_i, tic_n, np.ones(len(inj), bool), fap, rng, 300)
                pr = boot_diff([(si, match, sn), (sde_i, match, sde_n)], tic_i, tic_n, reg, fap, rng, 300)
                line += f"  diff all {pa[0]:+.1f} [{pa[1]:+.1f},{pa[2]:+.1f}] reg {pr[0]:+.1f} [{pr[1]:+.1f},{pr[2]:+.1f}]"
            print(line)

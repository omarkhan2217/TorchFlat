"""Part 4: detection prize vs how far the FAP-1% SDE threshold can be lowered; anatomy of high-SDE nulls."""
import sys, json
import numpy as np
sys.path.insert(0, "D:/TorchFlat/benchmarks")
import x1_detection as X

rows = [r for r in X._read_runs() if r["status"] == "ok" and r["bin"].startswith("core")]
arms = (("umi", "sde"), ("biweight", "sde"))
sde_i, sde_n, match, meta, tic_n = X._tables(rows, arms)
nul = [r for r in rows if r["k"] == X.N_INJ]
print("injections", len(meta["snr"]), "nulls", len(tic_n))
regime = (meta["snr"] >= 3) & (meta["snr"] < 10)
out = {}
for m in ("biweight", "umi"):
    sn = np.sort(sde_n[m])[::-1]
    def thr_at(fap):
        return X._threshold(sde_n[m], fap)
    def eff(t, sel=None):
        d = (sde_i[m] >= t) & match[m]
        return float(d.mean()) if sel is None else float(d[sel].mean())
    print(f"\n== {m} ==")
    print("null SDE quantiles: " + ", ".join(f"q{q}={np.percentile(sde_n[m], q):.2f}" for q in (50, 80, 90, 95, 99, 99.5)))
    print("match-only ceiling (period+epoch match regardless of SDE): all %.3f, snr3-10 %.3f" % (match[m].mean(), match[m][regime].mean()))
    rows_k = []
    for k in (1, 1.5, 2, 3, 5, 7, 10, 20, 21.3, 50, 100):
        fap_needed = 0.01 * k
        t = thr_at(min(fap_needed, 0.999)) if fap_needed < 1 else 0.0
        e_all, e_reg = eff(t), eff(t, regime)
        rows_k.append({"k": k, "thr": t, "eff_all": e_all, "eff_snr3_10": e_reg})
        print(f"tail suppressed x{k:>5}: threshold SDE {t:6.2f}  eff all {100*e_all:5.1f}%  S/N3-10 {100*e_reg:5.1f}%")
    rows_t = []
    for t in (20, 17, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6):
        fap = float(np.mean(sde_n[m] >= t))
        rows_t.append({"thr": t, "null_fap": fap, "k_needed_for_fap1": fap / 0.01, "eff_all": eff(t), "eff_snr3_10": eff(t, regime)})
        print(f"threshold SDE {t:>4}: null FAP {100*fap:5.2f}% -> suppression needed x{fap/0.01:5.1f}; eff all {100*eff(t):5.1f}%  S/N3-10 {100*eff(t, regime):5.1f}%")
    # efficiency by S/N bins at a few thresholds
    edges = [2, 3, 5, 7, 10, 15, 20, 30]
    tab = {}
    for t in (thr_at(0.01), 12.0, 9.0, 7.0):
        tab[f"{t:.2f}"] = [float(((sde_i[m] >= t) & match[m])[(meta["snr"] >= a) & (meta["snr"] < b)].mean()) for a, b in zip(edges[:-1], edges[1:])]
    print("eff by expected-S/N bin", edges, json.dumps({k: [round(x, 3) for x in v] for k, v in tab.items()}))
    out[m] = {"by_k": rows_k, "by_thr": rows_t, "by_snr": {"edges": edges, "eff": tab}}

# anatomy of the null tail (biweight)
m = "biweight"
per = np.array([r["methods"][m]["period"] or np.nan for r in nul])
t0s = np.array([r["methods"][m]["t0"] or np.nan for r in nul])
dur = np.array([r["methods"][m]["duration_d"] or np.nan for r in nul])
pmax = np.array([r["pmax"] for r in nul])
tm = np.array([r["tmag"] for r in nul])
s = sde_n[m]
hi = s >= 14.95
print(f"\nnull tail: {hi.sum()} nulls with biweight SDE >= 14.95; {np.sum(s>=9)} with >= 9")
for lab, sel in [("SDE>=14.95", hi), ("9<=SDE<14.95", (s >= 9) & ~hi), ("SDE<9", s < 9)]:
    print(f"  {lab}: n={sel.sum()}, period median {np.nanmedian(per[sel]):.2f} d, frac P>0.8*pmax {np.mean(per[sel] > 0.8 * pmax[sel]):.2f}, "
          f"frac P<1 d {np.mean(per[sel] < 1):.2f}, duration median {24*np.nanmedian(dur[sel]):.2f} h, Tmag median {np.median(tm[sel]):.2f}")
# period histogram of high-SDE nulls
h, e = np.histogram(np.log10(per[s >= 9]), bins=np.linspace(np.log10(0.5), np.log10(14), 15))
print("  log-period histogram of SDE>=9 nulls:", [(round(10 ** e[i], 2), int(h[i])) for i in range(len(h))])
# epoch clustering (common-mode systematics): mid-transit times of the single strongest event
# count how many of the high-SDE nulls share a transit time within 0.1 d with >= 5 other high-SDE nulls
ev = []
for i in np.where(s >= 9)[0]:
    P, T0 = per[i], t0s[i]
    if not np.isfinite(P):
        continue
    k0 = np.arange(np.ceil((1325.3 - T0) / P), np.floor((1353.2 - T0) / P) + 1)
    ev.append(T0 + k0 * P)
allev = np.concatenate(ev)
hist, be = np.histogram(allev, bins=np.arange(1325.0, 1354.0, 0.1))
top = np.argsort(hist)[::-1][:12]
print("  busiest 0.1-d bins of predicted transit times (SDE>=9 nulls):", [(round(be[i], 2), int(hist[i])) for i in top])
print("  mean per 0.1-d bin", hist.mean().round(2))
# per-star tail concentration: nulls from injection stars vs null-only
roles = np.array([r["role"] for r in nul])
print("  SDE>=14.95 by role:", {k: int(np.sum(hi & (roles == k))) for k in np.unique(roles)}, "totals", {k: int(np.sum(roles == k)) for k in np.unique(roles)})
for a, b in [(7, 9), (9, 11), (11, 13), (13, 15)]:
    sel = (tm >= a) & (tm < b)
    print(f"  Tmag [{a},{b}): nulls {sel.sum()}, frac SDE>=14.95 {np.mean(hi[sel]):.3f}, frac >=9 {np.mean(s[sel] >= 9):.3f}")
json.dump(out, open("D:/TorchFlat/.superpowers/sdd/detection-research/bounds-rednoise/p4_prize.json", "w"), indent=1)

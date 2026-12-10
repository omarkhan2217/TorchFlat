"""Part 4d (exploratory, uses only X1 runs.jsonl): statistics that could suppress the real-star null tail.
 - bw          : biweight SDE (baseline)
 - min_sde     : min(SDE_bw, SDE_umi) with the two top periods agreeing within 1 % (else 0): detrender consensus
 - bw & snr>=s : SDE_bw threshold plus a TLS-SNR floor s (s chosen by 2-fold star CV)
Each statistic's threshold is re-derived from the nulls at FAP 1 % (and 0.5-5 %); detection needs the X1 match.
"""
import sys, json
import numpy as np
sys.path.insert(0, "D:/TorchFlat/benchmarks")
import x1_detection as X

rows = [r for r in X._read_runs() if r["status"] == "ok" and r["bin"].startswith("core")]
inj = [r for r in rows if r["k"] < X.N_INJ]
nul = [r for r in rows if r["k"] == X.N_INJ]
sde_i, sde_n, match, meta, tic_n = X._tables(rows, (("umi", "sde"), ("biweight", "sde")))
regime = (meta["snr"] >= 3) & (meta["snr"] < 10)


def g(r, m, k):
    v = r["methods"][m].get(k)
    return v if v is not None else np.nan


def arr(R, m, k):
    return np.array([g(r, m, k) for r in R], float)


P_bw_i, P_um_i, P_bw_n, P_um_n = arr(inj, "biweight", "period"), arr(inj, "umi", "period"), arr(nul, "biweight", "period"), arr(nul, "umi", "period")
agree_i = np.abs(P_bw_i / P_um_i - 1) < 0.01
agree_n = np.abs(P_bw_n / P_um_n - 1) < 0.01
snr_i, snr_n = np.nan_to_num(arr(inj, "biweight", "snr")), np.nan_to_num(arr(nul, "biweight", "snr"))
stats = {
    "bw": (sde_i["biweight"], sde_n["biweight"], match["biweight"]),
    "umi": (sde_i["umi"], sde_n["umi"], match["umi"]),
    "max_sde": (np.maximum(sde_i["biweight"], sde_i["umi"]), np.maximum(sde_n["biweight"], sde_n["umi"]),
                np.where(sde_i["biweight"] >= sde_i["umi"], match["biweight"], match["umi"])),
    "min_sde_agree": (np.where(agree_i, np.minimum(sde_i["biweight"], sde_i["umi"]), 0), np.where(agree_n, np.minimum(sde_n["biweight"], sde_n["umi"]), 0),
                      match["biweight"] & agree_i),
    "mean_sde_agree": (np.where(agree_i, 0.5 * (sde_i["biweight"] + sde_i["umi"]), 0), np.where(agree_n, 0.5 * (sde_n["biweight"] + sde_n["umi"]), 0),
                       match["biweight"] & agree_i),
}
print(f"nulls with bw/umi top periods agreeing: {agree_n.mean():.3f}; injections: {agree_i.mean():.3f}; "
      f"among bw-SDE>=14.95 nulls: {agree_n[sde_n['biweight'] >= 14.95].mean():.3f}")
out = {}
for name, (si, sn, mt) in stats.items():
    line = {}
    for fap in (0.005, 0.01, 0.02, 0.05):
        t = X._threshold(sn, fap)
        d = (si >= t) & mt
        line[fap] = (t, d.mean(), d[regime].mean())
    out[name] = {str(k): v for k, v in line.items()}
    print(f"{name:15s} " + "  ".join(f"FAP{100*f:.1f}%: thr {v[0]:5.2f} eff {100*v[1]:4.1f}% (S/N3-10 {100*v[2]:4.1f}%)" for f, v in line.items()))

# SNR floor with CV
rng = np.random.default_rng(5)
stars = np.unique(np.concatenate([meta["tic"], tic_n]))
diffs, chosen = [], []
for rep in range(50):
    half = set(rng.choice(stars, len(stars) // 2, replace=False).tolist())
    trn_n = np.array([t in half for t in tic_n]); trn_i = np.array([t in half for t in meta["tic"]])
    best = None
    for s in np.arange(0, 12.1, 0.5):
        sn = np.where(snr_n >= s, sde_n["biweight"], 0)
        si = np.where(snr_i >= s, sde_i["biweight"], 0)
        t = X._threshold(sn[trn_n], 0.01)
        e = ((si[trn_i] >= t) & match["biweight"][trn_i]).mean()
        if best is None or e > best[0]:
            best = (e, s)
    s = best[1]; chosen.append(s)
    sn = np.where(snr_n >= s, sde_n["biweight"], 0); si = np.where(snr_i >= s, sde_i["biweight"], 0)
    t = X._threshold(sn[trn_n], 0.01); t0 = X._threshold(sde_n["biweight"][trn_n], 0.01)
    e1 = ((si[~trn_i] >= t) & match["biweight"][~trn_i]).mean(); e0 = ((sde_i["biweight"][~trn_i] >= t0) & match["biweight"][~trn_i]).mean()
    f1 = (sn[~trn_n] >= t).mean(); f0 = (sde_n["biweight"][~trn_n] >= t0).mean()
    diffs.append((e1 - e0, f1, f0))
d = np.array(diffs)
print(f"\nTLS-SNR floor (CV, 50 x 2-fold): chosen s median {np.median(chosen)} (range {min(chosen)}-{max(chosen)}); "
      f"test eff gain {100*d[:,0].mean():+.1f} pp (sd {100*d[:,0].std():.1f}); test FAP with floor {100*d[:,1].mean():.2f}% vs global {100*d[:,2].mean():.2f}%")
for s in (5, 6, 7, 8):
    sn = np.where(snr_n >= s, sde_n["biweight"], 0); si = np.where(snr_i >= s, sde_i["biweight"], 0)
    t = X._threshold(sn, 0.01)
    dd = (si >= t) & match["biweight"]
    print(f"  in-sample SNR>={s}: thr {t:.2f} eff {100*dd.mean():.1f}% (S/N3-10 {100*dd[regime].mean():.1f}%)")
# combine consensus + snr floor
sn = np.where(snr_n >= 7, stats["min_sde_agree"][1], 0); si = np.where(snr_i >= 7, stats["min_sde_agree"][0], 0)
t = X._threshold(sn, 0.01); dd = (si >= t) & stats["min_sde_agree"][2]
print(f"  min_sde_agree & SNR>=7: thr {t:.2f} eff {100*dd.mean():.1f}% (S/N3-10 {100*dd[regime].mean():.1f}%)")
json.dump(out, open("D:/TorchFlat/.superpowers/sdd/detection-research/bounds-rednoise/p4_consensus.json", "w"), indent=1)

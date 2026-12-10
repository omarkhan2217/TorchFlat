"""Star-cluster bootstrap (thresholds re-derived per resample, as X1 analyze does) for candidate statistics vs biweight SDE:
paired efficiency difference at FAP 1 % and averaged over FAP 0.5-5 % (X1's pre-registered partial ROC)."""
import sys, json
import numpy as np
sys.path.insert(0, "D:/TorchFlat/benchmarks")
sys.path.insert(0, "D:/TorchFlat/.superpowers/sdd/detection-research/bounds-rednoise")
import x1_detection as X
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    import p4_consensus as C

FAPS = np.linspace(0.005, 0.05, 10)
base = C.stats["bw"]
snr_floor = (np.where(C.snr_i >= 6, base[0], 0), np.where(C.snr_n >= 6, base[1], 0), base[2])
cands = {"min_sde_agree": C.stats["min_sde_agree"], "mean_sde_agree": C.stats["mean_sde_agree"], "bw_snr>=6": snr_floor,
         "umi": C.stats["umi"]}
tic_i, tic_n = C.meta["tic"], C.tic_n
regime = C.regime
si_ = {t: np.where(tic_i == t)[0] for t in np.unique(tic_i)}
sn_ = {t: np.where(tic_n == t)[0] for t in np.unique(tic_n)}


def eff(stat, ii, nn, fap, sel):
    si, sn, mt = stat
    t = X._threshold(sn[nn], fap)
    d = ((si[ii] >= t) & mt[ii])[sel[ii]]
    return d.mean()


def summary(stat, ii, nn, sel):
    return eff(stat, ii, nn, 0.01, sel), np.mean([eff(stat, ii, nn, f, sel) for f in FAPS])


rng = np.random.default_rng(99)
allsel = np.ones(len(tic_i), bool)
out = {}
for name, st in cands.items():
    res = {}
    for selname, sel in (("all", allsel), ("snr3-10", regime)):
        ai, an = np.arange(len(tic_i)), np.arange(len(tic_n))
        p1, pr = summary(st, ai, an, sel)
        b1, br = summary(base, ai, an, sel)
        boots = []
        for _ in range(300):
            ii = np.concatenate([si_[t] for t in rng.choice(list(si_), len(si_))])
            nn = np.concatenate([sn_[t] for t in rng.choice(list(sn_), len(sn_))])
            a1, ar = summary(st, ii, nn, sel); c1, cr = summary(base, ii, nn, sel)
            boots.append((a1 - c1, ar - cr))
        bo = 100 * np.array(boots)
        res[selname] = {"fap1_diff_pp": 100 * (p1 - b1), "fap1_ci": np.percentile(bo[:, 0], [2.5, 97.5]).tolist(),
                        "proc_diff_pp": 100 * (pr - br), "proc_ci": np.percentile(bo[:, 1], [2.5, 97.5]).tolist(),
                        "eff_fap1": 100 * p1, "eff_fap1_bw": 100 * b1, "proc": 100 * pr, "proc_bw": 100 * br}
        r = res[selname]
        print(f"{name:15s} {selname:8s}: FAP1 {r['eff_fap1']:.1f} vs {r['eff_fap1_bw']:.1f} -> {r['fap1_diff_pp']:+.1f} pp "
              f"[{r['fap1_ci'][0]:+.1f},{r['fap1_ci'][1]:+.1f}];  pROC(0.5-5%) {r['proc']:.1f} vs {r['proc_bw']:.1f} -> "
              f"{r['proc_diff_pp']:+.1f} pp [{r['proc_ci'][0]:+.1f},{r['proc_ci'][1]:+.1f}]", flush=True)
    out[name] = res
json.dump(out, open("D:/TorchFlat/.superpowers/sdd/detection-research/bounds-rednoise/p4_boot.json", "w"), indent=1)

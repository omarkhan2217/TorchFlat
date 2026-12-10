"""Part 4c: can a star-dependent SDE threshold (stratified by a per-star noise statistic) buy part of the prize?

Strata: quantile bins of a per-star statistic x computed on the star's null light curve (beta(1h), beta(3h), Tmag).
Thresholds per stratum are chosen to maximise injection efficiency subject to total null FAP = 1 %
(Lagrangian: each stratum's threshold maximises E_s(t) - lam * F_s(t); lam tuned to hit the FAP budget).
Honest estimate: 2-fold star-split cross-validation repeated 50x (thresholds fitted on half the stars'
nulls + injections, evaluated on the other half), vs the global FAP-1 % threshold fitted/evaluated the same way.
Caveat: x comes from the star's NULL light curve (the searched injected light curve would differ slightly)."""
import sys, json
import numpy as np
sys.path.insert(0, "D:/TorchFlat/benchmarks")
import x1_detection as X

HERE = "D:/TorchFlat/.superpowers/sdd/detection-research/bounds-rednoise"
B = {r["tic"]: r for r in json.load(open(f"{HERE}/p23_beta.json")) if "error" not in r}
rows = [r for r in X._read_runs() if r["status"] == "ok" and r["bin"].startswith("core")]
sde_i, sde_n, match, meta, tic_n = X._tables(rows, (("umi", "sde"), ("biweight", "sde")))
m = "biweight"
null_by_tic = {r["tic"]: r for r in rows if r["k"] == X.N_INJ}
feat = {
    "beta1h": lambda t: B[t]["beta"]["1"],
    "beta3h": lambda t: B[t]["beta"]["3"],
    "tmag": lambda t: null_by_tic[t]["tmag"],
    "sigma1_over_cdpp": None,
}
TGRID = np.arange(5.0, 40.0, 0.05)


def fit_thresholds(xn, sn, xi, di_sde, di_match, edges, fap=0.01):
    """Per-stratum thresholds maximising sum of detections s.t. total null exceedances <= fap * n_null."""
    K = len(edges) - 1
    sn_s = [sn[(xn >= edges[k]) & (xn < edges[k + 1])] for k in range(K)]
    inj_s = [(di_sde[(xi >= edges[k]) & (xi < edges[k + 1])], di_match[(xi >= edges[k]) & (xi < edges[k + 1])]) for k in range(K)]
    F = [np.array([(s >= t).sum() for t in TGRID]) for s in sn_s]                 # null exceedance counts
    E = [np.array([((a >= t) & b).sum() for t in TGRID]) for a, b in inj_s]       # detections
    budget = int(np.floor(fap * len(sn)))
    best = None
    for lam in np.concatenate([np.linspace(0, 5, 101), np.linspace(5, 200, 100)]):
        idx = [int(np.argmax(E[k] - lam * F[k] - 1e-6 * np.arange(len(TGRID))[::-1])) for k in range(K)]
        nfa = sum(F[k][idx[k]] for k in range(K))
        if nfa <= budget:
            det = sum(E[k][idx[k]] for k in range(K))
            if best is None or det > best[0]:
                best = (det, [float(TGRID[i]) for i in idx])
    return best[1]


def apply(x, s, match_, edges, thr):
    k = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(thr) - 1)
    return (s >= np.array(thr)[k]) & (match_ if match_ is not None else True)


rng = np.random.default_rng(11)
stars = np.unique(np.concatenate([meta["tic"], tic_n]))
out = {}
regime = (meta["snr"] >= 3) & (meta["snr"] < 10)
for name in ("beta1h", "beta3h", "tmag"):
    f = feat[name]
    xn = np.array([f(t) if t in B else np.nan for t in tic_n])
    xi = np.array([f(t) if t in B else np.nan for t in meta["tic"]])
    okn, oki = np.isfinite(xn), np.isfinite(xi)
    for K in (2, 3, 4):
        res = {"glob_eff": [], "strat_eff": [], "glob_fap": [], "strat_fap": [], "glob_reg": [], "strat_reg": []}
        for rep in range(50):
            half = set(rng.choice(stars, len(stars) // 2, replace=False).tolist())
            trn_n = okn & np.array([t in half for t in tic_n]); tst_n = okn & ~np.array([t in half for t in tic_n])
            trn_i = oki & np.array([t in half for t in meta["tic"]]); tst_i = oki & ~np.array([t in half for t in meta["tic"]])
            edges = np.quantile(xn[trn_n], np.linspace(0, 1, K + 1)); edges[0], edges[-1] = -np.inf, np.inf
            thr = fit_thresholds(xn[trn_n], sde_n[m][trn_n], xi[trn_i], sde_i[m][trn_i], match[m][trn_i], edges)
            g = X._threshold(sde_n[m][trn_n], 0.01)
            res["strat_eff"].append(apply(xi[tst_i], sde_i[m][tst_i], match[m][tst_i], edges, thr).mean())
            res["strat_fap"].append(apply(xn[tst_n], sde_n[m][tst_n], None, edges, thr).mean())
            res["strat_reg"].append(apply(xi[tst_i & regime], sde_i[m][tst_i & regime], match[m][tst_i & regime], edges, thr).mean())
            res["glob_eff"].append(((sde_i[m][tst_i] >= g) & match[m][tst_i]).mean())
            res["glob_fap"].append((sde_n[m][tst_n] >= g).mean())
            res["glob_reg"].append(((sde_i[m][tst_i & regime] >= g) & match[m][tst_i & regime]).mean())
        r = {k: float(np.mean(v)) for k, v in res.items()}
        d = np.array(res["strat_eff"]) - np.array(res["glob_eff"])
        r["diff_pp"] = float(100 * d.mean()); r["diff_pp_sd"] = float(100 * d.std())
        out[f"{name}_K{K}"] = r
        print(f"{name:7s} K={K}: test eff strat {100*r['strat_eff']:.1f}% vs global {100*r['glob_eff']:.1f}% "
              f"(diff {r['diff_pp']:+.1f} pp, sd over splits {r['diff_pp_sd']:.1f}); test FAP strat {100*r['strat_fap']:.2f}% "
              f"global {100*r['glob_fap']:.2f}%; S/N3-10 {100*r['strat_reg']:.1f}% vs {100*r['glob_reg']:.1f}%")
# in-sample thresholds on all data, beta1h K=3, for the record
xn = np.array([B[t]["beta"]["1"] for t in tic_n]); xi = np.array([B[t]["beta"]["1"] for t in meta["tic"]])
edges = np.quantile(xn, [0, 1 / 3, 2 / 3, 1]); edges[0], edges[-1] = -np.inf, np.inf
thr = fit_thresholds(xn, sde_n[m], xi, sde_i[m], match[m], edges)
print("in-sample beta1h K=3 edges", np.round(edges, 3).tolist(), "thresholds", thr,
      "per-stratum null FAP", [float(np.mean(sde_n[m][(xn >= edges[k]) & (xn < edges[k + 1])] >= thr[k])) for k in range(3)])
json.dump(out, open(f"{HERE}/p4_strat.json", "w"), indent=1)

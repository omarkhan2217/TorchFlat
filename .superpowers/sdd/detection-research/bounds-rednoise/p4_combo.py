"""CV: TLS-SNR>=6 floor combined with beta(1h)-stratified thresholds (same CV protocol as p4_strat)."""
import sys, json, contextlib, io
import numpy as np
sys.path.insert(0, "D:/TorchFlat/benchmarks"); sys.path.insert(0, ".")
import x1_detection as X
with contextlib.redirect_stdout(io.StringIO()):
    import p4_consensus as C
from p4_strat import fit_thresholds, apply, B
sde_i, sde_n, match, meta, tic_n = C.sde_i, C.sde_n, C.match, C.meta, C.tic_n
si = np.where(C.snr_i >= 6, sde_i["biweight"], 0); sn = np.where(C.snr_n >= 6, sde_n["biweight"], 0); mt = match["biweight"]
xn = np.array([B[t]["beta"]["1"] for t in tic_n]); xi = np.array([B[t]["beta"]["1"] for t in meta["tic"]])
reg = C.regime
rng = np.random.default_rng(12)
stars = np.unique(np.concatenate([meta["tic"], tic_n]))
for K in (1, 3, 4):
    R = []
    for rep in range(40):
        half = set(rng.choice(stars, len(stars) // 2, replace=False).tolist())
        trn_n = np.array([t in half for t in tic_n]); trn_i = np.array([t in half for t in meta["tic"]])
        g = X._threshold(sde_n["biweight"][trn_n], 0.01)
        base = ((sde_i["biweight"][~trn_i] >= g) & mt[~trn_i])
        if K == 1:
            t = X._threshold(sn[trn_n], 0.01); d = (si[~trn_i] >= t) & mt[~trn_i]; fa = (sn[~trn_n] >= t).mean()
        else:
            edges = np.quantile(xn[trn_n], np.linspace(0, 1, K + 1)); edges[0], edges[-1] = -np.inf, np.inf
            thr = fit_thresholds(xn[trn_n], sn[trn_n], xi[trn_i], si[trn_i], mt[trn_i], edges)
            d = apply(xi[~trn_i], si[~trn_i], mt[~trn_i], edges, thr); fa = apply(xn[~trn_n], sn[~trn_n], None, edges, thr).mean()
        R.append((d.mean() - base.mean(), d[reg[~trn_i]].mean() - base[reg[~trn_i]].mean(), fa, (sde_n["biweight"][~trn_n] >= g).mean(), d.mean()))
    R = 100 * np.array(R)
    print(f"SNR>=6 floor + beta1h strata K={K}: test eff {R[:,4].mean():.1f}%, gain {R[:,0].mean():+.1f} pp (sd {R[:,0].std():.1f}); "
          f"S/N3-10 {R[:,1].mean():+.1f} pp; test FAP {R[:,2].mean():.2f}% vs global {R[:,3].mean():.2f}%")

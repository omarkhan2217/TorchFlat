"""Independent check of the TLS-normalisation claim: median vs mean per-segment normalisation before TLS."""
import json, sys, multiprocessing as mp
import numpy as np
sys.path.insert(0, "D:/TorchFlat/benchmarks")
import x1_detection as X


def renorm(x, seg, mask, how):
    y = np.full_like(x, np.nan)
    for s in np.unique(seg[mask]):
        m = mask & (seg == s)
        y[m] = x[m] / (np.median(x[m]) if how == "median" else np.mean(x[m]))
    return y


def job(a):
    kind, tic, k, pmax = a
    if kind == "null":
        d = np.load(f"D:/TorchFlat/benchmarks/results/x1_detection/nulls/tic{tic}.npz")
        t, seg, x = d["t"], d["seg"].astype(int), d["bw_raw"].astype(float)
        mask = np.isfinite(x)
    else:
        star = {r["tic"]: r for r in X.build_sample()}[tic]
        tt, f, valid, sg = X.load_lc(star["file"])
        inj, model = X.make_injection(star, tt, valid, np.random.default_rng([X.SEED, tic, k]))
        f = f * model
        umi, bw = X.detrend_umi(tt, f, valid, sg), X.detrend_biweight(tt, f, valid)
        common = valid & np.isfinite(umi) & np.isfinite(bw)
        t, seg, x, mask = tt[common], sg[common], bw[common], np.ones(common.sum(), bool)
    out = {"kind": kind, "tic": tic, "k": k}
    for how in ("median", "mean"):
        y = renorm(x, seg, mask, how)
        tb, fb = X.bin_lc(t, y, seg)
        r = X.run_tls(tb, fb, pmax)
        out[how] = {"sde": r["sde"], "period": r["period"], "binned_mean_minus_1_ppm": float((np.mean(fb) - 1) * 1e6)}
    return out


if __name__ == "__main__":
    rows = [r for r in X._read_runs() if r["status"] == "ok" and r["bin"].startswith("core")]
    nul = sorted([r for r in rows if r["k"] == 3], key=lambda r: -(r["methods"]["biweight"]["sde"] or 0))
    tail = [r for r in nul if (r["methods"]["biweight"]["sde"] or 0) >= 9]
    rng = np.random.default_rng(1)
    pick_n = [tail[i] for i in rng.choice(len(tail), 12, replace=False)]
    inj = [r for r in rows if r["k"] < 3 and 5 <= r["inj"]["snr_exp_realised"] < 12]
    pick_i = [inj[i] for i in rng.choice(len(inj), 8, replace=False)]
    jobs = [("null", r["tic"], 3, r["pmax"]) for r in pick_n] + [("inj", r["tic"], r["k"], r["pmax"]) for r in pick_i]
    with mp.get_context("spawn").Pool(6) as p:
        res = p.map(job, jobs, chunksize=1)
    ref = {(r["tic"], r["k"]): r for r in rows}
    for o in res:
        r = ref[(o["tic"], o["k"])]
        extra = f"P_inj={r['inj']['P']:.3f} snr_exp={r['inj']['snr_exp_realised']:.1f}" if o["kind"] == "inj" else ""
        print(f"{o['kind']:4s} tic{o['tic']:<10} X1 SDE={r['methods']['biweight']['sde']:6.2f} | median: SDE={o['median']['sde']:6.2f} "
              f"P={o['median']['period']} mean-1={o['median']['binned_mean_minus_1_ppm']:+.0f}ppm | mean: SDE={o['mean']['sde']:6.2f} "
              f"P={o['mean']['period']} {extra}")
    json.dump(res, open("D:/TorchFlat/.superpowers/sdd/detection-research/normcheck/res.json", "w"))

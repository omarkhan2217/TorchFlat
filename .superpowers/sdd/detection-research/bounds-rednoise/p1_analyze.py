import sys, json
import numpy as np
sys.path.insert(0, "D:/TorchFlat/.superpowers/sdd/detection-research/bounds-rednoise")
from p1_mc import analytic, analytic_masked, biweight_are, NS, SNR1, W

res = json.load(open(sys.argv[1]))
print("n realisations", len(res), "positions per realisation", len(res[0]["30"]["null"]["mean"]))
e_bw_asym = biweight_are(5 * 0.6745)
print(f"asymptotic Gaussian ARE of biweight c=5 MAD (=3.37 sigma): {e_bw_asym:.4f}")
est = ["oracle", "mean", "median", "biweight", "umi", "masked_mean", "masked_biweight"]
# trend efficiency
eff = {}
for k in ["mean", "median", "biweight", "umi"]:
    x = np.concatenate([r["trend_err"][k] for r in res])
    x = x - x.mean()
    eff[k] = 1.0 / (np.var(x) * W)
    print(f"trend efficiency {k}: e = {eff[k]:.3f}  (trend bias {np.mean(np.concatenate([r['trend_err'][k] for r in res])):+.3f} sigma)")
rng = np.random.default_rng(1)
out = {"e": eff, "e_bw_asym": e_bw_asym, "rows": []}
for n in NS:
    nulls = {k: np.array([r[str(n)]["null"][k] for r in res]) for k in est}        # [rep, pos]
    for s1 in SNR1:
        sig = {k: np.array([r[str(n)]["sig"][str(s1)][k] for r in res]) for k in est}
        snr = {}
        for k in est:
            ret = sig[k].mean()
            sd = nulls[k].std()
            snr[k] = ret / sd * np.sqrt(1.0 / n) ** -1 / np.sqrt(n) if False else ret / (sd * np.sqrt(n))  # relative to oracle d sqrt(n)
        # bootstrap over realisations for ratio CIs
        B = []
        R = len(res)
        for _ in range(400):
            ii = rng.integers(0, R, R)
            s = {k: sig[k][ii].mean() / (nulls[k][ii].std() * np.sqrt(n)) for k in est}
            B.append(s)
        line = {"n": n, "snr1": s1}
        print(f"\nn={n} ({n*2/60:.0f} h), single-transit S/N {s1}: S/N relative to oracle d*sqrt(n)/sigma")
        for k in est:
            ret = sig[k].mean(); sd = nulls[k].std() * np.sqrt(n)
            if k in ("oracle", "mean", "median", "biweight", "umi"):
                sd_all = np.concatenate([r[str(n)]["null_all"][k] for r in res]).std() * np.sqrt(n)
            else:
                sd_all = sd * (np.concatenate([r[str(n)]["null_all"]["oracle"] for r in res]).std() / nulls["oracle"].std())
            snr_all = ret / sd_all
            rb = np.array([b[k] / b["biweight"] for b in B])
            line[k] = {"retention": ret, "noise_rel": sd, "snr_rel_oracle": snr[k], "snr_rel_oracle_allpos": snr_all, "ratio_vs_bw": snr[k] / snr["biweight"],
                       "ratio_ci": [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))]}
            print(f"  {k:16s} retention {ret:.4f}  noise {sd:.4f} (allpos {sd_all:.4f}) S/N {snr[k]:.4f} (allpos {snr_all:.4f}) / biweight {snr[k]/snr['biweight']:.4f} "
                  f"[{np.percentile(rb,2.5):.4f}, {np.percentile(rb,97.5):.4f}]")
        out["rows"].append(line)
    # analytic
    print(f"  analytic (linearised), n={n}:")
    for lab, e in [("mean e=1", 1.0), ("biweight e_meas", eff["biweight"]), ("biweight e_asym", e_bw_asym), ("median e_meas", eff["median"])]:
        a = analytic(n, e)
        print(f"    {lab:18s} retention {a['retention']:.4f} S/N/oracle {a['snr_rel_oracle']:.4f}")
    am1 = analytic_masked(n, 1.0); amb = analytic_masked(n, eff["biweight"])
    abw = analytic(n, eff["biweight"]); am = analytic(n, 1.0)
    print(f"    masked mean   S/N/oracle {am1['snr_rel_oracle']:.4f}; masked biweight {amb['snr_rel_oracle']:.4f}")
    print(f"    CAPS vs biweight: best unmasked (mean) {am['snr_rel_oracle']/abw['snr_rel_oracle']:.4f}; "
          f"masked mean {am1['snr_rel_oracle']/abw['snr_rel_oracle']:.4f}; oracle {1/abw['snr_rel_oracle']:.4f}")
    out.setdefault("analytic", {})[n] = {"mean": am, "bw": abw, "masked_mean": am1, "masked_bw": amb,
                                          "cap_unmasked": am["snr_rel_oracle"] / abw["snr_rel_oracle"],
                                          "cap_masked": am1["snr_rel_oracle"] / abw["snr_rel_oracle"],
                                          "cap_oracle": 1 / abw["snr_rel_oracle"]}
json.dump(out, open(sys.argv[1].replace(".json", "_summary.json"), "w"), indent=1, default=float)

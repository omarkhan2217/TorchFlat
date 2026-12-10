"""Parts 2-3 analysis: join E0 headroom (read-only) with per-star beta; Wiener bound vs beta."""
import sys, json
import numpy as np
sys.path.insert(0, "D:/TorchFlat/benchmarks")
import x1_detection as X
from scipy.stats import spearmanr

HERE = "D:/TorchFlat/.superpowers/sdd/detection-research/bounds-rednoise"
B = {r["tic"]: r for r in json.load(open(f"{HERE}/p23_beta.json")) if "error" not in r}
runs = [r for r in X._read_runs() if r["status"] == "ok"]
null_rows = {r["tic"]: r for r in runs if r["k"] == X.N_INJ}
core_null_tics = {r["tic"] for r in runs if r["k"] == X.N_INJ and r["bin"].startswith("core")}
inj_tics = {r["tic"] for r in runs if r["k"] < X.N_INJ and r["bin"].startswith("core")}
TS = np.array([0.5, 1, 2, 3, 6])
rng = np.random.default_rng(3)


def beta_at(tic, T_h):
    b = B[tic]["beta"]
    lb = np.log([b[k] for k in ("0.5", "1", "2", "3", "6")])
    ok = np.isfinite(lb)
    return float(np.exp(np.interp(np.log(T_h), np.log(TS[ok]), lb[ok])))


def bkey(t):
    return str(t) if t != int(t) else str(int(t))


def med_ci(x, tics, n_boot=1000):
    x, tics = np.asarray(x), np.asarray(tics)
    st = np.unique(tics)
    grp = [x[tics == s] for s in st]
    bs = [np.median(np.concatenate([grp[i] for i in rng.integers(0, len(grp), len(grp))])) for _ in range(n_boot)]
    return float(np.median(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ---------------------------------------------------------------- beta distribution (core nulls)
core = [t for t in core_null_tics if t in B]
b3 = np.array([B[t]["beta"]["3"] for t in core])
b1 = np.array([B[t]["beta"]["1"] for t in core])
tm = np.array([null_rows[t]["tmag"] for t in core])
sde = np.array([null_rows[t]["methods"]["biweight"]["sde"] or 0 for t in core])
print(f"core null stars with beta: {len(core)}")
print("beta(3h) quantiles:", {q: round(float(np.nanpercentile(b3, q)), 3) for q in (5, 25, 50, 75, 90, 95, 99)})
print("beta(1h) quantiles:", {q: round(float(np.nanpercentile(b1, q)), 3) for q in (5, 25, 50, 75, 90, 95, 99)})
for thr in (1.2, 1.5, 2.0, 3.0):
    print(f"  beta(3h) >= {thr}: {np.sum(b3 >= thr)} stars ({100*np.mean(b3 >= thr):.1f} %)")
for a, b_ in [(7, 9), (9, 11), (11, 13), (13, 15)]:
    s = (tm >= a) & (tm < b_)
    print(f"  Tmag [{a},{b_}): median beta3h {np.nanmedian(b3[s]):.2f}, frac >=1.5 {np.mean(b3[s] >= 1.5):.2f}")
# cross-check with X1's own sigma_T14/sigma_1 for nulls (T=3h, N ~ 90 cadences)
bx = np.array([null_rows[t]["methods"]["biweight"]["sigma_T14"] / null_rows[t]["methods"]["biweight"]["sigma_1"] * np.sqrt(90)
               if null_rows[t]["methods"]["biweight"]["sigma_T14"] else np.nan for t in core])
print(f"cross-check: X1 sigma_T14/sigma_1*sqrt(90) vs my beta(3h): spearman {spearmanr(bx, b3, nan_policy='omit')[0]:.3f}, "
      f"median ratio {np.nanmedian(bx / b3):.3f}")
# null SDE vs beta
print("null biweight SDE vs beta(3h):")
edges = [0, 1.0, 1.2, 1.5, 2.0, 3.0, 100]
for a, b_ in zip(edges[:-1], edges[1:]):
    s = (b3 >= a) & (b3 < b_)
    if s.sum():
        print(f"  beta [{a},{b_}): n={s.sum():4d}  frac SDE>=9 {np.mean(sde[s] >= 9):.3f}  frac SDE>=14.95 {np.mean(sde[s] >= 14.95):.3f}  "
              f"share of all SDE>=14.95 nulls {np.sum(sde[s] >= 14.95) / max(1, np.sum(sde >= 14.95)):.2f}")
print(f"  spearman(null SDE, beta3h) = {spearmanr(sde, b3, nan_policy='omit')[0]:.3f}; (null SDE, beta1h) = {spearmanr(sde, b1, nan_policy='omit')[0]:.3f}")

# ---------------------------------------------------------------- part 2: E0 join
E = [json.loads(l) for l in open("D:/TorchFlat/benchmarks/results/mbs/headroom.jsonl") if l.strip()]
E = [r for r in E if r.get("status") == "ok" and "est" in r and r["tic"] in B]
print(f"\nE0 injection rows joined: {len(E)} (stars {len(set(r['tic'] for r in E))})")
names = ["umi", "masked", "masked_whitened", "biweight_whitened"]
res2 = {}
for field in ("snr", "snr_null"):
    rows = []
    for r in E:
        e = r["est"]
        if not all(e[n][field] for n in names + ["biweight"]) or e["biweight"][field] <= 0:
            continue
        T = e["biweight"]["dur_eff_h"]
        rows.append((r["tic"], beta_at(r["tic"], T), B[r["tic"]]["beta"]["3"], r["snr_exp"],
                     *[e[n][field] / e["biweight"][field] for n in names]))
    A = np.array(rows, dtype=float)
    tic, bT, b3e, snr = A[:, 0].astype(int), A[:, 1], A[:, 2], A[:, 3]
    print(f"\n[{field}] n={len(A)}; ratio vs biweight by beta at the injection duration")
    edges = [0, 0.9, 1.1, 1.3, 1.6, 2.0, 100]
    res2[field] = {}
    for a, b_ in zip(edges[:-1], edges[1:]):
        s = (bT >= a) & (bT < b_)
        if s.sum() < 10:
            continue
        line = f"  beta [{a:.1f},{b_:.1f}) n={s.sum():4d}: "
        res2[field][f"{a}-{b_}"] = {"n": int(s.sum())}
        for j, n in enumerate(names):
            m, lo, hi = med_ci(A[s, 4 + j], tic[s], 500)
            res2[field][f"{a}-{b_}"][n] = [m, lo, hi]
            line += f"{n} {m:.3f}[{lo:.3f},{hi:.3f}]  "
        print(line)
    for j, n in enumerate(names):
        print(f"  spearman({n}/bw, beta_T) = {spearmanr(A[:, 4 + j], bT)[0]:+.3f}; top-decile-beta median {np.median(A[bT >= np.percentile(bT, 90), 4 + j]):.3f}")
    # snr 3-10 only, beta >= 1.5
    s = (snr >= 3) & (snr < 10) & (bT >= 1.5)
    print(f"  S/N 3-10 & beta_T>=1.5: n={s.sum()}, " + ", ".join(f"{n} {np.median(A[s, 4 + j]):.3f}" for j, n in enumerate(names)))

# ---------------------------------------------------------------- part 3: Wiener bound
wk = [t for t in core if "wiener" in B[t]]
Wg = {n: np.array([B[t]["wiener"][str(n)] for t in wk]) for n in (30, 90, 180)}
Wr = {n: np.array([B[t]["wiener_raw"][str(n)] for t in wk]) for n in (30, 90, 180)}
bb = np.array([B[t]["beta"]["3"] for t in wk]); bb1 = np.array([B[t]["beta"]["1"] for t in wk])
print(f"\nWiener bound (opt/box S/N, bias-corrected) over {len(wk)} core stars; white-raw reference 1.032/1.102/1.207")
res3 = {}
for n, bref in ((30, bb1), (90, bb), (180, bb)):
    g = Wg[n]
    print(f"  n={n}: median {np.median(g):.3f}  q25 {np.percentile(g,25):.3f} q75 {np.percentile(g,75):.3f} q90 {np.percentile(g,90):.3f} "
          f"(uncorrected median {np.median(Wr[n]):.3f}); frac >1.1 {np.mean(g>1.1):.3f}, >1.2 {np.mean(g>1.2):.3f}, >1.5 {np.mean(g>1.5):.3f}")
    res3[n] = {}
    for a, b_ in zip([0, 1.0, 1.2, 1.5, 2.0, 3.0], [1.0, 1.2, 1.5, 2.0, 3.0, 100]):
        s = (bref >= a) & (bref < b_)
        if s.sum():
            res3[n][f"{a}-{b_}"] = [int(s.sum()), float(np.median(g[s])), float(np.percentile(g[s], 90))]
            print(f"     beta({'1h' if n == 30 else '3h'}) [{a},{b_}): n={s.sum():4d} median gain {np.median(g[s]):.3f} q90 {np.percentile(g[s],90):.3f}")
    print(f"     spearman(gain, beta) = {spearmanr(g, bref)[0]:.3f}")
json.dump({"part2": res2, "part3": res3}, open(f"{HERE}/p23_summary.json", "w"), indent=1)

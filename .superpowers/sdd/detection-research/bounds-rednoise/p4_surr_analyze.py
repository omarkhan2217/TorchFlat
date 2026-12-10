import json, sys
import numpy as np
sys.path.insert(0, "D:/TorchFlat/benchmarks")
import x1_detection as X
HERE = "D:/TorchFlat/.superpowers/sdd/detection-research/bounds-rednoise"
st = json.load(open(f"{HERE}/p4_surr_strata.json"))
R = [json.loads(l) for l in open(f"{HERE}/p4_surr.jsonl") if l.strip()]
err = [r for r in R if "error" in r]
R = [r for r in R if "error" not in r and r["sde"] is not None]
real = {r["tic"]: r["methods"]["biweight"]["sde"] for r in X._read_runs() if r["status"] == "ok" and r["k"] == X.N_INJ}
real_core = np.array([r["methods"]["biweight"]["sde"] or 0 for r in X._read_runs() if r["status"] == "ok" and r["k"] == X.N_INJ and r["bin"].startswith("core")])
beta = {r["tic"]: r["beta"]["3"] for r in json.load(open(f"{HERE}/p23_beta.json")) if "error" not in r}
print(f"{len(R)} ok runs, {len(err)} errors; median TLS seconds {np.median([r['sec'] for r in R]):.1f}")
for r in R:
    if r["variant"] == "real":
        print(f"  reproduction tic {r['tic']}: SDE {r['sde']:.2f} vs runs.jsonl {real[r['tic']]:.2f}")
N = st["N"]; Ntot = sum(N.values())
for v in ("phase", "shuffle"):
    print(f"\nvariant {v}:")
    pop = {}
    for s in ("A", "B", "C"):
        tics = st[s]
        x = {r["tic"]: r["sde"] for r in R if r["variant"] == v and r["tic"] in tics}
        sv = np.array([x[t] for t in tics if t in x]); sr = np.array([real[t] for t in tics if t in x])
        bb = np.array([beta[t] for t in tics if t in x])
        if len(sv) == 0:
            continue
        print(f"  stratum {s} (pop {N[s]}, run {len(sv)}): real SDE median {np.median(sr):.2f} -> surrogate median {np.median(sv):.2f}; "
              f"surrogate >=9 {np.mean(sv >= 9):.2f}, >=12 {np.mean(sv >= 12):.2f}, >=14.95 {np.mean(sv >= 14.95):.2f}; "
              f"spearman(real,surr) {np.corrcoef(np.argsort(np.argsort(sr)), np.argsort(np.argsort(sv)))[0,1]:.2f}")
        if s == "A" or s == "B":
            hb = bb >= 1.5
            print(f"     beta3h>=1.5: n={hb.sum()}, surr median {np.median(sv[hb]) if hb.any() else np.nan:.2f}, >=9 {np.mean(sv[hb] >= 9) if hb.any() else np.nan:.2f};"
                  f"  beta3h<1.5: n={(~hb).sum()}, surr median {np.median(sv[~hb]) if (~hb).any() else np.nan:.2f}, >=9 {np.mean(sv[~hb] >= 9) if (~hb).any() else np.nan:.2f}")
        pop[s] = sv
    for thr in (7, 9, 12, 14.95):
        f = sum(N[s] / Ntot * np.mean(pop[s] >= thr) for s in pop)
        f_real = np.mean(real_core >= thr)
        print(f"  population-weighted null FAP at SDE>={thr}: surrogate {100*f:.2f}%  (real core nulls {100*f_real:.2f}%)")

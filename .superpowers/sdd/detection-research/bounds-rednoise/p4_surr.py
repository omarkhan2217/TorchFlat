"""Part 4b: is the high-SDE null tail stationary coloured noise, or non-stationary/non-Gaussian structure?

For a stratified subset of X1 core nulls (biweight residual, X1-identical search: 10-min bins, TLS 1.32,
0.5 d .. baseline/2), run TLS on surrogates of the residual:
  real    : unchanged (reproduction check against runs.jsonl)
  phase   : Fourier phase randomisation per segment on the 2-min grid (keeps the periodogram, Gaussianises,
            destroys non-stationarity / isolated events)
  shuffle : cadence permutation per segment (keeps the amplitude distribution, destroys all correlation)
Strata (biweight null SDE): A >= 14.95 (all), B 9..14.95, C < 9. Population FAPs are reweighted by stratum size.
"""
import sys, json, time
import numpy as np
from multiprocessing import get_context
sys.path.insert(0, "D:/TorchFlat/benchmarks")

NULLS = "D:/TorchFlat/benchmarks/results/x1_detection/nulls"
DT = 2 / 1440
OUTF = "D:/TorchFlat/.superpowers/sdd/detection-research/bounds-rednoise/p4_surr.jsonl"


def phase_rand(t, r, seg, rng):
    out = r.copy()
    for s in np.unique(seg):
        m = np.where(seg == s)[0]
        k = np.round((t[m] - t[m][0]) / DT).astype(int)
        g = np.zeros(k.max() + 1)
        g[k] = r[m] - r[m].mean()
        F = np.fft.rfft(g)
        ph = np.exp(2j * np.pi * rng.random(len(F)))
        ph[0] = 1.0
        if len(g) % 2 == 0:
            ph[-1] = 1.0
        y = np.fft.irfft(np.abs(F) * ph, n=len(g))
        y *= np.sqrt(len(g) / len(m))         # zero-filled gaps diluted the power; restore the valid-cadence variance
        out[m] = y[k] + r[m].mean()
    return out


def job(args):
    tic, variant, seed = args
    import x1_detection as X
    try:
        d = np.load(f"{NULLS}/tic{tic}.npz")
        t, seg = d["t"], d["seg"].astype(int)
        y = X.seg_renorm(d["bw_raw"].astype(np.float64), seg, np.ones(len(t), bool))
        r = y - 1.0
        rng = np.random.default_rng([20260926, tic, seed])
        if variant == "phase":
            r = phase_rand(t, r, seg, rng)
        elif variant == "shuffle":
            for s in np.unique(seg):
                m = np.where(seg == s)[0]
                r[m] = r[rng.permutation(m)]
        pmax = (t.max() - t.min()) / 2
        t0 = time.time()
        res = X.run_tls(*X.bin_lc(t, 1.0 + r, seg), pmax)
        return {"tic": tic, "variant": variant, "sde": res["sde"], "period": res["period"], "sec": time.time() - t0}
    except Exception as e:
        return {"tic": tic, "variant": variant, "error": repr(e)[:200]}


if __name__ == "__main__":
    import x1_detection as X
    rows = [r for r in X._read_runs() if r["status"] == "ok" and r["bin"].startswith("core") and r["k"] == X.N_INJ]
    sde = np.array([r["methods"]["biweight"]["sde"] or 0.0 for r in rows])
    tics = np.array([r["tic"] for r in rows])
    rng = np.random.default_rng(7)
    A = tics[sde >= 14.95]
    B = rng.choice(tics[(sde >= 9) & (sde < 14.95)], int(sys.argv[1]), replace=False)
    C = rng.choice(tics[sde < 9], int(sys.argv[2]), replace=False)
    strata = {"A": [int(x) for x in A], "B": [int(x) for x in B], "C": [int(x) for x in C],
              "N": {"A": int((sde >= 14.95).sum()), "B": int(((sde >= 9) & (sde < 14.95)).sum()), "C": int((sde < 9).sum())}}
    json.dump(strata, open(OUTF.replace(".jsonl", "_strata.json"), "w"))
    jobs = [(t, v, 0) for t in strata["A"] + strata["B"] + strata["C"] for v in ("phase", "shuffle")]
    jobs += [(t, "real", 0) for t in strata["A"][:4] + strata["C"][:4]]
    print(len(jobs), "jobs", flush=True)
    t0 = time.time()
    with get_context("spawn").Pool(4) as pool, open(OUTF, "a") as fh:
        for i, res in enumerate(pool.imap_unordered(job, jobs, chunksize=1), 1):
            fh.write(json.dumps(res) + "\n"); fh.flush()
            if i % 20 == 0:
                print(i, round(time.time() - t0), "s", flush=True)
    print("done", round(time.time() - t0), "s")

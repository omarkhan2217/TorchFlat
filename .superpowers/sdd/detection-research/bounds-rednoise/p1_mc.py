"""Part 1: white-noise Monte Carlo of known-ephemeris box S/N after sliding-window detrending.

Estimators (window W = 361 cadences = 0.5 d at 2 min):
  mean, median, wotan biweight (c = 5 MAD), UMI (alpha = 2), masked mean, masked biweight, oracle (true baseline).
Signal: paired (injected - null) box mean at the true positions (so noise cancels), per unit depth -> retention.
Noise: SD of the null box mean at the same positions.
Also the analytic linearised formula S/N(e) = d (n - A) / sigma sqrt(n - 2A + Q/e).
"""
import sys, time, json, warnings
import numpy as np
from multiprocessing import get_context
warnings.filterwarnings("ignore")

N = 21600            # 30 d of 2-min cadences
W = 361              # 0.5 d window (wotan: +-0.25 d -> 361 points)
DT = 2 / 1440
SPACING, FIRST = 1200, 600
CENTRES = np.arange(FIRST, N - FIRST + 1, SPACING)
NS = (30, 90, 180)
SNR1 = (3.0, 10.0)   # single-transit S/N, sets depth = SNR1 * sigma / sqrt(n)
SIG = 1e-3


def run_mean(x, w=W):
    h = w // 2
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[h:len(x) - h] = (c[w:] - c[:-w]) / w
    return out


def masked_mean(x, keep, w=W):
    h = w // 2
    xs = np.where(keep, x, 0.0)
    c = np.concatenate([[0.0], np.cumsum(xs)])
    k = np.concatenate([[0.0], np.cumsum(keep.astype(float))])
    out = np.full(len(x), np.nan)
    out[h:len(x) - h] = (c[w:] - c[:-w]) / (k[w:] - k[:-w])
    return out


def run_median(x, w=W):
    from scipy.ndimage import median_filter
    return median_filter(x, size=w, mode="nearest")


def bw_trend(t, f, keep=None):
    from wotan import flatten
    if keep is None:
        _, tr = flatten(t, f, method="biweight", window_length=0.5, edge_cutoff=0, return_trend=True)
        return tr
    _, tr = flatten(t[keep], f[keep], method="biweight", window_length=0.5, edge_cutoff=0, return_trend=True)
    return np.interp(t, t[keep], tr)


def umi_trend(t, f):
    import torch
    from torchflat.umi import umi_detrend
    v = np.ones(len(f), bool)
    s = np.zeros(len(f), np.int32)
    _, tr = umi_detrend(torch.tensor(f[None], dtype=torch.float32), torch.tensor(t[None], dtype=torch.float64),
                        torch.tensor(v[None]), torch.tensor(s[None]), window_length_days=0.5, asymmetry=2.0,
                        dtype=torch.float64)
    return tr[0].numpy().astype(np.float64)


def intransit(n):
    m = np.zeros(N, bool)
    for c in CENTRES:
        m[c - n // 2: c - n // 2 + n] = True
    return m


def box(r, n):
    """-mean of residual over each in-transit block (positive for a dip)."""
    return np.array([-np.mean(r[c - n // 2: c - n // 2 + n]) for c in CENTRES])


def job(seed):
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng([20260926, seed])
    t = np.arange(N) * DT
    eps = rng.standard_normal(N)
    f0 = 1.0 + SIG * eps
    out = {"seed": seed}
    tr0 = {"mean": run_mean(f0), "median": run_median(f0), "biweight": bw_trend(t, f0), "umi": umi_trend(t, f0)}
    # trend efficiency: var of trend error at points W apart
    idx = np.arange(W, N - W, W)
    out["trend_err"] = {k: ((v[idx] - 1.0) / SIG).tolist() for k, v in tr0.items()}
    for n in NS:
        m = intransit(n)
        keep = ~m
        r0 = {k: (f0 - v) / SIG for k, v in tr0.items()}           # residual in sigma units (subtraction)
        r0["masked_mean"] = (f0 - masked_mean(f0, keep)) / SIG
        r0["masked_biweight"] = (f0 - bw_trend(t, f0, keep)) / SIG
        r0["oracle"] = eps.copy()
        null = {k: box(v, n) for k, v in r0.items()}
        pos = np.arange(W, N - W - n, n)
        allnull = {}
        for k in ("oracle", "mean", "median", "biweight", "umi"):
            cs = np.concatenate([[0.0], np.cumsum(r0[k])])
            allnull[k] = (-(cs[pos + n] - cs[pos]) / n).tolist()
        res = {"null": {k: v.tolist() for k, v in null.items()}, "null_all": allnull, "sig": {}}
        for s1 in SNR1:
            d = s1 / np.sqrt(n)                                        # depth in sigma units
            f1 = f0 - SIG * d * m
            tr1 = {"mean": run_mean(f1), "median": run_median(f1), "biweight": bw_trend(t, f1), "umi": umi_trend(t, f1)}
            r1 = {k: (f1 - v) / SIG for k, v in tr1.items()}
            r1["masked_mean"] = (f1 - masked_mean(f1, keep)) / SIG
            r1["masked_biweight"] = (f1 - bw_trend(t, f1, keep)) / SIG
            r1["oracle"] = eps - d * m
            res["sig"][str(s1)] = {k: ((box(r1[k], n) - null[k]) / d).tolist() for k in r1}  # retention per transit
        out[str(n)] = res
    return out


def analytic(n, e, w=W):
    """Linearised M-estimator: S/N / (d sqrt(n)/sigma) = (n - A) / sqrt(n) / sqrt(n - 2A + Q/e)."""
    h = w // 2
    L = n + 2 * h + 2
    ins = np.zeros(L, bool); ins[h + 1: h + 1 + n] = True
    ii = np.where(ins)[0]
    c = np.zeros(L)
    for i in ii:
        c[i - h: i + h + 1] += 1.0 / w
    A = c[ins].sum(); Q = (c ** 2).sum()
    return {"retention": (n - A) / n, "snr_rel_oracle": (n - A) / np.sqrt(n) / np.sqrt(n - 2 * A + Q / e)}


def analytic_masked(n, e, w=W):
    """Masked location estimator (in-transit cadences excluded; each in-transit cadence's window keeps its
    W - (#in-transit) out-of-transit points). Signal d*n, noise var n + Var(sum of trend)/..."""
    h = w // 2
    L = n + 2 * h + 2
    ins = np.zeros(L, bool); ins[h + 1: h + 1 + n] = True
    ii = np.where(ins)[0]
    c = np.zeros(L)
    for i in ii:
        win = np.arange(i - h, i + h + 1)
        win = win[~ins[win]]
        c[win] += 1.0 / len(win)
    Q = (c ** 2).sum()
    return {"retention": 1.0, "snr_rel_oracle": n / np.sqrt(n) / np.sqrt(n + Q / e)}


def biweight_are(c_sigma):
    from scipy import integrate
    from scipy.stats import norm
    psi = lambda u: u * (1 - (u / c_sigma) ** 2) ** 2 if abs(u) < c_sigma else 0.0
    dpsi = lambda u: (1 - (u / c_sigma) ** 2) * (1 - 5 * (u / c_sigma) ** 2) if abs(u) < c_sigma else 0.0
    Ep = integrate.quad(lambda u: dpsi(u) * norm.pdf(u), -c_sigma, c_sigma)[0]
    Ep2 = integrate.quad(lambda u: psi(u) ** 2 * norm.pdf(u), -c_sigma, c_sigma)[0]
    return Ep ** 2 / Ep2


if __name__ == "__main__":
    sys.path.insert(0, "D:/TorchFlat")
    nrep = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    outp = sys.argv[2] if len(sys.argv) > 2 else "p1_raw.json"
    t0 = time.time()
    with get_context("spawn").Pool(4) as pool:
        res = pool.map(job, range(nrep), chunksize=1)
    json.dump(res, open(outp, "w"))
    print("done", nrep, "in", round(time.time() - t0, 1), "s")

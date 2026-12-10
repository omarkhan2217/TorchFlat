"""Parts 2-3: per-star red-noise factor beta(T) and a stationary Wiener (optimal linear filter) S/N bound
for box transits, from X1's null biweight residuals (nulls/tic*.npz, read-only).

beta(T) = sigma of T-binned residual means / (sigma_1 / sqrt(N_T)), robust (1.4826 MAD).
Wiener: unitary-DFT circulant approximation on L = 1440-cadence (2 d) Welch blocks:
  S/N_box = d sum|b|^2 G / sqrt(sum |b|^2 P);  S/N_opt^2 = d^2 sum |b|^2 G^2 / P
  G = 1 - H (running-mean window W = 361 transfer, approximates the biweight's linear response).
Bias control: same pipeline on the cadence-shuffled residual (white by construction) -> gain_white; report gain/gain_white.
"""
import sys, json, glob, os
import numpy as np
from multiprocessing import get_context

NULLS = "D:/TorchFlat/benchmarks/results/x1_detection/nulls"
DT = 2 / 1440
L = 1440
W = 361
TS_H = (0.5, 1, 2, 3, 6)
NS = (30, 90, 180)
mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))


def seg_renorm(x, seg):
    y = np.empty_like(x)
    for s in np.unique(seg):
        m = seg == s
        y[m] = x[m] / np.median(x[m])
    return y


def beta(t, r, seg, T_h):
    s1 = mad(r)
    w = T_h / 24
    means, cnts = [], []
    for s in np.unique(seg):
        m = seg == s
        idx = np.floor((t[m] - t[m][0]) / w).astype(int)
        c = np.bincount(idx)
        mu = np.bincount(idx, r[m]) / np.maximum(c, 1)
        ok = c >= 0.8 * (w / DT)
        means.append(mu[ok]); cnts.append(c[ok])
    means, cnts = np.concatenate(means), np.concatenate(cnts)
    if len(means) < 10:
        return np.nan
    return mad(means) / (s1 / np.sqrt(cnts.mean()))


def welch(t, r, seg):
    win = np.hanning(L)
    acc, nb = np.zeros(L), 0
    for s in np.unique(seg):
        m = seg == s
        tt, rr = t[m], r[m]
        k = np.round((tt - tt[0]) / DT).astype(int)
        g = np.zeros(k.max() + 1); v = np.zeros(k.max() + 1, bool)
        g[k] = rr; v[k] = True
        for a in range(0, len(g) - L + 1, L // 2):
            fill = v[a:a + L].mean()
            if fill < 0.8:
                continue
            x = g[a:a + L] * win
            acc += np.abs(np.fft.fft(x)) ** 2 / (np.sum(win ** 2) * fill)
            nb += 1
    return (acc / nb if nb else None), nb


def smooth(P):
    """Average the (two-sided, symmetric) PSD over log-spaced frequency groups: 1 raw bin for k <= 8,
    growing groups above; returns (symmetric PSD, symmetric group size)."""
    half = P[:L // 2 + 1].copy()
    out = half.copy(); m = np.ones(len(half))
    k = 9
    while k <= L // 2:
        wdt = max(1, int(k * 0.15))
        sl = slice(k, min(k + wdt, L // 2 + 1))
        out[sl] = half[sl].mean(); m[sl] = sl.stop - sl.start
        k += wdt
    return np.concatenate([out, out[1:L // 2][::-1]]), np.concatenate([m, m[1:L // 2][::-1]])


H = None
def transfer():
    h = np.zeros(L); h[:W] = 1.0 / W
    h = np.roll(h, -(W // 2))
    return np.real(np.fft.fft(h))


def gains(P, G, corr=None):
    """opt/box S/N ratio; corr = per-bin (nu-2)/nu factor making 1/P unbiased for a Welch estimate."""
    res = {}
    corr = np.ones(L) if corr is None else corr
    for n in NS:
        b = np.zeros(L); b[:n] = 1.0
        B2 = np.abs(np.fft.fft(b)) ** 2 / L
        box = np.sum(B2 * G) / np.sqrt(np.sum(B2 * P))
        ok = G != 0
        opt = np.sqrt(np.sum(B2[ok] * G[ok] ** 2 * corr[ok] / P[ok]))
        res[n] = float(opt / box)
    return res


def nu_corr(nb, m):
    nu = 1.89 * nb * m                     # Hann, 50 % overlap: ~1.89 dof per block per raw bin (Welch 1967)
    return np.clip((nu - 2) / nu, 0.0, 1.0)


def job(path):
    try:
        d = np.load(path)
        t, seg = d["t"], d["seg"].astype(int)
        r = seg_renorm(d["bw_raw"].astype(np.float64), seg) - 1.0
        ok = np.isfinite(r)
        t, seg, r = t[ok], seg[ok], r[ok]
        tic = int(os.path.basename(path)[3:-4])
        out = {"tic": tic, "sigma1": float(mad(r)), "beta": {str(T): float(beta(t, r, seg, T)) for T in TS_H}}
        G = 1.0 - transfer()
        P, nb = welch(t, r, seg)
        if P is not None:
            Pm, mm = smooth(P)
            out["wiener_raw"] = gains(Pm, G)
            out["wiener"] = gains(Pm, G, nu_corr(nb, mm))
            out["nblocks"] = nb
            out["psd_bins"] = Pm[:40].tolist()
            # coarse PSD summary: ratio of PSD in 2-8 c/d band to 50-150 c/d band (white-normalised)
            f = np.fft.fftfreq(L, DT)
            lo = (np.abs(f) >= 2) & (np.abs(f) <= 8); hi = (np.abs(f) >= 50) & (np.abs(f) <= 150)
            out["psd_lo_hi"] = float(P[lo].mean() / P[hi].mean())
        return out
    except Exception as e:
        return {"path": path, "error": repr(e)[:200]}


if __name__ == "__main__":
    files = sorted(glob.glob(NULLS + "/tic*.npz"))
    with get_context("spawn").Pool(4) as pool:
        res = pool.map(job, files, chunksize=20)
    json.dump(res, open("D:/TorchFlat/.superpowers/sdd/detection-research/bounds-rednoise/p23_beta.json", "w"))
    print(len(res), "stars;", sum("error" in r for r in res), "errors")

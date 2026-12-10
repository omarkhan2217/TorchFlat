"""Per-candidate anatomy features at a given (P, t0, dur) on a normalised 2-min light curve."""
import numpy as np

DUMPS_ORBIT = [(1327.84, 1337.85), (1342.18, 1352.2)]   # S1 momentum dumps (QUALITY bit 32), every 2.5 d
CAD = 2 / 1440


def dump_times(t_q=None, q=None):
    if q is not None:
        m = (q & 32) > 0
        tt = t_q[m]
        if len(tt):
            g = np.concatenate([[0], np.cumsum(np.diff(tt) > 0.02)])
            return np.array([tt[g == i].mean() for i in np.unique(g)])
    out = []
    for a, b in DUMPS_ORBIT:
        out += list(np.arange(a, b + 0.01, 2.5))
    return np.array(out)


def mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def seg_edges(t, seg):
    e = []
    for s in np.unique(seg):
        m = seg == s
        e += [t[m].min(), t[m].max()]
    return np.array(e)


def features(t, y, seg, P, t0, dur, dumps, flag128_t=None):
    """y: per-segment-median-normalised flux (finite). Returns dict."""
    f = {}
    ph = ((t - t0 + P / 2) % P) - P / 2
    intr = np.abs(ph) < dur / 2
    oot = np.abs(ph) > dur
    s1 = mad(y[oot]) if oot.sum() > 100 else mad(y)
    f["sigma1"] = s1
    # red-noise: MAD of means in bins of width dur, out of transit
    tt, yy = t[oot], y[oot]
    b = np.floor((tt - tt.min()) / dur).astype(int)
    cnt = np.bincount(b); mean = np.bincount(b, yy) / np.maximum(cnt, 1)
    full = cnt >= 0.8 * dur / CAD
    sd = mad(mean[full]) if full.sum() > 10 else np.nan
    f["sigma_dur"] = sd
    f["beta"] = sd / (s1 / np.sqrt(dur / CAD)) if np.isfinite(sd) else np.nan
    # events
    n0, n1 = int(np.floor((t.min() - t0) / P)) - 1, int(np.ceil((t.max() - t0) / P)) + 1
    tcs = t0 + P * np.arange(n0, n1 + 1)
    edges = seg_edges(t, seg)
    nexp = dur / CAD
    ev = []
    for n, tc in zip(range(n0, n1 + 1), tcs):
        m = np.abs(t - tc) < dur / 2
        k = int(m.sum())
        if k == 0:
            continue
        loc = (np.abs(t - tc) > dur) & (np.abs(t - tc) < dur + 0.5)   # local baseline within +-0.5 d
        base = np.median(y[loc]) if loc.sum() > 20 else 1.0
        d = base - y[m].mean()
        ev.append(dict(n=n, tc=tc, k=k, cov=k / nexp, d=d, d_glob=1 - y[m].mean(),
                       edge=np.min(np.abs(edges - tc)),
                       dump=np.min(np.abs(dumps - tc)) if len(dumps) else np.inf,
                       f128=(np.mean(np.min(np.abs(flag128_t[None, :] - t[m][:, None]), axis=1) < 1.5 * CAD)
                             if flag128_t is not None and len(flag128_t) else 0.0)))
    good = [e for e in ev if e["cov"] >= 0.5]
    f["n_ev_any"] = len(ev)
    f["n_ev"] = len(good)
    if not ev:
        return f
    k = np.array([e["k"] for e in ev], float)
    d = np.array([e["d"] for e in ev])
    S = d * k                                   # weighted depth contribution
    Stot = S.sum()
    f["mes_white"] = Stot / (s1 * np.sqrt(k.sum()))
    f["depth"] = Stot / k.sum()
    f["depth_over_sigma1"] = f["depth"] / s1
    # red-noise MES: each event's mean has sd sigma_dur (scaled by coverage)
    if np.isfinite(sd):
        w = k / nexp                               # effective number of full events
        f["mes_red"] = f["depth"] / (sd / np.sqrt(w.sum()))
    i = int(np.argmax(S))
    f["dom"] = S[i] / Stot if Stot > 0 else np.nan
    rest = np.delete(np.arange(len(ev)), i)
    f["mes_wo_max"] = S[rest].sum() / (s1 * np.sqrt(k[rest].sum())) if len(rest) else 0.0
    f["ses_max"] = S[i] / (s1 * np.sqrt(k[i]))
    f["ses_ratio"] = f["ses_max"] / f["mes_white"] if f["mes_white"] > 0 else np.nan
    f["n_pos3"] = int(np.sum(d * np.sqrt(k) / s1 > 3))       # events individually > 3 sigma white
    f["frac_pos"] = float(np.mean(d > 0))
    f["max_ev_edge"] = ev[i]["edge"]
    f["max_ev_dump"] = ev[i]["dump"]
    f["max_ev_tc"] = ev[i]["tc"]
    f["max_ev_f128"] = ev[i]["f128"]
    near_dump = np.array([e["dump"] < dur / 2 + 0.05 for e in ev])
    near_edge = np.array([e["edge"] < 0.5 for e in ev])
    f["frac_dump_events"] = float(np.mean(near_dump))
    f["S_share_dump"] = float(S[near_dump].sum() / Stot) if Stot > 0 else np.nan
    f["S_share_edge"] = float(S[near_edge].sum() / Stot) if Stot > 0 else np.nan
    f["frac_edge_events"] = float(np.mean(near_edge))
    f128 = np.array([e["f128"] for e in ev])
    f["S_share_f128"] = float(S[f128 > 0.2].sum() / Stot) if Stot > 0 else np.nan
    # odd/even
    odd = np.array([e["n"] % 2 == 1 for e in ev])
    if odd.any() and (~odd).any():
        do, de = S[odd].sum() / k[odd].sum(), S[~odd].sum() / k[~odd].sum()
        so = (sd if np.isfinite(sd) else s1 / np.sqrt(nexp)) / np.sqrt(k[odd].sum() / nexp)
        se = (sd if np.isfinite(sd) else s1 / np.sqrt(nexp)) / np.sqrt(k[~odd].sum() / nexp)
        f["oe_sig"] = abs(do - de) / np.hypot(so, se)
        f["oe_ratio"] = min(do, de) / max(do, de) if max(do, de) > 0 else np.nan
    else:
        f["oe_sig"] = np.nan; f["oe_ratio"] = np.nan
    # box vs sine on phase-binned fold (bins of dur/3), chi2 with bin sd from sigma1
    nb = max(int(np.ceil(P / (dur / 3))), 12)
    pb = np.floor(((t - t0) / P + 0.5) % 1 * nb).astype(int)
    c = np.bincount(pb, minlength=nb); ok = c > 0
    ym = (np.bincount(pb, y, minlength=nb)[ok] / c[ok]); cc = c[ok]
    phc = ((np.arange(nb) + 0.5) / nb - 0.5)[ok]          # phase centre, transit at 0
    wts = cc / s1 ** 2
    def dchi(X):
        X1 = np.column_stack([np.ones(len(ym)), X]) if X is not None else np.ones((len(ym), 1))
        W = np.sqrt(wts)
        beta, *_ = np.linalg.lstsq(X1 * W[:, None], ym * W, rcond=None)
        r = ym - X1 @ beta
        return float(np.sum(wts * r ** 2)), beta
    c0, _ = dchi(None)
    box = (np.abs(phc * P) < dur / 2).astype(float)
    cb, bb = dchi(box[:, None])
    cs1, bs1 = dchi(np.column_stack([np.cos(2 * np.pi * phc), np.sin(2 * np.pi * phc)]))
    cs2, _ = dchi(np.column_stack([np.cos(2 * np.pi * phc), np.sin(2 * np.pi * phc),
                                    np.cos(4 * np.pi * phc), np.sin(4 * np.pi * phc)]))
    f["dchi_box"] = c0 - cb
    f["dchi_sin1"] = c0 - cs1
    f["dchi_sin2"] = c0 - cs2
    f["sine_over_box"] = (c0 - cs2) / (c0 - cb) if c0 - cb > 0 else np.nan
    # amplitude of sine fit (semi-amplitude) vs box depth
    f["sin1_amp"] = float(np.hypot(bs1[1], bs1[2]))
    # out-of-transit phase-curve chi2 (excess scatter in fold beyond white): reduced chi2 of box model
    f["redchi_box"] = cb / max(len(ym) - 2, 1)
    # period features
    Ps = [2.5 * m / n for m in range(1, 7) for n in range(1, 7)]
    f["dump_alias"] = float(min(abs(P - x) / P for x in Ps))
    return f

"""Veto analysis (PREDECLARATION.md). Every rule is reduced to (scalar statistic, match) per light curve;
vetoed -> statistic = -inf (non-exceedance). Thresholds from core nulls at FAP 1 % / 5 % per method."""
import sys, json
from math import comb
from pathlib import Path
import numpy as np
from scipy.stats import chi2 as CHI2

sys.path.insert(0, "D:/TorchFlat/benchmarks")
import x1_detection as X  # noqa: E402

HERE = Path(__file__).resolve().parent
M_ = ("umi", "biweight")
NEG = -np.inf


def read(p):
    return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]


def thr(s, fap):
    """X1 threshold rule; if fewer than fap*N nulls survive a veto, any finite statistic passes (-inf never does)."""
    t = X._threshold(s, fap)
    return t if np.isfinite(t) else -1e300


# ---------------------------------------------------------------- vetoes on a stats dict
def flags_v1(st):
    """Individual V1 flags; 'nofold' when there is no usable fold (counts as vetoed)."""
    f = {k: False for k in ("a", "b", "c", "d", "e", "nofold")}
    if not st.get("ok") or st.get("mes") is None or st["mes"] <= 0:
        f["nofold"] = True
        if st.get("ok"):
            f["d"] = st["n_good"] < 2
            f["e"] = st["dur_ratio"] > 1.5
        return f
    f["a"] = st.get("dominance", 0) > 0.7 and st["n_good"] >= 3
    f["b"] = st.get("dof", 0) >= 1 and st["chi2"] / st["dof"] > 3
    f["c"] = st.get("oddeven") is not None and st["oddeven"] > 3
    f["d"] = st["n_good"] < 2
    f["e"] = st["dur_ratio"] > 1.5
    return f


def flags_v2(st):
    f = flags_v1(st)
    if f["nofold"]:
        return {**f, "a": False, "b": False}
    f["a"] = st.get("mes_loo") is not None and st["mes_loo"] < 0.5 * st["mes"]
    f["b"] = st.get("dof", 0) >= 1 and st["chi2"] > CHI2.ppf(0.999, st["dof"])
    return f


def match_of(P, T0, inj):
    if P is None or T0 is None:
        return False
    dt = ((T0 - inj["t0"] + inj["P"] / 2) % inj["P"]) - inj["P"] / 2
    return abs(P - inj["P"]) / inj["P"] < 0.01 and abs(dt) < inj["t14_h"] / 48


# ---------------------------------------------------------------- skye-like (f)
EDGES = np.arange(1324.0, 1354.5, 0.25)


def hot_bins(stats_list):
    """stats_list: top-peak stats of training nulls with SDE >= 7."""
    h = np.zeros(len(EDGES) - 1)
    for st in stats_list:
        if st.get("ev_t"):
            h += np.histogram(st["ev_t"], EDGES)[0]
    mu = h[h > 0].mean() if (h > 0).any() else 0
    return h > mu + 3 * np.sqrt(mu)


def skye_flag(st, hot):
    if not st.get("ok") or st.get("mes") is None or st["mes"] <= 0 or not st.get("ev_t"):
        return True
    idx = np.clip(np.digitize(st["ev_t"], EDGES) - 1, 0, len(hot) - 1)
    keep = ~hot[idx]
    if keep.all():
        return False
    if not keep.any():
        return True
    d, e = np.array(st["ev_d"])[keep], np.array(st["ev_err"])[keep]
    w = 1 / e ** 2
    mes_nh = np.sum(w * d) / np.sqrt(np.sum(w))
    return mes_nh < 0.5 * st["mes"]


# ---------------------------------------------------------------- stats helpers
def wilson(k, n, z=1.96):
    return X._wilson(k, n, z)


def mcnemar(b, c):
    return X._mcnemar(b, c)


def eff_table(stat_i, match_i, stat_n, fap):
    t = thr(stat_n, fap)
    return (stat_i >= t) & match_i, t


def boot_diff(rules, tic_i, tic_n, sel, fap, rng, n_boot=1000):
    """rules: list of two (stat_i, match_i, stat_n); returns point and 95 % CI of eff(rule0) - eff(rule1) on sel,
    thresholds re-derived per resample (star-cluster bootstrap of injection stars and null stars)."""
    si, sn = np.unique(tic_i), np.unique(tic_n)
    gi = {t: np.where(tic_i == t)[0] for t in si}
    gn = {t: np.where(tic_n == t)[0] for t in sn}

    def one(ii, nn):
        e = []
        for s_i, m_i, s_n in rules:
            t = thr(s_n[nn], fap)
            d = ((s_i[ii] >= t) & m_i[ii])[sel[ii]]
            e.append(d.mean() if d.size else np.nan)
        return e[0] - e[1]

    pt = one(np.arange(len(tic_i)), np.arange(len(tic_n)))
    bs = []
    for _ in range(n_boot):
        ii = np.concatenate([gi[t] for t in rng.choice(si, len(si))])
        nn = np.concatenate([gn[t] for t in rng.choice(sn, len(sn))])
        bs.append(one(ii, nn))
    bs = 100 * np.array(bs)
    return 100 * pt, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def flags_v2s(st, floor=0.10):
    """POST HOC (added after seeing V1/V2 kill fractions): V2 with a fractional depth-error floor in chi2,
    err_e^2 -> err_e^2 + (floor * dbar)^2, so model mismatch at high S/N does not trip the test."""
    f = flags_v2(st)
    if f["nofold"] or not st.get("ev_err") or len(st["ev_err"]) < 2:
        return f
    d, e = np.array(st["ev_d"]), np.array(st["ev_err"])
    e2 = e ** 2 + (floor * st["depth"]) ** 2
    w = 1 / e2
    db = np.sum(w * d) / np.sum(w)
    f["b"] = bool(np.sum((d - db) ** 2 * w) > CHI2.ppf(0.999, len(d) - 1))
    return f

"""Per-event statistics at a TLS peak (see PREDECLARATION.md) for X1 nulls and regenerated injections."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, json, time, argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, "D:/TorchFlat/benchmarks")
import x1_detection as X  # noqa: E402

HERE = Path(__file__).resolve().parent
STEP = X.TLS_BIN_MIN / 1440
NULLS = X.OUT / "nulls"
G, RSUN, MSUN = X.G_CGS, X.RSUN_CM, X.MSUN_G
MAD = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))  # noqa: E731


def bin_lc2(t, f, seg, width_min=X.TLS_BIN_MIN):
    w = width_min / 1440
    tb, fb, sb = [], [], []
    for s in np.unique(seg):
        m = seg == s
        idx = np.floor((t[m] - t[m][0]) / w).astype(int)
        n = np.bincount(idx)
        ok = n >= 3
        tb.append((np.bincount(idx, t[m]) / np.maximum(n, 1))[ok])
        fb.append((np.bincount(idx, f[m]) / np.maximum(n, 1))[ok])
        sb.append(np.full(int(ok.sum()), s, dtype=np.int16))
    return np.concatenate(tb), np.concatenate(fb), np.concatenate(sb)


def t14max(P, depth_frac, star):
    R = star["radius"] * RSUN
    M = float(np.clip(10 ** star["logg"] * R ** 2 / G / MSUN, 0.1, 2.5)) * MSUN
    aRs = (G * M * (P * 86400) ** 2 / (4 * np.pi ** 2)) ** (1 / 3) / R
    k = np.sqrt(max(0.0, depth_frac))
    return P / np.pi * np.arcsin(min(1.0, (1 + k) / aRs))


def _wmean(d, e):
    w = 1 / e ** 2
    return float(np.sum(w * d) / np.sum(w)), float(1 / np.sqrt(np.sum(w)))


def event_stats(t, f, s, P, T0, D, depth_frac, star):
    """All pre-declared statistics at one (P, T0, D)."""
    out = {"P": P, "T0": T0, "D": D}
    ph = ((t - T0 + P / 2) % P) - P / 2
    ep = np.round((t - T0) / P).astype(int)
    intr = np.abs(ph) < D / 2
    oot = np.abs(ph) > D
    if oot.sum() < 50 or intr.sum() < 2:
        return {**out, "ok": False}
    fo = f[oot]
    b0, s1 = float(np.median(fo)), float(MAD(fo))
    # red-noise factor from D-long oot chunks within segments
    to, so = t[oot], s[oot]
    means, counts = [], []
    for sg in np.unique(so):
        m = so == sg
        ci = np.floor((to[m] - to[m][0]) / D).astype(int)
        c = np.bincount(ci)
        sm = np.bincount(ci, fo[m])
        keep = c > 0
        means.append(sm[keep] / c[keep]); counts.append(c[keep])
    means, counts = np.concatenate(means), np.concatenate(counts)
    beta = 1.0
    if len(counts):
        full = counts >= 0.8 * np.median(counts)
        if full.sum() >= 10:
            beta = max(1.0, MAD(means[full]) * np.sqrt(np.median(counts[full])) / s1) if s1 > 0 else 1.0
    n_exp = max(1, int(round(D / STEP)))
    evs = []
    for e in np.unique(ep[intr]):
        m = intr & (ep == e)
        n = int(m.sum())
        evs.append((int(e), n, min(1.0, n / n_exp), b0 - float(np.mean(f[m]))))
    ev = np.array(evs, dtype=float)                   # epoch, n, cov, depth
    n_good = int(np.sum(ev[:, 2] >= 0.5))
    use = (ev[:, 1] >= 2) & (ev[:, 2] >= 0.25)
    out.update({"ok": True, "b0": b0, "sigma1": s1, "beta": beta, "n_exp": n_exp, "n_events": len(ev),
                "n_good": n_good, "n_usable": int(use.sum()),
                "dur_ratio": D / t14max(P, depth_frac, star)})
    if use.sum() == 0 or s1 <= 0:
        return {**out, "mes": None}
    u = ev[use]
    d = u[:, 3]
    err = beta * s1 / np.sqrt(u[:, 1])
    ses = d / err
    dbar, ebar = _wmean(d, err)
    mes = dbar / ebar
    out.update({"mes": mes, "depth": dbar,
                "ev_t": [float(T0 + P * x) for x in u[:, 0]], "ev_ses": [float(x) for x in ses],
                "ev_d": [float(x) for x in d], "ev_err": [float(x) for x in err], "ev_epoch": [int(x) for x in u[:, 0]]})
    if mes > 0:
        out["dominance"] = float(np.max(np.abs(ses)) / mes)
    if len(u) >= 2:
        out["chi2"] = float(np.sum((d - dbar) ** 2 / err ** 2))
        out["dof"] = len(u) - 1
        j = int(np.argmax(np.abs(ses)))
        keep = np.arange(len(u)) != j
        dl, el = _wmean(d[keep], err[keep])
        out["mes_loo"] = dl / el
        odd = (u[:, 0] % 2).astype(bool)
        if odd.any() and (~odd).any():
            do, eo = _wmean(d[odd], err[odd])
            de, ee = _wmean(d[~odd], err[~odd])
            out["oddeven"] = abs(do - de) / np.sqrt(eo ** 2 + ee ** 2)
    return out


DUR_GRID_H = np.array([0.33, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12])


def box_fit(t, f, P):
    """Best (T0, D, depth) at fixed period by a box search on the folded binned light curve (exploratory (g))."""
    s1 = MAD(f) or 1e-9
    b0 = np.median(f)
    ph = (t - t.min()) % P
    o = np.argsort(ph)
    ph, x = ph[o], (b0 - f[o])
    ph2 = np.concatenate([ph, ph + P])
    cs = np.concatenate([[0], np.cumsum(np.concatenate([x, x]))])
    cen = np.arange(0, P, STEP)
    best = (-np.inf, None, None, None)
    for dh in DUR_GRID_H:
        D = dh / 24
        if D > 0.15 * P:
            break
        lo = np.searchsorted(ph2, (cen - D / 2) % P)
        hi = np.searchsorted(ph2, ((cen - D / 2) % P) + D)
        n = hi - lo
        ssum = cs[hi] - cs[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            snr = np.where(n >= 2, ssum / np.sqrt(np.maximum(n, 1)) / s1, -np.inf)
        i = int(np.argmax(snr))
        if snr[i] > best[0]:
            best = (snr[i], t.min() + cen[i], D, ssum[i] / n[i])
    return best[1], best[2], best[3]


def analyse_lc(t, f, s, mres, star, extra_peaks=True):
    """Stats at the stored top TLS peak plus (exploratory) the other stored top-5 peaks."""
    if mres.get("period") is None or mres.get("t0") is None or mres.get("duration_d") is None:
        return {"top": {"ok": False}, "others": []}
    top = event_stats(t, f, s, mres["period"], mres["t0"], mres["duration_d"], 1 - (mres["depth"] or 1.0), star)
    top["sde"] = mres["sde"]
    others = []
    if extra_peaks:
        for P, pw in mres["top5"][1:]:
            T0, D, dep = box_fit(t, f, P)
            if T0 is None:
                continue
            st = event_stats(t, f, s, P, T0, D, max(0.0, dep), star)
            st["sde"] = pw
            for k in ("ev_t", "ev_ses", "ev_d", "ev_err", "ev_epoch"):
                st.pop(k, None)
            others.append(st)
    return {"top": top, "others": others}


def load_sample():
    return {r["tic"]: r for r in X.build_sample()}


def null_job(args):
    tic, row, star = args
    z = np.load(NULLS / f"tic{tic}.npz")
    t, seg = z["t"].astype(np.float64), z["seg"].astype(np.int32)
    res = {"tic": tic, "k": row["k"], "kind": "null", "methods": {}}
    for m, key in (("umi", "umi_raw"), ("biweight", "bw_raw")):
        y = X.seg_renorm(z[key].astype(np.float64), seg, np.ones(len(t), bool))
        chk = X.diagnostics(t, y, None)["sigma_1"] / row["methods"][m]["sigma_1"]
        tb, fb, sb = bin_lc2(t, y, seg)
        r = analyse_lc(tb, fb, sb, row["methods"][m], star)
        r["sigma1_check"] = chk
        res["methods"][m] = r
    return res


def inj_job(args):
    tic, k, row, star = args
    p = HERE / "inj" / f"tic{tic}_k{k}.npz"
    z = np.load(p)
    res = {"tic": tic, "k": k, "kind": "inj", "methods": {}}
    for m in ("umi", "biweight"):
        res["methods"][m] = analyse_lc(z["t"], z[f"f_{m}"], z["s"].astype(np.int32), row["methods"][m], star)
    return res


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["nulls", "inj"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sample = load_sample()
    rows = [r for r in X._read_runs() if r["status"] == "ok" and r["bin"].startswith("core")]
    if a.what == "nulls":
        out = HERE / "stats_nulls.jsonl"
        jobs = [(r["tic"], r, sample[r["tic"]]) for r in rows if r["k"] == X.N_INJ]
        fn = null_job
    else:
        out = HERE / "stats_inj.jsonl"
        done_regen = [json.loads(line) for line in (HERE / "regen_index.jsonl").read_text().splitlines()]
        ok = {(r["tic"], r["k"]) for r in done_regen if r["status"] == "ok"}
        jobs = [(r["tic"], r["k"], r, sample[r["tic"]]) for r in rows if r["k"] < X.N_INJ and (r["tic"], r["k"]) in ok]
        fn = inj_job
    done = set()
    if out.exists():
        done = {(r["tic"], r["k"]) for r in map(json.loads, out.read_text().splitlines())}
    jobs = [j for j in jobs if (j[0], j[1]["k"] if a.what == "nulls" else j[1]) not in done]
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"{len(jobs)} jobs", flush=True)
    t0 = time.perf_counter()
    with open(out, "a") as fh:
        it = map(fn, jobs) if a.workers <= 1 else mp.get_context("spawn").Pool(a.workers).imap_unordered(fn, jobs, 4)
        for i, res in enumerate(it, 1):
            fh.write(json.dumps(res) + "\n")
            if i % 250 == 0:
                print(f"{i}/{len(jobs)} {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

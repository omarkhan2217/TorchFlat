"""PROTOTYPE: GP-whitened blind transit search ("the better search"), go/no-go against biweight + TLS.

Design (from the GP-spike verification, .superpowers/sdd/gp-spike-verify/REPORT.md):
  detrender (biweight, or UMI alpha=1)  ->  per-segment mean normalisation  ->  10-min grid residual r
  pass 1: fit a celerite2 GP (SHO "rotation" term, Q <= 10 + SHO Q=1/sqrt2 + jitter; upward 5-sigma clip)
          -> whitened single-event statistic for every cell and duration:
             depth d = -(m^T C^-1 r)/(m^T C^-1 m),  sigma = (m^T C^-1 m)^-1/2   (m = box of n cells)
          -> blind inverse-variance fold over periods (torchflat.search.fold_search); no rotation-period
             exclusion: on quiet stars the rotation term can lock onto the planet's own period (GP spike)
  pass 2: mask the pass-1 candidate's cells (+-1 D around each event), refit the GP hyperparameters on the
          rest (so the noise model cannot absorb the transit), recompute the statistic on all cells, fold again.
          Skipped (pass-1 model kept) if the mask would cover more than 1/3 of the cells.
  clip:   upward 5-sigma outliers against the GP prediction over ALL finite cells, +1 cell of flare tail,
          accumulated across passes (v1 un-clipped flares inside the mask and turned them into MES 20-150 dips)
  veto:   single-event dominance at the final peak (one event > 70 % of the statistic, >= 2 events)
v2 (2026-09-28) after the v1 review: see results/gp_search_v2/PREREGISTRATION.md.
The detection statistic is the final peak MES (0 if vetoed); thresholds are empirical (null light curves).

Usage (Celix venv; X1_NORM=mean so the X1 helpers normalise by the mean):
  python benchmarks/gp_search.py select            # stratified go/no-go sample -> results/gp_search/selection.json
  python benchmarks/gp_search.py run --workers 5   # arms bwgp, umigp; append-only results/gp_search_v2/runs.jsonl
  python benchmarks/gp_search.py analyze           # vs E1 biweight+TLS and E1-a1 UMI(alpha=1)+TLS
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

STEP = 10 / 1440
SEL = HERE / "results" / "gp_search" / "selection.json"      # frozen with v1; v1 rows stay in that folder
OUT = HERE / "results" / "gp_search_v2"
E1 = HERE / "results" / "x1_detection_meannorm"
E1A1 = HERE / "results" / "x1_detection_meannorm_a1"
N_CELLS = (3, 5, 7, 9, 13, 19, 25, 37, 49, 73)        # box lengths: 30 min .. 12.2 h (TLS reaches ~30 min)
Q_MAX = 10.0
MASK_HALF_D = 1.0
MAX_MASK_FRAC = 1 / 3
MIN_FIT_CELLS = 100
VETO_SHARE, VETO_MIN_EVENTS = 0.7, 2
SEED = 20260927


# ---------------------------------------------------------------- noise model
def _mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def _fit_params(t, y, starts):
    from scipy.optimize import minimize
    import gp_spike as GP
    lo = np.log([1e-7, 0.1, 0.5, 1e-7, 0.02, 1e-7])
    hi = np.log([1.0, 30.0, Q_MAX, 1.0, 3.0, 0.1])
    best = None
    for p0 in starts:
        p0 = np.clip(p0, lo + 1e-6, hi - 1e-6)
        r = minimize(GP._nll, p0, args=(t, y), method="L-BFGS-B", bounds=list(zip(lo, hi)))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def fit_noise(t, y, use=None, clip0=None):
    """GP noise model fitted on the finite, unclipped cells where `use` (default: all) holds. Upward 5-sigma
    outliers against the GP prediction are flagged over ALL finite cells (plus one cell of flare tail), OR-ed
    with clip0, and excluded from a refit; downward points are never clipped. Returns {"logp", "params", "clip"}.
    Raises ValueError below MIN_FIT_CELLS usable cells (celerite2 crashes natively on an empty or NaN fit)."""
    import gp_spike as GP
    fin = np.isfinite(y)
    clip = np.zeros(y.size, bool) if clip0 is None else clip0.copy()
    use = (fin if use is None else (use & fin)) & ~clip
    if use.sum() < MIN_FIT_CELLS:
        raise ValueError(f"fit_noise: only {int(use.sum())} usable cells")
    tt, yy = t[use], y[use]
    jit0 = max(_mad(np.diff(yy)) / np.sqrt(2), 1e-7)
    var_red = max(np.var(yy) - jit0 ** 2, (0.1 * np.std(yy)) ** 2)
    try:
        from astropy.timeseries import LombScargle
        f, pw = LombScargle(tt, yy).autopower(minimum_frequency=1 / 15, maximum_frequency=1 / 0.15)
        p_ls = 1 / f[np.argmax(pw)]
    except Exception:
        p_ls = 2.0
    base = [np.sqrt(var_red / 2), p_ls, 3.0, np.sqrt(var_red / 2), 0.2, jit0]
    p = _fit_params(tt, yy, [np.log(base), np.log([base[0], 5.0, 2.0, base[3], 0.5, jit0])])
    e = np.full(y.size, np.nan)
    e[fin] = y[fin] - GP._make_gp(p, tt).predict(yy, t=t[fin])
    out = np.zeros(y.size, bool)
    out[fin] = e[fin] > 5 * _mad(e[use])
    out[1:] |= out[:-1].copy()                                 # ponytail: one cell of flare tail; dilate more if tails leak
    new = out & use
    clip |= out
    if new.any():
        p = _fit_params(t[use & ~clip], y[use & ~clip], [p])
    if not np.all(np.isfinite(p)):
        raise ValueError("fit_noise: non-finite hyperparameters")
    return {"logp": p, "params": np.exp(p).tolist(), "clip": clip}


def gp_ses(fit, t, y, n_cells_list):
    """Whitened single-event depth and sigma for every cell (window centre) and duration: arrays [K, G].
    m^T C^-1 m for every box comes from 2-D prefix sums of the explicit C^-1 (one N-column solve, O(1) per box)."""
    import gp_spike as GP
    G = t.size
    idx = np.nonzero(np.isfinite(y) & ~fit["clip"])[0]
    gp = GP._make_gp(fit["logp"], t[idx])
    z = gp.apply_inverse(y[idx])
    cz = np.concatenate([[0.0], np.cumsum(z)])
    S = np.zeros((idx.size + 1, idx.size + 1))                  # ponytail: N^2 memory (~110 MB at N=3700)
    S[1:, 1:] = gp.apply_inverse(np.eye(idx.size))
    np.cumsum(S, axis=0, out=S)
    np.cumsum(S, axis=1, out=S)
    K = len(n_cells_list)
    dip = np.full((K, G), np.nan)
    sig = np.full((K, G), np.nan)
    for k, n in enumerate(n_cells_list):
        h = n // 2
        lo = np.searchsorted(idx, idx - h, side="left")
        hi = np.searchsorted(idx, idx + h, side="right")
        ok = (hi - lo) >= (n + 1) // 2
        cols = np.nonzero(ok)[0]
        num = cz[hi[cols]] - cz[lo[cols]]
        a, b = lo[cols], hi[cols]
        den = S[b, b] - S[a, b] - S[b, a] + S[a, a]             # sum of C^-1[a:b, a:b]
        good = den > 0
        centre = idx[cols[good]]
        dip[k, centre] = -num[good] / den[good]
        sig[k, centre] = 1.0 / np.sqrt(den[good])
    return dip, sig


def single_event_veto(shares, max_share=VETO_SHARE, min_events=VETO_MIN_EVENTS):
    shares = np.asarray(shares, float)
    return bool(shares.size >= min_events and shares.max() > max_share)


def _fold(t, dip, sig, n_list, period_max):
    import torch
    from torchflat import search as S
    dev = "cuda" if torch.cuda.is_available() else "cpu"        # ponytail: GPU fold is 25x faster, same result
    T = lambda a: torch.as_tensor(np.asarray(a, np.float64), device=dev)  # noqa: E731
    return S.fold_search(T(t), T(dip), T(sig), T([n * STEP for n in n_list]), period_max=period_max)


def _event_shares(t, dip, sig, k, period, t0):
    tc = t0 + period * np.arange(np.ceil((t[0] - t0) / period), np.floor((t[-1] - t0) / period) + 1)
    c = np.clip(np.round((tc - t[0]) / STEP).astype(int), 0, t.size - 1)
    d, s = dip[k, c], sig[k, c]
    ok = np.isfinite(d) & np.isfinite(s) & (s > 0)
    w = d[ok] / s[ok] ** 2
    tot = w.sum()
    return (w / tot) if tot > 0 else np.array([])


def search(t, y, seg, n_cells=N_CELLS, period_max=None):
    """Two-pass GP-whitened blind search on a regular grid (t: cell centres; y: residual, NaN = empty)."""
    n_list = list(n_cells)
    fit1 = fit_noise(t, y)
    d1, s1 = gp_ses(fit1, t, y, n_list)
    r1 = _fold(t, d1, s1, n_list, period_max)
    if r1["status"] != "ok":
        return {"status": "no_events", "pass1": None}
    P, t0, D = r1["period"], r1["t0"], r1["duration"]
    ph = ((t - t0 + P / 2) % P) - P / 2
    mask = np.abs(ph) <= MASK_HALF_D * D
    fin = np.isfinite(y)
    refit = (mask & fin).sum() <= MAX_MASK_FRAC * fin.sum()
    fit2 = fit_noise(t, y, use=~mask, clip0=fit1["clip"]) if refit else fit1
    d2, s2 = gp_ses(fit2, t, y, n_list) if refit else (d1, s1)
    r2 = _fold(t, d2, s2, n_list, period_max)
    if r2["status"] != "ok":
        return {"status": "no_events", "pass1": {"period": P, "mes": r1["mes"]}}
    shares = _event_shares(t, d2, s2, r2["k"], r2["period"], r2["t0"])
    vetoed = single_event_veto(shares)
    return {"status": "ok", "period": r2["period"], "t0": r2["t0"], "duration_d": r2["duration"],
            "mes_raw": r2["mes"], "mes": 0.0 if vetoed else r2["mes"], "sde": r2["sde"], "depth": r2["depth"],
            "n_events": r2["n_events"], "top5": r2["top"],
            "veto": {"single_event": vetoed, "max_share": float(shares.max()) if shares.size else None},
            "pass1": {"period": P, "t0": t0, "mes": r1["mes"]},
            "params1": fit1["params"], "params2": fit2["params"],
            "n_clip": int(fit2["clip"].sum()), "n_masked": int(mask.sum()), "refit": bool(refit)}


def grid_residual(t, y, common, seg):
    """10-min grid of y on the `common` cadences, keeping cells with >= 3 cadences (as E1's bin_lc), minus each
    segment's mean. Returns cell centres, residual (NaN = empty) and segment id per cell."""
    import torch
    from torchflat import search as S
    gt, gf, gs = (a.numpy() for a in S.bin_to_grid(torch.tensor(t), torch.tensor(y), torch.tensor(common),
                                                   torch.tensor(seg.astype(np.int64)), STEP))
    tv = t[common]
    cnt = np.bincount(np.floor((tv - tv.min()) / STEP).astype(int), minlength=gt.size)[:gt.size]
    r = np.where(cnt >= 3, gf, np.nan)
    for s in np.unique(gs[np.isfinite(r)]):
        m = np.isfinite(r) & (gs == s)
        r[m] -= r[m].mean()
    return gt, r, gs


# ---------------------------------------------------------------- go/no-go harness
def _beta3h_from_npz(path):
    import x1_detection as X
    d = np.load(path)
    t, seg, x = d["t"], d["seg"].astype(int), d["bw_raw"].astype(float)
    y = X.seg_renorm(x, seg, np.isfinite(x))
    tb, fb = X.bin_lc(t, y, seg)
    s10 = _mad(fb)
    nb = fb.size // 18
    means = fb[: nb * 18].reshape(nb, 18).mean(1)
    return float(_mad(means) / (s10 / np.sqrt(18))) if s10 > 0 and nb > 10 else None


def cmd_select(args):
    dest = SEL
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise SystemExit(f"{dest} exists (frozen)")
    rows = [json.loads(l) for l in open(E1 / "runs.jsonl") if json.loads(l)["status"] == "ok"]
    rows = [r for r in rows if r["bin"].startswith("core")]
    tics = sorted({r["tic"] for r in rows if r["k"] == 3})
    beta = {}
    for i, tic in enumerate(tics):
        p = E1 / "nulls" / f"tic{tic}.npz"
        if p.exists():
            beta[tic] = _beta3h_from_npz(p)
        if (i + 1) % 500 == 0:
            print(f"beta: {i + 1}/{len(tics)}", flush=True)
    red = {t for t, b in beta.items() if b is not None and b >= 1.2}
    quiet = {t for t, b in beta.items() if b is not None and b < 1.2}
    rng = np.random.default_rng(SEED)
    red_inj = [(r["tic"], r["k"]) for r in rows if r["k"] < 3 and r["tic"] in red]
    red_nul = [(r["tic"], 3) for r in rows if r["k"] == 3 and r["tic"] in red]
    q_inj_all = [(r["tic"], r["k"]) for r in rows if r["k"] < 3 and r["tic"] in quiet
                 and 7 <= r["inj"]["snr_exp_realised"] < 15]
    q_nul_all = [(r["tic"], 3) for r in rows if r["k"] == 3 and r["tic"] in quiet]
    q_inj = [q_inj_all[i] for i in sorted(rng.choice(len(q_inj_all), min(300, len(q_inj_all)), replace=False))]
    q_nul = [q_nul_all[i] for i in sorted(rng.choice(len(q_nul_all), min(300, len(q_nul_all)), replace=False))]
    sel = {"created": datetime.now().isoformat(), "seed": SEED, "beta3h": {str(k): v for k, v in beta.items()},
           "red": {"inj": red_inj, "null": red_nul}, "quiet": {"inj": q_inj, "null": q_nul}}
    dest.write_text(json.dumps(sel))
    print(f"red/mid stars (beta3h >= 1.2): {len(red)}; injections {len(red_inj)}, nulls {len(red_nul)}; "
          f"quiet control: injections {len(q_inj)}, nulls {len(q_nul)}")


def _job(args):
    star, k, arms = args
    import torch
    torch.set_num_threads(1)
    import x1_detection as X
    import umi_variants as UV
    t0 = time.perf_counter()
    key = {"tic": star["tic"], "k": k}
    try:
        t, f, valid, seg = X.load_lc(star["file"])
        inj = None
        if k < X.N_INJ:
            inj, model = X.make_injection(star, t, valid, np.random.default_rng([X.SEED, star["tic"], k]))
            f = f * model
        det = {"bwgp": X.detrend_biweight(t, f, valid), "umigp": UV.detrend(t, f, valid, seg, 1.0, 0.0)}
        common = valid & np.isfinite(det["bwgp"]) & np.isfinite(det["umigp"])
        out = {**key, "status": "ok", "inj": inj, "methods": {}}
        for arm in arms:
            gt, r, gs = grid_residual(t, X.seg_renorm(det[arm], seg, common), common, seg)
            tc = t[common]
            out["methods"][arm] = search(gt, r, gs, period_max=(tc.max() - tc.min()) / 2)   # = E1's TLS pmax
        out["seconds"] = time.perf_counter() - t0
        return out
    except Exception as e:
        return {**key, "status": "error", "error": f"{type(e).__name__}: {e}"[:300], "seconds": time.perf_counter() - t0}


def cmd_run(args):
    import x1_detection as X
    if X.NORM != "mean":
        raise SystemExit("set X1_NORM=mean (E1 convention) before running")
    if not (OUT / "PREREGISTRATION.md").exists():
        raise SystemExit(f"write {OUT / 'PREREGISTRATION.md'} first")
    sel = json.loads(SEL.read_text())
    sample = {r["tic"]: r for r in X.build_sample()}
    keys = [tuple(x) for s in ("red", "quiet") for part in ("inj", "null") for x in sel[s][part]]
    keys = list(dict.fromkeys(keys))
    done = set()
    if (OUT / "runs.jsonl").exists():
        done = {(r["tic"], r["k"]) for r in (json.loads(l) for l in open(OUT / "runs.jsonl"))
                if not r["status"].startswith("error")}
    arms = tuple(args.arms.split(","))
    jobs = [(sample[t], k, arms) for t, k in keys if (t, k) not in done]
    if args.limit:
        jobs = jobs[: args.limit]
    import mbs_eval as M
    M._append(OUT / "provenance.jsonl", {**M._provenance("gp_search", {"n_jobs": len(jobs), "arms": arms}),
                                         "config": {"N_CELLS": N_CELLS, "Q_MAX": Q_MAX, "MASK_HALF_D": MASK_HALF_D,
                                                    "MAX_MASK_FRAC": MAX_MASK_FRAC, "MIN_FIT_CELLS": MIN_FIT_CELLS,
                                                    "VETO": [VETO_SHARE, VETO_MIN_EVENTS]}})
    print(f"gp_search: {len(jobs)} jobs, arms {arms}", flush=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool, open(OUT / "runs.jsonl", "a") as fh:
        it = pool.imap_unordered(_job, jobs, chunksize=1)
        for i in range(1, len(jobs) + 1):
            try:
                res = it.next(timeout=1800)        # a natively crashed worker loses its task; don't hang forever
            except mp.TimeoutError:
                print(f"no result for 30 min after {i - 1}/{len(jobs)}: a worker died; `analyze` lists missing keys, "
                      "`run` again retries them", flush=True)
                break
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if i % 20 == 0 or i == len(jobs):
                el = time.perf_counter() - t0
                print(f"[{datetime.now():%H:%M:%S}] {i}/{len(jobs)} eta {(len(jobs) - i) * el / i / 60:.0f} min", flush=True)


def cmd_analyze(args):
    import x1_detection as X
    sel = json.loads(SEL.read_text())
    gp = {(r["tic"], r["k"]): r for r in (json.loads(l) for l in open(OUT / "runs.jsonl")) if r["status"] == "ok"}
    e1 = {(r["tic"], r["k"]): r for r in (json.loads(l) for l in open(E1 / "runs.jsonl")) if r["status"] == "ok"}
    a1 = {}
    if (E1A1 / "runs.jsonl").exists():
        a1 = {(r["tic"], r["k"]): r for r in (json.loads(l) for l in open(E1A1 / "runs.jsonl")) if r["status"] == "ok"}
    for stratum in ("red", "quiet"):
        keys = [tuple(x) for part in ("inj", "null") for x in sel[stratum][part]]
        rows = []
        missing = [k for k in keys if k not in gp]
        print(f"{stratum}: {len(missing)}/{len(keys)} selected keys have no ok GP row "
              f"({100 * len(missing) / len(keys):.1f} %; pre-registered stop above 2 %): {missing[:10]}")
        for key in keys:
            if key not in gp or key not in e1:
                continue
            m = {"biweight": e1[key]["methods"]["biweight"]}
            if key in a1:
                m["umi_a1"] = a1[key]["methods"]["umi"]
            for arm, x in gp[key]["methods"].items():
                mes = x.get("mes") if x.get("status") == "ok" else None
                m[arm] = {"period": x.get("period"), "t0": x.get("t0"), "sde": x.get("sde"),
                          "mes": mes if mes is not None and np.isfinite(mes) else 0.0}
            rows.append({**e1[key], "methods": m})
        print(f"{stratum}: {len(rows)} light curves merged")
        pairs = [(("bwgp", "mes"), ("biweight", "sde")), (("umigp", "mes"), ("biweight", "sde"))]
        if a1:
            pairs += [(("umi_a1", "sde"), ("biweight", "sde")), (("umigp", "mes"), ("umi_a1", "sde"))]
        print("note: the fixed 'sde7'/'sde9' rows of analyze() are MES 7/9 for GP arms - not comparable; use fap1/fap5/pROC")
        for a, b in pairs:
            n_have = sum(a[0] in r["methods"] and b[0] in r["methods"] for r in rows)
            if n_have < len(rows):
                print(f"skip {a[0]} vs {b[0]} ({stratum}): only {n_have}/{len(rows)} rows have both arms")
            else:
                X.analyze(OUT, rows=rows, arms=(a, b), out_name=f"{stratum}_{a[0]}_vs_{b[0]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "run", "analyze"])
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arms", default="bwgp,umigp")
    a = ap.parse_args()
    {"select": cmd_select, "run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)

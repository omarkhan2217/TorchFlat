"""X1: injection-recovery DETECTION experiment across TESS magnitude (referee R1/R2).

Tests whether UMI changes transit *detection* relative to the wotan biweight.
The spec is audit/referee/A-detection.md (§R2, experiment E1); the plan is
audit/REFEREE-REVISION-PLAN.md (X1).

Setup:
  - Data: local TESS sector-1 SPOC 2-min PDCSAP files.
  - Stars: dwarfs, excluding TOI hosts and TESS EBs, stratified into 1-mag Tmag
    bins with a seeded draw.
  - Signals: 3 batman limb-darkened injections plus 1 null per star. Periods are
    log-uniform in 1-13 d, b ~ U(0, 0.9), T14 follows from the stellar density,
    and the depth is set for an expected S/N log-uniform in 4-40 using the
    header CDPP.
  - Detrending: UMI (alpha=2, the current estimator) and wotan biweight, both
    with a 0.5 d window and the same 0.25 d gap segments. Each output is
    divided by its per-segment median, and both methods are searched on a
    common cadence mask.
  - Search: blind TLS 1.32 over 0.5 d to baseline/2.
  - Detection: judged in `analyze` (SDE threshold from null false-alarm
    rates, period within 1 %, epoch within T14/2).

Usage, in the Celix ROCm venv (it has wotan, TLS 1.32 and batman):
  python benchmarks/x1_detection.py census          # header census of the S1 files
  python benchmarks/x1_detection.py parity          # GPU kernel vs CPU fallback, 10 stars
  python benchmarks/x1_detection.py run --pilot 6   # pilot: 6 stars x 4 variants
  python benchmarks/x1_detection.py run             # full run; resumable, append-only
  python benchmarks/x1_detection.py analyze

Outputs go to benchmarks/results/x1_detection/ and are never overwritten.
runs.jsonl is append-only, with one line per (tic, k) job. Null light curves
are kept in nulls/ for the X3 null-statistics analysis.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # always use the working-tree torchflat

S1_DIR = Path(os.environ.get("X1_S1_DIR", "C:/Users/USER/Desktop/Website/trips-section/Celix/data/fits"))
CAT_DIR = Path(os.environ.get("X1_CAT_DIR", "C:/Users/USER/Desktop/Website/trips-section/Celix/data/catalogs"))
OUT = Path(os.environ.get("X1_OUT", str(REPO / "benchmarks" / "results" / "x1_detection")))
# Per-segment normalisation before TLS. X1 used "median"; E1 (normalisation-corrected re-run) uses "mean",
# because TLS measures depth against a baseline of exactly 1 in the mean sense (see
# .superpowers/sdd/detection-research/RESULTS.md). Set via the environment so spawned workers inherit it.
NORM = os.environ.get("X1_NORM", "median")
if NORM not in ("median", "mean"):
    raise SystemExit(f"X1_NORM must be 'median' or 'mean', got {NORM!r}")

SEED = 20260923
QUALITY_BITMASK = 3455          # torchflat._utils.TESS_QUALITY_BITMASK
MIN_VALID = 12_000              # valid cadences required per light curve
WINDOW_D = 0.5                  # both methods
BREAK_D = 0.25                  # gap that starts a new segment, both methods
ALPHA = float(os.environ.get("X1_ALPHA", "2.0"))   # UMI asymmetry; E1-a1 ("search mode") uses 1.0
# Which arms get a TLS search (both are always detrended, for the common cadence mask). E1-a1 runs "umi" only
# and reuses E1's deterministic biweight rows.
TLS_METHODS = tuple(os.environ.get("X1_METHODS", "umi,biweight").split(","))
LD_U = (0.4, 0.2)               # TESS quadratic LD fallback (tier1_stress_tests.py L40-41)
P_RANGE = (1.0, 13.0)           # d, log-uniform
SNR_RANGE = (2.0, 30.0)         # expected S/N, log-uniform (pilot: 4-40 left ~75 % of injections trivially detectable)
TLS_BIN_MIN = 10.0              # TLS searches 10-min bins (pilot: 2.9x faster, SDE within ~0.5 of full 2-min)
B_MAX = 0.9
N_INJ = 3                       # injections per star; k = 3 is the null
CORE_BINS = [(m, m + 1) for m in range(7, 15)]     # [7,8) ... [14,15)
EDGE_BINS = [(0.0, 7.0), (15.0, 16.0)]
N_CORE, N_NULL_ONLY, N_EDGE = 200, 200, 100
G_CGS, RSUN_CM, MSUN_G, REARTH_RSUN = 6.674e-8, 6.957e10, 1.989e33, 0.009168


# ---------------------------------------------------------------------------
# Census and sample
# ---------------------------------------------------------------------------
def _header_row(path):
    from astropy.io import fits
    try:
        h0 = fits.getheader(path, 0)
        h1 = fits.getheader(path, 1)
        g = lambda h, k: float(h[k]) if h.get(k) not in (None, "") else float("nan")  # noqa: E731
        return {"tic": int(h0["TICID"]), "tmag": g(h0, "TESSMAG"), "teff": g(h0, "TEFF"),
                "logg": g(h0, "LOGG"), "radius": g(h0, "RADIUS"),
                "cdpp0_5": g(h1, "CDPP0_5"), "cdpp1_0": g(h1, "CDPP1_0"), "cdpp2_0": g(h1, "CDPP2_0"),
                "crowdsap": g(h1, "CROWDSAP"), "file": str(path)}
    except Exception as e:  # unreadable file: keep a row so it is counted, not silently dropped
        return {"tic": -1, "file": str(path), "error": str(e)[:120]}


def cmd_census(args):
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "census.csv"
    if dest.exists():
        print(f"{dest} exists; not overwriting"); return
    files = sorted(S1_DIR.glob("tic*_s0001.fits"))
    if not files:
        raise SystemExit(f"no S1 files in {S1_DIR}")
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_header_row, files, chunksize=64)
    import csv
    keys = ["tic", "tmag", "teff", "logg", "radius", "cdpp0_5", "cdpp1_0", "cdpp2_0", "crowdsap", "file"]
    bad = [r for r in rows if r["tic"] < 0]
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(r for r in rows if r["tic"] >= 0)
    print(f"census: {len(rows) - len(bad)} stars, {len(bad)} unreadable -> {dest}")


def _load_census():
    import csv
    with open(OUT / "census.csv") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("tmag", "teff", "logg", "radius", "cdpp0_5", "cdpp1_0", "cdpp2_0", "crowdsap"):
            r[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
        r["tic"] = int(r["tic"])
    return rows


def _excluded_tics():
    import csv
    ex = set()
    with open(CAT_DIR / "toi_catalog.csv", newline="", encoding="utf-8", errors="replace") as fh:
        ex |= {int(float(r["TIC ID"])) for r in csv.DictReader(fh) if r.get("TIC ID")}
    with open(CAT_DIR / "eb_catalog.csv", newline="", encoding="utf-8", errors="replace") as fh:
        ex |= {int(float(r["tess_id"])) for r in csv.DictReader(fh) if r.get("tess_id")}
    return ex


def build_sample():
    """Seeded stratified draw -> sample.csv (written once). Returns the rows in job-priority order."""
    import csv
    dest = OUT / "sample.csv"
    if dest.exists():
        with open(dest) as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            r["tic"], r["prio"], r["rank"] = int(r["tic"]), int(r["prio"]), int(r["rank"])
            for k in ("tmag", "teff", "logg", "radius", "cdpp0_5", "cdpp1_0", "cdpp2_0", "crowdsap"):
                r[k] = float(r[k])
        return rows
    census, ex = _load_census(), _excluded_tics()
    ok = lambda r: (all(np.isfinite([r["tmag"], r["logg"], r["radius"],  # noqa: E731
                                      r["cdpp0_5"], r["cdpp1_0"], r["cdpp2_0"]]))
                    and min(r["cdpp0_5"], r["cdpp1_0"], r["cdpp2_0"]) > 0
                    and (r["radius"] < 1.5 or r["logg"] >= 4.0) and r["tic"] not in ex)
    pool = [r for r in census if ok(r)]
    rng = np.random.default_rng(SEED)
    out = []

    def draw(bins, n_inj, n_null, prio_inj, prio_null, tag):
        for lo, hi in bins:
            cand = [r for r in pool if lo <= r["tmag"] < hi]
            order = rng.permutation(len(cand))
            cand = [cand[i] for i in order]
            # Spare candidates follow in draw order; `run` replaces failed loads from the same list.
            for i, r in enumerate(cand):
                role = "inj" if i < n_inj else ("null_only" if i < n_inj + n_null else "spare")
                prio = prio_inj if role == "inj" else (prio_null if role == "null_only" else 9)
                out.append({**r, "bin": f"{tag}[{lo:g},{hi:g})", "role": role, "rank": i, "prio": prio})

    draw(CORE_BINS, N_CORE, N_NULL_ONLY, 1, 2, "core")
    draw(EDGE_BINS, N_EDGE, 0, 3, 3, "edge")
    keys = ["tic", "bin", "role", "rank", "prio", "tmag", "teff", "logg", "radius",
            "cdpp0_5", "cdpp1_0", "cdpp2_0", "crowdsap", "file"]
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    n = {}
    for r in out:
        n[(r["bin"], r["role"])] = n.get((r["bin"], r["role"]), 0) + 1
    print(f"sample: {len(pool)} eligible dwarfs, {len(ex)} excluded TICs")
    for k in sorted(n):
        print(f"  {k[0]:>16s} {k[1]:>9s}: {n[k]}")
    return build_sample()


# ---------------------------------------------------------------------------
# Light curve, injection, detrending
# ---------------------------------------------------------------------------
def load_lc(path):
    """Full 2-min cadence grid. Returns t (NaN times rebuilt from CADENCENO), flux, valid, seg."""
    from astropy.io import fits
    with fits.open(path) as h:
        d = h[1].data
        t = np.array(d["TIME"], dtype=np.float64)
        f = np.array(d["PDCSAP_FLUX"], dtype=np.float64)
        q = np.array(d["QUALITY"], dtype=np.int64)
        cad = np.array(d["CADENCENO"], dtype=np.float64)
    ft = np.isfinite(t)
    t = np.interp(cad, cad[ft], t[ft])                      # invalid rows only; fixes audit 01-7
    valid = ft & np.isfinite(f) & ((q & QUALITY_BITMASK) == 0) & (f > 0)
    tv = t[valid]
    seg_v = np.concatenate([[0], np.cumsum(np.diff(tv) > BREAK_D)])
    idx = np.maximum(np.cumsum(valid) - 1, 0)               # forward-fill segment ids to invalid rows
    seg = seg_v[idx].astype(np.int32)
    return t, f, valid, seg


def _transit_centres(t0, P, t):
    n0, n1 = int(np.floor((t.min() - t0) / P)), int(np.ceil((t.max() - t0) / P))
    return t0 + P * np.arange(n0, n1 + 1)


def _covered(tc, t, valid, t14):
    """Number of transits with >= 50 % of their in-transit cadences valid."""
    n = 0
    for c in tc:
        m = np.abs(t - c) < t14 / 2
        if m.sum() > 0 and valid[m].mean() >= 0.5:
            n += 1
    return n


def _batman(t, t0, P, k, aRs, inc):
    import batman
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a, p.inc = t0, P, k, aRs, inc
    p.ecc, p.w, p.u, p.limb_dark = 0.0, 90.0, list(LD_U), "quadratic"
    return batman.TransitModel(p, t).light_curve(p)


def make_injection(star, t, valid, rng):
    """Physical injection targeted at an expected S/N. Returns the params dict and the model (or None)."""
    R = star["radius"] * RSUN_CM
    M = 10 ** star["logg"] * R ** 2 / G_CGS
    m_sun = float(np.clip(M / MSUN_G, 0.1, 2.5))            # guards absurd catalogue logg
    M = m_sun * MSUN_G
    cdpp_h = np.array([0.5, 1.0, 2.0])
    cdpp_v = np.array([star["cdpp0_5"], star["cdpp1_0"], star["cdpp2_0"]]) * 1e-6
    def sigma_T(h):
        """CDPP at duration h (hours): log-log interpolation, extrapolated with the end slopes."""
        lh = np.log(h)
        if h < 0.5:
            s = (np.log(cdpp_v[1]) - np.log(cdpp_v[0])) / (np.log(1.0) - np.log(0.5))
            return float(np.exp(np.log(cdpp_v[0]) + s * (lh - np.log(0.5))))
        if h > 2.0:
            s = (np.log(cdpp_v[2]) - np.log(cdpp_v[1])) / (np.log(2.0) - np.log(1.0))
            return float(np.exp(np.log(cdpp_v[2]) + s * (lh - np.log(2.0))))
        return float(np.exp(np.interp(np.log(h), np.log(cdpp_h), np.log(cdpp_v))))

    tv = t[valid]
    for _ in range(50):
        P = float(np.exp(rng.uniform(*np.log(P_RANGE))))
        b = float(rng.uniform(0, B_MAX))
        snr = float(np.exp(rng.uniform(*np.log(SNR_RANGE))))
        aRs = (G_CGS * M * (P * 86400) ** 2 / (4 * np.pi ** 2)) ** (1 / 3) / R
        if aRs <= 1.5 or b >= aRs:
            continue
        inc = float(np.degrees(np.arccos(b / aRs)))
        t0 = float(tv.min() + rng.uniform(0, P))
        k = 0.03
        ok = False
        for _it in range(8):                                 # fixed point: T14 <- k <- target depth
            model = _batman(t, t0, P, k, aRs, inc)
            intr = model < 1.0
            if intr.sum() < 3:
                k *= 1.5; continue
            t14 = P / np.pi * np.arcsin(np.sqrt((1 + k) ** 2 - b ** 2) / (aRs * np.sin(np.radians(inc))))
            tc = _transit_centres(t0, P, tv)
            n_tr = _covered(tc, t, valid, t14)
            if n_tr < 2:
                break
            depth_target = snr * sigma_T(t14 * 24) / np.sqrt(n_tr)
            depth_now = float(np.mean(1 - model[intr]))
            k_new = float(np.clip(k * np.sqrt(depth_target / depth_now), 1e-3, 0.5))
            if abs(k_new / k - 1) < 1e-3:
                ok = True; break
            k = k_new
        if not ok:
            continue
        model = _batman(t, t0, P, k, aRs, inc)
        intr = model < 1.0
        depth = float(np.mean(1 - model[intr]))
        return {"P": P, "t0": t0, "b": b, "aRs": float(aRs), "inc": inc, "k": k,
                "rp_earth": k * star["radius"] / REARTH_RSUN, "depth": depth, "t14_h": t14 * 24,
                "n_tr": n_tr, "snr_exp": snr, "snr_exp_realised": depth * np.sqrt(n_tr) / sigma_T(t14 * 24),
                "sigma_t14": sigma_T(t14 * 24), "m_star": m_sun}, model
    return None, None


def detrend_umi(t, f, valid, seg):
    import torch
    from torchflat.umi import umi_detrend
    fill = np.where(valid, f, np.median(f[valid]))           # finite everywhere; fixes audit 01-19/02-1
    det, _ = umi_detrend(torch.tensor(fill[None], dtype=torch.float32),
                         torch.tensor(t[None], dtype=torch.float64),
                         torch.tensor(valid[None]), torch.tensor(seg[None]),
                         window_length_days=WINDOW_D, asymmetry=ALPHA)
    return det[0].numpy().astype(np.float64)


def detrend_biweight(t, f, valid):
    from wotan import flatten
    out = np.full(len(f), np.nan)
    out[valid] = flatten(t[valid], f[valid], method="biweight", window_length=WINDOW_D,
                         break_tolerance=BREAK_D, edge_cutoff=0)
    return out


def seg_renorm(x, seg, mask):
    y = np.full_like(x, np.nan)
    for s in np.unique(seg[mask]):
        m = mask & (seg == s)
        y[m] = x[m] / (np.mean(x[m]) if NORM == "mean" else np.median(x[m]))
    return y


# ---------------------------------------------------------------------------
# Search and diagnostics
# ---------------------------------------------------------------------------
def bin_lc(t, f, seg, width_min=TLS_BIN_MIN):
    """Mean-bin within segments; keep bins with >= 3 cadences."""
    w = width_min / 1440
    tb, fb = [], []
    for s in np.unique(seg):
        m = seg == s
        idx = np.floor((t[m] - t[m][0]) / w).astype(int)
        n = np.bincount(idx)
        ok = n >= 3
        tb.append((np.bincount(idx, t[m]) / np.maximum(n, 1))[ok])
        fb.append((np.bincount(idx, f[m]) / np.maximum(n, 1))[ok])
    return np.concatenate(tb), np.concatenate(fb)


def run_tls(t, f, pmax):
    from transitleastsquares import transitleastsquares
    with contextlib.redirect_stdout(io.StringIO()):
        r = transitleastsquares(t, f).power(period_min=0.5, period_max=pmax, use_threads=1,
                                            show_progress_bar=False, verbose=False)
    pw, pr = np.asarray(r.power), np.asarray(r.periods)
    peaks = np.where((pw[1:-1] > pw[:-2]) & (pw[1:-1] >= pw[2:]))[0] + 1
    top = peaks[np.argsort(pw[peaks])[::-1][:5]]
    g = lambda x: float(x) if x is not None and np.isfinite(x) else None  # noqa: E731
    return {"sde": g(r.SDE), "period": g(r.period), "t0": g(r.T0), "duration_d": g(r.duration),
            "depth": g(r.depth), "snr": g(r.snr), "top5": [[float(pr[i]), float(pw[i])] for i in top]}


def diagnostics(t, f, inj):
    """Depth retained at the true ephemeris, plus 1-cadence and T14-binned robust noise (out of transit)."""
    mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))  # noqa: E731
    d = {}
    if inj is not None:
        ph = ((t - inj["t0"] + inj["P"] / 2) % inj["P"]) - inj["P"] / 2
        intr = np.abs(ph) < inj["t14_h"] / 48
        oot = np.abs(ph) > inj["t14_h"] / 24
        d["depth_meas"] = float(np.median(f[oot]) - np.median(f[intr])) if intr.sum() >= 5 else None
        d["retention"] = d["depth_meas"] / inj["depth"] if d["depth_meas"] is not None else None
        t14 = inj["t14_h"] / 24
    else:
        oot, t14 = np.ones(len(t), bool), 3 / 24
    x, tt = f[oot], t[oot]
    d["sigma_1"] = float(mad(x))
    bins = np.floor((tt - tt.min()) / t14).astype(int)
    cnt = np.bincount(bins)
    mean = np.bincount(bins, weights=x) / np.maximum(cnt, 1)
    full = cnt >= 0.8 * np.median(cnt[cnt > 0])
    d["sigma_T14"] = float(mad(mean[full])) if full.sum() > 10 else None
    d["t14_diag_h"] = t14 * 24
    return d


def job(args):
    """One (star, k) job: inject (k < N_INJ) or null (k == N_INJ), detrend with both methods, run TLS on each."""
    star, k = args
    import torch
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    key = {"tic": star["tic"], "k": k, "bin": star["bin"], "role": star["role"], "tmag": star["tmag"]}
    try:
        t, f, valid, seg = load_lc(star["file"])
        if valid.sum() < MIN_VALID:
            return {**key, "status": "skip_few_valid", "n_valid": int(valid.sum())}
        inj = None
        if k < N_INJ:
            rng = np.random.default_rng([SEED, star["tic"], k])
            inj, model = make_injection(star, t, valid, rng)
            if inj is None:
                return {**key, "status": "skip_no_injection"}
            f = f * model
        det = {"umi": detrend_umi(t, f, valid, seg), "biweight": detrend_biweight(t, f, valid)}
        common = valid & np.isfinite(det["umi"]) & np.isfinite(det["biweight"])
        tc = t[common]
        pmax = (tc.max() - tc.min()) / 2
        res = {**key, "status": "ok", "n_valid": int(valid.sum()), "n_common": int(common.sum()),
               "n_seg": int(len(np.unique(seg[valid]))), "pmax": pmax, "inj": inj, "methods": {}}
        norm = {}
        for m, x in det.items():
            if m not in TLS_METHODS:
                continue
            y = seg_renorm(x, seg, common)
            norm[m] = y
            res["methods"][m] = {**run_tls(*bin_lc(tc, y[common], seg[common]), pmax),
                                 **diagnostics(tc, y[common], inj),
                                 "n_finite_native": int(np.isfinite(x).sum())}
        if inj is None:                                      # keep nulls for X3 (raw UMI keeps its offset)
            (OUT / "nulls").mkdir(exist_ok=True)
            np.savez_compressed(OUT / "nulls" / f"tic{star['tic']}.npz", t=t[common], seg=seg[common].astype(np.int16),
                                umi_raw=det["umi"][common].astype(np.float32),
                                bw_raw=det["biweight"][common].astype(np.float32))
        res["seconds"] = time.perf_counter() - t0
        return res
    except Exception as e:
        return {**key, "status": "error", "error": f"{type(e).__name__}: {e}"[:300],
                "seconds": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def _provenance(extra):
    def v(mod):
        try:
            return __import__(mod).__version__
        except Exception:
            return None
    import transitleastsquares
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "torchflat"],
                                capture_output=True, text=True).stdout.strip())
    return {"started": datetime.now(timezone.utc).isoformat(), "git_sha": sha, "torchflat_dirty": dirty,
            "python": sys.version.split()[0], "torch": v("torch"), "numpy": v("numpy"), "wotan": v("wotan"),
            "astropy": v("astropy"), "batman": v("batman"), "tls": transitleastsquares.tls_constants.TLS_VERSION,
            "seed": SEED, "config": {k: globals()[k] for k in (
                "NORM", "TLS_METHODS", "QUALITY_BITMASK", "MIN_VALID", "WINDOW_D", "BREAK_D", "ALPHA", "LD_U", "P_RANGE",
                "SNR_RANGE", "TLS_BIN_MIN", "B_MAX", "N_INJ", "CORE_BINS", "EDGE_BINS", "N_CORE", "N_NULL_ONLY", "N_EDGE")},
            "argv": sys.argv, **extra}


def _plan_jobs(sample, done, skipped_stars):
    """Job list in priority order (core injections, then null-only, then edge bins), interleaved across bins.
    A star that failed to load is replaced by the next spare in its bin."""
    by_bin = {}
    for r in sample:
        by_bin.setdefault(r["bin"], []).append(r)
    chosen = []
    for rows in by_bin.values():
        rows.sort(key=lambda r: r["rank"])
        spares = [r for r in rows if r["role"] == "spare" and r["tic"] not in skipped_stars]
        for r in rows:
            if r["role"] == "spare":
                continue
            if r["tic"] in skipped_stars:
                if not spares:
                    continue
                s = spares.pop(0)
                r = {**s, "role": r["role"], "prio": r["prio"], "replaces": r["tic"]}
            chosen.append(r)
    chosen.sort(key=lambda r: (r["prio"], r["rank"], r["bin"]))
    jobs = []
    for r in chosen:
        ks = [N_INJ] if r["role"] == "null_only" else list(range(N_INJ + 1))
        jobs += [(r, k) for k in ks if (r["tic"], k) not in done]
    return jobs


def _read_runs():
    path = OUT / "runs.jsonl"
    rows = []
    if path.exists():
        with open(path) as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    return rows


def cmd_run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    sample = build_sample()
    rows = _read_runs()
    done = {(r["tic"], r["k"]) for r in rows if r["status"] != "error"}
    skipped = {r["tic"] for r in rows if r["status"] == "skip_few_valid"}
    jobs = _plan_jobs(sample, done, skipped)
    if args.pilot:
        stars = []
        for r, _ in jobs:                                    # first N core stars, one per bin, round robin
            if r["tic"] not in [s["tic"] for s in stars] and r["role"] == "inj":
                stars.append(r)
            if len(stars) >= args.pilot:
                break
        jobs = [(r, k) for r, k in jobs if r["tic"] in {s["tic"] for s in stars}]
    print(f"{len(done)} jobs done; {len(jobs)} to run with {args.workers} workers", flush=True)
    if not jobs:
        return
    with open(OUT / "provenance.jsonl", "a") as fh:
        fh.write(json.dumps(_provenance({"n_jobs": len(jobs), "pilot": args.pilot})) + "\n")
    t0, n_ok = time.perf_counter(), 0
    with open(OUT / "runs.jsonl", "a") as fh, mp.get_context("spawn").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(job, jobs, chunksize=1), 1):
            fh.write(json.dumps(res) + "\n"); fh.flush()
            n_ok += res["status"] == "ok"
            if i % max(1, len(jobs) // 200) == 0 or i == len(jobs) or args.pilot:
                el = time.perf_counter() - t0
                print(f"[{datetime.now():%H:%M:%S}] {i}/{len(jobs)} jobs ({n_ok} ok) "
                      f"{el / 60:.1f} min, eta {(len(jobs) - i) * el / i / 60:.0f} min", flush=True)
    if len(jobs) and n_ok == 0:
        raise SystemExit("no successful jobs; check runs.jsonl errors")


def cmd_parity(args):
    """GPU fused kernel vs CPU fallback on 10 sample stars (plan X0)."""
    import torch
    from torchflat.umi import umi_detrend
    from torchflat._kernel_loader import _get_umi_kernel
    if not torch.cuda.is_available() or _get_umi_kernel() is None:
        raise SystemExit("GPU kernel not available")
    sample = [r for r in build_sample() if r["role"] == "inj"][:: 160][:10]
    worst = 0.0
    for s in sample:
        t, f, valid, seg = load_lc(s["file"])
        fill = np.where(valid, f, np.median(f[valid]))
        args_ = [torch.tensor(fill[None], dtype=torch.float32), torch.tensor(t[None], dtype=torch.float64),
                 torch.tensor(valid[None]), torch.tensor(seg[None])]
        cpu, _ = umi_detrend(*args_, window_length_days=WINDOW_D, asymmetry=ALPHA)
        gpu, _ = umi_detrend(*[a.cuda() for a in args_], window_length_days=WINDOW_D, asymmetry=ALPHA)
        c, g = cpu[0].numpy(), gpu[0].cpu().numpy()
        both = np.isfinite(c) & np.isfinite(g)
        d = float(np.max(np.abs(c[both] - g[both]))) if both.any() else float("nan")
        sig = 1.4826 * np.median(np.abs(c[both] - np.median(c[both])))
        worst = max(worst, d / sig)
        print(f"tic{s['tic']} Tmag {s['tmag']:.1f}: finite cpu {np.isfinite(c).sum()} gpu {np.isfinite(g).sum()} "
              f"same-mask {bool((np.isfinite(c) == np.isfinite(g)).all())}  max|cpu-gpu| {d:.2e} = {d / sig:.2e} sigma")
    print(f"worst max|cpu-gpu| / sigma = {worst:.2e}")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
METHODS = ("umi", "biweight")
FAP_GRID = np.linspace(0.005, 0.05, 10)       # partial ROC range (pre-registered: 0.5-5 %)


def _wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def _mcnemar(b, c):
    """Exact two-sided McNemar p-value from discordant counts."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _threshold(null_sde, fap):
    """Smallest SDE threshold whose null exceedance fraction is <= fap."""
    s = np.sort(null_sde)[::-1]
    n_allowed = int(np.floor(fap * len(s)))
    return float(s[n_allowed]) + 1e-9 if n_allowed < len(s) else float(s[-1])


def _logistic_s50(x, y):
    """S/N at 50 % efficiency from a logistic fit of y on log(x) (Newton-IRLS)."""
    X = np.column_stack([np.ones(len(x)), np.log(x)])
    w = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - p))
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return float(np.exp(-w[0] / w[1])) if w[1] > 0 else float("nan")


def _tables(rows, arms):
    inj = [r for r in rows if r["k"] < N_INJ]
    nul = [r for r in rows if r["k"] == N_INJ]
    tic_i = np.array([r["tic"] for r in inj])
    tic_n = np.array([r["tic"] for r in nul])
    labels = [a for a, _ in arms]
    field = dict(arms)
    sde_i = {m: np.array([r["methods"][m][field[m]] or 0.0 for r in inj]) for m in labels}
    sde_n = {m: np.array([r["methods"][m][field[m]] or 0.0 for r in nul]) for m in labels}
    match = {}
    for m in labels:
        ok = []
        for r in inj:
            x, p = r["methods"][m], r["inj"]
            if x["period"] is None or x["t0"] is None:
                ok.append(False); continue
            pm = abs(x["period"] - p["P"]) / p["P"] < 0.01
            dt = ((x["t0"] - p["t0"] + p["P"] / 2) % p["P"]) - p["P"] / 2
            ok.append(pm and abs(dt) < p["t14_h"] / 48)
        match[m] = np.array(ok)
    meta = {"bin": np.array([r["bin"] for r in inj]), "snr": np.array([r["inj"]["snr_exp_realised"] for r in inj]),
            "t14": np.array([r["inj"]["t14_h"] for r in inj]), "tic": tic_i, "k": np.array([r["k"] for r in inj])}
    return sde_i, sde_n, match, meta, tic_n


def analyze(out_dir, rows=None, arms=(("umi", "sde"), ("biweight", "sde")), out_name="analysis"):
    """Paired detection analysis of arm 0 minus arm 1; arms are (label, stat_field) pairs.
    JSON keys "umi_only"/"bw_only" mean arm-0-only / arm-1-only (kept for X1 compatibility)."""
    all_rows = [r for r in (_read_runs() if rows is None else rows) if r["status"] == "ok"]
    labels = [a for a, _ in arms]
    if not all_rows:
        raise SystemExit("no ok rows yet")
    rows = [r for r in all_rows if r["bin"].startswith("core")]      # primary analysis: core bins (pre-registered)
    edge_rows = [r for r in all_rows if r["bin"].startswith("edge")]
    sde_i, sde_n, match, meta, tic_n = _tables(rows, arms)
    n_inj, n_null = len(meta["snr"]), len(tic_n)
    res = {"n_injections": n_inj, "n_nulls": n_null, "n_inj_stars": int(len(np.unique(meta["tic"]))),
           "thresholds": {}, "efficiency": {}, "paired": {}, "roc": {}, "s50": {}, "decomposition": {}}
    thr = {m: {f"fap{int(f * 100)}": _threshold(sde_n[m], f) for f in (0.01, 0.05)} | {"sde7": 7.0, "sde9": 9.0}
           for m in labels}
    res["thresholds"] = thr
    res["null_fap_at_fixed"] = {m: {s: float(np.mean(sde_n[m] >= s)) for s in (7.0, 9.0)} for m in labels}
    det = {m: {name: (sde_i[m] >= t) & match[m] for name, t in thr[m].items()} for m in labels}
    regime = (meta["snr"] >= 3) & (meta["snr"] < 10)        # pre-registered threshold regime (PREREGISTRATION.md)
    april = (meta["snr"] >= 7.1) & (meta["snr"] < 25)       # April/plan definition, kept for continuity
    bins = sorted(set(meta["bin"]), key=lambda b: float(b.split("[")[1].split(",")[0]))
    for name in thr[labels[0]]:
        eff = {}
        for sel_name, sel in [("all", np.ones(n_inj, bool)), ("snr3-10", regime), ("snr7.1-25", april)] + \
                             [(b, meta["bin"] == b) for b in bins] + [(b + "&snr3-10", (meta["bin"] == b) & regime) for b in bins]:
            n = int(sel.sum())
            e = {m: _wilson(int(det[m][name][sel].sum()), n) for m in labels}
            b_ = int((det[labels[0]][name] & ~det[labels[1]][name] & sel).sum())
            c_ = int((~det[labels[0]][name] & det[labels[1]][name] & sel).sum())
            eff[sel_name] = {"n": n, **{m: e[m] for m in labels}, "umi_only": b_, "bw_only": c_,
                             "diff_pp": 100 * (e[labels[0]][0] - e[labels[1]][0]) if n else None,
                             "mcnemar_p": _mcnemar(b_, c_)}
        res["efficiency"][name] = eff
    # Holm adjustment of the per-bin McNemar p-values at FAP 1 % (8 core bins)
    order = sorted(bins, key=lambda b: res["efficiency"]["fap1"][b]["mcnemar_p"])
    running = 0.0
    for i, b in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * res["efficiency"]["fap1"][b]["mcnemar_p"]))
        res["efficiency"]["fap1"][b]["holm_p"] = running
    # Edge bins (T<7, 15-16): reported separately, at the core-derived FAP-1 % thresholds
    res["edge"] = {}
    if edge_rows:
        e_sde, _, e_match, e_meta, _ = _tables(edge_rows, arms)
        e_det = {m: (e_sde[m] >= thr[m]["fap1"]) & e_match[m] for m in labels}
        for b in sorted(set(e_meta["bin"])):
            sel = e_meta["bin"] == b
            b_ = int((e_det[labels[0]] & ~e_det[labels[1]] & sel).sum())
            c_ = int((~e_det[labels[0]] & e_det[labels[1]] & sel).sum())
            res["edge"][b] = {"n": int(sel.sum()), **{m: _wilson(int(e_det[m][sel].sum()), int(sel.sum())) for m in labels},
                              "umi_only": b_, "bw_only": c_, "mcnemar_p": _mcnemar(b_, c_)}
    # Star-cluster bootstrap of the paired difference with thresholds re-derived from resampled nulls.
    rng = np.random.default_rng(SEED)
    stars_i, stars_n = np.unique(meta["tic"]), np.unique(tic_n)
    idx_i = {t: np.where(meta["tic"] == t)[0] for t in stars_i}
    idx_n = {t: np.where(tic_n == t)[0] for t in stars_n}

    def paired_diff(ii, nn, fap, sel):
        d = {}
        for m in labels:
            t_ = _threshold(sde_n[m][nn], fap)
            d[m] = ((sde_i[m][ii] >= t_) & match[m][ii])[sel[ii]].mean() if sel[ii].any() else np.nan
        return d[labels[0]] - d[labels[1]]

    def roc_area(ii, nn, sel):
        return float(np.mean([paired_diff(ii, nn, f, sel) for f in FAP_GRID]))

    boots = {"fap1_all": [], "fap1_regime": [], "proc_all": [], "proc_regime": []}
    all_i, all_n = np.arange(n_inj), np.arange(n_null)
    point = {"fap1_all": paired_diff(all_i, all_n, 0.01, np.ones(n_inj, bool)),
             "fap1_regime": paired_diff(all_i, all_n, 0.01, regime),
             "proc_all": roc_area(all_i, all_n, np.ones(n_inj, bool)),
             "proc_regime": roc_area(all_i, all_n, regime)}
    for _ in range(300 if n_inj > 2000 else 1000):
        ii = np.concatenate([idx_i[t] for t in rng.choice(stars_i, len(stars_i))])
        nn = np.concatenate([idx_n[t] for t in rng.choice(stars_n, len(stars_n))])
        boots["fap1_all"].append(paired_diff(ii, nn, 0.01, np.ones(n_inj, bool)))
        boots["fap1_regime"].append(paired_diff(ii, nn, 0.01, regime))
        boots["proc_all"].append(roc_area(ii, nn, np.ones(n_inj, bool)))
        boots["proc_regime"].append(roc_area(ii, nn, regime))
    for k_, v in boots.items():
        v = np.array(v) * 100
        res["paired"][k_] = {"diff_pp": 100 * point[k_], "ci95_pp": [float(np.nanpercentile(v, 2.5)),
                                                                     float(np.nanpercentile(v, 97.5))]}
    for m in labels:
        res["roc"][m] = [[float(f), float(((sde_i[m] >= _threshold(sde_n[m], f)) & match[m]).mean())] for f in FAP_GRID]
        res["s50"][m] = _logistic_s50(meta["snr"], det[m]["fap1"].astype(float))
    have = all(r["methods"][m].get("retention") is not None
               for r in [r for r in rows if r["k"] < N_INJ][:50] for m in labels)
    if have:
        ret = {m: np.array([r["methods"][m].get("retention") or np.nan for r in rows if r["k"] < N_INJ]) for m in labels}
        sig = {m: np.array([r["methods"][m].get("sigma_T14") or np.nan for r in rows if r["k"] == N_INJ]) for m in labels}
        res["decomposition"] = {
            "retention_median": {m: float(np.nanmedian(ret[m])) for m in labels},
            "retention_median_regime": {m: float(np.nanmedian(ret[m][regime])) for m in labels},
            "null_sigma3h_ratio_umi_bw_median": float(np.nanmedian(sig[labels[0]] / sig[labels[1]])),
            "null_sigma3h_umi_higher_frac": float(np.nanmean(sig[labels[0]] > sig[labels[1]]))}
    else:
        res["decomposition"] = None
    with open(out_dir / f"{out_name}.json", "w") as fh:
        json.dump(res, fh, indent=1)
    # Human-readable summary
    L = [f"# Paired detection analysis: {labels[0]} vs {labels[1]} ({datetime.now():%Y-%m-%d %H:%M})", "",
         f"{n_inj} injections on {res['n_inj_stars']} stars; {n_null} null light curves.", "",
         f"| threshold | {labels[0]} | {labels[1]} | null FAP {labels[0]} / {labels[1]} |", "|---|---|---|---|"]
    for name in thr[labels[0]]:
        fap = (f"{np.mean(sde_n[labels[0]] >= thr[labels[0]][name]):.3f} / {np.mean(sde_n[labels[1]] >= thr[labels[1]][name]):.3f}")
        L.append(f"| {name} | SDE {thr[labels[0]][name]:.2f} | SDE {thr[labels[1]][name]:.2f} | {fap} |")
    L += ["", f"Efficiency at FAP 1 % (Wilson 95 % CI), paired {labels[0]} - {labels[1]}:", "",
          f"| selection | n | {labels[0]} | {labels[1]} | diff pp | {labels[0]}-only / {labels[1]}-only | McNemar p |", "|---|---|---|---|---|---|---|"]
    for sel, e in res["efficiency"]["fap1"].items():
        if e["n"]:
            f_ = lambda t: f"{100 * t[0]:.1f} [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"  # noqa: E731
            L.append(f"| {sel} | {e['n']} | {f_(e[labels[0]])} | {f_(e[labels[1]])} | {e['diff_pp']:+.1f} | "
                     f"{e['umi_only']} / {e['bw_only']} | {e['mcnemar_p']:.3g} |")
    L += ["", "Holm-adjusted per-bin McNemar p (FAP 1 %): " +
          ", ".join(f"{b} {res['efficiency']['fap1'][b]['holm_p']:.3g}" for b in bins)]
    if res["edge"]:
        L += ["", "Edge bins at core FAP-1 % thresholds:", "", f"| bin | n | {labels[0]} | {labels[1]} | {labels[0]}-only / {labels[1]}-only | McNemar p |",
              "|---|---|---|---|---|---|"]
        for b, e in res["edge"].items():
            f_ = lambda t: f"{100 * t[0]:.1f} [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"  # noqa: E731
            L.append(f"| {b} | {e['n']} | {f_(e[labels[0]])} | {f_(e[labels[1]])} | {e['umi_only']} / {e['bw_only']} | {e['mcnemar_p']:.3g} |")
    L += ["", f"Paired difference {labels[0]} - {labels[1]}, star bootstrap with thresholds re-derived (pp, 95 % CI):", ""]
    for k_, v in res["paired"].items():
        L.append(f"- {k_}: {v['diff_pp']:+.2f} [{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}]")
    L += ["", f"S/N at 50 % efficiency (FAP 1 %): {labels[0]} {res['s50'][labels[0]]:.2f}, {labels[1]} {res['s50'][labels[1]]:.2f}",
          f"Decomposition: {json.dumps(res['decomposition'])}"]
    (out_dir / f"{out_name}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["census", "parity", "run", "analyze"])
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--pilot", type=int, default=0, help="run only the first N core injection stars")
    args = ap.parse_args()
    if args.cmd == "analyze":
        analyze(OUT)
    else:
        {"census": cmd_census, "parity": cmd_parity, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()

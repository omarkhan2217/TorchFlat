"""SPIKE (throwaway): GP matched filter vs biweight at the known ephemeris, on the E0 injection set.

Question: does modelling the star's variability as correlated noise (a celerite2 GP) INSIDE the detection
statistic give a real S/N gain over "biweight-detrend, then box matched filter", especially on red-noise stars?

Gate, declared before running:
  median S/N ratio GP / biweight, with noise from the star's uninjected light curve (snr_null),
    >= 1.10 on red-noise stars (beta3h >= 1.5)  AND  >= 0.98 on quiet stars (beta3h < 1.2)
  -> build a blind GP search.  Otherwise stop.

Detector: whitened matched filter.  For a box template m (1 on the in-transit cells), residual r and GP
covariance C:  depth = -(m^T C^-1 r) / (m^T C^-1 m),  S/N = -(m^T C^-1 r) / sqrt(m^T C^-1 m).
Same injections, cadences, 10-min grid, duration cells and random phases as E0 (benchmarks/mbs_eval.py).

Usage (Celix venv):  python benchmarks/gp_spike.py [--limit N] [--workers 11]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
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
OUT = HERE / "results" / "mbs"
GATE_RED, GATE_QUIET = 1.10, 0.98


# ---------------------------------------------------------------- GP fit and matched filter
def _make_gp(p, t):
    import celerite2
    from celerite2 import terms
    s1, r1, q1, s2, r2, jit = np.exp(p)
    k = terms.SHOTerm(sigma=s1, rho=r1, Q=q1) + terms.SHOTerm(sigma=s2, rho=r2, Q=1 / np.sqrt(2))
    gp = celerite2.GaussianProcess(k, mean=0.0)
    gp.compute(t, diag=np.full(t.size, jit ** 2), quiet=True)
    return gp


def _nll(p, t, y):
    try:
        ll = _make_gp(p, t).log_likelihood(y)
    except Exception:
        return 1e25
    return -ll if np.isfinite(ll) else 1e25


def _fit(t, y, starts):
    from scipy.optimize import minimize
    lo = np.log([1e-7, 0.1, 0.5, 1e-7, 0.02, 1e-7])
    hi = np.log([1.0, 30.0, 50.0, 1.0, 3.0, 0.1])
    best = None
    for p0 in starts:
        p0 = np.clip(p0, lo + 1e-6, hi - 1e-6)
        r = minimize(_nll, p0, args=(t, y), method="L-BFGS-B", bounds=list(zip(lo, hi)))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def fit_gp(t, y):
    """Fit rotation-like SHO + granulation-like SHO (Q = 1/sqrt 2) + white jitter by maximum likelihood.
    Upward outliers (flares) > 5 robust sigma from the GP prediction are masked and the fit repeated once;
    downward points (transits) are never clipped.  Returns {"gp", "keep", "params"}."""
    mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))  # noqa: E731
    jit0 = max(mad(np.diff(y)) / np.sqrt(2), 1e-6)
    var_red = max(np.var(y) - jit0 ** 2, (0.1 * np.std(y)) ** 2)
    try:
        from astropy.timeseries import LombScargle
        freq, power = LombScargle(t, y).autopower(minimum_frequency=1 / 15, maximum_frequency=1 / 0.15)
        p_ls = 1 / freq[np.argmax(power)]
    except Exception:
        p_ls = 2.0
    base = [np.sqrt(var_red / 2), p_ls, 5.0, np.sqrt(var_red / 2), 0.2, jit0]
    starts = [np.log(base), np.log([base[0], 5.0, 2.0, base[3], 0.5, jit0])]
    keep = np.ones(t.size, bool)
    p = _fit(t, y, starts)
    gp = _make_gp(p, t)
    e = y - gp.predict(y)
    clip = e > 5 * mad(e)
    if clip.any():
        keep = ~clip
        p = _fit(t[keep], y[keep], [p])
        gp = _make_gp(p, t[keep])
    return {"gp": gp, "keep": keep, "params": np.exp(p).tolist()}


def box_template(t, period, t0, n_cells, step):
    """Box of n_cells cells (odd) centred on the cell nearest each event t0 + n*P, on the regular grid t
    (cell centres, t[0] = first cell).  Identical in-window cells to single_event_stat/fold_at in E0."""
    h = n_cells // 2
    m = np.zeros(t.size)
    n0 = int(np.ceil((t[0] - t0) / period))
    n1 = int(np.floor((t[-1] - t0) / period))
    for n in range(n0, n1 + 1):
        c = int(round((t0 + n * period - t[0]) / step))
        m[max(0, c - h): min(t.size, c + h + 1)] = 1.0
    return m


def matched_filter(fit, t, y, templates):
    """Whitened matched filter for each template; returns (snr[K], depth[K]) (NaN where a template has no data)."""
    keep = fit["keep"]
    r = y[keep]
    M = np.stack([m[keep] for m in templates], axis=1)
    CM = fit["gp"].apply_inverse(M)
    num = -(CM.T @ r)
    den = np.einsum("nk,nk->k", M, CM)
    ok = den > 0
    snr = np.where(ok, num / np.sqrt(np.where(ok, den, 1.0)), np.nan)
    depth = np.where(ok, num / np.where(ok, den, 1.0), np.nan)
    return snr, depth


# ---------------------------------------------------------------- harness (E0-identical inputs)
def _residual(grid):
    """10-min grid -> (full grid times, finite mask, per-segment mean-subtracted residual on finite cells)."""
    gt, gf, gs = (x.numpy() for x in grid)
    F = np.isfinite(gf)
    r = np.full(gf.shape, np.nan)
    for s in np.unique(gs[F]):
        m = F & (gs == s)
        r[m] = gf[m] - np.mean(gf[m])
    return gt, F, r


def gp_estimator(grid, grid0, inj, shifts):
    """Two arms, declared before running:
      gp        (REALISTIC, gate): hyperparameters fitted on the light curve being searched (transit included),
                as a blind pipeline must; it can absorb part of the transit into the noise model.
      gp_oracle (upper bound): hyperparameters fitted on the star's uninjected light curve, applied to the
                injected one (the noise model cannot absorb the transit).
    Both use the uninjected light curve with the null-fitted GP for 'snr_null' (clean random-phase noise)."""
    gt, F, r = _residual(grid)
    n = max(1, round(inj["t14_h"] / 24 / STEP)) | 1
    tm = [box_template(gt, inj["P"], inj["t0"] + s, n, STEP)[F] for s in [0.0, *shifts]]
    gt0, F0, r0 = _residual(grid0)
    tm0 = [box_template(gt0, inj["P"], inj["t0"] + s, n, STEP)[F0] for s in shifts]
    fit0 = fit_gp(gt0[F0], r0[F0])
    snr0, _ = matched_filter(fit0, gt0[F0], r0[F0], tm0)
    rand0 = snr0[np.isfinite(snr0)]
    fit = fit_gp(gt[F], r[F])
    oracle = {"gp": _make_gp(np.log(fit0["params"]), gt[F]), "keep": np.ones(int(F.sum()), bool), "params": fit0["params"]}
    out = {}
    for name, ft in (("gp", fit), ("gp_oracle", oracle)):
        snr, depth = matched_filter(ft, gt[F], r[F], tm)
        rand = snr[1:][np.isfinite(snr[1:])]
        z = lambda rr: (float((snr[0] - rr.mean()) / rr.std())  # noqa: E731
                        if len(rr) >= 30 and rr.std() > 0 and np.isfinite(snr[0]) else None)
        out[name] = {"mes": float(snr[0]), "depth": float(depth[0]), "snr": z(rand), "snr_null": z(rand0),
                     "rand_mean": float(rand.mean()) if len(rand) else None,
                     "rand_sd": float(rand.std()) if len(rand) else None,
                     "null_rand_sd_analytic": float(rand0.std()) if len(rand0) else None,
                     "retention": float(depth[0] / inj["depth"]) if np.isfinite(depth[0]) else None,
                     "params": ft["params"], "n_clipped": int((~ft["keep"]).sum())}
    return out


def beta3h(grid):
    """Red-noise factor: robust scatter of 3-h means over its white-noise expectation, on the biweight grid."""
    gf = grid[1].numpy()
    F = np.isfinite(gf)
    s10 = 1.4826 * np.median(np.abs(gf[F] - np.median(gf[F])))
    nb = gf.size // 18
    blocks = gf[: nb * 18].reshape(nb, 18)
    full = np.isfinite(blocks).sum(1) >= 14
    means = np.nanmean(blocks[full], axis=1)
    s3 = 1.4826 * np.median(np.abs(means - np.median(means)))
    return float(s3 / (s10 / np.sqrt(18))) if s10 > 0 else None


def _job(args):
    star, k = args
    import torch
    torch.set_num_threads(1)
    import mbs_eval as M
    import x1_detection as X
    t0 = time.perf_counter()
    rng = np.random.default_rng([X.SEED, star["tic"], k, 2])       # same stream as E0 -> identical shifts
    try:
        p, p0 = M.prepare(star, k, X.SEED), M.prepare(star, X.N_INJ, X.SEED)
        if p is None or p0 is None:
            return {"tic": star["tic"], "k": k, "status": "skip"}
        shifts = M.draw_shifts(p["inj"], rng, 200)
        bw = M.known_snr(p["grids"]["biweight"], p["inj"], M.CFG_DEFAULT, "detrended", False, rng,
                         shifts=shifts, null_grid=p0["grids"]["biweight"])
        gp = gp_estimator(p["grids"]["raw"], p0["grids"]["raw"], p["inj"], shifts)
        return {"tic": star["tic"], "k": k, "status": "ok", "snr_exp": p["inj"]["snr_exp_realised"],
                "depth_inj": p["inj"]["depth"], "beta3h": beta3h(p0["grids"]["biweight"]),
                "est": {"biweight": bw, **gp}, "seconds": time.perf_counter() - t0}
    except Exception as e:
        return {"tic": star["tic"], "k": k, "status": "error", "error": f"{type(e).__name__}: {e}"[:300]}


def run(args):
    import mbs_eval as M
    import x1_detection as X
    sample = {r["tic"]: r for r in X.build_sample()}
    inj = [(r["tic"], r["k"]) for r in M._x1_rows() if r["k"] < X.N_INJ and 3 <= r["inj"]["snr_exp_realised"] < 15]
    done = {(r["tic"], r["k"]) for r in M._read(OUT / "gp_spike.jsonl") if r["status"] != "error"}
    jobs = [(sample[t], k) for t, k in inj if (t, k) not in done]
    if args.limit:
        jobs = jobs[: args.limit]
    M._append(OUT / "provenance.jsonl", M._provenance("gp_spike", {"n_jobs": len(jobs), "gate": [GATE_RED, GATE_QUIET]}))
    print(f"gp_spike: {len(jobs)} jobs ({len(inj)} planned)", flush=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            M._append(OUT / "gp_spike.jsonl", res)
            if i % 50 == 0 or i == len(jobs):
                el = time.perf_counter() - t0
                print(f"[{datetime.now():%H:%M:%S}] {i}/{len(jobs)} eta {(len(jobs) - i) * el / i / 60:.0f} min", flush=True)
    summarize()


def summarize():
    import mbs_eval as M
    rows = [r for r in M._read(OUT / "gp_spike.jsonl") if r["status"] == "ok"]
    e0 = {(r["tic"], r["k"]): r for r in M._read(OUT / "headroom.jsonl") if r["status"] == "ok" and "est" in r}
    rng = np.random.default_rng(0)
    strata = {"quiet (beta3h < 1.2)": lambda r: r["beta3h"] is not None and r["beta3h"] < 1.2,
              "mid (1.2-1.5)": lambda r: r["beta3h"] is not None and 1.2 <= r["beta3h"] < 1.5,
              "red (beta3h >= 1.5)": lambda r: r["beta3h"] is not None and r["beta3h"] >= 1.5,
              "all": lambda r: True}
    f3 = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"  # noqa: E731
    L = [f"# SPIKE: GP matched filter vs biweight, known ephemeris ({datetime.now():%Y-%m-%d %H:%M})", "",
         f"{len(rows)} X1 injections (expected S/N 3-15), E0-identical inputs and random phases. 'null' = noise from the "
         "star's uninjected light curve with its own GP fit.", "",
         "| arm | stratum | n | GP / biweight S/N (null) | GP / biweight S/N (same LC) | median retention GP / biweight |",
         "|---|---|---|---|---|---|"]
    res = {}
    for arm in ("gp", "gp_oracle"):
        for name, sel in strata.items():
            def ratio(key):
                pr = [(r["est"][arm][key] / r["est"]["biweight"][key], r["tic"]) for r in rows if sel(r)
                      and r["est"][arm].get(key) is not None and r["est"]["biweight"].get(key) is not None
                      and r["est"]["biweight"][key] > 0]
                return M.ratio_stats([a for a, _ in pr], [b for _, b in pr], rng) if pr else (np.nan,) * 3, len(pr)
            (rn, n), (rs, _) = ratio("snr_null"), ratio("snr")
            rg = [r["est"][arm]["retention"] for r in rows if sel(r) and r["est"][arm]["retention"] is not None]
            rb = [r["est"]["biweight"]["retention"] for r in rows if sel(r) and r["est"]["biweight"]["retention"] is not None]
            res[(arm, name)] = rn
            L.append(f"| {arm} | {name} | {n} | {f3(rn)} | {f3(rs)} | {np.median(rg):.3f} / {np.median(rb):.3f} |"
                     if rg and rb else f"| {arm} | {name} | {n} | - | - | - |")
    cal = [r["est"]["gp"]["null_rand_sd_analytic"] for r in rows if r["est"]["gp"].get("null_rand_sd_analytic")]
    diffs = [abs(r["est"]["biweight"]["snr"] - e0[(r["tic"], r["k"])]["est"]["biweight"]["snr"]) for r in rows
             if (r["tic"], r["k"]) in e0 and r["est"]["biweight"]["snr"] is not None
             and e0[(r["tic"], r["k"])]["est"]["biweight"]["snr"] is not None]
    red, quiet = res[("gp", "red (beta3h >= 1.5)")][0], res[("gp", "quiet (beta3h < 1.2)")][0]
    verdict = "PASS" if red >= GATE_RED and quiet >= GATE_QUIET else "FAIL"
    L += ["", f"GP calibration on null light curves: SD of the analytic random-phase S/N, median {np.median(cal):.3f} "
          f"(1.0 = noise model matches) over {len(cal)} light curves." if cal else "",
          f"Consistency with E0: biweight snr reproduced for {len(diffs)} injections, max |diff| {max(diffs):.2e}." if diffs else "",
          "", f"**Gate on the realistic 'gp' arm (red >= {GATE_RED} and quiet >= {GATE_QUIET}, snr_null medians): "
          f"red {red:.3f}, quiet {quiet:.3f} -> {verdict}**",
          f"Oracle upper bound (hyperparameters from the uninjected light curve): red "
          f"{res[('gp_oracle', 'red (beta3h >= 1.5)')][0]:.3f}, quiet {res[('gp_oracle', 'quiet (beta3h < 1.2)')][0]:.3f}."]
    (OUT / "gp_spike.md").write_text("\n".join(x for x in L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    summarize() if a.summarize else run(a)

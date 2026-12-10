"""Evaluation of the masked-baseline search (UMI-search) on the X1 benchmark.

Spec: docs/superpowers/specs/2026-09-25-masked-baseline-search-design.md
Plan: docs/superpowers/plans/2026-09-25-masked-baseline-search.md

Usage (Celix ROCm venv):
  python benchmarks/mbs_eval.py tune          # tuning set only -> params.json (write-once)
  python benchmarks/mbs_eval.py headroom      # E0 known-ephemeris S/N + gate
  python benchmarks/mbs_eval.py run           # E1 blind search (only after the gate passes)
  python benchmarks/mbs_eval.py analyze       # E1 paired analysis vs X1 TLS arms
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import x1_detection as X  # noqa: E402

OUT = HERE / "results" / "mbs"
STEP = 10 / 1440
TUNE_SEED = 20260925
E1_DURATIONS_H = (1, 1.5, 2, 3, 4, 6, 8, 12)
CFG_DEFAULT = {"baseline_floor": 1.0, "baseline_mult": 3.0, "poly_order": 1, "whiten_window": 2.0}
GRID = {"baseline_floor": (0.75, 1.0, 1.5), "baseline_mult": (2.0, 3.0, 4.0),
        "poly_order": (0, 1, 2), "whiten_window": (1.0, 2.0, 4.0)}


def _torch_grid(t, f, valid, seg):
    import torch
    from torchflat import search as S
    tt, ff = torch.tensor(t), torch.tensor(f)
    vv, ss = torch.tensor(valid), torch.tensor(seg.astype(np.int64))
    return S.bin_to_grid(tt, S.normalize_segments(ff, vv, ss), vv, ss, STEP)


def prepare(star, k, seed_base):
    """X1-identical light curve (and injection for k < N_INJ) on X1's common cadence mask, gridded."""
    t, f, valid, seg = X.load_lc(star["file"])
    if valid.sum() < X.MIN_VALID:
        return None
    inj = None
    if k < X.N_INJ:
        inj, model = X.make_injection(star, t, valid, np.random.default_rng([seed_base, star["tic"], k]))
        if inj is None:
            return None
        f = f * model
    umi = X.detrend_umi(t, f, valid, seg)
    bw = X.detrend_biweight(t, f, valid)
    common = valid & np.isfinite(umi) & np.isfinite(bw)
    grids = {"raw": _torch_grid(t, f, common, seg),
             "umi": _torch_grid(t, X.seg_renorm(umi, seg, common), common, seg),
             "biweight": _torch_grid(t, X.seg_renorm(bw, seg, common), common, seg)}
    return {"t": t, "f": f, "valid": valid, "seg": seg, "common": common, "inj": inj, "grids": grids}


def draw_shifts(inj, rng, n_rand):
    """Random phase shifts in [D, P - D] (D = the odd-cell effective duration), drawn once per injection
    and shared by every estimator so that S/N ratios are paired (review finding 2)."""
    D = (max(1, round(inj["t14_h"] / 24 / STEP)) | 1) * STEP
    P = inj["P"]
    return rng.uniform(D, P - D, n_rand) if P > 3 * D else np.array([])


def _ses(grid, inj, cfg, baseline, whiten):
    from torchflat import search as S
    gt, gf, gs = grid
    return S.single_event_stat(gt, gf, gs, [inj["t14_h"] / 24], step=STEP, baseline=baseline,
                               whiten_window=cfg["whiten_window"] if whiten else None,
                               baseline_floor=cfg["baseline_floor"], baseline_mult=cfg["baseline_mult"],
                               poly_order=cfg["poly_order"])


def _rand_folds(grid, out, inj, shifts):
    from torchflat import search as S
    r = [S.fold_at(grid[0], out["dip"], out["sigma"], 0, inj["P"], inj["t0"] + sh)[0] for sh in shifts]
    return np.array([x for x in r if np.isfinite(x)])


def known_snr(grid, inj, cfg, baseline, whiten, rng, n_rand=200, shifts=None, null_grid=None):
    """Fold at the true ephemeris (D = T14) and compare with random phases.

    snr: noise from random phases on the same light curve (spec §5.1).
    snr_null: noise from the same random phases on the uninjected light curve of the same star
    (robustness check: its baselines cannot be contaminated by the true transits; review finding 5).
    """
    from torchflat import search as S
    if shifts is None:
        shifts = draw_shifts(inj, rng, n_rand)
    out = _ses(grid, inj, cfg, baseline, whiten)
    mes, depth, n_ev = S.fold_at(grid[0], out["dip"], out["sigma"], 0, inj["P"], inj["t0"])

    def z(rand):
        ok = len(rand) >= 30 and np.isfinite(mes) and rand.std() > 0
        return (float(rand.mean()) if ok else None, float(rand.std()) if ok else None,
                float((mes - rand.mean()) / rand.std()) if ok else None)

    rand_mean, rand_sd, snr = z(_rand_folds(grid, out, inj, shifts))
    snr_null = None
    if null_grid is not None:
        snr_null = z(_rand_folds(null_grid, _ses(null_grid, inj, cfg, baseline, whiten), inj, shifts))[2]
    return {"mes": mes, "depth": depth, "n_events": n_ev, "dur_eff_h": float(out["dur_eff"][0]) * 24,
            "rand_mean": rand_mean, "rand_sd": rand_sd, "snr": snr, "snr_null": snr_null,
            "retention": depth / inj["depth"] if np.isfinite(depth) else None}


def _append(path, row):
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def _read(path):
    if not path.exists():
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _provenance(cmd, extra=None):
    import subprocess
    import torch
    sha = subprocess.run(["git", "-C", str(HERE.parent), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(HERE.parent), "status", "--porcelain", "--", "torchflat"],
                           capture_output=True, text=True).stdout.strip()
    return {"cmd": cmd, "started": datetime.now(timezone.utc).isoformat(), "git_sha": sha,
            "torchflat_dirty": bool(dirty), "torch": torch.__version__, "argv": sys.argv, **(extra or {})}


# ---------------------------------------------------------------- tune
def tuning_stars():
    """~200 spares disjoint from X1's evaluation sample (spec §5.3).

    Spares that X1 promoted to replace failed loads appear in X1's runs.jsonl with the replaced
    role, so every TIC that X1 ran is excluded explicitly (review finding 1)."""
    rows = X.build_sample()
    used = {r["tic"] for r in X._read_runs()}
    rng = np.random.default_rng(TUNE_SEED)
    by_bin = {}
    for r in rows:
        if r["role"] == "spare" and r["tic"] not in used:
            by_bin.setdefault(r["bin"], []).append(r)
    pick = []
    for b in [f"core[{m},{m + 1})" for m in range(7, 14)]:
        cand = by_bin.get(b, [])
        pick += [cand[i] for i in rng.permutation(len(cand))[:25]]
    extra = by_bin.get("edge[15,16)", [])
    pick += extra
    faint = [r for r in by_bin.get("core[13,14)", []) if r not in pick]
    pick += faint[: max(0, 200 - len(pick))]
    return pick


def _tune_job(args):
    star, k = args
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng([TUNE_SEED, star["tic"], k, 1])
    try:
        p = prepare(star, k, TUNE_SEED)
        if p is None or not (3 <= p["inj"]["snr_exp_realised"] < 15):
            return {"tic": star["tic"], "k": k, "status": "skip"}
        shifts = draw_shifts(p["inj"], rng, 100)                 # paired across combos (review finding 2)
        ref = known_snr(p["grids"]["biweight"], p["inj"], CFG_DEFAULT, "detrended", False, rng, shifts=shifts)
        combos = {}
        for vals in itertools.product(*GRID.values()):
            cfg = dict(zip(GRID.keys(), vals))
            r = known_snr(p["grids"]["raw"], p["inj"], cfg, "masked", True, rng, shifts=shifts)
            combos[json.dumps(cfg, sort_keys=True)] = r["snr"]
        return {"tic": star["tic"], "k": k, "status": "ok", "snr_exp": p["inj"]["snr_exp_realised"],
                "ref_snr": ref["snr"], "combos": combos}
    except Exception as e:  # recorded, never silently dropped
        return {"tic": star["tic"], "k": k, "status": "error", "error": f"{type(e).__name__}: {e}"[:300]}


def cmd_tune(args):
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "params.json").exists():
        raise SystemExit("params.json exists (frozen); refusing to re-tune")
    done = {(r["tic"], r["k"]) for r in _read(OUT / "tune.jsonl")}
    jobs = [(s, k) for s in tuning_stars() for k in range(X.N_INJ) if (s["tic"], k) not in done]
    _append(OUT / "provenance.jsonl", _provenance("tune", {"n_jobs": len(jobs)}))
    print(f"tune: {len(jobs)} jobs", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_tune_job, jobs, chunksize=1), 1):
            _append(OUT / "tune.jsonl", res)
            if i % 25 == 0 or i == len(jobs):
                print(f"[{datetime.now():%H:%M:%S}] {i}/{len(jobs)}", flush=True)
    rows = [r for r in _read(OUT / "tune.jsonl") if r["status"] == "ok" and r["ref_snr"]]
    if len(rows) < 50:
        raise SystemExit(f"only {len(rows)} usable tuning injections; not freezing params")
    score = {}
    for key in rows[0]["combos"]:
        ratios = [r["combos"][key] / r["ref_snr"] for r in rows if r["combos"].get(key) and r["ref_snr"] > 0]
        score[key] = float(np.median(ratios)) if ratios else float("-inf")
    best = max(score, key=score.get)
    params = {**json.loads(best), "tune_median_gain": score[best], "n_tune_injections": len(rows),
              "frozen": datetime.now(timezone.utc).isoformat()}
    (OUT / "params.json").write_text(json.dumps(params, indent=1))
    ranked = sorted(score.items(), key=lambda kv: -kv[1])[:10]
    print("top combos (median masked-whitened / biweight S/N):")
    for k_, v_ in ranked:
        print(f"  {v_:.4f}  {k_}")
    print(f"frozen -> {OUT / 'params.json'}")


def load_params():
    p = OUT / "params.json"
    if not p.exists():
        raise SystemExit("run `tune` first: params.json missing")
    cfg = json.loads(p.read_text())
    return {k: cfg[k] for k in CFG_DEFAULT}


# ---------------------------------------------------------------- E0 headroom
ESTIMATORS = {  # name: (grid, baseline mode, whitened)
    "umi": ("umi", "detrended", False),
    "biweight": ("biweight", "detrended", False),
    "masked": ("raw", "masked", False),
    "masked_whitened": ("raw", "masked", True),
    "biweight_whitened": ("biweight", "detrended", True),
}


def _x1_rows():
    return [r for r in X._read_runs() if r["status"] == "ok" and r["bin"].startswith("core")]


def _headroom_job(args):
    star, k, cfg = args
    import torch
    from torchflat import search as S
    torch.set_num_threads(1)
    rng = np.random.default_rng([X.SEED, star["tic"], k, 2])
    try:
        p = prepare(star, k, X.SEED)
        if p is None:
            return {"tic": star["tic"], "k": k, "status": "skip"}
        if k < X.N_INJ:
            shifts = draw_shifts(p["inj"], rng, 200)                 # paired across estimators (review 2)
            p0 = prepare(star, X.N_INJ, X.SEED)                       # same star, uninjected (review 5)
            est = {name: known_snr(p["grids"][g], p["inj"], cfg, mode, wh, rng, shifts=shifts,
                                   null_grid=p0["grids"][g] if p0 is not None else None)
                   for name, (g, mode, wh) in ESTIMATORS.items()}
            return {"tic": star["tic"], "k": k, "status": "ok", "snr_exp": p["inj"]["snr_exp_realised"],
                    "depth_inj": p["inj"]["depth"], "est": est}
        mom = {}
        for name in ("masked_whitened", "biweight_whitened"):
            g, mode, wh = ESTIMATORS[name]
            gt, gf, gs = p["grids"][g]
            ses = S.single_event_stat(gt, gf, gs, [3 / 24], step=STEP, baseline=mode,
                                      whiten_window=cfg["whiten_window"], baseline_floor=cfg["baseline_floor"],
                                      baseline_mult=cfg["baseline_mult"], poly_order=cfg["poly_order"])["ses"][0]
            x = ses[::144]
            x = x[torch.isfinite(x)]
            mom[name] = {"n": int(x.numel()), "mean": float(x.mean()) if x.numel() else None,
                         "sd": float(x.std()) if x.numel() > 1 else None}
        return {"tic": star["tic"], "k": k, "status": "ok", "null_moments": mom}
    except Exception as e:
        return {"tic": star["tic"], "k": k, "status": "error", "error": f"{type(e).__name__}: {e}"[:300]}


def cmd_headroom(args):
    cfg = load_params()
    OUT.mkdir(parents=True, exist_ok=True)
    sample = {r["tic"]: r for r in X.build_sample()}
    x1 = _x1_rows()
    inj = [(r["tic"], r["k"]) for r in x1 if r["k"] < X.N_INJ and 3 <= r["inj"]["snr_exp_realised"] < 15]
    nul = [(r["tic"], r["k"]) for r in x1 if r["k"] == X.N_INJ]
    nul = [nul[i] for i in np.random.default_rng(X.SEED).permutation(len(nul))[: args.n_nulls]]
    done = {(r["tic"], r["k"]) for r in _read(OUT / "headroom.jsonl") if r["status"] != "error"}
    jobs = [(sample[t], k, cfg) for t, k in inj + nul if (t, k) not in done]
    if args.limit:
        jobs = jobs[: args.limit]
    _append(OUT / "provenance.jsonl", _provenance("headroom", {"n_jobs": len(jobs), "params": cfg}))
    print(f"headroom: {len(jobs)} jobs ({len(inj)} injections, {len(nul)} nulls planned)", flush=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_headroom_job, jobs, chunksize=1), 1):
            _append(OUT / "headroom.jsonl", res)
            if i % 100 == 0 or i == len(jobs):
                el = time.perf_counter() - t0
                print(f"[{datetime.now():%H:%M:%S}] {i}/{len(jobs)} eta {(len(jobs) - i) * el / i / 60:.0f} min", flush=True)
    summarize_headroom()


def ratio_stats(ratios, tics, rng, n_boot=1000):
    """Median of per-injection ratios with a star-cluster bootstrap 95 % CI."""
    ratios, tics = np.asarray(ratios, float), np.asarray(tics)
    stars = np.unique(tics)
    groups = [ratios[tics == t] for t in stars]
    boots = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
             for _ in range(n_boot)]
    return float(np.median(ratios)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _logistic(w, x):
    return 1 / (1 + np.exp(-(w[0] + w[1] * x)))


def predicted_gain(w, snr, g):
    """Mean efficiency gain when every S/N is multiplied by g, for a logistic in ln(S/N)."""
    x = np.log(np.asarray(snr, float))
    return float(np.mean(_logistic(w, x + np.log(g)) - _logistic(w, x)))


def x1_logistic():
    """Logistic fit of X1 TLS-biweight detection (FAP 1 % threshold, period and epoch match) in ln(expected S/N)."""
    thr = json.loads((X.OUT / "analysis.json").read_text())["thresholds"]["biweight"]["fap1"]
    sde_i, _, match, meta, _ = X._tables(_x1_rows(), (("umi", "sde"), ("biweight", "sde")))
    y = ((sde_i["biweight"] >= thr) & match["biweight"]).astype(float)
    Xm = np.column_stack([np.ones(len(y)), np.log(meta["snr"])])
    w = np.zeros(2)
    for _ in range(50):
        pr = 1 / (1 + np.exp(-Xm @ w))
        step = np.linalg.solve(Xm.T @ (Xm * (pr * (1 - pr))[:, None]) + 1e-9 * np.eye(2), Xm.T @ (y - pr))
        w += step
        if np.abs(step).max() < 1e-10:
            break
    return w


def summarize_headroom():
    rows = [r for r in _read(OUT / "headroom.jsonl") if r["status"] == "ok"]
    inj = [r for r in rows if "est" in r]
    nul = [r for r in rows if "null_moments" in r]
    rng = np.random.default_rng(X.SEED)
    reg = lambda r: 3 <= r["snr_exp"] < 10  # noqa: E731
    L = [f"# E0 headroom ({datetime.now():%Y-%m-%d %H:%M})", "",
         f"{len(inj)} injections (expected S/N 3-15), {len(nul)} null light curves. "
         "Random phases are shared by all estimators of an injection (paired); 95 % CIs from a star bootstrap.", "",
         "| estimator | S/N ratio vs biweight, all | S/N 3-10 | same, noise from null light curve, S/N 3-10 "
         "| median retention, all | S/N 3-10 |", "|---|---|---|---|---|---|"]
    res = {}
    for name in ESTIMATORS:
        def ratio(key, sel):
            pairs = [(r["est"][name][key] / r["est"]["biweight"][key], r["tic"]) for r in inj if sel(r)
                     and r["est"][name].get(key) is not None and r["est"]["biweight"].get(key) is not None
                     and r["est"]["biweight"][key] > 0]
            return ratio_stats([p[0] for p in pairs], [p[1] for p in pairs], rng) if pairs else (np.nan,) * 3
        rets = lambda sel: [r["est"][name]["retention"] for r in inj if sel(r)  # noqa: E731
                            and r["est"][name]["retention"] is not None]
        ra, rr, rn = ratio("snr", lambda r: True), ratio("snr", reg), ratio("snr_null", reg)
        res[name] = {"all": ra, "regime": rr, "regime_null": rn}
        f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"  # noqa: E731
        L.append(f"| {name} | {f(ra)} | {f(rr)} | {f(rn)} | {np.median(rets(lambda r: True)):.3f} | {np.median(rets(reg)):.3f} |")
    g, lo, hi = res["masked_whitened"]["regime"]
    reg_snr = [r["snr_exp"] for r in inj if reg(r)]
    try:
        w = x1_logistic()
        pl = [100 * predicted_gain(w, reg_snr, v) for v in (g, lo, hi)]
        pred_log = (f"X1 logistic (TLS-biweight, FAP 1 %; w = {w[0]:.2f} + {w[1]:.2f} ln S/N) on the S/N 3-10 injections: "
                    f"{pl[0]:+.1f} pp [{pl[1]:+.1f}, {pl[2]:+.1f}]")
    except Exception as e:  # prediction is secondary; never block the report
        pred_log = f"X1 logistic prediction unavailable ({type(e).__name__}: {e})"
    L += ["", "Predicted efficiency gain from the gate ratio g:",
          f"- ln(g)/ln(15) on the X1 S/N mix: {100 * np.log(g) / np.log(15):+.1f} pp", f"- {pred_log}", ""]
    for name in ("masked_whitened", "biweight_whitened"):
        m = [r["null_moments"][name] for r in nul if r["null_moments"][name]["n"]]
        if m:
            L.append(f"Null SES ({name}, D = 3 h, cells >= 1 d apart): median mean {np.median([x['mean'] for x in m]):+.3f}, "
                     f"median SD {np.median([x['sd'] for x in m if x['sd']]):.3f} over {len(m)} light curves")
    verdict = "PASS" if g >= 1.05 else "FAIL"
    strength = "robust (CI lower bound >= 1.05)" if lo >= 1.05 else "not robust (CI includes values < 1.05)"
    L += ["", f"**Gate G0 (masked_whitened / biweight, median, S/N 3-10 >= 1.05): {g:.3f} [{lo:.3f}, {hi:.3f}] "
          f"-> {verdict}; {strength}**", "",
          "Notes (whole-branch review, 2026-09-25):",
          "- baseline_mult was inactive in tuning (mult x D <= 1 d for T14 <= 8 h with floor 1.0): the effective tuned "
          "parameters are the baseline floor (1.0 d), polynomial order (1) and whitening window (2 d).",
          "- The tuning set shared 1 star with X1's evaluation stars (TIC 441030229, a promoted spare); re-scoring without "
          "it gives the same winning parameters (1.0792 vs 1.0786). tuning_stars() now excludes all X1 TICs.",
          "- Durations are odd cell counts (T14 = 2 h -> 13 cells = 2.17 h), so absolute retention is diluted by up to "
          "1/n for all estimators alike; ratios are unaffected.",
          "- 'snr' takes its noise from random phases on the injected light curve (spec); those baselines can include the "
          "true transits. 'snr_null' uses the same phases on the star's uninjected light curve, as a robustness check."]
    (OUT / "headroom.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return res


# ---------------------------------------------------------------- C probe: UMI weight variants
# Declared up front (no tuning on X1): name -> (alpha, u0). "umi_a2" is X1's UMI grid itself
# (umi_variants reproduces it exactly, tests/test_umi_variants.py), so it is not recomputed.
VARIANTS = {"umi_a1": (1.0, 0.0), "c_u03": (2.0, 0.3), "c_u06": (2.0, 0.6)}
PARITY = 0.99                     # S/N ratio vs biweight at S/N 3-10 needed to go to the blind TLS probe
DEPTH_BINS = (0.0, 1.0, 2.0, 4.0, np.inf)   # injected depth / sigma(10-min grid) of the uninjected light curve


def _variant_grids(p):
    import umi_variants as UV
    out = {"biweight": p["grids"]["biweight"], "umi_a2": p["grids"]["umi"]}
    for name, (alpha, u0) in VARIANTS.items():
        det = UV.detrend(p["t"], p["f"], p["valid"], p["seg"], alpha, u0)
        m = p["common"] & np.isfinite(det)
        out[name] = _torch_grid(p["t"], X.seg_renorm(det, p["seg"], m), m, p["seg"])
    return out


def _variants_job(args):
    star, k = args
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng([X.SEED, star["tic"], k, 3])
    try:
        p = prepare(star, k, X.SEED)
        p0 = prepare(star, X.N_INJ, X.SEED)
        if p is None or p0 is None:
            return {"tic": star["tic"], "k": k, "status": "skip"}
        g, g0 = _variant_grids(p), _variant_grids(p0)
        shifts = draw_shifts(p["inj"], rng, 200)
        est = {n: known_snr(g[n], p["inj"], CFG_DEFAULT, "detrended", False, rng, shifts=shifts, null_grid=g0[n])
               for n in g}
        x = g0["biweight"][1]
        x = x[torch.isfinite(x)]
        sigma10 = float(1.4826 * (x - x.median()).abs().median())
        return {"tic": star["tic"], "k": k, "status": "ok", "snr_exp": p["inj"]["snr_exp_realised"],
                "depth_inj": p["inj"]["depth"], "sigma10": sigma10,
                "d_over_sigma10": p["inj"]["depth"] / sigma10 if sigma10 > 0 else None, "est": est}
    except Exception as e:
        return {"tic": star["tic"], "k": k, "status": "error", "error": f"{type(e).__name__}: {e}"[:300]}


def cmd_variants(args):
    OUT.mkdir(parents=True, exist_ok=True)
    sample = {r["tic"]: r for r in X.build_sample()}
    inj = [(r["tic"], r["k"]) for r in _x1_rows() if r["k"] < X.N_INJ and 3 <= r["inj"]["snr_exp_realised"] < 15]
    done = {(r["tic"], r["k"]) for r in _read(OUT / "variants.jsonl") if r["status"] != "error"}
    jobs = [(sample[t], k) for t, k in inj if (t, k) not in done]
    if args.limit:
        jobs = jobs[: args.limit]
    _append(OUT / "provenance.jsonl", _provenance("variants", {"n_jobs": len(jobs), "variants": VARIANTS}))
    print(f"variants: {len(jobs)} jobs ({len(inj)} injections planned)", flush=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_variants_job, jobs, chunksize=1), 1):
            _append(OUT / "variants.jsonl", res)
            if i % 100 == 0 or i == len(jobs):
                el = time.perf_counter() - t0
                print(f"[{datetime.now():%H:%M:%S}] {i}/{len(jobs)} eta {(len(jobs) - i) * el / i / 60:.0f} min", flush=True)
    summarize_variants()


def summarize_variants():
    """Report for the C probe.

    Revised after the adversarial verification (.superpowers/sdd/.../cprobe_verify/REPORT.md), before the full
    run finished: per-S/N-bin ratios (I2), noise from the null light curve (I3), mean-baseline retention (I4),
    paired retention differences with CIs (I5), a |u| coverage statement (I6), and a joint go rule (C1).
    The originally declared parity-only rule is still printed for transparency.
    """
    inj = [r for r in _read(OUT / "variants.jsonl") if r["status"] == "ok"]
    rng = np.random.default_rng(X.SEED)
    reg = lambda r: 3 <= r["snr_exp"] < 10  # noqa: E731
    names = ["umi_a2", *VARIANTS]
    try:
        w = x1_logistic()
    except Exception:
        w = None
    f3 = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"  # noqa: E731
    f4 = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"  # noqa: E731
    snr_bins = (3, 5, 7, 10, 12.5, 15)
    L = [f"# C probe: UMI weight variants, known ephemeris ({datetime.now():%Y-%m-%d %H:%M})", "",
         f"{len(inj)} X1 injections (expected S/N 3-15); variants {json.dumps({'umi_a2': (2.0, 0.0), **VARIANTS})} "
         "as (alpha, u0). Paired random phases; 95 % CIs from a star bootstrap. 'null' = noise measured on the "
         "star's uninjected light curve (not contaminated by the transit).", "",
         "## Detection side: S/N vs biweight", "",
         "| variant | S/N 3-10 | S/N 3-10 (null) | null ratio by expected S/N " + " / ".join(
             f"{snr_bins[i]:g}-{snr_bins[i + 1]:g}" for i in range(len(snr_bins) - 1))
         + " | predicted detection change, S/N 3-10 (X1 curve, per injection, null) |", "|---|---|---|---|---|"]
    res = {}
    for name in names:
        def pairs(key, sel):
            return [(r["est"][name][key] / r["est"]["biweight"][key], r["tic"], r["snr_exp"]) for r in inj if sel(r)
                    and r["est"][name].get(key) is not None and r["est"]["biweight"].get(key) is not None
                    and r["est"]["biweight"][key] > 0]
        pr, pn = pairs("snr", reg), pairs("snr_null", reg)
        rr = ratio_stats([p[0] for p in pr], [p[1] for p in pr], rng) if pr else (np.nan,) * 3
        rn = ratio_stats([p[0] for p in pn], [p[1] for p in pn], rng) if pn else (np.nan,) * 3
        by_bin = []
        for i in range(len(snr_bins) - 1):
            v = [p[0] for p in pairs("snr_null", lambda r: snr_bins[i] <= r["snr_exp"] < snr_bins[i + 1])]
            by_bin.append(f"{np.median(v):.3f}" if v else "-")
        pred = (100 * predicted_change_paired(w, [p[2] for p in pn], [p[0] for p in pn])) if (w is not None and pn) else np.nan
        # depth side: paired retention difference vs biweight, mean-baseline convention (I4, I5)
        dr = [(retention_mean_baseline(r["est"][name], r["depth_inj"]), retention_mean_baseline(r["est"]["biweight"], r["depth_inj"]),
               r["tic"]) for r in inj if reg(r)]
        dr = [d for d in dr if d[0] is not None and d[1] is not None]
        dret = paired_diff_stats([d[0] for d in dr], [d[1] for d in dr], [d[2] for d in dr], rng) if dr else (np.nan,) * 3
        res[name] = {"regime": rr, "regime_null": rn, "pred_pp": pred, "dret": dret,
                     "parity_declared": bool(rr[0] >= PARITY),
                     "parity": bool(rn[0] >= PARITY and pred >= -0.5), "depth_edge": bool(dret[1] > 0)}
        L.append(f"| {name} | {f3(rr)} | {f3(rn)} | {' / '.join(by_bin)} | {pred:+.2f} pp |")
    L += ["", "## Depth side: paired retention difference vs biweight (mean-baseline convention), S/N 3-10", "",
          "| variant | all S/N 3-10 | " + " | ".join(f"d/sigma10 {DEPTH_BINS[i]:g}-{DEPTH_BINS[i + 1]:g}"
                                                   for i in range(len(DEPTH_BINS) - 1)) + " |",
          "|---|---|" + "---|" * (len(DEPTH_BINS) - 1)]
    for name in names:
        cells = []
        for i in range(len(DEPTH_BINS) - 1):
            dr = [(retention_mean_baseline(r["est"][name], r["depth_inj"]), retention_mean_baseline(r["est"]["biweight"], r["depth_inj"]),
                   r["tic"]) for r in inj if r.get("d_over_sigma10") is not None
                  and DEPTH_BINS[i] <= r["d_over_sigma10"] < DEPTH_BINS[i + 1]]
            dr = [d for d in dr if d[0] is not None and d[1] is not None]
            cells.append(f"{f4(paired_diff_stats([d[0] for d in dr], [d[1] for d in dr], [d[2] for d in dr], rng, 300))} (n={len(dr)})"
                         if len(dr) >= 10 else f"- (n={len(dr)})")
        L.append(f"| {name} | {f4(res[name]['dret'])} | " + " | ".join(cells) + " |")
    u = np.array([r["d_over_sigma10"] for r in inj if r.get("d_over_sigma10")]) / (5 * 0.6745 * np.sqrt(5))
    if u.size:
        L += ["", f"Coverage (I6): mean in-transit |u| ~ depth / (c * 0.6745 * sigma_2min) has median {np.median(u):.2f}, "
              f"p95 {np.percentile(u, 95):.2f}; {100 * np.mean(u > 0.3):.1f} % of injections exceed 0.3 and "
              f"{100 * np.mean(u > 0.6):.1f} % exceed 0.6, so the u0 = 0.3 / 0.6 variants are only sampled where "
              "they barely differ from the symmetric weight. A null depth edge for them means 'not sampled', not 'absent'."]
    declared = [n for n in VARIANTS if res[n]["parity_declared"]]
    joint = [n for n in VARIANTS if n != "umi_a1" and res[n]["parity"] and res[n]["depth_edge"]]
    L += ["", f"Declared rule (parity only, pooled 'snr' median >= {PARITY}): {', '.join(declared) or 'none'}",
          f"**Corrected rule (parity on null noise and predicted change >= -0.5 pp, AND a depth edge whose CI excludes 0; "
          f"umi_a1 is the symmetric control): {', '.join(joint) or 'none'}**",
          "", "The rule was corrected after the adversarial verification, before the run finished; both are reported."]
    (OUT / "variants.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return res


def paired_diff_stats(a, b, tics, rng, n_boot=1000):
    """Median of per-injection differences a - b with a star-cluster bootstrap 95 % CI."""
    d, tics = np.asarray(a, float) - np.asarray(b, float), np.asarray(tics)
    stars = np.unique(tics)
    groups = [d[tics == t] for t in stars]
    boots = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
             for _ in range(n_boot)]
    return float(np.median(d)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def predicted_change_paired(w, snr, ratios):
    """Mean efficiency change on the X1 logistic when each injection's S/N is scaled by its own ratio."""
    x = np.log(np.asarray(snr, float))
    g = np.asarray(ratios, float)
    new = np.where(g > 0, _logistic(w, x + np.log(np.where(g > 0, g, 1.0))), 0.0)   # S/N <= 0: never detected
    return float(np.mean(new - _logistic(w, x)))


def retention_mean_baseline(est, depth_inj):
    """Retention with the random-phase mean dip removed (the mean-vs-median baseline offset differs by estimator)."""
    if est.get("mes") is None or est.get("depth") is None or est.get("rand_mean") is None or not est["mes"]:
        return None
    return est["depth"] * (est["mes"] - est["rand_mean"]) / est["mes"] / depth_inj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "headroom", "variants", "run", "analyze"])
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--n-nulls", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="pilot: only the first N jobs")
    args = ap.parse_args()
    {"tune": cmd_tune, "headroom": cmd_headroom, "variants": cmd_variants}[args.cmd](args)


if __name__ == "__main__":
    main()

"""Evaluation harness for the GPU search pipeline (plan: docs/superpowers/plans/2026-10-20-gpu-search-pipeline-phase1.md).

Same stars, injector, TLS settings and metrics as E1 (``x1_detection``), but with FRESH injection seeds
(``SEED_DEV``) so stage gates are not scored on the injections that produced the spike results (ruling R3).
Counting (ruling R1): an injection is detected if a candidate that matches it scores >= the threshold; a null's
score is its best candidate. ``collapse`` reduces a multi-candidate row to the (score, period, t0) form that
``x1_detection.analyze`` expects, so the pROC / bootstrap code is shared.

  X1_NORM=mean python benchmarks/pipeline_eval.py plan    --config parity
  X1_NORM=mean python benchmarks/pipeline_eval.py run     --config parity --workers 10
  X1_NORM=mean python benchmarks/pipeline_eval.py analyze --config parity [--base tls_bw]
Results go to ``benchmarks/results/pipeline/<config>/`` (append-only ``runs.jsonl``; never touches other folders).
"""
from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import x1_detection as X  # noqa: E402

SEED_DEV = 20261020
ROOT = HERE / "results" / "pipeline"
E1_RUNS = HERE / "results" / "x1_detection_meannorm" / "runs.jsonl"
STOP_FRACTION = 0.02

ARMS: dict = {}                       # name -> fn(ctx) -> {"score", "period", "t0", "duration", "candidates": [...]}
CONFIGS: dict[str, list[str]] = {"parity": ["tls_bw", "gpu_bw"], "nullcal": ["nullcal"],
                                 "dev_ablation": ["S4", "tls_bw_v"], "dev_s4u": ["S4u"]}


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def arm(name):
    def deco(fn):
        ARMS[name] = fn
        return fn
    return deco


def rng_for(tic: int, k: int) -> np.random.Generator:
    return np.random.default_rng([SEED_DEV, int(tic), int(k)])


def matches(inj: dict, period, t0) -> bool:
    """E1's rule: period within 1 %, epoch within T14/2 (modulo the period)."""
    if period is None or t0 is None or not np.isfinite(period) or not np.isfinite(t0):
        return False
    dt = ((t0 - inj["t0"] + inj["P"] / 2) % inj["P"]) - inj["P"] / 2
    return abs(period - inj["P"]) / inj["P"] < 0.01 and abs(dt) < inj["t14_h"] / 48


def collapse(row: dict) -> dict:
    """One (score, period, t0) per light curve under ruling R1 (see module docstring)."""
    cs = [c for c in row.get("candidates", []) if c.get("score") is not None]
    if not cs:
        return {"score": 0.0, "period": None, "t0": None}
    if row["k"] < X.N_INJ and row.get("inj"):
        hit = [c for c in cs if matches(row["inj"], c["period"], c["t0"])]
        if hit:
            c = max(hit, key=lambda c: c["score"])
            return {"score": c["score"], "period": c["period"], "t0": c["t0"]}
    c = max(cs, key=lambda c: c["score"])
    return {"score": c["score"], "period": c["period"], "t0": c["t0"]}


def missing_report(keys, rows) -> dict:
    """Selected keys with no ok row, split into errors and silently missing; ``stop`` above the 2 % rule."""
    keys = [tuple(k) for k in keys]
    ok = {(r["tic"], r["k"]) for r in rows if r["status"] == "ok" or r["status"].startswith("skip")}
    err = {(r["tic"], r["k"]) for r in rows if r["status"] == "error"} - ok
    missing = [k for k in keys if k not in ok and k not in err]
    bad = len(missing) + len([k for k in keys if k in err])
    return {"missing": missing, "errors": [k for k in keys if k in err], "frac": bad / max(1, len(keys)),
            "stop": bad / max(1, len(keys)) > STOP_FRACTION}


def star_order(keys, seed: int = SEED_DEV):
    """Keys grouped by star, stars in a seeded random order: any completed prefix is a random star subset."""
    stars = sorted({t for t, _ in keys})
    perm = np.random.default_rng(seed).permutation(len(stars))
    rank = {stars[i]: r for r, i in enumerate(perm)}
    return sorted((tuple(k) for k in keys), key=lambda k: (rank[k[0]], k[1]))


def analysis_universe(keys, rows):
    """Keys of the leading stars (in plan order) whose keys are all done (ok, skipped or errored)."""
    done = {(r["tic"], r["k"]) for r in rows}
    out, i = [], 0
    keys = [tuple(k) for k in keys]
    while i < len(keys):
        j = i
        while j < len(keys) and keys[j][0] == keys[i][0]:
            j += 1
        if not all(k in done for k in keys[i:j]):
            break
        out += keys[i:j]
        i = j
    return out


def e1_keys() -> list[tuple[int, int]]:
    """The E1 core keys: 4,800 injections (k = 0..2) and 3,047 nulls (k = 3)."""
    rows = [json.loads(l) for l in open(E1_RUNS)]
    return [(r["tic"], r["k"]) for r in rows if r["status"] == "ok" and r["bin"].startswith("core")]


def plan(config: str, root: Path = ROOT, keys=None, limit: int = 0) -> Path:
    d = Path(root) / config
    if (d / "jobs.json").exists() or (d / "runs.jsonl").exists():
        raise RuntimeError(f"{d} already holds a plan or results; use a new config name")
    keys = [tuple(k) for k in (e1_keys() if keys is None else keys)]
    if limit:
        keys = keys[:limit]
    d.mkdir(parents=True, exist_ok=True)
    (d / "jobs.json").write_text(json.dumps({"config": config, "arms": CONFIGS[config], "seed": SEED_DEV,
                                             "created": datetime.now().isoformat(), "n": len(keys),
                                             "keys": [list(k) for k in keys]}))
    return d / "jobs.json"


# ----------------------------------------------------------------------------------------------- arms
def build_ctx(star: dict, k: int) -> dict:
    t, f, valid, seg = X.load_lc(star["file"])
    if valid.sum() < X.MIN_VALID:
        return {"skip": "skip_few_valid"}
    inj = None
    if k < X.N_INJ:
        inj, model = X.make_injection(star, t, valid, rng_for(star["tic"], k))
        if inj is None:
            return {"skip": "skip_no_injection"}
        f = f * model
    bw = X.detrend_biweight(t, f, valid)
    um = X.detrend_umi(t, f, valid, seg)                       # only for E1's common cadence mask
    common = valid & np.isfinite(bw) & np.isfinite(um)
    tc = t[common]
    return {"star": star, "k": k, "t": t, "f": f, "valid": valid, "seg": seg, "inj": inj, "bw": bw,
            "common": common, "pmax": (tc.max() - tc.min()) / 2}


def one(score, period, t0, duration, **extra):
    return {"score": score, "period": period, "t0": t0, "duration": duration,
            "candidates": [{"score": score, "period": period, "t0": t0, "duration": duration}], **extra}


@arm("tls_bw")
def _tls_bw(ctx):
    """E1 baseline: wotan biweight, per-segment mean norm, 10-min bins, TLS."""
    y = X.seg_renorm(ctx["bw"], ctx["seg"], ctx["common"])
    c = ctx["common"]
    r = X.run_tls(*X.bin_lc(ctx["t"][c], y[c], ctx["seg"][c]), ctx["pmax"])
    return one(r["sde"] or 0.0, r["period"], r["t0"], r["duration_d"], top5=r["top5"])


@arm("gpu_bw")
def _gpu_bw(ctx):
    """Parity arm: GPU wotan-exact biweight + our TLS-equivalent GPU search."""
    import torch
    from torchflat.biweight import biweight_detrend
    from torchflat.gpu_search import gpu_tls_search, grid_residual
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    det, _ = biweight_detrend(torch.tensor(ctx["f"][None], dtype=torch.float64, device=dev),
                              torch.tensor(ctx["t"][None], dtype=torch.float64, device=dev),
                              torch.tensor(ctx["valid"][None], device=dev),
                              torch.tensor(ctx["seg"][None].astype(np.int64), device=dev))
    y = X.seg_renorm(det[0].cpu().numpy(), ctx["seg"], ctx["common"])
    gt, r, _ = grid_residual(ctx["t"], y, ctx["common"], ctx["seg"])
    s = gpu_tls_search(torch.tensor(gt, device=dev), torch.tensor(r[None], device=dev), ctx["pmax"])[0]
    return one(s.sde, None if np.isnan(s.period) else s.period, None if np.isnan(s.t0) else s.t0,
               None if np.isnan(s.duration) else s.duration, mes=s.mes, depth=s.depth, peaks=s.peaks)


@arm("nullcal")
def _nullcal(ctx):
    """Calibration check (null light curves only): p-value of the observed GPU-search SDE against 100 surrogate SDEs."""
    import torch
    from torchflat import nulls as NL
    from torchflat.gpu_search import gpu_tls_search, grid_residual
    y = X.seg_renorm(ctx["bw"], ctx["seg"], ctx["common"])
    gt, r, gs = grid_residual(ctx["t"], y, ctx["common"], ctx["seg"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    obs = gpu_tls_search(torch.tensor(gt, device=dev), torch.tensor(r[None], device=dev), ctx["pmax"])[0]
    nul = NL.null_sdes(gt, r, gs, np.zeros(gt.size, bool), n=100, seed=int(ctx["star"]["tic"]) % 2**31,
                       period_max=ctx["pmax"], device=dev)
    p = NL.pvalue(obs.sde, nul)
    return one(float(-np.log10(p)), obs.period, obs.t0, obs.duration, pvalue=p, sde=obs.sde,
               null_sde=[float(v) for v in nul])


def _pipeline_arm(flattener: str):
    def fn(ctx):
        import torch
        from torchflat import search_pipeline as SP
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        T = lambda a, dt=None: torch.tensor(a[None], device=dev, dtype=dt)  # noqa: E731
        cfg = SP.PipelineConfig(flattener=flattener, prewhiten=True, vetting=True, nulls=100, max_planets=3)
        st = ctx["star"]
        cands = SP.search_stars(T(ctx["t"], torch.float64), T(ctx["f"], torch.float64), T(ctx["common"]),
                                T(ctx["seg"].astype(np.int64)), ctx["pmax"], cfg,
                                star_params=[{"radius": st["radius"], "logg": st["logg"]}])[0]
        recs = [{"score": 0.0 if c.vetoed else c.score, "sde": c.sde, "mes": c.mes, "pvalue": c.pvalue,
                 "vetoed": c.vetoed, "iteration": c.iteration, "period": c.period, "t0": c.t0,
                 "duration": c.duration, "depth": c.depth, "vet": c.vet, "prewhitened": c.prewhitened} for c in cands]
        best = max(recs, key=lambda r: r["score"]) if recs else None
        return {"score": best["score"] if best else 0.0, "period": best and best["period"], "t0": best and best["t0"],
                "duration": best and best["duration"], "candidates": recs}
    return fn


ARMS["S4"] = _pipeline_arm("biweight")        # full pipeline; S1-S3 are derived views of its first candidate
ARMS["S4u"] = _pipeline_arm("umi_a1")


@arm("tls_bw_v")
def _tls_bw_v(ctx):
    """'Matched stages' comparison: the baseline TLS top peak with the same vetting veto applied."""
    from torchflat import vetting
    from torchflat.gpu_search import grid_residual
    key = (ctx["star"]["tic"], ctx["k"])
    c = _parity_peaks().get(key)
    if c is None:
        c = _tls_bw(ctx)["candidates"][0]
    y = X.seg_renorm(ctx["bw"], ctx["seg"], ctx["common"])
    gt, r, _ = grid_residual(ctx["t"], y, ctx["common"], ctx["seg"])
    if c["period"] is None:
        return one(0.0, None, None, None, vetoed=False)
    d = vetting.vet(gt, r[None], [[{"period": c["period"], "t0": c["t0"], "duration": c["duration"], "depth": np.nan}]],
                    ctx["star"]["radius"], ctx["star"]["logg"])[0][0]
    veto = vetting.vetoed(d)
    return one(0.0 if veto else c["score"], c["period"], c["t0"], c["duration"], vetoed=veto, vet=d)


_PARITY_CACHE: dict = {}


def _parity_peaks() -> dict:
    if not _PARITY_CACHE:
        for r in read_rows(ROOT / "parity" / "runs.jsonl"):
            if r["status"] == "ok":
                _PARITY_CACHE[(r["tic"], r["k"])] = r["methods"]["tls_bw"]["candidates"][0]
    return _PARITY_CACHE


def derive_stages(s4_row: dict) -> dict:
    """Stage views of one S4 pass (plan Task 11): S1 = prewhiten, SDE; S2 = + veto; S3 = + nulls (p-value score),
    all on the first candidate; S4 = every iteration with the veto and p-value score."""
    cs = s4_row["candidates"]
    first = [c for c in cs if c["iteration"] == 1]
    pv = lambda c: float(-np.log10(c["pvalue"])) if c.get("pvalue") else c["sde"]  # noqa: E731
    return {
        "S1": {"candidates": [{**c, "score": c["sde"]} for c in first]},
        "S2": {"candidates": [{**c, "score": 0.0 if c["vetoed"] else c["sde"]} for c in first]},
        "S3": {"candidates": [{**c, "score": 0.0 if c["vetoed"] else pv(c)} for c in first]},
        "S4": {"candidates": [{**c, "score": 0.0 if c["vetoed"] else pv(c)} for c in cs]},
    }


def veto_kills(rows: list[dict]) -> dict:
    """Ruling R2 report: true FAP-1 % detections (iteration-1 candidate matches and SDE >= the null-derived
    threshold) that the veto removes, overall and per magnitude bin. ``rows`` hold raw ``candidates``."""
    nul = [max([c["sde"] for c in r["candidates"] if c["iteration"] == 1] or [0.0]) for r in rows if r["k"] == X.N_INJ]
    thr = X._threshold(np.array(nul), 0.01)
    det_all, kill_all, per = 0, 0, {}
    for r in rows:
        if r["k"] >= X.N_INJ:
            continue
        c1 = [c for c in r["candidates"] if c["iteration"] == 1]
        if not c1 or not matches(r["inj"], c1[0]["period"], c1[0]["t0"]) or c1[0]["sde"] < thr:
            continue
        d, k = per.get(r["bin"], (0, 0))
        per[r["bin"]] = (d + 1, k + int(c1[0]["vetoed"]))
        det_all += 1
        kill_all += int(c1[0]["vetoed"])
    return {"overall": (kill_all, det_all), "by_bin": {b: (k, d) for b, (d, k) in per.items()}, "threshold": float(thr)}


# ----------------------------------------------------------------------------------------------- run
def job(args):
    star, k, arm_names = args
    import torch
    torch.set_num_threads(1)
    if os.environ.get("PE_ARM_PLUGIN"):                           # extra arms registered by a module (used by tests)
        importlib.import_module(os.environ["PE_ARM_PLUGIN"])
    t0 = time.perf_counter()
    key = {"tic": star["tic"], "k": k, "bin": star["bin"], "role": star["role"], "tmag": star["tmag"]}
    try:
        ctx = build_ctx(star, k)
        if "skip" in ctx:
            return {**key, "status": ctx["skip"]}
        res = {**key, "status": "ok", "inj": ctx["inj"], "n_common": int(ctx["common"].sum()), "methods": {}}
        res["arm_seconds"] = {}
        for name in arm_names:
            ta = time.perf_counter()
            res["methods"][name] = ARMS[name](ctx)
            res["arm_seconds"][name] = time.perf_counter() - ta
        res["seconds"] = time.perf_counter() - t0
        return res
    except Exception as e:
        return {**key, "status": "error", "error": f"{type(e).__name__}: {e}"[:300], "seconds": time.perf_counter() - t0}


def read_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path)] if path.exists() else []


def run(config: str, root: Path = ROOT, workers: int = 8, timeout: float = 1800.0, limit: int = 0):
    if X.NORM != "mean":
        raise SystemExit("set X1_NORM=mean (E1 convention) before running")
    d = Path(root) / config
    jobs_file = json.loads((d / "jobs.json").read_text())
    sample = {r["tic"]: r for r in X.build_sample()}
    done = {(r["tic"], r["k"]) for r in read_rows(d / "runs.jsonl") if r["status"] != "error"}
    jobs = [(sample[t], k, jobs_file["arms"]) for t, k in jobs_file["keys"] if (t, k) not in done]
    if limit:
        jobs = jobs[:limit]
    print(f"{config}: {len(jobs)} jobs, arms {jobs_file['arms']}", flush=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(workers) as pool, open(d / "runs.jsonl", "a") as fh:
        it = pool.imap_unordered(job, jobs, chunksize=1)
        for i in range(1, len(jobs) + 1):
            try:
                res = it.next(timeout=timeout)                # a natively crashed worker loses its task; never hang
            except mp.TimeoutError:
                print(f"no result for {timeout:.0f} s after {i - 1}/{len(jobs)}: a worker died; `analyze` lists the "
                      "missing keys, `run` again retries them", flush=True)
                break
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if i % 50 == 0 or i == len(jobs):
                el = time.perf_counter() - t0
                print(f"[{datetime.now():%H:%M:%S}] {i}/{len(jobs)} eta {(len(jobs) - i) * el / i / 60:.0f} min", flush=True)


# ----------------------------------------------------------------------------------------------- analyze
def analyze(config: str, root: Path = ROOT, base: str | None = None, force: bool = False):
    d = Path(root) / config
    jobs_file = json.loads((d / "jobs.json").read_text())
    rows = read_rows(d / "runs.jsonl")
    rep = missing_report(jobs_file["keys"], rows)
    (d / "missing_keys.json").write_text(json.dumps({**rep, "missing": [list(k) for k in rep["missing"]],
                                                     "errors": [list(k) for k in rep["errors"]]}))
    print(f"missing {len(rep['missing'])}, errors {len(rep['errors'])} of {jobs_file['n']} "
          f"({100 * rep['frac']:.2f} %; stop rule {100 * STOP_FRACTION:.0f} %)")
    if rep["stop"] and not force:
        raise SystemExit("more than 2 % of keys are missing or errors: investigate before any outcome analysis")
    arms = jobs_file["arms"]
    base = base or arms[0]
    ok = [r for r in rows if r["status"] == "ok" and all(a in r["methods"] for a in arms)]
    for a in arms:
        if a == base:
            continue
        coll = [{**r, "methods": {a: collapse({"k": r["k"], "inj": r["inj"], **r["methods"][a]}),
                                  base: collapse({"k": r["k"], "inj": r["inj"], **r["methods"][base]})}} for r in ok]
        X.analyze(d, rows=coll, arms=((a, "score"), (base, "score")), out_name=f"analysis_{a}_vs_{base}")


DEV_PAIRS = [("S4", "tls_bw"), ("S0", "tls_bw"), ("S1", "S0"), ("S2", "S1"), ("S3", "S2"), ("S4", "S3"),
             ("S4u", "S4"), ("tls_bw_v", "tls_bw"), ("S4", "tls_bw_v")]


def analyze_dev(root: Path = ROOT, out_name: str = "dev_ablation"):
    """Plan Task 11: stage ablation. Parity rows give tls_bw and S0 (= gpu_bw); dev_ablation rows give S4, S4u,
    tls_bw_v, and S1-S3 are derived from S4's first candidate. Writes one analysis per pair and a data summary."""
    par = {(r["tic"], r["k"]): r for r in read_rows(Path(root) / "parity" / "runs.jsonl") if r["status"] == "ok"}
    d = Path(root) / out_name
    jobs_file = json.loads((d / "jobs.json").read_text())
    drows = read_rows(d / "runs.jsonl")
    universe = analysis_universe(jobs_file["keys"], drows)
    rep = missing_report(universe, drows)
    print(f"analysis universe: {len(universe)} of {jobs_file['n']} keys (completed leading stars)")
    print(f"dev_ablation missing {len(rep['missing'])}, errors {len(rep['errors'])} ({100 * rep['frac']:.2f} %)")
    if rep["stop"]:
        raise SystemExit("more than 2 % of keys missing or errors: investigate before analysis")
    merged = []
    set_universe = set(universe)
    for r in drows:
        key = (r["tic"], r["k"])
        if r["status"] != "ok" or key not in par or "S4" not in r["methods"] or key not in set_universe:
            continue
        m = {"tls_bw": par[key]["methods"]["tls_bw"], "S0": par[key]["methods"]["gpu_bw"],
             **derive_stages(r["methods"]["S4"]), "tls_bw_v": r["methods"]["tls_bw_v"]}
        if "S4u" in r["methods"]:
            m["S4u"] = derive_stages(r["methods"]["S4u"])["S4"]
        merged.append({**{k: r[k] for k in ("tic", "k", "bin", "role", "tmag", "inj")}, "methods": m,
                       "raw_s4": r["methods"]["S4"]["candidates"]})
    summary = {"n_rows": len(merged), "n_universe_keys": len(universe), "pairs": {}}
    for a, b in DEV_PAIRS:
        sub = [r for r in merged if a in r["methods"] and b in r["methods"]]
        if len(sub) < 100:
            print(f"skip {a} vs {b}: only {len(sub)} rows have both")
            continue
        coll = [{**r, "methods": {a: collapse({"k": r["k"], "inj": r["inj"], **r["methods"][a]}),
                                  b: collapse({"k": r["k"], "inj": r["inj"], **r["methods"][b]})}} for r in sub]
        X.analyze(d, rows=coll, arms=((a, "score"), (b, "score")), out_name=f"{a}_vs_{b}")
        res = json.loads((d / f"{a}_vs_{b}.json").read_text())
        summary["pairs"][f"{a}-{b}"] = {k: v for k, v in res["paired"].items()} | {
            "s50": res["s50"], "thresholds": res["thresholds"]}
    summary["veto_kills"] = veto_kills([{"k": r["k"], "bin": r["bin"], "inj": r["inj"], "candidates": r["raw_s4"]}
                                        for r in merged])
    secs = {}
    for r in drows:
        for a, v in r.get("arm_seconds", {}).items():
            secs.setdefault(a, []).append(v)
    summary["mean_seconds_per_star"] = {a: float(np.mean(v)) for a, v in secs.items()}
    (d / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    print(json.dumps(summary["veto_kills"], default=_json_default), summary["mean_seconds_per_star"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "run", "analyze", "analyze-dev"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--base", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--star-order", action="store_true", help="plan: group keys by star in a seeded random star order")
    ap.add_argument("--random-nulls", type=int, default=0, help="plan: N random E1 null keys (seed SEED_DEV)")
    a = ap.parse_args()
    if a.cmd == "plan":
        keys = None
        if a.random_nulls:
            nul = [k for k in e1_keys() if k[1] == X.N_INJ]
            keys = [nul[i] for i in sorted(np.random.default_rng(SEED_DEV).choice(len(nul), a.random_nulls, replace=False))]
        if a.star_order:
            keys = star_order(e1_keys() if keys is None else keys)
        print(plan(a.config, keys=keys, limit=a.limit))
    elif a.cmd == "run":
        run(a.config, workers=a.workers, limit=a.limit)
    elif a.cmd == "analyze-dev":
        analyze_dev(out_name=a.config)
    else:
        analyze(a.config, base=a.base, force=a.force)


if __name__ == "__main__":
    main()

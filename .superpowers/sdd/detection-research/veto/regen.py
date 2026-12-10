"""Regenerate X1 injections (seeded star subset) and save the exact TLS-input 10-min binned light curves.

Read-only on the repo; writes only under .superpowers/sdd/detection-research/veto/.
Usage: python regen.py --workers 4 --max-stars 600
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys, json, time, argparse
import multiprocessing as mp
from pathlib import Path
import numpy as np

sys.path.insert(0, "D:/TorchFlat/benchmarks")
import x1_detection as X  # noqa: E402

HERE = Path(__file__).resolve().parent
INJ = HERE / "inj"
IDX = HERE / "regen_index.jsonl"


def bin_lc2(t, f, seg, width_min=X.TLS_BIN_MIN):
    """X.bin_lc plus the segment id and cadence count per bin (identical tb, fb)."""
    w = width_min / 1440
    tb, fb, sb, nb = [], [], [], []
    for s in np.unique(seg):
        m = seg == s
        idx = np.floor((t[m] - t[m][0]) / w).astype(int)
        n = np.bincount(idx)
        ok = n >= 3
        tb.append((np.bincount(idx, t[m]) / np.maximum(n, 1))[ok])
        fb.append((np.bincount(idx, f[m]) / np.maximum(n, 1))[ok])
        sb.append(np.full(int(ok.sum()), s, dtype=np.int16))
        nb.append(n[ok].astype(np.int16))
    return np.concatenate(tb), np.concatenate(fb), np.concatenate(sb), np.concatenate(nb)


def star_order():
    rows = [r for r in X._read_runs() if r["status"] == "ok" and r["bin"].startswith("core") and r["k"] < X.N_INJ]
    tics = sorted({r["tic"] for r in rows})
    perm = np.random.default_rng([X.SEED, 7]).permutation(len(tics))
    return [tics[i] for i in perm], {(r["tic"], r["k"]): r for r in rows}


def job(args):
    star, k, stored = args
    import torch
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    try:
        t, f, valid, seg = X.load_lc(star["file"])
        inj, model = X.make_injection(star, t, valid, np.random.default_rng([X.SEED, star["tic"], k]))
        if inj is None:
            return {"tic": star["tic"], "k": k, "status": "no_injection"}
        f = f * model
        det = {"umi": X.detrend_umi(t, f, valid, seg), "biweight": X.detrend_biweight(t, f, valid)}
        common = valid & np.isfinite(det["umi"]) & np.isfinite(det["biweight"])
        tc = t[common]
        out, chk = {}, {}
        for m, x in det.items():
            y = X.seg_renorm(x, seg, common)
            tb, fb, sb, nb = bin_lc2(tc, y[common], seg[common])
            tb0, fb0 = X.bin_lc(tc, y[common], seg[common])
            assert np.array_equal(tb, tb0) and np.array_equal(fb, fb0)
            d = X.diagnostics(tc, y[common], inj)
            chk[m] = {"sigma_1_new": d["sigma_1"], "sigma_1_x1": stored["methods"][m]["sigma_1"]}
            out[f"f_{m}"] = fb
            out["t"], out["s"], out["n"] = tb, sb, nb
        np.savez_compressed(INJ / f"tic{star['tic']}_k{k}.npz", **out)
        same_inj = abs(inj["P"] - stored["inj"]["P"]) < 1e-12 and abs(inj["depth"] - stored["inj"]["depth"]) < 1e-15
        return {"tic": star["tic"], "k": k, "status": "ok", "same_inj": bool(same_inj), "check": chk,
                "seconds": time.perf_counter() - t0}
    except Exception as e:
        return {"tic": star["tic"], "k": k, "status": "error", "error": f"{type(e).__name__}: {e}"[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-stars", type=int, default=600)
    a = ap.parse_args()
    INJ.mkdir(parents=True, exist_ok=True)
    order, stored = star_order()
    sample = {r["tic"]: r for r in X.build_sample()}
    done = set()
    if IDX.exists():
        done = {(r["tic"], r["k"]) for r in map(json.loads, IDX.read_text().splitlines()) if r["status"] != "error"}
    jobs = [(sample[t], k, stored[(t, k)]) for t in order[: a.max_stars] for k in range(X.N_INJ)
            if (t, k) not in done and (t, k) in stored]
    print(f"{len(jobs)} jobs", flush=True)
    t0 = time.perf_counter()
    with open(IDX, "a") as fh, mp.get_context("spawn").Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap(job, jobs, chunksize=1), 1):
            fh.write(json.dumps(res) + "\n"); fh.flush()
            if i % 50 == 0:
                el = time.perf_counter() - t0
                print(f"{i}/{len(jobs)} {el / 60:.1f} min, {el / i:.2f} s/job", flush=True)


if __name__ == "__main__":
    main()

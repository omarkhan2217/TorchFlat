import sys, json
sys.path.insert(0, "D:/TorchFlat/.superpowers/sdd/detection-research/veto")
import numpy as np
from analysis import *  # noqa
import regen

FAPS_ROC = np.linspace(0.005, 0.05, 10)
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000

rows = [r for r in X._read_runs() if r["status"] == "ok" and r["bin"].startswith("core")]
x1 = {(r["tic"], r["k"]): r for r in rows}
sn = {r["tic"]: r for r in read(HERE / "stats_nulls.jsonl")}
si = {(r["tic"], r["k"]): r for r in read(HERE / "stats_inj.jsonl")}
order, _ = regen.star_order()
stars = []
for t in order:
    if all((t, k) in si for k in range(3)):
        stars.append(t)
    else:
        break
inj_keys = [(t, k) for t in stars for k in range(3)]
nul_keys = sorted(t for (t, k) in x1 if k == 3)
assert all(t in sn for t in nul_keys), "missing null stats"
print(f"subset: first {len(stars)} stars of the seeded order -> {len(inj_keys)} injections; {len(nul_keys)} nulls")
tic_i = np.array([t for t, _ in inj_keys]); tic_n = np.array(nul_keys)
snr = np.array([x1[k]["inj"]["snr_exp_realised"] for k in inj_keys])
REG = (snr >= 3) & (snr < 10)
ALL = np.ones(len(inj_keys), bool)

# skye-like hot-bin models (2-fold CV over null stars)
half = np.random.default_rng([X.SEED, 11]).permutation(len(nul_keys)) % 2
hot = {}
for m in M_:
    tr = lambda sel: [sn[t]["methods"][m]["top"] for t, h in zip(nul_keys, half) if sel(h)  # noqa: E731
                      and (sn[t]["methods"][m]["top"].get("sde") or 0) >= 7]
    hot[m] = {"A": hot_bins(tr(lambda h: h == 1)), "B": hot_bins(tr(lambda h: h == 0)), "all": hot_bins(tr(lambda h: True))}
    hb = hot[m]["all"]
    print(f"{m}: hot 0.25-d bins (all nulls): {int(hb.sum())} -> centres {[round(float(x), 2) for x in (EDGES[:-1] + 0.125)[hb]]}")

R = {}   # R[m][rule] = (stat_i, match_i, stat_n)
FL = {}
for m in M_:
    top_n = [sn[t]["methods"][m]["top"] for t in nul_keys]
    top_i = [si[k]["methods"][m]["top"] for k in inj_keys]
    sde_n = np.array([x1[(t, 3)]["methods"][m]["sde"] or 0.0 for t in nul_keys])
    sde_i = np.array([x1[k]["methods"][m]["sde"] or 0.0 for k in inj_keys])
    match = np.array([match_of(x1[k]["methods"][m]["period"], x1[k]["methods"][m]["t0"], x1[k]["inj"]) for k in inj_keys])
    f1n = [flags_v1(s) for s in top_n]; f1i = [flags_v1(s) for s in top_i]
    f2n = [flags_v2(s) for s in top_n]; f2i = [flags_v2(s) for s in top_i]
    f3n = [flags_v2s(s) for s in top_n]; f3i = [flags_v2s(s) for s in top_i]
    skn = np.array([skye_flag(s, hot[m]["A" if h == 0 else "B"]) for s, h in zip(top_n, half)])
    ski = np.array([skye_flag(s, hot[m]["all"]) for s in top_i])
    anyv = lambda fl: np.array([any(f.values()) for f in fl])  # noqa: E731
    v1n, v1i, v2n, v2i = anyv(f1n), anyv(f1i), anyv(f2n), anyv(f2i)
    v3n, v3i = anyv(f3n), anyv(f3i)
    mes_n = np.array([s.get("mes") if s.get("mes") is not None else NEG for s in top_n])
    mes_i = np.array([s.get("mes") if s.get("mes") is not None else NEG for s in top_i])
    FL[m] = dict(f1n=f1n, f1i=f1i, f2n=f2n, f2i=f2i, f3n=f3n, f3i=f3i, skn=skn, ski=ski, sde_n=sde_n, sde_i=sde_i, match=match,
                 mes_n=mes_n, mes_i=mes_i, v1n=v1n, v1i=v1i)
    rules = {"X1 SDE": (sde_i, match, sde_n),
             "V1 (a-e)": (np.where(v1i, NEG, sde_i), match, np.where(v1n, NEG, sde_n)),
             "V2 (a',b',c-e)": (np.where(v2i, NEG, sde_i), match, np.where(v2n, NEG, sde_n)),
             "V2s POSTHOC floor": (np.where(v3i, NEG, sde_i), match, np.where(v3n, NEG, sde_n))}
    for x in ("a", "b", "c", "d", "e", "nofold"):
        vi = np.array([f[x] for f in f1i]); vn = np.array([f[x] for f in f1n])
        rules[f"V1 only ({x})"] = (np.where(vi, NEG, sde_i), match, np.where(vn, NEG, sde_n))
    rules["f skye"] = (np.where(ski, NEG, sde_i), match, np.where(skn, NEG, sde_n))
    rules["V1+f"] = (np.where(v1i | ski, NEG, sde_i), match, np.where(v1n | skn, NEG, sde_n))
    # g: next-peak iteration with V1
    def nextpeak(rec_list, inj_list):
        st_, mt_ = [], []
        for rec, inj in zip(rec_list, inj_list):
            cands = [rec["top"]] + rec["others"]
            chosen = None
            for c in cands:
                if c.get("ok") and not any(flags_v1(c).values()):
                    chosen = c; break
            if chosen is None:
                st_.append(NEG); mt_.append(False)
            else:
                st_.append(chosen["sde"] or 0.0)
                mt_.append(match_of(chosen["P"], chosen["T0"], inj) if inj else False)
        return np.array(st_), np.array(mt_)
    g_n, _ = nextpeak([sn[t]["methods"][m] for t in nul_keys], [None] * len(nul_keys))
    g_i, g_m = nextpeak([si[k]["methods"][m] for k in inj_keys], [x1[k]["inj"] for k in inj_keys])
    rules["g V1+next peak"] = (g_i, g_m, g_n)
    rules["h1 MES"] = (np.where(match | True, mes_i, NEG), match, mes_n)
    rules["h2 SDE>=7 & MES>=t"] = (np.where(sde_i >= 7, mes_i, NEG), match, np.where(sde_n >= 7, mes_n, NEG))
    rules["h3 MES>=7.1 & SDE>=t"] = (np.where(mes_i >= 7.1, sde_i, NEG), match, np.where(mes_n >= 7.1, sde_n, NEG))
    rules["V1 + h3"] = (np.where((mes_i >= 7.1) & ~v1i, sde_i, NEG), match, np.where((mes_n >= 7.1) & ~v1n, sde_n, NEG))
    rules["V1 + h1 (MES stat)"] = (np.where(v1i, NEG, mes_i), match, np.where(v1n, NEG, mes_n))
    R[m] = rules

out = {"n_inj": len(inj_keys), "n_stars": len(stars), "n_null": len(nul_keys), "rules": {}}
rng = np.random.default_rng(X.SEED)


def eff_line(m, name, fap):
    s_i, mt, s_n = R[m][name]
    det, t = eff_table(s_i, mt, s_n, fap)
    base, _ = eff_table(*R[m]["X1 SDE"], fap)
    b_, c_ = int((det & ~base).sum()), int((~det & base).sum())
    return det, t, b_, c_


def proc(rule, sel, ii=None, nn=None):
    s_i, mt, s_n = rule
    ii = np.arange(len(s_i)) if ii is None else ii
    nn = np.arange(len(s_n)) if nn is None else nn
    return float(np.mean([((s_i[ii] >= thr(s_n[nn], f)) & mt[ii])[sel[ii]].mean() for f in FAPS_ROC]))


def boot_proc(rA, rB, sel, n_boot):
    si_, sn_ = np.unique(tic_i), np.unique(tic_n)
    gi = {t: np.where(tic_i == t)[0] for t in si_}; gn = {t: np.where(tic_n == t)[0] for t in sn_}
    pt = proc(rA, sel) - proc(rB, sel)
    bs = []
    for _ in range(n_boot):
        ii = np.concatenate([gi[t] for t in rng.choice(si_, len(si_))])
        nn = np.concatenate([gn[t] for t in rng.choice(sn_, len(sn_))])
        bs.append(proc(rA, sel, ii, nn) - proc(rB, sel, ii, nn))
    bs = 100 * np.array(bs)
    return 100 * pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


MAIN = ["V1 (a-e)", "V2 (a',b',c-e)", "V2s POSTHOC floor", "V1 only (e)", "V1+f", "g V1+next peak", "h1 MES", "h3 MES>=7.1 & SDE>=t", "V1 + h3", "V1 + h1 (MES stat)"]
for m in M_:
    print(f"\n=== {m} ===")
    print(f"{'rule':24s} | FAP1: thr  eff_all  eff_S/N3-10  +/- vs X1 (McN p) | FAP5: thr eff_all eff_reg | pROC all / reg")
    out["rules"][m] = {}
    for name in R[m]:
        d1, t1, b1, c1 = eff_line(m, name, 0.01)
        d5, t5, _, _ = eff_line(m, name, 0.05)
        pa, pr = proc(R[m][name], ALL), proc(R[m][name], REG)
        fa1 = float(np.mean(R[m][name][2] >= t1)); fa5 = float(np.mean(R[m][name][2] >= t5))
        out["rules"][m][name] = {"fap1_actual": fa1, "fap5_actual": fa5, "thr1": t1, "eff1": d1.mean(), "eff1_reg": d1[REG].mean(), "gain": b1, "loss": c1,
                                 "mcnemar": mcnemar(b1, c1), "thr5": t5, "eff5": d5.mean(), "eff5_reg": d5[REG].mean(),
                                 "proc_all": pa, "proc_reg": pr}
        print(f"{name:24s} | {t1:7.2f} {100 * d1.mean():5.1f} {100 * d1[REG].mean():5.1f}  +{b1}/-{c1} ({mcnemar(b1, c1):.2g}) | "
              f"{t5:6.2f} {100 * d5.mean():5.1f} {100 * d5[REG].mean():5.1f} | {100 * pa:5.1f} / {100 * pr:5.1f}")

print(f"\nStar bootstrap ({NB}) of rule - X1 SDE, thresholds re-derived per resample (pp, 95 % CI):")
out["boot"] = {}
for m in M_:
    for name in MAIN:
        r = {}
        for lab, sel in (("all", ALL), ("reg", REG)):
            r[f"fap1_{lab}"] = boot_diff([R[m][name], R[m]["X1 SDE"]], tic_i, tic_n, sel, 0.01, rng, NB)
            r[f"proc_{lab}"] = boot_proc(R[m][name], R[m]["X1 SDE"], sel, max(100, NB // 5))
        out["boot"][f"{m}|{name}"] = r
        print(f"{m:8s} {name:24s} " + "  ".join(f"{k} {v[0]:+.1f} [{v[1]:+.1f},{v[2]:+.1f}]" for k, v in r.items()), flush=True)

print("\nUMI - biweight after veto (bootstrap):")
for name in ("X1 SDE", "V1 (a-e)", "V2 (a',b',c-e)", "V2s POSTHOC floor", "V1 + h3"):
    r = {lab: boot_diff([R["umi"][name], R["biweight"][name]], tic_i, tic_n, sel, 0.01, rng, NB) for lab, sel in (("all", ALL), ("reg", REG))}
    rp = {lab: boot_proc(R["umi"][name], R["biweight"][name], sel, max(100, NB // 5)) for lab, sel in (("all", ALL), ("reg", REG))}
    out["boot"][f"umi-bw|{name}"] = {"fap1": r, "proc": rp}
    print(f"{name:14s} fap1 all {r['all'][0]:+.1f} [{r['all'][1]:+.1f},{r['all'][2]:+.1f}] reg {r['reg'][0]:+.1f} [{r['reg'][1]:+.1f},{r['reg'][2]:+.1f}] "
          f"| pROC all {rp['all'][0]:+.1f} [{rp['all'][1]:+.1f},{rp['all'][2]:+.1f}] reg {rp['reg'][0]:+.1f} [{rp['reg'][1]:+.1f},{rp['reg'][2]:+.1f}]")

print("\nKill fractions (individual V1/V2 flags; f = skye):")
out["kill"] = {}
for m in M_:
    F = FL[m]
    t1 = thr(F["sde_n"], 0.01)
    groups_i = {"true det (SDE>=thr1 & match)": (F["sde_i"] >= t1) & F["match"], "true (SDE>=7 & match)": (F["sde_i"] >= 7) & F["match"],
                "true, S/N3-10, SDE>=7": (F["sde_i"] >= 7) & F["match"] & REG}
    groups_n = {"nulls SDE>=thr1": F["sde_n"] >= t1, "nulls SDE>=9": F["sde_n"] >= 9, "nulls SDE>=7": F["sde_n"] >= 7}
    for lab, fl_i, fl_n, extra_i, extra_n in (("V1", F["f1i"], F["f1n"], F["ski"], F["skn"]), ("V2", F["f2i"], F["f2n"], None, None), ("V2s", F["f3i"], F["f3n"], None, None)):
        keys = ["a", "b", "c", "d", "e", "nofold"]
        for gname, sel in groups_i.items():
            fr = {x: float(np.mean([fl_i[j][x] for j in np.where(sel)[0]])) for x in keys}
            fr["any"] = float(np.mean([any(fl_i[j].values()) for j in np.where(sel)[0]]))
            if extra_i is not None:
                fr["f"] = float(extra_i[sel].mean())
                fr["mes<7.1"] = float((F["mes_i"][sel] < 7.1).mean())
            out["kill"][f"{m}|{lab}|{gname}"] = {"n": int(sel.sum()), **fr}
            print(f"{m:8s} {lab} {gname:30s} n={int(sel.sum()):4d} " + " ".join(f"{k}:{100 * v:.1f}" for k, v in fr.items()))
        for gname, sel in groups_n.items():
            fr = {x: float(np.mean([fl_n[j][x] for j in np.where(sel)[0]])) for x in keys}
            fr["any"] = float(np.mean([any(fl_n[j].values()) for j in np.where(sel)[0]]))
            if extra_n is not None:
                fr["f"] = float(extra_n[sel].mean())
                fr["mes<7.1"] = float((F["mes_n"][sel] < 7.1).mean())
            out["kill"][f"{m}|{lab}|{gname}"] = {"n": int(sel.sum()), **fr}
            print(f"{m:8s} {lab} {gname:30s} n={int(sel.sum()):4d} " + " ".join(f"{k}:{100 * v:.1f}" for k, v in fr.items()))

# efficiency by expected S/N bin for key rules
print("\nEfficiency at FAP 1 % by expected S/N:")
edges = [2, 3, 5, 7, 10, 15, 30]
for m in M_:
    for name in ("X1 SDE", "V1 (a-e)", "V2 (a',b',c-e)", "V2s POSTHOC floor", "V1 + h3", "h1 MES"):
        d, *_ = eff_line(m, name, 0.01)
        print(f"{m:8s} {name:20s} " + " ".join(f"{edges[i]}-{edges[i + 1]}:{100 * d[(snr >= edges[i]) & (snr < edges[i + 1])].mean():5.1f}"
                                            for i in range(len(edges) - 1)))
json.dump(out, open(HERE / "analysis_out.json", "w"), indent=1, default=float)

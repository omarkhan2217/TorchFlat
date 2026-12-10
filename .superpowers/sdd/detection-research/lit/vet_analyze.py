"""Efficiency at fixed null FAP after literature vetoes (biweight arm). Reads vet_nulls.jsonl / vet_inj.jsonl."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, 'D:/TorchFlat/benchmarks')
import x1_detection as X  # noqa: E402

rows = [r for r in X._read_runs() if r['status'] == 'ok' and r['bin'].startswith('core')]
sde_i, sde_n, match, meta, tic_n = X._tables(rows, (('umi', 'sde'), ('biweight', 'sde')))
nul_rows = [r for r in rows if r['k'] == X.N_INJ]
vn = {(d['tic']): d for d in map(json.loads, open(os.path.join(HERE, 'vet_nulls.jsonl')))}
vi = [json.loads(l) for l in open(os.path.join(HERE, 'vet_inj.jsonl'))]
print('vetted nulls', len(vn), 'vetted inj', len(vi), ' repro P match all:', all(d['P_match'] for d in vi))
rr = np.array([(d['repro_retention'] or np.nan) - (d['orig_retention'] or np.nan) for d in vi])
print('reproduction check |retention diff| median %.4f, 95%% %.4f' % (np.nanmedian(np.abs(rr)), np.nanquantile(np.abs(rr), .95)))

VETOES = {'MS': ['MS'], 'SINE': ['SINE'], 'CHI': ['CHI'], 'SES': ['SES'], 'GAP': ['GAP'],
          'MS+SINE': ['MS', 'SINE'], 'CHI+GAP': ['CHI', 'GAP'], 'ALL-but-SES': ['MS', 'SINE', 'CHI', 'GAP'],
          'ALL': ['MS', 'SINE', 'CHI', 'SES', 'GAP']}


def fl(d, keys):
    f = d['flags']
    return any(f.get(k, False) for k in keys)


def run(arm, n_boot=300, rng=np.random.default_rng(1)):
    m = arm
    s_n = sde_n[m].copy()
    fl_n = {name: np.array([fl(vn[r['tic']][m], ks) if r['tic'] in vn else False for r in nul_rows]) for name, ks in VETOES.items()}
    thr0 = X._threshold(s_n, 0.01); thr5 = X._threshold(s_n, 0.05)
    print(f'\n[{m}] baseline FAP1 thr {thr0:.2f}, FAP5 thr {thr5:.2f}; eff FAP1 {np.mean((sde_i[m] >= thr0) & match[m]):.4f}')
    for s in (9, 15):
        hi = s_n >= s
        print(f'   nulls SDE>={s}: n={hi.sum()}; flagged frac: ' + ', '.join(f'{k} {fl_n[k][hi].mean():.2f}' for k in VETOES))
    if m != 'biweight':
        return
    elig = match[m] & (sde_i[m] >= 6)
    n_inj = len(elig); p_elig = elig.mean()
    s_sub = np.array([d['sde'] for d in vi]); snr_sub = np.array([d['snr_exp'] for d in vi])
    reg_all = (meta['snr'] >= 3) & (meta['snr'] < 10); p_elig_reg = (elig & reg_all).sum() / reg_all.sum()
    reg_sub = (snr_sub >= 3) & (snr_sub < 10)
    for s in (9, 15):
        hi = s_sub >= s
        print(f'   matched inj SDE>={s}: n={hi.sum()}; flagged frac: ' + ', '.join(f'{k} {np.mean([fl(d, ks) for d, h in zip(vi, hi) if h]):.3f}' for k, ks in VETOES.items()))
    print(f'   {"veto":12s} {"thr@FAP1":>8s} {"eff_all":>8s} {"d_pp":>6s} [95% boot] {"eff_snr3-10":>11s} {"d_pp":>6s}  | FAP5: thr eff d_pp')
    base_all = np.mean((sde_i[m] >= thr0) & match[m]); base_reg = np.mean(((sde_i[m] >= thr0) & match[m])[reg_all])
    base5 = np.mean((sde_i[m] >= thr5) & match[m])
    for name, ks in VETOES.items():
        fi = np.array([fl(d, ks) for d in vi])
        def est(sn, fn, ssub, fsub, rsub, fap):
            thr = X._threshold(np.where(fn, 0.0, sn), fap)
            e_all = p_elig * np.mean((ssub >= thr) & ~fsub)
            e_reg = p_elig_reg * np.mean(((ssub >= thr) & ~fsub)[rsub]) if rsub.any() else np.nan
            return thr, e_all, e_reg
        thr, e_all, e_reg = est(s_n, fl_n[name], s_sub, fi, reg_sub, 0.01)
        thr5v, e5, _ = est(s_n, fl_n[name], s_sub, fi, reg_sub, 0.05)
        boots = []
        for _ in range(n_boot):
            a = rng.integers(0, len(s_n), len(s_n)); b = rng.integers(0, len(s_sub), len(s_sub))
            t_b0 = X._threshold(s_n[a], 0.01)
            base_b = p_elig * np.mean(s_sub[b] >= t_b0)          # baseline on same resample (no veto)
            _, eb, _ = est(s_n[a], fl_n[name][a], s_sub[b], fi[b], reg_sub[b], 0.01)
            boots.append(eb - base_b)
        lo, hi_ = np.quantile(boots, [0.025, 0.975])
        base_sub = p_elig * np.mean(s_sub >= thr0)
        print(f'   {name:12s} {thr:8.2f} {e_all:8.4f} {100*(e_all-base_sub):+6.2f} [{100*lo:+.2f},{100*hi_:+.2f}] {e_reg:11.4f} {100*(e_reg-p_elig_reg*np.mean((s_sub>=thr0)[reg_sub])):+6.2f}  | {thr5v:.2f} {e5:.4f} {100*(e5-p_elig*np.mean(s_sub>=thr5)):+.2f}')
    print(f'   (subsample-based baseline eff FAP1 {p_elig*np.mean(s_sub>=thr0):.4f} vs full {base_all:.4f}; snr3-10 full {base_reg:.4f}; FAP5 full {base5:.4f})')


for arm in ('biweight', 'umi'):
    run(arm)

# ---- alternative ranking statistics after an SDE>=6 trigger (biweight): red-noise-aware re-ranking
m = 'biweight'
s_n = sde_n[m]
elig = match[m] & (sde_i[m] >= 6); p_elig = elig.mean()
s_sub = np.array([d['sde'] for d in vi])


def stat(v, sde, kind):
    if v is None or not np.isfinite(v.get('fred', np.nan)):
        return 0.0
    if kind == 'SDE/fred^2':          # Pont+2006 red-noise penalty as used by arXiv:2603.10247 (SDE_eff = SDE / r_n)
        return sde / v['fred'] ** 2
    if kind == 'pri/fred':            # signal-to-pink-noise at the found ephemeris (model-shift Pri / F_red)
        return v['pri'] / v['fred']
    if kind == 'min(SDE, 2*pri/fred)':
        return min(sde, 2 * v['pri'] / v['fred'])
    raise KeyError(kind)


print('\n[biweight] re-ranking statistics (trigger SDE>=6, then threshold the new statistic at null FAP 1%)')
for kind in ('SDE/fred^2', 'pri/fred', 'min(SDE, 2*pri/fred)'):
    sn = np.array([stat(vn[r['tic']][m]['v'], r['methods'][m]['sde'] or 0, kind) if (r['tic'] in vn and (r['methods'][m]['sde'] or 0) >= 6) else 0.0
                   for r in nul_rows])
    si = np.array([stat(d['v'], d['sde'], kind) for d in vi])
    thr = X._threshold(sn, 0.01)
    e = p_elig * np.mean(si >= thr)
    print(f'   {kind:22s} thr {thr:.2f}  eff {e:.4f}  vs SDE-only (subsample) {p_elig*np.mean(s_sub >= X._threshold(s_n, 0.01)):.4f}')

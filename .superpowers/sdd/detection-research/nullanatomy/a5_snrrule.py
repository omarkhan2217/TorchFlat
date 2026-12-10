"""Efficiency at matched null FAP for SDE-only vs joint SDE & TLS-snr rules (runs.jsonl only; no recomputation).
Split-half by star (tune on A, evaluate on B and vice versa) to avoid optimistic bias."""
import sys, numpy as np
sys.path.insert(0, 'D:/TorchFlat/benchmarks')
import x1_detection as X

rows = [r for r in X._read_runs() if r['status'] == 'ok' and r['bin'].startswith('core')]
inj = [r for r in rows if r['k'] < 3]; nul = [r for r in rows if r['k'] == 3]


def match(r, m):
    x, p = r['methods'][m], r['inj']
    if x['period'] is None:
        return False
    dt = ((x['t0'] - p['t0'] + p['P'] / 2) % p['P']) - p['P'] / 2
    return abs(x['period'] - p['P']) / p['P'] < 0.01 and abs(dt) < p['t14_h'] / 48


def arr(rs, m, f):
    return np.array([r['methods'][m][f] or 0.0 for r in rs])


for m in ('biweight', 'umi'):
    si, ni = arr(inj, m, 'sde'), arr(inj, m, 'snr')
    sn, nn = arr(nul, m, 'sde'), arr(nul, m, 'snr')
    mi = np.array([match(r, m) for r in inj])
    snr_exp = np.array([r['inj']['snr_exp_realised'] for r in inj])
    reg = (snr_exp >= 3) & (snr_exp < 10)
    tic_i = np.array([r['tic'] for r in inj]); tic_n = np.array([r['tic'] for r in nul])

    def eff_at(fap, xgrid, ii, nn_idx, sel=None):
        """For each snr floor x: SDE threshold giving null FAP<=fap among nulls with snr>=x... joint rule:
        detect if sde>=s and snr>=x; s chosen as smallest with FAP<=fap. Return best (eff, x, s)."""
        best = []
        for x in xgrid:
            keep = nn[nn_idx] >= x
            s_all = np.sort(np.where(keep, sn[nn_idx], -np.inf))[::-1]
            k = int(np.floor(fap * len(nn_idx)))
            s = s_all[k] + 1e-9 if np.isfinite(s_all[k]) else 0.0
            d = (si[ii] >= s) & (ni[ii] >= x) & mi[ii]
            if sel is not None:
                d = d[sel[ii]]
            best.append((d.mean(), x, s))
        return best

    print(f'== {m}')
    all_i, all_n = np.arange(len(inj)), np.arange(len(nul))
    xg = [0, 5, 6, 7, 7.5, 8, 9, 10, 12]
    for fap in (0.01, 0.05):
        res = eff_at(fap, xg, all_i, all_n)
        resr = eff_at(fap, xg, all_i, all_n, reg)
        print(f' FAP {fap}: ' + '  '.join(f'snr>={x}: SDE>={s:.1f} eff {100 * e:.1f} (reg {100 * er:.1f})'
                                          for (e, x, s), (er, _, _) in zip(res, resr)))
    # split-half by star
    rng = np.random.default_rng(7)
    stars = np.unique(np.concatenate([tic_i, tic_n]))
    gains = []
    for rep in range(20):
        A = set(rng.choice(stars, len(stars) // 2, replace=False))
        iA = np.array([t in A for t in tic_i]); nA = np.array([t in A for t in tic_n])
        for tr_i, tr_n, te_i, te_n in ((iA, nA, ~iA, ~nA), (~iA, ~nA, iA, nA)):
            r = eff_at(0.01, xg, np.where(tr_i)[0], np.where(tr_n)[0])
            e, x, _ = max(r)
            # evaluate chosen x on test half, threshold re-derived on test nulls
            te = eff_at(0.01, [x, 0], np.where(te_i)[0], np.where(te_n)[0])
            gains.append((te[0][0] - te[1][0], x))
    g = np.array([a for a, _ in gains]) * 100
    print(f' split-half (40 folds) gain of tuned snr floor at FAP1%: mean {g.mean():+.1f} pp, 5-95% [{np.percentile(g, 5):+.1f},{np.percentile(g, 95):+.1f}]; chosen x:',
          np.unique([x for _, x in gains], return_counts=True))

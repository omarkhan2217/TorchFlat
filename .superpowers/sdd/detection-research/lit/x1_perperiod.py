"""Period-dependent SDE thresholds (TPS-bootstrap / Bayes-factor-prior analogue) on X1 runs, 2-fold CV by TIC. Read-only."""
import sys, numpy as np
sys.path.insert(0, 'D:/TorchFlat/benchmarks')
import x1_detection as X
rows = [r for r in X._read_runs() if r['status'] == 'ok' and r['bin'].startswith('core')]
arms = (('umi', 'sde'), ('biweight', 'sde'))
sde_i, sde_n, match, meta, tic_n = X._tables(rows, arms)
inj = [r for r in rows if r['k'] < X.N_INJ]; nul = [r for r in rows if r['k'] == X.N_INJ]
edges = np.array([0.5, 1.0, 1.5, 3.0, 6.0, 1e9])
rng = np.random.default_rng(0)
for m in ('biweight', 'umi'):
    Pn = np.array([r['methods'][m]['period'] or 1.0 for r in nul]); Pi = np.array([r['methods'][m]['period'] or 1.0 for r in inj])
    bn, bi = np.digitize(Pn, edges) - 1, np.digitize(Pi, edges) - 1
    thr = X._threshold(sde_n[m], 0.01)
    base = np.mean((sde_i[m] >= thr) & match[m])
    print(f'{m}: global FAP1 thr {thr:.2f}  eff {base:.4f}  (n_inj {len(inj)}, n_null {len(nul)})')
    print('   null count per bin', np.bincount(bn, minlength=5), ' null SDE>=thr per bin', np.bincount(bn[sde_n[m] >= thr], minlength=5))
    res = {'equalFAP': [], 'greedy': []}
    tics = np.unique(np.concatenate([meta['tic'], tic_n]))
    for rep in range(20):
        a = set(rng.choice(tics, len(tics) // 2, replace=False))
        tr_n = np.array([t in a for t in tic_n]); tr_i = np.array([t in a for t in meta['tic']])
        for split in (0, 1):
            TN, TI = (tr_n, tr_i) if split == 0 else (~tr_n, ~tr_i)
            VN, VI = ~TN, ~TI
            # (1) equal FAP per period bin (bootstrap-veto style): each bin's own 1% quantile
            t_eq = np.array([X._threshold(sde_n[m][TN & (bn == b)], 0.01) if (TN & (bn == b)).sum() > 0 else 99 for b in range(5)])
            # (2) greedy allocation of the 1% null budget across bins to maximise training detections
            cand = []
            for b in range(5):
                s = np.sort(sde_n[m][TN & (bn == b)])[::-1]
                cand.append(np.concatenate([[99.0], s + 1e-9]))  # threshold options: allow j nulls in bin b
            budget = int(np.floor(0.01 * TN.sum())); j = np.zeros(5, int)
            def dets(b, jj):
                t = cand[b][min(jj, len(cand[b]) - 1)]
                return np.sum((sde_i[m] >= t) & match[m] & TI & (bi == b))
            for _ in range(budget):
                gains = [dets(b, j[b] + 1) - dets(b, j[b]) if j[b] + 1 < len(cand[b]) else -1 for b in range(5)]
                j[int(np.argmax(gains))] += 1
            t_gr = np.array([cand[b][j[b]] for b in range(5)])
            for name, t in (('equalFAP', t_eq), ('greedy', t_gr)):
                tt_n, tt_i = t[bn], t[bi]
                fap = np.mean(sde_n[m][VN] >= tt_n[VN]); eff = np.mean(((sde_i[m] >= tt_i) & match[m])[VI])
                effg = np.mean(((sde_i[m] >= thr) & match[m])[VI])
                res[name].append((fap, eff, eff - effg))
    for name, v in res.items():
        v = np.array(v)
        print(f'   {name:9s} held-out: null FAP {v[:,0].mean():.4f} (sd {v[:,0].std():.4f}), eff {v[:,1].mean():.4f}, gain vs global thr {100*v[:,2].mean():+.2f} pp (sd {100*v[:,2].std():.2f})')

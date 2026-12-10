"""Veto / alternative-statistic evaluation at null FAP 1 % (biweight arm).
Detection = matched & SDE >= s & rule_pass, s = smallest SDE with null FAP <= fap (floor 7: injection features exist
only for matched injections with SDE >= 7). Injections without features can only be detected if SDE>=s>=7 and matched,
which by construction all have features (except any regen errors, reported)."""
import json, sys, io, contextlib
import numpy as np
H = 'D:/TorchFlat/.superpowers/sdd/detection-research/nullanatomy/'
sys.path.insert(0, H); sys.path.insert(0, 'D:/TorchFlat/benchmarks')
import x1_detection as X
from a4_classify import classify

rows = [r for r in X._read_runs() if r['status'] == 'ok' and r['bin'].startswith('core')]
inj = [r for r in rows if r['k'] < 3]
Nf = {o['tic']: o for o in map(json.loads, open(H + 'null_feats.jsonl'))}
nul = [r for r in rows if r['k'] == 3]
If = {}
for o in map(json.loads, open(H + 'inj_feats.jsonl')):
    if 'err' not in o:
        If[(o['tic'], o['k'])] = o


def match(r):
    x, p = r['methods']['biweight'], r['inj']
    if x['period'] is None:
        return False
    dt = ((x['t0'] - p['t0'] + p['P'] / 2) % p['P']) - p['P'] / 2
    return abs(x['period'] - p['P']) / p['P'] < 0.01 and abs(dt) < p['t14_h'] / 48


def harm(t5):
    P = t5[0][0]; n = 0
    for p, _ in t5[1:]:
        r = p / P
        if any(abs(r / k - 1) < 0.01 for k in (2, 3, 4, 1 / 2, 1 / 3, 1 / 4, 3 / 2, 2 / 3)):
            n += 1
    return n


def fvec(b):
    t5 = b['top5']
    single = (b['n_ev_any'] <= 1) or (b['n_ev'] <= 2 and b['dom'] >= 0.7) or (b['n_ev'] >= 3 and b['dom'] >= 0.5) \
        or not np.isfinite(b['dom'])
    return dict(sde=b['sde'] or 0, snr=b['tls_snr'] or 0, mes_red=b.get('mes_red') or 0, mes_white=b['mes_white'],
                beta=b['beta'] if np.isfinite(b['beta']) else 9, redchi=b['redchi_box'], single=single,
                sinbox=b['sine_over_box'] if np.isfinite(b['sine_over_box']) else 9, dom=b['dom'],
                pr=t5[0][1] / t5[1][1] if len(t5) > 1 else 9, harm=harm(t5), P=b['P'],
                dump=b['dump_alias'] < 0.01, oe=b['oe_sig'] if np.isfinite(b['oe_sig']) else 0)


# arrays
match_i = np.array([match(r) for r in inj])
sde_i = np.array([r['methods']['biweight']['sde'] or 0 for r in inj])
snr_exp = np.array([r['inj']['snr_exp_realised'] for r in inj])
tic_i = np.array([r['tic'] for r in inj]); tic_n = np.array([r['tic'] for r in nul])
tm_i = np.array([r['tmag'] for r in inj]); tm_n = np.array([r['tmag'] for r in nul])
have = np.array([(r['tic'], r['k']) in If for r in inj])
need = match_i & (sde_i >= 7)
print('injections needing features', need.sum(), 'have', (need & have).sum())
FI = [fvec(If[(r['tic'], r['k'])]['biweight']) if h else None for r, h in zip(inj, have)]
FN = [fvec({**Nf[r['tic']]['biweight']}) if 'dom' in Nf[r['tic']]['biweight'] else None for r in nul]
keys = [k for k in FN[0]]
def col(F, k, fill=0):
    return np.array([f[k] if f is not None else fill for f in F], float)
CI = {k: col(FI, k) for k in keys}; CN = {k: col(FN, k) for k in keys}
sde_n = CN['sde']
REG = (snr_exp >= 3) & (snr_exp < 10)
COMPLETE = need & have   # detectable set restricted to rows with features


def evaluate(pass_i, pass_n, ii, nn, fap=0.01, score_i=None, score_n=None):
    """Threshold on score (default SDE) among nulls passing the rule; floor 7 on SDE."""
    si = sde_i if score_i is None else score_i
    sn = sde_n if score_n is None else score_n
    k = int(np.floor(fap * len(nn)))
    s_all = np.sort(np.where(pass_n[nn], sn[nn], -np.inf))[::-1]
    s = s_all[k] + 1e-9 if np.isfinite(s_all[k]) else -np.inf
    det = COMPLETE & pass_i & (si >= s) & (sde_i >= 7)
    return det[ii].mean(), det[ii][REG[ii]].mean(), s


RULES = {
    'baseline (SDE only)': lambda C: np.ones(len(C['sde']), bool),
    'TLS snr>=7': lambda C: C['snr'] >= 7,
    'mes_red>=7': lambda C: C['mes_red'] >= 7,
    'mes_red>=6': lambda C: C['mes_red'] >= 6,
    'not single-event': lambda C: C['single'] == 0,
    'redchi_box<5 (fold scatter)': lambda C: C['redchi'] < 5,
    'beta<2 (star red-noise)': lambda C: C['beta'] < 2,
    'not dump-alias period': lambda C: C['dump'] == 0,
    'peak ratio>=1.5': lambda C: C['pr'] >= 1.5,
    'harmonics>=1': lambda C: C['harm'] >= 1,
    'P>=1 d': lambda C: C['P'] >= 1,
    'snr>=7 & not single': lambda C: (C['snr'] >= 7) & (C['single'] == 0),
    'mes_red>=7 & not single': lambda C: (C['mes_red'] >= 7) & (C['single'] == 0),
    'mes_red>=7 & not single & pr>=1.3': lambda C: (C['mes_red'] >= 7) & (C['single'] == 0) & (C['pr'] >= 1.3),
    'snr>=7 & mes_red>=7 & not single': lambda C: (C['snr'] >= 7) & (C['mes_red'] >= 7) & (C['single'] == 0),
}

if __name__ == '__main__':
    all_i, all_n = np.arange(len(inj)), np.arange(len(nul))
    print(f'{"rule":40s} {"thrSDE":>7s} {"eff%":>6s} {"reg%":>6s}  | null FAP1% pass-rate among SDE>=9 nulls / matched inj SDE>=9')
    for name, fn in RULES.items():
        pi, pn = fn(CI), fn(CN)
        e, er, s = evaluate(pi, pn, all_i, all_n)
        print(f'{name:40s} {s:7.2f} {100 * e:6.1f} {100 * er:6.1f}  | {pn[sde_n >= 9].mean():.2f} / {pi[COMPLETE & (sde_i >= 9)].mean():.2f}')
    # score = mes_red (with SDE>=7 floor)
    for name, sc_i, sc_n in (('score=mes_red (SDE>=7)', CI['mes_red'], CN['mes_red']),
                             ('score=TLS snr (SDE>=7)', CI['snr'], CN['snr']),
                             ('score=mes_red, not single', np.where(CI['single'] == 0, CI['mes_red'], -1), np.where(CN['single'] == 0, CN['mes_red'], -1))):
        pn = sde_n >= 7
        e, er, s = evaluate(np.ones(len(inj), bool), pn, all_i, all_n, score_i=sc_i, score_n=sc_n)
        print(f'{name:40s} thr {s:6.2f} {100 * e:6.1f} {100 * er:6.1f}')
    # per-Tmag-bin thresholds (1% per bin)
    det = np.zeros(len(inj), bool)
    for lo in range(7, 15):
        bi = (tm_i >= lo) & (tm_i < lo + 1); bn = np.where((tm_n >= lo) & (tm_n < lo + 1))[0]
        k = int(np.floor(0.01 * len(bn))); s = np.sort(sde_n[bn])[::-1][k] + 1e-9
        det |= bi & match_i & (sde_i >= s)
    print(f'{"per-Tmag-bin SDE thresholds (in-sample)":40s} {"":7s} {100 * det.mean():6.1f} {100 * det[REG].mean():6.1f}')


RULES2 = {
    'sine/box<1': lambda C: C['sinbox'] < 1,
    'redchi<5 & not single': lambda C: (C['redchi'] < 5) & (C['single'] == 0),
    'redchi<5 & snr>=7': lambda C: (C['redchi'] < 5) & (C['snr'] >= 7),
    'redchi<5 & snr>=7 & not single': lambda C: (C['redchi'] < 5) & (C['snr'] >= 7) & (C['single'] == 0),
    'mes_red>=7 & sine/box<1': lambda C: (C['mes_red'] >= 7) & (C['sinbox'] < 1),
    'mes_red>=7 & sine/box<1 & not single': lambda C: (C['mes_red'] >= 7) & (C['sinbox'] < 1) & (C['single'] == 0),
    'snr>=7 & sine/box<1 & not single': lambda C: (C['snr'] >= 7) & (C['sinbox'] < 1) & (C['single'] == 0),
    'mes_red>=6 & redchi<5 & not single': lambda C: (C['mes_red'] >= 6) & (C['redchi'] < 5) & (C['single'] == 0),
    'beta<2 & snr>=7': lambda C: (C['beta'] < 2) & (C['snr'] >= 7),
}


def star_boot(fn, nboot=300, fap=0.01, seed=11):
    """Star-cluster bootstrap of (rule - baseline) efficiency, thresholds re-derived per resample."""
    rng = np.random.default_rng(seed)
    pi, pn = fn(CI), fn(CN)
    one_i, one_n = np.ones(len(inj), bool), np.ones(len(nul), bool)
    st_i, st_n = np.unique(tic_i), np.unique(tic_n)
    ix_i = {t: np.where(tic_i == t)[0] for t in st_i}; ix_n = {t: np.where(tic_n == t)[0] for t in st_n}
    out = []
    for _ in range(nboot):
        ii = np.concatenate([ix_i[t] for t in rng.choice(st_i, len(st_i))])
        nn = np.concatenate([ix_n[t] for t in rng.choice(st_n, len(st_n))])
        e1, r1, _ = evaluate(pi, pn, ii, nn, fap); e0, r0, _ = evaluate(one_i, one_n, ii, nn, fap)
        out.append((e1 - e0, r1 - r0))
    return np.array(out) * 100


def split_half(rule_dict, nrep=20, fap=0.01, seed=5):
    """Pick the best rule on half the stars, evaluate its gain over baseline on the other half."""
    rng = np.random.default_rng(seed)
    stars = np.unique(np.concatenate([tic_i, tic_n]))
    P = {k: (fn(CI), fn(CN)) for k, fn in rule_dict.items()}
    one_i, one_n = np.ones(len(inj), bool), np.ones(len(nul), bool)
    res = []
    for _ in range(nrep):
        A = set(rng.choice(stars, len(stars) // 2, replace=False))
        a_i = np.array([t in A for t in tic_i]); a_n = np.array([t in A for t in tic_n])
        for tr_i, tr_n, te_i, te_n in ((a_i, a_n, ~a_i, ~a_n), (~a_i, ~a_n, a_i, a_n)):
            tri, trn, tei, ten = (np.where(x)[0] for x in (tr_i, tr_n, te_i, te_n))
            best = max(P, key=lambda k: evaluate(*P[k], tri, trn, fap)[0])
            g = evaluate(*P[best], tei, ten, fap)[0] - evaluate(one_i, one_n, tei, ten, fap)[0]
            gr = evaluate(*P[best], tei, ten, fap)[1] - evaluate(one_i, one_n, tei, ten, fap)[1]
            res.append((g * 100, gr * 100, best))
    return res


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'full':
    all_i, all_n = np.arange(len(inj)), np.arange(len(nul))
    print('\n-- more rules')
    for name, fn in RULES2.items():
        pi, pn = fn(CI), fn(CN)
        e, er, s = evaluate(pi, pn, all_i, all_n)
        e5, er5, s5 = evaluate(pi, pn, all_i, all_n, fap=0.05)
        print(f'{name:40s} {s:7.2f} {100 * e:6.1f} {100 * er:6.1f}  | {pn[sde_n >= 9].mean():.2f} / {pi[COMPLETE & (sde_i >= 9)].mean():.2f}  | FAP5%: thr {s5:.2f} eff {100 * e5:.1f} reg {100 * er5:.1f}')
    e5, er5, s5 = evaluate(np.ones(len(inj), bool), np.ones(len(nul), bool), all_i, all_n, fap=0.05)
    print(f'baseline FAP5%: thr {s5:.2f} eff {100 * e5:.1f} reg {100 * er5:.1f}')
    print('\n-- star bootstrap (300) of gain vs baseline at FAP 1% [all, regime]:')
    for name in ('TLS snr>=7', 'redchi_box<5 (fold scatter)', 'snr>=7 & not single', 'mes_red>=7 & not single'):
        fn = {**RULES, **RULES2}[name]
        b = star_boot(fn)
        print(f'  {name:36s} all {b[:, 0].mean():+.1f} [{np.percentile(b[:, 0], 2.5):+.1f},{np.percentile(b[:, 0], 97.5):+.1f}]  '
              f'regime {b[:, 1].mean():+.1f} [{np.percentile(b[:, 1], 2.5):+.1f},{np.percentile(b[:, 1], 97.5):+.1f}]')
    for name in ('redchi<5 & snr>=7 & not single', 'mes_red>=7 & sine/box<1 & not single'):
        fn = RULES2[name]; b = star_boot(fn)
        print(f'  {name:36s} all {b[:, 0].mean():+.1f} [{np.percentile(b[:, 0], 2.5):+.1f},{np.percentile(b[:, 0], 97.5):+.1f}]  '
              f'regime {b[:, 1].mean():+.1f} [{np.percentile(b[:, 1], 2.5):+.1f},{np.percentile(b[:, 1], 97.5):+.1f}]')
    print('\n-- split-half selection among all rules (40 folds):')
    cand = {k: v for k, v in {**RULES, **RULES2}.items() if k not in ('P>=1 d',)}
    res = split_half(cand)
    g = np.array([a for a, _, _ in res]); gr = np.array([b for _, b, _ in res])
    from collections import Counter
    print(f'  gain all {g.mean():+.1f} pp [5-95%: {np.percentile(g, 5):+.1f},{np.percentile(g, 95):+.1f}], regime {gr.mean():+.1f} [{np.percentile(gr, 5):+.1f},{np.percentile(gr, 95):+.1f}]')
    print('  chosen:', Counter(c for _, _, c in res).most_common())

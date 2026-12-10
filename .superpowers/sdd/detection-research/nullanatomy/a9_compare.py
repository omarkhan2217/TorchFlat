"""Non-exclusive flag rates and feature AUCs: nulls (biweight top peak) vs matched injections, SDE-matched bands."""
import json, sys, numpy as np
H = 'D:/TorchFlat/.superpowers/sdd/detection-research/nullanatomy/'
sys.path.insert(0, H)
from a8_veto import FI, FN, CI, CN, inj, nul, match_i, sde_i, sde_n, COMPLETE, harm, If, Nf

tm_n = np.array([Nf[r['tic']]['tmag'] for r in nul])
cd_n = np.array([Nf[r['tic']]['cdpp1_0'] for r in nul])
pm_n = np.array([r['pmax'] for r in nul]); pm_i = np.array([r['pmax'] for r in inj])
tm_i = np.array([r['tmag'] for r in inj])


def extra(o):
    b = o['biweight']
    if 'dom' not in b:
        return None
    return dict(n_ev=b['n_ev'], edge=b['max_ev_edge'] < 0.5, dumpfrac=b['frac_dump_events'], f128=b['S_share_f128'],
                oe=b['oe_sig'] if np.isfinite(b['oe_sig']) else 0, Ppm=b['P'] / o['pmax'])


XN = [extra(Nf[r['tic']]) for r in nul]
XI = [extra(If[(r['tic'], r['k'])]) if (r['tic'], r['k']) in If else None for r in inj]
xk = ['n_ev', 'edge', 'dumpfrac', 'f128', 'oe', 'Ppm']
XNc = {k: np.array([x[k] if x else np.nan for x in XN], float) for k in xk}
XIc = {k: np.array([x[k] if x else np.nan for x in XI], float) for k in xk}

FLAGS = {
    'single-event dominated': lambda C, Xc: C['single'] == 1,
    '<=2 events with data': lambda C, Xc: Xc['n_ev'] <= 2,
    'P > 0.8 x baseline/2': lambda C, Xc: Xc['Ppm'] > 0.8,
    'strongest event <0.5 d from gap/edge': lambda C, Xc: Xc['edge'] == 1,
    '>=50% events within dur/2+0.05 d of dump': lambda C, Xc: Xc['dumpfrac'] >= 0.5,
    'P within 1% of 2.5*m/n (m,n<=6)': lambda C, Xc: C['dump'] == 1,
    'S share from flag-128 cadences >0.2': lambda C, Xc: Xc['f128'] > 0.2,
    'odd/even >=3 sigma': lambda C, Xc: Xc['oe'] >= 3,
    'sine(2 harm) dchi2 >= box dchi2': lambda C, Xc: C['sinbox'] >= 1,
    'beta (red noise at T14) >= 2': lambda C, Xc: C['beta'] >= 2,
    'fold reduced chi2 (box) >= 5': lambda C, Xc: C['redchi'] >= 5,
    'TLS snr < 7': lambda C, Xc: C['snr'] < 7,
    'red-noise MES < 7': lambda C, Xc: C['mes_red'] < 7,
    'P < 1 d (outside injection prior)': lambda C, Xc: C['P'] < 1,
    'TLS peak1/peak2 < 1.3': lambda C, Xc: C['pr'] < 1.3,
    'no harmonic among top-5 peaks': lambda C, Xc: C['harm'] == 0,
}


def auc(a, b):
    a = np.asarray(a); b = np.asarray(b)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    return float(np.mean(a[:, None] > b[None, :]) + 0.5 * np.mean(a[:, None] == b[None, :]))


if __name__ == '__main__':
    bands = [('nulls SDE>=9', (sde_n >= 9), None), ('nulls SDE>=14.95', (sde_n >= 14.95), None),
             ('inj matched SDE 9-14.95', None, COMPLETE & (sde_i >= 9) & (sde_i < 14.95)),
             ('inj matched SDE>=14.95 & <25', None, COMPLETE & (sde_i >= 14.95) & (sde_i < 25))]
    print('counts:', [(n, int((a if a is not None else b).sum())) for n, a, b in bands])
    print(f'{"flag":44s}' + ''.join(f'{n[:22]:>24s}' for n, _, _ in bands))
    for name, fn in FLAGS.items():
        fn_n, fn_i = fn(CN, XNc), fn(CI, XIc)
        vals = [(fn_n[a].mean() if a is not None else fn_i[b].mean()) for _, a, b in bands]
        print(f'{name:44s}' + ''.join(f'{100 * v:23.1f}%' for v in vals))
    print('\nAUC (injection > null) in SDE-matched band 9-14.95 and in >=14.95:')
    for k in ['snr', 'mes_red', 'mes_white', 'beta', 'redchi', 'sinbox', 'dom', 'pr', 'harm', 'P']:
        a1 = auc(CI[k][COMPLETE & (sde_i >= 9) & (sde_i < 14.95)], CN[k][(sde_n >= 9) & (sde_n < 14.95)])
        a2 = auc(CI[k][COMPLETE & (sde_i >= 14.95)], CN[k][sde_n >= 14.95])
        mi = np.median(CI[k][COMPLETE & (sde_i >= 9) & (sde_i < 14.95)]); mn = np.median(CN[k][(sde_n >= 9) & (sde_n < 14.95)])
        print(f'  {k:10s} AUC 9-15: {a1:.3f}  (inj med {mi:.2f}, null med {mn:.2f})   AUC >=15: {a2:.3f}')
    # SDE distribution of recovered injections near threshold
    s = sde_i[COMPLETE]
    print('\nmatched injection SDE percentiles (all, n=%d):' % len(s), np.round(np.percentile(s, [5, 10, 25, 50, 75]), 2))
    se = np.array([r['inj']['snr_exp_realised'] for r in inj])
    for lo, hi in ((5, 7), (7, 10), (10, 15)):
        m = COMPLETE & (se >= lo) & (se < hi)
        print(f'  snr_exp {lo}-{hi}: n matched&SDE>=7 {m.sum()}, SDE median {np.median(sde_i[m]):.1f}, frac SDE>=14.95 {np.mean(sde_i[m] >= 14.95):.2f}, '
              f'frac SDE>=9 {np.mean(sde_i[m] >= 9):.2f}; TLS snr median {np.median(CI["snr"][m]):.1f}, mes_red median {np.median(CI["mes_red"][m]):.1f}')

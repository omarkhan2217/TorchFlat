"""Literature vetting tests applied post-search to X1 top peaks (read-only on the repo; outputs to this scratch dir).

Tests (fixed a-priori thresholds from the cited papers, no tuning on X1):
  MS1/MS2/MS3  model-shift uniqueness (Coughlin 2017; Thompson+2018 ApJS 235 38, eq. A4-A8; DV thresholds 1/2/4)
  SINE         QLP sine-wave test (Kunimoto+2022 ApJS 259 33): sinusoid at P/2, P, 2P; reject if amp/sigma > 15
  CHI          transit significance consistency (Robnik+2026 MNRAS 547 stag419, eq. 13-16): chi2_N p < 0.01
  SES          max single-event / MES > 0.8 (Robovetter DR25 'Max SES to MES' threshold)
  GAP          Robnik+2026 spurious-transit test, gap part only: events < 20 h from a >= 20 h gap; flag if
               dropping them cuts SNR^2 by > 50 %
Run:  python vet_probe.py nulls      -> vet_nulls.jsonl (both arms, stored null detrends)
      python vet_probe.py inj N      -> vet_inj.jsonl   (biweight arm, N random matched injections, regenerated)
"""
import json, sys, os
import numpy as np
from scipy.special import erfcinv
from scipy.stats import chi2 as chi2d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, 'D:/TorchFlat/benchmarks')
import x1_detection as X  # noqa: E402

N_SEARCH = 7847  # searches in X1 core (4800 inj + 3047 nulls): N_TCEs in FA1


def mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def vet(t, f, P, t0, D):
    """t, f: 10-min binned detrended flux (median ~1). P, t0, D (days) from the TLS top peak."""
    out = {}
    x = 1.0 - f                                        # positive = dimming
    ph = ((t - t0) / P + 0.5) % 1.0 - 0.5              # phase, primary at 0
    q = D / P
    intr = np.abs(ph) < q / 2
    sw = mad(x[~intr]) if (~intr).sum() > 20 else np.nan
    # outlier removal before model-shift (Coughlin 2017 removes outliers first): drop brightening
    # spikes (flares) > 5 sigma only, which never touches transit dips
    ok = x > -5 * sw
    t, x, ph, intr = t[ok], x[ok], ph[ok], intr[ok]
    out['sigma_w'] = float(sw)
    # ---- model-shift: box of width D slid over phase
    step = q / 4
    centres = np.arange(-0.5, 0.5, step)
    dep, sig = [], []
    for c in centres:
        d = np.abs(((ph - c) + 0.5) % 1.0 - 0.5) < q / 2
        n = d.sum()
        if n < 2:
            dep.append(np.nan); sig.append(np.nan); continue
        dep.append(x[d].mean()); sig.append(x[d].mean() / (sw / np.sqrt(n)))
    dep, sig = np.array(dep), np.array(sig)
    dist = lambda c0: np.abs(((centres - c0) + 0.5) % 1.0 - 0.5)  # noqa: E731
    near_p = dist(0.0) < q / 2
    pri = np.nanmax(sig[near_p]) if near_p.any() else np.nan
    excl = dist(0.0) < 1.5 * q
    s2 = np.where(excl, np.nan, sig)
    if np.all(np.isnan(s2)):
        return None
    i_sec = int(np.nanargmax(s2)); sec = s2[i_sec]
    s3 = np.where(excl | (dist(centres[i_sec]) < 1.5 * q), np.nan, sig)
    ter = np.nanmax(s3) if not np.all(np.isnan(s3)) else np.nan
    pos = -np.nanmin(s2)
    # F_red: std of significances at independent (spacing >= q) phases outside pri/sec
    keep = ~(excl | (dist(centres[i_sec]) < 1.5 * q))
    idx = np.where(keep & np.isfinite(sig))[0][::4]
    fred = float(np.std(sig[idx])) if len(idx) > 5 else np.nan
    fred = max(fred, 1.0) if np.isfinite(fred) else 1.0
    FA1 = np.sqrt(2) * erfcinv(q / N_SEARCH)
    FA2 = np.sqrt(2) * erfcinv(q)
    out.update(pri=float(pri), sec=float(sec), ter=float(ter), pos=float(pos), fred=fred,
               MS1=float(FA1 - pri / fred), MS2=float(FA2 - (pri - ter)), MS3=float(FA2 - (pri - pos)))
    # ---- QLP sine test (linear LSQ at fixed period; amp significance with residual rms)
    best = 0.0
    for Pk in (P / 2, P, 2 * P):
        A = np.column_stack([np.sin(2 * np.pi * t / Pk), np.cos(2 * np.pi * t / Pk), np.ones_like(t)])
        coef, *_ = np.linalg.lstsq(A, x, rcond=None)
        res = x - A @ coef
        cov = np.linalg.inv(A.T @ A) * np.var(res, ddof=3)
        amp = np.hypot(coef[0], coef[1])
        s_amp = np.sqrt((coef[0] ** 2 * cov[0, 0] + coef[1] ** 2 * cov[1, 1] + 2 * coef[0] * coef[1] * cov[0, 1])) / max(amp, 1e-30)
        best = max(best, amp / s_amp)
    out['sine_sig'] = float(best)
    # ---- per-event SNRs (box of width D at each epoch), red-noise inflated sigma
    n_ep = np.round((t - t0) / P).astype(int)
    evs = []
    for e in np.unique(n_ep[intr]):
        m = intr & (n_ep == e)
        evs.append((e, m.sum(), x[m].mean(), t[m].mean()))
    exp_n = q * P / (X.TLS_BIN_MIN / 1440)
    evs = [ev for ev in evs if ev[1] >= 0.5 * exp_n]
    out['n_ev'] = len(evs)
    if len(evs) >= 2:
        n = np.array([ev[1] for ev in evs], float); d = np.array([ev[2] for ev in evs])
        sn = sw * fred / np.sqrt(n)
        w = 1 / sn                                        # template norm per event (unit-depth box)
        snr_n = d / sn
        snr = np.sum(w * snr_n) / np.sqrt(np.sum(w ** 2))
        e_snr = w * snr / np.sqrt(np.sum(w ** 2))
        stat = np.sum((snr_n - e_snr) ** 2)
        out.update(snr_box=float(snr), chi_stat=float(stat), chi_p=float(chi2d.sf(stat, len(evs))),
                   ses_mes=float(np.max(snr_n) / snr) if snr > 0 else np.nan)
        # gap-proximity spurious events (Robnik+2026 sec 5.2, gap part)
        dt = np.diff(t); gaps = np.where(dt >= 20 / 24)[0]
        edges = np.concatenate([t[gaps], t[gaps + 1], [t.min(), t.max()]])
        tc = np.array([ev[3] for ev in evs])
        spur = np.array([np.min(np.abs(edges - c)) < 20 / 24 for c in tc])
        if spur.any() and (~spur).sum() >= 1 and snr > 0:
            snr_k = np.sum((w * snr_n)[~spur]) / np.sqrt(np.sum(w[~spur] ** 2))
            out['gap_drop'] = float(1 - max(snr_k, 0) ** 2 / snr ** 2)
        else:
            out['gap_drop'] = 0.0 if not spur.any() else 1.0
    return out


def flags(v):
    if v is None:
        return {'ANY': False}
    fl = {'MS': (v['MS1'] > 1.0) or (v['MS2'] > 2.0) or (v['MS3'] > 4.0),
          'SINE': v['sine_sig'] > 15,
          'CHI': v.get('chi_p', 1.0) < 0.01,
          'SES': v.get('ses_mes', 0.0) > 0.8,
          'GAP': v.get('gap_drop', 0.0) > 0.5}
    fl['ANY'] = any(fl.values())
    return fl


def null_job(r):
    z = np.load(f"{X.OUT}/nulls/tic{r['tic']}.npz")
    t, seg = z['t'], z['seg'].astype(int)
    res = {'tic': r['tic'], 'k': r['k']}
    for m, key in (('biweight', 'bw_raw'), ('umi', 'umi_raw')):
        y = X.seg_renorm(z[key].astype(float), seg, np.ones(len(t), bool))
        tb, fb = X.bin_lc(t, y, seg)
        mm = r['methods'][m]
        v = vet(tb, fb, mm['period'], mm['t0'], mm['duration_d']) if mm['period'] else None
        res[m] = {'sde': mm['sde'], 'v': v, 'flags': flags(v)}
    return res


_STARS = None


def inj_job(r):
    global _STARS
    if _STARS is None:
        _STARS = {s['tic']: s for s in X.build_sample()}
    star = _STARS[r['tic']]
    t, f, valid, seg = X.load_lc(star['file'])
    rng = np.random.default_rng([X.SEED, star['tic'], r['k']])
    inj, model = X.make_injection(star, t, valid, rng)
    f = f * model
    bw = X.detrend_biweight(t, f, valid)
    common = valid & np.isfinite(bw)
    y = X.seg_renorm(bw, seg, common)
    tc, yc, sc = t[common], y[common], seg[common]
    diag = X.diagnostics(tc, yc, inj)
    tb, fb = X.bin_lc(tc, yc, sc)
    mm = r['methods']['biweight']
    v = vet(tb, fb, mm['period'], mm['t0'], mm['duration_d'])
    return {'tic': r['tic'], 'k': r['k'], 'sde': mm['sde'], 'snr_exp': inj['snr_exp_realised'],
            'repro_retention': diag.get('retention'), 'orig_retention': mm.get('retention'),
            'P_match': abs(inj['P'] - r['inj']['P']) < 1e-9, 'v': v, 'flags': flags(v)}


def main():
    from multiprocessing import Pool
    rows = [r for r in X._read_runs() if r['status'] == 'ok' and r['bin'].startswith('core')]
    mode = sys.argv[1]
    if mode == 'nulls':
        todo = [r for r in rows if r['k'] == X.N_INJ and max(r['methods']['biweight']['sde'] or 0, r['methods']['umi']['sde'] or 0) >= 6]
        fn, dest = null_job, 'vet_nulls.jsonl'
    else:
        n = int(sys.argv[2])
        sde_i, sde_n, match, meta, tic_n = X._tables(rows, (('umi', 'sde'), ('biweight', 'sde')))
        inj = [r for r in rows if r['k'] < X.N_INJ]
        elig = [r for r, mt, s in zip(inj, match['biweight'], sde_i['biweight']) if mt and s >= 6]
        rng = np.random.default_rng(7)
        todo = [elig[i] for i in rng.choice(len(elig), min(n, len(elig)), replace=False)]
        print('eligible matched inj with SDE>=6:', len(elig), 'of', len(inj), flush=True)
        fn, dest = inj_job, 'vet_inj.jsonl'
    print('jobs', len(todo), flush=True)
    with Pool(4) as p, open(os.path.join(HERE, dest), 'w') as fh:
        for i, res in enumerate(p.imap_unordered(fn, todo, chunksize=4)):
            fh.write(json.dumps(res) + '\n')
            if i % 100 == 0:
                print(i, flush=True); fh.flush()


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()

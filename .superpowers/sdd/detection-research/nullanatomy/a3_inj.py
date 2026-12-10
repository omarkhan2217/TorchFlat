"""Regenerate X1 injections (biweight arm only) and compute anatomy features at the TLS-found ephemeris
and at the true ephemeris. Mask: valid & finite(biweight) (UMI-finite mask not reproduced)."""
import sys, json, csv, time, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'D:/TorchFlat/benchmarks')
sys.path.insert(0, 'D:/TorchFlat/.superpowers/sdd/detection-research/nullanatomy')
import warnings; warnings.filterwarnings('ignore')
import x1_detection as X
import feat as F
from astropy.io import fits

R = 'D:/TorchFlat/benchmarks/results/x1_detection/'
HERE = 'D:/TorchFlat/.superpowers/sdd/detection-research/nullanatomy/'
files = {int(r['tic']): r for r in csv.DictReader(open(R + 'sample.csv'))}


def star_dict(r):
    return {'tic': int(r['tic']), 'radius': float(r['radius']), 'logg': float(r['logg']),
            'cdpp0_5': float(r['cdpp0_5']), 'cdpp1_0': float(r['cdpp1_0']), 'cdpp2_0': float(r['cdpp2_0']),
            'file': r['file']}


def one(r):
    try:
        tic, k = r['tic'], r['k']
        star = star_dict(files[tic])
        t, f, valid, seg = X.load_lc(star['file'])
        rng = np.random.default_rng([X.SEED, tic, k])
        inj, model = X.make_injection(star, t, valid, rng)
        if inj is None or abs(inj['P'] - r['inj']['P']) > 1e-9:
            return {'tic': tic, 'k': k, 'err': 'inj mismatch'}
        f = f * model
        bw = X.detrend_biweight(t, f, valid)
        mask = valid & np.isfinite(bw)
        y = X.seg_renorm(bw, seg, mask)
        with fits.open(star['file']) as h:
            q = np.array(h[1].data['QUALITY'], int)
        dumps = F.dump_times(t, q)
        f128 = t[(q & 128) > 0]
        g = r['methods']['biweight']
        out = {'tic': tic, 'k': k, 'tmag': r['tmag'], 'bin': r['bin'], 'snr_exp': r['inj']['snr_exp_realised'],
               'P_inj': r['inj']['P'], 'n_tr': r['inj']['n_tr'], 'depth_inj': r['inj']['depth'],
               'cdpp1_0': star['cdpp1_0'], 'pmax': r['pmax'],
               'biweight': {'sde': g['sde'], 'P': g['period'], 't0': g['t0'], 'dur': g['duration_d'],
                            'tls_snr': g['snr'], 'top5': g['top5'],
                            **F.features(t[mask], y[mask], seg[mask], g['period'], g['t0'], g['duration_d'], dumps, f128)}}
        return out
    except Exception as e:
        return {'tic': r['tic'], 'k': r['k'], 'err': repr(e)[:200]}


def match(r):
    x, p = r['methods']['biweight'], r['inj']
    if x['period'] is None:
        return False
    dt = ((x['t0'] - p['t0'] + p['P'] / 2) % p['P']) - p['P'] / 2
    return abs(x['period'] - p['P']) / p['P'] < 0.01 and abs(dt) < p['t14_h'] / 48


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    outp = HERE + sys.argv[2] if len(sys.argv) > 2 else HERE + 'inj_feats.jsonl'
    rows = [r for r in X._read_runs() if r['status'] == 'ok' and r['k'] < 3 and r['bin'].startswith('core')]
    rows = [r for r in rows if match(r) and (r['methods']['biweight']['sde'] or 0) >= 7]
    done = set()
    if os.path.exists(outp):
        done = {(o['tic'], o['k']) for o in map(json.loads, open(outp))}
    rows = [r for r in rows if (r['tic'], r['k']) not in done]
    rng = np.random.default_rng(1)
    rows = [rows[i] for i in rng.permutation(len(rows))]
    if n:
        rows = rows[:n]
    print('todo', len(rows), flush=True)
    t0 = time.time()
    with Pool(4) as p, open(outp, 'a') as fh:
        for i, o in enumerate(p.imap_unordered(one, rows, chunksize=4)):
            fh.write(json.dumps(o, default=float) + '\n'); fh.flush()
            if i % 100 == 0:
                print(i, time.time() - t0, flush=True)
    print('done', time.time() - t0, flush=True)

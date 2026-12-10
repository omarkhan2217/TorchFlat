"""Features of every core null's top biweight TLS peak (and UMI peak) on the saved null light curves."""
import sys, json, csv, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'D:/TorchFlat/benchmarks')
sys.path.insert(0, 'D:/TorchFlat/.superpowers/sdd/detection-research/nullanatomy')
import x1_detection as X
import feat as F
from astropy.io import fits

R = 'D:/TorchFlat/benchmarks/results/x1_detection/'
OUT = 'D:/TorchFlat/.superpowers/sdd/detection-research/nullanatomy/null_feats.jsonl'
files = {}
for fn in ('sample.csv',):
    for r in csv.DictReader(open(R + fn)):
        files[int(r['tic'])] = r


def one(r):
    tic = r['tic']
    z = np.load(R + f'nulls/tic{tic}.npz')
    t, seg = z['t'], z['seg'].astype(int)
    star = files[tic]
    with fits.open(star['file']) as h:
        d = h[1].data
        tq = np.array(d['TIME'], float); q = np.array(d['QUALITY'], int); cad = np.array(d['CADENCENO'], float)
    ft = np.isfinite(tq); tq = np.interp(cad, cad[ft], tq[ft])
    dumps = F.dump_times(tq, q)
    f128 = tq[(q & 128) > 0]
    out = {'tic': tic, 'tmag': r['tmag'], 'bin': r['bin'], 'role': r['role'],
           'cdpp1_0': float(star['cdpp1_0']), 'cdpp2_0': float(star['cdpp2_0']), 'teff': float(star['teff']),
           'radius': float(star['radius']), 'pmax': r['pmax']}
    for m, key in (('biweight', 'bw_raw'), ('umi', 'umi_raw')):
        x = z[key].astype(np.float64)
        mask = np.isfinite(x)
        y = X.seg_renorm(x, seg, mask)
        g = r['methods'][m]
        o = {'sde': g['sde'], 'P': g['period'], 't0': g['t0'], 'dur': g['duration_d'], 'tls_snr': g['snr'],
             'tls_depth': 1 - g['depth'] if g['depth'] else None, 'top5': g['top5']}
        if g['period']:
            o.update(F.features(t[mask], y[mask], seg[mask], g['period'], g['t0'], g['duration_d'], dumps, f128))
        out[m] = o
    return out


if __name__ == '__main__':
    rows = [r for r in X._read_runs() if r['status'] == 'ok' and r['k'] == 3 and r['bin'].startswith('core')]
    t0 = time.time()
    with Pool(4) as p:
        res = p.map(one, rows, chunksize=16)
    with open(OUT, 'w') as fh:
        for o in res:
            fh.write(json.dumps(o, default=float) + '\n')
    print(len(res), 'done in', time.time() - t0)

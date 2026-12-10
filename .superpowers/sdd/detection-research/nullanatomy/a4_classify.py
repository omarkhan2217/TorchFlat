import json, sys, numpy as np
from collections import Counter
H = 'D:/TorchFlat/.superpowers/sdd/detection-research/nullanatomy/'
N = [json.loads(l) for l in open(H + 'null_feats.jsonl')]


def classify(o, m='biweight'):
    b = o[m]
    if not b.get('P') or 'dom' not in b:
        return 'none'
    ne, dom = b['n_ev'], b['dom']
    single = (b['n_ev_any'] <= 1) or (ne <= 2 and dom >= 0.7) or (ne >= 3 and dom >= 0.5) or not np.isfinite(dom)
    if single:
        if b['max_ev_edge'] < 0.5:
            return 'single:edge'
        if b['max_ev_f128'] > 0.2:
            return 'single:flag128'
        if b['max_ev_dump'] < 0.3:
            return 'single:dump'
        return 'single:other'
    var = (b['beta'] >= 2) or (b['redchi_box'] >= 5)
    if var:
        return 'variability:sinusoidal' if b['sine_over_box'] >= 1 else 'variability:rednoise'
    if (b.get('mes_red') or 0) < 7:
        return 'lowSN:dumpalias' if b['dump_alias'] < 0.01 else 'lowSN:other'
    if b['oe_sig'] >= 3:
        return 'periodic:oddeven'
    return 'periodic:transitlike'


if __name__ == '__main__':
    m = sys.argv[1] if len(sys.argv) > 1 else 'biweight'
    thr = 14.95 if m == 'biweight' else 14.65
    for lo, hi in ((7, 9), (9, 1e9), (thr, 1e9)):
        sel = [o for o in N if lo <= (o[m]['sde'] or 0) < hi]
        c = Counter(classify(o, m) for o in sel)
        top = Counter(k.split(':')[0] for k in c.elements())
        print(f'{m} SDE [{lo},{hi}) n={len(sel)}')
        for k, v in sorted(c.items(), key=lambda x: -x[1]):
            print(f'   {k:26s} {v:4d} {100 * v / len(sel):5.1f}%')
        print('   top-level:', {k: f'{v} ({100 * v / len(sel):.0f}%)' for k, v in top.items()})

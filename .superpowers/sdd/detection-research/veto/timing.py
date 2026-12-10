import sys, time, json
sys.path.insert(0, 'D:/TorchFlat/benchmarks')
import numpy as np
import x1_detection as X
import torch; torch.set_num_threads(1)
sample = {r['tic']: r for r in X.build_sample()}
rows = [r for r in X._read_runs() if r['status']=='ok' and r['bin'].startswith('core') and r['k']<3][:2]
for r in rows:
    star = sample[r['tic']]
    t0=time.perf_counter()
    t,f,valid,seg = X.load_lc(star['file']); t1=time.perf_counter()
    inj, model = X.make_injection(star, t, valid, np.random.default_rng([X.SEED, star['tic'], r['k']])); t2=time.perf_counter()
    f = f*model
    umi = X.detrend_umi(t,f,valid,seg); t3=time.perf_counter()
    bw = X.detrend_biweight(t,f,valid); t4=time.perf_counter()
    common = valid & np.isfinite(umi) & np.isfinite(bw)
    for m,x in (('umi',umi),('biweight',bw)):
        y = X.seg_renorm(x, seg, common)
        d = X.diagnostics(t[common], y[common], inj)
        print(m, d['sigma_1'], r['methods'][m]['sigma_1'], d['retention'], r['methods'][m]['retention'])
    print('P', inj['P'], r['inj']['P'], 'times load %.2f inj %.2f umi %.2f bw %.2f'%(t1-t0,t2-t1,t3-t2,t4-t3))

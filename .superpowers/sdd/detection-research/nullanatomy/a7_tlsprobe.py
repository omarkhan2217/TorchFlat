import sys, numpy as np, io, contextlib, json
sys.path.insert(0,'D:/TorchFlat/benchmarks'); import x1_detection as X
from transitleastsquares import transitleastsquares
R='D:/TorchFlat/benchmarks/results/x1_detection/'
for tic in map(int, sys.argv[1:]):
    z=np.load(R+f'nulls/tic{tic}.npz'); t=z['t']; seg=z['seg'].astype(int); x=z['bw_raw'].astype(float)
    m=np.isfinite(x); y=X.seg_renorm(x,seg,m)
    tb,fb=X.bin_lc(t[m],y[m],seg[m])
    with contextlib.redirect_stdout(io.StringIO()):
        r=transitleastsquares(tb,fb).power(period_min=0.5,period_max=(t[m].max()-t[m].min())/2,use_threads=1,show_progress_bar=False,verbose=False)
    SR=np.asarray(r.SR); pr=np.asarray(r.power); P=np.asarray(r.periods); raw=np.asarray(r.power_raw)
    i=np.argmax(pr)
    print(tic,'SDE',round(r.SDE,2),'SDE_raw',round(r.SDE_raw,2),'P',round(r.period,4),'snr',round(r.snr,2),'depth',1-r.depth,'dur_h',r.duration*24,'n_tr',r.transit_count,'distinct',r.distinct_transit_count)
    print('  SR: min %.5f mean %.5f std %.6f ; chi2min %.1f chi2red %.3f N %d'%(SR.min(),SR.mean(),SR.std(),r.chi2_min,r.chi2red_min,len(tb)))
    # chi2 improvement at peak vs spread
    chi2=np.asarray(r.chi2); print('  chi2 median %.1f, peak %.1f, 1-99 pct range %.1f..%.1f; delta peak vs median %.1f; std %.2f'%(np.median(chi2),chi2.min(),*np.percentile(chi2,[1,99]),np.median(chi2)-chi2.min(),chi2.std()))
    print('  per-transit snr', np.round(np.asarray(r.snr_per_transit),2), 'depths', np.round(1-np.asarray(r.transit_depths),5))
    print('  std(fb) %.6g, mad*1.48 %.6g'%(np.std(fb),1.4826*np.median(np.abs(fb-np.median(fb)))))

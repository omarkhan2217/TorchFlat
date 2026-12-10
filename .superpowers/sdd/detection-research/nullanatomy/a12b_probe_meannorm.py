import sys, numpy as np, io, contextlib
sys.path.insert(0,'D:/TorchFlat/benchmarks'); import x1_detection as X
from transitleastsquares import transitleastsquares
R='D:/TorchFlat/benchmarks/results/x1_detection/'
tic=int(sys.argv[1]); tdm=float(sys.argv[2])
z=np.load(R+f'nulls/tic{tic}.npz'); t=z['t']; seg=z['seg'].astype(int); x=z['bw_raw'].astype(float)
m=np.isfinite(x); y=X.seg_renorm(x,seg,m); tb,fb=X.bin_lc(t[m],y[m],seg[m]); fb=fb/fb.mean() if len(sys.argv)>3 else fb
with contextlib.redirect_stdout(io.StringIO()):
    r=transitleastsquares(tb,fb).power(period_min=0.5,period_max=(t[m].max()-t[m].min())/2,use_threads=1,show_progress_bar=False,verbose=False,transit_depth_min=tdm)
chi2=np.asarray(r.chi2); N=len(tb)
print(tic,'transit_depth_min',tdm,'SDE %.2f P %.4f snr %.2f'%(r.SDE,r.period,r.snr),'frac periods chi2==N: %.3f'%np.mean(np.abs(chi2-N)<1e-6),'mean(fb)-1 = %.2e median(fb)-1 = %.2e'%(fb.mean()-1,np.median(fb)-1),'dchi2 peak %.2f std %.3f'%(N-chi2.min(),chi2.std()))

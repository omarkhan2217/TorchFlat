import sys, numpy as np, io, contextlib, json, csv
sys.path.insert(0,'D:/TorchFlat/benchmarks'); import x1_detection as X
from transitleastsquares import transitleastsquares
H='D:/TorchFlat/.superpowers/sdd/detection-research/nullanatomy/'; sys.path.insert(0,H)
from a3_inj import star_dict, files
tic,k=int(sys.argv[1]),int(sys.argv[2])
r=[r for r in X._read_runs() if r['tic']==tic and r['k']==k][0]
star=star_dict(files[tic]); t,f,valid,seg=X.load_lc(star['file'])
inj,model=X.make_injection(star,t,valid,np.random.default_rng([X.SEED,tic,k])); f=f*model
bw=X.detrend_biweight(t,f,valid); m=valid&np.isfinite(bw); y=X.seg_renorm(bw,seg,m)
tb,fb=X.bin_lc(t[m],y[m],seg[m])
for lab,ff in (('median-norm',fb),('mean-norm',fb/fb.mean())):
    with contextlib.redirect_stdout(io.StringIO()):
        rr=transitleastsquares(tb,ff).power(period_min=0.5,period_max=r['pmax'],use_threads=1,show_progress_bar=False,verbose=False)
    chi2=np.asarray(rr.chi2)
    print(tic,k,'Tmag %.1f'%r['tmag'],lab,'stored SDE %.2f'%r['methods']['biweight']['sde'],'SDE %.2f P %.4f (inj %.4f) snr %.2f frac chi2==N %.3f'%(rr.SDE,rr.period,inj['P'],rr.snr,np.mean(np.abs(chi2-len(tb))<1e-6)),flush=True)

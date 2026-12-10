"""Proxy for TLS depth-gate starvation: mean of the 10-min binned, median-normalised flux minus 1 (ppm),
relative to the TLS 10 ppm transit_depth_min gate, per null; association with high SDE at low S/N."""
import sys, json, numpy as np
sys.path.insert(0,'D:/TorchFlat/benchmarks'); import x1_detection as X
H='D:/TorchFlat/.superpowers/sdd/detection-research/nullanatomy/'; sys.path.insert(0,H)
from a4_classify import classify
R='D:/TorchFlat/benchmarks/results/x1_detection/'
N=[json.loads(l) for l in open(H+'null_feats.jsonl')]
out=[]
for o in N:
    z=np.load(R+f"nulls/tic{o['tic']}.npz"); t=z['t']; seg=z['seg'].astype(int); x=z['bw_raw'].astype(float)
    m=np.isfinite(x); y=X.seg_renorm(x,seg,m); tb,fb=X.bin_lc(t[m],y[m],seg[m])
    out.append((o['biweight']['sde'] or 0, o['biweight'].get('tls_snr') or 0, (fb.mean()-1)*1e6, np.std(fb)*1e6, o['tmag'], classify(o)))
a=np.array([x[:5] for x in out],float); cls=np.array([x[5] for x in out])
sde,snr,off,sd,tm=a.T
print('mean-1 (ppm) overall median %.1f [10-90: %.1f, %.1f]'%(np.median(off),*np.percentile(off,[10,90])))
for name,s in [('lowSN SDE>=9',(sde>=9)&np.char.startswith(cls,'lowSN')),('other SDE>=9',(sde>=9)&~np.char.startswith(cls,'lowSN')),('SDE<7',sde<7)]:
    print('%-14s n=%3d  mean-1 median %.1f ppm; (mean-1+10ppm)/std10min median %.3f; std10min median %.0f ppm; Tmag median %.1f'%(name,s.sum(),np.median(off[s]),np.median((off[s]+10)/sd[s]),np.median(sd[s]),np.median(tm[s])))
# SDE/snr ratio vs gate-starvation proxy
g=(off+10)/sd
from scipy.stats import spearmanr
w=snr>0
print('spearman(SDE/TLSsnr, gate proxy) all nulls:', spearmanr(sde[w]/snr[w], g[w]))
for q in (0.02,0.05,0.1):
    s=g>q
    print('gate proxy >%.2f: n=%d, frac SDE>=9 %.3f vs %.3f otherwise'%(q,s.sum(),np.mean(sde[s]>=9),np.mean(sde[~s]>=9)))

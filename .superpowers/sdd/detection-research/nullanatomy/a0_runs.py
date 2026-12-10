import sys, json, numpy as np
sys.path.insert(0,'D:/TorchFlat/benchmarks')
import x1_detection as X
rows=[r for r in X._read_runs() if r['status']=='ok']
core=[r for r in rows if r['bin'].startswith('core')]
nul=[r for r in core if r['k']==3]; inj=[r for r in core if r['k']<3]
print(len(core),len(nul),len(inj))
bw=np.array([r['methods']['biweight']['sde'] or 0 for r in nul])
print('null bw sde>=7',np.sum(bw>=7),'>=9',np.sum(bw>=9),'>=14.95',np.sum(bw>=14.95))
thr=X._threshold if hasattr(X,'_threshold') else None
print('thr1%',X._threshold(bw,0.01),'thr5%',X._threshold(bw,0.05))
# roles
from collections import Counter
print(Counter(r['role'] for r in nul))
# injections matched
def match(r,m='biweight'):
    x,p=r['methods'][m],r['inj']
    if x['period'] is None: return False
    pm=abs(x['period']-p['P'])/p['P']<0.01
    dt=((x['t0']-p['t0']+p['P']/2)%p['P'])-p['P']/2
    return pm and abs(dt)<p['t14_h']/48
mi=np.array([match(r) for r in inj]); si=np.array([r['methods']['biweight']['sde'] or 0 for r in inj])
print('inj matched',mi.sum(),'matched&sde>=9',(mi&(si>=9)).sum(),'matched&9<=sde<20',(mi&(si>=9)&(si<20)).sum(),'matched & sde>=14.95',(mi&(si>=14.95)).sum())
print('unmatched sde>=9', (~mi&(si>=9)).sum(), 'unmatched sde>=14.95',(~mi&(si>=14.95)).sum())
# TLS snr, peak ratio features
def feats(r):
    x=r['methods']['biweight']; t5=x['top5']
    pr= t5[0][1]/t5[1][1] if len(t5)>1 else np.nan
    return x['sde'] or 0, x['snr'] or 0, x['period'], x['duration_d'], pr, (1-x['depth']) if x['depth'] else np.nan, r['pmax'], x.get('sigma_1')
for name,sel in [('null>=9',[r for r in nul if (r['methods']['biweight']['sde'] or 0)>=9]),
                 ('null>=14.95',[r for r in nul if (r['methods']['biweight']['sde'] or 0)>=14.95]),
                 ('inj matched 9-20',[r for r,m,s in zip(inj,mi,si) if m and 9<=s<20]),
                 ('inj matched 14.95-25',[r for r,m,s in zip(inj,mi,si) if m and 14.95<=s<25])]:
    F=np.array([feats(r) for r in sel],float)
    print(name,len(sel),'SDE med %.1f'%np.median(F[:,0]),'TLSsnr med %.1f [%.1f,%.1f]'%(np.median(F[:,1]),*np.percentile(F[:,1],[10,90])),
          'P med %.2f'%np.median(F[:,2]),'P/pmax>0.8 frac %.2f'%np.mean(F[:,2]/F[:,6]>0.8),'dur_h med %.2f'%(24*np.median(F[:,3])),
          'peak1/peak2 med %.2f'%np.nanmedian(F[:,4]))

import json, numpy as np
rows=[json.loads(l) for l in open('D:/TorchFlat/benchmarks/results/x1_detection/runs.jsonl')]
rows=[r for r in rows if r.get('status')=='ok']
nul=[r for r in rows if r['k']==3]; inj=[r for r in rows if r['k']<3]
m='biweight'
s=np.array([r['methods'][m]['sde'] or 0 for r in nul]); P=np.array([r['methods'][m]['period'] or np.nan for r in nul])
for lo,hi in [(0.5,1.5),(1.5,3),(3,6),(6,14)]:
    sel=(P>=lo)&(P<hi)
    print(f'null top P in [{lo},{hi}): n={sel.sum()}, frac of all nulls={sel.mean():.3f}; SDE>=9: {int((s[sel]>=9).sum())}, SDE>=15: {int((s[sel]>=15).sum())}')
Pi=np.array([r['inj']['P'] for r in inj]); print('inj P quantiles', np.round(np.quantile(Pi,[0,.1,.25,.5,.75,1]),2), 'frac P<1.5', round(float((Pi<1.5).mean()),3))
# per-star null SDE vs tmag
tm=np.array([r['tmag'] for r in nul])
for lo,hi in [(7,10),(10,12),(12,13.5),(13.5,15.1)]:
    sel=(tm>=lo)&(tm<hi); print(f'tmag [{lo},{hi}) n={sel.sum()} null frac SDE>=9 {np.mean(s[sel]>=9):.3f} >=15 {np.mean(s[sel]>=15):.3f}')
# null top-peak duration and depth/snr
dur=np.array([r['methods'][m]['duration_d'] or np.nan for r in nul]); snr=np.array([r['methods'][m]['snr'] or 0 for r in nul])
h=s>=9
print('high nulls duration_d q25,50,75', np.round(np.nanquantile(dur[h],[.25,.5,.75]),3), ' snr q25,50,75', np.round(np.quantile(snr[h],[.25,.5,.75]),1))
# ratio of 2nd-highest to top power in nulls vs detected injections (peak uniqueness)
def ratio(r):
    tp=r['methods'][m]['top5'] or []
    return tp[1][1]/tp[0][1] if len(tp)>1 and tp[0][1]>0 else np.nan
rn=np.array([ratio(r) for r in nul])
det=[r for r in inj if r['methods'][m]['period'] and abs(r['methods'][m]['period']/r['inj']['P']-1)<0.01 and (r['methods'][m]['sde'] or 0)>=9]
ri=np.array([ratio(r) for r in det])
print('2nd/1st peak power ratio: high nulls q50', np.nanmedian(rn[h]).round(3), ' detected inj (SDE>=9) q50', np.nanmedian(ri).round(3))
# harmonic structure: is 2nd peak at P/2 or 2P of top (sinusoid/EB signature)?
def harm(r):
    tp=r['methods'][m]['top5'] or []
    if len(tp)<2: return False
    p0=tp[0][0]
    return any(min(abs(p/p0-k) for k in (0.5,2,1/3,3))<0.01 for p,_ in tp[1:3])
print('frac with a P/2,2P,P/3,3P alias among peaks 2-3: high nulls', np.mean([harm(r) for r,hh in zip(nul,h) if hh]).round(3), ' detected inj', np.mean([harm(r) for r in det]).round(3))

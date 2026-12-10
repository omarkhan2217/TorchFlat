"""Read-only peek at X1 runs.jsonl to size literature-motivated options (lit agent)."""
import json, numpy as np, collections
rows=[json.loads(l) for l in open('D:/TorchFlat/benchmarks/results/x1_detection/runs.jsonl')]
rows=[r for r in rows if r.get('status')=='ok']
nul=[r for r in rows if r['k']==3]; inj=[r for r in rows if r['k']<3]
print('ok rows',len(rows),'nulls',len(nul),'inj',len(inj))
for m in ('biweight','umi'):
    s=np.array([r['methods'][m]['sde'] or 0 for r in nul])
    print(m,'null SDE q50,q90,q95,q99:',np.round(np.quantile(s,[.5,.9,.95,.99]),2),' frac>=7,9,15:',[round(float((s>=x).mean()),4) for x in (7,9,15)])
    P=np.array([r['methods'][m]['period'] or np.nan for r in nul]); pm=np.array([r['pmax'] for r in nul])
    hi=s>=9
    print('  null SDE>=9 n=',hi.sum(),' top-period frac P<0.6d:',round(float((P[hi]<0.6).mean()),3),' P>0.9*pmax:',round(float((P[hi]>0.9*pm[hi]).mean()),3))
    # clustering of null periods across stars (ensemble-period coincidences)
    lp=np.log(P[hi]); lp=lp[np.isfinite(lp)]
    near=[int((np.abs(lp-x)<0.005).sum()-1) for x in lp]  # other high nulls within 0.5% in period
    print('  high nulls sharing period (+-0.5%) with >=3 other high nulls:',round(float(np.mean(np.array(near)>=3)),3))
    hist=collections.Counter(np.round(P[hi],1)); print('  most common top periods (0.1d bins):',hist.most_common(8))
    # snr vs sde for nulls
    snr=np.array([r['methods'][m]['snr'] or 0 for r in nul]); print('  null TLS snr q50,q99:',np.round(np.quantile(snr,[.5,.99]),2))
    # injections: injected period found in top1 vs top5 (1% tolerance, no epoch check)
    t1=t5=0; n=0; t5only_sde=[]
    for r in inj:
        Pi=r['inj']['P']; tp=r['methods'][m]['top5'] or []
        ok=[abs(p/Pi-1)<0.01 for p,_ in tp]
        n+=1
        if ok and ok[0]: t1+=1
        elif any(ok): t5+=1; t5only_sde.append([pw for (p,pw),o in zip(tp,ok) if o][0])
    print(f'  inj: P in top1 {t1/n:.3f}; in top2-5 only {t5/n:.3f}; SDE of those peaks q50={np.median(t5only_sde) if t5only_sde else 0:.2f}, frac>=9 {np.mean(np.array(t5only_sde)>=9) if t5only_sde else 0:.3f}')

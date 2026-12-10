import sys, numpy as np, io, contextlib
sys.path.insert(0,'D:/TorchFlat/benchmarks'); import x1_detection as X
with contextlib.redirect_stdout(io.StringIO()):
    from a5_snrrule import inj, nul, match
def harm(t5):
    P=t5[0][0]; n=0
    for p,_ in t5[1:]:
        r=p/P
        for k in (2,3,4,1/2,1/3,1/4,3/2,2/3):
            if abs(r/k-1)<0.01: n+=1; break
    return n
def fe(r,m='biweight'):
    x=r['methods'][m]; t5=x['top5']
    return dict(sde=x['sde'] or 0, snr=x['snr'] or 0, pr=t5[0][1]/t5[1][1] if len(t5)>1 else 9, harm=harm(t5) if t5 else 0,
                P=x['period'] or 0, dur_h=24*(x['duration_d'] or 0), Ppm=(x['period'] or 0)/r['pmax'], sde_over_snr=(x['sde'] or 0)/max(x['snr'] or 0.1,0.1))
def auc(a,b):
    a=np.asarray(a); b=np.asarray(b)
    return np.mean(a[:,None]>b[None,:])+0.5*np.mean(a[:,None]==b[None,:])
I=[fe(r) for r in inj if match(r,'biweight') and 9<=(r['methods']['biweight']['sde'] or 0)<20]
Nn=[fe(r) for r in nul if (r['methods']['biweight']['sde'] or 0)>=9]
print('n inj matched SDE 9-20:',len(I),' n nulls SDE>=9:',len(Nn))
for k in I[0]:
    a=[d[k] for d in I]; b=[d[k] for d in Nn]
    print('%-12s inj med %.2f [%.2f,%.2f]  null med %.2f [%.2f,%.2f]  AUC(inj>null) %.3f'%(k,np.median(a),*np.percentile(a,[10,90]),np.median(b),*np.percentile(b,[10,90]),auc(a,b)))

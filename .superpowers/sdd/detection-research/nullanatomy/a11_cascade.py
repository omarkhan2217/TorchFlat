"""Cascade: a vetoed null falls to its next top-5 TLS peak; t0/duration found by a box scan at that period;
the same rule is applied to that peak. Stat = power of first passing peak (0 if none)."""
import sys, numpy as np, csv
H='D:/TorchFlat/.superpowers/sdd/detection-research/nullanatomy/'; sys.path.insert(0,H)
from a8_veto import *
import feat as Fm
from astropy.io import fits
R='D:/TorchFlat/benchmarks/results/x1_detection/'
files={int(r['tic']):r for r in csv.DictReader(open(R+'sample.csv'))}
DURS=np.array([0.5,0.75,1,1.5,2,3,4,6])/24

def boxscan(t,y,P):
    s1=Fm.mad(y); best=(-1,None,None)
    for d in DURS:
        if d>0.15*P: continue
        step=d/4; t0s=t.min()+np.arange(0,P,step)
        ph=(t-t.min())%P
        nb=int(np.ceil(P/step)); b=np.floor(ph/step).astype(int)%nb
        c=np.bincount(b,minlength=nb); sm=np.bincount(b,1-y,minlength=nb)
        w=int(round(d/step))
        cc=sum(np.roll(c,-j) for j in range(w)); ss=sum(np.roll(sm,-j) for j in range(w))
        snr=np.where(cc>0,ss/np.sqrt(np.maximum(cc,1))/s1,-9)
        i=int(np.argmax(snr))
        if snr[i]>best[0]: best=(snr[i],t.min()+(i+w/2)*step,d)
    return best

def rulepass(name,b,t5):
    C={k:np.array([v]) for k,v in fvec({**b,'top5':t5,'tls_snr':b.get('tls_snr',0),'sde':b.get('sde',0)}).items()}
    return bool({**RULES,**RULES2}[name](C)[0])

cache={}
def lc(tic):
    if tic not in cache:
        z=np.load(R+f'nulls/tic{tic}.npz'); t=z['t']; seg=z['seg'].astype(int); x=z['bw_raw'].astype(float)
        m=np.isfinite(x); y=X.seg_renorm(x,seg,m)
        with fits.open(files[tic]['file']) as h:
            d=h[1].data; tq=np.array(d['TIME'],float); q=np.array(d['QUALITY'],int); cad=np.array(d['CADENCENO'],float)
        ft=np.isfinite(tq); tq=np.interp(cad,cad[ft],tq[ft])
        cache[tic]=(t[m],y[m],seg[m],Fm.dump_times(tq,q),tq[(q&128)>0])
    return cache[tic]

all_i, all_n = np.arange(len(inj)), np.arange(len(nul))
for name in ('mes_red>=7 & not single','redchi_box<5 (fold scatter)','redchi<5 & not single','mes_red>=6 & redchi<5 & not single','mes_red>=7 & sine/box<1 & not single'):
    fn={**RULES,**RULES2}[name]; pi,pn=fn(CI),fn(CN)
    stat=np.where(pn,sde_n,0.0); ncheck=0; nrescue=0
    for j,r in enumerate(nul):
        if pn[j]: continue
        t5=r['methods']['biweight']['top5']
        for P,pw in t5[1:]:
            if pw<7: break
            ncheck+=1
            t,y,seg,dumps,f128=lc(r['tic'])
            snr,t0,d=boxscan(t,y,P)
            if t0 is None: continue
            b=Fm.features(t,y,seg,P,t0,d,dumps,f128); b.update(P=P,t0=t0,dur=d,sde=pw,tls_snr=snr/1.12)  # TLS snr approx (median mes/snr=1.12 on injections)
            if rulepass(name,b,[[P,pw]]+[x for x in t5 if x[0]!=P]):
                stat[j]=pw; nrescue+=1; break
    k=int(np.floor(0.01*len(nul))); s=np.sort(stat)[::-1][k]+1e-9
    det=COMPLETE&pi&(sde_i>=max(s,7))
    e,er,s0=evaluate(pi,pn,all_i,all_n)
    print(f'{name:40s} top-peak-only thr {s0:5.2f} eff {100*e:5.1f} reg {100*er:5.1f} | cascade thr {s:5.2f} eff {100*det.mean():5.1f} reg {100*det[REG].mean():5.1f}  (peaks checked {ncheck}, nulls with a passing lower peak {nrescue})',flush=True)

"""Worst-case FAP: a vetoed null falls back to its best remaining top-5 peak, assumed NOT vetoed."""
import sys, numpy as np
H='D:/TorchFlat/.superpowers/sdd/detection-research/nullanatomy/'; sys.path.insert(0,H)
from a8_veto import *
t5n=[r['methods']['biweight']['top5'] for r in nul]
second=np.array([max([p for _,p in t[1:]],default=0) for t in t5n])
all_i, all_n = np.arange(len(inj)), np.arange(len(nul))
for name in ('baseline (SDE only)','TLS snr>=7','mes_red>=7 & not single','redchi_box<5 (fold scatter)','redchi<5 & not single','mes_red>=6 & redchi<5 & not single','redchi<5 & snr>=7 & not single','mes_red>=7 & sine/box<1 & not single'):
    fn={**RULES,**RULES2}[name]; pi,pn=fn(CI),fn(CN)
    stat_n=np.where(pn, sde_n, second)
    k=int(np.floor(0.01*len(nul))); s=np.sort(stat_n)[::-1][k]+1e-9
    det=COMPLETE&pi&(sde_i>=max(s,7))
    e,er,s0=evaluate(pi,pn,all_i,all_n)
    print(f'{name:40s} optimistic thr {s0:5.2f} eff {100*e:5.1f} reg {100*er:5.1f} | worst-case thr {s:5.2f} eff {100*det.mean():5.1f} reg {100*det[REG].mean():5.1f}')

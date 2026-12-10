import numpy as np
from astropy.io import fits
import csv
rows=list(csv.DictReader(open('D:/TorchFlat/benchmarks/results/x1_detection/sample.csv')))
out={}
for r in rows[:3]:
    with fits.open(r['file']) as h:
        d=h[1].data; t=np.array(d['TIME'],float); q=np.array(d['QUALITY'],int); cad=np.array(d['CADENCENO'],float)
    ft=np.isfinite(t); t=np.interp(cad,cad[ft],t[ft])
    for bit in [1,2,4,8,16,32,64,128,256,512,1024,2048,4096]:
        m=(q&bit)>0
        if m.sum(): 
            # group contiguous
            tt=t[m]; g=np.concatenate([[0],np.cumsum(np.diff(tt)>0.02)])
            cen=[tt[g==i].mean() for i in np.unique(g)]
            print(r['tic'],bit,m.sum(),'groups',len(cen), np.round(cen[:25],3) if bit in (32,128) else '')
    print('t range',t.min(),t.max())
    # gaps in valid data
    valid=np.isfinite(np.array(d['PDCSAP_FLUX'],float)) & ((q&3455)==0)
    tv=t[valid]; gi=np.where(np.diff(tv)>0.25)[0]
    print('gaps >0.25d', [(round(tv[i],3),round(tv[i+1],3)) for i in gi])

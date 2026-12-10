"""Parametric check of the Wiener-gain estimator: simulate Gaussian noise with a known PSD (= a star's smoothed PSD),
re-estimate with the same Welch + smoothing + dof correction, compare estimated vs true gain."""
import json, numpy as np
import p23_beta as B
R = [r for r in json.load(open("p23_beta.json")) if "error" not in r and "psd_bins" in r]
rng = np.random.default_rng(0)
G = 1 - B.transfer()
b3 = np.array([r["beta"]["3"] for r in R])
pick = np.concatenate([rng.choice(np.where(b3 < 1.2)[0], 20, replace=False), rng.choice(np.where((b3 >= 1.5) & (b3 < 3))[0], 15, replace=False),
                       rng.choice(np.where(b3 >= 3)[0], 15, replace=False)])
res = []
for i in pick:
    r = R[i]
    d = np.load(f"{B.NULLS}/tic{r['tic']}.npz"); t, seg = d["t"], d["seg"].astype(int)
    y = B.seg_renorm(d["bw_raw"].astype(float), seg) - 1
    P, nb = B.welch(t, y, seg)
    Ptrue, _ = B.smooth(P)                               # treat the smoothed estimate as the truth
    true = B.gains(Ptrue, G)
    Nseg = 9360
    Nf = np.fft.rfftfreq(Nseg, B.DT); fL = np.fft.rfftfreq(B.L, B.DT)
    amp = np.sqrt(np.interp(Nf, fL, Ptrue[:B.L // 2 + 1]))
    ests = []
    for rep in range(3):
        xs, ts, ss = [], [], []
        for s in range(2):
            z = np.fft.rfft(rng.standard_normal(Nseg)) * amp
            xs.append(np.fft.irfft(z, n=Nseg)); ts.append((np.arange(Nseg) + s * 20000) * B.DT); ss.append(np.full(Nseg, s))
        x, tt, sg = np.concatenate(xs), np.concatenate(ts), np.concatenate(ss)
        Pe, nbe = B.welch(tt, x, sg)
        Pm, mm = B.smooth(Pe)
        ests.append(B.gains(Pm, G, B.nu_corr(nbe, mm)))
    for n in B.NS:
        res.append((b3[i], n, true[n], np.mean([e[n] for e in ests])))
A = np.array(res)
for n in B.NS:
    for lab, sel in (("beta<1.2", A[:, 0] < 1.2), ("1.5-3", (A[:, 0] >= 1.5) & (A[:, 0] < 3)), (">=3", A[:, 0] >= 3)):
        s = sel & (A[:, 1] == n)
        print(f"n={n} {lab:8s}: median true gain {np.median(A[s,2]):.3f}, est/true median {np.median(A[s,3]/A[s,2]):.4f} (min {A[s,3].min()/1:.3f})")

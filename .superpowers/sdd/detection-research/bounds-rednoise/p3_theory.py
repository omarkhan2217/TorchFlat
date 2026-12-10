"""Part 3 theory: optimal (Wiener/GLS) vs box S/N for white + red raw noise after a 0.5-d running-mean detrend.

Raw PSD = sigma^2 [1 + A * red(f)], red = OU (Lorentzian, tau) or SHO Q=1/sqrt2 (celerite granulation kernel, f^-4).
Detrended PSD P = G^2 raw, signal = G b.  Gain = S/N_opt / S/N_box; beta(T) from the same model.
Circular block L = 2880 cadences (4 d)."""
import numpy as np

DT = 2 / 1440
L = 2880
W = 361
f = np.fft.fftfreq(L, DT)                          # c/d
h = np.zeros(L); h[:W] = 1 / W; h = np.roll(h, -(W // 2))
G = 1 - np.real(np.fft.fft(h))


def b2(n):
    b = np.zeros(L); b[:n] = 1
    return np.abs(np.fft.fft(b)) ** 2 / L


def metrics(P, n):
    B2 = b2(n)
    box = np.sum(B2 * G) / np.sqrt(np.sum(B2 * P))
    ok = G != 0
    opt = np.sqrt(np.sum(B2[ok] * G[ok] ** 2 / P[ok]))
    return opt / box, box, opt


def beta(P, nT):
    B2 = b2(nT)
    var_T = np.sum(B2 * P) / nT ** 2
    s1 = np.sum(P) / L
    return np.sqrt(var_T / (s1 / nT))


def red(kind, tau_h):
    w = 2 * np.pi * np.abs(f) * tau_h / 24
    return 1 / (1 + w ** 2) if kind == "OU" else 1 / (1 + w ** 4)


white = G ** 2
print("white raw noise: gain n=30/90/180 =", [round(metrics(white, n)[0], 3) for n in (30, 90, 180)],
      " beta3h =", round(beta(white, 90), 3))
for kind in ("OU", "SHO"):
    print(f"\n{kind}: rows tau (h); columns target beta(3h) -> gains for n=30/90/180 (1/3/6 h)")
    for tau in (0.25, 0.5, 1, 2, 4, 8):
        line = f"  tau {tau:5.2f} h:"
        for target in (1.2, 1.5, 2.0, 3.0):
            lo, hi = 1e-3, 1e7
            for _ in range(80):                   # bisection on amplitude
                A = np.sqrt(lo * hi)
                if beta(G ** 2 * (1 + A * red(kind, tau)), 90) < target:
                    lo = A
                else:
                    hi = A
            P = G ** 2 * (1 + A * red(kind, tau))
            g = [metrics(P, n)[0] / metrics(white, n)[0] for n in (30, 90, 180)]
            line += f"  b={target}: " + "/".join(f"{x:.2f}" for x in g)
        print(line)
print("\n(gains above are relative to the white-raw gain, i.e. the extra factor that red-noise modelling buys"
      " beyond undoing the trend absorption)")

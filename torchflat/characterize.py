"""Candidate depth and radius (pipeline stage 10a): UMI alpha = 2 with all candidate transits masked out of the trend.

This is where UMI's depth fidelity pays off (depth error 9-16 % vs 19 % for the biweight at 0.1 % depth). The depth is
the box depth over the candidate's duration, relative to the local out-of-transit mean of the detrended flux;
its error assumes white out-of-transit scatter (robust MAD).
"""
from __future__ import annotations

import numpy as np
import torch

from torchflat.umi import umi_detrend

R_EARTH_PER_RSUN = 109.08


def characterize(time: torch.Tensor, flux: torch.Tensor, valid: torch.Tensor, segment_id: torch.Tensor,
                 cands: list[list[dict]], star_radius_rsun, window_days: float = 0.5) -> list[list[dict]]:
    """``cands[b]`` = list of ``{"period", "t0", "duration"}`` -> per candidate ``depth, depth_err, rp_earth, n_in``."""
    t = time.double().cpu().numpy()
    f = flux.double().cpu().numpy()
    v = valid.cpu().numpy().astype(bool)
    B = t.shape[0]
    windows = np.zeros(v.shape, bool)                         # all candidate transits (+-1 duration) of each star
    for b in range(B):
        for c in cands[b]:
            ph = ((t[b] - c["t0"] + c["period"] / 2) % c["period"]) - c["period"] / 2
            windows[b] |= np.abs(ph) <= c["duration"]
    keep = torch.tensor(v & ~windows, device=flux.device)
    fill = torch.where(keep, flux, flux.double().masked_fill(~keep, float("nan")).nanmedian(dim=1, keepdim=True).values)
    _, trend = umi_detrend(fill.float(), time, keep, segment_id.int(), window_length_days=window_days, asymmetry=2.0)
    d = (flux.double() / trend.double()).cpu().numpy()          # the trend is finite inside masked runs; det is NaN there
    out = []
    for b in range(B):
        rad = star_radius_rsun[b] if hasattr(star_radius_rsun, "__len__") else star_radius_rsun
        res = []
        for c in cands[b]:
            ph = ((t[b] - c["t0"] + c["period"] / 2) % c["period"]) - c["period"] / 2
            others = np.zeros(t.shape[1], bool)
            for o in cands[b]:
                if o is not c:
                    others |= np.abs(((t[b] - o["t0"] + o["period"] / 2) % o["period"]) - o["period"] / 2) <= o["duration"]
            ok = v[b] & np.isfinite(d[b])
            inn = ok & (np.abs(ph) < c["duration"] / 2)
            oot = ok & (np.abs(ph) > c["duration"]) & ~others
            if inn.sum() < 3 or oot.sum() < 20:
                res.append({"depth": np.nan, "depth_err": np.nan, "rp_earth": np.nan, "n_in": int(inn.sum())})
                continue
            base = d[b][oot].mean()
            sig = 1.4826 * np.median(np.abs(d[b][oot] - np.median(d[b][oot])))
            depth = (base - d[b][inn].mean()) / base
            err = sig / base * np.sqrt(1 / inn.sum() + 1 / oot.sum())
            res.append({"depth": float(depth), "depth_err": float(err),
                        "rp_earth": float(np.sqrt(max(depth, 0.0)) * rad * R_EARTH_PER_RSUN), "n_in": int(inn.sum())})
        out.append(res)
    return out

"""End-to-end GPU transit search with mask-and-repeat (pipeline stages 3-9a).

Per star: flatten -> per-segment mean normalisation -> 10-min grid residual -> (gated) sinusoid prewhitening ->
TLS-equivalent GPU search -> vetting -> per-star null calibration -> mask the candidate's transits (+-1 duration) out of
both the trend fit and the next search -> repeat until the SDE falls below ``sde_floor`` or ``max_planets`` is reached.
Stars are processed one at a time (each star's grid starts at its own first cadence), so a star's result never
depends on which stars share its batch.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from torchflat import gpu_search, nulls, prewhiten, vetting
from torchflat.biweight import biweight_detrend
from torchflat.search import normalize_segments
from torchflat.umi import umi_detrend

MIN_CADENCES = 2000


@dataclass
class PipelineConfig:
    flattener: str = "biweight"          # "biweight" (wotan-exact) or "umi_a1" (UMI, symmetric weights)
    prewhiten: bool = True               # gated on beta3h >= prewhiten.BETA_GATE
    vetting: bool = True                 # model-shift + sine veto (reported on every candidate)
    nulls: int = 200                     # surrogate searches per candidate; 0 = score by SDE
    nulls_for_vetoed: bool = False       # a vetoed candidate scores 0 anyway; skipping its nulls saves compute
    max_planets: int = 3
    sde_floor: float = 7.0
    template: str = "ld"
    window_days: float = 0.5


@dataclass
class Candidate:
    period: float
    t0: float
    duration: float
    depth: float
    sde: float
    mes: float
    score: float                         # -log10(p) when nulls > 0, else the SDE
    pvalue: float | None = None
    vet: dict | None = None
    vetoed: bool = False
    iteration: int = 1
    prewhitened: list = field(default_factory=list)


def _flatten(cfg, flux, time, valid, seg):
    if cfg.flattener == "biweight":
        return biweight_detrend(flux, time, valid, seg, window_length_days=cfg.window_days)[0]
    if cfg.flattener == "umi_a1":
        fill = torch.where(valid, flux, flux[valid].median())
        return umi_detrend(fill.float(), time, valid, seg.int(), window_length_days=cfg.window_days, asymmetry=1.0)[0].double()
    raise ValueError(f"unknown flattener {cfg.flattener!r}")


def _one_star(t, f, valid, seg, pmax, cfg, star, dev):
    cands: list[Candidate] = []
    mask = np.zeros(t.size, bool)
    grid_masks: list[tuple[float, float, float]] = []
    for it in range(1, cfg.max_planets + 1):
        v = valid & ~mask
        if v.sum() < MIN_CADENCES:
            break
        tt = torch.tensor(t[None], dtype=torch.float64, device=dev)
        det = _flatten(cfg, torch.tensor(f[None], dtype=torch.float64, device=dev), tt,
                       torch.tensor(v[None], device=dev), torch.tensor(seg[None].astype(np.int64), device=dev))
        common = v & np.isfinite(det[0].cpu().numpy())
        if common.sum() < MIN_CADENCES:
            break
        y = normalize_segments(det[0], torch.tensor(common, device=dev), torch.tensor(seg.astype(np.int64), device=dev),
                               how="mean").cpu().numpy()
        gt, r, gs = gpu_search.grid_residual(t, y, common, seg)
        removed = []
        if cfg.prewhiten:
            beta = prewhiten.noise_profile(gt, torch.tensor(r[None]))["beta3h"][0]
            gate = bool(beta >= prewhiten.BETA_GATE)
            if gate:
                rp, rem = prewhiten.prewhiten(torch.tensor(gt, device=dev), torch.tensor(r[None], device=dev),
                                              torch.tensor([True], device=dev))
                r, removed = rp[0].cpu().numpy(), rem[0]
        res = gpu_search.gpu_tls_search(torch.tensor(gt, device=dev), torch.tensor(r[None], device=dev), pmax,
                                        template=cfg.template)[0]
        if not np.isfinite(res.sde) or res.sde < cfg.sde_floor or not np.isfinite(res.period):
            break
        c = Candidate(res.period, res.t0, res.duration, res.depth, res.sde, res.mes, res.sde, iteration=it,
                      prewhitened=removed)
        if cfg.vetting:
            c.vet = vetting.vet(gt, r[None], [[{"period": c.period, "t0": c.t0, "duration": c.duration, "depth": c.depth}]],
                                (star or {}).get("radius"), (star or {}).get("logg"))[0][0]
            c.vetoed = vetting.vetoed(c.vet)
        grid_masks.append((c.period, c.t0, c.duration))
        if cfg.nulls > 0 and (cfg.nulls_for_vetoed or not c.vetoed):
            gm = np.zeros(gt.size, bool)
            for P, t0, D in grid_masks:
                gm |= np.abs(((gt - t0 + P / 2) % P) - P / 2) <= D
            nul = nulls.null_sdes(gt, r, gs, gm, n=cfg.nulls, seed=it, period_max=pmax, device=dev)
            c.pvalue = nulls.pvalue(c.sde, nul)
            c.score = float(-np.log10(c.pvalue))
        cands.append(c)
        mask |= np.abs(((t - c.t0 + c.period / 2) % c.period) - c.period / 2) <= c.duration
    return cands


def search_stars(time: torch.Tensor, flux: torch.Tensor, valid_mask: torch.Tensor, segment_id: torch.Tensor,
                 period_max: torch.Tensor | float, config: PipelineConfig | None = None,
                 star_params: list[dict] | None = None) -> list[list[Candidate]]:
    """``[B, L]`` inputs (padding: ``valid_mask = False``) -> candidates per star, strongest first by iteration.

    ``star_params[b]`` may hold ``radius`` (R_sun) and ``logg`` for the duration-plausibility statistic."""
    cfg = config or PipelineConfig()
    dev = flux.device
    t, f = time.double().cpu().numpy(), flux.double().cpu().numpy()
    v, s = valid_mask.cpu().numpy().astype(bool), segment_id.cpu().numpy()
    pm = np.broadcast_to(np.asarray(period_max.cpu() if torch.is_tensor(period_max) else period_max, float), (len(t),))
    return [_one_star(t[b], f[b], v[b], s[b], float(pm[b]), cfg, (star_params or [None] * len(t))[b], dev)
            for b in range(len(t))]

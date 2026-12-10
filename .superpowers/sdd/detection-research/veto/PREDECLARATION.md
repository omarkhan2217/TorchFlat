# Veto pre-declaration (written 2026-09-26, before any veto statistic or efficiency was computed)

Only the X1 reproduction check (sigma_1 / retention bit-identical for 2 injections) had been run.

## Data
- X1 core bins only (as the X1 primary analysis): 3,047 nulls (all), injections = seeded subset:
  core injection stars permuted with np.random.default_rng([20260923, 7]) and processed in that order,
  all 3 injections per star; the subset is the first N stars (in that order) that completed, N >= 400.
- Light curve for every statistic = the exact TLS input: per-segment-median-renormalised detrended flux on the
  X1 common cadence mask, mean-binned to 10 min within segments (X.bin_lc).
- Fold at the method's stored top TLS peak (period, t0, duration_d).

## Per-event statistics (step = 10 min)
- phase = ((t - T0 + P/2) mod P) - P/2 ; epoch e = round((t - T0)/P); in-transit |phase| < D/2; out-of-transit |phase| > D.
- b0 = median(oot flux); sigma1 = 1.4826 MAD(oot flux).
- beta = max(1, sigma_D sqrt(n_D) / sigma1), sigma_D = 1.4826 MAD of means of contiguous D-long oot chunks
  (within segments; chunks with >= 0.8 x median count; needs >= 10 chunks, else beta = 1).
- per event: n_e in-transit bins, n_exp = max(1, round(D/step)), cov_e = n_e/n_exp,
  depth_e = b0 - mean(in-transit flux), err_e = beta sigma1 / sqrt(n_e), SES_e = depth_e / err_e.
- usable event: n_e >= 2 and cov_e >= 0.25. MES = sum(d/err^2)/sqrt(sum(1/err^2)) over usable events.
- (a) dominance = max_e |SES_e| / MES (usable events)
- (b) chi2/dof = sum((d_e - dbar)^2/err_e^2)/(N_usable - 1), dbar the weighted mean
- (c) odd/even = |d_odd - d_even| / sqrt(err_odd^2 + err_even^2) (weighted means over usable odd / even epochs)
- (d) N_good = number of events with cov_e >= 0.5
- (e) duration ratio = D / T14max, T14max = P/pi * arcsin(min(1, (1+k)/aRs)), k = sqrt(max(0, 1 - tls_depth)),
      aRs from M = g R^2 / G (clipped 0.1-2.5 Msun, as make_injection) and R from sample.csv, b = 0.

## PRIMARY combined veto V1 (thresholds as proposed in the task; any flag -> vetoed)
- (a) dominance > 0.7 AND N_good >= 3
- (b) chi2/dof > 3 (N_usable >= 2)
- (c) odd/even > 3 sigma (>= 1 usable odd and >= 1 usable even event)
- (d) N_good < 2
- (e) D > 1.5 T14max
- A peak with no usable events or MES <= 0 is vetoed (nothing transit-like at the fold).

## SECONDARY (pre-declared sensitivity) veto V2: statistically calibrated variants of (a), (b)
- (a') leave-one-out: MES without the strongest-|SES| event < 0.5 MES (N_usable >= 2)
- (b') chi2 > chi2_{0.999}(dof) (dof-aware p < 0.001 instead of a fixed chi2/dof)
- (c), (d), (e) as V1.

## EXPLORATORY (labelled as such)
- (f) time-clustering ("Skye-like") veto, 2-fold cross-validated over null stars: build per-method histogram
  (0.25 d bins) of in-transit event centres of training-half nulls with top-peak SDE >= 7; a bin is hot if
  count > mean + 3 sqrt(mean); veto if MES from non-hot events < 0.5 MES. Nulls use the model built on the other
  half; injections use the model built on all nulls.
- (g) next-peak iteration: if the top peak is vetoed, test the next of the stored top-5 TLS peaks (t0, D from a
  box search at that period) and use the first surviving one (nulls identically).

## Analysis
- Vetoed null = non-exceedance; thresholds at null FAP 1 % and 5 % re-derived from vetoed nulls, per method.
- Detection = SDE >= thr AND |dP/P| < 1 % AND epoch within T14/2 AND not vetoed.
- Report before/after per method, overall and expected S/N 3-10; star-cluster bootstrap (thresholds re-derived);
  McNemar for after-vs-before; fraction of true detections (matched, SDE >= pre-veto FAP-1 % threshold, and
  matched at SDE >= 7) killed by each individual veto; fraction of high-SDE nulls killed by each veto.

## ADDENDUM (2026-09-26, after inspecting the statistics of 9 null light curves only; no injection statistic
## and no efficiency seen yet). Exploratory, labelled as such:
- Observation that triggered it: several nulls with SDE 32-40 have fold MES (beta-corrected) of only 4-5.7.
- (h) MES gate: detection requires SDE >= t_SDE AND MES >= t_MES. Declared rules:
  (h1) MES alone as the detection statistic (TLS picks the period; threshold on MES from nulls at FAP 1 % / 5 %);
  (h2) SDE >= 7 fixed (TLS white-noise recommendation) with the MES threshold solved from nulls to reach the FAP;
  (h3) MES >= 7.1 fixed (Kepler-like), SDE threshold solved from nulls.
  The same rules are also evaluated with the TLS 'snr' field stored in runs.jsonl in place of MES (all 4,800
  injections, no regeneration needed).

# Matern 0.5 vs Gibbs, californiav3 2015: results (2026-11-14, task [5c2e9b7])

**SUPERSEDED 2026-11-15 by `argo_claude_actions/2026-11-15_kernel_redo_results.md`.** The Gibbs advantage
reported below is an artefact: Matern's time scale was capped at 45 days (Gibbs at 200), and the scoring
used random 10% of bins with noise tuned on those test bins. With the cap lifted, Matern has the lower
error on the same bins (Gibbs lower in only 5, 6, 4 of 34 windows); with whole floats held out on raw
casts, Matern wins in 33-34 of 34 windows in every layer. The Std-Z values below were tuned on the test
bins and do not measure calibration. Numbers are kept as the record of what was run, not as a result.

Source: existing audit CSVs, no refit. `compare_kernels.py` (unchanged) + a scratch summary script
(not kept). 34 rolling windows per layer (45 d wide, 10 d step), about 185 bins and 37 floats per window.

Runs (under `AEResults/aelogs/`):
- Matern: `californiav3_20150101_20151231_res0_5x0_5_t10_0_<layer>_3dmatern_w45_3dmatern_w45`
- Gibbs: `..._3dgibbs_w45_timelsfix` (Skin, Source); Background `..._3dgibbs_w45_timelsfix_d1500`
  (d_0 upper bound 1500 km; the older 700 km run had median d_0 pinned at the bound).

## 1. Test error (RMSRE, median over 34 windows)

Diebold-Mariano test, HLN small-sample correction, Newey-West lag 4, two-sided p.

| Layer | Matern | Gibbs | Gibbs lower in | p (two-sided) |
|---|---|---|---|---|
| Skin 0-100 m | 4.25% | 3.71% | 24/34 | 0.0072 |
| Source 150-400 m | 3.05% | 2.63% | 24/34 | 0.075, NOT significant |
| Background 500-1000 m (d1500) | 2.50% | 1.98% | 31/34 | 3.4e-6 |

- Source: block-bootstrap 95% CI of the difference includes 0. Gibbs loses in March-April windows.
- Background with the old 700 km run: 2.50% vs 2.03%, 29/34, p = 7e-5.

## 2. Calibration (Std-Z, ideal 1.0)

- Gibbs median 0.96-1.02 in all layers, never above 2.
- Matern above 2 in 5 (Skin), 3 (Source), 4 (Background) windows; worst 11.4 (Background, 2015-09-26).
  All of them have noise 8e-05: the noise auto-calibration ran out of steps.
- CAVEAT: noise is tuned on the same held-out bins Std-Z is scored on
  (`argoebus_gp_physics.py:1690-1723`). Gibbs near 1.0 is partly by construction. Not validation.

## 3. Fitted parameters (km)

- Time scale unresolved in both: Matern at its 45 d bound 34/34 windows (all layers); Gibbs at its
  200 d bound 32-34/34. A 45 d window cannot resolve it.
- Matern spatial length scale, median: Skin 870/780 km (lat/lon), Source 740/570 km,
  Background 960/970 km (degrees converted at 39N).
- Gibbs length scale is NOT fitted in magnitude: fixed 100 km near coast, 400 km offshore (config
  `l_min_km`, `l_max_km`). Only the transition is fitted. Gibbs cannot reach Matern's scales.
- Gibbs d_0 (transition distance from coast), median: Skin 204 km, Source 227 km,
  Background 966 km, at the 1500 km bound in 10/34 windows. The deep layer shows no clear coastal transition.
- Gibbs noise is about 6-26x Matern's.
- Matern 0.5 and Gibbs (squared-exponential form) are different kernel families, so equal length
  numbers do not mean equal decorrelation distance.

## 4. Known problems in `compare_kernels.py` (not fixed)

- Prints "Gibbs SUPERIOR p<0.05" for Source using the one-sided p.
- Scores Background against the superseded 700 km Gibbs run, not `_d1500`.

## 5. What this does not answer

- Whether the kernel choice changes layer-mean OHC, the quantity the trend is built on.
- Honest validation: one random 90/10 split per window, no k-fold or LOFO (todo [6b2f0d1]).
- Maps: only the August window exists (2015-07-26 to 2015-09-09), where Matern calibration breaks,
  so those three maps flatter Gibbs:
  - `AEResults/aeplots/kernel_compare_maps/californiav3_20150101_20151231_res0_5x0_5_t10_0_d0_100/compare_californiav3_20150101_20151231_res0_5x0_5_t10_0_d0_100_day6072.png`
  - `AEResults/aeplots/kernel_compare_maps/californiav3_20150101_20151231_res0_5x0_5_t10_0_d150_400/compare_californiav3_20150101_20151231_res0_5x0_5_t10_0_d150_400_day6072.png`
  - `AEResults/aeplots/kernel_compare_maps/californiav3_20150101_20151231_res0_5x0_5_t10_0_d500_1000/compare_californiav3_20150101_20151231_res0_5x0_5_t10_0_d500_1000_day6072.png`

## 6. Proposed next step (not approved)

Run `ArgoEBUSCloud/plot_real_kernel_maps.py` over all 34 windows x 3 layers (102 maps), and from the
same predictions plot domain-mean OHC per kernel per layer through 2015 with uncertainty. Shows
whether the kernel choice changes the number the trend uses. Needs a plan and read-only S3 access.

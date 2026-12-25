# Kernel redo, 2015: Matern vs Gibbs vs Rossby-radius kernel, scored on floats the model never saw

Task [d91c4e7]. Plan: `/home/avik2007/ArgoEBUSAnalysis/.claude/plans/read-the-records-of-resilient-pearl.md`.
Written 2026-11-15. Nothing is committed. The wave-speed (c1) solver has not had its manual review, so every
Rossby number here is PROVISIONAL.

## 1. Headline

1. **Matern predicts unseen floats best in all three layers, in 33-34 of 34 windows.** The old result
   "Gibbs beats Matern" is overturned. It came from capping Matern's time scale at 45 days.
2. **The gap is the kernel shape, not the coast.** A squared-exponential kernel with no coast dependence
   scores the same as Gibbs. Matern (exponential shape) beats both.
3. **The Rossby-radius kernel fails its pass condition.** It does not beat a constant length scale or a
   latitude-only scale in any layer; in Skin and Source it is significantly worse than the constant scale.
4. **The old scoring understated the error by a factor of about 2.6 to 3.** Random hold-out puts casts of
   one float on both sides. Holding out whole floats shows the real size.
5. **Every Gaussian-process model is overconfident on unseen floats.** Matern is the least overconfident.
6. **On unseen floats Matern's lead over a plain tilted plane is small** and not significant after
   correction for multiple tests. The Gibbs, squared-exponential and Rossby models score below the plane
   in Source and Background.

## 2. What was done

- Data: raw Argo casts, California domain, 2015. 2,123 / 2,132 / 2,003 casts (Skin / Source / Background),
  52 floats, 34 rolling 45-day windows per layer. Target: layer-mean heat content per cast, shown as
  layer-mean temperature (J/m^3 divided by 4.1e6).
- Every model refitted in every fold. Nothing tuned on held-out casts. 0 failed fits.
- Hold-out schemes: whole floats (the honest one for mapping between floats), random 5-fold over casts,
  300 km blocks, and a replay of the old scoring (random 10%, noise tuned on the test casts).
- All models share the same wide bounds: length 20-3000 km, time 2-1000 days, anisotropy 0.25-4, Gibbs
  switch distance 50-1500 km. The Gibbs length scale itself stays locked to 100-400 km, as configured.
- Tests: Diebold-Mariano on per-window loss differences, two-sided, Holm-corrected over the 27 rows of each
  hold-out scheme (81 rows in all; corrected 2026-12-25, this line said 81).
- CAUTION, added 2026-12-25: every "300 km blocks" result below rests on folds where about a third of the
  held-out casts have their own float in training. Do not quote them until all kernels are rescored with
  floats kept together. See `argo_claude_actions/2026-12-25_evaluation_audit_results.md`.

| Model | Fitted parameters | What it is |
|---|---|---|
| Window mean | 0 | skill floor |
| Tilted plane | 3 | plane in north-south km, east-west km, time |
| Matern, no time | 3 | Matern 0.5 in space only |
| Matern | 4 | current Matern, with time |
| Squared-exp., no coast | 4 | Gibbs with the coast dependence removed |
| Gibbs, fixed switch | 3 | Gibbs, switch distance and steepness fixed |
| Gibbs, coast switch | 5 | current Gibbs |
| Latitude-only scale | 4 | length scale = alpha x (constant wave speed / Coriolis) |
| Rossby-radius scale | 4 | length scale = alpha x smoothed Rossby radius |

## 3. Accuracy on unseen floats (whole floats held out, median over 34 windows)

Skill: 1 = perfect, 0 = no better than the window mean. Error in degC of layer-mean temperature.

| Model | Skin skill | Skin error | Source skill | Source error | Background skill | Background error |
|---|---|---|---|---|---|---|
| Tilted plane | 0.69 | 1.19 | 0.65 | 0.44 | 0.87 | 0.14 |
| Matern, no time | 0.78 | 0.95 | 0.73 | 0.38 | 0.89 | 0.13 |
| **Matern** | **0.79** | **0.93** | **0.73** | **0.37** | **0.89** | **0.13** |
| Squared-exp., no coast | 0.63 | 1.24 | 0.45 | 0.55 | 0.73 | 0.21 |
| Gibbs, fixed switch | 0.66 | 1.19 | 0.47 | 0.54 | 0.71 | 0.21 |
| Gibbs, coast switch | 0.66 | 1.21 | 0.51 | 0.52 | 0.71 | 0.20 |
| Latitude-only scale | 0.61 | 1.27 | 0.42 | 0.57 | 0.71 | 0.21 |
| Rossby-radius scale | 0.59 | 1.31 | 0.40 | 0.58 | 0.69 | 0.21 |

Matern vs Gibbs, whole floats held out: Matern lower error in 33 / 34 / 34 of 34 windows, Holm p < 0.0001
in every layer. Same direction under random 5-fold and under 300 km blocks (Holm p <= 0.0003 everywhere).

Matern vs tilted plane, whole floats held out: Matern lower in 28 / 29 / 23 of 34 windows; Holm p = 0.06 /
0.29 / 1.0. Under random 5-fold Matern wins 34 of 34 in every layer (error 0.40 vs 1.07, 0.16 vs 0.41,
0.05 vs 0.13 degC). So the Gaussian process is very good near casts it has seen and only modestly better
than a plane far from them.

## 4. How optimistic the old scoring was

Median relative error (RMSRE, %; depends on where the temperature zero is set, kept only for continuity).

| Layer | Kernel | Old scoring | Random casts | Whole floats | 300 km blocks |
|---|---|---|---|---|---|
| Skin | Matern | 2.4 | 2.8 | 6.3 | 7.3 |
| Skin | Gibbs | 2.7 | 3.1 | 8.4 | 9.8 |
| Source | Matern | 1.6 | 2.0 | 4.8 | 5.2 |
| Source | Gibbs | 2.3 | 2.3 | 6.8 | 7.3 |
| Background | Matern | 1.0 | 1.2 | 2.8 | 3.0 |
| Background | Gibbs | 1.6 | 1.3 | 4.5 | 5.4 |

Against the project target of RMSRE below 5%: with whole floats held out, Matern meets it in Source (4.8)
and Background (2.8) and misses it in Skin (6.3). Gibbs meets it only in Background (4.5).

## 5. Are the error bars honest

Whole floats held out. A calibrated model has Std-Z 1.0, 68% of casts in its 68% interval, 95% in its 95%.

| Model | Skin Std-Z / 68% / 95% | Source Std-Z / 68% / 95% | Background Std-Z / 68% / 95% |
|---|---|---|---|
| Matern | 1.23 / 62 / 88 | 1.22 / 65 / 90 | 1.15 / 64 / 92 |
| Gibbs, coast switch | 1.48 / 53 / 83 | 1.52 / 55 / 83 | 1.34 / 56 / 87 |
| Rossby-radius scale | 1.53 / 56 / 81 | 1.36 / 58 / 87 | 1.38 / 56 / 86 |

Under random 5-fold every model sits at Std-Z 0.99-1.13. Calibration looks fine only when the same float
is on both sides of the split.

## 6. Overfitting

Error on the casts a model was fitted to vs error on unseen floats (degC):
Matern 0.11 vs 0.93 (Skin), 0.004 vs 0.37 (Source), 0.005 vs 0.13 (Background). Gibbs 0.22 vs 1.21, 0.04 vs
0.52, 0.02 vs 0.20. Tilted plane 1.05 vs 1.19, 0.41 vs 0.44, 0.13 vs 0.14.
Matern's fitted noise sits on its lower bound in 17 of 34 Source windows and 8 of 34 Background windows: it
passes almost exactly through its training casts. Training error says nothing about map quality for any of
the Gaussian-process models.

Gain per added parameter, whole floats held out:
- Time dimension (Matern, no time -> Matern): not significant in any layer (Holm p 0.31 / 1.0 / 1.0). It is
  significant under random 5-fold (Holm p 0.05 / 0.002 / 0.01): time helps when following a float already
  seen, not when predicting a new one.
- Coast switch (squared-exp. -> Gibbs, 2 more parameters): not significant in any layer (p 0.37 / 0.12 /
  0.67). One exception: under 300 km blocks in Source, Gibbs is better in 30 of 34 (Holm p 0.0001).
- Refitting the switch per window (fixed switch -> coast switch): not significant in any layer (p 0.46 /
  0.76 / 0.47); under 300 km blocks in Source it helps (26 of 34, Holm p 0.013).

## 7. Verdict on each old Gibbs conclusion

| Old conclusion | Verdict | Evidence |
|---|---|---|
| Gibbs error 18-27% below Matern | OVERTURNED | Gibbs error is 30% / 39% / 59% above Matern (Skin / Source / Background) on unseen floats. On the original bins with the old scoring, lifting Matern's 45-day time cap alone flips the ranking (Gibbs lower in 24, 25, 30 of 34 with the cap; 5, 6, 4 of 34 without). |
| Gibbs calibration near 1.0, Matern breaks | OVERTURNED | Section 5. The old Std-Z was tuned on the test bins. |
| Source difference not significant (p = 0.075) | OVERTURNED | Significant in Matern's favour, 34 of 34 windows, Holm p < 0.0001. |
| Switch distance d_0 not identified | HOLDS | Fitted d_0 across windows, 10%-90%: 163-552 km (Skin), 217-1495 km (Source, 4 on the upper bound), 387-1045 km (Background). Equally good fits of one window span 524-782 km (Skin, July) and 318-746 km (Source, November). Refitting it per window gives no held-out gain. |
| Optimizer failure suspected | HOLDS | The single default start misses the best likelihood by more than 1 unit in 4 of 18 windows tested (3.1 Skin; 5.9 and 7.5 Source; 4.1 Background). In one Source window 1 of 20 starts finds the best fit. |
| Background has no coastal transition | HOLDS | d_0 median 800 km; Gibbs and squared-exp. without coast score the same in Background under every scheme (p 0.41-0.67). |
| Time scale unresolvable in 45 days | REFINED | The time scale is long, not unresolvable everywhere. Matern medians 385 / 283 / 876 days; on the 1000-day bound in 3 / 0 / 12 of 34. Likelihood at 45 days is 35-130 log units below the best. Skin and Source peak inside 200-500 days in most windows tested; Background peaks at or next to 1000 days in all 6, so there it is a lower bound, not a measurement. |
| Anisotropy pinned at 1.0 in 9-16 of 34 | OVERTURNED | That was the old bound. With bounds 0.25-4 the Gibbs anisotropy is on a bound in 0 / 1 / 0 of 34; medians 1.91 / 1.83 / 1.08. |
| Fixed 100-400 km never tested | TESTED | A free squared-exponential scale fits at 134 / 93 / 125 km (medians; 10%-90% 60-310 km), so the 100 km floor binds in Source and late-year Background. Matern scales are 600-1450 km; the two are not comparable because the kernel shapes differ. |

## 8. Rossby-radius kernel (PROVISIONAL)

Pass condition from the plan: the Rossby kernel beats both the constant-scale and the latitude-only kernels
with two-sided significance in at least the Source layer. **Not met.**

| Comparison, whole floats held out | Skin | Source | Background |
|---|---|---|---|
| Rossby vs constant scale: windows where Rossby is better | 4 of 34 (Holm p 0.027, Rossby worse) | 2 of 34 (Holm p 0.027, Rossby worse) | 9 of 34 (not significant) |
| Rossby vs latitude-only: windows where Rossby is better | 12 of 34 (not significant) | 11 of 34 (not significant) | 15 of 34 (not significant) |
| Rossby vs Matern: windows where Rossby is better | 2 of 34 | 0 of 34 | 0 of 34 |

- Rossby radius of the 2,009 casts reaching 1000 dbar: median 19.0 km (1%-99%: 12.6-24.0 km). Latitude
  alone explains 73% of its spread.
- Fitted multiplier alpha: medians 6.9 / 5.1 / 7.7. Effective length scale is therefore about 100-150 km,
  the same as the constant squared-exponential scale. The radius itself (13-24 km) is far below any fitted
  scale, so only its spatial pattern can matter, and that pattern does not help.
- alpha is well identified (20 of 20 starts agree in 17 of 18 windows). The kernel is stable; it is just
  not more accurate.
- Wave speed vs heat content (rank correlation, 95% range from resampling floats): Skin temperature +0.87
  (0.80 to 0.90); Source +0.46 (0.26 to 0.67); Background +0.02 (-0.21 to 0.25), and -0.50 with latitude
  removed; mixed-layer depth +0.21 (0.10 to 0.32); pycnocline depth +0.25 (0.12 to 0.38). Wave speed tracks
  upper-ocean temperature, not mixed-layer thickness. Both come from the same profile, so some of this is
  built in.
- Not done from the plan's concept list: radius vs nearest-cast spacing, radius vs the 551 pilot boxes,
  neighbour and seasonal spread of the radius, split of the heat-content correlations by season.

## 9. What the maps show

Matern draws smooth basin-scale gradients with uncertainty that grows gently away from casts. Gibbs and
Rossby draw 100 km blobs around each float track and fall back to the window mean in between, with
uncertainty saturating a short distance from any cast. Most of the map area is between floats, which is
why they lose on unseen floats.

## 10. What this implies (decision is the user's)

- For heat-content maps and layer trends, the evidence favours Matern with the time cap lifted.
- Its error bars are too narrow away from floats (68% interval holds 62-65% of unseen casts). Any trend
  uncertainty built from them inherits that.
- Honest error in the Source layer is about 0.37 degC per cast on unseen floats, against 0.44 degC for a
  tilted plane.
- Earlier documents that state the opposite and are now stale:
  `/home/avik2007/ArgoEBUSAnalysis/argo_claude_actions/2026-11-14_matern_vs_gibbs_2015_results.md` and the
  stat cards in `/home/avik2007/ArgoEBUSAnalysis/docs/index.html`. Neither has been edited.

## 11. Limits

- One year (2015, a marine-heatwave year). Three layers. One domain.
- Casts within one float are correlated; whole-float hold-out handles that for scoring but the 34 windows
  overlap in time, so window counts overstate independent evidence. The tests use a lag correction.
- Time scales near 1000 days are fitted from 45-day windows: read them as "long", not as measurements.
- Rossby radius is truncated at 1000 dbar, uses no bathymetry, and Argo has no shelf casts. Solver unreviewed.
- Multi-start and time-profile checks cover 6 windows per layer, not all 34.
- Gibbs keeps its hand-set 100-400 km length range; a Gibbs with a free range was not tried.

## 12. Files

Tables, all in `/home/avik2007/ArgoEBUSAnalysis/AEResults/aelogs/kernel_redo_2015/`:
`summary_scores.csv` (81 rows: layer x scheme x model), `pair_tests.csv` (81 rows), `cv_d0_100.csv`,
`cv_d150_400.csv`, `cv_d500_1000.csv` (per fold), `fullfit_d*.csv` (all-casts fits and bound flags),
`multistart_d*.csv`, `timeprofile_d*.csv`, `bridge_d*.csv`, `bins_timebound_d*.csv`,
`rossby_heat_correlations.csv`, `profile_c1_californiav3_20150101_20151231.parquet`.

Figures, all in `/home/avik2007/ArgoEBUSAnalysis/AEResults/aeplots/kernel_redo_2015/` (each opened and checked):
`fig01_skill_by_model.png`, `fig02_old_scoring_vs_honest.png`, `fig03_error_bar_honesty.png`,
`fig04_fitted_vs_unseen_error.png`, `fig05_error_through_2015.png`, `fig06_fitted_scales_through_2015.png`,
`fig07_gibbs_switch_distance.png`, `fig08_rossby_radius_2015.png`, `fig09_rossby_vs_controls.png`,
`fig10_maps_d0_100.png`, `fig10_maps_d150_400.png`, `fig10_maps_d500_1000.png`,
`fig11_rossby_vs_heat_content.png`.

Code: `/home/avik2007/ArgoEBUSAnalysis/ArgoEBUSCloud/11_ae_kernel_redo.py` (stages),
`/home/avik2007/ArgoEBUSAnalysis/ArgoEBUSCloud/12_ae_kernel_redo_plots.py` (tables and figures),
`/home/avik2007/ArgoEBUSAnalysis/ArgoEBUSCloud/ebus_core/kernel_evaluation.py`,
`/home/avik2007/ArgoEBUSAnalysis/ArgoEBUSCloud/ebus_core/profile_ohc.py`,
`/home/avik2007/ArgoEBUSAnalysis/ArgoEBUSCloud/compute_profile_c1.py`.

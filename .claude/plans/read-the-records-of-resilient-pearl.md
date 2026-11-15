# Kernel redo: honest evaluation of Matern and Gibbs, plus a data-backed test of the Rossby kernel concept

Status: DRAFT, awaiting user approval. Branch stays `feat/rossby_deform_radius_gp`. No new branch, no deletes, no commit unless asked.

## Context

Records (todo, recent actions, lessons, plans) show that every kernel conclusion so far rests on evidence that later had to be fixed or retracted:

| Problem found | Where | Effect on old conclusions |
|---|---|---|
| Held-out test = one random 10% of bins per window, seed 42 | `argoebus_gp_physics.py:1586` | About 20 test bins per window. Floats span adjacent bins, so test bins leak. Scores optimistic. |
| Noise tuned on the same held-out bins that are scored | `argoebus_gp_physics.py:1690-1723` | Std-Z near 1.0 is partly forced. "Calibration 10x tighter" not independent. |
| Gibbs recalibration refits kernel from config starts, no restarts | `argoebus_gp_physics.py:1714-1720` | Recorded d_0 comes from a second, weaker fit. |
| Gibbs time scale units bug (fixed), then found unresolvable in 45 d | lesson #6 | "Persistence grows with depth" retracted. |
| Gibbs d_0 not identified (spread 57-76% of mean, bound hits) | todo "d_0 identifiability" | Vertical-fingerprint claim blocked. Optimizer failure never tested. |
| Maps drawn with an RBF stand-in kernel | fixed 2026-11-14 | Old maps deleted. |
| Degrees mixed with km | lesson #14 | Matern vs Gibbs scale comparison invalid. |
| RMSRE divides by absolute heat content | `argoebus_gp_physics.py:1697` | Small percentages regardless of skill. Depends on temperature zero. |
| Matern and Gibbs differ in three ways at once | `GibbsKernel` | Kernel family (exponential vs squared-exponential), fixed 100/400 km scales, and coast dependence are confounded. A Gibbs win does not show that coast dependence helps. |
| Bins store only the first float ID | `argoebus_thermodynamics.py:295` | Leave-one-float-out on bins leaks. |

User order (2026-11-15): redo the evaluation in full. Accuracy, parsimony (overfitting), double-check Gibbs conclusions, human-readable plots, and an analysis of the Rossby kernel concept.

User decisions (2026-11-15):
1. Scope: californiav3 2015, all three layers (Skin 0-100 m, Source 150-400 m, Background 500-1000 m).
2. Validation at raw-profile level (one sample = one float cast), not bins.
3. Rossby: data-backed. Run the c1 solver on 2015 profiles now. User's manual review of `ArgoEBUSCloud/ebus_core/baroclinic_modes.py` stays on the todo, to be done after this test. All Rossby numbers labelled "provisional, solver not yet user-reviewed".
4. Coiled allowed, watch cost. Plan: local first ($0). Coiled only if Step 4 timing projects more than about 3 h on 16 local cores, and only after showing the user a cost estimate.

Assumptions (say so if wrong, each is a one-line change):
- A1. Data: `AEResults/aedata/profile_pull/californiav3_20150101_20151231_profiles/profiles.parquet` (715,942 levels, 2,291 casts, 55 floats). Adjusted values, QC flags 1 or 2 (`profile_mld.qc_mask`), same as the mixed-layer work. Old bins used raw values with no QC, so numbers will not match the old audits exactly.
- A2. Windows as in the pipeline: 45 d wide, 10 d step, 34 windows.
- A3. Heat content per cast uses the pipeline formula (`calculate_thermodynamics`: rho x cp x in-situ T, J/m^3), averaged over the layer by trapezoid on the cast's own levels divided by the span actually integrated. This avoids the suspected low bias in the binned product (pinned item "ohc_per_m low bias", untouched here). A cast counts for a layer only if its usable levels cover the layer within 10 m at both ends, largest gap 50 m.
- A4. Pinned items stay untouched: `ohc_per_m` bias, duplicate bins, Gibbs recalibration refit. This redo bypasses them (no bins, no calibration loop) and does not edit that code.
- A5. `analyze_rolling_correlations` and the numbered pipeline scripts are not modified (canonical implementations). New code only.

## What gets measured

All distances in km. Coordinates projected to local km once per window (`_lonlat_to_local_km`, `argoebus_gp_physics.py:386`). Noise and all kernel parameters are fitted on training casts only, by marginal likelihood. Nothing is tuned on test casts.

### Equations

Notation. Two casts at positions x and x'. `dy`, `dx` = north-south and east-west separation (km). `dt` = time separation (days). `d(x)` = distance from x to the coast (km). `L` = length scale (km): the separation over which heat content stays correlated. Target `y` = layer-mean heat content (J/m^3), standardized per window.

Every model is a Gaussian process:

```
(1)  cov( y(x), y(x') ) = k(x, x') + s_n^2 * [x = x']
```

`k` = kernel: how strongly two casts are correlated. `s_n^2` = noise variance (measurement error plus variability smaller than the kernel can see). The models differ only in `k`.

**Matern 0.5 (exponential), models M1 and M2.** One fixed length scale per direction, same everywhere in the domain.

```
(2)  k_M(x, x') = exp( -r ),      r = sqrt( (dy/L_lat)^2 + (dx/L_lon)^2 + (dt/L_t)^2 )
```

Correlation falls off as a sharp-peaked exponential: rough field, sharp fronts allowed. Fitted: `L_lat`, `L_lon`, `L_t`, `s_n`. M1 sets `L_lat = L_lon`.

**Squared-exponential, model S2.** Also one fixed length scale per direction, but a different fall-off shape:

```
(3)  k_S(x, x') = exp( -dy^2/(2 L_lat^2) - dx^2/(2 L_lon^2) ) * exp( -|dt|/L_t )
```

Correlation falls off as a bell curve: smooth field. Fitted: `L_lat`, `L_lon`, `L_t`, `s_n`.

**Gibbs, model G1 (the current "Gibbs kernel").** A squared-exponential whose length scale changes from place to place. Here it depends on distance to coast:

```
(4a) L_lat(x) = L_min + (L_max - L_min) / ( 1 + exp( -k_s * (d(x) - d_0) ) )
     L_lon(x) = L_lat(x) / a

(4b) k_G(x, x') =  sqrt( 2 L_lat(x) L_lat(x') / (L_lat(x)^2 + L_lat(x')^2) )
                 * sqrt( 2 L_lon(x) L_lon(x') / (L_lon(x)^2 + L_lon(x')^2) )
                 * exp( -dy^2/(L_lat(x)^2 + L_lat(x')^2) - dx^2/(L_lon(x)^2 + L_lon(x')^2) )
                 * exp( -|dt|/L_t )
```

(4a) is an S-curve: length scale is `L_min` = 100 km at the coast and rises to `L_max` = 400 km offshore. `d_0` = distance from coast where the switch happens (km). `k_s` = how abrupt the switch is (1/km). `a` = lat/lon anisotropy ratio. Fitted: `d_0`, `k_s`, `a`, `L_t`, `s_n`. Hand-set, never fitted: `L_min`, `L_max`. The square-root factors in (4b) keep the kernel mathematically valid when the two casts have different length scales.

**What "Gibbs without coast dependence" means.** Make the length scale the same everywhere, `L_lat(x) = L_lat` for all x (equivalently `L_min = L_max`, so `d_0` and `k_s` drop out). Then each square-root factor in (4b) is `sqrt(2 L^2 / 2 L^2) = 1`, and `L^2 + L^2 = 2 L^2`, so:

```
(5)  k_G with constant L  =  exp( -dy^2/(2 L_lat^2) - dx^2/(2 L_lon^2) ) * exp( -|dt|/L_t )  =  k_S   (Eq. 3)
```

So "Gibbs without coast dependence" is exactly the plain squared-exponential kernel S2. There is no "Matern with coast dependence" in this plan: Matern (Eq. 2) never knows about the coast.

**Why this matters.** Old comparison was M2 (Eq. 2) against G1 (Eq. 4). Those differ in three ways at once:
1. fall-off shape: exponential (2) vs bell curve (4b);
2. length scale size: Matern fits it freely (old medians 570-970 km), Gibbs is locked between 100 and 400 km;
3. coast dependence: none vs S-curve (4a).
Also a fourth, smaller one: Matern mixes time into one joint distance `r`; Gibbs multiplies a separate time factor.

Each step along the ladder changes one thing:
- M2 -> S2: only the fall-off shape (plus the time form) changes.
- S2 -> G1: only the coast dependence and the 100-400 km lock change.
- G2 -> G1: only whether `d_0`, `k_s` are refitted per window.
If S2 already matches G1, the old "Gibbs win" came from the bell-curve shape, not from the coast. If G1 beats S2, coast dependence earns its two extra parameters.

**Rossby kernel, model R1.** Same form as (4b), but the S-curve (4a) is replaced by a length scale proportional to the local Rossby radius:

```
(6a) L_lat(x) = alpha * R_d(x),     L_lon(x) = L_lat(x) / a
(6b) R_d(x)   = c_1(x) / |f(x)|,    f = 2 * Omega * sin(latitude)
(6c) c_1 from the vertical mode equation:   d^2 phi/dz^2 + ( N^2(z) / c^2 ) phi = 0,   phi = 0 at surface and at 1000 dbar
```

`R_d` = first baroclinic Rossby radius (km), smoothed over neighbouring casts. `c_1` = speed of the first internal wave mode (m/s), largest `c` solving (6c). `N^2(z)` = stratification from the cast's own temperature and salinity. `f` = Coriolis parameter (1/s). `Omega` = Earth's rotation rate. Fitted: `alpha` (dimensionless multiplier), `a`, `L_t`, `s_n`. No `d_0`, no `k_s`, no hand-set `L_min`/`L_max`.

**Latitude-only control, model R0.** (6a) with `c_1` replaced by one constant for the whole domain, so `L_lat(x) = alpha * c_const / |f(x)|`. Length scale then varies only with latitude. R1 must beat R0, otherwise per-cast stratification adds nothing.

**Scores.** For held-out cast i: truth `y_i`, prediction `m_i`, predicted standard deviation `s_i` (includes noise), n held-out casts.

```
(7)  RMSE      = sqrt( mean( (m_i - y_i)^2 ) )                     J/m^3; also shown in degC
(8)  skill     = 1 - mean( (m_i - y_i)^2 ) / mean( (ybar_train - y_i)^2 )      1 = perfect, 0 = no better than window mean
(9)  RMSRE     = sqrt( mean( ((m_i - y_i)/y_i)^2 ) )               old metric; depends on temperature zero
(10) z_i       = (y_i - m_i) / s_i ;   Std-Z = std(z_i)            ideal 1; above 1 = error bars too small
(11) coverage  = fraction of casts with |z_i| < 1 (ideal 0.68) and |z_i| < 1.96 (ideal 0.95)
(12) log score = mean( -0.5*log(2*pi*s_i^2) - (y_i - m_i)^2 / (2 s_i^2) )      higher is better
(13) BIC       = -2 * LML + p * log(n_train)                       LML = log marginal likelihood, p = free parameters; lower is better
(14) overfit gap = RMSE(held-out) - RMSE(training)
```

### Model ladder (each model fitted under identical splits)

| ID | Model | Free parameters | Purpose |
|---|---|---|---|
| B0 | Window mean | 0 | Skill floor |
| B1 | Plane in lat-km, lon-km, time | 3 | Is a GP needed at all |
| M1 | Matern 0.5, one spatial scale, time scale, noise | 3 | Simpler Matern |
| M2 | Matern 0.5, lat scale, lon scale, time scale, noise (current Matern) | 4 | Current baseline |
| S2 | Squared-exponential in space (Eq. 3) x exponential in time, lat scale, lon scale, time, noise | 4 | Gibbs with the coast dependence removed. Separates kernel family from coast dependence |
| G0 | Same model as S2 (Eq. 5 shows they are identical), but run through the Gibbs code path and its finite-difference optimizer | 4 | Code and optimizer control only. S2 and G0 must agree; a gap means the Gibbs optimizer, not the kernel, drives differences |
| G1 | Gibbs as configured: 100 km to 400 km, d_0, steepness, anisotropy, time, noise | 5 (+2 hand-set) | Current Gibbs (`_timelsfix`; Background with 1500 km bound) |
| G2 | Gibbs with d_0 and steepness fixed at pooled 2015 values | 3 | Is fitting d_0 per window worth it |
| R1 | Rossby: length scale = alpha x smoothed Rossby radius(x), anisotropy, time, noise | 4 | The concept |
| R0 | Latitude-only: length scale = alpha x (constant c1 / f(lat)) | 4 | Does stratification add anything beyond latitude |

G0, R1, R0 are one new kernel class (`FieldLengthscaleKernel`): Eq. (4b) (same as `GibbsKernel.__call__`, `argoebus_gp_physics.py:304-331`) with per-point length scale read from the last column of X times a learned alpha (Eq. 6a). Only the column differs: all ones for G0, smoothed `R_d` for R1, `c_const/|f|` for R0. S2 is sklearn's built-in RBF x Matern-0.5-in-time with analytic gradients. `GibbsKernel` is reused unchanged for G1 and G2 (G2 via narrow bounds).

### Validation schemes (per window, refit in every fold)

- V1 leave-one-float-out: every float in the window held out once (about 37 folds). Mandatory per user ruling 2026-09-20.
- V2 random 5-fold over casts: shows how optimistic random splitting is against V1.
- V3 spatial blocks: 300 km squares held out as groups. Tests gap filling, which is what the heat-content maps do.
- V0 old protocol replay (random 10%, noise tuned on test), on the same casts, for M2 and G1 only. Gives a like-for-like measure of how much the old protocol flattered each kernel.

### Scores

Accuracy: RMSE in J/m^3 and in equivalent degC (divide by a representative rho x cp, stated on each plot); skill = 1 - MSE / MSE of B0; RMSRE kept only for continuity with old tables, labelled as depending on the temperature zero.
Calibration: Std-Z; fraction of held-out casts inside the 68% and 95% predictive intervals; mean held-out log predictive density (one number rewarding both accuracy and honest error bars).
Parsimony and overfitting:
- train error vs held-out error gap per model;
- log marginal likelihood and BIC with the parameter counts above;
- held-out gain per added parameter along the ladder (M1 -> M2, G0 -> G1, G2 -> G1);
- parameter stability: spread of each fitted parameter across folds within a window and across windows, and fraction of fits at a bound.
Significance: per-window loss differences tested with `dm_test` (`compare_kernels.py:24`, imported, file not edited), two-sided p only, reported for both conventions of the small-sample factor (h = lag and h = lag + 1, since which is right is unverified), plus block-bootstrap interval (`block_bootstrap_ci`, `compare_kernels.py:119`) and win counts. Holm correction across the layer x model-pair table.

### Gibbs conclusions to re-check (each gets a verdict: holds / weakened / overturned)

| Old conclusion | Check |
|---|---|
| Gibbs error 18-27% below Matern | G1 vs M2 under V1, V2, V3; and S2, G0 to see whether the gain is kernel family or coast dependence |
| Gibbs calibration near 1.0, Matern breaks | Std-Z and interval coverage with no test tuning |
| Source layer difference not significant (p = 0.075) | Same test on honest folds |
| d_0 not identified | Spread of d_0 across leave-one-float-out folds; multi-start test (1 start vs 20 random starts: does the best likelihood change, do d_0 values converge); G2 vs G1 held-out |
| Optimizer failure suspected | Same multi-start test, likelihood gap between default and best start |
| Background has no coastal transition (d_0 near 1000 km) | d_0 distribution plus G0 vs G1 on Background |
| Time scale unresolvable in 45 d | Bound-hit rate; likelihood profile over time scale on 3 windows |
| Anisotropy pinned at 1.0 in 9-16 of 34 windows | Bound-hit rate; one rerun allowing 0.5 lower bound on Source |
| Fixed 100/400 km never tested | Compare with fitted scales of M2 and S2 in km |

### Rossby concept analysis

1. Rossby radius field for 2015: `profile_c1_table` (`baroclinic_modes.py:156`, default sparse solver, negative N^2 kept per lesson #11) on all casts. Report count reaching 1000 dbar, radius in km by latitude, coast distance, month.
2. Sanity: compare magnitude and north-south ordering with Chelton et al. 1998. Published values to be looked up and cited at execution, not quoted from memory.
3. Concept tests, each with a stated pass condition:
   - Resolvable? Radius vs median nearest-cast spacing per window and vs fitted M2/S2 scales. If the radius is far below both, only alpha x radius can enter, and the question becomes whether its spatial pattern matters.
   - More than latitude? Share of radius variance explained by 1/f alone. R1 must beat R0 held-out to justify per-profile stratification.
   - Stable covariate? Radius spread between neighbouring casts and between seasons, against the d_0 spread that sank Gibbs.
   - Does it track fitted scales? Correlate smoothed radius with the 551 fitted pilot boxes (`AEResults/aelogs/californiav3_localgp_d150_400_h1.5_w90`), against a latitude-only fit.
   - Does it predict better? R1 vs M2, G0, G1, R0 under V1-V3, same scores and tests. Pass = R1 beats G0 and R0 with two-sided significance in at least the Source layer.
   - Identified? Spread of alpha across folds and windows; likelihood profile over alpha.
4. Leak guard: the smoothed radius field used in a fold is built without the held-out casts (local median within 300 km, at least 5 casts, else window median; fallbacks counted and reported).
5. Limits stated in the write-up: one year; radius truncated at 1000 dbar; bathymetry not used; no shelf casts if Argo has none (count reported).

## Files

New (all with module docstring incl. STATUS/USAGE, per-function docstrings with units, inline comments, full type hints):
- `ArgoEBUSCloud/ebus_core/profile_ohc.py`: `profile_layer_ohc_table(df, depth_range, accepted_flags)` -> one row per cast: float, cycle, time, lat, lon, `ohc_per_m` (J/m^3), coverage diagnostics, `dist_to_coast_km` (`ae_utils.calculate_dist_to_coast`). Reuses `profile_mld.qc_mask`, `calculate_thermodynamics`.
- `ArgoEBUSCloud/ebus_core/kernel_evaluation.py`: `FieldLengthscaleKernel`; model builders for the ladder; split makers (float-out, k-fold, spatial block); `fit_and_score_fold`; score functions; `smoothed_field_excluding`; multi-start helper. Reuses `GibbsKernel`, `_gibbs_optimizer`, `_lonlat_to_local_km`, `window_slice`.
- `ArgoEBUSCloud/11_ae_kernel_redo.py`: driver with the common signature `(region, lat_step, lon_step, time_step, depth_range, ...)`; loops windows x models x schemes with `joblib` over 16 cores; writes one long CSV per layer (window, model, scheme, fold, scores, fitted parameters, bound flags, n_train, n_test) and resumes from partial output.
- `ArgoEBUSCloud/12_ae_kernel_redo_plots.py`: reads those CSVs only; draws the figures.
- `ArgoEBUSCloud/compute_profile_c1.py`: driver named in the approved c1 plan (Step 3): runs `profile_c1_table`, writes the per-cast table.
- Tests: `ArgoEBUSCloud/test_profile_ohc.py`, `ArgoEBUSCloud/test_kernel_evaluation.py`.

Outputs: `AEResults/aelogs/kernel_redo_2015/` (CSVs), `AEResults/aeplots/kernel_redo_2015/` (PNGs), `argo_claude_actions/2026-11-15_kernel_redo_results.md` (findings, verdict table, limits).

Not modified: `argoebus_gp_physics.py`, `compare_kernels.py`, `baroclinic_modes.py`, numbered scripts 02-07, configs, `docs/`.

## Steps (announce each, log each to recentactions + todo before the next)

0. Log: add todo entry with new hex ID; note the c1 review deferral (user 2026-11-15) on the c1 todo item; `graph_add_memory` for the four user decisions.
1. Tests first for `profile_ohc.py` (uniform water gives exact mean in all three layers; gap and coverage rules; QC filter; one row per cast). See them fail. Write module. See them pass.
2. Build the three per-cast layer tables for 2015. Report cast and float counts per layer and per window, and coverage losses. STOP and report if any layer has under about 100 casts in a typical window.
3. Tests first for `kernel_evaluation.py`:
   - `FieldLengthscaleKernel` with a constant column equals sklearn RBF with matching scales; symmetric, positive definite, diagonal 1; time decay in days.
   - float-out split never puts one float on both sides; spatial blocks disjoint; k-fold covers all casts once.
   - synthetic field drawn from a known kernel: recovered scale within tolerance; held-out coverage of the 68% interval near 0.68; a deliberately over-flexible model shows a larger train/test gap.
   - smoothed field excludes held-out casts.
   Fail, implement, pass.
4. Timing gate: one Source window, every model, one fold each. Project total run time. Under about 3 h local: run local. Over: show the user the projected local time and a Coiled estimate (workers x hours x rate, from the measured timing) and wait.
5. c1 run: `compute_profile_c1.py` on 2015. Rossby radius table + sanity numbers. If results look wrong (radius outside 5-100 km for most casts, or most casts NaN), STOP and report.
6. Full evaluation run, Source layer first, then Skin, Background. Verify after each layer: row counts = windows x models x schemes x folds, no silent fit failures (failures logged as rows, counted).
7. Gibbs double-checks: multi-start test, likelihood profiles, anisotropy-bound rerun.
8. Plots (load `dataviz` skill first). Every figure: plain-language title stating the finding, km and degC units, layer names with depths, caption line saying what was held out, colorblind-safe, one message per figure:
   1. Skill vs window mean, by layer, model, scheme (dot + interval across windows).
   2. How optimistic the old protocol was: V0 vs V2 vs V1 vs V3 for Matern and Gibbs.
   3. Calibration: interval coverage vs nominal, by model and layer.
   4. Overfitting: train vs held-out error along the ladder, parameter count on the axis.
   5. Error through 2015 per model, per layer.
   6. Fitted length scales in km through 2015, bounds shaded, bound hits marked.
   7. d_0: spread across folds and the multi-start result.
   8. Rossby radius map (km) with cast locations; radius vs latitude with the 1/f curve.
   9. Rossby kernel vs controls (R1, R0, G0, G1, M2), by layer.
   10. Real-kernel maps for one typical window and the August window, best Matern-family vs best Gibbs-family vs Rossby, mean and 1-sigma (reuse `predict_maps` pattern from `fitted_kernel_maps.py`).
   Open each PNG and check it reads correctly before reporting.
9. Write `argo_claude_actions/2026-11-15_kernel_redo_results.md`: verdict table for each old conclusion, accuracy, parsimony, Rossby concept verdict against the pass conditions, limits, what it implies for the heat-content maps and the trend. Full file paths for every artifact.
10. Final checks: full test suite from repo root (baseline 185 passed), ruff, `ast` check that every new function has a docstring and full type hints. Update todo, recentactions, CONTEXT.md. No commit unless asked.

## Verification

- `conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud -q` from repo root: 185 + new tests pass.
- Synthetic recovery tests pass (Step 3) before any real-data number is trusted.
- V0 replay on casts reproduces the qualitative old picture (Gibbs ahead on RMSRE); if not, investigate before interpreting the honest schemes.
- Row-count and failure-count checks per layer (Step 6).
- Every reported number traceable to a CSV in `AEResults/aelogs/kernel_redo_2015/`; every figure opened and inspected.

## Not in this plan

2010-2020 extension; coarser time windows; changes to the binned pipeline or its calibration loop; public page edits; the user's solver review (stays on todo); layer-mean heat content series and trend (next plan, once a kernel is chosen on this evidence).

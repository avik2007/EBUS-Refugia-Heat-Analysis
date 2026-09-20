# Plan: Spatial moving-window GP pilot (Kuusela & Stein style) vs Gibbs, small boxes

## Context
Gibbs d_0 is unidentified per window (CV 0.57-0.76 over 2010-2020). Goal: tell whether coast-vs-offshore length scales
truly differ (undercurrent vs CCS / coast vs gyre) using locally stationary GPs fit by ML in small spatial boxes,
Gaussian noise only (Student-t Laplace rejected as unstable). git cleanup is DONE (PR #10 merged, stale branches
deleted; `main` = b6bdb33). Local copy of this plan: `.claude/plans/spatial-window-gp-pilot.local.md` (untracked).

## Step 0 sizing result (done, read-only, S3 parquets 2010-2020, Source d150_400)
One year is far too thin: 2015 has 1383 binned rows, +-2 deg box in a 45 d window = median 13 bins / 3 floats.
Pooling the same seasonal window over 11 years (years = independent replicates, exactly Kuusela's device):

| half-width | window | median bins | frac boxes >=50 bins | median floats-years |
|---|---|---|---|---|
| 1.0 deg | 45 d | 21 | 0.02 | 7 |
| 1.0 deg | 90 d | 40 | 0.36 | 9 |
| 1.5 deg | 45 d | 46 | 0.44 | 13 |
| 1.5 deg | 90 d | 90 | 0.83 | 17 |
| 2.0 deg | 45 d | 77 | 0.77 | 21 |
| 2.0 deg | 90 d | 152 | 0.90 | 26 |

Decision (user asked for 1-2 deg): use half-width 1.5 deg (3 deg box) with 90 d and half-width 2.0 deg (4 deg box)
with 45 d as the two pilot configs; half-width 1.0 is dropped (underdetermined for ~5 parameters). Caveat: time_bin
origin gives 2015 bin 5840 = 2014-12-28, so day-of-year in the sizing was off by ~4 d (irrelevant for sizing; the
driver must use `time_bin` directly / same convention as `analyze_rolling_correlations`).

## Facts about existing code (verified)
- `GibbsKernel` spatial part is squared-exponential (`argoebus_gp_physics.py` ~296-298); comment says Matern-0.5-like.
  Gibbs = signal kernel; noise = separate `WhiteKernel`.
- `analyze_rolling_correlations` (`:1332`): time-only windows (45 d/step 10 d), whole domain; kernel_type rbf|matern0.5|gibbs;
  `cv_details` pkl is an EMPTY dict (per-point residuals not saved).
- Domain lat 30.25-47.75, lon -134.75 to -116.75; only 11% of bins < 100 km from coast, 30% < 200 km.

## Steps (announce, execute, confirm, one at a time; test first)
S1. [branch OK GIVEN: `feat/spatial-window-gp` from main] Create branch. Log Step 0 table + the RG-mean correction to
    recentactions/lessons/CLAUDE.md. First commit: stale notes (`CONTEXT.md`, memory branch name) + these logs.
S2. Test-first, new file `ArgoEBUSCloud/test_local_window_gp.py`: (a) box selection returns bins within +-half-width and
    window, pooled across years; (b) fit on synthetic replicates recovers known lat/lon/time scales within tolerance;
    (c) shared-theta likelihood = sum of per-year `log_marginal_likelihood`; (d) reproducible KFold (seed 42).
S3. Implement `analyze_local_window_gp(region, lat_step, lon_step, time_step, depth_range, ...)` appended to
    `argoebus_gp_physics.py` (common pipeline signature; existing functions and Gibbs untouched). Per centre on a coarse
    grid (2 deg spacing) and window start: pool box bins across years; fit stationary Matern-0.5 (space+time, anisotropic
    lat/lon) + WhiteKernel by maximizing the SUM of per-year LMLs with shared theta (scipy L-BFGS-B on log params,
    reuse sklearn `GaussianProcessRegressor.log_marginal_likelihood`); 10% KFold CV inside boxes; record theta_lat,
    theta_lon, theta_t, phi, noise, lml, n_bins, n_years, RMSRE, std_z, dist_to_coast of centre, to audit CSV;
    SAVE per-point CV residuals/sigmas (new, needed for kurtosis).
S4. Configs: `configs/californiav3/californiav3_localgp_d150_400_h1p5_w90.yaml` and `..._h2p0_w45.yaml`; validate with
    `aebus_cli.py validate`; run locally (no AWS; parquets read from S3 read-only).
S5. Comparison + heavy-tail check: same layer/period vs existing Gibbs 3D audit CSVs (rmsre, std_z, per-window DM/HLN via
    existing `vertical_delta_analysis.py`/DM tools); pooled standardized-residual kurtosis + QQ-minus-identity + 68/95/99%
    coverage; report implied correlation at fixed lags (not raw theta) per Kuusela.
S6. Physical read: local theta_lon/theta_lat vs distance-to-coast, coastal (<150 km) vs offshore boxes. If consistently
    different -> propose Gibbs with d_0 FIXED at empirical boundary; if not -> d_0 has nothing to identify. Stop and
    report; robust EM noise (per-point `alpha` weights (nu+1)/(nu+r^2/sigma^2)) only if kurtosis warrants, separate approval.
S7. Log to `AE_claude_recentactions.md`/todo, commit on branch, push, PR (main is protected). Deletions/new branches need OK.

## Logging rule (user directive 2026-09-19)
After EACH step S1-S7 finishes (not at the end), before starting the next: append a dated entry to
`argo_claude_actions/AE_claude_recentactions.md` (what was done, evidence: test output / numbers / file paths) and update
`argo_claude_actions/AE_claude_todo.md` (forward-looking only: mark done items out, add newly found items). Also update
lessons if corrected (this turn: "did not verify RG-mean claim against code" -> `AE_claude_lessons.md` + CLAUDE.md).

## Success criteria (must be evidenced, not assumed)
- pytest (repo root) green incl. new tests. Recovery test: known synthetic scales recovered.
- Pilot outputs saved (`AEResults/aelogs/`, plots in `AEResults/aeplots/`) with printed comparison table.
- Answer to: do coastal vs offshore length scales differ, and does local-stationary beat Gibbs on RMSRE/std_z (with DM p).

## Risks
- Pooling years assumes iid replicates. We do NOT use an RG mean (verified: `climatology_source` in `config_schema.py:205`
  is only a label; the GPR sees `ohc_per_m` after `StandardScaler`, i.e. a per-window constant mean). In the local driver
  the mean is removed PER BOX (scaler fit on the pooled box data, all years), so interannual mean shifts (2014-16 warm
  blob/El Nino) stay in the signal and act as extra variance. Sensitivity to per-year vs per-box mean removal is reported.
- 90 d windows with time in the kernel blur seasonality; ~5 params on 50-150 bins is still modest (report n_bins).
- Fit cost: ~centres x windows x 11-year LML evals; estimate runtime on 1 box before the full grid.

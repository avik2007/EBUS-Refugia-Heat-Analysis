# AGU story outline: GPR on Argo, Blob case study, three layers

## Context
User asked (2026-10-15) what story to tell at AGU. Direction chosen by the user: the overall idea is GPR on Argo data, with room
to add other information. The case study is the 2014-16 Blob. The three-layer goal (Skin / Source / Background) stays
visible throughout. Methods, meaning how the GPR is trained, get real weight.

## Working titles
- "Following the Blob down: Gaussian-process maps of Argo heat content in three layers of the California Current"
- "Where does surface heat go? GPR on sparse Argo floats through the 2014-16 Blob"

## Outline
**1. Hook / motivation**
- California Current upwelling draws water from 150-400 m. If that source water warms, upwelling delivers heat to the
  coast and the ecosystem ("stealth warming").
- Satellites see the surface. Argo is the only routine subsurface sampler, and it is sparse here: 20-37 floats per 45-day window.
- Question: during the Blob, did the heat stay in the Skin layer or reach the Source layer? Long-term question: is the
  Source layer warming faster than the Background layer?

**2. Data and design**
- Argo profiles, California Current, 2010-2020. The Blob years sit in the middle, with before and after for context.
- OHC per metre in three layers: Skin 0-100 m (atmosphere-driven), Source 150-400 m (upwelling source water),
  Background 500-1000 m (deep control).
- 0.5 deg bins. Float-census map shows where the data actually are.

**3. Methods: how we train the GPR (centrepiece). Three kernels, presented as successive attempts.**
- Shared setup: 3D GP over lat, lon and time, in 45-day rolling windows, with a standardised OHC target. Hyperparameters
  come from maximising the log marginal likelihood in each window. Validation: k-fold plus leave-one-float-out, scored on
  RMSRE and Std-Z calibration. Kernels are compared with the DM / HLN test.
- Attempt 1, Matern (stationary): the baseline. One lengthscale everywhere. Calibration breaks when the ocean changes
  regime (Blob Z spikes).
- Attempt 2, Gibbs (nonstationary; lengthscale changes with distance from the coast): an improvement. RMSRE drops 18-27%
  and calibration tightens (Background Std-Z 1.72 +/- 2.63 -> 0.97-1.00). But the solution is unstable: the coast-transition
  distance d_0 scatters from window to window (CV 0.57-0.76), often sits at its bounds, and clamped fits sometimes beat
  free fits (local optima).
- Attempt 3, Rossby-radius kernel (in progress): a deliberately biased kernel. Its lengthscale prior comes from
  R_d = c1/f, computed from Argo stratification. Physics supplies the structure the data cannot identify. Aim: keep the
  Gibbs skill and fix its instability. The MLD / N2 groundwork is already checked against Holte (93.5% match).

**4. Case study: the Blob through depth**
- Map strip per layer: pre-Blob (2013), Blob peak (2014-15), El Nino (2015-16), recovery (2017).
- Time series of layer-mean OHC anomaly, three lines with GP uncertainty bands. Does the Source layer lag the Skin layer?
- Model breakdown as a detector: the stationary kernel's Z-scores spike as the Blob arrives (Background Z = 18.7,
  Sep 2015). The Gibbs kernel absorbs the spike.

**5. Back to the big question: Skin vs Source vs Background**
- The three-layer 2010-2020 record exists. Next is the Source-minus-Background trend and the smallest trend 11 years can detect.

**6. Adding other information (extensibility)**
- Satellite SST as a Skin-layer constraint and cross-check (OISST).
- Other inputs plug in as GP covariates or co-kriging, for example ship-based hydrography.
- The config-driven, reproducible pipeline keeps new inputs cheap to add.

**7. Takeaways**: three bullets, written once the Blob results are in.

---

# WORK PLAN (written 2026-10-15; NO CODE until the user approves this plan in full)

## Code facts this plan rests on (verified by reading the code 2026-10-15)
- F1. All GP fitting runs in `analyze_rolling_correlations` (`ArgoEBUSCloud/ebus_core/argoebus_gp_physics.py:1357`).
  Script 05 calls it (`05_ae_update_tomatern0.5.py:161`), and `runner.run_analysis` reaches script 05 through
  `_call_run_diagnostic_inspection` (`runner.py:166`). Data comes from one S3 parquet per calendar year; the compute is local (no Coiled).
- F2. **The existing snapshot PNGs are not the model's maps.** `plot_kriging_snapshot` (`:1806`) refits a 2D lat/lon RBF
  with a fixed "effective" lengthscale. For Gibbs that is the lengthscale at the window's median coast distance (`:1763-1772`).
  It is not the 3D Matern or Gibbs posterior. Poster maps must come from the real fitted GP.
- F3. **Std-Z is tuned on the test set.** With `auto_calibrate=True` (the default) the loop at `:1690-1723` rescales the noise
  until the TEST-split Std-Z sits in [0.9, 1.1], then reports that same Std-Z. So Std-Z ~0.97 is partly by construction, and
  RMSRE is scored on the same split that picked the noise.
- F4. The CV split is a single random 90/10 `train_test_split` over binned cells (`:1586`). No LOFO in the 3D path.
  LOFO exists only in the legacy 2D-RBF functions `generalized_cross_validation` (`:408`) and `validate_moving_window` (`:692`), which nothing calls.
- F5. Float ID per bin is `platform_number = 'first'` (`argoebus_thermodynamics.py:293-296`). A bin that holds 2+ floats is
  credited to one of them only, so LOFO grouping by bin is approximate.
- F6. `ohc_per_m` is energy density in J/m^3 (`argoebus_thermodynamics.py:287`). Snapshot colorbars say J/m^2 (`:1977`), which is wrong.
- F7. `cv_details` is returned empty (`{}`), so the saved `cv_details_*.pkl` holds nothing.
- F8. xarray 2025.6.1 + netCDF4 1.7.4 are already in `ebus-cloud-env`. Config schema `GPRBlock` (`config_schema.py:209`) has
  `kernel_type`, `window_size_days`, `step_size_days`, `run_suffix`; no field-export or CV-method options yet.

## Decisions the user must make before Phase 1 (science decisions go to Antigravity where marked)
- **D1 (Antigravity): anomaly baseline.** (a) Mean seasonal cycle from our own 2010-2020 Gibbs maps (needs all 11 years
  exported, i.e. the stretch runs become required). (b) Pre-Blob baseline, 2010-2013. (c) External climatology
  (Roemmich-Gilson); we do not use it today. Tradeoff: (a) is self-consistent but costs 18 more runs; (b) is cheap but short.
- **D2: case-study years.** 2013-2017 (pre-Blob, peak, El Nino, recovery; recommended) or 2014-2016.
- **D3: how to fix the test-set calibration (F3).** (a) Score CV with `auto_calibrate=False` (honest, may show Std-Z far
  from 1). (b) Nested: calibrate the noise on an inner validation split of the training data, score on the outer test.
  (c) Keep it, and label the current numbers "calibrated on test". Recommended: (b), plus report (a) beside it.
- **D4: LOFO hyperparameters.** (a) Fix hyperparameters from the full-window fit and refit only the posterior per fold:
  cheap, slightly optimistic because the held-out float helped choose them. (b) Re-optimise per fold: honest, about 25-37x
  the cost per window for Gibbs (finite-difference optimizer). Decide after the Phase 3 timing benchmark.
- **D5: "k-fold" meaning.** The ruling says LOFO + k-fold. Proposed: k-fold = random 5-fold over bins (interpolation
  score) and LOFO = leave-one-float-out (extrapolation score). Optional third: GroupKFold(5) by float.
- **D6: map grid.** Predict on a 0.5 deg grid at each window centre (time coordinate = 0), clipped to the region bounds.
  Land mask: the cartopy Natural Earth land polygon (already a dependency). Also mask cells far from any data, with the
  distance set by the posterior std threshold, decided on the first maps.
- **D7: branch.** This work is not Rossby work. Options: a new branch (needs explicit permission) or stay on `feat/rossby_deform_radius_gp`.
- **D8: Matern baseline runs.** 3D Matern-0.5 runs for the case-study years x 3 layers. Only 2015 Matern exists. Needed for
  "attempt 1" and for the Z-spike detector panel.

## Phase 0: abstract text (before the 20th, user-flagged deadline)
- 0.1 Claude drafts title + abstract text from the outline above, framed as methods + case study, with "in progress" wording for Rossby.
  No numbers that will change (F3), or numbers marked provisional. Saved to `ae_plans/agu2026/abstract_draft.md` (new dir).
- 0.2 User edits and submits. No code.

## Phase 1: tests first, then the GP field export (fixes F2)
- 1.1 Tests (new file `ArgoEBUSCloud/test_gp_field_export.py`), written before the implementation:
  - (a) Synthetic smooth field + noisy samples -> exported mean is within tolerance of the truth at grid nodes; the std is
    smaller near the samples than far away.
  - (b) Output shapes and coords: dims (window_center, lat, lon); vars `ohc_mean`, `ohc_std` in J/m^3.
  - (c) Default off: `results_df` is byte-identical to the current output and no file is written (guards existing runs and tests).
  - (d) Gibbs path: grid points get `dist_to_coast_km` from `ae_utils.calculate_dist_to_coast` and the same local-km
    projection (`_lonlat_to_local_km`) with the window's own lat/lon centre.
  - (e) Area-mean: the exported layer-mean equals w^T mu and its variance equals w^T Sigma w on a tiny analytic case
    (w = cos(lat) area weights over ocean cells).
- 1.2 New function `predict_window_field(gp, scaler_y, grid_lat, grid_lon, window_ctx) -> dict` in `argoebus_gp_physics.py`.
  It builds grid features exactly as the training features were built (StandardScaler for Matern; km projection +
  dist-to-coast column for Gibbs; time_scaled = 0) and returns mean, std, area-mean and area-mean std in physical units.
  It uses the full posterior covariance for the area-mean variance, because summing per-cell std ignores correlation.
  Full docstring and type hints.
- 1.3 `analyze_rolling_correlations` gets one new param, `field_grid: dict | None = None` (default None means no change).
  When it is set, the loop calls `predict_window_field` after the final fit and collects the outputs. The return
  signature stays the same; fields go into the `cv_details` dict (currently empty, F7) under a `fields` key, to avoid
  breaking callers. **Alternative needing a decision:** a third return value (cleaner, but touches script 05 and the tests).
- 1.4 Script 05 `run_diagnostic_inspection`: when fields are present, write `AEResults/aelogs/<run_id>/fields_<run_id>.nc`
  (xarray) with attrs: run_id, kernel_type, config hash, units. Add the layer-mean series as columns in the audit CSV.
- 1.5 Config: `GPRBlock.save_fields: bool = False` in `config_schema.py`, threaded through `runner.run_analysis` ->
  script 05. Update `configs/README.md`. The schema stays at version 1 (additive field with a default).
- 1.6 Fix the J/m^2 label to J/m^3 (`:1977`) only if the user OKs it. It is a one-line, out-of-scope fix.
- 1.7 Run the full suite from the repo root: baseline 142 passed. The signature-drift test must still pass.

## Phase 2: tests first, then LOFO + k-fold for the 3D rolling windows (fixes F3/F4; follows the HARD RULING)
- 2.1 Tests (new file `ArgoEBUSCloud/test_window_cv.py`):
  - (a) LOFO never puts a held-out float's bins in train.
  - (b) Random k-fold covers every bin exactly once.
  - (c) On synthetic data with float-coherent signal, LOFO RMSRE >= random k-fold RMSRE (the expected direction).
  - (d) Calibration under the D3 choice never sees outer-test bins.
  - (e) Scores are finite with few floats (fallback when a window has < 3 floats: skip LOFO and record NaN).
- 2.2 New function `score_window_cv(X, y, groups, kernel_factory, method, ...) -> dict` (RMSRE, Std-Z, n_folds,
  n_heldout) in `argoebus_gp_physics.py`. It reuses `_build_kernel`-equivalent construction. `_build_kernel` is a
  closure inside the loop today, so it gets lifted to module level with the same behaviour (only if the user OKs that
  refactor; otherwise the factory is passed in).
- 2.3 `analyze_rolling_correlations` gets a new param, `cv_methods: tuple[str, ...] = ()` (default empty = unchanged).
  It adds audit columns `rmsre_lofo`, `std_z_lofo`, `rmsre_kfold`, `std_z_kfold`, `n_floats_lofo`. The existing
  `rmsre` / `std_z` columns stay as they are, for continuity.
- 2.4 Config `GPRBlock.cv_methods: list[Literal["lofo","kfold"]] = []` + thread-through, as in 1.5.
- 2.5 Diagnostic (read-only, scratch script with docstrings): fraction of bins holding 2+ floats (F5) for 2013-2017,
  from raw profiles if cheap. If it is above ~5%, flag it before trusting LOFO.
- 2.6 Before the runs, add tests for `compare_kernels.py` (todo [4bd0c8a]): a synthetic test where one forecast is
  known to be better -> DM/HLN rejects; with equal forecasts -> no rejection.

## Phase 3: runs (local compute; data read from S3, GET cost only; no Coiled)
- 3.1 Timing benchmark: one Gibbs window + one Matern window, with fields + LOFO + k-fold, 2015 Source. Record the fit,
  CV and prediction time. This sets D4 and the run budget. Report to the user before launching.
- 3.2 Configs: copy `configs/californiav3/californiav3_<year>_<layer>_gibbs_lml.yaml` -> `..._gibbs_agu.yaml` with
  `save_fields: true`, `cv_methods: [lofo, kfold]`, `run_suffix: "_timelsfix_agu"`. Matern copies come from the 2015
  Matern config, with the same settings. 2013-2017 x 3 layers x 2 kernels = 30 configs.
  Each is checked with `aebus_cli.py validate` first.
- 3.3 Runs: `aebus_cli.py analyze <cfg>` for each one, launched in batches. Every run is logged in `run_registry.jsonl`
  via the existing manifest code.
- 3.4 Stretch (if D1 = a, or time allows): Gibbs for 2010-2012 and 2018-2020, 18 more runs.

## Phase 4: poster figures (new tracked script `ArgoEBUSCloud/agu2026_figures.py`; the dataviz skill is loaded before any chart code)
- P1 Data: float census map + floats per window (reuses `AEResults/aeplots/float_census_california/` data).
- P2 Design: three-layer schematic with MLD / pycnocline seasonal range (from `rossby_profiles_2015/` numbers).
- P3 Attempts 1-2: Matern vs Gibbs per layer, LOFO and k-fold side by side (RMSRE, Std-Z), DM/HLN verdict.
- P4 Gibbs instability: d_0 scatter 2010-2020 (reuses `d0_distribution_multiyear_stats.csv`) + the LML-sweep example (`aelogs/d0_lml_sweep/`).
- P5 Attempt 3 teaser: R_d = c1/f idea + N^2 maps (`rossby_profiles_2015/map_N2_*.png`), labelled "in progress".
- P6 Blob map strip: 3 layers x 4 epochs, OHC anomaly (D1 baseline) from the `fields_*.nc` files; high-std cells hatched.
- P7 Layer-mean anomaly time series 2013-2017, 3 lines with area-mean posterior std bands; lag annotation if the data show one.
- P8 Detector: Matern vs Gibbs Std-Z time series per layer, with Blob windows shaded.
- Every figure function: docstring + type hints; reads only saved CSV/nc; writes to `AEResults/aeplots/agu2026/`.
- Antigravity review of P6-P8 (science read) before poster text is final.

## Phase 5: poster assembly (user-led, Claude helps)
- Layout follows the outline sections 1-7. Takeaways are written from P3, P6, P7 and P8.
- Fact check: every number on the poster is traced to a CSV / nc + manifest. Guardrail list (above) re-checked.

## Timeline (today 2026-10-15; meeting 7-11 Dec; print/upload ~30 Nov)
| Week | Dates | Work |
|---|---|---|
| 1 | 15-21 Oct | Phase 0 abstract (before the 20th); decisions D1-D8; Phase 1 tests + implementation |
| 2 | 22-28 Oct | Phase 2 tests + implementation; 2.5 diagnostic; 2.6 `compare_kernels` tests |
| 3 | 29 Oct-4 Nov | 3.1 benchmark -> D4; 3.2-3.3 runs (30) |
| 4 | 5-11 Nov | Phase 4 figures P1-P8; Antigravity review |
| 5 | 12-18 Nov | Poster draft; stretch runs 3.4 |
| 6 | 19-25 Nov | Revisions, fact check |
| 7 | 26 Nov-2 Dec | Final, print / upload |

## Protocol (from CLAUDE.md)
Approve the full plan first. Announce every step before doing it. Log each finished step to `AE_claude_recentactions.md`
and update `AE_claude_todo.md` (new items get hex IDs). Stop on anything unexpected. No new branch, no deletes, no
commit/push unless asked.

## Verification
- Phases 1-2: new tests pass, plus the full suite from the repo root (>= 142 passed + new tests), plus ruff clean on the touched files.
- Field export sanity: on 2015 Source, the exported Gibbs mean at the bins equals `gp.predict` at those bins; maps eyeballed
  against the raw binned values; area-mean series against a plain binned area-mean (no GP).
- LOFO sanity: LOFO RMSRE >= random-bin RMSRE on real windows (if not, investigate before reporting).
- Every poster number reproducible from `run_registry.jsonl` manifests.

# Snapshot fix: real fitted kernel, fit window, km (2026-11-14, task [a90c2e7])

User order 2026-11-14: "Fix the snapshot code", "I will be checking it". Decisions (AskUserQuestion,
2026-11-14): move the tested rebuild code into ebus_core; refuse 2D-only results with an error.

## Success criteria
- `plot_kriging_snapshot` draws the real fitted Matern 0.5 or Gibbs kernel: its mean/sigma equal
  `predict_maps` on the same window (test).
- It slices the fit window `[window_start, window_start + window_size_days)`; no 90 d default (test).
- 2D-only results and unknown kernels raise ValueError; Gibbs without settings raises (tests).
- Length scales shown in km (title), never degrees (test).
- `plot_real_kernel_maps.py` tests still pass unchanged; full suite >= 177 + new tests.

## Steps
1. New `ArgoEBUSCloud/ebus_core/fitted_kernel_maps.py`: move `MapGrid`, `window_slice`,
   `build_matern_model`, `build_gibbs_model`, `ocean_mask`, `make_map_grid`, `predict_maps` verbatim
   from `plot_real_kernel_maps.py`. That script imports them back, so its tests need no change.
2. Tests first: `ArgoEBUSCloud/test_kriging_snapshot.py` (RED against the old RBF function).
3. Rewrite `plot_kriging_snapshot` (`ebus_core/argoebus_gp_physics.py`): new keyword args
   `kernel_type`, `window_size_days` (required), `gibbs_params`; drops `feature_cols`, `target_col`,
   `time_col`, which the rebuild fixes to the parquet columns. Predicts at window centre on a full
   layer grid; color limits from ocean cells. Lazy import of fitted_kernel_maps (it imports this module).
4. Caller `05_ae_update_tomatern0.5.py`: pass `kernel_type`, `gibbs_params`, `window_size_days=45`.
   Old 2D callers 03/04/06 are left as is and now fail at the call (user choice).
5. Verify: new tests GREEN, full suite, ast docstring/type-hint check, ruff.

## Known risk, not changed
05 saves snapshots before the audit CSV, so any snapshot error loses that run's fit. Flag to user.

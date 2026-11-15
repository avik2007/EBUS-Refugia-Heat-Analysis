# Real-Kernel Matern vs Gibbs Comparison Maps Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** APPROVED 2026-11-03, scoped by user: "Just do this for 1 month, August 2015." Todo [d4a17f3].

**Scope change (overrides the 102-figure wording below):** one window per layer, the one whose centre is nearest 2015-08-15 (same convention as `06_ae_plot_august2015.py`), so 3 figures. Replay covers the plotted window only; all 204 were already proven in the feasibility check. Adds `select_window` and `window_title`, and a `target_date: str` entry-point param. D1 = all bins in window (recommended option; user did not choose). D2 is moot with one window per layer.

**Goal:** One 2x2 figure per rolling window and layer (rows Matern, Gibbs; columns prediction, 1-sigma), californiav3 2015, drawn with the real fitted kernels, shared colorscales, same time window.

**Architecture:** New standalone tool reads existing audit CSVs and binned parquets, rebuilds each fitted GP without refitting, proves the rebuild against the audited scores, and only then renders. No pipeline code changes. `plot_kriging_snapshot` and existing snapshot PNGs stay as they are.

**Tech Stack:** Python 3.10 in `ebus-cloud-env`, scikit-learn GP, `GibbsKernel`, cartopy, shapely 2.1.2, pandas, S3 parquet read.

**Spec:** User request 2026-11-03: "Comparison between Matern and Gibbs, shared colorscales, same time window and California v3 if possible. Both prediction and uncertainty."

## Feasibility evidence (done, read-only, 2026-11-03)

- Probe (scratchpad, ephemeral) replayed all 204 fits (34 windows x 3 layers x 2 kernels) from audit CSV values at `optimizer=None`, with the pipeline's split. Worst differences from audit: |dRMSRE| 3.88e-15, |dStdZ| 1.19e-11. Bin counts matched in every window. So the CSV fully determines each fitted GP. CV pickles are empty, so they add nothing.
- 0.25 deg grid = 5,040 cells. Fit + predict took 0.04 s (Matern) and 0.11 s (Gibbs) on one Source window. Coast distance for the grid took 0.6 s and reproduces the parquet's stored distance to 2.27e-13 km.
- All real windows have 140-215 bins. 50m land shapefile is cached locally, so no download.
- Scope limit: Matern v3 exists for 2015 only. Other years would need new Matern fits, out of scope here.

## Decisions for the user

- **D1, data conditioning.** (a) RECOMMENDED: condition each map on all bins in the window, as existing snapshots do; every plotted marker informs the map. Hyperparameters still come from the 90% training split. (b) Condition on the exact 90% training split: the map equals the validated GP, but an arbitrary 10% of plotted data is ignored.
- **D2, colorscale scope.** (a) RECOMMENDED: each figure has its own limits, shared between the two kernels; best contrast for kernel differences, but colors are not comparable across dates. (b) One set of limits per layer across all 34 windows; dates become comparable and frames can be flipped through, at the cost of contrast. If (b): `shared_limits` runs in a first pass over all windows of the layer, and `plot_window_comparison` receives those limits.

## Global Constraints

- Run everything with `conda run -n ebus-cloud-env python ...`, from the repo root.
- Every function has a docstring (purpose, why, inputs with physical units, output) and full type hints. Module docstring carries STATUS/USAGE, method, caveats. Tests included.
- First five params of the entry point are exactly `region, lat_step, lon_step, time_step, depth_range`. No module-level constants.
- No pipeline changes: `argoebus_gp_physics.py`, `runner.py`, configs untouched.
- No new branch (stay on `feat/rossby_deform_radius_gp`), no deletes, no commits unless the user asks.
- Paths traverse up from `ArgoEBUSCloud/`: `os.path.join(base_dir, "..", "AEResults", ...)`.
- Announce each step before doing it. After each task, log to `AE_claude_recentactions.md` and update `AE_claude_todo.md`.
- Costs: local CPU, plus S3 reads of 3 existing small parquets (about 1,400 rows each). No Coiled, no ingest.

## Review Focus

- Land cells stretching the shared limits: land cells get predictions and are hidden on the map, so they must not set color limits. Pinned by `test_shared_limits_ignore_land_cells`.
- sklearn clone silently dropping fitted Gibbs values: `fit` rebuilds the kernel from constructor args, so values set on live attributes vanish and the map shows init values. Pinned by `test_gibbs_fitted_values_survive_sklearn_clone`.
- Wrong run paired, such as the pre-fix `3dgibbs_w45` folder: the replay gate must refuse to render. Pinned by `test_assert_replay_ok_raises_above_tolerance`.
- Kernel quietly acting stationary, which is the exact fault in the existing snapshots: pinned by `test_predict_maps_gibbs_is_nonstationary`.
- Window present in only one audit: must raise, not pair the wrong dates. Pinned by `test_check_windows_match_raises_on_mismatch`.

---

### Task 1: Rebuild fitted GPs and prove them against the audit

**Files:**
- Create: `ArgoEBUSCloud/plot_real_kernel_maps.py`
- Test: `ArgoEBUSCloud/test_real_kernel_maps.py`

**Interfaces:**
- Produces:
  - `check_windows_match(matern_audit: pd.DataFrame, gibbs_audit: pd.DataFrame) -> None`: raises `ValueError` if `window_start` or `n_bins` differ, or row counts differ.
  - `window_slice(df: pd.DataFrame, window_start: float, window_size_days: float) -> pd.DataFrame`: `time_bin` in `[start, start + size)`.
  - `build_matern_model(df_slice: pd.DataFrame, row: pd.Series, window_size_days: float) -> tuple[np.ndarray, Kernel, StandardScaler]`
  - `build_gibbs_model(df_slice: pd.DataFrame, row: pd.Series, gibbs_cfg: dict[str, float], window_size_days: float) -> tuple[np.ndarray, Kernel]`
  - `replay_audit_scores(X: np.ndarray, y: np.ndarray, kernel: Kernel, test_frac: float) -> tuple[float, float]`: returns `(rmsre, std_z)`.
  - `assert_replay_ok(table: pd.DataFrame, tol: float = 1e-9) -> None`: columns `window_center, kernel, rmsre_audit, rmsre_replay, std_z_audit, std_z_replay`; raises `ValueError` naming the worst window.

Logic the code must follow, taken from `analyze_rolling_correlations` (`argoebus_gp_physics.py:1528-1578`, `:1657-1659`, `:1691-1701`):
- Target: `StandardScaler` on `ohc_per_m` over the whole slice. Kernel: `ConstantKernel(1.0, "fixed") * spatial + WhiteKernel(noise_val, "fixed")`. GP: `optimizer=None, alpha=0.0`.
- Split: `train_test_split(X, y_scaled, test_size=test_frac, random_state=42)`; `test_frac` = 0.1.
- Time: `(time_bin - window_center) / (window_size_days / 2)`.
- Matern X: `StandardScaler` on `[lat_bin, lon_bin]` over the slice, plus time. Length scales: `[scale_lat_bin / scaler.scale_[0], scale_lon_bin / scaler.scale_[1], scale_time_bin / half_window]`. `Matern(nu=0.5)`, bounds fixed.
- Gibbs X: `_lonlat_to_local_km` centred at the slice mean, plus time, plus `dist_to_coast_km` last. `GibbsKernel(l_min_km, l_max_km, d_transition_init_km=row.d_transition_km, k_steepness_init=row.k_steepness, anisotropy_lat_lon_ratio=row.anisotropy_ratio, time_ls_init_days=row.time_ls_days, window_size_days=window_size_days, mode="3D")`. Fitted values MUST go through these constructor args.

- [ ] **Step 1: Write the failing tests** in `ArgoEBUSCloud/test_real_kernel_maps.py`, with a helper `_synthetic_df()` returning about 80 bins (`lat_bin` 32-46, `lon_bin` -135 to -120 on a 0.5 deg grid, `time_bin` 6000-6040 at 10 d, smooth `ohc_per_m` near 3e7 plus seeded noise, `dist_to_coast_km` = `(-120 - lon_bin) * 85`).

```python
def test_gibbs_fitted_values_survive_sklearn_clone():
    row = pd.Series({"window_center": 6022.5, "d_transition_km": 264.5, "k_steepness": 0.0126,
                     "anisotropy_ratio": 1.0, "time_ls_days": 200.0, "noise_val": 0.1})
    df = _synthetic_df()
    X, kernel = build_gibbs_model(df, row, {"l_min_km": 100.0, "l_max_km": 400.0}, 45.0)
    y = StandardScaler().fit_transform(df[["ohc_per_m"]].values).flatten()
    fitted = GaussianProcessRegressor(kernel=kernel, optimizer=None, alpha=0.0).fit(X, y).kernel_.k1.k2
    assert fitted._d0 == pytest.approx(264.5)
    assert fitted._k == pytest.approx(0.0126)
    assert fitted._anisotropy_ratio == pytest.approx(1.0)
    assert fitted._time_ls == pytest.approx(200.0)

@pytest.mark.parametrize("kernel_type", ["matern0.5", "gibbs"])
def test_rebuild_reproduces_pipeline_scores(kernel_type):
    # Run analyze_rolling_correlations(mode="3D", window_size_days=45, step_size_days=10, auto_tune=True)
    # on _synthetic_df(), rebuild each returned row, replay on the window slice:
    assert abs(rmsre - row["rmsre"]) < 1e-9
    assert abs(std_z - row["std_z"]) < 1e-9

def test_check_windows_match_raises_on_mismatch():
    good = pd.DataFrame({"window_start": [1.0, 11.0], "n_bins": [150, 160]})
    check_windows_match(good, good)
    with pytest.raises(ValueError):
        check_windows_match(good, good.iloc[:1])
    with pytest.raises(ValueError):
        check_windows_match(good, good.assign(n_bins=[150, 161]))

def test_assert_replay_ok_raises_above_tolerance():
    table = pd.DataFrame({"window_center": [6022.5], "kernel": ["gibbs"], "rmsre_audit": [0.04],
                          "rmsre_replay": [0.04], "std_z_audit": [1.0], "std_z_replay": [1.0]})
    assert_replay_ok(table)
    with pytest.raises(ValueError, match="6022.5"):
        assert_replay_ok(table.assign(rmsre_replay=[0.05]))
```

- [ ] **Step 2: Run tests, confirm they fail.** Run: `conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud/test_real_kernel_maps.py -q`. Expected: import error for the missing module.
- [ ] **Step 3: Implement the six functions** in `ArgoEBUSCloud/plot_real_kernel_maps.py`, including the module docstring.
- [ ] **Step 4: Run tests, confirm they pass.** Same command. Expected: all pass.

### Task 2: Grid, real-kernel prediction, shared limits

**Files:**
- Modify: `ArgoEBUSCloud/plot_real_kernel_maps.py`
- Test: `ArgoEBUSCloud/test_real_kernel_maps.py`

**Interfaces:**
- Consumes: Task 1 builders.
- Produces:
  - `class MapGrid(NamedTuple)`: `lat: np.ndarray` (deg, 2D), `lon: np.ndarray` (deg, 2D), `dist_km: np.ndarray` (2D), `is_ocean: np.ndarray` (bool, 2D).
  - `ocean_mask(lat: np.ndarray, lon: np.ndarray) -> np.ndarray`: `shapely.contains_xy` against Natural Earth `physical/land/50m`; True on ocean.
  - `make_map_grid(df: pd.DataFrame, grid_res: float) -> MapGrid`: full-layer `lat_bin`/`lon_bin` extent with `np.arange`, as the existing snapshot does; distance from `calculate_dist_to_coast`. One grid per layer, so both kernels and all windows share it.
  - `predict_maps(df_slice: pd.DataFrame, row: pd.Series, kernel_type: str, gibbs_cfg: dict[str, float], grid: MapGrid, window_size_days: float) -> tuple[np.ndarray, np.ndarray]`: mean and 1-sigma in J/m^3, grid shape. Grid time = 0 (window centre).
  - `shared_limits(means: list[np.ndarray], sigmas: list[np.ndarray], is_ocean: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]`: mean `(min, max)` over ocean cells of all inputs; sigma `(0.0, max)` over ocean cells.

Sigma is sklearn's `return_std`, which includes the fitted `WhiteKernel` noise. That is the quantity Std-Z validated, and the existing snapshots do the same.

- [ ] **Step 1: Write the failing tests.**

```python
def test_ocean_mask_separates_pacific_from_nevada():
    result = ocean_mask(np.array([35.0, 39.0]), np.array([-130.0, -117.0]))
    assert result.tolist() == [True, False]

def test_shared_limits_ignore_land_cells():
    is_ocean = np.array([True, True, False])
    mean_lim, sigma_lim = shared_limits(
        [np.array([1.0, 2.0, 99.0]), np.array([1.5, 3.0, -99.0])],
        [np.array([0.2, 0.3, 50.0]), np.array([0.1, 0.4, 60.0])], is_ocean)
    assert mean_lim == (1.0, 3.0)
    assert sigma_lim == (0.0, 0.4)

@pytest.mark.parametrize("kernel_type", ["matern0.5", "gibbs"])
def test_predict_maps_honours_training_data_at_window_center(kernel_type):
    # All bins at time_bin == window_center, noise_val = 1e-6, grid cells placed on the bins:
    assert np.allclose(mean, y, rtol=1e-3)
    assert sigma.max() < 0.01 * y.std()

def test_predict_maps_gibbs_is_nonstationary():
    # Train on two bins, one with dist_to_coast_km = 50 and one = 1000. d_transition_km = 300,
    # k_steepness = 0.05, so lengthscale is l_min nearshore and l_max offshore. Query each bin
    # shifted 1 deg north with its own distance:
    assert sigma_offshore < sigma_nearshore
```

- [ ] **Step 2: Run tests, confirm the new ones fail.** Run: `conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud/test_real_kernel_maps.py -q`. Expected: new tests fail on missing names.
- [ ] **Step 3: Implement the functions above.**
- [ ] **Step 4: Run tests, confirm they pass.** Same command. Expected: all pass.

### Task 3: Figure, entry point, real run

**Files:**
- Modify: `ArgoEBUSCloud/plot_real_kernel_maps.py`
- Test: `ArgoEBUSCloud/test_real_kernel_maps.py`
- Output (gitignored): `AEResults/aeplots/kernel_compare_maps/<run_id>/compare_<run_id>_day<int(window_center)>.png`, `AEResults/aelogs/kernel_compare_maps/<run_id>_replay_check.csv`

**Interfaces:**
- Consumes: Tasks 1-2.
- Produces:
  - `plot_window_comparison(grid: MapGrid, maps: dict[str, tuple[np.ndarray, np.ndarray]], df_slice: pd.DataFrame, mean_limits: tuple[float, float], sigma_limits: tuple[float, float], title: str) -> plt.Figure`: `maps` keys are `"Matern 0.5"` and `"Gibbs"`.
  - `plot_real_kernel_maps(region: str, lat_step: float, lon_step: float, time_step: float, depth_range: tuple[int, int], date_start: str, date_end: str, matern_suffix: str, gibbs_suffix: str, gibbs_config_path: str, window_size_days: float = 45.0, grid_res: float = 0.25, test_frac: float = 0.1) -> pd.DataFrame`: returns the replay table.
  - `main() -> None`: runs californiav3, 0.5, 0.5, 10.0, 2015-01-01 to 2015-12-31, for the 3 pairs below.

| depth_range | matern_suffix | gibbs_suffix | gibbs config |
|---|---|---|---|
| (0, 100) | `3dmatern_w45_3dmatern_w45` | `3dgibbs_w45_timelsfix` | `configs/californiav3/californiav3_d0_100_gibbs_timelsfix.yaml` |
| (150, 400) | `3dmatern_w45_3dmatern_w45` | `3dgibbs_w45_timelsfix` | `configs/californiav3/californiav3_d150_400_gibbs_timelsfix.yaml` |
| (500, 1000) | `3dmatern_w45_3dmatern_w45` | `3dgibbs_w45_timelsfix_d1500` | `configs/californiav3/californiav3_d500_1000_gibbs_timelsfix.yaml` |

Entry point order: `get_ae_config` for `run_id` and bucket; read parquet; load both audits from `AEResults/aelogs/<run_id>_<suffix>/audit_<run_id>_<suffix>.csv`; read `gpr.kernel_gibbs` from YAML; `check_windows_match`; replay all windows; write replay CSV; `assert_replay_ok`; only then render.

Figure: 2 rows x 2 columns, PlateCarree, one colorbar per column spanning both rows. Same look as existing snapshots: `magma_r` and `Reds`, green bin markers, gridlines. Land drawn from the same 50m feature as the mask. Title gives depth range and actual dates, for example `150-400 m: 2015-06-02 to 2015-07-16`, from epoch 1999-01-01. Colorbar unit is `J/m³`: `ohc_per_m` is energy density (`argoebus_thermodynamics.py:287`), so the existing snapshots' `J/m²` label is wrong. That label is not changed in this plan.

- [ ] **Step 1: Write the failing tests.**

```python
def test_plot_window_comparison_shares_color_limits():
    fig = plot_window_comparison(grid, maps, df_slice, (2.5e7, 3.5e7), (0.0, 3e6), "150-400 m")
    meshes = [a.collections[i] for a in fig.axes for i in range(len(a.collections))
              if isinstance(a.collections[i], QuadMesh) and a.get_label() != "<colorbar>"]
    clims = [m.get_clim() for m in meshes]
    assert clims.count((2.5e7, 3.5e7)) == 2
    assert clims.count((0.0, 3e6)) == 2

def test_plot_labels_units_as_energy_density():
    fig = plot_window_comparison(grid, maps, df_slice, (2.5e7, 3.5e7), (0.0, 3e6), "150-400 m")
    labels = [a.get_ylabel() for a in fig.axes if a.get_label() == "<colorbar>"]
    assert len(labels) == 2
    assert all("J/m³" in label for label in labels)
```

- [ ] **Step 2: Run tests, confirm the new ones fail.** Run: `conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud/test_real_kernel_maps.py -q`. Expected: new tests fail on missing names.
- [ ] **Step 3: Implement `plot_window_comparison`, `plot_real_kernel_maps`, `main`.**
- [ ] **Step 4: Run tests, confirm they pass.** Same command. Expected: all pass.
- [ ] **Step 5: Real run.** Run: `conda run -n ebus-cloud-env python ArgoEBUSCloud/plot_real_kernel_maps.py`. Expected: exit 0, 102 PNGs (34 per layer), three replay CSVs with every difference under 1e-9.
- [ ] **Step 6: Look at the output.** Open one figure per layer, including Source `day6022`. Confirm both rows use one colorbar per column, land is masked, dates are right, and Gibbs shows coast-dependent structure. Report anything unexpected before going further.

### Task 4: Close-out

**Files:**
- Modify: `argo_claude_actions/AE_claude_recentactions.md`, `argo_claude_actions/AE_claude_todo.md`

- [ ] **Step 1: Docstring and hint check.** Parse both new files with `ast`; every function has a docstring and every signature is fully annotated. Expected: 0 missing.
- [ ] **Step 2: Lint.** Run: `uvx ruff@0.6.9 check ArgoEBUSCloud/plot_real_kernel_maps.py ArgoEBUSCloud/test_real_kernel_maps.py`. Expected: clean.
- [ ] **Step 3: Full suite from repo root.** Run: `conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud -q`. Expected: baseline (measured before Task 1) plus the new tests, 0 failures.
- [ ] **Step 4: Log.** Move [d4a17f3] to recentactions with evidence and paths.

## Science caveats to carry with these maps

Inherited from the fits; the plan does not change them. Figures from the 2015 audits.

- **Time bound differs.** Matern upper bound 45 d, Gibbs 200 d. Matern sits at its bound in 34/34 windows in all layers. Gibbs sits at 200 d in 34/34 (Skin), 32/34 (Source), 32/34 (Background). Equalizing needs a Matern refit.
- **Noise differs.** Median fitted noise: Matern 0.0009-0.0027, Gibbs 0.016-0.027 (standardised units). Sigma includes noise, so sigma differences are not only spatial structure.
- **d_0 is not reliably identified** (todo #2, CV 0.57-0.76). Coastal structure in the Gibbs row should not be presented as a physical d_0 claim.
- **Validation numbers** remain random-bin CV, likely optimistic (LOFO + k-fold ruling).

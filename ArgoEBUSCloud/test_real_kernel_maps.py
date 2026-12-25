"""Tests for plot_real_kernel_maps.py, the real-kernel Matern vs Gibbs comparison map tool.

WHY: the maps exist because the older snapshot plots silently draw every kernel with an RBF proxy.
These tests pin the things that would quietly recreate that kind of fault: fitted values lost in
sklearn's clone, a rebuilt GP that differs from the fitted one, and a kernel acting stationary.

STATUS/USAGE: run by pytest from the repo root with the rest of ArgoEBUSCloud. Offline: synthetic
data only, no S3. The real-data check is the replay gate inside plot_real_kernel_maps itself.

METHOD: small seeded synthetic bins shaped like the binned parquet (lat_bin, lon_bin, time_bin,
ohc_per_m, dist_to_coast_km). CAVEAT: synthetic values only resemble real OHC in magnitude.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import QuadMesh
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.preprocessing import StandardScaler

from ebus_core.argoebus_gp_physics import analyze_rolling_correlations
from plot_real_kernel_maps import (
    MapGrid,
    assert_replay_ok,
    build_gibbs_model,
    build_matern_model,
    check_windows_match,
    make_map_grid,
    ocean_mask,
    plot_window_comparison,
    predict_maps,
    replay_audit_scores,
    select_window,
    shared_limits,
    window_slice,
    window_title,
)


def _synthetic_df() -> pd.DataFrame:
    """Build 80 seeded fake bins shaped like one layer's binned parquet.

    Why: gives the pipeline and the rebuild code the same offline input.
    Output columns: lat_bin and lon_bin (deg), time_bin (days since 1999-01-01), ohc_per_m (J/m^3,
    smooth field near 3e7 plus noise), dist_to_coast_km (km, grows offshore).
    """
    rng = np.random.default_rng(7)
    lat = rng.choice(np.arange(32.0, 46.5, 0.5), 80)
    lon = rng.choice(np.arange(-135.0, -120.0, 0.5), 80)
    time_bin = rng.choice([6000.0, 6010.0, 6020.0, 6030.0, 6040.0], 80)
    # Smooth north-south and cross-shore structure, so the optimizer has something to fit.
    ohc = 3e7 + 1e6 * np.sin(lat / 3.0) + 4e5 * np.cos(lon / 4.0) + rng.normal(0.0, 1e5, 80)
    dist = (-120.0 - lon) * 85.0 + 10.0
    return pd.DataFrame(
        {"lat_bin": lat, "lon_bin": lon, "time_bin": time_bin, "ohc_per_m": ohc, "dist_to_coast_km": dist}
    )


def _gibbs_params() -> dict:
    """Return the GibbsKernel constructor kwargs the configs use (km, 1/km, dimensionless)."""
    return {
        "l_min_km": 100.0,
        "l_max_km": 400.0,
        "d_transition_init_km": 300.0,
        "d_transition_bounds_km": (50.0, 700.0),
        "k_steepness_init": 0.01,
        "k_steepness_bounds": (1e-4, 1.0),
        "anisotropy_lat_lon_ratio": 2.0,
        "anisotropy_lat_lon_ratio_bounds": (1.0, 4.0),
    }


def test_gibbs_fitted_values_survive_sklearn_clone() -> None:
    """Fitted Gibbs values must reach the fitted GP, since sklearn's fit clones the kernel.

    A kernel built by setting live attributes would silently fall back to init values here.
    The anisotropy of 1.0 also covers a value at its lower bound (log = 0).
    """
    row = pd.Series(
        {"window_center": 6022.5, "d_transition_km": 264.5, "k_steepness": 0.0126,
         "anisotropy_ratio": 1.0, "time_ls_days": 200.0, "noise_val": 0.1}
    )
    df = _synthetic_df()
    X, kernel = build_gibbs_model(df, row, {"l_min_km": 100.0, "l_max_km": 400.0}, 45.0)
    y = StandardScaler().fit_transform(df[["ohc_per_m"]].values).flatten()
    fitted = GaussianProcessRegressor(kernel=kernel, optimizer=None, alpha=0.0).fit(X, y).kernel_.k1.k2
    assert fitted._d0 == pytest.approx(264.5)
    assert fitted._k == pytest.approx(0.0126)
    assert fitted._anisotropy_ratio == pytest.approx(1.0)
    assert fitted._time_ls == pytest.approx(200.0)


@pytest.mark.parametrize("kernel_type", ["matern0.5", "gibbs"])
def test_rebuild_reproduces_pipeline_scores(kernel_type: str) -> None:
    """A GP rebuilt from pipeline results must score exactly as the pipeline did.

    This is the offline version of the real-data replay gate: if it holds, a results row fully
    determines the fitted GP. kernel_type: which pipeline branch to run and rebuild.
    """
    df = _synthetic_df()
    is_gibbs = kernel_type == "gibbs"
    results, _ = analyze_rolling_correlations(
        df=df,
        feature_cols=["lat_bin", "lon_bin"],
        target_col="ohc_per_m",
        time_col="time_bin",
        window_size_days=45,
        step_size_days=10,
        auto_tune=True,
        tune_iterations=1,
        mode="3D",
        kernel_type=kernel_type,
        gibbs_params=_gibbs_params() if is_gibbs else None,
        time_ls_bounds_days=(15.0, 45.0),
        spatial_ls_upper_bound=10,
    )
    assert len(results) > 0
    for _, row in results.iterrows():
        df_slice = window_slice(df, row["window_start"], 45.0)
        if is_gibbs:
            X, kernel = build_gibbs_model(df_slice, row, {"l_min_km": 100.0, "l_max_km": 400.0}, 45.0)
        else:
            X, kernel, _ = build_matern_model(df_slice, row, 45.0)
        rmsre, std_z = replay_audit_scores(X, df_slice["ohc_per_m"].values, kernel, 0.1)
        assert abs(rmsre - row["rmsre"]) < 1e-9
        assert abs(std_z - row["std_z"]) < 1e-9


def test_check_windows_match_raises_on_mismatch() -> None:
    """Audits covering different windows or bin counts must raise, not pair the wrong dates."""
    good = pd.DataFrame({"window_start": [1.0, 11.0], "n_bins": [150, 160]})
    check_windows_match(good, good)
    with pytest.raises(ValueError):
        check_windows_match(good, good.iloc[:1])
    with pytest.raises(ValueError):
        check_windows_match(good, good.assign(n_bins=[150, 161]))


def test_assert_replay_ok_raises_above_tolerance() -> None:
    """The gate must pass on agreement and refuse on drift, naming the offending window."""
    table = pd.DataFrame(
        {"window_center": [6022.5], "kernel": ["gibbs"], "rmsre_audit": [0.04],
         "rmsre_replay": [0.04], "std_z_audit": [1.0], "std_z_replay": [1.0]}
    )
    assert_replay_ok(table)
    with pytest.raises(ValueError, match="6022.5"):
        assert_replay_ok(table.assign(rmsre_replay=[0.05]))


def test_ocean_mask_separates_pacific_from_nevada() -> None:
    """An open-Pacific point must count as ocean and an inland Nevada point as land."""
    result = ocean_mask(np.array([35.0, 39.0]), np.array([-130.0, -117.0]))
    assert result.tolist() == [True, False]


def test_make_map_grid_spans_layer_extent() -> None:
    """The grid must start at the layer's bin extent, with every field on the same 2D shape."""
    df = _synthetic_df()
    grid = make_map_grid(df, 1.0)
    assert grid.lat.min() == df["lat_bin"].min()
    assert grid.lon.min() == df["lon_bin"].min()
    assert grid.lat.shape == grid.lon.shape == grid.dist_km.shape == grid.is_ocean.shape
    assert grid.dist_km.min() >= 0.0
    assert grid.is_ocean.any()


def test_shared_limits_ignore_land_cells() -> None:
    """Hidden land cells must not set color limits; limits must span both kernels' ocean cells."""
    is_ocean = np.array([True, True, False])
    mean_lim, sigma_lim = shared_limits(
        [np.array([1.0, 2.0, 99.0]), np.array([1.5, 3.0, -99.0])],
        [np.array([0.2, 0.3, 50.0]), np.array([0.1, 0.4, 60.0])],
        is_ocean,
    )
    assert mean_lim == (1.0, 3.0)
    assert sigma_lim == (0.0, 0.4)


def _sparse_center_bins() -> pd.DataFrame:
    """Build 12 widely spaced bins, all at the window centre time 6022.5 (days since 1999-01-01).

    Why: with bins at window centre and tiny noise, a GP must return the data at those locations, and
    wide spacing keeps the smooth Gibbs kernel well conditioned. Columns as in _synthetic_df.
    """
    lat = np.repeat(np.array([32.0, 36.0, 40.0, 44.0]), 3)
    lon = np.tile(np.array([-134.0, -129.0, -124.0]), 4)
    ohc = 3e7 + 1e6 * np.sin(lat / 3.0) + 4e5 * np.cos(lon / 4.0)
    return pd.DataFrame(
        {"lat_bin": lat, "lon_bin": lon, "time_bin": 6022.5, "ohc_per_m": ohc, "dist_to_coast_km": (-120.0 - lon) * 85.0}
    )


@pytest.mark.parametrize("kernel_type", ["matern0.5", "gibbs"])
def test_predict_maps_honours_training_data_at_window_center(kernel_type: str) -> None:
    """Grid cells placed on bins, with near-zero noise, must return the data with near-zero sigma.

    Fails if the grid's time column, scaling, or inverse transform is wrong. kernel_type: branch tested.
    """
    df = _sparse_center_bins()
    row = pd.Series(
        {"window_center": 6022.5, "noise_val": 1e-6, "scale_lat_bin": 3.0, "scale_lon_bin": 3.0,
         "scale_time_bin": 45.0, "d_transition_km": 300.0, "k_steepness": 0.01,
         "anisotropy_ratio": 2.0, "time_ls_days": 200.0}
    )
    grid = MapGrid(
        lat=df["lat_bin"].values.reshape(1, -1),
        lon=df["lon_bin"].values.reshape(1, -1),
        dist_km=df["dist_to_coast_km"].values.reshape(1, -1),
        is_ocean=np.ones((1, len(df)), dtype=bool),
    )
    mean, sigma = predict_maps(df, row, kernel_type, {"l_min_km": 100.0, "l_max_km": 400.0}, grid, 45.0)
    y = df["ohc_per_m"].values
    assert mean.shape == grid.lat.shape
    assert np.allclose(mean[0], y, rtol=1e-3)
    assert sigma.max() < 0.01 * y.std()


def test_predict_maps_gibbs_is_nonstationary() -> None:
    """The same offset from a bin must be less uncertain offshore, where the Gibbs lengthscale is long.

    This pins the fault in the old snapshots: a stationary proxy would give equal sigma at both points.
    """
    df = pd.DataFrame(
        {"lat_bin": [35.0, 35.0], "lon_bin": [-122.0, -135.0], "time_bin": [6022.5, 6022.5],
         "ohc_per_m": [3.0e7, 3.1e7], "dist_to_coast_km": [50.0, 1000.0]}
    )
    # d_0 and k put the nearshore bin at about l_min and the offshore bin at about l_max.
    row = pd.Series(
        {"window_center": 6022.5, "noise_val": 0.01, "d_transition_km": 300.0, "k_steepness": 0.05,
         "anisotropy_ratio": 1.0, "time_ls_days": 200.0}
    )
    grid = MapGrid(
        lat=np.array([[36.0, 36.0]]),
        lon=np.array([[-122.0, -135.0]]),
        dist_km=np.array([[50.0, 1000.0]]),
        is_ocean=np.array([[True, True]]),
    )
    _, sigma = predict_maps(df, row, "gibbs", {"l_min_km": 100.0, "l_max_km": 400.0}, grid, 45.0)
    sigma_nearshore, sigma_offshore = sigma[0, 0], sigma[0, 1]
    assert sigma_offshore < sigma_nearshore


def test_select_window_picks_center_nearest_target() -> None:
    """2015-08-15 is day 6070 since 1999-01-01, so the 6072.5 window must win over its neighbours."""
    audit = pd.DataFrame({"window_center": [6062.5, 6072.5, 6082.5]})
    assert select_window(audit, "2015-08-15") == 1


def test_window_title_gives_depth_and_dates() -> None:
    """Titles must show real dates: day 6050 is 2015-07-26, and 45 days later is 2015-09-09."""
    assert window_title((150, 400), 6050.0, 45.0) == "150-400 m: 2015-07-26 to 2015-09-09"


def _comparison_figure() -> plt.Figure:
    """Draw a figure from small fake fields, for the figure-structure tests below."""
    grid_lon, grid_lat = np.meshgrid(np.arange(-135.0, -118.0, 2.0), np.arange(30.0, 48.0, 2.0))
    grid = MapGrid(grid_lat, grid_lon, np.zeros(grid_lat.shape), np.ones(grid_lat.shape, dtype=bool))
    field = np.full(grid_lat.shape, 3e7)
    maps = {"Matern 0.5": (field, field * 0.05), "Gibbs": (field * 1.01, field * 0.06)}
    df_slice = pd.DataFrame({"lat_bin": [35.0, 40.0], "lon_bin": [-130.0, -128.0]})
    return plot_window_comparison(grid, maps, df_slice, (2.5e7, 3.5e7), (0.0, 3e6), "150-400 m")


def test_plot_window_comparison_shares_color_limits() -> None:
    """Both prediction panels must share one set of limits, and both sigma panels another."""
    fig = _comparison_figure()
    map_axes = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    clims = [item.get_clim() for ax in map_axes for item in ax.collections if isinstance(item, QuadMesh)]
    plt.close(fig)
    assert len(map_axes) == 4
    assert clims.count((2.5e7, 3.5e7)) == 2
    assert clims.count((0.0, 3e6)) == 2


def test_plot_labels_units_as_energy_density() -> None:
    """Each column gets one colorbar, labelled J/m³: ohc_per_m is energy density, not J/m²."""
    fig = _comparison_figure()
    labels = [ax.get_ylabel() for ax in fig.axes if ax.get_label() == "<colorbar>"]
    plt.close(fig)
    assert len(labels) == 2
    assert all("J/m³" in label for label in labels)

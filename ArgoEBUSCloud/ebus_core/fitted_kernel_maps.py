"""Rebuild a fitted Matern 0.5 or Gibbs GP from one audit row and predict it on a map grid.

WHY THIS FILE EXISTS: maps must show the kernel that was actually fitted. The old
`plot_kriging_snapshot` drew every kernel with an RBF proxy on a 90 d slice. These functions rebuild
the fitted GP exactly (no refit), and are shared by `plot_kriging_snapshot`
(argoebus_gp_physics.py) and `ArgoEBUSCloud/plot_real_kernel_maps.py`, so there is one copy.

STATUS/USAGE: moved verbatim 2026-11-14 (task [a90c2e7]) from plot_real_kernel_maps.py, where they
were written 2026-11-03 ([d4a17f3]) and proven on real data: all 204 californiav3 2015 fits replayed
to |dRMSRE| < 4e-15. Tested by test_real_kernel_maps.py (offline replay against the pipeline) and
test_kriging_snapshot.py.

METHOD: rebuild the design matrix the pipeline built for the window (Matern: StandardScaler-ed
lat/lon in degrees + normalised time; Gibbs: local lat/lon km + normalised time + coast distance km),
fix every hyperparameter at its audited value, condition on the window's bins, predict at window
centre (normalised time 0).

CAVEATS: hyperparameters were fit on the 90% training split, while maps condition on all bins.
Sigma includes the fitted WhiteKernel noise. Only 3D Matern 0.5 and 3D Gibbs are supported, the two
kernels the pipeline uses; 2D results have no time scale and cannot be rebuilt here.
This module imports argoebus_gp_physics, so argoebus_gp_physics must import it lazily.
"""
from typing import NamedTuple

import cartopy.io.shapereader as shpreader
import numpy as np
import pandas as pd
import shapely
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Kernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from ebus_core.ae_utils import calculate_dist_to_coast
from ebus_core.argoebus_gp_physics import GibbsKernel, _lonlat_to_local_km


class MapGrid(NamedTuple):
    """Prediction grid shared by both kernels, so their maps are cell-for-cell comparable.

    lat, lon: cell coordinates (deg), 2D. dist_km: distance to coast (km), 2D, needed by Gibbs only.
    is_ocean: True on ocean cells, 2D; land cells get predictions but are hidden on the map.
    """

    lat: np.ndarray
    lon: np.ndarray
    dist_km: np.ndarray
    is_ocean: np.ndarray


def window_slice(df: pd.DataFrame, window_start: float, window_size_days: float) -> pd.DataFrame:
    """Return the bins inside one rolling window, using the pipeline's half-open interval.

    Why: must select exactly what `analyze_rolling_correlations` used, or the rebuild would differ.
    df: binned parquet; time_bin in days since 1999-01-01. window_start: first day (days since
    1999-01-01). window_size_days: window width (days).
    Output: rows with time_bin in [window_start, window_start + window_size_days).
    """
    return df[(df["time_bin"] >= window_start) & (df["time_bin"] < window_start + window_size_days)]


def build_matern_model(
    df_slice: pd.DataFrame, row: pd.Series, window_size_days: float
) -> tuple[np.ndarray, Kernel, StandardScaler]:
    """Rebuild the design matrix and fixed Matern(nu=0.5) kernel of one fitted window.

    Why: mirrors the Matern branch of `analyze_rolling_correlations`, so the GP equals the fitted one.
    df_slice: window bins; lat_bin, lon_bin (deg), time_bin (days since 1999-01-01).
    row: audit row; scale_lat_bin, scale_lon_bin (deg), scale_time_bin (days), window_center (days since
        1999-01-01), noise_val (variance in standardised target units).
    window_size_days: window width (days).
    Output: X (n, 3) of [scaled lat, scaled lon, normalised time]; the kernel with all values fixed; the
        spatial scaler, which grid points need so they land in the same units.
    """
    half_window = window_size_days / 2.0
    scaler = StandardScaler()
    spatial = scaler.fit_transform(df_slice[["lat_bin", "lon_bin"]].values)
    # Window centre maps to 0 and edges to +/-1, matching time_scaled in the fit.
    time_scaled = (df_slice["time_bin"].values - row["window_center"]) / half_window
    X = np.column_stack([spatial, time_scaled])
    # The audit stores physical scales, so divide by the factors the fit multiplied them by.
    length_scale = [
        row["scale_lat_bin"] / scaler.scale_[0],
        row["scale_lon_bin"] / scaler.scale_[1],
        row["scale_time_bin"] / half_window,
    ]
    kernel = (
        ConstantKernel(1.0, constant_value_bounds="fixed")
        * Matern(length_scale=length_scale, length_scale_bounds="fixed", nu=0.5)
        + WhiteKernel(noise_level=row["noise_val"], noise_level_bounds="fixed")
    )
    return X, kernel, scaler


def build_gibbs_model(
    df_slice: pd.DataFrame, row: pd.Series, gibbs_cfg: dict[str, float], window_size_days: float
) -> tuple[np.ndarray, Kernel]:
    """Rebuild the design matrix and Gibbs kernel of one fitted window at its audited values.

    Why: mirrors the Gibbs branch of `analyze_rolling_correlations`, so the GP equals the fitted one.
    df_slice: window bins; lat_bin, lon_bin (deg), time_bin (days since 1999-01-01), dist_to_coast_km (km).
    row: audit row; d_transition_km (km), k_steepness (1/km), anisotropy_ratio (dimensionless),
        time_ls_days (days), window_center (days since 1999-01-01), noise_val (standardised variance).
    gibbs_cfg: l_min_km and l_max_km (km), fixed in the config rather than fitted.
    window_size_days: window width (days).
    Output: X (n, 4) of [lat_km, lon_km, normalised time, dist_to_coast_km], and the kernel.
    """
    lat_km, lon_km = _lonlat_to_local_km(
        df_slice["lat_bin"].values,
        df_slice["lon_bin"].values,
        df_slice["lat_bin"].mean(),
        df_slice["lon_bin"].mean(),
    )
    time_scaled = (df_slice["time_bin"].values - row["window_center"]) / (window_size_days / 2.0)
    # GibbsKernel reads coast distance from the last column and never differences it.
    X = np.column_stack([lat_km, lon_km, time_scaled, df_slice["dist_to_coast_km"].values])
    # Fitted values must go through the *_init constructor args: sklearn's fit clones the kernel via
    # get_params, which rebuilds from those args and drops anything set on the live attributes.
    gibbs = GibbsKernel(
        l_min_km=gibbs_cfg["l_min_km"],
        l_max_km=gibbs_cfg["l_max_km"],
        d_transition_init_km=row["d_transition_km"],
        k_steepness_init=row["k_steepness"],
        anisotropy_lat_lon_ratio=row["anisotropy_ratio"],
        time_ls_init_days=row["time_ls_days"],
        window_size_days=window_size_days,
        mode="3D",
    )
    kernel = (
        ConstantKernel(1.0, constant_value_bounds="fixed") * gibbs
        + WhiteKernel(noise_level=row["noise_val"], noise_level_bounds="fixed")
    )
    return X, kernel


def ocean_mask(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Flag which points are ocean, using the same Natural Earth 50m land drawn on the maps.

    Why: land cells get predictions but are hidden, so they must not set color limits. Far inland the
    Gibbs lengthscale and the distance from data grow, which would otherwise stretch the scale.
    lat, lon: point coordinates (deg), any matching shape.
    Output: boolean array of the same shape, True on ocean.
    """
    land_path = shpreader.natural_earth(resolution="50m", category="physical", name="land")
    on_land = np.zeros(np.shape(lat), dtype=bool)
    # Test polygon by polygon rather than unioning them, which can fail on invalid source geometry.
    for polygon in shpreader.Reader(land_path).geometries():
        on_land |= shapely.contains_xy(polygon, lon, lat)
    return ~on_land


def make_map_grid(df: pd.DataFrame, grid_res: float) -> MapGrid:
    """Build the layer's prediction grid over its full bin extent, as the existing snapshots do.

    df: binned parquet for one layer; lat_bin, lon_bin (deg). grid_res: cell spacing (deg).
    Output: MapGrid. Coast distance uses the function that produced the parquet's dist_to_coast_km, so
    grid cells and training bins measure distance the same way.
    """
    lat = np.arange(df["lat_bin"].min(), df["lat_bin"].max(), grid_res)
    lon = np.arange(df["lon_bin"].min(), df["lon_bin"].max(), grid_res)
    grid_lon, grid_lat = np.meshgrid(lon, lat)
    dist_km = calculate_dist_to_coast(grid_lat.ravel(), grid_lon.ravel()).reshape(grid_lat.shape)
    return MapGrid(lat=grid_lat, lon=grid_lon, dist_km=dist_km, is_ocean=ocean_mask(grid_lat, grid_lon))


def predict_maps(
    df_slice: pd.DataFrame,
    row: pd.Series,
    kernel_type: str,
    gibbs_cfg: dict[str, float],
    grid: MapGrid,
    window_size_days: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict one kernel's mean and 1-sigma maps at window centre, conditioned on all window bins.

    Why: this is the real fitted kernel, unlike the old RBF proxy in `plot_kriging_snapshot`.
    df_slice: window bins, as for the build_* functions. row: that kernel's audit row.
    kernel_type: "matern0.5" or "gibbs". gibbs_cfg: l_min_km, l_max_km (km), used by Gibbs only.
    grid: where to predict. window_size_days: window width (days).
    Output: (mean, sigma) in J/m^3, grid shape. Sigma includes the fitted WhiteKernel noise, the same
    quantity Std-Z validated.
    """
    flat_lat, flat_lon = grid.lat.ravel(), grid.lon.ravel()
    # Normalised time 0 is the window centre, so the map is a snapshot at mid-window.
    time_center = np.zeros(flat_lat.size)
    if kernel_type == "matern0.5":
        X, kernel, scaler = build_matern_model(df_slice, row, window_size_days)
        spatial = scaler.transform(np.column_stack([flat_lat, flat_lon]))
        X_grid = np.column_stack([spatial, time_center])
    else:
        X, kernel = build_gibbs_model(df_slice, row, gibbs_cfg, window_size_days)
        # Must use the window's own centre, as build_gibbs_model does for the bins.
        lat_km, lon_km = _lonlat_to_local_km(flat_lat, flat_lon, df_slice["lat_bin"].mean(), df_slice["lon_bin"].mean())
        X_grid = np.column_stack([lat_km, lon_km, time_center, grid.dist_km.ravel()])
    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(df_slice[["ohc_per_m"]].values).flatten()
    gp = GaussianProcessRegressor(kernel=kernel, optimizer=None, alpha=0.0).fit(X, y_scaled)
    pred, std = gp.predict(X_grid, return_std=True)
    mean = scaler_y.inverse_transform(pred.reshape(-1, 1)).reshape(grid.lat.shape)
    sigma = (std * scaler_y.scale_[0]).reshape(grid.lat.shape)
    return mean, sigma

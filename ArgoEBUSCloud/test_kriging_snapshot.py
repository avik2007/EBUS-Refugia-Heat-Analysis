"""Tests for plot_kriging_snapshot (ebus_core/argoebus_gp_physics.py) after the 2026-11-14 fix.

WHY: until 2026-11-14 the snapshot drew every kernel with a fixed RBF proxy on a 90 d slice, so 1,784
snapshot PNGs never showed the fitted Matern or Gibbs kernel (all deleted). These tests pin the fix:
the snapshot must draw the real fitted kernel, use only the fit window's bins, refuse results it
cannot rebuild, and report length scales in km.

STATUS/USAGE: written 2026-11-14 (task [a90c2e7]), tests-first. Run by pytest from the repo root with
the rest of ArgoEBUSCloud. Offline: synthetic bins only, no S3.

METHOD: fit the pipeline (`analyze_rolling_correlations`) on seeded synthetic bins, then compare the
snapshot's plotted arrays with `predict_maps`, the replay-proven real-kernel rebuild.
CAVEAT: synthetic values only resemble real OHC in magnitude.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection, QuadMesh

from ebus_core.argoebus_gp_physics import analyze_rolling_correlations, plot_kriging_snapshot
from ebus_core.fitted_kernel_maps import make_map_grid, predict_maps, window_slice
from test_real_kernel_maps import _gibbs_params, _synthetic_df

WINDOW_DAYS = 45.0  # the pipeline's fit window (days)
GRID_RES = 1.0  # coarse grid (deg) keeps the tests fast


def _fit(kernel_type: str) -> pd.DataFrame:
    """Run the real pipeline on the synthetic bins and return its results table.

    kernel_type: "matern0.5" or "gibbs". Output: one row per 45 d window, as the audit CSV holds.
    """
    results, _ = analyze_rolling_correlations(
        df=_synthetic_df(),
        feature_cols=["lat_bin", "lon_bin"],
        target_col="ohc_per_m",
        time_col="time_bin",
        window_size_days=int(WINDOW_DAYS),
        step_size_days=10,
        auto_tune=True,
        tune_iterations=1,
        mode="3D",
        kernel_type=kernel_type,
        gibbs_params=_gibbs_params() if kernel_type == "gibbs" else None,
        time_ls_bounds_days=(15.0, 45.0),
        spatial_ls_upper_bound=10,
    )
    return results


def _with_far_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Append a copy of the bins shifted 200 days later, outside every fit window.

    Why: the old snapshot sliced a 90 d window; any bin outside the 45 d fit window must not be used.
    df: synthetic bins (time_bin in days since 1999-01-01). Output: df plus the shifted copy.
    """
    return pd.concat([df, df.assign(time_bin=df["time_bin"] + 200.0)], ignore_index=True)


def _map_axes(fig: plt.Figure) -> list:
    """Return the two map axes (mean, sigma) in drawing order, skipping colorbar axes."""
    return [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]


@pytest.mark.parametrize("kernel_type", ["matern0.5", "gibbs"])
def test_snapshot_draws_fitted_kernel_from_fit_window(kernel_type: str) -> None:
    """Plotted mean and sigma must equal the real-kernel rebuild on the 45 d fit window's bins.

    Fails on the old RBF proxy (different kernel) and on a wider data slice (the far bins would
    change the conditioning). Also checks only the window's bins are drawn as markers.
    """
    df = _synthetic_df()
    results = _fit(kernel_type)
    row = results.iloc[0]
    gibbs_cfg = _gibbs_params() if kernel_type == "gibbs" else None
    fig = plot_kriging_snapshot(
        _with_far_bins(df), results, row["window_center"],
        kernel_type=kernel_type, window_size_days=WINDOW_DAYS, gibbs_params=gibbs_cfg, grid_res=GRID_RES,
    )
    df_slice = window_slice(df, row["window_start"], WINDOW_DAYS)
    expected_mean, expected_sigma = predict_maps(
        df_slice, row, kernel_type, gibbs_cfg or {}, make_map_grid(df, GRID_RES), WINDOW_DAYS
    )
    mean_ax, sigma_ax = _map_axes(fig)
    plotted_mean = next(c for c in mean_ax.collections if isinstance(c, QuadMesh)).get_array()
    plotted_sigma = next(c for c in sigma_ax.collections if isinstance(c, QuadMesh)).get_array()
    markers = next(c for c in mean_ax.collections if isinstance(c, PathCollection)).get_offsets()
    plt.close(fig)
    assert np.allclose(np.asarray(plotted_mean).ravel(), expected_mean.ravel())
    assert np.allclose(np.asarray(plotted_sigma).ravel(), expected_sigma.ravel())
    assert len(markers) == len(df_slice)


def test_snapshot_rejects_2d_results() -> None:
    """Results without a fitted time scale (old 2D runs) cannot be rebuilt and must raise."""
    results = _fit("matern0.5").drop(columns=["scale_time_bin"])
    with pytest.raises(ValueError, match="3D"):
        plot_kriging_snapshot(
            _synthetic_df(), results, results["window_center"].iloc[0],
            kernel_type="matern0.5", window_size_days=WINDOW_DAYS, grid_res=GRID_RES,
        )


def test_snapshot_rejects_unsupported_kernel() -> None:
    """Only the pipeline's Matern 0.5 and Gibbs kernels can be rebuilt; anything else must raise."""
    results = _fit("matern0.5")
    with pytest.raises(ValueError, match="rbf"):
        plot_kriging_snapshot(
            _synthetic_df(), results, results["window_center"].iloc[0],
            kernel_type="rbf", window_size_days=WINDOW_DAYS, grid_res=GRID_RES,
        )


def test_snapshot_gibbs_requires_gibbs_params() -> None:
    """Gibbs l_min_km/l_max_km are config values, not in the audit, so omitting them must raise."""
    results = _fit("gibbs")
    with pytest.raises(ValueError, match="gibbs_params"):
        plot_kriging_snapshot(
            _synthetic_df(), results, results["window_center"].iloc[0],
            kernel_type="gibbs", window_size_days=WINDOW_DAYS, grid_res=GRID_RES,
        )


@pytest.mark.parametrize("kernel_type", ["matern0.5", "gibbs"])
def test_snapshot_title_gives_length_scales_in_km(kernel_type: str) -> None:
    """The title must state the window's length scales in km (user rule 2026-11-14), never degrees.

    Matern: audited lat scale (deg) x 111.32 km/deg. Gibbs: fitted d_0 and the fixed l_min-l_max range.
    """
    df = _synthetic_df()
    results = _fit(kernel_type)
    row = results.iloc[0]
    fig = plot_kriging_snapshot(
        df, results, row["window_center"], kernel_type=kernel_type, window_size_days=WINDOW_DAYS,
        gibbs_params=_gibbs_params() if kernel_type == "gibbs" else None, grid_res=GRID_RES,
    )
    title = fig._suptitle.get_text()
    plt.close(fig)
    if kernel_type == "matern0.5":
        assert f"lat {row['scale_lat_bin'] * 111.32:.0f} km" in title
    else:
        assert f"d_0 {row['d_transition_km']:.0f} km" in title
        assert "100-400 km" in title
    assert "deg" not in title and "°" not in title


def test_snapshot_returns_none_for_sparse_window() -> None:
    """A window with fewer than 10 bins is skipped (None), as the runner expects."""
    results = _fit("matern0.5")
    sparse = _synthetic_df().iloc[:5]
    assert plot_kriging_snapshot(
        sparse, results, results["window_center"].iloc[0],
        kernel_type="matern0.5", window_size_days=WINDOW_DAYS, grid_res=GRID_RES,
    ) is None

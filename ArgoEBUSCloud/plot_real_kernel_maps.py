"""Real-kernel Matern vs Gibbs comparison maps: prediction and 1-sigma, same window, shared colorscales.

WHY THIS EXISTS: `plot_kriging_snapshot` (argoebus_gp_physics.py) draws every kernel with a fixed RBF
proxy on a 90 d slice, so the existing "Matern" and "Gibbs" snapshot folders do not show those kernels.
This tool rebuilds the GPs actually fitted, without refitting, and draws them side by side.

STATUS/USAGE: new 2026-11-03, todo [d4a17f3], plan `.claude/plans/real-kernel-comparison-maps-plan.md`.
Run by hand: `conda run -n ebus-cloud-env python ArgoEBUSCloud/plot_real_kernel_maps.py`. Nothing else
calls it. Since 2026-11-14 ([a90c2e7]) its rebuild functions live in `ebus_core/fitted_kernel_maps.py`,
shared with the fixed `plot_kriging_snapshot`, which now draws the real kernel too.

METHOD: read existing audit CSVs and the binned parquet; rebuild each fitted GP at its audited
hyperparameters with optimizer=None; replay the pipeline's train/test split and refuse to render unless
RMSRE and Std-Z match the audit; then condition on all bins in the window and predict at window centre.

CAVEATS: hyperparameters were fit on the 90% training split, while maps condition on all bins. Sigma is
sklearn's return_std, which includes the fitted WhiteKernel noise, and median noise is roughly 6-26x
larger for Gibbs (2015, by layer), so sigma differences are not only spatial structure. Fit bounds also differ (time scale
upper bound 45 d Matern, 200 d Gibbs). Gibbs d_0 is not reliably identified (todo #2), so coastal
structure in the Gibbs row is not a physical d_0 claim. Scores remain random-bin CV, likely optimistic.
"""
import os
from datetime import date, timedelta

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Kernel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ebus_core.ae_utils import get_ae_config
# The rebuild functions moved to ebus_core 2026-11-14 ([a90c2e7]) so plot_kriging_snapshot shares them.
# Re-imported here so this script and test_real_kernel_maps.py keep their names unchanged.
from ebus_core.fitted_kernel_maps import (  # noqa: F401  (ocean_mask is re-exported for the tests)
    MapGrid,
    build_gibbs_model,
    build_matern_model,
    make_map_grid,
    ocean_mask,
    predict_maps,
    window_slice,
)


def check_windows_match(matern_audit: pd.DataFrame, gibbs_audit: pd.DataFrame) -> None:
    """Raise unless two audits cover the same rolling windows with the same bin counts.

    Why: the comparison is only fair if both kernels saw identical data, and row-by-row pairing would
    otherwise silently line up different dates if a fit had failed in one run.
    matern_audit, gibbs_audit: audit CSV tables; window_start in days since 1999-01-01, n_bins a count.
    Output: None; raises ValueError on any mismatch.
    """
    if len(matern_audit) != len(gibbs_audit):
        raise ValueError(f"Audit lengths differ: Matern {len(matern_audit)}, Gibbs {len(gibbs_audit)}")
    for column in ("window_start", "n_bins"):
        if not np.array_equal(matern_audit[column].values, gibbs_audit[column].values):
            raise ValueError(f"Audits disagree on {column}")


def replay_audit_scores(X: np.ndarray, y: np.ndarray, kernel: Kernel, test_frac: float) -> tuple[float, float]:
    """Replay a window's train/test split at fixed hyperparameters and return its validation scores.

    Why: matching the audit's scores is the evidence that a rebuilt GP equals the fitted GP.
    X: design matrix from a build_* function. y: ohc_per_m for the same bins (J/m^3).
    kernel: fixed kernel from a build_* function. test_frac: held-out fraction (0.1 in the pipeline).
    Output: (rmsre as a fraction, std_z dimensionless), computed as the pipeline computes them.
    """
    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    # random_state=42 is the pipeline's, so the same bins are held out.
    X_train, X_test, y_train, y_test = train_test_split(X, y_scaled, test_size=test_frac, random_state=42)
    gp = GaussianProcessRegressor(kernel=kernel, optimizer=None, alpha=0.0).fit(X_train, y_train)
    pred, std = gp.predict(X_test, return_std=True)
    pred_phys = scaler_y.inverse_transform(pred.reshape(-1, 1)).flatten()
    test_phys = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
    std_phys = std * scaler_y.scale_[0]
    epsilon = 1e-9  # same guard against division by zero as the pipeline
    rmsre = float(np.sqrt(np.mean(((pred_phys - test_phys) / (test_phys + epsilon)) ** 2)))
    std_z = float(np.std((test_phys - pred_phys) / (std_phys + epsilon)))
    return rmsre, std_z


def assert_replay_ok(table: pd.DataFrame, tol: float = 1e-9) -> None:
    """Raise if any replayed score drifts from the audit; this is the gate in front of rendering.

    Why: a wrong run pairing or a broken rebuild would otherwise produce a plausible but false map.
    table: one row per kernel and window; window_center, kernel, rmsre_audit, rmsre_replay,
        std_z_audit, std_z_replay. tol: largest allowed absolute difference (dimensionless).
    Output: None; raises ValueError naming the worst window.
    """
    drift = np.maximum(
        (table["rmsre_replay"] - table["rmsre_audit"]).abs(),
        (table["std_z_replay"] - table["std_z_audit"]).abs(),
    )
    if drift.max() > tol:
        worst = table.loc[drift.idxmax()]
        raise ValueError(
            f"Replay differs from audit by {drift.max():.3e} for {worst['kernel']} "
            f"at window_center {worst['window_center']}"
        )


def shared_limits(
    means: list[np.ndarray], sigmas: list[np.ndarray], is_ocean: np.ndarray
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute color limits that all kernels share, from ocean cells only.

    means, sigmas: one array per kernel (J/m^3), same shape as is_ocean. is_ocean: True on ocean.
    Output: ((mean_min, mean_max), (0.0, sigma_max)). Sigma starts at 0, as in the existing snapshots.
    """
    ocean_means = np.concatenate([field[is_ocean] for field in means])
    ocean_sigmas = np.concatenate([field[is_ocean] for field in sigmas])
    return (float(ocean_means.min()), float(ocean_means.max())), (0.0, float(ocean_sigmas.max()))


def select_window(audit: pd.DataFrame, target_date: str) -> int:
    """Find the rolling window whose centre is nearest a calendar date.

    audit: audit table; window_center in days since 1999-01-01, the pipeline's epoch.
    target_date: ISO date, for example "2015-08-15".
    Output: positional index into audit.
    """
    target_day = (date.fromisoformat(target_date) - date(1999, 1, 1)).days
    return int((audit["window_center"] - target_day).abs().argmin())


def window_title(depth_range: tuple[int, int], window_start: float, window_size_days: float) -> str:
    """Build a figure title with the depth range and the window's actual calendar dates.

    Why: a 45 d window spans more than one month, so a bare month name would overstate its precision.
    depth_range: layer bounds (m). window_start: first day (days since 1999-01-01). window_size_days:
    width (days). Output: for example "150-400 m: 2015-07-26 to 2015-09-09"; the end date is exclusive.
    """
    start = date(1999, 1, 1) + timedelta(days=float(window_start))
    end = start + timedelta(days=float(window_size_days))
    return f"{depth_range[0]}-{depth_range[1]} m: {start.isoformat()} to {end.isoformat()}"


def plot_window_comparison(
    grid: MapGrid,
    maps: dict[str, tuple[np.ndarray, np.ndarray]],
    df_slice: pd.DataFrame,
    mean_limits: tuple[float, float],
    sigma_limits: tuple[float, float],
    title: str,
) -> plt.Figure:
    """Draw one 2x2 figure: a row per kernel, with prediction and 1-sigma columns on shared colorscales.

    grid: prediction grid. maps: kernel name -> (mean, sigma) in J/m^3, in row order.
    df_slice: window bins, plotted as markers (lat_bin, lon_bin in deg).
    mean_limits, sigma_limits: (vmin, vmax) in J/m^3, applied to every panel in the column.
    title: figure title. Output: the figure, for the caller to save and close.
    """
    plate = ccrs.PlateCarree()
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), subplot_kw={"projection": plate}, layout="constrained")
    # Same land polygons as ocean_mask, so hidden cells and excluded cells are the same cells.
    land = cfeature.NaturalEarthFeature("physical", "land", "50m", edgecolor="k", facecolor="lightgray")
    extent = [grid.lon.min(), grid.lon.max(), grid.lat.min(), grid.lat.max()]
    for row_axes, (name, (mean, sigma)) in zip(axes, maps.items()):
        mean_mesh = row_axes[0].pcolormesh(
            grid.lon, grid.lat, mean, transform=plate, cmap="magma_r", shading="auto",
            vmin=mean_limits[0], vmax=mean_limits[1],
        )
        sigma_mesh = row_axes[1].pcolormesh(
            grid.lon, grid.lat, sigma, transform=plate, cmap="Reds", shading="auto",
            vmin=sigma_limits[0], vmax=sigma_limits[1],
        )
        row_axes[0].set_title(f"{name}: prediction")
        row_axes[1].set_title(rf"{name}: 1$\sigma$ uncertainty")
        # Marker styles match the existing snapshots.
        for ax, marker, alpha in ((row_axes[0], "x", 0.5), (row_axes[1], "o", 0.3)):
            ax.set_extent(extent, crs=plate)
            ax.add_feature(land, zorder=100)
            gridlines = ax.gridlines(draw_labels=True, linestyle="--")
            # Keep labels off the top and right, where they collide with titles and colorbars.
            gridlines.top_labels = False
            gridlines.right_labels = False
            ax.scatter(df_slice["lon_bin"], df_slice["lat_bin"], c="green", s=15, marker=marker, alpha=alpha)
    # Limits are identical down each column, so either row's mesh gives the right colorbar.
    fig.colorbar(mean_mesh, ax=axes[:, 0], label="OHC per m (J/m³)")
    fig.colorbar(sigma_mesh, ax=axes[:, 1], label=r"1$\sigma$ uncertainty (J/m³)")
    fig.suptitle(title)
    return fig


def plot_real_kernel_maps(
    region: str,
    lat_step: float,
    lon_step: float,
    time_step: float,
    depth_range: tuple[int, int],
    date_start: str,
    date_end: str,
    target_date: str,
    matern_suffix: str,
    gibbs_suffix: str,
    gibbs_config_path: str,
    window_size_days: float = 45.0,
    grid_res: float = 0.25,
    test_frac: float = 0.1,
) -> pd.DataFrame:
    """Render one real-kernel comparison figure for the window nearest a date, for one layer.

    Why: gives a true Matern vs Gibbs map from existing fits, refusing to draw if the rebuild is wrong.
    region, lat_step, lon_step, time_step, depth_range: the pipeline's common signature (steps in deg
        and days, depth in m). date_start, date_end: ISO dates selecting the run_id.
    target_date: ISO date; the window centred nearest it is drawn.
    matern_suffix, gibbs_suffix: run folder suffixes after run_id under AEResults/aelogs.
    gibbs_config_path: repo-relative YAML holding gpr.kernel_gibbs. window_size_days: fit window (days).
    grid_res: map cell size (deg). test_frac: pipeline's held-out fraction.
    Output: replay table for the drawn window. Saves the PNG under AEResults/aeplots/kernel_compare_maps/
    and the replay CSV under AEResults/aelogs/kernel_compare_maps/. Raises ValueError if the audits
    disagree or the replay drifts.
    """
    config = get_ae_config(
        region=region, lat_step=lat_step, lon_step=lon_step, time_step=time_step,
        depth_range=depth_range, start_date=date_start, end_date=date_end,
    )
    run_id = config["run_id"]
    # AEResults sits one level above ArgoEBUSCloud.
    repo_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    logs_dir = os.path.join(repo_dir, "AEResults", "aelogs")
    matern_run, gibbs_run = f"{run_id}_{matern_suffix}", f"{run_id}_{gibbs_suffix}"
    matern_audit = pd.read_csv(os.path.join(logs_dir, matern_run, f"audit_{matern_run}.csv"))
    gibbs_audit = pd.read_csv(os.path.join(logs_dir, gibbs_run, f"audit_{gibbs_run}.csv"))
    check_windows_match(matern_audit, gibbs_audit)

    with open(os.path.join(repo_dir, gibbs_config_path)) as handle:
        gibbs_block = yaml.safe_load(handle)["gpr"]["kernel_gibbs"]
    gibbs_cfg = {"l_min_km": gibbs_block["l_min_km"], "l_max_km": gibbs_block["l_max_km"]}

    df = pd.read_parquet(f"s3://{config['s3_bucket']}/{run_id}.parquet")
    position = select_window(matern_audit, target_date)
    rows = {"matern0.5": matern_audit.iloc[position], "gibbs": gibbs_audit.iloc[position]}
    df_slice = window_slice(df, rows["matern0.5"]["window_start"], window_size_days)
    y = df_slice["ohc_per_m"].values

    # Replay first: a map is only drawn once the rebuilt GPs are shown to equal the fitted ones.
    matern_X, matern_kernel, _ = build_matern_model(df_slice, rows["matern0.5"], window_size_days)
    gibbs_X, gibbs_kernel = build_gibbs_model(df_slice, rows["gibbs"], gibbs_cfg, window_size_days)
    records = []
    for kernel_type, X, kernel in (("matern0.5", matern_X, matern_kernel), ("gibbs", gibbs_X, gibbs_kernel)):
        rmsre, std_z = replay_audit_scores(X, y, kernel, test_frac)
        records.append({
            "window_center": rows[kernel_type]["window_center"], "kernel": kernel_type,
            "rmsre_audit": rows[kernel_type]["rmsre"], "rmsre_replay": rmsre,
            "std_z_audit": rows[kernel_type]["std_z"], "std_z_replay": std_z,
        })
    table = pd.DataFrame(records)
    replay_dir = os.path.join(logs_dir, "kernel_compare_maps")
    os.makedirs(replay_dir, exist_ok=True)
    # Written before the gate, so a refusal leaves its evidence on disk.
    table.to_csv(os.path.join(replay_dir, f"{run_id}_replay_check.csv"), index=False)
    assert_replay_ok(table)

    grid = make_map_grid(df, grid_res)
    matern_maps = predict_maps(df_slice, rows["matern0.5"], "matern0.5", gibbs_cfg, grid, window_size_days)
    gibbs_maps = predict_maps(df_slice, rows["gibbs"], "gibbs", gibbs_cfg, grid, window_size_days)
    mean_limits, sigma_limits = shared_limits(
        [matern_maps[0], gibbs_maps[0]], [matern_maps[1], gibbs_maps[1]], grid.is_ocean
    )
    title = window_title(depth_range, rows["matern0.5"]["window_start"], window_size_days)
    fig = plot_window_comparison(
        grid, {"Matern 0.5": matern_maps, "Gibbs": gibbs_maps}, df_slice, mean_limits, sigma_limits, title
    )
    plot_dir = os.path.join(repo_dir, "AEResults", "aeplots", "kernel_compare_maps", run_id)
    os.makedirs(plot_dir, exist_ok=True)
    day = int(rows["matern0.5"]["window_center"])
    save_path = os.path.join(plot_dir, f"compare_{run_id}_day{day}.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight", transparent=False)
    plt.close(fig)
    print(f"Saved {os.path.normpath(save_path)}: {title}; n_bins={len(df_slice)}; "
          f"mean limits {mean_limits}; sigma limits {sigma_limits}")
    return table


def main() -> None:
    """Draw the August 2015 comparison for all three californiav3 layers and print each replay table.

    Background uses the widened d_0 bound run, the pairing used for the canonical comparison.
    """
    layers = [
        ((0, 100), "3dgibbs_w45_timelsfix", "californiav3_d0_100_gibbs_timelsfix.yaml"),
        ((150, 400), "3dgibbs_w45_timelsfix", "californiav3_d150_400_gibbs_timelsfix.yaml"),
        ((500, 1000), "3dgibbs_w45_timelsfix_d1500", "californiav3_d500_1000_gibbs_timelsfix.yaml"),
    ]
    for depth_range, gibbs_suffix, config_name in layers:
        table = plot_real_kernel_maps(
            region="californiav3",
            lat_step=0.5,
            lon_step=0.5,
            time_step=10.0,
            depth_range=depth_range,
            date_start="2015-01-01",
            date_end="2015-12-31",
            target_date="2015-08-15",
            matern_suffix="3dmatern_w45_3dmatern_w45",
            gibbs_suffix=gibbs_suffix,
            gibbs_config_path=os.path.join("configs", "californiav3", config_name),
        )
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()

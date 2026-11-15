"""
Driver for the kernel redo: honest evaluation of Matern, Gibbs and Rossby-radius kernels on raw Argo casts.

WHY THIS FILE EXISTS: every earlier kernel score came from one random 10% of binned cells per window, with
noise tuned on those same cells (argoebus_gp_physics.py:1586, :1690-1723). The user ordered a full redo
(2026-11-15): accuracy, parsimony, a re-check of the Gibbs conclusions, and a data-backed test of the
Rossby kernel idea. Plan with equations: .claude/plans/read-the-records-of-resilient-pearl.md, task [d91c4e7].

STATUS (2026-11-15): new. Run on californiav3 2015, three layers. See the results file
argo_claude_actions/2026-11-15_kernel_redo_results.md for what came out.

USAGE (from the repo root, stages in this order):
    conda run -n ebus-cloud-env python ArgoEBUSCloud/11_ae_kernel_redo.py casts
    conda run -n ebus-cloud-env python ArgoEBUSCloud/compute_profile_c1.py        (Rossby radius per cast)
    conda run -n ebus-cloud-env python ArgoEBUSCloud/11_ae_kernel_redo.py time
    conda run -n ebus-cloud-env python ArgoEBUSCloud/11_ae_kernel_redo.py full
    conda run -n ebus-cloud-env python ArgoEBUSCloud/11_ae_kernel_redo.py cv
    conda run -n ebus-cloud-env python ArgoEBUSCloud/11_ae_kernel_redo.py bridge   (any time after casts)

STAGES:
    casts -- build one table per layer with one row per cast (layer-mean heat content, coast distance) and
             report how many casts and floats each of the pipeline's 34 rolling windows holds.
    time  -- fit every model once on one Source-layer fold and print seconds per fit, to project run time.
    full  -- per window, fit every model on ALL casts: log marginal likelihood, BIC, fitted parameters, and
             the old-protocol replay (random 10%, noise tuned on test) for Matern and Gibbs.
             Writes fullfit_d<top>_<bottom>.csv. Must run before cv (cv takes the fixed d_0 for G2 from it).
    bridge -- explains why the old-protocol replay on casts ranks Matern ahead of Gibbs when the old binned
             audits ranked Gibbs ahead: reruns the old protocol with casts vs casts averaged into 0.5 deg x
             10 d cells, and with the redo's wide bounds vs the old configs' bounds. Writes bridge_d*.csv.
    bins  -- the old pipeline itself (analyze_rolling_correlations, unchanged) on the ORIGINAL binned S3
             parquet, Matern and Gibbs, each with its old time-scale cap and with the cap lifted to 1000 d.
             Tests whether the old "Gibbs beats Matern" came from Matern's 45 d cap. Reads S3 (read-only).
             Writes bins_timebound_d*.csv.
    checks -- Gibbs double-checks on every 6th window: (a) Gibbs (G1) and Rossby (R1) fitted from 20 random
             starting points, to tell a flat likelihood from an optimiser that stops short; (b) Matern (M2)
             likelihood with the time scale held at 10...1000 d, to see whether 45 d of data can pin it down.
             Writes multistart_d*.csv and timeprofile_d*.csv.
    cv    -- per window, every model under leave-one-float-out, random 5-fold and 300 km spatial blocks,
             refitted in every fold. Writes cv_d<top>_<bottom>.csv, one row per window x scheme x fold x model.
             Resumable: windows already in the CSV are skipped.

INPUT: AEResults/aedata/profile_pull/<region>_<dates>_profiles/profiles.parquet (local, from the
profile_pull config kind). OUTPUT: AEResults/aelogs/kernel_redo_2015/.

CAVEATS: one year (2015, a marine heatwave year). Rolling windows are taken from the existing Matern audit
CSV so they are the same 34 windows the old comparison used.
"""
import argparse
import os
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning

from ebus_core.ae_utils import calculate_dist_to_coast, get_ae_config
from ebus_core.argoebus_gp_physics import _lonlat_to_local_km, analyze_rolling_correlations
from ebus_core.kernel_evaluation import (
    PARAM_NAMES,
    baseline_fold,
    block_splits,
    build_model,
    fit_and_score_fold,
    kfold_splits,
    lofo_splits,
    multistart_fits,
    old_protocol_score,
    smoothed_field_excluding,
)
from ebus_core.profile_ohc import profile_layer_ohc_table
from ebus_core.profile_pull import PROFILE_KEY

# AEResults sits one level above ArgoEBUSCloud (lesson #2).
REPO_DIR: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# The three project layers as (top, bottom) in metres, with the names used in every report.
LAYERS: dict[str, tuple[int, int]] = {"Skin": (0, 100), "Source": (150, 400), "Background": (500, 1000)}
# Widest allowed spacing (m) between neighbouring levels inside each layer. User decision 2026-11-15: a flat
# 50 m rule kept only 759 of 2,291 casts in the Background layer, because many floats sample every ~51 m or
# every 100 m at depth. Thinning densely sampled casts to these spacings changed the layer mean by 5.4e4 J/m^3
# rms in Background (3% of the cast-to-cast spread) and 2.0e5 J/m^3 rms in Source (6%).
MAX_GAP_M: dict[tuple[int, int], float] = {(0, 100): 50.0, (150, 400): 60.0, (500, 1000): 110.0}
# Model ladder in report order (definitions: ebus_core/kernel_evaluation.py module docstring).
MODELS: list[str] = ["B0", "B1", "M1", "M2", "S2", "G1", "G2", "R1", "R0"]
WINDOW_DAYS: float = 45.0   # rolling-window width used by the pipeline's californiav3 runs
N_RESTARTS: int = 3         # extra random starts of every likelihood search


def redo_dir() -> str:
    """Return (and create) the folder holding every CSV and table of the kernel redo."""
    path = os.path.normpath(os.path.join(REPO_DIR, "AEResults", "aelogs", "kernel_redo_2015"))
    os.makedirs(path, exist_ok=True)
    return path


def window_starts(
    region: str, lat_step: float, lon_step: float, time_step: float, depth_range: tuple[int, int],
    date_start: str, date_end: str, matern_suffix: str = "3dmatern_w45_3dmatern_w45",
) -> list[float]:
    """
    First day of each rolling window the old Matern run fitted, for one layer.

    WHY: reusing the audited windows makes the redo comparable window by window with the old results.

    INPUTS: region, lat_step, lon_step (deg), time_step (days), depth_range (m) -- the pipeline's common
        signature, used only to form the run_id. date_start, date_end -- ISO dates of the run.
        matern_suffix -- folder suffix of the Matern audit under AEResults/aelogs.
    OUTPUT: window start days (days since 1999-01-01), in time order.
    """
    run_id = get_ae_config(
        region=region, lat_step=lat_step, lon_step=lon_step, time_step=time_step,
        depth_range=depth_range, start_date=date_start, end_date=date_end,
    )["run_id"]
    run = f"{run_id}_{matern_suffix}"
    audit = pd.read_csv(os.path.join(REPO_DIR, "AEResults", "aelogs", run, f"audit_{run}.csv"))
    return sorted(audit["window_start"].astype(float).tolist())


def build_cast_table(
    region: str, lat_step: float, lon_step: float, time_step: float, depth_range: tuple[int, int],
    date_start: str = "2015-01-01", date_end: str = "2015-12-31", window_size_days: float = 45.0,
) -> pd.DataFrame:
    """
    Build and save the per-cast table for one layer, and print its coverage of the rolling windows.

    WHY: Step 2 of the plan. The redo needs to know, before any fitting, how many casts and floats each
    window holds; too few would make leave-one-float-out meaningless.

    INPUTS: region, lat_step, lon_step (deg), time_step (days), depth_range (m) -- common pipeline
        signature. date_start, date_end -- ISO dates naming the profile pull. window_size_days -- window
        width (days).
    OUTPUT: the cast table (profile_layer_ohc_table columns plus dist_to_coast_km, km), also written to
        AEResults/aelogs/kernel_redo_2015/casts_d<top>_<bottom>.parquet, with the per-window counts in
        window_counts_d<top>_<bottom>.csv.
    """
    stamp = f"{date_start.replace('-', '')}_{date_end.replace('-', '')}"
    levels = pd.read_parquet(os.path.join(
        REPO_DIR, "AEResults", "aedata", "profile_pull", f"{region}_{stamp}_profiles", "profiles.parquet"
    ))
    n_casts_all = levels.groupby(["platform_number", "cycle_number", "direction", "time"]).ngroups
    casts = profile_layer_ohc_table(levels, depth_range, max_gap=MAX_GAP_M[tuple(depth_range)])
    # Great-circle distance to the nearest coastline vertex, km (same helper the binned pipeline uses).
    casts["dist_to_coast_km"] = calculate_dist_to_coast(casts["lat"].to_numpy(), casts["lon"].to_numpy())
    tag = f"d{depth_range[0]}_{depth_range[1]}"
    casts.to_parquet(os.path.join(redo_dir(), f"casts_{tag}.parquet"), index=False)

    counts = []
    for start in window_starts(region, lat_step, lon_step, time_step, depth_range, date_start, date_end):
        in_window = casts[(casts["time_days"] >= start) & (casts["time_days"] < start + window_size_days)]
        per_float = in_window.groupby("platform_number").size()
        counts.append({
            "window_start": start, "n_casts": len(in_window), "n_floats": in_window["platform_number"].nunique(),
            "max_casts_one_float": int(per_float.max()) if len(per_float) else 0,
        })
    counts = pd.DataFrame(counts)
    counts.to_csv(os.path.join(redo_dir(), f"window_counts_{tag}.csv"), index=False)
    print(f"{tag}: {len(casts)} of {n_casts_all} casts cover the layer, "
          f"{casts['platform_number'].nunique()} floats; coast distance "
          f"{casts['dist_to_coast_km'].min():.0f}-{casts['dist_to_coast_km'].max():.0f} km")
    print(f"   per window ({len(counts)} windows): casts min/median/max "
          f"{counts['n_casts'].min()}/{counts['n_casts'].median():.0f}/{counts['n_casts'].max()}, "
          f"floats min/median/max {counts['n_floats'].min()}/{counts['n_floats'].median():.0f}/"
          f"{counts['n_floats'].max()}, most casts from one float {counts['max_casts_one_float'].max()}")
    return casts


def load_layer(depth_range: tuple[int, int]) -> pd.DataFrame:
    """
    Cast table of one layer with each cast's Rossby radius attached.

    INPUTS: depth_range -- layer (top, bottom) in m.
    OUTPUT: casts_d<top>_<bottom>.parquet (stage "casts") plus Rd_km (km), the cast's own Rossby radius from
        compute_profile_c1.py; NaN where the cast did not reach 1000 dbar. Sorted by time.
    """
    casts = pd.read_parquet(os.path.join(redo_dir(), f"casts_d{depth_range[0]}_{depth_range[1]}.parquet"))
    c1 = pd.read_parquet(os.path.join(redo_dir(), "profile_c1_californiav3_20150101_20151231.parquet"))
    casts = casts.merge(c1[PROFILE_KEY + ["Rd_km"]], on=PROFILE_KEY, how="left", validate="one_to_one")
    return casts.sort_values("time_days").reset_index(drop=True)


def load_gibbs_cfg() -> dict[str, Any]:
    """
    Gibbs settings shared by all layers in the redo.

    WHY: G1 is "Gibbs as configured" for its hand-set 100/400 km scales and starting values. The d_0 upper
    bound is 1500 km for every layer (just past the domain's largest coast distance, 1405 km): the old 700 km
    bound on Skin and Source had 38% of Source windows sitting on it (todo [72333ab]).

    OUTPUT: dict for build_model: l_min_km, l_max_km, d_transition_init_km, d_transition_bounds_km,
        k_steepness_init, k_steepness_bounds (km and 1/km).
    """
    path = os.path.join(REPO_DIR, "configs", "californiav3", "californiav3_d500_1000_gibbs_timelsfix.yaml")
    with open(path) as handle:
        block = yaml.safe_load(handle)["gpr"]["kernel_gibbs"]
    return {
        "l_min_km": block["l_min_km"], "l_max_km": block["l_max_km"],
        "d_transition_init_km": block["d_transition_init_km"], "d_transition_bounds_km": (50.0, 1500.0),
        "k_steepness_init": block["k_steepness_init"], "k_steepness_bounds": tuple(block["k_steepness_bounds"]),
    }


def fit_models(
    window: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray, window_center: float,
    gibbs_cfg: dict[str, Any], fixed_d0_k: tuple[float, float] | None, models: list[str], seed: int,
) -> list[dict[str, Any]]:
    """
    Fit and score every requested model on one fold of one window.

    WHY: all models see exactly the same training and held-out casts, so their scores are paired.

    INPUTS: window -- cast table of the window (index 0..n-1): lat, lon, time_days, ohc_per_m (J/m^3),
        dist_to_coast_km, Rd_km. train_idx, test_idx -- the fold. window_center -- days since 1999-01-01.
        gibbs_cfg -- from load_gibbs_cfg. fixed_d0_k -- (d_0 km, steepness 1/km) for G2; G2 is skipped when
        None. models -- model IDs to run. seed -- seed for optimiser restarts.
    OUTPUT: one dict per model: model, fit_seconds, error ("" if the fit worked), the score sums and fit
        fields of fit_and_score_fold with parameters expanded to p_<name> (value) and b_<name> (ended on a
        bound), and for R1 n_fallback (cast positions where the smoothed Rossby radius fell back to the
        overall median).
    """
    y = window["ohc_per_m"].to_numpy()
    lat, lon = window["lat"].to_numpy(), window["lon"].to_numpy()
    y_km, x_km = _lonlat_to_local_km(lat, lon, lat.mean(), lon.mean())
    rows = []
    for model in models:
        if model == "G2" and fixed_d0_k is None:
            continue
        row: dict[str, Any] = {"model": model, "error": ""}
        started = time.perf_counter()
        try:
            if model in ("B0", "B1"):
                baseline_X = np.column_stack([y_km, x_km, window["time_days"].to_numpy() - window_center])
                result = baseline_fold(model, baseline_X, y, train_idx, test_idx)
            else:
                field = None
                if model == "R1":
                    # Leak guard: the radius field is built from training casts only.
                    field, row["n_fallback"] = smoothed_field_excluding(
                        y_km, x_km, window["Rd_km"].to_numpy(), train_idx
                    )
                kernel, X, optimizer = build_model(
                    model, window, field, window_center, WINDOW_DAYS, gibbs_cfg, fixed_d0_k
                )
                with warnings.catch_warnings():
                    # "Parameter close to bound" is recorded in the b_ columns; no need to print it 30,000 times.
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    result = fit_and_score_fold(kernel, X, y, train_idx, test_idx, optimizer, N_RESTARTS, seed)
            theta, at_bound = result.pop("theta"), result.pop("at_bound")
            row.update(result)
            for name, value, flag in zip(PARAM_NAMES[model], theta, at_bound):
                row[f"p_{name}"], row[f"b_{name}"] = value, flag
        except Exception as error:  # a failed fit becomes a visible row, never a silent gap
            row["error"] = f"{type(error).__name__}: {error}"
        row["fit_seconds"] = time.perf_counter() - started
        rows.append(row)
    return rows


def layer_windows(depth_range: tuple[int, int], casts: pd.DataFrame) -> list[tuple[float, pd.DataFrame]]:
    """
    The 34 audited rolling windows of one layer, each with its casts.

    INPUTS: depth_range -- layer (m). casts -- table from load_layer.
    OUTPUT: list of (window_start in days since 1999-01-01, casts with time in [start, start + 45 d),
        index reset to 0..n-1).
    """
    starts = window_starts("californiav3", 0.5, 0.5, 10.0, depth_range, "2015-01-01", "2015-12-31")
    return [
        (start, casts[(casts["time_days"] >= start) & (casts["time_days"] < start + WINDOW_DAYS)]
         .reset_index(drop=True))
        for start in starts
    ]


def run_timing() -> None:
    """
    Stage "time": seconds per fit for every model on one leave-one-float-out fold of a mid-year Source window.

    WHY: plan Step 4, the cost gate. Prints a projected wall time for stages full + cv on this machine so
    the choice between local and Coiled rests on a measurement.
    """
    depth_range = LAYERS["Source"]
    windows = layer_windows(depth_range, load_layer(depth_range))
    start, window = windows[len(windows) // 2]
    train_idx, test_idx = lofo_splits(window["platform_number"].to_numpy())[0]
    rows = fit_models(window, train_idx, test_idx, start + WINDOW_DAYS / 2, load_gibbs_cfg(), (250.0, 0.01),
                      MODELS, seed=0)
    per_fold = 0.0
    for row in rows:
        print(f"   {row['model']}: {row['fit_seconds']:.2f} s  {row['error']}")
        per_fold += row["fit_seconds"]
    n_floats = window["platform_number"].nunique()
    folds = n_floats + 5 + 5 + 1   # float-out + 5-fold + 5 block folds + the full fit
    total = per_fold * folds * len(windows) * len(LAYERS)
    cores = os.cpu_count() or 1
    print(f"window {start:.0f}: {len(window)} casts, {n_floats} floats; {per_fold:.1f} s for all models on one fold")
    print(f"projection: {folds} folds x {len(windows)} windows x {len(LAYERS)} layers = "
          f"{total / 3600:.1f} core-hours, about {total / 3600 / cores:.2f} h on {cores} cores")


def run_full_fits(depth_range: tuple[int, int]) -> pd.DataFrame:
    """
    Stage "full" for one layer: every model fitted on all casts of each window.

    WHY: gives per window the log marginal likelihood (for BIC), the fitted parameters through the year, the
    pooled d_0 and steepness that G2 holds fixed, and the old-protocol replay for Matern (M2) and Gibbs (G1).

    INPUTS: depth_range -- layer (m).
    OUTPUT: DataFrame (also fullfit_d<top>_<bottom>.csv), one row per window x model: window_start, n_casts,
        n_floats, lml, bic (= -2 lml + p ln n), n_params, p_/b_ parameter columns, training scores, and for
        M2 and G1 old_rmsre, old_std_z, old_steps (noise adjustments the old protocol used).
        G2 is absent here: its fixed values come from this table.
    """
    gibbs_cfg = load_gibbs_cfg()
    models = [m for m in MODELS if m != "G2"]

    def one_window(start: float, window: pd.DataFrame) -> list[dict[str, Any]]:
        """Fit all models on one whole window (train = test = all casts) and add the old-protocol replay."""
        everything = np.arange(len(window))
        centre = start + WINDOW_DAYS / 2
        rows = fit_models(window, everything, everything, centre, gibbs_cfg, None, models, seed=0)
        for row in rows:
            n_params = len(PARAM_NAMES[row["model"]]) if row["model"] not in ("B0", "B1") else np.nan
            row.update(window_start=start, n_casts=len(window), n_floats=window["platform_number"].nunique(),
                       n_params=n_params)
            if row["error"] == "" and row["model"] not in ("B0", "B1"):
                row["bic"] = -2.0 * row["lml"] + n_params * np.log(len(window))
            if row["model"] in ("M2", "G1") and row["error"] == "":
                field = None
                kernel, X, optimizer = build_model(row["model"], window, field, centre, WINDOW_DAYS, gibbs_cfg)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    old = old_protocol_score(kernel, X, window["ohc_per_m"].to_numpy(), optimizer, N_RESTARTS)
                row.update(old_rmsre=old["rmsre"], old_std_z=old["std_z"], old_steps=old["steps_used"])
        return rows

    windows = layer_windows(depth_range, load_layer(depth_range))
    nested = Parallel(n_jobs=-1)(delayed(one_window)(start, window) for start, window in windows)
    table = pd.DataFrame([row for rows in nested for row in rows])
    path = os.path.join(redo_dir(), f"fullfit_d{depth_range[0]}_{depth_range[1]}.csv")
    table.to_csv(path, index=False)
    print(f"Saved {path}: {len(table)} rows, {int((table['error'] != '').sum())} failed fits")
    return table


def run_cv(depth_range: tuple[int, int]) -> None:
    """
    Stage "cv" for one layer: all models, three hold-out schemes, refitted in every fold.

    WHY: the honest scores of the redo (plan section "Validation schemes").

    INPUTS: depth_range -- layer (m). Needs fullfit_d<top>_<bottom>.csv from stage "full".
    OUTPUT: none returned. Appends to cv_d<top>_<bottom>.csv after every window, one row per
        scheme x fold x model with columns window_start, scheme ("lofo", "kfold", "block"), fold, and the
        fit_models fields. Windows already in the file are skipped, so an interrupted run can be restarted.
    """
    tag = f"d{depth_range[0]}_{depth_range[1]}"
    gibbs_cfg = load_gibbs_cfg()
    full = pd.read_csv(os.path.join(redo_dir(), f"fullfit_{tag}.csv"))
    g1 = full[(full["model"] == "G1") & (full["error"].fillna("") == "")]
    # G2 holds d_0 and steepness at the year's median Gibbs fit. These two numbers come from all 2015 casts,
    # held-out ones included: a small leak in G2's favour, stated in the results file.
    fixed_d0_k = (float(g1["p_d0_km"].median()), float(g1["p_k_steepness"].median()))
    print(f"{tag}: G2 fixed at d_0 = {fixed_d0_k[0]:.0f} km, steepness = {fixed_d0_k[1]:.4g} per km")
    path = os.path.join(redo_dir(), f"cv_{tag}.csv")
    done = set(pd.read_csv(path, usecols=["window_start"])["window_start"]) if os.path.exists(path) else set()

    for number, (start, window) in enumerate(layer_windows(depth_range, load_layer(depth_range))):
        if start in done:
            continue
        began = time.perf_counter()
        lat, lon = window["lat"].to_numpy(), window["lon"].to_numpy()
        y_km, x_km = _lonlat_to_local_km(lat, lon, lat.mean(), lon.mean())
        schemes = {
            "lofo": lofo_splits(window["platform_number"].to_numpy()),
            "kfold": kfold_splits(len(window), 5, seed=number),
            "block": block_splits(y_km, x_km, block_km=300.0, n_splits=5),
        }
        jobs = [(scheme, fold, train_idx, test_idx)
                for scheme, splits in schemes.items() for fold, (train_idx, test_idx) in enumerate(splits)]
        nested = Parallel(n_jobs=-1)(
            delayed(fit_models)(window, train_idx, test_idx, start + WINDOW_DAYS / 2, gibbs_cfg, fixed_d0_k,
                                MODELS, fold)
            for _, fold, train_idx, test_idx in jobs
        )
        rows = []
        for (scheme, fold, _, _), fold_rows in zip(jobs, nested):
            for row in fold_rows:
                rows.append({"window_start": start, "scheme": scheme, "fold": fold, **row})
        table = pd.DataFrame(rows)
        # Fixed column order so appended chunks line up even if one window lacks a column.
        columns = (["window_start", "scheme", "fold", "model", "error", "fit_seconds", "n_fallback", "n_test",
                    "n_train", "sse", "sse_base", "sum_rel2", "sum_z", "sum_z2", "n_in68", "n_in95", "sum_log",
                    "train_sse", "lml"]
                   + sorted({f"{kind}_{name}" for names in PARAM_NAMES.values() for name in names
                             for kind in ("p", "b")}))
        table.reindex(columns=columns).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        print(f"{tag} window {number + 1}/34 (day {start:.0f}): {len(window)} casts, {len(jobs)} folds, "
              f"{len(table)} fits, {int((table['error'] != '').sum())} failed, "
              f"{time.perf_counter() - began:.0f} s", flush=True)


def casts_to_cells(window: pd.DataFrame, cell_deg: float = 0.5, cell_days: float = 10.0) -> pd.DataFrame:
    """
    Average a window's casts into grid cells, imitating the pipeline's binned product.

    WHY: the old audits scored bins (0.5 deg x 0.5 deg x 10 d), where a float's repeated casts in one place
    collapse into one sample. The bridge test needs that sampling unit rebuilt from the same casts.

    INPUTS: window -- cast table (lat, lon in deg, time_days, ohc_per_m in J/m^3, dist_to_coast_km,
        platform_number). cell_deg -- cell size in latitude and longitude (deg). cell_days -- cell length (days).
    OUTPUT: one row per occupied cell with the mean lat, lon, time_days, ohc_per_m and dist_to_coast_km of
        its casts, and the first platform_number (as the pipeline keeps).
    """
    keys = [np.floor(window["lat"] / cell_deg), np.floor(window["lon"] / cell_deg),
            np.floor(window["time_days"] / cell_days)]
    cells = window.groupby(keys, sort=False).agg(
        lat=("lat", "mean"), lon=("lon", "mean"), time_days=("time_days", "mean"),
        ohc_per_m=("ohc_per_m", "mean"), dist_to_coast_km=("dist_to_coast_km", "mean"),
        platform_number=("platform_number", "first"),
    )
    return cells.reset_index(drop=True)


def run_bridge(depth_range: tuple[int, int]) -> pd.DataFrame:
    """
    Stage "bridge" for one layer: old scoring protocol under 2 sampling units x 2 sets of bounds.

    WHY: plan verification step. On casts with wide bounds the old protocol ranks Matern ahead of Gibbs; the
    old binned audits ranked Gibbs ahead. Before trusting any new score, find which change flips the ranking:
    the sampling unit (casts vs cells) or the optimiser bounds (wide vs the old configs').

    INPUTS: depth_range -- layer (m).
    OUTPUT: DataFrame (also bridge_d<top>_<bottom>.csv), one row per window x unit ("casts", "cells") x
        bounds ("wide", "old") x model ("M2", "G1"): n (samples), rmsre, std_z, steps_used, noise.
        "old" bounds: Matern time scale 15-45 d; Gibbs time scale 15-200 d, anisotropy 1-4, d_0 up to
        700 km (Skin, Source) or 1500 km (Background), as in the californiav3 configs.
    """
    wide_cfg = load_gibbs_cfg()
    old_cfg = dict(wide_cfg, d_transition_bounds_km=(50.0, 1500.0 if depth_range == (500, 1000) else 700.0))
    settings = {
        ("wide", "M2"): dict(gibbs_cfg=wide_cfg), ("wide", "G1"): dict(gibbs_cfg=wide_cfg),
        ("old", "M2"): dict(gibbs_cfg=old_cfg, time_bounds_days=(15.0, 45.0)),
        ("old", "G1"): dict(gibbs_cfg=old_cfg, time_bounds_days=(15.0, 200.0), aniso_bounds=(1.0, 4.0)),
    }

    def one_window(start: float, window: pd.DataFrame) -> list[dict[str, Any]]:
        """Run the old protocol for every unit x bounds x model combination on one window."""
        rows = []
        for unit, frame in (("casts", window), ("cells", casts_to_cells(window))):
            for (bounds, model), kwargs in settings.items():
                kernel, X, optimizer = build_model(model, frame, None, start + WINDOW_DAYS / 2, WINDOW_DAYS, **kwargs)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    old = old_protocol_score(kernel, X, frame["ohc_per_m"].to_numpy(), optimizer, N_RESTARTS)
                rows.append({"window_start": start, "unit": unit, "bounds": bounds, "model": model,
                             "n": len(frame), **old})
        return rows

    windows = layer_windows(depth_range, load_layer(depth_range))
    nested = Parallel(n_jobs=-1)(delayed(one_window)(start, window) for start, window in windows)
    table = pd.DataFrame([row for rows in nested for row in rows])
    path = os.path.join(redo_dir(), f"bridge_d{depth_range[0]}_{depth_range[1]}.csv")
    table.to_csv(path, index=False)
    print(f"Saved {path}: {len(table)} rows")
    return table


def run_bins_time_bound(
    region: str, lat_step: float, lon_step: float, time_step: float, depth_range: tuple[int, int],
    date_start: str = "2015-01-01", date_end: str = "2015-12-31",
) -> pd.DataFrame:
    """
    Stage "bins" for one layer: rerun the OLD pipeline on the ORIGINAL bins with the time-scale cap lifted.

    WHY: the bridge test showed that, under the old scoring, the Matern-vs-Gibbs ranking follows the
    optimiser bounds. The old Matern config capped the time scale at 45 d (it sat on the cap in 34 of 34
    windows) while Gibbs was allowed 200 d. This reruns the unchanged pipeline function on the same binned
    parquet with only that cap changed, so any difference is due to the cap alone.

    INPUTS: region, lat_step, lon_step (deg), time_step (days), depth_range (m) -- common pipeline signature,
        naming the binned parquet on S3. date_start, date_end -- ISO dates of the run.
    OUTPUT: DataFrame (also bins_timebound_d<top>_<bottom>.csv), one row per window x kernel x cap:
        kernel ("matern0.5", "gibbs"), time_cap_days (45 or 200 = old configs; 1000 = lifted), window_start,
        rmsre, std_z, n_bins, time scale fitted (days), noise_val. The old-cap rows must reproduce the audit
        CSVs; the printout says whether they do.
    CAVEAT: this is still the old scoring (random 10% of bins, noise tuned on them). It isolates the cap;
        it is not honest validation.
    """
    config = get_ae_config(region=region, lat_step=lat_step, lon_step=lon_step, time_step=time_step,
                           depth_range=depth_range, start_date=date_start, end_date=date_end)
    run_id = config["run_id"]
    bins = pd.read_parquet(f"s3://{config['s3_bucket']}/{run_id}.parquet")
    tag = f"d{depth_range[0]}_{depth_range[1]}"
    # Old Gibbs settings per layer: d_0 cap 700 km (Skin, Source), 1500 km (Background, the _d1500 run).
    gibbs_params = dict(load_gibbs_cfg(), anisotropy_lat_lon_ratio=2.0, anisotropy_lat_lon_ratio_bounds=(1.0, 4.0),
                        d_transition_bounds_km=(50.0, 1500.0 if depth_range == (500, 1000) else 700.0))
    gibbs_suffix = "3dgibbs_w45_timelsfix_d1500" if depth_range == (500, 1000) else "3dgibbs_w45_timelsfix"
    runs = [("matern0.5", 45.0, "3dmatern_w45_3dmatern_w45"), ("matern0.5", 1000.0, None),
            ("gibbs", 200.0, gibbs_suffix), ("gibbs", 1000.0, None)]

    def one_run(kernel_type: str, cap: float) -> pd.DataFrame:
        """Run the unchanged pipeline fit for one kernel and one time-scale cap; return its results table."""
        results, _ = analyze_rolling_correlations(
            df=bins, feature_cols=["lat_bin", "lon_bin"], target_col="ohc_per_m", time_col="time_bin",
            window_size_days=45, step_size_days=10, auto_tune=True, mode="3D", kernel_type=kernel_type,
            gibbs_params=gibbs_params if kernel_type == "gibbs" else None,
            time_ls_bounds_days=(15.0, cap), spatial_ls_upper_bound=10,
        )
        return results.assign(kernel=kernel_type, time_cap_days=cap)

    tables = Parallel(n_jobs=4)(delayed(one_run)(kernel_type, cap) for kernel_type, cap, _ in runs)
    for table, (kernel_type, cap, suffix) in zip(tables, runs):
        if suffix is None:
            continue
        # Gate: the old-cap rerun must reproduce the stored audit, or the lifted-cap rows prove nothing.
        run = f"{run_id}_{suffix}"
        audit = pd.read_csv(os.path.join(REPO_DIR, "AEResults", "aelogs", run, f"audit_{run}.csv"))
        worst = float(np.max(np.abs(table["rmsre"].to_numpy() - audit["rmsre"].to_numpy()))) \
            if len(table) == len(audit) else np.nan
        print(f"{tag} {kernel_type} cap {cap:.0f} d: {len(table)} windows (audit {len(audit)}), "
              f"largest |RMSRE - audit| = {worst:.2e}")
    table = pd.concat(tables, ignore_index=True)
    path = os.path.join(redo_dir(), f"bins_timebound_{tag}.csv")
    table.to_csv(path, index=False)
    print(f"Saved {path}: {len(table)} rows")
    return table


def run_checks(depth_range: tuple[int, int], every: int = 6, n_starts: int = 20) -> None:
    """
    Stage "checks" for one layer: multi-start fits and a time-scale likelihood profile.

    WHY: plan Step 7. Earlier work found the Gibbs d_0 scattering by 57-76% of its mean between windows and
    suspected, but never tested, that the optimiser was stopping short (todo [72333ab]). It also found the
    time scale sitting on its cap. These two tables answer both with the likelihood itself.

    INPUTS: depth_range -- layer (m). every -- use every `every`-th window (6 gives 6 windows across the
        year). n_starts -- starting points per model per window.
    OUTPUT: none returned. Writes
        multistart_d<top>_<bottom>.csv: window_start, model ("G1", "R1"), start, lml (log marginal
            likelihood reached, standardised target, all casts of the window), and p_<name> parameters;
        timeprofile_d<top>_<bottom>.csv: window_start, time_ls_days (held value), lml (best likelihood of
            Matern M2 with the time scale held there and everything else refitted).
    """
    tag = f"d{depth_range[0]}_{depth_range[1]}"
    gibbs_cfg = load_gibbs_cfg()
    windows = layer_windows(depth_range, load_layer(depth_range))[::every]
    held_days = [10.0, 20.0, 45.0, 100.0, 200.0, 500.0, 1000.0]

    def one_window(start: float, window: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Multi-start rows and time-profile rows for one window."""
        y = window["ohc_per_m"].to_numpy()
        centre = start + WINDOW_DAYS / 2
        lat, lon = window["lat"].to_numpy(), window["lon"].to_numpy()
        y_km, x_km = _lonlat_to_local_km(lat, lon, lat.mean(), lon.mean())
        # All casts are "training" here: this stage studies the likelihood, not held-out skill.
        field, _ = smoothed_field_excluding(y_km, x_km, window["Rd_km"].to_numpy(), np.arange(len(window)))
        multi, profile = [], []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for model in ("G1", "R1"):
                kernel, X, optimizer = build_model(model, window, field, centre, WINDOW_DAYS, gibbs_cfg)
                fits = multistart_fits(kernel, X, y, n_starts=n_starts, seed=0, optimizer=optimizer)
                for _, fit in fits.iterrows():
                    row = {"window_start": start, "model": model, "start": fit["start"], "lml": fit["lml"]}
                    row.update({f"p_{name}": value for name, value in zip(PARAM_NAMES[model], fit["theta"])})
                    multi.append(row)
            for days in held_days:
                # A 0.1% sliver of bounds holds the time scale at `days`; the other parameters are refitted.
                kernel, X, optimizer = build_model("M2", window, None, centre, WINDOW_DAYS, gibbs_cfg,
                                                   time_bounds_days=(days * 0.999, days * 1.001))
                kernel.k1.k2.length_scale = np.array([300.0, 300.0, days])   # start inside the sliver
                fits = multistart_fits(kernel, X, y, n_starts=4, seed=0, optimizer=optimizer)
                profile.append({"window_start": start, "time_ls_days": days, "lml": float(fits["lml"].max())})
        return multi, profile

    nested = Parallel(n_jobs=-1)(delayed(one_window)(start, window) for start, window in windows)
    pd.DataFrame([row for multi, _ in nested for row in multi]).to_csv(
        os.path.join(redo_dir(), f"multistart_{tag}.csv"), index=False)
    pd.DataFrame([row for _, profile in nested for row in profile]).to_csv(
        os.path.join(redo_dir(), f"timeprofile_{tag}.csv"), index=False)
    print(f"{tag}: multi-start and time profile written for {len(windows)} windows")


def main() -> None:
    """Parse the stage name (and optional layer) and run it for the californiav3 layers."""
    parser = argparse.ArgumentParser(description="Kernel redo driver (task d91c4e7).")
    parser.add_argument("stage", choices=["casts", "time", "full", "cv", "bridge", "bins", "checks"])
    parser.add_argument("--layer", choices=list(LAYERS), default=None, help="one layer only (default: all three)")
    args = parser.parse_args()
    layers = [LAYERS[args.layer]] if args.layer else list(LAYERS.values())
    if args.stage == "time":
        run_timing()
        return
    for depth_range in layers:
        if args.stage == "casts":
            build_cast_table("californiav3", 0.5, 0.5, 10.0, depth_range)
        elif args.stage == "full":
            run_full_fits(depth_range)
        elif args.stage == "bridge":
            run_bridge(depth_range)
        elif args.stage == "checks":
            run_checks(depth_range)
        elif args.stage == "bins":
            run_bins_time_bound("californiav3", 0.5, 0.5, 10.0, depth_range)
        else:
            run_cv(depth_range)


if __name__ == "__main__":
    main()

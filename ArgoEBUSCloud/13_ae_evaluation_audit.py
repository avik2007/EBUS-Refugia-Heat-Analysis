"""
Driver for the evaluation audit: three measurements of how far the kernel redo's scores can be trusted.

WHY THIS FILE EXISTS: the 2015 kernel redo (11_ae_kernel_redo.py) chose Matern for the maps. Three parts of
its scoring were never measured: floats that sit on both sides of a spatial-block fold, where the error-bar
multipliers 1.27 / 1.29 / 1.17 came from (a scratch script that was not kept), and whether the optimiser
finds the best Matern fit (only Gibbs and Rossby had a 20-start check). Plan:
.claude/plans/evaluation-audit-measurements-plan.md, task [7d2b94e]; it feeds the user's own audit [e98c09c].

STATUS (2026-12-25): new; written for one run on californiav3 2015. Results file:
argo_claude_actions/2026-12-25_evaluation_audit_results.md.

USAGE (from the repo root, any order; needs the redo's outputs in AEResults/aelogs/kernel_redo_2015/):
    uv run python ArgoEBUSCloud/13_ae_evaluation_audit.py blocks
    uv run python ArgoEBUSCloud/13_ae_evaluation_audit.py sigma
    uv run python ArgoEBUSCloud/13_ae_evaluation_audit.py starts

STAGES (all on the redo's 34 rolling windows, per layer; M2 = Matern with north, east and time scales):
    blocks -- M2 on the redo's 300 km block folds with three training sets: as in the redo; without the floats
              that also appear in the held-out block; and, as a control, without the same number of other casts.
    sigma  -- M2 with whole floats held out, every held-out cast saved: error-bar multiplier, 68% / 95%
              coverage before and after scaling, and cross-checks on separate months and separate floats.
    starts -- M2 and G1 (Gibbs) fitted from 20 starting points in every window; windows where M2 improves by
              more than 1 nat are rescored with whole floats held out from the better start.

OUTPUT: CSVs in AEResults/aelogs/evaluation_audit_2015/. The redo's folder is only read.

BLOCK FOLDS DEPEND ON THE SOFTWARE VERSION: scikit-learn changed how GroupKFold orders equal-sized groups
(plain argsort in 1.7.2, stable argsort in 1.9.1), so the same 300 km squares are dealt into different folds
than in the November redo. Checked 2026-12-25: on folds rebuilt with 1.7.2 every stored block score is repeated
to 3e-6. Whole-float folds do not depend on the version.

CAVEATS: one year (2015). Windows are 45 d long and start every 10 d, so neighbouring windows share casts and
the pooled counts are not counts of independent casts.
"""
import argparse
import importlib.util
import os
import warnings
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning

from ebus_core.argoebus_gp_physics import _lonlat_to_local_km
from ebus_core.kernel_evaluation import (
    NOISE_BOUNDS,
    PARAM_NAMES,
    block_splits,
    build_model,
    drop_test_floats,
    fit_and_score_fold,
    lofo_splits,
    multistart_fits,
    pooled_scores,
    predict_fold,
    shared_float_fraction,
)


def _load_redo() -> ModuleType:
    """Load the kernel-redo driver by path (its name starts with a digit) to reuse its loaders and settings."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "11_ae_kernel_redo.py")
    spec = importlib.util.spec_from_file_location("kernel_redo_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


redo = _load_redo()
MIN_GAIN_NATS: float = 1.0   # a better start counts only if it raises the log likelihood by more than this


def audit_dir() -> str:
    """Return (and create) the folder holding every CSV of the audit."""
    path = os.path.normpath(os.path.join(redo.REPO_DIR, "AEResults", "aelogs", "evaluation_audit_2015"))
    os.makedirs(path, exist_ok=True)
    return path


def load_windows(
    region: str, lat_step: float, lon_step: float, time_step: float, depth_range: tuple[int, int],
) -> list[tuple[float, pd.DataFrame]]:
    """
    The redo's 34 rolling windows of one layer, each with its casts.

    WHY: the audit must score exactly what the redo scored. The redo's loaders are fixed to one data set, so
    anything else is refused here instead of silently returning californiav3 2015.

    INPUTS: region, lat_step, lon_step (deg), time_step (days), depth_range (m) -- common pipeline signature.
    OUTPUT: list of (window start in days since 1999-01-01, cast table of that window).
    """
    if (region, lat_step, lon_step, time_step) != ("californiav3", 0.5, 0.5, 10.0):
        raise ValueError("The kernel redo exists only for californiav3, 0.5 x 0.5 deg, 10 d (year 2015).")
    return redo.layer_windows(depth_range, redo.load_layer(depth_range))


def sigma_multiplier(z: np.ndarray) -> float:
    """
    Factor by which predicted standard deviations must grow for the z-values to have spread 1.

    INPUTS: z -- (truth - prediction) / predicted standard deviation, one per held-out cast (no units).
    OUTPUT: standard deviation of z about its mean (the redo's Std-Z). Above 1 = error bars too narrow.
    """
    return float(np.std(z))


def separate_halves(starts: np.ndarray, window_days: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Split windows into an early and a late group that share no day.

    WHY: the earlier cross-check used odd against even windows, which overlap by 35 of 45 days.

    INPUTS: starts -- window start days (days since 1999-01-01). window_days -- window length (days).
    OUTPUT: (early, late) boolean masks: early windows end by the middle of the covered period, late windows
        start at or after it. Windows crossing the middle are in neither.
    """
    middle = (starts.min() + starts.max() + window_days) / 2.0
    return starts + window_days <= middle, starts >= middle


def _quiet_score(*args: Any) -> dict[str, Any]:
    """fit_and_score_fold with the optimiser's 'close to bound' warnings silenced; same inputs and output."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return fit_and_score_fold(*args)


def _matern(start: float, window: pd.DataFrame) -> tuple[Any, np.ndarray, Any]:
    """Unfitted M2 kernel, features (north km, east km, days) and optimiser for one window."""
    return build_model("M2", window, None, start + redo.WINDOW_DAYS / 2, redo.WINDOW_DAYS, redo.load_gibbs_cfg())


def run_blocks(
    region: str, lat_step: float, lon_step: float, time_step: float, depth_range: tuple[int, int],
) -> pd.DataFrame:
    """
    Stage "blocks" for one layer: does a float on both sides of a block fold flatter the block scores?

    INPUTS: common pipeline signature; depth_range -- layer (m).
    OUTPUT: DataFrame (also blocks_d<top>_<bottom>.csv), one row per window x fold x variant with the
        fit_and_score_fold sums plus shared (share of held-out casts whose float is also in training) and
        n_dropped (training casts removed). Variants: "redo" (folds as they were), "no_shared_floats",
        "control" (same number of casts removed at random from floats that are NOT in the held-out block, or
        all of them if fewer exist), which shows the cost of simply having less data.
    """
    def one_fold(start: float, window: pd.DataFrame, fold: int, train: np.ndarray, test: np.ndarray
                 ) -> list[dict[str, Any]]:
        """Score the three training sets on one held-out block."""
        floats, y = window["platform_number"].to_numpy(), window["ohc_per_m"].to_numpy()
        kernel, X, optimizer = _matern(start, window)
        clean = drop_test_floats(floats, train, test)
        n_dropped = len(train) - len(clean)
        # Control: drop as many casts as above, but from floats that say nothing special about this block.
        removed = np.random.default_rng(fold).choice(clean, size=min(n_dropped, len(clean)), replace=False)
        variants = {"redo": train, "no_shared_floats": clean, "control": np.setdiff1d(train, removed)}
        shared = shared_float_fraction(floats, train, test)
        rows = []
        for variant, casts in variants.items():
            # With nothing to drop, all three training sets are the same: reuse the first fit.
            if n_dropped == 0 and rows:
                rows.append({**rows[0], "variant": variant})
                continue
            # seed = fold number, as in the redo, so "redo" repeats its fits.
            result = _quiet_score(kernel, X, y, casts, test, optimizer, redo.N_RESTARTS, fold)
            rows.append({"window_start": start, "fold": fold, "variant": variant, "shared": shared,
                         "n_dropped": n_dropped, **result})
        return rows

    jobs = []
    for start, window in load_windows(region, lat_step, lon_step, time_step, depth_range):
        lat, lon = window["lat"].to_numpy(), window["lon"].to_numpy()
        y_km, x_km = _lonlat_to_local_km(lat, lon, lat.mean(), lon.mean())
        jobs += [(start, window, fold, train, test) for fold, (train, test) in enumerate(block_splits(y_km, x_km))]
    nested = Parallel(n_jobs=-1)(delayed(one_fold)(*job) for job in jobs)
    table = pd.DataFrame([row for rows in nested for row in rows])
    tag = f"d{depth_range[0]}_{depth_range[1]}"
    table.to_csv(os.path.join(audit_dir(), f"blocks_{tag}.csv"), index=False)

    # Gate: where a fold holds the same casts as in the redo, the "redo" variant must repeat its stored score.
    # sse_base depends only on which casts are held out, so it tells whether two folds are the same.
    stored = pd.read_csv(os.path.join(redo.redo_dir(), f"cv_{tag}.csv"))
    stored = stored[(stored["scheme"] == "block") & (stored["model"] == "M2")]
    again = table[table["variant"] == "redo"].merge(stored, on=["window_start", "fold"], suffixes=("", "_stored"))
    same = again[np.isclose(again["sse_base"], again["sse_base_stored"], rtol=1e-6)]
    gap = (same["sse"] / same["sse_stored"] - 1.0).abs().max()
    base = table[table["variant"] == "redo"]
    print(f"{tag}: {len(same)}/{len(stored)} folds identical to the redo's (see BLOCK FOLDS in the module docstring); "
          f"on those the squared error differs by at most {gap:.1e}")
    print(f"   held-out casts with their float in training: "
          f"{100 * np.average(base['shared'], weights=base['n_test']):.1f}%; "
          f"folds affected {int((base['shared'] > 0).sum())}/{len(base)}; training casts dropped, median "
          f"{base['n_dropped'].median():.0f} of {base['n_train'].median():.0f}")
    per_window = table.groupby(["variant", "window_start"]).apply(pooled_scores, include_groups=False)
    for variant in ("redo", "no_shared_floats", "control"):
        scores = per_window.loc[variant]
        print(f"   {variant:17s} median RMSE {scores['rmse'].median():.3e} J/m^3, skill {scores['skill'].median():.3f}, "
              f"Std-Z {scores['std_z'].median():.3f}; RMSE worse than redo in "
              f"{int((scores['rmse'] > per_window.loc['redo', 'rmse'] * (1 + 1e-9)).sum())}/34 windows")
    return table


def run_sigma(
    region: str, lat_step: float, lon_step: float, time_step: float, depth_range: tuple[int, int],
) -> pd.DataFrame:
    """
    Stage "sigma" for one layer: error-bar multiplier, coverage and independent cross-checks.

    INPUTS: common pipeline signature; depth_range -- layer (m).
    OUTPUT: per-cast DataFrame (also sigma_casts_d<top>_<bottom>.parquet): window_start, platform_number,
        cast_index, truth, mean, std (J/m^3), noise, z. The summary is printed and saved as
        sigma_summary_d<top>_<bottom>.csv with one row per check: check, n (casts scored), multiplier (the one
        applied), std_z (left after scaling; ideal 1), cover68 and cover95 (ideal 0.68, 0.95).
    """
    def one_fold(start: float, window: pd.DataFrame, fold: int, train: np.ndarray, test: np.ndarray) -> pd.DataFrame:
        """Per-cast predictions for one held-out float."""
        kernel, X, optimizer = _matern(start, window)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            rows = predict_fold(kernel, X, window["ohc_per_m"].to_numpy(), train, test, optimizer,
                                redo.N_RESTARTS, fold)
        return rows.assign(window_start=start, platform_number=window["platform_number"].to_numpy()[test])

    jobs = [(start, window, fold, train, test)
            for start, window in load_windows(region, lat_step, lon_step, time_step, depth_range)
            for fold, (train, test) in enumerate(lofo_splits(window["platform_number"].to_numpy()))]
    casts = pd.concat(Parallel(n_jobs=-1)(delayed(one_fold)(*job) for job in jobs), ignore_index=True)
    casts["z"] = (casts["truth"] - casts["mean"]) / casts["std"]
    tag = f"d{depth_range[0]}_{depth_range[1]}"
    casts.to_parquet(os.path.join(audit_dir(), f"sigma_casts_{tag}.parquet"), index=False)

    def check(name: str, z: np.ndarray, multiplier: float) -> dict[str, Any]:
        """Spread and coverage of z once the error bars are widened by `multiplier`."""
        scaled = z / multiplier
        return {"check": name, "n": len(z), "multiplier": multiplier, "std_z": float(np.std(scaled)),
                "cover68": float(np.mean(np.abs(scaled) < 1.0)), "cover95": float(np.mean(np.abs(scaled) < 1.96))}

    z = casts["z"].to_numpy()
    rows = [check("unscaled", z, 1.0), check("scaled, same casts", z, sigma_multiplier(z))]
    # Separate months: fit the multiplier on one half of the year, apply it to the other.
    early, late = separate_halves(casts["window_start"].to_numpy(), redo.WINDOW_DAYS)
    rows += [check("early -> late", z[late], sigma_multiplier(z[early])),
             check("late -> early", z[early], sigma_multiplier(z[late]))]
    # Separate floats: a random half of the floats sets the multiplier for the other half.
    ids = np.sort(casts["platform_number"].unique())
    half = casts["platform_number"].isin(np.random.default_rng(0).permutation(ids)[: len(ids) // 2]).to_numpy()
    rows += [check("floats A -> B", z[~half], sigma_multiplier(z[half])),
             check("floats B -> A", z[half], sigma_multiplier(z[~half]))]
    # Folds whose noise ended on its lower bound, against the rest, each with its own multiplier.
    on_bound = np.isclose(np.log(casts["noise"]), np.log(NOISE_BOUNDS[0]), atol=1e-3)
    for name, mask in (("noise on lower bound", on_bound), ("noise free", ~on_bound)):
        if mask.any():
            rows.append(check(name, z[mask], sigma_multiplier(z[mask])))
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(audit_dir(), f"sigma_summary_{tag}.csv"), index=False)
    print(f"{tag}: {len(casts)} scored casts, {len(ids)} floats, {len(jobs)} folds")
    print(summary.round(3).to_string(index=False))
    return casts


def run_starts(
    region: str, lat_step: float, lon_step: float, time_step: float, depth_range: tuple[int, int],
    n_starts: int = 20,
) -> pd.DataFrame:
    """
    Stage "starts" for one layer: did the redo's optimiser find the best fit?

    INPUTS: common pipeline signature; depth_range -- layer (m). n_starts -- starting points per window.
    OUTPUT: DataFrame (also starts_d<top>_<bottom>.csv), one row per window x model ("M2", "G1"): lml_redo
        and lml_best (log marginal likelihood, nats), gain (best - redo), n_near_best (starts within 0.1 nat
        of the best), and r_<name> / p_<name>, each parameter in the redo and at the best start (natural
        units: km, days). For M2 windows gaining more than MIN_GAIN_NATS, rescore_d<top>_<bottom>.csv holds
        the whole-float scores from the redo's start and from the better start.
    """
    tag = f"d{depth_range[0]}_{depth_range[1]}"
    stored = pd.read_csv(os.path.join(redo.redo_dir(), f"fullfit_{tag}.csv")).set_index(["window_start", "model"])
    windows = load_windows(region, lat_step, lon_step, time_step, depth_range)

    def one_window(start: float, window: pd.DataFrame, model: str) -> dict[str, Any]:
        """Best of n_starts fits against the redo's stored fit, all casts of the window used."""
        kernel, X, optimizer = build_model(model, window, None, start + redo.WINDOW_DAYS / 2, redo.WINDOW_DAYS,
                                           redo.load_gibbs_cfg())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fits = multistart_fits(kernel, X, window["ohc_per_m"].to_numpy(), n_starts, 0, optimizer)
        best, old = fits.loc[fits["lml"].idxmax()], stored.loc[(start, model)]
        row = {"window_start": start, "model": model, "lml_redo": old["lml"], "lml_best": best["lml"],
               "gain": best["lml"] - old["lml"], "n_near_best": int((fits["lml"] > best["lml"] - 0.1).sum())}
        for name, value in zip(PARAM_NAMES[model], best["theta"]):
            row[f"r_{name}"], row[f"p_{name}"] = old[f"p_{name}"], value
        return row

    table = pd.DataFrame(Parallel(n_jobs=-1)(
        delayed(one_window)(start, window, model) for start, window in windows for model in ("M2", "G1")))
    table.to_csv(os.path.join(audit_dir(), f"starts_{tag}.csv"), index=False)
    for model, rows in table.groupby("model"):
        moved = rows[rows["gain"] > MIN_GAIN_NATS]
        print(f"{tag} {model}: {len(moved)}/{len(rows)} windows gain > {MIN_GAIN_NATS:.0f} nat; largest gain "
              f"{rows['gain'].max():.3f}, smallest {rows['gain'].min():.3f}; starts reaching the best, median "
              f"{rows['n_near_best'].median():.0f}/{n_starts}")

    better = table[(table["model"] == "M2") & (table["gain"] > MIN_GAIN_NATS)].set_index("window_start")
    if better.empty:
        return table
    rescored = []
    for start, window in windows:
        if start not in better.index:
            continue
        y = window["ohc_per_m"].to_numpy()
        kernel, X, optimizer = _matern(start, window)
        theta = np.log([better.loc[start, f"p_{name}"] for name in PARAM_NAMES["M2"]])
        for origin, first in (("redo", kernel), ("better", kernel.clone_with_theta(theta))):
            folds = Parallel(n_jobs=-1)(
                delayed(_quiet_score)(first, X, y, train, test, optimizer, redo.N_RESTARTS, fold)
                for fold, (train, test) in enumerate(lofo_splits(window["platform_number"].to_numpy())))
            rescored.append({"window_start": start, "start": origin, **pooled_scores(pd.DataFrame(folds))})
    rescored = pd.DataFrame(rescored)
    rescored.to_csv(os.path.join(audit_dir(), f"rescore_{tag}.csv"), index=False)
    print(rescored[["window_start", "start", "rmse", "skill", "std_z"]].to_string(index=False))
    return table


def main() -> None:
    """Parse the stage name (and optional layer) and run it for the californiav3 2015 layers."""
    stages = {"blocks": run_blocks, "sigma": run_sigma, "starts": run_starts}
    parser = argparse.ArgumentParser(description="Evaluation audit driver (task 7d2b94e).")
    parser.add_argument("stage", choices=list(stages))
    parser.add_argument("--layer", choices=list(redo.LAYERS), default=None, help="one layer only (default: all)")
    args = parser.parse_args()
    for depth_range in [redo.LAYERS[args.layer]] if args.layer else redo.LAYERS.values():
        stages[args.stage]("californiav3", 0.5, 0.5, 10.0, depth_range)


if __name__ == "__main__":
    main()

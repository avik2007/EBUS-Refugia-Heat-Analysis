"""
Tables and figures of the kernel redo, built only from the CSVs that 11_ae_kernel_redo.py wrote.

WHY THIS FILE EXISTS: the user asked for human-readable plots of the redone Matern / Gibbs / Rossby
evaluation (2026-11-15, task [d91c4e7], plan .claude/plans/read-the-records-of-resilient-pearl.md). Keeping
plotting apart from fitting means a figure can be redrawn in seconds without refitting anything.

STATUS (2026-11-15): new. Run on the californiav3 2015 redo outputs.

USAGE (from the repo root, after stages casts, full, cv, bridge, bins, checks of 11_ae_kernel_redo.py):
    conda run -n ebus-cloud-env python ArgoEBUSCloud/12_ae_kernel_redo_plots.py
    conda run -n ebus-cloud-env python ArgoEBUSCloud/12_ae_kernel_redo_plots.py --maps    (adds the map figures; refits 6 windows)

INPUT: AEResults/aelogs/kernel_redo_2015/*.csv, *.parquet.
OUTPUT: tables in the same folder (summary_scores.csv, pair_tests.csv); figures in
AEResults/aeplots/kernel_redo_2015/ (fig01 ... fig11). fig08 and fig11 (Rossby radius; Rossby radius vs heat
content) need only stages casts + compute_profile_c1.py and can be drawn alone with --rossby-only.

CONVENTIONS: distances in km. Heat-content errors are shown in degC-equivalent: J/m^3 divided by
RHO_CP = 4.1e6 J/m^3/K (sea water density x heat capacity, about 1025 kg/m^3 x 3990 J/kg/K), so 0.1 degC
means the layer-mean temperature is off by a tenth of a degree. "Held out" always means whole floats
(leave-one-float-out) unless a panel says otherwise. Colours mark the kernel family (Matern blue, Gibbs /
squared-exponential orange, Rossby-type aqua, no-kernel references grey); every mark also has a text label.
"""
import argparse
import importlib.util
import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor

from ebus_core.ae_utils import calculate_dist_to_coast
from ebus_core.argoebus_gp_physics import _lonlat_to_local_km
from ebus_core.fitted_kernel_maps import ocean_mask
from ebus_core.profile_mld import profile_mld_table
from ebus_core.profile_pull import PROFILE_KEY
from ebus_core.kernel_evaluation import (
    OMEGA,
    build_model,
    pooled_scores,
    smoothed_field_excluding,
)

REPO_DIR: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LOG_DIR: str = os.path.normpath(os.path.join(REPO_DIR, "AEResults", "aelogs", "kernel_redo_2015"))
PLOT_DIR: str = os.path.normpath(os.path.join(REPO_DIR, "AEResults", "aeplots", "kernel_redo_2015"))
sys.path.insert(0, REPO_DIR)  # compare_kernels.py lives at the repo root
from compare_kernels import dm_test  # noqa: E402

RHO_CP: float = 4.1e6  # J/m^3 per degC: converts heat-content error to a temperature error
LAYERS: dict[str, str] = {"Skin (0-100 m)": "d0_100", "Source (150-400 m)": "d150_400",
                          "Background (500-1000 m)": "d500_1000"}
# Report order and plain names; the number is the count of fitted parameters.
MODEL_NAMES: dict[str, str] = {
    "B0": "Window mean (0)", "B1": "Tilted plane (3)", "M1": "Matern, no time (3)", "M2": "Matern (4)",
    "S2": "Squared-exp., no coast (4)", "G2": "Gibbs, fixed switch (3)", "G1": "Gibbs, coast switch (5)",
    "R0": "Latitude-only scale (4)", "R1": "Rossby-radius scale (4)",
}
N_PARAMS: dict[str, int] = {"B0": 0, "B1": 3, "M1": 3, "M2": 4, "S2": 4, "G2": 3, "G1": 5, "R0": 4, "R1": 4}
SCHEME_NAMES: dict[str, str] = {"lofo": "whole floats held out", "kfold": "random casts held out",
                                "block": "300 km blocks held out"}
# Validated categorical colours (dataviz skill palette, light surface): one per kernel family.
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8985"
MODEL_COLOR: dict[str, str] = {"B0": GREY, "B1": GREY, "M1": BLUE, "M2": BLUE, "S2": ORANGE, "G2": ORANGE,
                               "G1": ORANGE, "R0": AQUA, "R1": AQUA}
SURFACE, INK, INK_SOFT, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# Model pairs tested for a difference: (a, b, the question the pair answers).
PAIRS: list[tuple[str, str, str]] = [
    ("M2", "G1", "Matern vs Gibbs (the old comparison)"),
    ("M2", "S2", "kernel shape: exponential vs squared-exponential"),
    ("S2", "G1", "does the coast switch help"),
    ("G2", "G1", "does refitting the switch per window help"),
    ("M1", "M2", "does the time dimension help"),
    ("S2", "R1", "does a Rossby-radius scale beat a constant scale"),
    ("R0", "R1", "does stratification add to latitude"),
    ("M2", "R1", "Matern vs Rossby"),
    ("B1", "M2", "is a Gaussian process better than a plane"),
]


def style_axes(ax: plt.Axes) -> None:
    """Apply the shared look: quiet grid behind the data, no top/right frame, soft tick labels."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=9)


def save(fig: plt.Figure, name: str, title: str, note: str) -> None:
    """
    Add the title and the how-to-read note, then write the figure.

    INPUTS: fig -- finished figure. name -- file name without extension. title -- one plain sentence.
        note -- one or two lines under the title saying what was held out and how to read the marks.
    OUTPUT: PNG at AEResults/aeplots/kernel_redo_2015/<name>.png (150 dpi); the path is printed.
    """
    fig.patch.set_facecolor(SURFACE)
    fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.955, note, ha="left", va="top", fontsize=9, color=INK_SOFT, linespacing=1.4)
    os.makedirs(PLOT_DIR, exist_ok=True)
    path = os.path.join(PLOT_DIR, f"{name}.png")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved {path}")


def day_to_date(days: pd.Series | np.ndarray | float) -> pd.DatetimeIndex | pd.Timestamp:
    """Convert pipeline days (since 1999-01-01) to calendar dates."""
    return pd.Timestamp("1999-01-01") + pd.to_timedelta(days, unit="D")


# ------------------------------------------------------------------ tables

def window_scores(tag: str) -> pd.DataFrame:
    """
    Scores per window, hold-out scheme and model for one layer, pooling the folds of each scheme.

    INPUTS: tag -- layer tag such as "d150_400".
    OUTPUT: DataFrame with window_start (days since 1999-01-01), scheme, model and the pooled_scores columns
        (rmse and train_rmse in J/m^3, skill, std_z, cover68, cover95, log_score, overfit_gap), plus
        n_failed (fits that raised an error; their folds are missing from the pool).
    """
    cv = pd.read_csv(os.path.join(LOG_DIR, f"cv_{tag}.csv"))
    cv["failed"] = cv["error"].fillna("") != ""
    rows = []
    for (start, scheme, model), folds in cv.groupby(["window_start", "scheme", "model"]):
        pooled = pooled_scores(folds[~folds["failed"]])
        rows.append({"window_start": start, "scheme": scheme, "model": model, **pooled.to_dict(),
                     "n_failed": int(folds["failed"].sum())})
    return pd.DataFrame(rows)


def all_scores() -> pd.DataFrame:
    """window_scores for the three layers stacked, with a `layer` column holding the layer's plain name."""
    return pd.concat([window_scores(tag).assign(layer=layer) for layer, tag in LAYERS.items()], ignore_index=True)


def summary_table(scores: pd.DataFrame) -> pd.DataFrame:
    """
    One row per layer, scheme and model: the median over the 34 windows of every score.

    INPUTS: scores -- output of all_scores.
    OUTPUT: DataFrame (also summary_scores.csv) with skill, rmse_degC, train_rmse_degC, overfit_gap_degC,
        rmsre_pct, std_z, cover68, cover95, log_score (medians), skill_q25 and skill_q75 (spread between
        windows), n_params, and n_failed (total failed fits).
    """
    rows = []
    for (layer, scheme, model), g in scores.groupby(["layer", "scheme", "model"], sort=False):
        rows.append({
            "layer": layer, "scheme": scheme, "model": model, "model_name": MODEL_NAMES[model],
            "n_params": N_PARAMS[model], "skill": g["skill"].median(),
            "skill_q25": g["skill"].quantile(0.25), "skill_q75": g["skill"].quantile(0.75),
            "rmse_degC": g["rmse"].median() / RHO_CP, "train_rmse_degC": g["train_rmse"].median() / RHO_CP,
            "overfit_gap_degC": g["overfit_gap"].median() / RHO_CP, "rmsre_pct": 100 * g["rmsre"].median(),
            "std_z": g["std_z"].median(), "cover68": g["cover68"].median(), "cover95": g["cover95"].median(),
            "log_score": g["log_score"].median(), "n_failed": int(g["n_failed"].sum()),
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(LOG_DIR, "summary_scores.csv"), index=False)
    return table


def pair_tests(scores: pd.DataFrame) -> pd.DataFrame:
    """
    Paired significance tests between models on per-window held-out error.

    WHY: lesson #5. The 34 windows overlap (45 d wide, 10 d apart), so their errors are autocorrelated; the
    Diebold-Mariano test with the HLN small-sample correction (compare_kernels.dm_test) accounts for that.

    INPUTS: scores -- output of all_scores.
    OUTPUT: DataFrame (also pair_tests.csv), one row per layer, scheme and pair: model_a, model_b, question,
        rmse_a_degC and rmse_b_degC (medians), b_better_windows (windows where b has the lower error, of
        n_windows), p_two_sided (lag 4, the config-derived lag), p_two_sided_lag5 (sensitivity to the lag
        convention), and p_holm (Holm-corrected across all rows of the same scheme).
        A small p with b_better_windows above half means b is better; below half means a is better.
    """
    rows = []
    for (layer, scheme), g in scores.groupby(["layer", "scheme"], sort=False):
        wide = g.pivot(index="window_start", columns="model", values="rmse").sort_index()
        for a, b, question in PAIRS:
            pair = wide[[a, b]].dropna()
            p4 = dm_test(pair[a].to_numpy(), pair[b].to_numpy())[2]
            p5 = dm_test(pair[a].to_numpy(), pair[b].to_numpy(), lag=5)[2]
            rows.append({
                "layer": layer, "scheme": scheme, "model_a": a, "model_b": b, "question": question,
                "rmse_a_degC": pair[a].median() / RHO_CP, "rmse_b_degC": pair[b].median() / RHO_CP,
                "b_better_windows": int((pair[b] < pair[a]).sum()), "n_windows": len(pair),
                "p_two_sided": float(p4), "p_two_sided_lag5": float(p5),
            })
    table = pd.DataFrame(rows)
    # Holm: sort p-values, multiply the i-th smallest by (m - i), keep the running maximum, cap at 1.
    table["p_holm"] = np.nan
    for _, index in table.groupby("scheme").groups.items():
        p = table.loc[index, "p_two_sided"].sort_values()
        adjusted = np.minimum(np.maximum.accumulate(p.to_numpy() * (len(p) - np.arange(len(p)))), 1.0)
        table.loc[p.index, "p_holm"] = adjusted
    table.to_csv(os.path.join(LOG_DIR, "pair_tests.csv"), index=False)
    return table


# ------------------------------------------------------------------ figures from the CV table

def dot_rows(ax: plt.Axes, models: list[str], centre: pd.Series, low: pd.Series, high: pd.Series) -> None:
    """
    Draw one labelled row per model: a dot at `centre` with a thin bar from `low` to `high`.

    INPUTS: ax -- axes. models -- model IDs, top row first. centre, low, high -- Series indexed by model ID
        in the x-axis units (bar = spread between windows).
    """
    for row, model in enumerate(models):
        y = len(models) - 1 - row
        ax.plot([low[model], high[model]], [y, y], color=MODEL_COLOR[model], linewidth=2, solid_capstyle="round")
        ax.plot(centre[model], y, "o", color=MODEL_COLOR[model], markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=1.5)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([MODEL_NAMES[m] for m in reversed(models)], color=INK)
    ax.set_ylim(-0.6, len(models) - 0.4)


def fig_skill(summary: pd.DataFrame) -> None:
    """Figure 1: held-out skill of every model, per layer, whole floats held out."""
    models = ["B1", "M1", "M2", "S2", "G2", "G1", "R0", "R1"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharey=True)
    for ax, layer in zip(axes, LAYERS):
        s = summary[(summary["layer"] == layer) & (summary["scheme"] == "lofo")].set_index("model")
        dot_rows(ax, models, s["skill"], s["skill_q25"], s["skill_q75"])
        best = s.loc[models, "skill"].idxmax()
        ax.set_title(f"{layer}\nbest: {MODEL_NAMES[best]}, {s.loc[best, 'skill']:.2f}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("skill (1 = perfect, 0 = no better than the window mean)", fontsize=9, color=INK_SOFT)
        ax.axvline(0, color=INK_SOFT, linewidth=0.8)
        style_axes(ax)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.76, bottom=0.13, wspace=0.08)
    save(fig, "fig01_skill_by_model",
         "How well each model predicts floats it has never seen",
         "Each dot: median over the 34 windows of 2015; bar: middle half of the windows. Whole floats held out, "
         "model refitted each time, nothing tuned on the held-out casts.\nNumber in brackets = fitted parameters. "
         "Blue = Matern family, orange = Gibbs / squared-exponential family, aqua = Rossby-type, grey = no kernel.")


def fig_optimism(scores: pd.DataFrame) -> None:
    """Figure 2: the same two kernels under the old scoring and under the three honest schemes."""
    columns = [("old", "old scoring:\nrandom 10%,\nnoise tuned on it"), ("kfold", "random casts\nheld out"),
               ("lofo", "whole floats\nheld out"), ("block", "300 km blocks\nheld out")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=False)
    for ax, (layer, tag) in zip(axes, LAYERS.items()):
        full = pd.read_csv(os.path.join(LOG_DIR, f"fullfit_{tag}.csv"))
        for offset, model in ((-0.12, "M2"), (0.12, "G1")):
            values = [100 * full.loc[full["model"] == model, "old_rmsre"].median()]
            values += [100 * scores[(scores["layer"] == layer) & (scores["scheme"] == key)
                                    & (scores["model"] == model)]["rmsre"].median() for key, _ in columns[1:]]
            x = np.arange(len(columns)) + offset
            ax.plot(x, values, "o", color=MODEL_COLOR[model], markersize=9, markeredgecolor=SURFACE, markeredgewidth=1.5)
            for xi, value in zip(x, values):
                ax.annotate(f"{value:.1f}", (xi, value), textcoords="offset points",
                            xytext=(-9 if offset < 0 else 9, 0), ha="right" if offset < 0 else "left",
                            va="center", fontsize=8, color=INK_SOFT)
            ax.annotate("Matern" if model == "M2" else "Gibbs", (x[-1], values[-1]), textcoords="offset points",
                        xytext=(0, 11), ha="center", fontsize=9, color=INK, fontweight="bold")
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels([label for _, label in columns], fontsize=8)
        ax.set_xlim(-0.6, len(columns) - 0.4)
        ax.set_ylim(bottom=0)
        ax.margins(y=0.18)
        ax.set_title(layer, fontsize=10, color=INK, loc="left")
        ax.set_ylabel("relative error, RMSRE (%)" if ax is axes[0] else "", fontsize=9, color=INK_SOFT)
        style_axes(ax)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.78, bottom=0.2, wspace=0.16)
    save(fig, "fig02_old_scoring_vs_honest",
         "The old scoring understated the error; holding out whole floats or regions shows the real size",
         "Median relative error over the 34 windows, same casts and same two kernels in every column "
         "(blue Matern, orange Gibbs coast switch). RMSRE is the old metric,\nkept here only so the columns "
         "can be compared; it depends on where the temperature zero is set.")


def fig_calibration(summary: pd.DataFrame) -> None:
    """Figure 3: are the error bars honest? Share of held-out casts inside the 68% and 95% intervals."""
    models = ["M1", "M2", "S2", "G2", "G1", "R0", "R1"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    for ax, layer in zip(axes, LAYERS):
        s = summary[(summary["layer"] == layer) & (summary["scheme"] == "lofo")].set_index("model")
        for row, model in enumerate(models):
            y = len(models) - 1 - row
            ax.plot(100 * s.loc[model, "cover68"], y, "o", color=MODEL_COLOR[model], markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
            ax.plot(100 * s.loc[model, "cover95"], y, "s", color=MODEL_COLOR[model], markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
        for target, label in ((68, "68% target\n(circles)"), (95, "95% target\n(squares)")):
            ax.axvline(target, color=INK_SOFT, linewidth=1, linestyle=(0, (4, 3)))
            # Right-aligned just left of the line, so the dashed line does not run through the words.
            ax.text(target - 1, len(models) - 0.35, label, ha="right", va="bottom", fontsize=8, color=INK_SOFT)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([MODEL_NAMES[m] for m in reversed(models)], color=INK)
        ax.set_ylim(-0.6, len(models) + 0.5)
        ax.set_xlim(30, 100)
        ax.set_xlabel("held-out casts inside the predicted interval (%)", fontsize=9, color=INK_SOFT)
        ax.set_title(layer, fontsize=10, color=INK, loc="left")
        style_axes(ax)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.8, bottom=0.13, wspace=0.08)
    save(fig, "fig03_error_bar_honesty",
         "Are the predicted error bars honest? Marks left of a dashed line mean error bars too narrow",
         "Whole floats held out; median over the 34 windows. A well-calibrated model puts 68% of unseen casts "
         "inside its 68% interval (circle on the left line)\nand 95% inside its 95% interval (square on the right "
         "line). No noise tuning on held-out data, unlike the old Std-Z numbers.")


def fig_overfit(summary: pd.DataFrame) -> None:
    """Figure 4: error on the casts a model was fitted to vs on floats it never saw, per model."""
    models = ["B1", "M1", "M2", "S2", "G2", "G1", "R0", "R1"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharey=True)
    for ax, layer in zip(axes, LAYERS):
        s = summary[(summary["layer"] == layer) & (summary["scheme"] == "lofo")].set_index("model")
        for row, model in enumerate(models):
            y = len(models) - 1 - row
            train, test = s.loc[model, "train_rmse_degC"], s.loc[model, "rmse_degC"]
            ax.plot([train, test], [y, y], color=MODEL_COLOR[model], linewidth=2, solid_capstyle="round")
            ax.plot(train, y, "o", markerfacecolor=SURFACE, markeredgecolor=MODEL_COLOR[model], markersize=8, markeredgewidth=2)
            ax.plot(test, y, "o", color=MODEL_COLOR[model], markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5)
            ax.annotate(f"{test:.2f}", (test, y), textcoords="offset points", xytext=(8, 0), va="center",
                        fontsize=8, color=INK_SOFT)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([MODEL_NAMES[m] for m in reversed(models)], color=INK)
        ax.set_ylim(-0.6, len(models) - 0.4)
        # Explicit limits: a little room left of zero for hollow dots near 0, 20% on the right for the numbers.
        largest = s.loc[models, "rmse_degC"].max()
        ax.set_xlim(-0.04 * largest, 1.2 * largest)
        ax.set_xlabel("error in layer-mean temperature (degC)", fontsize=9, color=INK_SOFT)
        ax.set_title(layer, fontsize=10, color=INK, loc="left")
        style_axes(ax)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.8, bottom=0.13, wspace=0.08)
    save(fig, "fig04_fitted_vs_unseen_error",
         "Overfitting check: error on casts the model was fitted to (hollow) vs on floats it never saw (filled)",
         "A long line means the model looks far better on its own training casts than on new floats. "
         "Median over the 34 windows; whole floats held out.\nNumber in brackets = fitted parameters; the "
         "number beside each filled dot is the unseen-float error.")


def fig_error_through_year(scores: pd.DataFrame) -> None:
    """Figure 5: held-out error of four models in every window of 2015, per layer."""
    models = [("M2", BLUE, "-"), ("S2", ORANGE, (0, (4, 2))), ("G1", ORANGE, "-"), ("R1", AQUA, "-")]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.6), sharex=True)
    for ax, layer in zip(axes, LAYERS):
        g = scores[(scores["layer"] == layer) & (scores["scheme"] == "lofo")]
        ends = []  # (last error in degC, model name, last date) per line, for the end-of-line names
        for model, color, dash in models:
            line = g[g["model"] == model].sort_values("window_start")
            # .to_numpy(): a Series in gives a Series out, and dates[-1] on a Series is a label lookup (KeyError).
            dates = day_to_date((line["window_start"] + 22.5).to_numpy())
            ax.plot(dates, line["rmse"] / RHO_CP, color=color, linewidth=2, linestyle=dash)
            ends.append((line["rmse"].iloc[-1] / RHO_CP, MODEL_NAMES[model].split(" (")[0], dates[-1]))
        ax.set_ylim(bottom=0)
        # Name each line at its right end. Lines that end close together would print their names on top of
        # each other, so walk up from the lowest and push a name up until it clears the one below it.
        min_gap = 0.075 * ax.get_ylim()[1]
        label_y = -np.inf
        for value, name, last_date in sorted(ends):
            label_y = max(value, label_y + min_gap)
            ax.annotate(name, (last_date, label_y), textcoords="offset points", xytext=(6, 0), va="center",
                        fontsize=8, color=INK)
        ax.set_ylabel("unseen-float error (degC)", fontsize=9, color=INK_SOFT)
        ax.set_title(layer, fontsize=10, color=INK, loc="left")
        style_axes(ax)
    axes[-1].set_xlabel("centre of the 45-day window (2015)", fontsize=9, color=INK_SOFT)
    fig.subplots_adjust(left=0.07, right=0.83, top=0.88, bottom=0.07, hspace=0.25)
    save(fig, "fig05_error_through_2015",
         "Unseen-float error through 2015, window by window",
         "Whole floats held out. Blue Matern; orange solid Gibbs coast switch; orange dashed squared-exponential "
         "without coast dependence; aqua Rossby-radius scale.")


def fig_fitted_scales() -> None:
    """Figure 6: fitted length scales (km) and time scales (days) through 2015, from the all-casts fits."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharex=True)
    for column, (layer, tag) in enumerate(LAYERS.items()):
        full = pd.read_csv(os.path.join(LOG_DIR, f"fullfit_{tag}.csv"))
        matern = full[full["model"] == "M2"].sort_values("window_start")
        squared = full[full["model"] == "S2"].sort_values("window_start")
        gibbs = full[full["model"] == "G1"].sort_values("window_start")
        # .to_numpy(): keeps dates positional (DatetimeIndex) so dates[2] below is the third window, not a label.
        dates = day_to_date((matern["window_start"] + 22.5).to_numpy())
        top, bottom = axes[0, column], axes[1, column]
        top.plot(dates, matern["p_l_lat_km"], color=BLUE, linewidth=2)
        top.plot(dates, matern["p_l_lon_km"], color=BLUE, linewidth=2, linestyle=(0, (4, 2)))
        top.plot(dates, squared["p_alpha"], color=ORANGE, linewidth=2)
        top.axhspan(100, 400, color=ORANGE, alpha=0.12, linewidth=0)
        top.set_yscale("log")
        top.set_ylim(20, 3000)
        top.set_title(layer, fontsize=10, color=INK, loc="left")
        bottom.plot(dates, matern["p_time_ls_days"], color=BLUE, linewidth=2)
        bottom.plot(dates, gibbs["p_time_ls_days"], color=ORANGE, linewidth=2)
        bottom.axhline(45, color=INK_SOFT, linewidth=1, linestyle=(0, (4, 3)))
        bottom.set_yscale("log")
        bottom.set_ylim(2, 1000)
        if column == 0:
            top.set_ylabel("length scale (km)", fontsize=9, color=INK_SOFT)
            bottom.set_ylabel("time scale (days)", fontsize=9, color=INK_SOFT)
        for ax in (top, bottom):
            style_axes(ax)
            # One tick every second month, month name only: twelve rotated dates ran into each other.
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 3, 5, 7, 9, 11)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    # One key above the panels. Words inside the panels sat on top of the lines they named.
    key = [
        Line2D([], [], color=BLUE, linewidth=2, label="Matern: north-south scale (top), time scale (bottom)"),
        Line2D([], [], color=BLUE, linewidth=2, linestyle=(0, (4, 2)), label="Matern: east-west scale (top)"),
        Line2D([], [], color=ORANGE, linewidth=2,
               label="top: squared-exp. north-south scale; bottom: Gibbs time scale"),
        Patch(color=ORANGE, alpha=0.12, label="range the Gibbs length scale is locked to, 100-400 km"),
        Line2D([], [], color=INK_SOFT, linewidth=1, linestyle=(0, (4, 3)), label="window length, 45 days"),
    ]
    fig.legend(handles=key, loc="upper left", bbox_to_anchor=(0.055, 0.895), ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.79, bottom=0.06, wspace=0.14, hspace=0.12)
    save(fig, "fig06_fitted_scales_through_2015",
         "Fitted length scales (top, km) and time scales (bottom, days) through 2015",
         "Each window fitted on all its casts. Axis limits are the optimiser bounds: a line on the top or bottom "
         "edge is a fit pinned at a bound.\nA time scale far above the 45-day window means the data in one window "
         "cannot tell it from 'no change in time'.")


def fig_d0() -> None:
    """Figure 7: is the Gibbs switch distance d_0 pinned down? Multi-start results per window and layer."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.0), sharex="col")
    for column, (layer, tag) in enumerate(LAYERS.items()):
        multi = pd.read_csv(os.path.join(LOG_DIR, f"multistart_{tag}.csv"))
        gibbs = multi[multi["model"] == "G1"]
        top, bottom = axes[0, column], axes[1, column]
        for position, (start, g) in enumerate(gibbs.groupby("window_start")):
            best = g["lml"].max()
            near = g[g["lml"] >= best - 1.0]           # starts that reach within 1 log-likelihood unit of the best
            top.plot(np.full(len(g), position), g["p_d0_km"], "o", color=GREY, markersize=4, alpha=0.6)
            top.plot(np.full(len(near), position), near["p_d0_km"], "o", color=ORANGE, markersize=7,
                     markeredgecolor=SURFACE, markeredgewidth=1)
            default = g[g["start"] == 0]["lml"].iloc[0]
            bottom.bar(position, best - default, width=0.5, color=ORANGE)
            bottom.annotate(f"{len(near)}/{len(g)}", (position, best - default), textcoords="offset points",
                            xytext=(0, 3), ha="center", fontsize=8, color=INK_SOFT)
        labels = [day_to_date(start + 22.5).strftime("%b %d") for start in sorted(gibbs["window_start"].unique())]
        top.set_yscale("log")
        top.set_ylim(50, 1500)
        top.set_title(layer, fontsize=10, color=INK, loc="left")
        bottom.set_xticks(range(len(labels)))
        bottom.set_xticklabels(labels, fontsize=8)
        if column == 0:
            top.set_ylabel("fitted switch distance d_0 (km from coast)", fontsize=9, color=INK_SOFT)
            bottom.set_ylabel("log-likelihood missed by the default start", fontsize=9, color=INK_SOFT)
        bottom.set_xlabel("window centre (2015)", fontsize=9, color=INK_SOFT)
        for ax in (top, bottom):
            style_axes(ax)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.85, bottom=0.09, wspace=0.16, hspace=0.1)
    save(fig, "fig07_gibbs_switch_distance",
         "Gibbs coast-switch distance d_0: where 20 different starting points end up",
         "Top: every dot is one fit of the same window from a different start. Orange = fits within 1 "
         "log-likelihood unit of the best one (equally good); grey = worse fits.\nOrange dots spread over "
         "hundreds of km mean the data cannot pin d_0 down. Bottom: how much likelihood the pipeline's single "
         "default start leaves behind; label = equally-good fits out of 20.")


def fig_rossby_radius() -> None:
    """Figure 8: the Rossby radius of every 2015 cast, on a map and against latitude."""
    c1 = pd.read_parquet(os.path.join(LOG_DIR, "profile_c1_californiav3_20150101_20151231.parquet"))
    c1 = c1[c1["Rd_km"].notna()]
    fig = plt.figure(figsize=(13.5, 5.6))
    ax_map = fig.add_axes([0.02, 0.06, 0.42, 0.76], projection=ccrs.PlateCarree())
    ax_map.set_extent([-136, -114, 29, 49])
    ax_map.add_feature(cfeature.LAND, facecolor="#e9e8e4", edgecolor=INK_SOFT, linewidth=0.5)
    # One hue, light to dark; the palest quarter of the ramp is cut off so small values stay visible on white.
    blues = matplotlib.colors.LinearSegmentedColormap.from_list("blues_cut", plt.cm.Blues(np.linspace(0.25, 1.0, 256)))
    points = ax_map.scatter(c1["lon"], c1["lat"], c=c1["Rd_km"], s=9, cmap=blues, vmin=12, vmax=24,
                            transform=ccrs.PlateCarree())
    grid = ax_map.gridlines(draw_labels=True, color=GRID, linewidth=0.6)
    grid.top_labels = grid.right_labels = False
    bar = fig.colorbar(points, ax=ax_map, fraction=0.04, pad=0.02)
    bar.set_label("Rossby radius (km)", fontsize=9, color=INK_SOFT)
    ax = fig.add_axes([0.56, 0.12, 0.42, 0.68])
    ax.plot(c1["lat"], c1["Rd_km"], "o", color=AQUA, markersize=3, alpha=0.35)
    lat = np.linspace(30, 48, 100)
    # Latitude-only curve: the median wave speed of all casts divided by the local Coriolis parameter.
    c_median = float(c1["c1_eig"].median())
    ax.plot(lat, c_median / (2 * OMEGA * np.sin(np.radians(lat))) / 1000.0, color=INK, linewidth=2)
    ax.text(0.03, 0.05, f"black line = latitude only:\nmedian wave speed ({c_median:.2f} m/s) / Coriolis parameter",
            transform=ax.transAxes, fontsize=9, color=INK)
    predicted = c_median / np.abs(c1["f"]) / 1000.0
    share = 1 - np.sum((c1["Rd_km"] - predicted) ** 2) / np.sum((c1["Rd_km"] - c1["Rd_km"].mean()) ** 2)
    ax.set_xlabel("latitude (deg N)", fontsize=9, color=INK_SOFT)
    ax.set_ylabel("Rossby radius (km)", fontsize=9, color=INK_SOFT)
    ax.set_title(f"Latitude alone explains {100 * share:.0f}% of the spread between casts", fontsize=10,
                 color=INK, loc="left")
    style_axes(ax)
    save(fig, "fig08_rossby_radius_2015",
         f"Rossby radius of {len(c1):,} casts in 2015: {c1['Rd_km'].quantile(0.01):.0f}-"
         f"{c1['Rd_km'].quantile(0.99):.0f} km, set mostly by latitude",
         "First-mode Rossby radius = internal wave speed / Coriolis parameter, from each cast's own density "
         "profile down to 1000 dbar (so smaller than full-depth published values).\nPROVISIONAL: the wave-speed "
         "solver has not yet had its manual review.")


def fig_rossby_vs_controls(scores: pd.DataFrame) -> None:
    """Figure 9: per-window error difference between the Rossby kernel and each control, per layer."""
    controls = [("S2", "constant scale\n(squared-exp.)"), ("R0", "latitude-only\nscale"), ("G1", "Gibbs coast\nswitch"),
                ("M2", "Matern")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, layer in zip(axes, LAYERS):
        wide = scores[(scores["layer"] == layer) & (scores["scheme"] == "lofo")].pivot(
            index="window_start", columns="model", values="rmse")
        for position, (control, _) in enumerate(controls):
            difference = (wide["R1"] - wide[control]) / RHO_CP
            ax.plot(position + rng.uniform(-0.13, 0.13, len(difference)), difference, "o", color=AQUA,
                    markersize=5, alpha=0.55)
            ax.plot([position - 0.25, position + 0.25], [difference.median()] * 2, color=INK, linewidth=2)
            ax.annotate(f"Rossby better in\n{int((difference < 0).sum())} of {len(difference)}",
                        (position, ax.get_ylim()[0]), xycoords=("data", "axes fraction"), xytext=(position, 0.02),
                        textcoords=("data", "axes fraction"), ha="center", fontsize=8, color=INK_SOFT)
        ax.axhline(0, color=INK_SOFT, linewidth=1)
        ax.set_xticks(range(len(controls)))
        ax.set_xticklabels([label for _, label in controls], fontsize=8)
        ax.set_title(layer, fontsize=10, color=INK, loc="left")
        ax.margins(y=0.25)
        style_axes(ax)
    axes[0].set_ylabel("Rossby error minus control error (degC)", fontsize=9, color=INK_SOFT)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.8, bottom=0.14, wspace=0.08)
    save(fig, "fig09_rossby_vs_controls",
         "Does a length scale tied to the Rossby radius predict unseen floats better than the alternatives?",
         "Each dot is one window: Rossby-kernel error minus the control's error. Below zero = Rossby better. "
         "Black bar = median. Whole floats held out.\nThe Rossby kernel has to beat the first two controls to "
         "show that local stratification carries information a constant or latitude-only scale lacks.")


# ------------------------------------------------------------------ Rossby radius vs heat content

def cast_properties() -> pd.DataFrame:
    """
    One row per 2015 cast with everything measured on it: wave speed, Rossby radius, depths, heat content.

    WHY: the user asked (2026-11-15) how the Rossby radius relates to heat content, expecting the radius to
    follow the mixed-layer thickness. All pieces exist per cast; this joins them.

    OUTPUT: DataFrame (also cast_properties_2015.parquet) for casts that have a wave speed, with
        platform_number, lat, lon, month, dist_to_coast_km, c1 (first-mode wave speed, m/s), Rd_km (Rossby
        radius, km), mld_m (mixed-layer depth, density threshold 0.03 kg/m^3 from 10 dbar, m),
        pycnocline_m (depth of the strongest stratification above 300 dbar, m), and T_skin, T_source,
        T_background (layer-mean heat content as temperature, degC = J/m^3 / RHO_CP; NaN where the cast
        does not cover the layer).
    """
    c1 = pd.read_parquet(os.path.join(LOG_DIR, "profile_c1_californiav3_20150101_20151231.parquet"))
    table = c1.loc[c1["c1_eig"].notna(), PROFILE_KEY + ["lat", "lon", "month", "dist_to_coast_km", "Rd_km"]].copy()
    table["c1"] = c1.loc[c1["c1_eig"].notna(), "c1_eig"]
    levels = pd.read_parquet(os.path.join(
        REPO_DIR, "AEResults", "aedata", "profile_pull", "californiav3_20150101_20151231_profiles", "profiles.parquet"))
    mld = profile_mld_table(levels).rename(columns={"B": "mld_m", "Z": "pycnocline_m"})
    table = table.merge(mld[PROFILE_KEY + ["mld_m", "pycnocline_m"]], on=PROFILE_KEY, how="left")
    for name, tag in (("T_skin", "d0_100"), ("T_source", "d150_400"), ("T_background", "d500_1000")):
        casts = pd.read_parquet(os.path.join(LOG_DIR, f"casts_{tag}.parquet"))
        casts[name] = casts["ohc_per_m"] / RHO_CP
        table = table.merge(casts[PROFILE_KEY + [name]], on=PROFILE_KEY, how="left")
    table.to_parquet(os.path.join(LOG_DIR, "cast_properties_2015.parquet"), index=False)
    return table


def float_bootstrap_spearman(
    table: pd.DataFrame, x: str, y: str, n_boot: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """
    Spearman rank correlation of two cast properties with a range from resampling whole floats.

    WHY: about 2,000 casts come from 52 floats, and one float's casts resemble each other. Treating casts as
    independent would make every correlation look far more certain than it is.

    INPUTS: table -- cast table with platform_number and the two columns. x, y -- column names.
        n_boot -- number of resamples. seed -- random seed.
    OUTPUT: (r, low, high): rank correlation on all casts, and the 2.5% and 97.5% points of the correlation
        over resamples in which floats are drawn with replacement and bring all their casts.
    """
    data = table[["platform_number", x, y]].dropna()
    r = float(data[x].corr(data[y], method="spearman"))
    groups = [g[[x, y]].to_numpy() for _, g in data.groupby("platform_number")]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        sample = np.vstack([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        draws.append(pd.Series(sample[:, 0]).corr(pd.Series(sample[:, 1]), method="spearman"))
    return r, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def remove_latitude(table: pd.DataFrame, column: str) -> pd.Series:
    """
    What is left of a cast property after a smooth dependence on latitude is taken out.

    WHY: Rossby radius = c1 / f and f grows with latitude, while the ocean is also warmer in the south. Two
    properties can correlate only because both follow latitude. Correlating the leftovers asks whether they
    still move together at a fixed latitude.

    INPUTS: table -- cast table with lat (deg) and `column`. column -- property name.
    OUTPUT: Series aligned to table: the property minus its least-squares quadratic in latitude (NaN kept).
    """
    ok = table[column].notna()
    coefficients = np.polyfit(table.loc[ok, "lat"], table.loc[ok, column], 2)
    return table[column] - np.polyval(coefficients, table["lat"])


def fig_rossby_vs_heat() -> pd.DataFrame:
    """
    Figure 11 and its table: how wave speed and Rossby radius relate to heat content and layer depths.

    OUTPUT: DataFrame (also rossby_heat_correlations.csv), one row per (property, partner, treatment):
        property ("c1" or "Rd_km"), partner (T_skin, T_source, T_background, mld_m, pycnocline_m),
        treatment ("raw" or "latitude removed"), n (casts), r (Spearman), low, high (float-resampled 95% range).
        Draws fig11: top row wave speed against each layer's temperature; bottom left wave speed against
        mixed-layer and pycnocline depth; bottom right all correlations with their ranges.
    """
    table = cast_properties()
    partners = {"T_skin": "Skin temperature\n(0-100 m)", "T_source": "Source temperature\n(150-400 m)",
                "T_background": "Background temperature\n(500-1000 m)", "mld_m": "mixed-layer\ndepth",
                "pycnocline_m": "pycnocline\ndepth"}
    leftover = table[["platform_number", "lat"]].copy()
    for column in ["c1", "Rd_km", *partners]:
        leftover[column] = remove_latitude(table, column)
    rows = []
    for prop in ("c1", "Rd_km"):
        for partner in partners:
            for treatment, source in (("raw", table), ("latitude removed", leftover)):
                r, low, high = float_bootstrap_spearman(source, prop, partner)
                rows.append({"property": prop, "partner": partner, "treatment": treatment,
                             "n": int(source[[prop, partner]].dropna().shape[0]), "r": r, "low": low, "high": high})
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(LOG_DIR, "rossby_heat_correlations.csv"), index=False)

    fig = plt.figure(figsize=(13.5, 9.2))
    blues = matplotlib.colors.LinearSegmentedColormap.from_list("blues_cut", plt.cm.Blues(np.linspace(0.25, 1.0, 256)))
    lookup = result.set_index(["property", "partner", "treatment"])
    # Top row: wave speed against each layer's temperature, dots shaded by latitude.
    for column, partner in enumerate(["T_skin", "T_source", "T_background"]):
        ax = fig.add_axes([0.06 + column * 0.315, 0.52, 0.26, 0.33])
        points = ax.scatter(table[partner], table["c1"], c=table["lat"], cmap=blues, s=6, vmin=30, vmax=48)
        raw, removed = lookup.loc[("c1", partner, "raw")], lookup.loc[("c1", partner, "latitude removed")]
        ax.set_title(f"{partners[partner].replace(chr(10), ' ')}\nrank correlation {raw['r']:+.2f}; "
                     f"latitude removed {removed['r']:+.2f}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("layer-mean temperature (degC)", fontsize=9, color=INK_SOFT)
        if column == 0:
            ax.set_ylabel("first-mode wave speed c1 (m/s)", fontsize=9, color=INK_SOFT)
        style_axes(ax)
    bar = fig.colorbar(points, cax=fig.add_axes([0.955, 0.52, 0.01, 0.33]))
    bar.set_label("latitude (deg N)", fontsize=9, color=INK_SOFT)
    # Bottom left and middle: wave speed against the two depths.
    for column, partner in enumerate(["mld_m", "pycnocline_m"]):
        ax = fig.add_axes([0.06 + column * 0.24, 0.07, 0.19, 0.33])
        ax.scatter(table[partner], table["c1"], c=table["lat"], cmap=blues, s=6, vmin=30, vmax=48)
        raw, removed = lookup.loc[("c1", partner, "raw")], lookup.loc[("c1", partner, "latitude removed")]
        ax.set_title(f"{partners[partner].replace(chr(10), ' ')}\nrank corr. {raw['r']:+.2f}; "
                     f"lat. removed {removed['r']:+.2f}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("depth (m)", fontsize=9, color=INK_SOFT)
        if column == 0:
            ax.set_ylabel("first-mode wave speed c1 (m/s)", fontsize=9, color=INK_SOFT)
        style_axes(ax)
    # Bottom right: every correlation with its float-resampled range.
    ax = fig.add_axes([0.66, 0.07, 0.32, 0.33])
    for position, partner in enumerate(partners):
        for offset, prop, color in ((0.18, "c1", AQUA), (-0.18, "Rd_km", BLUE)):
            for shift, treatment, filled in ((0.07, "raw", True), (-0.07, "latitude removed", False)):
                value = lookup.loc[(prop, partner, treatment)]
                y = len(partners) - 1 - position + offset + shift
                ax.plot([value["low"], value["high"]], [y, y], color=color, linewidth=2, solid_capstyle="round")
                ax.plot(value["r"], y, "o", markersize=7, markeredgewidth=1.8, markeredgecolor=color,
                        markerfacecolor=color if filled else SURFACE)
    ax.axvline(0, color=INK_SOFT, linewidth=1)
    ax.set_yticks(range(len(partners)))
    ax.set_yticklabels([label for label in reversed(list(partners.values()))], fontsize=8, color=INK)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("rank correlation (bar = 95% range, whole floats resampled)", fontsize=9, color=INK_SOFT)
    ax.set_title("All correlations: aqua = wave speed c1, blue = Rossby radius;\nfilled = raw, hollow = latitude removed",
                 fontsize=9, color=INK, loc="left")
    style_axes(ax)
    save(fig, "fig11_rossby_vs_heat_content",
         "How the internal wave speed (and Rossby radius) relates to heat content and layer depths, 2015 casts",
         f"{len(table):,} casts from {table['platform_number'].nunique()} floats. Rossby radius = wave speed / "
         "Coriolis parameter, so latitude is taken out in the second number of each panel.\nWave speed and heat "
         "content come from the same temperature and salinity profile, so some correlation is built in. "
         "PROVISIONAL: wave-speed solver not yet reviewed.")
    return result


# ------------------------------------------------------------------ maps (refits six windows)

def fig_maps(target_dates: tuple[str, str] = ("2015-05-01", "2015-08-17")) -> None:
    """
    Figure 10 (one file per layer): heat-content maps and their uncertainty from three kernels, two windows.

    WHY: the maps are what the kernels are for. Shows side by side what Matern, the Gibbs coast switch and the
    Rossby-radius kernel each draw from the same casts, with the real fitted kernel (no stand-in).

    INPUTS: target_dates -- ISO dates; the window centred nearest each is drawn (a spring window and the
        August window used in earlier figures).
    METHOD: each model is refitted on all casts of the window (as in stage "full"), then predicted on a
        0.25 deg grid. For the Rossby kernel the radius field on the grid is the same 300 km median smoother
        used at the casts. Land is masked. Colour limits are shared along each row.
    """
    module_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "11_ae_kernel_redo.py")
    spec = importlib.util.spec_from_file_location("kernel_redo_driver", module_path)  # name starts with a digit
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    gibbs_cfg = driver.load_gibbs_cfg()
    lat_grid, lon_grid = np.meshgrid(np.arange(30.0, 48.01, 0.25), np.arange(-135.0, -114.99, 0.25), indexing="ij")
    is_ocean = ocean_mask(lat_grid, lon_grid)
    grid_coast = calculate_dist_to_coast(lat_grid.ravel(), lon_grid.ravel())
    models = [("M2", "Matern"), ("G1", "Gibbs coast switch"), ("R1", "Rossby-radius scale")]
    for layer, tag in LAYERS.items():
        depth_range = tuple(int(v) for v in tag[1:].split("_"))
        windows = driver.layer_windows(depth_range, driver.load_layer(depth_range))
        fig, axes = plt.subplots(4, 3, figsize=(12.5, 15.5), subplot_kw={"projection": ccrs.PlateCarree()})
        for block, target in enumerate(target_dates):
            target_day = (pd.Timestamp(target) - pd.Timestamp("1999-01-01")).days
            start, window = min(windows, key=lambda item: abs(item[0] + 22.5 - target_day))
            centre = start + 22.5
            n = len(window)
            # Casts and grid points share one projection, centred on the casts as in the fits.
            lat_all = np.concatenate([window["lat"].to_numpy(), lat_grid.ravel()])
            lon_all = np.concatenate([window["lon"].to_numpy(), lon_grid.ravel()])
            y_km, x_km = _lonlat_to_local_km(lat_all, lon_all, window["lat"].mean(), window["lon"].mean())
            radius = np.concatenate([window["Rd_km"].to_numpy(), np.full(lat_grid.size, np.nan)])
            field, _ = smoothed_field_excluding(y_km, x_km, radius, np.arange(n))
            y = window["ohc_per_m"].to_numpy()
            y_mean, y_std = y.mean(), y.std()
            results = []
            for model, _ in models:
                kernel, X, optimizer = build_model(model, window, field[:n], centre, 45.0, gibbs_cfg)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    gp = GaussianProcessRegressor(kernel=kernel, optimizer=optimizer, n_restarts_optimizer=3,
                                                  alpha=0.0, random_state=0).fit(X, (y - y_mean) / y_std)
                # Grid features in the model's own column layout, at the window centre (time offset 0).
                zeros = np.zeros(lat_grid.size)
                if model == "M2":
                    X_grid = np.column_stack([y_km[n:], x_km[n:], zeros])
                elif model == "G1":
                    X_grid = np.column_stack([y_km[n:], x_km[n:], zeros, grid_coast])
                else:
                    X_grid = np.column_stack([y_km[n:], x_km[n:], zeros, field[n:]])
                mean, std = gp.predict(X_grid, return_std=True)
                results.append(((mean * y_std + y_mean) / RHO_CP, std * y_std / RHO_CP))
            ocean = is_ocean.ravel()
            mean_limits = (min(r[0][ocean].min() for r in results), max(r[0][ocean].max() for r in results))
            sigma_top = max(np.percentile(r[1][ocean], 98) for r in results)
            for column, ((model, name), (mean, std)) in enumerate(zip(models, results)):
                for row, values, cmap, limits, label in (
                    (2 * block, mean, "RdYlBu_r", mean_limits, "layer-mean heat content as temperature (degC)"),
                    (2 * block + 1, std, "Purples", (0, sigma_top), "1-sigma uncertainty (degC)"),
                ):
                    ax = axes[row, column]
                    shown = np.where(is_ocean, values.reshape(lat_grid.shape), np.nan)
                    mesh = ax.pcolormesh(lon_grid, lat_grid, shown, cmap=cmap, vmin=limits[0], vmax=limits[1],
                                         shading="auto", transform=ccrs.PlateCarree())
                    ax.add_feature(cfeature.LAND, facecolor="#e9e8e4", edgecolor=INK_SOFT, linewidth=0.4)
                    ax.scatter(window["lon"], window["lat"], s=3, color=INK, alpha=0.5, transform=ccrs.PlateCarree())
                    ax.set_extent([-135, -115, 30, 48])
                    window_text = (f"{day_to_date(start).strftime('%b %d')} - "
                                   f"{day_to_date(start + 45).strftime('%b %d')}")
                    ax.set_title(f"{name}: {'mean' if row % 2 == 0 else 'uncertainty'}, {window_text}",
                                 fontsize=9, color=INK, loc="left")
                    if column == 2:
                        # Inset just right of the last map: a bar made with ax=<whole row> keeps its first
                        # position when subplots_adjust moves the maps, and ended up on top of this map.
                        bar = fig.colorbar(mesh, cax=ax.inset_axes([1.03, 0.1, 0.035, 0.8]))
                        bar.set_label(label, fontsize=8, color=INK_SOFT)
        fig.subplots_adjust(left=0.01, right=0.91, top=0.915, bottom=0.01, wspace=0.03, hspace=0.12)
        save(fig, f"fig10_maps_{tag}",
             f"{layer}: maps drawn by three kernels from the same casts",
             "Rows 1-2: spring window (mean, then uncertainty). Rows 3-4: August window. Black dots = casts used. "
             "Heat content shown as layer-mean temperature (J/m^3 / 4.1e6).\nUncertainty includes the fitted noise. "
             "Colour limits shared along each row.")


def main() -> None:
    """Build the two tables and all figures; with --maps also the map figures (slower: refits six windows)."""
    parser = argparse.ArgumentParser(description="Tables and figures of the kernel redo (task d91c4e7).")
    parser.add_argument("--maps", action="store_true", help="also draw fig10 map figures")
    parser.add_argument("--rossby-only", action="store_true", help="draw only fig08 and fig11 (no cv needed)")
    args = parser.parse_args()
    if args.rossby_only:
        fig_rossby_radius()
        print(fig_rossby_vs_heat().round(2).to_string())
        return
    scores = all_scores()
    summary = summary_table(scores)
    tests = pair_tests(scores)
    print(f"summary_scores.csv: {len(summary)} rows; pair_tests.csv: {len(tests)} rows; "
          f"failed fits in the pool: {int(summary['n_failed'].sum())}")
    fig_skill(summary)
    fig_optimism(scores)
    fig_calibration(summary)
    fig_overfit(summary)
    fig_error_through_year(scores)
    fig_fitted_scales()
    fig_d0()
    fig_rossby_radius()
    fig_rossby_vs_controls(scores)
    fig_rossby_vs_heat()
    if args.maps:
        fig_maps()


if __name__ == "__main__":
    main()

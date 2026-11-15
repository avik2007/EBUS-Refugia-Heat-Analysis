"""
Wave speed, Rossby radius and their link to heat content, year by year over the Argo record (2002-2025).

WHY THIS FILE EXISTS: the 2015 kernel redo found that the first-mode internal wave speed c1 tracks Skin
temperature (rank correlation +0.87) and not mixed-layer depth (+0.21). The user asked (2026-11-15) "it would
be nice to see how that varies over the 25 years of Argo records". This driver repeats the 2015 per-cast
analysis for every year and draws the two yearly figures. Todo [e7a40b2].

STATUS (2026-11-15): new. One full run, 2002-2025 (2001 left out by the user: January 2001 has no floats in
the box and the pull fails on it). RESULTS ARE PROVISIONAL: the user's manual review of the wave-speed
solver (ebus_core/baroclinic_modes.py, todo [98b22bd]) is still owed.

USAGE (from the repo root; needs the yearly profile pulls under AEResults/aedata/profile_pull/):
    conda run -n ebus-cloud-env python ArgoEBUSCloud/rossby_record.py
Finished years are cached (cast_properties_<year>.parquet) and skipped on a rerun.

METHOD, per year:
  1. compute_profile_c1: c1 (m/s) and Rossby radius c1/|f| (km) for every cast reaching 1000 dbar.
  2. profile_mld_table: mixed-layer depth and pycnocline depth per cast.
  3. profile_layer_ohc_table: layer-mean heat content per cast for Skin, Source, Background, shown as
     temperature (J/m^3 / RHO_CP), with the per-layer level-spacing rule the user chose for the redo.
  4. Median c1 and Rossby radius in three latitude bands, with a 95% range from resampling whole floats.
     A band needs MIN_CASTS casts from MIN_FLOATS floats in that year, otherwise it is left blank.
  5. Spearman rank correlation of c1 with each layer temperature and each depth, raw and with a quadratic
     in latitude removed, 95% range from resampling whole floats (same functions as the 2015 fig11).

CAVEATS (state them with any result):
  - Float coverage grows from 11 floats (2002) to 67 (2025); 2015 is the best-sampled year. Latitude bands
    control for where floats are, not for which months they sampled: a year sampled mostly in summer reads
    warm and fast. Season is NOT separated here.
  - Vertical sampling changes over the record; before 2009 a quarter to almost half of the casts stop short
    of 1000 dbar and get no c1.
  - Recent years hold real-time casts that the adjusted-value filter drops.
  - c1 and heat content come from the same temperature and salinity profile, so part of every correlation
    is built in.
  - The 1000 dbar bottom truncates the mode: c1 and the radius are smaller than full-depth values.
"""
import importlib.util
import os
from types import ModuleType

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from compute_profile_c1 import compute_profile_c1  # noqa: E402
from ebus_core.profile_mld import profile_mld_table  # noqa: E402
from ebus_core.profile_ohc import profile_layer_ohc_table  # noqa: E402
from ebus_core.profile_pull import PROFILE_KEY  # noqa: E402

HERE: str = os.path.dirname(os.path.abspath(__file__))
# AEResults sits one level above ArgoEBUSCloud (lesson #2).
REPO_DIR: str = os.path.join(HERE, "..")
LOG_DIR: str = os.path.normpath(os.path.join(REPO_DIR, "AEResults", "aelogs", "rossby_record_2002_2025"))
PLOT_DIR: str = os.path.normpath(os.path.join(REPO_DIR, "AEResults", "aeplots", "rossby_record_2002_2025"))

# Latitude bands (deg N) for the yearly medians: southern, central, northern third of the box.
BANDS: list[tuple[int, int]] = [(30, 36), (36, 42), (42, 48)]
# A band-year needs this many casts from this many floats before a median is shown. Below that, one or two
# floats decide the number and it says more about where they drifted than about the ocean.
MIN_CASTS: int = 30
MIN_FLOATS: int = 5
# Layers: column name -> (top m, bottom m, plain label).
LAYERS: dict[str, tuple[int, int, str]] = {
    "T_skin": (0, 100, "Skin temperature (0-100 m)"),
    "T_source": (150, 400, "Source temperature (150-400 m)"),
    "T_background": (500, 1000, "Background temperature (500-1000 m)"),
}
DEPTHS: dict[str, str] = {"mld_m": "mixed-layer depth", "pycnocline_m": "pycnocline depth"}


def _load_by_path(file_name: str, module_name: str) -> ModuleType:
    """
    Import a sibling script whose file name starts with a digit (so a normal import statement cannot name it).

    INPUTS: file_name -- script in this folder, e.g. "12_ae_kernel_redo_plots.py".
        module_name -- name to register the module under.
    OUTPUT: the loaded module.
    """
    spec = importlib.util.spec_from_file_location(module_name, os.path.join(HERE, file_name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def float_bootstrap_median(
    table: pd.DataFrame, column: str, n_boot: int = 500, seed: int = 0
) -> tuple[float, float, float]:
    """
    Median of one cast property with a 95% range from resampling whole floats.

    WHY: one float gives many casts that resemble each other. Resampling casts would make the yearly median
    look far more certain than it is; resampling floats (each brings all its casts) does not.

    INPUTS: table -- cast table with platform_number and `column`. column -- property name.
        n_boot -- number of resamples. seed -- random seed (same seed, same answer).
    OUTPUT: (median, low, high): median over all casts, and the 2.5% and 97.5% points of the median over
        the resamples.
    """
    data = table[["platform_number", column]].dropna()
    groups = [g[column].to_numpy() for _, g in data.groupby("platform_number")]
    rng = np.random.default_rng(seed)
    draws = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
             for _ in range(n_boot)]
    return float(data[column].median()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def band_medians(table: pd.DataFrame, year: int) -> list[dict]:
    """
    Median wave speed and Rossby radius in each latitude band for one year.

    INPUTS: table -- one year's cast table with platform_number, lat (deg N), c1 (m/s), Rd_km (km).
        year -- calendar year, copied into every row.
    OUTPUT: one dict per band in BANDS order with year, band ("30-36N"), n_casts, n_floats, and for c1 and
        Rd_km the columns <name>_median, <name>_low, <name>_high (float-resampled 95% range). The six value
        columns are NaN when the band has fewer than MIN_CASTS casts or MIN_FLOATS floats; counts are
        always filled so thin band-years stay visible.
    """
    rows = []
    for south, north in BANDS:
        inside = table[(table["lat"] >= south) & (table["lat"] < north)]
        row = {"year": year, "band": f"{south}-{north}N", "n_casts": len(inside),
               "n_floats": inside["platform_number"].nunique()}
        enough = row["n_casts"] >= MIN_CASTS and row["n_floats"] >= MIN_FLOATS
        for name in ("c1", "Rd_km"):
            values = float_bootstrap_median(inside, name) if enough else (np.nan, np.nan, np.nan)
            row[f"{name}_median"], row[f"{name}_low"], row[f"{name}_high"] = values
        rows.append(row)
    return rows


def year_cast_properties(region: str, year: int, depth_range: tuple[int, int], max_gap_m: dict) -> pd.DataFrame:
    """
    One row per cast of one year with wave speed, Rossby radius, depths and the three layer temperatures.

    WHY: same join as the 2015 cast_properties in 12_ae_kernel_redo_plots.py, for any year, computing the
    layer tables directly instead of reading the 2015 redo files.

    INPUTS: region -- registry region name of the profile pull. year -- calendar year of the pull.
        depth_range -- (top, bottom) m; the bottom is the truncation pressure of the wave-speed solve.
        max_gap_m -- {(top, bottom): widest level spacing allowed in that layer, m} (the user's per-layer
        rule from the redo: 50 / 60 / 110 m).
    OUTPUT: DataFrame, also cached as LOG_DIR/cast_properties_<year>.parquet, for casts that have a wave
        speed: PROFILE_KEY columns, lat, lon (deg), month, dist_to_coast_km, Rd_km (km), c1 (m/s), mld_m
        (density threshold 0.03 kg/m^3, dbar), pycnocline_m (dbar), T_skin, T_source, T_background (degC =
        J/m^3 / RHO_CP; NaN where the cast does not cover the layer), year.
    """
    cache = os.path.join(LOG_DIR, f"cast_properties_{year}.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    start, end = f"{year}-01-01", f"{year}-12-31"
    c1 = compute_profile_c1(region, 0.5, 0.5, 10.0, depth_range, date_start=start, date_end=end, out_dir=LOG_DIR)
    solved = c1[c1["c1_eig"].notna()]
    table = solved[PROFILE_KEY + ["lat", "lon", "month", "dist_to_coast_km", "Rd_km"]].copy()
    table["c1"] = solved["c1_eig"]
    levels = pd.read_parquet(os.path.join(
        REPO_DIR, "AEResults", "aedata", "profile_pull", f"{region}_{year}0101_{year}1231_profiles",
        "profiles.parquet"))
    mld = profile_mld_table(levels).rename(columns={"B": "mld_m", "Z": "pycnocline_m"})
    table = table.merge(mld[PROFILE_KEY + ["mld_m", "pycnocline_m"]], on=PROFILE_KEY, how="left")
    for name, (top, bottom, _) in LAYERS.items():
        casts = profile_layer_ohc_table(levels, (top, bottom), max_gap=max_gap_m[(top, bottom)])
        casts[name] = casts["ohc_per_m"] / RHO_CP
        table = table.merge(casts[PROFILE_KEY + [name]], on=PROFILE_KEY, how="left")
    table["year"] = year
    table.to_parquet(cache, index=False)
    return table


def year_correlations(table: pd.DataFrame, year: int) -> list[dict]:
    """
    Rank correlation of wave speed with each layer temperature and each depth for one year.

    INPUTS: table -- one year's cast table (year_cast_properties). year -- calendar year.
    OUTPUT: one dict per (partner, treatment): year, partner (T_skin, T_source, T_background, mld_m,
        pycnocline_m), treatment ("raw" or "latitude removed": both columns minus their quadratic in
        latitude), n (casts with both values), n_floats, r (Spearman), low, high (95% range, whole floats
        resampled). r, low, high are NaN below MIN_CASTS casts or MIN_FLOATS floats.
    """
    leftover = table[["platform_number", "lat"]].copy()
    rows = []
    for partner in [*LAYERS, *DEPTHS]:
        both = table[["platform_number", "lat", "c1", partner]].dropna()
        enough = len(both) >= MIN_CASTS and both["platform_number"].nunique() >= MIN_FLOATS
        if enough:
            leftover["c1"] = REDO_PLOTS.remove_latitude(table, "c1")
            leftover[partner] = REDO_PLOTS.remove_latitude(table, partner)
        for treatment, source in (("raw", table), ("latitude removed", leftover)):
            r, low, high = (REDO_PLOTS.float_bootstrap_spearman(source, "c1", partner, n_boot=500)
                            if enough else (np.nan, np.nan, np.nan))
            rows.append({"year": year, "partner": partner, "treatment": treatment, "n": len(both),
                         "n_floats": both["platform_number"].nunique(), "r": r, "low": low, "high": high})
    return rows


def _finish(fig: plt.Figure, name: str, title: str, note: str) -> None:
    """
    Add the title and the how-to-read note, then write the figure to PLOT_DIR/<name>.png (150 dpi).

    INPUTS: fig -- finished figure. name -- file name without extension. title -- one plain sentence.
        note -- lines under the title saying how to read the marks and what to be careful about.
    """
    fig.patch.set_facecolor(REDO_PLOTS.SURFACE)
    fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=13, fontweight="bold", color=REDO_PLOTS.INK)
    fig.text(0.01, 0.955, note, ha="left", va="top", fontsize=9, color=REDO_PLOTS.INK_SOFT, linespacing=1.4)
    os.makedirs(PLOT_DIR, exist_ok=True)
    path = os.path.join(PLOT_DIR, f"{name}.png")
    fig.savefig(path, dpi=150, facecolor=REDO_PLOTS.SURFACE)
    plt.close(fig)
    print(f"Saved {path}")


def _line_with_range(
    ax: plt.Axes, rows: pd.DataFrame, centre: str, low: str, high: str, color: str, label: str
) -> tuple[float, str, float]:
    """
    Draw one yearly series: shaded 95% range and a line with dots.

    INPUTS: ax -- target axes. rows -- one row per year (sorted), with year and the three value columns.
        centre, low, high -- column names of the value and its range. color -- line colour. label -- the
        series name. Years with NaN leave a gap in the line.
    OUTPUT: (last value, label, last year that has a value), for _name_line_ends.
    """
    ax.fill_between(rows["year"], rows[low], rows[high], color=color, alpha=0.15, linewidth=0)
    ax.plot(rows["year"], rows[centre], color=color, linewidth=2, marker="o", markersize=4)
    last = rows.dropna(subset=[centre]).iloc[-1]
    return float(last[centre]), label, float(last["year"])


def _name_line_ends(ax: plt.Axes, ends: list[tuple[float, str, float]]) -> None:
    """
    Print each series name just right of its last point, keeping the names from overlapping.

    WHY: two lines that end close together would print their names on top of each other.

    INPUTS: ax -- axes whose y-limits are final. ends -- (last value, label, last year) per series, from
        _line_with_range. Names are placed from the lowest up; one that would sit within 7% of the axis
        height of the name below is pushed up to clear it.
    """
    bottom, top = ax.get_ylim()
    min_gap = 0.07 * (top - bottom)
    label_y = -np.inf
    for value, label, year in sorted(ends):
        label_y = max(value, label_y + min_gap)
        ax.annotate(label, (year, label_y), textcoords="offset points", xytext=(8, 0), va="center",
                    fontsize=8, color=REDO_PLOTS.INK)


def fig_band_medians(bands: pd.DataFrame) -> None:
    """
    Figure 1: yearly median wave speed (top) and Rossby radius (middle) per latitude band, casts per band
    (bottom).

    INPUT: bands -- all years of band_medians rows.
    """
    colors = dict(zip([f"{s}-{n}N" for s, n in BANDS], (REDO_PLOTS.ORANGE, REDO_PLOTS.AQUA, REDO_PLOTS.BLUE)))
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.4), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1.6]})
    speed_ends, radius_ends = [], []
    for band, color in colors.items():
        rows = bands[bands["band"] == band].sort_values("year")
        speed_ends.append(_line_with_range(axes[0], rows, "c1_median", "c1_low", "c1_high", color, band))
        radius_ends.append(_line_with_range(axes[1], rows, "Rd_km_median", "Rd_km_low", "Rd_km_high", color, band))
        axes[2].plot(rows["year"], rows["n_casts"], color=color, linewidth=2)
    _name_line_ends(axes[0], speed_ends)
    _name_line_ends(axes[1], radius_ends)
    axes[2].axhline(MIN_CASTS, color=REDO_PLOTS.INK_SOFT, linewidth=1, linestyle=(0, (4, 3)))
    axes[2].set_yscale("log")
    for ax, label in zip(axes, ("median wave speed c1 (m/s)", "median Rossby radius (km)",
                                "casts with a wave speed")):
        ax.set_ylabel(label, fontsize=9, color=REDO_PLOTS.INK_SOFT)
        REDO_PLOTS.style_axes(ax)
    axes[2].set_xlabel("year", fontsize=9, color=REDO_PLOTS.INK_SOFT)
    axes[2].set_xlim(bands["year"].min() - 0.5, bands["year"].max() + 2.2)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.06, hspace=0.1)
    _finish(fig, "fig01_wave_speed_and_radius_by_year",
            "Internal wave speed and Rossby radius by latitude band, 2002-2025",
            "Line = median over the year's casts in the band; shading = 95% range from resampling whole floats.\n"
            f"A band-year with under {MIN_CASTS} casts (dashed line, bottom panel) or {MIN_FLOATS} floats is left "
            "blank. Solve truncated at 1000 dbar.\nSeasons not separated: a year sampled mostly in summer reads "
            "fast. PROVISIONAL: wave-speed solver not yet reviewed.")


def fig_correlations(corr: pd.DataFrame) -> None:
    """
    Figure 2: yearly rank correlation of wave speed with layer temperatures (left) and with mixed-layer and
    pycnocline depth (right); top row raw, bottom row with latitude removed.

    INPUT: corr -- all years of year_correlations rows.
    """
    groups = [({"T_skin": (REDO_PLOTS.ORANGE, "Skin (0-100 m)"), "T_source": (REDO_PLOTS.AQUA, "Source (150-400 m)"),
                "T_background": (REDO_PLOTS.BLUE, "Background (500-1000 m)")}, "wave speed vs layer temperature"),
              ({"mld_m": (REDO_PLOTS.ORANGE, "mixed-layer depth"), "pycnocline_m": (REDO_PLOTS.BLUE, "pycnocline depth")},
               "wave speed vs depth of the mixed layer and pycnocline")]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), sharex=True, sharey=True)
    for row, treatment in enumerate(("raw", "latitude removed")):
        for column, (partners, heading) in enumerate(groups):
            ax = axes[row, column]
            ends = []
            for partner, (color, label) in partners.items():
                rows = corr[(corr["partner"] == partner) & (corr["treatment"] == treatment)].sort_values("year")
                ends.append(_line_with_range(ax, rows, "r", "low", "high", color, label))
            ax.axhline(0, color=REDO_PLOTS.INK_SOFT, linewidth=1)
            ax.set_ylim(-1, 1)
            _name_line_ends(ax, ends)
            ax.set_title(f"{heading}: {treatment}", fontsize=10, color=REDO_PLOTS.INK, loc="left")
            if column == 0:
                ax.set_ylabel("rank correlation with wave speed", fontsize=9, color=REDO_PLOTS.INK_SOFT)
            if row == 1:
                ax.set_xlabel("year", fontsize=9, color=REDO_PLOTS.INK_SOFT)
            REDO_PLOTS.style_axes(ax)
    # Room right of the last year for the longest series name; ticks stop at the last year so the empty
    # strip does not read as missing data.
    axes[0, 0].set_xlim(corr["year"].min() - 0.5, corr["year"].max() + 8.0)
    axes[0, 0].set_xticks(range(2005, int(corr["year"].max()) + 1, 5))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.85, bottom=0.07, wspace=0.05, hspace=0.16)
    _finish(fig, "fig02_wave_speed_vs_heat_by_year",
            "What the internal wave speed follows, year by year: upper-ocean temperature or layer depths?",
            "Line = Spearman rank correlation over the year's casts; shading = 95% range from resampling whole "
            "floats. Bottom row: a quadratic in latitude removed from both quantities first.\nWave speed and "
            "temperature come from the same profile, so some correlation is built in. PROVISIONAL: wave-speed "
            "solver not yet reviewed.")


def rossby_record(
    region: str, lat_step: float, lon_step: float, time_step: float, depth_range: tuple[int, int],
    year_start: int = 2002, year_end: int = 2025,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run every year, write the two yearly tables and draw the two figures.

    INPUTS: region -- registry region name of the profile pulls. lat_step, lon_step (deg), time_step (days)
        -- unused; present so the signature matches the other pipeline tools (project rule).
        depth_range -- (top, bottom) m; bottom = truncation pressure of the wave-speed solve ((0, 1000)).
        year_start, year_end -- first and last calendar year, inclusive.
    OUTPUT: (bands, corr). bands -- band_medians rows for all years, saved as LOG_DIR/yearly_band_medians.csv.
        corr -- year_correlations rows for all years, saved as LOG_DIR/yearly_correlations.csv.
        Figures go to PLOT_DIR.
    """
    os.makedirs(LOG_DIR, exist_ok=True)
    band_rows, corr_rows = [], []
    for year in range(year_start, year_end + 1):
        table = year_cast_properties(region, year, depth_range, REDO_DRIVER.MAX_GAP_M)
        band_rows += band_medians(table, year)
        corr_rows += year_correlations(table, year)
        print(f"{year}: {len(table)} casts with a wave speed from {table['platform_number'].nunique()} floats",
              flush=True)
    bands, corr = pd.DataFrame(band_rows), pd.DataFrame(corr_rows)
    bands.to_csv(os.path.join(LOG_DIR, "yearly_band_medians.csv"), index=False)
    corr.to_csv(os.path.join(LOG_DIR, "yearly_correlations.csv"), index=False)
    fig_band_medians(bands)
    fig_correlations(corr)
    return bands, corr


# The 2015 redo scripts hold the shared pieces: the correlation and latitude-removal functions, the figure
# style and validated colours, the heat-capacity constant, and the user's per-layer level-spacing rule.
REDO_PLOTS: ModuleType = _load_by_path("12_ae_kernel_redo_plots.py", "kernel_redo_plots")
REDO_DRIVER: ModuleType = _load_by_path("11_ae_kernel_redo.py", "kernel_redo_driver")
RHO_CP: float = REDO_PLOTS.RHO_CP  # J/m^3 per degC

if __name__ == "__main__":
    rossby_record("californiav3", 0.5, 0.5, 10.0, (0, 1000))

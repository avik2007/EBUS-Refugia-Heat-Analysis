"""
Per-profile comparison of our Argo mixed-layer depths against Holte et al. (2017) for the same casts.

WHY THIS FILE EXISTS: before building the Rossby-radius kernel on our stratification numbers
(MLD, N^2, pycnocline) we need to know whether our profile pipeline (QC choice, gsw density,
threshold definitions) agrees with a published Argo-only MLD product. Joining on float number and
cycle isolates METHOD differences from sampling differences, which the gridded climatology
comparison cannot do.

STATUS (2026-10-07): new, tested by test_compare_holte_mld.py. Called from the command line only.
No real run yet at the time of writing. Option 2 of the plan (gridded monthly climatology) is NOT
implemented here; it needs its own approval.

INPUTS
    --profiles  profiles.parquet from `aebus pull` (ebus_core.profile_pull), one row per level.
    --holte     Argo_mixedlayers_all_<date>.nc from https://mixedlayer.ucsd.edu/ (per-profile database,
                ~317 MB, kept OUTSIDE the repo).
OUTPUTS (under AEResults/aeplots/holte_compare/ by default): joined_profiles.csv, worst_profiles.csv,
    monthly_diff_*.csv, holte_compare_scatter.png, holte_compare_monthly.png, and a printed report.

METHOD: our MLD table comes from ebus_core.profile_mld.profile_mld_table (lenient QC, adjusted
values). Holte's per-profile fields come from the netCDF: dt_mld (density threshold, de Boyer style),
da_mld (their hybrid density algorithm), status (1 = delayed mode, 0 = not delayed mode, i.e. real-time or adjusted). Casts are joined
on position (lat/lon rounded to 3 decimals) and time (within 6 h); several candidates resolve to
the Holte row nearest in time. The match rate is reported FIRST and every later number is on matched
casts only.

CAVEATS
    * Holte's `floatnumber` / `profilenumber` are NOT WMO ids / Argo cycle numbers (verified
      2026-10-07: casts at identical positions carry different ids), so ids are never used to join.
    * Holte's file mixes longitude conventions (-180..180 and 0..360); the loader wraps to -180..180
      before filtering to the box.
    * Our definition A uses the shallowest level as reference; B uses a 10 m interpolated reference
      and so matches Holte's dt_mld definition more closely. A hybrid-algorithm (da_mld) offset
      from our threshold MLD is a METHOD difference, not an error.
    * MLDs are pressures in dbar, treated as metres to within ~1%.
"""
import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ebus_core.ae_utils import get_ebus_registry  # noqa: E402
from ebus_core.profile_mld import profile_mld_table  # noqa: E402

# Palette: slots 1 and 2 of the validated default categorical palette (light surface, all-pairs pass).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e3e2de"
C_DELAYED = "#2a78d6"   # Holte status 1 (delayed mode)
C_NOT_DELAYED = "#eb6834"  # Holte status 0 (not delayed mode)

# Months whose median (ours - Holte) exceeds this many dbar are flagged in the report, not hidden.
FLAG_DBAR = 5.0

# MATLAB datenum of 1970-01-01; datenum counts days from year 0 (datenum 1 = Jan-1-0000).
MATLAB_EPOCH_OFFSET = 719529.0


def matlab_datenum_to_datetime(dn: np.ndarray) -> pd.DatetimeIndex:
    """
    Convert MATLAB datenum days (as stored in Holte's `profiledate`) to datetimes.

    WHY: the Holte file stores dates as days since year 0, which pandas cannot read directly.

    INPUT: dn -- array of datenum values (days; fractional part is the time of day).
    OUTPUT: DatetimeIndex of the same length (UTC, timezone-naive).
    """
    return pd.to_datetime(np.asarray(dn, dtype=float) - MATLAB_EPOCH_OFFSET, unit="D")


def load_holte_profiles(
    nc_path: Path, year: int, lat: tuple[float, float], lon: tuple[float, float]
) -> pd.DataFrame:
    """
    Read Holte's per-profile database and keep one year inside a lat/lon box.

    WHY: the file holds ~2.5 million casts worldwide; we only need the californiav3 box for 2015.

    INPUTS: nc_path -- Argo_mixedlayers_all_*.nc. year -- calendar year to keep (e.g. 2015).
        lat -- (south, north) degrees north. lon -- (west, east) degrees east in -180..180.
    OUTPUT: DataFrame with platform_number (str), cycle_number (int), time, lat, lon (wrapped to
        -180..180), status (1 delayed mode, 0 not delayed mode), and the MLDs dt_mld, da_mld, ta_mld, tt_mld in metres.
    """
    ds = xr.open_dataset(nc_path, decode_times=False)
    d = pd.DataFrame({k: ds[k].values for k in [
        "floatnumber", "profilenumber", "profiledate", "profilelat", "profilelon", "status",
        "dt_mld", "da_mld", "ta_mld", "tt_mld"]})
    ds.close()
    # The file mixes -180..180 and 0..360 longitudes; wrap everything to -180..180 before the box test.
    d["lon"] = ((d["profilelon"] + 180.0) % 360.0) - 180.0
    d["time"] = matlab_datenum_to_datetime(d["profiledate"].to_numpy())
    keep = (
        (d["time"].dt.year == year)
        & d["profilelat"].between(*lat)
        & d["lon"].between(*lon)
    )
    d = d[keep].copy()
    out = pd.DataFrame({
        "platform_number": d["floatnumber"].astype("int64").astype(str),
        "cycle_number": d["profilenumber"].astype("int64"),
        "time": d["time"],
        "lat": d["profilelat"],
        "lon": d["lon"],
        "status": d["status"],
        "dt_mld": d["dt_mld"], "da_mld": d["da_mld"], "ta_mld": d["ta_mld"], "tt_mld": d["tt_mld"],
    })
    return out.reset_index(drop=True)


def join_profiles(
    ours: pd.DataFrame, holte: pd.DataFrame, max_hours: float = 6.0
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Join our per-profile MLD table to Holte's rows by cast position and time.

    WHY: found 2026-10-07 that Holte's `floatnumber`/`profilenumber` are NOT WMO numbers or Argo cycle
    numbers (e.g. our 4900815 cycle 262 is their 4900816 cycle 250), so the ids cannot join the two
    products. The casts themselves do coincide: Argo positions have 3 decimals and match exactly, so
    (lat, lon) rounded to 3 decimals plus a time tolerance identifies the same cast. Differences in MLD
    are then method differences.

    INPUTS: ours -- output of profile_mld_table (needs lat, lon, time string). holte -- output of
        load_holte_profiles. max_hours -- largest allowed |time difference| for a match, in hours.
    OUTPUT: (joined, report). joined: one row per matched cast with our columns plus holte_platform,
        holte_cycle, holte_time, holte_lat, holte_lon, status, dt_mld, da_mld, ta_mld, tt_mld and
        time_diff_hours. When several Holte casts share the position, the nearest in time is kept.
        report: n_ours, n_holte, n_matched, match_rate, n_ambiguous_resolved (our casts with more than
        one candidate), n_holte_reused (Holte casts matched by more than one of ours),
        median_abs_time_diff_hours, max_abs_time_diff_hours, id_agreement_rate (fraction of matches whose
        float number agrees; informational only, NOT used for the join).
    """
    o = ours.copy()
    o["platform_number"] = o["platform_number"].astype(str)
    o["ours_time"] = pd.to_datetime(o["time"], utc=True).dt.tz_localize(None)
    o["_oid"] = np.arange(len(o))
    o["_klat"], o["_klon"] = o["lat"].round(3), o["lon"].round(3)
    h = holte.rename(columns={
        "platform_number": "holte_platform", "cycle_number": "holte_cycle",
        "time": "holte_time", "lat": "holte_lat", "lon": "holte_lon",
    })
    h["_klat"], h["_klon"] = h["holte_lat"].round(3), h["holte_lon"].round(3)
    m = o.merge(h, on=["_klat", "_klon"], how="inner")
    m["time_diff_hours"] = (m["ours_time"] - m["holte_time"]).abs().dt.total_seconds() / 3600.0
    m = m[m["time_diff_hours"] <= max_hours]
    n_amb = int((m.groupby("_oid").size() > 1).sum())
    # Keep the Holte candidate nearest in time for each of our casts.
    m = m.sort_values(["_oid", "time_diff_hours"]).drop_duplicates("_oid").reset_index(drop=True)
    matched = len(m) > 0
    report = {
        "n_ours": int(len(o)),
        "n_holte": int(len(holte)),
        "n_matched": int(len(m)),
        "match_rate": float(len(m) / len(o)) if len(o) else float("nan"),
        "n_ambiguous_resolved": n_amb,
        "n_holte_reused": int(m.duplicated(["holte_platform", "holte_cycle", "holte_time"]).sum()),
        "median_abs_time_diff_hours": float(m["time_diff_hours"].median()) if matched else float("nan"),
        "max_abs_time_diff_hours": float(m["time_diff_hours"].max()) if matched else float("nan"),
        "id_agreement_rate": float((m["platform_number"] == m["holte_platform"]).mean()) if matched else float("nan"),
    }
    return m.drop(columns=["_oid", "_klat", "_klon"]), report


def monthly_diff_table(joined: pd.DataFrame, ours_col: str, holte_col: str) -> pd.DataFrame:
    """
    Summarise (ours - Holte) by month: count, median and quartiles, in dbar/metres.

    WHY: the seasonal pattern of the difference shows whether a disagreement is systematic
    (same sign all year), seasonal (e.g. summer shallow bias) or noise.

    INPUTS: joined -- output of join_profiles (needs a `month` column). ours_col -- our MLD column
        (A, B, C, T). holte_col -- Holte column (dt_mld, da_mld, ...).
    OUTPUT: DataFrame with month, n, median, q25, q75 of the signed difference ours - Holte.
    """
    diff = (joined[ours_col] - joined[holte_col]).rename("diff")
    g = pd.concat([joined["month"], diff], axis=1).dropna().groupby("month")["diff"]
    return pd.DataFrame({
        "n": g.size(), "median": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75),
    }).reset_index()


def _style(ax: plt.Axes) -> None:
    """Apply the recessive chart style: light surface, hairline grid, no top/right spines, muted ticks."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)


def make_figures(joined: pd.DataFrame, out_dir: Path) -> None:
    """
    Save the comparison figures: a 3-panel scatter and the monthly difference plot.

    WHY: the numbers alone hide structure (outliers, depth-dependent bias); the scatter shows it.

    INPUTS: joined -- output of join_profiles. out_dir -- directory for the PNGs (created if missing).
    OUTPUT: writes holte_compare_scatter.png (our A and B vs Holte dt_mld, our B vs Holte da_mld, points
        coloured by Holte delayed-mode / not-delayed-mode status) and holte_compare_monthly.png (median and
        interquartile range of B - dt_mld and of A - dt_mld by month).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), facecolor=SURFACE)
    panels = [("A", "dt_mld", "Ours A (ref = shallowest)", "Holte density threshold (dt_mld)"),
              ("B", "dt_mld", "Ours B (ref = 10 dbar)", "Holte density threshold (dt_mld)"),
              ("B", "da_mld", "Ours B (ref = 10 dbar)", "Holte hybrid algorithm (da_mld)")]
    for ax, (oc, hc, xl, yl) in zip(axes, panels):
        _style(ax)
        for status, col, lab in ((1, C_DELAYED, "delayed mode"), (0, C_NOT_DELAYED, "not delayed mode")):
            s = joined[joined["status"] == status]
            ax.scatter(s[oc], s[hc], s=14, color=col, alpha=0.5, linewidths=0, label=f"{lab} (n={len(s)})")
        top = float(np.nanpercentile(joined[[oc, hc]].to_numpy(), 99.5))
        ax.plot([0, top], [0, top], color=INK2, linewidth=1.0)  # 1:1 reference line
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_xlabel(f"{xl}, dbar", color=INK2, fontsize=9)
        ax.set_ylabel(f"{yl}, m", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    fig.suptitle("Our MLD vs Holte et al. 2017, same casts (californiav3, 2015); line = 1:1",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_dir / "holte_compare_scatter.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.4), facecolor=SURFACE)
    _style(ax)
    for oc, col, lab in (("B", C_DELAYED, "B - dt_mld"), ("A", C_NOT_DELAYED, "A - dt_mld")):
        t = monthly_diff_table(joined, oc, "dt_mld")
        ax.fill_between(t["month"], t["q25"], t["q75"], color=col, alpha=0.18, linewidth=0)
        ax.plot(t["month"], t["median"], color=col, linewidth=2, marker="o", markersize=5, label=lab)
    ax.axhline(0, color=INK2, linewidth=1.0)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("month of 2015", color=INK2, fontsize=9)
    ax.set_ylabel("ours - Holte, dbar (median, band = IQR)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(out_dir / "holte_compare_monthly.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """
    Command-line entry: load both sides, join, print the report, write tables and figures.

    INPUT: argv -- argument list (None = sys.argv). See the module docstring for the arguments.
    OUTPUT: exit code 0; prints the match report FIRST, then monthly difference tables and any month
        whose |median difference| exceeds FLAG_DBAR.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--profiles", type=Path, required=True, help="profiles.parquet from `aebus pull`")
    ap.add_argument("--holte", type=Path, required=True, help="Argo_mixedlayers_all_*.nc (Holte et al.)")
    ap.add_argument("--region", default="californiav3")
    ap.add_argument("--year", type=int, default=2015)
    ap.add_argument("--out", type=Path, default=_HERE.parent / "AEResults" / "aeplots" / "holte_compare")
    args = ap.parse_args(argv)

    box = get_ebus_registry()[args.region]
    lat, lon = tuple(box["lat"]), tuple(box["lon"])
    ours = profile_mld_table(pd.read_parquet(args.profiles))
    holte = load_holte_profiles(args.holte, args.year, lat, lon)
    joined, rep = join_profiles(ours, holte)

    print("=== MATCH REPORT (read this first) ===")
    for k, v in rep.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    args.out.mkdir(parents=True, exist_ok=True)
    joined.to_csv(args.out / "joined_profiles.csv", index=False)

    for oc, hc in (("B", "dt_mld"), ("A", "dt_mld"), ("B", "da_mld")):
        t = monthly_diff_table(joined, oc, hc)
        t.to_csv(args.out / f"monthly_diff_{oc}_minus_{hc}.csv", index=False)
        print(f"\n--- {oc} - {hc} by month (dbar) ---")
        print(t.round(2).to_string(index=False))
        bad = t[t["median"].abs() > FLAG_DBAR]
        if len(bad):
            print(f"  FLAGGED months (|median| > {FLAG_DBAR} dbar): {bad['month'].tolist()}")
    joined["abs_B_dt"] = (joined["B"] - joined["dt_mld"]).abs()
    keep = ["platform_number", "cycle_number", "month", "status", "A", "B", "dt_mld", "da_mld", "abs_B_dt"]
    joined.nlargest(20, "abs_B_dt")[keep].to_csv(args.out / "worst_profiles.csv", index=False)
    by_status = joined.groupby("status")[["A", "B", "dt_mld"]].median().round(2)
    print("\nmedian MLD by Holte status (1 = delayed mode, 0 = not delayed mode):")
    print(by_status.to_string())
    make_figures(joined, args.out)
    print(f"\nwrote tables and figures to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Layer-mean heat content of single Argo casts (one value per cast per depth layer).

WHY THIS FILE EXISTS: the kernel redo (plan .claude/plans/read-the-records-of-resilient-pearl.md, task
[d91c4e7], user decision 2026-11-15) validates the Matern, Gibbs and Rossby kernels on RAW CASTS, not on
the binned heat content the pipeline stores. A binned cell keeps only the first float ID
(argoebus_thermodynamics.py:295), so leave-one-float-out on bins leaks; a cast belongs to exactly one float.

STATUS (2026-11-15): new, tested by test_profile_ohc.py. Called by the kernel redo driver
(11_ae_kernel_redo.py). Not part of the production pipeline: estimate_ohc_from_raw_bins remains the
canonical binned product and is not changed.

METHOD: per cast, energy density e = rho * cp * T (J/m^3) at each QC-passing level, from
calculate_thermodynamics, which uses IN-SITU temperature. The layer mean is the trapezoid integral of e over the part of the
layer the cast covers, divided by the span actually integrated. Values at the layer edges come from linear
interpolation between the two bracketing levels.

DIFFERENCES FROM THE BINNED PRODUCT (so numbers will not match the old audits):
    - in-situ temperature here; the binned pipeline (estimate_ohc_from_raw_bins) uses conservative
      temperature, so do not mix the two products in one trend;
    - adjusted values with QC flags (1, 2); the old ingest used raw values with no QC filter;
    - divides by the span integrated, not the nominal layer thickness (the binned rule is suspected of a
      low bias of 2-10%, todo [b3f6d21]; that code is deliberately untouched);
    - no averaging of several casts into a cell.

CAVEATS: pressure in dbar is used as depth in metres (about 1% error at 1000 m), the same convention as
profile_mld.py. The energy density uses in-situ temperature in degC, so its zero is 0 degC: relative
errors (RMSRE) depend on that choice, absolute errors (J/m^3) do not.
"""
import numpy as np
import pandas as pd

from ebus_core.argoebus_thermodynamics import calculate_thermodynamics
from ebus_core.profile_mld import qc_mask
from ebus_core.profile_pull import PROFILE_KEY

# Day zero of the pipeline's time axis (02_ae_cloud_run.py:109). Window starts in the audit CSVs count from here.
TIME_EPOCH: str = "1999-01-01"


def layer_mean(
    p: np.ndarray, values: np.ndarray, top: float, bottom: float, edge_tol: float = 10.0, max_gap: float = 50.0
) -> tuple[float, float, float]:
    """
    Depth-average of a profile variable over one layer, from the cast's own levels.

    WHY: one number per cast per layer is the regression target of the kernel redo. Dividing by the span
    actually integrated makes uniform water return exactly its own value, whatever the level spacing.

    INPUTS: p -- pressures of the usable levels (dbar, treated as metres), strictly increasing.
        values -- the variable at those levels (here energy density, J/m^3).
        top, bottom -- layer bounds (m), top < bottom.
        edge_tol -- how far inside the layer the first/last level may sit and still count as covering
            the layer (m). Argo's shallowest level is typically near 5 dbar, so the 0-100 m layer needs this.
        max_gap -- widest allowed spacing between neighbouring levels that touch the layer (m); wider holes
            would make the trapezoid a guess.
    OUTPUT: (mean, span, gap). mean -- layer average in the units of `values`, NaN if the cast fails the
        edge or gap rule. span -- metres actually integrated (NaN if the edge rule fails). gap -- widest
        level spacing touching the layer in metres (NaN if the edge rule fails).
    """
    if len(p) < 2 or p[0] > top + edge_tol or p[-1] < bottom - edge_tol:
        return np.nan, np.nan, np.nan
    # Integration limits: the layer, shrunk to what the cast covers (at most edge_tol at each end).
    lo, hi = max(top, p[0]), min(bottom, p[-1])
    # Levels touching the layer: from the last level at or above `lo` to the first at or below `hi`.
    # Measuring the gap on these real levels (not on the interpolated edge points) catches a hole that
    # straddles a layer edge.
    first = np.searchsorted(p, lo, side="right") - 1
    last = np.searchsorted(p, hi, side="left")
    gap = float(np.max(np.diff(p[first:last + 1])))
    span = float(hi - lo)
    if gap > max_gap:
        return np.nan, span, gap
    # Integration nodes: both limits plus every level strictly between them.
    inside = (p > lo) & (p < hi)
    nodes = np.concatenate([[lo], p[inside], [hi]])
    node_values = np.interp(nodes, p, values)  # linear interpolation gives the two edge values
    return float(np.trapezoid(node_values, nodes) / span), span, gap


def profile_layer_ohc_table(
    df: pd.DataFrame,
    depth_range: tuple[int, int],
    accepted_flags: tuple[int, ...] = (1, 2),
    edge_tol: float = 10.0,
    max_gap: float = 50.0,
) -> pd.DataFrame:
    """
    Layer-mean heat content for every cast that covers the layer: one row per cast.

    WHY: gives the kernel redo a sample table where each row is one float's one cast, so leave-one-float-out
    is exact.

    INPUTS: df -- levels table from profile_pull (profiles.parquet), unfiltered.
        depth_range -- layer (top, bottom) in metres, e.g. (150, 400) for the Source layer.
        accepted_flags -- Argo QC flags kept by qc_mask (default lenient (1, 2), as in the MLD work).
        edge_tol, max_gap -- coverage rules passed to layer_mean (m).
    OUTPUT: DataFrame with columns platform_number (str), cycle_number, direction, time (ERDDAP string),
        lat, lon (deg), time_days (fractional days since TIME_EPOCH, the pipeline's axis),
        ohc_per_m (layer-mean energy density, J/m^3), span_m (metres integrated),
        max_gap_m (widest level spacing touching the layer, m), n_levels (usable levels in the cast).
        Casts that fail the coverage rules are left out; compare len() with the cast count to see the loss.
    """
    top, bottom = float(depth_range[0]), float(depth_range[1])
    good = df[qc_mask(df, accepted_flags)]
    epoch = pd.Timestamp(TIME_EPOCH)
    rows: list[dict] = []
    # Same cast key as profile_mld_table: direction and time keep an ascending and a descending cast apart.
    for key, g in good.groupby(PROFILE_KEY, sort=False):
        g = g.sort_values("pres_adjusted").drop_duplicates("pres_adjusted")
        p = g["pres_adjusted"].to_numpy(dtype=float)
        lat, lon = float(g["latitude"].iloc[0]), float(g["longitude"].iloc[0])
        # rho * cp * in-situ T, J/m^3, at each level (the binned pipeline uses conservative temperature).
        energy = calculate_thermodynamics(
            g["psal_adjusted"].to_numpy(dtype=float), g["temp_adjusted"].to_numpy(dtype=float), p, lon, lat
        )
        mean, span, gap = layer_mean(p, energy, top, bottom, edge_tol, max_gap)
        if np.isnan(mean):
            continue  # cast does not cover this layer well enough
        # ERDDAP times end in "Z" (UTC); drop the zone so the difference from the naive epoch is defined.
        when = pd.Timestamp(key[3])
        when = when.tz_localize(None) if when.tzinfo is not None else when
        rows.append(dict(
            platform_number=key[0], cycle_number=key[1], direction=key[2], time=key[3], lat=lat, lon=lon,
            time_days=(when - epoch).total_seconds() / 86400.0,
            ohc_per_m=mean, span_m=span, max_gap_m=gap, n_levels=len(p),
        ))
    columns = ["platform_number", "cycle_number", "direction", "time", "lat", "lon", "time_days",
               "ohc_per_m", "span_m", "max_gap_m", "n_levels"]
    return pd.DataFrame(rows, columns=columns)

"""
run_local_window_pilot.py -- spatial moving-window GP pilot (plan S4), Source layer.

Runs analyze_local_window_gp (Kuusela & Stein 2018 style: a stationary GP fitted by maximum
likelihood in each small lat/lon box and seasonal window, years 2010-2020 pooled as independent
replicates) for the two pilot parameter sets chosen from the Step-0 data-sizing table:
    half-width 1.5 deg with 90-day windows   (3 deg boxes)
    half-width 2.0 deg with 45-day windows   (4 deg boxes)
Half-width 1.0 deg was dropped: median 21-40 bins per box is too few for ~5 parameters.

WHY A PLAIN SCRIPT: the config schema (extra="forbid", kernel_type Literal) has no
local-window mode. Per CLAUDE.md, scripts are the accepted escape hatch for exploration; the
method is promoted into the config schema only if the pilot proves useful.

STATUS / USAGE (verified 2026-09-20): PILOT ONLY, superseded the same day by the Rossby-radius-kernel direction
(.claude/plans/rossby-radius-kernel-plan.md). Executed for real exactly once per config (Source layer d150_400,
2010-2020 pooled, ~5 min each): 551 boxes for h1.5/90d and 614 for h2.0/45d. It is the only caller of
analyze_local_window_gp. Not wired into the config schema, aebus_cli.py or runner.py. Its outputs were never
compared with the Gibbs runs and no conclusion was drawn (30-41% of boxes hit the time-range bound; only 12-17% of
coastal boxes were usable). CV inside is random within-year KFold, not leave-one-float-out.

Outputs (per parameter set) under AEResults/aelogs/<run_id>/:
    audit_<region>_localgp_h<half>_w<window>_pilot.csv   one row per fitted box
    cv_residuals_<...>_pilot.pkl                          per-point standardised CV residuals
"""
import os
import sys
from collections.abc import Iterable

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ArgoEBUSCloud"))
from ebus_core.ae_utils import get_project_paths
from ebus_core.argoebus_gp_physics import analyze_local_window_gp

# One tuple per pilot configuration: (half_deg, window_days, step_days).
#   half_deg    -- box half-width in degrees (1.5 => a 3 x 3 degree box, 2.0 => 4 x 4 degrees)
#   window_days -- length of the seasonal window pooled across years (90 d or 45 d)
#   step_days   -- spacing of window starts through the year (30 d for both)
# Half-width 1.0 deg was dropped after Step-0 sizing: median 21-40 bins per box is too few for ~5 parameters.
PILOT_CONFIGS: tuple[tuple[float, float, float], ...] = ((1.5, 90.0, 30.0), (2.0, 45.0, 30.0))


def run_local_window_pilot(region: str, lat_step: float, lon_step: float, time_step: float,
                           depth_range: tuple[float, float], years: Iterable[int] = range(2010, 2021),
                           centre_step_deg: float = 2.0,
                           configs: tuple[tuple[float, float, float], ...] = PILOT_CONFIGS,
                           run_suffix: str = "_pilot") -> dict[tuple[float, float], pd.DataFrame]:
    """
    Run analyze_local_window_gp once for each pilot configuration and write each audit to disk.

    WHY: the two configs (3-degree/90-day and 4-degree/45-day boxes) were chosen together from the Step-0 data-sizing
    table, so they are always run as a pair. This wrapper keeps the common pipeline signature
    (region, lat_step, lon_step, time_step, depth_range) so it can be called serially across regions and layers like
    the other analysis functions.

    INPUTS: region -- ingested region name (e.g. "californiav3"); lat_step, lon_step -- bin size in degrees;
        time_step -- bin size in days; depth_range -- (top, bottom) metres of the layer, e.g. (150, 400) = Source layer;
        years -- which yearly parquets are pooled as independent replicates; centre_step_deg -- spacing of box centres;
        configs -- (half_deg, window_days, step_days) tuples to run; run_suffix -- appended to output file names.
    OUTPUT: {(half_deg, window_days): audit DataFrame, one row per fitted box}. Each audit and its per-point CV
        residual pickle are also written to AEResults/aelogs/<run_id>/.

    USAGE STATUS: pilot only (see module docstring). Executed once per config on 2026-09-19.
    """
    results_dir = get_project_paths()["results"]
    out: dict[tuple[float, float], pd.DataFrame] = {}
    for half_deg, window_days, step_days in configs:
        d0, d1 = depth_range
        run_id = f"{region}_localgp_d{d0}_{d1}_h{half_deg:g}_w{window_days:g}"
        save_dir = os.path.join(results_dir, "aelogs", run_id)
        out[(half_deg, window_days)] = analyze_local_window_gp(
            region, lat_step, lon_step, time_step, depth_range,
            years=years, half_deg=half_deg, window_days=window_days, step_days=step_days,
            centre_step_deg=centre_step_deg, min_bins=50, min_years=3,
            save_dir=save_dir, run_suffix=run_suffix,
        )
    return out


if __name__ == "__main__":
    run_local_window_pilot("californiav3", 0.5, 0.5, 10.0, (150, 400))

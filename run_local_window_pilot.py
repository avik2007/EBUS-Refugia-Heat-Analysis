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

Outputs (per parameter set) under AEResults/aelogs/<run_id>/:
    audit_<region>_localgp_h<half>_w<window>_pilot.csv   one row per fitted box
    cv_residuals_<...>_pilot.pkl                          per-point standardised CV residuals
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ArgoEBUSCloud"))
from ebus_core.ae_utils import get_project_paths
from ebus_core.argoebus_gp_physics import analyze_local_window_gp

# (half_deg, window_days, step_days) for each pilot configuration.
PILOT_CONFIGS = ((1.5, 90.0, 30.0), (2.0, 45.0, 30.0))


def run_local_window_pilot(region, lat_step, lon_step, time_step, depth_range,
                           years=range(2010, 2021), centre_step_deg=2.0,
                           configs=PILOT_CONFIGS, run_suffix="_pilot"):
    # Common pipeline signature (region, lat_step, lon_step, time_step, depth_range) so the
    # pilot can be called serially across regions/layers like the other analysis functions.
    # Returns {(half_deg, window_days): audit DataFrame}; each audit is also written to disk.
    results_dir = get_project_paths()["results"]
    out = {}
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

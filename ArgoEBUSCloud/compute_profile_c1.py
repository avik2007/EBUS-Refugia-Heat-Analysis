"""
Per-cast first-mode wave speed (c1) and Rossby radius for a pulled profile set: the first real-data run.

WHY THIS FILE EXISTS: the Rossby-kernel idea (plan .claude/plans/rossby-radius-kernel-plan.md) needs a
Rossby radius R_d = c1/|f| for every cast. The solver (ebus_core/baroclinic_modes.py) was written and tested
2026-10-26; this driver is Step 3 of .claude/plans/rossby-c1-0-1000-plan.md, run on 2026-11-15 as part of
the kernel redo (task [d91c4e7]).

STATUS (2026-11-15): new. Run once on californiav3 2015, then once per year 2002-2025 through
rossby_record.py (todo [e7a40b2]). RESULTS ARE PROVISIONAL: the user's manual review
of baroclinic_modes.py (c1 plan Step 2b) was deferred by the user until after this test and is still owed.
NOT DONE HERE (still on the c1 plan): the c1_1000 / c1_2000 truncation check on deep casts and the
negative-N^2 summaries by coast band, month and latitude band.

USAGE (from the repo root):
    conda run -n ebus-cloud-env python ArgoEBUSCloud/compute_profile_c1.py

METHOD: profile_c1_table solves the vertical mode equation d2(phi)/dz2 + (N^2/c^2) phi = 0 with phi = 0 at
the surface and at 1000 dbar on a 2 m grid, for every QC-passing cast that reaches 1000 dbar. Negative N^2
is kept in the solve (lesson #11). R_d = c1/|f|.

CAVEATS: the 1000 dbar bottom is a truncation, not the sea floor, so c1 and R_d are smaller than
full-depth values (e.g. Chelton et al. 1998). Casts that stop short of 1000 dbar get no c1.
"""
import os

import pandas as pd

from ebus_core.ae_utils import calculate_dist_to_coast
from ebus_core.baroclinic_modes import profile_c1_table

# AEResults sits one level above ArgoEBUSCloud (lesson #2).
REPO_DIR: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def compute_profile_c1(
    region: str, lat_step: float, lon_step: float, time_step: float, depth_range: tuple[int, int],
    date_start: str = "2015-01-01", date_end: str = "2015-12-31", out_dir: str | None = None,
) -> pd.DataFrame:
    """
    Build, save and summarise the per-cast c1 / Rossby-radius table for one profile pull.

    INPUTS: region -- registry region name; with the dates it names the profile pull folder.
        lat_step, lon_step (deg), time_step (days) -- unused; present so the signature matches the other
        pipeline tools (project rule). depth_range -- (top, bottom) in m; the bottom is the truncation
        pressure of the solve (the plan uses (0, 1000)). date_start, date_end -- ISO dates of the pull.
        out_dir -- folder for the table; None keeps the original AEResults/aelogs/kernel_redo_2015
        (added 2026-11-15 for rossby_record.py, which runs one call per year 2002-2025).
    OUTPUT: profile_c1_table columns (c1_eig m/s, Rd_km km, negative-N^2 diagnostics, ...) plus
        dist_to_coast_km (km), one row per cast. Written to <out_dir>/profile_c1_<region>_<dates>.parquet.
    """
    stamp = f"{date_start.replace('-', '')}_{date_end.replace('-', '')}"
    levels = pd.read_parquet(os.path.join(
        REPO_DIR, "AEResults", "aedata", "profile_pull", f"{region}_{stamp}_profiles", "profiles.parquet"
    ))
    table = profile_c1_table(levels, pbot=float(depth_range[1]))
    table["dist_to_coast_km"] = calculate_dist_to_coast(table["lat"].to_numpy(), table["lon"].to_numpy())
    if out_dir is None:
        out_dir = os.path.normpath(os.path.join(REPO_DIR, "AEResults", "aelogs", "kernel_redo_2015"))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"profile_c1_{region}_{stamp}.parquet")
    table.to_parquet(out_path, index=False)

    solved = table[table["c1_eig"].notna()]
    print(f"Saved {out_path}")
    print(f"casts in table {len(table)}, with c1 (reach {depth_range[1]} dbar) {len(solved)}, "
          f"floats with c1 {solved['platform_number'].nunique()}")
    for name in ("c1_eig", "Rd_km", "wkb_over_eig"):
        q = solved[name].quantile([0.01, 0.25, 0.5, 0.75, 0.99])
        print(f"{name}: 1% {q.iloc[0]:.3g}, 25% {q.iloc[1]:.3g}, median {q.iloc[2]:.3g}, "
              f"75% {q.iloc[3]:.3g}, 99% {q.iloc[4]:.3g}")
    # Median radius in 3-degree latitude bands, with the count behind each.
    band = (solved["lat"] // 3 * 3).astype(int)
    print("Rd_km median by 3-degree latitude band (band start: median, n):")
    for start, group in solved.groupby(band):
        print(f"   {start}N: {group['Rd_km'].median():.1f} km, n={len(group)}")
    print(f"casts with any negative N^2 level: {(table['n_neg_n2'] > 0).mean():.1%}; "
          f"c1 change from keeping negatives (median |c1_eig/c1_eig_clip - 1|): "
          f"{(solved['c1_eig'] / solved['c1_eig_clip'] - 1).abs().median():.2e}")
    return table


if __name__ == "__main__":
    compute_profile_c1("californiav3", 0.5, 0.5, 10.0, (0, 1000))

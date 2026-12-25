"""
Data-density diagnostic for binned-OHC parquet runs: how many bins, floats and observations per
bin each region/layer actually has.

WHY THIS FILE EXISTS: written 2026-04-01 (Antigravity, commit d8d94e6) during the FX2 / GPR-regression
investigation, to confirm the "data desert" hypothesis: windows with too few occupied bins make the
GP underdetermined. It compares the california (30 d bins) and californiav2 (10 d bins) runs
across the Skin / Source / Background layers.

STATUS (2026-10-12): one-off diagnostic, run by hand (`python 08_ae_diagnose_density.py` from
ArgoEBUSCloud/). Not called by the runner or tests. It follows the shared pipeline signature
contract (CONVENTIONS.md).

CAVEATS: reads straight from S3 (needs AWS credentials and the ingestion parquet). The printed
labels say "10d" even for 30 d-bin runs.
"""
from typing import Any

import pandas as pd
from ebus_core.ae_utils import get_ae_config

def diagnose_density(region: str = "california", lat_step: float = 0.5, lon_step: float = 0.5,
                     time_step: float = 10.0,
                     depth_range: tuple[float, float] = (0, 100)) -> dict[str, Any] | None:
    """
    Load one binned-OHC parquet from S3 and print its sampling-density statistics.

    WHY: a sparse window (few occupied lat/lon bins) is a likely cause of high GPR RMSRE.
    This measures the density directly instead of inferring it from the fit.

    INPUTS: region -- registry key (e.g. "california", "californiav2"). lat_step, lon_step -- bin
        size in degrees. time_step -- bin width in days. depth_range -- (top, bottom) in metres,
        positive down. Together they rebuild the run_id of the ingestion parquet.
    OUTPUT: dict with region, depth (the depth_range), n_rows (parquet row count), n_bins (unique
        lat_bin/lon_bin/time_bin groups, i.e. occupied 3D grid cells; <= n_rows),
        n_floats (unique platform_number, or "N/A"), and median_bins_per_10d (median occupied bins
        per time_bin, 0 if there is no time_bin column). Returns None if the parquet cannot be read.
    """
    config = get_ae_config(
        region=region,
        lat_step=lat_step,
        lon_step=lon_step,
        time_step=time_step,
        depth_range=depth_range
    )
    s3_uri = f"s3://{config['s3_bucket']}/{config['run_id']}.parquet"
    print(f"\n📊 DIAGNOSING DENSITY: {region} | {depth_range}m | {time_step}d bins")
    print(f"   Source: {s3_uri}")

    try:
        df = pd.read_parquet(s3_uri)
    except Exception as e:
        print(f"   ❌ Could not load parquet: {e}")
        return None

    n_rows = len(df)
    n_floats = df['platform_number'].nunique() if 'platform_number' in df.columns else "N/A"
    
    # Calculate density metrics
    # Unique 3D bins (lat/lon/time). Can be < n_rows if a bin holds several rows
    # (e.g. one row per float), so it is the true count of occupied grid cells.
    n_bins = len(df.groupby(['lat_bin', 'lon_bin', 'time_bin']).size())

    # Average points per 10-day bin
    avg_per_bin = df['n_raw_points'].mean() if 'n_raw_points' in df.columns else "N/A"

    print(f"   ✅ Rows          : {n_rows:,}")
    print(f"   ✅ Unique 3D Bins: {n_bins:,}")
    print(f"   ✅ Unique Floats : {n_floats}")
    print(f"   ✅ Avg Obs/Bin   : {avg_per_bin}")
    
    # Check temporal distribution
    if 'time_bin' in df.columns:
        time_counts = df.groupby('time_bin').size()
        print(f"   ✅ Windows (10d) : {len(time_counts)}")
        print(f"   ✅ Min Bins/10d  : {time_counts.min()}")
        print(f"   ✅ Max Bins/10d  : {time_counts.max()}")
        print(f"   ✅ Median Bins/10d: {time_counts.median()}")

    return {
        "region": region,
        "depth": depth_range,
        "n_rows": n_rows,
        "n_bins": n_bins,
        "n_floats": n_floats,
        "median_bins_per_10d": time_counts.median() if 'time_bin' in df.columns else 0
    }

if __name__ == "__main__":
    results = []
    
    # Compare california vs californiav2 across layers
    for reg in ["california", "californiav2"]:
        for d_range in [(0, 100), (150, 400), (500, 1000)]:
            # Note: california baseline used t=30.0, californiav2 used t=10.0
            t_step = 10.0 if reg == "californiav2" else 30.0
            res = diagnose_density(region=reg, depth_range=d_range, time_step=t_step)
            if res:
                results.append(res)
    
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    summary_df = pd.DataFrame(results)
    print(summary_df.to_string(index=False))

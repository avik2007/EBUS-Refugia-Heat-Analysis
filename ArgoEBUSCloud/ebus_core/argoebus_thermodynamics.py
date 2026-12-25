"""
Thermodynamics and ocean-heat-content (OHC) binning for Argo profiles (TEOS-10 / gsw).

WHY THIS FILE EXISTS: the cloud pipeline needs one importable, side-effect-free OHC step that Dask
workers can run per partition. This module was split out of the root ArgoHeatContentDataCollater.py.

STATUS (2026-10-12): LIVE. estimate_ohc_from_raw_bins is the OHC step of ingestion: called through
dask map_partitions by 02_ae_cloud_run.py (and 01_ae_cloud_ingestion.py), and tested by
test_thermodynamics.py and test_pipeline.py. calculate_thermodynamics and compute_ohc_layer are
DORMANT (no pipeline caller); see the block comment below before reusing them.

CAVEATS: see the DORMANT CODE block (in-situ temperature, heat content relative to 0 degC).
"""
# this script will contain the scripts that allow  for the calculation of thermodynamic quantities
# this is something like the ArgoHeatContentDataCollater.py in ArgoEBUSAnalysis folder

# we will put a few  preexisting scripts in here:
# 1. calculate_thermodynamics()
# 2. compute_ohc_layer()
# 3. estimate_ohc_from_raw_bins()

import numpy as np
import pandas as pd
import xarray as xr
import gsw


# =============================================================================
# DORMANT CODE — read before reusing.
#
# `calculate_thermodynamics` + `compute_ohc_layer` below are the ORIGINAL
# xarray/apply_ufunc approach to Ocean Heat Content: compute a per-point energy
# density (J/m^3) for one ocean column, then integrate it over depth to get
# OHC (J/m^2). The lineage is the root script `ArgoHeatContentDataCollater.py`,
# which this module was split out from.
#
# Physical convention here: energy density = rho * cp_t_exact * t, i.e. it uses
# IN-SITU temperature `t` (in degC), giving heat content relative to 0 degC.
# In-situ T is paired with in-situ cp (`gsw.cp_t_exact`), so this pair is
# internally consistent.
#
# STATUS: dormant. No pipeline stage imports `calculate_thermodynamics` or
# `compute_ohc_layer`. The LIVE OHC path is `estimate_ohc_from_raw_bins` further
# down this file (used by 01_ae_cloud_ingestion.py and 02_ae_cloud_run.py).
# That function uses CONSERVATIVE temperature `CT` instead of in-situ `t`
# (rho * cp_t_exact * CT). The two conventions therefore diverge by ~0.1-1 degC
# of temperature (~0.1-1% of OHC in CCS waters). This divergence is left
# unreconciled on purpose, pending a science-partner decision on the correct
# TEOS-10 convention.
#
# Not deleted: this remains the candidate implementation for a future
# gridded-xarray OHC path.
# =============================================================================
def calculate_thermodynamics(
    sp: np.ndarray, t: np.ndarray, p: np.ndarray, lon: np.ndarray, lat: np.ndarray
) -> np.ndarray:
    """
    Wrapper for GSW functions to be used with apply_ufunc.
    Inputs are expected to be numpy arrays (handled by xarray wrapper).

    sp: practical salinity (PSU). t: in-situ temperature (degC).
    p: sea pressure (dbar). lon/lat: decimal degrees.
    Returns: energy density (J/m^3) = rho * cp_t_exact * t (in-situ convention).
    """
    # 1. Absolute Salinity (SA)
    # GSW requires (SP, P, lon, lat)
    # We ensure P is broadcasted correctly by xarray before it gets here
    sa = gsw.SA_from_SP(sp, p, lon, lat)
    
    # 2. Conservative Temperature (CT)
    ct = gsw.CT_from_t(sa, t, p)
    
    # 3. Density (rho)
    rho = gsw.rho(sa, ct, p)
    
    # 4. Specific Heat Capacity (Cp)
    cp = gsw.cp_t_exact(sa, t, p)
    
    # 5. Energy Density (J/m^3) = rho * cp * T (in-situ)
    # We return the energy density directly
    return rho * cp * t


# once we have the ability to calculate thermodynamics for one ocean column, we can incorporate it into
# a function that makes xarray inputs/outputs
# DORMANT: see the block above `calculate_thermodynamics`. Nothing in the pipeline
# calls this; the live OHC path is `estimate_ohc_from_raw_bins`.
def compute_ohc_layer(ds_input: xr.Dataset, layer_label: str) -> xr.DataArray | None:
    # ds_input: profile Dataset with PSAL/TEMP/PRES_INTERPOLATED/LONGITUDE/LATITUDE
    # variables for one vertical layer. layer_label: name assigned to the output
    # DataArray (e.g. "Source"). Returns integrated OHC (J/m^2) as a DataArray,
    # or None if required variables are missing.
    # Ensure inputs are present
    # Salinity sensors can be fouled up in Argo sensors, so we have to account for this possibility
    if 'PSAL' not in ds_input or 'TEMP' not in ds_input:
        print(f"⚠️ Missing variables in {layer_label}")
        return None

    # GSW needs Lat/Lon as arguments. 
    # ds_input['LONGITUDE'] and ['LATITUDE'] are likely 1D (by profile).
    # We don't need to manually broadcast them; apply_ufunc handles alignment 
    # if we pass them as xarray objects.
    
    # However, PRESSURE is a vertical coordinate (PRES_INTERPOLATED).
    # We must ensure it's passed correctly.
    
    # THE WRAPPER:
    # We use apply_ufunc to push the xarray objects into the numpy-based GSW function
    energy_density = xr.apply_ufunc(
        calculate_thermodynamics,
        ds_input['PSAL'],
        ds_input['TEMP'],
        ds_input['PRES_INTERPOLATED'],
        ds_input['LONGITUDE'],
        ds_input['LATITUDE'],
        input_core_dims=[[], [], [], [], []], # All inputs map point-to-point (broadcasting happens auto)
        output_core_dims=[[]], # Returns one array of same shape
        vectorize=True,        # Loops if core dims don't match (safe fallback)
        dask='parallelized',   # If you use Dask chunks later, this is ready
        output_dtypes=[float]
    )
    
    # 2. Integrate over depth (J/m^3 -> J/m^2)
    ohc = energy_density.integrate(coord='PRES_INTERPOLATED')
    
    # 3. Metadata
    ohc.name = layer_label
    ohc.attrs['units'] = 'J/m^2'
    ohc.attrs['description'] = 'Integrated Heat Content (TEOS-10: Rho*Cp*T)'
    
    return ohc


def estimate_ohc_from_raw_bins(
    df: pd.DataFrame,
    resolution_lat: float = 1.0,
    resolution_lon: float = 1.0,
    resolution_time_days: float = 30,
    depth_min: float = 0,
    depth_max: float = 2000,
    vertical_step: float = 10,
    min_coverage_pct: float = 0.1,  # Lowered default to 10%
) -> pd.DataFrame:
    """
    Calculates OHC by pooling ALL raw data in a Lat/Lon/Time box into one
    'Synthetic Profile' and integrating it. DESIGNED TO TAKE INPUTS FROM
    load_argo_data_advanced().

    STRATEGY:
    1. Binning: Assign every raw measurement (from any float) to a 3D Bin.
    2. Thermodynamics: Calculate Energy Density (J/m^3) for every point.
    3. Vertical Interpolation: Average the energy density into standard vertical steps (e.g. every 10m).
    4. Integration: Integrate the vertical profile to get OHC (J/m^2).

    Parameters:
    -----------
    df : pd.DataFrame
        Must contain 'lat', 'lon', 'time_days', 'pres' (dbar), 'depth' (meters), 'temp', 'psal'.
    resolution_lat, resolution_lon : float
        Spatial size of the bin to aggregate floats into.
    resolution_time_days : int
        Temporal size of the bin.
    depth_min, depth_max : float
        Integration limits (in meters).
    vertical_step : int
        The vertical resolution (in meters) to smooth the pooled data before integrating.
        Default is 10m (standard for OHC).
    min_coverage_pct : float
        Robustness threshold. The profile must cover this fraction of the water column
        (AND have surface/deep data) to be considered valid.

    Returns:
    --------
    df_binned : pd.DataFrame
        One row per Lat/Lon/Time bin with 'ohc', 'ohc_per_m', 'n_points', etc.
    """

    print(f"📦 BINNING RAW DATA: {resolution_lat}° x {resolution_lon}° x {resolution_time_days} days...")
    
    # Work on a copy to avoid SettingWithCopy warnings
    work_df = df.copy()
    
    # --- STEP 1: CALCULATE THERMODYNAMICS (PER POINT) ---
    # We use 'pres' (dbar) for GSW calculations because that's what the physics requires.
    p = work_df['pres'].values
    lat = work_df['lat'].values
    lon = work_df['lon'].values
    
    # GSW Calculations (TEOS-10 Standard)
    # 1. Absolute Salinity
    work_df['SA'] = gsw.SA_from_SP(work_df['psal'].values, p, lon, lat)
    
    # 2. Conservative Temperature
    work_df['CT'] = gsw.CT_from_t(work_df['SA'].values, work_df['temp'].values, p)
    
    # 3. Density (rho)
    #    Calculated exactly at every point
    rho = gsw.rho(work_df['SA'].values, work_df['CT'].values, p)
    
    # 4. Specific Heat Capacity (cp)
    #    Calculated EXACTLY at every point using gsw.cp_t_exact
    cp = gsw.cp_t_exact(work_df['SA'].values, work_df['temp'].values, p)
    
    # 5. Energy Density (Joules / m^3)
    #    Heat Content = rho * cp * CT
    work_df['energy_density'] = rho * cp * work_df['CT']
    
    # --- STEP 2: ASSIGN SPATIAL BINS ---
    work_df['lat_bin'] = (work_df['lat'] // resolution_lat) * resolution_lat + (resolution_lat/2)
    work_df['lon_bin'] = (work_df['lon'] // resolution_lon) * resolution_lon + (resolution_lon/2)
    work_df['time_bin'] = (work_df['time_days'] // resolution_time_days) * resolution_time_days
    
    # --- STEP 3: VERTICAL BINNING (VECTORIZED) ---
    # We define the target integration grid in METERS
    z_grid_edges = np.arange(depth_min, depth_max + vertical_step, vertical_step)
    z_grid_centers = z_grid_edges[:-1] + (vertical_step / 2)
    
    # Assign every point to a vertical layer using the 'depth' column (Meters)
    # This is crucial: We integrate over real depth, not pressure.
    work_df['z_idx'] = pd.cut(work_df['depth'], bins=z_grid_edges, labels=z_grid_centers, include_lowest=True)
    
    # Drop points outside our depth target
    work_df = work_df.dropna(subset=['z_idx'])
    
    # --- STEP 4: AGGREGATE "SYNTHETIC PROFILES" ---
    print(f"   ⚡ Collapsing {len(work_df)} points into 4D Grid (Time/Lat/Lon/Depth)...")
    
    # Create mean energy density for every (Time, Lat, Lon, Depth) box
    # This replaces the slow apply loop with a vectorized GroupBy
    # We use 'first' for the platform_number to keep a record of which float was in this bin
    grid_4d = work_df.groupby(['time_bin', 'lat_bin', 'lon_bin', 'z_idx'], observed=True).agg({
        'energy_density': 'mean',
        'platform_number': 'first'
    })

    # --- STEP 5: INTEGRATE (PIVOT STRATEGY) ---
    # Unstack the Depth index to columns
    # Result: Rows = (Time, Lat, Lon), Columns = Depth Levels
    # Update grid_wide to use the energy_density column specifically
    grid_wide = grid_4d['energy_density'].unstack(level='z_idx')
    
    # --- [NEW] SMART ROBUSTNESS CHECK ---
    # Instead of just counting filled bins, we check if the profile "spans" the water column.
    
    # 1. Calculate Fill Rate (Density)
    n_cols = grid_wide.shape[1]
    fill_rate = grid_wide.count(axis=1) / n_cols
    
    # 2. Check Surface & Deep Coverage
    # We require at least ONE data point in the top 10% and bottom 20% of the grid
    # to ensure we aren't extrapolating blindly.
    has_data_mask = grid_wide.notna()
    
    top_limit_idx = int(n_cols * 0.10) # Top 10%
    bot_limit_idx = int(n_cols * 0.80) # Bottom 20%
    
    # .any(axis=1) checks if ANY column in that range has data
    has_surface = has_data_mask.iloc[:, :top_limit_idx].any(axis=1)
    has_deep    = has_data_mask.iloc[:, bot_limit_idx:].any(axis=1)
    
    # 3. Combine Logic
    # We relax the strict percentage (using min_coverage_pct as a density floor)
    # but enforce that the profile must have endpoints (Surface + Deep).
    robust_mask = (fill_rate >= min_coverage_pct) & has_surface & has_deep
    
    grid_wide_filtered = grid_wide[robust_mask].copy()
    
    if grid_wide_filtered.empty:
        print(f"   ❌ No bins met coverage criteria (Surface+Deep+Density>{min_coverage_pct}).")
        return pd.DataFrame()

    print(f"   🌊 Integrating {len(grid_wide_filtered)} valid profiles...")

    # 3. Interpolate small vertical gaps
    grid_filled = grid_wide_filtered.interpolate(axis=1, limit_direction='both')
    
    # 4. TRAPEZOIDAL INTEGRATION
    #    dx is the vertical_step (constant)
    ohc_values = np.trapezoid(grid_filled.values, dx=vertical_step, axis=1)
    
    # --- STEP 6: FORMAT OUTPUT ---
    results = pd.DataFrame({
        'ohc': ohc_values
    }, index=grid_wide_filtered.index).reset_index()
    
    # --- [NEW] NORMALIZE BY DEPTH ---
    # Calculates Average Energy Density (J/m^3)
    total_depth_range = depth_max - depth_min
    results['ohc_per_m'] = results['ohc'] / total_depth_range
    
    # --- UPDATED METADATA MERGE ---
    # Aggregate both the total point count AND the float identifier
    meta_agg = work_df.groupby(['time_bin', 'lat_bin', 'lon_bin'], observed=True).agg({
        'energy_density': 'size',      # This is our n_raw_points
        'platform_number': 'first'     # This is our Float ID
    }).rename(columns={'energy_density': 'n_raw_points'})
    
    # Merge the metadata (Points + Float ID) into the OHC results
    results = results.merge(meta_agg, on=['time_bin', 'lat_bin', 'lon_bin'], how='left')
    
    # --- [NEW] CALCULATE DISTANCE TO COAST ---
    # We calculate the distance for every grid center (lat_bin, lon_bin)
    from .ae_utils import calculate_dist_to_coast
    results['dist_to_coast_km'] = calculate_dist_to_coast(results['lat_bin'].values, results['lon_bin'].values)
    
    # --- CRITICAL TYPE FIX ---
    # Ensure IDs are strings so PyArrow doesn't crash during S3 upload
    results['platform_number'] = results['platform_number'].astype(str)
    
    print(f"✅ DONE. Generated {len(results)} OHC estimates.")
    return results
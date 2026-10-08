"""
Per-profile mixed-layer depth (MLD) and pycnocline depth from Argo profile levels.

WHY THIS FILE EXISTS: the 2026-09-20 exploration computed MLD inside throwaway scripts
(AEResults/aeplots/rossby_profiles_2015/mld_sensitivity_2015.py and rossby_2015_plots.py) that run
side effects on import (mkdir, matplotlib rcParams, cartopy) and hardcode paths. This module is the
clean, tested, side-effect-free home for the same logic so the Holte et al. 2017 comparison
(compare_holte_mld.py) and later Rossby-radius work can import it.

STATUS (2026-10-07): new, tested by test_profile_mld.py. Called by compare_holte_mld.py. No real
run yet at the time of writing. Logic ported from the exploration scripts (which are superseded for
these functions but not deleted).

INPUT: the levels table written by ebus_core.profile_pull (profiles.parquet): one row per pressure
level, with *_adjusted values and *_adjusted_qc flags kept as text.

DEFINITIONS (all use adjusted, QC-passing data; "ref" = reference level):
    A  density, ref = shallowest level, threshold 0.03 kg/m3
    B  density, ref = 10 dbar (interpolated), threshold 0.03 kg/m3   (de Boyer Montegut et al. 2004 criterion)
    C  density, ref = 10 dbar, threshold 0.125 kg/m3                 (older Levitus-style criterion)
    T  conservative temperature, ref = 10 dbar, |dCT| >= 0.2 degC    (de Boyer Montegut et al. 2004)
    Z  pressure of the maximum N^2 shallower than 300 dbar (a PYCNOCLINE depth, not an MLD)

CAVEATS: MLD is criterion-dependent and sensitive to vertical sampling; "pressure in dbar" is used
as depth in metres to within ~1%. Profiles with fewer than 5 usable levels are skipped.
"""
import gsw
import numpy as np
import pandas as pd

from ebus_core.profile_pull import PROFILE_KEY


def qc_mask(df: pd.DataFrame, accepted_flags: tuple[int, ...] = (1, 2)) -> pd.Series:
    """
    Boolean row filter: True where a level is usable under the chosen Argo QC policy.

    WHY: Argo values carry per-value QC flags; density and N^2 are differences and amplify noise, so
    bad points (spikes, drifted salinity) must be excluded before any physics.

    INPUTS: df -- levels table with pres/temp/psal_adjusted and their *_adjusted_qc text flags.
        accepted_flags -- Argo flags to keep: (1, 2) = lenient (good + probably good), (1,) = strict.
    OUTPUT: boolean Series aligned to df. A level passes when all three adjusted values are present
        (not NaN) and all three adjusted QC flags are in accepted_flags. Real-time profiles have no
        adjusted values and drop out here.
    """
    wanted = [str(f) for f in accepted_flags]
    have = df[["pres_adjusted", "temp_adjusted", "psal_adjusted"]].notna().all(axis=1)
    ok = df[["pres_adjusted_qc", "temp_adjusted_qc", "psal_adjusted_qc"]].isin(wanted).all(axis=1)
    return have & ok


def mld_threshold(p: np.ndarray, x: np.ndarray, ref_p: float | None, thresh: float, signed: bool) -> float:
    """
    Depth at which a profile variable first departs from its reference value by `thresh`.

    WHY: every threshold-type MLD (density or temperature) is this same operation with different
    inputs, so it is written once.

    INPUTS: p -- pressures (dbar), sorted increasing. x -- variable at those pressures (sigma0 in
        kg/m3 or conservative temperature in degC). ref_p -- reference pressure in dbar, or None to
        use the shallowest level. thresh -- departure that defines the mixed-layer base (kg/m3 or
        degC). signed -- True for density (must INCREASE by thresh), False for temperature
        (absolute change, either sign).
    OUTPUT: crossing pressure in dbar, found by linear interpolation between the last level inside
        the mixed layer and the first level beyond the threshold; NaN if there is no reference level
        (shallowest level deeper than ref_p) or the threshold is never reached.
    """
    if ref_p is None:
        ref_p, xref = p[0], x[0]              # reference = the shallowest level itself
    else:
        if p[0] > ref_p:
            return np.nan                     # no data at or above the reference depth
        xref = float(np.interp(ref_p, p, x))  # value at the reference depth, interpolated between levels
    below = p > ref_p
    if not below.any():
        return np.nan
    pp, xx = p[below], x[below]
    d = (xx - xref) if signed else np.abs(xx - xref)
    hit = np.where(d >= thresh)[0]
    if len(hit) == 0:
        return np.nan                         # threshold never reached within the profile
    i = hit[0]
    # bracket: the point just above the crossing is either the previous level or the reference point itself
    p0, d0 = (pp[i - 1], d[i - 1]) if i > 0 else (ref_p, 0.0)
    return float(p0 + (thresh - d0) / (d[i] - d0) * (pp[i] - p0))


def pycnocline_depth(n2: np.ndarray, p_mid: np.ndarray, pmax: float = 300.0) -> float:
    """
    Pressure of the largest N^2 in the upper ocean (a simple pycnocline-depth estimate).

    WHY: the deformation-radius plan needs the upper-layer thickness H1 (pycnocline depth), which is
    NOT the mixed-layer depth: the pycnocline is the strongest density gradient, usually at or below
    the MLD base.

    INPUTS: n2 -- buoyancy frequency squared (1/s^2) at mid-pressures. p_mid -- those mid-pressures
        (dbar). pmax -- only search shallower than this (dbar), to ignore deeper structure.
    OUTPUT: p_mid at the maximum N^2 within the search range; NaN if there is no sample in range.
    """
    m = p_mid <= pmax
    if not m.any():
        return np.nan
    return float(p_mid[m][np.nanargmax(n2[m])])


def profile_mld_table(df: pd.DataFrame, accepted_flags: tuple[int, ...] = (1, 2)) -> pd.DataFrame:
    """
    Compute every MLD definition (A, B, C, T) and the pycnocline depth (Z) for each QC-passing profile.

    WHY: one row per cast, keeping the identity keys, lets us join to external MLD products
    (Holte et al. 2017) by float and cycle and summarise by month or region.

    INPUTS: df -- levels table from profile_pull (profiles.parquet), unfiltered. accepted_flags --
        Argo QC flags kept by qc_mask (default lenient (1, 2)).
    OUTPUT: DataFrame, one row per profile with at least 5 distinct usable levels, columns:
        platform_number (str), cycle_number, direction, time (the ERDDAP timestamp string),
        data_mode (D/A/R), lat, lon (degrees), month (1-12), pmin (shallowest usable pressure, dbar),
        spacing (median level spacing shallower than 50 dbar, dbar), and the MLDs A, B, C, T and
        pycnocline depth Z, all in dbar (NaN where the criterion is never met).
    """
    good = df[qc_mask(df, accepted_flags)]
    rows: list[dict] = []
    # Group key: an ascending and a descending profile of the same float can share a cycle_number, so
    # direction and time are part of the key; otherwise two casts would merge into one non-monotonic profile.
    for key, g in good.groupby(PROFILE_KEY, sort=False):
        # Order levels top to bottom and drop repeated pressures (repeats give a zero denominator in dp).
        g = g.sort_values("pres_adjusted").drop_duplicates("pres_adjusted")
        if len(g) < 5:
            continue  # too few levels to define a gradient profile
        p = g["pres_adjusted"].to_numpy()
        lat, lon = float(g["latitude"].iloc[0]), float(g["longitude"].iloc[0])
        # TEOS-10 chain: practical salinity -> absolute salinity, in-situ T -> conservative T, then density.
        SA = gsw.SA_from_SP(g["psal_adjusted"].to_numpy(), p, lon, lat)
        CT = gsw.CT_from_t(SA, g["temp_adjusted"].to_numpy(), p)
        s0 = gsw.sigma0(SA, CT)
        # N^2 lives BETWEEN levels, so p_mid has len(p) - 1 entries.
        n2, p_mid = gsw.Nsquared(SA, CT, p, lat)
        upper = p[p <= 50]
        rows.append(dict(
            platform_number=key[0], cycle_number=key[1], direction=key[2], time=key[3],
            data_mode=g["data_mode"].iloc[0], lat=lat, lon=lon,
            month=int(pd.Timestamp(key[3]).month), pmin=float(p[0]),
            spacing=float(np.median(np.diff(upper))) if len(upper) > 1 else np.nan,
            A=mld_threshold(p, s0, None, 0.03, True), B=mld_threshold(p, s0, 10.0, 0.03, True),
            C=mld_threshold(p, s0, 10.0, 0.125, True), T=mld_threshold(p, CT, 10.0, 0.2, False),
            Z=pycnocline_depth(n2, p_mid),
        ))
    return pd.DataFrame(rows)

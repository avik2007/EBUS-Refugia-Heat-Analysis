"""
Tests for ebus_core/profile_mld.py: QC mask, threshold MLD, pycnocline depth and the per-profile table.

WHY: the mixed-layer depth feeds the Rossby-radius work and the Holte et al. 2017 comparison, so the
definitions must be pinned by hand-computed answers on synthetic profiles before anything is compared
to published numbers.

STATUS (2026-10-07): new; run from the repo root with
`conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud/test_profile_mld.py`. Offline, no network.
"""
import numpy as np
import pandas as pd
import pytest

from ebus_core.profile_mld import mld_threshold, profile_mld_table, pycnocline_depth, qc_mask


def _step_density_profile() -> tuple[np.ndarray, np.ndarray]:
    """
    Synthetic sigma0 profile with an exactly known 0.03 kg/m3 crossing.

    OUTPUT: (p, x). p = 0..100 dbar every 10 dbar. x = 25.0 down to 40 dbar, then +0.01 kg/m3 per dbar
    below 40, so x(50) = 25.1. Between the levels at 40 (departure 0) and 50 (departure 0.1) the 0.03
    threshold is crossed at 40 + 0.03/0.1 * 10 = 43.0 dbar by linear interpolation.
    """
    p = np.arange(0.0, 101.0, 10.0)
    x = np.where(p <= 40.0, 25.0, 25.0 + 0.01 * (p - 40.0))
    return p, x


def test_mld_threshold_density_shallowest_reference() -> None:
    """ref_p=None uses the shallowest level as reference and interpolates the crossing to 43.0 dbar."""
    p, x = _step_density_profile()
    assert mld_threshold(p, x, None, 0.03, True) == pytest.approx(43.0)


def test_mld_threshold_density_10dbar_reference() -> None:
    """A 10 dbar interpolated reference gives the same 43.0 dbar when the profile is uniform above 40 dbar."""
    p, x = _step_density_profile()
    assert mld_threshold(p, x, 10.0, 0.03, True) == pytest.approx(43.0)


def test_mld_threshold_never_reached_is_nan() -> None:
    """A profile that never departs by the threshold returns NaN, not the bottom depth."""
    p = np.arange(0.0, 101.0, 10.0)
    assert np.isnan(mld_threshold(p, np.full_like(p, 25.0), None, 0.03, True))


def test_mld_threshold_no_data_at_reference_is_nan() -> None:
    """If the shallowest level is deeper than the requested reference depth there is no reference: NaN."""
    p = np.arange(20.0, 101.0, 10.0)
    x = 25.0 + 0.01 * p
    assert np.isnan(mld_threshold(p, x, 10.0, 0.03, True))


def test_mld_threshold_temperature_uses_absolute_change() -> None:
    """signed=False: a temperature DROP of 0.2 degC counts as a departure (|dT| >= 0.2)."""
    p = np.arange(0.0, 101.0, 10.0)
    ct = np.where(p <= 30.0, 15.0, 15.0 - 0.02 * (p - 30.0))  # 15.0 to 30 dbar, then -0.02 degC/dbar
    # departure at 40 dbar = 0.2 exactly, so the crossing is the level at 40 dbar
    assert mld_threshold(p, ct, None, 0.2, False) == pytest.approx(40.0)


def test_pycnocline_depth_is_depth_of_max_n2_within_pmax() -> None:
    """Returns the mid-pressure of the largest N2 above pmax and ignores a bigger value deeper down."""
    p_mid = np.array([10.0, 30.0, 60.0, 100.0, 400.0])
    n2 = np.array([1e-5, 2e-4, 9e-4, 3e-4, 5e-3])  # the 5e-3 at 400 dbar is below pmax=300
    assert pycnocline_depth(n2, p_mid) == pytest.approx(60.0)


def test_pycnocline_depth_empty_range_is_nan() -> None:
    """No N2 sample shallower than pmax gives NaN."""
    assert np.isnan(pycnocline_depth(np.array([1e-4]), np.array([500.0])))


def _levels_frame(flags: list[str], present: list[bool]) -> pd.DataFrame:
    """Small levels table with chosen QC flags and presence of adjusted values, one row per entry."""
    n = len(flags)
    df = pd.DataFrame({
        "pres_adjusted": [5.0] * n, "temp_adjusted": [15.0] * n, "psal_adjusted": [34.0] * n,
        "pres_adjusted_qc": flags, "temp_adjusted_qc": flags, "psal_adjusted_qc": flags,
    })
    df.loc[[not x for x in present], "psal_adjusted"] = np.nan
    return df


def test_qc_mask_lenient_and_strict_and_missing() -> None:
    """Flags 1,2 pass lenient; only 1 passes strict; 3/4/9 fail; a missing adjusted value fails."""
    df = _levels_frame(["1", "2", "3", "4", "9", "1"], [True, True, True, True, True, False])
    assert qc_mask(df, (1, 2)).tolist() == [True, True, False, False, False, False]
    assert qc_mask(df, (1,)).tolist() == [True, False, False, False, False, False]


def _one_profile_frame(n_levels: int = 40, cycle: int = 7) -> pd.DataFrame:
    """
    Synthetic single profile: constant salinity 34.0, warm (15 degC) mixed layer down to 40 dbar, then cooling.

    p = 5, 10, ... dbar. temp = 15 down to 40 dbar, then 0.2 degC colder per 5 dbar, so density rises below
    40 dbar and every MLD definition lands just below 40 dbar. All QC flags are '1'.
    """
    p = 5.0 * np.arange(1, n_levels + 1)
    temp = np.where(p <= 40.0, 15.0, 15.0 - 0.04 * (p - 40.0))
    return pd.DataFrame({
        "platform_number": "4900001", "cycle_number": cycle, "direction": "A", "data_mode": "D",
        "time": "2015-06-15T12:00:00Z", "latitude": 35.0, "longitude": -125.0,
        "pres_adjusted": p, "temp_adjusted": temp, "psal_adjusted": 34.0,
        "pres_adjusted_qc": "1", "temp_adjusted_qc": "1", "psal_adjusted_qc": "1",
    })


def test_profile_mld_table_one_profile_columns_and_values() -> None:
    """One good profile gives one row with identity keys, month and finite, physically ordered MLDs."""
    t = profile_mld_table(_one_profile_frame())
    assert len(t) == 1
    for col in ["platform_number", "cycle_number", "direction", "time", "data_mode", "lat", "lon",
                "month", "pmin", "A", "B", "C", "T", "Z"]:
        assert col in t.columns, col
    r = t.iloc[0]
    assert r["platform_number"] == "4900001" and r["cycle_number"] == 7 and r["month"] == 6
    assert 40.0 <= r["A"] < 60.0  # the mixed layer ends just below 40 dbar
    assert r["C"] >= r["A"]       # the 0.125 kg/m3 criterion cannot be shallower than 0.03
    assert 35.0 <= r["Z"] <= 70.0  # strongest stratification sits at the base of the mixed layer


def test_profile_mld_table_skips_short_and_qc_failed_profiles() -> None:
    """A profile with fewer than 5 usable levels, or all levels failing QC, produces no row."""
    short = _one_profile_frame(n_levels=4, cycle=1)
    bad = _one_profile_frame(cycle=2)
    bad[["pres_adjusted_qc", "temp_adjusted_qc", "psal_adjusted_qc"]] = "4"
    good = _one_profile_frame(cycle=3)
    t = profile_mld_table(pd.concat([short, bad, good], ignore_index=True))
    assert t["cycle_number"].tolist() == [3]

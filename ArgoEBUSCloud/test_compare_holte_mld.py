"""
Tests for compare_holte_mld.py: Holte netCDF loader, our-vs-Holte join and monthly difference table.

WHY: the comparison is only trustworthy if the date conversion, longitude wrapping, the (float, cycle)
join and its duplicate handling are pinned on small synthetic inputs first.

STATUS (2026-10-07): new; run from the repo root with
`conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud/test_compare_holte_mld.py`. Offline.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from compare_holte_mld import (
    join_profiles,
    load_holte_profiles,
    matlab_datenum_to_datetime,
    monthly_diff_table,
)


def test_matlab_datenum_to_datetime_known_dates() -> None:
    """datenum 719529 is 1970-01-01 and a half-day fraction is noon (736234.5 = 2015-09-27 12:00)."""
    out = matlab_datenum_to_datetime(np.array([719529.0, 736234.5]))
    assert out[0] == pd.Timestamp("1970-01-01")
    assert out[1] == pd.Timestamp("2015-09-27 12:00:00")


def _write_holte_nc(path: Path) -> None:
    """
    Write a tiny Holte-style per-profile netCDF with 5 profiles chosen to exercise the filters.

    Rows: 0 inside box 2015; 1 inside box but stored with a 0-360 longitude (225.5 = -134.5); 2 wrong year (2014);
    3 outside box (lat 10); 4 inside box 2015 at the SAME position as row 0, 3 h later (a second candidate).
    """
    dn = [
        float((pd.Timestamp("2015-03-10 06:00") - pd.Timestamp("1970-01-01")).total_seconds() / 86400 + 719529),
        float((pd.Timestamp("2015-04-10 06:00") - pd.Timestamp("1970-01-01")).total_seconds() / 86400 + 719529),
        float((pd.Timestamp("2014-04-10 06:00") - pd.Timestamp("1970-01-01")).total_seconds() / 86400 + 719529),
        float((pd.Timestamp("2015-05-10 06:00") - pd.Timestamp("1970-01-01")).total_seconds() / 86400 + 719529),
        float((pd.Timestamp("2015-03-10 09:00") - pd.Timestamp("1970-01-01")).total_seconds() / 86400 + 719529),
    ]
    xr.Dataset({
        "floatnumber": ("iNPROF", np.array([4900001.0, 4900002.0, 4900003.0, 4900004.0, 4900001.0])),
        "profilenumber": ("iNPROF", np.array([5.0, 6.0, 7.0, 8.0, 5.0])),
        "profiledate": ("iNPROF", np.array(dn)),
        "profilelat": ("iNPROF", np.array([35.0, 36.0, 37.0, 10.0, 35.0])),
        "profilelon": ("iNPROF", np.array([-125.0, 225.5, -126.0, -125.0, -125.0])),
        "status": ("iNPROF", np.array([1.0, 1.0, 0.0, 1.0, 0.0])),
        "dt_mld": ("iNPROF", np.array([20.0, 30.0, 40.0, 50.0, 22.0])),
        "da_mld": ("iNPROF", np.array([21.0, 31.0, 41.0, 51.0, 23.0])),
        "ta_mld": ("iNPROF", np.array([1.0] * 5)),
        "tt_mld": ("iNPROF", np.array([2.0] * 5)),
    }).to_netcdf(path)


def test_load_holte_profiles_filters_year_box_and_wraps_longitude(tmp_path: Path) -> None:
    """Keeps 2015 rows inside the box, including the 0-360 longitude one; drops wrong year and outside box."""
    nc = tmp_path / "holte.nc"
    _write_holte_nc(nc)
    h = load_holte_profiles(nc, 2015, (30.0, 48.0), (-135.0, -115.0))
    assert len(h) == 3  # rows 0, 1, 4
    assert set(h["platform_number"]) == {"4900001", "4900002"}
    assert h["lon"].between(-135, -115).all()  # 225.5 wrapped to -134.5
    assert h["cycle_number"].dtype.kind == "i"
    assert {"dt_mld", "da_mld", "status", "time"} <= set(h.columns)


def _ours_frame() -> pd.DataFrame:
    """
    Our-side profile table (profile_mld_table style) with 3 profiles; the third has no Holte counterpart.

    Float and cycle ids are DELIBERATELY different from the Holte file's: Holte's ids are not WMO numbers, so
    the join must work on position and time alone.
    """
    return pd.DataFrame({
        "platform_number": ["7700001", "7700002", "7700099"],
        "cycle_number": [99, 98, 1],
        "lat": [35.0, 36.0, 40.0], "lon": [-125.0, -134.5, -120.0],
        "time": ["2015-03-10T07:00:00Z", "2015-04-10T06:00:00Z", "2015-06-01T00:00:00Z"],
        "month": [3, 4, 6],
        "A": [20.0, 28.0, 10.0], "B": [21.0, 29.0, 11.0], "C": [30.0, 40.0, 15.0], "T": [25.0, 33.0, 12.0],
        "Z": [60.0, 70.0, 20.0],
    })


def test_join_profiles_matches_on_position_and_time_and_reports_rate(tmp_path: Path) -> None:
    """Two of three casts match by position+time despite different ids; report counts both sides and the rate."""
    nc = tmp_path / "holte.nc"
    _write_holte_nc(nc)
    h = load_holte_profiles(nc, 2015, (30.0, 48.0), (-135.0, -115.0))
    joined, rep = join_profiles(_ours_frame(), h)
    assert rep["n_ours"] == 3 and rep["n_matched"] == 2
    assert rep["match_rate"] == pytest.approx(2 / 3)
    assert rep["n_holte"] == 3
    assert len(joined) == 2
    assert rep["id_agreement_rate"] == pytest.approx(0.0)  # ids differ everywhere, yet the casts matched


def test_join_profiles_ambiguous_position_resolved_to_nearest_time(tmp_path: Path) -> None:
    """Two Holte casts share our position (06:00 and 09:00); ours is 07:00, so the 06:00 row (dt_mld 20) wins."""
    nc = tmp_path / "holte.nc"
    _write_holte_nc(nc)
    h = load_holte_profiles(nc, 2015, (30.0, 48.0), (-135.0, -115.0))
    joined, rep = join_profiles(_ours_frame(), h)
    row = joined[joined["platform_number"] == "7700001"].iloc[0]
    assert row["dt_mld"] == pytest.approx(20.0)
    assert rep["n_ambiguous_resolved"] == 1
    assert rep["median_abs_time_diff_hours"] == pytest.approx(0.5, abs=0.6)


def test_monthly_diff_table_known_values() -> None:
    """Per month: count, median and quartiles of (ours - holte) on a hand-made frame."""
    j = pd.DataFrame({"month": [1, 1, 1, 2], "A": [10.0, 12.0, 20.0, 5.0], "dt_mld": [8.0, 8.0, 8.0, 5.0]})
    t = monthly_diff_table(j, "A", "dt_mld")
    jan = t[t["month"] == 1].iloc[0]
    assert jan["n"] == 3 and jan["median"] == pytest.approx(4.0)  # diffs 2, 4, 12
    assert jan["q25"] == pytest.approx(3.0) and jan["q75"] == pytest.approx(8.0)
    feb = t[t["month"] == 2].iloc[0]
    assert feb["median"] == pytest.approx(0.0)

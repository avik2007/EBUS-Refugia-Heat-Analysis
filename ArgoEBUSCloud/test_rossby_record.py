"""
Tests for rossby_record.py: yearly statistics of wave speed and Rossby radius over the Argo record.

WHY: the yearly figure (todo [e7a40b2]) rests on two small rules that are easy to get wrong: (1) a range
around a yearly median must come from resampling whole floats, because one float's casts resemble each
other; (2) a latitude band with too few casts or floats in a year must show no median at all, not a noisy
one. These tests pin both rules with answers worked out by hand.

STATUS (2026-11-15): new; run from the repo root with
`conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud/test_rossby_record.py`. Offline, no network.
"""
import numpy as np
import pandas as pd

from rossby_record import MIN_CASTS, MIN_FLOATS, band_medians, float_bootstrap_median


def _casts(values_by_float: dict[str, list[float]], lat: float = 33.0) -> pd.DataFrame:
    """
    Build a small cast table for the tests.

    INPUTS: values_by_float -- float id -> the wave speed (m/s) of each of its casts.
        lat -- latitude (deg N) given to every cast.
    OUTPUT: DataFrame with platform_number, lat, c1 (m/s) and Rd_km (km; set to 10 x c1 so the two columns
        are told apart in the output).
    """
    rows = [{"platform_number": name, "lat": lat, "c1": value, "Rd_km": 10.0 * value}
            for name, values in values_by_float.items() for value in values]
    return pd.DataFrame(rows)


def test_bootstrap_median_of_identical_values_has_no_spread() -> None:
    """Every cast equal: the median and both ends of its range are that value."""
    table = _casts({"a": [1.5] * 4, "b": [1.5] * 4, "c": [1.5] * 4})
    assert float_bootstrap_median(table, "c1") == (1.5, 1.5, 1.5)


def test_bootstrap_median_range_comes_from_floats_not_casts() -> None:
    """
    Two floats, 50 casts each, one all 1.0 and one all 2.0. Treating the 100 casts as independent would give
    a tight range near 1.5. Resampling floats draws (a,a), (a,b), (b,a) or (b,b), so the range must reach
    both 1.0 and 2.0.
    """
    table = _casts({"a": [1.0] * 50, "b": [2.0] * 50})
    median, low, high = float_bootstrap_median(table, "c1", n_boot=400, seed=1)
    assert median == 1.5
    assert low == 1.0 and high == 2.0


def test_bootstrap_median_is_bracketed_and_repeatable() -> None:
    """Random data: low <= median <= high, and the same seed gives the same answer."""
    rng = np.random.default_rng(0)
    table = _casts({f"f{i}": list(rng.normal(1.5, 0.1, 8)) for i in range(12)})
    first = float_bootstrap_median(table, "c1", seed=3)
    assert first[1] <= first[0] <= first[2]
    assert first == float_bootstrap_median(table, "c1", seed=3)


def test_band_medians_blank_out_thin_bands_but_keep_counts() -> None:
    """
    Band 30-36N gets enough floats and casts; band 42-48N gets only 2 floats. The thin band must report its
    counts and NaN medians. The empty band 36-42N must report zero counts and NaN.
    """
    per_float = MIN_CASTS // MIN_FLOATS + 1
    south = _casts({f"s{i}": [1.6] * per_float for i in range(MIN_FLOATS)}, lat=33.0)
    north = _casts({"n0": [1.4] * 40, "n1": [1.4] * 40}, lat=45.0)
    rows = pd.DataFrame(band_medians(pd.concat([south, north], ignore_index=True), year=2010))
    rows = rows.set_index("band")
    assert list(rows.index) == ["30-36N", "36-42N", "42-48N"]
    assert (rows["year"] == 2010).all()
    assert rows.loc["30-36N", "n_casts"] == per_float * MIN_FLOATS
    assert rows.loc["30-36N", "c1_median"] == 1.6 and rows.loc["30-36N", "Rd_km_median"] == 16.0
    assert rows.loc["42-48N", "n_casts"] == 80 and rows.loc["42-48N", "n_floats"] == 2
    assert np.isnan(rows.loc["42-48N", "c1_median"]) and np.isnan(rows.loc["42-48N", "Rd_km_low"])
    assert rows.loc["36-42N", "n_casts"] == 0 and np.isnan(rows.loc["36-42N", "c1_median"])

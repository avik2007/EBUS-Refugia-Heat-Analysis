"""
Tests for ebus_core/profile_ohc.py: layer-mean heat content of a single Argo cast.

WHY: the kernel redo (plan .claude/plans/read-the-records-of-resilient-pearl.md, task [d91c4e7]) validates
kernels on raw casts instead of binned heat content, so one cast must give one trustworthy layer-mean value.
The binned product is suspected of a low bias from its averaging rule (todo [b3f6d21]); these tests pin the
per-cast rule with answers computed by hand, including the uniform-water case that exposes that bias.

STATUS (2026-11-15): new; run from the repo root with
`conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud/test_profile_ohc.py`. Offline, no network.
"""
import numpy as np
import pandas as pd
import pytest

from ebus_core.argoebus_thermodynamics import calculate_thermodynamics
from ebus_core.profile_ohc import TIME_EPOCH, layer_mean, profile_layer_ohc_table

# The three project layers, as (top, bottom) depth in metres.
LAYERS = [(0.0, 100.0), (150.0, 400.0), (500.0, 1000.0)]


def _argo_like_levels() -> np.ndarray:
    """
    Pressure levels (dbar) shaped like a real cast: start at 4 dbar, uneven spacing, none on a layer edge.

    OUTPUT: increasing pressures from 4 to about 1003 dbar. Spacing 7 dbar to 200, then 13 dbar, so the
    layer edges (100, 150, 400, 500, 1000) fall between levels and must be reached by interpolation.
    """
    return np.concatenate([np.arange(4.0, 200.0, 7.0), np.arange(200.0, 1010.0, 13.0)])


@pytest.mark.parametrize("layer", LAYERS)
def test_uniform_water_gives_exact_mean(layer: tuple[float, float]) -> None:
    """A constant energy density must average to exactly that constant in every layer (no low bias)."""
    p = _argo_like_levels()
    mean, span, gap = layer_mean(p, np.full_like(p, 4.0e7), layer[0], layer[1])
    assert mean == pytest.approx(4.0e7, rel=1e-12)
    # The Skin layer starts at the first level (4 dbar), not at 0, so its integrated span is 96 m.
    assert span == pytest.approx(layer[1] - max(layer[0], p[0]))
    assert gap <= 13.0


@pytest.mark.parametrize("layer", LAYERS[1:])
def test_linear_profile_gives_midpoint_value(layer: tuple[float, float]) -> None:
    """For energy density linear in depth, the layer mean equals the value at the layer's mid-depth."""
    p = _argo_like_levels()
    energy = 5.0e7 - 1.0e4 * p
    mean, _, _ = layer_mean(p, energy, layer[0], layer[1])
    assert mean == pytest.approx(5.0e7 - 1.0e4 * 0.5 * (layer[0] + layer[1]), rel=1e-12)


def test_top_missing_beyond_tolerance_is_nan() -> None:
    """A cast whose shallowest level is more than edge_tol below the layer top does not count."""
    p = np.arange(165.0, 420.0, 5.0)  # starts 15 m below the 150 m top; tolerance is 10 m
    mean, _, _ = layer_mean(p, np.full_like(p, 4.0e7), 150.0, 400.0)
    assert np.isnan(mean)


def test_top_missing_within_tolerance_uses_actual_span() -> None:
    """Within tolerance the cast counts, and the mean is taken over the span actually covered."""
    p = np.arange(158.0, 420.0, 5.0)  # starts 8 m below the top
    mean, span, _ = layer_mean(p, np.full_like(p, 4.0e7), 150.0, 400.0)
    assert mean == pytest.approx(4.0e7)
    assert span == pytest.approx(400.0 - 158.0)


def test_bottom_not_reached_is_nan() -> None:
    """A cast ending more than edge_tol above the layer bottom does not count."""
    p = np.arange(5.0, 980.0, 10.0)  # deepest level 975 dbar, 25 m short of 1000
    mean, _, _ = layer_mean(p, np.full_like(p, 4.0e7), 500.0, 1000.0)
    assert np.isnan(mean)


def test_large_gap_inside_layer_is_nan() -> None:
    """A hole wider than max_gap inside the layer rejects the cast instead of interpolating across it."""
    p = np.concatenate([np.arange(140.0, 220.0, 10.0), np.arange(290.0, 420.0, 10.0)])  # 210 -> 290: 80 m hole
    mean, _, gap = layer_mean(p, np.full_like(p, 4.0e7), 150.0, 400.0)
    assert np.isnan(mean)
    assert gap == pytest.approx(80.0)


def _levels_frame(
    platform: str, cycle: int, direction: str, time: str, p: np.ndarray, temp: float, bad_first_n: int = 0
) -> pd.DataFrame:
    """
    Build a synthetic levels table for one cast in the profile_pull layout.

    INPUTS: platform, cycle, direction, time -- cast identity (time as an ISO string, like ERDDAP).
        p -- pressures (dbar). temp -- in-situ temperature (degC), constant with depth.
        bad_first_n -- number of shallowest levels to give QC flag 4 (bad) and an absurd 99 degC value.
    OUTPUT: DataFrame with one row per level; salinity 34.5, position 35N 125W.
    """
    n = len(p)
    qc = np.array(["1"] * n, dtype=object)
    t = np.full(n, temp)
    qc[:bad_first_n] = "4"
    t[:bad_first_n] = 99.0
    return pd.DataFrame({
        "platform_number": platform, "cycle_number": cycle, "direction": direction, "data_mode": "D",
        "time": time, "latitude": 35.0, "longitude": -125.0,
        "pres_adjusted": p, "temp_adjusted": t, "psal_adjusted": 34.5,
        "pres_adjusted_qc": "1", "temp_adjusted_qc": qc, "psal_adjusted_qc": "1",
    })


def test_table_one_row_per_cast_and_matches_hand_integration() -> None:
    """Table gives one row per cast with the layer mean of rho*cp*T, computed here independently."""
    p = np.arange(150.0, 401.0, 10.0)  # levels exactly on both layer edges, so no interpolation is needed
    df = pd.concat([
        _levels_frame("1", 10, "A", "2015-01-11T00:00:00Z", p, 8.0),
        _levels_frame("2", 20, "A", "2015-03-01T12:00:00Z", p, 6.0),
    ])
    table = profile_layer_ohc_table(df, (150, 400))
    assert len(table) == 2
    energy = calculate_thermodynamics(np.full_like(p, 34.5), np.full_like(p, 8.0), p, -125.0, 35.0)
    expected = np.trapezoid(energy, p) / 250.0
    row = table[table["platform_number"] == "1"].iloc[0]
    assert row["ohc_per_m"] == pytest.approx(expected, rel=1e-12)
    assert row["span_m"] == pytest.approx(250.0)
    # Colder cast must hold less heat.
    assert table[table["platform_number"] == "2"]["ohc_per_m"].iloc[0] < row["ohc_per_m"]
    # time_days counts days from the pipeline epoch.
    assert row["time_days"] == pytest.approx((pd.Timestamp("2015-01-11") - pd.Timestamp(TIME_EPOCH)).days)


def test_table_drops_bad_qc_levels() -> None:
    """Levels with a bad QC flag never enter the integral (their 99 degC value would be obvious)."""
    p = np.arange(140.0, 411.0, 10.0)
    clean = profile_layer_ohc_table(_levels_frame("1", 1, "A", "2015-01-11T00:00:00Z", p[1:], 8.0), (150, 400))
    dirty = profile_layer_ohc_table(
        _levels_frame("1", 1, "A", "2015-01-11T00:00:00Z", p, 8.0, bad_first_n=1), (150, 400)
    )
    assert dirty["ohc_per_m"].iloc[0] == pytest.approx(clean["ohc_per_m"].iloc[0], rel=1e-12)


def test_table_keeps_ascending_and_descending_casts_apart() -> None:
    """Two casts sharing float and cycle number but differing in direction stay two rows."""
    p = np.arange(150.0, 401.0, 10.0)
    df = pd.concat([
        _levels_frame("1", 10, "A", "2015-01-11T00:00:00Z", p, 8.0),
        _levels_frame("1", 10, "D", "2015-01-10T12:00:00Z", p, 8.5),
    ])
    assert len(profile_layer_ohc_table(df, (150, 400))) == 2


def test_table_skips_casts_that_do_not_cover_layer() -> None:
    """A cast too shallow for the layer gives no row; counts stay honest."""
    p = np.arange(5.0, 300.0, 10.0)
    table = profile_layer_ohc_table(_levels_frame("1", 1, "A", "2015-01-11T00:00:00Z", p, 8.0), (500, 1000))
    assert len(table) == 0

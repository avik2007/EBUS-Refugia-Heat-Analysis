"""
Tests for ebus_core/baroclinic_modes.py: first-baroclinic-mode phase speed c1, its WKB cross-check, the
negative-N^2 diagnostics and the per-profile c1 table.

WHY: c1 sets the Rossby radius R_d = c1 / |f| that will drive the GP lengthscale. Antigravity's draft
solver was 25% low on unevenly spaced levels (report §5.2 C1), so every number here is pinned against an
exact answer before any real profile is trusted:
    * constant N: c_n = N H / (n pi) exactly, and WKB is exact too;
    * exponential N^2 = N0^2 exp(-z/b): w'' + (N^2/c^2) w = 0 becomes Bessel's equation of order 0 in
      s = (2 b N0 / c) exp(-z / 2b), so c1 is the largest root of J0(s0) Y0(sH) - J0(sH) Y0(s0) = 0.

Every eigen-solve test runs for BOTH solvers ("dense" scipy.linalg.eigh and "sparse" scipy.sparse.linalg.eigsh,
plan Step 2a), and separate tests require the two to agree.

STATUS (2026-10-26): new, written before the module (plan [98b22bd], `.claude/plans/rossby-c1-0-1000-plan.md`,
Steps 1 and 2a). Run from the repo root with
`conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud/test_baroclinic_modes.py`. Offline, no network.
Awaiting the user's manual review (plan Step 2b).
"""
import inspect

import gsw
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.special import j0, y0

from ebus_core.baroclinic_modes import (
    baroclinic_speeds,
    c1_wkb,
    n2_on_uniform_grid,
    negative_n2_diagnostics,
    profile_c1_table,
)

# Test stratification constants (SI units).
N_CONST = 5e-3   # constant buoyancy frequency, 1/s (typical main thermocline value)
H = 1000.0       # column depth, m (the 0-1000 dbar truncation of plan D1 = a)
N0_EXP = 1e-2    # surface buoyancy frequency of the exponential profile, 1/s
B_EXP = 200.0    # e-folding depth of N^2 in the exponential profile, m
SOLVERS = ["dense", "sparse"]  # both eigen solvers in baroclinic_speeds must pass every known-answer test


def _exact_c1_exponential(n0: float, b: float, depth: float) -> float:
    """
    Exact first-mode phase speed for N^2(z) = n0^2 exp(-z / b) with w = 0 at z = 0 and z = depth.

    WHY: an analytic answer for a NON-constant N, so the regridding and the eigen solve are tested on
    structure, not just on a flat profile where any interpolation is trivially right.

    INPUTS: n0 -- surface buoyancy frequency (1/s). b -- e-folding depth of N^2 (m). depth -- column depth (m).
    OUTPUT: c1 in m/s, the LARGEST root c of F(c) = J0(s0) Y0(sH) - J0(sH) Y0(s0), where s0 = 2 b n0 / c
        and sH = s0 exp(-depth / 2b). Larger c means fewer interior zero crossings, so the largest root is mode 1.
    """
    def f(c: float) -> float:
        """Bessel boundary determinant at trial speed c (m/s); zero when c is an eigen-speed."""
        s0 = 2.0 * b * n0 / c
        sh = s0 * np.exp(-depth / (2.0 * b))
        return float(j0(s0) * y0(sh) - j0(sh) * y0(s0))

    cs = np.linspace(0.05, 5.0, 2000)          # bracket scan; mode spacing here is ~0.5 m/s, far coarser than the scan
    vals = np.array([f(c) for c in cs])
    roots = [brentq(f, cs[i], cs[i + 1]) for i in range(len(cs) - 1) if vals[i] * vals[i + 1] < 0]
    return max(roots)


def _argo_like_levels() -> np.ndarray:
    """
    Depth levels (m) spaced like a real Argo profile: 2 m to 200 m, 10 m to 500 m, 50 m to 1000 m.

    WHY: Antigravity's solver broke on exactly this kind of uneven spacing (report §5.2 C1).
    """
    return np.concatenate([np.arange(0.0, 200.0, 2.0), np.arange(200.0, 500.0, 10.0), np.arange(500.0, 1001.0, 50.0)])


# --------------------------------------------------------------------------- eigen solve and WKB, known answers


@pytest.mark.parametrize("solver", SOLVERS)
def test_constant_n_mode1_matches_exact_and_wkb(solver: str) -> None:
    """T1: constant N on a uniform 2 m grid gives c1 = N H / pi (1.592 m/s) from both eigen solve and WKB, within 0.5%."""
    dz = 2.0
    n2_nodes = np.full(int(H / dz) + 1, N_CONST**2)
    exact = N_CONST * H / np.pi
    assert baroclinic_speeds(n2_nodes, dz, solver=solver)[0] == pytest.approx(exact, rel=5e-3)
    assert c1_wkb(n2_nodes, dz) == pytest.approx(exact, rel=5e-3)


@pytest.mark.parametrize("solver", SOLVERS)
def test_constant_n_mode2_is_half_of_mode1(solver: str) -> None:
    """T2: the second returned speed is N H / (2 pi): proves the speeds are ordered and mode 1 is not a spurious root."""
    dz = 2.0
    n2_nodes = np.full(int(H / dz) + 1, N_CONST**2)
    c = baroclinic_speeds(n2_nodes, dz, n_modes=2, solver=solver)
    assert len(c) == 2
    assert c[1] == pytest.approx(N_CONST * H / (2.0 * np.pi), rel=1e-2)


@pytest.mark.parametrize("solver", SOLVERS)
def test_exponential_n2_uniform_grid_matches_bessel_and_wkb_formula(solver: str) -> None:
    """
    T3: exponential N^2 sampled on a uniform 2 m grid.

    Eigen c1 within 0.5% of the exact Bessel root; WKB within 0.5% of its closed form
    (1/pi) * 2 b N0 (1 - exp(-H / 2b)), since N = N0 exp(-z / 2b).
    """
    dz = 2.0
    z = np.arange(0.0, H + dz / 2, dz)
    n2_nodes = N0_EXP**2 * np.exp(-z / B_EXP)
    assert baroclinic_speeds(n2_nodes, dz, solver=solver)[0] == pytest.approx(
        _exact_c1_exponential(N0_EXP, B_EXP, H), rel=5e-3)
    wkb_exact = 2.0 * B_EXP * N0_EXP * (1.0 - np.exp(-H / (2.0 * B_EXP))) / np.pi
    assert c1_wkb(n2_nodes, dz) == pytest.approx(wkb_exact, rel=5e-3)


@pytest.mark.parametrize("solver", SOLVERS)
def test_exponential_n2_from_argo_like_levels_after_regrid(solver: str) -> None:
    """
    T3b: the same exponential N^2 given only at mid-points of uneven Argo-like levels, regridded to 2 m,
    still gives c1 within 1% of the exact Bessel root (guards report bug C1).
    """
    zl = _argo_like_levels()
    z_mid = 0.5 * (zl[:-1] + zl[1:])
    n2_mid = N0_EXP**2 * np.exp(-z_mid / B_EXP)
    z_nodes, n2_nodes = n2_on_uniform_grid(n2_mid, z_mid, H, dz=2.0)
    assert z_nodes[0] == 0.0 and z_nodes[-1] == pytest.approx(H)
    dz = z_nodes[1] - z_nodes[0]
    assert np.allclose(np.diff(z_nodes), dz)  # grid really is uniform
    assert baroclinic_speeds(n2_nodes, dz, solver=solver)[0] == pytest.approx(
        _exact_c1_exponential(N0_EXP, B_EXP, H), rel=1e-2)


def test_n2_on_uniform_grid_keeps_negative_values() -> None:
    """Regridding must NOT clip: a negative N^2 mid-point stays negative on the nodes around it (lesson #11)."""
    z_mid = np.array([5.0, 15.0, 25.0, 35.0])
    n2_mid = np.array([1e-5, -4e-6, 1e-5, 1e-5])
    z_nodes, n2_nodes = n2_on_uniform_grid(n2_mid, z_mid, 40.0, dz=1.0)
    assert n2_nodes[z_nodes == 15.0][0] == pytest.approx(-4e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_negative_band_is_kept_in_eigen_solve(solver: str) -> None:
    """
    T5: a 40 m unstable band (N^2 < 0) near the surface is KEPT. c1 stays finite and is no larger than the
    clipped version (negative N^2 can only lower the Rayleigh quotient); WKB stays finite (skips the band).
    """
    dz = 2.0
    z = np.arange(0.0, H + dz / 2, dz)
    n2_nodes = np.full(len(z), N_CONST**2)
    n2_nodes[(z > 20.0) & (z < 60.0)] = -1e-5
    c_keep = baroclinic_speeds(n2_nodes, dz, solver=solver)[0]
    c_clip = baroclinic_speeds(np.clip(n2_nodes, 0.0, None), dz, solver=solver)[0]
    assert np.isfinite(c_keep) and c_keep <= c_clip
    assert np.isfinite(c1_wkb(n2_nodes, dz))


@pytest.mark.parametrize("depth", [1000.0, 2000.0])
def test_dense_and_sparse_agree_on_indefinite_profile(depth: float) -> None:
    """
    Step 2a: on a realistic-looking indefinite profile (exponential N^2 plus a small deep floor, with a 40 m
    unstable band near the surface), the dense and sparse solvers give the same c1 and c2 to 1e-8 relative,
    at both truncation depths the driver will use (0-1000 m for c1, 0-2000 m for the truncation check).
    """
    dz = 2.0
    z = np.arange(0.0, depth + dz / 2, dz)
    n2_nodes = N0_EXP**2 * np.exp(-z / B_EXP) + 1e-6
    n2_nodes[(z > 20.0) & (z < 60.0)] = -1e-5
    c_dense = baroclinic_speeds(n2_nodes, dz, n_modes=2, solver="dense")
    c_sparse = baroclinic_speeds(n2_nodes, dz, n_modes=2, solver="sparse")
    np.testing.assert_allclose(c_sparse, c_dense, rtol=1e-8)


def test_default_solver_is_sparse() -> None:
    """User decision 2026-10-26: sparse is the default for baroclinic_speeds and profile_c1_table (same answers, ~400x faster)."""
    for fn in (baroclinic_speeds, profile_c1_table):
        assert inspect.signature(fn).parameters["solver"].default == "sparse", fn.__name__


def test_unknown_solver_name_raises() -> None:
    """A misspelled solver name must fail loudly, not fall back silently to one of the two solvers."""
    with pytest.raises(ValueError):
        baroclinic_speeds(np.full(11, N_CONST**2), 2.0, solver="sprase")


# --------------------------------------------------------------------------- negative-N^2 diagnostics


def test_negative_n2_diagnostics_hand_computed() -> None:
    """
    T5b: diagnostics on a hand-built layer profile, H = 1000 m.

    Layers (top-bottom m: N^2): 0-10 +, 10-20 -2e-6, 20-30 +, 30-40 -5e-6, 40-150 -1e-6, 150-1100 -3e-6,
    1100-1200 -9e-6. Only the part above H counts, and the 1100-1200 layer is wholly below H, so:
    n_neg_n2 = 4; neg_thick_m = 10 + 10 + 110 + 850 = 980; neg_thick_top100_m = 10 + 10 + 60 = 80;
    n2_min = -5e-6 (the -9e-6 is below H) at mid-depth z_n2_min = 35 m.
    """
    zl = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 150.0, 1100.0, 1200.0])
    n2 = np.array([1e-5, -2e-6, 3e-5, -5e-6, -1e-6, -3e-6, -9e-6])
    d = negative_n2_diagnostics(n2, zl, H)
    assert d["n_neg_n2"] == 4
    assert d["neg_thick_m"] == pytest.approx(980.0)
    assert d["neg_thick_top100_m"] == pytest.approx(80.0)
    assert d["n2_min"] == pytest.approx(-5e-6)
    assert d["z_n2_min"] == pytest.approx(35.0)


def test_negative_n2_diagnostics_all_stable() -> None:
    """No negative N^2: counts and thicknesses are 0; n2_min and z_n2_min are NaN (nothing to report)."""
    zl = np.array([0.0, 50.0, 500.0, 1000.0])
    d = negative_n2_diagnostics(np.array([1e-5, 1e-5, 1e-6]), zl, H)
    assert d["n_neg_n2"] == 0 and d["neg_thick_m"] == 0.0 and d["neg_thick_top100_m"] == 0.0
    assert np.isnan(d["n2_min"]) and np.isnan(d["z_n2_min"])


# --------------------------------------------------------------------------- per-profile table


def _profile_frame(p: np.ndarray, cycle: int, temp: np.ndarray | None = None) -> pd.DataFrame:
    """
    Synthetic single Argo profile in the profile_pull levels layout (all QC flags '1', lat 35 N, lon -125).

    INPUTS: p -- pressures (dbar). cycle -- cycle_number, used to tell profiles apart. temp -- in-situ
        temperature (degC) at p; default 4 + 11 exp(-p / 300), a stable thermocline (about 15 degC at the
        surface, 4 degC at depth) with constant salinity 34.0, so N^2 > 0 everywhere.
    OUTPUT: levels DataFrame, one row per pressure.
    """
    if temp is None:
        temp = 4.0 + 11.0 * np.exp(-p / 300.0)
    return pd.DataFrame({
        "platform_number": "4900001", "cycle_number": cycle, "direction": "A", "data_mode": "D",
        "time": "2015-06-15T12:00:00Z", "latitude": 35.0, "longitude": -125.0,
        "pres_adjusted": p, "temp_adjusted": temp, "psal_adjusted": 34.0,
        "pres_adjusted_qc": "1", "temp_adjusted_qc": "1", "psal_adjusted_qc": "1",
    })


def test_profile_c1_table_columns_reach_and_rd() -> None:
    """
    T4 + T6: one row per profile with >= 5 levels.

    cycle 1 reaches 1185 dbar -> finite c1, no negatives so c1_eig_clip == c1_eig, Rd_km = c1_eig / |f| / 1000.
    cycle 2 stops at 500 dbar -> c1 columns NaN, reaches_pbot False, diagnostics still filled.
    cycle 3 stops at 995 dbar -> counts as reaching (pbot 1000 - reach_tol 10 = 990).
    cycle 4 has 4 levels -> no row.
    """
    deep = _profile_frame(np.arange(5.0, 1200.0, 20.0), cycle=1)
    short = _profile_frame(np.arange(5.0, 501.0, 20.0), cycle=2)
    near = _profile_frame(np.append(np.arange(5.0, 990.0, 20.0), 995.0), cycle=3)
    tiny = _profile_frame(np.array([5.0, 10.0, 20.0, 30.0]), cycle=4)
    t = profile_c1_table(pd.concat([deep, short, near, tiny], ignore_index=True))

    for col in ["platform_number", "cycle_number", "direction", "time", "data_mode", "lat", "lon", "month",
                "pmax", "reaches_pbot", "c1_eig", "c1_eig_clip", "c1_wkb", "wkb_over_eig", "f", "Rd_km",
                "n_neg_n2", "neg_thick_m", "neg_thick_top100_m", "n2_min", "z_n2_min"]:
        assert col in t.columns, col
    assert sorted(t["cycle_number"].tolist()) == [1, 2, 3]

    r = t.set_index("cycle_number")
    assert bool(r.loc[1, "reaches_pbot"]) and r.loc[1, "c1_eig"] > 0.0
    assert r.loc[1, "c1_eig_clip"] == pytest.approx(r.loc[1, "c1_eig"])
    assert r.loc[1, "n_neg_n2"] == 0
    assert r.loc[1, "Rd_km"] == pytest.approx(r.loc[1, "c1_eig"] / abs(gsw.f(35.0)) / 1000.0)
    assert r.loc[1, "wkb_over_eig"] == pytest.approx(r.loc[1, "c1_wkb"] / r.loc[1, "c1_eig"])
    assert r.loc[1, "month"] == 6 and r.loc[1, "pmax"] == pytest.approx(1185.0)

    assert not bool(r.loc[2, "reaches_pbot"])
    assert np.isnan(r.loc[2, "c1_eig"]) and np.isnan(r.loc[2, "c1_wkb"]) and np.isnan(r.loc[2, "Rd_km"])
    assert r.loc[2, "n_neg_n2"] == 0  # diagnostics computed even when c1 is not

    assert bool(r.loc[3, "reaches_pbot"]) and np.isfinite(r.loc[3, "c1_eig"])


def test_profile_c1_table_temperature_inversion_is_recorded() -> None:
    """
    A warm layer under cooler water (constant salinity) makes N^2 < 0 there: the table records it
    (n_neg_n2 >= 1, neg_thick_m > 0, n2_min < 0 within 90-130 m) and c1_eig <= c1_eig_clip.
    """
    p = np.arange(5.0, 1200.0, 20.0)
    temp = 4.0 + 11.0 * np.exp(-p / 300.0)
    temp[p == 105.0] += 1.0  # 1 degC warm anomaly at 105 dbar -> unstable just above it
    t = profile_c1_table(_profile_frame(p, cycle=1, temp=temp))
    r = t.iloc[0]
    assert r["n_neg_n2"] >= 1 and r["neg_thick_m"] > 0.0
    assert r["n2_min"] < 0.0 and 80.0 <= r["z_n2_min"] <= 130.0
    assert r["c1_eig"] <= r["c1_eig_clip"]


def test_profile_c1_table_sparse_matches_dense() -> None:
    """
    Step 2a: profile_c1_table(solver="sparse") reproduces the dense table on a stable deep profile and on the
    temperature-inversion profile: c1_eig and c1_eig_clip agree to 1e-8 relative; every other column is identical
    (the solver choice must not touch WKB, R_d inputs or the diagnostics).
    """
    p = np.arange(5.0, 1200.0, 20.0)
    temp = 4.0 + 11.0 * np.exp(-p / 300.0)
    temp_inv = temp.copy()
    temp_inv[p == 105.0] += 1.0
    df = pd.concat([_profile_frame(p, cycle=1), _profile_frame(p, cycle=2, temp=temp_inv)], ignore_index=True)
    dense = profile_c1_table(df, solver="dense")
    sparse = profile_c1_table(df, solver="sparse")
    for col in ["c1_eig", "c1_eig_clip"]:
        np.testing.assert_allclose(sparse[col], dense[col], rtol=1e-8)
    same = ["platform_number", "cycle_number", "pmax", "reaches_pbot", "c1_wkb", "f",
            "n_neg_n2", "neg_thick_m", "neg_thick_top100_m", "n2_min", "z_n2_min"]
    pd.testing.assert_frame_equal(sparse[same], dense[same])

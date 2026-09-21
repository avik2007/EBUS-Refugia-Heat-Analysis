"""Tests for the spatial moving-window (locally stationary) GP driver.

Design reference: Kuusela & Stein 2018 (Proc R Soc A 474:20180400). A stationary GP is fit by
maximum likelihood inside a small lat/lon box and time window; each YEAR of data inside the
box is an independent realisation of the same GP, so the log-likelihood is the SUM of the
per-year log-likelihoods with one shared set of parameters.

STATUS / USAGE (verified 2026-09-20): covers the PILOT code only (superseded 2026-09-20 by the Rossby-radius
direction). 8 tests: box selection x3, known-scale recovery, shared-likelihood identity, CV reproducibility,
driver x2. All synthetic data, no network. Last full green run recorded in the logs at plan step S3 (104-test
suite); not re-run this session. They test that the pilot code is correct, not that the pilot's science holds.

These tests are written BEFORE the implementation (plan step S2). The three functions under
test are imported from ebus_core.argoebus_gp_physics:
    select_box_window(df, lat_c, lon_c, half_deg, t_start, t_span)
    fit_shared_local_gp(groups)
    local_box_cv(groups, theta, k_fold_percent, seed)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from ebus_core.argoebus_gp_physics import (
    fit_shared_local_gp,
    local_box_cv,
    select_box_window,
)


# -----------------------------------------------------------------------------
# Helpers that build synthetic data with a KNOWN covariance, so the fit can be
# checked against ground truth (a recovery test), not just for "runs without error".
# -----------------------------------------------------------------------------

def _make_frame(n_years: int = 3, n_per_year: int = 40, seed: int = 0) -> pd.DataFrame:
    # Builds a fake binned-Argo table shaped like the real parquet: columns time_bin (days),
    # lat_bin/lon_bin (degrees), ohc_per_m (target), platform_number, dist_to_coast_km, plus
    # 'year' (which parquet the row came from). Times are days from an arbitrary origin, one
    # origin per year, so the SAME seasonal offset repeats every year (t_rel below).
    rng = np.random.default_rng(seed)
    frames = []
    for yi in range(n_years):
        origin = 5840.0 + 365.0 * yi          # each year's first time bin
        df = pd.DataFrame({
            "time_bin": origin + rng.integers(0, 36, n_per_year) * 10.0,   # 10-day bins
            "lat_bin": 35.0 + rng.uniform(-6, 6, n_per_year),
            "lon_bin": -125.0 + rng.uniform(-6, 6, n_per_year),
            "ohc_per_m": rng.normal(size=n_per_year),
            "platform_number": rng.integers(1000, 1010, n_per_year).astype(str),
            "dist_to_coast_km": rng.uniform(0, 800, n_per_year),
        })
        df["year"] = 2010 + yi
        df["t_rel"] = df["time_bin"] - origin   # days since that year's first bin
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _synthetic_groups(true_ls: tuple[float, float, float] = (300.0, 500.0, 40.0), phi: float = 1.0,
                      noise: float = 0.05, n_years: int = 11, n_per_year: int = 60,
                      seed: int = 1) -> list[tuple[np.ndarray, np.ndarray]]:
    # Draws n_years INDEPENDENT realisations of a zero-mean GP with Matern(nu=0.5) kernel,
    # anisotropic length scales (lat_km, lon_km, t_days) = true_ls, variance phi, plus white
    # noise. Returns a list of (X, y) tuples, one per year, with X columns [lat_km, lon_km, t_days].
    rng = np.random.default_rng(seed)
    kern = phi * Matern(length_scale=list(true_ls), nu=0.5)
    groups = []
    for _ in range(n_years):
        X = np.column_stack([
            rng.uniform(-150, 150, n_per_year),   # lat_km within a ~3 deg box
            rng.uniform(-150, 150, n_per_year),   # lon_km
            rng.uniform(0, 90, n_per_year),       # t_days within a 90 d window
        ])
        K = kern(X) + noise * np.eye(n_per_year)
        y = rng.multivariate_normal(np.zeros(n_per_year), K)
        groups.append((X, y))
    return groups


# -----------------------------------------------------------------------------
# (a) Box selection
# -----------------------------------------------------------------------------

def test_select_box_window_respects_box_and_window() -> None:
    # Every returned row must lie inside +-half_deg of the centre in BOTH lat and lon, and
    # inside [t_start, t_start + t_span) of the per-year relative time.
    df = _make_frame()
    out = select_box_window(df, lat_c=35.0, lon_c=-125.0, half_deg=2.0, t_start=90.0, t_span=90.0)
    assert len(out) > 0
    assert (np.abs(out["lat_bin"] - 35.0) <= 2.0).all()
    assert (np.abs(out["lon_bin"] + 125.0) <= 2.0).all()
    assert ((out["t_rel"] >= 90.0) & (out["t_rel"] < 180.0)).all()


def test_select_box_window_pools_multiple_years() -> None:
    # The same seasonal window must be pulled from EVERY year (replicates), not just one.
    df = _make_frame(n_years=4, n_per_year=200)
    out = select_box_window(df, lat_c=35.0, lon_c=-125.0, half_deg=3.0, t_start=0.0, t_span=180.0)
    assert out["year"].nunique() == 4


def test_select_box_window_excludes_outside() -> None:
    # A box far from all data returns an empty frame, not an error.
    df = _make_frame()
    out = select_box_window(df, lat_c=10.0, lon_c=-60.0, half_deg=1.0, t_start=0.0, t_span=90.0)
    assert len(out) == 0


# -----------------------------------------------------------------------------
# (b) Recovery of known length scales from replicate years
# -----------------------------------------------------------------------------

def test_fit_shared_local_gp_recovers_known_scales() -> None:
    # 11 independent years x 60 points drawn from a GP with scales (300, 500, 40). The fitted
    # scales must be within a factor of 1.6 of truth (ML on ~660 points is not exact; the
    # tolerance is deliberately generous but rules out order-of-magnitude failures).
    groups = _synthetic_groups()
    theta = fit_shared_local_gp(groups)
    for key, truth in (("theta_lat_km", 300.0), ("theta_lon_km", 500.0), ("theta_t_days", 40.0)):
        ratio = theta[key] / truth
        assert 1 / 1.6 < ratio < 1.6, f"{key}: fitted {theta[key]:.1f} vs true {truth}"
    assert 0.5 < theta["phi"] < 2.0
    assert theta["noise"] < 0.5


# -----------------------------------------------------------------------------
# (c) Shared-theta likelihood equals the sum of per-year sklearn likelihoods
# -----------------------------------------------------------------------------

def test_shared_lml_is_sum_of_per_year_lml() -> None:
    # The reported lml must equal sum_i log p(y_i | theta) computed independently through
    # sklearn for each year at the fitted parameters (Kuusela eq 3.3).
    groups = _synthetic_groups(n_years=4, n_per_year=30, seed=3)
    theta = fit_shared_local_gp(groups)
    kern = (ConstantKernel(theta["phi"], "fixed")
            * Matern(length_scale=[theta["theta_lat_km"], theta["theta_lon_km"], theta["theta_t_days"]],
                     length_scale_bounds="fixed", nu=0.5)
            + WhiteKernel(theta["noise"], "fixed"))
    total = 0.0
    for X, y in groups:
        gp = GaussianProcessRegressor(kernel=kern, optimizer=None, alpha=0.0).fit(X, y)
        total += gp.log_marginal_likelihood_value_
    assert theta["lml"] == pytest.approx(total, rel=1e-6, abs=1e-6)


# -----------------------------------------------------------------------------
# (d) Cross-validation is reproducible and returns per-point residuals
# -----------------------------------------------------------------------------

def test_local_box_cv_reproducible_and_returns_residuals() -> None:
    # Same seed -> identical residuals/sigmas. Residuals and sigmas are per held-out point
    # (needed for the kurtosis / QQ heavy-tail diagnostic), so lengths must match and sigma > 0.
    groups = _synthetic_groups(n_years=3, n_per_year=40, seed=5)
    theta = fit_shared_local_gp(groups)
    r1, s1 = local_box_cv(groups, theta, k_fold_percent=10, seed=42)
    r2, s2 = local_box_cv(groups, theta, k_fold_percent=10, seed=42)
    assert len(r1) == len(s1) == sum(len(y) for _, y in groups)
    assert np.allclose(r1, r2) and np.allclose(s1, s2)
    assert (s1 > 0).all()
    # Sanity: a correct model gives standardized residuals with std near 1.
    z = r1 / s1
    assert 0.6 < np.std(z) < 1.5


# -----------------------------------------------------------------------------
# (e) Driver: analyze_local_window_gp on a small synthetic multi-year table
# -----------------------------------------------------------------------------

def _dense_frame(n_years: int = 3, n_per_year: int = 500, seed: int = 11) -> pd.DataFrame:
    # Like _make_frame but dense enough that every 3-degree box has plenty of bins, and with a
    # smooth known field (a lat gradient + seasonal wave + noise) so the fit is well behaved.
    rng = np.random.default_rng(seed)
    frames = []
    for yi in range(n_years):
        origin = 5840.0 + 365.0 * yi
        df = pd.DataFrame({
            "time_bin": origin + rng.integers(0, 36, n_per_year) * 10.0,
            "lat_bin": 35.0 + rng.uniform(-4, 4, n_per_year),
            "lon_bin": -125.0 + rng.uniform(-4, 4, n_per_year),
            "platform_number": rng.integers(1000, 1030, n_per_year).astype(str),
            "dist_to_coast_km": rng.uniform(0, 800, n_per_year),
        })
        df["ohc_per_m"] = (3e7 + 1e6 * np.sin(df["time_bin"] / 60.0)
                           + 5e5 * (df["lat_bin"] - 35.0) + rng.normal(0, 3e5, n_per_year))
        df["year"] = 2010 + yi
        df["t_rel"] = df["time_bin"] - origin
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def test_analyze_local_window_gp_returns_audit_table(tmp_path: Path) -> None:
    # The driver must return one row per fitted box with finite parameters, respect min_bins,
    # and write the audit CSV + per-point residual pickle when save_dir is given.
    from ebus_core.argoebus_gp_physics import analyze_local_window_gp
    df = _dense_frame()
    audit = analyze_local_window_gp(
        region="synthetic", lat_step=0.5, lon_step=0.5, time_step=10.0, depth_range=(150, 400),
        half_deg=2.0, window_days=90, step_days=180, centre_step_deg=4.0,
        min_bins=30, min_years=2, df=df, save_dir=str(tmp_path), run_suffix="_unit",
    )
    assert len(audit) > 0
    for col in ("centre_lat", "centre_lon", "t_start", "n_bins", "n_years", "theta_lat_km",
                "theta_lon_km", "theta_t_days", "phi", "noise", "lml", "rmsre", "std_z",
                "dist_to_coast_km"):
        assert col in audit.columns, col
    assert (audit["n_bins"] >= 30).all()
    assert np.isfinite(audit[["theta_lat_km", "theta_lon_km", "theta_t_days", "lml", "std_z"]]).all().all()
    assert len(list(tmp_path.glob("audit_*_unit.csv"))) == 1
    assert len(list(tmp_path.glob("cv_residuals_*_unit.pkl"))) == 1


def test_analyze_local_window_gp_skips_thin_boxes() -> None:
    # A box below min_bins must be skipped silently (no row), never fit on too little data.
    from ebus_core.argoebus_gp_physics import analyze_local_window_gp
    df = _dense_frame(n_per_year=20)
    audit = analyze_local_window_gp(
        region="synthetic", lat_step=0.5, lon_step=0.5, time_step=10.0, depth_range=(150, 400),
        half_deg=1.0, window_days=45, step_days=180, centre_step_deg=4.0,
        min_bins=10_000, min_years=2, df=df,
    )
    assert len(audit) == 0

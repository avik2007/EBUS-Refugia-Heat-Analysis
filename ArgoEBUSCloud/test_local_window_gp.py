"""Tests for the spatial moving-window (locally stationary) GP driver.

Design reference: Kuusela & Stein 2018 (Proc R Soc A 474:20180400). A stationary GP is fit by
maximum likelihood inside a small lat/lon box and time window; each YEAR of data inside the
box is an independent realisation of the same GP, so the log-likelihood is the SUM of the
per-year log-likelihoods with one shared set of parameters.

These tests are written BEFORE the implementation (plan step S2). The three functions under
test are imported from ebus_core.argoebus_gp_physics:
    select_box_window(df, lat_c, lon_c, half_deg, t_start, t_span)
    fit_shared_local_gp(groups)
    local_box_cv(groups, theta, k_fold_percent, seed)
"""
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

def _make_frame(n_years=3, n_per_year=40, seed=0):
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


def _synthetic_groups(true_ls=(300.0, 500.0, 40.0), phi=1.0, noise=0.05,
                      n_years=11, n_per_year=60, seed=1):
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

def test_select_box_window_respects_box_and_window():
    # Every returned row must lie inside +-half_deg of the centre in BOTH lat and lon, and
    # inside [t_start, t_start + t_span) of the per-year relative time.
    df = _make_frame()
    out = select_box_window(df, lat_c=35.0, lon_c=-125.0, half_deg=2.0, t_start=90.0, t_span=90.0)
    assert len(out) > 0
    assert (np.abs(out["lat_bin"] - 35.0) <= 2.0).all()
    assert (np.abs(out["lon_bin"] + 125.0) <= 2.0).all()
    assert ((out["t_rel"] >= 90.0) & (out["t_rel"] < 180.0)).all()


def test_select_box_window_pools_multiple_years():
    # The same seasonal window must be pulled from EVERY year (replicates), not just one.
    df = _make_frame(n_years=4, n_per_year=200)
    out = select_box_window(df, lat_c=35.0, lon_c=-125.0, half_deg=3.0, t_start=0.0, t_span=180.0)
    assert out["year"].nunique() == 4


def test_select_box_window_excludes_outside():
    # A box far from all data returns an empty frame, not an error.
    df = _make_frame()
    out = select_box_window(df, lat_c=10.0, lon_c=-60.0, half_deg=1.0, t_start=0.0, t_span=90.0)
    assert len(out) == 0


# -----------------------------------------------------------------------------
# (b) Recovery of known length scales from replicate years
# -----------------------------------------------------------------------------

def test_fit_shared_local_gp_recovers_known_scales():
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

def test_shared_lml_is_sum_of_per_year_lml():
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

def test_local_box_cv_reproducible_and_returns_residuals():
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

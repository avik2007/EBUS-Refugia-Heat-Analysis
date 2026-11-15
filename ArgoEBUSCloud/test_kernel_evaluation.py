"""
Tests for ebus_core/kernel_evaluation.py: the kernel, splits, scores and fitting used by the kernel redo.

WHY: the redo (plan .claude/plans/read-the-records-of-resilient-pearl.md, task [d91c4e7]) replaces scores
that were tuned on their own test data. Its own machinery therefore has to be proven on cases with known
answers before any real-data number is trusted: the kernel against a closed form, the splits against their
no-leak promise, the scores against hand arithmetic, and the whole fit against a synthetic field drawn from a
known kernel.

STATUS (2026-11-15): new; run from the repo root with
`conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud/test_kernel_evaluation.py`. Offline, no network.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from ebus_core.argoebus_gp_physics import GibbsKernel, _gibbs_optimizer
from ebus_core.kernel_evaluation import (
    FieldLengthscaleKernel,
    baseline_fold,
    block_splits,
    build_model,
    fit_and_score_fold,
    inverse_f_km,
    kfold_splits,
    lofo_splits,
    multistart_fits,
    old_protocol_score,
    pooled_scores,
    score_sums,
    smoothed_field_excluding,
)


def _random_points(n: int, seed: int = 0) -> np.ndarray:
    """
    Random cast positions and times in the kernel's column layout, with a unit field column.

    INPUTS: n -- number of points. seed -- random seed.
    OUTPUT: array (n, 4): north km and east km in a 1500 km box, time in days over 45 d, field = 1.
    """
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.uniform(0, 1500, n), rng.uniform(0, 1500, n), rng.uniform(0, 45, n), np.ones(n),
    ])


# ---------------------------------------------------------------- kernel

def test_constant_field_equals_squared_exponential_times_time_decay() -> None:
    """Plan Eq. 5: with one length scale everywhere the kernel is exp(-dy^2/2L^2 - dx^2/2(L/a)^2) * exp(-|dt|/Lt)."""
    X = _random_points(30)
    kernel = FieldLengthscaleKernel(alpha=300.0, anisotropy=2.0, time_ls_days=40.0)
    space = RBF(length_scale=[300.0, 150.0])(X[:, :2])
    time = np.exp(-np.abs(X[:, 2][:, None] - X[:, 2][None, :]) / 40.0)
    assert np.allclose(kernel(X), space * time, rtol=1e-12, atol=1e-14)


def test_alpha_multiplies_the_field() -> None:
    """Plan Eq. 6a: length scale = alpha * field, so (alpha=10, field=30) equals (alpha=300, field=1)."""
    X = _random_points(20)
    scaled = X.copy()
    scaled[:, 3] = 30.0
    a = FieldLengthscaleKernel(alpha=300.0, anisotropy=1.5, time_ls_days=20.0)(X)
    b = FieldLengthscaleKernel(alpha=10.0, anisotropy=1.5, time_ls_days=20.0)(scaled)
    assert np.allclose(a, b, rtol=1e-12)


def test_varying_field_is_symmetric_positive_definite_unit_diagonal() -> None:
    """A place-dependent length scale must still give a valid covariance matrix."""
    X = _random_points(60, seed=1)
    X[:, 3] = np.random.default_rng(2).uniform(10.0, 60.0, 60)  # e.g. a Rossby radius between 10 and 60 km
    kernel = FieldLengthscaleKernel(alpha=8.0, anisotropy=1.3, time_ls_days=30.0)
    K = kernel(X)
    assert np.allclose(K, K.T)
    assert np.allclose(np.diag(K), 1.0)
    assert np.allclose(kernel.diag(X), 1.0)
    assert np.linalg.eigvalsh(K).min() > -1e-8


def test_cross_covariance_shape_and_theta_round_trip() -> None:
    """K(X, Y) has shape (n_X, n_Y); theta is log [alpha, anisotropy, time scale] and clones keep bounds."""
    X, Y = _random_points(7), _random_points(5, seed=3)
    kernel = FieldLengthscaleKernel(alpha=200.0, anisotropy=2.0, time_ls_days=50.0, alpha_bounds=(20.0, 3000.0))
    assert kernel(X, Y).shape == (7, 5)
    assert np.allclose(np.exp(kernel.theta), [200.0, 2.0, 50.0])
    clone = kernel.clone_with_theta(np.log([400.0, 1.0, 10.0]))
    assert np.allclose(np.exp(clone.theta), [400.0, 1.0, 10.0])
    assert np.allclose(clone.bounds, kernel.bounds)
    assert kernel.bounds.shape == (3, 2)
    with pytest.raises(NotImplementedError):
        kernel(X, eval_gradient=True)


# ---------------------------------------------------------------- splits

def test_lofo_never_splits_a_float_and_tests_each_cast_once() -> None:
    """Leave-one-float-out: one fold per float, the float's casts all in test, none in train."""
    floats = np.array(["a", "a", "b", "c", "c", "c", "b"])
    splits = lofo_splits(floats)
    assert len(splits) == 3
    tested = np.concatenate([test for _, test in splits])
    assert sorted(tested.tolist()) == list(range(7))
    for train, test in splits:
        assert len(set(floats[train]) & set(floats[test])) == 0
        assert len(set(floats[test])) == 1


def test_kfold_tests_each_cast_once_and_is_reproducible() -> None:
    """Random k-fold covers every cast exactly once and gives the same folds for the same seed."""
    first, second = kfold_splits(23, n_splits=5, seed=7), kfold_splits(23, n_splits=5, seed=7)
    assert len(first) == 5
    assert sorted(np.concatenate([test for _, test in first]).tolist()) == list(range(23))
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(first, second))


def test_block_splits_keep_each_300km_block_on_one_side() -> None:
    """Spatial blocks: no 300 km square contributes casts to both train and test of a fold."""
    rng = np.random.default_rng(0)
    y_km, x_km = rng.uniform(0, 1500, 200), rng.uniform(0, 1500, 200)
    block = np.floor(y_km / 300.0) * 1000 + np.floor(x_km / 300.0)
    splits = block_splits(y_km, x_km, block_km=300.0, n_splits=5)
    assert len(splits) == 5
    assert sorted(np.concatenate([test for _, test in splits]).tolist()) == list(range(200))
    for train, test in splits:
        assert len(set(block[train]) & set(block[test])) == 0


# ---------------------------------------------------------------- covariate fields

def test_smoothed_field_ignores_held_out_casts() -> None:
    """Leak guard: values of casts outside the training set cannot change the field anywhere."""
    rng = np.random.default_rng(0)
    y_km, x_km = rng.uniform(0, 1000, 80), rng.uniform(0, 1000, 80)
    values = rng.uniform(20.0, 40.0, 80)
    train = np.arange(60)
    field, _ = smoothed_field_excluding(y_km, x_km, values, train, radius_km=300.0, min_n=5)
    poisoned = values.copy()
    poisoned[60:] = 1.0e6  # held-out casts given absurd values
    field_poisoned, _ = smoothed_field_excluding(y_km, x_km, poisoned, train, radius_km=300.0, min_n=5)
    assert np.array_equal(field, field_poisoned)
    assert field.shape == (80,)
    assert field.min() >= 20.0 and field.max() <= 40.0


def test_smoothed_field_is_local_median_with_counted_fallback() -> None:
    """Field = median of training values within the radius; too few neighbours falls back to the overall median."""
    y_km = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 2000.0])
    x_km = np.zeros(6)
    values = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 999.0])
    train = np.arange(5)  # the far point is not a training cast
    field, n_fallback = smoothed_field_excluding(y_km, x_km, values, train, radius_km=300.0, min_n=5)
    assert np.allclose(field[:5], 30.0)       # all five neighbours within 300 km: their median
    assert field[5] == pytest.approx(30.0)    # nobody within 300 km: overall training median
    assert n_fallback == 1


def test_smoothed_field_skips_missing_values() -> None:
    """Casts without a value (NaN, e.g. cast too shallow for the wave-speed solve) do not enter the median."""
    y_km, x_km = np.arange(6.0), np.zeros(6)
    values = np.array([10.0, np.nan, 30.0, 50.0, 70.0, 90.0])
    field, _ = smoothed_field_excluding(y_km, x_km, values, np.arange(6), radius_km=300.0, min_n=5)
    assert np.allclose(field, 50.0)


def test_inverse_f_decreases_poleward() -> None:
    """Latitude-only control: (1 m/s)/|f| in km, about 13.7 km at 30N, smaller at 45N."""
    field = inverse_f_km(np.array([30.0, 45.0]))
    assert field[0] == pytest.approx(1.0 / (2 * 7.2921e-5 * 0.5) / 1000.0, rel=1e-6)
    assert field[1] < field[0]


# ---------------------------------------------------------------- scores

def test_score_sums_match_hand_arithmetic() -> None:
    """Every stored sum equals the value worked out by hand on three held-out casts."""
    y = np.array([10.0, 20.0, 40.0])
    mean = np.array([12.0, 20.0, 37.0])
    std = np.array([2.0, 1.0, 1.0])
    sums = score_sums(y, mean, std, train_mean=25.0)
    assert sums["n_test"] == 3
    assert sums["sse"] == pytest.approx(4.0 + 0.0 + 9.0)
    assert sums["sse_base"] == pytest.approx(225.0 + 25.0 + 225.0)
    assert sums["sum_rel2"] == pytest.approx((2 / 10) ** 2 + 0.0 + (3 / 40) ** 2)
    assert sums["sum_z"] == pytest.approx(-1.0 + 0.0 + 3.0)          # z = (truth - prediction) / std
    assert sums["sum_z2"] == pytest.approx(1.0 + 0.0 + 9.0)
    assert sums["n_in68"] == 1                                        # |z| < 1: only the middle cast
    assert sums["n_in95"] == 2                                        # |z| < 1.96: first two
    expected_log = sum(-0.5 * np.log(2 * np.pi * s**2) - (t - m) ** 2 / (2 * s**2) for t, m, s in zip(y, mean, std))
    assert sums["sum_log"] == pytest.approx(expected_log)


def test_pooled_scores_combine_folds_as_one_test_set() -> None:
    """Pooling fold sums gives the same metrics as scoring all held-out casts together."""
    rng = np.random.default_rng(0)
    y, mean, std = rng.normal(50, 5, 40), rng.normal(50, 5, 40), rng.uniform(1, 3, 40)
    folds = pd.DataFrame([
        {**score_sums(y[:15], mean[:15], std[:15], 48.0), "train_sse": 3.0, "n_train": 25},
        {**score_sums(y[15:], mean[15:], std[15:], 48.0), "train_sse": 5.0, "n_train": 15},
    ])
    pooled = pooled_scores(folds)
    z = (y - mean) / std
    assert pooled["rmse"] == pytest.approx(np.sqrt(np.mean((mean - y) ** 2)))
    assert pooled["skill"] == pytest.approx(1 - np.sum((mean - y) ** 2) / np.sum((48.0 - y) ** 2))
    assert pooled["rmsre"] == pytest.approx(np.sqrt(np.mean(((mean - y) / y) ** 2)))
    assert pooled["std_z"] == pytest.approx(np.std(z))
    assert pooled["cover68"] == pytest.approx(np.mean(np.abs(z) < 1.0))
    assert pooled["cover95"] == pytest.approx(np.mean(np.abs(z) < 1.96))
    assert pooled["train_rmse"] == pytest.approx(np.sqrt(8.0 / 40))
    assert pooled["overfit_gap"] == pytest.approx(pooled["rmse"] - pooled["train_rmse"])


# ---------------------------------------------------------------- fitting

def _synthetic_window(n: int = 220, length_km: float = 300.0, noise_sd: float = 0.3, seed: int = 0) -> pd.DataFrame:
    """
    Fake window of casts whose heat content is drawn from a known squared-exponential field plus noise.

    INPUTS: n -- casts. length_km -- true length scale north-south (km); east-west is half of it
        (anisotropy 2). noise_sd -- noise standard deviation relative to unit signal. seed -- random seed.
    OUTPUT: DataFrame in the cast-table layout (lat, lon, time_days, ohc_per_m, dist_to_coast_km,
        platform_number). True time scale 60 d. Heat content = 4e7 + 1e6 * (field + noise) J/m^3.
        20 fake floats, 11 casts each, assigned in order.
    """
    rng = np.random.default_rng(seed)
    lat, lon = rng.uniform(31.0, 47.0, n), rng.uniform(-134.0, -118.0, n)
    days = rng.uniform(6000.0, 6045.0, n)
    y_km = (lat - lat.mean()) * 111.0
    x_km = (lon - lon.mean()) * 111.0 * np.cos(np.radians(lat.mean()))
    X = np.column_stack([y_km, x_km, days, np.ones(n)])
    K = FieldLengthscaleKernel(alpha=length_km, anisotropy=2.0, time_ls_days=60.0)(X)
    signal = rng.multivariate_normal(np.zeros(n), K + 1e-8 * np.eye(n))
    return pd.DataFrame({
        "lat": lat, "lon": lon, "time_days": days,
        "ohc_per_m": 4.0e7 + 1.0e6 * (signal + noise_sd * rng.normal(size=n)),
        "dist_to_coast_km": rng.uniform(10.0, 1200.0, n),
        "platform_number": [str(i % 20) for i in range(n)],
    })


GIBBS_CFG = {
    "l_min_km": 100.0, "l_max_km": 400.0, "d_transition_init_km": 300.0, "d_transition_bounds_km": (50.0, 1500.0),
    "k_steepness_init": 0.01, "k_steepness_bounds": (1.0e-4, 1.0),
}


@pytest.mark.parametrize("model_id, n_columns", [("M1", 2), ("M2", 3), ("S2", 4), ("R1", 4), ("R0", 4), ("G1", 4), ("G2", 4)])
def test_build_model_design_matrix_and_kernel(model_id: str, n_columns: int) -> None:
    """Each ladder model gets the right feature columns and the right kernel family."""
    casts = _synthetic_window(40)
    field = np.full(40, 30.0)
    kernel, X, optimizer = build_model(
        model_id, casts, field=field, window_center=6022.5, window_size_days=45.0,
        gibbs_cfg=GIBBS_CFG, fixed_d0_k=(250.0, 0.01),
    )
    assert X.shape == (40, n_columns)
    spatial = kernel.k1.k2
    if model_id in ("G1", "G2"):
        assert isinstance(spatial, GibbsKernel)
        assert np.abs(X[:, 2]).max() <= 1.0                       # Gibbs path: time scaled to [-1, 1]
        assert np.array_equal(X[:, 3], casts["dist_to_coast_km"].to_numpy())
        assert optimizer is _gibbs_optimizer
    elif model_id in ("S2", "R1", "R0"):
        assert isinstance(spatial, FieldLengthscaleKernel)
        assert optimizer is _gibbs_optimizer
    else:
        assert optimizer == "fmin_l_bfgs_b"                       # sklearn Matern has analytic gradients
    if model_id == "S2":
        assert np.all(X[:, 3] == 1.0)
    if model_id == "R1":
        assert np.all(X[:, 3] == 30.0)
    if model_id == "R0":
        assert np.allclose(X[:, 3], inverse_f_km(casts["lat"].to_numpy()))
    if model_id == "G2":
        # d_0 and steepness pinned: their log-bounds are a sliver around the fixed values.
        assert np.allclose(np.exp(spatial.bounds[:2]).mean(axis=1), [250.0, 0.01], rtol=1e-2)
    # North and east coordinates are km about the window centroid.
    assert abs(X[:, 0].mean()) < 1e-6 and np.ptp(X[:, 0]) > 500.0


def test_build_model_accepts_old_config_bounds() -> None:
    """The bridge test can replay the old configs: narrow time and anisotropy bounds reach the kernels."""
    casts = _synthetic_window(30)
    matern, _, _ = build_model("M2", casts, None, 6022.5, 45.0, GIBBS_CFG, time_bounds_days=(15.0, 45.0))
    assert np.allclose(np.exp(matern.k1.k2.bounds[2]), [15.0, 45.0])
    gibbs, _, _ = build_model("G1", casts, None, 6022.5, 45.0, GIBBS_CFG,
                              time_bounds_days=(15.0, 200.0), aniso_bounds=(1.0, 4.0))
    # GibbsKernel theta order: d_0, steepness, time scale, anisotropy.
    assert np.allclose(np.exp(gibbs.k1.k2.bounds[2]), [15.0, 200.0])
    assert np.allclose(np.exp(gibbs.k1.k2.bounds[3]), [1.0, 4.0])


def test_fit_recovers_known_length_scale_and_honest_error_bars() -> None:
    """On a field drawn from a 300 km kernel, S2 finds about 300 km and its 68% intervals hold about 68%."""
    casts = _synthetic_window()
    kernel, X, optimizer = build_model("S2", casts, None, 6022.5, 45.0, GIBBS_CFG)
    y = casts["ohc_per_m"].to_numpy()
    rows = [fit_and_score_fold(kernel, X, y, train, test, optimizer, n_restarts=1, seed=0)
            for train, test in kfold_splits(len(y), 5, seed=0)]
    alphas = [row["theta"][0] for row in rows]
    assert 180.0 < np.median(alphas) < 500.0
    pooled = pooled_scores(pd.DataFrame(rows))
    assert pooled["skill"] > 0.5                    # far better than the window mean
    assert 0.55 < pooled["cover68"] < 0.81
    assert 0.7 < pooled["std_z"] < 1.3
    assert all(len(row["theta"]) == 4 and len(row["at_bound"]) == 4 for row in rows)  # alpha, anisotropy, time, noise
    assert np.isfinite(rows[0]["lml"])


def test_interpolating_model_shows_larger_overfit_gap() -> None:
    """Parsimony check works: a kernel forced to fit the noise has near-zero training error and a bigger gap."""
    casts = _synthetic_window(noise_sd=1.0, seed=1)
    _, X, optimizer = build_model("S2", casts, None, 6022.5, 45.0, GIBBS_CFG)
    y = casts["ohc_per_m"].to_numpy()
    train, test = kfold_splits(len(y), 5, seed=0)[0]
    honest_kernel, _, _ = build_model("S2", casts, None, 6022.5, 45.0, GIBBS_CFG)
    # Overfitter: short fixed length scale, almost no noise allowed, nothing left to optimise.
    overfit_kernel = (
        ConstantKernel(1.0, "fixed")
        * FieldLengthscaleKernel(alpha=25.0, anisotropy=1.0, time_ls_days=5.0)
        + WhiteKernel(1e-6, "fixed")
    )
    honest = pooled_scores(pd.DataFrame([fit_and_score_fold(honest_kernel, X, y, train, test, optimizer, 1, 0)]))
    overfit = pooled_scores(pd.DataFrame([fit_and_score_fold(overfit_kernel, X, y, train, test, None, 0, 0)]))
    assert overfit["train_rmse"] < 0.05 * honest["train_rmse"]
    assert overfit["overfit_gap"] > honest["overfit_gap"]


def test_scores_use_training_statistics_only() -> None:
    """Changing held-out heat content must not change the predictions (no test data in scaling or fitting)."""
    casts = _synthetic_window(120)
    kernel, X, optimizer = build_model("M2", casts, None, 6022.5, 45.0, GIBBS_CFG)
    y = casts["ohc_per_m"].to_numpy()
    train, test = np.arange(100), np.arange(100, 120)
    shifted = y.copy()
    shifted[test] += 5.0e6
    a = fit_and_score_fold(kernel, X, y, train, test, optimizer, 0, 0)
    b = fit_and_score_fold(kernel, X, shifted, train, test, optimizer, 0, 0)
    assert np.allclose(a["theta"], b["theta"])
    assert a["train_sse"] == pytest.approx(b["train_sse"])
    assert b["sse"] != pytest.approx(a["sse"])


def test_baselines_window_mean_and_plane() -> None:
    """B0 predicts the training mean (skill exactly 0); B1 recovers an exact plane (error about 0)."""
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(-500, 500, 60), rng.uniform(-500, 500, 60), rng.uniform(0, 45, 60)])
    y = 4.0e7 + 100.0 * X[:, 0] - 50.0 * X[:, 1] + 1000.0 * X[:, 2]
    train, test = np.arange(45), np.arange(45, 60)
    mean_row = baseline_fold("B0", X, y, train, test)
    assert mean_row["sse"] == pytest.approx(mean_row["sse_base"])
    plane_row = baseline_fold("B1", X, y, train, test)
    assert plane_row["sse"] < 1e-6 * mean_row["sse"]
    assert plane_row["n_test"] == 15


def test_old_protocol_tunes_noise_on_test_data() -> None:
    """Replay of the old scoring: one random 10% split, noise rescaled until Std-Z on those casts is 0.9-1.1."""
    casts = _synthetic_window(150)
    kernel, X, optimizer = build_model("M2", casts, None, 6022.5, 45.0, GIBBS_CFG)
    result = old_protocol_score(kernel, X, casts["ohc_per_m"].to_numpy(), optimizer, n_restarts=0)
    assert result["n_test"] == 15
    assert 0.0 <= result["steps_used"] <= 3
    assert result["rmsre"] > 0.0
    # Either the loop reached the target band, or it used all three steps trying.
    assert 0.9 <= result["std_z"] <= 1.1 or result["steps_used"] == 3


def test_multistart_reports_every_start() -> None:
    """Multi-start: one row per start with its final log likelihood and parameters; first start is the default."""
    casts = _synthetic_window(100)
    kernel, X, _ = build_model("G1", casts, None, 6022.5, 45.0, GIBBS_CFG)
    table = multistart_fits(kernel, X, casts["ohc_per_m"].to_numpy(), n_starts=3, seed=0)
    assert len(table) == 3
    assert list(table["start"]) == [0, 1, 2]
    assert np.isfinite(table["lml"]).all()
    assert len(table["theta"].iloc[0]) == 5  # d_0, steepness, time scale, anisotropy, noise

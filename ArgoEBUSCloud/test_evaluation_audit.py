"""
Tests for the evaluation audit: the three helpers added to ebus_core/kernel_evaluation.py and the two pure
functions of the driver 13_ae_evaluation_audit.py.

WHY: the audit (plan .claude/plans/evaluation-audit-measurements-plan.md, task [7d2b94e]) judges the kernel
redo's scoring, so its own pieces must first be right on cases with known answers.

STATUS (2026-12-25): new; run from the repo root with
`uv run python -m pytest ArgoEBUSCloud/test_evaluation_audit.py`. Offline, no network, no AEResults needed.
"""
import importlib.util
import os
from types import ModuleType

import numpy as np
import pytest
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from ebus_core.kernel_evaluation import (
    drop_test_floats,
    fit_and_score_fold,
    lofo_splits,
    predict_fold,
    score_sums,
    shared_float_fraction,
)


def _driver() -> ModuleType:
    """Load 13_ae_evaluation_audit.py by path (its name starts with a digit) and return the module."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "13_ae_evaluation_audit.py")
    spec = importlib.util.spec_from_file_location("evaluation_audit_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Six casts from three floats. Holding out casts 2 and 3 cuts float "b" in two (cast 4 stays in training).
FLOATS = np.array(["a", "a", "b", "c", "b", "a"])
TRAIN, TEST = np.array([0, 1, 4, 5]), np.array([2, 3])


def test_shared_float_fraction_counts_held_out_casts_with_a_float_in_training() -> None:
    """Of the two held-out casts, only the one from float b has a sibling in training: 1/2."""
    assert shared_float_fraction(FLOATS, TRAIN, TEST) == 0.5


def test_shared_float_fraction_is_zero_for_whole_float_folds() -> None:
    """Leave-one-float-out never shares a float between the two sides."""
    assert all(shared_float_fraction(FLOATS, train, test) == 0.0 for train, test in lofo_splits(FLOATS))


def test_drop_test_floats_removes_only_siblings_of_held_out_casts() -> None:
    """Float b's remaining cast leaves the training set; float a's casts all stay, in order."""
    assert drop_test_floats(FLOATS, TRAIN, TEST).tolist() == [0, 1, 5]


def test_predict_fold_matches_fit_and_score_fold() -> None:
    """Sums rebuilt from the per-cast rows equal fit_and_score_fold's, so both describe the same fit."""
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1000, (60, 2))                                            # km
    y = 1e9 + 1e7 * np.sin(X[:, 0] / 200.0) + 1e6 * rng.standard_normal(60)      # J/m^3
    kernel = ConstantKernel(1.0, "fixed") * Matern([300.0, 300.0], (20.0, 3000.0), nu=0.5) + WhiteKernel(0.1)
    train, test = np.arange(45), np.arange(45, 60)
    rows = predict_fold(kernel, X, y, train, test, "fmin_l_bfgs_b", n_restarts=1, seed=0)
    summed = fit_and_score_fold(kernel, X, y, train, test, "fmin_l_bfgs_b", n_restarts=1, seed=0)
    assert rows["cast_index"].tolist() == test.tolist()
    rebuilt = score_sums(rows["truth"].to_numpy(), rows["mean"].to_numpy(), rows["std"].to_numpy(), y[train].mean())
    for name, value in rebuilt.items():
        assert value == pytest.approx(summed[name], rel=1e-9), name


def test_sigma_multiplier_recovers_a_known_underestimate() -> None:
    """Errors 1.3 times larger than the claimed standard deviation need a multiplier of 1.3."""
    z = 1.3 * np.random.default_rng(0).standard_normal(40_000)
    assert _driver().sigma_multiplier(z) == pytest.approx(1.3, abs=0.02)


def test_separate_halves_share_no_day() -> None:
    """No early window overlaps any late window, and both groups are used."""
    starts = np.arange(0.0, 340.0, 10.0)   # the redo's layout: 34 windows, 10 d apart
    early, late = _driver().separate_halves(starts, window_days=45.0)
    assert early.any() and late.any() and not (early & late).any()
    assert starts[early].max() + 45.0 <= starts[late].min()

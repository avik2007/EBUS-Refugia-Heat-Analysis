"""
Building blocks of the kernel redo: one extra kernel, the model ladder, no-leak splits, scores and fitting.

WHY THIS FILE EXISTS: earlier Matern-vs-Gibbs scores came from one random 10% of binned cells per window with
the noise tuned on those same cells (argoebus_gp_physics.py:1586, :1690-1723), and the two kernels differed
in three ways at once. The user ordered a full redo (2026-11-15). This module holds the side-effect-free
pieces; the driver 11_ae_kernel_redo.py loops them over windows, layers and folds.
Plan with all equations: .claude/plans/read-the-records-of-resilient-pearl.md, task [d91c4e7].

STATUS (2026-11-15): new, tested by test_kernel_evaluation.py. Used only by 11_ae_kernel_redo.py. Not part
of the production pipeline; analyze_rolling_correlations is unchanged.
2026-12-25: shared_float_fraction, drop_test_floats and predict_fold added for 13_ae_evaluation_audit.py
[7d2b94e], tested by test_evaluation_audit.py.

METHOD
    Samples are single Argo casts (ebus_core.profile_ohc), never bins. Coordinates are km about the window
    centroid and days. In every fold the target is standardised with TRAINING statistics only, and noise and
    kernel parameters are fitted on training casts only by marginal likelihood. Nothing is tuned on test casts
    (old_protocol_score is the one deliberate exception: it replays the old scoring to measure its optimism).

MODEL LADDER (plan section "Equations"; amplitude fixed at 1 on the standardised target, as in the pipeline)
    B0  window mean                                             0 parameters
    B1  plane in north km, east km, days                        3
    M1  Matern 0.5 in space only (north scale, east scale)      3 with noise
    M2  Matern 0.5, north, east and time scales (Eq. 2)         4   the current "Matern"
    S2  squared-exponential in space x exponential in time      4   Eq. 3 = Gibbs with no coast dependence (Eq. 5)
    G1  Gibbs: 100-400 km S-curve of coast distance (Eq. 4)     5 (+2 hand-set)
    G2  G1 with d_0 and steepness held fixed                    3
    R1  length scale = alpha x smoothed Rossby radius (Eq. 6)   4
    R0  length scale = alpha x (1 m/s)/|f|, latitude only       4

DEVIATIONS FROM THE PLAN TEXT (logged in AE_claude_recentactions.md)
    - M1 is "Matern without the time dimension", not "one spatial scale": sklearn's Matern cannot tie two
      of its length scales, and whether the time dimension earns its parameter is the sharper question
      (the time scale sat on its bound in 34 of 34 old windows).
    - S2 and the plan's G0 are one model here. sklearn kernels cannot act on a subset of columns, so the
      space x time product needs the custom kernel either way.
    - Spatial blocks are grouped into 5 folds instead of holding out every block alone (fewer refits).
    - All models share wide bounds (below) so that no model is handicapped by its bounds; the old
      per-config bounds had the time scale and anisotropy sitting on them.

CAVEATS: finite-difference optimiser for the custom kernels (as the pipeline's Gibbs path); multistart_fits
exists to measure whether that optimiser finds the best likelihood.
"""
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Hyperparameter, Kernel, Matern, WhiteKernel
from sklearn.model_selection import GroupKFold, KFold, train_test_split

from ebus_core.argoebus_gp_physics import GibbsKernel, _gibbs_optimizer, _lonlat_to_local_km

# Shared optimiser bounds. Wide on purpose: a fit that ends on one of these is reported as "at bound".
SPACE_BOUNDS_KM: tuple[float, float] = (20.0, 3000.0)   # length scales; the domain is about 2000 km across
TIME_BOUNDS_DAYS: tuple[float, float] = (2.0, 1000.0)   # time scale; windows are 45 d, so large values mean "flat"
ANISO_BOUNDS: tuple[float, float] = (0.25, 4.0)         # north/east length-scale ratio, both directions allowed
NOISE_BOUNDS: tuple[float, float] = (1e-5, 10.0)        # noise variance on the standardised target (pipeline's)
OMEGA: float = 7.2921e-5                                # Earth's rotation rate, rad/s

# Parameter names per model, in the order of the fitted kernel's theta (noise last). The driver uses these
# as CSV column names.
PARAM_NAMES: dict[str, list[str]] = {
    "B0": [], "B1": [],
    "M1": ["l_lat_km", "l_lon_km", "noise"],
    "M2": ["l_lat_km", "l_lon_km", "time_ls_days", "noise"],
    "S2": ["alpha", "anisotropy", "time_ls_days", "noise"],
    "R1": ["alpha", "anisotropy", "time_ls_days", "noise"],
    "R0": ["alpha", "anisotropy", "time_ls_days", "noise"],
    "G1": ["d0_km", "k_steepness", "time_ls_days", "anisotropy", "noise"],
    "G2": ["d0_km", "k_steepness", "time_ls_days", "anisotropy", "noise"],
}


class FieldLengthscaleKernel(Kernel):
    """
    Squared-exponential kernel whose length scale is alpha times a field value given with each point.

    WHY: one class covers three ladder models that differ only in the field (plan Eqs. 5-6):
        field = 1 everywhere          -> plain squared-exponential, "Gibbs without coast dependence" (S2)
        field = smoothed Rossby radius -> the Rossby kernel (R1)
        field = (1 m/s)/|f|            -> latitude-only control (R0)
    The spatial formula is the Gibbs / Paciorek-Schervish form of GibbsKernel.__call__
    (argoebus_gp_physics.py:304-321); only the source of the per-point length scale differs.

    FORMULA: L_lat(x) = alpha * field(x), L_lon(x) = L_lat(x) / anisotropy,
        k = prod_d sqrt(2 L_d(x) L_d(x') / (L_d(x)^2 + L_d(x')^2))
            * exp(-sum_d delta_d^2 / (L_d(x)^2 + L_d(x')^2)) * exp(-|dt| / time_ls_days)

    INPUT X columns: [north km, east km, time in days, field]. The field column is read, never differenced.

    PARAMETERS (all fitted, log-space theta = [alpha, anisotropy, time_ls_days]):
        alpha -- multiplier on the field. With field = 1 it IS the north-south length scale in km; with a
            field in km it is dimensionless.
        anisotropy -- north-south over east-west length scale (above 1 = longer along the coast direction).
        time_ls_days -- e-folding time of the correlation (days).
        *_bounds -- (lower, upper) optimiser bounds in the same units.
    The live values are the constructor arguments themselves, so sklearn's clone() keeps a fitted state.
    """

    def __init__(
        self,
        alpha: float = 300.0,
        anisotropy: float = 1.0,
        time_ls_days: float = 30.0,
        alpha_bounds: tuple[float, float] = SPACE_BOUNDS_KM,
        anisotropy_bounds: tuple[float, float] = ANISO_BOUNDS,
        time_ls_bounds_days: tuple[float, float] = TIME_BOUNDS_DAYS,
    ) -> None:
        """Store parameters and bounds verbatim (sklearn's get_params/clone contract)."""
        self.alpha = alpha
        self.anisotropy = anisotropy
        self.time_ls_days = time_ls_days
        self.alpha_bounds = alpha_bounds
        self.anisotropy_bounds = anisotropy_bounds
        self.time_ls_bounds_days = time_ls_bounds_days

    @property
    def theta(self) -> np.ndarray:
        """Log of [alpha, anisotropy, time_ls_days]: the vector the optimiser moves."""
        return np.log(np.array([self.alpha, self.anisotropy, self.time_ls_days], dtype=float))

    @theta.setter
    def theta(self, theta: np.ndarray) -> None:
        """Take a new log-space vector from the optimiser and store the linear values."""
        values = np.exp(theta)
        self.alpha, self.anisotropy, self.time_ls_days = float(values[0]), float(values[1]), float(values[2])

    @property
    def bounds(self) -> np.ndarray:
        """Log-space (lower, upper) rows in theta order, shape (3, 2)."""
        return np.log(np.array([self.alpha_bounds, self.anisotropy_bounds, self.time_ls_bounds_days], dtype=float))

    @property
    def n_dims(self) -> int:
        """Number of fitted parameters (3)."""
        return 3

    @property
    def hyperparameters(self) -> list[Hyperparameter]:
        """sklearn introspection: one entry per theta element, same order."""
        return [
            Hyperparameter("alpha", "numeric", self.alpha_bounds),
            Hyperparameter("anisotropy", "numeric", self.anisotropy_bounds),
            Hyperparameter("time_ls_days", "numeric", self.time_ls_bounds_days),
        ]

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Constructor arguments with their current values (deep is accepted for sklearn, unused)."""
        return {
            "alpha": self.alpha, "anisotropy": self.anisotropy, "time_ls_days": self.time_ls_days,
            "alpha_bounds": self.alpha_bounds, "anisotropy_bounds": self.anisotropy_bounds,
            "time_ls_bounds_days": self.time_ls_bounds_days,
        }

    def clone_with_theta(self, theta: np.ndarray) -> "FieldLengthscaleKernel":
        """New kernel with the same bounds and the given log-space parameters."""
        cloned = FieldLengthscaleKernel(**self.get_params())
        cloned.theta = theta
        return cloned

    def __call__(self, X: np.ndarray, Y: np.ndarray | None = None, eval_gradient: bool = False) -> np.ndarray:
        """
        Covariance between two sets of points.

        INPUTS: X, Y -- arrays (n, 4) with columns [north km, east km, days, field]; Y defaults to X.
            eval_gradient -- must be False; no analytic gradient exists, fit with _gibbs_optimizer.
        OUTPUT: array (n_X, n_Y) of correlations in [0, 1]; 1 on the diagonal of K(X, X).
        """
        if eval_gradient:
            raise NotImplementedError("No analytic gradient; use optimizer=_gibbs_optimizer.")
        if Y is None:
            Y = X
        # Per-point length scales, shape (n, 2): [north-south, east-west].
        l_lat_x, l_lat_y = self.alpha * X[:, 3], self.alpha * Y[:, 3]
        L_x = np.column_stack([l_lat_x, l_lat_x / self.anisotropy])[:, np.newaxis, :]   # (n_X, 1, 2)
        L_y = np.column_stack([l_lat_y, l_lat_y / self.anisotropy])[np.newaxis, :, :]   # (1, n_Y, 2)
        l2_sum = L_x**2 + L_y**2                                                          # (n_X, n_Y, 2)
        # Square-root factor keeps the matrix a valid covariance when the two length scales differ;
        # it equals 1 when they are equal.
        prefactor = np.prod(np.sqrt(2.0 * L_x * L_y / l2_sum), axis=2)
        delta = X[:, np.newaxis, :2] - Y[np.newaxis, :, :2]                               # separations, km
        k_space = prefactor * np.exp(-np.sum(delta**2 / l2_sum, axis=2))
        dt_days = np.abs(X[:, 2][:, np.newaxis] - Y[:, 2][np.newaxis, :])
        return k_space * np.exp(-dt_days / self.time_ls_days)

    def diag(self, X: np.ndarray) -> np.ndarray:
        """Variance of each point with itself: exactly 1 (amplitude lives in the outer ConstantKernel)."""
        return np.ones(X.shape[0])

    def is_stationary(self) -> bool:
        """False: the length scale can change from place to place."""
        return False

    def __repr__(self) -> str:
        """Short text form with the current parameter values."""
        return (f"FieldLengthscaleKernel(alpha={self.alpha:.3g}, anisotropy={self.anisotropy:.3g}, "
                f"time_ls_days={self.time_ls_days:.3g})")


# ------------------------------------------------------------------ splits

def lofo_splits(floats: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Leave-one-float-out folds.

    WHY: a float drifts slowly, so its casts sit close together in space and time. Holding out single casts
    lets the model read the answer off the same float's neighbours; holding out the whole float does not.

    INPUTS: floats -- float ID of each cast (any hashable), length n.
    OUTPUT: one (train_idx, test_idx) pair per float; test = all casts of that float.
    """
    index = np.arange(len(floats))
    return [(index[floats != f], index[floats == f]) for f in pd.unique(floats)]


def kfold_splits(n: int, n_splits: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Random k-fold over casts (the optimistic scheme, kept to show how much it flatters).

    INPUTS: n -- number of casts. n_splits -- folds. seed -- shuffle seed.
    OUTPUT: list of (train_idx, test_idx); every cast is tested exactly once.
    """
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n)))


def block_splits(
    y_km: np.ndarray, x_km: np.ndarray, block_km: float = 300.0, n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Spatial-block folds: whole squares of ocean are held out together.

    WHY: the maps fill gaps between floats. Holding out a square of side block_km tests exactly that:
    prediction where no cast is nearby.

    INPUTS: y_km, x_km -- north and east coordinates of each cast (km). block_km -- side of a block (km).
        n_splits -- folds the blocks are dealt into (fewer if there are fewer blocks).
    OUTPUT: list of (train_idx, test_idx); no block has casts on both sides of a fold.
    """
    # One integer label per square; the factor only has to keep (row, column) pairs distinct.
    block = np.floor(y_km / block_km).astype(int) * 100000 + np.floor(x_km / block_km).astype(int)
    n_splits = min(n_splits, len(np.unique(block)))
    return list(GroupKFold(n_splits=n_splits).split(np.arange(len(block)), groups=block))


def shared_float_fraction(floats: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> float:
    """
    Share of held-out casts whose own float also has casts in the training set.

    WHY: block_splits holds out squares of ocean, not floats. A float that crosses the edge of a square puts
    near-copies of a held-out cast into training. This measures how often that happens.

    INPUTS: floats -- float ID of each cast. train_idx, test_idx -- the fold.
    OUTPUT: fraction between 0 (no float on both sides) and 1 (every held-out cast has a sibling in training).
    """
    return float(np.mean(np.isin(floats[test_idx], floats[train_idx])))


def drop_test_floats(floats: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> np.ndarray:
    """
    Training casts that remain once every float with a held-out cast is removed.

    WHY: turns a block fold into one that holds out the square AND the floats that visited it.

    INPUTS: floats -- float ID of each cast. train_idx, test_idx -- the fold.
    OUTPUT: the kept part of train_idx, in its original order.
    """
    return train_idx[~np.isin(floats[train_idx], floats[test_idx])]


# ------------------------------------------------------------------ covariate fields

def smoothed_field_excluding(
    y_km: np.ndarray, x_km: np.ndarray, values: np.ndarray, train_idx: np.ndarray,
    radius_km: float = 300.0, min_n: int = 5,
) -> tuple[np.ndarray, int]:
    """
    Smooth a per-cast quantity into a field at every cast position, using training casts only.

    WHY: the Rossby radius of one cast is noisy, and the plan (user's sketch, step 5) says to smooth it
    before it enters a kernel. Building the field without the held-out casts keeps their own stratification
    from informing the kernel that predicts them.

    INPUTS: y_km, x_km -- cast coordinates (km). values -- quantity per cast (e.g. Rossby radius, km); NaN
        where a cast has none. train_idx -- casts allowed to contribute. radius_km -- neighbourhood (km).
        min_n -- fewest contributing casts for a local median.
    OUTPUT: (field, n_fallback). field -- median of contributing casts within radius_km of each cast, for all
        casts (train and test), in the units of `values`. Where fewer than min_n contribute, the median over
        all contributing casts is used; n_fallback counts those positions.
    """
    usable = train_idx[np.isfinite(values[train_idx])]
    overall = float(np.median(values[usable]))
    distance = np.hypot(y_km[:, np.newaxis] - y_km[usable][np.newaxis, :],
                        x_km[:, np.newaxis] - x_km[usable][np.newaxis, :])      # (n, n_usable), km
    field = np.empty(len(y_km))
    n_fallback = 0
    for i in range(len(y_km)):
        near = values[usable][distance[i] <= radius_km]
        if len(near) >= min_n:
            field[i] = np.median(near)
        else:
            field[i] = overall
            n_fallback += 1
    return field, n_fallback


def inverse_f_km(lat: np.ndarray) -> np.ndarray:
    """
    Latitude-only stand-in for the Rossby radius: (1 m/s) / |f|, in km.

    WHY: Rossby radius = c1 / |f|. If c1 were the same everywhere, the radius would vary with latitude alone.
    The R0 model uses this field; the Rossby kernel must beat it to show that stratification matters.

    INPUTS: lat -- latitude (deg).
    OUTPUT: 1 / (2 * Omega * sin|lat|) / 1000, km (about 13.7 km at 30N, 9.7 km at 45N). The 1 m/s is
        arbitrary: the fitted alpha absorbs it.
    """
    return 1.0 / (2.0 * OMEGA * np.sin(np.radians(np.abs(lat)))) / 1000.0


# ------------------------------------------------------------------ models

def build_model(
    model_id: str,
    casts: pd.DataFrame,
    field: np.ndarray | None,
    window_center: float,
    window_size_days: float,
    gibbs_cfg: dict[str, Any],
    fixed_d0_k: tuple[float, float] | None = None,
    time_bounds_days: tuple[float, float] = TIME_BOUNDS_DAYS,
    aniso_bounds: tuple[float, float] = ANISO_BOUNDS,
) -> tuple[Kernel, np.ndarray, Callable[..., Any] | str]:
    """
    Kernel, feature matrix and optimiser for one Gaussian-process model of the ladder.

    WHY: keeps every model's inputs and starting values in one place, so folds and windows treat them alike.

    INPUTS: model_id -- "M1", "M2", "S2", "G1", "G2", "R1" or "R0" (module docstring).
        casts -- the window's cast table: lat, lon (deg), time_days (days since 1999-01-01),
            dist_to_coast_km (km).
        field -- per-cast length-scale field for R1 (smoothed Rossby radius, km); ignored otherwise.
        window_center -- middle of the window (days since 1999-01-01); time is measured from it.
        window_size_days -- window width (days); GibbsKernel needs it to turn scaled time back into days.
        gibbs_cfg -- the config's kernel_gibbs values: l_min_km, l_max_km, d_transition_init_km,
            d_transition_bounds_km, k_steepness_init, k_steepness_bounds.
        fixed_d0_k -- (d_0 in km, steepness in 1/km) held fixed in G2.
        time_bounds_days, aniso_bounds -- optimiser bounds on the time scale (days) and on the
            north/east length-scale ratio. Defaults are the redo's wide bounds; the bridge test passes the
            old configs' narrow ones (Matern time 15-45 d; Gibbs time 15-200 d, ratio 1-4) to replay them.
    OUTPUT: (kernel, X, optimizer). kernel = 1 * spatial kernel + white noise, unfitted. X = features:
        M1 [north km, east km]; M2 [north, east, days from centre]; S2/R1/R0 [north, east, days, field];
        G1/G2 [north, east, time scaled to -1..1, coast distance km] (GibbsKernel's layout).
        optimizer = sklearn's default for Matern (analytic gradients), _gibbs_optimizer for the custom kernels.
    """
    lat, lon = casts["lat"].to_numpy(), casts["lon"].to_numpy()
    # Local flat-earth km about the window centroid; a shift of origin, so it cannot leak anything.
    y_km, x_km = _lonlat_to_local_km(lat, lon, lat.mean(), lon.mean())
    days = casts["time_days"].to_numpy() - window_center
    noise = WhiteKernel(noise_level=0.1, noise_level_bounds=NOISE_BOUNDS)
    amplitude = ConstantKernel(1.0, constant_value_bounds="fixed")

    if model_id == "M1":
        spatial = Matern(length_scale=[300.0, 300.0], length_scale_bounds=[SPACE_BOUNDS_KM] * 2, nu=0.5)
        return amplitude * spatial + noise, np.column_stack([y_km, x_km]), "fmin_l_bfgs_b"
    if model_id == "M2":
        spatial = Matern(length_scale=[300.0, 300.0, 30.0],
                         length_scale_bounds=[SPACE_BOUNDS_KM, SPACE_BOUNDS_KM, time_bounds_days], nu=0.5)
        return amplitude * spatial + noise, np.column_stack([y_km, x_km, days]), "fmin_l_bfgs_b"
    if model_id in ("S2", "R1", "R0"):
        if model_id == "S2":
            column, start, bounds = np.ones(len(casts)), 300.0, SPACE_BOUNDS_KM
        elif model_id == "R1":
            # Rossby radius is tens of km, so alpha of 0.5-150 spans length scales of roughly 15-4500 km.
            column, start, bounds = np.asarray(field, dtype=float), 10.0, (0.5, 150.0)
        else:
            # (1 m/s)/|f| is about 10-14 km here, so alpha of 1.5-300 spans roughly 15-4000 km.
            column, start, bounds = inverse_f_km(lat), 25.0, (1.5, 300.0)
        spatial = FieldLengthscaleKernel(alpha=start, anisotropy=1.0, time_ls_days=30.0, alpha_bounds=bounds,
                                         anisotropy_bounds=aniso_bounds, time_ls_bounds_days=time_bounds_days)
        return amplitude * spatial + noise, np.column_stack([y_km, x_km, days, column]), _gibbs_optimizer
    if model_id in ("G1", "G2"):
        kwargs = dict(gibbs_cfg)
        if model_id == "G2":
            d0, steep = fixed_d0_k
            # GibbsKernel has no "fixed" switch; a 0.1% sliver of bounds pins the two parameters.
            kwargs.update(d_transition_init_km=d0, d_transition_bounds_km=(d0 * 0.999, d0 * 1.001),
                          k_steepness_init=steep, k_steepness_bounds=(steep * 0.999, steep * 1.001))
        spatial = GibbsKernel(
            **kwargs, anisotropy_lat_lon_ratio=2.0, anisotropy_lat_lon_ratio_bounds=aniso_bounds,
            time_ls_init_days=30.0, time_ls_bounds_days=time_bounds_days,
            window_size_days=window_size_days, mode="3D",
        )
        scaled_time = days / (window_size_days / 2.0)   # GibbsKernel converts this back to days itself
        X = np.column_stack([y_km, x_km, scaled_time, casts["dist_to_coast_km"].to_numpy()])
        return amplitude * spatial + noise, X, _gibbs_optimizer
    raise ValueError(f"Unknown model_id {model_id!r}")


# ------------------------------------------------------------------ scores

def score_sums(y_true: np.ndarray, mean: np.ndarray, std: np.ndarray, train_mean: float) -> dict[str, float]:
    """
    Additive pieces of every score for one set of held-out casts (plan Eqs. 7-12).

    WHY: leave-one-float-out folds can hold a handful of casts, too few for a spread or a coverage fraction.
    Storing sums lets pooled_scores treat all folds of a window as one test set.

    INPUTS: y_true -- held-out heat content (J/m^3). mean -- predictions (J/m^3). std -- predicted standard
        deviation including noise (J/m^3). train_mean -- mean of the training casts (J/m^3), the "window
        mean" reference of the skill score.
    OUTPUT: dict of n_test, sse (squared error), sse_base (squared error of train_mean), sum_rel2 (squared
        relative error, for RMSRE), sum_z and sum_z2 (z = (truth - prediction)/std), n_in68 and n_in95
        (casts with |z| < 1 and < 1.96), sum_log (log predictive density, natural log, per J/m^3).
    """
    error = mean - y_true
    z = (y_true - mean) / std
    return {
        "n_test": int(len(y_true)),
        "sse": float(np.sum(error**2)),
        "sse_base": float(np.sum((train_mean - y_true) ** 2)),
        "sum_rel2": float(np.sum((error / y_true) ** 2)),
        "sum_z": float(np.sum(z)),
        "sum_z2": float(np.sum(z**2)),
        "n_in68": int(np.sum(np.abs(z) < 1.0)),
        "n_in95": int(np.sum(np.abs(z) < 1.96)),
        "sum_log": float(np.sum(-0.5 * np.log(2.0 * np.pi * std**2) - error**2 / (2.0 * std**2))),
    }


def pooled_scores(folds: pd.DataFrame) -> pd.Series:
    """
    Scores of one model on one window, pooling all folds of a scheme into one test set.

    INPUTS: folds -- one row per fold with the score_sums columns plus train_sse (squared training error,
        (J/m^3)^2) and n_train.
    OUTPUT: Series: n (held-out casts), rmse (J/m^3), skill (1 = perfect, 0 = window mean), rmsre (old
        metric), mean_z, std_z (ideal 1), cover68 and cover95 (ideal 0.68, 0.95), log_score (mean log
        predictive density, higher is better), train_rmse (J/m^3), overfit_gap (rmse - train_rmse, J/m^3).
    """
    total = folds[["n_test", "sse", "sse_base", "sum_rel2", "sum_z", "sum_z2", "n_in68", "n_in95", "sum_log",
                   "train_sse", "n_train"]].sum()
    n = total["n_test"]
    rmse = np.sqrt(total["sse"] / n)
    train_rmse = np.sqrt(total["train_sse"] / total["n_train"])
    mean_z = total["sum_z"] / n
    return pd.Series({
        "n": n, "rmse": rmse, "skill": 1.0 - total["sse"] / total["sse_base"],
        "rmsre": np.sqrt(total["sum_rel2"] / n), "mean_z": mean_z,
        "std_z": np.sqrt(max(total["sum_z2"] / n - mean_z**2, 0.0)),
        "cover68": total["n_in68"] / n, "cover95": total["n_in95"] / n, "log_score": total["sum_log"] / n,
        "train_rmse": train_rmse, "overfit_gap": rmse - train_rmse,
    })


# ------------------------------------------------------------------ fitting

def fit_and_score_fold(
    kernel: Kernel, X: np.ndarray, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray,
    optimizer: Callable[..., Any] | str | None, n_restarts: int = 3, seed: int = 0,
) -> dict[str, Any]:
    """
    Fit one Gaussian process on the training casts and score it on the held-out casts.

    WHY: the single place where the "nothing tuned on test data" rule is enforced.

    INPUTS: kernel -- unfitted kernel from build_model. X -- features of all casts in the window.
        y -- heat content of all casts (J/m^3). train_idx, test_idx -- the fold.
        optimizer -- from build_model, or None to use the kernel as given. n_restarts -- extra random
        starting points for the likelihood search. seed -- seed for those starts.
    OUTPUT: score_sums fields for the held-out casts, plus n_train, train_sse ((J/m^3)^2, error of the
        fitted mean at the training casts), lml (log marginal likelihood on the standardised training
        target), theta (fitted parameters in natural units, order as PARAM_NAMES) and at_bound (one bool
        per parameter: fit ended on an optimiser bound).
    """
    # Standardise with training casts only: the held-out values never touch the scaling.
    train_mean, train_std = float(np.mean(y[train_idx])), float(np.std(y[train_idx]))
    target = (y[train_idx] - train_mean) / train_std
    gp = GaussianProcessRegressor(
        kernel=kernel, optimizer=optimizer, n_restarts_optimizer=n_restarts if optimizer is not None else 0,
        alpha=0.0, random_state=seed,
    )
    gp.fit(X[train_idx], target)
    mean, std = gp.predict(X[test_idx], return_std=True)   # std includes the fitted noise (WhiteKernel)
    row: dict[str, Any] = score_sums(y[test_idx], mean * train_std + train_mean, std * train_std, train_mean)
    train_fit = gp.predict(X[train_idx]) * train_std + train_mean
    theta_log = gp.kernel_.theta
    row.update({
        "n_train": int(len(train_idx)),
        "train_sse": float(np.sum((train_fit - y[train_idx]) ** 2)),
        "lml": float(gp.log_marginal_likelihood_value_),
        "theta": np.exp(theta_log).tolist(),
        # Fixed kernels have no free parameters and an empty bounds array.
        "at_bound": (np.isclose(theta_log[:, np.newaxis], gp.kernel_.bounds, atol=1e-3).any(axis=1).tolist()
                     if len(theta_log) else []),
    })
    return row


def predict_fold(
    kernel: Kernel, X: np.ndarray, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray,
    optimizer: Callable[..., Any] | str | None, n_restarts: int = 3, seed: int = 0,
) -> pd.DataFrame:
    """
    The fit of fit_and_score_fold, returned cast by cast instead of summed.

    WHY: coverage after rescaling the error bars needs each cast's own z-value; the redo stored only sums.

    INPUTS: as in fit_and_score_fold: X -- features of all casts in the window; y -- heat content (J/m^3);
        train_idx, test_idx -- the fold; optimizer, n_restarts, seed -- likelihood search settings.
    OUTPUT: one row per held-out cast: cast_index (position in the window), truth, mean and std (J/m^3; std
        includes the fitted noise), and noise (fitted noise variance on the standardised target, the same
        for every row of the fold).
    """
    # Same standardisation as fit_and_score_fold: training casts only.
    train_mean, train_std = float(np.mean(y[train_idx])), float(np.std(y[train_idx]))
    gp = GaussianProcessRegressor(
        kernel=kernel, optimizer=optimizer, n_restarts_optimizer=n_restarts if optimizer is not None else 0,
        alpha=0.0, random_state=seed,
    ).fit(X[train_idx], (y[train_idx] - train_mean) / train_std)
    mean, std = gp.predict(X[test_idx], return_std=True)
    return pd.DataFrame({
        "cast_index": test_idx, "truth": y[test_idx], "mean": mean * train_std + train_mean,
        "std": std * train_std,
        "noise": float(np.exp(gp.kernel_.theta[-1])),   # noise is the last parameter (PARAM_NAMES)
    })


def baseline_fold(
    model_id: str, X: np.ndarray, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray
) -> dict[str, Any]:
    """
    Score a no-kernel reference model on one fold.

    WHY: a Gaussian process is only worth its parameters if it beats these.

    INPUTS: model_id -- "B0" (training mean) or "B1" (least-squares plane in the first three columns of X).
        X -- features with columns [north km, east km, days, ...]. y -- heat content (J/m^3).
        train_idx, test_idx -- the fold.
    OUTPUT: same fields as fit_and_score_fold; lml is NaN, theta and at_bound are empty. The predicted
        standard deviation is the spread of the training residuals.
    """
    train_mean = float(np.mean(y[train_idx]))
    if model_id == "B0":
        train_fit, mean = np.full(len(train_idx), train_mean), np.full(len(test_idx), train_mean)
    elif model_id == "B1":
        # Centre and scale the three coordinates so the least-squares problem is well conditioned.
        centre, scale = X[train_idx, :3].mean(axis=0), X[train_idx, :3].std(axis=0)
        design = np.column_stack([np.ones(len(X)), (X[:, :3] - centre) / scale])
        coefficients, *_ = np.linalg.lstsq(design[train_idx], y[train_idx], rcond=None)
        train_fit, mean = design[train_idx] @ coefficients, design[test_idx] @ coefficients
    else:
        raise ValueError(f"Unknown baseline {model_id!r}")
    residual_sse = float(np.sum((train_fit - y[train_idx]) ** 2))
    # Floor keeps z finite when the baseline fits the training casts exactly.
    std = max(np.sqrt(residual_sse / len(train_idx)), 1e-9 * abs(train_mean))
    row: dict[str, Any] = score_sums(y[test_idx], mean, np.full(len(test_idx), std), train_mean)
    row.update({"n_train": int(len(train_idx)), "train_sse": residual_sse, "lml": np.nan,
                "theta": [], "at_bound": []})
    return row


def old_protocol_score(
    kernel: Kernel, X: np.ndarray, y: np.ndarray, optimizer: Callable[..., Any] | str | None,
    n_restarts: int = 3, test_frac: float = 0.1, seed: int = 42,
    z_bounds: tuple[float, float] = (0.9, 1.1), max_steps: int = 3,
) -> dict[str, float]:
    """
    Replay the OLD scoring on one window, to measure how much it flattered each kernel.

    WHY: analyze_rolling_correlations (argoebus_gp_physics.py:1586, :1690-1723) held out one random 10% and
    then rescaled the noise until Std-Z measured on those held-out points fell in 0.9-1.1, reporting RMSRE
    and Std-Z from the same points. Running that protocol on the same casts and models as the honest schemes
    isolates the effect of the protocol.

    INPUTS: kernel, X, optimizer -- from build_model. y -- heat content (J/m^3). n_restarts -- extra
        optimiser starts. test_frac -- held-out share (old: 0.1). seed -- split seed (old: 42).
        z_bounds -- Std-Z band that stops the loop. max_steps -- most noise adjustments (old: 3).
    OUTPUT: dict rmsre, std_z (both on the held-out casts, after tuning), steps_used (noise adjustments
        made, 0-3), n_test, noise (final noise variance on the standardised target).
    DIFFERENCE FROM THE ORIGINAL: kernel parameters stay fixed while the noise is rescaled, for both kernels.
        The original refitted the Gibbs parameters at that point (todo [b3f6d21] item 3, left untouched).
    """
    # Old code standardised with ALL points of the window, test included; kept here on purpose.
    y_mean, y_std = float(np.mean(y)), float(np.std(y))
    X_train, X_test, t_train, t_test = train_test_split(X, (y - y_mean) / y_std, test_size=test_frac, random_state=seed)
    gp = GaussianProcessRegressor(kernel=kernel, optimizer=optimizer,
                                  n_restarts_optimizer=n_restarts if optimizer is not None else 0,
                                  alpha=0.0, random_state=0).fit(X_train, t_train)
    truth = t_test * y_std + y_mean
    steps_used = 0
    while True:
        mean, std = gp.predict(X_test, return_std=True)
        prediction = mean * y_std + y_mean
        rmsre = float(np.sqrt(np.mean(((prediction - truth) / truth) ** 2)))
        std_z = float(np.std((truth - prediction) / (std * y_std)))
        if z_bounds[0] <= std_z <= z_bounds[1] or steps_used == max_steps:
            break
        # Old rule: multiply the noise by Std-Z squared, limited to a factor of 2 either way.
        theta = gp.kernel_.theta.copy()
        theta[-1] += np.log(np.clip(std_z**2, 0.5, 2.0))   # noise is the last parameter
        gp = GaussianProcessRegressor(kernel=gp.kernel_.clone_with_theta(theta), optimizer=None,
                                      alpha=0.0).fit(X_train, t_train)
        steps_used += 1
    return {"rmsre": rmsre, "std_z": std_z, "steps_used": steps_used, "n_test": int(len(t_test)),
            "noise": float(np.exp(gp.kernel_.theta[-1]))}


def multistart_fits(
    kernel: Kernel, X: np.ndarray, y: np.ndarray, n_starts: int = 20, seed: int = 0,
    optimizer: Callable[..., Any] | str = _gibbs_optimizer,
) -> pd.DataFrame:
    """
    Fit the same model from many starting points and report where each one ends.

    WHY: the Gibbs d_0 scattered wildly between windows, and nobody tested whether the likelihood is flat
    or the optimiser was stopping short (todo [72333ab]). If different starts reach clearly different
    likelihoods, the optimiser is the problem; if they reach the same likelihood at different d_0, the data
    cannot pin d_0 down.

    INPUTS: kernel, X -- from build_model. y -- heat content of the whole window (J/m^3), all casts used.
        n_starts -- number of starts; start 0 is the kernel's own initial values, the rest are drawn
        uniformly in log space inside the bounds. seed -- seed for the draws. optimizer -- optimiser to use.
    OUTPUT: DataFrame with one row per start: start (index), lml (log marginal likelihood reached, on the
        standardised target), theta (fitted parameters in natural units, order as PARAM_NAMES).
    """
    target = (y - np.mean(y)) / np.std(y)
    rng = np.random.default_rng(seed)
    bounds = kernel.bounds
    rows = []
    for start in range(n_starts):
        theta0 = kernel.theta if start == 0 else rng.uniform(bounds[:, 0], bounds[:, 1])
        gp = GaussianProcessRegressor(kernel=kernel.clone_with_theta(theta0), optimizer=optimizer,
                                      n_restarts_optimizer=0, alpha=0.0).fit(X, target)
        rows.append({"start": start, "lml": float(gp.log_marginal_likelihood_value_),
                     "theta": np.exp(gp.kernel_.theta).tolist()})
    return pd.DataFrame(rows)

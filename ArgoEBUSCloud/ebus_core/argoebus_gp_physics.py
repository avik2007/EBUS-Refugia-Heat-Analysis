"""
Gaussian Process Regression engine for the ArgoEBUS pipeline: kernels, cross-validation, rolling
window analysis, kriging maps and diagnostic plots.

WHY THIS FILE EXISTS: generalized, importable version of the root ArgoGPR.py, used by the cloud
pipeline on binned OHC (target = StandardScaler-ed ohc_per_m on lat_bin/lon_bin[/time_bin]).
Contents: GibbsKernel (non-stationary, coast-distance length scale), generalized_cross_validation,
validate_moving_window, produce_kriging_map, analyze_rolling_correlations (2D/3D, RBF / Matern /
Gibbs), plot_kriging_snapshot, plot_physics_history, plot_float_coverage, and at the end the
2026-09-20 local-window pilot section (select_box_window ... analyze_local_window_gp).

STATUS (2026-10-12): LIVE core library. Imported by scripts 03, 03b, 04, 04b, 05 (both),
06, d0_lml_sweep.py and run_local_window_pilot.py, and reached by the MLOps runner through
05_ae_update_tomatern0.5.py. Tested by test_mlops_foundation.py and test_local_window_gp.py.

CAVEATS: the rolling-window CV is a random in-window split, so RMSRE / Std-Z are optimistic
interpolation scores (user ruling 2026-09-20: LOFO + k-fold are mandatory for the Rossby kernel).
The pilot section carries its own PRELIMINARY caveats in its header comment.
"""
# this is the script that generalizes gaussian process regression code from ArgoGPR in ArgoEBUSAnalysis folder

# I will be reusing the following code:
# 1. generalized_cross_validation()
# 2. validate_moving_window()
# 3. analyze_rolling_correlations()
# 4. produce_kriging_map

import os
import datetime as dt
from typing import Any, Callable
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel, Matern
from sklearn.metrics.pairwise import haversine_distances
from sklearn.model_selection import train_test_split
from sklearn.exceptions import ConvergenceWarning
import warnings

# =============================================================================
# GIBBS NON-STATIONARY KERNEL (RG-Gibbs directive 2026-04-26)
# =============================================================================
# Implements a spatially-varying Matern-0.5-like kernel where the lat/lon
# lengthscale at point x is a learnable sigmoid of dist_to_coast_km(x).
# Motivation: the California Current System has a sharp coastal regime
# (narrow upwelling filaments, lengthscale ~100km) that transitions to a
# broad open-ocean regime (lengthscale ~400km). A single stationary Matern
# cannot fit both regimes, producing chronic Z-score 0.5-0.9 near the
# shelf break (californiav3 baseline 2026-05-03).
# Reference: docs/superpowers/specs/2026-04-26-rg-gibbs-l-x-directive.md
# =============================================================================

from sklearn.gaussian_process.kernels import Kernel, Hyperparameter


class GibbsKernel(Kernel):
    """
    Non-stationary kernel with sigmoid lengthscale of dist_to_coast_km.

    Functional form (per Gibbs 1997, Paciorek & Schervish 2004):
        k_spatial(x_i, x_j) = prod_d sqrt(2 l_d(x_i) l_d(x_j) / (l_d(x_i)^2 + l_d(x_j)^2))
                              * exp(- sum_d (Δx_d)^2 / (l_d(x_i)^2 + l_d(x_j)^2))
        l_lat(x) = sigmoid(d(x); l_min, l_max, d_0, k)
        l_lon(x) = l_lat(x) / anisotropy_lat_lon_ratio
        sigmoid(d) = l_min + (l_max - l_min) / (1 + exp(-k * (d - d_0)))

    For 3D mode, k_full = k_spatial * k_time where k_time is a stationary
    Matern(nu=0.5) kernel on the time dimension.

    INPUT X shape: (n, n_cols) where columns are
        [lat_km, lon_km, time_scaled, dist_to_coast_km]   (3D mode, n_cols=4)
        [lat_km, lon_km, dist_to_coast_km]                 (2D mode, n_cols=3)
    The dist_to_coast_km column index is auto-detected as the last column.
    The time column (if present) is the second-to-last.

    PARAMETERS:
        l_min_km, l_max_km          — fixed lengthscale bounds (km)
        d_transition_init_km        — initial guess for sigmoid midpoint d_0 (km)
        d_transition_bounds_km      — (lower, upper) optimiser bounds for d_0
        k_steepness_init            — initial sigmoid steepness k
        k_steepness_bounds          — (lower, upper) optimiser bounds for k
        anisotropy_lat_lon_ratio    — l_lat / l_lon (fixed; default 2.0)
        time_ls_init_days           — initial Matern temporal lengthscale (days)
        time_ls_bounds_days         — (lower, upper) bounds for temporal lengthscale
        window_size_days            — physical width (days) of the rolling window that
                                       X's time column was normalized against (time_scaled
                                       = (t - window_center) / (window_size_days / 2), so
                                       time_scaled spans [-1, +1] edge to edge). Needed to
                                       convert dt back to days before dividing by time_ls,
                                       which is defined in days. Mismatching this against
                                       the window_size_days actually used to build X silently
                                       breaks the day-unit meaning of time_ls (see
                                       test_gibbs_kernel_time_ls_converts_normalized_dt_to_days).
        mode                        — '2D' or '3D'

    LEARNABLE THETA (sklearn convention: log-space):
        theta = [log(d_0), log(k), log(time_ls)]    (3D mode)
        theta = [log(d_0), log(k)]                    (2D mode)
    """

    def __init__(
        self,
        l_min_km: float = 100.0,
        l_max_km: float = 400.0,
        d_transition_init_km: float = 300.0,
        d_transition_bounds_km: tuple[float, float] = (50.0, 700.0),
        k_steepness_init: float = 0.01,
        k_steepness_bounds: tuple[float, float] = (1.0e-4, 1.0),
        anisotropy_lat_lon_ratio: float = 2.0,
        anisotropy_lat_lon_ratio_bounds: tuple[float, float] = (1.0, 4.0),
        time_ls_init_days: float = 30.0,
        time_ls_bounds_days: tuple[float, float] = (15.0, 45.0),
        window_size_days: float = 90.0,
        mode: str = '3D',
    ) -> None:
        # Store all constructor args verbatim — sklearn requires this for
        # get_params() / clone_with_theta() to work correctly.
        self.l_min_km = l_min_km
        self.l_max_km = l_max_km
        self.d_transition_init_km = d_transition_init_km
        self.d_transition_bounds_km = d_transition_bounds_km
        self.k_steepness_init = k_steepness_init
        self.k_steepness_bounds = k_steepness_bounds
        self.anisotropy_lat_lon_ratio = anisotropy_lat_lon_ratio
        self.anisotropy_lat_lon_ratio_bounds = anisotropy_lat_lon_ratio_bounds
        self.time_ls_init_days = time_ls_init_days
        self.time_ls_bounds_days = time_ls_bounds_days
        self.window_size_days = window_size_days
        self.mode = mode

        # Live (mutable) parameter values — these change as the optimiser
        # walks theta during fit. Initialised from the *_init fields.
        self._d0 = float(d_transition_init_km)
        self._k = float(k_steepness_init)
        self._anisotropy_ratio = float(anisotropy_lat_lon_ratio)
        self._time_ls = float(time_ls_init_days)

    # -------- sigmoid lengthscale --------
    def _sigmoid_lengthscale(self, d_km: np.ndarray) -> np.ndarray:
        # Sigmoid producing the LAT lengthscale at each point given dist_to_coast.
        # l(d) = l_min + (l_max - l_min) / (1 + exp(-k * (d - d_0))).
        # Vectorised: d_km shape (n,) -> output shape (n,).
        # Numerically stable because we compute the exponent then 1/(1+exp(-x)).
        l_min = self.l_min_km
        l_max = self.l_max_km
        # Clip the exponent to avoid overflow at extreme d values.
        z = np.clip(self._k * (d_km - self._d0), -50.0, 50.0)
        sig = 1.0 / (1.0 + np.exp(-z))
        return l_min + (l_max - l_min) * sig

    # -------- learnable hyperparameters --------
    # 3D theta = [log(d_0), log(k), log(time_ls), log(anisotropy)] length 4.
    # 2D theta = [log(d_0), log(k), log(anisotropy)] length 3.
    # Override theta/bounds/clone directly to conditionally exclude time_ls in 2D.

    @property
    def theta(self) -> np.ndarray:
        # Log-space vector consumed by the optimiser.
        if self.mode == '3D':
            return np.log(np.array([self._d0, self._k, self._time_ls, self._anisotropy_ratio]))
        return np.log(np.array([self._d0, self._k, self._anisotropy_ratio]))

    @theta.setter
    def theta(self, theta: np.ndarray) -> None:
        # Sklearn pushes new log-space theta during optimisation.
        # Update all live linear-space mirrors used inside __call__.
        vals = np.exp(theta)
        self._d0 = float(vals[0])
        self._k = float(vals[1])
        if self.mode == '3D':
            self._time_ls = float(vals[2])
            self._anisotropy_ratio = float(vals[3])
        else:
            self._anisotropy_ratio = float(vals[2])

    @property
    def bounds(self) -> np.ndarray:
        # Log-space (lower, upper) per learnable parameter, same order as theta.
        rows = [
            (np.log(self.d_transition_bounds_km[0]),
             np.log(self.d_transition_bounds_km[1])),
            (np.log(self.k_steepness_bounds[0]),
             np.log(self.k_steepness_bounds[1])),
        ]
        if self.mode == '3D':
            rows.append((
                np.log(self.time_ls_bounds_days[0]),
                np.log(self.time_ls_bounds_days[1]),
            ))
        rows.append((
            np.log(self.anisotropy_lat_lon_ratio_bounds[0]),
            np.log(self.anisotropy_lat_lon_ratio_bounds[1]),
        ))
        return np.array(rows)

    def clone_with_theta(self, theta: np.ndarray) -> "GibbsKernel":
        # Returns a NEW GibbsKernel with supplied theta and all constructor args
        # preserved. Sklearn calls this during optimisation restarts.
        cloned = GibbsKernel(
            l_min_km=self.l_min_km,
            l_max_km=self.l_max_km,
            d_transition_init_km=self.d_transition_init_km,
            d_transition_bounds_km=self.d_transition_bounds_km,
            k_steepness_init=self.k_steepness_init,
            k_steepness_bounds=self.k_steepness_bounds,
            anisotropy_lat_lon_ratio=self.anisotropy_lat_lon_ratio,
            anisotropy_lat_lon_ratio_bounds=self.anisotropy_lat_lon_ratio_bounds,
            time_ls_init_days=self.time_ls_init_days,
            time_ls_bounds_days=self.time_ls_bounds_days,
            window_size_days=self.window_size_days,
            mode=self.mode,
        )
        cloned.theta = theta
        return cloned

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        # Required for sklearn clone() and pipeline introspection.
        return {
            "l_min_km": self.l_min_km,
            "l_max_km": self.l_max_km,
            "d_transition_init_km": self.d_transition_init_km,
            "d_transition_bounds_km": self.d_transition_bounds_km,
            "k_steepness_init": self.k_steepness_init,
            "k_steepness_bounds": self.k_steepness_bounds,
            "anisotropy_lat_lon_ratio": self.anisotropy_lat_lon_ratio,
            "anisotropy_lat_lon_ratio_bounds": self.anisotropy_lat_lon_ratio_bounds,
            "time_ls_init_days": self.time_ls_init_days,
            "time_ls_bounds_days": self.time_ls_bounds_days,
            "window_size_days": self.window_size_days,
            "mode": self.mode,
        }

    @property
    def n_dims(self) -> int:
        # Number of LEARNABLE hyperparameters (not spatial feature dims).
        return 4 if self.mode == '3D' else 3

    @property
    def hyperparameters(self) -> list[Hyperparameter]:
        # Sklearn introspection; one Hyperparameter per theta entry, same order.
        hps = [
            Hyperparameter("d_transition_init_km", "numeric",
                           self.d_transition_bounds_km),
            Hyperparameter("k_steepness_init", "numeric",
                           self.k_steepness_bounds),
        ]
        if self.mode == '3D':
            hps.append(Hyperparameter(
                "time_ls_init_days", "numeric", self.time_ls_bounds_days
            ))
        hps.append(Hyperparameter(
            "anisotropy_lat_lon_ratio", "numeric",
            self.anisotropy_lat_lon_ratio_bounds,
        ))
        return hps

    def __call__(
        self, X: np.ndarray, Y: np.ndarray | None = None, eval_gradient: bool = False
    ) -> np.ndarray:
        # Compute K(X, Y). If Y is None, computes K(X, X). Returns shape (n_X, n_Y).
        # eval_gradient=True is unsupported — use _gibbs_optimizer (finite-diff) instead
        # of sklearn's default optimizer to avoid this branch being reached.
        if eval_gradient:
            raise NotImplementedError(
                "GibbsKernel does not provide analytic gradients. "
                "Set GaussianProcessRegressor(optimizer=_gibbs_optimizer)."
            )

        if Y is None:
            Y = X

        # Column layout: dist_to_coast is always LAST; time (if 3D) is second-to-last.
        dist_X = X[:, -1]
        dist_Y = Y[:, -1]

        if self.mode == '3D':
            time_X = X[:, -2]
            time_Y = Y[:, -2]
            spatial_X = X[:, :-2]   # lat_km, lon_km
            spatial_Y = Y[:, :-2]
        else:
            time_X = None
            time_Y = None
            spatial_X = X[:, :-1]   # lat_km, lon_km
            spatial_Y = Y[:, :-1]

        # Per-point lat lengthscale via sigmoid of dist_to_coast.
        l_lat_X = self._sigmoid_lengthscale(dist_X)   # (n_X,)
        l_lat_Y = self._sigmoid_lengthscale(dist_Y)   # (n_Y,)
        # lon lengthscale = lat lengthscale / anisotropy_ratio (learnable).
        l_lon_X = l_lat_X / self._anisotropy_ratio
        l_lon_Y = l_lat_Y / self._anisotropy_ratio

        # Stack per-dim lengthscales: shape (n, 2) = [l_lat, l_lon].
        L_X = np.column_stack([l_lat_X, l_lon_X])   # (n_X, 2)
        L_Y = np.column_stack([l_lat_Y, l_lon_Y])   # (n_Y, 2)

        # Gibbs spatial kernel (Paciorek & Schervish 2004):
        # k(xi, xj) = prod_d sqrt(2*l_d(xi)*l_d(xj) / (l_d(xi)^2 + l_d(xj)^2))
        #           * exp(-sum_d (Δx_d)^2 / (l_d(xi)^2 + l_d(xj)^2))
        # Vectorised via broadcasting: (n_X, 1, 2) and (1, n_Y, 2).
        L_X_b = L_X[:, np.newaxis, :]        # (n_X, 1, 2)
        L_Y_b = L_Y[np.newaxis, :, :]        # (1, n_Y, 2)
        sx = spatial_X[:, np.newaxis, :]     # (n_X, 1, 2)
        sy = spatial_Y[np.newaxis, :, :]     # (1, n_Y, 2)

        L2_sum = L_X_b ** 2 + L_Y_b ** 2    # (n_X, n_Y, 2)

        # Normalisation prefactor per dim; product ensures k(x,x) = 1.
        prefactor = np.prod(
            np.sqrt(2.0 * L_X_b * L_Y_b / L2_sum), axis=2
        )                                    # (n_X, n_Y)

        exponent = -np.sum((sx - sy) ** 2 / L2_sum, axis=2)  # (n_X, n_Y)
        K_spatial = prefactor * np.exp(exponent)

        # Time factor: stationary Matern(nu=0.5) = exp(-|Δt| / time_ls).
        # time_X/time_Y are window-normalized ([-1, +1] edge to edge; see
        # analyze_rolling_correlations' time_scaled), but time_ls is defined in
        # physical days. Convert dt back to days before dividing, so time_ls means
        # what its name and units (time_ls_init_days, time_ls_bounds_days) claim.
        if self.mode == '3D':
            dt_normalized = np.abs(time_X[:, np.newaxis] - time_Y[np.newaxis, :])
            dt_days = dt_normalized * (self.window_size_days / 2.0)
            K = K_spatial * np.exp(-dt_days / max(self._time_ls, 1e-9))
        else:
            K = K_spatial

        return K

    def diag(self, X: np.ndarray) -> np.ndarray:
        # k(x, x) = 1 for Gibbs spatial (prefactor=1, exponent=0) and
        # Matern(nu=0.5) at zero lag. ConstantKernel wraps this externally.
        return np.ones(X.shape[0])

    def is_stationary(self) -> bool:
        return False

    def __repr__(self) -> str:
        return (
            f"GibbsKernel(l_min_km={self.l_min_km}, l_max_km={self.l_max_km}, "
            f"d_0={self._d0:.1f}, k={self._k:.4f}, "
            f"anisotropy={self._anisotropy_ratio:.2f}, "
            f"time_ls={self._time_ls:.1f}, mode={self.mode!r})"
        )


def _gibbs_optimizer(
    obj_func: Callable[..., Any], initial_theta: np.ndarray, bounds: np.ndarray
) -> tuple[np.ndarray, float]:
    # Custom optimizer for GibbsKernel: scipy L-BFGS-B with finite-difference gradient.
    # sklearn's default 'fmin_l_bfgs_b' calls kernel(X, eval_gradient=True) which
    # GibbsKernel does not support. This wrapper uses jac='2-point' (numerical gradient)
    # so no analytic kernel gradient is required.
    #
    # WHY: analytic Gibbs gradients require differentiating through the Paciorek prefactor
    # and sigmoid — O(n^2) extra work per step. Finite differences suffice for v1 since
    # we have only 4 hyperparameters and the optimizer runs once per rolling window.
    #
    # INPUTS (sklearn convention):
    #   obj_func     — closure returning (neg_lml, grad) or neg_lml depending on eval_gradient
    #   initial_theta — log-space starting point, shape (n_hp,)
    #   bounds        — log-space bounds, shape (n_hp, 2)
    # OUTPUTS: (theta_opt, neg_lml_opt)
    from scipy.optimize import minimize

    def value_only(theta: np.ndarray) -> float:
        # Force scalar return regardless of sklearn version.
        result = obj_func(theta, eval_gradient=False)
        return result if np.isscalar(result) else result[0]

    res = minimize(
        value_only, initial_theta, method='L-BFGS-B', bounds=bounds,
        jac='2-point',
        options={'maxiter': 50},
    )
    return res.x, res.fun


def _lonlat_to_local_km(
    lat_deg: np.ndarray, lon_deg: np.ndarray, lat_center_deg: float, lon_center_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    # Project lat/lon (degrees) to local Cartesian km via equirectangular approximation
    # centred at (lat_center, lon_center). Vectorised: inputs may be arrays.
    #
    # WHY: GibbsKernel parameterises lengthscales in km (l_min_km, l_max_km), so spatial
    # coordinates must also be in km. One projection per window is accurate to < 1%
    # over the ~10–20° spans typical of a rolling window.
    #
    # OUTPUTS: (lat_km, lon_km) relative to the centre, in kilometres.
    DEG_TO_KM_LAT = 111.0
    lat_km = (lat_deg - lat_center_deg) * DEG_TO_KM_LAT
    lon_km = (lon_deg - lon_center_deg) * DEG_TO_KM_LAT * np.cos(np.radians(lat_center_deg))
    return lat_km, lon_km


"""
The following function provides the option for the global validation of a Gaussian Process Regression.
Use this if you are happy with coming up with one set of correlation lengths (one for lat, one for lon, optionally one for time)
for your system. 
"""
def generalized_cross_validation(
    df: pd.DataFrame,
    feature_cols: list[str] = ['lat', 'lon'],
    target_col: str = 'temp',
    method: str = 'KFold',
    k_fold_data_percent: float = 10,
    auto_tune: bool = True,
    tune_subsample_frac: float = 0.05,
    tune_iterations: int = 5,
    length_scale_val: float | list[float] = 1.0,
    noise_val: float = 0.1,
) -> dict[str, Any] | np.ndarray:
    """
    Global GP Validation (Smart Hybrid).
    Splits the data into Train/Test sets and fits ONE Gaussian Process to the entire training set.
    
    ---------------------------------------------------------------------------
    HOW TO INTERPRET & TUNE (BASED ON K-FOLD):
    ---------------------------------------------------------------------------
    The critical metric is 'Std Z' (Standard Deviation of Z-scores). 
    Ideal value is 1.0.

    1. If Std Z > 1.1 (The "Arrogant" Model):
       - Diagnosis: Model is Overconfident. It predicts small error bars, but real errors are large.
       - Cause: It thinks distant points are more related than they actually are.
       - ACTION: DECREASE 'length_scale_val' (make it rougher) OR INCREASE 'noise_val'.

    2. If Std Z < 0.9 (The "Paranoid" Model):
       - Diagnosis: Model is Underconfident. It predicts huge error bars, but predictions are actually good.
       - Cause: It ignores useful neighbors nearby, assuming they aren't relevant.
       - ACTION: INCREASE 'length_scale_val' (make it smoother) OR DECREASE 'noise_val'.

    * Note regarding LOFO: LOFO Z-scores naturally fluctuate due to spatial non-stationarity. 
      Do not obsess over tuning LOFO to 1.0; use K-Fold for tuning physics.
    ---------------------------------------------------------------------------
    
    PARAMETERS:
    ---------------------------------------------------------------------------
    1. df (pd.DataFrame): 
       The master table. Must contain feature_cols, target_col, and 'float_id'.

    2. feature_cols (list of str): 
       Dimensions for similarity (e.g., ['lat', 'lon'] for 2D, or ['lat', 'lon', 'time_days'] for 3D).
       
    3. target_col (str): 
       The variable to predict (e.g., 'temp', 'psal').

    4. method (str):
       - 'KFold': Tests interpolation accuracy by holding out random points. Best for tuning.
       - 'LOFO':  Tests scientific rigor by holding out entire instruments.

    5. k_fold_data_percent (float): 
       Percentage of data to hold out for TESTING in each fold (e.g., 10%).

    6. auto_tune (bool): 
       - True:  Runs a pre-step on random subsets to LEARN the best length/noise.
                Ignores the manual knobs below. 
       - False: Uses the manual length_scale_val and noise_val.

    7. tune_subsample_frac (float): 
       Fraction of data to use for EACH auto-tune iteration (0.0 to 1.0).

    8. tune_iterations (int):
       How many times to run the optimizer on random subsets (Default: 5).
       The final parameters are the average of these runs.

    9. length_scale_val (float or list): 
       MANUAL knob in PHYSICAL UNITS (Degrees for Lat/Lon, Days for Time).
       Used only if auto_tune=False.
       
    10. noise_val (float): 
       MANUAL knob in PHYSICAL UNITS (Variance in Target Units^2).
       Used only if auto_tune=False.
    ---------------------------------------------------------------------------

    RETURNS: dict with z_scores (hold-out Z-scores), rmse (target units), best_length_scale
    (physical units per feature) and best_noise (target units^2). Returns an empty np.ndarray
    when no hold-out predictions were made.
    """
    print(f"\n🚀 STARTING GLOBAL VALIDATION: {method}")

    # --- SAFETY CHECK: DIMENSION MISMATCH ---
    if not auto_tune:
        # Check if length_scale_val is a list/array (Anisotropic)
        if hasattr(length_scale_val, '__len__') and not isinstance(length_scale_val, (str, float, int)):
            if len(length_scale_val) != len(feature_cols):
                raise ValueError(
                    f"\n❌ CONFIG ERROR: You provided {len(feature_cols)} feature columns {feature_cols}, "
                    f"but a length_scale_val list of size {len(length_scale_val)}: {length_scale_val}.\n"
                    f"👉 Please provide exactly one length scale per feature, or a single float for isotropic mode."
                )
    # 1. SETUP & SCALING
    X = df[feature_cols].values
    y = df[target_col].values
    # Robust Grouping: Force to string to prevent splitter errors
    groups = df['float_id'].astype(str).values 
    mean_lat = df['lat'].mean()
    
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    phys_scale_X = scaler_X.scale_  
    phys_scale_y = scaler_y.scale_[0]

    # ---------------------------------------------------------
    # 2. ROBUST AUTO-TUNE STEP
    # ---------------------------------------------------------
    
    # [CHANGED]: Automatically scale Manual Inputs from Physical -> Scaled Space
    if not auto_tune:
        # User provided Physical Units (e.g., 2.0 degrees), we need Scaled Units for the Kernel
        if hasattr(length_scale_val, '__len__'):
            final_length_scale = np.array(length_scale_val) / phys_scale_X
        else:
            final_length_scale = length_scale_val / phys_scale_X
            
        # User provided Physical Variance (e.g., 0.1 C^2), we need Scaled Variance
        # Var_scaled = Var_phys / Var_total
        final_noise = noise_val / scaler_y.var_
    else:
        # Placeholders that will be overwritten by auto-tuner
        final_length_scale = length_scale_val 
        final_noise = noise_val
    
    if auto_tune:
        N_points = len(X_scaled)

        target_n = int(N_points * tune_subsample_frac)

        if N_points < 100:
            n_sub = N_points
        else:
            n_sub = max(100, min(target_n, 2000))
        
        # Calculate Guardrails (Bounds)
        data_span = np.max(X_scaled, axis=0) - np.min(X_scaled, axis=0)
        max_dist = np.max(data_span) 
        upper_bound = max_dist * 1.5 
        lower_bound = 0.05 
        
        print(f"   🤖 AutoTuning: Running {tune_iterations} iterations on {n_sub} points ({tune_subsample_frac*100:.1f}%) to estimate correlation lengths/times...")
        print(f"      (Constraint: Length Scale capped at {upper_bound:.2f} standard deviations)")
        
        learned_ls = []
        learned_noise = []
        
        for run in range(tune_iterations):
            idx_tune = np.random.choice(N_points, n_sub, replace=False)
            X_tune, y_tune = X_scaled[idx_tune], y_scaled[idx_tune]
            
            k_tune = ConstantKernel(1.0) * \
                     RBF(length_scale=[1.0]*X.shape[1], length_scale_bounds=(lower_bound, upper_bound)) + \
                     WhiteKernel(noise_level=0.1)
            
            gp_tune = GaussianProcessRegressor(kernel=k_tune, n_restarts_optimizer=0)
            gp_tune.fit(X_tune, y_tune)
            
            learned_ls.append(gp_tune.kernel_.k1.k2.length_scale)
            learned_noise.append(gp_tune.kernel_.k2.noise_level)
            
        final_length_scale = np.mean(learned_ls, axis=0) 
        final_noise = np.mean(learned_noise)
        
        # Convert back to Physical for Printing
        phys_ls = final_length_scale * phys_scale_X
        phys_noise_sigma = np.sqrt(final_noise) * phys_scale_y
        
        print(f"      ✅ LEARNED HYPERPARAMETERS (Avg of {tune_iterations} runs):")
        print(f"         Noise (Uncertainty): ±{phys_noise_sigma:.3f} (physical units)")
        print("         Correlation Lengths:")
        
        for i, col in enumerate(feature_cols):
            val = phys_ls[i]
            if 'lat' in col.lower():
                km_val = val * 111.0
                print(f"           - {col}: {val:.3f}°  (~{km_val:.0f} km)")
            elif 'lon' in col.lower():
                km_val = val * 111.0 * np.cos(np.radians(mean_lat))
                print(f"           - {col}: {val:.3f}°  (~{km_val:.0f} km at {mean_lat:.1f}N)")
            elif 'time' in col.lower() or 'day' in col.lower():
                print(f"           - {col}: {val:.1f} days")
            else:
                print(f"           - {col}: {val:.3f} (unknown units)")
    else:
        # [CHANGED]: Updated print statement to show the User's Physical Inputs, not the Scaled Internals
        print("   🔧 Manual Mode: Using Fixed Physical Parameters:")
        print(f"      - Length Scales: {length_scale_val}")
        print(f"      - Noise Variance: {noise_val}")

    # 3. CHOOSE SPLITTER
    if method == 'LOFO':
        cv = LeaveOneGroupOut()
    #("LOOO" is not the technically accurate name for the method, but I mix it up sometimes with KFolding.)
    elif (method == 'KFold' or method=='LOOO'): 
        n_splits = int(100 / k_fold_data_percent)
        if n_splits < 2:
            n_splits = 2
        if n_splits >= len(df):
            n_splits = len(df)
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        print(f"   ⚡ Strategy: {n_splits}-Fold CV (Testing {k_fold_data_percent}% per fold)")
    else:
        raise ValueError(f"Unknown method '{method}'. Please use 'LOFO' or 'KFold'.")
    
    # 4. RUN LOOP
    y_preds = []
    y_true = []
    y_sigmas = []
    MAX_TRAIN = 2000 
    
    # Explicitly pass groups to avoid LOFO error
    for i, (train_idx, test_idx) in enumerate(cv.split(X_scaled, y_scaled, groups=groups)):
        
        if len(train_idx) > MAX_TRAIN:
            train_subset = np.random.choice(train_idx, size=MAX_TRAIN, replace=False)
        else:
            train_subset = train_idx
            
        X_train = X_scaled[train_subset]
        y_train = y_scaled[train_subset]
        X_test = X_scaled[test_idx]
        
        k = ConstantKernel(1.0, constant_value_bounds="fixed") * \
            RBF(length_scale=final_length_scale, length_scale_bounds="fixed") + \
            WhiteKernel(noise_level=final_noise, noise_level_bounds="fixed")
        
        gp = GaussianProcessRegressor(kernel=k, optimizer=None, alpha=0.0)
        gp.fit(X_train, y_train)
        
        pred, std = gp.predict(X_test, return_std=True)
        
        y_preds.extend(pred)
        y_sigmas.extend(std)
        y_true.extend(y_scaled[test_idx])
        
        if method == 'KFold':
             if cv.get_n_splits() > 10 and i % (cv.get_n_splits() // 10) == 0:
                 print(f"   Processed fold {i+1}...", end='\r')
        else:
             if i % 5 == 0:
                 print(f"   Processed float {i+1}...", end='\r')

    # 5. SCORING
    y_preds = np.array(y_preds)
    y_true = np.array(y_true)
    y_sigmas = np.array(y_sigmas)
    
    if len(y_preds) == 0:
        return np.array([])

    z_scores = (y_true - y_preds) / y_sigmas
    y_true_c = scaler_y.inverse_transform(y_true.reshape(-1,1)).flatten()
    y_pred_c = scaler_y.inverse_transform(y_preds.reshape(-1,1)).flatten()
    
    rmse = np.sqrt(np.mean((y_true_c - y_pred_c)**2))
    
    epsilon = 1e-9
    rel_error_vector = (y_pred_c - y_true_c) / (y_true_c + epsilon)
    rms_rel_error = np.sqrt(np.mean(rel_error_vector**2))
    
    print(f"\n✅ RESULTS ({method}):")
    print(f"   RMSE:                {rmse:.3f} (units depend on what field you inputted)")
    print(f"   Rel. Error (RMSRE):  {rms_rel_error:.4f} (dimensionless)")
    print(f"   Mean Z:              {np.mean(z_scores):.3f}")
    print(f"   Std Z:               {np.std(z_scores):.3f} (Ideal: 1.0)")
    
    return {
        "z_scores": z_scores,
        "rmse": rmse,
        # [CHANGED]: Return Physical Units (interpretable) instead of Scaled Units
        "best_length_scale": final_length_scale * phys_scale_X, 
        "best_noise": final_noise * scaler_y.var_  
    }


"""
NOT COMPLETED YET - WILL USE VARIABLE LAT, LON, AND TIME

This is almost certaintly the best thing to use, but it is computationally incredibly costly because you study space and
time varying correlation distances. Save this for cloud computing.
"""

def validate_moving_window(
    df: pd.DataFrame,
    feature_cols: list[str] = ['lat', 'lon'],
    target_col: str = 'temp',
    method: str = 'LOFO',
    k_fold_data_percent: float = 10,
    radius_km: float = 300,
    min_neighbors: int = 10,
    max_samples: int = 1000,
    auto_tune: bool = True,
    tune_subsample_frac: float = 0.05,
    tune_iterations: int = 5,
    length_scale_val: float | list[float] = 1.0,
    noise_val: float = 0.1,
    optimization_mode: str = 'group',
) -> np.ndarray:
    """
    Moving Window (Local GP) Validation with Adaptive Optimization.
    
    PURPOSE:
    Validates the mapping strategy by simulating the final map generation process.
    It iterates through test points, identifies local neighbors within 'radius_km',
    and fits a unique Gaussian Process for that specific window.
    
    OPTIMIZATION STRATEGY ("The Goldilocks Approach"):
    1. Global Init: First, we estimate a baseline length scale from the full dataset.
    2. Local Adaptation: Then, based on 'optimization_mode', we adapt that baseline 
       to the local conditions (e.g., eddies vs gyres).
    
    ---------------------------------------------------------------------------
    PARAMETERS:
    ---------------------------------------------------------------------------
    1. df (pd.DataFrame): 
       The master data table. Must contain:
       - Feature columns (e.g., lat, lon)
       - Target column (e.g., temp)
       - 'float_id': Used for grouping in LOFO validation.

    2. feature_cols (list of str): 
       Dimensions used for similarity.
       - ['lat', 'lon']: Standard 2D mapping.
       - ['lat', 'lon', 'time_days']: 3D Spatio-Temporal mapping.

    3. target_col (str): 
       The variable to predict (e.g., 'temp', 'psal').

    4. method (str):
       - 'LOFO' (Recommended): "Leave-One-Float-Out". Tests scientific robustness 
         by holding out entire instruments. Use with optimization_mode='group'.
       - 'KFold': Random sampling. Tests interpolation accuracy. Use with 
         optimization_mode='point' or 'global'.

    5. k_fold_data_percent (float): 
       Percentage of data to test per fold (if method='KFold').

    6. radius_km (float): 
       The Horizon. 
       - Filters neighbors: Only points within this radius are used for training.
       - Bounds optimizer: Local length scales are forbidden from exceeding 
         2x this radius (prevents "Infinite Length Scale" artifacts).

    7. min_neighbors (int): 
       The Void Threshold. If a test point has fewer than this many neighbors,
       we skip prediction. Prevents unstable models in sparse regions.

    8. max_samples (int): 
       Speed Limit. Stops validation after testing this many total points.
       Essential for 'point' mode which is computationally expensive.

    9. auto_tune (bool): 
       - True: Runs a pre-loop Global Estimation step to find baseline parameters.
       - False: Uses manual 'length_scale_val' and 'noise_val' as the baseline.

    10. tune_subsample_frac (float): 
        Fraction of data to use for Global Estimation (e.g., 0.05 = 5%).

    11. tune_iterations (int):
        Number of random subsets to test during Global Estimation. 
        Averaging these runs provides a stable starting point for local models.

    12. length_scale_val / noise_val (float): 
        Manual knobs used only if auto_tune=False.

    13. optimization_mode (str) - THE CRITICAL PERFORMANCE KNOB:
       - 'group' (Recommended for LOFO): "Per-Float Optimization".
         Calculates local physics ONCE per float (averaging 3 points on the track),
         then locks those parameters to predict the rest of that float.
         * Speed: Fast (~50x faster than point).
         * Accuracy: High (Captures local physics of the water mass).
         
       - 'point' (Scientific Rigor): "Locally Stationary".
         Re-runs the optimizer for every single test point. 
         * Speed: Very Slow.
         * Accuracy: Maximum.
       
       - 'global' (Speed Check): "Globally Stationary".
         Uses the fixed Global Baseline parameters for every window.
         * Speed: Fastest.
         * Accuracy: Lower (Ignores that physics change spatially).
    ---------------------------------------------------------------------------
    """
    print(f"\n🚀 STARTING MOVING WINDOW VALIDATION: {method}")
    print(f"   Config: Radius={radius_km}km | Mode: {optimization_mode.upper()}")
    
    # 1. DATA PREP
    X = df[feature_cols].values
    y = df[target_col].values
    groups = df['float_id'].astype(str).values 
    
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    phys_scale_X = scaler_X.scale_
    X_rad = np.radians(X[:, :2]) 
    radius_rad = radius_km / 6371.0

    # 2. GLOBAL BASELINE (Initialization)
    start_length_scale = length_scale_val
    start_noise = noise_val
    
    # Calculate Max Distance for Bounds
    data_span = np.max(X_scaled, axis=0) - np.min(X_scaled, axis=0)
    max_dist = np.max(data_span)
    
    if auto_tune:
        print(f"   🤖 Global Estimator: Running {tune_iterations} iterations to find baseline...")
        N_points = len(X_scaled)
        n_sub = int(N_points * tune_subsample_frac)
        n_sub = max(100, min(n_sub, 2000))
        
        learned_ls = []
        learned_noise = []
        
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            for run in range(tune_iterations):
                idx_tune = np.random.choice(N_points, n_sub, replace=False)
                X_tune, y_tune = X_scaled[idx_tune], y_scaled[idx_tune]
                
                k_tune = ConstantKernel(1.0) * \
                         RBF(length_scale=[1.0]*X.shape[1], length_scale_bounds=(0.05, max_dist*1.5)) + \
                         WhiteKernel(noise_level=0.1)
                
                gp_tune = GaussianProcessRegressor(kernel=k_tune, n_restarts_optimizer=0)
                gp_tune.fit(X_tune, y_tune)
                
                learned_ls.append(gp_tune.kernel_.k1.k2.length_scale)
                learned_noise.append(gp_tune.kernel_.k2.noise_level)
            
        start_length_scale = np.mean(learned_ls, axis=0) 
        start_noise = np.mean(learned_noise)
        print(f"      ✅ Baseline Found: Length={start_length_scale}, Noise={start_noise:.4f}")
    
    # 3. SPLITTER LOOP
    if method == 'LOFO':
        cv = LeaveOneGroupOut()
    elif method == 'KFold':
        # 'group' mode requires discrete groups. If KFold (random), force global or point.
        if optimization_mode == 'group':
            print("   ⚠️  NOTE: 'group' mode requires LOFO. Switching to 'global' for KFold.")
            optimization_mode = 'global'
        n_splits = int(100 / k_fold_data_percent)
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    y_preds = []
    y_true = []
    y_sigmas = []
    learned_local_ls = [] 
    
    samples_processed = 0
    ignored_count = 0
    
    # Loop over Folds/Floats
    for i, (train_idx, test_idx) in enumerate(cv.split(X_scaled, y_scaled, groups=groups)):
        if max_samples and samples_processed >= max_samples:
            break
        
        # Subsample test set
        points_needed = max_samples - samples_processed if max_samples else len(test_idx)
        n_take = min(len(test_idx), points_needed)
        if n_take < len(test_idx):
             current_test_idx = np.random.choice(test_idx, size=n_take, replace=False)
        else:
             current_test_idx = test_idx

        # -----------------------------------------------------------
        # STRATEGY: GROUP OPTIMIZATION (Hybrid Mode)
        # -----------------------------------------------------------
        current_ls = start_length_scale
        current_noise = start_noise
        
        if optimization_mode == 'group':
            # 1. Pick up to 3 random representative points from this float/group
            sample_size = min(3, len(current_test_idx))
            sample_indices = np.random.choice(current_test_idx, size=sample_size, replace=False)
            
            group_ls_list = []
            group_noise_list = []
            
            # 2. Optimize on just these 3 points to "Learn the Float's Physics"
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                
                for s_idx in sample_indices:
                    # Geometry
                    target_pt_rad = X_rad[s_idx].reshape(1, -1)
                    train_subset_rad = X_rad[train_idx]
                    dists = haversine_distances(train_subset_rad, target_pt_rad).flatten()
                    neighbor_mask = dists < radius_rad
                    valid_train_indices = train_idx[neighbor_mask]
                    
                    if len(valid_train_indices) < min_neighbors:
                        continue
                    
                    # Local Bounds logic
                    avg_scale_km = np.mean(phys_scale_X) * 111.0
                    radius_scaled = radius_km / avg_scale_km
                    upper_bound = max(1.0, radius_scaled * 2.0)

                    # Optimize
                    X_loc = X_scaled[valid_train_indices]
                    y_loc = y_scaled[valid_train_indices]
                    k = ConstantKernel(1.0) * \
                        RBF(length_scale=start_length_scale, length_scale_bounds=(0.05, upper_bound)) + \
                        WhiteKernel(noise_level=start_noise)
                    
                    gp_opt = GaussianProcessRegressor(kernel=k, n_restarts_optimizer=0)
                    gp_opt.fit(X_loc, y_loc)
                    
                    group_ls_list.append(gp_opt.kernel_.k1.k2.length_scale)
                    group_noise_list.append(gp_opt.kernel_.k2.noise_level)
            
            # 3. Average them to get the parameters for this entire float
            if len(group_ls_list) > 0:
                current_ls = np.mean(group_ls_list, axis=0)
                current_noise = np.mean(group_noise_list)

        # -----------------------------------------------------------
        # PREDICTION LOOP (Window by Window)
        # -----------------------------------------------------------
        for t_idx in current_test_idx:
            samples_processed += 1
            
            # A. Neighbors
            target_pt_rad = X_rad[t_idx].reshape(1, -1)
            target_feature = X_scaled[t_idx].reshape(1, -1)
            train_subset_rad = X_rad[train_idx]
            dists = haversine_distances(train_subset_rad, target_pt_rad).flatten()
            
            neighbor_mask = dists < radius_rad
            valid_train_indices = train_idx[neighbor_mask]
            
            if len(valid_train_indices) < min_neighbors:
                ignored_count += 1
                continue 
            
            X_local = X_scaled[valid_train_indices]
            y_local = y_scaled[valid_train_indices]
            
            # B. Kernel Setup
            if optimization_mode == 'point':
                # Mode A: Re-Optimize every point (Scientific)
                optimizer_setting = 0
                bounds_setting = (0.05, max(1.0, (radius_km/(np.mean(phys_scale_X)*111.0))*2.0))
                # Use Global as start, but allow optimization
                ls_use = start_length_scale
                noise_use = start_noise
                
            else:
                # Mode B ('group') or C ('global'): Use FIXED parameters
                # We use the 'current_ls' we calculated above (either from group avg or global)
                optimizer_setting = None
                bounds_setting = "fixed"
                ls_use = current_ls
                noise_use = current_noise
            
            # C. Fit & Predict
            k = ConstantKernel(1.0, constant_value_bounds="fixed") * \
                RBF(length_scale=ls_use, length_scale_bounds=bounds_setting) + \
                WhiteKernel(noise_level=noise_use, noise_level_bounds=bounds_setting)
            
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                gp = GaussianProcessRegressor(kernel=k, optimizer=optimizer_setting, alpha=0.0)
                gp.fit(X_local, y_local)
            
            pred, std = gp.predict(target_feature, return_std=True)
            y_preds.append(pred[0])
            y_sigmas.append(std[0])
            y_true.append(y_scaled[t_idx])
            
            # Track what we used
            if optimization_mode == 'point':
                learned_local_ls.append(np.mean(gp.kernel_.k1.k2.length_scale))
            else:
                learned_local_ls.append(np.mean(current_ls))

        print(f"   Samples processed: {samples_processed}...", end='\r')

    # 4. SCORING
    y_preds = np.array(y_preds)
    y_true = np.array(y_true)
    y_sigmas = np.array(y_sigmas)
    
    if len(y_preds) == 0:
        return np.array([])

    z_scores = (y_true - y_preds) / y_sigmas
    y_true_c = scaler_y.inverse_transform(y_true.reshape(-1,1)).flatten()
    y_pred_c = scaler_y.inverse_transform(y_preds.reshape(-1,1)).flatten()
    rmse = np.sqrt(np.mean((y_true_c - y_pred_c)**2))
    rms_rel_error = np.sqrt(np.mean(((y_pred_c - y_true_c) / (y_true_c + 1e-9))**2))
    
    print(f"\n✅ RESULTS ({method}):")
    print(f"   Avg Local LS:        {np.mean(learned_local_ls):.2f} (scaled)")
    print(f"   RMSE (Valid):        {rmse:.3f} °C")
    print(f"   Rel. Error (RMSRE):  {rms_rel_error:.4f}")
    print(f"   Mean Z:              {np.mean(z_scores):.3f}")
    print(f"   Std Z:               {np.std(z_scores):.3f}")
    
    return z_scores




def produce_kriging_map(
    df: pd.DataFrame,
    grid_lat: np.ndarray,
    grid_lon: np.ndarray,
    grid_time: np.ndarray,
    target_col: str = 'temp',
    radius_km: float = 300,
    min_neighbors: int = 5,
    final_length_scale: float | np.ndarray = 1.0,
    final_noise: float = 0.1,
    is_3d: bool = True,
    time_buffer: int = 60,
) -> xr.Dataset:
    """
    PHASE 3: PRODUCTION MAPPER (The Generator).

    TO DO: IF YOU WANT TO KEEP USING THIS CODE (WHICH WORKS WITH LOARD_ARGO_DATA_ADVANCED,
      OR POSSIBLY TAKES OUTPUT FROM ArgoHeatContentDataCollider.estimate_ohc_from_raw_bins()), BEST
      LOOK INTO ADDING COASTLINES WITH THE HELP OF ARGOPY. ALTERNATIVELY, WE COULD MAKE ANOTHER
      FUNCTION THAT FORMS A NETCDF VIEWER.


    Generates a continuous Gridded Map (NetCDF/Xarray) from sparse Argo data
    using the "Fixed Kernel" parameters tuned in the Validation phase. DOES NOT
    INCLUDE COASTLINES YET.

    TAKES OUTPUT FROM load_argo_data_advanced()



    -------------------------------------------------------------------------
    STRATEGY: "Integrate First, Map Second"
    -------------------------------------------------------------------------
    Instead of 4D Kriging (Lat, Lon, Depth, Time), we rely on the user passing
    pre-integrated layers (e.g., 'ohc_source'). This allows us to map each
    physical layer with its own unique correlation length (e.g., Surface = Chaotic,
    Deep = Smooth).

    PARAMETERS:
    -----------
    df : pd.DataFrame
        Input data. MUST contain:
        - 'lat', 'lon' : Spatial coordinates (degrees).
        - 'time_days'  : Numeric time (e.g., days since start).
        - target_col   : The variable to interpolate (e.g., 'ohc_source').

    grid_lat, grid_lon : 1D arrays
        The spatial mesh you want to produce (e.g., np.arange(30, 40, 0.5)).

    grid_time : 1D array
        The time steps you want to produce (must match units of 'time_days').

    target_col : str
        The specific column in 'df' to map (e.g. 'ohc_response').

    radius_km : float
        The "Horizon" of the model. Points further than this are ignored
        to save compute time. (Standard: ~300km).

    final_length_scale : float or array-like
        The physical correlation length (in SIGMAS) you found during validation.
        Can be a scalar (isotropic) or an array matching dimensions (anisotropic).

    final_noise : float
        The noise floor (uncertainty) you found during validation.
        (e.g., 0.1).

    is_3d : bool
        If True, includes 'time_days' in the distance calculation.

    time_buffer: int
        Number of days we are including in each time data point in our trend. Basically a time_buffer number of days
        will be combined to make a monthly map for us to study trends. This buffer smooths out our kriged fields. If
        you set this number too small, any time a float enters the window, there will be a sharp spike in the field
        and in the uncertainty. Too large and you're wasting computational power. We are expecting long correlation times
        for climate scale behavior, so the default is 60 days
    RETURNS:
    --------
    xr.Dataset
        A 3D Xarray (Time, Lat, Lon) containing:
        - 'temp' (Prediction)
        - 'uncertainty' (Standard Deviation / Error Bars)
    """

    # ---------------------------------------------------------
    # 1. SETUP & SCALING
    # ---------------------------------------------------------
    # We must scale inputs so Lat (deg), Lon (deg), and Time (days) 
    # are treated equally by the isotropic kernel.
    feature_cols = ['lat', 'lon', 'time_days'] if is_3d else ['lat', 'lon']
    
    print(f"\n🗺️ STARTING PRODUCTION MAPPING for '{target_col}'...")
    if np.ndim(final_length_scale) == 0:
        print(f"   Using Kernel: Length={final_length_scale:.3f} (Sigmas), Noise={final_noise:.3f}")
    else:
        print(f"   Using Kernel: Length={final_length_scale} (Sigmas), Noise={final_noise:.3f}")
    
    X = df[feature_cols].values
    y = df[target_col].values
    
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    # Fit the scaler on ALL data to establish the global coordinate system
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    # Pre-calculate radians for Lat/Lon to use fast Haversine distance later
    # (Only needed for the spatial dimensions 0 and 1)
    X_rad_space = np.radians(X[:, :2]) 
    radius_rad = radius_km / 6371.0  # Convert km to Earth Radians
    
    # ---------------------------------------------------------
    # 2. DEFINE THE PHYSICS (THE KERNEL)
    # ---------------------------------------------------------
    # We use a FIXED kernel. We do NOT optimize (fit) inside the loop.
    # The parameters (length_scale, noise) are hard-coded from your Validation results.
    # optimizer=None ensures the model doesn't try to "re-learn" physics at every pixel.
    k = ConstantKernel(1.0, "fixed") * \
        RBF(length_scale=final_length_scale, length_scale_bounds="fixed") + \
        WhiteKernel(noise_level=final_noise, noise_level_bounds="fixed")
    
    # ---------------------------------------------------------
    # 3. PREPARE THE OUTPUT GRID
    # ---------------------------------------------------------
    shape = (len(grid_time), len(grid_lat), len(grid_lon))
    map_mean = np.full(shape, np.nan) # The Prediction Map
    map_std = np.full(shape, np.nan)  # The Uncertainty Map
    
    total_slices = len(grid_time)
    
    # ---------------------------------------------------------
    # 4. THE MAIN LOOP (Time -> Space)
    # ---------------------------------------------------------
    for t_i, t_val in enumerate(grid_time):
        
        # --- OPTIMIZATION A: TEMPORAL FILTER ---
        # Instead of searching the entire dataset for every pixel, 
        # we first grab only floats that exist near this time step.
        # This reduces the matrix size from N=10,000 to N=200, making it fast.
        
        if is_3d:
            # We filter for data within +/- 60 days (default) (2 months) of the target date.
            # Why 60? It's a safe buffer. The kernel (length_scale) will naturally 
            # downweight points far away in time, but we hard-cut them here for speed.
            time_col_idx = 2
            # Note: We must look at RAW time (X[:,2]) not scaled X_scaled yet
            time_mask = np.abs(X[:, time_col_idx] - t_val) < time_buffer
            
            # If no data exists in this window, skip the whole month (leave as NaNs)
            if np.sum(time_mask) < min_neighbors:
                print(f"   Skipping Slice {t_i+1}/{total_slices} (Not enough data)...", end='\r')
                continue
                
            X_subset = X_scaled[time_mask]
            y_subset = y_scaled[time_mask]
            X_rad_subset = X_rad_space[time_mask]
        else:
            # 2D Mode: Use all data (Climatology)
            X_subset = X_scaled
            y_subset = y_scaled
            X_rad_subset = X_rad_space

        # Loop through Space (Lat/Lon)
        for lat_i, lat_val in enumerate(grid_lat):
            for lon_i, lon_val in enumerate(grid_lon):
                
                # --- OPTIMIZATION B: SPATIAL FILTER ---
                # Use Haversine distance to find neighbors within radius_km
                target_rad = np.radians([[lat_val, lon_val]])
                dists = haversine_distances(X_rad_subset, target_rad).flatten()
                
                # Create the local neighborhood mask
                mask = dists < radius_rad
                
                # If this pixel is in a "Void" (no nearby floats), leave it as NaN.
                # This explicitly identifies the "Observationally Opaque" regions.
                if np.sum(mask) < min_neighbors:
                    continue
                
                # --- THE KRIGING STEP ---
                # 1. Prepare Target Point (Lat, Lon, Time) scaled to global norms
                coords = [lat_val, lon_val, t_val] if is_3d else [lat_val, lon_val]
                target_scaled = scaler_X.transform([coords])
                
                # 2. Instantiate GP with FIXED Physics
                gp = GaussianProcessRegressor(kernel=k, optimizer=None, alpha=0.0)
                
                # 3. Fit ONLY to the local neighborhood (Subset of Subset)
                gp.fit(X_subset[mask], y_subset[mask])
                
                # 4. Predict
                pred, std = gp.predict(target_scaled, return_std=True)
                
                # 5. Inverse Transform (Back to real units: Joules or Deg C)
                # Note: We must handle scaler shapes carefully
                map_mean[t_i, lat_i, lon_i] = scaler_y.inverse_transform([[pred[0]]])[0][0]
                
                # Uncertainty scales linearly, so we multiply by the scaler's scale factor
                map_std[t_i, lat_i, lon_i] = std[0] * scaler_y.scale_[0]
        
        # Progress Bar
        print(f"   Mapped Slice {t_i+1}/{total_slices} (Time={t_val:.0f})...", end='\r')

    print("\n✅ Mapping Complete.")
    
    # ---------------------------------------------------------
    # 5. EXPORT TO XARRAY
    # ---------------------------------------------------------
    # We package the 3D numpy arrays into a labelled Data Cube
    return xr.Dataset(
        data_vars={
            target_col: (["time", "lat", "lon"], map_mean),
            f"{target_col}_uncert": (["time", "lat", "lon"], map_std)
        },
        coords={
            "time": grid_time,
            "lat": grid_lat,
            "lon": grid_lon
        },
        attrs={
            "description": f"Kriged Map of {target_col}",
            "kernel_length_scale": final_length_scale,
            "kernel_noise": final_noise,
            "units": "Joules/m^2" if "ohc" in target_col else "degC"
        }
    )




"""
FOLLOWING CODE IS FOR PERFORMING A ROLLING WINDOW ANALYSIS IN TIME. THIS GETS US 
CORRELATIONS IN LATITUDE AND LONGITUDE THAT DEPEND ON TIME
"""


"""

PIPELINE: TAKES OUTPUT FROM ArgoHeatContentDataCollider.estimate_ohc_from_raw_bins(). 

Feeds into ag.plot_kriging_snapshot()
    Performs a "Rolling Window" Gaussian Process analysis to assess how ocean physics 
    (spatial correlation) and model reliability change over time.
    
    This function is compatible with both RAW profile data (lat/lon) and BINNED 
    OHC data (lat_bin/lon_bin). It slides a time window across the dataset, learning
    local physics (Length Scales) and calibrating uncertainty (Noise).

    Parameters
    ----------
    df : pd.DataFrame
        The master dataset. Must contain columns corresponding to feature_cols, target_col, 
        and time_col. 
    
    feature_cols : list of str, default=['lat_bin', 'lon_bin']
        The dimensions used to calculate similarity (distance).
        - If input is raw data: Use ['lat', 'lon']
        - If input is binned OHC: Use ['lat_bin', 'lon_bin']
        *NOTE*: The function attempts to auto-detect. If 'lat_bin' is requested but missing,
        it will look for 'lat' automatically.
        
    target_col : str, default='ohc_per_m'
        The variable to be mapped/interpolated.
        - For OHC analysis: 'ohc' or 'ohc_per_m'
        - For Temperature: 'temp'
        
    time_col : str, default='time_bin'
        The column used to SLICE the data into rolling windows.
        *NOTE*: If 'time_bin' is requested but missing, it checks for 'time_days'.
        
    k_fold_data_percent : float, default=10
        The percentage of data in each window to hide from the model for validation.
        (e.g., 10 means 10% of points are Test set, 90% are Training set).
        
    auto_tune : bool, default=True
        - True: The GP optimizer is allowed to find the best length_scale and noise_level 
          (Maximum Likelihood Estimation).
        - False: The model is forced to use the manual length_scale_val and noise_val. 
          (Use this to test if a fixed physics model holds up over time).
          
    tune_subsample_frac : float, default=0.1
        (Not currently used in this version but kept for consistency) Fraction of data used for tuning.
        
    tune_iterations : int, default=5
        Number of times to restart the optimizer to avoid local minima. 
        Maps to 'n_restarts_optimizer'.
        
    length_scale_val : float or list, default=1.0
        - If auto_tune=True: This is the starting guess for the optimizer.
        - If auto_tune=False: This is the fixed, hard-coded length scale used for all windows.
          If providing a list, must match len(feature_cols).
          
    noise_val : float, default=0.1
        - If auto_tune=True: This is the starting guess for the noise level (variance).
        - If auto_tune=False: This is the fixed noise level.
        
    window_size_days : int, default=90
        The duration of data included in one analysis block.
        (e.g., 90 days captures a seasonal snapshot).
        
    step_size_days : int, default=30
        How far to slide the window forward for the next step.
        (e.g., 30 days means we produce monthly updates).
        
    auto_calibrate : bool, default=True
        If True, enables the "Feedback Loop". If the model is over/under-confident 
        (Z-score outside bounds), it adjusts the noise parameter and re-fits 
        to ensure reliable error bars.
        
    target_z_bounds : tuple, default=(0.9, 1.1)
        The "Goldilocks Zone" for the Standard Deviation of Z-scores.
        - Ideal is 1.0. 
        - < 0.9 means the model is paranoid (errors too big).
        - > 1.1 means the model is arrogant (errors too small).
        
    target_rmsre : float, default=0.05
        The target Root Mean Squared Relative Error (e.g., 0.05 = 5% error).
        Used to flag "Low Quality" windows in the output.
        
    max_adjust_steps : int, default=3
        Maximum number of calibration loops to run per window to prevent infinite cycles.

    Returns
    -------
    results_df : pd.DataFrame
        Summary statistics for each time window. Columns include:
        - 'rmse': Root Mean Square Error (Accuracy)
        - 'rmsre': Relative Error (Quality)
        - 'std_z': Reliability (Z-score)
        - 'scale_lat', 'scale_lon': The learned physical correlation lengths (in degrees).
        - 'noise_val': The calibrated noise level.
        
    cv_details : dict
        A dictionary keyed by the window center date (float).
        Values are DataFrames containing the raw True vs Predicted values for every test point.
        Useful for deep-dive statistical debugging (e.g., checking for bias).
    """
def analyze_rolling_correlations(
    df: pd.DataFrame,
    # --- DATA INPUTS ---
    feature_cols: list[str] = ['lat_bin', 'lon_bin'],
    target_col: str = 'ohc_per_m',
    time_col: str = 'time_bin',

    # --- VALIDATION STRATEGY ---
    k_fold_data_percent: float = 10,

    # --- OPTIMIZATION (HYPERPARAMETERS) ---
    auto_tune: bool = True,
    tune_subsample_frac: float = 0.1,
    tune_iterations: int = 5,
    length_scale_val: float | list[float] = 1.0,
    noise_val: float = 0.1,

    # --- ROLLING WINDOW CONFIG ---
    window_size_days: int = 90,
    step_size_days: int = 30,
    min_bins: int = 10,
    # Minimum number of spatial bins required to attempt a GP fit.
    # Windows below this threshold are skipped silently (no row
    # added to results_df). Default 10 preserves backward compatibility.
    # Raise to ~80 to enforce a statistical floor and discard
    # underdetermined windows (e.g. early-season sparse sampling)
    # where the GP has too few degrees of freedom to constrain
    # the kernel reliably.

    # --- AUTO-CALIBRATION (RELIABILITY CONTROL) ---
    auto_calibrate: bool = True,
    target_z_bounds: tuple[float, float] = (0.9, 1.1),
    target_rmsre: float = 0.05,
    max_adjust_steps: int = 3,

    # --- 3D SPATIO-TEMPORAL MODE ---
    mode: str = '2D',
    # '2D': original lat/lon only (default, backward-compatible).
    # '3D': appends time_days as a third GP dimension.
    #       The time coordinate is normalized per rolling window
    #       so that window center = 0 and edges = ±1.
    kernel_type: str = 'rbf',
    # 'rbf'      : Squared Exponential / RBF kernel (default).
    #              Infinitely differentiable; assumes smooth fields.
    # 'matern0.5': Exponential kernel (Matern nu=0.5).
    #              Once differentiable; allows sharper fronts.
    #              Both options produce identical output columns,
    #              so you can call this function twice with different
    #              kernel_type values and compare results_df directly.
    spatial_ls_upper_bound: float = 5,
    # Upper bound (in StandardScaler-normalized units) on the spatial
    # length scales that the optimizer is allowed to find.
    # Default 5 matches the historical setting for the Skin Layer.
    # For deeper layers (e.g. Background 500–1000m) where spatial
    # coherence is physically larger, pass a higher value (e.g. 10)
    # to prevent the optimizer saturating at the bound wall, which
    # causes artificially compressed anisotropy ratios.
    time_ls_bounds_days: tuple[float, float] = (2.0, 30.0),
    # Physical lower/upper bound (in days) on the time length scale
    # that the optimizer is allowed to find. Only used in mode='3D'.
    # Lower bound (~2 days): prevents the model treating all obs as
    # temporally uncorrelated (faster than ocean adjustment timescales).
    # Raising this to ~15 days suppresses aliasing artifacts caused by
    # the 10-day Argo resurface cycle beating against the window step.
    # Upper bound (~30-45 days): prevents the model ignoring time
    # entirely and degenerating to a 2D spatial climatology.

    # --- GIBBS NON-STATIONARY KERNEL CONFIG ---
    # Only used when kernel_type='gibbs'. Dict of GibbsKernel
    # constructor kwargs; see GibbsKernel docstring for full key list.
    # Required keys: l_min_km, l_max_km, d_transition_init_km,
    # d_transition_bounds_km, k_steepness_init, k_steepness_bounds,
    # anisotropy_lat_lon_ratio, anisotropy_lat_lon_ratio_bounds.
    gibbs_params: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[float, pd.DataFrame]]:
    """
    Performs a "Rolling Window" Gaussian Process analysis to assess how ocean physics 
    (spatial correlation) and model reliability change over time.
    
    Compatible with output from 'estimate_ohc_from_raw_bins'.
    """
    #from sklearn.preprocessing import StandardScaler
    #from sklearn.model_selection import train_test_split
    #from sklearn.gaussian_process import GaussianProcessRegressor
    #from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel

    print("🕵️ STARTING ROLLING ANALYSIS")
    print(f"   Window: {window_size_days}d | Step: {step_size_days}d | Validation: {k_fold_data_percent}%")
    print(f"   Targets: RMSRE < {target_rmsre} | Std Z in {target_z_bounds}")
    
    # --- 1. SETUP TIMELINE ---
    if time_col not in df.columns:
        if 'time_days' in df.columns:
            print(f"   ⚠️ '{time_col}' not found. Using 'time_days' instead.")
            time_col = 'time_days'
        else:
            raise ValueError(f"Time column '{time_col}' not found in dataframe.")

    # --- NEW: DETECT FLOAT ID FOR AUDIT ---
    id_col = None
    for candidate in ['platform_number', 'wmo_id', 'float_id']:
        if candidate in df.columns:
            id_col = candidate
            break

    final_features = []
    for col in feature_cols:
        if col in df.columns:
            final_features.append(col)
        elif col.replace('_bin', '') in df.columns:
            alt_col = col.replace('_bin', '')
            print(f"   ⚠️ '{col}' not found. Using '{alt_col}' instead.")
            final_features.append(alt_col)
        else:
             raise ValueError(f"Feature column '{col}' not found in dataframe.")
    feature_cols = final_features

    t_min = df[time_col].min()
    t_max = df[time_col].max()
    history = []     
    cv_details = {}  
    
    current_t = t_min
    test_split_frac = k_fold_data_percent / 100.0
    
    # --- 2. MAIN ROLLING LOOP ---
    while current_t < t_max - (window_size_days/2):
        t_end = current_t + window_size_days
        mask = (df[time_col] >= current_t) & (df[time_col] < t_end)
        df_slice = df[mask].copy()
        
        if len(df_slice) < min_bins:
            # This window has fewer spatial bins than the minimum threshold.
            # Fitting a GP here would produce unreliable kernel estimates
            # (underdetermined: too few spatial constraints for the optimizer).
            # Skip silently — no row is added to results_df for this window.
            current_t += step_size_days
            continue
            
        # --- FEATURE ASSEMBLY & SCALING ---
        # In 3D mode we extend the feature set with a time coordinate.
        # The spatial columns use a StandardScaler (center + normalize by std dev).
        # The time column uses a window-relative normalization: the window center
        # maps to 0 and the window edges map to ±1. This keeps the time coordinate
        # dimensionless and decoupled from the spatial scale, regardless of units.
        # The two scalers are kept separate so we can recover physical length scales
        # after optimization (spatial: multiply by scaler_X.scale_; time: multiply
        # by half_window).

        spatial_cols = list(feature_cols)  # resolved spatial column names for this window
        window_center = current_t + window_size_days / 2.0

        if mode == '3D':
            # Find the time column available in df_slice. Prefer 'time_days'; fall
            # back to time_col (the rolling-window time column, e.g. 'time_bin').
            time_dim_col = None
            for candidate in ['time_days', time_col]:
                if candidate in df_slice.columns and candidate not in spatial_cols:
                    time_dim_col = candidate
                    break
            if time_dim_col is None:
                raise ValueError(
                    f"mode='3D' requires a time column in df_slice. "
                    f"Tried 'time_days' and '{time_col}'. "
                    f"Columns available: {list(df_slice.columns)}"
                )
            all_feature_cols = spatial_cols + [time_dim_col]
        else:
            time_dim_col = None
            all_feature_cols = spatial_cols

        y = df_slice[target_col].values
        scaler_y = StandardScaler()
        y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

        if kernel_type == 'gibbs':
            # Gibbs path: skip StandardScaler. Project lat/lon to local km centred
            # at the window centroid so GibbsKernel receives coordinates in the same
            # physical units (km) as its lengthscale params (l_min_km, l_max_km).
            # Requires 'dist_to_coast_km' column — appended as the auxiliary last col.
            if 'dist_to_coast_km' not in df_slice.columns:
                raise ValueError(
                    "kernel_type='gibbs' requires column 'dist_to_coast_km' in the "
                    "input dataframe. Confirm it was computed during ingestion."
                )
            lat_centre = df_slice[spatial_cols[0]].mean()
            lon_centre = df_slice[spatial_cols[1]].mean()
            lat_km, lon_km = _lonlat_to_local_km(
                df_slice[spatial_cols[0]].values,
                df_slice[spatial_cols[1]].values,
                lat_centre, lon_centre,
            )
            X_spatial_scaled = np.column_stack([lat_km, lon_km])
            scaler_X = None        # sentinel; gibbs path never inverse-transforms spatial
            phys_scale_spatial = None
            dist_col = df_slice['dist_to_coast_km'].values
        else:
            # Matern / RBF path: StandardScaler over lat/lon.
            X_spatial = df_slice[spatial_cols].values
            scaler_X = StandardScaler()
            X_spatial_scaled = scaler_X.fit_transform(X_spatial)
            phys_scale_spatial = scaler_X.scale_
            dist_col = None

        if mode == '3D':
            # Time normalization: (t - window_center) / half_window ∈ [-1, +1].
            half_window = window_size_days / 2.0
            time_raw = df_slice[time_dim_col].values
            time_scaled = (time_raw - window_center) / half_window
            X_scaled = np.column_stack([X_spatial_scaled, time_scaled])
            if phys_scale_spatial is not None:
                phys_scale_X = np.append(phys_scale_spatial, half_window)
            else:
                phys_scale_X = None  # not used on gibbs path
        else:
            X_scaled = X_spatial_scaled
            phys_scale_X = phys_scale_spatial

        # Gibbs: append dist_to_coast_km as the auxiliary final column.
        # GibbsKernel reads X[:, -1] for lengthscale evaluation, never differences it.
        if kernel_type == 'gibbs':
            X_scaled = np.column_stack([X_scaled, dist_col])
        
        if len(df_slice) < 20:
             if len(df_slice) < 5:
                 current_t += step_size_days
                 continue
             X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.5, random_state=42)
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y_scaled, 
                test_size=test_split_frac, 
                random_state=42
            )
        
        # --- 3. CONFIGURE KERNEL ---
        # Bounds are in SCALED (dimensionless) units throughout.
        # spatial_ls_upper_bound is passed in from the caller; default 5 is the
        # historical Skin Layer setting. Callers for deeper layers should increase
        # this to allow the optimizer to find larger true correlation scales.
        if auto_tune:
            spatial_l_bounds = (1e-2, spatial_ls_upper_bound)
            n_bounds = (1e-5, 1e1)
            optimizer_restarts = tune_iterations
        else:
            spatial_l_bounds = "fixed"
            n_bounds = "fixed"
            optimizer_restarts = 0

        # Build the initial length-scale vector. One entry per spatial feature.
        if isinstance(length_scale_val, list):
            ls_init = list(length_scale_val)
        else:
            ls_init = [length_scale_val] * len(spatial_cols)

        if mode == '3D':
            # Append an initial time length scale of 1.0 (normalized units).
            # The optimizer will move it within time_ls_bounds_days below.
            # If auto_tune=False, this fixed 1.0 means one half-window of memory.
            ls_init = ls_init + [1.0]

        # Build per-dimension bounds for the optimizer.
        # In 3D mode, the time dimension gets tighter physical-day bounds converted
        # to normalized units: l_t_normalized = l_t_days / half_window.
        if mode == '3D' and auto_tune:
            half_window = window_size_days / 2.0
            t_lo = time_ls_bounds_days[0] / half_window  # e.g. 2/45 ≈ 0.044 for W=90
            t_hi = time_ls_bounds_days[1] / half_window  # e.g. 30/45 ≈ 0.667 for W=90
            l_bounds = [spatial_l_bounds] * len(spatial_cols) + [(t_lo, t_hi)]
        else:
            # 2D mode, or 3D with auto_tune=False (all bounds "fixed").
            l_bounds = spatial_l_bounds

        def _build_kernel(
            ls: float | list[float] | None,
            n_level: float,
            ls_bnd: str | tuple[float, float],
            n_bnd: str | tuple[float, float],
        ) -> Kernel:
            # Kernel factory. Captures kernel_type and gibbs_params from outer scope.
            # gibbs: non-stationary GibbsKernel (ignores ls/ls_bnd; uses gibbs_params).
            # matern0.5: exponential, sharper fronts. rbf: smooth squared-exponential.
            if kernel_type == 'gibbs':
                gp_kw = dict(gibbs_params or {})
                gp_kw['mode'] = mode
                # window_size_days is derived from this window, not user-configurable
                # via gibbs_params -- always set explicitly so GibbsKernel's dt-to-days
                # conversion matches the time_scaled normalization actually used to
                # build X (see analyze_rolling_correlations' time_scaled assignment).
                gp_kw['window_size_days'] = window_size_days
                if mode == '3D' and time_ls_bounds_days is not None:
                    gp_kw.setdefault('time_ls_bounds_days', tuple(time_ls_bounds_days))
                    gp_kw.setdefault(
                        'time_ls_init_days', 0.5 * (time_ls_bounds_days[0] + time_ls_bounds_days[1])
                    )
                spatial_kernel = GibbsKernel(**gp_kw)
            elif kernel_type == 'matern0.5':
                spatial_kernel = Matern(length_scale=ls, length_scale_bounds=ls_bnd, nu=0.5)
            else:
                spatial_kernel = RBF(length_scale=ls, length_scale_bounds=ls_bnd)
            return (ConstantKernel(1.0, constant_value_bounds="fixed") *
                    spatial_kernel +
                    WhiteKernel(noise_level=n_level, noise_level_bounds=n_bnd))

        k = _build_kernel(ls_init, noise_val, l_bounds, n_bounds)
        if kernel_type == 'gibbs':
            # GibbsKernel does not support eval_gradient=True — must use _gibbs_optimizer.
            gp = GaussianProcessRegressor(
                kernel=k, optimizer=_gibbs_optimizer,
                n_restarts_optimizer=optimizer_restarts, alpha=0.0,
            )
        else:
            gp = GaussianProcessRegressor(
                kernel=k, n_restarts_optimizer=optimizer_restarts, alpha=0.0,
            )

        try:
            # --- 4. INITIAL FIT ---
            gp.fit(X_train, y_train)

            # --- 5. AUTO-CALIBRATION LOOP ---
            should_calibrate = auto_calibrate and auto_tune
            best_rmsre = 999.0
            best_std_z = 999.0

            # Gibbs has no single length_scale attr; guard to avoid AttributeError.
            if kernel_type == 'gibbs':
                current_length_scale = None
            else:
                current_length_scale = gp.kernel_.k1.k2.length_scale
            current_noise = gp.kernel_.k2.noise_level
            steps_to_run = max_adjust_steps + 1 if should_calibrate else 1
            
            for step in range(steps_to_run):
                y_pred, y_std = gp.predict(X_test, return_std=True)
                y_pred_phys = scaler_y.inverse_transform(y_pred.reshape(-1,1)).flatten()
                y_test_phys = scaler_y.inverse_transform(y_test.reshape(-1,1)).flatten()
                y_std_phys = y_std * scaler_y.scale_[0] 
                
                epsilon = 1e-9 
                rel_error_vector = (y_pred_phys - y_test_phys) / (y_test_phys + epsilon)
                rmsre = np.sqrt(np.mean(rel_error_vector**2))
                
                z_scores = (y_test_phys - y_pred_phys) / (y_std_phys + epsilon)
                std_z = np.std(z_scores)
                
                z_ok = (std_z >= target_z_bounds[0]) and (std_z <= target_z_bounds[1])
                
                if (z_ok) or (step == steps_to_run - 1):
                    best_rmsre = rmsre
                    best_std_z = std_z
                    break
                
                correction_factor = np.clip(std_z**2, 0.5, 2.0)
                new_noise = current_noise * correction_factor
                current_noise = new_noise
                
                # Re-build with fixed spatial params; only noise changes.
                # Gibbs path passes None for ls (ignored by _build_kernel on gibbs branch).
                k_calibrated = _build_kernel(current_length_scale, new_noise, "fixed", "fixed")
                if kernel_type == 'gibbs':
                    gp = GaussianProcessRegressor(
                        kernel=k_calibrated, optimizer=_gibbs_optimizer, alpha=0.0,
                    )
                else:
                    gp = GaussianProcessRegressor(kernel=k_calibrated, optimizer=None, alpha=0.0)
                gp.fit(X_train, y_train)
            
            # --- 6. RECORD RESULTS, FLOAT AUDIT, & ANISOTROPY ---
            n_bins = len(df_slice)
            n_floats = df_slice[id_col].nunique() if id_col else "???"

            record = {
                'window_start': current_t,
                'window_center': window_center,
                'rmsre': best_rmsre,
                'std_z': best_std_z,
                'noise_val': current_noise,
                'n_bins': n_bins,
                'n_floats': n_floats,
                # lml: log-marginal-likelihood of the final fitted GP on this
                # window's (standardised) training data. Lets the d_0 sweep compare
                # the free-fit optimum against fits with d_0 clamped elsewhere:
                # a near-flat LML over d_0 means the data cannot identify d_0.
                'lml': gp.log_marginal_likelihood_value_,
            }

            if kernel_type == 'gibbs':
                # Record learned sigmoid params from the fitted GibbsKernel.
                # gp.kernel_ = ConstantKernel * GibbsKernel + WhiteKernel
                # so the GibbsKernel is at kernel_.k1.k2.
                fitted_gibbs = gp.kernel_.k1.k2
                record['d_transition_km'] = fitted_gibbs._d0
                record['k_steepness'] = fitted_gibbs._k
                record['time_ls_days'] = fitted_gibbs._time_ls if mode == '3D' else np.nan
                # anisotropy_ratio: learned value from optimizer (same column name as
                # the matern/rbf path so downstream comparisons are column-compatible).
                record['anisotropy_ratio'] = fitted_gibbs._anisotropy_ratio
                # Temporal scale: use the learned time_ls (days) so the temporal
                # persistence plot renders. Same physical units as the Matérn path.
                if mode == '3D' and time_dim_col is not None:
                    record[f'scale_{time_dim_col}'] = fitted_gibbs._time_ls
                # Spatial scale columns: store effective lengthscale evaluated at the
                # window-median dist_to_coast converted to degrees. plot_kriging_snapshot
                # reads scale_lat_bin / scale_lon_bin to reconstruct a proxy GP for
                # visualization — NaN causes empty plots, so we provide a representative value.
                median_dist = float(np.median(dist_col))
                l_lat_eff_km = float(fitted_gibbs._sigmoid_lengthscale(np.array([median_dist]))[0])
                l_lon_eff_km = l_lat_eff_km / fitted_gibbs._anisotropy_ratio
                DEG_TO_KM = 111.0
                cos_lat = float(np.cos(np.radians(df_slice[spatial_cols[0]].mean())))
                record[f'scale_{spatial_cols[0]}'] = l_lat_eff_km / DEG_TO_KM
                record[f'scale_{spatial_cols[1]}'] = l_lon_eff_km / (DEG_TO_KM * cos_lat)
            else:
                # Matern / RBF path: recover physical length scales from scaled units.
                learned_ls_phys = current_length_scale * phys_scale_X
                for i, col in enumerate(all_feature_cols):
                    record[f'scale_{col}'] = learned_ls_phys[i]

                # Anisotropy ratio = Lat_Scale / Lon_Scale.
                lat_key = next((c for c in all_feature_cols if 'lat' in c), None)
                lon_key = next((c for c in all_feature_cols if 'lon' in c), None)
                if lat_key and lon_key:
                    record['anisotropy_ratio'] = (
                        record[f'scale_{lat_key}'] / record[f'scale_{lon_key}']
                    )
                else:
                    record['anisotropy_ratio'] = np.nan

            history.append(record)

            # --- 7. PRINT STATUS ---
            icon_z = "✅" if (best_std_z >= target_z_bounds[0] and best_std_z <= target_z_bounds[1]) else "⚠️"
            icon_qual = "✅" if best_rmsre <= target_rmsre else "❌"

            print(f"   Window {int(current_t)}-{int(t_end)}: {icon_qual} RMSRE={best_rmsre:.3%} | "
                  f"{icon_z} Z={best_std_z:.2f} | Bins={n_bins} | Floats={n_floats} | "
                  f"Ratio={record['anisotropy_ratio']:.2f}")
        except Exception as e:
            print(f"   ❌ Fit Failed for window {int(current_t)}: {e}")
            
        current_t += step_size_days

    results_df = pd.DataFrame(history)
    return results_df, cv_details




def plot_kriging_snapshot(
    df_raw: pd.DataFrame,
    results_df: pd.DataFrame,
    target_date: float,
    # --- CONFIG ---
    feature_cols: list[str] = ['lat_bin', 'lon_bin'],  # Must match what you ran analysis with
    target_col: str = 'ohc_per_m',
    time_col: str = 'time_bin',  # The column name in df_raw
    window_size_days: float = 90,
    grid_res: float = 0.5,
    cmap: str = 'magma_r',
    # --- LABEL CONFIG ---
    # units_label: SI unit string shown on colorbars.
    # If None, auto-detected: ohc_per_m -> J/m², temperature -> °C.
    # time_epoch: the reference date (datetime.date) that window_center
    # is measured from. Used to convert numeric center to a readable
    # "Month YYYY" string for the plot title.
    units_label: str | None = None,
    time_epoch: dt.date | None = None,
) -> plt.Figure | None:
    """
    PIPELINE: TAKES OUTPUT FROM ArgoGPR.analyze_rolling_correlations()

    Diagnostic Tool: Reconstructs a GP model for a specific date using TUNED parameters
    and plots a spatial map with error bars.

    Unlike 'produce_kriging_map' (which uses a moving neighborhood for mass production),
    this function performs 'Windowed Global Kriging'. It fits a single GP to ALL data
    in the time window. This is ideal for inspecting the physics and quality of your
    tuned parameters, but does not scale to thousands of points.

    Parameters:
    -----------
    df_raw : pd.DataFrame
        The full source dataset (must contain lat, lon, time, target).
    results_df : pd.DataFrame
        The output of 'analyze_rolling_correlations'. Used to look up the
        optimal Length Scales and Noise for the specific date.
    target_date : float
        The specific time (in days) you want to visualize. The function finds
        the closest analysis window in results_df.
    grid_res : float
        Resolution of the output map in degrees (e.g., 0.5 deg).
    feature_cols : list[str]
        [lat, lon] columns in degrees, same order as in the analysis.
    target_col : str
        The kriged field (e.g. ohc_per_m).
    time_col : str
        Time column of df_raw, in days (time_bin = days since 1999-01-01).
    window_size_days : float
        Width of the data slice around the window centre, in days.
    cmap : str
        Matplotlib colormap for the mean map.
    units_label, time_epoch :
        Colorbar unit string and window_center reference date (see the comments in the signature).

    Returns:
    --------
    plt.Figure | None
        The two-panel figure (mean and 1-sigma maps) for the caller to save and close, or None
        when the window has fewer than 10 points.
    """

    # ---------------------------------------------------------
    # 1. PARAMETER LOOKUP (The Bridge)
    # ---------------------------------------------------------
    # The results_df does not have 'time_days'. It has 'window_center'.
    # We find the row in results_df closest to the user's requested target_date.
    
    if 'window_center' not in results_df.columns:
        raise ValueError("results_df must contain 'window_center'. Did you run analyze_rolling_correlations?")

    # Calculate time distance to every analyzed window
    time_diffs = (results_df['window_center'] - target_date).abs()
    closest_idx = time_diffs.idxmin()
    best_params = results_df.loc[closest_idx]
    
    center_val = best_params['window_center']
    print("🎨 PLOTTING SNAPSHOT")
    print(f"   Target Date: {target_date}")
    print(f"   Using Tuned Window: {center_val:.1f} (Diff: {time_diffs.min():.1f} days)")
    
    # ---------------------------------------------------------
    # 2. SLICE RAW DATA (The "Time Capsule")
    # ---------------------------------------------------------
    # We slice df_raw using the 'time_col' (e.g. 'time_days') 
    # based on the window size centered at the parameter time.
    
    t_min = center_val - (window_size_days/2)
    t_max = center_val + (window_size_days/2)
    
    mask = (df_raw[time_col] >= t_min) & (df_raw[time_col] < t_max)
    df_window = df_raw[mask].copy()
    
    print(f"   Sliced {len(df_window)} points from {time_col} [{t_min:.0f} to {t_max:.0f}]")
    
    if len(df_window) < 10:
        print("   ❌ Not enough data in this window to plot.")
        return

    # ---------------------------------------------------------
    # 3. PREPARE GP & SCALING
    # ---------------------------------------------------------
    # We must replicate the exact scaling used during analysis
    X = df_window[feature_cols].values
    y = df_window[target_col].values
    
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    # ---------------------------------------------------------
    # 4. RECONSTRUCT KERNEL (Physical -> Math Units)
    # ---------------------------------------------------------
    # The GP needs "Scaled Lengths". The results_df has "Physical Lengths".
    # Logic: results_df has columns named f"scale_{col}" (e.g., scale_lat)
    
    learned_scales = []
    for i, col in enumerate(feature_cols):
        scale_col_name = f'scale_{col}'
        if scale_col_name not in best_params:
            raise KeyError(f"results_df is missing '{scale_col_name}'. Check your feature_cols.")
            
        phys_val = best_params[scale_col_name]
        data_std = scaler_X.scale_[i]
        
        # Convert back to optimizer units
        scaled_val = phys_val / data_std
        learned_scales.append(scaled_val)
        print(f"   Dim '{col}': Phys={phys_val:.2f} -> Scaled={scaled_val:.2f}")

    noise_val = best_params['noise_val']

    # Build Fixed Kernel (We do NOT re-fit/optimize parameters, we just use them)
    k = ConstantKernel(1.0, "fixed") * \
        RBF(length_scale=learned_scales, length_scale_bounds="fixed") + \
        WhiteKernel(noise_level=noise_val, noise_level_bounds="fixed")
    
    gp = GaussianProcessRegressor(kernel=k, optimizer=None)
    gp.fit(X_scaled, y_scaled)
    
    # ---------------------------------------------------------
    # 5. GENERATE PREDICTION GRID
    # ---------------------------------------------------------
    lat_min, lat_max = df_raw[feature_cols[0]].min(), df_raw[feature_cols[0]].max()
    lon_min, lon_max = df_raw[feature_cols[1]].min(), df_raw[feature_cols[1]].max()
    
    lat_grid = np.arange(lat_min, lat_max, grid_res)
    lon_grid = np.arange(lon_min, lon_max, grid_res)
    LON, LAT = np.meshgrid(lon_grid, lat_grid)
    
    # Flatten for prediction
    X_grid = np.column_stack([LAT.ravel(), LON.ravel()])
    X_grid_scaled = scaler_X.transform(X_grid)
    
    print("   🔮 Kriging (Predicting on Grid)...")
    y_pred_scaled, y_std_scaled = gp.predict(X_grid_scaled, return_std=True)
    
    # Inverse Transform
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1,1)).reshape(LAT.shape)
    y_std = (y_std_scaled * scaler_y.scale_[0]).reshape(LAT.shape)
    
    # ---------------------------------------------------------
    # 6. PLOT WITH CARTOPY
    # ---------------------------------------------------------

    # --- LABEL SETUP ---
    # Auto-detect SI units from target column name if not explicitly provided.
    # ohc_per_m is stored in Joules per square meter (J/m²); temperature in °C.
    if units_label is None:
        units_label = "J/m²" if "ohc" in target_col else "°C"

    # Convert the numeric window center (days since epoch) to a human-readable
    # "Month YYYY" string for the title. Falls back to the raw number if no
    # epoch is provided, which matches legacy behavior.
    if time_epoch is None:
        # Default epoch used throughout this pipeline: 1999-01-01
        from datetime import date as _date
        time_epoch = _date(1999, 1, 1)

    from datetime import date as _date, timedelta as _timedelta
    # center_val is days since time_epoch — convert to a calendar date
    center_date = time_epoch + _timedelta(days=float(center_val))
    # Format as "August 2015" for a clean, unambiguous title
    window_label = center_date.strftime("%B %Y")

    fig = plt.figure(figsize=(15, 6))

    # --- PLOT A: MEAN ---
    ax1 = fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree())
    ax1.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax1.add_feature(cfeature.LAND, zorder=100, edgecolor='k', facecolor='lightgray')
    ax1.add_feature(cfeature.COASTLINE, zorder=101)
    ax1.gridlines(draw_labels=True, linestyle='--')

    mesh1 = ax1.pcolormesh(LON, LAT, y_pred, transform=ccrs.PlateCarree(), cmap=cmap, shading='auto')
    # Colorbar label shows the physical quantity with SI units.
    # "OHC per m" is the column name rendered in readable form; J/m² is the SI unit.
    plt.colorbar(mesh1, ax=ax1, label=f"OHC per m ({units_label})")
    ax1.scatter(df_window[feature_cols[1]], df_window[feature_cols[0]], c='green', s=15, marker='x', alpha=0.5, label='Argo Profiles')
    # Short title avoids overlapping the colorbar label; window_label gives the
    # actual calendar month rather than an opaque numeric offset.
    ax1.set_title(f"Predicted Map: {window_label}")

    # --- PLOT B: UNCERTAINTY ---
    ax2 = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
    ax2.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax2.add_feature(cfeature.LAND, zorder=100, edgecolor='k', facecolor='lightgray')
    ax2.add_feature(cfeature.COASTLINE, zorder=101)
    ax2.gridlines(draw_labels=True, linestyle='--')

    mesh2 = ax2.pcolormesh(LON, LAT, y_std, transform=ccrs.PlateCarree(), cmap='Reds', shading='auto', vmin=0)
    # Uncertainty is the GP posterior std dev in the same physical units as the
    # predicted field (inverse-transformed from scaled space), so the unit label matches.
    plt.colorbar(mesh2, ax=ax2, label=rf"1$\sigma$ Uncertainty ({units_label})")
    ax2.scatter(df_window[feature_cols[1]], df_window[feature_cols[0]], c='green', s=15, marker='o', alpha=0.3)
    ax2.set_title(f"Uncertainty: {window_label}")

    #plt.show()
    return fig





"""
    Visualizes how the learned Ocean Physics (Correlation Lengths & Noise) 
    evolve over the study period.

    TAKES THE OUTPUT FROM ARGOPPR.analyze_rolling_correlations()
"""
def plot_physics_history(
    results_df: pd.DataFrame,
    cv_details: dict[float, pd.DataFrame] | None = None,
    time_unit: str = 'days',
    save_dir: str | None = None,
    run_id: str | None = None,
) -> None:
    """
    Visualizes the evolution of Ocean Physics, Model Reliability, and Error Statistics.
    Saves each subplot as a separate PNG if save_dir and run_id are provided.

    Parameters:
    -----------
    results_df : pd.DataFrame
        Output 1 from analyze_rolling_correlations (the per-window metadata).
    cv_details : dict, optional
        Output 2 from analyze_rolling_correlations (raw validation data). Currently unused.
    time_unit : str
        Label for the x-axis time dimension (e.g. 'days').
    save_dir : str, optional
        Directory in which to save output PNGs. If None, files are not saved.
    run_id : str, optional
        Unique identifier for the run, used in output filenames. If None, files are not saved.
    """

    t = results_df['window_center']

    # Helper: optionally save a figure to disk as {prefix}_{run_id}.png, then close it.
    # Only writes if both save_dir and run_id are provided so callers can
    # freely omit those args during interactive exploration.
    def _save_fig(fig: plt.Figure, prefix: str) -> None:
        if save_dir is not None and run_id is not None:
            path = os.path.join(save_dir, f"{prefix}_{run_id}.png")
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"  Saved: {path}")

    # --- PLOT 1: SPATIAL SCALES (The Physics) ---
    # Shows how lat and lon correlation lengths evolve over time.
    # Lon >> Lat indicates zonal/atmospheric forcing; convergence signals regime change.
    # Excludes the time scale column (if present) — that gets its own plot (Plot 5).
    fig1, ax1 = plt.subplots(figsize=(12, 4))
    spatial_scale_cols = [c for c in results_df.columns
                          if 'scale_' in c and 'time' not in c and 'day' not in c]
    for col in spatial_scale_cols:
        label = col.replace('scale_', '').title()
        ax1.plot(t, results_df[col], marker='o', linestyle='-', linewidth=2, label=f"{label} Scale")
    ax1.set_ylabel("Correlation Length (Degrees)")
    ax1.set_xlabel(f"Time ({time_unit})")
    ax1.set_title("Evolution of Spatial Correlation Scales")
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()
    plt.tight_layout()
    _save_fig(fig1, "lat_lon_evolution")

    # --- PLOT 2: MODEL NOISE (The Uncertainty) ---
    # Noise level tracks observation uncertainty + ocean chaos.
    # High noise in summer = eddy-rich, heterogeneous flow.
    fig2, ax2 = plt.subplots(figsize=(12, 4))
    ax2.plot(t, results_df['noise_val'], color='purple', marker='s', linestyle='-')
    ax2.set_ylabel("Noise Level (Scaled Variance)")
    ax2.set_xlabel(f"Time ({time_unit})")
    ax2.set_title("Evolution of Model Noise (Observation Uncertainty + Chaos)")
    ax2.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    _save_fig(fig2, "noise_evolution")

    # --- PLOT 3: RELIABILITY (Z-Score Std Dev) ---
    # Std Z ~ 1.0 means the GP uncertainty estimate is well-calibrated.
    # The Goldilocks zone (0.9-1.1) is the target band for good calibration.
    fig3, ax3 = plt.subplots(figsize=(12, 4))
    ax3.plot(t, results_df['std_z'], color='green', marker='d', label='Z-Score Std Dev')
    ax3.axhspan(0.9, 1.1, color='green', alpha=0.1, label='Target Zone (0.9-1.1)')
    ax3.axhline(1.0, color='green', linestyle='--', alpha=0.5)
    ax3.set_ylabel("Z-Score Std Dev")
    ax3.set_xlabel(f"Time ({time_unit})")
    ax3.set_title("Reliability Check (Is the model confident?)")
    ax3.grid(True, linestyle='--', alpha=0.6)
    ax3.legend()
    plt.tight_layout()
    _save_fig(fig3, "zscore_std")

    # --- PLOT 4: ANISOTROPY RATIO (The Stealth Signal) ---
    # Anisotropy = Lat_Scale / Lon_Scale.
    # < 1.0: zonal/atmospheric forcing dominates (eddy-shredded, Skin Layer expected behavior)
    # > 1.0: meridional current flow dominates (Ekman transport pathway active)
    # The stealth warming hypothesis predicts this ratio increases with depth.
    # Resolve lat/lon scale column names dynamically so this works whether the caller
    # used 'lat'/'lon' or 'lat_bin'/'lon_bin' as feature columns.
    _lat_key = next((c for c in results_df.columns if 'scale_lat' in c), None)
    _lon_key = next((c for c in results_df.columns if 'scale_lon' in c), None)

    if _lat_key is None or _lon_key is None:
        print("  Warning: anisotropy plot skipped (could not find scale_lat* and scale_lon* columns).")
    else:
        anisotropy = results_df[_lat_key] / results_df[_lon_key]
        fig4, ax4 = plt.subplots(figsize=(12, 4))
        ax4.plot(t, anisotropy, color='darkorange', marker='^', linestyle='-',
                 linewidth=2, label='Anisotropy Ratio (Lat/Lon)')
        ax4.axhline(1.0, color='gray', linestyle='--', alpha=0.7, label='Isotropic (1.0)')
        ax4.axhspan(1.0, max(anisotropy.max() + 0.1, 1.1), color='darkorange', alpha=0.07,
                    label='Meridional dominance zone')
        ax4.set_ylabel("Anisotropy Ratio")
        ax4.set_xlabel(f"Time ({time_unit})")
        ax4.set_title("Anisotropy Ratio: Meridional vs. Zonal Dominance (Stealth Signal)")
        ax4.grid(True, linestyle='--', alpha=0.6)
        ax4.legend()
        plt.tight_layout()
        _save_fig(fig4, "anisotropy")

    # --- PLOT 5: TEMPORAL PERSISTENCE (3D mode only) ---
    # The time length scale tells us how many days of memory the ocean has in this
    # rolling window. High values = slow-moving, persistent water masses (expected
    # to increase with depth under the stealth warming hypothesis). Low values =
    # rapidly evolving surface conditions.
    # This plot only appears when analyze_rolling_correlations was run with mode='3D'.
    time_scale_key = next(
        (c for c in results_df.columns if 'scale_time' in c or 'scale_day' in c), None
    )
    if time_scale_key is not None:
        fig5, ax5 = plt.subplots(figsize=(12, 4))
        ax5.plot(t, results_df[time_scale_key], color='steelblue', marker='v',
                 linestyle='-', linewidth=2, label='Temporal Persistence')
        # Shade the physical constraint window that was used during optimization.
        ax5.axhspan(2, 30, color='steelblue', alpha=0.08, label='Optimization bounds (2–30 days)')
        ax5.set_ylabel("Temporal Length Scale (days)")
        ax5.set_xlabel(f"Time ({time_unit})")
        ax5.set_title("Temporal Persistence: Ocean Memory Duration (3D GP mode)")
        ax5.grid(True, linestyle='--', alpha=0.6)
        ax5.legend()
        plt.tight_layout()
        _save_fig(fig5, "temporal_persistence")

    plt.show()


def plot_float_coverage(
    results_df: pd.DataFrame,
    min_bins_threshold: int = 10,
    save_dir: str | None = None,
    run_id: str | None = None,
    time_unit: str = 'days',
) -> None:
    """
    Diagnostic plot: number of Argo float observations (spatial bins) per rolling
    window as a function of time, overlaid with the per-window RMSRE.

    Purpose:
        Makes the relationship between data sparsity and model quality immediately
        visible. A window with n_bins << the typical count (~140) is a warning sign
        that the GP kernel was underdetermined — the RMSRE failure may be a data
        problem rather than a physics problem.

    Layout:
        Left Y axis  — n_bins (bar chart, grey): observation count per window.
        Right Y axis — RMSRE * 100 (scatter): green dots where RMSRE <= 5%,
                       red dots where RMSRE > 5% (failing the target).
        Horizontal dashed line at min_bins_threshold: the skip floor used by
        analyze_rolling_correlations. Any bar below this line would have been
        skipped entirely, so it labels the effective exclusion zone.

    Parameters
    ----------
    results_df : pd.DataFrame
        Output from analyze_rolling_correlations. Must contain columns:
        'window_center', 'n_bins', 'rmsre'.
    min_bins_threshold : int
        The min_bins value that was used in the analysis run. Drawn as a
        reference line so sparse windows are identifiable at a glance.
    save_dir : str or None
        Directory to save the PNG. If None, not saved.
    run_id : str or None
        Run identifier used in the output filename. If None, not saved.
    time_unit : str
        Label for the x-axis (passed through for consistency with other plots).
    """
    t          = results_df['window_center']
    n_bins     = results_df['n_bins']
    rmsre_pct  = results_df['rmsre'] * 100   # convert to % for legibility

    # Separate passing (<=5%) and failing (>5%) windows for color-coded scatter.
    target_pct = 5.0
    mask_pass  = rmsre_pct <= target_pct
    mask_fail  = rmsre_pct >  target_pct

    fig, ax_bins = plt.subplots(figsize=(14, 5))

    # --- LEFT AXIS: observation count (bars) ---
    # Bar width slightly narrower than the step interval (assumed ~15 days) so
    # adjacent bars don't bleed into each other visually.
    ax_bins.bar(t, n_bins, width=12, color='lightsteelblue', edgecolor='steelblue',
                linewidth=0.6, alpha=0.8, label='Obs. count (n_bins)')

    # Draw the skip threshold as a horizontal reference line.
    # Any bar below this line was (or would be) silently skipped by analyze_rolling_correlations.
    ax_bins.axhline(min_bins_threshold, color='darkred', linestyle='--', linewidth=1.2,
                    label=f'min_bins threshold ({min_bins_threshold})')

    ax_bins.set_ylabel("Spatial Bins (Obs. Count)", color='steelblue')
    ax_bins.tick_params(axis='y', labelcolor='steelblue')
    ax_bins.set_xlabel(f"Window Center ({time_unit})")
    ax_bins.set_title("Float Coverage vs. RMSRE per Rolling Window\n"
                      "(bars = obs. count; dots = RMSRE quality; red = failing > 5%)")

    # --- RIGHT AXIS: RMSRE % (scatter) ---
    ax_rmsre = ax_bins.twinx()

    # Green dots: windows that meet the 5% target.
    if mask_pass.any():
        ax_rmsre.scatter(t[mask_pass], rmsre_pct[mask_pass],
                         color='green', s=60, zorder=5, label='RMSRE ≤ 5% (pass)')

    # Red dots with black edge: windows that fail the target — these need attention.
    if mask_fail.any():
        ax_rmsre.scatter(t[mask_fail], rmsre_pct[mask_fail],
                         color='red', edgecolors='black', linewidths=0.8,
                         s=80, zorder=6, label='RMSRE > 5% (fail)')

    # Shade the 5% target line so the pass/fail boundary is immediately clear.
    ax_rmsre.axhline(target_pct, color='grey', linestyle=':', linewidth=1.0,
                     label='5% RMSRE target')

    ax_rmsre.set_ylabel("RMSRE (%)", color='dimgrey')
    ax_rmsre.tick_params(axis='y', labelcolor='dimgrey')

    # Combine legends from both axes into one box.
    lines_bins,  labels_bins  = ax_bins.get_legend_handles_labels()
    lines_rmsre, labels_rmsre = ax_rmsre.get_legend_handles_labels()
    ax_bins.legend(lines_bins + lines_rmsre, labels_bins + labels_rmsre,
                   loc='upper right', fontsize=8)

    ax_bins.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()

    # Save if paths were provided.
    if save_dir is not None and run_id is not None:
        path = os.path.join(save_dir, f"float_coverage_{run_id}.png")
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {path}")

    plt.show()

# =============================================================================
# SPATIAL MOVING-WINDOW (LOCALLY STATIONARY) GP  -- pilot, plan step S3
# =============================================================================
# Follows Kuusela & Stein 2018 (Proc R Soc A 474:20180400): instead of one global
# non-stationary kernel (GibbsKernel), fit an ordinary STATIONARY GP by maximum
# likelihood inside a small lat/lon box and time window, and let the parameters differ
# from box to box. Each year of data inside the box is one independent realisation of
# the same GP, so the box log-likelihood is the SUM of the per-year log-likelihoods
# with ONE shared parameter set (their eq 3.3). Noise is Gaussian (WhiteKernel); the
# Student-t nugget of the paper is deliberately not used (unstable Laplace fit).
# Three helpers are defined here: select_box_window, fit_shared_local_gp, local_box_cv.
#
# STATUS / HOW MUCH THIS HAS BEEN USED (verified 2026-09-20 by grep of callers + output files):
#   * PILOT ONLY, and SUPERSEDED as the main direction on 2026-09-20 (project moved to a Rossby-radius
#     kernel, see .claude/plans/rossby-radius-kernel-plan.md). Kept because it is tested, works, and its
#     fitted boxes are a cheap reference for checking whether a Rossby-radius field explains local scales.
#   * The ONLY caller of everything in this block is run_local_window_pilot.py (repo root) plus
#     ArgoEBUSCloud/test_local_window_gp.py. It is NOT wired into the YAML config schema, aebus_cli.py,
#     runner.py, or any Gibbs/Matern comparison. Nothing downstream consumes its output.
#   * Real runs so far: 2 (Source layer d150_400, years 2010-2020 pooled): half-width 1.5 deg / 90 d window
#     -> 551 fitted boxes, half-width 2.0 deg / 45 d -> 614 boxes, ~5 min each, output in
#     AEResults/aelogs/californiav3_localgp_d150_400_h1.5_w90/ and ..._h2_w45/.
#   * Findings are PRELIMINARY and no conclusion was drawn: 30-41% of boxes hit the time-range bound,
#     only 12-17% of coastal candidate boxes were usable, so a coast-vs-offshore reading is NOT established.
#     The planned comparison against Gibbs (plan S5) and the physical read (S6) were never done.
#   * CAVEAT: cross-validation here (local_box_cv) is a RANDOM within-year KFold on binned OHC cells, NOT
#     leave-one-float-out and NOT on raw temperature, so RMSRE/Std-Z from it are interpolation scores and
#     likely optimistic (user ruling 2026-09-20: LOFO + k-fold are mandatory for the Rossby kernel).
# =============================================================================

from collections.abc import Iterable  # noqa: E402
from scipy.optimize import minimize as _scipy_minimize  # noqa: E402
from sklearn.gaussian_process.kernels import Kernel  # noqa: E402


def select_box_window(
    df: pd.DataFrame,
    lat_c: float,
    lon_c: float,
    half_deg: float,
    t_start: float,
    t_span: float,
) -> pd.DataFrame:
    """
    Pick the binned observations that fall inside one spatial box and one seasonal window.

    WHY: the local GP is fit only on data near the prediction point, so the first step of
    every local fit is to cut the pooled multi-year table down to (box x window).

    INPUTS (physical meaning):
        df        -- pooled binned-Argo table with columns lat_bin, lon_bin (degrees) and
                     t_rel (days since that YEAR's first time bin). Using t_rel instead of
                     the absolute time_bin makes the SAME seasonal window line up across
                     years, which is what lets years act as replicates.
        lat_c, lon_c -- box centre in degrees.
        half_deg  -- box half-width in degrees (box is 2*half_deg wide in both lat and lon).
        t_start   -- window start, days after each year's first bin.
        t_span    -- window length in days; the window is [t_start, t_start + t_span).

    OUTPUT: the subset of df inside the box and window, all years pooled (may be empty).

    USAGE STATUS: pilot only. Called by analyze_local_window_gp (which ran twice on real data) and by 3
    unit tests. Selects SQUARE lat/lon boxes; this shape is why only 12-17% of coastal boxes were usable.
    Not used by any Gibbs / Matern / config-driven run.
    """
    # Boolean mask for the box: absolute lat/lon offset from the centre within half_deg.
    in_box = (
        (np.abs(df["lat_bin"] - lat_c) <= half_deg)
        & (np.abs(df["lon_bin"] - lon_c) <= half_deg)
    )
    # Half-open time interval so adjacent windows do not double-count a bin.
    in_window = (df["t_rel"] >= t_start) & (df["t_rel"] < t_start + t_span)
    return df[in_box & in_window]


def _local_kernel_bounds() -> dict[str, tuple[float, float]]:
    # USAGE STATUS: pilot only (used by _build_local_kernel). In the two real pilot runs 30-41% of boxes
    # still pinned the time range at its 400 d bound and 16-22% pinned a lat/lon bound, so these bounds
    # bind often; treat those boxes' ranges as "at least this long", not as estimates.
    # Log-space parameter bounds shared by the fit. Chosen wide enough not to bind for a
    # 3-4 degree box but tight enough to keep the optimiser away from degenerate corners:
    #   variance phi      : 1e-3 .. 1e2   (data are standardised, so ~1 is typical)
    #   lat/lon range     : 10 .. 3000 km (one bin is ~55 km; the box is ~330-440 km)
    #   time range        : 2 .. 400 days (bins are 10 d apart; window is 45-90 d)
    #   noise variance    : 1e-4 .. 10
    return dict(
        phi=(1e-3, 1e2), lat_km=(10.0, 3000.0), lon_km=(10.0, 3000.0),
        t_days=(2.0, 400.0), noise=(1e-4, 1e1),
    )


def _build_local_kernel(phi: float, lat_km: float, lon_km: float, t_days: float, noise: float,
                        fixed: bool = False) -> Kernel:
    # USAGE STATUS: pilot only (used by fit_shared_local_gp and local_box_cv). NOT the same kernel as the
    # Gibbs run: this is a stationary exponential (Matern 0.5), Gibbs is squared-exponential, so ranges
    # from the two are not numerically comparable.
    # Stationary anisotropic exponential (Matern nu=0.5) covariance in (lat_km, lon_km, t_days)
    # -- the same family Kuusela & Stein use (their eq 3.2) -- plus a Gaussian nugget.
    # k(x, x') = phi * exp(-sqrt((dlat/l_lat)^2 + (dlon/l_lon)^2 + (dt/l_t)^2)) + noise*delta.
    # fixed=True freezes every hyperparameter (used when only evaluating a likelihood).
    b = _local_kernel_bounds()
    return (
        ConstantKernel(phi, b["phi"] if not fixed else "fixed")
        * Matern(
            length_scale=[lat_km, lon_km, t_days],
            length_scale_bounds=(
                "fixed" if fixed else
                [b["lat_km"], b["lon_km"], b["t_days"]]
            ),
            nu=0.5,
        )
        + WhiteKernel(noise, b["noise"] if not fixed else "fixed")
    )


def fit_shared_local_gp(groups: list[tuple[np.ndarray, np.ndarray]], n_starts: int = 3) -> dict[str, float]:
    """
    Maximum-likelihood fit of ONE stationary GP shared by several independent replicates.

    WHY: within a box the years are independent draws of the same field, so the likelihood
    is the sum over years of log p(y_year | theta). Pooling years multiplies the data per
    box (needed: one year gives only ~13-50 bins in a 3-4 degree box).

    INPUT groups: list of (X, y), one per year. X has columns [lat_km, lon_km, t_days]
        (local kilometres relative to the box centre; days relative to the window start).
        y is the standardised target (zero mean, unit-ish variance) for that year.
    INPUT n_starts: number of optimiser starting points (the exponential-kernel likelihood
        can have local optima in the length scales; best of n_starts is kept).

    OUTPUT dict: theta_lat_km, theta_lon_km, theta_t_days (correlation ranges),
        phi (signal variance), noise (nugget variance), lml (sum of per-year log marginal
        likelihoods at the optimum).

    USAGE STATUS: pilot only. Ran ~1,165 real fits (551 + 614 boxes, 3 optimizer starts each) inside the
    two pilot runs, plus 2 unit tests (known-scale recovery on synthetic replicates; likelihood equals the
    sum of per-year sklearn likelihoods). Never compared head-to-head with GibbsKernel.
    """
    # Start from a reference kernel so we can read the bounds and the log-parameter layout
    # (theta order: log phi, log l_lat, log l_lon, log l_t, log noise).
    ref = _build_local_kernel(1.0, 100.0, 100.0, 30.0, 0.1)
    bounds = ref.bounds  # (5, 2) array of log-space bounds

    # One GPR per year, built once with optimizer=None: we only use it to evaluate the log
    # marginal likelihood (and its analytic gradient) at arbitrary theta.
    gps = [
        GaussianProcessRegressor(kernel=ref, optimizer=None, alpha=0.0).fit(X, y)
        for X, y in groups
    ]

    def neg_shared_lml(theta_log):
        # Sum of per-year log-likelihoods (and gradients): the replicate likelihood.
        # Returned negated because scipy minimises.
        total, grad = 0.0, np.zeros_like(theta_log)
        for gp in gps:
            lml, g = gp.log_marginal_likelihood(theta_log, eval_gradient=True)
            total += lml
            grad += g
        return -total, -grad

    # Starting points (physical ranges): three spreads so at least one start is near the truth.
    starts = [
        (1.0, 100.0, 100.0, 30.0, 0.1),
        (1.0, 300.0, 300.0, 60.0, 0.05),
        (1.0, 50.0, 50.0, 15.0, 0.2),
    ][:n_starts]

    best = None
    for s in starts:
        x0 = _build_local_kernel(*s).theta
        res = _scipy_minimize(
            neg_shared_lml, x0, jac=True, method="L-BFGS-B", bounds=bounds
        )
        if best is None or res.fun < best.fun:
            best = res

    phi, lat_km, lon_km, t_days, noise = np.exp(best.x)
    return dict(
        theta_lat_km=float(lat_km), theta_lon_km=float(lon_km), theta_t_days=float(t_days),
        phi=float(phi), noise=float(noise), lml=float(-best.fun),
    )


def local_box_cv(groups: list[tuple[np.ndarray, np.ndarray]], theta: dict[str, float],
                 k_fold_percent: float = 10.0, seed: int = 42,
                 return_truth: bool = False) -> tuple[np.ndarray, ...]:
    """
    K-fold cross-validation inside a box, at FIXED (already fitted) parameters.

    WHY: gives per-point standardised residuals for RMSRE / Std-Z and for the heavy-tail
    (kurtosis, QQ, coverage) diagnostic. Each year is validated separately: replicates are
    independent, so other years carry no information about a held-out point.

    INPUTS: groups as in fit_shared_local_gp; theta the dict it returned;
        k_fold_percent -- % of a year's points held out per fold (10 -> 10 folds);
        seed           -- shuffle seed, so runs are reproducible (repo convention: 42);
        return_truth   -- also return the held-out true values (needed to form a relative
                          error, i.e. RMSRE, after converting back to physical units).

    OUTPUT: (residuals, sigmas) arrays over all held-out points, in fold order within each year
        (plus y_true in the same order when return_truth=True).
        residual = y_true - y_pred (standardised units); sigma = predictive std of a NEW
        observation (signal + nugget), so residual/sigma should have std ~1 if calibrated.

    USAGE STATUS: pilot only; ran in the two real pilot runs and 1 unit test. WARNING: this is a random
    within-year KFold on binned cells, so a float that spans adjacent bins leaks between train and test.
    It is NOT leave-one-float-out. Do not quote its RMSRE/Std-Z as float-independent skill.
    """
    from sklearn.model_selection import KFold

    kern = _build_local_kernel(
        theta["phi"], theta["theta_lat_km"], theta["theta_lon_km"],
        theta["theta_t_days"], theta["noise"], fixed=True,
    )
    n_splits_req = max(2, int(round(100.0 / k_fold_percent)))
    residuals, sigmas, truths = [], [], []
    for X, y in groups:
        n = len(y)
        if n < 2:
            continue  # cannot hold out from a single point
        cv = KFold(n_splits=min(n_splits_req, n), shuffle=True, random_state=seed)
        for train_idx, test_idx in cv.split(X):
            gp = GaussianProcessRegressor(kernel=kern, optimizer=None, alpha=0.0)
            gp.fit(X[train_idx], y[train_idx])
            mu, sd = gp.predict(X[test_idx], return_std=True)
            residuals.extend(y[test_idx] - mu)
            sigmas.extend(sd)
            truths.extend(y[test_idx])
    if return_truth:
        return np.asarray(residuals), np.asarray(sigmas), np.asarray(truths)
    return np.asarray(residuals), np.asarray(sigmas)


def analyze_local_window_gp(
    region: str,
    lat_step: float,
    lon_step: float,
    time_step: float,
    depth_range: tuple[float, float],
    years: Iterable[int] = range(2010, 2021),
    half_deg: float = 1.5,
    window_days: float = 90.0,
    step_days: float = 30.0,
    centre_step_deg: float = 2.0,
    min_bins: int = 50,
    min_years: int = 3,
    k_fold_percent: float = 10.0,
    df: pd.DataFrame | None = None,
    save_dir: str | None = None,
    run_suffix: str = "",
) -> pd.DataFrame:
    """
    Spatial moving-window GP: one stationary GP per (lat/lon box x seasonal window), fitted
    by maximum likelihood with all years pooled as independent replicates.

    WHY: the Gibbs kernel's d_0 (coast-distance midpoint) is not identified per window. This
    driver asks the same physical question without any kernel shape: do coastal boxes have
    shorter/longer correlation ranges than offshore boxes? Method follows Kuusela & Stein 2018.
    Common pipeline signature (region, lat_step, lon_step, time_step, depth_range) so it can
    be called serially across regions/layers like the other analysis functions.

    INPUTS:
        region, lat_step, lon_step, time_step, depth_range -- identify the ingested parquets
            (one per year: s3://.../{region}_{YYYY}0101_{YYYY}1231_res..._d{d0}_{d1}.parquet).
        years           -- which yearly parquets to pool as replicates.
        half_deg        -- box half-width in degrees (pilot: 1.5 with 90 d, 2.0 with 45 d).
        window_days     -- seasonal window length; step_days -- window spacing.
        centre_step_deg -- spacing of box centres on the lat/lon grid.
        min_bins, min_years -- a box is skipped (no row) unless it has at least this many
            bins in total and this many years with >=2 bins (too little data cannot pin ~5
            parameters).
        k_fold_percent  -- % held out per fold in the within-box CV.
        df              -- optional pre-pooled table (columns time_bin, lat_bin, lon_bin,
            ohc_per_m, dist_to_coast_km, year, t_rel); bypasses S3 (used by tests).
        save_dir/run_suffix -- if save_dir is given, write audit CSV and per-point CV
            residual pickle there.

    MEAN HANDLING: NO climatological (RG) mean is used. Per box, ohc_per_m is standardised
    (mean removed, unit std) over the pooled years in that box.

    OUTPUT: DataFrame, one row per fitted box: centre_lat, centre_lon, t_start, n_bins,
        n_years, theta_lat_km, theta_lon_km, theta_t_days, phi, noise (standardised units),
        lml, rmsre (relative error in PHYSICAL ohc_per_m, as in analyze_rolling_correlations),
        std_z (RAW, i.e. no noise auto-calibration, unlike the Gibbs runs), dist_to_coast_km
        (mean over the box's bins).

    USAGE STATUS: pilot only, superseded 2026-09-20. Real runs: 2 (via run_local_window_pilot.py, Source
    layer d150_400, 2010-2020; 551 and 614 boxes). Unit-tested on synthetic tables (2 driver tests). Not in
    the config schema, CLI or runner. Its results were never compared to Gibbs and no conclusion was drawn.
    See the STATUS block at the top of this section.
    """
    import datetime as _dt
    import pickle

    # ---- 1. Load and pool the yearly tables (unless a pooled table was passed in). ----
    if df is None:
        from ebus_core.backfill import _infer_s3_path
        frames = []
        for y in years:
            path = _infer_s3_path(
                region, _dt.date(y, 1, 1), _dt.date(y, 12, 31),
                lat_step, lon_step, time_step, tuple(depth_range),
            )
            d = pd.read_parquet(path)
            d["year"] = y
            # time_bin is "days since 1999-01-01" floored to time_step. Subtract the bin that
            # contains Jan 1 of this year so t_rel == 0 is the start of every year and the
            # same seasonal window lines up across years.
            jan1 = (pd.Timestamp(y, 1, 1) - pd.Timestamp(1999, 1, 1)).days
            year_origin = (jan1 // time_step) * time_step
            d["t_rel"] = d["time_bin"] - year_origin
            frames.append(d)
        df = pd.concat(frames, ignore_index=True)

    # ---- 2. Grids of box centres (space) and window starts (season). ----
    # Box centres sit on a regular lat/lon grid spaced centre_step_deg apart (2 deg => neighbouring boxes of width
    # 2*half_deg overlap, so each observation is used by several boxes). The grid starts at the first multiple of the
    # spacing at or below the smallest bin and runs one spacing past the largest, so it covers the whole data extent.
    # Empty or thin boxes are skipped later (min_bins), so over-covering costs nothing.
    lat_c_grid = np.arange(
        np.floor(df["lat_bin"].min() / centre_step_deg) * centre_step_deg,
        df["lat_bin"].max() + centre_step_deg, centre_step_deg,
    )
    lon_c_grid = np.arange(
        np.floor(df["lon_bin"].min() / centre_step_deg) * centre_step_deg,
        df["lon_bin"].max() + centre_step_deg, centre_step_deg,
    )
    # Window starts, in days after each year's first time bin (t_rel). The last window must still fit inside a
    # 365-day year, hence the upper limit 365 - window_days; the 1e-9 keeps an exactly-fitting last start included
    # despite floating-point round-off. Because t_rel is relative to each year, the SAME calendar window is cut from
    # every year, which is what makes the years independent replicates of one seasonal state.
    t_starts = np.arange(0.0, 365.0 - window_days + 1e-9, step_days)

    # rows -> one audit row per fitted box; residual_store -> per-point CV residuals keyed by (lat, lon, t_start),
    # saved so a heavy-tail (kurtosis / QQ) check can be done later without refitting.
    rows, residual_store = [], {}
    for t0 in t_starts:
        for lat_c in lat_c_grid:
            for lon_c in lon_c_grid:
                sub = select_box_window(df, lat_c, lon_c, half_deg, t0, window_days)
                # Too few bins cannot pin ~5 hyperparameters (phi, 3 ranges, noise); skip silently, no row.
                if len(sub) < min_bins:
                    continue
                # ---- 3. Per-box standardisation of the target (no RG mean). ----
                y_all = sub["ohc_per_m"].to_numpy()
                # mu, sd: mean and spread of ohc_per_m over ALL pooled years in this box (the per-box mean stands in
                # for the missing climatological mean; interannual shifts therefore stay in the signal as variance).
                mu, sd = float(np.mean(y_all)), float(np.std(y_all))
                if sd == 0:
                    continue  # constant data cannot be standardised (divide by zero) and carry no covariance information
                # ---- 4. Build one (X, y) group per year with >=2 bins. ----
                # Convert each bin's lat/lon (degrees) to kilometres east/north of the box centre so the kernel's
                # length scales are physical distances (a degree of longitude is shorter than a degree of latitude).
                lat_km, lon_km = _lonlat_to_local_km(
                    sub["lat_bin"].to_numpy(), sub["lon_bin"].to_numpy(), lat_c, lon_c
                )
                # Design matrix columns: [north offset km, east offset km, days since window start].
                X_all = np.column_stack([lat_km, lon_km, sub["t_rel"].to_numpy() - t0])
                yr = sub["year"].to_numpy()
                groups = []
                for y_id in np.unique(yr):
                    m = yr == y_id
                    # A year needs >= 2 bins to say anything about covariance (and to be split in cross-validation).
                    if m.sum() >= 2:
                        groups.append((X_all[m], (y_all[m] - mu) / sd))
                # Need enough independent replicate years for the shared-parameter likelihood to be meaningful.
                if len(groups) < min_years:
                    continue
                # ---- 5. Shared-theta ML fit and within-box CV. ----
                theta = fit_shared_local_gp(groups)
                resid, sigma, truth = local_box_cv(
                    groups, theta, k_fold_percent=k_fold_percent, seed=42, return_truth=True
                )
                # Undo the standardisation (multiply by sd, add back mu) to get residuals and true values in physical
                # ohc_per_m units, because the repo's RMSRE is defined on relative error in physical units.
                resid_phys = resid * sd
                truth_phys = truth * sd + mu
                # RMSRE = root-mean-square of (residual / true value); +1e-9 only guards a division by an exact zero.
                # std_z (below) = std of residual/sigma: ~1 means the predictive uncertainty is calibrated, >1 means
                # over-confident, <1 under-confident. It is RAW here (no noise auto-calibration as in the Gibbs runs).
                rmsre = float(np.sqrt(np.mean((resid_phys / (truth_phys + 1e-9)) ** 2)))
                rows.append(dict(
                    centre_lat=lat_c, centre_lon=lon_c, t_start=t0,
                    n_bins=int(sum(len(g[1]) for g in groups)), n_years=len(groups),
                    theta_lat_km=theta["theta_lat_km"], theta_lon_km=theta["theta_lon_km"],
                    theta_t_days=theta["theta_t_days"], phi=theta["phi"], noise=theta["noise"],
                    lml=theta["lml"], rmsre=rmsre, std_z=float(np.std(resid / sigma)),
                    dist_to_coast_km=float(sub["dist_to_coast_km"].mean()),
                ))
                residual_store[(float(lat_c), float(lon_c), float(t0))] = dict(
                    resid_std=resid, sigma_std=sigma, scale=sd, mean=mu,
                )

    audit = pd.DataFrame(rows)

    # ---- 6. Persist (optional). ----
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        tag = f"{region}_localgp_h{half_deg:g}_w{window_days:g}{run_suffix}"
        audit.to_csv(os.path.join(save_dir, f"audit_{tag}.csv"), index=False)
        with open(os.path.join(save_dir, f"cv_residuals_{tag}.pkl"), "wb") as f:
            pickle.dump(residual_store, f)
    return audit

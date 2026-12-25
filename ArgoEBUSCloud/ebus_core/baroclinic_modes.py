"""
Per-profile first-baroclinic-mode phase speed c1, and Rossby radius R_d = c1 / |f|, from Argo stratification.

WHY THIS FILE EXISTS: the Rossby-radius kernel (plan `.claude/plans/rossby-radius-kernel-plan.md`, step 4)
replaces the unstable distance-to-coast Gibbs lengthscale with R_d = c1 / |f|. The 2026-10-08 review
(ae_plans/agy_research_reports/2026-10-08_..._rossby_radius_review.md) settled on getting c1 from the full
N^2(z) profile by a vertical-mode eigen solve with a WKB cross-check, not from MLD / two-layer / tanh fits.
Antigravity's draft solver there had two bugs (25% low on uneven levels; float bottom treated as seafloor),
so this module is written fresh and pinned by exact answers in test_baroclinic_modes.py.

STATUS (2026-10-26): new, tested by test_baroclinic_modes.py. Plan [98b22bd]
(`.claude/plans/rossby-c1-0-1000-plan.md`). Two eigen solvers (dense and sparse, plan Step 2a), both awaiting
the user's manual review (plan Step 2b). No real-data run yet; the driver compute_profile_c1.py (Step 3) will
call profile_c1_table.

METHOD
    * Vertical-velocity mode problem: w'' + (N^2 / c^2) w = 0, w = 0 at the surface (rigid lid) and at the
      truncation depth (flat "bottom"). On a uniform grid this is B w = mu A w with B = diag(N^2),
      A = -D2 / dz^2 (symmetric positive definite), mu = c^2. scipy's eigh needs only A positive definite,
      so B may be indefinite: NEGATIVE N^2 IS KEPT (user decision 2026-10-26, lesson #11). c1 = sqrt(max mu).
    * Two interchangeable solvers for that problem: "dense" (scipy.linalg.eigh, direct LAPACK) and "sparse"
      (scipy.sparse.linalg.eigsh, Lanczos/ARPACK with A factorised). Same answers to ~1e-13 in the 2026-10-26
      benchmark, but dense took ~1.1 s per 0-1000 m profile and ~2.8 s per 0-2000 m profile vs ~3 ms sparse.
      Default is "sparse" (user, 2026-10-26); "dense" stays as the direct-solver reference.
    * WKB cross-check: c1_wkb = (1/pi) * integral of N dz. sqrt(N^2) is undefined where N^2 < 0, so unstable
      levels contribute nothing to the WKB integral only.
    * Argo levels are unevenly spaced (2 dbar near the surface, ~50 dbar at depth): N^2 is linearly
      interpolated onto a uniform grid first, so the finite-difference matrix stays the plain symmetric one.

CAVEATS
    * Truncation (plan decision D1 = a): the column is cut at pbot (default 1000 dbar) for every profile.
      c1 is biased low against the full-depth value; the bias is assumed roughly uniform so the kernel
      multiplier absorbs it. The Step 3 driver tests that assumption on profiles reaching 2000 dbar.
    * N^2 is held constant above the shallowest and below the deepest mid-level (np.interp end behaviour).
    * Depth comes from gsw.z_from_p (pressure is not used as depth; that would bias c1 by ~1%).
    * Inputs must be QC-passing levels; profiles with fewer than 5 usable levels are skipped (as in profile_mld).
"""
from typing import Literal

import gsw
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

from ebus_core.profile_mld import qc_mask
from ebus_core.profile_pull import PROFILE_KEY


def n2_on_uniform_grid(n2: np.ndarray, z_mid: np.ndarray, depth: float, dz: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Linearly interpolate N^2 from uneven mid-levels onto a uniform depth grid from the surface to `depth`.

    WHY: the eigen solve uses the plain symmetric second-difference matrix, which is only correct on a
    uniform grid (building it on uneven Argo levels is what made Antigravity's solver 25% low).

    INPUTS: n2 -- buoyancy frequency squared at mid-levels (1/s^2); negatives allowed and NOT clipped.
        z_mid -- depths of those mid-levels (m, positive down, increasing). depth -- grid bottom (m), the
        truncation depth. dz -- target node spacing (m); the actual spacing is depth / ceil(depth / dz),
        so it never exceeds dz and the last node lands exactly on `depth`.
    OUTPUT: (z_nodes, n2_nodes): node depths 0..depth (m) and N^2 at each node (1/s^2). Above the
        shallowest and below the deepest mid-level, N^2 is held at the end value.
    """
    n_intervals = max(2, int(np.ceil(depth / dz)))  # at least one interior node for the eigen solve
    z_nodes = np.linspace(0.0, depth, n_intervals + 1)
    return z_nodes, np.interp(z_nodes, z_mid, n2)


def baroclinic_speeds(
    n2_nodes: np.ndarray, dz: float, n_modes: int = 1, solver: Literal["dense", "sparse"] = "sparse"
) -> np.ndarray:
    """
    Phase speeds of the first `n_modes` baroclinic modes (m/s), fastest first.

    WHY: c1 (mode 1) sets the Rossby radius R_d = c1 / |f|. Mode 2 is returned on request so the tests can
    confirm the ordering (constant N gives c_n = N H / (n pi)).

    INPUTS: n2_nodes -- N^2 (1/s^2) on a uniform grid INCLUDING both end nodes (surface and bottom), as
        returned by n2_on_uniform_grid; may be negative. dz -- grid spacing (m). n_modes -- number of
        modes to return (must be smaller than the number of interior nodes). solver -- "dense": direct LAPACK
        generalized eigen solve on full matrices (exact, slow: ~1 s for 500 nodes on the 2026-10-26 machine);
        "sparse": Lanczos (ARPACK) on sparse matrices, iterating only for the n_modes largest eigenvalues
        (same answer to ~1e-13, ~3 ms). Both solve the same problem B w = mu A w. Default "sparse" (user,
        2026-10-26); "dense" is kept as the direct-solver reference.
    OUTPUT: array of length n_modes, c_1 >= c_2 >= ... in m/s; NaN for a mode whose c^2 is not positive
        (only possible when the column is mostly unstable).
    """
    interior = n2_nodes[1:-1]  # w = 0 at both end nodes, so only interior nodes are unknowns
    n = len(interior)
    # A = -D2 / dz^2 with Dirichlet ends: symmetric positive definite, so the pencil (B, A) is well posed even when
    # B = diag(N^2) is indefinite. mu = c^2 are its generalized eigenvalues; the largest mu is mode 1.
    if solver == "dense":
        a_mat = (2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / dz**2
        mu = eigh(np.diag(interior), a_mat, eigvals_only=True, subset_by_index=[n - n_modes, n - 1])
    elif solver == "sparse":
        a_mat = diags([-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="csc") / dz**2
        # which="LA" = largest algebraic eigenvalues (not largest magnitude: a strongly unstable column could have a
        # large NEGATIVE mu). With M = A given and no shift, eigsh factorises A internally to apply A^-1.
        mu = eigsh(diags(interior, format="csc"), k=n_modes, M=a_mat, which="LA", return_eigenvectors=False)
    else:
        raise ValueError(f"solver must be 'dense' or 'sparse', got {solver!r}")
    mu = np.sort(mu)[::-1]  # fastest mode first (eigh returns ascending; eigsh order is not guaranteed)
    c = np.full(n_modes, np.nan)
    c[mu > 0] = np.sqrt(mu[mu > 0])
    return c


def c1_wkb(n2_nodes: np.ndarray, dz: float) -> float:
    """
    WKB estimate of the first-mode phase speed, c1 = (1/pi) * integral of N dz (m/s).

    WHY: an independent cross-check on the eigen solve (Chelton et al. 1998 use it globally; their reported
    bias, about +6.5%, is still unverified, todo [7b1e4c8] item M3).

    INPUTS: n2_nodes -- N^2 (1/s^2) on a uniform grid including both end nodes. dz -- grid spacing (m).
    OUTPUT: c1_wkb in m/s from the trapezoid rule. Levels with N^2 < 0 contribute 0 (N is not real there);
        this affects the WKB number only, never c1 from baroclinic_speeds.
    """
    return float(np.trapezoid(np.sqrt(np.clip(n2_nodes, 0.0, None)), dx=dz) / np.pi)


def negative_n2_diagnostics(n2: np.ndarray, z_levels: np.ndarray, depth: float) -> dict[str, float]:
    """
    Summarise where and how strongly a profile is statically unstable (N^2 < 0) within 0..depth.

    WHY: negative N^2 is regional information (user, 2026-10-26: likely more common nearshore in the CCS),
    and c1 barely responds to thin unstable bands, so it must be recorded separately to be mapped later.
    Computed from the RAW layers, before regridding, so thin features are not smeared.

    INPUTS: n2 -- N^2 (1/s^2) per layer between consecutive levels (length len(z_levels) - 1).
        z_levels -- level depths (m, positive down, increasing); layer k spans z_levels[k]..z_levels[k+1].
        depth -- truncation depth (m); only the part of each layer above it counts.
    OUTPUT: dict with
        n_neg_n2 -- number of layers with N^2 < 0 that lie at least partly above `depth`;
        neg_thick_m -- total thickness (m) of those layers within 0..depth;
        neg_thick_top100_m -- the same, within the top 100 m only;
        n2_min -- most negative N^2 among them (1/s^2), NaN if there is none;
        z_n2_min -- mid-depth of that layer (m), NaN if there is none.
    """
    upper, lower = z_levels[:-1], z_levels[1:]
    thick = np.clip(lower, 0.0, depth) - np.clip(upper, 0.0, depth)  # 0 for a layer wholly below depth
    top = min(100.0, depth)
    thick_top = np.clip(lower, 0.0, top) - np.clip(upper, 0.0, top)
    neg = (n2 < 0) & (thick > 0)
    n2_min = z_n2_min = np.nan
    if neg.any():
        i = np.flatnonzero(neg)[np.argmin(n2[neg])]  # index of the most negative layer inside the column
        n2_min, z_n2_min = float(n2[i]), float(0.5 * (upper[i] + lower[i]))
    return dict(
        n_neg_n2=int(neg.sum()), neg_thick_m=float(thick[neg].sum()),
        neg_thick_top100_m=float(thick_top[neg].sum()), n2_min=n2_min, z_n2_min=z_n2_min,
    )


def profile_c1_table(
    df: pd.DataFrame,
    accepted_flags: tuple[int, ...] = (1, 2),
    pbot: float = 1000.0,
    reach_tol: float = 10.0,
    dz: float = 2.0,
    solver: Literal["dense", "sparse"] = "sparse",
) -> pd.DataFrame:
    """
    First-mode phase speed, Rossby radius and negative-N^2 diagnostics for each QC-passing profile.

    WHY: one row per cast, with the identity keys of profile_mld_table, so c1 / R_d can be joined to MLD
    results and later smoothed into the R_d field for the kernel.

    INPUTS: df -- levels table from profile_pull (profiles.parquet), unfiltered. accepted_flags -- Argo QC
        flags kept by qc_mask (default lenient (1, 2)). pbot -- truncation pressure (dbar); plan D1 = a uses
        1000. reach_tol -- a profile "reaches" pbot if its deepest usable level is >= pbot - reach_tol (dbar);
        below that level N^2 is held constant to pbot. dz -- uniform grid spacing for the solve (m).
        solver -- eigen solver passed to baroclinic_speeds ("dense" or "sparse"); changes run time only, not results
        beyond ~1e-13. Default "sparse" (user, 2026-10-26); "dense" takes ~2 s per profile for the two solves.
    OUTPUT: DataFrame, one row per profile with at least 5 distinct usable levels, columns:
        platform_number, cycle_number, direction, time, data_mode, lat, lon (deg), month (1-12),
        pmax (deepest usable level, dbar), reaches_pbot (bool),
        c1_eig (m/s, eigen solve with negative N^2 kept), c1_eig_clip (m/s, same with N^2 < 0 set to 0,
        to measure what the negatives change), c1_wkb (m/s), wkb_over_eig (ratio),
        f (Coriolis parameter, 1/s), Rd_km (c1_eig / |f|, km),
        and the negative_n2_diagnostics fields (n_neg_n2, neg_thick_m, neg_thick_top100_m, n2_min, z_n2_min).
        c1 columns are NaN when the profile does not reach pbot; the diagnostics are always filled.
    """
    good = df[qc_mask(df, accepted_flags)]
    rows: list[dict] = []
    # Same grouping as profile_mld_table: direction and time separate casts that share a cycle_number.
    for key, g in good.groupby(PROFILE_KEY, sort=False):
        # Order levels top to bottom and drop repeated pressures (a repeat gives dp = 0 in N^2).
        g = g.sort_values("pres_adjusted").drop_duplicates("pres_adjusted")
        if len(g) < 5:
            continue  # too few levels to define a stratification profile
        p = g["pres_adjusted"].to_numpy()
        lat, lon = float(g["latitude"].iloc[0]), float(g["longitude"].iloc[0])
        # TEOS-10 chain (same as profile_mld_table): practical -> absolute salinity, in-situ -> conservative temperature.
        sa = gsw.SA_from_SP(g["psal_adjusted"].to_numpy(), p, lon, lat)
        ct = gsw.CT_from_t(sa, g["temp_adjusted"].to_numpy(), p)
        n2, p_mid = gsw.Nsquared(sa, ct, p, lat)  # N^2 between levels, at mid-pressures
        # Convert pressures to depth (m, positive down) for every length in the problem.
        z_levels = -gsw.z_from_p(p, lat)
        z_mid = -gsw.z_from_p(p_mid, lat)
        depth = float(-gsw.z_from_p(pbot, lat))
        diag = negative_n2_diagnostics(n2, z_levels, depth)

        reaches = bool(p[-1] >= pbot - reach_tol)
        c_eig = c_clip = c_wkb = np.nan
        if reaches:
            z_nodes, n2_nodes = n2_on_uniform_grid(n2, z_mid, depth, dz)
            h = float(z_nodes[1] - z_nodes[0])  # actual spacing (<= dz)
            c_eig = float(baroclinic_speeds(n2_nodes, h, solver=solver)[0])
            c_clip = float(baroclinic_speeds(np.clip(n2_nodes, 0.0, None), h, solver=solver)[0])
            c_wkb = c1_wkb(n2_nodes, h)
        f = float(gsw.f(lat))
        rows.append(dict(
            platform_number=key[0], cycle_number=key[1], direction=key[2], time=key[3],
            data_mode=g["data_mode"].iloc[0], lat=lat, lon=lon, month=int(pd.Timestamp(key[3]).month),
            pmax=float(p[-1]), reaches_pbot=reaches,
            c1_eig=c_eig, c1_eig_clip=c_clip, c1_wkb=c_wkb, wkb_over_eig=c_wkb / c_eig,
            f=f, Rd_km=c_eig / abs(f) / 1000.0,
            **diag,
        ))
    return pd.DataFrame(rows)

# ACTIVE PLAN (user directive 2026-09-20): Rossby radius kernel. Branch `feat/rossby_deform_radius_gp`.
# Status: DRAFT direction approved by user; brainstorm/spec still in progress. Not yet approved for implementation.
# The section "Rossby Radius of Deformation Kernel -- Implementation Plan" below is the user's own pasted sketch, kept verbatim.
# DuckDB parts intentionally deferred by user ("don't worry about the duck.db parts yet").

## User's task order (2026-09-20)
1. MLD and N^2: compute them and generate profiles for at least one year, looking at different seasons and their variability.
2. Observe how well tanh fits the density profiles. BEFORE estimating N^2 numerically, make sure it is DENSITY (sigma_theta / potential density) being stored.
3. Compare MLD and stratification to the three decided layers (Skin 0-100, Source 150-400, Background 500-1000 m).
4. Phase speed: via sech fitting OR two-layer approximation (pasted plan step 3 has both; add an independent vertical-mode / WKB check).
5. Kernel integration and validation (discuss the kernel design closer to this step).
Merged into this plan: the former tabled "MLD, N2 and seasonality" item (`.claude/plans/mld-n2-seasonality-plan.md`) is now step 1-3 here.

## NEXT SESSION (user, 2026-09-20; full text in `argo_claude_actions/AE_claude_todo.md`)
1. Compare 2015 MLD with a published climatology (de Boyer Montegut 2004; Holte & Talley 2009 / Holte et al. 2017 Argo-based, both from memory, unverified). 2. Fit tanh to sigma0; compare z_p with max-N2 depth and MLD definitions.
3. Split MLD by region (coastal/offshore, latitude bands, season). Findings so far (2015, adjusted, lenient QC): 2,170 profiles; MLD medians 30-43 dbar by definition; pycnocline 76-80 dbar winter-spring, 28 in July.

## HARD RULING on validation (user, 2026-09-20 -- not negotiable, even if results look worse)
- LOFO (leave-one-float-out) AND k-fold are BOTH mandatory validation for the Rossby kernel, and LOFO must run as an active part of testing, regularly.
- Ideal: do LOFO + k-fold on RAW temperature readings (closer to ground truth than calculated OHC).
- Fallback if raw-temperature CV is infeasible: pick a few regions where OHC is calculated and refit on those pieces.
- Why: every existing RMSRE/Std-Z number (random 90/10 `train_test_split` in `analyze_rolling_correlations`, argoebus_gp_physics.py:1559; random KFold in `local_box_cv`) holds out random binned OHC cells, not floats; a float spanning adjacent bins leaks, so scores are likely optimistic.
- Rossby kernel must also be tested against PLAIN GPR (stationary Matern) using `compare_kernels.py` (Diebold-Mariano with HLN small-sample correction + config-derived lag; already implemented, tracked).

## Branch note
Old branch `feat/spatial-window-gp` (11 commits ahead of main, unpushed) is KEPT until the user explicitly OKs deletion: holds pilot code (`select_box_window`, `fit_shared_local_gp`, `local_box_cv`, `analyze_local_window_gp`, `run_local_window_pilot.py`), tests, logs. Option 4 (cross-shore sliding window) SCRAPPED by user 2026-09-20.

## Facts verified before planning
- Existing parquets contain only binned `ohc_per_m` (plus lat/lon/time bins, platform_number, dist_to_coast_km): they cannot give MLD, N^2 or Rd. A NEW profile-level T/S/P table is needed. SOURCE (corrected 2026-09-20): Ifremer ERDDAP `ArgoFloats` (`https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats.csv`), the same source the californiav3 parquets came from via `02_ae_cloud_run.py:74`; NOT the zarr (`01_ae_cloud_ingestion.py` is the older script). Request `platform_number,cycle_number,time,latitude,longitude,pres_adjusted,temp_adjusted,psal_adjusted` + their `_qc` + `data_mode` (user decision 2026-09-20: start with the _adjusted values; real-time values later for live use). Route A (user approved): local pull, no Coiled, no S3 write. Probe: 10 days = 17,491 rows / 1.2 MB / 6 s -> ~640k rows, ~44 MB CSV per year (estimate). Any S3 write / Coiled run needs explicit approval (cost).
- Density: existing pipeline stores NO density (`gsw.rho` in-situ is computed transiently in `argoebus_thermodynamics.py` then discarded). Store raw levels, derive SA/CT/`gsw.sigma0` ourselves, N^2 via `gsw.Nsquared` or sigma0 gradient (not the in-situ rho gradient).
- Existing ingest requests raw `pres,temp,psal` with NO QC/adjusted filtering -> old OHC parquets carry that caveat.
- Grid bins are 0.5 deg (~55 km); shelf Rd is ~10-30 km -> use a learned multiplier l = alpha * Rd, not Rd directly.
- Open idea: validate Rd against the pilot's 551 fitted boxes (theta_lat_km, theta_lon_km vs Rd, and vs a latitude-only trend) before any kernel work.

---
# Rossby Radius of Deformation Kernel — Implementation Plan (USER'S PASTED SKETCH, VERBATIM)

Goal: Replace the unstable distance-to-coast Gibbs-kernel lengthscale in the OHC GPR with a physically derived, per-profile Rossby radius of deformation $R_d = c_1/f$, computed live from Argo stratification rather than pulled from a static climatology.

## 1. Per-profile stratification fit
For each Argo profile:

Compute $N^2(z)$ from the profile's practical salinity, temperature, pressure via gsw (buoyancy frequency from potential density gradient).
Fit a sech² model: $N^2(z) = N_0^2,\text{sech}^2!\left(\frac{z-z_p}{\delta}\right)$ — equivalently, fit $\tanh$ to $\sigma_\theta(z)$ directly, which is often more numerically stable than fitting the squared/differentiated quantity.
Quality gate: require a minimum number of points within ~2$\delta$ of the fitted $z_p$ (start with 4–5, tune empirically). Profiles that fail the gate fall back to a simple threshold-crossing estimate of $z_p$ (density exceeds surface value by a fixed offset, linear interpolation between bracketing points) — no $N_0$/$\delta$ estimate in that case.
Store fit diagnostics alongside the parameters: parameter covariance (or at minimum point count used), so downstream steps can weight or exclude low-confidence fits.
Output columns: profile_id, N0, delta, z_p, fit_quality, fit_method (sech|fallback)

## 2. Layer thicknesses
$H_1 = z_p$ (from step 1).
$H_2 = H_{\text{bathy}} - H_1$, where $H_{\text{bathy}}$ comes from GEBCO or ETOPO2022, interpolated to the profile's lat/lon. Do not use profile max depth as a proxy for water depth — floats don't reach bottom, and this is worst exactly at the shallow coastal shelf where accuracy matters most.
Output columns: profile_id, H1, H_bathy, H2

## 3. Phase speed $c_1$ — two independent estimates
Primary (sech/Laplace approximation): $c_1 \approx N_0 , \delta$ — valid when the pycnocline is sharp relative to $H_{\text{bathy}}$; degrades near the coast where the whole column can be one broad transition.
Cross-check (two-layer): $c_1 = \sqrt{g' \dfrac{H_1 H_2}{H_1+H_2}}$, with reduced gravity $g' = g,\Delta\rho/\rho_0$ across the pycnocline (density jump from the same fitted profile).
Compute both for every profile with a passing quality gate; flag profiles where the two estimates diverge beyond some threshold (start with a factor of ~1.5–2×) for manual inspection — persistent divergence in a region signals the sech approximation is breaking down there, not just profile-level noise.
Output columns: profile_id, c1_sech, c1_twolayer, c1_agreement_flag

## 4. Rossby radius
$$R_d = c_1 / f, \quad f = 2\Omega\sin(\text{lat})$$

Use c1_sech as primary; fall back to c1_twolayer where the sech fit failed the quality gate but bathymetry + a coarse density jump are still available.

Output columns: profile_id, lat, lon, time, Rd, Rd_source

## 5. Stabilizing the covariate before it hits the kernel
Given the earlier Gibbs-kernel instability was ultimately a data-sparsity problem, don't feed raw per-profile $R_d$ straight into the GPR:

Spatially smooth $R_d$ (e.g., local median over nearby profiles within a basin/region) before use, so one bad fit doesn't destabilize the kernel the way one bad threshold value did.
Consider down-weighting or excluding profiles with fit_quality below a cutoff from the smoothing step entirely, rather than letting them pull the local average.

## 6. Kernel integration
Swap the Gibbs-kernel's hard-threshold hill function for a smooth lengthscale function of the (smoothed) $R_d$ field — no inflection-point parameter for the optimizer to lose track of.
Re-run the LML-vs-parameter check that surfaced the original instability, now against whatever hyperparameters remain in the new lengthscale function, to confirm the identifiability problem is actually resolved and not just relocated.

## 7. Validation
Compare $R_d$ output against Chelton et al. (1998) climatology values at matching locations — not as ground truth (their product is static/stale), but as a sanity check on magnitude and cross-basin ordering (shelf ≪ open ocean; equatorward regions larger).
Check c1_agreement_flag spatial pattern — persistent coastal divergence is expected; widespread open-ocean divergence would suggest a bug rather than a modeling limitation.

## Claude Code task breakdown
1. `compute_stratification_fit.py` — per-profile $N^2(z)$, sech²/tanh fit, quality gate + fallback. Unit tests: synthetic sech profile recovers known $N_0, \delta, z_p$; sparse synthetic profile triggers fallback.
2. `bathymetry_lookup.py` — GEBCO/ETOPO interpolation to profile lat/lon, caching to avoid repeated large-file reads.
3. `compute_c1.py` — both $c_1$ estimates, agreement flag.
4. `compute_rossby_radius.py` — $R_d$, source tagging, spatial smoothing pass.
5. `duckdb_schema.sql` — table(s) for the above output columns, keyed by profile_id, joinable to your existing profile/MLD tables. (DEFERRED by user)
6. `validate_rd.py` — Chelton climatology comparison plot/script, agreement-flag spatial diagnostic.
7. Kernel code update — replace Gibbs hill function with smooth lengthscale function of Rd; re-run LML diagnostic from the earlier debugging session.

Suggested order: 1 → 2 → 3 → 4 → 5, validate (6) before touching kernel code (7) — confirm the covariate itself is sane before it's back inside the GPR that was already unstable once.

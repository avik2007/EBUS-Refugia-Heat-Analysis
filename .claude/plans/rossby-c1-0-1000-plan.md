# [98b22bd] Per-profile c1 over 0-1000 dbar (Rossby kernel step 4)  — APPROVED 2026-10-26, IN PROGRESS

Written 2026-10-26. Branch `feat/rossby_deform_radius_gp`. Approved by the user in full 2026-10-26 (with Step 2b manual review and
negative N^2 kept). After this plan: todo [7b1e4c8] (Antigravity literature checks M1-M8) is #1 (user, 2026-10-26).
Parent plan: `.claude/plans/rossby-radius-kernel-plan.md` (task order step 4). Science basis: report
`ae_plans/agy_research_reports/2026-10-08_argo_mld_pycnocline_and_baroclinic_modes_rossby_radius_review.md`
(§1 verdict 2; Claude critique §5.2 C1/C2).

## User decision (2026-10-26)
- D1 = (a): compute c1 over 0-1000 dbar for every profile. Truncation bias assumed roughly uniform, so the
  kernel multiplier (l = alpha * R_d) absorbs it. D2 (tanh) and D3 (Antigravity feedback) still open.

## Method
- Primary: first baroclinic mode from the vertical-velocity eigenproblem w'' + (N^2 / c^2) w = 0,
  w = 0 at the surface (rigid lid) and at 1000 dbar (flat "bottom", the D1(a) truncation).
  Uniform depth grid, so the matrix is the plain symmetric second difference (avoids report bug C1).
  Solve as a symmetric-definite generalized problem B w = mu A w with B = diag(N^2), A = -D2 (positive
  definite), mu = c^2; c1 = sqrt(largest mu). Works when some N^2 = 0 (no B^-1/2 needed).
- Cross-check: WKB, c1_wkb = (1/pi) * integral_0^H N dz (trapezoid on the same grid).
- R_d = c1 / |f|, f = gsw.f(lat). Reported in km.

## Negative N^2: KEPT, not clipped (user, 2026-10-26)
- User: negative N^2 is regional information, likely more common nearshore in the CCS. Do not discard it.
- Eigen solve uses the real N^2, negatives included. scipy `eigh(a=B, b=A)` needs only A positive definite;
  B = diag(N^2) may be indefinite. Verified 2026-10-26 (scratch `neg_n2_check.py`): constant N gives
  c1 1.5916 / c2 0.7958 vs exact 1.5915 / 0.7958; a 40 m unstable band near the surface gives c1 1.5901
  kept vs 1.5905 clipped. So c1 barely feels thin unstable bands; the information lives in the diagnostics.
- WKB: sqrt(N^2) is undefined where N^2 < 0, so the WKB integral counts only N^2 > 0 levels (unstable
  levels add no phase). This affects the cross-check only; c1_eig is the primary number.
- Per-profile diagnostics from the RAW mid-level N^2 (before regridding, so thin features are not smeared):
  n_neg_n2 (count of negative mid-levels in 0-pbot), neg_thick_m (total thickness of negative N^2, m),
  neg_thick_top100_m (same, top 100 m only), n2_min (most negative N^2, 1/s^2), z_n2_min (its depth, m).
- c1_eig_clip (same solve with negatives set to 0) stored too, so the effect of negatives on c1 is measured
  per profile, not assumed.
- Caveat for interpretation (not for code): negative N^2 in Argo can be real (convection, fronts) or sensor
  artefact (salinity spikes, thermal lag). Open audit item from 2026-09-20: 15% of 2015 profiles have >5%
  inversion levels; a few have 40-80% and passed QC. The diagnostics let the user separate the two.

## Facts this plan rests on (checked 2026-10-26, read-only)
- Data: `AEResults/aedata/profile_pull/californiav3_20150101_20151231_profiles/profiles.parquet`
  (2015, adjusted values, lenient QC). 2,170 profiles with >= 5 QC-passing levels.
- Reach: 2,009 (92.6%) reach >= 990 dbar; 1,792 (82.6%) reach >= 1000; 710 (32.7%) reach >= 1990.
- Level spacing 500-1000 dbar: median 50 dbar (10th pct 2, 90th pct 75).
- `ebus_core/profile_mld.py` already has `qc_mask` and the TEOS-10 chain (SA, CT, gsw.Nsquared) in
  `profile_mld_table` (`:107-149`). scipy 1.15.2 in `ebus-cloud-env`.
- Driver precedent: `ArgoEBUSCloud/compare_holte_mld.py` (argparse `main(argv)`, standalone, not via aebus_cli).

## Steps (each: announce, do, verify, log to recentactions/todo)

### Step 1 — Tests first: `ArgoEBUSCloud/test_baroclinic_modes.py` (new)
- T1 constant N = 5e-3 1/s, H = 1000 m: eigen c1 within 0.5% of N H / pi (1.592 m/s); WKB within 0.5%.
- T2 mode order: second returned speed within 1% of N H / (2 pi) (proves we pick mode 1, not a spurious one).
- T3 same constant N given on Argo-like uneven levels (2 dbar to 200, 10 to 500, 50 to 1000): c1 within 1%
  after regridding (guards report bug C1).
- T4 profile ending shallower than the reach cutoff: c1 NaN, `reaches_pbot` False.
- T5 negative N^2 band KEPT: c1_eig finite and <= c1_eig_clip; WKB finite (skips negative levels).
- T5b diagnostics on a hand-built mid-level profile with known negative levels: n_neg_n2, neg_thick_m,
  neg_thick_top100_m, n2_min, z_n2_min equal hand-computed values.
- T6 `profile_c1_table` on a synthetic levels frame (pattern of `test_profile_mld.py::_one_profile_frame`):
  one row per profile, expected columns, Rd_km = c1_eig / |f| / 1000.
- Run: confirm new tests FAIL (module missing) before Step 2.

### Step 2 — Module `ArgoEBUSCloud/ebus_core/baroclinic_modes.py` (new)
- `n2_on_uniform_grid(n2, z_mid, H, dz=2.0) -> tuple[np.ndarray, np.ndarray]`: NO clipping; linear
  interp onto nodes 0..H; hold constant above the shallowest and below the deepest mid-point.
- `baroclinic_speeds(n2_nodes, dz, n_modes=2) -> np.ndarray`: generalized eigen solve on interior nodes
  (indefinite N^2 allowed), returns c_1..c_n (m/s), descending; NaN where c^2 <= 0.
- `c1_wkb(n2_nodes, dz) -> float`: (1/pi) trapezoid integral of sqrt(N^2), N^2 < 0 contributes 0.
- `negative_n2_diagnostics(n2, z_mid, H) -> dict[str, float]`: the five diagnostics above, from raw mid-levels.
- `profile_c1_table(df, accepted_flags=(1, 2), pbot=1000.0, reach_tol=10.0, dz=2.0) -> pd.DataFrame`:
  reuses `qc_mask` + `PROFILE_KEY`; same TEOS-10 chain as `profile_mld_table` (~5 duplicated lines, no
  refactor of existing code). Depth from `-gsw.z_from_p` (pressure-as-depth would bias c1 ~1%).
  Columns: platform_number, cycle_number, direction, time, data_mode, lat, lon, month, pmax,
  reaches_pbot, c1_eig, c1_eig_clip, c1_wkb, wkb_over_eig, f, Rd_km, n_neg_n2, neg_thick_m,
  neg_thick_top100_m, n2_min, z_n2_min.
- Note: signature takes a levels DataFrame like `profile_mld_table`, not the grid signature
  `(region, lat_step, lon_step, time_step, depth_range)`; profile-level tools have no grid.
- Full docstrings (physical meaning, units) + type hints on every function.

### Step 2a — Sparse solver as an ALTERNATIVE (user, 2026-10-26, after Step 2 found dense eigh ~1.1 s per solve)
- Keep the dense solver. Add `solver: "dense" | "sparse"` to `baroclinic_speeds` and pass it through `profile_c1_table`
  (default "dense", so the reviewed behaviour is unchanged). Sparse = `scipy.sparse.linalg.eigsh(B, k, M=A, which="LA")`.
- Tests first: run the known-answer tests for both solvers (parametrize); add dense-vs-sparse agreement tests (indefinite
  N^2, 0-1000 and 0-2000 m; table on synthetic profiles); unknown solver name raises ValueError.
- Save results for review to `AEResults/aelogs/c1_solver_review_2026-10-26/` (gitignored): pytest output, a benchmark
  script that calls the module's two solvers, and its CSV/text output (values, differences vs exact, timing).
- User reviews BOTH versions at Step 2b.
- DONE 2026-10-26. Then user: default = "sparse" for both functions (pinned by `test_default_solver_is_sparse`).

### Step 2b — USER MANUAL CHECK (hard stop)
- After Step 2, run the new tests (must pass), report results, then STOP.
- User manually reviews `ebus_core/baroclinic_modes.py` and `test_baroclinic_modes.py`.
- No driver, no real-data run until the user says the review is done. Fix anything the user flags, rerun
  tests, and stop again if the fixes are non-trivial.

### Step 3 — Driver `ArgoEBUSCloud/compute_profile_c1.py` (new, argparse like compare_holte_mld.py)
- Reads profiles.parquet; runs `profile_c1_table` at pbot = 1000.
- Adds dist_to_coast_km per profile via `ebus_core.ae_utils.calculate_dist_to_coast` (`ae_utils.py:425`, 10m).
- Negative-N^2 summary: share of profiles with any negative N^2, median neg_thick_m and neg_thick_top100_m,
  median (c1_eig_clip - c1_eig), by coast-distance band (0-50, 50-100, 100-200, 200-500, >500 km), by month,
  and by 2 deg latitude band. Report n per band (2015 floats are mostly offshore; nearshore n may be thin).
- Truncation check (tests the D1(a) "uniform bias" assumption, no new data): on the 710 profiles reaching
  >= 1990 dbar, also run pbot = 2000 and report ratio c1_1000 / c1_2000 (median, IQR, CV) overall, by
  month, and by 2 deg latitude band.
- Writes `c1_0_1000.csv` (+ `c1_truncation_check.csv`) next to profiles.parquet (gitignored data dir).
- Prints: counts (total / reach / NaN), medians + IQR of c1_eig, c1_wkb, wkb_over_eig, Rd_km; by month and
  latitude band. No figures unless the user asks.

### Step 4 — Verify
- `conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud -q` from repo root: all pass (baseline 142 + new).
- Real run on 2015; expect ~2,009 profiles with c1. Sanity: 0-1000 c1 must sit below the 0-2000 WKB median
  of 2.02 m/s found 2026-10-08 [9d3f6a2].
- ast check: every function in the new files has a docstring and full type hints.

### Step 5 — Log
- recentactions entry with numbers; todo update; parent plan status line; memory note.

## Out of scope
R_d smoothing, kernel code, LOFO/k-fold, plots, other years, commits (unless asked), tanh (D2).

## Success criteria
1. T1-T6 pass; full suite passes; user manual review (Step 2b) done.
2. 2015 run completes; counts match the reach facts above; negative-N^2 table by coast distance reported.
3. Truncation ratio spread reported (decides whether D1(a) holds; a large spread means revisit D1).
4. Docstring/type-hint check clean.

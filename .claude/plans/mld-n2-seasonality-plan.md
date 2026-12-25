# DRAFT PLAN (not yet approved): MLD, N2 and their seasonality from Argo T/S/P in the California Current

Status: TABLED 2026-09-19 behind the spatial-window GP pilot. Draft written so it can be looked up and resumed; needs a
brainstorm pass and explicit user approval before any code/data step. Todo entry: top-level item in
`argo_claude_actions/AE_claude_todo.md` ("MLD ... TABLED").

## Scope (user, 2026-09-19)
IN: mixed layer depth (MLD), buoyancy frequency N^2 (stratification), and the SEASONALITY of both; time-series analysis
practice on these series; cross-shore SST gradient. OUT: "heating trends" - that is OHC, handled by the spatial-window GP and
Gibbs work, not here.
- MLD: compute BOTH density-threshold and temperature-threshold, PRIORITIZE density (easier to monitor trends; feeds OHC
  trend work once OHC is interpolated).
- SST: Argo-first (shallowest Argo level); optionally combine/compare with OISST later. Not decided which for the cross-shore gradient.

## Data (facts checked in repo)
- [CORRECTED 2026-09-20 -- MERGED into `rossby-radius-kernel-plan.md`; source is Ifremer ERDDAP `ArgoFloats` via `02_ae_cloud_run.py:74`, not the zarr] (old text follows) Raw source used by the existing ingest: `s3://pangeo-forge-argo-v2/argo.zarr` (opened in `ArgoEBUSCloud/01_ae_cloud_ingestion.py`),
  sliced by lat/lon/time from `get_ae_config(region)` in `ebus_core/ae_utils.py`; Coiled/Dask does the heavy work.
- Existing parquets hold only binned `ohc_per_m` per layer (no per-profile T/S), so a NEW profile-level T, S, pressure product is needed.
- `gsw` (3.6.20) is installed and already used in `ebus_core/argoebus_thermodynamics.py` (`SA_from_SP`, `CT_from_t`, `rho`):
  potential density = `gsw.sigma0(SA, CT)`, N^2 = `gsw.Nsquared(SA, CT, p, lat)`.
- Region/years: californiav3 domain (lat 30.25-47.75, lon -134.75 to -116.75), 2010-2020 to match the OHC work (confirm).
- Unknown yet: number of profiles and size of a profile-level table (0-500 dbar). SIZE IT FIRST (read-only) before ingesting.

## Proposed method (to confirm)
1. Profile-level product: per profile keep platform, time, lat, lon, dist_to_coast_km, and (pres, temp, psal) to ~500 dbar.
   Store as parquet (new S3 prefix or local). Deriving MLD/N2 downstream (not in the ingest) keeps thresholds adjustable.
2. QC: require near-surface data (shallowest obs <= ~10 dbar, else flag/skip the profile), monotonic pressure, drop QC-flagged
   T/S; profiles with no density-threshold crossing reported as MLD = max sampled depth (censored) and flagged.
3. MLD density: depth where sigma0 exceeds sigma0 at 10 dbar by 0.03 kg/m^3 (de Boyer Montegut 2004 convention).
   MLD temperature: depth where T falls 0.2 C below T at 10 dbar. Compare the two; report the disagreement fraction.
4. N^2: profile N^2 via gsw.Nsquared; summarise per profile as (a) mean N^2 in the layer below the MLD (e.g. MLD to MLD+50 m),
   (b) max N^2 and its depth (pycnocline). Exact summaries to decide at brainstorm.
5. SST (Argo): shallowest valid temperature (<= 10 dbar). Cross-shore gradient: SST vs dist_to_coast_km per season.
   Optional later: OISST v2.1 (daily, 0.25 deg) as comparison/combination.
6. Time series: aggregate to monthly (and by cross-shore class: coastal <150 km / mid 150-400 / offshore >=400, and latitude bands),
   then monthly climatology + anomalies, seasonal harmonic fit or STL decomposition, seasonal amplitude/phase per class,
   trend tests with autocorrelation-aware uncertainty (e.g. OLS with HAC/HLN-style correction, Mann-Kendall as robustness check).
   Reuse the repo's Diebold-Mariano/HLN experience where it fits.

## Steps (each needs user approval; log to recentactions after EACH step)
M0. Brainstorm (superpowers:brainstorming) to fix open decisions below, then write the approved plan over this draft.
M1. Read-only sizing: profile counts and profile-level table size for californiav3 2010-2020 (Source of counts: zarr metadata / existing ingest).
M2. Tests first: MLD (density/temp) and N^2 on synthetic profiles with known answer (e.g. step profile -> known MLD).
M3. Implement profile-level extraction + MLD/N^2 functions with the repo's common signature (region, lat_step, lon_step, time_step, depth_range).
M4. Run (local first; any Coiled/S3 write needs explicit cost/approval), audit CSV/parquet under AEResults/.
M5. Time-series analysis + plots (seasonality, cross-shore classes).
M6. Write-up, PR.

## Open decisions (ask at M0)
- Reference depth (10 dbar vs shallower) and thresholds (0.03 kg/m^3, 0.2 C) - standard vs tuned for CCS upwelling/shallow mixed layers.
- Store raw profile-level T/S/P (flexible, big) vs only derived MLD/N^2/SST per profile (small, fixed thresholds).
- Depth of the stored profiles (0-500 dbar?) and years. Where output lives (S3 prefix vs local) and who pays for compute.
- N^2 summary definition; cross-shore classes; whether to feed results into the GP/Gibbs work as covariates later.
- Handling of censored MLD (profiles not deep enough) and of floats with no near-surface data.

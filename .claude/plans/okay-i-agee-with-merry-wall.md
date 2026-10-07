# Plan: `profile_pull` config kind + Holte per-profile MLD comparison

Status: DRAFT for approval 2026-10-07. Nothing implemented. Branch: stay on `feat/rossby_deform_radius_gp` (no new branch without explicit permission).

## Context
Profile-level Argo T/S/P pulls (needed for MLD, N2, c1, R_d) currently live in throwaway scripts in the gitignored `AEResults/aeplots/rossby_profiles_2015/`
(`pull_2015_adjusted.py`, `rossby_2015_plots.py`, `mld_sensitivity_2015.py`). The 2015 cache is gone. User wants every pull recorded as a config file
(config hash + manifest + registry), like analysis/ingestion runs, and the scripts to live in the repo. First consumer: per-profile comparison of our 2015 MLD
against Holte et al. 2017 (`mixedlayer.ucsd.edu`, files already in scratchpad `holte_mld/`, 433 MB, outside the repo).

Findings that shape the design (from code read, file:line):
- `config_kind` is a per-class `Literal` (`config_schema.py:78,481`), dispatched by a hand-written if-chain in `load_config` (`:638-658`). No pydantic union.
- `derive_run_id` (`runner.py:27-83`) and `append_registry` assume lat/lon/time steps and depth_range; `build_manifest` mislabels any non-ingestion as "analysis" (`runner.py:115`).
- `run_ingestion` (`runner.py:306-366`) is the template: seam fn (`_call_run_ingestion`), aelogs dir constant, `check_collision`, manifest, registry.
- `capture_env` is conda-only (`manifest.py:132-163`) and `test_capture_env_includes_key_packages_and_python` shells out to real conda. Coordinate with the Docker/uv item.
- THREE divergent ERDDAP URL builders exist (`02_ae_cloud_run.py:~72`, `ae_utils.py:239-257`, the pull script). Rules that must survive: host `erddap.ifremer.fr`, `%3E`/`%3C` pre-encoded.
- `.gitignore` ignores `AEResults`, `*.csv`; `*.parquet` is NOT ignored, so caches must stay under `AEResults/`.

## Decisions (recommended; confirm at approval)
1. **New kind `profile_pull`**, `ProfilePullConfig`, `schema_version: Literal[1]` (new class, existing kinds untouched, no bump of analysis/ingestion).
2. **Fields:** `config_kind`, `legacy_backfill`, `region` (registry-validated), `date_start`, `date_end`, `variables` (list, validated against allowed ERDDAP names),
   `use_adjusted: bool`, `qc: QCPolicyBlock` (reuse existing, default `[1,2]`), `chunk: "month"`, `description`. NO lat/lon/time steps, NO depth_range.
   Bounds come from the region registry, not duplicated in the config.
3. **run_id:** `{region}_{YYYYMMDD}_{YYYYMMDD}_profiles` (new branch in `derive_run_id`).
4. **Outputs:** `AEResults/aedata/profile_pull/<run_id>/YYYY-MM.csv` (raw monthly cache, same as the old script) + `profiles.parquet` (consolidated). Manifest/aelogs in
   `AEResults/aelogs/profile_pull/<run_id>/`. Local only, no S3, no Coiled.
5. **Scope: pull only.** Lenient/strict QC masks and profile physics (sigma0, N2, MLD) are NOT in the runner. They go in a separate analysis module (Part B), so the pull stays pure I/O.
6. **Registry:** reuse existing `_REGISTRY_FIELDS` (`depth_range` = null is tolerated); `kind` = `"profile_pull"`. No registry schema change.

## Part A: config kind (tests first, one step at a time, log to recentactions after each)
A1. **Tests** in `ArgoEBUSCloud/test_mlops_foundation.py` (new section banner, same style as the existing config/dispatch tests): valid minimal config; unknown key rejected;
    unknown region; bad dates; bad variable name; `load_config` returns `ProfilePullConfig`; error message names all three kinds; hash ignores `description`;
    `derive_run_id` format; `build_manifest` kind == `"profile_pull"`; `run_profile_pull` dispatch via monkeypatched seam (kwargs, manifest + registry written, collision `rerun`/raise);
    URL builder test (host, `%3E`/`%3C`, adjusted+qc columns requested); month-range test (Feb leap/non-leap, Dec); CLI `validate`/`pull` subprocess tests. Run: all RED.
A2. **`ebus_core/config_schema.py`:** add `ProfilePullConfig`; extend `load_config` if-chain and return `Union`; update error text. Copy validators `region`, `_dates_ordered` (existing pattern; do not refactor the duplicates).
A3. **New `ebus_core/profile_pull.py`** (tested, importable, no import-time side effects, shared signature spirit but pull-specific): `build_erddap_url(variables, lat, lon, t0, t1) -> str`,
    `month_ranges(date_start, date_end) -> list[tuple[str,str]]`, `fetch_month(...) -> Path` (cache-skip, 3 retries, as old script), `pull_profiles(cfg, out_dir) -> dict` (loops months, consolidates parquet, returns row/profile/float counts + per-mode counts).
    Port logic from `pull_2015_adjusted.py:49-118`; do not import from it. Full docstrings, comments, type hints (mandatory).
A4. **`ebus_core/runner.py`:** add `PROFILE_PULL_AELOGS_DIR`, `PROFILE_PULL_DATA_DIR`, seam `_call_profile_pull`, `run_profile_pull` (clone of `run_ingestion` flow), `derive_run_id` branch, `build_manifest` kind/inputs branch
    (`inputs.source = "erddap"`, URL template, variable list; `outputs` = parquet path + counts). Force-overwrite clears aelogs AND the run's data dir (stated in docstring).
A5. **`aebus_cli.py`:** `cmd_pull` + `pull` subparser; `validate` manifest-path `elif`; `list --kind` choices add `profile_pull`; docstring. Exit codes unchanged (2 config, 3 collision).
A6. **Config:** `configs/californiav3/californiav3_20150101_20151231_profiles.yaml` (+ `aebus validate`).
A7. **Docs:** `configs/README.md` (new kind section), `ae_file_structure.txt`, `AE_claude_recentactions.md`, remove this item from todo. Check docstring + type-hint on every function before reporting done.
A8. **Old scripts:** after the new module reproduces the old counts (715,942 rows / 2,291 profiles / 55 floats for 2015), move `rossby_2015_plots.py` and `mld_sensitivity_2015.py` out of the gitignored dir into tracked
    `ArgoEBUSCloud/rossby_exploration/` (git mv not applicable, they are untracked: copy + commit), repoint them at the pulled parquet, fix hardcoded `REPO` path. `pull_2015_adjusted.py` is superseded: mark in docstring, do NOT delete (hard stop; ask).

## Part B: Holte per-profile comparison (user approved option 1 on 2015-10-07)
B1. Run `aebus validate` + `aebus pull` on the 2015 config (ERDDAP, ~40 s, $0). Evidence: counts equal the old run.
B2. New tracked script `ArgoEBUSCloud/compare_holte_mld.py` (docstring/hints mandatory): load `Argo_mixedlayers_all_04142022.nc` via `xarray` (path as CLI arg, file stays outside repo),
    convert `profiledate` (days from Jan-1-0000, MATLAB datenum: subtract 366 for Python ordinal), filter 2015 + californiav3 box, join to our lenient-QC profiles on
    `(floatnumber, profilenumber)` == `(platform_number, cycle_number)`; fall back to date+lat/lon match for unmatched; report match rate FIRST.
B3. Compare: our density-threshold MLD (definition A, 0.03, shallowest-level ref) vs Holte `dt_mld`; our pycnocline/other MLD defs vs `da_mld`. Outputs: scatter, difference histogram by month, worst-N profile list
    (cross-check against the density-inversion floats), Holte `status` (delayed vs real-time) split. Saves PNG + CSV under `AEResults/aeplots/holte_compare/`.
B4. Then climatology comparison (option 2) from the same file + `monthlyclim` (num per box reported). Separate step, separate approval to proceed.
Success criteria: join rate reported with counts; median/IQR of (ours - Holte `dt_mld`) per month printed; any month with |median diff| > 5 dbar flagged for investigation, not hidden.

## Verification
- `conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud/test_mlops_foundation.py ArgoEBUSCloud/test_thermodynamics.py` from repo root: baseline 96 passed before; all new tests red then green; no regressions.
- `aebus validate` / `aebus pull` / `aebus list --kind profile_pull` / `aebus show <run_id>` on the 2015 config; manifest has git SHA, config hash, counts.
- Re-run `aebus pull` unchanged -> verdict `rerun`, no collision; edit the config -> exit 3 collision.
- B2: printed join rate and per-month diff table.

## Out of scope / interactions
- Docker/uv migration (todo top): this plan keeps `capture_env` untouched; if migration lands first, the pull's manifest uses whatever `capture_env` becomes.
- No S3, no Coiled, no deletes, no new branch, no commit/push unless asked.
- Needs user answers at approval: (1) put exploration scripts in `ArgoEBUSCloud/rossby_exploration/`? (2) commit grouping (suggest: A1-A5 one commit, A6-A7 one, B separate).

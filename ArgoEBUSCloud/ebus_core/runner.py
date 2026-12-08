"""
Runner module for the ArgoEBUS MLOps foundation.

Wraps the existing pipeline functions (script 02 ingestion, scripts 05/07
analysis) with a uniform interface that:
- accepts a validated pydantic config
- derives the canonical run_id (matching existing AEResults/aelogs/ naming)
- runs the collision detector
- captures wall-clock duration
- writes a manifest.json + appends to the JSONL registry
"""
import datetime as _dt
import shutil
import time as _time
from pathlib import Path
from typing import Any, Dict, Optional, Union

from ebus_core.ae_utils import fmt_dec, get_ebus_registry
from ebus_core.config_schema import AnalysisConfig, IngestionConfig, ProfilePullConfig
from ebus_core.profile_pull import request_columns
from ebus_core.manifest import (
    append_registry, canonical_config_dict,
    capture_code, capture_env, capture_host, check_collision, config_hash,
    write_manifest, _find_repo_root,
)


def derive_run_id(cfg: Union[IngestionConfig, AnalysisConfig, ProfilePullConfig]) -> str:
    """
    Reproduce the canonical run_id naming used by existing scripts.

    Output format:
        {region}_{date_start_compact}_{date_end_compact}
        _res{lat}x{lon}_t{time_step}_d{depth0}_{depth1}{run_suffix}

    Example: california_20150101_20151231_res0_5x0_5_t30_0_d150_400_3dmatern_w45

    WHY THIS FUNCTION EXISTS — BACKWARD COMPATIBILITY:
        Existing AEResults/aelogs/ directory trees, CV pickle filenames, and
        the run registry (runs.jsonl) all use this exact naming scheme. Any
        deviation would break collision detection, manifest lookups, and
        manual result inspection. This function is the single authoritative
        source of truth for the naming rule.

    INPUTS:
        cfg — a fully-validated pipeline config (IngestionConfig or
              AnalysisConfig). All fields have already passed pydantic
              validation; no further sanitisation is needed here.
              - cfg.region: string region tag, e.g. "california"
              - cfg.date_start/date_end: datetime objects, formatted YYYYMMDD
              - cfg.lat_step/lon_step/time_step: floats; the decimal point is
                replaced with underscore via fmt_dec (filesystem-safe)
              - cfg.depth_range: Tuple[int, int] bounding the depth layer
              - cfg.gpr.run_suffix (AnalysisConfig only): kernel/window tag
                such as "_3dmatern_w45". The leading underscore is part of
                the tag and is owned by the config — do NOT add one here.

    OUTPUT:
        A string used as:
          - the run_id field written into manifest.json
          - the collision-detection key (duplicate runs share the same id)
          - the output directory / log-file name under AEResults/aelogs/

    Where:
      - dates are YYYYMMDD (no separators)
      - lat/lon/time floats use underscore for the decimal point
        (matches existing convention: 0.5 -> "0_5", 10.0 -> "10_0")
      - depth bounds are plain integers and need no decimal conversion
      - run_suffix only applies to AnalysisConfig and is appended verbatim
    """
    region = cfg.region
    ds = cfg.date_start.strftime("%Y%m%d")
    de = cfg.date_end.strftime("%Y%m%d")
    if isinstance(cfg, ProfilePullConfig):
        # A profile pull has no grid steps or depth layer: {region}_{start}_{end}_profiles.
        return f"{region}_{ds}_{de}_profiles"
    lat = fmt_dec(cfg.lat_step)
    lon = fmt_dec(cfg.lon_step)
    t = fmt_dec(cfg.time_step)
    d0, d1 = cfg.depth_range
    # depth_range is Tuple[int, int] — integers format cleanly as "150", "400"
    # without needing decimal substitution, unlike lat/lon/time which are
    # floats and would produce "150.0" without _fmt_dec treatment.
    base = f"{region}_{ds}_{de}_res{lat}x{lon}_t{t}_d{d0}_{d1}"
    if isinstance(cfg, AnalysisConfig):
        return base + cfg.gpr.run_suffix
    return base



def build_manifest(
    cfg: Union[IngestionConfig, AnalysisConfig, ProfilePullConfig],
    outputs: Dict[str, Any],
    inputs_extra: Dict[str, Any],
    duration_sec: float,
    packages_dest: Optional[Path],
    cwd: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Assemble a complete manifest dict from a validated config + execution metadata.

    WHY: Pure function — no IO besides read-only subprocess calls in capture_*.
    Separating assembly from writing lets tests verify manifest structure without
    touching the filesystem.

    INPUTS:
      cfg            — validated pipeline config (IngestionConfig or AnalysisConfig)
      outputs        — dict of output paths produced by the run (caller fills this)
      inputs_extra   — caller-supplied provenance: parquet_etag, erddap lineage, etc.
      duration_sec   — wall-clock seconds for the pipeline run
      packages_dest  — where to save the full installed-package list,
                       name==version per line (None = skip)
      cwd            — working directory for git capture (None = cwd of process)

    OUTPUT: dict with these top-level keys:
      schema_version, kind, run_id, config_hash, created_at, duration_sec,
      config, code, env, inputs, outputs, host
      Ready to pass to write_manifest().
    """
    if isinstance(cfg, IngestionConfig):
        kind = "ingestion"
    elif isinstance(cfg, ProfilePullConfig):
        kind = "profile_pull"
    else:
        kind = "analysis"

    # Build inputs block. Analysis carries the S3 parquet pointer + any caller
    # extras (etag, erddap lineage). Ingestion has no upstream S3 input.
    if isinstance(cfg, AnalysisConfig):
        # inputs_extra first so config-derived fields (source, s3_path, ingestion_run_id)
        # always take precedence — callers cannot accidentally overwrite provenance fields.
        inputs: Dict[str, Any] = {
            **inputs_extra,
            "source": cfg.input.source,
            "s3_path": cfg.input.s3_path,
            "ingestion_run_id": cfg.input.ingestion_run_id,
        }
    else:
        inputs = {**inputs_extra, "source": "erddap"}

    # The repo's uv.lock sits at the git root, found the same way capture_code finds it.
    repo_lock_path = _find_repo_root(Path(cwd) if cwd else Path.cwd()) / "uv.lock"
    env_block = capture_env(repo_lock_path=repo_lock_path, packages_dest=packages_dest)
    # §A.4: teos10_convention is a convention family tag ("gsw-3.x"), not a pinned
    # version. GSW 3.x changed unit conventions and function signatures vs pre-3.0,
    # so runs with different major versions are not directly comparable. This is
    # deliberately NOT read from the installed gsw version — it names the API family.
    env_block["teos10_convention"] = "gsw-3.x"

    return {
        # Schema 2 (2026-12-08): env block from uv (lock hash, installed versions), not conda.
        "schema_version": 2,
        "kind": kind,
        "run_id": derive_run_id(cfg),
        "config_hash": config_hash(cfg),
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "duration_sec": duration_sec,
        "config": canonical_config_dict(cfg),
        "code": capture_code(cwd=cwd),
        "env": env_block,
        "inputs": inputs,
        "outputs": outputs,
        "host": capture_host(),
    }


def _call_run_diagnostic_inspection(**kwargs: Any) -> Any:
    # Thin shim: defers import of the GPR script so runner.py stays cheap to import.
    # Tests monkeypatch this whole function instead of the real script.
    # kwargs: forwarded verbatim to script 05's run_diagnostic_inspection; return
    # is whatever that function returns (normally a dict, see run_analysis below).
    import importlib.util
    import sys
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "05_ae_update_tomatern0.5.py"
    spec = importlib.util.spec_from_file_location("script_05", script_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["script_05"] = mod
    spec.loader.exec_module(mod)
    return mod.run_diagnostic_inspection(**kwargs)


def run_analysis(
    cfg: AnalysisConfig,
    registry_path: Optional[Path] = None,
    force_overwrite: bool = False,
) -> Dict[str, Any]:
    # Execute one GPR analysis run end-to-end with manifest + collision detection.
    # Steps: derive run_id → collision check → dispatch → build manifest → write → registry.
    run_id = derive_run_id(cfg)
    aelogs_dir = Path(cfg.outputs.aelogs_dir) / run_id
    manifest_path = aelogs_dir / "manifest.json"
    cfg_hash = config_hash(cfg)

    verdict = "fresh"
    if force_overwrite and aelogs_dir.exists():
        shutil.rmtree(aelogs_dir)
    else:
        verdict = check_collision(manifest_path, new_hash=cfg_hash)

    aelogs_dir.mkdir(parents=True, exist_ok=True)

    # Pass ALL GPR config fields; the real shim filters to accepted params.
    # Tests verify kernel_type + window_size_days reach the shim.
    dispatch_kwargs = {
        "region": cfg.region,
        "lat_step": cfg.lat_step,
        "lon_step": cfg.lon_step,
        "time_step": cfg.time_step,
        "depth_range": cfg.depth_range,
        # Analysis window: lets script 05 locate the matching year's parquet.
        "date_start": cfg.date_start,
        "date_end": cfg.date_end,
        "mode": cfg.gpr.mode,
        "kernel_type": cfg.gpr.kernel_type,
        "window_size_days": cfg.gpr.window_size_days,
        "step_size_days": cfg.gpr.step_size_days,
        "min_bins": cfg.gpr.min_bins,
        "noise_val": cfg.gpr.noise_val,
        "time_ls_bounds_days": cfg.gpr.time_ls_bounds_days,
        "run_suffix": cfg.gpr.run_suffix,
    }
    # Derive the single spatial_ls_upper_bound the GPR function expects from the
    # per-axis bounds stored in config. The physics engine takes one scalar upper
    # bound for the spatial length-scale search; we use the looser (larger) of the
    # two axes so neither lat nor lon is over-constrained. Omitting the key when
    # bounds are null lets the script default (10.0) apply — correct for legacy
    # configs that predate split-anisotropy bounds.
    if cfg.gpr.lat_ls_bounds is not None and cfg.gpr.lon_ls_bounds is not None:
        dispatch_kwargs["spatial_ls_upper_bound"] = max(
            cfg.gpr.lat_ls_bounds[1], cfg.gpr.lon_ls_bounds[1]
        )

    # When kernel_type='gibbs', forward KernelGibbsBlock fields as a plain dict so
    # script 05 / analyze_rolling_correlations can construct GibbsKernel without
    # importing pydantic. Includes anisotropy_lat_lon_ratio_bounds for learnable ratio.
    if cfg.gpr.kernel_type == 'gibbs' and cfg.gpr.kernel_gibbs is not None:
        gb = cfg.gpr.kernel_gibbs
        dispatch_kwargs['gibbs_params'] = {
            'l_min_km': gb.l_min_km,
            'l_max_km': gb.l_max_km,
            'd_transition_init_km': gb.d_transition_init_km,
            'd_transition_bounds_km': tuple(gb.d_transition_bounds_km),
            'k_steepness_init': gb.k_steepness_init,
            'k_steepness_bounds': tuple(gb.k_steepness_bounds),
            'anisotropy_lat_lon_ratio': gb.anisotropy_lat_lon_ratio,
            'anisotropy_lat_lon_ratio_bounds': tuple(gb.anisotropy_lat_lon_ratio_bounds),
        }

    t0 = _time.time()
    dispatch_result = _call_run_diagnostic_inspection(**dispatch_kwargs)
    duration = _time.time() - t0

    # Non-dict return is not a recognized success contract (legacy scripts may
    # return None or a plain value). Force "incomplete" so a broken return
    # doesn't accidentally mark a run as finalized via a guessed path.
    if isinstance(dispatch_result, dict):
        audit_csv = dispatch_result.get("audit_csv")
        status = "finalized" if audit_csv and Path(audit_csv).exists() else "incomplete"
    else:
        audit_csv = str(aelogs_dir / f"audit_{run_id}.csv")
        status = "incomplete"

    snapshots_dir = str(Path(cfg.outputs.aeplots_dir) / f"snapshot_{run_id}")

    manifest = build_manifest(
        cfg,
        outputs={
            "aelogs_dir": str(aelogs_dir),
            "audit_csv": audit_csv,
            "snapshots_dir": snapshots_dir,
        },
        inputs_extra={},
        duration_sec=duration,
        packages_dest=aelogs_dir / "env_packages.txt",
    )
    write_manifest(manifest, manifest_path)
    if registry_path is not None:
        append_registry(manifest, registry_path, manifest_path, status=status)

    return {
        "run_id": run_id,
        "manifest_path": str(manifest_path),
        "duration_sec": duration,
        "verdict": verdict,
    }


# Default manifest output root for ingestion runs. Module-level so tests can
# monkeypatch via symbol name without touching the filesystem.
INGESTION_AELOGS_DIR = Path("AEResults/aelogs/ingestion")


def _call_run_ingestion(**kwargs: Any) -> Any:
    # Thin shim around script 02's run_ingestion_pipeline seam.
    # Tests monkeypatch this entire function; production loads the real script.
    # kwargs: forwarded verbatim to script 02's run_ingestion_pipeline.
    import importlib.util
    import sys
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "02_ae_cloud_run.py"
    spec = importlib.util.spec_from_file_location("script_02", script_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["script_02"] = mod
    spec.loader.exec_module(mod)
    if hasattr(mod, "run_ingestion_pipeline"):
        return mod.run_ingestion_pipeline(**kwargs)
    raise RuntimeError(
        "02_ae_cloud_run.py must expose run_ingestion_pipeline(**kwargs); "
        "this is the MLOps runner seam."
    )


def run_ingestion(
    cfg: IngestionConfig,
    registry_path: Optional[Path] = None,
    force_overwrite: bool = False,
) -> Dict[str, Any]:
    # Execute one cloud-ingestion run end-to-end with manifest + collision detection.
    # Mirrors run_analysis() but writes under INGESTION_AELOGS_DIR.
    run_id = derive_run_id(cfg)
    aelogs_dir = INGESTION_AELOGS_DIR / run_id
    manifest_path = aelogs_dir / "manifest.json"
    cfg_hash = config_hash(cfg)

    verdict = "fresh"
    if force_overwrite and aelogs_dir.exists():
        shutil.rmtree(aelogs_dir)
    else:
        verdict = check_collision(manifest_path, new_hash=cfg_hash)
    aelogs_dir.mkdir(parents=True, exist_ok=True)

    dispatch_kwargs = {
        "region": cfg.region,
        "lat_step": cfg.lat_step,
        "lon_step": cfg.lon_step,
        "time_step": cfg.time_step,
        "depth_range": cfg.depth_range,
        "date_start": cfg.date_start,
        "date_end": cfg.date_end,
        "n_workers": cfg.cloud.n_workers,
        "worker_region": cfg.cloud.worker_region,
        "s3_bucket": cfg.s3.bucket,
    }

    t0 = _time.time()
    result = _call_run_ingestion(**dispatch_kwargs)
    duration = _time.time() - t0

    inputs_extra = {
        "parquet_etag": result.get("etag"),
        "parquet_size_bytes": result.get("size_bytes"),
    }
    outputs = {
        "aelogs_dir": str(aelogs_dir),
        "s3_path": result.get("s3_path"),
    }

    manifest = build_manifest(
        cfg, outputs=outputs, inputs_extra=inputs_extra,
        duration_sec=duration,
        packages_dest=aelogs_dir / "env_packages.txt",
    )
    write_manifest(manifest, manifest_path)
    if registry_path is not None:
        append_registry(manifest, registry_path, manifest_path)

    return {
        "run_id": run_id,
        "manifest_path": str(manifest_path),
        "s3_path": result.get("s3_path"),
        "duration_sec": duration,
        "verdict": verdict,
    }


# Default roots for profile-pull runs. Module-level so tests can monkeypatch by symbol name.
# Manifests go under aelogs (like every run); the bulky monthly CSV cache + parquet go under
# aedata, which lives inside the gitignored AEResults/ (a bare *.parquet elsewhere would be tracked).
PROFILE_PULL_AELOGS_DIR = Path("AEResults/aelogs/profile_pull")
PROFILE_PULL_DATA_DIR = Path("AEResults/aedata/profile_pull")


def _call_profile_pull(**kwargs: Any) -> Dict[str, Any]:
    """
    Thin shim around ebus_core.profile_pull.pull_profiles; tests monkeypatch this whole function.

    INPUT: kwargs -- forwarded verbatim to pull_profiles (lat, lon, date_start, date_end,
        columns, out_dir). OUTPUT: the summary dict pull_profiles returns (parquet_path, counts).
    """
    from ebus_core.profile_pull import pull_profiles

    return pull_profiles(**kwargs)


def run_profile_pull(
    cfg: ProfilePullConfig,
    registry_path: Optional[Path] = None,
    force_overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Execute one profile-level ERDDAP pull end-to-end with manifest + collision detection.

    WHY: gives profile pulls the same reproducibility record (config hash, git SHA, env, counts)
    as analysis and ingestion runs. Mirrors run_ingestion().

    INPUTS: cfg -- validated ProfilePullConfig. registry_path -- JSONL registry to append to
        (None = skip). force_overwrite -- if True, delete BOTH this run's aelogs dir and its data
        dir (monthly CSV cache + parquet) before pulling, bypassing the collision check.
    OUTPUT: dict with run_id, manifest_path, parquet_path, n_rows, n_profiles, n_floats,
        duration_sec and verdict ("fresh" or "rerun"). Raises ManifestCollisionError if the same
        run_id exists with a different config hash.
    """
    run_id = derive_run_id(cfg)
    aelogs_dir = PROFILE_PULL_AELOGS_DIR / run_id
    data_dir = PROFILE_PULL_DATA_DIR / run_id
    manifest_path = aelogs_dir / "manifest.json"
    cfg_hash = config_hash(cfg)

    verdict = "fresh"
    if force_overwrite and (aelogs_dir.exists() or data_dir.exists()):
        shutil.rmtree(aelogs_dir, ignore_errors=True)
        shutil.rmtree(data_dir, ignore_errors=True)
    else:
        verdict = check_collision(manifest_path, new_hash=cfg_hash)
    aelogs_dir.mkdir(parents=True, exist_ok=True)

    # Spatial box comes from the region registry, not the config, so it cannot drift between runs.
    bounds = get_ebus_registry()[cfg.region]
    columns = request_columns(cfg.variables, cfg.use_adjusted)
    dispatch_kwargs = {
        "lat": tuple(bounds["lat"]),
        "lon": tuple(bounds["lon"]),
        "date_start": cfg.date_start,
        "date_end": cfg.date_end,
        "columns": columns,
        "out_dir": data_dir,
    }

    t0 = _time.time()
    result = _call_profile_pull(**dispatch_kwargs)
    duration = _time.time() - t0

    inputs_extra = {
        "erddap_dataset_id": "ArgoFloats",
        "erddap_host": "erddap.ifremer.fr",
        "lat": list(dispatch_kwargs["lat"]),
        "lon": list(dispatch_kwargs["lon"]),
        "columns": columns,
    }
    outputs = {
        "aelogs_dir": str(aelogs_dir),
        "data_dir": str(data_dir),
        "parquet_path": result.get("parquet_path"),
        "n_rows": result.get("n_rows"),
        "n_profiles": result.get("n_profiles"),
        "n_floats": result.get("n_floats"),
        "profiles_by_data_mode": result.get("profiles_by_data_mode"),
    }

    manifest = build_manifest(
        cfg, outputs=outputs, inputs_extra=inputs_extra,
        duration_sec=duration,
        packages_dest=aelogs_dir / "env_packages.txt",
    )
    write_manifest(manifest, manifest_path)
    if registry_path is not None:
        append_registry(manifest, registry_path, manifest_path)

    return {
        "run_id": run_id,
        "manifest_path": str(manifest_path),
        "parquet_path": result.get("parquet_path"),
        "n_rows": result.get("n_rows"),
        "n_profiles": result.get("n_profiles"),
        "n_floats": result.get("n_floats"),
        "duration_sec": duration,
        "verdict": verdict,
    }

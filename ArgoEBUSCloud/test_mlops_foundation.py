"""Tests for the MLOps foundation: config schema, manifest, runner, CLI."""
import datetime as dt

import pytest
from pydantic import ValidationError

from ebus_core.config_schema import (
    AnalysisConfig,
    GPRBlock,
    IngestionConfig,
    PhysicsParamsBlock,
    QCPolicyBlock,
)


def test_ingestion_config_valid_minimal():
    cfg = IngestionConfig(
        schema_version=1,
        config_kind="ingestion",
        region="californiav2",
        date_start=dt.date(2015, 1, 1),
        date_end=dt.date(2015, 12, 31),
        lat_step=0.5,
        lon_step=0.5,
        time_step=10.0,
        depth_range=(0, 100),
    )
    assert cfg.region == "californiav2"
    assert cfg.depth_range == (0, 100)
    assert cfg.cloud.backend == "coiled"  # default


def test_qc_policy_defaults_and_validation():
    # Default qc_policy attaches with [1, 2] flags
    cfg = IngestionConfig(
        schema_version=1,
        config_kind="ingestion",
        region="californiav2",
        date_start=dt.date(2015, 1, 1),
        date_end=dt.date(2015, 12, 31),
        lat_step=0.5,
        lon_step=0.5,
        time_step=10.0,
        depth_range=(0, 100),
    )
    assert cfg.qc_policy.argo_qc_flags_accepted == [1, 2]

    # Flag 8 (interpolated) is in Argo domain — should validate
    qc = QCPolicyBlock(argo_qc_flags_accepted=[1, 2, 8])
    assert 8 in qc.argo_qc_flags_accepted

    # Flag 99 not in Argo domain — should raise
    with pytest.raises(ValidationError):
        QCPolicyBlock(argo_qc_flags_accepted=[99])


def test_ingestion_config_unknown_key_rejected():
    with pytest.raises(ValidationError) as excinfo:
        IngestionConfig(
            schema_version=1,
            config_kind="ingestion",
            region="californiav2",
            date_start=dt.date(2015, 1, 1),
            date_end=dt.date(2015, 12, 31),
            lat_step=0.5,
            lon_step=0.5,
            time_step=10.0,
            depth_range=(0, 100),
            mystery_key="nope",
        )
    assert "mystery_key" in str(excinfo.value)


def test_ingestion_config_unknown_region_rejected():
    with pytest.raises(ValidationError) as excinfo:
        IngestionConfig(
            schema_version=1,
            config_kind="ingestion",
            region="atlantis",
            date_start=dt.date(2015, 1, 1),
            date_end=dt.date(2015, 12, 31),
            lat_step=0.5,
            lon_step=0.5,
            time_step=10.0,
            depth_range=(0, 100),
        )
    assert "atlantis" in str(excinfo.value)


def test_ingestion_config_bad_dates_rejected():
    with pytest.raises(ValidationError) as excinfo:
        IngestionConfig(
            schema_version=1,
            config_kind="ingestion",
            region="californiav2",
            date_start=dt.date(2016, 1, 1),
            date_end=dt.date(2015, 12, 31),
            lat_step=0.5,
            lon_step=0.5,
            time_step=10.0,
            depth_range=(0, 100),
        )
    assert "date_start" in str(excinfo.value).lower() or "date_end" in str(excinfo.value).lower()


def test_ingestion_config_bad_depth_range_rejected():
    with pytest.raises(ValidationError):
        IngestionConfig(
            schema_version=1,
            config_kind="ingestion",
            region="californiav2",
            date_start=dt.date(2015, 1, 1),
            date_end=dt.date(2015, 12, 31),
            lat_step=0.5,
            lon_step=0.5,
            time_step=10.0,
            depth_range=(100, 100),  # top == bottom — must fail
        )


# ---------------------------------------------------------------------------
# Task 1.3: AnalysisConfig + sub-block tests
# ---------------------------------------------------------------------------


def _valid_analysis_kwargs():
    # Returns a dict of kwargs that build a valid AnalysisConfig.
    # Uses canonical Source-layer FX2 config: californiav2, t=10d, d=150–400m,
    # Matern-0.5 kernel. All fields are representative of a real production run.
    return dict(
        schema_version=1,
        config_kind="analysis",
        input={
            "source": "s3",
            "s3_path": (
                "s3://argo-ebus-project-data-abm/"
                "californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400.parquet"
            ),
        },
        region="californiav2",
        date_start=dt.date(2015, 1, 1),
        date_end=dt.date(2015, 12, 31),
        lat_step=0.5,
        lon_step=0.5,
        time_step=10.0,
        depth_range=(150, 400),
        gpr={
            "mode": "3D",
            "kernel_type": "matern0.5",
            "window_size_days": 45,
            "step_size_days": 10,
            "min_bins": 10,
            "noise_val": 0.1,
            "time_ls_bounds_days": (15.0, 45.0),
            "lat_ls_bounds": (1.0e-2, 10.0),
            "lon_ls_bounds": (1.0e-2, 5.0),
            "run_suffix": "_3dmatern_w45",
        },
        description="canonical Source FX2",
    )


def test_analysis_config_valid():
    # Happy-path: canonical FX2 config parses cleanly and exposes expected defaults.
    cfg = AnalysisConfig(**_valid_analysis_kwargs())
    assert cfg.gpr.kernel_type == "matern0.5"
    assert cfg.outputs.aelogs_dir == "AEResults/aelogs"
    assert cfg.outputs.generate_snapshots is True


def test_analysis_config_bin_aliasing_rejected():
    """time_step (10) > step_size_days (5) creates bin-aliasing — must reject."""
    bad = _valid_analysis_kwargs()
    bad["gpr"]["step_size_days"] = 5
    with pytest.raises(ValidationError) as excinfo:
        AnalysisConfig(**bad)
    assert "step_size_days" in str(excinfo.value) or "time_step" in str(excinfo.value)


def test_analysis_config_time_lower_bound_below_bin_rejected():
    """time_ls_bounds_days[0] (5.0) < time_step (10.0) — must reject."""
    bad = _valid_analysis_kwargs()
    bad["gpr"]["time_ls_bounds_days"] = (5.0, 45.0)
    with pytest.raises(ValidationError) as excinfo:
        AnalysisConfig(**bad)
    assert "time_ls_bounds_days" in str(excinfo.value).lower()


def test_gpr_polymorphic_kernel_blocks_exclusive():
    # kernel_type=rbf but kernel_matern05 is also set — must raise because
    # exactly one sub-block (matching kernel_type) may be non-None.
    with pytest.raises(ValidationError):
        GPRBlock(
            kernel_type="rbf",
            lat_ls_bounds=(1e-2, 10.0),
            lon_ls_bounds=(1e-2, 5.0),
            kernel_matern05={},  # non-matching block set — should reject
        )


def test_lat_lon_ls_bounds_split_validates():
    # Valid split bounds pass; swapped (lower > upper) must reject.
    g = GPRBlock(
        lat_ls_bounds=(1e-2, 10.0),
        lon_ls_bounds=(1e-2, 5.0),
    )
    assert g.lat_ls_bounds == (1e-2, 10.0)

    with pytest.raises(ValidationError):
        GPRBlock(lat_ls_bounds=(10.0, 5.0))  # lower > upper — must fail


def test_physics_params_depth_ordering():
    # When both ohc_depth_top_m and ohc_depth_bot_m are supplied and top >= bot,
    # the model_validator must raise ValidationError.
    with pytest.raises(ValidationError):
        PhysicsParamsBlock(ohc_depth_top_m=400, ohc_depth_bot_m=150)  # top > bot


def test_analysis_config_ohc_bot_exceeds_depth_range():
    # ohc_depth_bot_m > depth_range[1] must raise ValidationError
    from pydantic import ValidationError
    kwargs = _valid_analysis_kwargs()
    # depth_range is (150, 400); set ohc_depth_bot_m to 500 — outside range
    kwargs["physics_params"] = {"ohc_depth_bot_m": 500}
    with pytest.raises(ValidationError, match="ohc_depth_bot_m"):
        AnalysisConfig(**kwargs)


def test_analysis_config_ohc_top_below_depth_range():
    # ohc_depth_top_m < depth_range[0] must raise ValidationError
    from pydantic import ValidationError
    kwargs = _valid_analysis_kwargs()
    # depth_range is (150, 400); set ohc_depth_top_m to 100 — above the layer
    kwargs["physics_params"] = {"ohc_depth_top_m": 100}
    with pytest.raises(ValidationError, match="ohc_depth_top_m"):
        AnalysisConfig(**kwargs)


def test_analysis_config_ohc_bounds_within_depth_range_valid():
    # ohc bounds within depth_range must parse cleanly
    kwargs = _valid_analysis_kwargs()
    kwargs["physics_params"] = {"ohc_depth_top_m": 150, "ohc_depth_bot_m": 400}
    cfg = AnalysisConfig(**kwargs)
    assert cfg.physics_params.ohc_depth_top_m == 150
    assert cfg.physics_params.ohc_depth_bot_m == 400


def test_analysis_config_bad_dates_rejected():
    # AnalysisConfig: date_start >= date_end must reject (mirrors ingestion test).
    bad = _valid_analysis_kwargs()
    bad["date_start"] = dt.date(2016, 1, 1)
    bad["date_end"] = dt.date(2015, 12, 31)
    with pytest.raises(ValidationError) as excinfo:
        AnalysisConfig(**bad)
    assert "date_start" in str(excinfo.value).lower() or "date_end" in str(excinfo.value).lower()


def test_analysis_input_block_ingestion_run_requires_run_id():
    # source=ingestion_run without ingestion_run_id must raise (untested branch).
    from ebus_core.config_schema import AnalysisInputBlock
    with pytest.raises(ValidationError):
        AnalysisInputBlock(source="ingestion_run")  # ingestion_run_id=None — must reject


def test_gpr_gibbs_auto_instantiates_kernel_block():
    # kernel_type=gibbs with no kernel_gibbs supplied: validator must auto-fill it.
    g = GPRBlock(kernel_type="gibbs", lat_ls_bounds=(1e-2, 10.0), lon_ls_bounds=(1e-2, 5.0))
    assert g.kernel_gibbs is not None
    assert g.kernel_gibbs.l_form == "sigmoid_dist_to_coast"
    assert g.kernel_matern05 is None
    assert g.kernel_rbf is None


def test_fmt_dec_importable_from_ae_utils():
    # fmt_dec must be importable directly from ae_utils (Gap 4 — centralize formatting)
    from ebus_core.ae_utils import fmt_dec
    assert fmt_dec(0.5) == "0_5"
    assert fmt_dec(10.0) == "10_0"
    assert fmt_dec(0.25) == "0_25"
    assert fmt_dec(30.0) == "30_0"


# ---------------------------------------------------------------------------
# Repo-layout: AEResults must resolve to ArgoEBUSAnalysis/, not
# ArgoEBUSCloud/ or ArgoEBUSCloud/AEResults (historical lesson-#2 bug shape:
# silent writes into the wrong directory).
# ---------------------------------------------------------------------------


def test_get_project_paths_root_is_repo_root_not_cloud_dir():
    import os as _os
    from ebus_core.ae_utils import get_project_paths
    paths = get_project_paths()
    assert _os.path.basename(paths["root"]) != "ArgoEBUSCloud"
    assert paths["results"] == _os.path.join(paths["root"], "AEResults")
    assert paths["plots"] == _os.path.join(paths["root"], "AEResults", "aeplots")


def test_ensure_ae_dirs_creates_subdirs_under_correct_root():
    # Non-destructive: only asserts existence. These dirs already exist in the
    # real repo, so this doesn't create anything new that would need cleanup.
    import os as _os
    from ebus_core.ae_utils import ensure_ae_dirs, get_project_paths
    ensure_ae_dirs()
    results_root = get_project_paths()["results"]
    for sub in ["aeplots", "aedata", "aelogs"]:
        assert _os.path.isdir(_os.path.join(results_root, sub))


def test_script05_plot_dir_matches_get_project_paths():
    """05_ae_update_tomatern0.5.py independently re-derives the AEResults/aeplots
    path (one level up from ArgoEBUSCloud/, since it lives one level shallower
    than ae_utils.py) instead of reusing get_project_paths(). This pins the two
    independent traversals together so an edit to one without the other is
    caught immediately instead of silently writing to the wrong directory."""
    import os as _os
    from ebus_core.ae_utils import get_project_paths

    script05_path = _os.path.join(_os.path.dirname(__file__), "05_ae_update_tomatern0.5.py")
    base_path = _os.path.dirname(_os.path.abspath(script05_path))
    plot_dir_via_script05_formula = _os.path.normpath(
        _os.path.join(base_path, "..", "AEResults", "aeplots")
    )
    assert plot_dir_via_script05_formula == _os.path.normpath(get_project_paths()["plots"])


import textwrap  # noqa: E402

from ebus_core.config_schema import load_config  # noqa: E402


def test_load_config_dispatches_by_kind(tmp_path):
    # load_config must parse a YAML file and return the correct pydantic model type.
    p = tmp_path / "ingest.yaml"
    p.write_text(textwrap.dedent("""\
        schema_version: 1
        config_kind: ingestion
        region: californiav2
        date_start: "2015-01-01"
        date_end:   "2015-12-31"
        lat_step: 0.5
        lon_step: 0.5
        time_step: 10.0
        depth_range: [0, 100]
    """))
    cfg = load_config(p)
    assert isinstance(cfg, IngestionConfig)
    assert cfg.region == "californiav2"


def test_load_config_rejects_missing_kind(tmp_path):
    # load_config must raise ValueError when config_kind is absent.
    p = tmp_path / "bad.yaml"
    p.write_text("schema_version: 1\nregion: californiav2\n")
    with pytest.raises(ValueError) as excinfo:
        load_config(p)
    assert "config_kind" in str(excinfo.value)


from ebus_core.manifest import canonical_config_dict, config_hash  # noqa: E402


def test_canonical_config_dict_excludes_description():
    # canonical_config_dict must strip the free-form description field so it
    # does not affect the hash. description is annotation-only, not run behavior.
    cfg = IngestionConfig(
        schema_version=1, config_kind="ingestion",
        region="californiav2",
        date_start=dt.date(2015, 1, 1), date_end=dt.date(2015, 12, 31),
        lat_step=0.5, lon_step=0.5, time_step=10.0, depth_range=(0, 100),
        description="version A",
    )
    canon = canonical_config_dict(cfg)
    assert "description" not in canon


def test_config_hash_stable_across_description_changes():
    # Two configs identical except for description must produce the same hash.
    base = dict(
        schema_version=1, config_kind="ingestion",
        region="californiav2",
        date_start=dt.date(2015, 1, 1), date_end=dt.date(2015, 12, 31),
        lat_step=0.5, lon_step=0.5, time_step=10.0, depth_range=(0, 100),
    )
    cfg_a = IngestionConfig(**base, description="version A")
    cfg_b = IngestionConfig(**base, description="version B")
    assert config_hash(cfg_a) == config_hash(cfg_b)


def test_config_hash_changes_with_real_field():
    # Changing a run-relevant field (time_step) must produce a different hash.
    base = dict(
        schema_version=1, config_kind="ingestion",
        region="californiav2",
        date_start=dt.date(2015, 1, 1), date_end=dt.date(2015, 12, 31),
        lat_step=0.5, lon_step=0.5, time_step=10.0, depth_range=(0, 100),
    )
    cfg_a = IngestionConfig(**base)
    cfg_b = IngestionConfig(**{**base, "time_step": 30.0})
    assert config_hash(cfg_a) != config_hash(cfg_b)


def test_config_hash_is_64_char_hex():
    # sha256 hex digest must be exactly 64 characters of valid hex.
    cfg = IngestionConfig(
        schema_version=1, config_kind="ingestion",
        region="californiav2",
        date_start=dt.date(2015, 1, 1), date_end=dt.date(2015, 12, 31),
        lat_step=0.5, lon_step=0.5, time_step=10.0, depth_range=(0, 100),
    )
    h = config_hash(cfg)
    assert len(h) == 64
    int(h, 16)  # raises ValueError if not valid hex


from ebus_core.manifest import capture_code, capture_env, capture_host  # noqa: E402


def test_capture_code_returns_required_fields():
    # capture_code must return at minimum git_sha, git_dirty, git_branch, repo_root.
    code = capture_code()
    assert set(code.keys()) >= {"git_sha", "git_dirty", "git_branch", "repo_root"}
    assert isinstance(code["git_dirty"], bool)
    assert isinstance(code["git_sha"], str) and len(code["git_sha"]) >= 7


import hashlib  # noqa: E402
import importlib.metadata  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402


def test_capture_env_includes_key_packages_and_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """capture_env reads the running interpreter (uv env), not conda.

    Fails if capture_env still shells out to conda, drops a KEY_PACKAGES name,
    or reports versions from somewhere other than the running interpreter.
    """
    monkeypatch.delenv("EBUS_LOCK_PATH", raising=False)
    lock = tmp_path / "uv.lock"
    lock.write_text("lock-a")
    env = capture_env(repo_lock_path=lock, packages_dest=None)
    assert env["env_manager"] == "uv"
    assert env["python_version"] == ".".join(map(str, sys.version_info[:3]))
    expected = {"scikit-learn", "xarray", "numpy", "pandas",
                "gsw", "coiled", "dask", "matplotlib", "cartopy", "scipy"}
    assert set(env["key_packages"].keys()) == expected
    # Version must be the one installed in this interpreter.
    assert env["key_packages"]["numpy"] == importlib.metadata.version("numpy")


def test_capture_env_hashes_repo_lock_outside_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outside Docker (no EBUS_LOCK_PATH, no EBUS_IMAGE) the repo lock is the env lock.

    Fails if the lock hash is not the SHA-256 of the repo's uv.lock bytes, or if
    the image label is anything but None outside the container.
    """
    monkeypatch.delenv("EBUS_LOCK_PATH", raising=False)
    monkeypatch.delenv("EBUS_IMAGE", raising=False)
    lock = tmp_path / "uv.lock"
    lock.write_text("lock-a")
    env = capture_env(repo_lock_path=lock, packages_dest=None)
    assert env["uv_lock_sha256"] == hashlib.sha256(b"lock-a").hexdigest()
    assert env["repo_lock_matches"] is True
    assert env["image"] is None


def test_capture_env_prefers_image_lock_and_flags_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    """Inside Docker the baked-in lock (EBUS_LOCK_PATH) is the one that built the env.

    Fails if the repo lock is recorded instead of the image's lock, or if a repo
    lock that differs from the image's lock goes unflagged.
    """
    image_lock = tmp_path / "image_uv.lock"
    image_lock.write_text("lock-at-build")
    repo_lock = tmp_path / "uv.lock"
    repo_lock.write_text("lock-edited-later")
    monkeypatch.setenv("EBUS_LOCK_PATH", str(image_lock))
    env = capture_env(repo_lock_path=repo_lock, packages_dest=None)
    assert env["uv_lock_sha256"] == hashlib.sha256(b"lock-at-build").hexdigest()
    assert env["repo_lock_matches"] is False
    assert "uv.lock" in capsys.readouterr().err


def test_capture_env_image_lock_matching_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An image lock with the same bytes as the repo lock counts as a match."""
    image_lock = tmp_path / "image_uv.lock"
    image_lock.write_text("same")
    repo_lock = tmp_path / "uv.lock"
    repo_lock.write_text("same")
    monkeypatch.setenv("EBUS_LOCK_PATH", str(image_lock))
    env = capture_env(repo_lock_path=repo_lock, packages_dest=None)
    assert env["repo_lock_matches"] is True


def test_capture_env_reads_image_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EBUS_IMAGE (set only in the Docker image) is recorded as the image label."""
    monkeypatch.delenv("EBUS_LOCK_PATH", raising=False)
    monkeypatch.setenv("EBUS_IMAGE", "ebus-refugia:test")
    lock = tmp_path / "uv.lock"
    lock.write_text("lock-a")
    env = capture_env(repo_lock_path=lock, packages_dest=None)
    assert env["image"] == "ebus-refugia:test"


def test_capture_env_writes_full_package_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """packages_dest receives one name==version line per installed distribution.

    Fails if the file is not written, not referenced from the env block, or
    lacks the running numpy version (it replaces the old conda_list.txt).
    """
    monkeypatch.delenv("EBUS_LOCK_PATH", raising=False)
    lock = tmp_path / "uv.lock"
    lock.write_text("lock-a")
    dest = tmp_path / "logs" / "env_packages.txt"
    env = capture_env(repo_lock_path=lock, packages_dest=dest)
    assert env["packages_full"] == str(dest)
    lines = dest.read_text().splitlines()
    assert f"numpy=={importlib.metadata.version('numpy')}" in lines


def test_capture_host_returns_hostname_and_platform():
    # capture_host must return non-empty hostname and platform strings.
    host = capture_host()
    assert "hostname" in host and host["hostname"]
    assert "platform" in host and host["platform"]


from ebus_core.manifest import (  # noqa: E402
    write_manifest, read_manifest, check_collision, ManifestCollisionError,
)


def _make_manifest_dict(hash_value="aaaaaaaa"):
    # Helper: builds a minimal but valid manifest dict for IO + collision tests.
    return {
        "schema_version": 2,
        "kind": "analysis",
        "run_id": "test_run",
        "config_hash": hash_value,
        "created_at": "2026-04-25T00:00:00Z",
        "duration_sec": 1.23,
        "config": {"region": "californiav2"},
        "code": {"git_sha": "abcd1234", "git_dirty": False,
                 "git_branch": "main", "repo_root": "/repo"},
        "env": {"env_manager": "uv",
                "python_version": "3.12.3",
                "uv_lock_sha256": "0" * 64,
                "repo_lock_matches": True,
                "image": None,
                "key_packages": {}},
        "inputs": {"source": "s3", "s3_path": "s3://b/k"},
        "outputs": {"aelogs_dir": "/tmp/x", "audit_csv": "/tmp/x/a.csv",
                    "snapshots_dir": "/tmp/y"},
        "host": {"hostname": "h", "platform": "p"},
    }


def test_manifest_roundtrip(tmp_path):
    # write_manifest + read_manifest must produce identical dicts.
    p = tmp_path / "manifest.json"
    src = _make_manifest_dict()
    write_manifest(src, p)
    out = read_manifest(p)
    assert out == src


def test_check_collision_no_existing(tmp_path):
    # No prior manifest → returns "fresh", no raise.
    p = tmp_path / "manifest.json"
    result = check_collision(p, new_hash="anything")
    assert result == "fresh"


def test_check_collision_identical_hash_warns(tmp_path):
    # Same hash → returns "rerun", no raise (safe to re-use the run_id).
    p = tmp_path / "manifest.json"
    write_manifest(_make_manifest_dict(hash_value="aaaa"), p)
    verdict = check_collision(p, new_hash="aaaa")
    assert verdict == "rerun"


def test_check_collision_different_hash_raises(tmp_path):
    # Different hash → ManifestCollisionError with both hashes in message.
    p = tmp_path / "manifest.json"
    write_manifest(_make_manifest_dict(hash_value="aaaa"), p)
    with pytest.raises(ManifestCollisionError) as excinfo:
        check_collision(p, new_hash="bbbb")
    msg = str(excinfo.value)
    assert "aaaa" in msg and "bbbb" in msg


import json as _json  # noqa: E402

from ebus_core.manifest import append_registry  # noqa: E402


def test_append_registry_appends_one_line(tmp_path):
    # append_registry must write one JSONL line per call with the canonical fields.
    reg = tmp_path / "registry.jsonl"
    m = _make_manifest_dict()
    m["config"]["depth_range"] = [0, 100]
    m["config"]["region"] = "californiav2"
    append_registry(m, reg, manifest_path=tmp_path / "manifest.json")
    append_registry(m, reg, manifest_path=tmp_path / "manifest.json")
    lines = reg.read_text().splitlines()
    assert len(lines) == 2
    parsed = _json.loads(lines[0])
    assert set(parsed.keys()) == {
        "run_id", "kind", "config_hash", "created_at",
        "region", "depth_range", "manifest_path", "status",
    }
    assert parsed["region"] == "californiav2"
    assert parsed["depth_range"] == [0, 100]


from ebus_core.runner import derive_run_id  # noqa: E402


def test_derive_run_id_matches_existing_canonical_pattern():
    cfg = AnalysisConfig(**_valid_analysis_kwargs())
    rid = derive_run_id(cfg)
    # Must match the existing canonical run_id pattern produced by
    # script 05/07 — backward compatibility is the contract.
    assert rid == (
        "californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400_3dmatern_w45"
    )


def test_derive_run_id_for_ingestion():
    cfg = IngestionConfig(
        schema_version=1, config_kind="ingestion",
        region="californiav2",
        date_start=dt.date(2015, 1, 1), date_end=dt.date(2015, 12, 31),
        lat_step=0.5, lon_step=0.5, time_step=10.0, depth_range=(150, 400),
    )
    rid = derive_run_id(cfg)
    assert rid == (
        "californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400"
    )



from ebus_core.runner import build_manifest  # noqa: E402


def test_build_manifest_has_all_required_top_keys():
    cfg = AnalysisConfig(**_valid_analysis_kwargs())
    m = build_manifest(
        cfg,
        outputs={
            "aelogs_dir": "/tmp/aelogs/run",
            "audit_csv": "/tmp/aelogs/run/audit.csv",
            "snapshots_dir": "/tmp/aeplots/snap",
        },
        inputs_extra={"parquet_etag": "etag1", "parquet_size_bytes": 12345},
        duration_sec=3.21,
        packages_dest=None,
    )
    required = {
        "schema_version", "kind", "run_id", "config_hash", "created_at",
        "duration_sec", "config", "code", "env", "inputs", "outputs", "host",
    }
    assert required <= set(m.keys())
    assert m["kind"] == "analysis"
    assert m["duration_sec"] == 3.21
    assert m["inputs"]["s3_path"].startswith("s3://")
    assert m["inputs"]["parquet_etag"] == "etag1"


def test_build_manifest_schema_2_records_uv_env() -> None:
    """Manifest schema 2 = the env block comes from uv (repo uv.lock), not conda.

    Fails if build_manifest still writes schema_version 1, or its env block is not
    the uv block with the hash of the repo's own uv.lock (tests run from the repo root,
    outside Docker, so EBUS_LOCK_PATH is unset).
    """
    cfg = AnalysisConfig(**_valid_analysis_kwargs())
    m = build_manifest(
        cfg, outputs={"aelogs_dir": "/tmp/x"}, inputs_extra={},
        duration_sec=1.0, packages_dest=None,
    )
    assert m["schema_version"] == 2
    assert m["env"]["env_manager"] == "uv"
    repo_lock = Path(m["code"]["repo_root"]) / "uv.lock"
    assert m["env"]["uv_lock_sha256"] == hashlib.sha256(repo_lock.read_bytes()).hexdigest()


def test_manifest_includes_erddap_lineage_and_teos10():
    """§A.4: manifest inputs must carry ERDDAP lineage fields."""
    cfg = AnalysisConfig(**_valid_analysis_kwargs())
    m = build_manifest(
        cfg,
        outputs={"aelogs_dir": "/tmp/x"},
        inputs_extra={
            "erddap_dataset_id": "ArgoFloats",
            "erddap_server_url": "https://coastwatch.pfeg.noaa.gov/erddap/",
            "data_access_timestamp": "2026-04-30T00:00:00Z",
        },
        duration_sec=1.0,
        packages_dest=None,
    )
    assert m["inputs"]["erddap_dataset_id"] == "ArgoFloats"
    assert m["inputs"]["erddap_server_url"].startswith("https://")
    assert m["inputs"]["data_access_timestamp"] == "2026-04-30T00:00:00Z"
    assert m["env"]["teos10_convention"] == "gsw-3.x"


def test_build_manifest_ingestion_config():
    """build_manifest IngestionConfig branch: kind='ingestion', source='erddap'."""
    cfg = IngestionConfig(
        schema_version=1, config_kind="ingestion",
        region="californiav2",
        date_start=dt.date(2015, 1, 1), date_end=dt.date(2015, 12, 31),
        lat_step=0.5, lon_step=0.5, time_step=10.0, depth_range=(0, 100),
    )
    m = build_manifest(
        cfg,
        outputs={"aelogs_dir": "/tmp/x"},
        inputs_extra={"erddap_dataset_id": "ArgoFloats"},
        duration_sec=2.0,
        packages_dest=None,
    )
    assert m["kind"] == "ingestion"
    assert m["inputs"]["source"] == "erddap"
    assert m["inputs"]["erddap_dataset_id"] == "ArgoFloats"



from ebus_core.runner import run_analysis  # noqa: E402
from pathlib import Path  # noqa: E402


def test_run_analysis_dispatches_to_existing_function(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    run_analysis must call _call_run_diagnostic_inspection with config-derived kwargs.

    INPUTS: tmp_path -- pytest temp dir; it receives the aelogs/aeplots outputs and the registry,
        so AEResults/ is never touched. monkeypatch -- replaces the real dispatch with a fake
        that records its kwargs and writes a dummy audit CSV.
    OUTPUT: None. Asserts that region, depth_range, kernel_type and window_size_days reach the
        dispatch, and that run_analysis writes manifest.json and the registry line.
    """
    # Override outputs to tmp_path so we don't pollute AEResults/
    kwargs = _valid_analysis_kwargs()
    kwargs["outputs"] = {
        "aelogs_dir": str(tmp_path / "aelogs"),
        "aeplots_dir": str(tmp_path / "aeplots"),
        "generate_snapshots": False,
        "generate_physics_plots": False,
    }
    cfg = AnalysisConfig(**kwargs)

    captured_kwargs = {}

    def fake_dispatch(**kwargs):
        captured_kwargs.update(kwargs)
        # Simulate run producing an audit CSV under aelogs_dir
        from ebus_core.runner import derive_run_id
        run_id = derive_run_id(cfg)
        out_dir = tmp_path / "aelogs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"audit_{run_id}.csv").write_text("dummy,csv\n")
        return {"audit_csv": str(out_dir / f"audit_{run_id}.csv")}

    monkeypatch.setattr("ebus_core.runner._call_run_diagnostic_inspection", fake_dispatch)

    result = run_analysis(cfg, registry_path=tmp_path / "registry.jsonl")

    assert captured_kwargs["region"] == "californiav2"
    assert captured_kwargs["depth_range"] == (150, 400)
    assert captured_kwargs["kernel_type"] == "matern0.5"
    assert captured_kwargs["window_size_days"] == 45
    assert (tmp_path / "aelogs" / result["run_id"] / "manifest.json").exists()
    assert (tmp_path / "registry.jsonl").exists()


def test_run_analysis_passes_spatial_ls_upper_bound(tmp_path, monkeypatch):
    # Gap 1 regression: lat_ls_bounds=(1.0, 8.0) and lon_ls_bounds=(1.0, 6.0)
    # must produce spatial_ls_upper_bound=8.0 in the dispatch kwargs.
    kwargs = _valid_analysis_kwargs()
    kwargs["outputs"] = {
        "aelogs_dir": str(tmp_path / "aelogs"),
        "aeplots_dir": str(tmp_path / "aeplots"),
        "generate_snapshots": False,
        "generate_physics_plots": False,
    }
    kwargs["gpr"]["lat_ls_bounds"] = (1.0, 8.0)
    kwargs["gpr"]["lon_ls_bounds"] = (1.0, 6.0)
    cfg = AnalysisConfig(**kwargs)

    captured_kwargs = {}

    def fake_dispatch(**kw):
        captured_kwargs.update(kw)
        run_id = derive_run_id(cfg)
        out_dir = tmp_path / "aelogs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"audit_{run_id}.csv").write_text("dummy,csv\n")
        return {"audit_csv": str(out_dir / f"audit_{run_id}.csv")}

    monkeypatch.setattr("ebus_core.runner._call_run_diagnostic_inspection", fake_dispatch)
    run_analysis(cfg)

    # max(8.0, 6.0) == 8.0; lat upper bound is the binding constraint
    assert captured_kwargs.get("spatial_ls_upper_bound") == 8.0


def test_run_analysis_omits_spatial_ls_upper_bound_for_legacy(tmp_path, monkeypatch):
    # Legacy configs with null bounds must NOT pass spatial_ls_upper_bound,
    # so the script default (10.0) applies unchanged.
    kwargs = _valid_analysis_kwargs()
    kwargs["outputs"] = {
        "aelogs_dir": str(tmp_path / "aelogs"),
        "aeplots_dir": str(tmp_path / "aeplots"),
        "generate_snapshots": False,
        "generate_physics_plots": False,
    }
    kwargs["gpr"]["lat_ls_bounds"] = None
    kwargs["gpr"]["lon_ls_bounds"] = None
    kwargs["legacy_backfill"] = True
    cfg = AnalysisConfig(**kwargs)

    captured_kwargs = {}

    def fake_dispatch(**kw):
        captured_kwargs.update(kw)
        run_id = derive_run_id(cfg)
        out_dir = tmp_path / "aelogs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"audit_{run_id}.csv").write_text("dummy,csv\n")
        return {"audit_csv": str(out_dir / f"audit_{run_id}.csv")}

    monkeypatch.setattr("ebus_core.runner._call_run_diagnostic_inspection", fake_dispatch)
    run_analysis(cfg)

    assert "spatial_ls_upper_bound" not in captured_kwargs


def test_run_analysis_registry_status_finalized_when_audit_exists(tmp_path, monkeypatch):
    # When dispatch returns a path that exists on disk, registry status = "finalized"
    import json as _json
    kwargs = _valid_analysis_kwargs()
    kwargs["outputs"] = {
        "aelogs_dir": str(tmp_path / "aelogs"),
        "aeplots_dir": str(tmp_path / "aeplots"),
        "generate_snapshots": False,
        "generate_physics_plots": False,
    }
    cfg = AnalysisConfig(**kwargs)

    def fake_dispatch(**kw):
        run_id = derive_run_id(cfg)
        out_dir = tmp_path / "aelogs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        audit = out_dir / f"audit_{run_id}.csv"
        audit.write_text("dummy,csv\n")
        return {"audit_csv": str(audit)}

    monkeypatch.setattr("ebus_core.runner._call_run_diagnostic_inspection", fake_dispatch)
    run_analysis(cfg, registry_path=tmp_path / "registry.jsonl")

    line = _json.loads((tmp_path / "registry.jsonl").read_text().strip())
    assert line["status"] == "finalized"


def test_run_analysis_registry_status_incomplete_when_audit_missing(tmp_path, monkeypatch):
    # When dispatch returns a path that does NOT exist, registry status = "incomplete"
    import json as _json
    kwargs = _valid_analysis_kwargs()
    kwargs["outputs"] = {
        "aelogs_dir": str(tmp_path / "aelogs"),
        "aeplots_dir": str(tmp_path / "aeplots"),
        "generate_snapshots": False,
        "generate_physics_plots": False,
    }
    cfg = AnalysisConfig(**kwargs)

    def fake_dispatch(**kw):
        run_id = derive_run_id(cfg)
        out_dir = tmp_path / "aelogs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        # Return a path that does NOT exist — simulates a partial/crashed run
        return {"audit_csv": str(out_dir / "ghost_audit.csv")}

    monkeypatch.setattr("ebus_core.runner._call_run_diagnostic_inspection", fake_dispatch)
    run_analysis(cfg, registry_path=tmp_path / "registry.jsonl")

    line = _json.loads((tmp_path / "registry.jsonl").read_text().strip())
    assert line["status"] == "incomplete"


from ebus_core.runner import run_ingestion  # noqa: E402


def test_run_ingestion_dispatches(tmp_path, monkeypatch):
    cfg = IngestionConfig(
        schema_version=1, config_kind="ingestion",
        region="californiav2",
        date_start=dt.date(2015, 1, 1), date_end=dt.date(2015, 12, 31),
        lat_step=0.5, lon_step=0.5, time_step=10.0, depth_range=(0, 100),
    )

    captured = {}

    def fake_ingest(**kwargs):
        captured.update(kwargs)
        return {"s3_path": "s3://bucket/key.parquet", "etag": "abc", "size_bytes": 100}

    monkeypatch.setattr("ebus_core.runner._call_run_ingestion", fake_ingest)

    aelogs_root = tmp_path / "aelogs"
    monkeypatch.setattr("ebus_core.runner.INGESTION_AELOGS_DIR", aelogs_root)

    result = run_ingestion(cfg, registry_path=tmp_path / "registry.jsonl")

    assert captured["region"] == "californiav2"
    assert captured["depth_range"] == (0, 100)
    assert (aelogs_root / result["run_id"] / "manifest.json").exists()
    assert (tmp_path / "registry.jsonl").exists()


# ---------------------------------------------------------------------------
# dispatch_kwargs contract completeness: full unconditional key set +
# gibbs_params dict construction (extends the spot-checks above).
# ---------------------------------------------------------------------------


def test_run_analysis_dispatch_kwargs_full_unconditional_set(tmp_path, monkeypatch):
    """Every GPRBlock field that run_analysis always threads through must reach
    dispatch, not just the region/depth_range/kernel_type/window_size_days
    already covered above."""
    kwargs = _valid_analysis_kwargs()
    kwargs["outputs"] = {
        "aelogs_dir": str(tmp_path / "aelogs"),
        "aeplots_dir": str(tmp_path / "aeplots"),
        "generate_snapshots": False,
        "generate_physics_plots": False,
    }
    cfg = AnalysisConfig(**kwargs)

    captured_kwargs = {}

    def fake_dispatch(**kw):
        captured_kwargs.update(kw)
        run_id = derive_run_id(cfg)
        out_dir = tmp_path / "aelogs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"audit_{run_id}.csv").write_text("dummy,csv\n")
        return {"audit_csv": str(out_dir / f"audit_{run_id}.csv")}

    monkeypatch.setattr("ebus_core.runner._call_run_diagnostic_inspection", fake_dispatch)
    run_analysis(cfg, registry_path=tmp_path / "registry.jsonl")

    assert captured_kwargs["mode"] == "3D"
    assert captured_kwargs["step_size_days"] == 10
    assert captured_kwargs["min_bins"] == 10
    assert captured_kwargs["noise_val"] == 0.1
    assert captured_kwargs["time_ls_bounds_days"] == (15.0, 45.0)
    assert captured_kwargs["run_suffix"] == "_3dmatern_w45"


def test_run_ingestion_dispatch_kwargs_full_unconditional_set(tmp_path, monkeypatch):
    """Every field run_ingestion always threads through must reach dispatch,
    not just region/depth_range already covered by test_run_ingestion_dispatches."""
    cfg = IngestionConfig(
        schema_version=1, config_kind="ingestion",
        region="californiav2",
        date_start=dt.date(2015, 1, 1), date_end=dt.date(2015, 12, 31),
        lat_step=0.5, lon_step=0.5, time_step=10.0, depth_range=(0, 100),
        cloud={"n_workers": 7, "worker_region": "eu-west-1"},
        s3={"bucket": "custom-test-bucket"},
    )

    captured = {}

    def fake_ingest(**kwargs):
        captured.update(kwargs)
        return {"s3_path": "s3://bucket/key.parquet", "etag": "abc", "size_bytes": 100}

    monkeypatch.setattr("ebus_core.runner._call_run_ingestion", fake_ingest)
    monkeypatch.setattr("ebus_core.runner.INGESTION_AELOGS_DIR", tmp_path / "aelogs")

    run_ingestion(cfg, registry_path=tmp_path / "registry.jsonl")

    assert captured["date_start"] == dt.date(2015, 1, 1)
    assert captured["date_end"] == dt.date(2015, 12, 31)
    assert captured["n_workers"] == 7
    assert captured["worker_region"] == "eu-west-1"
    assert captured["s3_bucket"] == "custom-test-bucket"


def test_run_analysis_builds_gibbs_params_dict(tmp_path, monkeypatch):
    """kernel_type='gibbs' must forward every KernelGibbsBlock field into
    dispatch_kwargs['gibbs_params'], not just exercise it indirectly via
    analyze_rolling_correlations."""
    kwargs = _valid_analysis_kwargs()
    kwargs["outputs"] = {
        "aelogs_dir": str(tmp_path / "aelogs"),
        "aeplots_dir": str(tmp_path / "aeplots"),
        "generate_snapshots": False,
        "generate_physics_plots": False,
    }
    kwargs["gpr"]["kernel_type"] = "gibbs"
    kwargs["gpr"]["kernel_gibbs"] = {
        "l_min_km": 120.0,
        "l_max_km": 380.0,
        "d_transition_init_km": 250.0,
        "d_transition_bounds_km": (60.0, 650.0),
        "k_steepness_init": 0.02,
        "k_steepness_bounds": (2.0e-4, 0.5),
        "anisotropy_lat_lon_ratio": 3.0,
        "anisotropy_lat_lon_ratio_bounds": (1.0, 3.5),
    }
    cfg = AnalysisConfig(**kwargs)

    captured_kwargs = {}

    def fake_dispatch(**kw):
        captured_kwargs.update(kw)
        run_id = derive_run_id(cfg)
        out_dir = tmp_path / "aelogs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"audit_{run_id}.csv").write_text("dummy,csv\n")
        return {"audit_csv": str(out_dir / f"audit_{run_id}.csv")}

    monkeypatch.setattr("ebus_core.runner._call_run_diagnostic_inspection", fake_dispatch)
    run_analysis(cfg, registry_path=tmp_path / "registry.jsonl")

    assert captured_kwargs["gibbs_params"] == {
        "l_min_km": 120.0,
        "l_max_km": 380.0,
        "d_transition_init_km": 250.0,
        "d_transition_bounds_km": (60.0, 650.0),
        "k_steepness_init": 0.02,
        "k_steepness_bounds": (2.0e-4, 0.5),
        "anisotropy_lat_lon_ratio": 3.0,
        "anisotropy_lat_lon_ratio_bounds": (1.0, 3.5),
    }


def test_run_analysis_omits_gibbs_params_when_not_gibbs(tmp_path, monkeypatch):
    """kernel_type='matern0.5' (the default) must never produce a gibbs_params key."""
    kwargs = _valid_analysis_kwargs()
    kwargs["outputs"] = {
        "aelogs_dir": str(tmp_path / "aelogs"),
        "aeplots_dir": str(tmp_path / "aeplots"),
        "generate_snapshots": False,
        "generate_physics_plots": False,
    }
    cfg = AnalysisConfig(**kwargs)

    captured_kwargs = {}

    def fake_dispatch(**kw):
        captured_kwargs.update(kw)
        run_id = derive_run_id(cfg)
        out_dir = tmp_path / "aelogs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"audit_{run_id}.csv").write_text("dummy,csv\n")
        return {"audit_csv": str(out_dir / f"audit_{run_id}.csv")}

    monkeypatch.setattr("ebus_core.runner._call_run_diagnostic_inspection", fake_dispatch)
    run_analysis(cfg, registry_path=tmp_path / "registry.jsonl")

    assert "gibbs_params" not in captured_kwargs


# ---------------------------------------------------------------------------
# ERDDAP URL builder (02_ae_cloud_run.py) — offline, mocked substitute for the
# live-network-only test_pipeline.py smoke script (kept as-is, not pytest).
# ---------------------------------------------------------------------------


def test_erddap_url_uses_correct_host_and_encoding(monkeypatch):
    """run_cloud_pipeline must build the ERDDAP query URL with the
    erddap.ifremer.fr host and %3E/%3C-encoded comparison operators (bare >/<
    break the www->erddap redirect and are treated as glob characters by
    fsspec). Runs fully offline: Coiled/Dask cluster setup is mocked out, and
    dd.read_csv is intercepted to capture the URL before any real network or
    cluster work happens."""
    import importlib.util
    import sys as _sys
    from pathlib import Path as _Path

    script_path = _Path(__file__).resolve().parent / "02_ae_cloud_run.py"
    spec = importlib.util.spec_from_file_location("script_02_url_test", script_path)
    mod = importlib.util.module_from_spec(spec)
    _sys.modules["script_02_url_test"] = mod
    spec.loader.exec_module(mod)

    class _FakeCluster:
        def __init__(self, **kwargs):
            pass

        def shutdown(self):
            pass

    class _FakeClient:
        def __init__(self, cluster):
            self.dashboard_link = "http://fake-dashboard"

        def run(self, fn):
            pass

        def close(self):
            pass

    class _StopAfterUrlCapture(Exception):
        pass

    captured = {}

    def fake_read_csv(url, **kwargs):
        captured["url"] = url
        raise _StopAfterUrlCapture()

    monkeypatch.setattr(mod.coiled, "Cluster", lambda **kwargs: _FakeCluster(**kwargs))
    monkeypatch.setattr(mod, "Client", _FakeClient)
    monkeypatch.setattr(mod.dd, "read_csv", fake_read_csv)

    with pytest.raises(_StopAfterUrlCapture):
        mod.run_cloud_pipeline(
            region="californiav2", lat_step=0.5, lon_step=0.5,
            time_step=10.0, depth_range=(150, 400), n_workers=2,
        )

    url = captured["url"]
    assert url.startswith("https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats.csv?")
    assert ">" not in url and "<" not in url
    assert "latitude%3E=30.0" in url
    assert "latitude%3C=45.0" in url
    assert "longitude%3E=-130.0" in url
    assert "longitude%3C=-115.0" in url
    assert "time%3E=2015-01-01T00:00:00Z" in url
    assert "time%3C=2015-12-31T23:59:59Z" in url


# ---------------------------------------------------------------------------
# Pipeline entry-point signature-drift guard (CLAUDE.md "Hard-Won Rules":
# every analysis/diagnostic function must be importable with
# (region, lat_step, lon_step, time_step, depth_range) as the first five
# params, matching run_diagnostic_inspection()).
# ---------------------------------------------------------------------------


def test_pipeline_entrypoints_share_first_five_param_contract():
    """run_diagnostic_inspection (05) and run_cloud_pipeline (02) must expose
    the same first five param names, in order. Defaults are intentionally
    allowed to differ (e.g. time_step 10.0 vs 30.0) — only names/order are
    pinned. 07_ae_deeper_layers.py is deliberately not imported here: it
    defines no entry point of its own (only re-imports 05's function) and has
    sys.argv-gated module-level execution that would fire on import."""
    import importlib.util
    import inspect
    import sys as _sys
    from pathlib import Path as _Path

    expected_first_five = ["region", "lat_step", "lon_step", "time_step", "depth_range"]

    def _load(script_name, mod_name):
        script_path = _Path(__file__).resolve().parent / script_name
        spec = importlib.util.spec_from_file_location(mod_name, script_path)
        mod = importlib.util.module_from_spec(spec)
        _sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    script05 = _load("05_ae_update_tomatern0.5.py", "script_05_sig_test")
    script02 = _load("02_ae_cloud_run.py", "script_02_sig_test")

    params_05 = list(inspect.signature(script05.run_diagnostic_inspection).parameters)
    params_02 = list(inspect.signature(script02.run_cloud_pipeline).parameters)

    assert params_05[:5] == expected_first_five
    assert params_02[:5] == expected_first_five


import subprocess as _subprocess  # noqa: E402


def test_cli_validate_prints_run_id(tmp_path):
    cfg_path = tmp_path / "ingest.yaml"
    cfg_path.write_text(textwrap.dedent("""\
        schema_version: 1
        config_kind: ingestion
        region: californiav2
        date_start: "2015-01-01"
        date_end:   "2015-12-31"
        lat_step: 0.5
        lon_step: 0.5
        time_step: 10.0
        depth_range: [0, 100]
    """))
    proc = _subprocess.run(
        ["python", "ArgoEBUSCloud/aebus_cli.py", "validate", str(cfg_path)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "californiav2_20150101_20151231_res0_5x0_5_t10_0_d0_100" in proc.stdout


def test_cli_validate_bad_yaml_exits_2(tmp_path):
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text("schema_version: 1\nconfig_kind: ingestion\nregion: atlantis\n")
    proc = _subprocess.run(
        ["python", "ArgoEBUSCloud/aebus_cli.py", "validate", str(cfg_path)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 2
    assert "atlantis" in proc.stderr or "atlantis" in proc.stdout


def test_cli_analyze_collision_aborts(tmp_path):
    """If two analyses with different configs target the same run_id, the
    second must abort with exit code 3."""
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    aelogs_dir = tmp_path / "aelogs"
    aelogs_dir.mkdir()
    run_id = "californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400_3dmatern_w45"
    (aelogs_dir / run_id).mkdir()
    # Plant a prior manifest with a different config_hash
    (aelogs_dir / run_id / "manifest.json").write_text(_json.dumps({
        "schema_version": 1, "kind": "analysis", "run_id": run_id,
        "config_hash": "deadbeef",
        "created_at": "2026-04-01T00:00:00Z", "duration_sec": 0,
        "config": {}, "code": {}, "env": {}, "inputs": {},
        "outputs": {}, "host": {},
    }))
    cfg_path = cfg_dir / "a.yaml"
    cfg_path.write_text(textwrap.dedent(f"""\
        schema_version: 1
        config_kind: analysis
        input:
          source: s3
          s3_path: "s3://b/k.parquet"
        region: californiav2
        date_start: "2015-01-01"
        date_end: "2015-12-31"
        lat_step: 0.5
        lon_step: 0.5
        time_step: 10.0
        depth_range: [150, 400]
        gpr:
          mode: "3D"
          kernel_type: matern0.5
          window_size_days: 45
          step_size_days: 10
          time_ls_bounds_days: [15.0, 45.0]
          run_suffix: "_3dmatern_w45"
        outputs:
          aelogs_dir: "{aelogs_dir}"
          aeplots_dir: "{tmp_path / 'aeplots'}"
          generate_snapshots: false
          generate_physics_plots: false
    """))
    proc = _subprocess.run(
        ["python", "ArgoEBUSCloud/aebus_cli.py", "analyze", str(cfg_path)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 3, (proc.stdout, proc.stderr)
    assert "collision" in (proc.stdout + proc.stderr).lower()


def test_cli_list_filters_by_region(tmp_path):
    reg = tmp_path / "registry.jsonl"
    reg.write_text(
        _json.dumps({"run_id": "a1", "kind": "analysis", "config_hash": "h1",
                     "created_at": "t1", "region": "californiav2",
                     "depth_range": [0, 100], "manifest_path": "/x/m.json"}) + "\n" +
        _json.dumps({"run_id": "b2", "kind": "analysis", "config_hash": "h2",
                     "created_at": "t2", "region": "humboldt",
                     "depth_range": [0, 100], "manifest_path": "/y/m.json"}) + "\n"
    )
    proc = _subprocess.run(
        ["python", "ArgoEBUSCloud/aebus_cli.py", "list",
         "--registry", str(reg), "--region", "californiav2"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "a1" in proc.stdout
    assert "b2" not in proc.stdout


def test_cli_show_prints_manifest_json(tmp_path):
    m = {"schema_version": 1, "kind": "analysis", "run_id": "z9",
         "config_hash": "h", "created_at": "t",
         "duration_sec": 1.0, "config": {}, "code": {}, "env": {},
         "inputs": {}, "outputs": {}, "host": {}}
    aelogs = tmp_path / "aelogs" / "z9"
    aelogs.mkdir(parents=True)
    (aelogs / "manifest.json").write_text(_json.dumps(m))
    reg = tmp_path / "registry.jsonl"
    reg.write_text(_json.dumps({
        "run_id": "z9", "kind": "analysis", "config_hash": "h",
        "created_at": "t", "region": None, "depth_range": None,
        "manifest_path": str(aelogs / "manifest.json"),
    }) + "\n")
    proc = _subprocess.run(
        ["python", "ArgoEBUSCloud/aebus_cli.py", "show", "z9",
         "--registry", str(reg)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = _json.loads(proc.stdout)
    assert parsed["run_id"] == "z9"


# ---------------------------------------------------------------------------
# Phase 4: legacy_backfill schema + backfill script round-trip
# ---------------------------------------------------------------------------




def test_legacy_backfill_marker_permits_null_provenance():
    # When legacy_backfill=True, noise_val and all three gpr bound fields may be
    # null — they are forensic records of pre-manifest runs where these inputs
    # cannot be recovered. The schema must accept null and NOT fill in defaults.
    cfg = AnalysisConfig(
        schema_version=1,
        config_kind="analysis",
        legacy_backfill=True,
        input={"source": "s3", "s3_path": "s3://b/k.parquet"},
        region="californiav2",
        date_start=dt.date(2015, 1, 1),
        date_end=dt.date(2015, 12, 31),
        lat_step=0.5,
        lon_step=0.5,
        time_step=10.0,
        depth_range=(150, 400),
        gpr={
            "mode": "3D",
            "kernel_type": "matern0.5",
            "window_size_days": 45,
            "step_size_days": 10,
            "noise_val": None,
            "time_ls_bounds_days": None,
            "lat_ls_bounds": None,
            "lon_ls_bounds": None,
            "run_suffix": "_3dmatern_w45",
        },
        description="backfilled",
    )
    # All unrecoverable fields are null — not silently defaulted.
    assert cfg.legacy_backfill is True
    assert cfg.gpr.noise_val is None
    assert cfg.gpr.time_ls_bounds_days is None
    assert cfg.gpr.lat_ls_bounds is None
    assert cfg.gpr.lon_ls_bounds is None


def test_non_legacy_config_requires_gpr_bounds():
    # When legacy_backfill=False (the default), null gpr bounds must raise
    # ValidationError — real run configs must be fully specified.
    with pytest.raises(ValidationError):
        AnalysisConfig(
            schema_version=1,
            config_kind="analysis",
            input={"source": "s3", "s3_path": "s3://b/k.parquet"},
            region="californiav2",
            date_start=dt.date(2015, 1, 1),
            date_end=dt.date(2015, 12, 31),
            lat_step=0.5,
            lon_step=0.5,
            time_step=10.0,
            depth_range=(150, 400),
            gpr={
                "mode": "3D",
                "kernel_type": "matern0.5",
                "window_size_days": 45,
                "step_size_days": 10,
                "noise_val": None,
                "time_ls_bounds_days": None,
                "lat_ls_bounds": None,
                "lon_ls_bounds": None,
            },
        )


def test_backfilled_configs_round_trip(tmp_path):
    # backfill_configs must write a YAML per aelog dir such that load_config
    # parses it cleanly and derive_run_id(cfg) reproduces the original dir name.
    # Fixture: one canonical 3D-matern Source-layer run dir with a minimal audit CSV.
    from ebus_core.backfill import backfill_configs

    run_id = "californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400_3dmatern_w45"
    aelog_dir = tmp_path / "aelogs" / run_id
    aelog_dir.mkdir(parents=True)
    # Minimal audit CSV — two windows with different noise_val values.
    audit_csv = aelog_dir / f"audit_{run_id}.csv"
    audit_csv.write_text(
        "window_start,window_center,rmsre,std_z,noise_val,n_bins,n_floats,"
        "scale_lat_bin,scale_lon_bin,scale_time_bin,anisotropy_ratio\n"
        "5820.0,5842.5,0.034,0.73,0.000215,198,73,26.4,34.6,45.0,0.76\n"
        "5835.0,5857.5,0.020,0.88,0.000153,148,72,30.5,33.5,43.6,0.91\n"
    )

    configs_root = tmp_path / "configs"
    backfill_configs(
        aelogs_root=tmp_path / "aelogs",
        configs_root=configs_root,
        today="2026-04-30",
    )

    # Exactly one YAML written under configs/californiav2/
    written = list((configs_root / "californiav2").glob("*.yaml"))
    assert len(written) == 1

    cfg = load_config(written[0])
    # run_id derived from config must match the original aelog dir name exactly.
    assert derive_run_id(cfg) == run_id
    # legacy_backfill marker must be set.
    assert cfg.legacy_backfill is True
    # per-window noise values recorded, not collapsed to a single float.
    assert cfg.gpr.noise_vals_audit == [0.000215, 0.000153]
    # unrecoverable bounds are null.
    assert cfg.gpr.noise_val is None
    assert cfg.gpr.time_ls_bounds_days is None


def test_backfill_metadata_recovered_fields_present(tmp_path):
    # backfill_configs must write a backfill_metadata block with recovered_fields
    # listing fields extracted from the run_id and suffix.
    import csv as csv_mod
    from ebus_core.backfill import backfill_configs
    from ebus_core.config_schema import load_config

    aelogs = tmp_path / "aelogs"
    run_id = "california_20150101_20151231_res0_5x0_5_t30_0_d0_100_3dmatern_w45"
    run_dir = aelogs / run_id
    run_dir.mkdir(parents=True)
    # Write a minimal audit CSV with noise_val so noise_vals_audit is recovered
    audit = run_dir / f"audit_{run_id}.csv"
    with audit.open("w", newline="") as f:
        w = csv_mod.writer(f)
        w.writerow(["noise_val"])
        w.writerow([0.001])

    configs_root = tmp_path / "configs"
    backfill_configs(aelogs, configs_root)

    cfg = load_config(configs_root / "california" / f"{run_id}.yaml")
    assert cfg.backfill_metadata is not None
    # Fields parsed from the run_id must appear in recovered_fields
    for field in ["region", "date_start", "date_end", "lat_step", "lon_step",
                  "time_step", "depth_range"]:
        assert field in cfg.backfill_metadata.recovered_fields, \
            f"{field} missing from recovered_fields"


def test_backfill_metadata_assumed_fields_present(tmp_path):
    # When mode/kernel_type/window_size_days are not in the suffix they are
    # assumed defaults; they must appear in assumed_fields, not recovered_fields.
    from ebus_core.backfill import backfill_configs
    from ebus_core.config_schema import load_config

    aelogs = tmp_path / "aelogs"
    # Suffix has no 2d/rbf/w{N} tokens — all GPR fields default
    run_id = "california_20150101_20151231_res0_5x0_5_t30_0_d0_100"
    run_dir = aelogs / run_id
    run_dir.mkdir(parents=True)

    configs_root = tmp_path / "configs"
    backfill_configs(aelogs, configs_root)

    cfg = load_config(configs_root / "california" / f"{run_id}.yaml")
    assert cfg.backfill_metadata is not None
    # mode/kernel_type/window_size_days fell back to defaults — must be assumed
    for field in ["gpr.mode", "gpr.kernel_type", "gpr.window_size_days"]:
        assert field in cfg.backfill_metadata.assumed_fields, \
            f"{field} missing from assumed_fields"
    # run_id-derived fields must NOT appear in assumed
    assert "region" not in cfg.backfill_metadata.assumed_fields


import numpy as np  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ebus_core.argoebus_gp_physics import GibbsKernel  # noqa: E402


def test_gibbs_kernel_sigmoid_endpoints():
    # The sigmoid lengthscale must approach l_min as d -> -inf and l_max as d -> +inf.
    # At d == d_0 (the midpoint), the value must equal (l_min + l_max) / 2 exactly.
    # Why: this defines the physical regime — coastal lengthscale near coast,
    # offshore lengthscale far away, with a well-defined transition midpoint.
    k = GibbsKernel(
        l_min_km=100.0, l_max_km=400.0,
        d_transition_init_km=300.0, d_transition_bounds_km=(50.0, 700.0),
        k_steepness_init=0.01, k_steepness_bounds=(1e-4, 1.0),
        anisotropy_lat_lon_ratio=2.0,
        time_ls_init_days=30.0, time_ls_bounds_days=(15.0, 45.0),
    )
    # Endpoint behaviour
    assert k._sigmoid_lengthscale(np.array([-1e6])) == \
           pytest.approx(100.0, abs=1e-3)
    assert k._sigmoid_lengthscale(np.array([1e6])) == \
           pytest.approx(400.0, abs=1e-3)
    # Midpoint
    mid = k._sigmoid_lengthscale(np.array([300.0]))[0]
    assert mid == pytest.approx(250.0, abs=1e-3)


def test_gibbs_kernel_call_symmetry_and_psd():
    # K(X, X) must be symmetric and positive semi-definite (smallest eigenvalue >= -tol).
    rng = np.random.default_rng(42)
    n = 5
    lat_km = rng.uniform(-200, 200, n)
    lon_km = rng.uniform(-200, 200, n)
    time_scaled = rng.uniform(-1, 1, n)
    dist_coast = rng.uniform(50, 600, n)
    X = np.column_stack([lat_km, lon_km, time_scaled, dist_coast])

    k = GibbsKernel(mode='3D')
    K = k(X)
    assert K.shape == (n, n)
    assert np.allclose(K, K.T, atol=1e-10)
    eigs = np.linalg.eigvalsh(K)
    assert eigs.min() >= -1e-8, f"K not PSD; min eig {eigs.min()}"
    assert np.allclose(np.diag(K), 1.0, atol=1e-10)


def test_gibbs_kernel_reduces_to_matern_when_dist_constant():
    # When all dist_to_coast are equal, symmetry and unit diagonal still hold.
    rng = np.random.default_rng(0)
    n = 4
    lat_km = rng.uniform(-100, 100, n)
    lon_km = rng.uniform(-100, 100, n)
    time_scaled = rng.uniform(-1, 1, n)
    dist_const = np.full(n, 300.0)
    X = np.column_stack([lat_km, lon_km, time_scaled, dist_const])

    k_gibbs = GibbsKernel(
        l_min_km=100.0, l_max_km=400.0,
        d_transition_init_km=300.0, k_steepness_init=0.01,
        anisotropy_lat_lon_ratio=2.0, mode='3D',
    )
    K = k_gibbs(X)
    assert np.allclose(K, K.T, atol=1e-10)
    assert np.all(np.diag(K) == 1.0)


def test_gibbs_kernel_anisotropy_2to1():
    # With ratio=2, lon lengthscale is half lat. Same physical offset -> smaller K for lon.
    X_lat = np.array([[0.0, 0.0, 0.0, 300.0], [50.0, 0.0, 0.0, 300.0]])
    X_lon = np.array([[0.0, 0.0, 0.0, 300.0], [0.0, 50.0, 0.0, 300.0]])
    k = GibbsKernel(anisotropy_lat_lon_ratio=2.0, mode='3D')
    K_lat = k(X_lat)
    K_lon = k(X_lon)
    assert K_lat[0, 1] > K_lon[0, 1] + 1e-6


def test_gibbs_kernel_anisotropy_ratio_is_learnable():
    # Setting theta with a different anisotropy_ratio must change _anisotropy_ratio
    # and affect the kernel matrix (K_lat vs K_lon gap should shrink near ratio=1).
    k = GibbsKernel(anisotropy_lat_lon_ratio=2.0, mode='3D')
    # Force ratio -> 1 via theta setter
    theta_near_one = k.theta.copy()
    theta_near_one[-1] = np.log(1.0)  # anisotropy is last in theta
    k.theta = theta_near_one
    assert k._anisotropy_ratio == pytest.approx(1.0, rel=1e-9)
    X_lat = np.array([[0.0, 0.0, 0.0, 300.0], [50.0, 0.0, 0.0, 300.0]])
    X_lon = np.array([[0.0, 0.0, 0.0, 300.0], [0.0, 50.0, 0.0, 300.0]])
    K_lat = k(X_lat)
    K_lon = k(X_lon)
    # At ratio=1, lat and lon lengthscales are equal, so K values must be equal.
    assert K_lat[0, 1] == pytest.approx(K_lon[0, 1], rel=1e-6)


def test_gibbs_kernel_theta_roundtrip():
    # theta round-trips through setter: length 4 in 3D (d_0, k, time_ls, anisotropy).
    k = GibbsKernel(mode='3D')
    assert k.theta.shape == (4,)
    new_theta = np.log(np.array([200.0, 0.005, 25.0, 1.5]))
    k.theta = new_theta
    assert np.allclose(k.theta, new_theta, atol=1e-12)
    assert k._d0 == pytest.approx(200.0, rel=1e-9)
    assert k._k == pytest.approx(0.005, rel=1e-9)
    assert k._time_ls == pytest.approx(25.0, rel=1e-9)
    assert k._anisotropy_ratio == pytest.approx(1.5, rel=1e-9)


def test_gibbs_kernel_time_ls_converts_normalized_dt_to_days():
    # time_ls_init_days / time_ls_bounds_days are documented and recorded (audit CSV
    # 'time_ls_days') as PHYSICAL DAYS. The time column X[:, -2] fed into __call__ is
    # window-normalized to [-1, +1] (see analyze_rolling_correlations: time_scaled =
    # (time_raw - window_center) / half_window). Two points at opposite edges of the
    # window (time_scaled=-1 and +1) are `window_size_days` days apart in reality, not
    # 2.0 days apart -- so the temporal factor must be exp(-window_size_days / time_ls),
    # not exp(-2.0 / time_ls). Same lat/lon/dist_to_coast on both points isolates the
    # temporal factor exactly (spatial factor = 1 for identical spatial coordinates).
    window_size_days = 45.0
    time_ls = 15.0
    k = GibbsKernel(
        anisotropy_lat_lon_ratio=2.0, mode='3D',
        time_ls_init_days=time_ls, window_size_days=window_size_days,
    )
    X = np.array([
        [0.0, 0.0, -1.0, 300.0],
        [0.0, 0.0, 1.0, 300.0],
    ])
    K = k(X)
    expected_temporal_factor = np.exp(-window_size_days / time_ls)
    assert K[0, 1] == pytest.approx(expected_temporal_factor, rel=1e-9)


def test_gibbs_kernel_bounds_log_space():
    k = GibbsKernel(mode='3D')
    b = k.bounds
    assert b.shape == (4, 2)
    assert b[0, 0] == pytest.approx(np.log(50.0), abs=1e-9)
    assert b[0, 1] == pytest.approx(np.log(700.0), abs=1e-9)
    assert b[3, 0] == pytest.approx(np.log(1.0), abs=1e-9)
    assert b[3, 1] == pytest.approx(np.log(4.0), abs=1e-9)


def test_gibbs_kernel_clone_with_theta():
    k = GibbsKernel(mode='3D', l_min_km=100.0, l_max_km=400.0)
    new_theta = np.log(np.array([175.0, 0.02, 35.0, 1.8]))
    k2 = k.clone_with_theta(new_theta)
    assert k2 is not k
    assert k2._d0 == pytest.approx(175.0, rel=1e-9)
    assert k2._anisotropy_ratio == pytest.approx(1.8, rel=1e-9)
    assert k2.l_min_km == 100.0
    assert k._d0 == pytest.approx(300.0, rel=1e-9)


def test_gibbs_kernel_2d_mode_theta_shape():
    # 2D mode: theta = [log(d_0), log(k), log(anisotropy)], length 3.
    k = GibbsKernel(mode='2D')
    assert k.theta.shape == (3,)
    assert k.bounds.shape == (3, 2)


def test_gibbs_kernel_gp_fit_smoke():
    # GaussianProcessRegressor with GibbsKernel + _gibbs_optimizer fits without errors.
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, WhiteKernel
    from ebus_core.argoebus_gp_physics import _gibbs_optimizer

    rng = np.random.default_rng(7)
    n = 30
    lat_km = rng.uniform(-200, 200, n)
    lon_km = rng.uniform(-200, 200, n)
    time_scaled = rng.uniform(-1, 1, n)
    dist_coast = rng.uniform(20, 600, n)
    X = np.column_stack([lat_km, lon_km, time_scaled, dist_coast])
    y = 0.01 * lat_km + 0.02 * lon_km + rng.normal(0, 0.05, n)

    kernel = ConstantKernel(1.0, "fixed") * GibbsKernel(mode='3D') + WhiteKernel(
        noise_level=0.1, noise_level_bounds=(1e-5, 1e1)
    )
    gp = GaussianProcessRegressor(
        kernel=kernel, optimizer=_gibbs_optimizer,
        n_restarts_optimizer=0, alpha=0.0,
    )
    gp.fit(X, y)
    y_pred, y_std = gp.predict(X, return_std=True)
    assert y_pred.shape == y.shape
    assert not np.any(np.isnan(y_pred))
    assert not np.any(np.isnan(y_std))


def test_analyze_rolling_correlations_gibbs_branch():
    # analyze_rolling_correlations(kernel_type='gibbs') must run end-to-end on a
    # synthetic window, return >= 1 result row, and record gibbs-specific columns
    # (d_transition_km, k_steepness, anisotropy_ratio) within optimiser bounds.
    import pandas as pd
    from ebus_core.argoebus_gp_physics import analyze_rolling_correlations

    rng = np.random.default_rng(11)
    n = 80
    lat = rng.uniform(33, 45, n)
    lon = rng.uniform(-130, -118, n)
    time_bin = rng.uniform(0, 60, n)
    dist_to_coast_km = rng.uniform(20, 800, n)
    ohc_per_m = (
        1e9 + 5e6 * lat + 3e6 * lon
        + 1e6 * np.exp(-dist_to_coast_km / 200.0)
        + rng.normal(0, 1e6, n)
    )
    df = pd.DataFrame({
        'lat_bin': lat, 'lon_bin': lon, 'time_bin': time_bin,
        'dist_to_coast_km': dist_to_coast_km, 'ohc_per_m': ohc_per_m,
        'platform_number': rng.integers(1000, 1100, n),
    })

    gibbs_params = {
        'l_min_km': 100.0, 'l_max_km': 400.0,
        'd_transition_init_km': 300.0,
        'd_transition_bounds_km': (50.0, 700.0),
        'k_steepness_init': 0.01,
        'k_steepness_bounds': (1.0e-4, 1.0),
        'anisotropy_lat_lon_ratio': 2.0,
        'anisotropy_lat_lon_ratio_bounds': (1.0, 4.0),
    }

    results_df, _ = analyze_rolling_correlations(
        df=df, feature_cols=['lat_bin', 'lon_bin'],
        target_col='ohc_per_m', time_col='time_bin',
        window_size_days=45, step_size_days=10,
        auto_tune=True, mode='3D',
        kernel_type='gibbs',
        gibbs_params=gibbs_params,
        time_ls_bounds_days=(15.0, 45.0),
    )
    assert len(results_df) >= 1
    assert 'd_transition_km' in results_df.columns
    assert 'k_steepness' in results_df.columns
    assert 'anisotropy_ratio' in results_df.columns
    row = results_df.iloc[0]
    # Optimizer pegs d_transition_km at the lower bound for this synthetic data
    # (see ConvergenceWarning); log-space bound round-tripping through exp() can
    # land an epsilon below 50.0, so compare with float tolerance, not a hard >=.
    assert 50.0 - 1e-6 <= row['d_transition_km'] <= 700.0
    assert 1e-4 <= row['k_steepness'] <= 1.0
    assert 1.0 <= row['anisotropy_ratio'] <= 4.0


# ---------------------------------------------------------------------------
# Date plumbing: a config for a non-default year must reach get_ae_config.
# Regression: 02_ae_cloud_run.run_ingestion_pipeline and 05 run_diagnostic_inspection
# dropped date_start/date_end, so any config silently ran on the registry's 2015
# window while its run_id/manifest claimed another year.
# ---------------------------------------------------------------------------


def test_run_analysis_dispatch_kwargs_include_dates(tmp_path, monkeypatch):
    # run_analysis must forward the config's analysis window to the dispatch shim
    # so script 05 can resolve the matching year's parquet.
    kwargs = _valid_analysis_kwargs()
    kwargs["outputs"] = {
        "aelogs_dir": str(tmp_path / "aelogs"),
        "aeplots_dir": str(tmp_path / "aeplots"),
        "generate_snapshots": False,
        "generate_physics_plots": False,
    }
    cfg = AnalysisConfig(**kwargs)
    captured = {}
    monkeypatch.setattr(
        "ebus_core.runner._call_run_diagnostic_inspection",
        lambda **kw: captured.update(kw) or {},
    )
    run_analysis(cfg, registry_path=tmp_path / "registry.jsonl")
    assert captured["date_start"] == cfg.date_start
    assert captured["date_end"] == cfg.date_end


def _load_script(filename, module_name):
    # Loads a numbered pipeline script (not importable by name) as a module.
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_ingestion_pipeline_forwards_dates(monkeypatch):
    # Script 02's runner seam must hand the config dates to run_cloud_pipeline
    # as ISO strings (the form get_ae_config expects).
    mod = _load_script("02_ae_cloud_run.py", "script_02_datetest")
    captured = {}
    monkeypatch.setattr(mod, "run_cloud_pipeline", lambda **kw: captured.update(kw))
    mod.run_ingestion_pipeline(
        region="californiav3",
        depth_range=(0, 100),
        date_start=dt.date(2012, 1, 1),
        date_end=dt.date(2012, 12, 31),
    )
    assert captured["start_date"] == "2012-01-01"
    assert captured["end_date"] == "2012-12-31"


def test_run_cloud_pipeline_passes_dates_to_get_ae_config(monkeypatch):
    # run_cloud_pipeline must pass start/end to get_ae_config; otherwise the S3
    # key and ERDDAP query silently use the registry default window.
    mod = _load_script("02_ae_cloud_run.py", "script_02_datetest2")
    captured = {}

    class _Stop(Exception):
        pass

    def fake_cfg(*a, **kw):
        captured.update(kw)
        raise _Stop

    monkeypatch.setattr(mod, "get_ae_config", fake_cfg)
    with pytest.raises(_Stop):
        mod.run_cloud_pipeline(
            region="californiav3", depth_range=(0, 100),
            start_date="2012-01-01", end_date="2012-12-31",
        )
    assert captured["start_date"] == "2012-01-01"
    assert captured["end_date"] == "2012-12-31"


def test_run_diagnostic_inspection_passes_dates_to_get_ae_config(monkeypatch):
    # Script 05 must resolve the run_id / S3 parquet for the config's year,
    # not the registry default.
    mod = _load_script("05_ae_update_tomatern0.5.py", "script_05_datetest")
    captured = {}

    class _Stop(Exception):
        pass

    def fake_cfg(*a, **kw):
        captured.update(kw)
        raise _Stop

    monkeypatch.setattr(mod, "get_ae_config", fake_cfg)
    with pytest.raises(_Stop):
        mod.run_diagnostic_inspection(
            region="californiav3", depth_range=(0, 100),
            date_start=dt.date(2012, 1, 1), date_end=dt.date(2012, 12, 31),
        )
    assert captured["start_date"] == "2012-01-01"
    assert captured["end_date"] == "2012-12-31"


def test_analyze_rolling_correlations_records_lml():
    # Each window's record must carry the fitted GP's log-marginal-likelihood
    # ('lml'), finite, so the d_0 identifiability sweep can compare the free-fit
    # optimum against LML values with d_0 clamped at other values.
    import pandas as pd
    from ebus_core.argoebus_gp_physics import analyze_rolling_correlations

    rng = np.random.default_rng(11)
    n = 80
    lat = rng.uniform(33, 45, n)
    lon = rng.uniform(-130, -118, n)
    df = pd.DataFrame({
        'lat_bin': lat, 'lon_bin': lon,
        'time_bin': rng.uniform(0, 60, n),
        'dist_to_coast_km': rng.uniform(20, 800, n),
        'ohc_per_m': 1e9 + 5e6 * lat + 3e6 * lon + rng.normal(0, 1e6, n),
        'platform_number': rng.integers(1000, 1100, n),
    })
    gibbs_params = {
        'l_min_km': 100.0, 'l_max_km': 400.0,
        'd_transition_init_km': 300.0,
        'd_transition_bounds_km': (50.0, 700.0),
        'k_steepness_init': 0.01,
        'k_steepness_bounds': (1.0e-4, 1.0),
        'anisotropy_lat_lon_ratio': 2.0,
        'anisotropy_lat_lon_ratio_bounds': (1.0, 4.0),
    }
    results_df, _ = analyze_rolling_correlations(
        df=df, feature_cols=['lat_bin', 'lon_bin'],
        target_col='ohc_per_m', time_col='time_bin',
        window_size_days=45, step_size_days=10,
        auto_tune=True, mode='3D', kernel_type='gibbs',
        gibbs_params=gibbs_params, time_ls_bounds_days=(15.0, 45.0),
    )
    assert 'lml' in results_df.columns
    assert np.isfinite(results_df['lml']).all()


# ---------------------------------------------------------------------------
# profile_pull config kind (2026-10-07 plan .claude/plans/okay-i-agee-with-merry-wall.md):
# profile-level Argo T/S/P pull from Ifremer ERDDAP, local cache, no S3/Coiled.
# ---------------------------------------------------------------------------

from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from ebus_core.config_schema import ProfilePullConfig  # noqa: E402


def _valid_profile_pull_kwargs() -> dict:
    """Minimal valid kwargs for ProfilePullConfig: californiav3, calendar 2015."""
    return dict(
        schema_version=1,
        config_kind="profile_pull",
        region="californiav3",
        date_start=dt.date(2015, 1, 1),
        date_end=dt.date(2015, 12, 31),
    )


def test_profile_pull_config_valid_minimal() -> None:
    """Minimal profile_pull config validates and carries the documented defaults."""
    cfg = ProfilePullConfig(**_valid_profile_pull_kwargs())
    assert cfg.region == "californiav3"
    assert cfg.variables == ["pres", "temp", "psal"]  # default
    assert cfg.use_adjusted is True  # default
    assert cfg.qc.argo_qc_flags_accepted == [1, 2]  # default lenient
    assert cfg.chunk == "month"


def test_profile_pull_config_unknown_key_rejected() -> None:
    """extra='forbid': a grid-step field from another config kind is rejected."""
    with pytest.raises(ValidationError):
        ProfilePullConfig(**_valid_profile_pull_kwargs(), lat_step=0.5)


def test_profile_pull_config_unknown_region_rejected() -> None:
    """A region missing from get_ebus_registry() is rejected and named in the error."""
    kw = _valid_profile_pull_kwargs()
    kw["region"] = "atlantis"
    with pytest.raises(ValidationError) as excinfo:
        ProfilePullConfig(**kw)
    assert "atlantis" in str(excinfo.value)


def test_profile_pull_config_bad_dates_rejected() -> None:
    """date_start after date_end is rejected."""
    kw = _valid_profile_pull_kwargs()
    kw["date_start"], kw["date_end"] = dt.date(2015, 12, 31), dt.date(2015, 1, 1)
    with pytest.raises(ValidationError):
        ProfilePullConfig(**kw)


def test_profile_pull_config_bad_variable_rejected() -> None:
    """A variable outside pres/temp/psal is rejected and named in the error."""
    kw = _valid_profile_pull_kwargs()
    kw["variables"] = ["pres", "oxygen"]
    with pytest.raises(ValidationError) as excinfo:
        ProfilePullConfig(**kw)
    assert "oxygen" in str(excinfo.value)


def test_load_config_dispatches_profile_pull(tmp_path: Path) -> None:
    """load_config returns a ProfilePullConfig for config_kind: profile_pull."""
    p = tmp_path / "pull.yaml"
    p.write_text(textwrap.dedent("""\
        schema_version: 1
        config_kind: profile_pull
        region: californiav3
        date_start: "2015-01-01"
        date_end:   "2015-12-31"
    """))
    cfg = load_config(p)
    assert isinstance(cfg, ProfilePullConfig)


def test_load_config_unknown_kind_error_names_all_three_kinds(tmp_path: Path) -> None:
    """The unknown-kind error lists analysis, ingestion and profile_pull."""
    p = tmp_path / "bad.yaml"
    p.write_text("schema_version: 1\nconfig_kind: banana\nregion: californiav3\n")
    with pytest.raises(ValueError) as excinfo:
        load_config(p)
    msg = str(excinfo.value)
    assert "analysis" in msg and "ingestion" in msg and "profile_pull" in msg


def test_profile_pull_hash_ignores_description_but_not_fields() -> None:
    """Config hash ignores description but changes with a real field."""
    a = ProfilePullConfig(**_valid_profile_pull_kwargs(), description="one")
    b = ProfilePullConfig(**_valid_profile_pull_kwargs(), description="two")
    c = ProfilePullConfig(**{**_valid_profile_pull_kwargs(), "use_adjusted": False})
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(c)


def test_derive_run_id_for_profile_pull() -> None:
    """run_id is {region}_{start}_{end}_profiles (no grid steps or depth layer)."""
    cfg = ProfilePullConfig(**_valid_profile_pull_kwargs())
    assert derive_run_id(cfg) == "californiav3_20150101_20151231_profiles"


def test_build_manifest_profile_pull_config() -> None:
    """build_manifest labels a profile pull 'profile_pull' with source 'erddap'."""
    """build_manifest must label a profile pull 'profile_pull', not 'analysis'."""
    cfg = ProfilePullConfig(**_valid_profile_pull_kwargs())
    m = build_manifest(
        cfg,
        outputs={"aelogs_dir": "/tmp/x"},
        inputs_extra={"erddap_dataset_id": "ArgoFloats"},
        duration_sec=2.0,
        packages_dest=None,
    )
    assert m["kind"] == "profile_pull"
    assert m["inputs"]["source"] == "erddap"
    assert m["inputs"]["erddap_dataset_id"] == "ArgoFloats"


from ebus_core.profile_pull import (  # noqa: E402
    build_erddap_url,
    fetch_month,
    month_ranges,
    pull_profiles,
    request_columns,
)


def test_request_columns_adjusted_matches_old_pull_script() -> None:
    """use_adjusted=True requests exactly the 16 columns of the 2015 exploration pull."""
    """use_adjusted=True must request exactly the 16 columns the 2015 exploration pull used."""
    assert request_columns(["pres", "temp", "psal"], use_adjusted=True) == [
        "platform_number", "cycle_number", "direction", "data_mode", "time", "latitude", "longitude",
        "pres", "pres_adjusted", "pres_adjusted_qc",
        "temp", "temp_adjusted", "temp_adjusted_qc",
        "psal", "psal_adjusted", "psal_adjusted_qc",
    ]


def test_request_columns_raw_only_has_no_adjusted_columns() -> None:
    """use_adjusted=False requests raw columns only and respects the variable subset."""
    cols = request_columns(["pres", "temp"], use_adjusted=False)
    assert "pres" in cols and "temp" in cols and "psal" not in cols
    assert not any("adjusted" in c for c in cols)


def test_profile_pull_erddap_url_host_and_encoding() -> None:
    """URL uses erddap.ifremer.fr and pre-encoded %3E/%3C, never bare > or <."""
    """Same hard rules as the ingestion URL: erddap.ifremer.fr host, %3E/%3C pre-encoded, no bare > or <."""
    url = build_erddap_url(
        ["platform_number", "pres_adjusted"], (30.0, 48.0), (-135.0, -115.0),
        "2015-01-01T00:00:00Z", "2015-01-31T23:59:59Z",
    )
    assert url.startswith("https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats.csv?platform_number,pres_adjusted")
    assert ">" not in url and "<" not in url and "&gt;" not in url and "&lt;" not in url
    assert "latitude%3E=30.0" in url and "latitude%3C=48.0" in url
    assert "longitude%3E=-135.0" in url and "longitude%3C=-115.0" in url
    assert "time%3E=2015-01-01T00:00:00Z" in url and "time%3C=2015-01-31T23:59:59Z" in url


def test_month_ranges_full_year_nonleap() -> None:
    """A full non-leap year gives 12 windows ending one second before each next month."""
    r = month_ranges(dt.date(2015, 1, 1), dt.date(2015, 12, 31))
    assert len(r) == 12
    assert r[0] == ("2015-01-01T00:00:00Z", "2015-01-31T23:59:59Z")
    assert r[1] == ("2015-02-01T00:00:00Z", "2015-02-28T23:59:59Z")
    assert r[-1] == ("2015-12-01T00:00:00Z", "2015-12-31T23:59:59Z")


def test_month_ranges_leap_february() -> None:
    """February of a leap year ends on the 29th."""
    r = month_ranges(dt.date(2016, 2, 1), dt.date(2016, 2, 29))
    assert r == [("2016-02-01T00:00:00Z", "2016-02-29T23:59:59Z")]


def test_month_ranges_partial_months_are_clipped_to_requested_dates() -> None:
    """First and last windows are clipped to the requested start and end dates."""
    r = month_ranges(dt.date(2015, 1, 15), dt.date(2015, 3, 10))
    assert r[0][0] == "2015-01-15T00:00:00Z"
    assert r[-1][1] == "2015-03-10T23:59:59Z"
    assert len(r) == 3


_FAKE_ERDDAP_CSV = (
    "platform_number,cycle_number,direction,data_mode,time,latitude,longitude,pres_adjusted,pres_adjusted_qc\n"
    ",,,,UTC,degrees_north,degrees_east,decibar,\n"
    "4900001,1,A,D,2015-01-05T00:00:00Z,35.0,-125.0,5.0,1\n"
    "4900001,1,A,D,2015-01-05T00:00:00Z,35.0,-125.0,10.0,1\n"
    "4900002,3,A,A,2015-01-06T00:00:00Z,36.0,-126.0,5.0,2\n"
)


class _FakeResponse:
    """Stand-in for requests.Response with only what profile_pull uses."""

    def __init__(self, text: str) -> None:
        """Store the CSV text as bytes, like requests.Response.content."""
        self.content = text.encode()

    def raise_for_status(self) -> None:
        """Pretend the HTTP status was 200."""
        return None


def test_fetch_month_caches_and_skips_second_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second fetch of the same month is served from the cache with no network call."""
    calls = []

    def fake_get(url: str, timeout: int) -> _FakeResponse:
        """Fake requests.get: record the URL and return the canned ERDDAP CSV."""
        calls.append(url)
        return _FakeResponse(_FAKE_ERDDAP_CSV)

    monkeypatch.setattr("ebus_core.profile_pull.requests.get", fake_get)
    p1 = fetch_month("http://x", "2015-01-01T00:00:00Z", tmp_path)
    p2 = fetch_month("http://x", "2015-01-01T00:00:00Z", tmp_path)
    assert p1 == p2 == tmp_path / "2015-01.csv"
    assert p1.read_text() == _FAKE_ERDDAP_CSV
    assert len(calls) == 1  # second call served from cache


def test_fetch_month_retries_then_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Three failed requests raise RuntimeError and leave no partial cache file."""
    calls = []

    def failing_get(url: str, timeout: int) -> _FakeResponse:
        """Fake requests.get that always fails like a network outage."""
        calls.append(url)
        raise OSError("network down")

    monkeypatch.setattr("ebus_core.profile_pull.requests.get", failing_get)
    monkeypatch.setattr("ebus_core.profile_pull.time.sleep", lambda s: None)
    with pytest.raises(RuntimeError):
        fetch_month("http://x", "2015-01-01T00:00:00Z", tmp_path)
    assert len(calls) == 3
    assert not (tmp_path / "2015-01.csv").exists()  # no partial file left behind


def test_pull_profiles_writes_parquet_and_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """pull_profiles writes profiles.parquet, keeps ids/flags as text and returns correct counts."""
    monkeypatch.setattr(
        "ebus_core.profile_pull.requests.get", lambda url, timeout: _FakeResponse(_FAKE_ERDDAP_CSV)
    )
    import pandas as pd

    out = pull_profiles(
        lat=(30.0, 48.0), lon=(-135.0, -115.0),
        date_start=dt.date(2015, 1, 1), date_end=dt.date(2015, 1, 31),
        columns=["platform_number", "cycle_number", "direction", "data_mode", "time",
                 "latitude", "longitude", "pres_adjusted", "pres_adjusted_qc"],
        out_dir=tmp_path,
    )
    assert out["n_rows"] == 3
    assert out["n_profiles"] == 2  # (platform, cycle, direction, time) groups
    assert out["n_floats"] == 2
    assert out["profiles_by_data_mode"] == {"D": 1, "A": 1}
    df = pd.read_parquet(out["parquet_path"])
    assert len(df) == 3
    assert df["platform_number"].dtype == object  # ids stay text, not coerced to int
    assert df["pres_adjusted_qc"].dtype == object  # QC flags stay text


from ebus_core.runner import run_profile_pull  # noqa: E402


def test_run_profile_pull_dispatches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_profile_pull threads region bounds, dates, columns and out_dir to the seam and records manifest + registry."""
    cfg = ProfilePullConfig(**_valid_profile_pull_kwargs())
    captured = {}

    def fake_pull(**kwargs: Any) -> dict:
        """Fake pull seam: capture the dispatch kwargs and return plausible counts."""
        captured.update(kwargs)
        return {"parquet_path": str(tmp_path / "profiles.parquet"), "n_rows": 10,
                "n_profiles": 2, "n_floats": 1, "profiles_by_data_mode": {"D": 2}}

    monkeypatch.setattr("ebus_core.runner._call_profile_pull", fake_pull)
    monkeypatch.setattr("ebus_core.runner.PROFILE_PULL_AELOGS_DIR", tmp_path / "aelogs")
    monkeypatch.setattr("ebus_core.runner.PROFILE_PULL_DATA_DIR", tmp_path / "aedata")

    result = run_profile_pull(cfg, registry_path=tmp_path / "registry.jsonl")

    assert captured["lat"] == (30.0, 48.0) or captured["lat"] == [30.0, 48.0]
    assert captured["date_start"] == dt.date(2015, 1, 1)
    assert "pres_adjusted_qc" in captured["columns"]
    assert captured["out_dir"] == tmp_path / "aedata" / result["run_id"]
    assert (tmp_path / "aelogs" / result["run_id"] / "manifest.json").exists()
    line = _json.loads((tmp_path / "registry.jsonl").read_text().strip())
    assert line["kind"] == "profile_pull"
    assert line["run_id"] == "californiav3_20150101_20151231_profiles"
    assert result["verdict"] == "fresh"


def test_run_profile_pull_collision_and_rerun(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Identical config reruns; a changed config under the same run_id raises ManifestCollisionError."""
    monkeypatch.setattr(
        "ebus_core.runner._call_profile_pull",
        lambda **kw: {"parquet_path": "x", "n_rows": 1, "n_profiles": 1, "n_floats": 1,
                      "profiles_by_data_mode": {}},
    )
    monkeypatch.setattr("ebus_core.runner.PROFILE_PULL_AELOGS_DIR", tmp_path / "aelogs")
    monkeypatch.setattr("ebus_core.runner.PROFILE_PULL_DATA_DIR", tmp_path / "aedata")
    reg = tmp_path / "registry.jsonl"

    cfg = ProfilePullConfig(**_valid_profile_pull_kwargs())
    assert run_profile_pull(cfg, registry_path=reg)["verdict"] == "fresh"
    assert run_profile_pull(cfg, registry_path=reg)["verdict"] == "rerun"  # identical hash

    changed = ProfilePullConfig(**{**_valid_profile_pull_kwargs(), "use_adjusted": False})
    with pytest.raises(ManifestCollisionError):  # same run_id, different hash
        run_profile_pull(changed, registry_path=reg)


def test_cli_validate_profile_pull_prints_run_id(tmp_path: Path) -> None:
    """`aebus validate` on a profile_pull config exits 0 and prints kind and run_id."""
    cfg_path = tmp_path / "pull.yaml"
    cfg_path.write_text(textwrap.dedent("""\
        schema_version: 1
        config_kind: profile_pull
        region: californiav3
        date_start: "2015-01-01"
        date_end:   "2015-12-31"
    """))
    proc = _subprocess.run(
        ["python", "ArgoEBUSCloud/aebus_cli.py", "validate", str(cfg_path)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "californiav3_20150101_20151231_profiles" in proc.stdout
    assert "profile_pull" in proc.stdout


def test_cli_list_accepts_profile_pull_kind(tmp_path: Path) -> None:
    """`aebus list --kind profile_pull` is an accepted choice and exits 0 on an empty registry."""
    proc = _subprocess.run(
        ["python", "ArgoEBUSCloud/aebus_cli.py", "list", "--kind", "profile_pull",
         "--registry", str(tmp_path / "none.jsonl")],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr


# --- Snapshot step in scripts 03-06 (pre-merge fixes 2026-12-25, [4e81fa6]) ---


def _run_script05_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kernel_type: str, snapshot_calls: list[float]
) -> Path:
    """
    Run script 05's run_diagnostic_inspection with no S3 read, no GP fit and no real plotting.

    WHY: the tests below check only the ORDER of saving and drawing, so the slow and networked parts
    are replaced by stubs. The snapshot stub always raises, which imitates a map that cannot be drawn.

    INPUTS: monkeypatch, tmp_path -- pytest fixtures; outputs are redirected under tmp_path.
        kernel_type -- kernel name handed to the script ("rbf", "matern0.5").
        snapshot_calls -- list that receives the window centre (days since 1999-01-01) of every
        attempted snapshot, so a test can see whether drawing was tried.
    OUTPUT: directory that holds the run folders with the audit CSVs. A RuntimeError from the
        snapshot stub is swallowed here; any other error reaches the test.
    """
    import pandas as pd

    mod = _load_script("05_ae_update_tomatern0.5.py", f"script_05_order_{kernel_type.replace('.', '')}")
    # The script builds its output paths from its own __file__, so moving that moves every output.
    fake_cloud_dir = tmp_path / "ArgoEBUSCloud"
    fake_cloud_dir.mkdir()
    monkeypatch.setattr(mod, "__file__", str(fake_cloud_dir / "script05.py"))
    monkeypatch.setattr(mod, "ensure_ae_dirs", lambda: None)
    monkeypatch.setattr(mod.pd, "read_parquet", lambda uri: pd.DataFrame({"ohc_per_m": [1.0]}))
    # One window with the columns the printed summary reads.
    results = pd.DataFrame({"window_center": [5900.0], "rmsre": [0.03], "std_z": [1.0]})
    monkeypatch.setattr(mod, "analyze_rolling_correlations", lambda **kw: (results, {}))
    monkeypatch.setattr(mod, "plot_physics_history", lambda *a, **kw: None)

    def failing_snapshot(**kw: object) -> None:
        """Record the attempt, then fail like a map that cannot be drawn."""
        snapshot_calls.append(kw["target_date"])
        raise RuntimeError("snapshot failed")

    monkeypatch.setattr(mod, "plot_kriging_snapshot", failing_snapshot)
    try:
        mod.run_diagnostic_inspection(region="californiav3", kernel_type=kernel_type)
    except RuntimeError as err:
        assert "snapshot failed" in str(err)
    return tmp_path / "AEResults" / "aelogs"


def test_script05_rbf_saves_audit_and_skips_snapshots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An rbf run (allowed by the config schema) must save its audit and never try to draw a map."""
    calls: list[float] = []
    logs = _run_script05_offline(monkeypatch, tmp_path, "rbf", calls)
    assert calls == []
    assert len(list(logs.glob("*/audit_*.csv"))) == 1


def test_script05_saves_audit_before_first_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failing snapshot must not cost the finished fit: audit CSV and CV pickle are already on disk."""
    calls: list[float] = []
    logs = _run_script05_offline(monkeypatch, tmp_path, "matern0.5", calls)
    assert calls == [5900.0]  # the snapshot was attempted, and failed
    assert len(list(logs.glob("*/audit_*.csv"))) == 1
    assert len(list(logs.glob("*/cv_details_*.pkl"))) == 1


@pytest.mark.parametrize("filename", ["03_ae_inspect_data.py", "04_ae_testmatern_and_3dwindow.py"])
def test_2d_rbf_scripts_do_not_use_snapshot_function(filename: str) -> None:
    """Scripts 03 and 04 hold 2D RBF results, which plot_kriging_snapshot cannot draw; parsed, not grepped."""
    import ast

    tree = ast.parse((Path(__file__).resolve().parent / filename).read_text())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert "plot_kriging_snapshot" not in names | imported


def test_script06_is_retired_with_pointer_to_script05() -> None:
    """Script 06 only drew the old stand-in map; it must stop at once and name its replacement."""
    with pytest.raises(SystemExit) as excinfo:
        _load_script("06_ae_plot_august2015.py", "script_06_retired")
    assert "05_ae_update_tomatern0.5.py" in str(excinfo.value)

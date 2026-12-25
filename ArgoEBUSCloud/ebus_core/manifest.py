"""
Manifest module for the ArgoEBUS MLOps foundation.

Responsibilities:
- Canonicalize a Pydantic config to a hashable dict (sorted keys, drop
  free-form fields like description).
- Compute a sha256 hash of the canonical dict — the run identity used by
  the collision detector.
- Capture run-time provenance: git SHA, uv environment (lock hash, installed
  package versions, Docker image label), host, timing.
- Read/write manifest.json files and append to the JSONL run registry.

The manifest is the bridge between a config (what was asked for) and its
outputs (what was produced). Once written, a manifest is immutable.
"""
import hashlib
import importlib.metadata
import json
import os
import platform as _platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel

# Fields excluded from the hash because they don't affect run behavior.
# description is free-form annotation. schema_version IS included because
# schema bumps change interpretation of the config.
_HASH_EXCLUDE = {"description"}


def canonical_config_dict(cfg: BaseModel) -> Dict[str, Any]:
    # Convert a Pydantic config to a deterministic, hashable dict.
    # Uses model_dump(mode='json') so dates become ISO strings and tuples
    # become lists — both round-trippable and stable across Python versions.
    # Recursively sorts all dict keys and strips _HASH_EXCLUDE fields so
    # two configs that are functionally identical always produce the same dict.
    # Input: any Pydantic BaseModel (IngestionConfig or AnalysisConfig)
    # Output: dict with sorted keys, no description, all values JSON-serialisable
    raw = cfg.model_dump(mode="json")
    return _sorted_dict(_strip(raw))


def _strip(obj: Any) -> Any:
    # Recursively remove keys that are in _HASH_EXCLUDE from any nested dict.
    # Input: any Python value (dict, list, or scalar)
    # Output: same structure with excluded keys removed from all dicts
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if k not in _HASH_EXCLUDE}
    if isinstance(obj, list):
        return [_strip(x) for x in obj]
    return obj


def _sorted_dict(obj: Any) -> Any:
    # Recursively sort all dict keys to ensure deterministic serialisation.
    # Without this, dict insertion order would make identical configs hash differently
    # on different Python versions or after field reordering.
    # Input: any Python value (dict, list, or scalar)
    # Output: same value with all nested dicts sorted by key
    if isinstance(obj, dict):
        return {k: _sorted_dict(obj[k]) for k in sorted(obj.keys())}
    if isinstance(obj, list):
        return [_sorted_dict(x) for x in obj]
    return obj


def config_hash(cfg: BaseModel) -> str:
    # Return the sha256 hex digest (64 chars) of the canonicalized config.
    # Same config (modulo description) → same hash on any machine.
    # Different config → different hash with overwhelming probability (2^-256 collision).
    # Input: any Pydantic BaseModel (IngestionConfig or AnalysisConfig)
    # Output: 64-character lowercase hex string (sha256 digest)
    canon = canonical_config_dict(cfg)
    blob = json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# Whitelisted package names inlined into every manifest's key_packages dict.
# §A.4: scipy added to support TEOS-10 / gsw calculations.
# Bumping this list requires a schema_version increment; the full env_packages.txt
# (every installed distribution as name==version) is the authoritative snapshot.
KEY_PACKAGES = (
    "scikit-learn", "xarray", "numpy", "pandas", "gsw",
    "coiled", "dask", "matplotlib", "cartopy", "scipy",
)


def _git(args: list, cwd: Path) -> str:
    # Run a git subcommand and return its stripped stdout.
    # Input: args — list of git arguments (e.g. ["rev-parse", "HEAD"])
    # Input: cwd — directory to run git from (must be inside the repo)
    # Output: stripped stdout string from the git command
    # Raises: subprocess.CalledProcessError if git exits non-zero
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True,
    ).stdout.strip()


def _find_repo_root(start: Path) -> Path:
    # Walk upward from start until a .git/ directory is found.
    # Input: start — any path inside the git repo
    # Output: the repo root Path
    # Raises: RuntimeError if no .git found in any parent
    p = start.resolve()
    while p != p.parent:
        if (p / ".git").exists():
            return p
        p = p.parent
    raise RuntimeError(f"no .git directory found in any parent of {start}")


def capture_code(cwd: Optional[Path] = None) -> Dict[str, Any]:
    # Snapshot the source-code state at run time: git SHA, dirty flag, branch, repo root.
    # Input: cwd — optional path to start repo-root search from; defaults to cwd()
    # Output: dict with keys git_sha (40-char hex), git_dirty (bool), git_branch (str),
    #         repo_root (str path)
    # Raises: RuntimeError if not inside a git repo; subprocess.CalledProcessError on git error
    cwd = Path(cwd) if cwd else Path.cwd()
    root = _find_repo_root(cwd)
    sha = _git(["rev-parse", "HEAD"], root)
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    dirty = bool(_git(["status", "--porcelain"], root))
    return {
        "git_sha": sha,
        "git_dirty": dirty,
        "git_branch": branch,
        "repo_root": str(root),
    }


def capture_env(
    repo_lock_path: Path,
    packages_dest: Optional[Path],
) -> Dict[str, Any]:
    """Snapshot the running interpreter's environment (uv) for reproducibility.

    WHY: replaces the old `conda list -n ebus-cloud-env` call (manifest schema 1),
    which failed wherever conda was absent (Docker, CI) and could disagree with the
    interpreter actually running. Everything here is read from the running
    interpreter, so the record always describes the env that produced the run.

    WHICH LOCK: the env was built from one uv.lock. Inside the Docker image that is
    the copy baked in at build time, whose path the image sets in EBUS_LOCK_PATH.
    Outside Docker it is the repo's own uv.lock. If the repo lock differs from the
    lock that built the env (lock edited after the image was built), the record
    says so (repo_lock_matches = False) and a warning goes to stderr.

    INPUTS:
      repo_lock_path -- path to the repo's uv.lock (repo root).
      packages_dest  -- where to write the full installed-package list, one
                        "name==version" line per distribution; None = skip.

    OUTPUT: dict with env_manager ("uv"), python_version ("3.12.x"),
      uv_lock_sha256 (hex SHA-256 of the lock that built the env),
      repo_lock_matches (bool), image (EBUS_IMAGE label, None outside Docker),
      key_packages ({name: version or "MISSING"} for KEY_PACKAGES), and
      packages_full (path of the written list) when packages_dest is given.
    """
    repo_lock_path = Path(repo_lock_path)
    # The lock that built this env: the image's baked-in copy if set, else the repo's.
    image_lock = os.environ.get("EBUS_LOCK_PATH")
    env_lock_path = Path(image_lock) if image_lock else repo_lock_path
    env_lock_sha = hashlib.sha256(env_lock_path.read_bytes()).hexdigest()
    repo_lock_sha = hashlib.sha256(repo_lock_path.read_bytes()).hexdigest()
    repo_lock_matches = env_lock_sha == repo_lock_sha
    if not repo_lock_matches:
        # Not fatal: installed versions below are still exact; the lock hash just
        # names the image's lock, not the repo's current one. Rebuild the image to fix.
        print(
            f"WARNING: repo uv.lock ({repo_lock_path}) differs from the lock that built "
            f"this environment ({env_lock_path}); rebuild the Docker image.",
            file=sys.stderr,
        )

    # Versions come from the running interpreter's installed distributions.
    # "MISSING" keeps the schema-1 sentinel for a package that is not installed.
    key_pkgs: Dict[str, str] = {}
    for name in KEY_PACKAGES:
        try:
            key_pkgs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            key_pkgs[name] = "MISSING"

    out: Dict[str, Any] = {
        "env_manager": "uv",
        "python_version": ".".join(map(str, sys.version_info[:3])),
        "uv_lock_sha256": env_lock_sha,
        "repo_lock_matches": repo_lock_matches,
        "image": os.environ.get("EBUS_IMAGE"),
        "key_packages": key_pkgs,
    }
    if packages_dest is not None:
        packages_dest = Path(packages_dest)
        packages_dest.parent.mkdir(parents=True, exist_ok=True)
        # Full snapshot, sorted case-insensitively so diffs between runs are readable.
        lines = sorted(
            {f"{dist.name}=={dist.version}" for dist in importlib.metadata.distributions()},
            key=str.lower,
        )
        packages_dest.write_text("\n".join(lines) + "\n")
        out["packages_full"] = str(packages_dest)
    return out


def capture_host() -> Dict[str, Any]:
    # Snapshot the host machine for audit trail.
    # Input: none
    # Output: dict with hostname (str) and platform (str, e.g. "Linux-6.6.87...")
    return {
        "hostname": socket.gethostname(),
        "platform": _platform.platform(),
    }


# ---------------------------------------------------------------------------
# Task 1.7: Manifest read/write + collision detector
# ---------------------------------------------------------------------------


class ManifestCollisionError(Exception):
    # Raised when a run_id collides with a prior run whose config differs.
    # The caller must either change run_suffix in the config or force-overwrite.
    pass


def write_manifest(manifest: Dict[str, Any], path: Path) -> None:
    # Write a manifest dict to JSON at the given path, creating parent dirs if needed.
    # Input: manifest — dict conforming to the manifest schema
    # Input: path — destination file path (will be created or overwritten)
    # Output: none (side effect: file written)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


def read_manifest(path: Path) -> Dict[str, Any]:
    # Read and return a manifest dict from a JSON file.
    # Input: path — path to a manifest.json file
    # Output: parsed dict with all manifest fields
    # Raises: FileNotFoundError if path does not exist; json.JSONDecodeError if malformed
    with Path(path).open("r") as f:
        return json.load(f)


def check_collision(manifest_path: Path, new_hash: str) -> str:
    # Compare a prospective run's config_hash against any existing manifest at the path.
    # Returns:
    #   'fresh' — no prior manifest exists, safe to write
    #   'rerun' — prior manifest has identical config_hash (same config, re-running)
    # Raises ManifestCollisionError if a prior manifest exists with a different hash —
    # meaning the run_id is being reused with a changed config, which is not allowed.
    # Input: manifest_path — path where the new manifest would be written
    # Input: new_hash — config_hash of the proposed new run
    # Output: "fresh" or "rerun"
    # Raises: ManifestCollisionError if hashes differ
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return "fresh"
    prior = read_manifest(manifest_path)
    if prior.get("config_hash") == new_hash:
        return "rerun"
    raise ManifestCollisionError(
        f"run_id collision at {manifest_path.parent}/\n"
        f"  existing manifest config_hash: {prior.get('config_hash')}\n"
        f"  new run config_hash:           {new_hash}\n"
        f"Configs differ. Either:\n"
        f"  - bump run_suffix in your config (e.g., add _v2)\n"
        f"  - OR re-run with --force-overwrite to delete prior outputs"
    )


# ---------------------------------------------------------------------------
# Task 1.8: Run registry append
# ---------------------------------------------------------------------------

# Fixed schema for the registry index line. These are the fields written per run.
# Adding fields requires a schema_version bump on the manifest schema.
_REGISTRY_FIELDS = (
    "run_id", "kind", "config_hash", "created_at",
    "region", "depth_range", "manifest_path", "status",
)


def append_registry(
    manifest: Dict[str, Any],
    registry_path: Path,
    manifest_path: Path,
    status: str = "finalized",
) -> None:
    # Append a denormalized one-line index entry to the JSONL run registry.
    # The registry is the cross-run query surface (region, depth_range, hash lookups).
    # Full per-run detail still lives in the per-run manifest pointed to by manifest_path.
    # Each call appends exactly one line; the file is created if absent.
    # Input: manifest — full manifest dict for the completed run
    # Input: registry_path — path to the JSONL registry file (append mode)
    # Input: manifest_path — filesystem path to the run's manifest.json
    # Output: none (side effect: one line appended to registry_path)
    registry_path = Path(registry_path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    line = {
        "run_id": manifest["run_id"],
        "kind": manifest["kind"],
        "config_hash": manifest["config_hash"],
        "created_at": manifest["created_at"],
        "region": manifest["config"].get("region"),
        "depth_range": manifest["config"].get("depth_range"),
        "manifest_path": str(manifest_path),
        "status": status,
    }
    assert set(line.keys()) == set(_REGISTRY_FIELDS)
    with registry_path.open("a") as f:
        f.write(json.dumps(line, sort_keys=True) + "\n")

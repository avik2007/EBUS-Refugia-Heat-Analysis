# Docker + uv migration: design and plan (todo [01ff63f], #1 by user order 2026-12-08)

## Context

The project runs on a conda env (`ebus-cloud-env`, Python 3.10.19, 348 packages: 297 conda-forge + 51 pip), spec'd by `ArgoEBUSCloud/ocean_cloud.yml`. Notebooks use a second env (`oceanography`, `ocean_env_clean.yml`) that holds argopy. User goal (2026-10-07): "convert everything to Docker and uv as much as possible. Remove conda." Goals confirmed by the user 2026-12-08, all four: **Python 3.12 for skgp**, **reproducible runs**, **engineering demo**, **drop conda**. The user said Claude must not do this alone: brainstorm, detailed plan, approval.

What exists today (inventory 2026-12-08):
- No `pyproject.toml`, requirements, lock, Dockerfile, CI, pytest config or ruff config. Only the two conda YAMLs.
- Conda is wired into code: every pipeline run calls `conda list --json -n ebus-cloud-env` for the run manifest (`ArgoEBUSCloud/ebus_core/manifest.py:132-160` `capture_env`, `check=True`; env name hardcoded at `ebus_core/runner.py:140-143`; `conda_list.txt` written at `runner.py:275,363,465`). Without conda every run fails, and about 19 tests in `ArgoEBUSCloud/test_mlops_foundation.py` fail.
- Nothing reads the manifest `env` block back (plain dict, no model). Manifest `schema_version` is 1 (`runner.py:151`). Config hashes exclude the env block.
- cartopy 0.25, shapely 2.1, pyproj, gsw, netCDF4, pyarrow ship manylinux wheels with GEOS / PROJ / HDF5 inside: no apt libraries expected beyond `git`.
- cartopy downloads Natural Earth shapefiles at run time; this is compute, not only plots: `calculate_dist_to_coast` needs the 10 m coastline (`ae_utils.py:412`); maps need 50 m land (`fitted_kernel_maps.py:143`). In cartopy 0.25 downloads go to `$XDG_DATA_HOME/cartopy`; `CARTOPY_DATA_DIR` is read only as `pre_existing_data_dir` (`cartopy/__init__.py:19,22`).
- S3 uses the default credential chain (`~/.aws`). Coiled creds in `~/.config/dask/coiled.yaml`. Coiled (`02_ae_cloud_run.py:66-72`) sets no `software=`, so it package-syncs the client's env. Ingest writes `s3://<registry bucket>/<run_id>.parquet` (`02_ae_cloud_run.py:61`); the config's bucket is ignored (`:171-185`).
- Tests: all in `ArgoEBUSCloud/`, default pytest import mode, run from repo root (7 CLI tests call bare `python ArgoEBUSCloud/aebus_cli.py`). `capture_code` runs git with `check=True` (`manifest.py:121`). `test_real_kernel_maps.py:150` loads real 50 m land data (network on a cold cache). Baseline 2026-11-15: 225 passed (+4 rossby_record tests since).
- Docker 29.3.1 (daemon up, Ubuntu 24.04 in WSL), uv 0.10.12 installed. Repo `avik2007/EBUS-Refugia-Heat-Analysis` is public.
- Latest PyPI (2026-12-08): pandas 3.1.2, scikit-learn 1.9.1, numpy 2.5.5, scipy 1.18.1, zarr 3.4.2. Today: pandas 2.3.3, scikit-learn 1.7.2, numpy 2.2.6, scipy 1.15.2, zarr 2.18.3.
- Kernel code unchanged since the 2015 kernel redo (`git diff f2aaad0 HEAD` empty on `kernel_evaluation.py`, `11_ae_kernel_redo.py`, `profile_ohc.py`, `baroclinic_modes.py`). Stage `full` took 3 min for 3 layers; `redo_dir()` is hardcoded (`11_ae_kernel_redo.py:94`), so a rerun overwrites `AEResults/aelogs/kernel_redo_2015/fullfit_d*.csv`.

## Approaches (user picked A, 2026-12-08)

- **A. uv for daily work + one Docker image built from the same `uv.lock` (CHOSEN).** `uv run python X` replaces `conda run -n ebus-cloud-env python X` for daily work. Official registry runs (`aebus_cli analyze` and `ingest`, the latter via Coiled) go through `docker compose run` (user 2026-12-08: "Yes, all in Docker"). The image also serves CI and the portfolio.
- B. Everything inside Docker. Most airtight; slow, wordy daily loop; notebooks need port forwarding.
- C. uv only; Docker built only in CI. Least work; official runs don't use the image, thin demo.

## Decisions

User, 2026-12-08:
1. Approach A; all four goals.
2. Latest versions **except pandas < 3** (pandas 3 changes copy-on-write and string dtype, which would change the parquet written to S3; its own later task). zarr < 3 too (only legacy `01_ae_cloud_ingestion.py` uses it).
3. Numerical check: **Matern gates, Gibbs and Rossby report only** (details in Step 4).
4. Official runs including Coiled ingest go through Docker.
5. Coiled check with a **new 1-month config**, 1-2 workers, asked again right before running.

Claude's calls (correctable):
6. `pyproject.toml` + `uv.lock` + `.python-version` (3.12) at repo root, non-package project (`[tool.uv] package = false`): today's `sys.path` imports and pytest behaviour stay as they are.
7. Manifest `env` block (schema_version 1 -> 2), no subprocess: `env_manager: "uv"`; `python_version`; `uv_lock_sha256` = hash of the lock that built the running env (inside Docker the copy baked into the image, path in env var `EBUS_LOCK_PATH`; outside Docker the repo's `uv.lock`); `repo_lock_matches` (bool, does the repo's `uv.lock` equal that lock; warns on stderr if not); `image` = env var `EBUS_IMAGE` (null outside Docker); `key_packages` from `importlib.metadata` for the unchanged `KEY_PACKAGES`; full `name==version` list in `env_packages.txt` (replaces `conda_list.txt`). Versions now come from the interpreter that ran, fixing the old `conda list -n <name>` vs running-Python mismatch.
8. Notebook packages (jupyterlab, ipykernel, ipywidgets, seaborn, argopy, erddapy) in a `notebooks` dependency group, not in the default install or the image.
9. Ruff: lint-sweep config in `pyproject.toml` (`ruff==0.6.9`, default rules + W605, excludes `.worktrees`, `.git-backup`, `ArgoData`, `AEResults`, `mds_for_export`); CI runs it, blocking. No pre-commit hook.
10. The image holds the environment, not the code: repo bind-mounted at `/app`, so `capture_code` works off `.git` and outputs land in the host's `AEResults/`. Container runs as the host user. Image is local only (no registry push).
11. s3fs / boto pins (`s3fs=2024.6.1`, `aiobotocore=2.13.1`, `boto3/botocore=1.34.131`, commit `cf16038`, reason not recorded) dropped; re-pin only if a test or the Coiled check fails. `gcsfs` dropped (never imported).

## Out of scope / hard stops

- No deletion of `ocean_cloud.yml`, `ocean_env_clean.yml`, any conda env, or the Coiled test parquet without the user's per-item OK.
- No new branch: work on the current `layer_trends_prior_mean` (say if you want a separate one; creating it needs your OK).
- No `git push` without asking (CI in Step 6). No Coiled run without a fresh OK (Step 8).
- skgp itself is not installed here (todo [2466d45]). pandas 3 is not done here.
- Historical files (`.claude/plans/`, `docs/superpowers/`, recentactions, old logs) keep their conda commands as history.

## Success criteria

1. From a clean clone: `uv sync --locked` works; `uv run pytest` from repo root: 0 failures; count = Step 0 baseline + new manifest tests.
2. No code calls conda: `grep -rn '"conda"' ArgoEBUSCloud` empty; the suite passes inside the image, where conda does not exist.
3. `uv run ruff check .` clean (if Step 0 finds existing findings: stop and ask before CI makes it blocking).
4. Step 4 gate passes (Matern rows), Gibbs / Rossby differences reported.
5. Docker: image builds; suite passes inside; `aebus_cli.py validate` works inside; a manifest built inside shows `env_manager: uv`, the lock hash, `repo_lock_matches: true`, `EBUS_IMAGE`; written files owned by the host user.
6. CI green on GitHub (both jobs) after a push the user approves.
7. Live docs and rules carry no `conda run` / `ebus-cloud-env` instruction (historical files excepted).
8. If Step 8 runs: one Coiled ingest from inside the container completes and its manifest shows the uv env.

## Steps

Each step: announce, do, verify, commit (one commit per step), log in `AE_claude_recentactions.md` and update `AE_claude_todo.md` before the next. All new or changed code (including scratch scripts) gets module/function docstrings, inline comments and type hints, checked with `ast` before each commit.

### Task 0. Baselines under conda
- `conda run -n ebus-cloud-env python -m pytest -q` from repo root: record counts.
- `uvx ruff@0.6.9 check --extend-select W605 --extend-exclude .worktrees,.git-backup,ArgoData,AEResults,mds_for_export .`: record findings. Non-zero: stop and ask (fix, per-file ignore, or non-blocking).
- Copy (not move) `AEResults/aelogs/kernel_redo_2015/` to `AEResults/aelogs/kernel_redo_2015_conda_baseline/`.

### Task 1. `pyproject.toml`, `.python-version`, `uv.lock`
- `requires-python = ">=3.12,<3.13"`. Dependencies with floors from code (numpy >= 2.0 for `np.trapezoid`, shapely >= 2.0 for `contains_xy`, pydantic >= 2) and the user's caps: numpy, `pandas>=2.2,<3`, scipy, scikit-learn, xarray, gsw, cartopy, shapely, matplotlib, pydantic, pyyaml, requests, dask[dataframe,distributed], coiled, s3fs, fsspec, pyarrow, aiohttp, joblib, netcdf4, `zarr>=2.18,<3`, bottleneck.
- `[dependency-groups]`: `dev = ["pytest>=8", "ruff==0.6.9"]`, `notebooks = [...]` (decision 8). `[tool.uv] package = false`, `default-groups = ["dev"]`. `[tool.ruff]` per decision 9.
- `.python-version` = `3.12`; `uv lock`; `uv sync` (`.venv/` already gitignored).
- Verify: `uv run python -c` imports every core third-party package and prints versions (scikit-learn >= 1.9.1, numpy >= 2.4.6, pandas 2.x); `uv lock --check` passes.

### Task 2. Manifest without conda (tests first)
- Tests first, `ArgoEBUSCloud/test_mlops_foundation.py`: rewrite `test_capture_env_includes_key_packages_and_python` (:428); add tests for lock hash (temp `uv.lock` vs `hashlib.sha256`), `EBUS_LOCK_PATH` preferred over repo lock, `repo_lock_matches` true/false, `EBUS_IMAGE` set/unset (`monkeypatch.setenv`/`delenv`), `env_packages.txt` lists `numpy==<version>`, `schema_version == 2`. Update the fixture dict (:464) and `build_manifest` keyword calls (:563, :589, :607, :1866). Run: new tests RED.
- `ebus_core/manifest.py`: `capture_env(repo_lock_path: Path, packages_dest: Optional[Path]) -> Dict[str, Any]` per decision 7; module docstring (:9) and `KEY_PACKAGES` comment (:81-82) updated.
- `ebus_core/runner.py`: `build_manifest` param `conda_list_dest` -> `packages_dest`; repo lock = `manifest._find_repo_root(...) / "uv.lock"`; `schema_version` 2; call sites write `env_packages.txt`.
- Verify: tests GREEN; `grep -rn '"conda"' ArgoEBUSCloud` empty.

### Task 3. Full suite + ruff under uv; clean-clone run
- `uv run pytest -q` and `uv run ruff check .` from repo root; compare with Step 0.
- Clone the repo into the scratchpad (no `AEResults/`, like CI) and run `uv sync --locked && uv run pytest -q` there with `XDG_DATA_HOME` set to an empty temp dir, so cartopy's cache is cold as on a CI runner. Report tests needing network or local data; a skip marker is the user's call.
- Python 3.12 / upgrade failures: fix only if small and obvious; else stop and report.

### Task 4. Numerical check on the 2015 kernel redo
- `uv run python ArgoEBUSCloud/11_ae_kernel_redo.py full` (about 3 min; local files only).
- Copy the new `fullfit_d*.csv` to `AEResults/aelogs/kernel_redo_2015_uv_check/`, then restore the conda `fullfit_d*.csv` from the baseline copy, so the folder's cv tables and figures stay consistent with their inputs.
- Documented scratch script compares new vs baseline per layer, window and model. **Gate (Matern rows M1, M2):** same best-BIC model per window among all models; `lml` within 0.5 nats; `p_l_lat_km`, `p_l_lon_km`, `p_time_ls_days`, `p_noise` within 1% relative, except a parameter at its bound (`b_*` column flags it) in both runs. **Report only:** Gibbs and Rossby rows (flat likelihoods; re-run in todo #4), baselines B0 / B1 (should be identical). Fail: stop and report (suspects: scikit-learn 1.9 optimizer path; scipy 1.18 `fmin_l_bfgs_b`).

### Task 5. Docker image + compose
- `Dockerfile`: `python:3.12-slim-bookworm`; `COPY --from=ghcr.io/astral-sh/uv:0.10.12 /uv /uvx /bin/`; apt `git` only; copy `pyproject.toml`, `uv.lock`, `.python-version` to `/opt/ebus_image/`; `uv sync --locked --no-install-project` from there into `/opt/venv` (`UV_PROJECT_ENVIRONMENT`) with the dev group; `ENV PATH=/opt/venv/bin:$PATH MPLBACKEND=Agg EBUS_LOCK_PATH=/opt/ebus_image/uv.lock`; `ARG/ENV EBUS_IMAGE` label (default `ebus-refugia:local`).
- Natural Earth pre-seed at build, cartopy only (no project code in the image): with `XDG_DATA_HOME=/opt/naturalearth`, fetch the 10 m coastline (`cartopy.feature.COASTLINE.with_scale("10m").geometries()`) and 50 m land (`cartopy.io.shapereader.natural_earth(resolution="50m", category="physical", name="land")`); set `ENV CARTOPY_DATA_DIR=/opt/naturalearth/cartopy`. Runtime downloads of other scales (auto-scaled plot features) go to `$HOME/.local/share/cartopy` under `HOME=/tmp`, writable.
- git in the container: `ENV GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=*` so git accepts the bind-mounted repo under any uid (CI runner uid 1001).
- `.dockerignore`: `.git`, `.venv`, `AEResults`, `ArgoData`, `.worktrees`, `.git-backup`, `mds_for_export`, caches (code is bind-mounted, not copied).
- `compose.yaml`: service `ebus`; bind `.:/app`; `working_dir: /app`; `user: "${EBUS_UID:-1000}:${EBUS_GID:-1000}"` (host user is 1000; README explains the override); `HOME=/tmp`; read-only mounts `~/.aws:/creds/aws` and `~/.config/dask:/creds/dask` with `AWS_SHARED_CREDENTIALS_FILE`, `AWS_CONFIG_FILE`, `DASK_CONFIG` pointed at them.
- Verify: `docker compose build`; `docker compose run --rm ebus pytest -q` (counts as Step 3); `docker compose run --rm ebus python ArgoEBUSCloud/aebus_cli.py validate configs/<one config>.yaml`; build one manifest inside with `build_manifest` (no S3, no Coiled) and print its `env` block; `ls -ln` shows uid 1000 on written files.

### Task 6. GitHub Actions CI
- `.github/workflows/ci.yml`, on push and pull_request. Job `test`: checkout, `astral-sh/setup-uv` (uv 0.10.12, cache on), `uv sync --locked`, `uv run ruff check .`, `uv run pytest -q` with `MPLBACKEND=Agg`, cartopy cache dir via `actions/cache`. Job `docker`: build the image, `docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/app -w /app <image> pytest -q`.
- Verify: ASK before pushing `layer_trends_prior_mean`; report the run result and URL; fix and re-push (with OK) on failure.

### Task 7. Docs and rules
- `conda run -n ebus-cloud-env python` -> `uv run python` (daily) or `docker compose run --rm ebus python` (official analyze / ingest runs) in: `CLAUDE.md` (:22; :110 hard-won rule rewritten: "Daily work: `uv run python <script>` from the repo root. Official registry runs (analyze, ingest): `docker compose run --rm ebus python ArgoEBUSCloud/aebus_cli.py ...`."), `README.md` (7 spots incl. the "conda env" manifest claim at :27; add a Setup section: `uv sync`, `docker compose build`, tests, `EBUS_UID`), `configs/README.md` (5), `CONVENTIONS.md` (2), `GEMINI.md` (:26, content only; name stays), `ae_file_structure.txt` (3, plus new files), `startup_guide_argoebus.txt` (1), usage docstrings in about 13 scripts and 6 test files, `ArgoHeatContentDataCollater.py:14-15` (argopy -> `uv sync --group notebooks`).
- `AE_claude_lessons.md` lesson #1: dated "superseded by uv" note; history kept.
- Ask first: `docs/index.html:318` (public page claims manifests capture the "conda environment"); adding `uv run python` / `docker compose run` entries to `.claude/settings.local.json` (user's settings).
- Verify: `grep -rn -E 'conda run|ebus-cloud-env'` over live docs and code: only historical files.

### Task 8. Coiled check from the container (fresh OK required; costs money)
- New config `configs/california/` copied from an existing California ingest config, one month of 2015, `n_workers: 1-2`, giving a run_id that matches no existing S3 object (checked with a read-only `s3 ls` first). `aebus_cli validate` it.
- After the OK: `docker compose run --rm ebus python ArgoEBUSCloud/aebus_cli.py ingest <config>`. Confirms package sync from the image's `/opt/venv` (Python 3.12), that workers import `ebus_core` (the pre-warm at `02_ae_cloud_run.py:129` fails fast if not), and that the manifest records the uv env. Report Coiled's cost. The new parquet stays until the user OKs deletion.

### Task 9. Wrap-up
- Log, todo, lessons; update project memory files that mention `ebus-cloud-env`.
- Ask one at a time: delete `ArgoEBUSCloud/ocean_cloud.yml`? delete `ocean_env_clean.yml`? remove the `ebus-cloud-env` conda env? delete the Coiled test parquet?
- Next todo item: three possible pipeline issues [b3f6d21].

## Risks

1. scikit-learn 1.7 -> 1.9 breaks the custom `GibbsKernel` / custom optimizer (`argoebus_gp_physics.py:62,354,1665`): caught by tests; Gibbs is report-only in Step 4.
2. Matern drift past the gate: stop, report, bisect by pinning scipy / scikit-learn back one at a time.
3. Coiled package sync from a container venv, and `ebus_core` delivery, unverified until Step 8.
4. Cold-cache network use in CI (`test_real_kernel_maps.py:150`), found in Step 3.
5. Antigravity reads `GEMINI.md`; updated in Step 7.

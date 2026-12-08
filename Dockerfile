# Environment image for ArgoEBUSAnalysis: official registry runs (analyze, ingest), CI, portfolio.
#
# WHY: one uv.lock defines the env for daily work (`uv run`) and for this image, so official runs
# use exactly the locked packages. The image holds the Python environment only; the repo is
# bind-mounted at /app at run time, so code, .git (for the manifest's git SHA) and AEResults/
# come from the host. Plan: .claude/plans/make-a-plan-for-linear-fiddle-of-b92f50d9-bf2d-4269-b2eb-44af2d62bae2.md
#
# USAGE (repo root): docker compose build
#                    docker compose run --rm ebus pytest -q
#                    docker compose run --rm ebus python ArgoEBUSCloud/aebus_cli.py analyze <config.yaml>
# Rebuild after any change to pyproject.toml / uv.lock (run manifests flag a stale image:
# env.repo_lock_matches = false).

FROM python:3.12-slim-bookworm

# uv, same version as local development.
COPY --from=ghcr.io/astral-sh/uv:0.10.12 /uv /uvx /bin/

# git: capture_code() records git SHA, branch and dirty flag in every run manifest.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Build the env into /opt/venv from the image's own copy of the lock. Use the image's Python
# (no uv-managed download); precompile bytecode so a non-root runtime user never writes there.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /opt/ebus_image
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-install-project

# EBUS_LOCK_PATH: the lock that built this env, hashed into every run manifest (capture_env).
# HOME=/tmp: writable home for any runtime user (matplotlib config, extra cartopy downloads).
ENV PATH=/opt/venv/bin:$PATH \
    MPLBACKEND=Agg \
    EBUS_LOCK_PATH=/opt/ebus_image/uv.lock \
    HOME=/tmp

# Pre-seed the Natural Earth files the pipeline computes with: 10 m coastline for
# calculate_dist_to_coast (a GP input, ae_utils.py) and 50 m land for map masks
# (fitted_kernel_maps.py). cartopy 0.26 downloads into $XDG_DATA_HOME/cartopy and reads
# CARTOPY_DATA_DIR as a pre-existing copy with the same layout. Other scales used by plots
# still download at run time into $HOME/.local/share/cartopy.
RUN XDG_DATA_HOME=/opt/naturalearth python -c "\
import cartopy.feature as cf, cartopy.io.shapereader as sr; \
list(cf.COASTLINE.with_scale('10m').geometries()); \
sr.natural_earth(resolution='50m', category='physical', name='land')" \
    && chmod -R a+rX /opt/naturalearth
ENV CARTOPY_DATA_DIR=/opt/naturalearth/cartopy

# Let git read the bind-mounted repo whatever uid runs the container (GitHub runners use 1001),
# without writing a gitconfig.
ENV GIT_CONFIG_COUNT=1 \
    GIT_CONFIG_KEY_0=safe.directory \
    GIT_CONFIG_VALUE_0=*

# Image label recorded in run manifests (env.image).
ARG EBUS_IMAGE=ebus-refugia:local
ENV EBUS_IMAGE=${EBUS_IMAGE}

WORKDIR /app
CMD ["python", "--version"]

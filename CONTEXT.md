# Session Context (2026-12-08)

## Current Task
Docker + uv migration [01ff63f] DONE on branch `layer_trends_prior_mean`; open branch decisions in todo [c55b151].

## Key Decisions
- Env = `pyproject.toml` + `uv.lock` (Python 3.12): daily `uv run python`, official runs `docker compose run --rm ebus python ArgoEBUSCloud/aebus_cli.py ...`.
- Checks passed: CI run 48190091514 green; Coiled 1-month ingest from the image matched the conda run exactly; Matern identical, Gibbs moves (report-only).
- User kept the old conda YAMLs, the `ebus-cloud-env` env and the Coiled test parquet.

## Next Steps
- Ask the user about [c55b151]: push 3 log commits, merge/PR timing, optional fresh reviewer.
- Remind the user about their evaluation audit [e98c09c] at session start.
- Next work item: three possible pipeline issues [b3f6d21]; confirm the user still checks the code.

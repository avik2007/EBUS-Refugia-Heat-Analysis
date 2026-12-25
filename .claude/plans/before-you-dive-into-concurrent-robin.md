# [e4b07a2] Repo-wide lint fixes (ruff default rules + W605) with full docs on touched functions

**Status:** DONE 2026-10-12. All 7 steps committed on top of tag `pre-lint-2026-10-12`; ruff 259 -> 0; pytest 142 passed. Log: `argo_claude_actions/AE_claude_recentactions.md` [e4b07a2].
**Branch:** stay on `feat/rossby_deform_radius_gp` (no new branch: hard stop).
**Rollback point:** checkpoint commit + local tag `pre-lint-2026-10-12` (Step 0).

## Context

User asked "fix lint issues". The repo has no linter config, no CI, and no linter in `ebus-cloud-env`.
Lint source of truth for this task: `uvx ruff@0.6.9 check` with default rules (E4, E7, E9, F) plus W605, CLI flags only.
Adding a committed ruff config is **deferred to the Docker + uv migration** (user decision 2026-10-12).

Shared exclude flag used everywhere below (`$EXCL`):
`--exclude .worktrees,.git-backup,ArgoData,AEResults` (`.worktrees/` is a gitignored stale dir and is not linted).

Baseline (2026-10-12, HEAD 1b3ab1d): **250 hits in 30 files** + 9 W605.
F401 83, F541 63, E402 31, F811 24, E701 16, F821 15, SyntaxError 12 (notebooks), E703 3, F841 3.
Every lint target file is clean in git at HEAD. The only dirty files are docs from last session.

Some hits are **real runtime bugs** (F821 `NameError` when the line runs):
- `ebus_core/argoebus_gp_physics.py:807,873,953`: `ConvergenceWarning` never imported (`validate_moving_window`).
- `ebus_core/argoebus_gp_physics.py:1885` and `ebus_core/argoebus_plotting.py:118`: `raiseKeyError(` (missing space).
- `ebus_core/argoebus_plotting.py:270`: `stats` never imported (`plot_physics_history`).
- `03_ae_inspect_data.py:128`: `run_id` undefined; `config['run_id']` is used 6 lines up.
- `ArgoGPR.py:423,489,569,1300,1448`: same 5 bugs (legacy root copy, imported by notebooks 4 and 5).
- `4.TestDataLoadAndValidationMethods.ipynb` cells 8-10: `df_argo_{january,february}_shallow` defs are commented out in cell 4.

## User decisions (2026-10-12)

| Topic | Decision |
|---|---|
| Scope | D: everything (all 250 hits, incl. notebooks, legacy root files) |
| W605 | Include (9 hits), separate commit |
| Checkpoint | Commit 8 dirty tracked docs + this plan, local tag; untracked skills/ae_plans/other plans untouched; nothing pushed |
| Docs rule | Full docstring + type hints on **all** touched functions lacking them (19 after W605) |
| nb4 F821 | ~~Uncomment cell-4 defs~~ (cell 3 month split is also commented out; Claude misread) -> repoint cells 8-10 to `df_argo_shallow` (user, 2026-10-12) |
| Ruff config | Not now; fold into Docker + uv |

## Steps (one commit per step = one revert point)

Each step: announce, execute, verify, append to `AE_claude_recentactions.md`, update todo [e4b07a2], commit (log files go in the same commit).

### Step 0: checkpoint (requested before anything else)
1. Add todo entry `[e4b07a2]` to top of `argo_claude_actions/AE_claude_todo.md` (pointer to this plan).
2. `git add` the 8 modified tracked docs + this plan file. Commit `chore: checkpoint before repo-wide lint fixes [e4b07a2]`.
3. `git tag pre-lint-2026-10-12`.
4. Baseline (read-only, results recorded in recentactions): full ruff output saved to scratchpad `ruff_baseline.txt`;
   `conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud -q` **from repo root** (CLI tests use root-relative paths; from `ArgoEBUSCloud/` 7 CLI tests fail spuriously).

### Step 1: F821 real bugs (commit `fix: undefined names (F821) in ebus_core, 03 script, ArgoGPR, nb4`)
- `argoebus_gp_physics.py`: add `from sklearn.exceptions import ConvergenceWarning` beside `import warnings` (line 29).
- `argoebus_gp_physics.py:1885`, `argoebus_plotting.py:118`, `ArgoGPR.py:1300`: `raiseKeyError(` -> `raise KeyError(`.
- `argoebus_plotting.py`, `ArgoGPR.py`: add `import scipy.stats as stats` (same alias as gp_physics:18).
- `ArgoGPR.py`: add `ConvergenceWarning` import.
- `03_ae_inspect_data.py:128`: `run_id=run_id` -> `run_id=config['run_id']`.
- nb4 cells 8, 9, 10: `df_argo_{january,february}_shallow` -> `df_argo_shallow` (source only; saved NameError output in cell 8 left as is).
- Verify: `ruff --select F821` 0 hits. Import smoke: `g.ConvergenceWarning` and `plotting.stats.norm` resolve.

### Step 2: notebook syntax errors (commit `fix: notebook syntax errors in nb1 cell 12, nb2 cell 13`)
- `1.PullArgoData_test.ipynb` cell 12: whole cell has a 3-space prefix and a 4-space comment. Dedent to column 0; loop body 4 spaces.
- `2.SparsityAudit.ipynb` cell 13 line 61: delete the stray trailing `"` in `plt.title(...)`. The leftover F541 `f` prefix goes in Step 3/4.
  The SyntaxErrors in cells 14-15 cascade from this line and should disappear.
- Verify: ruff reports 0 SyntaxError. `json.load` OK on both notebooks.

### Step 3: safe autofix on .py (commit `style: ruff autofix F401/F541/F811 in .py files`)
- `uvx ruff@0.6.9 check --fix $EXCL --exclude *.ipynb .`
- Review the diff by hand for side-effect imports: `01_ae_cloud_ingestion.py` (`dask.dataframe as dd`, `gsw`), `ArgoHeatContentDataCollater.py` (`argopy`).
  `runner.py:22 ManifestCollisionError`: checked, not re-exported (cli and tests import it from `manifest`).
- Verify: py_compile on all changed files, import smoke, pytest matches baseline.

### Step 4: safe autofix on notebooks (commit `style: ruff autofix F401/F541 in notebooks`)
- `uvx ruff@0.6.9 check --fix` on the 5 `.ipynb`.
- Verify: `git diff` touches only `source` lines (no output/metadata churn), and `json.load` works on each notebook.

### Step 5: manual E402 / E701 / E703 / F841 (commit `style: manual lint fixes E402/E701/E703/F841`)
- **E402**: per-line `# noqa: E402`, following the precedent at `aebus_cli.py:27`.
  Sites: `argoebus_gp_physics.py:2266-2268` (pilot-section imports), `test_mlops_foundation.py` (phase-section imports, about 28 minus Step 3 removals), nb1 (2), nb2 (10).
- **E701**: split `if cond: stmt` onto two lines in `argoebus_gp_physics.py` (586, 587, 636, 847, 883, 975, 1172), the same 7 lines in `ArgoGPR.py`, `ArgoHeatContentDataCollater.py:86`, and nb1 cell 14.
- **E703**: drop the mid-cell `;` (nb1 cell 3, nb2 cells 13/15). These are mid-cell, so Jupyter display does not change.
- **F841**: delete the dead assignments `n_bins = ...` (`08_ae_diagnose_density.py:30`) and `phys_scale_y = ...` (`argoebus_gp_physics.py:785`, `ArgoGPR.py:401`). Their right-hand sides have no side effects.
- Verify: ruff default rules give "All checks passed!". Pytest matches baseline.

### Step 6: W605 (commit `style: raw strings for invalid escape sequences (W605)`)
- `uvx ruff@0.6.9 check --fix --select W605 $EXCL .`. Sites: `argoebus_gp_physics.py:1978`, `argoebus_plotting.py:184`, `ArgoGPR.py:1366`, `vertical_delta_analysis.py:256,294,296`, nb3 cells 21/22.
- Check each changed string for other escapes (`\n`) that an `r` prefix would alter.
- Verify: `python -W error::SyntaxWarning -m py_compile` on the changed .py files passes.

### Step 7: docs + type hints (commit `docs: docstrings and type hints for lint-touched functions`)
Per CLAUDE.md style: the header docstring covers what, why, each input's physical meaning with units, and the output. Every parameter and the return get type hints.
Types are inferred by reading each body and its callers (`code-review-graph` callers_of). Anything unverifiable gets a broad type and a docstring note, and is reported to the user.
Inline comments go only on lines changed in this task. **Not** a full re-comment of legacy bodies (flag at approval if you want more).
Functions (19):
- `ArgoEBUSCloud/`: `00_ae_cloud_ledger.list_s3_datasets`, `02_ae_cloud_run.run_cloud_pipeline`, `03_ae_inspect_data.run_diagnostic_inspection`,
  `04_ae_testmatern_and_3dwindow.run_matern_comparison`, `05_ae_rmsre_optimization.run_rmsre_optimization`, `05_ae_update_tomatern0.5.run_diagnostic_inspection`,
  `08_ae_diagnose_density.diagnose_density`, `09b_ae_analyze_float_census.print_domain_recommendation`,
  `test_mlops_foundation.test_run_analysis_dispatches_to_existing_function`.
- Root: `ArgoGPR.{generalized_cross_validation, validate_moving_window, produce_kriging_map, analyze_rolling_correlations, plot_kriging_snapshot, plot_physics_history}`,
  `ArgoHeatContentDataCollater.{make_timeseries, load_argo_data_advanced}`, `compare_kernels.compare_layers`, `vertical_delta_analysis.generate_vertical_delta_plots`.
**Module docstrings** (CLAUDE.md requires one, with STATUS/USAGE, on modified files). Missing in 7 files:
`08_ae_diagnose_density.py`, `ebus_core/argoebus_gp_physics.py`, `ebus_core/argoebus_plotting.py`, `ebus_core/argoebus_thermodynamics.py`, `ArgoGPR.py`, `ArgoHeatContentDataCollater.py`, `compare_kernels.py`.
STATUS/USAGE is taken from grep of callers (e.g. `ArgoGPR.py`: legacy, superseded by `ebus_core/argoebus_gp_physics.py`, imported only by notebooks 4/5).
Pipeline signature contract `(region, lat_step, lon_step, time_step, depth_range)` must not change: hints only, no param renames or defaults changed.
- Verify: rerun the AST audit, which must show 0 touched functions missing doc/hints and 0 touched modules missing a docstring. Run py_compile, pytest (incl. the signature-drift test `test_pipeline_entrypoints_share_first_five_param_contract`), and ruff clean.

## Final verification (end-to-end)
1. `uvx ruff@0.6.9 check $EXCL --extend-select W605 .` -> `All checks passed!`
2. `conda run -n ebus-cloud-env python -m py_compile` on every changed .py file.
3. Import smoke (from `ArgoEBUSCloud/`): `ebus_core.argoebus_gp_physics`, `argoebus_plotting`, `argoebus_thermodynamics`, `runner`; and from the root, `ArgoGPR`.
4. `pytest ArgoEBUSCloud -q` from repo root: 142 passed (Step 0.4 baseline).
5. Notebooks: `json.load` OK; `git diff` shows only `source` changes.
6. `git log --oneline pre-lint-2026-10-12..HEAD` shows 7 commits (Steps 1-7).

## Rollback
- One step: `git revert <sha>` (commits are independent except Step 7, which sits on top of 1-6).
- Everything: `git reset --hard pre-lint-2026-10-12`. This is destructive and runs only with explicit user OK.

## Out of scope
Ruff config / pre-commit / CI (Docker + uv item). `.worktrees/`. Any logic change beyond the F821 fixes. No push.

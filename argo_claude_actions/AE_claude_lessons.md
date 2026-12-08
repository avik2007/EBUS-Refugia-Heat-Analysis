# Claude Lessons Learned — ArgoEBUSAnalysis

This file records mistakes made during this project and the rules derived from them.

---

## Format

Each entry follows this structure:
- **Mistake**: What went wrong
- **Rule**: The corrective behavior going forward
- **Why**: The reason this matters for this project

---

## Lessons

### 1. Always activate ebus-cloud-env before running code

- **Mistake**: Attempted to run project scripts with the base conda environment active, which lacks required packages (pandas, sklearn, etc.), causing `ModuleNotFoundError`.
- **Rule**: Before running ANY project code, use `conda run -n ebus-cloud-env python <script>` or confirm the environment is already activated. Never assume the base environment has the required packages.
- **Why**: The base conda environment is bare. All scientific dependencies (pandas, scikit-learn, xarray, gsw, etc.) are pinned inside `ebus-cloud-env`.
- **Superseded 2026-12-08 (Docker + uv migration, todo [01ff63f])**: the env is now `pyproject.toml` + `uv.lock` (Python 3.12). Same lesson, new command: run project code with `uv run python <script>` from the repo root, and official registry runs with `docker compose run --rm ebus python ArgoEBUSCloud/aebus_cli.py ...`. Bare `python3` (system 3.13) still lacks the packages. History above kept as written.

### 2. AEResults lives at ArgoEBUSAnalysis/AEResults/, not inside ArgoEBUSCloud/

- **Mistake**: Scripts and the new `03b_ae_plot_physics.py` initially pointed at `ArgoEBUSCloud/AEResults/` because `base_dir` was the script's own directory with no parent traversal.
- **Rule**: `AEResults/` is a sibling of `ArgoEBUSCloud/`, one level up at `ArgoEBUSAnalysis/AEResults/`. Any path construction must include `".."` to escape `ArgoEBUSCloud/`. The canonical pattern is `os.path.join(base_dir, "..", "AEResults", ...)`.
- **Why**: The file structure (`ae_file_structure.txt`) defines `AEResults/` at the `ArgoEBUSAnalysis/` level. Putting outputs inside `ArgoEBUSCloud/` mixes code and data, breaks the intended layout, and can cause silent writes to the wrong location.

### 3. Pipeline diagnostic tools must share a common function signature

- **Mistake**: `03_ae_plot_float_paths.py` was built as a standalone script with module-level constants (`REGION`, `START_DATE`, etc.) and a `main()` function. To run it for a different region or depth, the user had to edit constants inside the file — making it impossible to call alongside `run_diagnostic_inspection()` in a parent script.
- **Rule**: Every pipeline tool (diagnostic plots, float trajectories, physics history, etc.) must be a proper importable function whose signature matches the other pipeline tools it will be used alongside. At minimum that means `(region, lat_step, lon_step, time_step, depth_range)` for any analysis function. Module-level constants are a red flag. The `if __name__ == "__main__"` block is fine for standalone use, but the real interface is the function.
- **Why**: The goal is to run California and Humboldt (or Skin and Source layers) in the same script by calling the functions serially with different arguments — not by editing internal parameters and running the same script multiple times.

### 4. GPRBlock does not have spatial_ls_upper_bound — kwargs drift between config schema and script signature

- **Mistake**: Plan's `run_analysis` dispatch_kwargs included `spatial_ls_upper_bound: cfg.gpr.spatial_ls_upper_bound`. That field was removed from GPRBlock in §A.2 (replaced by split `lat_ls_bounds` / `lon_ls_bounds`), so accessing it raises `AttributeError` at runtime.
- **Rule**: Before writing dispatch_kwargs that reference config fields, grep the actual model definition (`config_schema.py`) to confirm the field exists. Do not trust plan code verbatim — the schema evolves independently.
- **Why**: The plan was written before §A.2 split-anisotropy amendment. Schema and plan drifted. The runner shim passes ALL config fields to the shim (which filters for production), but the config fields must exist first.

### 5. REMINDER: Use statistical tests to gauge progress

- **Mistake**: Risk of comparing kernel/pipeline variants (e.g. Gibbs vs Matern 5/2 RMSRE) by eyeballing summary-table deltas (median/max RMSRE) without a significance test — rolling windows overlap (`step_size_days` < `window_size_days`), so per-window RMSRE values are autocorrelated, and a naive paired t-test/Wilcoxon would overstate confidence anyway.
- **Rule**: Before claiming a variant "improved" or "regressed" results, run a proper paired significance test on matched `window_center` rows — Diebold-Mariano test with HAC (Newey-West) variance correction on the RMSRE differential, not a raw comparison of summary statistics.
- **Why**: User reminder (2026-07-07), prompted by prep for a statistical-significance question during an interview. Applies to any future kernel/parameter comparison, not just Gibbs vs Matern.

### 6. GibbsKernel's time_ls was defined in days but consumed against a normalized time column

- **Mistake**: `GibbsKernel.__call__` (`argoebus_gp_physics.py`) divided `dt` — the pairwise time difference from `X`'s time column — directly by `self._time_ls`. `time_ls_init_days`/`time_ls_bounds_days` are documented, recorded (audit CSV `time_ls_days`), and reported as physical days, but `X`'s time column is window-normalized to `[-1, +1]` (`time_scaled = (t - window_center) / half_window` in `analyze_rolling_correlations`). No conversion between the two ever happened. The Matérn path does this conversion correctly (`ls_time_scaled = scale_time_bin_days / half_window`) — comparing the two paths (Phase 2 pattern analysis) is what surfaced the missing line. Net effect: the Gibbs temporal kernel barely decayed regardless of the fitted `time_ls` value (verified empirically: LML sensitivity to `time_ls` was ~12x weaker than the correctly-scaled Matérn equivalent over the same sweep). This directly undermined the "temporal persistence increases with depth" claim from session 17 (44d→54d→58d) — those numbers were real optimizer outputs, but the kernel's actual decay behavior barely reflected them.
- **Rule**: When a kernel/model hyperparameter has physical units (days, km) but operates on a normalized/scaled feature column, grep every reference to that hyperparameter across the file and verify the conversion between the two unit systems actually exists in the code that consumes it — don't assume it does because the units are named correctly in the docstring and constructor. Cross-check against a working sibling implementation (here, the Matérn time-dimension scaling) as a concrete pattern to diff against.
- **Why**: User caught this during a request for a LinkedIn illustration plot, after independently tracing `GibbsKernel.__call__` line by line while reconstructing the real fitted kernel (not the RBF-proxy `plot_kriging_snapshot` uses). Fixed in `GibbsKernel` (added `window_size_days` constructor param, converts `dt` to days before dividing by `time_ls`; see `test_gibbs_kernel_time_ls_converts_normalized_dt_to_days`). Re-running the fix surfaced a second, separate finding: `time_ls` is not identifiable within a 45-day window regardless of bound (tested up to 200d, all layers still mostly peg at the ceiling) — a window-design limitation, not a units bug. Report `time_ls_days` as a floor ("≥200d, unresolvable within this window") for all three californiav3 Gibbs layers until window design is revisited; the depth-trend claim from session 17 no longer holds and should not be reused.

### 7. Presented a stale todo item as pending work without checking git/tests

- **Mistake** (2026-09-18): asked to show the top of the todo list, I repeated `[ACTIVE #-2]` ("add GibbsKernel unit tests first") as the next thing to do. The tests already existed (13 `test_gibbs_kernel_*` in `test_mlops_foundation.py:1381-1563`; thermodynamics suite and others landed in commit 9a40339). The todo entry was written 2026-08-30 and never reconciled. User: "DIDN'T WE ALREADY DO THE GIBBS KERNEL TESTS? Check git diff if you need."
- **Related slip:** in the same session I said `AE_gemini_todo.md` still asserted the d_0 values as proven, without reading that line; the d_0 bullet had already been retracted there on 2026-09-17.
- **Rule**: before presenting a todo item as pending or recommending it as next, check `git log` and grep the tests/code for evidence it is already done, and read any doc line before characterising what it says. Cite the evidence (test names + line numbers, commit hash). Todo entries older than the last few commits are suspect by default.
- **Why**: a todo list is a snapshot; git and the test files are the truth. Re-proposing done work wastes the user's attention and erodes trust in the list.

### 8. Copied a claim from a spec into a comparison table without checking the code; batched progress logging

- **Mistake** (2026-09-19): my Kuusela-vs-ours table said we use the "RG mean"; that came from the April spec.
  The code never loads it (`climatology_source` is only a label; the GPR sees `StandardScaler`-ed `ohc_per_m`). User
  corrected me. Same session: I was updating todo/recentactions in batches instead of after each step.
- **Rule**: verify any statement about what our pipeline does against the code (grep) before putting it in a table or
  plan; specs describe intent, code is truth. Log to `AE_claude_recentactions.md` (and todo) after EACH step, not at the end.
- **Why**: specs are stale; per-step logs are the only handoff that survives `/clear` or a crash.

### 9. Shipped code with thin docstrings and NO type hints; treated scratch scripts as exempt

- **Mistake** (2026-09-20): wrote `rossby_2015_plots.py` and `pull_2015_adjusted.py` with minimal comments and no type hints, and left the
  pilot code (`_build_local_kernel`, `fit_shared_local_gp`, `local_box_cv`, `run_local_window_pilot.py`, the pilot tests) without hints or
  usage/status notes. The comment rule ("verbose comments for any code you write or modify") already existed; I read it as not applying to
  quick exploration scripts, and no file required type hints at all. User had to complain twice.
- **Rule**: docs + type hints are mandatory on ALL code I write or modify, scratch scripts and tests included: module docstring (why, STATUS/USAGE,
  method, caveats), a header docstring on every function (what, why, inputs with units, output), inline comments on non-obvious steps, and type
  hints on every signature. Before saying any code is done, check every function for a docstring and every signature for hints.
- **Why**: exploratory code is exactly the code a human reads cold later and cannot tell how much it was used or trusted. The done-check
  has to be an explicit step, because the existing rule alone did not stop me.

### 10. Checked whether a name was defined with a text search; it matched commented-out code

- **Mistake** (2026-10-12, [e4b07a2]): while planning the nb4 F821 fix, I checked whether `df_argo_january`/`february` were defined with a
  substring test (`"x =" in source`) on cell source. It matched a commented-out line in cell 3. I told the user the month split was active and
  offered "Uncomment cell-4 defs"; the user picked it on that false premise. I caught it during execution and the user re-decided (repoint to
  `df_argo_shallow`). **Related slip**, same session: I wrote "has tests" into the `compare_kernels.py` module docstring before checking (it has
  none); caught before commit.
- **Rule**: before claiming a name is defined, used, or live, parse the code: `ast.parse` per file or cell (comments and dead strings drop out),
  or ruff F821/F841. Grep alone only with comment lines filtered (`grep -v '^\s*#'`), then confirm with `ast`. Verify every fact behind an
  AskUserQuestion option before offering it. Docstring claims (has tests, callers, run counts) need evidence first: grep the tests dir or the
  graph's `tests_for` query.
- **Why**: the user decides from what I report, so a wrong premise means a wrong decision. Text search cannot tell live code from comments.

### 11. Defaulted to clipping negative N^2 to zero, discarding physical information

- **Mistake** (2026-10-26, [98b22bd]): the c1 plan clipped negative N^2 to 0 as a "default unless you change it", for numerical convenience.
  The user objected: negative N^2 is regional information, likely more common nearshore in the CCS. The clip was not even needed: the
  generalized eigen solve accepts indefinite N^2 (checked numerically the same day).
- **Rule**: never clip, drop, or fill an anomalous physical value (negative N^2, inversions, outliers) as a silent default. Keep the raw value
  in the computation when the math allows, check whether it does before proposing a workaround, and record per-profile diagnostics so the
  pattern can be mapped. If a clip is truly needed, present it as a tradeoff for the user to decide, with what it throws away.
- **Why**: anomalies are often the signal (upwelling, fronts, convection, or sensor faults worth finding). A convenience default hides them
  before anyone looks.

---

### 12. Said a science premise had no source after a narrow grep that skipped the chat archive

- **Mistake** (2026-11-02, [8f38092]): told the user the weakened-SST-anomaly premise had "no source" in project docs. The search was one regex (`SST anomal|jeevanjee|two-box`)
  over a few dirs. It skipped `AE_LLM_Research/`, which holds the exported Gemini chats where the project's science framing started. The user had to ask. The trail was there:
  `Gemini-Ocean Refugia Project Continuation.txt:1602`.
- **Rule**: before saying the project has no source for a science claim, search `AE_LLM_Research/` and `argo_gemini_actions/` with several phrasings (e.g. "less cold", "cooling", "masking"), and
  state exactly what was searched. Chat text is a trail, not a citation: Gemini's replies are uncited reasoning, so never cite them as evidence.
- **Why**: a false "no source" sends the user hunting for something already on disk, and hides earlier framing (here, pump vs reservoir) that improves the story.

---

### 13. Asked the user questions using bare task codes

- **Mistake** (2026-11-03, [e2b58f4]): asked the user to approve "[a41d7c6] doc edits" and leaned on hex codes throughout a todo summary, without saying what the work was. The user had to ask what the code meant.
- **Rule**: in anything the user reads, say what the task is in plain words first. A code may follow in parentheses, never alone. Codes belong in the todo and log files.
- **Why**: codes are unique identifiers for files, and the user does not memorize them. A question built on one cannot be answered without looking it up.

---

### 14. Questioned whether kernels matter for the trend; mixed degrees and km; named a figure without its file

- **Mistake** (2026-11-14, [a78a109]): asked the user "should we keep spending effort on kernels at all" when no artifact tested the warming trend. Kernels ARE the trend method: kernel -> continuous OHC maps per layer -> layer warming -> compare trends. Same day: Matern anisotropy in degrees beside Gibbs in km, and I referred to "the Source figure" without giving its file path. User furious on all three.
- **Rule**: (1) never frame kernel work as optional to the trend; tie every kernel result to the OHC maps it feeds. (2) All distances and length scales in km, never degrees, in code, plots, CSVs, messages. (3) Name every artifact by its full path the first time it is mentioned.
- **Why**: the project mission chains kernel -> map -> trend; questioning a link shows I lost the mission. Mixed units made a Matern-vs-Gibbs comparison invalid. A vague figure name leaves the user unable to check my claim.

---

_Update this file immediately after any user correction._

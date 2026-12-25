# Claude Recent Actions — ArgoEBUSAnalysis

---

## 2026-12-25 — [4e81fa6] Pre-merge fixes (plan approved by the user 2026-12-25: scripts, page and pull-request picks as recommended)
- Audit work [7d2b94e] committed and pushed first as `50f5f45`.
- Tests first: 5 new tests in `test_mlops_foundation.py`; 4 RED before the fix (script 06's was not run before it, it would have read S3), all GREEN after.
- Script 05 saves audit CSV, CV pickle and physics plots BEFORE the snapshots; `rbf` runs skip snapshots. Scripts 03 and 04: snapshot step removed. Script 06: stops with a message naming script 05, old code kept.
- `docs/index.html`: anisotropy card and "Vertical Anisotropy Fingerprint" section removed, pipeline line reworded, sentence added on raw profiles / 1000 d vs bins / 45 d.
- `profile_ohc.py`: in-situ vs conservative temperature note (comments only). Kernel redo results: Holm over 27 rows per scheme, caution on block results. README: 246 tests, 114 in the MLOps file.
- Evidence: 246 passed, ruff clean, `aebus_cli.py validate` OK on the rbf config, page tags balanced. No S3 run; page not viewed in a browser.
- The user's four-people names question is still open; nothing changed there.

---

## 2026-12-25 — [5c08e3d] Committed the leftover plans and research reports; branch pushed
- User 2026-12-25: "let's commit what hasn't been committed. I'll take your recommendation." Taken as: push the 4 waiting commits, fresh review before any merge to main, reading for the surface-to-deep idea, and a detailed plan for three audit measurements (block folds vs floats, sigma factors, 20 restarts on all 34 windows).
- Committed: `ae_plans/` (4 files), `.claude/plans/codex-export-plan.md`, the Docker + uv plan. Read in full first; no secrets or emails.
- Held back because the repo is PUBLIC, waiting on the user: `docs/presentations/AlbionGroupPresentation/` (third-party figures, rights unchecked), `mds_for_export/` (personal global config), `.claude/skills/` extras, `.claude/plans/spatial-window-gp-pilot.local.md` (marked untracked in its own text).
- User is considering a new branch for OISST and maybe other data sources ([57290d5]); not created, name and base not decided.

---

## 2026-12-25 — [7d2b94e] Evaluation audit measurements (plan approved by the user 2026-12-25)
- Step 1 DONE: `ArgoEBUSCloud/test_evaluation_audit.py` (6 tests) RED on import, then GREEN after adding `shared_float_fraction`, `drop_test_floats`, `predict_fold` to `ebus_core/kernel_evaluation.py` and the driver `ArgoEBUSCloud/13_ae_evaluation_audit.py`. With `test_kernel_evaluation.py`: 33 passed; ruff clean.
- Step 2 DONE (blocks): 32-33% of held-out casts have their float in training; removing those floats raises the median Matern RMSE 26 / 14 / 20% (Skin / Source / Background, November folds). The plan's gate first FAILED: scikit-learn 1.9.1 orders equal-sized GroupKFold groups differently from 1.7.2. Folds rebuilt in the conda env repeat all 510 stored scores to 3e-6 (scratch scripts, not kept).
- Step 3 DONE (sigma): multipliers 1.271 / 1.287 / 1.166 repeat November's; whole-float RMSE repeats to 3e-8; independent cross-checks range 1.16-1.36 / 1.21-1.29 / 1.04-1.25.
- Step 4 DONE (starts): Matern 0/102 windows gain; Gibbs 7/102 gain > 1 nat (up to 19.8) and 5/102 end > 1 nat below the November fit.
- Step 5: full suite 241 passed, ruff clean (before the final wording edit of the driver's gate message). Results: `argo_claude_actions/2026-12-25_evaluation_audit_results.md`. Nothing committed.
- Pre-merge fix plan [4e81fa6] drafted, then approved by the user the same day (names question still open): `.claude/plans/pre-merge-fixes-plan.md`.

---

## 2026-12-25 — [57290d5] Surface-to-deep sources checked; [7d2b94e] audit measurement plan drafted
- Reading notes appended to the discussion doc ("Verified 2026-12-25"). Corrected Claude's earlier claim that satellite inputs contain no Argo: OISST v2.1 ingests Argo above 5 m from January 2016 (Huang et al. 2021, read in the PDF). ARMOR3D paper read for skill numbers (50-30% of the temperature signal at depth from sea level + SST).
- Read-only checks on the 2015 redo: Matern noise on its 1e-5 lower bound in 17/34 Source and 8/34 Background windows; time scale on the 1000 d cap in 12/34 Background and 3/34 Skin; `multistart_d*.csv` holds Gibbs and Rossby only, no Matern.
- Fresh read-only review of the branch vs main (subagent): not ready to merge as is; findings in todo [c55b151] item 2. Claude re-checked (a)-(d) against code and CSVs. CI green on `3e93544`.
- Audit plan written, not approved: `.claude/plans/evaluation-audit-measurements-plan.md`.

---

## 2026-12-10 — [57290d5] New direction: estimate the deep from near-surface data; saved as a discussion topic (no code)
- User 2026-12-10: Argo alone "is proving difficult"; loop in other public data like ECCO does (SCCOOS gliders, coastal buoys, OISST, "anything public"). Plan in the user's words: train on Argo, inputs from satellites, gliders and other near-surface data, "estimate the deep from what happens near the surface, and use the available argo to supplement and correct. Still GPR potentially." Order set by the user: evaluation audit [e98c09c] and Docker + uv decisions [c55b151] first, then this.
- Claude raised (not decided): a surface-to-deep model cannot see warming that has not surfaced, which is the hypothesis, so the trend may sit in the Argo correction step; reanalysis inputs (ECCO, GLORYS) have assimilated every float and break leave-one-float-out, satellite / glider / buoy inputs do not; ECCO cells about 100 km vs an undercurrent tens of km wide; gliders and CalCOFI reach about 500 m only. Prior art named: Copernicus ARMOR3D.
- Saved at user request ("save this as a discussion topic"): `argo_claude_actions/brainstorming/2026-12-10_surface_to_deep_data_fusion.md`. New todo [57290d5]; cross-linked with the older same-idea entry [5890881] (2026-10-26). Source facts in the doc are from memory and marked to verify.
- Evaluation audit [e98c09c] walked through with the user (audit stays the user's, still open). Claude read `kernel_evaluation.py` and `11_ae_kernel_redo.py` today: scaling and skill reference use training casts only, kernels refit per fold, window overlap handled by Diebold-Mariano + HLN (`12_ae_kernel_redo_plots.py:181-214`). Open points for the user written into the todo entry: block folds group by square not float; sigma factors from a scratch script not in the repo; 3 restarts per fit; LOFO for 2015 only; time-scale bound 1000 d.
- Docker + uv decisions [c55b151] presented again (push 3 log commits, merge/PR timing, reviewer, three small fixes, stale Rossby entries, plan workspace). No answer yet; nothing pushed, nothing deleted.

---

## 2026-12-08 — [01ff63f] Docker + uv migration (plan `.claude/plans/make-a-plan-for-linear-fiddle-of-b92f50d9-bf2d-4269-b2eb-44af2d62bae2.md`, approved 2026-12-08)
- Brainstorm decisions (user): approach A (uv daily + one Docker image from the same `uv.lock` for CI and official runs, Coiled ingest included); all four goals (Python 3.12 for skgp, reproducible runs, engineering demo, drop conda); latest versions except pandas < 3 (zarr < 3); numerical gate on Matern rows only; Coiled check with a new 1-month config. Builder check (fresh Plan subagent) found 3 broken steps (cartopy seeding, `CARTOPY_DATA_DIR` semantics, git uid in CI), fixed in the plan.
- Task 0 DONE (baselines under conda): `conda run -n ebus-cloud-env python -m pytest -q` from repo root: 229 passed, 0 failed, 215 warnings, 68 s. `uvx ruff@0.6.9 check --extend-select W605` (lint-sweep excludes + `mds_for_export`): all checks passed. `AEResults/aelogs/kernel_redo_2015/` copied to `kernel_redo_2015_conda_baseline/` (33 files, `diff -rq` identical).
- Task 1 DONE (`pyproject.toml`, `.python-version` = 3.12, `uv.lock`, 188 packages): non-package project, groups `dev` (pytest, ruff 0.6.9) and `notebooks`, ruff config = lint-sweep settings. Env uses the system CPython 3.12.3. All 25 core imports load: numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, scikit-learn 1.9.1, xarray 2026.12.0, gsw 3.6.23, cartopy 0.26.0 (not 0.25: Task 5 rechecks the data-dir behaviour), shapely 2.2.0, matplotlib 3.11.2, dask 2026.11.0, coiled 1.135.7, s3fs 2026.9.0, pyarrow 26.0.1, zarr 2.18.7, pytest 9.2.0. `uv lock --check` OK.
- Task 2 DONE (manifest without conda, TDD): 7 tests written first in `ArgoEBUSCloud/test_mlops_foundation.py` (rewritten `test_capture_env_includes_key_packages_and_python` + 5 new `capture_env` tests: repo-lock hash, image lock preferred + mismatch flagged on stderr, matching image lock, `EBUS_IMAGE` label, `env_packages.txt`; plus `test_build_manifest_schema_2_records_uv_env`); RED 10 failed for the expected reasons (unknown kwargs `repo_lock_path` / `packages_dest`). `ebus_core/manifest.py` `capture_env(repo_lock_path, packages_dest)` reads `importlib.metadata`, hashes the lock that built the env (`EBUS_LOCK_PATH` or repo `uv.lock`), records `repo_lock_matches`, `image`; `ebus_core/runner.py` `build_manifest(packages_dest=...)`, repo lock via `_find_repo_root`, manifest `schema_version` 2, runs write `env_packages.txt`. GREEN: file 109 passed. `grep -rn '"conda"' ArgoEBUSCloud` empty. Removed one now-duplicate `import sys` (ruff F811) in the test file.
- Task 3 PARTIAL, waiting on user: `uv run pytest -q` from repo root: 233 passed, 2 failed (229 baseline + 6 new = 235); `uv run ruff check .` clean. Clean clone (no `AEResults/`, empty `XDG_DATA_HOME`): same 233 / 2, nothing else, so no test needs local data; tests download only `ne_10m_coastline` and `ne_50m_land` (the two the image pre-seeds). Both failures are in `test_thermodynamics.py` and come from gsw 3.6.20 -> 3.6.23 stricter input checks, test inputs only: (1) `test_out_of_window_points_dropped`: helper `make_synthetic_df` calls `gsw.p_from_z(+50)` for a synthetic point 50 m above the sea surface; gsw now raises "z should be generally negative" (production calls only `z_from_p`, unchecked). (2) `test_empty_and_all_out_of_window_return_empty_frame`: `pd.DataFrame(columns=...)` is object dtype; gsw `SA_from_SP` now rejects object arrays (`argoebus_thermodynamics.py:191`); production frames are typed (Dask partitions, explicit meta). gsw numerics unchanged: scratch `gsw_compare.py` on a 41-point grid, SA, CT, rho, sigma0, z_from_p, pt0, N2: max |diff| 0 between conda 3.6.20 and uv 3.6.23. gsw 3.6.20 has cp312 wheels, so a pin is possible.
- Task 3 DONE: user chose "Fix the two test inputs" (not a gsw pin, not a production change). `test_thermodynamics.py`: above-surface synthetic points get 0 dbar instead of `p_from_z` (helper `make_synthetic_df` and the out-of-window-only half of the empty test; the vertical cut uses `depth`, `argoebus_thermodynamics.py:220`, so they are still dropped); the no-rows input has float columns (platform_number text). Helper got type hints, empty test a docstring. Thermo tests 16/16 under uv AND under conda (old gsw); full suite under uv 235 passed, 0 failed; ruff clean.
- Task 4 RUN, gate FAILED on one point, waiting on user: `uv run python ArgoEBUSCloud/11_ae_kernel_redo.py full` (3.6 min, 272 rows x 3 layers, 0 failed fits); new CSVs copied to `AEResults/aelogs/kernel_redo_2015_uv_check/`, conda `fullfit_d*.csv` restored (folder `diff -rq`-identical to the conda baseline). Scratch `compare_fullfit.py`: Matern M1, M2 identical in all 102 windows (LML max |d| 7e-12 nats, length scales / noise max rel 7e-7); R0, R1, S2 max rel ~2e-5; B0, B1 identical. Gibbs G1 differs in 6 of 102 windows (Skin 2, Source 4, Background 0), both directions (uv higher LML in 3, lower in 3; range -4.27..+19.80 nats; params up to 37% rel): optimizer reaching other local optima of the flat Gibbs likelihood. One best-BIC flip: Source window 6100, M2 -> G1, because uv's Gibbs fit is much better there (LML -19.24 -> +0.56; BIC 66.07 -> 26.47 vs M2 34.89, M2 unchanged). The plan's "same best-BIC model" check therefore fails although every Matern number is unchanged.
- Task 4 DONE: user accepted ("Accept, Gibbs is report-only"): Matern is the map kernel and is unchanged; the Gibbs difference goes into the three-kernel re-run, todo [6b2f0d1] (note added there).
- Task 5 DONE (Docker): `Dockerfile` (python:3.12-slim-bookworm, uv 0.10.12, git, env in `/opt/venv` from the image's own lock at `/opt/ebus_image/uv.lock`, `EBUS_LOCK_PATH`, `MPLBACKEND=Agg`, `HOME=/tmp`, Natural Earth 10 m coastline + 50 m land pre-seeded via `XDG_DATA_HOME`, `CARTOPY_DATA_DIR`, git `safe.directory` via `GIT_CONFIG_*` env, `EBUS_IMAGE` label), `.dockerignore` (whitelist of the 3 env files), `compose.yaml` (service `ebus`, repo bind-mounted at `/app`, uid:gid `${EBUS_UID:-1000}:${EBUS_GID:-1000}`, read-only `~/.aws` and `~/.config/dask`). cartopy 0.26 checked: same data-dir semantics as 0.25. Evidence: build 1.4 min, image 2.97 GB; in the container Python 3.12.16, `conda` not on PATH, both shapefiles resolve to `/opt/naturalearth/cartopy/...`, no runtime download; `pytest -q` in the container 235 passed; `aebus_cli.py validate configs/californiav3/californiav3_20100101_20101231_res0_5x0_5_t10_0_d0_100_ingest.yaml` OK; `build_manifest` inside: schema 2, `env_manager` uv, `uv_lock_sha256` = host `sha256sum uv.lock` (ffbf793d...), `repo_lock_matches` true, `image` ebus-refugia:local, key packages = host uv env, git SHA/branch read through the mount; written files owned by uid 1000.
- Task 6 WRITTEN, push pending user OK: `.github/workflows/ci.yml`, on push + pull_request; job `test` (setup-uv 0.10.12 with cache, Natural Earth cache, `uv sync --locked`, `uv run ruff check .`, `uv run pytest -q`), job `docker` (build image, pytest inside as the runner's uid). Local evidence: YAML parses (jobs test, docker); foreign-uid emulation `docker run --user 1001:1001` on the uid-1000 checkout: `test_mlops_foundation.py` 109 passed (git `safe.directory` env works). GitHub result not yet seen.
- Task 7 DONE except two items waiting on the user (public page `docs/index.html:318`, `.claude/settings.local.json` allowlist): scratch `docs_update.py` (count-checked swaps) updated 26 files: `CLAUDE.md` (validate/dispatch lines; hard-won rule now "Use uv and Docker, not conda"), `README.md` (manifest claim, quickstart, new Setup section), `configs/README.md`, `CONVENTIONS.md`, `GEMINI.md` (content only), `ae_file_structure.txt` (old YAMLs marked unused, 7 new files listed), `startup_guide_argoebus.txt`, `ArgoHeatContentDataCollater.py` (argopy -> `notebooks` group), usage docstrings in 18 `ArgoEBUSCloud/*.py` files (scripts + tests). Registry runs (analyze, ingest, pull) documented with `docker compose run --rm ebus python`, everything else `uv run python`. Lesson #1 got a dated "superseded" note. Evidence: `git grep` for `conda run|ebus-cloud-env|conda activate` over live docs and code leaves only intentional mentions (history note in `capture_env`, the new rule text, the old-YAML labels); `.py` diffs are docstring lines only (19 files, 26/26 lines); ruff clean; suite 235 passed.
- Task 8 PREPARED, Coiled run waiting on user OK: new config `configs/californiav3/californiav3_20150101_20150131_res0_5x0_5_t10_0_d0_100_ingest.yaml` (copy of the 2010 Skin ingest config, January 2015, `cloud.n_workers: 2`), validated inside the image (run_id `californiav3_20150101_20150131_res0_5x0_5_t10_0_d0_100`). Read-only S3 check from the container (mounted `~/.aws`): no object with that run_id among 42 in `argo-ebus-project-data-abm`; no registry entry. S3 access from the container works.
- User 2026-12-08 approved all four: push the branch, run the Coiled check, update the public page, add the allowlist entry. Done: `docs/index.html:318` now says manifests capture the "uv environment (lock hash, package versions, Docker image)"; `.claude/settings.local.json` allow list gained `Bash(uv run python -c ':*)` (old conda entry kept; file is gitignored; JSON re-parsed OK, hooks intact).
- Task 6 VERIFIED: pushed `layer_trends_prior_mean` (new branch on origin, upstream set, HEAD `a318517`). GitHub Actions run 48190091514 (https://github.com/avik2007/EBUS-Refugia-Heat-Analysis/actions/runs/48190091514): conclusion success; job `test` (uv env: ruff + pytest) success, job `docker` (image build + pytest inside, runner uid) success.
- Task 8 DONE (user OK 2026-12-08): `docker compose run --rm ebus python ArgoEBUSCloud/aebus_cli.py ingest configs/californiav3/californiav3_20150101_20150131_res0_5x0_5_t10_0_d0_100_ingest.yaml` exit 0, verdict fresh, 164.8 s. Coiled cluster 2528294 (2 spot workers) created 23:48:09, deleted 23:50:49 UTC; status stopped; exact cost on the Coiled cluster page (no CLI cost command), expected a few cents. Package sync from the image's Python 3.12 venv worked; workers imported `ebus_core` (cartopy pre-warm passed). Manifest `AEResults/aelogs/ingestion/californiav3_20150101_20150131_res0_5x0_5_t10_0_d0_100/manifest.json`: schema 2, env_manager uv, python 3.12.16, uv_lock_sha256 ffbf793d..., repo_lock_matches true, image ebus-refugia:local; files owned by uid 1000. S3: `argo-ebus-project-data-abm/californiav3_20150101_20150131_res0_5x0_5_t10_0_d0_100.parquet` = folder of 8 parts, 46264 bytes, 130 rows, same 8 columns as the full-year 2015 run. Numbers vs the conda full-year 2015 Skin parquet (scratch `compare_jan_ingest.py`, in the plan workspace): 103 rows in the 3 complete January bins identical (max |diff| 0 in ohc, ohc_per_m, n_raw_points, dist_to_coast_km); last bin (time_bin 5870) differs by construction (1-month run stops Jan 31, the full-year bin runs into February: up to 62 more raw points, OHC up to 5.2%). Observations for later, not caused by this work: (a) every ingestion registry entry since 2026-05-04 records s3_path null (runner takes it from the script's result dict, which has none); (b) the full-year 2015 Skin parquet seems to have one January (time_bin, lat_bin, lon_bin) key twice (139 rows vs 131 matched + 8 February-only), worth a look in the three-pipeline-issues task [b3f6d21]. The new parquet stays until the user OKs deletion.
- Task 9: [01ff63f] removed from `AE_claude_todo.md` (all plan tasks 0-8 done; deletions asked separately). Notes added to the todo: duplicate-row hint on [b3f6d21] item 2; skgp [2466d45] marked unblocked by the uv env. No memory file mentioned conda (grep empty); `CLAUDE.md` holds the new rule. No new lesson: lesson #1 carries the superseded note.
- User 2026-12-08 chose KEEP on all four deletions: `ArgoEBUSCloud/ocean_cloud.yml`, `ocean_env_clean.yml`, the `ebus-cloud-env` conda env, and the Coiled test parquet `argo-ebus-project-data-abm/californiav3_20150101_20150131_res0_5x0_5_t10_0_d0_100.parquet`. Nothing deleted. Docker + uv plan [01ff63f]: all tasks 0-9 done. Next by user order: three possible pipeline issues [b3f6d21] (confirm the user still checks the code).
- Pre-/clear (user asked 2026-12-08): new top todo [c55b151] holds the open branch decisions (push, merge/PR, fresh reviewer, deferred minors, stale Rossby entries, workspace); `CONTEXT.md` rewritten.

## 2026-12-08 — [62fc52c] Todo reordered by user; work moves off the Rossby branch
- User 2026-12-08: the Rossby-radius kernel "doesn't do much for us"; switch branches without losing work. Chosen: new branch `layer_trends_prior_mean` (user's name, no `feat/` prefix: "this isn't a feature") from the tip of `feat/rossby_deform_radius_gp`, which is 38 commits ahead of `main` (lint fixes, mixed-layer module, `profile_pull`, c1 solver, kernel redo, lessons) and so keeps that work.
- New todo order (user): #1 Docker + uv [01ff63f]; #2 three possible pipeline issues [b3f6d21] (was pinned); #3 user's evaluation audit [e98c09c]; #4 Matern vs Gibbs vs Rossby LOFO + k-fold in years beyond 2015, combined with the layer analysis [6b2f0d1]; #5 multi-year layer trends [48a9316] tested on 6-month / 1-year windows [1576f9e]; #6 new umbrella [939789a]: layer-trend literature audit (moved out of [48a9316] part c), then M1-M8 check [7b1e4c8]; #7 Sharp's advice + Lyman [4193fb0] with [5ed1d26] [0ed146c] [987a93e]. Rest below in old order, skgp [2466d45] first (was number two).
- Stale entry caught: [6b2f0d1] said no k-fold or LOFO existed, but the 2026-11-15 kernel redo (`f2aaad0`) ran whole-float, random 5-fold and 300 km block hold-outs for all three kernels in 2015. Entry rewritten; Claude had listed it as not started earlier this session without checking. Public page "leave-one-out" wording already gone (`grep -i leave-one-out docs/index.html` empty).
- Evidence: scratch script `reorder_todo.py` (asserts each swap matches once) moved 16 entries + added 1; everything from [4bd0c8a] down byte-identical (`diff` empty); `comm` of old top lines vs new file shows only the 13 retagged headers and the 2 rewritten bodies missing.
- Git: committed `13c3174` on `feat/rossby_deform_radius_gp` (3 doc files; untracked files left alone); pushed (`2aa06f7..13c3174`, branch in sync with origin, the 6 local-only commits now backed up); `git switch -c layer_trends_prior_mean` at `13c3174`, not pushed. Rossby branch kept, nothing deleted.

## 2026-12-08 — [ce3f7ac] Codex export plan executed (moved from todo; all 5 tasks + review done)
- Tasks logged above: [0ef53fe] global AGENTS.md, [c05e09e] project AGENTS.md, [6a50e3c] skills, [33771b8] readme, [e0f471d] whole-tree check. No git commits; `mds_for_export/` untracked; 13 source copies byte-identical to live.
- Fresh reviewer (Opus subagent, read-only): no Critical/Important; 9 Minor/nits. All plan gates and verbatim diffs confirmed by the reviewer independently.
- Fixed (check script RED 9 fail -> GREEN 11/11 pass; all plan gates re-run clean): readme says what to do if an existing AGENTS.md / override / caveman skill is found; final grep also catches `<project name>` and `<fill in>`; readme says the user now triggers the fresh-session log update (rule text left as the plan wrote it); graph-skill restore says "copy" not "move", with full source path; `{prefix}` / `{PREFIX}` defined at the top of Session Management with the source's own sentence (my late definition removed); "no existing AGENTS.md" -> "no project AGENTS.md"; `2>/dev/null` on the override `ls`; quoted size now 6667 + 5281 = 11948 bytes.
- Rulings: CLAUDE.md -> AGENTS.md swaps (grep gate needs it); interrupt last line without the repeated phrase; doc URLs from the previous session; reviewer's "no trigger for fresh session" fixed in the readme, not in rule text; kept "Plan mode" verbatim (plan says keep item 1); "redirect to learn.chatgpt.com" kept (from the [ce3f7ac] doc-check log); no `.superpowers/sdd` ledger, no worktree (user write limit, branch hard stop).
- Deferred minors: readme commands retype `<repo>`/`xyz`/`XYZ` (plan fixed the commands); `sed -i` is GNU-only (user is on Linux); `mds_for_export/README.md` line 4 still says every file is an unedited copy (outside the user's write limit).
- Open, asked the user: scope the interrupt skill description to "Use only when the user invokes $interrupt" (Codex can pick skills by description; reviewer flagged, beyond the plan). Unverified: whether `$interrupt` typed mid-turn halts Codex or waits for the turn to end.

## 2026-12-08 — [e0f471d] Codex export plan [ce3f7ac], Task 5 done: whole-tree check
- `find mds_for_export/codex -type f | sort` = exactly the 5 planned files.
- grep `claude|anthropic|argo|ebus|antigravity|gemini|qwen|aider` over `mds_for_export/codex` (readme excluded) empty (exit 1).
- `git status --short mds_for_export` -> `?? mds_for_export/` (untracked, no commits made).
- `cmp` of all 13 source copies in `mds_for_export/{home,project,memory}/` vs their live originals: 13/13 identical.
- Next: one fresh reviewer subagent over the whole `codex/` folder vs the plan (user order).

## 2026-12-08 — [33771b8] Codex export plan [ce3f7ac], Task 4 done: instructions_Readme.md
- Wrote `mds_for_export/codex/instructions_Readme.md`, 7 sections: tree with install destinations; pre-copy `ls` check + `CODEX_HOME`; global install with `cp -i` / `cp -ri`; per-project install, placeholder `sed` + confirming `grep`, Mission line, action files + `plans/`; load check (summary question, caveman replies, `/skills`); limits (32 KiB `project_doc_max_bytes` with current 11862 bytes, `AGENTS.override.md` with a find command, hooks not ported, 4 graph skills left out + how to restore with kebab-case `name`); sources.
- Source URLs taken from the previous session transcript (the plan named them but did not list them): `developers.openai.com/codex/guides/agents-md` and `/codex/skills`, both now redirect to learn.chatgpt.com.
- Checked before writing: the 4 graph skills have names like `Debug Issue` (not kebab-case), so the restore note's rename step is real.
- Added line 1 of `mds_for_export/README.md`: "Codex version: see `codex/instructions_Readme.md`." (`diff` vs a pre-edit copy: only that line).
- Evidence: paths parsed from the readme's tree == `find mds_for_export/codex -type f | sort` (MATCH, 5 files); `mds_for_export/project/.claude/skills/` exists; `wc -c` confirms the quoted byte counts.

## 2026-12-08 — [6a50e3c] Codex export plan [ce3f7ac], Task 3 done: skills
- `mds_for_export/codex/home/.agents/skills/caveman/SKILL.md`: copy of the caveman skill, only change "invokes /caveman" -> "invokes $caveman" in the description.
- `mds_for_export/codex/project/.agents/skills/interrupt/SKILL.md`: from `interrupt.md`; `type: rigid` dropped; heading `/interrupt` -> `$interrupt`; checkpoint path -> `<prefix>_codex_actions/checkpoint.md` (both places); "run_id context" -> "run context"; last line now "That they can describe what they want next to continue" (literal swap would have repeated that phrase twice).
- 4 graph skills not carried over (plan, user-approved).
- Evidence: `diff` vs sources shows exactly those changes; both files start `---` / `name:` / `description:` / `---`; grep `claude|argo|run_id|/interrupt|/resume|/caveman` over `codex/*/.agents` empty (exit 1).

## 2026-12-08 — [c05e09e] Codex export plan [ce3f7ac], Task 2 done: project AGENTS.md
- Wrote `mds_for_export/codex/project/AGENTS.md` from `mds_for_export/project/CLAUDE.md` + 2 memory files: title `# AGENTS.md — <project name>`, Mission `<fill in>`; Plan Storage -> `plans/`; Workflow 1,3,4,5,6 kept (renumbered 1-5), old 2 (subagents) dropped, 7 -> context nearly full, 8 -> fresh session (no `/clear`, no turn count); Autonomy & Approval Protocol in full; Style Preferences with "Violated 2026-09-20" note removed, "write docs and hints while writing" added, physical-units wording kept; the 9 Hard-Won Rules with examples and lesson numbers stripped, plain-task-names line added.
- Action files written as `<prefix>_codex_actions/<PREFIX>_codex_*.md` (full path, matches the install layout in Task 4).
- Evidence: forbidden-word grep empty (exit 1); `wc -c` global 6581 + project 5281 = 11862 bytes (< 32768); Autonomy section `diff` vs source shows only "Claude" -> "You".

## 2026-12-08 — [0ef53fe] Codex export plan [ce3f7ac], Task 1 done: global AGENTS.md
- User approved the plan in full 2026-12-08 (4 graph skills dropped, `{prefix}_codex_actions/`, "Claude" -> "you", no commits); method inline, narrated, one fresh reviewer after Task 5.
- Wrote `mds_for_export/codex/home/.codex/AGENTS.md` from `mds_for_export/home/.claude/CLAUDE.md`: `/clear` paragraph dropped, CONTEXT.md read at start + update logs before a fresh session added; sync every 4-5 user messages; hex IDs kept, "Backfilled on avik's order" line dropped; caveman Strip / Keep intact / Style lists inlined + `$caveman` pointer; Behavioral Rules, Consulting the User (incl. 2026-09-22 incident), Coding Standards verbatim; New Project Setup without graperoot / code-review-graph; Session End (CONTEXT.md) as own section; graph, token and context-store sections dropped.
- Beyond the plan's word list: "project CLAUDE.md" and "no existing CLAUDE.md" -> "AGENTS.md" (plan's own scope line does the same; its grep gate needs it); defined `{PREFIX}` = prefix in capitals in New Project Setup (plan uses it, source never defined it).
- Evidence: forbidden-word grep empty (exit 1); `codex_actions` lines = 4 (need >= 3); `diff` of Behavioral Rules..Coding Standards vs source shows only the CLAUDE.md -> AGENTS.md swap and the heading rename.

## 2026-12-08 — [ce3f7ac] Codex export: docs checked, approach picked, plan written (execution still open, see todo)
- User goal: adapt the bundled context files for Codex; the new project runs Codex only (user, 2026-12-08).
- Codex docs checked (web-fetch agent; pages now redirect to learn.chatgpt.com): global `~/.codex/AGENTS.override.md` else `AGENTS.md` (`CODEX_HOME`); project walk from the git root down, one file per folder, closer file wins; 32 KiB cap `project_doc_max_bytes`; `project_doc_fallback_filenames`; skills under `~/.agents/skills/` and repo `.agents/skills/` (folder + SKILL.md with `name`, `description`). User's pasted correction claimed `~/.codex/skills` and `.codex/skills` too: NOT on the official page (skills page fetch was truncated; those rows came from a summary). No official doc found for the hook format.
- User picked option 1 (separate `mds_for_export/codex/` tree), saying they had meant to convert in place; I had overstated that option's downside. Defaults accepted: drop `~/CLAUDE.md`, fold memory files into AGENTS.md, no hooks, no graph rules, `plans/`, keep the 4 judgment-call rules.
- Found: the 4 loose graph skills only call code-review-graph tools; plan drops them from the Codex set.
- Wrote `.claude/plans/codex-export-plan.md`; self-review tightened the grep checks (a bare `graph` would match "paragraph").
- Missed: did not remind the user of the evaluation audit [e98c09c] at session start, as that todo item requires.

## 2026-12-08 — [6bfb04b] Bundled the Claude context .md files for reuse in a new project
- User asked for the layout of every .md file that feeds context, with Qwen, aider and Gemini/Antigravity items stripped, then with ArgoEBUS-specific items dropped.
- Created `mds_for_export/` (untracked) holding 14 unedited copies: global `~/.claude/CLAUDE.md`, `~/CLAUDE.md`, caveman skill, project `CLAUDE.md`, 6 project skill files, memory `MEMORY.md` + `feedback_code_documentation.md` + `feedback_plain_task_names.md` + `reference_session_transcripts.md`. Checked with `cmp`: identical to originals.
- `mds_for_export/README.md` holds the list, where each file goes, sections to keep or drop, wording to scrub, and 4 judgment calls the user has not answered yet. No trimming done yet.
- Found: loose `.claude/skills/*.md` files (incl. `interrupt.md`) are not registered as skills, so `/interrupt` in CLAUDE.md has no skill behind it. Code-review-graph block loads 4x per session.
- No pipeline code or data changed.
- Same day, on user's order: deleted the bundled aradotso caveman skill copy (bundle only; original in `.claude/skills/` untouched) and its README row. User wants their own caveman skill only. Next: plan to adapt the bundle for Codex (CLAUDE.md -> AGENTS.md etc.).

## 2026-12-03 — [5427c2f] Sharp meeting happened (closes the prep task)
- User report: Sharp suggested talking to John Lyman -> todo [987a93e]; GMM classes + MLP on T and S for BGC sparsity -> todo [0ed146c]; realistic climatological baseline -> todo [5ed1d26].
- The prep sheet, RG fact check and GOBAI-O2 evaluation check were never accepted; dropped with the task. The open "where did you see the chlorophyll MLP" question is moot.
- Checked: GP prior mean is the training-fold mean (`ArgoEBUSCloud/ebus_core/kernel_evaluation.py:452-460`). One web search on Lyman & Johnson 2014 (abstract-level only).
- User decisions: baseline = prior mean; climatology choice deferred ("We will think about climatology"); wants to meet Lyman. New number-one todo [4193fb0] "consider Sharp's advice"; skgp [2466d45] now number two.

## 2026-12-02 — [5427c2f] Prep for a discussion with Jonathan Sharp (ML for primary productivity / chlorophyll, used an MLP); read-only, no code or data changed

- User goal: discussion with Jonathan Sharp; user is curious how his MLP worked.
- Search (4 web searches): NO Sharp paper found that maps chlorophyll or primary productivity with an MLP. Closest Sharp ML work: (a) Sharp et al. 2023, GOBAI-O2, *ESSD* 15, 4481 (doi:10.5194/essd-15-4481-2023), gridded O2, MLP + random forest; (b) Liniger, Sharp, Takeshita & Johnson 2025, *GBC* (doi:10.1029/2024GB008371), neural net for Southern Ocean nitrate -> net community production (Sharp co-author). Source of the user's "chlorophyll MLP" still unknown; asked, unanswered.
- GOBAI-O2 method, read verbatim from Sects. 2.1-2.2 (web-fetch agent): pointwise regression, not spatial interpolation. Inputs: absolute salinity, conservative temperature, sigma0, pressure, bottom depth (ETOPO2v2), cos(lon-20E), cos(lon-110E), plus time information (exact list is an image, not read). Training: 6.6M float points + 1.1M GLODAPv2.2022 points on 58 pressure levels. MLP: MATLAB `feedforwardnet`, Levenberg-Marquardt, 2 hidden layers, 3 nets per basin (20/10, 15/15, 10/20) averaged; 7 fixed basins blended linearly in overlaps; averaged with a random forest (600 trees, leaf 10, 6 of 11 predictors per split). Gridding: applied to Roemmich-Gilson T/S (1 deg, monthly, 2004-2022, 0-2000 dbar), so gap filling comes from RG, not the MLP. Holdout: 80/20 split by whole float/cruise.
  UNVERIFIED (evaluation sections not read verbatim): uncertainty = measurement + gridding + algorithm in quadrature (7.6 umol/kg global); ESM test recovered -0.18 vs true -0.38 umol/kg/decade, i.e. the method may halve trends. Check before raising in the meeting.
- User asked why our approach should beat Roemmich-Gilson ("higher resolution, right?"). Answer, from repo: original April 2026 pitch (`argo_claude_actions/brainstorming/RG_Gibbs_NonStationary_Model_Plan.md`, `docs/superpowers/specs/2026-04-11-rg-gibbs-nonstationary-gpr-design.md`) was RG mean + Gibbs coastal "zoom" (100 km coast, 400 km offshore). Both legs gone: RG mean never wired (`climatology_source` is a label), Gibbs/Rossby lost to Matern. Remaining differences vs RG: bins ~45-55 km vs RG ~90-110 km; Matern fitted per window by max likelihood with separate scales per axis + fitted noise (checked `ArgoEBUSCloud/ebus_core/argoebus_gp_physics.py:1654`) vs RG fixed 140 km + 1111 km Gaussians; space-time windows vs monthly spatial-only; GPR uncertainty checked by LOFO vs no RG error maps. RG facts come from the Gemini-written annotated bibliography in `AE_LLM_Research/` (trail, not citation; not checked against RG 2009). Resolution alone is weak: upwelling band ~30 km < our bins; no head-to-head vs RG exists in the repo (grep roemmich/gilson/RG09: labels, plans, specs only).
- Gave the user a project status recap (todo + recentactions + git log). Delivered the [e98c09c] evaluation-audit reminder (late; it was due at session start).
- Figure review for the meeting: opened fig01, fig02, fig03, fig10 (Source) in `AEResults/aeplots/kernel_redo_2015/`, plus `float_census_depth_aware/float_census_source_mean.png` and `float_census_california/float_census_annual_totals.png`. Recommended order: fig10_maps_d150_400 -> fig02_old_scoring_vs_honest -> fig01_skill_by_model -> fig03_error_bar_honesty; gave Linux + `\\wsl.localhost\Ubuntu\...` paths. Flagged: Rossby / wave-speed figures provisional (solver review owed); census figures from April show an old domain box (30-45N, 130-115W, not californiav3 30-48N, 135-115W), label cell size in degrees, annual-totals y-axis "sum of unique floats per cell" is unclear; `docs/images/rmsre_cv_overlay.png` flagged by the provenance audit. Found: `kernel_redo_2015/README.md` status table still says fig01-10 "pending" though drawn and checked 2026-11-15 (logged in todo [16104f9]).
- Offered, not yet accepted: one-page prep sheet (his method, our status, questions); check RG facts against RG 2009 + the newer finer product; casts-per-year plot from `AEResults/aelogs/rossby_record_2001_2025/casts_per_year.csv`.

## 2026-11-15 — [d91c4e7] Kernel redo (plan `.claude/plans/read-the-records-of-resilient-pearl.md`, approved 2026-11-15)

- User order: full redo of Matern and Gibbs evaluation (accuracy, parsimony, re-check Gibbs conclusions, readable plots) + Rossby kernel concept analysis.
- Decisions (user): 2015, 3 layers; raw-cast validation; Rossby data-backed with c1 solver review deferred to after the test; Coiled allowed, watch cost. User asked for equations in the plan; added (Eqs. 1-14). Noted there: Gibbs with constant length scale equals squared-exponential (model S2).
- Step 0 DONE: todo entry at top, deferral note on c1 item [98b22bd]. Baseline: 185 passed from repo root.
- Step 1 DONE: `ArgoEBUSCloud/test_profile_ohc.py` (13 tests) written first, RED (collection error, module missing); then `ArgoEBUSCloud/ebus_core/profile_ohc.py` (`layer_mean`, `profile_layer_ohc_table`), GREEN 13 passed. Deviation from plan text: coast distance is added by the driver, not inside the table function (keeps it offline and single-purpose).
- Step 2 DONE: `ArgoEBUSCloud/11_ae_kernel_redo.py casts` wrote `AEResults/aelogs/kernel_redo_2015/casts_d*.parquet` + `window_counts_d*.csv`. STOP RULE HIT first: flat 50 m gap rule kept only 759/2,291 casts (25 floats, ~88 per window) in Background; cause = floats sampling every ~51 m or 100 m below 500 m (not a bug). Thinning test on dense casts: 100 m spacing shifts Background layer mean by 5.4e4 J/m^3 rms (3% of cast spread), 60 m in Source 2.0e5 (6%). User chose per-layer rule 50 / 60 / 110 m (`MAX_GAP_M`). Result: 2,123 / 2,132 / 2,003 casts, 52 floats each; per window casts min/median/max 204/250/330, 204/250/329, 191/246/296; floats 31/34/39. One float gives up to 38 casts in one 45 d window (daily cycling), so random splits will leak heavily; leave-one-float-out matters.
- Step 3 DONE: `ArgoEBUSCloud/test_kernel_evaluation.py` (26 tests) first, RED (module missing); then `ArgoEBUSCloud/ebus_core/kernel_evaluation.py`, GREEN 26 passed in 6 s. Covers: kernel = closed form (Eq. 5), valid covariance with varying field, splits never leak a float or a 300 km block, smoothed field ignores held-out casts, scores = hand arithmetic, synthetic 300 km field recovered with 68% coverage in band, forced-overfit model shows bigger gap, predictions unchanged when held-out values change.
  Deviations from plan text (in module docstring): M1 = Matern without time (sklearn cannot tie two scales; time scale was at bound 34/34); S2 and G0 are one model (sklearn kernels cannot act on column subsets); spatial blocks dealt into 5 folds; all models share wide bounds (space 20-3000 km, time 2-1000 d, anisotropy 0.25-4, d_0 50-1500 km all layers) so the old bound-pinning cannot handicap one model. The planned "anisotropy 0.5 lower bound rerun" is therefore covered by the main run.
- Order swap: c1 run (Step 5) before timing gate (Step 4), since timing the Rossby model needs the radius field.
- Step 5 DONE (PROVISIONAL, solver review by user still owed): `ArgoEBUSCloud/compute_profile_c1.py` ran in 8 s -> `AEResults/aelogs/kernel_redo_2015/profile_c1_californiav3_20150101_20151231.parquet`. 2,170 casts in table, 2,009 reach 1000 dbar and have c1, 52 floats. c1 median 1.55 m/s (1-99%: 1.27-1.78). Rossby radius (1000 dbar truncation) median 19.0 km (1-99%: 12.6-24.0); by latitude band 30N 20.9, 33N 19.3, 36N 18.5, 39N 16.8, 42N 14.6, 45N 14.1 km. WKB/eigen median 0.95. 77% of casts have a negative-N^2 level; keeping them changes c1 by 6e-6 (median). Not done (stays on c1 plan [98b22bd]): c1_1000/c1_2000 truncation check, negative-N^2 summaries by band.
- Step 4 DONE (timing gate): `11_ae_kernel_redo.py time` gave 7.5 s for all 9 models on one fold, projected 0.6 h. PROJECTION WAS WRONG: it timed one fit with the whole machine; 16 fits at once take 6-11 s each. Real rate about 1.7 min per window, about 3 h for 3 layers. Told user; user first chose Coiled on a 3.5-4.5 h estimate, then chose to stay local once the clean rate was measured. $0 spent, nothing stopped.
- Stage `full` DONE: `fullfit_d*.csv`, 272 rows per layer (34 windows x 8 models), 0 failed, 3 min. Best BIC per window: Skin M2 26 / G1 6 / M1 2; Source M2 34 of 34; Background M2 28 / M1 6. M2 noise at its lower bound in 50% of Source windows (near-zero training error; held-out scores must judge this).
- UNEXPECTED, investigated before interpreting (plan verification step): old-protocol replay on casts ranks Matern AHEAD of Gibbs in all layers. Added stage `bridge` (+ `time_bounds_days`, `aniso_bounds` params on `build_model`, 1 test; 27 pass): casts vs 0.5 deg x 10 d cells, wide vs old-config bounds -> `bridge_d*.csv`. Result: ranking follows the bounds, not the sampling unit. Old bounds: rough tie (Gibbs lower in 11-22 of 34). Wide bounds: Matern lower in 29-33 of 34.
- Added stage `bins`: unchanged `analyze_rolling_correlations` on the ORIGINAL S3 bins (read-only), each kernel with old time cap and cap lifted to 1000 d -> `bins_timebound_d150_400.csv` (Source run so far). Gate: Matern 45 d rerun = audit to 1e-8, 34/34. Gibbs 200 d rerun = audit in 26/34; 8 windows differ up to 0.0107 (unseeded restarts: Gibbs fits not reproducible). Median RMSRE: Matern cap 45 d 3.05%, cap 1000 d 2.33% (fitted time scale median 528 d); Gibbs 2.57% / 2.58% (time scale on the cap either way). Gibbs lower than Matern in 25/34 with old cap, 6/34 with cap lifted; DM (HLN) two-sided p = 7e-6 in Matern's favour. Old scoring still, so this isolates the cap only.
- Stage `cv` RUNNING locally in background (Source, then Skin, Background) -> `cv_d*.csv`; 0 failed fits so far.
- Stage `bins` for Skin + Background RUNNING in background at low priority (log `AEResults/aelogs/kernel_redo_2015/bins_run.log`).
- Written, not yet run in full: stage `checks` in the driver (20-start multi-start for Gibbs and Rossby, Matern time-scale likelihood profile; replaces the planned alpha profile) and `ArgoEBUSCloud/12_ae_kernel_redo_plots.py` (tables `summary_scores.csv`, `pair_tests.csv`; figures fig01-fig10 -> `AEResults/aeplots/kernel_redo_2015/`). Palette checked with the dataviz validator (3 colours, all pass). fig08 drawn and inspected once, label clipping fixed.
- PREVIEW ONLY (Source, 30/34 windows): random-cast hold-out skill about 0.94 for every kernel; whole-float hold-out: Matern 0.74 (0.37 degC), Gibbs 0.51, squared-exp 0.47, Rossby 0.43, tilted plane 0.65. Rossby does not beat constant-scale or latitude-only controls. Final numbers once all layers finish.
- Stage `bins` DONE for all 3 layers (`bins_timebound_d*.csv`). Gate: Matern 45 d rerun = audit to 1e-8 in every layer; Gibbs rerun differs from audit by up to 0.0037 (Skin), 0.0107 (Source), 0.0014 (Background). Cause explained to user: BOTH kernels get 5 unseeded random restarts (`argoebus_gp_physics.py:1600,1666,1670`, no `random_state`); Matern's all reach one peak, Gibbs's do not. Median RMSRE, Matern cap 45 d / cap 1000 d / Gibbs cap 200 d / Gibbs cap 1000 d: Skin 4.25 / 3.23 / 3.71 / 3.51%; Source 3.05 / 2.33 / 2.57 / 2.58%; Background 2.50 / 1.51 / 1.98 / 1.73%. Gibbs(200) lower than Matern(45) in 24, 25, 30 of 34; lower than Matern(1000) in 5, 6, 4 of 34 (two-sided DM p 7e-5, 7e-6, 1e-6 in Matern's favour). Matern time scale with cap lifted: median 436 / 528 / 998 d. So the old "Gibbs beats Matern" in all three layers came from Matern's 45 d cap (old scoring; isolates the cap only).
- User request 2026-11-15 (new, treated as part of the Rossby concept analysis): explore Rossby radius vs heat content; user expects radius set by mixed-layer thickness. Added `cast_properties`, `float_bootstrap_spearman`, `remove_latitude`, `fig_rossby_vs_heat` and `--rossby-only` to `12_ae_kernel_redo_plots.py` -> `rossby_heat_correlations.csv`, `cast_properties_2015.parquet`, `AEResults/aeplots/kernel_redo_2015/fig11_rossby_vs_heat_content.png` (inspected). 2,009 casts, 52 floats; Spearman, 95% range from resampling floats. Wave speed c1 vs Skin temperature +0.87 (0.80-0.90), latitude removed +0.90; vs Source +0.46 (0.26-0.67), lat removed +0.38; vs Background +0.02 (-0.21-0.25), lat removed -0.50 (-0.61 to -0.33); vs mixed-layer depth +0.21 (0.10-0.32); vs pycnocline depth +0.25 (0.12-0.38). Rossby radius raw vs Source +0.77 and Background +0.59 fall to +0.36 and -0.51 with latitude removed (the raw values were mostly latitude). Not done: split by season.
- User questions answered: the percentage is RMSRE (relative to heat content measured from 0 degC; old scoring). Matern time scale with cap lifted: bins 10%/median/90% = Skin 240/436/1000 d, Source 340/528/1000 d, Background 586/998/1000 d; at the 1000 d cap in 7, 5, 17 of 34; none below 90 d; casts (redo) medians 385/283/876 d; correlation left after 45 d about 0.90-0.96; log-likelihood gain from the time dimension on casts, median 12.8 / 31.2 / 16.0. "Longer with depth" NOT claimed.
- User asked for the Rossby result over the Argo record: scoped 2001-2025, todo [e7a40b2], not started (user low on tokens; asked about Coiled; Claude recommended a detached local script; unanswered).
- 16:23 session paused for token budget. Cross-validation at Skin 34/34, Source 34/34, Background about 6/34, 0 failed fits. Detached `AEResults/aelogs/kernel_redo_2015/finish_redo.sh` waits for it, then runs `checks`, plots, map figures, full test suite; log `finish_redo.log`. Plot code for fig01-07, 09, 10 never run yet. Resume steps: todo [d91c4e7]. Nothing committed.
- Resumed 2026-11-15 evening. `finish_redo.log`: cv ended 16:50 (34 windows per layer), `checks` exit 0, tests 225 passed; both plot runs exit 1 at fig05 (`KeyError: -1`).
- Step 8 DONE: `12_ae_kernel_redo_plots.py` fixed and rerun with `--maps`, 13 PNGs in `AEResults/aeplots/kernel_redo_2015/`, every one opened. Fixes: `day_to_date` got a Series and returned a Series, so `dates[-1]` / `dates[2]` were label lookups (fig05, fig06: pass `.to_numpy()`); fig03 target labels moved off the dashed lines; fig04 x-limits widened (numbers were clipped); fig05 end-of-line names spaced apart; fig06 in-panel words replaced by one key above the panels, month ticks; fig10 colour bars moved to insets (they sat on the right-hand maps) and caption cleared from the first row of titles.
- Step 9 DONE: `argo_claude_actions/2026-11-15_kernel_redo_results.md`. Whole floats held out, median of 34 windows, skill Matern / Gibbs / Rossby / tilted plane: Skin 0.79 / 0.66 / 0.59 / 0.69; Source 0.73 / 0.51 / 0.40 / 0.65; Background 0.89 / 0.71 / 0.69 / 0.87. Matern lower error than Gibbs in 33 / 34 / 34 of 34 (Holm p < 0.0001). Squared-exp. without coast = Gibbs (not significant), so the gap is kernel shape. Rossby pass condition NOT met (worse than constant scale in Skin and Source, Holm p 0.027; no different from latitude-only). All models overconfident on unseen floats (68% interval holds 62-65% Matern, 53-56% Gibbs). Old scoring understated relative error about 2.6-3x. Old Gibbs conclusions: 4 overturned, 3 hold (d_0 not identified, optimizer misses best fit in 4 of 18 windows, no coastal transition in Background), 1 refined (time scale long, not unresolvable), 1 tested (100-400 km range).
- Step 10 DONE: suite from repo root 225 passed (185 + 13 + 27); `ast` doc check on the 7 new files: 0 functions missing a docstring or a type hint; ruff (via `uvx`, not installed in `ebus-cloud-env`): pyflakes rules pass, 18 style findings left unfixed (listed in todo [16104f9]). Not done from the plan: four Rossby concept sub-checks (listed in the results file, section 8). Nothing committed. Task [d91c4e7] closed; follow-ups in todo [16104f9].
- User decisions 2026-11-15 evening: Matern for heat-content maps "for now"; sigma-factor check approved; Rossby-radius kernel dropped; multi-year Rossby/profile pull to launch locally [e7a40b2]; fix stale claims; commit; snapshot fix accepted on trust ("I'll trust that this is done for now") so [3b7f1d2] closed with leftovers moved to [16104f9]; [5c2e9b7] (show 2026-11-14 results again) closed as superseded ("If you're telling me Matern is better go head"). New todo [48a9316]: multi-year maps and trends, spice, literature audit, test of priors for Matern.
- [16104f9] sigma-factor check DONE (scratch script, not kept in the repo; reads `cv_d*.csv`, model Matern, whole floats held out, all folds pooled): sigma multiplier 1.272 / 1.287 / 1.166 (Skin / Source / Background) over 8,841 / 8,891 / 8,342 scored casts. Cross-fitted (factor from odd windows applied to even and the reverse): Std-Z left 0.99-1.01 / 0.96-1.04 / 0.995-1.005. Per-window Std-Z 10%-90%: 1.11-1.43 / 1.06-1.59 / 1.02-1.32, so one factor fixes the average, not every window. Coverage after scaling NOT recomputed (fold files keep sums, not per-cast values); before scaling 68% / 95% intervals hold 61.7 / 86.9, 65.0 / 88.9, 63.7 / 91.2 %.
- [16104f9] stale claims FIXED: banner "SUPERSEDED" at the top of `argo_claude_actions/2026-11-14_matern_vs_gibbs_2015_results.md` (numbers kept); `docs/index.html`: cross-validation card now 4.8% (Source, whole floats held out; Skin 6.3%, Background 2.8%), calibration card now about 1.2, kernel section retitled "Matern Kernel vs. Gibbs Kernel" with the Gibbs card marked "Tested, not adopted" and its goal line replaced by the result, baseline RMSRE 3.05% -> 4.8%. Anisotropy card and section NOT edited (todo [16104f9] item 2). Page not pushed.
- Commits: `f2db9ce` (snapshot fix [3b7f1d2]), `f2aaad0` (kernel redo [d91c4e7]). Not pushed.
- [e7a40b2] steps 1-2 DONE except 2001: 24 configs `configs/californiav3/californiav3_<year>0101_<year>1231_profiles.yaml` (2001-2025 without 2015, copied from the 2015 config; not committed); detached `AEResults/aelogs/rossby_record_2001_2025/pull_all_years.sh` ran 17:52-18:06, log `pull_all_years.log`: 2002-2025 exit 0, 2001 exit 1 (server answers 404 for 2001-01, a month with no floats in the box; `fetch_month` in `ebus_core/profile_pull.py` treats that as a failure). 1.4 GB under `AEResults/aedata/profile_pull/`. Table `AEResults/aelogs/rossby_record_2001_2025/casts_per_year.csv` (scratch script, not kept): casts / floats per year from 191 / 11 (2002) to 1,939 / 67 (2025); 2015 is the largest year (2,291 / 55); 2002-2008 have 191-1,024 casts with 55-77% reaching 1000 dbar; real-time casts 105-251 per year from 2021. Steps 3-4 (per-year wave speed, layer heat content, correlations, figure) NOT started: `cast_properties` and `compute_profile_c1.py` are still hard-wired to 2015.
- User 2026-11-15: record starts at 2002 (2001 dropped, puller NOT changed); go-ahead for the per-year step; trend-map plan [48a9316] left for next session. User then asked "What about LOFO testing? This is essential for making sure these models learn some physics.": answered that the 2015 redo headline numbers ARE leave-one-float-out (reported as "whole floats held out"), and made LOFO + k-fold in every year a hard requirement on [48a9316]; memory `feedback_cv_lofo_mandatory` updated (applies to every model; say "LOFO" by name).
- [e7a40b2] steps 3-4 DONE, task closed. `ArgoEBUSCloud/test_rossby_record.py` (4 tests) first, RED (module missing); then `ArgoEBUSCloud/rossby_record.py` (`float_bootstrap_median`, `band_medians`, `year_cast_properties`, `year_correlations`, two figures, `rossby_record` with the common pipeline signature), GREEN. `compute_profile_c1.py` got an optional `out_dir` (default unchanged). Run 2002-2025: exit 0, log `AEResults/aelogs/rossby_record_2002_2025/run.log`; per-year tables `cast_properties_<year>.parquet`, `profile_c1_californiav3_<dates>.parquet`, `yearly_band_medians.csv`, `yearly_correlations.csv` there; figures `AEResults/aeplots/rossby_record_2002_2025/fig01_wave_speed_and_radius_by_year.png`, `fig02_wave_speed_vs_heat_by_year.png` (both opened; label overlap and clipping fixed). Casts with a wave speed per year: 178 (2002, 11 floats) to 2,009 (2015, 52 floats); band 36-42N blank in 2002 (27 casts). Suite 229 passed; doc check 0 problems; ruff pyflakes rules pass.
  Results (PROVISIONAL, solver unreviewed; seasons not separated): wave speed vs Skin temperature rank correlation +0.76 to +0.93 in every one of 24 years (latitude removed +0.78 to +0.92); vs Source +0.29 to +0.87, lowest in 2014 (+0.29) and 2015 (+0.46); vs Background -0.14 to +0.53 raw, -0.11 to -0.60 with latitude removed (negative in all 24 years); vs mixed-layer depth +0.06 to +0.34; vs pycnocline depth -0.19 to +0.39. Median Rossby radius by band: 18.9-21.4 km (30-36N), 14.8-17.6 km (36-42N), 12.6-14.4 km (42-48N); no trend tested. 2015 is NOT typical for the Source and Background correlations.
- User 2026-11-15 (end of session): asked for a reminder to audit the model evaluation personally (new todo [e98c09c], top of list) and asked whether full-record heat-content maps exist (no; added to [48a9316]). Commit `b412200` holds the yearly record work.
- 16:50 stage `cv` DONE (plan step 6), exit 0, before the session closed. Verified: 34 windows in each layer; rows = folds x 9 models exactly (Skin 1,511 folds / 13,599 rows; Source 1,515 / 13,635; Background 1,500 / 13,500); 0 failed fits; 0 duplicate rows. `finish_redo.sh` now running `checks`, then plots, maps, test suite (not yet confirmed finished).
- User asked what "rank correlation" and "latitude removed" mean (explained) and for a README beside the plots: wrote `AEResults/aeplots/kernel_redo_2015/README.md` (how to read each figure, which function in `12_ae_kernel_redo_plots.py` draws it, which driver stage writes each input table, drawn/checked status). Pending-figure descriptions say what the code is designed to show; update the status table and line numbers once fig01-07, 09, 10 are drawn and inspected. The folder is gitignored, so the README is local only.
---

## 2026-11-14 — [a78a109] User corrections recorded; todo reordered (end of session)

- User corrections: (1) kernels ARE the trend method (kernel -> OHC maps per layer -> layer warming -> compare trends); Claude had asked whether kernel work was worth it. (2) km only, never degrees. (3) give full file paths, not "the Source figure".
- Recorded: lesson #14 in `AE_claude_lessons.md`; new "Kilometers only" hard-won rule in `CLAUDE.md`; memory `feedback_units_km.md` + MEMORY.md line.
- Todo order per user ("This goes top of the to do list for next time"): #1 snapshot fix review + 6 open decisions [3b7f1d2]; #2 show 2015 results [5c2e9b7]; #3 Docker + uv [01ff63f] (moved up, user: "can come up high"); #4 remaining provenance fixes [a78a109]. CONTEXT.md matches.

## 2026-11-14 — [a90c2e7] Snapshot code fix: real fitted kernel, fit window, km (user order; plan `.claude/plans/snapshot-real-kernel-fix-plan.md`)

- User picks (AskUserQuestion): move rebuild code to ebus_core; refuse 2D results with an error. Baseline suite 177 passed.
- Step 1 done: moved `MapGrid`, `window_slice`, `build_matern_model`, `build_gibbs_model`, `ocean_mask`, `make_map_grid`, `predict_maps` verbatim to new `ArgoEBUSCloud/ebus_core/fitted_kernel_maps.py`; `plot_real_kernel_maps.py` imports them back. ruff clean; `test_real_kernel_maps.py` 15 passed unchanged.
- Step 2 done: `ArgoEBUSCloud/test_kriging_snapshot.py`, 8 tests (matches `predict_maps` on the 45 d fit window for both kernels, only window bins drawn, 2D results / unknown kernel / Gibbs without params raise, km title, <10 bins -> None). RED: 8 failed (TypeError on old signature).
- Step 3 done: rewrote `plot_kriging_snapshot` (`argoebus_gp_physics.py:1806-1945`): keyword-only `kernel_type`, `window_size_days` (no default), `gibbs_params`; dropped `feature_cols`, `target_col`, `time_col`, `units_label`, `time_epoch`; real kernel via `predict_maps`, window centre, full-layer grid, ocean-only color limits, title with scales in km and real window dates. Lazy import avoids a circular import. GREEN: 8 passed. (First splice attempt silently did nothing: `conda run` drops heredoc stdin; redone from a script file, anchors asserted.)
- Step 4 done: `05_ae_update_tomatern0.5.py:188` passes `kernel_type`, `window_size_days=45`, `gibbs_params`; docstring line 85 updated. 03/04/06 untouched (now fail at the call, user choice).
- Step 5 verify: full suite 185 passed (177 + 8); ruff clean on all changed files; ast check: every def in changed code has docstring + full type hints; 05 module imports. NOT done: real-data snapshot run (S3), commit. User review list in todo [3b7f1d2].

## 2026-11-14 — [a78a109] Deleted degree-unit diagnostic PNGs and 2 docs images; public page fixed (user order)

- Deleted 61 `AEResults/aelogs/**/anisotropy_*.png` + 61 `lat_lon_evolution_*.png` (untracked, unrecoverable), and git-tracked `docs/images/ohc_kriged.png`, `docs/images/anisotropy_source_layer.png` (restorable with git).
- `docs/index.html`: "leave-one-out" -> "train/test split" (section sub, stat card, overlay alt + caption); removed the two image blocks for the deleted files. `README.md`: removed `ohc_kriged.png` block, alt text -> train/test split. Verified: grep finds 0 "leave-one-out"/deleted-image refs; HTML parses.
- NOT changed, flag to user: index.html stat cards still claim Std Z "≈1.0" (tuned on test bins) and anisotropy ">1.0 CUC fingerprint".
- Results of [5c2e9b7] saved to `argo_claude_actions/2026-11-14_matern_vs_gibbs_2015_results.md`; CONTEXT.md says show it first next session.

---

## 2026-11-14 — [5c2e9b7] Full 2015 Matern vs Gibbs comparison from existing audits (read-only, no refit)

- User order: "full analysis of how matern vs gibbs goes in 2015, first thing." Ran `compare_kernels.py` (unchanged) + scratch `matern_gibbs_2015_summary.py` (scratchpad, not kept). Runs: Matern `_3dmatern_w45_3dmatern_w45`, Gibbs `_timelsfix` (Background also `_timelsfix_d1500`). 34 windows/layer, ~185 bins, ~37 floats.
- RMSRE median Matern/Gibbs: Skin 4.25/3.71% (Gibbs lower 24/34, HLN-DM two-sided p=0.0072); Source 3.05/2.63% (24/34, p=0.075, bootstrap CI includes 0: NOT significant two-sided); Background d1500 2.50/1.98% (31/34, p=3.4e-6).
- `compare_kernels.py` flaws: Source verdict "SUPERIOR p<0.05" uses the one-sided p; Background uses the superseded 700 km d_0 run, not `_d1500`. Not fixed.
- Std-Z: Gibbs 0.96-1.02 median, never >2; Matern >2 in 5/3/4 windows, all with noise 8e-05 (calibration ran out of steps). Std-Z tuned on held-out bins, so not independent.
- Unresolved params: Matern time ls at 45 d bound 34/34 all layers; Gibbs time ls at 200 d bound 32-34/34. Gibbs d_0 Background at bound 20/34 (700) and 10/34 (1500). Gibbs anisotropy at 1.0 in 9-16/34. Gibbs l_min/l_max fixed at 100/400 km; Matern fits 570-970 km median (km converted at 39N).

## 2026-11-14 — [a78a109] Deleted RBF-proxy snapshot images (user order)

- Deleted all 55 `AEResults/aeplots/snapshot_*` folders (1,784 PNG + 1 Zone.Identifier, 346 MB) and `AEResults/aeplots/august2015_ohc_kriged_california_..._d0_100.png`. Untracked in git, unrecoverable. User: "delete every fucking image that is wrong."
- Verified: 0 `snapshot_*` entries remain. Saved km-only rule to memory `feedback_units_km.md`.

---

## 2026-11-14 — [a78a109] Provenance audit of plots/CSVs: trace done, findings below, nothing fixed

- Method: listed every artifact in `AEResults/` and `docs/images/`, grepped every `savefig` / `to_csv` / `to_parquet` / `to_pickle` call, read `analyze_rolling_correlations` (`argoebus_gp_physics.py:1357-1801`), `plot_kriging_snapshot` and the call at `05_ae_update_tomatern0.5.py:187`. No image was opened.
- Counts: 55 snapshot folders with 1,784 PNGs; 306 PNGs, 71 audit CSVs, 58 pickles in `aelogs`.
- Snapshot maps: all from `plot_kriging_snapshot`; fixed RBF kernel built from fitted scales (Gibbs gets a representative scale at median coast distance, `:1763-1769`); call omits `window_size_days`, so default 90 d slice vs 45 d fits; 2D lat/lon only, time dropped. Misleading.
- Audit CSV scores: fitted with real Gibbs / matern0.5 / rbf kernels (`:1532-1671`). Same seed 42 gives same hold-out bins for both kernels on the same window. But the calibration loop (`:1690-1723`) rescales noise until std_z in [0.9, 1.1] measured on the held-out bins, then reports std_z and RMSRE from that same set. So Z-score is largely forced, not an independent check. Unverified: how the "calibration spread 10x tighter" claim was computed.
- Anisotropy: Matern ratio = lat/lon scale in degrees (`:1772-1782`); Gibbs ratio = lat/lon in km (bounds 1.0-4.0). Not comparable (factor cos(lat), about 0.82 at 35N).
- `05_ae_rmsre_optimization.py` variants C0-C5: all matern0.5 on 2015 Skin; variants picked by RMSRE on the same single hold-out.
- `vertical_delta_analysis.py`, `d0_*`: use audit CSVs only (anisotropy, d_0, Z, RMSRE per layer). No OHC trend or warming computation in that file (grep for ohc/trend found none; did not search the rest of the repo).
- `03_ae_inspect_data.py:~225` trend plot labels y-axis "J/m", should be J/m³ (`ohc_per_m`). Not fixed.
- Not kernel-dependent, not traced in detail: float census, float paths, Holte, Rossby profiles, c1.
- Unverified: temperature zero point behind RMSRE relative error; whether `docs/images/ohc_kriged.png` and `anisotropy_source_layer.png` are copies of snapshot/aelogs images; cv_details pickles empty beyond 6 runs checked.

---

## 2026-11-14 — [a90c2e7] Snapshot plot units fixed, RBF-proxy caveat documented

- `plot_kriging_snapshot` (`argoebus_gp_physics.py:1806`): default units label J/m² -> J/m³ (signature comment, label setup, colorbar comment). Docstring now states the map uses an RBF kernel built from the fitted length scales, not the fitted Matern or Gibbs kernel, and points to `plot_real_kernel_maps.py`.
- Not changed: the RBF proxy itself. Real-kernel maps already exist (`2d50e57`).
- Evidence: full suite 177 passed from repo root (same as baseline); no test referenced the function or `units_label`; `ast` check: docstring and hints present.

## 2026-11-14 — Backfilled hex IDs on 11 active todo entries

- IDs: Docker + uv [01ff63f], `profile_pull` [0a434b0], Rossby-radius kernel [a69efb5], d_0 identifiability [72333ab], ingest loose ends [cdd06c5], engine tests [e66a2df], LinkedIn post [f03d5dc], portfolio update [b93bf47], seasonal anisotropy [cf98940], multi-year vertical sandwich [8aca047], SST cross-validation [d6a356b]. Checked unique against both files. Superseded spatial-pilot entry skipped.
- User ordered it; global `~/.claude/CLAUDE.md` rule changed from "new items only" to "every active item carries an ID".

---

## 2026-11-05 — [4bd0c8a] Drafted test-gap plan; user saved it for later, not approved

- Plan: `.claude/plans/test-gaps-compare-kernels-cli-plan.md`. No code changed.
- Evidence: CLI tests `-k cli` gave 8 passed from repo root and 7 failed from inside `ArgoEBUSCloud/`. `aebus_cli.py:31` default registry is cwd-relative, so the plan sets `cwd=` instead of anchoring the script path. `statsmodels` is absent from `ebus-cloud-env`.
- Flagged in `dm_test`: the HLN factor uses h = lag; from memory, the paper uses h = lag + 1. It uses Bartlett weights, not equal weights. Not fixed.
- LOFO question from user: found unused LOFO code (`argoebus_gp_physics.py:408`, `:692`, `LeaveOneGroupOut` on `float_id`). Found that the portfolio page says "leave-one-out" for the random 90/10 split (`docs/index.html:257`). Both added to todo [6b2f0d1].

---

## 2026-11-03 — [a31ca61] Pushed Rossby branch to GitHub for the first time; committed talk doc, real-kernel map code and notes

- User had not realized the branch was local only. Pushed on request: 31 commits, repo is PUBLIC, no PR. Remote matched local at 600961d.
- User then asked to push the rest. Reviewer names stay in the public logs and talk doc; user was told.
- Evidence: pattern scan for credentials found none, no blobs over 50 MB, `test_real_kernel_maps.py` 15 passed.
- Left local on purpose: `docs/presentations/AlbionGroupPresentation/` (third-party figures, rights unchecked), other untracked plans, `ae_plans/`, `.claude/skills/` extras.

---

## 2026-11-03 — [a41d7c6] Applied literature-check edits to talk doc, except the hypothesis line

- User approved all talk doc edits except line 32. Line 32 keeps "Our hypothesis: water below the mixed layer is warming far faster than expected." Do not re-propose without new reason.
- Applied: lines 30 and 31 plus matching candidate bullet, Garcia-Reyes entry and check 3, new check 9 (seasonal timing), new "Motivating literature" section. Todo [cbd63ca] updated.
- Section has six papers, not the four Claude described when asking: the original proposal also named Zaba 2020 and Jacox 2015. User told.
- Correction: Claude told user the pasted paper text was gone after `/clear`. It is in session transcript `a0c96dd7-17cf-41d2-909f-8a245e2e3b0e.jsonl`. Section and quotes come from there; quotes checked against pasted text. Not checked: Zaba and Jacox beyond abstracts.
- Dropped by user: `ae_utils.py` region-bound comments (lines 24, 43, 51, 60) stay as they are ("I'm not worried about the bounds"). Do not re-raise.
- Global CLAUDE.md "Refer to tasks by ID" left as is. User: it means track by stable ID rather than list number; Claude must still explain the task.

---

## 2026-11-03 — [e2b58f4] User settled todo order for stratification study and coarser-window test

- Stratification study [c7e41a9] stays below per-profile c1 [98b22bd] and the M1-M8 literature check [7b1e4c8], above Docker + uv. User agreed with Claude's recommendation.
- Coarser-window test [1576f9e] moved next to real k-fold + LOFO [6b2f0d1], since comparing window lengths needs holdout that does not leak.
- User correction: hex codes are not human-friendly. Recorded as lesson #13, a CLAUDE.md rule, and a memory.

---

## 2026-11-03 — [1a961b2] Saved presentation feedback: coarser time windows, VIIRS SST, spice and density

- User relayed feedback from Paban Bhuyal and Albion Lawrence. Recorded in `docs/presentations/2026-11-02-ebus-physics-and-warming-story.md`, section "Presentation feedback, 2026-11-03", with Claude's notes kept separate. No analysis started. User asked for coarser-window test: todo [1576f9e] added, position not set. VIIRS and spice not added as todos.
- VIIRS record length and cloud gaps are from memory, marked to verify in the doc. "Better than OISST" not checked.
- User added lead: Jorn Callies, temperature from seismographs. Logged under todo [5890881] and in the doc. Citation and method are from memory, marked to verify.

---

## 2026-11-03 — [6ad2e90] Reviewed GPR, heat content and validation code with user; flagged issues for user check

- Explained GPR, optimized parameters, LML, heat content and validation from code. No pipeline code changed.
- Evidence: scratch runs on synthetic data confirmed `ohc_per_m` ratios (0.90 / 0.96 / 0.98) and Gibbs refit behavior. Duplicate-bin risk not checked. Logged as todo [b3f6d21] for user to check.

---

## 2026-11-03 — [d4a17f3] Feasibility check: real Matern and Gibbs maps can be rebuilt without refitting (plan awaiting approval)

- Existing snapshots are not kernel-true: `plot_kriging_snapshot` uses fixed RBF for all kernels (`argoebus_gp_physics.py:1941`), Gibbs scales reduced to window-median coast distance (`:1763`), 90 d slice vs 45 d fit (default `:1814`, call `05_ae_update_tomatern0.5.py:187`).
- Evidence: replayed all 204 fits (34 windows x 3 layers x 2 kernels, californiav3 2015) from audit CSV values, `optimizer=None`, pipeline split. Worst |dRMSRE| 3.88e-15, |dStdZ| 1.19e-11, 0 bin-count mismatches. CV pickles are empty. Read-only; S3 reads of 3 existing parquets. Probe was a scratchpad script, not kept.
- 0.25 deg grid (5,040 cells): fit + predict 0.04 s Matern, 0.11 s Gibbs on one Source window.
- Found: `ohc_per_m` is J/m^3 (`argoebus_thermodynamics.py:287`), but existing snapshot colorbars say J/m^2. Not fixed.
- Bounds: Matern time scale at its 45 d bound in 34/34 windows, all layers. Gibbs at 200 d in 34/32/32 of 34. Median noise Matern 0.0009-0.0027, Gibbs 0.016-0.027.
- Plan: `.claude/plans/real-kernel-comparison-maps-plan.md`. APPROVED by user, scoped to August 2015 (3 figures): "Just do this for 1 month, August 2015." Pipeline baseline 162 passed.
- Ruling: D1 = all bins in window, user did not choose; recommended option; if wrong, one-line change to use the training split.
- Ruling: no worktree or ledger dir: CLAUDE.md forbids new branches and logs here; cost if wrong: none for a single-session run.
- Task 1 done: `plot_real_kernel_maps.py` rebuild + replay gate; `test_real_kernel_maps.py` RED on missing module, then 5 passed.
- Task 2 done: grid, ocean mask, real-kernel prediction, shared limits; RED, then 11 passed.
- Task 3 done: figure + entry point; RED, then 15 passed. Real run exit 0: 3 PNGs in `AEResults/aeplots/kernel_compare_maps/`, replay CSVs in `AEResults/aelogs/kernel_compare_maps/`, gate passed. Window day6072, 2015-07-26 to 2015-09-09. Inspected all 3 figures.
- Task 4 done: 0 missing docstrings/hints (ast), ruff clean, full suite 177 passed (162 + 15). Not committed.
- Findings at this window (Matern/Gibbs): RMSRE Skin 4.22/3.50%, Source 3.07/3.24%, Background 2.51/1.46%. Std-Z Skin 5.77/1.00, Source 5.14/1.02, Background 0.80/0.76. Gibbs d_0 366/138/774 km.
- Matern Std-Z near 5 is an outlier: year medians 0.86/0.87, Std-Z > 2 in 5/34 and 3/34 windows. Its noise 8e-05 equals the 1e-5 lower bound doubled 3 times (`argoebus_gp_physics.py:1599`, `:1710`, default `max_adjust_steps` 3), so calibration likely ran out of steps. Showing only this window flatters Gibbs calibration.
- Correction: told user Gibbs noise is about 10-25x Matern; medians give about 6-26x. Fixed in module docstring.
- Ruling: replay plotted window only, all 204 proven in feasibility check; cost if wrong: none, gate still guards each drawn window.
- Ruling: self-review instead of the independent reviewer offered to user: no explicit subagent request and scope shrank; cost if wrong: author blind spots remain, user told and can ask for one.
- Correction: the Std-Z table given to user omitted that `auto_calibrate` tunes noise on the same held-out bins (`argoebus_gp_physics.py:1690-1723`), toward 0.9-1.1. So Std-Z is not independent, RMSRE not fully either, and Gibbs near 1.0 is partly by construction. Already logged 2026-10 ([00b7c86]); Claude missed it when reporting.
- CV inventory for these runs: one random 90/10 split per window only; `cv_details` pickles empty in 6/6 (`:1477`, never filled); no k-fold or LOFO outputs under `AEResults/`. August window: 191-192 bins, 35 floats, median 5 bins per float. Follow-up todo [6b2f0d1].

---

## 2026-11-03 — [a41d7c6] Literature check on what motivated the stealth warming story; stratification priority raised

- User pasted full text of Bustos et al. 2024, Garcia-Reyes et al. 2023, Xiu et al. 2018, Meinvielle & Johnson 2013. Not yet in story doc; proposed doc edits and line 32 rewording await user approval. Proposed line 32: "SST alone can't separate these explanations. Argo can measure the subsurface part: has Source water warmed, is it spiciness or heave, and has stratification changed?" Other proposed edits: line 30 "in fall everywhere, and in summer in central and equatorward California"; line 31 add offshore warming and advection from south; line 79 + check 3 mark Garcia-Reyes read in full with attribution and GLS caveats; new check on seasonal timing; new "Motivating literature" section; correct "Frontiers 2024" comments at `ae_utils.py:24,43`.
- Garcia-Reyes 2023: SST only, likely origin per user ("sounds familiar") and timing, 0 archive hits. California "does not qualify as a thermal refugia year-round", but contraction is fall everywhere, summer central/equatorward, none in spring; authors attribute it mainly to heatwave + El Nino. Annual equatorward result: GLM p = 0.009, GLS p = 0.103.
- Bustos 2024: SST changes only on selected cold-event days, spring/summer only. Bounds 130-110W, 20-50N; `ae_utils.py:24` "aligned" comment is wrong beyond the west bound (not fixed).
- Xiu 2018: RCP8.5 model on nutrients. Surface warming deepens isopycnals, so fixed-depth Source can warm without undercurrent heat.
- Meinvielle 2013: undercurrent spiciness up, oxygen down, 1980-2012, density surfaces, slope. No heat trend or SST link; may be multidecadal. Upwelled water ~100-200 m, between Skin and Source.
- Project history: first commit 2025-12-05 "FailedRegufiaProject". No warming-trend result found; `vertical_delta_analysis.py` covers 2015 fit diagnostics only.
- Storyboard issues: "Zaba et al. (2021)" unmatched (likely 2020), Meinvielle cited for wrong layer. Antigravity report "confirms" claim is an overclaim (M8 in [7b1e4c8]).
- Added todo [c7e41a9] (stratification study) and [e2b58f4] (position question, top priority next session).

---

## 2026-11-02 — [8f38092] Recorded user's EBUS physics + warming story for presentations

- Wrote `docs/presentations/2026-11-02-ebus-physics-and-warming-story.md` (user's verbatim text, slide-order version, sources, open checks) and memory `project_presentation_story.md`. Not committed.
- Evidence: Jeevanjee 2023 (Am. J. Phys. 91, 731) Sec. VII.A read directly: Eqs. 36-37 give 3 yr / 700 yr; reproduced 3.17 / 696 yr. Paper has 0 text hits for upwelling, thermocline, SST.
- McCreary et al. 1987: abstract only. Philander and Yoon 1982, Suginohara 1982, McCreary 1981: from memory, unverified, marked so in doc.
- Open checks moved to todo [cbd63ca]; user OK'd its position.
- User confirmed meaning of SST premise: cold anomaly weakened. Doc section 4 and memory updated.
- Correction: "no source" for SST premise came from a narrow grep that skipped `AE_LLM_Research/`. User asked about old Gemini chats. Searched exports, `~/.gemini/tmp/`, `~/snap/antigravity-cli/`. Trail found at `Gemini-Ocean Refugia Project Continuation.txt:1602`, no paper named; Jeevanjee 0 hits. Doc checks 2, 3, 4, 6 updated.
- User asked if wind weakened. Literature: long-term strengthened or flat, varies by latitude and dataset. Evidence: Bograd et al. 2023 read directly, Di Lorenzo et al. 2005 and Quilfen et al. 2021 abstracts, Garcia-Reyes et al. 2023 via summarizing fetch. Saved as doc section "Wind and the cold anomaly". User approved new section 4 wording.

---

## 2026-10-26 — [98b22bd] c1 over 0-1000 dbar (plan `.claude/plans/rossby-c1-0-1000-plan.md`, approved 2026-10-26)

- Decisions (user): D1 = (a) 0-1000 dbar; negative N^2 KEPT + diagnostics (lesson #11 after user correction); Step 2b manual review of module + tests;
  Antigravity literature checks [7b1e4c8] become #1 once this plan finishes.
- Pre-plan facts (read-only): 2,170 profiles; 2,009 reach >= 990 dbar, 1,792 >= 1000, 710 >= 1990. Scratch `neg_n2_check.py`: eigh(B=diag(N^2), A=-D2) gives
  constant-N c1/c2 1.5916/0.7958 vs exact 1.5915/0.7958; 40 m unstable band: c1 1.5901 kept vs 1.5905 clipped.
- Step 0 DONE: todo reordered ([98b22bd] top, [7b1e4c8] next, Docker + uv after), plan marked approved.
- Step 1 DONE: `ArgoEBUSCloud/test_baroclinic_modes.py` written (10 tests: constant N modes 1-2, exponential N^2 vs exact Bessel root on uniform
  and Argo-like uneven levels, no-clip regrid, negative band kept, diagnostics hand-computed + all-stable, table reach/Rd/columns, inversion recorded).
  T3 uses exponential N^2 (exact Bessel solution) instead of constant N, which would pass the uneven-grid check trivially. Evidence: collection fails
  with `ModuleNotFoundError: ebus_core.baroclinic_modes` (expected before Step 2).
- Step 2 DONE: `ArgoEBUSCloud/ebus_core/baroclinic_modes.py` written (n2_on_uniform_grid, baroclinic_speeds, c1_wkb, negative_n2_diagnostics,
  profile_c1_table). Evidence: 10/10 new tests pass; full suite 152 passed (142 + 10); ruff 0.6.9 clean; ast check: every function has docstring + hints.
  Margins (scratch `c1_numbers.py`): constant N c1 1.5916 vs 1.5915, c2 0.7958 vs 0.7958; exponential N^2 eig 1.2396 vs Bessel 1.2396; regridded from
  Argo-like levels 1.2399 (+0.024%); WKB 1.1687 = closed form, WKB/exact 0.943 (WKB 5.7% LOW here; relevant to M3, Chelton's "+6.5%").
  Deviation from plan text: `baroclinic_speeds` default n_modes = 1 (plan said 2; table needs only c1; tests pass n_modes=2 explicitly); grid arg named `depth`.
- UNEXPECTED (reported to user at Step 2b, not changed): dense `scipy.linalg.eigh(B, A, subset_by_index)` takes ~1.1 s per 0-1000 m solve, 2.8 s at
  0-2000 m (16 cores, no thread env vars set). Scratch `solver_bench.py`: sparse `eigsh(B, k, M=A, which='LA')` gives the same c1/c2 (max rel diff 4e-14 /
  7.5e-14) in 2.7 / 3.0 ms. Swap awaits user OK.
- User (2026-10-26): add sparse as an ALTERNATIVE (keep dense), test it, save results; user reviews both. Plan Step 2a added.
- Step 2a tests DONE: known-answer tests parametrized over solver dense/sparse; new: dense-vs-sparse agreement (indefinite N^2, 1000 + 2000 m,
  rtol 1e-8), unknown solver -> ValueError, table sparse == dense. Evidence: 14 failed (TypeError: unexpected kwarg 'solver'), 5 passed (expected).
- Step 2a code DONE: `baroclinic_speeds(..., solver="dense"|"sparse")` (default dense; sparse = eigsh which="LA", M=A; unknown -> ValueError; results
  sorted fastest-first for both), `profile_c1_table(..., solver=...)` passes it through. Evidence: 19/19 new tests pass; full suite 161 passed (142 + 19);
  ruff clean; ast docstring/hint check clean on module, tests, review script.
- Results saved: `AEResults/aelogs/c1_solver_review_2026-10-26/` (gitignored): README.md, pytest outputs, `compare_c1_solvers.py`, solver_comparison.csv/.txt.
  Dense vs sparse rel diff <= 6e-14 on all 5 cases; dense 0.94-0.99 s (1000 m) / 2.4 s (2000 m) vs sparse 2.4-2.7 ms.
- User: "if the tests are that close, default to sparse." DONE: default solver = "sparse" in `baroclinic_speeds` + `profile_c1_table`; test
  `test_default_solver_is_sparse` written first (failed: AssertionError baroclinic_speeds), then passes. Evidence: 20/20; full suite 162 passed; ruff clean;
  ast check clean; review folder pytest outputs + README refreshed.
- NOW AT STEP 2b: waiting on user's manual review of both versions. No driver, no real-data run.
- User asked what "driver and real 2015 run" meant: plan Step 3 (`compute_profile_c1.py` on 2015 profiles.parquet), not a second review. Blocked
  only by Step 2b.
- End of day: user asked to log + commit. Fresh evidence before commit: 20/20 new tests, full suite 162 passed, ruff clean. Committed module,
  tests, plan and logs on feat/rossby_deform_radius_gp; not pushed. Other untracked files (old plans, skills, ae_plans/) left out.

---

## 2026-10-26 — [7b66a68] AGU26 poster CANCELLED (user: can't present)

- Todo item [7b66a68] removed. Plan files kept, not deleted: `.claude/plans/if-i-wanted-to-velvet-deer.md`, `ae_plans/2026-10-15_agu2026_poster_story_and_work_plan.md`.
- Its code findings still stand and are not AGU-specific (see [00b7c86] below): snapshot PNGs are a 2D RBF proxy, `auto_calibrate` tunes Std-Z on the test split, no LOFO in the 3D path.
- Docker + uv migration restored to PRIORITY 1 (it was bumped to 2 only by [7b66a68]).
- New todo [5890881]: future data sources = Argo + OISST + CUGN hybrid; user to look into other sources.

---

## 2026-10-15 — [00b7c86] AGU26 story outline + work plan written (planning only, no code)

- User asked what story to tell at AGU26. Outline agreed over 3 rounds: GPR on Argo, Blob case study, three layers, Matern -> Gibbs -> Rossby as kernel attempts.
- Work plan written: `.claude/plans/if-i-wanted-to-velvet-deer.md`, copy at `ae_plans/2026-10-15_agu2026_poster_story_and_work_plan.md`. Todo top item [7b66a68].
- Verified while scoping: 2010-2020 Gibbs audits give median RMSRE 4.2/3.2/2.3% and Std-Z 0.97/0.96/0.92 (Skin/Source/Bg, 378 windows each); anisotropy pinned at its 1.0 lower bound in 59/33/46% of windows.
- Found: `plot_kriging_snapshot` maps are a 2D RBF proxy, not the fitted 3D posterior; `auto_calibrate` tunes noise on the test split, so Std-Z is not independent; `cv_details` pickles are empty; snapshot colorbar says J/m^2 but `ohc_per_m` is J/m^3; per-bin float ID is `first` (LOFO grouping approximate).

---

## 2026-10-12 — [4b72c17] Lint-sweep leftovers resolved (user decisions)

- `ebus_core/argoebus_plotting.py` (unused duplicate): user said leave it. No change.
- `08_ae_diagnose_density.py`: restored `n_bins` (unique lat/lon/time bins, deleted as F841 in 134ce90). It is now printed ("Unique 3D Bins") and returned in the dict, so it shows in the comparison summary.
  The docstring now separates `n_rows` (parquet rows) from `n_bins`. Evidence: scratch check with a stubbed `pd.read_parquet` (3 rows, 2 bins) gives n_rows 3, n_bins 2, n_floats 2;
  ruff clean; pytest 142 passed (repo root).
- Pre-existing, not changed: the "Bins/10d" stats count rows per time_bin, not unique bins.
- [4bd0c8a] (compare_kernels tests + `__file__`-anchored CLI paths): user approved the direction; scheduled for next session.

---

## 2026-10-12 — [e9e1713] Lesson #10: verify definitions by parsing, not text search

- Self-caught error in [e4b07a2]: a substring check matched commented-out nb4 cell-3 code, so the user decided on a false premise. Related slip: a wrong "has tests" claim in the `compare_kernels.py` docstring.
- Added lesson #10 to `AE_claude_lessons.md` and a matching Hard-Won Rule line in `CLAUDE.md` (user approved).

---

## 2026-10-12 — [e4b07a2] Lint audit + plan + checkpoint (no lint edits yet)

- Repo has no linter config, no CI, no linter in `ebus-cloud-env`. Ran `uvx ruff@0.6.9 check` (defaults, read-only), excluding `.worktrees,.git-backup,ArgoData,AEResults`:
  250 hits / 30 files (F401 83, F541 63, E402 31, F811 24, E701 16, F821 15, SyntaxError 12, E703 3, F841 3) + 9 W605.
- Real NameError bugs found (F821): `ConvergenceWarning` unimported (`argoebus_gp_physics.validate_moving_window`), `raiseKeyError(` (gp_physics:1885, plotting:118),
  `stats` unimported (`plotting.plot_physics_history`), `run_id` undefined (`03_ae_inspect_data.py:128`), same 5 in root `ArgoGPR.py`, nb4 cells 8-10 use commented-out vars.
- User decisions: scope D (everything), include W605, full docs on 19 touched functions, nb4 = uncomment cell-4 defs, no ruff config (Docker + uv).
- Plan: `.claude/plans/before-you-dive-into-concurrent-robin.md` (DRAFT, awaiting approval). Checkpoint commit + tag `pre-lint-2026-10-12` made at user request
  (includes last session's uncommitted docs: CONTEXT, GEMINI, file structure, claude + gemini action files).
- Plan APPROVED by user 2026-10-12. Step 0.4 baseline: ruff 259 hits (250 + 9 W605), saved to scratchpad `ruff_baseline.txt`;
  pytest **142 passed** when run from repo root (`pytest ArgoEBUSCloud -q`). From inside `ArgoEBUSCloud/` 7 CLI tests fail: they call
  `ArgoEBUSCloud/aebus_cli.py` root-relative (`test_mlops_foundation.py:1091`). Not a code bug; plan updated to run pytest from root.
- **Step 1 DONE (F821):** `from sklearn.exceptions import ConvergenceWarning` added to `argoebus_gp_physics.py` + `ArgoGPR.py`; `import scipy.stats as stats`
  added to `argoebus_plotting.py` + `ArgoGPR.py`; `raiseKeyError(` -> `raise KeyError(` (gp_physics:1886, plotting:119, ArgoGPR:1302);
  `03_ae_inspect_data.py:128` `run_id=config['run_id']`. nb4: Claude's first claim that cell 3 defines `df_argo_january/february` was WRONG
  (cell 3 is commented out too; a substring check matched the commented line). User re-decided: cells 8-10 repointed to `df_argo_shallow`.
  Evidence: ruff F821 0 hits (only Step-2 SyntaxErrors left); import smoke resolves `ConvergenceWarning`/`stats.norm` in all 3 modules; pytest 142 passed.
  Commit f6a955c.
- **Step 2 DONE (notebook syntax):** nb1 cell 12 dedented to column 0 (was 3-space prefix + one 4-space comment), loop body 4 spaces;
  nb2 cell 13 stray trailing `"` removed from `plt.title(...)`. Evidence: ruff 0 SyntaxError, `json.load` OK on both.
  Total hits 259 -> 245: the nb2 parse error had hidden 13 hits in cells 13-15; they surface now and go to Steps 3-5.
  Commit bd9701a.
- **Step 3 DONE (.py autofix):** `ruff check --fix` (safe fixes only, `*.ipynb` excluded): 120 fixed in 23 tracked files (F401, F541, F811), 42 .py hits left for Steps 5-6.
  Pre-check: all 28 hit files are git-tracked (ruff also respects .gitignore). Hand review of removed imports: no `import *`; only module aliases
  in repo are `ag` (ArgoGPR) and `ahdc` (Collater), and neither reaches a removed name; `ManifestCollisionError` is imported from `manifest` everywhere else.
  Evidence: py_compile OK on 23 files; ebus_core + ArgoGPR import OK; pytest 142 passed. `ArgoHeatContentDataCollater` does not import in
  `ebus-cloud-env` (no `argopy`, same at the tag) but imports OK in the `oceanography` env.
  Commit 79edac4.
- **Step 4 DONE (notebook autofix):** `ruff check --fix` on the 5 notebooks: 65 fixed (F401, F541, E703; notebook E402 hits vanished with the removed imports).
  Evidence: JSON compare vs HEAD shows only cell `source` changed (cell count, outputs, execution counts, metadata identical) in 2/5/8/3/2 cells.
  Left 3: nb1 cell 14 E701 (Step 5); nb2 cell 12 F821 `times` (2 hits). It was already there, hidden by the nb2 parse error until Step 2:
  cell 12 uses `times` defined only in later cells 13/15 (out-of-order execution).
  Commit 6d38edb.
- **Step 5 DONE (manual):** nb2 cell 12 (`np.where((times...` one-liner) moved after cell 13 (user choice; JSON round-trip verified byte-identical first).
  E701: 16 one-line `if`s split (gp_physics 7, ArgoGPR 7, Collater 1, nb1 cell 14 1). E402: 24 `# noqa: E402` via `ruff --add-noqa`
  (gp_physics 3 pilot-section imports, test_mlops_foundation 21), same form as `aebus_cli.py:27`. F841: removed `n_bins` (+ its comment;
  `08_ae_diagnose_density.py`, was computed but never reported), `phys_scale_y` (gp_physics:784, ArgoGPR:401; real uses elsewhere keep their own assignment).
  Evidence: `ruff check` (default rules, whole repo) **All checks passed!**; py_compile OK; imports OK; pytest 142 passed.
  Commit 134ce90.
- **Step 6 DONE (W605):** 9 invalid escapes in 8 matplotlib LaTeX labels (`$\sigma$`, `$\ell$`) -> `r"..."` / `rf"..."` (gp_physics, plotting, ArgoGPR,
  vertical_delta_analysis, nb3). The `--diff` preview showed no other escapes in those strings, so the label text is unchanged.
  Evidence: ruff defaults + W605 **All checks passed!**; compile with `-W error::SyntaxWarning` OK; nb3 json OK; pytest 142 passed.
  Commit bc449f7.
- **Step 7 IN PROGRESS (docs + hints):** touched set recomputed from `git diff pre-lint-2026-10-12..HEAD`: 18 fns (not 19; `ArgoGPR.plot_physics_history`
  body was never changed, its `stats` fix was a module import). DONE so far: 00 `list_s3_datasets`, 02 `run_cloud_pipeline`, 03 + 05_update
  `run_diagnostic_inspection`, 04 `run_matern_comparison`, 05_rmsre `run_rmsre_optimization` (docstring notes it now runs C1-C5, not 4),
  08 `diagnose_density` + module docstring, 09b `print_domain_recommendation`, test `test_run_analysis_dispatches_to_existing_function`
  (added `from pathlib import Path  # noqa: E402` beside it: annotations are evaluated at def time and the module's Path import comes later).
  Mid-check: ruff clean, py_compile OK, pytest 142 passed.
- **Step 7 DONE:** root files: ArgoGPR (`generalized_cross_validation`, `validate_moving_window`, `produce_kriging_map`,
  `analyze_rolling_correlations`, `plot_kriging_snapshot`), Collater (`make_timeseries`; `load_argo_data_advanced`, whose floating pre-def
  string became its real docstring and was corrected: code keeps `pres` and adds `depth`, it does not rename PRES->DEPTH), `compare_kernels.compare_layers`,
  `vertical_delta_analysis.generate_vertical_delta_plots`. Module docstrings (WHY/STATUS/CAVEATS) on all 7: 08, gp_physics, plotting,
  thermodynamics, ArgoGPR, Collater, compare_kernels. **Wrong existing hints fixed in touched fns:** `gp_physics.plot_kriging_snapshot`
  `-> None` became `-> plt.Figure | None` (it returns fig; 03-06 save it); `gp_physics.generalized_cross_validation` `-> dict` became `dict | np.ndarray`.
  **Findings:** `argoebus_plotting.py` is imported by nothing (dupes of the gp_physics plot fns), so its NameErrors never fired;
  `compare_kernels.py` has no tests (Claude first wrote that it did, checked, corrected before commit).
  Evidence: AST audit 24 touched fns / 0 missing doc+hints / 0 touched modules without a docstring; ruff (defaults + W605) clean;
  py_compile `-W error::SyntaxWarning` OK; imports OK (ebus_core x4, ArgoGPR, compare_kernels, vertical_delta, 7 scripts; Collater in `oceanography` env);
  pytest 142 passed (incl. signature-contract test).
- **[e4b07a2] COMPLETE.** 7 commits on top of tag `pre-lint-2026-10-12`. Ruff 259 hits -> 0. Not pushed. No ruff config committed (deferred to Docker + uv).

---

## 2026-10-08 — [3c8f1a6] Todo cleanup (user request): stale entries moved here, Docker + uv made Priority 1

Full text of every removed entry is in git history of `argo_claude_actions/AE_claude_todo.md` (HEAD 1b3ab1d).
- **Docker + uv** moved to top of todo as PRIORITY 1 (user, 2026-10-08). Still not started, needs brainstorm + plan.
- **Moved out as done / superseded** (already logged in their own session entries below): Presentation slides; Gibbs post-implementation (session 17);
  RG-Gibbs kernel implementation (session 16); californiav3 Matérn baseline (session 11); MLOps Foundation + audit gaps (sessions 5-9);
  2026-04-26 HISTORICAL and 2026-04-25 / 2026-04-24 SUPERSEDED MLOps entries; 2026-09-19 MLD/N2 item (merged into the Rossby item 2026-09-20).
- **2026-04-11 RG-Gibbs directive** moved out: its blocked l(x) question was settled (sigmoid in dist_to_coast, implemented session 16).
  Its RG-climatology tasks were never built (`00_ae_rg*` absent; CLAUDE.md: pipeline does not use the RG mean). Focus-slider demo idea carried into the LinkedIn item.
- **2026-07-17 "Brief Gemini on Gibbs results"** moved out: covered by Antigravity's 2026-07-17 audit (DM test, d_0, time_ls pegged at 200 d, verdict).
  Its unanswered anisotropy lower-bound question was carried into the d_0 item [#2] as step 6.
- **Engine test coverage**: all 6 suites exist (signature drift = `test_pipeline_entrypoints_share_first_five_param_contract`, `test_mlops_foundation.py:1039`, 9a40339). Only `test_pipeline.py` is left in todo.
- **Stale notes fixed in place**: `profile_pull` "UNCOMMITTED" became commits 3f23ede / 571dd88 / 1b3ab1d; d_0 item "held uncommitted" became 5bf18b9;
  2026-09-18 loose ends lost item 1 (committed in 5bf18b9; branch `fix/restore-antigravity-hln-vertical-delta` no longer exists) and item 4 (test exists);
  Rossby NEXT SESSION item 1 marked partly done (Holte per-profile comparison).
- **Caution lines added** to the LinkedIn and github.io items: RMSRE comes from random-bin CV and is likely optimistic (HARD RULING 2026-09-20). Portfolio still says "v2: In Progress" (`docs/index.html:451`).
- Also fixed the same stale signature-drift claim in Claude's memory note `project_engine_untested`. Nothing committed this session (report, todo, recentactions all uncommitted / untracked).

---

## 2026-10-08 — [9d3f6a2] Verified Antigravity c1/MLD report; critique appended as §5 of the report (plan `.claude/plans/antigravity-made-a-plan-warm-pnueli.md`, approved)

- Report: `ae_plans/agy_research_reports/2026-10-08_argo_mld_pycnocline_and_baroclinic_modes_rossby_radius_review.md`. Read-only checks: 2015 profile parquet, `holte_compare/joined_profiles.csv`, numerical tests of the report's code, Crossref/doi.org.
- Main recommendation holds (c1 from N2(z) eigen solve + WKB; drop H1/MLD/tanh). 0-2000 dbar WKB c1 median 2.02 m/s (710 profiles reaching >=1990 dbar).
- Report code: uneven-grid matrix bug gives c1 -25% (1.905 vs exact 2.546); treats the float's deepest level as the seafloor (2015 max pres median 1200 dbar; test 1200 m float / 4000 m water gives 0.50 vs 2.55).
- Literature flags: Flierl "200-400 m" interface vs our mode-1 zero crossing median 710 dbar; Houry link 404 (1998 in URL); Chelton WKB stats unverified (PDF 403); Ji/Romero are temperature papers; split-and-merge likely Thomson & Fine 2003.
- Edit: 1 header line + §5 appended (diff vs scratchpad copy shows only those). User checklist M1-M8 = todo [7b1e4c8]; open decisions D1-D3 in §5.3.

---

## 2026-10-08 — [c4d91e7] Tanh-fit spike, window option (a) top 300 dbar (scratchpad only, nothing tracked)

- Script `tanh_fit_pilot.py` + output `tanh_pilot/tanh_fits.csv` in scratchpad. Single tanh step on sigma0, 2,170 profiles of 2015, gate dsig>0.05, 10<zp<290, 2<=delta<=100, >=5 levels within 2 delta.
- Result: gate pass 86.8% (59% Jul/Aug, ~98% Jan-May) but the fit is the WRONG feature. Median delta 69 dbar, dsig ~2.5 kg/m3, rmse median 0.084 kg/m3: tanh fits the whole top-300 m thermocline ramp, not the mixed-layer-base step. zp median 92 dbar (Jan-May 96-104, Jul-Sep 64-69); zp - Z median +23.5 dbar (corr 0.84), zp - B +48, zp - Holte dt +46.
- Worst-20 check: 5904021/153 zp 128.6 (step at 88, Holte 85.8), 5904107/126 zp 143 (Holte 88). All 20 pass the gate yet none lands near the step. Gate (n_in>=5) is meaningless when delta ~65.
- Cause: sigma0 keeps rising below the step (no lower plateau), so one tanh with free asymptote spreads over the window. 276 profiles hit delta>100 bound.
- Takeaway: option (a) as specified does not give a sharp pycnocline depth. Candidate fixes (options b/c, not tried): adaptive window ending shortly below the step, tanh + linear background term, or two tanh steps. zp as a "thermocline centre" may still suit a two-layer H1 for c1 (needs a physics call).

---

## 2026-10-08 — [b7e2a41] Investigated worst 20 Holte-vs-ours MLD disagreements (read-only, no repo code changed)

- Reordered todo: profile_pull/Holte, Rossby kernel, then Docker+uv (now #3).
- Scratch scripts (scratchpad, not tracked): `inspect_worst.py`, `scan_worst.py`. Source: `AEResults/aeplots/holte_compare/worst_profiles.csv` + 2015 `profiles.parquet`.
- Finding: 16/20 worst = ours shallower (B 16-65 dbar vs Holte 42-90). Shape: weak 0.03 kg/m3 step near 30 dbar, then near-uniform sigma0 (only +0.006..0.019 more) down to a sharp pycnocline at Holte depth (e.g. 5904021/153: sigma0 24.014@10, 24.044@31, 24.057@84, 24.109@88.6, 24.36@90). Threshold 0.03 trips on the weak step; Holte hybrid (gradient/fit) finds the real step. Not a QC or sampling bug (488-level 2-dbar profiles).
- 4/20 opposite, inspected level by level (all are weak-gradient or inverted profiles where Holte's own da_mld and dt_mld disagree, so the "disagreement" is ours vs the shallow hybrid answer):
  - 4901632/86: weak slope to ~54 dbar then sharp pycnocline 56-62; answers: Holte da 10.6, ours B 15.7, Holte dt 42.8. Real step ~58.
  - 4901667/184: sharp step 56->66 dbar (sigma0 24.175->24.70); Holte da 20.7, ours B 27.5, Holte dt 55.8 (only dt right).
  - 5904283/28: smooth gradual rise, no step; Holte da 13.5, ours B 43, Holte dt 77.6. Intrinsically ambiguous.
  - 5903601/119: 66 levels, top-20 dbar inversion (+0.036 then back) T/S compensated; ours A 17.7 trips on it; Holte 65.7.
- Conclusion: threshold MLD (ours and Holte da) is fragile on weak-gradient/barrier-layer/inverted profiles; no QC bug found. Supports fitting tanh to sigma0 (step location is robust to the weak upper slope).

---

## 2026-10-07 — `profile_pull` config kind (plan `.claude/plans/okay-i-agee-with-merry-wall.md`, approved)

- Context steps: found Holte per-profile + monthly-clim netCDFs (`mixedlayer.ucsd.edu/data/Argo_mixedlayers_{all,monthlyclim}_04142022.nc`, 317 + 115 MB, in scratchpad `holte_mld/`); disk 860 GB free of 1007 GB. Plan approved by user.
- **A1 DONE (tests first, RED):** appended ~20 tests to `ArgoEBUSCloud/test_mlops_foundation.py` (config schema, load_config dispatch + 3-kind error, hash, run_id, manifest kind, URL builder, month_ranges, fetch_month cache/retry, pull_profiles parquet+counts, run_profile_pull dispatch + collision/rerun, CLI validate/list).
  Evidence: collection fails `ImportError: cannot import name 'ProfilePullConfig'` (red as intended). Design detail fixed while writing tests: `pull_profiles(lat, lon, date_start, date_end, columns, out_dir)` is kwargs-based (no cfg dependency), `build_erddap_url(columns, ...)` takes explicit columns built by `request_columns(variables, use_adjusted)`; profile key = (platform_number, cycle_number, direction, time) as in the old script.
- **A2 DONE:** `ebus_core/config_schema.py`: `ProfilePullConfig` (fields region/date_start/date_end/variables/use_adjusted/qc/chunk/legacy_backfill/description; validators region, variables subset of pres/temp/psal, dates may be equal but not reversed) + `load_config` third branch and 3-kind error text + module docstring.
- **A3 DONE:** new `ebus_core/profile_pull.py`: `request_columns`, `build_erddap_url`, `month_ranges`, `fetch_month` (cache-skip, 3 retries, no partial file), `pull_profiles` (monthly CSV cache -> `profiles.parquet`, counts by PROFILE_KEY). Ported from the old script, not imported. Docstrings + type hints on all.
- **A4 DONE:** `ebus_core/runner.py`: `derive_run_id` early branch (`{region}_{start}_{end}_profiles`), `build_manifest` kind `profile_pull`, `PROFILE_PULL_AELOGS_DIR`/`PROFILE_PULL_DATA_DIR`, seam `_call_profile_pull`, `run_profile_pull` (force-overwrite clears aelogs + data dir; bounds from region registry).
  Evidence: `pytest -k "profile_pull or request_columns or month_ranges or fetch_month or pull_profiles"`: 22 passed, 1 failed (`test_cli_list_accepts_profile_pull_kind`, expected until A5).
- **A5 DONE:** `aebus_cli.py`: `cmd_pull` + `pull` subparser (`--registry`, `--force-overwrite`, exit 2 config / 3 collision), `validate` prints profile_pull manifest path, `list --kind` accepts `profile_pull`, docstring. Evidence: `pytest test_mlops_foundation.py test_thermodynamics.py`: **119 passed** (96 baseline + 23 new), 0 failed.
- **A6 DONE:** `configs/californiav3/californiav3_20150101_20151231_profiles.yaml`; `aebus validate` prints run_id `californiav3_20150101_20151231_profiles` + manifest path.
- **B1 DONE (real pull, ERDDAP, local, $0):** `aebus pull` 34 s. **715,942 rows / 2,291 profiles / 55 floats = identical to the 2026-09-20 exploration.** Modes D 2032 / A 250 / R 9 (88.7 / 10.9 / 0.4%, same as before).
  Outputs: `AEResults/aedata/profile_pull/<run_id>/{2015-01..12.csv, profiles.parquet (9.4 MB)}`, manifest (kind profile_pull, config hash 3c682e7d7b02, git_dirty true, base 83da32a3). Rerun -> verdict `rerun`; changed config (use_adjusted false) -> `COLLISION`, exit 3, no files touched.
  Wart found: collision message says "bump run_suffix" but `profile_pull` has no `run_suffix` (shared text in `manifest.py`); not fixed, decide later.
- **A7 DONE:** docs: `configs/README.md` (new `profile_pull` section + `pull` command), `ae_file_structure.txt` (profile_pull.py, `pull` subcommand, ProfilePullConfig). Done-check: AST scan of every new/modified function (scratchpad `doccheck.py`): all have docstrings + type hints (added to 23 tests/helpers, `_call_profile_pull`, 3 validators, `load_config`); only 4 PRE-EXISTING validators (not mine) lack docstrings. Suite after: 119 passed.
- **Commits (user OK'd, not pushed):** 3f23ede (feat: profile_pull kind, code+tests) and 571dd88 (docs, config, plan, todo/recentactions) on `feat/rossby_deform_radius_gp`.
- **MLD module (user chose "extract clean module" over copying the exploration scripts; replaces plan A8's copy step for MLD logic):** tests first `ArgoEBUSCloud/test_profile_mld.py` (10 tests, hand-computed answers, e.g. density step crossing = 43.0 dbar), RED (ModuleNotFoundError), then `ebus_core/profile_mld.py` (`qc_mask(df, accepted_flags)`, `mld_threshold`, `pycnocline_depth`, `profile_mld_table`; definitions A/B/C/T/Z) -> 10 passed.
  Validation on the real 2015 parquet (scratchpad `check_mld_vs_old.py`): **2,170 profiles; monthly median A = Jan 41.4, Jul 12.8, Dec 62.1; overall 29.7 dbar = identical to the 2026-09-20 exploration.** (B/C/T/Z medians also printed; B Jan 43.5, Jul 15.9, Dec 62.5.)
- **B2/B3 DONE (Holte et al. 2017 per-profile comparison, 2015 californiav3):** new `ArgoEBUSCloud/compare_holte_mld.py` + `test_compare_holte_mld.py` (5 tests); suite `pytest ArgoEBUSCloud` = 142 passed. Outputs in `AEResults/aeplots/holte_compare/` (scatter + monthly PNGs, joined_profiles.csv, worst_profiles.csv, monthly_diff_*.csv).
  **FINDING 1 (corrects the plan):** Holte's `floatnumber`/`profilenumber` are NOT WMO numbers / Argo cycle numbers (our 4900815 cycle 262 = their 4900816 cycle 250; only 4 of our 52 floats share an id; id agreement among matched casts 1.8%). Join by (lat, lon rounded to 3 decimals) + time <= 6 h instead.
  **FINDING 2:** match rate **93.5% (2,029 of 2,170 QC'd casts)**, time difference exactly 0.000 h: same casts. Holte has 2,295 casts in the 2015 box; 209 of ours had >1 candidate (resolved by nearest time), 0 Holte casts reused.
  **RESULT (ours - Holte, dbar, monthly medians; no month near the 5 dbar flag):** B (10 dbar ref, 0.03) - dt_mld: -0.1 to -1.5 (IQR roughly -3.9 to +0.3), our MLD ~1 dbar shallower, larger in Jan-Mar; A (shallowest ref) - dt_mld: -0.1 to -2.2 (IQR to -8.2); B - da_mld (their hybrid): -0.7 to +0.5, IQR about +/-1.5. Medians by Holte status: delayed mode A 26.3 / B 29.1 / dt 31.2; not-delayed 37.3 / 38.7 / 41.3.
  Largest disagreements (`worst_profiles.csv`): floats 5904021, 5904107, 5903601 where Holte reads 62-89 and ours reads 18-37; candidates for the density-inversion/QC audit item. NOT investigated yet.
  Note: Holte `status` 0 = "not delayed mode" (includes adjusted-real-time), not only real-time.
- Noted: the signature-drift test already exists (`test_pipeline_entrypoints_share_first_five_param_contract`), so the todo's "#2 signature-drift still missing" line is stale; fix the todo when that section is next touched.

## 2026-09-20 (later) — Pilot docstrings; 2015 adjusted-values pull + QC/physics audit (Rossby step 1 sizing, read-only, local)

- Pilot code docstrings now state context + real usage (STATUS blocks): `argoebus_gp_physics.py` section header + `select_box_window`,
  `_local_kernel_bounds`, `_build_local_kernel`, `fit_shared_local_gp`, `local_box_cv`, `analyze_local_window_gp`; `run_local_window_pilot.py`;
  `test_local_window_gp.py`. Facts from grep of callers + AEResults outputs: only caller is the pilot script + tests; 2 real runs (551 and 614 boxes);
  not in config/CLI/runner; never compared to Gibbs. Docstring-only edits; pilot tests 8 passed (9.65 s). UNCOMMITTED (not asked).
- Throwaway script (scratchpad `pull_2015_adjusted.py`, cache `cache_2015/`, log `run_2015.log`): ERDDAP Ifremer, 12 monthly requests, ~40 s total, $0.
  Results (2015, californiav3): 715,942 rows (est. was ~640k), 2,291 profiles, 55 floats (matches the 55 floats in the 2015 OHC parquet).
  Per profile: D 88.7%, A 10.9%, R 0.4%. Adjusted present on ~97% of rows (R-mode profiles have none). temp_adjusted == temp exactly (max diff 0);
  psal adjustment median 0.00015, p99 0.072, max 0.112 PSU; pres adjustment median 0.13, max 1.5 dbar.
  QC (adjusted, rows): psal 94.8% flag 1, 1.1% flag 2, 1.4% flag 3, 0.8% flag 4, 0.8% flag 9. Profiles usable: strict (all==1) 1,977/2,291 (86%),
  lenient (1 or 2) 2,170/2,291 (95%).
  Physics on lenient set (2,170 profiles): median 71 levels; 98.4% reach >=400 dbar, 82.6% reach >=1000 dbar; 99.4% start <=15 dbar. sigma0 22.30-27.71.
  N2 max median 5.65e-4, p99 2.24e-3 1/s^2. **15% of profiles have >5% unstable levels (N2 < -1e-8): NOT yet investigated** (spikes? low resolution?).
  Density-threshold (0.03 kg/m3) MLD median by month (dbar): Jan 41, Feb 38, Mar 29, Apr 34, May 26, Jun 17.5, Jul 12.8, Aug 18, Sep 23, Oct 31.5, Nov 50.5, Dec 62.
  Seasonal cycle is physically sensible (deep winter, shallow summer). Not yet compared to the three layers (todo step 3).

## 2026-09-20 (session pause, turn 18) — next-session plan recorded

- User paused. Next session, in order: (1) published MLD climatology comparison (user or Claude looks; de Boyer Montegut 2004 was recommended to the user;
  reminded of Holte & Talley 2009 / Holte et al. 2017, the Argo-based alternative, described from memory and unverified); (2) fit tanh to sigma0 and compare z_p with
  max-N2 depth and MLD definitions; (3) split MLD by region (coastal/offshore, latitude bands, season). Recorded at the top of `AE_claude_todo.md`
  (also rewrote the stale pilot block: option-4 decision no longer pending, old branch deleted, Zone.Identifier/skills items done) and in the live plan file.
- Updated `CONTEXT.md` (it still described the deleted branch and option 4) and the project memory note.
- Uncommitted on `feat/rossby_deform_radius_gp`: pilot docstrings/hints (physics file, run script, tests), CLAUDE.md, lessons #9, logs. Not committed (needs user OK).

## 2026-09-20 (MLD "shockingly shallow" check) — CLAUDE.md/lessons updated; MLD definition sensitivity, 2015

- Applied the agreed wording: project `CLAUDE.md` Style Preferences (mandatory docs + type hints on ALL new/changed code incl. scratch scripts, done-check
  before reporting), global `~/.claude/CLAUDE.md` line 62 clarified, lesson #9 added to `AE_claude_lessons.md`.
- New throwaway `mld_sensitivity_2015.py` (docs + hints; copy in `AEResults/aeplots/rossby_profiles_2015/`), figures `mld_sensitivity_1_summary.png`,
  `mld_sensitivity_2_profiles.png`. Monthly median MLD (dbar), 2,170 profiles: A dens 0.03/ref=shallowest: Jan 41, Jul 13, Dec 62 (overall 29.7);
  B dens 0.03/ref 10 dbar: overall 31.2; C dens 0.125/ref 10: Jan 58, Jul 22, Dec 71 (overall 42.5); T temp 0.2 C: overall 35.3; Z depth of max N2
  (pycnocline): Jan-May 76-80, Jul 28, Dec 80 (overall 58.2).
- Findings: (1) on six random profiles A/B/T sit at the visible base of the mixed layer where there is a sharp base (Dec 44N 69 dbar, Feb 41N 61, Nov 30.6N 56);
  the method is not broken. (2) Where the profile has a weak near-surface gradient on top of a quasi-mixed layer the answer depends on the criterion
  (Aug 38N: 11-13 vs 31-32 dbar; Apr 33.8N: 6/14/17/29 dbar). (3) 12% of profiles have A < 10 dbar overall, 34% in July. (4) Vertical spacing above 50 dbar is
  2-5 dbar (median 4.8), fine enough to resolve 10 dbar. (5) The pycnocline (max N2) is deeper than the MLD in every month; seasonal switch from ~78 dbar (winter-spring)
  to ~28 dbar (July). NOT verified: any comparison with a published MLD climatology; 2015 was the Blob year and 67% of profiles are at 30-36N.

## 2026-09-20 (correction) — docstrings, comments and type hints were missing; fixed

- User called out (twice, angrily) that `rossby_2015_plots.py` had thin docstrings/comments and that NO type hints existed anywhere in recent code. Correct:
  project CLAUDE.md requires verbose header comments on every function and inline step-by-step comments for any code written or modified; the user also
  wants type hints on such code. I had skipped both on the new scripts.
- Rewrote `rossby_2015_plots.py` and `pull_2015_adjusted.py` with module docstrings (why, status/usage, method, caveats), full function docstrings and inline
  comments, and type hints on every function. Behaviour unchanged: reran both, same 2,291 profiles / 2,170 QC-passing, MLD-by-month table identical.
- Pilot code (uncommitted): type hints added to `_local_kernel_bounds`, `_build_local_kernel`, `fit_shared_local_gp`, `local_box_cv`, `analyze_local_window_gp`
  (`years`, `depth_range`), `run_local_window_pilot.py` (full docstring + hints + config comment), and all of `test_local_window_gp.py`; extra inline comments
  in `analyze_local_window_gp` (grids, window starts, standardisation, design-matrix columns, skip rules, RMSRE/std_z meaning). `get_type_hints` resolves on all
  7 pilot functions; pilot tests 8 passed (8.5 s).

## 2026-09-20 (later still) — 2015 profile plots: distributions, N2 depth-slice maps, MLD seasonal cycle

- Script `rossby_2015_plots.py` (throwaway; copy + `pull_2015_adjusted.py` saved next to the figures). Figures in
  `AEResults/aeplots/rossby_profiles_2015/` (gitignored): `dist_1_profile_level.png`, `dist_2_measurement_level.png`, `dist_3_n2_by_depth.png`,
  `map_N2_050_500.png`, `map_N2_550_1000.png`, `mld_seasonal_2015.png`. Lenient QC, adjusted values, 2,170 profiles, 683,856 N2 samples.
- Findings: (1) profile types are mixed: levels/profile trimodal (~50-70, ~480, ~1000), deepest pressure clusters ~1000-1200 and ~2000 dbar; measurement-level
  histograms are ROW-weighted so high-res profiles dominate them. (2) sampling is clustered: most profiles at 30-34.5N; longitude has two clusters
  (-135..-127 and -123..-117); 35-42N sparse. (3) N2<0 samples: 8.6% in the 50 m slice, 0.1-1.2% at other depths; a handful of profiles have 40-80%
  inverted levels and still passed QC (not yet identified). (4) N2 depth-slice n drops at 750/900/1000 m (~1,150 vs ~2,050 profiles) because coarse
  vertical sampling leaves no N2 midpoint in a +-25 dbar window. (5) MLD (0.03 kg/m3) cycle: winter deep (Dec 62 dbar), summer shallow (Jul 13); the same
  shape holds in all three latitude bands (monthly bins). First 10-day-bin plot showed a dip near day 95 whose profile count was NOT checked.
- Not done: threshold sensitivity (0.03 vs 0.125 kg/m3), temperature-threshold MLD, per-float outlier check, seasonal split of the N2 maps.

## 2026-09-20 — Direction change: Rossby-radius kernel; option 4 scrapped; CV hard ruling; todo cleaned

- User scrapped option 4 (cross-shore sliding window) and asked for an R_d = c1/f prior in place of the distance-to-coast Gibbs lengthscale.
  Branch `feat/rossby_deform_radius_gp` created from `feat/spatial-window-gp` HEAD (user named it). Old branch KEPT (11 commits ahead of
  main, unpushed, holds pilot code/tests/logs); deletion awaits explicit OK.
- User's pasted plan saved verbatim with task order + CV ruling: `.claude/plans/rossby-radius-kernel-plan.md` (untracked, live plan).
- Todo: new TOP item (Rossby); pilot relabelled superseded; tabled MLD/N2 item merged into Rossby steps 1-3; DM/HLN item (#-1) REMOVED.
  Evidence it was stale: `compare_kernels.py:85-99` has the HLN factor + t-distribution p-values, `:60-63` derives lag = floor((window-1)/step);
  tracked by git; last commit touching it 2026-09-16. Kept as the tool for testing the Rossby kernel vs plain GPR.
- CV audit (grepped, not from memory): `analyze_rolling_correlations` uses a random 90/10 `train_test_split` on binned OHC rows
  (`argoebus_gp_physics.py:1559-1563`); `platform_number` is only used to count floats in the audit (`:1702`). `local_box_cv` uses random
  `KFold` (`:2416`). LOFO exists (`:581`, `:827`) but the Gibbs runs do not use it. => published RMSRE/Std-Z are interpolation scores and
  likely optimistic (a float spanning adjacent bins leaks). USER HARD RULING: LOFO + k-fold mandatory for the Rossby kernel, prefer raw
  temperature, fallback = refit on a few OHC regions.
- No code changed.
- Cost analysis for a 1-year californiav3 profile pull (probe of ERDDAP, 10 days June 2015: 17,491 rows, 1.2 MB, 6 s, includes cycle_number):
  ~640k rows / ~44 MB CSV per year (estimate). USER APPROVED Route A: local pull, no Coiled, no S3 write. Coiled would cost cents but 5/29 earlier ingests
  hit `unpack requires a buffer` errors and it buys nothing at 44 MB.
- CORRECTION: the californiav3 parquets came from Ifremer ERDDAP (`02_ae_cloud_run.py:74`), NOT the zarr (`01_ae_cloud_ingestion.py`, older). Fixed in the
  rossby plan, MLD plan, todo (the 2026-09-19 log entry above further down still says zarr; it is history).
- Density check (user-approved): we store NO density; `gsw.rho` (in-situ) is computed transiently in `argoebus_thermodynamics.py` and discarded. New table
  stores raw levels and derives SA/CT/sigma0 + N^2. Existing ingest also requests raw pres/temp/psal with no QC/adjusted filtering (caveat on old OHC parquets).
  USER DECISION: start with `_adjusted` values (+ `_qc`, `data_mode`); real-time values later for live use.
- Git housekeeping (user approved all recommendations): committed logs/plan/`.claude/skills/interrupt.md` on the Rossby branch; NIPS PDF + WHOI jpg
  added to `.gitignore` (unused by docs); 3 tracked `Zone.Identifier` files `git rm`'d; `.local.md` pilot plan left untracked; old branch
  `feat/spatial-window-gp` deleted after confirming its tip is an ancestor of the Rossby branch (no commits lost).

## 2026-09-19 — MLD scope updated; lookup plan file written

User: heating trends belong to OHC (GP/Gibbs work), so REMOVED from the MLD item. Scope now: MLD, N^2, their seasonality, time-series
practice, cross-shore SST (Argo-first, optionally OISST); need a profile-level T/S/P product to compute potential density.
Checked (read-only): raw source is `s3://pangeo-forge-argo-v2/argo.zarr` (`01_ae_cloud_ingestion.py`), `gsw` 3.6.20 installed and already
used for OHC. Wrote `.claude/plans/mld-n2-seasonality-plan.md` (DRAFT, unapproved: method, steps M0-M6, open decisions) and pointed the
todo item to it. No code, no data pulled, nothing launched.

## 2026-09-19 — Session pause: pilot tabled at top of todo, MLD tabled below it

User wants a fresh session. Todo order now: (1) pilot, PAUSED, next = confirm option 4 (cross-shore sliding window theta(d0),
d0 0-800 km step 50, +-75 km, along-shore +-3 deg, 90 d) then implement tests-first, then S5/S6; (2) MLD monitoring, TABLED.
MLD scope recorded: heating trends, cross-shore SST gradients, enhanced stratification, seasonality; both density and temperature
threshold MLD (density prioritized); time series of MLD, N2, seasonality as time-series practice; SST source undecided (deferred);
needs a profile-level T/S/P product (parquets only have binned ohc_per_m). Branch `feat/spatial-window-gp` has 9 unpushed-to-PR
commits (latest 5f3772d + this log); nothing pushed yet.

## 2026-09-19 — User objection to strips; option 4 (cross-shore sliding window) sized

User: coastal strips defeat the purpose of a moving window (which approximates continuously varying parameters). Agreed:
strips = fixed two-regime partition (like Gibbs sigmoid). Alternative option 4: windows move in coast-following coordinates,
centred at cross-shore distance d0 = 0,50,...,800 km, half-width h km, along-shore +-L deg lat (2 deg step), 90 d seasonal windows,
2010-2020 pooled; output = theta(d0) curve, no imposed shape. Sizing (fittable = >=50 bins and >=3 years; 100 candidates per d0):
along-shore +-3 deg (6 deg long), cross-shore +-75 km: 19 fittable at d0=0, 61 at 50, 90 at 100, ~100 for 150-600 km, 78/63 at 750/800.
+-50 km: 0 at d0=0, 46 at 50, 72 at 100, 83-97 beyond. +-100 km: 46 / 73 / 92 / ~100. Along-shore +-6 deg: only 50 candidates per d0
(fewer lat centres), fully fittable beyond 100 km. Whole domain along-shore: 10 windows per d0. Versus 21-25 usable coastal square
boxes before. Caveat: a 150 km wide window cannot resolve a cross-shore range much below ~150 km (55 km bins); the coast tilts
NW-SE while the kernel axes are lat/lon. Sizing script in scratchpad (`xshore.py`). Decision pending (see todo).

## 2026-09-19 — Pilot S4 follow-up: how many boxes were dropped, and option 1 (coastal strips) sizing

**Correction:** candidate boxes with ANY data are 829 (h1.5/90d) and 939 (h2.0/45d), not 1100/1210 (those counted empty boxes).
**Drop by distance-to-coast class** (candidates -> fitted -> usable = fitted and no parameter at an optimizer bound):
h1.5/90d: coastal <150 km 148 -> 37 (25%) -> 25 (17%); mid 150-400 200 -> 184 -> 115 (58%); offshore >=400 481 -> 330 -> 185 (38%).
h2.0/45d: coastal 174 -> 33 (19%) -> 21 (12%); mid 239 -> 214 -> 143 (60%); offshore 526 -> 367 -> 167 (32%).
Bound-hit rate among fitted: 32-38% coastal/mid, 44-54% offshore. So the earlier "coastal ranges are shorter" reading rests
on 21-25 non-randomly selected boxes (coastal survivors have most floats; box mean-distance <150 km still mixes shelf and
offshore water since boxes are 259-333 km wide). NOT an established result.
**Option 1 sizing (along-shore strips: bins with dist_to_coast < band, +-L/2 deg lat, 2 deg lat step, 30 d window step, 2010-2020
pooled).** Bins by band (all years): <100 km 694, <150 km 1210, <200 km 1884 of 11127. ~100 candidate strips per config
(10 lat centres x 10 windows); fittable (>=50 bins, >=3 yr): 150 km band/4 deg/90 d = 49; 200 km/4 deg/90 d = 87;
100 km/4 deg/90 d = 24; 100 km/3 deg/90 d = 9; 45 d windows roughly halve these (150 km/4 deg/45 d = 22). Strips overlap
(2 deg step, 90 d window, 30 d step), so independent strips are far fewer than counted; expect 30-40% more lost to bound hits.
Script in scratchpad (`strips.py`, `dropped.py`), not in repo.

## 2026-09-19 — Pilot S4 done: full pilot runs (2 configs, Source d150_400, 2010-2020 pooled)

`run_local_window_pilot.py` (repo root, plain script by user choice: config schema is `extra="forbid"` with fixed
`kernel_type` Literal, so a YAML mode would touch config_schema.py + runner.py + tests). Ran locally, ~5 min per config,
no errors. Outputs: `AEResults/aelogs/californiav3_localgp_d150_400_h1.5_w90/` and `..._h2_w45/` (audit CSV + per-point
CV residual pickle; gitignored data). Summary (scratchpad `summ.py`, boxes with no parameter at an optimizer bound):

| config | boxes | median bins/years | theta_t at 400 d bound | lat/lon at bound | std_z pct[5,50,95] | RMSRE med |
|---|---|---|---|---|---|---|
| h1.5 / 90 d | 551 | 97 / 9 | 30% | 22% | 0.84 / 0.99 / 1.05 | 2.5% |
| h2.0 / 45 d | 614 | 92 / 10 | 41% | 16% | 0.82 / 0.98 / 1.04 | 2.7% |

Non-bound boxes only (325 and 331), median correlation ranges by distance to coast (lat km / lon km / time d):
- h1.5/90d: coastal <150 km (n=25) 137/131/50; mid 150-400 (n=115) 267/230/123; offshore >=400 (n=185) 331/405/216.
- h2.0/45d: coastal (n=21) 325/216/99; mid (n=143) 305/239/143; offshore (n=167) 308/387/215.
**Preliminary reading (not a conclusion, no test yet):** lon range and time range increase offshore in both configs;
lat range only in h1.5. Caveats: coastal cell has only 21-25 boxes; excluding bound-hit boxes (40-60% of all) is a
selection effect; a 131 km range is barely resolvable with 55 km bins in +-167 km boxes; exponential-kernel ranges are
not numerically comparable to the Gibbs squared-exponential l_min/l_max. Needs S5 (uncertainty, kurtosis, Gibbs comparison).
Slip: my Monitor watcher used `pgrep -f` on a string in its own command line, so it never exited (timed out after 30 min
although the run had finished in ~10); use PID waits instead.

## 2026-09-19 — Pilot S3 part 2 done: driver `analyze_local_window_gp` + first real-data smoke run

`analyze_local_window_gp(region, lat_step, lon_step, time_step, depth_range, years, half_deg, window_days, step_days,
centre_step_deg, min_bins, min_years, k_fold_percent, df, save_dir, run_suffix)` appended to `argoebus_gp_physics.py`;
`local_box_cv` gained optional `return_truth` (default behaviour unchanged). Loads yearly parquets via
`backfill._infer_s3_path`, `t_rel = time_bin - bin containing Jan 1` (time_bin = days since 1999-01-01, floored to 10 d;
so my earlier "4 day origin error" caveat was just the 10 d floor, not an error). Per-box standardisation, NO RG mean.
Tests: `test_local_window_gp.py` 8 passed; full suite 104 passed (96 + 8).
**Real-data smoke (Source d150_400, 2010-2020, half 1.5 deg, 90 d, 2 windows, 4 deg centre spacing):** 26 boxes, 33 s
including S3 load (~1.2 s/box -> full 2 deg grid ~470 boxes ~ 10 min, estimate). std_z 0.65-1.07 (mostly 0.95-1.05, raw,
no calibration), RMSRE median ~2-3% (physical relative error; ohc_per_m is ~3e7 with small variation, so this metric is easy -
same definition as the Gibbs runs). Output kept in scratchpad only.
**Finding (same failure class as d_0):** 10/26 boxes (38%) have theta_t at the 400 d upper bound; every box that hit a
spatial bound (lat 3000 x2, lon 3000 x2, lat 10 x1) also hit the time bound; 2 boxes have noise at ~lower bound; the
northern (48N) boxes overfit (lml > 0, std_z 0.65-0.68). Temporal range is not identified from 90 d windows. Consequence for
S5/S6: report implied correlation at fixed lags, exclude/flag bound-hit boxes, and state the bound-hit fraction.
**Comparison caveat for S5:** Gibbs runs auto-calibrate noise until std_z in 0.9-1.1, so compare std_z only after applying
the same calibration to the local GP, or compare uncalibrated on both.

## 2026-09-19 — Pilot S3 part 1 done: helpers implemented, S2 tests green

Appended to `argoebus_gp_physics.py` (existing code untouched): `select_box_window`, `_local_kernel_bounds`,
`_build_local_kernel` (ConstantKernel * anisotropic Matern-0.5 + WhiteKernel), `fit_shared_local_gp` (L-BFGS-B on the SUM
of per-year sklearn log marginal likelihoods, analytic gradients, best of 3 starts), `local_box_cv` (per-year KFold at
fixed theta, returns per-point residuals + predictive sigma incl. nugget). Evidence: `test_local_window_gp.py` 6 passed;
full suite 102 passed (96 existing + 6 new). Recovery on synthetic truth lat 300 / lon 500 / t 40 km/km/d, 11 yr x 60 pts:
seed1 387/616/45, seed2 353/701/40, seed3 193/353/28 (ratios 0.64-1.4: the 1.6x test tolerance is only marginally
tight for seed 3). One year only (seed 1): lat 617 (2x off), noise 0.01 (overfit) -> supports pooling years.
Removed one unused variable I had introduced. Driver `analyze_local_window_gp` (S3 part 2) not yet written.

## 2026-09-19 — Pilot S2 done: tests written first (red)

`ArgoEBUSCloud/test_local_window_gp.py` (6 tests). Fails at collection with
`ImportError: cannot import name 'fit_shared_local_gp'` = expected, implementation is S3. Interface fixed by the tests:
`select_box_window(df, lat_c, lon_c, half_deg, t_start, t_span)` (uses per-year `t_rel` so the same seasonal window
is pooled across years), `fit_shared_local_gp(groups)` -> dict(theta_lat_km, theta_lon_km, theta_t_days, phi, noise, lml),
`local_box_cv(groups, theta, k_fold_percent, seed)` -> (residuals, sigmas) per held-out point. Tests: box/window
respected, years pooled, empty box ok, synthetic recovery of scales (300, 500, 40) within 1.6x on 11 years x 60 pts,
shared lml == sum of per-year sklearn LML, CV reproducible with std(z) in (0.6, 1.5).
Risk noted: recovery tolerance may need loosening if ML is noisy; decide from evidence, not by guessing.

## 2026-09-19 — Git cleanup done + pilot Step 0 (sizing) + S1 (branch, logs)

**Git (evidence: `git log`, `gh pr view 10`):** 4 grouped commits pushed on the old fix branch; PR #10 merged as merge
commit `b6bdb33` (main is protected: direct push rejected, "Changes must be made through a pull request"). Deleted local
`feature/depth-aware-float-census` (+ worktree), `feat/github-pages-portfolio`, `fix/portfolio-url` (`-D`; unique patch
already in main); deleted remote `gaussian-kriging-rework`, `feat/mlops-phase2`. Left: `origin/feat/github-pages-portfolio`
(merged; user did not list it). Untracked, deliberately not committed: `.claude/skills/`, NIPS PDF, WHOI jpg.
Slip: I chained `git branch -f main origin/main` after a failed push; no commit lost (all were on the branch).

**Step 0 (read-only, S3 parquets, Source d150_400, 2010-2020):** 2015 alone = 1383 binned rows; +-2 deg box in a 45 d
window = median 13 bins / 3 floats. Pooling the same window over 11 years (years = replicates):

| half-width | window | median bins | frac boxes >=50 bins | median float-years |
|---|---|---|---|---|
| 1.0 deg | 45 d / 90 d | 21 / 40 | 0.02 / 0.36 | 7 / 9 |
| 1.5 deg | 45 d / 90 d | 46 / 90 | 0.44 / 0.83 | 13 / 17 |
| 2.0 deg | 45 d / 90 d | 77 / 152 | 0.77 / 0.90 | 21 / 26 |

Domain lat 30.25-47.75, lon -134.75 to -116.75; 11% of bins < 100 km from coast, 30% < 200 km. Decision: pilot with
+-1.5 deg/90 d and +-2.0 deg/45 d; +-1.0 dropped. Sizing script was in scratchpad (`step0c.py`, not kept in repo).
Caveat: sizing used a day-of-year origin that is ~4 d off (2015 bin 5840 = 2014-12-28); irrelevant for sizing.

**Correction (user):** our pipeline does NOT use the RG mean. Verified: `climatology_source` (`config_schema.py:205`)
is only a label; GPR sees `ohc_per_m` through `StandardScaler` (per-window constant mean). My earlier table row "RG mean"
came from the April spec, unchecked. Plan updated: local driver removes the mean per box (pooled years).

**S1 done:** branch `feat/spatial-window-gp` created from main (user-approved); plan file
`.claude/plans/we-need-to-look-mutable-rabbit.md` updated; local copy `.claude/plans/spatial-window-gp-pilot.local.md`.
Process rule added by user: log each step here right after it finishes (recorded in plan + CLAUDE.md).

## 2026-09-19 — Direction change: spatial moving-window GP; AWS/Coiled closed out; git cleanup started

- User asked why no spatially local GP was tried. Record: never considered in specs; d_0 became a per-window
  optimizer output (unidentified). User wants d_0 physical (undercurrent vs CCS / coast vs gyre turbulence).
- Read Kuusela & Stein 2018 (Proc R Soc A 474:20180400) from Zotero PDF via `uv run --with pypdf`: stationary GP
  fit by ML in spatial (20 deg) + temporal (1/3-month) moving window, exponential kernel, years as replicates,
  Student-t nugget via Laplace (unstable in places). Decision: stay Gaussian, keep our domain.
- Fact found: `GibbsKernel` spatial part is squared-exponential though its header comment says Matern-0.5-like.
  Gibbs is a signal kernel, not a noise kernel (noise = `WhiteKernel`).
- Deferred by user (nothing launched, no S3 prefix, no Coiled job): AWS optimizer multi-start test; 32 remaining LML sweeps.
- Plan approved: `.claude/plans/we-need-to-look-mutable-rabbit.md` (Part A git cleanup, Part C pilot).

---

## 2026-09-18 — d_0 identifiability study: 2010-2020 ingest + Gibbs re-run + d_0 distribution plots + first LML sweep

**Headline: the d_0 scatter is not a 2015 fluke.** Across 33 layer-years (11 years x 3 layers, 378 rolling
45-day windows per layer) the CV of fitted `d_transition_km` is 0.57-0.76 pooled and 0.21-1.14 within single
layer-years. Many windows sit on an optimiser bound.

| Layer | pooled CV | per-year CV range | windows at lower bound (50 km) | windows at upper bound |
|---|---|---|---|---|
| Skin (0-100 m) | 0.76 | 0.21-1.08 | 22% | 15% (700 km) |
| Source (150-400 m) | 0.69 | 0.24-1.14 | 25% | 38% (700 km) |
| Background (500-1000 m) | 0.57 | 0.32-0.96 | 9% | 36% (1500 km) |

CV convention: sample std (ddof=1). 2015 therefore reads 0.70/0.78/0.61 (Skin/Source/Background), slightly above
the 0.67/0.74/0.61 logged 2026-09-17 (population std) — same data, different convention.

### Where the plots / outputs are
- **Figure** (per-year boxes with each year's CV printed above the box; pooled histograms per layer with pooled CV,
  median, % pinned at bounds; dashed lines = optimiser bounds):
  `AEResults/aeplots/vertical_delta/d0_distribution_2010_2020.png`
- **Stats table** (per layer-year plus a pooled `all` row: n_windows, mean, median, std, CV, frac at lower/upper bound):
  `AEResults/aelogs/d0_distribution_multiyear_stats.csv`
- Generated by `d0_distribution_multiyear.py` (repo root). Palette: categorical slots 1-3 (blue #2a78d6 Skin, orange
  #eb6834 Source, aqua #1baf7a Background) run through the dataviz skill's `validate_palette.js` — all checks PASS;
  aqua contrast vs surface 2.74:1 (WARN) is covered by direct CV labels + the stats CSV. Three render-and-look
  iterations fixed label collisions (CV label vs y tick, stats text over the bound spike, bound labels spilling
  between panels).
- **Deviation from approved plan step 7:** built this as a new script; `analyze_d0_distribution()` in
  `vertical_delta_analysis.py` left untouched (its 2015 plot/CSV unchanged); one multi-year figure instead of
  separate per-year PNGs.
- Sweep output: `AEResults/aelogs/d0_lml_sweep/d0_lml_sweep_d150_400_2015.csv` (204 rows = 34 windows x 6 d_0 values).
- Per-layer-year Gibbs audits: `AEResults/aelogs/californiav3_<year>0101_<year>1231_res0_5x0_5_t10_0_<layer>_3dgibbs_w45_timelsfix[_d1500]_lml/audit_*.csv`
  (33 folders; 500-1000 m uses `_timelsfix_d1500_lml`); each also has a sibling manifest folder without `_3dgibbs_w45`.

### 1. Bug found and fixed: any non-2015 config silently ran on 2015 data
- Root cause: `run_ingestion_pipeline` (`ArgoEBUSCloud/02_ae_cloud_run.py`) dropped `date_start/date_end`;
  `get_ae_config` then used the registry default for `californiav3` (2015-01-01..2015-12-31, `ebus_core/ae_utils.py:40`);
  `run_diagnostic_inspection` (`05_ae_update_tomatern0.5.py`) swallowed the dates via `**_`; `ebus_core/runner.py`
  `run_analysis` never passed them. A 2012 config would have re-ingested 2015 while run_id/manifest claimed 2012.
  Existing 2015 outputs are unaffected (they were 2015 anyway).
- Fix: `run_cloud_pipeline` takes `start_date/end_date` and passes them to `get_ae_config`; `run_ingestion_pipeline`
  forwards ISO strings; script 05 takes `date_start/date_end` -> `get_ae_config`; `runner.run_analysis` adds
  `date_start/date_end` to `dispatch_kwargs`.
- Tests written first (4 failing, then passing): `test_run_analysis_dispatch_kwargs_include_dates`,
  `test_run_ingestion_pipeline_forwards_dates`, `test_run_cloud_pipeline_passes_dates_to_get_ae_config`,
  `test_run_diagnostic_inspection_passes_dates_to_get_ae_config` (+ helper `_load_script`).

### 2. LML now recorded per window
`record['lml'] = gp.log_marginal_likelihood_value_` added to the common per-window record in
`analyze_rolling_correlations` (`ebus_core/argoebus_gp_physics.py`; all kernel types; the value belongs to the final
post-auto-calibration GP). Test: `test_analyze_rolling_correlations_records_lml`. Suite total:
`test_mlops_foundation.py` + `test_thermodynamics.py` = 96 passed. Gotcha: the CLI tests use repo-root-relative paths, so
run pytest from the repo root — from inside `ArgoEBUSCloud/` 5 CLI tests fail spuriously (cwd artifact).

### 3. Ingest 2010-2020 (AWS/Coiled), 33 parquets in `s3://argo-ebus-project-data-abm/`
- Probe first: 2010 d0_100, 4m19s (Coiled cluster, 3 spot workers, us-east-1, ~4 min of that is cluster startup).
  982 rows / 41 floats vs 2015's 1388 / 55; `time_bin` offset 1830 d from 2015 (1826 d + 10 d bin alignment) — confirms
  it is really 2010 data. Manifest recorded `s3_path: null` (pre-existing: `run_ingestion_pipeline` returns `{}`).
- Remaining 29 (2015 skipped; I first said 32 — miscount, corrected) as 3 parallel per-layer chains: 24 ok first pass,
  5 failed (2011 d0_100, 2014 d0_100, 2014 d500_1000, 2012 d150_400, 2020 d150_400) with
  `unpack requires a buffer of N bytes` (Coiled/Dask comms error; N = 105712/416/50592/448). Retried all 5 in parallel:
  4 ok, d500_1000 2014 failed again and left a **partial** write (8 of 12 parts, 437 rows, 24 floats); rerun alone
  succeeded (12 parts, 730 rows, 32 floats). Nothing was deleted from S3 (checked stale files by part timestamps).
- Validation (`check_parquets` script, all 33): 12 parts each, one write timestamp per parquet (no stale leftovers),
  contiguous `time_bin` 4010-8030, correct year per file. Deep-layer (500-1000 m) rows per year 2010-2020
  range 693-1349 (2012 lowest at 693; 2014 = 730 after the rerun; 2015 = 1349). (An earlier chat message wrongly called 2014
  the lowest.)
- Configs: 30 new `configs/californiav3/californiav3_<YYYYMMDD>_<YYYYMMDD>_res0_5x0_5_t10_0_<layer>_ingest.yaml`
  (copied from the 2015 templates, only dates changed). `AEResults/run_registry.jsonl` = 82 lines, all parse as JSON
  (checked at session end, after both the 3 parallel ingest chains and the 3 parallel analysis chains appended).

### 4. Gibbs re-run, 33 layer-years, local
- Configs `configs/californiav3/californiav3_<year>_<layer>_gibbs_lml.yaml` (33, from the `_timelsfix` templates;
  500-1000 m keeps the 1500 km d_0 bound), `run_suffix` `_timelsfix_lml` / `_timelsfix_d1500_lml` so existing 2015
  outputs are untouched, `outputs.generate_snapshots/physics_plots: false` to save time. Time-ls bounds 15-200 d,
  spatial upper bound 10, 45 d window, 10 d stride.
- Probe 2010 Source: 1m49s (~9.5 min CPU, multi-core; d_0 CV 1.14). Remaining 32 as 3 parallel per-layer chains on the
  16-core box (deep-layer runs 6-10 min each); all 33 exit 0.

### 5. LML sweep (`d0_lml_sweep.py`, repo root) — 2015 Source only
Clamps d_0 on a 6-point grid (50/100/200/400/800/1500 km, bounds d0 x (1 -/+ 5e-4); equal bounds avoided because sklearn
treats them as a fixed hyperparameter) and refits every window through `analyze_rolling_correlations` so windows,
calibration and other hyperparameters are identical to the free fits.
- Clamp check: max relative deviation of returned d_0 from the requested value = 0.05% (= the band). 204 rows, no NaN.
- LML swing across the grid per window: median 9.8 nats (mean 15.1, min 0.01, max 61.9). Median LML by d_0
  (50..1500): -78.6, -78.2, -74.4, -74.3, -77.7, -74.4 (bumpy, non-monotone). Best-d_0 counts over 34 windows
  (50/100/200/400/800/1500): 4/2/4/10/8/6 (14/34 prefer >=800 km, above Source's 700 km free-fit bound).
- Free fit vs clamped: free LML minus grid-max LML: median 0.00, min -39.8, max +12.1; in 12/34 windows a clamped fit
  beats the free fit by >1 nat (up to 39.8) => the free-fit optimizer misses better solutions in those windows. 8/34
  free-fit windows sit on a bound.
- Interpretation: NOT cleanly flat and NOT peaked; consistent with (a) weak/ambiguous identification and (b)
  optimizer failure. Caveats: one layer-year; auto-calibration re-tunes noise after the fit so the LML compared is
  the calibrated model's; the sweep's runtime was lost with the scratchpad log (cost of a full sweep unmeasured).
- Plain-language explanation given to user: nats = natural-log likelihood ratio (1 nat ~ 3x, 10 nats ~ 22,000x);
  free fit = optimizer picks d_0; clamped fit = d_0 forced to one value; "0.05%" = clamp sanity check; 4/2/4/10/8/6 =
  per-window argmax counts.
- **Next test proposed (NOT run):** free refits from 6 starting d_0 values on AWS (Coiled batch) — now the [TOP] todo
  item, awaiting approval. Nothing was launched on AWS for it.

### 6. Corrections to things I said or that the docs say
- User caught: I re-proposed the GibbsKernel test suite from a stale todo item ("DIDN'T WE ALREADY DO THE GIBBS KERNEL
  TESTS?"). They exist (13 tests, `test_mlops_foundation.py:1381-1563`); todo item annotated, lesson #7 added.
- I said `AE_gemini_todo.md` still asserted the d_0 values as "AUDITED & STATISTICALLY PROVEN": wrong — the d_0 bullet
  was already retracted there on 2026-09-17 (only the header wording remains). Added an update bullet with the new evidence.
- Antigravity's 2026-09-18 log states "Claude's 2026-09-17 finding of flat marginal-likelihood surfaces in d_0" — that
  was an untested hypothesis, and the sweep does not cleanly support it (see #5). Flagged in `AE_gemini_todo.md` note.
- Also: I said the sweep was "still running" when it had already finished (I could not see buffered `conda run` output).

### 7. Left open / not done
- Remaining 32 layer-year sweeps; LML-vs-d_0 curve plots (plan step 6 output not produced); constant/pooled d_0 decision;
  the AWS optimizer test (awaiting approval); `s3_path: null` manifest gap; ingest-failure root cause; signature-drift test.
- **Nothing committed; no branch created.** Everything above is uncommitted on `fix/restore-antigravity-hln-vertical-delta`,
  alongside the earlier held changes (`californiav3_d500_1000_gibbs_timelsfix.yaml`, `vertical_delta_analysis.py`).
- Process: plans `.claude/plans/let-s-do-2010-2020-ingest-majestic-kite.md` (approved, executed steps 1-5, part of 6-7)
  and `.claude/plans/let-s-make-revioewing-this-merry-ritchie.md` (docs plan). The dual-graph MCP `graph_continue` was
  not called this session (policy miss); `CONTEXT.md` created at session end.

---

## 2026-09-16 — Antigravity handoff closed: HLN DM test + vertical delta script reviewed and run

Both items from the top-of-todo `[HANDOFF FROM ANTIGRAVITY]` entry executed and verified:
- `compare_kernels.py` (HLN correction): ran clean, output matches Antigravity's
  2026-09-16 review numbers exactly. Gibbs statistically superior on all 3 layers
  under HLN small-sample correction, including Source (p=0.0374, the tightest one,
  survives the conservative correction).
- `vertical_delta_analysis.py`: ran clean, produced
  `AEResults/aelogs/vertical_delta_californiav3_2015.csv` + 3 synthesis plots.
  Flagged one caveat before trusting the output: Background layer's `d_transition_km`
  median landed exactly on the 700km config bound — led directly into the
  identifiability investigation below.

Answers the old Priority 3 "Vertical Delta Comparison Script" key question
("is Source warming faster than Background?") is deferred pending the d_0
finding below — RMSRE/anisotropy numbers are trustworthy, `d_0` numbers are not.

---

## 2026-09-17 — d_transition_km (d_0) identifiability failure found across all 3 layers

### What happened
Widened Background layer's `d_transition_bounds_km` upper bound 700→1500km (user
decision, motivated by session 17/19's flagged 700km saturation) in
`configs/californiav3/californiav3_d500_1000_gibbs_timelsfix.yaml`, new run_suffix
`_timelsfix_d1500`, grounded the new bound by computing the californiav3 domain's
actual max `dist_to_coast` directly (`calculate_dist_to_coast` over the
lat[30,48]/lon[-135,-115] box: max 1404.8km, p95 1029km, median 380km) so 1500km
sits just past the domain's true physical extent rather than being an arbitrary
round number. Re-ran (`aebus_cli.py analyze`, ~9 min). Background median d_0 moved
off the bound to 965.8km (mean 888.9km) — looked like a real fitted value.

### Follow-up check (user request) — red flag, all 3 layers
Added `analyze_d0_distribution()` to `vertical_delta_analysis.py`: per-layer
boxplot + jittered per-window scatter of `d_transition_km`
(`AEResults/aeplots/vertical_delta/vertical_delta_d0_distribution.png`) plus a
stats table (`AEResults/aelogs/vertical_delta_d0_distribution_stats.csv`) with
mean/std/coefficient-of-variation and fraction of windows pinned at each
config bound.

**Result: coefficient of variation 0.6–0.74 in all three layers** (Skin 0.67,
Source 0.74, Background 0.61) — window-to-window `d_0` scatter is on the order
of ±60-75% of the mean, not a tight physical scale. Background still has 29% of
windows pinned at the new 1500km ceiling even after widening. None of the three
layers pass a sane identifiability bar (flagged all 3 as "not reliably
identified" in the diagnostic's printed verdict).

### Implication
The vertical fingerprint narrative built on median `d_0` per layer (Skin ~204km,
Source ~227km/290km, Background ~700-966km, "coastal-confined upper layers vs.
basin-scale deep layer") is **not currently a trustworthy claim** — the medians
are summarizing a distribution wide enough that the summary statistic itself
isn't meaningful. `AE_gemini_todo.md` line 17 (session 20, "AUDITED &
STATISTICALLY PROVEN") already asserts this as confirmed; it is not corrected in
that file pending science review (see new `[For Antigravity]` item). Anisotropy
ratio does not show this problem and remains the more defensible per-layer
metric for now.

### Likely cause (untested)
Single-window CV fits (34 windows/layer, ~45-day span each) probably lack enough
spatial contrast in `dist_to_coast` per window to pin down a sigmoid inflection
point — the log-likelihood surface in `d_0` is plausibly near-flat, so the
optimizer lands near its init or a bound rather than a genuine optimum. Not
verified this session (would need a likelihood-surface sweep in `d_0`, same
style as the `time_ls` sensitivity sweep from session 19's units-bug
investigation).

### Files changed
- `configs/californiav3/californiav3_d500_1000_gibbs_timelsfix.yaml` — bound
  widened + provenance comment.
- `vertical_delta_analysis.py` — background folder pointer updated to
  `_timelsfix_d1500` run; added `analyze_d0_distribution()` + wired into
  `run_vertical_delta_analysis()`; fixed a matplotlib `boxplot(labels=...)`
  deprecation warning in the new code.
- New run outputs (gitignored, not committed): `AEResults/aelogs/californiav3_..._d500_1000_..._timelsfix_d1500/`,
  `AEResults/aeplots/vertical_delta/vertical_delta_d0_distribution.png`,
  `AEResults/aelogs/vertical_delta_d0_distribution_stats.csv`.
- Config/script changes not yet committed — holding per user instruction pending
  the identifiability question above.

### Next steps (see top of `AE_claude_todo.md` and new `AE_gemini_todo.md` item)
- Gemini/Antigravity science review requested: is `d_0` salvageable as a
  per-window metric, or should the vertical-fingerprint claim rest on anisotropy
  ratio alone?
- If pursuing a fix: likelihood-surface sweep in `d_0` (same method as the
  `time_ls` sweep) to confirm the flat-likelihood hypothesis before trying pooled
  fitting or a tighter init.

---

## 2026-09-16 — Todo hygiene: closed out stale Priority 1/2 (californiav2/FX2), ticked Background Blob case study, consolidated Vertical Delta duplicate

### Priority 1 (FX2/californiav2 diagnosis) — retroactively closed, all 3 items answered by later sessions
- Source Layer regression root cause: domain-clipping in californiav2; fixed by californiav3 (8.13% → 3.05% RMSRE, session 11, 2026-05-03).
- `scale_time_bin` saturating at 45d (Skin/Source): resolved as a window-design limit, not a bounds issue — confirmed unresolvable even at a 200d ceiling (session 19, 2026-07-17); report `time_ls_days` as "≥200d, unresolvable at 45-day window" going forward, not a widen-the-bound fix.
- Background Z=18.73 spike (window 6102.5, ~Sep 2015): confirmed Pacific Blob onset, consistent with californiav3 Background spikes (11.35/9.28/9.11, session 11).

### Priority 2 — last open item ticked
- Background window 5955–6000 (May 2015) case study: Z>2.0 persists at fine (t10) temporal resolution — confirms Blob onset is a genuine stationarity violation, not a coarse-binning artifact (californiav3 session 11). Gibbs kernel (sessions 16–19) is what actually resolves the calibration blowup this caused (Background Std_Z 1.72±2.63 → 0.97–1.00).

### Priority 3 — item 1 consolidated, not separately tracked
"Vertical Delta Comparison Script" was a duplicate of the top-of-file Antigravity handoff item (`vertical_delta_analysis.py`, written 2026-08-30, committed `765ec96` 2026-09-16, still pending review/run). Removed the duplicate bottom-of-file listing; its key question ("is Source warming faster than Background?") folded into the handoff entry note. Not marked done — script exists but hasn't been executed yet.

**Todo trimmed:** removed Priority 1 and Priority 2 sections entirely from `AE_claude_todo.md`; Priority 3 now lists only the two genuinely open items (Seasonal Anisotropy Report, SST Cross-Validation).

---

## 2026-08-30 — Qwen handoff dir + thermodynamics test suite + Antigravity migration

### 1. `argo_qwen_actions/` created (multi-agent handoff)
- New dir mirrors `argo_{claude,gemini}_actions/`: `AE_qwen_{todo,recentactions,lessons}.md`
  + dated task briefs `YYYY-MM-DD_HHMM_<slug>.md`. Convention documented in `CONVENTIONS.md`
  (new "## Multi-agent task handoff" section). Commit `0c6b978`.

### 2. `ArgoEBUSCloud/test_thermodynamics.py` — 15 tests, all pass (commit `5f63c7c`)
- Covers `estimate_ohc_from_raw_bins` (live OHC path): GSW thermodynamics `rho*cp*CT`,
  bin arithmetic, vertical cut + depth-window drop, synthetic-profile pooling, coverage
  gate (incl. paired-bin exclusion), trapezoid integration, interior-NaN interpolation,
  schema/dtypes, NaN-input characterization. Coastline dep stubbed via autouse monkeypatch.
- Drafted by Qwen via aider (two rounds lost to an aider fence-parse bug → empty file +
  junk file; recovered from `.aider.chat.history.md`). Claude fixed 5 failing tests
  (ndarray `.sort_values`, undefined `sort()`, wrong neg-lon expectation, hardcoded
  rounded anchor, all-out-of-window case) + added the NaN test + verbose comments.
- Dead-code comment block added to `calculate_thermodynamics` / `compute_ohc_layer` in
  `argoebus_thermodynamics.py`: dormant, in-situ-t convention, superseded by the CT path.

### 3. Antigravity migration (was todo #-3) — DONE
- Gemini CLI discontinued 2026-08-30; science-partner role → Google Antigravity.
  Prose-only, NO renames (Antigravity reads `gemini`-labeled files).
- Edited: `GEMINI.md` (header note + role prose), `CLAUDE.md:68`, `~/.claude/CLAUDE.md`
  (dual-graph blurb; `--gemini` flag name kept), auto-memory `feedback_workflow.md`,
  `argo_gemini_actions/AE_gemini_{todo,lessons,recentactions}.md` titles + the one open
  `[For Antigravity]` research item. Historical dated files left untouched.
- Memory `project_antigravity_migration.md` marked complete.

---

## 2026-07-17 (session 19) — LinkedIn post drafted, RBF-proxy + GibbsKernel time_ls bugs found and fixed

### Summary
Started as a LinkedIn-post content task (Gibbs kernel results). Ended up finding and fixing a real
units bug in `GibbsKernel`, discovering a second window-design limitation, and re-running all 3
Gibbs layers. Post is drafted but paused pending final framing decision (see todo #0).

### 1. LinkedIn post drafting + chart accuracy corrections
- Initial claim ("Gibbs drops variance 1 order of magnitude") verified against real data:
  Z-score std (calibration), Matérn 1.05–2.63 → Gibbs 0.07–0.10, confirmed ~10–37x tighter.
- Caught and corrected a mislabeling risk: user asked to relabel the Z-std chart as "error" —
  flagged that Z-std is calibration, not prediction error (RMSRE only improved 18–27%, not 10x).
  Resolved by building **two** charts instead of one, each honestly labeled to its own metric.
- Built with `dataviz` skill conventions (validated categorical palette: blue=Matérn, green=Gibbs,
  consistent across all charts this session).

### 2. `plot_kriging_snapshot` RBF-proxy bug found (not fixed — out of scope, illustration-only)
- User asked for an actual kriged-field + uncertainty map to accompany the post.
- Traced `plot_kriging_snapshot` (`argoebus_gp_physics.py:1741`): it **always** reconstructs the
  field as a single-lengthscale RBF proxy from one scalar `scale_lat_bin`/`scale_lon_bin` value,
  regardless of whether the real run used RBF, Matérn, or Gibbs. For Gibbs, that scalar is the
  sigmoid lengthscale evaluated at the window's *median* distance-to-coast — so the existing
  snapshot PNGs cannot show Gibbs's actual non-stationary (distance-varying) structure.
- Also confirmed via code trace: this proxy is visualization-only, never feeds back into
  `rmsre`/`std_z`/the audit CSV — the real CV-scored numbers were never affected by this.
- Wrote new standalone illustration code (scratchpad, not committed) that pulls the real raw
  parquet from S3, reconstructs the *actual* fitted `GibbsKernel` / `Matern(nu=0.5)` per window
  (fixed hyperparameters from the audit CSV, `optimizer=None`, no re-fit), and predicts on a grid
  using `calculate_dist_to_coast` (`ae_utils.py`) for the grid's distance-to-coast values. Confirmed
  this also incidentally fixes a second RBF-proxy defect: predicted-field colorbar ranges no longer
  mismatch 2x between kernels (was an RBF-proxy artifact, not a real Matérn instability).

### 3. GibbsKernel time_ls units bug — found, investigated, fixed (production code change)
- While building the real-kernel illustration, traced `GibbsKernel.__call__` line by line and found
  `dt` (from the window-normalized time column, range ≈[-1,+1]) was divided directly by
  `self._time_ls` (physical days) — no conversion between the two ever happens anywhere in the file
  (confirmed by exhaustive grep). The Matérn path does this conversion correctly
  (`ls_time_scaled = scale_time_bin_days / half_window`) — used as the working-pattern control.
- Used `systematic-debugging` skill. Empirical Phase-1 evidence on real window-9 data (californiav3
  Source layer): Gibbs log-marginal-likelihood range across a 15–90d `time_ls` sweep was only 5.1
  units, vs 62 units for the correctly-scaled Matérn-equivalent sweep — ~12x weaker sensitivity,
  confirming the bug materially affects fitted behavior, not just cosmetics.
- **Fix** (`ArgoEBUSCloud/ebus_core/argoebus_gp_physics.py`): added `window_size_days` constructor
  param to `GibbsKernel` (threaded through `get_params`, `clone_with_theta`, and the `_build_kernel`
  call site inside `analyze_rolling_correlations`); `__call__` now converts `dt` to days
  (`dt_days = dt_normalized * window_size_days / 2.0`) before dividing by `time_ls`.
- **TDD**: new test `test_gibbs_kernel_time_ls_converts_normalized_dt_to_days`
  (`test_mlops_foundation.py`) written and confirmed failing (`TypeError`, param didn't exist) before
  the fix, passing after. One pre-existing test (`test_analyze_rolling_correlations_gibbs_branch`)
  needed a float-tolerance relaxation on a hard `>=50.0` bound check — confirmed via `git stash` that
  it passed cleanly pre-fix and only failed post-fix due to floating-point boundary noise from the
  optimizer's landing point shifting (not a fix defect). Full suite: 66 passed, 0 unrelated
  regressions (from repo root; note `test_mlops_foundation.py`'s CLI subprocess tests assume repo
  root as cwd, not `ArgoEBUSCloud/` — unrelated pre-existing behavior, not a bug).

### 4. Gibbs 3-layer re-run + second finding: time_ls unresolvable at 45-day window
- Re-ran all 3 layers (`configs/californiav3/californiav3_d{0_100,150_400,500_1000}_gibbs_timelsfix.yaml`,
  `run_suffix: "_timelsfix"` — new output dirs, nothing overwritten) via `aebus_cli.py analyze`.
- First re-run (bounds unchanged, `time_ls_bounds_days: [15,90]`): Skin layer pegged at the upper
  bound in **34/34 windows**, zero variance — a hard-wall optimizer artifact, not a resolved value.
- Widened bounds to `[15,200]`, re-ran all 3: still pegged in the large majority of windows
  (Skin 34/34, Source 32/34, Background 33/34) — confirmed this is **not a bound-too-tight issue**,
  it's a window-design limitation: a 45-day rolling window cannot identify temporal decorrelation
  timescales this long, regardless of the ceiling given to the optimizer.
- User decision: report `time_ls_days` as a floor ("≥200d, unresolvable within this window") for all
  3 layers rather than chase a precise number further; do not widen `window_size_days` itself this
  session (bigger methodological change, deferred).
- **Result: RMSRE and Z-std/calibration numbers are essentially unchanged pre- vs post-fix** (see
  table below) — the LinkedIn post's core claims survive untouched. Only the "time persistence
  increases with depth: 44d→54d→58d" claim from session 17 is invalidated and must not be reused.

| Layer | RMSRE (old → new) | Z-std (old → new) | time_ls (old claim → corrected) |
|---|---|---|---|
| Skin | 3.49% → 3.71% | 0.10 → 0.088 | 44d → ≥200d, unresolvable (34/34 pegged) |
| Source | 2.54% → 2.63% | 0.10 → 0.083 | 54d → ≥200d, unresolvable (32/34 pegged, range 157–200) |
| Background | 1.84% → 2.03% | 0.07 → 0.100 | 58d → ≥200d, unresolvable (33/34 pegged, range 75–200) |

### 5. Repository hygiene
- Updated `argo_claude_actions/AE_claude_lessons.md` — added lesson #6 (units-mismatch pattern +
  root-cause + fix + downstream implications).
- Updated `argo_claude_actions/AE_claude_todo.md` — corrected ACTIVE #1 (Gemini briefing item) to
  flag the superseded time-persistence claim; added ACTIVE #0 for resuming the LinkedIn post.
- New files: `configs/californiav3/californiav3_d{0_100,150_400,500_1000}_gibbs_timelsfix.yaml`;
  new run outputs under `AEResults/aelogs/*_timelsfix/`. All additive — no existing files deleted
  or overwritten.

### Next steps (see top of `AE_claude_todo.md`)
- Decide LinkedIn post framing (RMSRE + calibration only, vs. also including the bug-fix story) and
  resume/finish it — scratchpad chart/image files from this session will not persist, regenerate.
- Brief Gemini per corrected ACTIVE #1 item (does NOT include the old time-persistence trend).
- Open question for Gemini: is it worth widening `window_size_days` to try to actually resolve
  temporal persistence, or treat "unresolvable at 45d" as the finding itself?

---

## 2026-07-07 (session 18) — MLD/N² diagnostics + kernel significance testing planned (no code written)

### Summary
Planning-only session, closed out for `/clear`. No pipeline code touched.

### 1. Mixed layer depth / buoyancy question (from user's interview prep)
Logged an interviewer question — does stealth warming deepen the mixed layer / weaken boundary-layer
buoyancy via reduced N² below the mixed layer — to `argo_gemini_actions/AE_gemini_todo.md` (Priority 2)
as a research item for Gemini. Assessed as plausible-but-indirect; does not change the 3-layer design.

### 2. MLD + Brunt-Väisälä (N²) diagnostics — planned, deferred by user request
Drafted full design for 3 new functions in `ebus_core/argoebus_thermodynamics.py`:
- `calculate_buoyancy_frequency(sa, ct, p, lat)` — wraps `gsw.Nsquared`
- `compute_mld_from_profile(sa, ct, p, ref_depth=10.0, density_threshold=0.03)` — de Boyer Montégut
  (2004) density-threshold criterion, confirmed with user (Δσθ=0.03 vs 10m ref); well-mixed-profile
  edge case defaults to NaN (not max-depth) pending confirmation
- `estimate_mld_n2_from_raw_bins(df, ...)` — mirrors `estimate_ohc_from_raw_bins` binning structure;
  profile grouping key = `(platform_number, time_days)` since raw ERDDAP schema has no cycle_number
Wrote full TDD test list (5 tests per function) per user instruction — tests defined, no implementation
written. Full pipeline wiring into `02_ae_cloud_run.py` (new S3 raw-profile path, new cloud run) explicitly
scoped OUT for now per user — cost/irreversibility flagged, deferred to separate approval.

### 3. Kernel significance testing (Gibbs vs Matern 5/2 RMSRE) — methodology settled, deferred
Diagnosed why naive paired tests are wrong here: rolling windows overlap (`step_size_days` <
`window_size_days` in `05_ae_rmsre_optimization.py`), so per-window RMSRE is autocorrelated, not i.i.d.
**Recommended test: Diebold-Mariano** (HAC/Newey-West variance, truncation lag = window/step ratio − 1,
small-sample Harvey-Leybourne-Newbold correction) on the per-window RMSRE differential. Secondary:
paired Wilcoxon (flagged optimistic, ignores autocorrelation). Effect size: block-bootstrap CI.
Planned as future standalone script (`06_ae_kernel_significance_test.py` or similar) — not written yet.

### 4. Repository hygiene
- Updated `argo_gemini_actions/AE_gemini_todo.md` (new research item) and
  `argo_gemini_actions/AE_gemini_lessons.md` (new reminder section).
- Updated `argo_claude_actions/AE_claude_lessons.md` — added entry #5: use statistical significance
  tests (Diebold-Mariano), not raw summary-stat deltas, when judging pipeline variant improvements.

### Next steps (see top of `AE_claude_todo.md`)
- Implement MLD/N² diagnostic functions + tests (design above) once approved.
- Implement kernel significance-test script once approved.
- Gemini to review mixed-layer/buoyancy research question.

---

## 2026-05-26 (session 17) — Gibbs 3-layer validation complete

### Summary
Fixed two bugs in the Gibbs pipeline, widened time bounds, ran all 3 layers with Gibbs kernel,
produced full Gibbs vs Matérn comparison. Gibbs wins on RMSRE and Z-calibration across all layers.
Time persistence now learnable and increases with depth — consistent with stealth warming hypothesis.

### Bugs fixed

**`argoebus_gp_physics.py` — temporal persistence plot was blank:**
- `scale_time_bin` was explicitly set to `np.nan` on the gibbs path. Fix: store `fitted_gibbs._time_ls`
  (already in days) so the temporal persistence plot renders with real data.

**`runner.py` — `--force-overwrite` raised ManifestCollisionError before deleting:**
- `check_collision()` called unconditionally before `shutil.rmtree`. Fix: initialize `verdict = "fresh"`,
  only call `check_collision` in the `else` branch. Applied to both `run_analysis` and `run_ingestion`.

### Config changes
- `configs/californiav3/californiav3_d150_400_gibbs.yaml`: `time_ls_bounds_days` upper bound 45→90d
- `configs/californiav3/californiav3_d0_100_gibbs.yaml`: new (Skin layer)
- `configs/californiav3/californiav3_d500_1000_gibbs.yaml`: new (Background layer)

### 3-layer Gibbs vs Matérn results

| Layer | Matérn RMSRE | Gibbs RMSRE | Matérn Z mean±std | Gibbs Z mean±std |
|-------|-------------|------------|------------------|-----------------|
| Skin (0–100m) | 4.25% | 3.49% | 1.35 ± 1.30 | 0.98 ± 0.10 |
| Source (150–400m) | 3.05% | 2.54% | 1.13 ± 1.05 | 0.97 ± 0.10 |
| Background (500–1000m) | 2.50% | 1.84% | 1.72 ± 2.63 | 0.98 ± 0.07 |

Matérn time_ls pegged at 45d (zero variance). Gibbs: Skin 44d, Source 54d, Background 58d — increases with depth.

### Remaining convergence warnings (for Gemini)
- `d_transition_bounds_km` upper 700km still hitting → consider 1000–1500km
- `anisotropy_lat_lon_ratio` lower 1.0 hit ~40% Source windows → consider allowing 0.5

---

## 2026-05-26 (session 16) — GibbsKernel implemented + Source layer smoke run

### Summary
Implemented the full GibbsKernel (non-stationary, learnable sigmoid lengthscale of
`dist_to_coast_km`) and wired it through the GPR pipeline. Key design change from plan:
`anisotropy_lat_lon_ratio` made learnable (theta length 4 in 3D). Smoke run on
californiav3 Source layer: 32/34 windows pass, median RMSRE 2.54% vs matern 3.05%.

### What was done

**GibbsKernel (`ArgoEBUSCloud/ebus_core/argoebus_gp_physics.py`):**
- `__init__`: added `anisotropy_lat_lon_ratio_bounds=(1.0, 4.0)` + `_anisotropy_ratio` live mirror
- `__call__`: full Gibbs spatial kernel (Paciorek & Schervish 2004) + Matern-0.5 time factor;
  uses `self._anisotropy_ratio` (learnable, not fixed)
- `theta` / `bounds` / `clone_with_theta` / `get_params` / `hyperparameters`: full sklearn API
  — theta = `[log(d_0), log(k), log(time_ls), log(anisotropy)]`, length 4 in 3D
- `_gibbs_optimizer`: scipy L-BFGS-B finite-difference wrapper (no analytic gradients needed)
- `_lonlat_to_local_km`: equirectangular projection helper

**Pipeline wiring:**
- `analyze_rolling_correlations`: `kernel_type='gibbs'` branch — skips StandardScaler,
  projects lat/lon to local km, appends dist_to_coast as aux column, dispatches GibbsKernel.
  Result columns: `d_transition_km`, `k_steepness`, `time_ls_days`, `anisotropy_ratio`,
  effective `scale_lat_bin`/`scale_lon_bin` (at median dist_to_coast, for kriging plots)
- `05_ae_update_tomatern0.5.py`: `kernel_type`/`gibbs_params` kwargs, dynamic suffix
  `_3dgibbs_w45` vs `_3dmatern_w45`
- `ebus_core/runner.py`: packs `KernelGibbsBlock` → `gibbs_params` dict including
  `anisotropy_lat_lon_ratio_bounds`
- `ebus_core/config_schema.py`: added `anisotropy_lat_lon_ratio_bounds` to `KernelGibbsBlock`
- `configs/californiav3/californiav3_d150_400_gibbs.yaml`: Source layer gibbs config

**Tests:** 12 new gibbs tests, all pass. 60 total passing, 0 new failures.

### Smoke run results — californiav3 Source layer (150–400m)
- **34 windows**, 32/34 pass RMSRE <5% (94%)
- **Median RMSRE: 2.54%** (matern baseline: 3.05%)
- **Z range: 0.61–1.16** (some underconfidence at Z<0.9 in later windows)
- **Runtime: 132s**
- Audit CSV + plots in `AEResults/aelogs/californiav3_..._d150_400_3dgibbs_w45/`

### Convergence warnings (signals for Gemini)
- `time_ls_init_days` hitting upper bound 45d frequently → widen to 60–90d
- `d_transition_init_km` hitting upper bound 700km on many windows → widen to 1000–1500 km
- `anisotropy_ratio` hitting lower bound 1.0 on ~40% of windows → optimizer wants
  isotropic or zonal; consider allowing down to 0.5 for Source layer

### Bugs fixed this session
- Empty kriging plots: `scale_*` NaN on gibbs path fed into `plot_kriging_snapshot`.
  Fix: store effective spatial scale (sigmoid at median dist_to_coast → degrees) so
  the snapshot function has real values. **Needs re-run to verify fix.**

---

## 2026-05-26 (session 15) — Portfolio page polished + MLOps section added

### Summary
Polished the GitHub Pages portfolio page (em-dashes, anisotropy plot, MLOps section) and
merged all changes to main. Reviewed the RG-Gibbs kernel plan. Branch cleanup.

### What was done

**Portfolio page changes (docs/index.html):**
- Removed all 23 em-dashes (replaced with `:`, `,`, `;` by context)
- Added Source layer anisotropy plot (`docs/images/anisotropy_source_layer.png`) in the
  Key Finding section with caption
- Added "Engineering Infrastructure" section (between Results and Key Finding) advertising
  the MLOps CLI: 3 capability cards (Config-Driven Runs, Immutable Manifests, Run Registry +
  Collision Guard), dark CLI code block (validate/analyze/list/show), stat chips
  (54 tests, Pydantic v2, SHA-256, JSONL registry)
- Fixed spacing in Gibbs v2 card: restored `Matérn` accent, removed `letter-spacing: .05em`
  from badges (was gapping words), collapsed `<em>k</em>` orphan onto same source line
- Switched back to `main`, deleted `temp-portfolio-push` workaround branch

**Specs/plans written:**
- `docs/superpowers/specs/2026-05-26-mlops-portfolio-section.md`
- `docs/superpowers/plans/2026-05-26-mlops-portfolio-section.md`

### PRs merged
- PR #5: em-dash removal + anisotropy image (merged to main via conflict resolution)
- PR #7: MLOps infrastructure section
- PR #8: Gibbs v2 spacing fixes

### Next up
- **[ACTIVE #1]** Presentation slides — deadline next week (combined anisotropy figure,
  kriging snapshot, depth-layer schematic, 4 slides)
- **[ACTIVE]** RG-Gibbs kernel — plan reviewed and ready, awaiting approval to execute

---

## 2026-05-25 (session 14) — Portfolio page built and deployed

### Summary
Brainstormed, specced, planned, and deployed a static GitHub Pages portfolio page for the project
at `https://avik2007.github.io/EBUS-Refugia-Heat-Analysis/`. Page matches the mhw-risk-profiler
visual design system (Bootstrap 5.3.2, Inter/system-ui, same CSS variables and component classes).

### What was built
- `docs/index.html` — 8-section static portfolio page (navbar, hero, pipeline, data coverage,
  results, key finding, what's next, footer)
- `docs/superpowers/specs/2026-05-25-portfolio-page-design.md` — design spec
- `docs/superpowers/plans/2026-05-25-portfolio-page.md` — implementation plan

### Key decisions
- **Static images only** (Option A): no Plotly, no JS — `float_tracks.png` + `ohc_kriged.png` +
  `rmsre_cv_overlay.png` in arch-img-wrap containers
- **Gibbs kernel** described in the v2 "What's Next" roadmap card with correct technical detail
  (`l(d)` sigmoid, `dist_to_coast`, `d₀`, `k`, L-BFGS-B)
- **Repo slug**: actual GitHub remote is `EBUS-Refugia-Heat-Analysis` (not `ArgoEBUSAnalysis`) —
  corrected in both GitHub links after deployment

### PRs merged
- PR #4: full portfolio page + accessibility/responsive fixes (aria-hidden, rel attrs, lazy images,
  col-md-4, data-bs-theme, navbar-brand as `<a>`)
- PR #5: closed (conflicting) — superseded by PR #6
- PR #6: URL slug fix (`ArgoEBUSAnalysis` → `EBUS-Refugia-Heat-Analysis`)

### Live URL
`https://avik2007.github.io/EBUS-Refugia-Heat-Analysis/` — returns 200

---

## 2026-05-19 (session 13) — 5-minute talk plan written

### Summary
Brainstormed a 4-slide mini-talk plan for a research presentation (5-min slot, ML-literate + mixed
academic audience). Audited all existing plot assets in `AEResults/`. Plan saved to
`docs/presentations/2026-05-19-mini-talk-plan.md`.

### Key decisions
- 4 slides: float census domain map → kriging snapshot → anisotropy contrast (Skin vs Source) → Z-score + Gibbs motivation
- THE result slide: Source layer anisotropy (ratio > 1.0, meridional dominance Jan–Apr + Jun–Aug) vs Skin (zonal throughout)
- Story arc: stealth warming question → Argo + 3D GPR → vertical anisotropy fingerprint → what's next (Gibbs)

### Assets to make before talk (in todo as #1)
1. Combined 2-panel anisotropy figure (Skin vs Source, same time axis)
2. Larger/cleaner kriging snapshot (optional)
3. Conceptual depth-layer schematic with CUC arrow (hand-draw or generate)

---

## 2026-05-04 (session 12) — Gemini Gibbs green-light + RG-Gibbs implementation plan written

### Summary
Read Gemini's 2026-05-04 verdict in `argo_gemini_actions/AE_gemini_recentactions.md`. Gemini confirmed
californiav3 Source layer regression fix (8.13% → 3.05% RMSRE, domain-clipping artifact resolved),
confirmed Source meridional anisotropy as California Undercurrent signature, confirmed Background
Z-spikes (>9.0) Jan-Feb + Sep 2015 as Pacific Blob non-stationarity events, and **green-lit GibbsKernel
implementation** with `dist_to_coast` as the coordinate for the learnable sigmoid l(x).

### Plan written
Saved comprehensive TDD implementation plan to
`docs/superpowers/plans/2026-05-04-rg-gibbs-kernel.md` (~750 lines, 9 tasks, ~40 bite-sized steps).

### Architecture decisions captured in plan
- `GibbsKernel` is a self-contained sklearn `Kernel` subclass in `argoebus_gp_physics.py`.
- Spatial Gibbs (anisotropic 2:1 lat:lon, sigmoid `l(d)` of dist_to_coast_km) × Matern(nu=0.5) in time.
- Lengthscale: `l(d) = l_min + (l_max - l_min) / (1 + exp(-k*(d - d_0)))`. l_min/l_max fixed
  (100/400 km), d_0 and k learnable, time_ls learnable in 3D mode. Theta = log-space.
- X stacked as `[lat_km, lon_km, time_scaled, dist_to_coast_km]` — last col read for lengthscale,
  never differenced. Lat/lon projected to local km via equirectangular at window centroid.
- Custom `_gibbs_optimizer` wraps scipy L-BFGS-B with finite-difference gradient (no analytic
  gradient v1 — kernel signals NotImplementedError if `eval_gradient=True`).
- Schema already wired: `KernelGibbsBlock` exists in `config_schema.py` with all hyperparameters;
  runner `dispatch_kwargs` forwards `kernel_type` already. Gap: `run_diagnostic_inspection` swallows
  `kernel_type` via `**_` (needs to actually use it); runner needs to pack `kernel_gibbs` block as
  `gibbs_params` dict.

### Files identified for modification (per plan)
- `ArgoEBUSCloud/ebus_core/argoebus_gp_physics.py` — add GibbsKernel + `_gibbs_optimizer` +
  `_lonlat_to_local_km`; modify `analyze_rolling_correlations` + `_build_kernel` closure for
  gibbs branch.
- `ArgoEBUSCloud/05_ae_update_tomatern0.5.py` — accept `kernel_type` + `gibbs_params` kwargs,
  swap suffix `_3dmatern_w45` → `_3dgibbs_w45` when `kernel_type='gibbs'`.
- `ArgoEBUSCloud/ebus_core/runner.py` — pack `KernelGibbsBlock` fields into `gibbs_params` dict
  in `dispatch_kwargs` when `cfg.gpr.kernel_type == 'gibbs'`.
- `ArgoEBUSCloud/test_mlops_foundation.py` — add ~10 new tests (sigmoid endpoints, kernel matrix
  symmetry/PSD/anisotropy, theta round-trip, bounds log-space, clone_with_theta, GP fit smoke,
  analyze_rolling_correlations gibbs branch, script 05 propagation, runner gibbs packing).
- `configs/californiav3/californiav3_d150_400_gibbs.yaml` — new (Source layer first run).

### Plan-mode notes for next session
- User wants approval per project CLAUDE.md hard stops before implementation begins.
- Two execution options offered: subagent-driven (recommended) or inline `executing-plans`.
- User switched to Opus 4.7 for plan writing; will re-evaluate model for execution.
- Next session: verify plan still applies, get user approval, choose execution mode, then
  begin Task 1 (GibbsKernel skeleton + sigmoid endpoint test).

---

## 2026-05-03 (session 11) — californiav3 Matérn baseline GPR complete; dist_to_coast Gibbs motivated

### Summary
Applied YAML fix (`time_ls_bounds_days: [15.0, 45.0]` in all 3 analysis configs). Ran GPR for all 3 layers.
Skin: median RMSRE 4.25%, 27/35 pass. Source: 3.05%, 32/35 pass (vs 8.13% in californiav2). Background: 2.50%, 35/35 pass.
Cross-layer Z-score pattern (chronic 0.5–0.9 + localized spikes) consistent across all 3 layers → stationary Matérn
cannot adapt near shelf break. User confirmed dist_to_coast as Gibbs l(x) motivation. Background Z-spikes (9–11)
at Jan-Feb + Sep 2015 likely Pacific Blob onset — flagged for Gemini.
Next: Gemini science verdict → green-light dist_to_coast GibbsKernel implementation.

---

## 2026-05-03 (session 10) — californiav3 ingestion complete; GPR blocked on YAML fix

### Summary
Investigated californiav3 state: feature branch already merged, 09c committed, bounds in ae_utils.py.
Wrote all configs, fixed 4 pipeline bugs in Script 02 + Script 05, ran all 3 ingestions successfully.
GPR analysis blocked by one YAML issue — fix ready, not yet applied (session ended).

### Configs written (all in `configs/californiav3/`)
- 3 analysis YAMLs: `*_d0_100_3dmatern_w45.yaml`, `*_d150_400_3dmatern_w45.yaml`, `*_d500_1000_3dmatern_w45.yaml`
- 3 ingestion YAMLs: `*_d0_100_ingest.yaml`, `*_d150_400_ingest.yaml`, `*_d500_1000_ingest.yaml`
- All 6 validate clean via `aebus_cli.py validate`

### Ingestion — SUCCESS
All 3 parquets written to S3 and registered in `AEResults/run_registry.jsonl`:
- `californiav3_20150101_20151231_res0_5x0_5_t10_0_d0_100`
- `californiav3_20150101_20151231_res0_5x0_5_t10_0_d150_400`
- `californiav3_20150101_20151231_res0_5x0_5_t10_0_d500_1000`

### Pipeline bugs fixed in `02_ae_cloud_run.py`
1. **`run_ingestion_pipeline()` wrapper** — replaced bare alias with a wrapper that absorbs
   runner extras (`date_start`, `date_end`, `worker_region`, `s3_bucket`) before calling
   `run_cloud_pipeline()`. Previous alias caused `TypeError: unexpected keyword argument`.
2. **ERDDAP URL encoding** — `>` → `%3E`, `<` → `%3C`; URL now points to `erddap.ifremer.fr`
   directly (skips 302 redirect). Previous unencoded operators caused fsspec glob-char error.
3. **Cluster try/finally** — wrapped all post-cluster code in try/finally so `cluster.shutdown()`
   always fires even on ERDDAP/Dask/S3 errors. Previous code leaked clusters on pre-S3 failures.
4. **Cartopy cache pre-warm** — `client.run(_warm_cartopy_cache)` downloads Natural Earth 10m
   coastline shapefile on each worker before map_partitions. Previous concurrent download caused
   `struct.error: unpack requires buffer of 2752 bytes` shapefile corruption.

### Pipeline bug fixed in `05_ae_update_tomatern0.5.py`
5. **`**_` kwarg absorber** — added `**_` to `run_diagnostic_inspection()` signature to absorb
   runner extras (`mode`, `kernel_type`, `window_size_days`, `min_bins`, `noise_val`). These
   match the hardcoded values inside the function; previously caused `TypeError: unexpected kwarg`.

### GPR analysis — BLOCKED (easy fix)
`aebus analyze` fails with `TypeError: 'NoneType' object is not subscriptable` in
`analyze_rolling_correlations` at `time_ls_bounds_days[0]`. Cause: analysis YAMLs have
`time_ls_bounds_days: null` but Script 05 requires a tuple. Fix for next session:
Set `gpr.time_ls_bounds_days: [15.0, 45.0]` in all 3 analysis YAMLs, then re-run analyze.

### Tests
54/54 passing throughout all changes.

---

## 2026-05-02 (session 9) — MLOps audit complete; all 5 gaps fixed; main clean

### Summary
- Merged `feat/mlops-phase2` (PR #1) to main — full MLOps foundation (Phases 1–5), 46 tests
- Fixed all 5 Gemini audit gaps on branch `fix/mlops-audit-gaps-2-5` (PR #2), merged to main — 54 tests
- README updated with Data Coverage section (float census scripts) and backfill/test-suite blurbs

### README updates
- Added **Data Coverage** section documenting `09_ae_longterm_float_census.py` and `09b_ae_analyze_float_census.py` (unique-float density maps 1999–2024; domain-recommendation stats for californiav3)
- Expanded MLOps section: backfill blurb (18 historical configs from audit logs) + 44-test count

### Gap 1 (CRITICAL) — Fixed before merging PR #1
**File:** `ArgoEBUSCloud/ebus_core/runner.py:run_analysis():dispatch_kwargs`
- `spatial_ls_upper_bound` never passed to GPR shim; `lat_ls_bounds`/`lon_ls_bounds` silently ignored
- Fix: compute `max(lat_ls_bounds[1], lon_ls_bounds[1])` and add to `dispatch_kwargs` when both set; omit for legacy null-bounds configs
- 2 regression tests; commit `be013be`

### PR #1 merged: `feat/mlops-phase2` → `main` (46 tests)

### Gaps 2–5 — subagent-driven on `fix/mlops-audit-gaps-2-5` (PR #2)

**Gap 3 — Physics depth cross-validation** (`config_schema.py`)
- `_physics_depth_within_range` validator: `ohc_depth_top_m >= depth_range[0]`, `ohc_depth_bot_m <= depth_range[1]`
- 3 tests; `AnalysisConfig` docstring updated; commit `a76c2ca`

**Gap 5 — Backfill metadata** (`config_schema.py` + `backfill.py`)
- `BackfillMetadataBlock` with `recovered_fields` / `assumed_fields`; field added to `AnalysisConfig`
- `_parse_suffix` now returns `(dict, frozenset[recovered])` — eliminates duplicate token-detection in `backfill_configs`
- 18 YAMLs regenerated; 2 tests; commits `8785cca`, `f0cc102`

**Gap 4 — Centralize fmt_dec** (`ae_utils.py` + `runner.py` + `backfill.py`)
- `fmt_dec` public in `ae_utils`; `runner._fmt_dec` deleted; `backfill._infer_s3_path` inline closure deleted
- 1 test; commit `49492b5`

**Gap 2 — Registry status field** (`manifest.py` + `runner.py`)
- `status: "finalized"/"incomplete"` on every registry entry; checks audit CSV on disk post-dispatch
- Non-dict dispatch result forces `"incomplete"` unconditionally
- 2 tests; commits `8acdb1c`, `6bed512`

### PR #2 merged: `fix/mlops-audit-gaps-2-5` → `main` (54 tests)
All Gemini audit gaps closed. No open issues in MLOps layer.

### State after session
- Branch: `main` — 54 tests passing
- Float census scripts (`09`, `09b`, notebook) still untracked — science work, not yet committed

---

## 2026-04-30 (session 8) — MLOps Foundation Phase 5: Docs complete

Phase 5 fully complete on branch `feat/mlops-phase2`. 4 doc changes written.

- `README.md`: added MLOps Tooling section + `aebus` quickstart (validate/analyze/list/show)
- `CLAUDE.md`: added Config-Driven Workflow section (preferred entry point; scripts = escape hatch)
- `ae_file_structure.txt`: documented 8 new files — `config_schema.py`, `manifest.py`, `runner.py`, `backfill.py` (ebus_core/), `10_ae_backfill_configs.py`, `aebus_cli.py`, `test_mlops_foundation.py`, `configs/` tree
- `configs/README.md`: new file — schema field reference, versioning table, backfill null-field conventions

All Phase 4 + Phase 5 changes now ready to commit together.

---

## 2026-04-30 (session 7) — MLOps Foundation Phase 4: Backfill complete (44 tests)

Phase 4 fully complete on branch `feat/mlops-phase2`. 44 tests passing (up from 41).
18 `configs/*.yaml` files written. All round-trip via `load_config` + `derive_run_id`.

### Branch + test state

- Branch: `feat/mlops-phase2`
- Tests: 44 passing
- Last commit: `755ca59` (unchanged — no commit yet this session; Phase 5 docs will commit)
- New untracked: `ArgoEBUSCloud/ebus_core/backfill.py`, `ArgoEBUSCloud/10_ae_backfill_configs.py`, `configs/california/` (15 YAMLs), `configs/californiav2/` (3 YAMLs)

### Schema changes — `ebus_core/config_schema.py`

- Added `List` to imports.
- `GPRBlock`: `noise_val`, `time_ls_bounds_days`, `lat_ls_bounds`, `lon_ls_bounds` made `Optional` (null permitted for legacy backfill). Added `noise_vals_audit: Optional[List[float]] = None` (per-window empirical noise from audit CSV). Added `_noise_val_positive` field validator (skips when None). Updated `_ls_bounds_ordered` to also validate `time_ls_bounds_days` and skip all three when None.
- `IngestionConfig` + `AnalysisConfig`: added `legacy_backfill: bool = False`.
- `AnalysisConfig._no_bin_aliasing`: both bin-aliasing checks (step_size_days and time_ls_bounds_days) now skip entirely when `legacy_backfill=True`. This was necessary because the `_t1s10` experimental run had `step_size_days=10 < time_step=30` deliberately.
- New `AnalysisConfig._non_legacy_complete` validator: when `legacy_backfill=False`, asserts `gpr.noise_val`, `gpr.lat_ls_bounds`, `gpr.lon_ls_bounds` are all non-None.

### New files

**`ArgoEBUSCloud/ebus_core/backfill.py`** — core backfill logic:
- `_RUN_ID_PATTERN` regex decomposes canonical run_id into 9 groups.
- `_fmt_to_float(s)` — reverses `_fmt_dec` (e.g. `"0_5"` → `0.5`).
- `_parse_run_id(run_id)` → dict with all config fields recoverable from the run_id.
- `_parse_suffix(suffix, time_step)` → infers mode, kernel_type, window_size_days, min_bins, step_size_days from suffix tokens. step_size_days defaults to time_step when not in suffix.
- `_read_noise_vals(aelog_dir, run_id)` → reads all `noise_val` column values from audit CSV as `List[float]`.
- `_infer_s3_path(...)` → constructs expected S3 parquet URI from config fields.
- `backfill_configs(aelogs_root, configs_root, today)` → main fn. Walks dirs, writes one YAML per dir with null for unrecoverable fields + `legacy_backfill=true`.

**`ArgoEBUSCloud/10_ae_backfill_configs.py`** — CLI wrapper that calls `backfill_configs` with project-relative paths.

### Tests added (3 new)

- `test_legacy_backfill_marker_permits_null_provenance` — AnalysisConfig with `legacy_backfill=True` and all 4 gpr fields null parses without error.
- `test_non_legacy_config_requires_gpr_bounds` — same config with `legacy_backfill=False` raises ValidationError.
- `test_backfilled_configs_round_trip` — fixture aelog dir + audit CSV → `backfill_configs` → `load_config` → `derive_run_id` matches source dir name; `noise_vals_audit` matches CSV rows; null fields are null.

### Backfill output

18 YAMLs produced and all round-trip verified:
- `configs/california/` — 15 files (all `california` t30 runs including 2D-RBF, matern variants, experiment suffixes)
- `configs/californiav2/` — 3 files (FX2 canonical Skin/Source/Background)

Unrecoverable fields written as null: `noise_val`, `time_ls_bounds_days`, `lat_ls_bounds`, `lon_ls_bounds`.
Recovered from audit CSV: `noise_vals_audit` (list of per-window optimized noise).
Recovered from suffix: mode, kernel_type, window_size_days, min_bins, step_size_days.

Last updated: 2026-04-30 (session 7)

---

## 2026-04-30 (session 6) — MLOps Foundation Phase 3: CLI complete (41 tests)

Phase 3 fully complete on branch `feat/mlops-phase2`. 41 tests passing (up from 36).

### Branch + test state

- Branch: `feat/mlops-phase2`
- Tests: 41 passing
- Last commit: `755ca59`

### Commit 58e43c8 — feat(mlops): aebus CLI with validate subcommand

**Task 3.1.** Created `ArgoEBUSCloud/aebus_cli.py`:
- argparse skeleton with `prog="aebus"` and required subcommand
- `cmd_validate(args)` — loads config via `load_config`, derives run_id, prints `config_kind` / `run_id` / `manifest` path. Returns exit 2 on ValidationError.
- `main(argv)` — wires subparsers, raises SystemExit.
- Path injection: `sys.path.insert(0, str(_HERE))` so `python ArgoEBUSCloud/aebus_cli.py` works from repo root.
- Tests added: `test_cli_validate_prints_run_id`, `test_cli_validate_bad_yaml_exits_2`.

### Commit 82c76c9 — feat(mlops): aebus analyze + ingest subcommands with collision exit code 3

**Task 3.2.** Extended `aebus_cli.py`:
- `cmd_analyze` — validates config kind, calls `run_analysis`, catches `ManifestCollisionError` → exit 3.
- `cmd_ingest` — same pattern for ingestion.
- `p_ana` + `p_ing` subparsers with `--registry` and `--force-overwrite` flags.
- Plan test YAML contained removed field `spatial_ls_upper_bound` (superseded by §A.2 split-anisotropy); dropped from test fixture.
- Test added: `test_cli_analyze_collision_aborts`.

### Commit 755ca59 — feat(mlops): aebus list + show subcommands query the registry

**Task 3.3.** Extended `aebus_cli.py`:
- `cmd_list` — reads `registry.jsonl`, filters by `--region` / `--kind`, prints fixed-width table.
- `cmd_show` — looks up `run_id` in registry, reads and prints `manifest.json`.
- `p_list` + `p_show` subparsers registered.
- Tests added: `test_cli_list_filters_by_region`, `test_cli_show_prints_manifest_json`.
- Plan used `json` but test file imports it as `_json`; fixed consistently.

### Note on plan test YAML

Plan's `test_cli_analyze_collision_aborts` fixture used `spatial_ls_upper_bound: 10` — field removed from `GPRBlock` in §A.2 (split into `lat_ls_bounds` / `lon_ls_bounds`). Dropped silently; no schema change needed.

---

## 2026-04-30 (session 5) — MLOps Foundation Phase 2: Tasks 2.3, 2.5, 2.4 complete

Phase 2 fully complete on branch `feat/mlops-phase2`. 36 tests passing.

### Branch + test state

- Branch: `feat/mlops-phase2`
- Tests: 36 passing (up from 34 at session start)
- Last commit: `3f2c8d6`

### Commit ca696e5 — feat(mlops): run_analysis wraps existing GPR fn with manifest + collision detection

**Task 2.3.** Appended to `ArgoEBUSCloud/ebus_core/runner.py`:
- `_call_run_diagnostic_inspection(**kwargs)` — shim that loads script 05 via importlib
  and calls `run_diagnostic_inspection`. Tests monkeypatch this whole function.
- `run_analysis(cfg, registry_path, force_overwrite)` — dispatches to shim, times run,
  builds manifest, writes manifest.json, appends registry.
- dispatch_kwargs excludes `spatial_ls_upper_bound` — field absent from GPRBlock after
  §A.2 split-anisotropy redesign (was `lat_ls_bounds`/`lon_ls_bounds`).
- Test was pre-written in test file (caused ImportError at collection time); test now passes.
- Updated imports: added `shutil`, `time as _time`, `ManifestCollisionError`,
  `append_registry`, `check_collision`, `write_manifest` from manifest module.

### Commit d0f609e — feat(mlops): expose run_ingestion_pipeline seam in script 02

**Task 2.5.** Added `run_ingestion_pipeline = run_cloud_pipeline` alias to
`02_ae_cloud_run.py` just before `__main__`. One-line seam so runner shim can
dispatch by a stable, intent-clear name. Chose Option A (alias) over Option B
(change shim) because Option B would fail in production due to kwargs mismatch.

### Commit 3f2c8d6 — feat(mlops): run_ingestion wraps existing cloud-ingest pipeline

**Task 2.4.** Appended to `ArgoEBUSCloud/ebus_core/runner.py`:
- `INGESTION_AELOGS_DIR` — module-level Path constant, monkeypatchable by tests.
- `_call_run_ingestion(**kwargs)` — shim that loads script 02 via importlib and calls
  `run_ingestion_pipeline`. Raises RuntimeError if seam absent.
- `run_ingestion(cfg, registry_path, force_overwrite)` — mirrors run_analysis pattern.
  dispatch_kwargs includes date_start, date_end, n_workers, worker_region, s3_bucket.

---

## 2026-04-30 (session 4) — MLOps Foundation Phase 2: Tasks 2.1 + 2.2 complete

Phase 2 started on branch `feat/mlops-phase2`. Two tasks complete, three remain.

### Branch + test state

- Branch: `feat/mlops-phase2` (created this session from `main` at `084c7e6`)
- Tests: 34 passing (up from 29 at session start)
- Last commit: `ecc3828`

### Commit 148c11e — feat(mlops): derive_run_id matches existing canonical naming

**Task 2.1.** Created `ArgoEBUSCloud/ebus_core/runner.py` with:
- `derive_run_id(cfg)` — reproduces the canonical run_id pattern used by existing
  scripts (region_YYYYMMDD_YYYYMMDD_res{lat}x{lon}_t{time}_d{d0}_{d1}[{run_suffix}])
- `_fmt_dec(x)` — float → underscore decimal string (0.5 → "0_5", 10.0 → "10_0")
- Verbose comments explaining backward-compat rationale, why d0/d1 are raw ints
  (not through _fmt_dec), and run_suffix leading-underscore ownership
- 2 new tests: AnalysisConfig and IngestionConfig canonical patterns
- Two-stage review: spec compliant ✅, code quality NEEDS_WORK (comments) → fixed → APPROVED ✅

### Commit 13acc75 — feat(mlops): build_manifest assembles full manifest dict from config + metadata

**Task 2.2.** Appended `build_manifest(cfg, outputs, inputs_extra, duration_sec, conda_list_dest, cwd=None)` to runner.py:
- Pure function (no file IO) assembles full manifest dict with 12 top-level keys
- §A.4: teos10_convention="gsw-3.x" injected into env block
- inputs block branches on AnalysisConfig vs IngestionConfig
- 3 new tests: required top-level keys, §A.4 erddap lineage, IngestionConfig branch
- Spec compliant ✅

### Commit ecc3828 — fix(mlops): build_manifest config fields win over inputs_extra; add ingestion test

**Task 2.2 code-review fix.** Code review found:
- C1 (Critical): inputs_extra spread was LAST, silently overwriting config-derived fields
  Fixed: reversed merge order so config fields (source, s3_path, ingestion_run_id) come last
- I1: teos10 comment expanded to explain convention-family-tag vs version-pin semantics
- I2: docstring OUTPUT section now enumerates all 12 keys
- I3: added test_build_manifest_ingestion_config (IngestionConfig branch coverage)
- Code quality APPROVED ✅

### Kwargs drift documented

`run_diagnostic_inspection` in `05_ae_update_tomatern0.5.py` does NOT accept: mode,
kernel_type, window_size_days, min_bins, noise_val. `spatial_ls_upper_bound` is in the
function signature (default=10) but NOT in GPRBlock. Task 2.3 shim must filter kwargs
accordingly. (To be documented in AE_claude_lessons.md in next session.)

### Open tasks — Phase 2

- Task 2.3 (run_analysis wrapper): IN PROGRESS — implementer agent was dispatched
  but was interrupted by context limit. Full context + kwargs-drift analysis prepared.
  Resume point: dispatch fresh implementer subagent with the prompt built in this session.
- Task 2.5 (callable seam audit): pending
- Task 2.4 (run_ingestion wrapper): pending, blocked on Task 2.5

Last updated: 2026-04-30 (session 4)

---

## 2026-04-30 (session 3) — MLOps Foundation Phase 1: Tasks 1.1–1.8, all complete

Phase 1 of the MLOps foundation is fully implemented and committed. 29 tests
pass. All work on branch `main`.

### Commit bd018b9 — chore(mlops): hoist QCPolicyBlock test import to module top

Landed the deferred Task 1.1 code-review nit (I3): promoted
`from ebus_core.config_schema import QCPolicyBlock` from inside the
`test_qc_policy_defaults_and_validation` body to module-top alongside
the existing `IngestionConfig` import. Comment-only + import-hygiene; no
behaviour change. 2 tests still pass.

### Commit 1deb899 — feat(mlops): add IngestionConfig validators for region, depth, dates

Task 1.2. Three validators added to `IngestionConfig`:
- `_region_in_registry`: calls `get_ebus_registry()`, rejects unknown regions
- `_depth_range_ordered`: rejects `depth_range` where top < 0 or top >= bottom
- `_dates_ordered`: model_validator rejecting date_start >= date_end
4 new tests (unknown key, unknown region, bad dates, bad depth). 6 tests pass.

### Commit c9698f1 — chore(mlops): fix validator Raises comments

Code-review fix: changed "Raises: ValueError" to
"Raises: pydantic.ValidationError (wraps ValueError)" in all three new
validator header comments. Comment-only; no behaviour change.

### Commit cca8837 — feat(mlops): add AnalysisConfig with GPR/input/output/physics sub-blocks and bin-aliasing rule

Task 1.3 with §A.2 + §A.3 amendments applied.

New classes in `config_schema.py`:
- `KernelRBFBlock`, `KernelMatern05Block` — empty placeholder kernel blocks
- `KernelGibbsBlock` — full RG-Gibbs sigmoid-of-dist_to_coast params
  (l_min_km, l_max_km, d_transition, k_steepness, anisotropy_lat_lon_ratio,
  climatology_source per 2026-04-26 l(x) directive)
- `GPRBlock` — §A.2: lat_ls_bounds + lon_ls_bounds split (NOT spatial_ls_upper_bound),
  polymorphic kernel sub-blocks with `_kernel_sub_block_exclusive` validator that
  auto-instantiates the matching block; `_ls_bounds_ordered` on both bound fields
- `PhysicsParamsBlock` — §A.3: OHC integration constants, _depth_top_below_bot validator
- `AnalysisInputBlock` — s3/ingestion_run pointer with _exactly_one_pointer validator
- `OutputsBlock` — artifact dirs
- `AnalysisConfig` — top-level with _region_in_registry, _depth_range_ordered,
  _no_bin_aliasing (step_size_days >= time_step AND time_ls_bounds lower >= time_step),
  physics_params field

6 new tests including §A.6 additions: polymorphic_kernel_blocks_exclusive,
lat_lon_ls_bounds_split_validates, physics_params_depth_ordering. 12 tests pass.

### Commit e1c152e — fix(mlops): split _no_bin_aliasing/_dates_ordered, fix setattr idiom, add 3 tests

Code-review fixes for Task 1.3:
- C1: Split `_no_bin_aliasing` + `_dates_ordered` into two separate validators
  so Pydantic can surface both errors independently
- I1: `object.__setattr__` → `setattr` in `_kernel_sub_block_exclusive` (correct
  Pydantic v2 idiom for non-frozen models)
- M1: Full header comment on `AnalysisConfig._depth_range_ordered`
- Added: `test_analysis_config_bad_dates_rejected`, `test_analysis_input_block_ingestion_run_requires_run_id`,
  `test_gpr_gibbs_auto_instantiates_kernel_block`. 15 tests pass.

### Commit 1152903 — feat(mlops): add load_config() YAML loader dispatching on config_kind

Task 1.4. `load_config(path)` in `config_schema.py`:
- Reads YAML with `yaml.safe_load`
- Dispatches to `IngestionConfig` or `AnalysisConfig` on `config_kind`
- Raises ValueError if top-level is not a mapping or config_kind missing/unknown
Added `yaml` + `pathlib.Path` + `Union` imports. 2 new tests. 17 tests pass.

### Commit 0b1110a — feat(mlops): canonicalize configs and compute sha256 hash

Task 1.5. New file `ArgoEBUSCloud/ebus_core/manifest.py` with:
- `canonical_config_dict(cfg)` — model_dump(mode='json'), strip _HASH_EXCLUDE
  (description), recursively sort all dict keys
- `config_hash(cfg)` — sha256 hex digest of json.dumps(canon)
4 new tests: excludes description, stable across description, changes with real
field, 64-char hex. 21 tests pass.

### Commit 2896cb3 — feat(mlops): capture git, conda env, and host metadata for manifests

Task 1.6. Added to `manifest.py`:
- `KEY_PACKAGES` tuple: scikit-learn, xarray, numpy, pandas, gsw, coiled, dask,
  matplotlib, cartopy, scipy (§A.4 scipy added)
- `capture_code(cwd)` — git rev-parse HEAD, --porcelain, --abbrev-ref HEAD via subprocess
- `capture_env(conda_env_name, conda_list_dest)` — conda list --json; inlines
  KEY_PACKAGES versions; optionally writes full conda_list.txt
- `capture_host()` — socket.gethostname() + platform.platform()
3 new tests. 24 tests pass.

### Commit 084c7e6 — feat(mlops): manifest read/write, collision detector, and run registry

Tasks 1.7 + 1.8.

Task 1.7 additions to `manifest.py`:
- `ManifestCollisionError` — Exception subclass for run_id collision
- `write_manifest(manifest, path)` — json.dump with indent=2, sort_keys, mkdir -p
- `read_manifest(path)` — json.load
- `check_collision(manifest_path, new_hash)` → "fresh" / "rerun" / raises
  ManifestCollisionError (with both hashes in message)

Task 1.8 additions:
- `_REGISTRY_FIELDS` tuple — canonical JSONL line schema
- `append_registry(manifest, registry_path, manifest_path)` — appends one
  denormalized JSON line per run to AEResults/run_registry.jsonl

5 new tests: roundtrip, collision_no_existing, collision_same_hash,
collision_different_hash, append_registry_appends_one_line. 29 tests pass.

### End state

- Branch: `main`
- Last commit: `084c7e6`
- 29 tests passing
- Files created this session:
  - `ArgoEBUSCloud/ebus_core/config_schema.py` (expanded: AnalysisConfig + sub-models)
  - `ArgoEBUSCloud/ebus_core/manifest.py` (new)
  - `ArgoEBUSCloud/test_mlops_foundation.py` (expanded: 29 tests)
- Working tree dirty: `.gitignore` (M), `argo_claude_actions/` (M),
  `argo_gemini_actions/` (M, pre-existing), `.claude/`, `09_*`,
  `float_census_viewer.ipynb` (untracked, separate work)

Last updated: 2026-04-30 (session 3)

---

## 2026-04-26 (session 2) — MLOps Foundation: side-decision commits + Task 1.1 implementation

### Commit e93ae01 — docs: Gemini RG-Gibbs + MLOps review specs + brainstorm plan

Side-decision 1 from prior session resolved: tracked the 4 untracked Gemini
specs that the plan §A amendment block references (so future readers can
trace amendment provenance). Files added:
- `docs/superpowers/specs/2026-04-11-rg-gibbs-nonstationary-gpr-design.md`
- `docs/superpowers/specs/2026-04-26-fx2-diagnostics-verdict.md`
- `docs/superpowers/specs/2026-04-26-mlops-review-results.md`
- `docs/superpowers/specs/2026-04-26-rg-gibbs-l-x-directive.md`
- `argo_claude_actions/brainstorming/RG_Gibbs_NonStationary_Model_Plan.md`

### Commit 2f1e570 — feat(pipeline): dist_to_coast feature + californiav3

Side-decision 2 resolved: committed Gemini's `dist_to_coast` integration
so Phase 1 diff lands purely on top of stable pipeline state. Files:
- `ArgoEBUSCloud/ebus_core/ae_utils.py` — new `get_coastline_points()`
  + `calculate_dist_to_coast()` (KDTree on 3D ECEF unit-vector space +
  exact Haversine on nearest vertex; isotropic-on-sphere). Adds
  `californiav3` registry entry (lat 30–48, lon -135 to -115).
- `ArgoEBUSCloud/ebus_core/argoebus_thermodynamics.py` —
  `estimate_ohc_from_raw_bins()` stamps `dist_to_coast_km` on every grid
  center.
- `ArgoEBUSCloud/01_ae_cloud_ingestion.py` /
  `ArgoEBUSCloud/02_ae_cloud_run.py` — added `dist_to_coast_km` +
  `platform_number` to dask meta schema.
- `CLAUDE.md` + `ae_file_structure.txt` — doc updates.

Files DELIBERATELY left uncommitted: `.gitignore` (M), the `argo_*_actions/`
diaries (M), `.claude/` (untracked, personal), the new `09_*` float census
scripts + `float_census_viewer.ipynb` (untracked, separate work). Out of
scope per todo.

### Commit a27d324 — feat(mlops): IngestionConfig pydantic stub + first valid-parse test

**Task 1.1 implementation, dispatched via subagent-driven-development skill.**
Implementer = sonnet general-purpose. TDD followed (test wrote first,
ran red, then green). Files created:
- `ArgoEBUSCloud/ebus_core/config_schema.py` (88 lines) — module
  docstring; `CloudBlock`, `S3Block`, `QCPolicyBlock`, `IngestionConfig`
  pydantic v2 models. §A.1 amendment folded in: `QCPolicyBlock` carries
  `argo_qc_flags_accepted=[1, 2]` default, `_flags_in_argo_domain`
  validator rejects flags outside `{1,2,3,4,5,8,9}`. Project verbose-comment
  rule honored on every field.
- `ArgoEBUSCloud/test_mlops_foundation.py` (49 lines) — 2 tests:
  `test_ingestion_config_valid_minimal` (plan stub) +
  `test_qc_policy_defaults_and_validation` (§A.6 amendment).
  `cd ArgoEBUSAnalysis && conda run -n ebus-cloud-env pytest
  ArgoEBUSCloud/test_mlops_foundation.py -v` → `2 passed`.

### Two-stage review for Task 1.1

**Spec compliance review (sonnet general-purpose):** ✅ Spec compliant.
Confirmed every required class/field/validator/default present, both tests
present, exactly 2 files touched, commit msg + co-author trailer correct.

**Code-quality review (superpowers:code-reviewer):** Approved with minor
fixes. Findings:
- **I1** (Important): `IngestionConfig` lacks `depth_range[0] < depth_range[1]`
  validator. **CONTROLLER DEFERRED to Task 1.2** — Task 1.2 is explicitly
  "IngestionConfig validation rules" (plan:346). Adding now violates
  surgical-changes rule and TDD-incremental design.
- **I2** (Important): `test_ingestion_config_valid_minimal` only spot-checks
  3 attributes. **CONTROLLER DEFERRED** — plan stub spec listed exactly
  those 3 assertions; expanding is over-spec.
- **I3** (Important): `from ebus_core.config_schema import QCPolicyBlock`
  is inside `test_qc_policy_defaults_and_validation` body instead of at
  module top. **NOT FIXED** — implementer dispatch was REJECTED by user
  (context-limit interrupt) before the fix landed. Fix is one edit:
  promote import to module top alongside the existing IngestionConfig
  import.
- M1/M2/M3 (Minor): worker_region open string, notes default `""` vs
  `Optional[str]=None`, premature fixture extraction. All deferred per
  surgical-changes.

### Workflow notes

- Subagent-driven-development skill loaded; implementer-prompt + spec-
  reviewer-prompt + code-quality-reviewer-prompt templates used verbatim.
- TaskCreate seeded all 12 Phase-1+ tasks (#1–#12); Task 1.1 currently
  status `in_progress` because I3 fix not yet committed.
- Working on branch `main` (per project hard-stop default; user did not
  request a feature branch when authorizing Task 1.1 start).

---

## 2026-04-26 — MLOps Foundation: Gemini-review amendments + Phase 0 env install

Two commits landed this session:

### Commit 3bc7b75 — spec+plan amendments per Gemini review

Gemini review (`docs/superpowers/specs/2026-04-26-mlops-review-results.md`)
returned "Approved with conditions." Plus a separate l(x) directive
(`docs/superpowers/specs/2026-04-26-rg-gibbs-l-x-directive.md`) — learnable
sigmoid of `dist_to_coast_km` with fixed `l_min`/`l_max` and learnable
`d_0`/`k`, 2:1 lat:lon anisotropy.

Spec edits (`docs/superpowers/specs/2026-04-25-mlops-foundation-design.md`):
- §3 IngestionConfig: new `qc_policy` block (Argo flag whitelist + exclusions)
- §3 AnalysisConfig.gpr: replaced `spatial_ls_upper_bound` with split
  `lat_ls_bounds` + `lon_ls_bounds`; added polymorphic kernel sub-blocks
  (`kernel_rbf` / `kernel_matern05` / `kernel_gibbs`); commented
  `kernel_gibbs` placeholder reflects 2026-04-26 l(x) directive verbatim
- §3 AnalysisConfig: new `physics_params` block (OHC ref pressure, TEOS-10
  convention, QC thresholds)
- §3 validation rules expanded
- §4 manifest: added `inputs.erddap_dataset_id` + `erddap_server_url` +
  `data_access_timestamp`; `key_packages` whitelist gains scipy;
  `env.teos10_convention` top-level
- §6 backfill: null over assumed defaults; `legacy_backfill: true` marker;
  depth ranges recorded verbatim (no rewrite to 2026-04-26 RG-aligned bounds)
- §9 RG-Gibbs forward-reference now points at the reserved `kernel_gibbs`
  sub-block shape

Plan edits (`docs/superpowers/plans/2026-04-25-mlops-foundation.md`):
- New §A "2026-04-26 Amendment Block" inserted before Phase 0. Provides
  Pydantic shapes for `QCPolicyBlock`, `KernelGibbsBlock`, `PhysicsParamsBlock`;
  rules for the polymorphic kernel validator; ERDDAP+TEOS-10 manifest
  additions; backfill null policy; six new test cases.
- Existing per-task text in Phase 1 / Phase 4 is unchanged — implementer
  subagents read §A in addition to each task and apply where they conflict.

### Commit 59d752d — Phase 0 env install

- `pip install pydantic>=2.0 pytest>=7.0` into `ebus-cloud-env`. Live
  versions: pydantic 2.13.3, pytest 9.0.3.
- Added the same two lines to the `pip:` block in
  `ArgoEBUSCloud/ocean_cloud.yml` (the active env spec for this project).
- Same additions to `ocean_env_clean.yml` (the `oceanography` env, not
  `ebus-cloud-env` — note env name mismatch). Followed plan instruction
  literally; if Avik wants only the active env spec touched, this can be
  reverted.

### Workflow housekeeping

- Stashed 4 narrative md files (claude+gemini action dirs) before spec/plan
  edits to keep the WIP narrative cleanly separable. Popped at end.
- Did NOT add Gemini's untracked specs to git
  (`2026-04-26-mlops-review-results.md`,
  `2026-04-26-fx2-diagnostics-verdict.md`,
  `2026-04-26-rg-gibbs-l-x-directive.md`,
  `2026-04-11-rg-gibbs-nonstationary-gpr-design.md`,
  `argo_claude_actions/brainstorming/`). Avik's call whether to commit
  these as part of a future doc commit.
- Did NOT touch the existing modified pipeline files
  (`01_ae_cloud_ingestion.py`, `02_ae_cloud_run.py`, `ae_utils.py`,
  `argoebus_thermodynamics.py`) — those are Gemini's `dist_to_coast`
  integration, done work, untouched by Phase 0.
- Did Phase 0 inline (5 trivial steps); subagent dispatch starts at Phase 1.

### Resume point for next session

Top of `AE_claude_todo.md` updated: Phase 0 retired, Phase 1 is now the
top priority. Read the plan amendment block §A FIRST, then dispatch the
first implementer subagent for Task 1.1 per `superpowers:subagent-driven-development`.

Two follow-ups noted in todo: (a) decide whether to commit Gemini's
untracked specs, (b) verify `02_ae_cloud_run.py` exposes a top-level
`run_ingestion_pipeline(**kwargs)` callable before Task 2.5 (still open
dependency from the original todo).

---

## 2026-04-25 — MLOps Foundation: Brainstorm + Spec + Plan (no code yet)

Full brainstorming session for the MLOps showcase initiative (top of 2026-04-24
todo). Used `superpowers:brainstorming` then `superpowers:writing-plans` skills.
Three artifacts produced and committed (commit `d119377`).

### Decisions reached during brainstorm
- **Audience:** sequenced — practitioner-grade infra first, then hiring-target
  demo polish layered on top.
- **Top pains:** region scaling (B) + reproducibility (C). Tightly coupled, so
  treat as one MLOps foundation.
- **Scope tiers:** A = config-driven runs + manifests + thin CLI (this spec).
  B = MLflow/W&B (next spec). C = pip pkg + Docker + dashboard (long-term).
- **Refactor strategy:** additive only. No existing script touched. Old
  `__main__` blocks remain as escape hatch.
- **Stage separation:** two configs (`IngestionConfig`, `AnalysisConfig`).
  Analysis manifest cross-references ingestion manifest hash for full lineage.
- **Run identity:** preserve current `run_id` pattern verbatim. Disambiguate by
  collision detector that compares `config_hash` of existing manifest vs new
  run; abort-with-diff if differ.
- **Manifest contents:** identity + config + lineage + duration_sec ONLY. No
  `metrics_summary`, no plot enumeration, no `config_path`. Results live in
  audit CSV; manifest stays pure-provenance.
- **Registry:** JSONL (`AEResults/run_registry.jsonl`), append-only, fixed
  schema_version=1 line shape.
- **Backfill:** configs only (skip retro-manifests — too low fidelity).

### Files committed (commit d119377)
- `docs/superpowers/specs/2026-04-25-mlops-foundation-design.md` — full spec,
  10 sections, ~430 lines
- `docs/superpowers/plans/2026-04-25-mlops-foundation.md` — 16-task TDD
  implementation plan, 6 phases (~1100 lines)
- `argo_gemini_actions/AE_gemini_todo.md` — top entry asks Gemini to review
  the spec before implementation begins

### What was NOT done
- No implementation code written. Per project CLAUDE.md hard stop, code only
  starts after explicit per-session plan approval.
- No env changes (pydantic + pytest install is Plan Phase 0, deferred).
- Existing dirty files (01/02/ae_utils/argoebus_thermodynamics, CLAUDE.md,
  ae_file_structure.txt, etc.) untouched — those are Avik's in-progress work.

### Resume instructions for next session
Top of `AE_claude_todo.md` now lists "Execute MLOps Foundation Plan" as the
TOP priority. Read the plan file first, get explicit approval, then dispatch
via `superpowers:subagent-driven-development` or `superpowers:executing-plans`.

---

## 2026-04-11 — Fix `calculate_dist_to_coast` in `ebus_core/ae_utils.py`

Reviewed Gemini's implementation from today's session and corrected three bugs:

1. **Removed dead `gsw` import** (`ae_utils.py` line ~412). `from gsw import distance` was imported inside the function but never used — would cause import error if gsw unavailable.

2. **Fixed KDTree bias** — replaced naive lat/lon degree-space KDTree with 3D unit-vector (ECEF) KDTree. At CCS latitudes 1° lon ≈ 85 km vs 1° lat ≈ 111 km; raw degree-space tree returns biased nearest neighbor. Fix: convert (lat, lon) → (x, y, z) on unit sphere before building tree. One exact Haversine pass on the single nearest candidate gives correct km distance. O(log N) lookup preserved.

3. **Resolution `50m` → `10m`** — default changed to Natural Earth `10m` (~1–2 km vertex spacing) per approved design. Required for accurate coastal-gradient features in future XGBoost upwelling models.

4. **californiav3 bounds confirmed** — Gemini's census-driven update to lat [30, 48], lon [-135, -115] approved by user. Already in `ae_utils.py`; recorded here for traceability.

No other files touched. `dist_to_coast_km` integration in `argoebus_thermodynamics.py`, `01_ae_cloud_ingestion.py`, and `02_ae_cloud_run.py` left as-is (correct).

---

## 2026-04-02 — Run Scripts 09 + 09b: Long-Term Argo Float Census Results

### Run results

Both scripts executed successfully.

**09 census run:**
- 58,195 total dives fetched across 6 ERDDAP chunks
- 25 years with data (2001–2025; no floats in 1999–2000)
- 503 (year, cell) records in census
- 25 per-year PNGs + CSV written

**09b analysis results:**

Annual totals: sparse early-Argo era (11 float-obs in 2001), grows steadily to
~130–176 from 2014 onward. 2025 is the densest year at 199 total.

Top persistent cells (25/25 years present):
- 47.5°N / -132.5°W — mean 9.92 floats (northwest, open Pacific)
- 47.5°N / -137.5°W — mean 8.44 floats
- 47.5°N / -127.5°W — mean 8.28 floats
- 32.5°N / -122.5°W — mean 7.88 floats (Southern California Bight coastal)
- 32.5°N / -127.5°W — mean 7.80 floats

Domain recommendation (≥20/25 years): 19 qualifying cells.
Implied bounding box: lat [25, 50], lon [-140, -115].

**Output files:**
- `AEResults/aeplots/float_census_california/float_census_california_[YEAR].png` (25 files)
- `AEResults/aeplots/float_census_california/float_census_california_1999_2025.csv`
- `AEResults/aeplots/float_census_california/float_census_annual_totals.png`
- `AEResults/aeplots/float_census_california/float_census_mean_density.png`

**Status:** Awaiting Gemini review to define californiav3.

---

## 2026-04-02 — Implement Scripts 09 + 09b: Long-Term Argo Float Census

**Prompted by:** Source Layer GPR regression in californiav2 FX2 run.
**Purpose:** Generate empirical float density data so Gemini can define californiav3.

### What was built

**`ArgoEBUSCloud/09_ae_longterm_float_census.py`**
- Fetches per-dive Argo float positions for the broad california domain
  (lat [25,50], lon [-140,-110]) in 6 x 5-year chunks via `get_float_history()`.
- Bins on a 5°×5° grid, counts unique floats per (year, lat_bin, lon_bin).
- Saves full census to CSV.
- Generates one Cartopy pcolormesh PNG per year (1999–2024), fixed color scale
  vmin=0/vmax=15 for year-to-year comparability.
- Prints top-10 hotspot table to stdout as a sanity check.

**`ArgoEBUSCloud/09b_ae_analyze_float_census.py`**
- Standalone CSV analysis tool. Produces:
  1. Annual total float count table (printed + bar chart PNG)
  2. Top-10 most persistent cells (most years with ≥1 float)
  3. Mean density Cartopy map (averaged over all 26 years)
  4. **Domain recommendation table**: cells present in ≥20/26 years, sorted
     by mean n_floats — the direct empirical input for Gemini to define californiav3.
     Also prints the implied bounding box of qualifying cells.

### Output paths

All output in `AEResults/aeplots/float_census_california/`:
- `float_census_california_1999.png` … `float_census_california_2024.png`
- `float_census_california_1999_2025.csv`
- `float_census_annual_totals.png` (from 09b)
- `float_census_mean_density.png` (from 09b)

### Notes for Gemini

The domain recommendation output from `09b` is the key artifact. Run sequence:
```
conda run -n ebus-cloud-env python ArgoEBUSCloud/09_ae_longterm_float_census.py
conda run -n ebus-cloud-env python ArgoEBUSCloud/09b_ae_analyze_float_census.py
```

The `09b` stdout section headed `=== CALIFORNIAV3 DOMAIN RECOMMENDATION DATA ===`
lists every 5°×5° cell present in ≥20/26 years and their mean float count, plus
the implied bounding box. Gemini should:
1. Review the per-year PNGs and mean density map for spatial context.
2. Use the recommendation table + implied bounding box as the starting point for v3.
3. Refine bounds based on oceanographic rationale (e.g., exclude far-offshore
   Pacific transits, include the full California Undercurrent corridor).

---

## 2026-04-01 — FX2 Cloud Run + GPR Analysis: californiav2 t10_0 All Layers

**First GPR run on the FX2 canonical parquets (californiav2, time_step=10.0).**

### Cloud Run (Script 02)

Re-ran `02_ae_cloud_run.py` for all three layers on AWS/Coiled.
Updated `__main__` to canonical FX2 config; removed dead-code V1 block.
Also fixed `time_step` bug: both `05_ae_update_tomatern0.5.py` and
`07_ae_deeper_layers.py` had `time_step=30.0` in their config, causing
S3 path mismatches. Updated to `time_step=10.0` everywhere including the
`run_diagnostic_inspection()` default function signature.

S3 parquets written:
- `s3://argo-ebus-project-data-abm/californiav2_20150101_20151231_res0_5x0_5_t10_0_d0_100.parquet`
- `s3://argo-ebus-project-data-abm/californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400.parquet`
- `s3://argo-ebus-project-data-abm/californiav2_20150101_20151231_res0_5x0_5_t10_0_d500_1000.parquet`

### GPR Results (Scripts 05 + 07)

Output run_id suffix: `_3dmatern_w45` (no experiment suffix — canonical run).
All output in `AEResults/aelogs/<run_id>/` and `AEResults/aeplots/snapshot_<run_id>/`.

| Layer | Pass Rate | Median RMSRE | Max RMSRE | Std Z Range | Old Median RMSRE |
|-------|-----------|--------------|-----------|-------------|-----------------|
| Skin (0–100m) | 25/34 (74%) | 3.80% | 6.24% | 0.42–2.35 | ~3.4% (t30 baseline) |
| Source (150–400m) | 8/34 (24%) | **8.13%** | **22.09%** | 0.20–15.63 | ~4.2% (t30 baseline) |
| Background (500–1000m) | 34/34 (100%) | 1.99% | 3.42% | 0.22–18.73 | ~4.8% (t30 baseline) |

### Issues Flagged for Gemini Review

**1. Source Layer severe regression (Priority)**
- Median RMSRE 8.13% vs old 4.2%. Only 8/34 windows pass. Max RMSRE 22.09%.
- Extreme anisotropy ratios in many windows (8.41, 35.75, 6.26) — non-physical.
- Worst windows (RMSRE > 10%): centers at days 5952, 6032, 6072, 6082, 6132,
  6142, 6152, 6172, 6182, 6192.
- Z spike: window 6022 has std_z=15.63 despite RMSRE=3.5% — extreme overconfidence.
- Possible causes: tighter californiav2 domain clips float trajectories at depth;
  10d bins expose sparsity in Source layer that 30d bins masked by averaging.

**2. scale_time_bin saturates at 45d in all Skin and Source windows**
- Every window hits the upper bound of `time_ls_bounds_days=(15.0, 45.0)`.
- T2 experiment already showed this: the GP always wants to use maximum temporal
  persistence. No oscillation (FX2 worked), but still saturated.
- Question for Gemini: is 45d an insufficient upper bound for skin temporal
  coherence? Should we widen `time_ls_bounds_days` upper limit for Skin layer?

**3. Background Layer: isolated Z spike at window 6102.5 (Z=18.73)**
- RMSRE only 2.67% but Z=18.73. Day 6102.5 from 1999-01-01 ≈ Sep 2015.
- Background scale_time_bin is variable (26–45d in mid-year) — FX2 is working here.
- Consistent with Pacific Blob peak non-stationarity. Gemini verdict from prior
  session: genuine physical event, flag as stationarity violation if Z > 2.0 persists.

### Output Files for Gemini

**Skin Layer (0–100m):**
- Audit CSV: `AEResults/aelogs/californiav2_20150101_20151231_res0_5x0_5_t10_0_d0_100_3dmatern_w45/audit_californiav2_20150101_20151231_res0_5x0_5_t10_0_d0_100_3dmatern_w45.csv`
- Temporal persistence: `AEResults/aelogs/californiav2_20150101_20151231_res0_5x0_5_t10_0_d0_100_3dmatern_w45/temporal_persistence_californiav2_20150101_20151231_res0_5x0_5_t10_0_d0_100_3dmatern_w45.png`
- Anisotropy: `AEResults/aelogs/californiav2_20150101_20151231_res0_5x0_5_t10_0_d0_100_3dmatern_w45/anisotropy_californiav2_20150101_20151231_res0_5x0_5_t10_0_d0_100_3dmatern_w45.png`
- Z-score: `AEResults/aelogs/californiav2_20150101_20151231_res0_5x0_5_t10_0_d0_100_3dmatern_w45/zscore_std_californiav2_20150101_20151231_res0_5x0_5_t10_0_d0_100_3dmatern_w45.png`
- Kriging snapshots: `AEResults/aeplots/snapshot_californiav2_20150101_20151231_res0_5x0_5_t10_0_d0_100_3dmatern_w45/`

**Source Layer (150–400m):**
- Audit CSV: `AEResults/aelogs/californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400_3dmatern_w45/audit_californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400_3dmatern_w45.csv`
- Temporal persistence: `AEResults/aelogs/californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400_3dmatern_w45/temporal_persistence_californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400_3dmatern_w45.png`
- Anisotropy: `AEResults/aelogs/californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400_3dmatern_w45/anisotropy_californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400_3dmatern_w45.png`
- Z-score: `AEResults/aelogs/californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400_3dmatern_w45/zscore_std_californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400_3dmatern_w45.png`
- Kriging snapshots: `AEResults/aeplots/snapshot_californiav2_20150101_20151231_res0_5x0_5_t10_0_d150_400_3dmatern_w45/`

**Background Layer (500–1000m):**
- Audit CSV: `AEResults/aelogs/californiav2_20150101_20151231_res0_5x0_5_t10_0_d500_1000_3dmatern_w45/audit_californiav2_20150101_20151231_res0_5x0_5_t10_0_d500_1000_3dmatern_w45.csv`
- Temporal persistence: `AEResults/aelogs/californiav2_20150101_20151231_res0_5x0_5_t10_0_d500_1000_3dmatern_w45/temporal_persistence_californiav2_20150101_20151231_res0_5x0_5_t10_0_d500_1000_3dmatern_w45.png`
- Anisotropy: `AEResults/aelogs/californiav2_20150101_20151231_res0_5x0_5_t10_0_d500_1000_3dmatern_w45/anisotropy_californiav2_20150101_20151231_res0_5x0_5_t10_0_d500_1000_3dmatern_w45.png`
- Z-score: `AEResults/aelogs/californiav2_20150101_20151231_res0_5x0_5_t10_0_d500_1000_3dmatern_w45/zscore_std_californiav2_20150101_20151231_res0_5x0_5_t10_0_d500_1000_3dmatern_w45.png`
- Kriging snapshots: `AEResults/aeplots/snapshot_californiav2_20150101_20151231_res0_5x0_5_t10_0_d500_1000_3dmatern_w45/`

---

## 2026-04-01 — Code Updates: New Canonical Config (californiav2 + FX2 guardrails)

**Prompted by Gemini FX2 verdict and californiav2 migration decision.**

### Changes Made

1. **`05_ae_update_tomatern0.5.py`** — updated `run_diagnostic_inspection()` defaults:
   - `time_ls_bounds_days`: `(2.0, 45.0)` → `(15.0, 45.0)` (T3 permanent)
   - `spatial_ls_upper_bound`: `5` → `10` (S1 permanent, all layers)
   - `step_size_days`: `15` → `10` (matches 10d bin width; no aliasing)
   - `__main__` block: now runs canonical `region='californiav2'` with no experiment suffix

2. **`07_ae_deeper_layers.py`** — updated for canonical config:
   - `COMMON` dict: `region='california'` → `region='californiav2'`
   - Background layer call: removed S1 experiment overrides (`spatial_ls_upper_bound=10`,
     `run_suffix="_s1ub10"`) — these are now the defaults

### Pending (requires AWS cloud run)
Script 02 re-run for all three layers: `region='californiav2'`, `time_step=10.0`.
New parquets: `californiav2_20150101_20151231_res0_5x0_5_t10_0_d{0_100, 150_400, 500_1000}.parquet`
GPR analysis ready to execute immediately once parquets are available.

---

## 2026-04-01 — Experiment T2: Step = 30d (Oscillation Verdict)

**Change:** `step_size_days=30` in `run_diagnostic_inspection()`. Output: `_3dmatern_w45_t2s30`.

**Result:**

| Experiment | Windows | `scale_time` std | `scale_time` min | n < 15d |
|---|---|---|---|---|
| Baseline (step=15d) | 23 | 14.99 | 2.1d | 3/23 |
| T3 (lb=15d, step=15d) | 23 | 11.82 | 16.3d | 0/23 |
| T1 (step=10d) | 34 | 14.87 | 3.7d | 7/34 |
| **T2 (step=30d)** | **12** | **0.00** | **45.0d** | **0/12** |

**Verdict: the oscillation was entirely a data-structure artifact.**

With step=30d, every window sees a genuinely new 30-day bin. The result: `scale_time` = 45.0d in
**all 12 windows, zero variance**. The GP consistently finds maximum temporal persistence — it
always saturates at the upper bound when given clean (non-duplicated) data.

Two conclusions:

1. **The oscillation was 100% caused by windows sharing the same data bins.** The apparent
   alternation between short and long time scales was the GP responding erratically to
   windows that had identical data in some runs and slightly different data in others due
   to the 15-day step straddling different edges of 30-day bins.

2. **The true Skin Layer temporal persistence saturates at or above 45 days.** The GP always
   wants to use the full window width as the time scale — the ocean memory genuinely exceeds
   the window. This is physically plausible (SST anomalies in the CCS can persist for months;
   the 2015 Blob lasted >1 year).

**What this means for the study design:**

The 3D GP time dimension is providing limited diagnostic information at this binning level:
the scale always saturates at the upper bound. Options (for Gemini):
- **FX1:** Re-run Script 02 with `time_step=15d` — finer bins, 3 bins/window, may resolve
  sub-window temporal structure that the 30d bins are averaging out
- **FX2:** `time_step=10d` — even finer resolution
- **Accept:** Use T2 (step=30d) as the canonical config, note that Skin Layer temporal
  memory > 45 days is a positive physical finding for the stealth warming study

RMSRE (10/12 pass, 3.90% median) and Std Z (0.73–1.07) are comparable to baseline.
The Std Z upper bound dropped from 1.11 → 1.07 with the cleaner data.

---

## 2026-04-01 — Experiments T3 + S1: Temporal Aliasing & Spatial Bound Saturation

**Prompted by Gemini analysis `2026-04-01_2015_CCS_MultiLayer_Analysis.md`.**
**Plan recorded in `AE_plan_temporal_spatial_experiments.md`.**

### Changes Implemented

1. **`argoebus_gp_physics.py`** — added `spatial_ls_upper_bound=5` parameter to
   `analyze_rolling_correlations()`. Changed `spatial_l_bounds = (1e-2, 5)` to
   `spatial_l_bounds = (1e-2, spatial_ls_upper_bound)`. Also expanded the comment on
   `time_ls_bounds_days` to document the aliasing root cause.

2. **`05_ae_update_tomatern0.5.py`** — added `run_suffix=""`, `spatial_ls_upper_bound=5`,
   `time_ls_bounds_days=(2.0, 45.0)` parameters to `run_diagnostic_inspection()`. Updated
   `output_run_id` construction to append `run_suffix`. Updated `__main__` to run Experiment T3.

3. **`07_ae_deeper_layers.py`** — Background layer call now passes `spatial_ls_upper_bound=10`
   and `run_suffix="_s1ub10"` (S1 experiment).

### Experiment T3 Results — Skin Layer, temporal lower bound 15d
*(Output: `_3dmatern_w45_t3lb15`)*

| Metric | Baseline | T3 |
|---|---|---|
| Pass (<5%) | 19/23 (83%) | 19/23 (83%) |
| Median RMSRE | 3.86% | 3.86% |
| Std Z range | 0.73–1.11 | 0.73–1.11 |
| `scale_time` min | 2.1d | **16.3d** |
| `scale_time` std | 14.99 | **11.82** |

**Verdict: partial success.** The <10d collapses are gone (min now 16.3d vs. 2.1d baseline).
RMSRE and Z unchanged — no accuracy cost. But the oscillation pattern persists in attenuated
form: scale_time still alternates between ~16–30d and 45d windows. Std reduced 14.99 → 11.82
(21% improvement). T3 is a useful floor but T1 (step=10d, align to Argo cycle) is still
needed to fully eliminate the beat frequency.

**New finding:** Spatial ConvergenceWarnings persist on lon_bin (dim 1, bound 5.0) in the
Skin Layer — the *spatial* bounds are also saturating on some windows even at 0–100m.
This suggests S1 may also be needed for the Skin Layer, not just Background.

### Experiment S1 Results — Background Layer, spatial upper bound 10
*(Output: `_3dmatern_w45_s1ub10`)*

| Metric | Baseline | S1 |
|---|---|---|
| Pass (<5%) | 21/23 (91%) | 21/23 (91%) |
| Median RMSRE | 2.06% | 2.06% |
| Std Z range | 0.54–2.02 | 0.54–2.02 |
| lat saturation (>23°) | 7/23 | 7/23 |
| lon saturation (>23°) | 19/23 | 19/23 |
| Anisotropy std | 0.207 | 0.204 |

**Verdict: almost no effect on most windows.** The spatial scales in the Background layer
were already exceeding 23.5° in the baseline — the assumption that `5 scaled units ≈ 23.5°`
was incorrect. Because the StandardScaler `scale_` varies per window based on the actual
data spread, `5 × scaler.scale_` can be much larger than 23.5° when the domain is wide.

Three late-season windows (6082, 6097, 6112; Sep–Oct) did show lon scale expansion:
35→47°, 36→50°, 35→52° — confirming the mechanism works. But the majority of windows
were not constrained.

**May 2015 failure window (5977, Z=2.02) completely unchanged by S1.** Confirms the
overconfidence is a true physical non-stationarity event (candidate: 2015 Pacific Blob onset),
not a bounds artifact. Flagged for Gemini.

### What To Do Next

1. **T1**: Run `step_size_days=10` on Skin Layer to fully eliminate the aliasing beat.
   T3 reduced the amplitude; T1 addresses the root cause.
2. **Flag for Gemini**: S1 showed Background spatial scales already varied widely (4–52°).
   The physical picture is more complex than simple saturation. Gemini should interpret the
   Sep–Oct lon scale expansion (35 → 52°) in the context of autumn deep water mass spreading.
3. **May 2015 Background failure**: confirmed physical. Gemini to assess Blob onset timing.

---

## 2026-04-01 — Experiment T1: Step = 10d (Root Cause Revision)

**Change:** Added `step_size_days` parameter to `run_diagnostic_inspection()` in
`05_ae_update_tomatern0.5.py`. Output: `_3dmatern_w45_t1s10`.

**Result:**

| Metric | Baseline (step=15d) | T3 (lb=15d) | T1 (step=10d) |
|---|---|---|---|
| Windows | 23 | 23 | **34** |
| Pass (<5%) | 19/23 (83%) | 19/23 (83%) | 28/34 (82%) |
| Median RMSRE | 3.86% | 3.86% | 3.89% |
| `scale_time` std | 14.99 | 11.82 | **14.87** |
| `scale_time` min | 2.1d | 16.3d | **3.7d** |

T1 produced **no meaningful improvement** over the baseline. Std 14.87 ≈ baseline 14.99.

**Root cause revision:** The aliasing is NOT driven by the Argo 10-day resurface cycle.
It is driven by the **30-day time bin width** in the pre-processed parquet (Script 02
`time_step=30.0`). With a 10-day step, 11/33 consecutive window pairs contain
**identical data** (same RMSRE and n_bins to machine precision) because the step is
shorter than the bin width — both windows span the exact same 30-day bins. The apparent
~30-day oscillation period IS the bin width, not the Argo cycle.

**Implication:** No step-size change will fix this unless `step_size_days ≥ time_step`.
The structural fixes are:
- **FX3 (T2, no cloud run):** `step_size_days=30` — advances exactly one bin per window
- **FX1/FX2 (requires cloud run):** re-run Script 02 with `time_step=15` or `time_step=10`

T2 (step=30d) is queued as the immediate no-cost diagnostic.

---

## 2026-03-31 — GPR Analysis: Source Layer (150-400m) + Background Layer (500-1000m)

**Both runs completed successfully via `07_ae_deeper_layers.py` (parallel background jobs).**

### Three-Layer Results Summary

| Metric | Skin (0-100m) | Source (150-400m) | Background (500-1000m) |
|---|---|---|---|
| Windows | 23 | 23 | 23 |
| Pass (<5%) | 19/23 (83%) | 18/23 (78%) | **21/23 (91%)** |
| Median RMSRE | 3.86% | 3.66% | **2.06%** |
| Max RMSRE | 6.50% | 8.59% | 6.02% |
| Min RMSRE | 2.00% | 2.56% | **1.61%** |
| Std Z range | 0.73–1.11 | 0.53–1.46 | 0.54–2.02 |

### Key Scientific Observations

**Anisotropy Ratio vertical profile (stealth warming fingerprint):**
- Skin Layer: 0.36–0.49 — strongly zonal throughout, dominated by atmospheric forcing
- Source Layer: rises to **1.07–1.15 in Aug–Sep** (windows 6075–6165) — meridional current
  dominance emerging at 150–400m. This is the first quantitative evidence of California
  Undercurrent influence at depth. Not present in Skin or Background.
- Background Layer: 0.17–0.94 — remains zonal throughout; no meridional dominance at 500–1000m.

**RMSRE trend with depth:** Background has lowest RMSRE (2.06% median) because deep water is
spatially coherent. Source Layer intermediate. Skin Layer most variable due to atmospheric forcing.

**Std Z widening at depth:** Both deeper layers show wider Z ranges than Skin (0.53–2.02 vs.
0.73–1.11). Root cause: spatial length scale bounds too tight. The optimizer hits the lat upper
bound (5.0°) and lon upper bound (2.0°) in many windows, meaning actual correlation structures
at depth are larger than the configured bounds allow.

**Notable failure — Background Layer window 5955–6000 (mid-May 2015):**
RMSRE=5.72%, Z=2.02 (strongly overconfident), Anisotropy=0.28. The only severe Z failure across
all three layers. Possibly related to the 2015 Pacific Blob onset. Flagged for Gemini.

### Output Artifacts

| Layer | run_id suffix | Audit CSV |
|---|---|---|
| Source | `_d150_400_3dmatern_w45` | `AEResults/aelogs/california_..._d150_400_3dmatern_w45/` |
| Background | `_d500_1000_3dmatern_w45` | `AEResults/aelogs/california_..._d500_1000_3dmatern_w45/` |

Each folder: `audit_*.csv`, `cv_details_*.pkl`, 5 physics PNGs. Kriging snapshots in `aeplots/`.

### Completed todo items retired here
- **Source Layer GPR analysis** (`depth_range=(150, 400)`)
- **Background Layer GPR analysis** (`depth_range=(500, 1000)`)
- **Investigate 3D Matern Std Z underconfidence (min 0.74)** — root cause now identified as
  spatial length scale bounds saturation, not a noise calibration issue. Affects all layers.
  New todo item added for bound widening.

---

## 2026-03-31 — Cloud Runs: Source Layer + Background Layer (Script 02)

**Both runs completed successfully.**

| Layer | depth_range | S3 Parquet |
|---|---|---|
| Source | (150, 400) | `california_20150101_20151231_res0_5x0_5_t30_0_d150_400.parquet` |
| Background | (500, 1000) | `california_20150101_20151231_res0_5x0_5_t30_0_d500_1000.parquet` |

Runs executed in parallel via background Bash jobs. Both used `region=california`, `lat_step=0.5`, `lon_step=0.5`, `time_step=30.0`, `n_workers=3` on Coiled AWS (us-east-1). Next step: run GPR analysis (`05_ae_update_tomatern0.5.py`) on each layer using C2 config.

---

## 2026-03-31 — Shelved: Time Persistence Oscillation (Priority 1 → archived)

**Status: Shelved pending Gemini physical hypothesis. No further implementation without one.**

**Gemini diagnosis (recorded):** The alternating time length scale in the Skin Layer 3D Matern GP is likely a **sampling aliasing effect**. The 10-day Argo float cycle and 15-day window step create a 30-day (2-window) repetition in sampling time distribution relative to the window center. In the low-coherence Skin Layer, windows with larger gaps between float surfacings and the center lose temporal information, causing the GP to pin to the upper bound.

**Implementation record:**
- C5 (w45, tb=30): alternation confirmed structural, not a bounds artifact. Tightening tb=45 → tb=30 moved the ceiling without fixing the alternation.
- C2 (w45, tb=45, 83% pass) accepted as canonical Skin Layer configuration.
- Do not pursue further bounds adjustments without a physical hypothesis from Gemini.
- The oscillation may reflect a real oceanographic signal (spring/neap tidal aliasing, eddy phase alternation) or may indicate the 3D GP mode is ill-suited to the Skin Layer where atmospheric forcing dominates and temporal coherence is low.

---

## 2026-03-31 — Session 11 (Improved kriged OHC plot labels + August 2015 snapshot)

**What was done:**

1. **Modified `plot_kriging_snapshot()` in `argoebus_gp_physics.py`** — label improvements:
   - Added `units_label` parameter (auto-detected: `"ohc"` in col name → `"J/m²"`, else `"°C"`)
   - Added `time_epoch` parameter (default `date(1999, 1, 1)`)
   - Predicted map colorbar: `target_col` raw string → `"OHC per m (J/m²)"`
   - Predicted map title: opaque `"Predicted Map (Window Center (months since 1999-01-01): N)"` → `"Predicted Map: August 2015"` (center_val converted via timedelta to real calendar month)
   - Uncertainty colorbar: `"Uncertainty (1σ)"` → `"1σ Uncertainty (J/m²)"` — same units as predicted field
   - Uncertainty title: `"Uncertainty Map"` → `"Uncertainty: August 2015"`

2. **Created `ArgoEBUSCloud/06_ae_plot_august2015.py`** — standalone script:
   - Loads the existing 2D-RBF audit CSV (no re-run of GPR)
   - Loads the Skin Layer parquet from S3
   - Targets mid-August 2015 (day 6070 since 1999-01-01); nearest window: day 6075
   - Saves to `AEResults/aeplots/august2015_ohc_kriged_{run_id}.png`

**Verification result:** Script ran cleanly. 151 obs in window, GP fitted and predicted on 0.25° grid. Plot saved successfully.

---

## 2026-03-30 — Session 10 (Canonical Skin Layer script: 3D Matern C2 config)

**What was done:**

1. **Created `05_ae_update_tomatern0.5.py`** — canonical Skin Layer diagnostic script,
   superseding `03_ae_inspect_data.py`. Adopts the C2 configuration determined optimal
   by the RMSRE optimization experiment:
   - `mode='3D'`, `kernel_type='matern0.5'`, `window_size_days=45`,
     `time_ls_bounds_days=(2.0, 45.0)`
   - Output run_id: `{config_run_id}_3dmatern_w45` — distinct from the base run_id so
     deprecated 2D-RBF results are not overwritten.
   - Fixed an existing NameError (`run_id` → `config['run_id']`) and a decimal/percent
     scaling bug in the summary block (`<= 5.0` → `<= 0.05`, display multiplied by 100).

2. **Wrote `DEPRECATED.txt`** in `AEResults/aelogs/california_20150101_20151231_res0_5x0_5_t30_0_d0_100/`
   documenting that the 2D-RBF results are superseded as of 2026-03-30 and pointing to
   the new canonical folder.

3. **Ran `05_ae_update_tomatern0.5.py`** — all 23 windows completed successfully.

4. **Updated `ae_file_structure.txt`**: marked `03_ae_inspect_data.py` as DEPRECATED,
   added entries for `05_ae_rmsre_optimization.py` and `05_ae_update_tomatern0.5.py`,
   updated the aelogs folder list.

**Verification result:**

| Metric       | Value                |
|---|---|
| Windows      | 23                   |
| Pass (<5%)   | 19/23 (83%)          |
| Median RMSRE | 3.86%                |
| Max RMSRE    | 6.50% (July eddies)  |
| Min RMSRE    | 2.00%                |
| Std Z range  | 0.73 – 1.11          |

Matches C2 result from optimization table exactly. July eddy Cluster 2 (6.50%) remains
physically irreducible; accepted as the Skin Layer floor.

**Completed todo items retired here:**

- **Adopt C2 config (window=45) as the new standard for Skin Layer**

---

## 2026-03-30 — Session 9 (merge gaussian-kriging-rework → main)

**What was done:**

1. **Committed outstanding `AE_claude_todo.md` change** on `gaussian-kriging-rework` before switching branches.
2. **Merged `gaussian-kriging-rework` into `main`** via fast-forward (no conflicts).
3. **Deleted `gaussian-kriging-rework` branch** (`git branch -D`) — branch was local-only, never pushed.
4. **Retired merge task from `AE_claude_todo.md`** and updated last-updated date to 2026-03-30.

**Net result:** All work from Sessions 6–8 (3D Matern kernel, RMSRE optimization, float coverage plot) is now on `main`.

---

## 2026-03-27 — Session 8 (RMSRE optimization — window experiment, float coverage plot)

**What was done:**

1. **Added `min_bins` parameter to `analyze_rolling_correlations`** in `argoebus_gp_physics.py`:
   - New parameter `min_bins=10` (default preserves backward compatibility) in the
     `ROLLING WINDOW CONFIG` block.
   - Sparse window guard at line ~1054 now uses `min_bins` instead of hardcoded `10`.
   - Enables callers to raise the threshold (e.g. `min_bins=80`) to skip underdetermined
     windows without editing library code.

2. **Added `plot_float_coverage()` to `argoebus_gp_physics.py`**:
   - Dual-axis plot: grey bars for `n_bins` (obs count) on left axis; RMSRE % on right
     axis (green dots = pass ≤5%, red dots = fail >5%).
   - Horizontal dashed line marks the `min_bins_threshold` used in the run.
   - Purpose: makes the data-sparsity / RMSRE correlation immediately visible.

3. **Created `05_ae_rmsre_optimization.py`**:
   - Runs four variants of 3D Matern(nu=0.5) pipeline, all against C0 baseline loaded
     from the existing script-04 audit CSV:
       - C1: `min_bins=80` — skip the underdetermined early-Jan window
       - C2: `window_size_days=45` — wider window to pull in more Jan floats
       - C3: `window_size_days=20` — shorter window to avoid bridging July eddies
       - C4: `noise_val=0.5` — higher initial noise floor for Cluster 2 overconfidence
   - Saves audit CSV and physics PNGs per variant under `AEResults/aelogs/{variant}/`.
   - Prints comparison table isolating Cluster 1 (~day 5835) and Cluster 2 (~days 6025-6050).
   - Generates RMSRE overlay plot (all 5 variants) and float coverage plot (C0 baseline).

**Completed todo items retired here:**

- **Run RMSRE comparison: 2D-RBF vs. 3D-Matern(nu=0.5)** (completed prior session):
  2D RBF median 4.87% / max 8.34% / 52% passing. 3D Matern median 3.82% / max 6.50% /
  78% passing. Clear win for 3D Exponential; remaining failures in two clusters.

- **Reduce RMSRE in the two remaining problem clusters** (this session — see table below).

- **Plot: float count per window as a function of time** — `plot_float_coverage()`
  added to `argoebus_gp_physics.py`; dual-axis (n_bins bars + RMSRE dots); called by script 05.

- **Test tighter temporal window (15–20 days)** — C3 (`window_size_days=20`) shows
  Cluster 2 unchanged at 6.498%. Shorter windows do not help; closed.

**Verification result:** All four runs completed. Comparison table:

| Variant | N | Pass | MedRMSRE | MaxRMSRE | Clust1 | Clust2 | MedZ |
|---|---|---|---|---|---|---|---|
| C0 ref (w30 mb10 n0.1) | 23 | 18 | 3.82% | 6.50% | 6.42% | 6.50% | 0.92 |
| C1 (w30 mb80 n0.1) | 22 | 18 | 3.82% | 6.50% | 2.00%* | 6.50% | 0.92 |
| C2 (w45 mb10 n0.1) | 23 | 19 | 3.86% | 6.50% | **3.43%** | 6.50% | 0.91 |
| C3 (w20 mb10 n0.1) | 24 | 18 | 3.87% | 6.50% | 6.42% | 6.50% | 0.93 |
| C4 (w30 mb10 n0.5) | 23 | 18 | 3.82% | 6.50% | 6.42% | 6.50% | 0.92 |

*C1 dropped the Jan window; value shown is nearest surviving window.

**Winner: C2 (`window_size_days=45`).** Expands the Jan window to 198 bins,
fixing Cluster 1 (6.42% → 3.43%) while keeping all 23 windows. Pass rate 78% → 83%.

**Cluster 2 confirmed physically irreducible.** All four variants return identical
6.498% for the July eddy windows. Shorter windows, higher noise, and min_bins skip
all fail to improve it. Accept ~6.5% for the summer eddy season in the Skin Layer.

---

## 2026-03-25 — Session 7 (3D GP with Exponential Kernel — implementation)

**What was done:**

1. **Extended `analyze_rolling_correlations` in `argoebus_gp_physics.py`** with three new parameters:
   - `mode='2D'` (default, backward-compatible) or `'3D'` (adds time as a third GP dimension)
   - `kernel_type='rbf'` (default) or `'matern0.5'` (Exponential/OU kernel). Both are fully
     interchangeable: same output columns, same scaling, same diagnostics — callers can run
     the function twice with different kernel_type values and compare results_df directly.
   - `time_ls_bounds_days=(2.0, 30.0)`: physical-day bounds on the time length scale optimizer.

2. **Split-scaler architecture**: in 3D mode, spatial columns (lat/lon) use `StandardScaler`;
   the time column uses a window-relative normalization (`t̃ = (t − t_center) / (W/2)`) so
   window center = 0 and edges = ±1. Physical time length scale recovered as `l̃_t × (W/2)`.

3. **Kernel factory (`_build_kernel`)**: a closure that switches between `RBF` and
   `Matern(nu=0.5)` based on `kernel_type`. Used for both the initial fit and the
   auto-calibration re-fit, ensuring the kernel choice propagates through the entire loop.

4. **Per-dimension time bounds**: in 3D auto-tune mode, the time length scale optimizer is
   constrained to [2/half_window, 30/half_window] in normalized units, preventing degenerate
   solutions (ignore time or treat all obs as synchronous).

5. **Results record updated**: iterates over `all_feature_cols` (spatial + time in 3D mode),
   automatically writing `scale_time_days` to the audit CSV. Anisotropy calculation switched
   from hardcoded `scale_lat_bin`/`scale_lon_bin` to a dynamic name lookup.

6. **`plot_physics_history` updated**:
   - Plot 1: now shows spatial-only scale columns (excludes `scale_time*`).
   - Plot 4: anisotropy uses dynamic column lookup; skips gracefully if columns absent.
   - Plot 5 (new): temporal persistence plot, conditional on `scale_time_days` in results_df.

7. **Created `argo_claude_actions/AE_plan_3d_gpr_matern.md`**: human-readable design doc with
   the math (kernel equations, normalization formulas, bounds derivation) for Gemini review.

8. **Updated** `ae_file_structure.txt`, `AE_claude_todo.md` (corrected human notes, updated
   Priority 1 task).

**Verification result:** Smoke test passed — 2D-RBF, 3D-Matern, and 3D-RBF all ran without error; `scale_time_days` present in 3D output; `plot_physics_history` produced Plot 5 conditionally.

---

## 2026-03-25 — Session 7b (04_ae_testmatern_and_3dwindow.py + 04b scripts)

**What was done:**

1. **Created `04_ae_testmatern_and_3dwindow.py`** — loads the same S3 parquet as script 03 and
   runs both GP variants back-to-back for direct comparison:
   - Run A: `mode='2D', kernel_type='rbf'` (identical to script 03 — direct baseline)
   - Run B: `mode='3D', kernel_type='matern0.5'` (Exponential kernel + time dimension)
   - Saves audit CSVs, CV pickles, and physics PNGs to separate named folders.
   - Generates kriging snapshots for the 2D run only (3D snapshot support not yet implemented).
   - Prints a side-by-side RMSRE/Z-score/anisotropy summary at the end.

2. **Created `04b_ae_plot_matern_physics.py`** — analogous to `03b_ae_plot_physics.py`.
   Loads both audit CSVs and regenerates physics PNGs without re-running kriging.
   Also saves a combined RMSRE comparison PNG overlaying both time series.

3. **Output folder naming convention:**
   - `AEResults/aelogs/{run_id}_2d_rbf/` — Run A baseline
   - `AEResults/aelogs/{run_id}_3d_matern05/` — Run B Exponential

4. **Updated `ae_file_structure.txt`** to document the new scripts and output folders.

---

## 2026-03-25 — Session 7c (first real-data test results)

**Results on 2015 California Skin Layer (0–100m), 23 rolling windows, window=30d / step=15d:**

| Metric | 2D RBF | 3D Matern(ν=0.5) |
|---|---|---|
| Median RMSRE | 4.87% | **3.82%** |
| Max RMSRE | 8.34% | **6.50%** |
| Min RMSRE | 2.95% | **2.00%** |
| Std Z range | 0.92 – 1.08 | 0.74 – 1.11 |
| Windows meeting <5% target | 52% (12/23) | **78% (18/23)** |

**Remaining 3D Matern failures (5 windows), by root cause:**

- **Early-Jan window (day ~5835):** Only 50 obs vs. 136–155 in all other windows. Sparse
  data makes kernel estimation unreliable regardless of kernel type. Both models fail here.
- **Summer cluster (days ~6030–6045, ~July 2015):** Anisotropy ratio ~0.26–0.36, maximum
  eddy season, zonal atmospheric chaos. Std Z slightly high (1.11 = mildly overconfident).
  Likely physically irreducible at a 30-day window width.
- **Spring window (days ~5910–5925):** Borderline failure (5.6%), close to target.

**Underconfidence note (3D Matern):** Days 6090–6105 (late Sep) have Std Z = 0.74 — error
bars larger than actual errors. RMSRE is 3.0% there so predictions are good; the model is
just being conservative. Flag for review if it persists in deeper layers.

**Next steps recorded in Priority 1 of AE_claude_todo.md.**

---

## 2026-03-25 — Session 6 (gaussian-kriging-rework branch created)

**What was done:**

1. **Created new branch `gaussian-kriging-rework`** from `main` — isolated workspace for experimenting with the Gaussian kernel and kriging run logic without touching the stable main branch. Once the new approach is validated, `main` will be merged into this branch (or this branch will become the new baseline).

---

## 2026-03-20 — Session 5 (registry corrections + get_vertical_layers)

**What was done:**

1. **Updated `get_ebus_registry()` in `ae_utils.py`** — aligned non-California EBUS bounds with Frontiers 2024 paper spatial domain:
   - `california` — NO CHANGE; preserved as-is (140W dataset, all existing 2015 S3 artifacts reference it)
   - `californiav2` — NEW entry: lat [30, 45], lon [-130, -115]; tighter coastal window matching the paper's CCS domain
   - `humboldt` — lat [-35, -5] (was [-45, 0]), lon [-85, -70] (was [-90, -70])
   - `canary` — lat [15, 35] (was [10, 45]), lon [-25, -10] (was [-30, -5])
   - `benguela` — lat [-35, -15] (was [-35, -10]), lon [5, 20] unchanged

2. **Added `get_vertical_layers()` to `ae_utils.py`** — formalizes the canonical Vertical Sandwich depth layer definitions:
   - `Response`: [0, 100] — fast atmospheric response
   - `Source`: [150, 400] — Ekman upwelling source water / stealth heat layer
   - `Background`: [500, 1000] — deep ocean baseline for warming rate comparison

**Verification result:** Import confirmed in `ebus-cloud-env`; all six registry entries and all three layer definitions match plan exactly. `california` bounds unchanged.

---

## 2026-03-20 — Session 4 (plot_float_paths modularity refactor)

**What was done:**

1. **Refactored `03_ae_plot_float_paths.py`** — converted from a standalone script with module-level constants into a proper importable function
   - Replaced `REGION`, `START_DATE`, etc. module-level constants + `main()` with `plot_float_paths(region, lat_step, lon_step, time_step, depth_range)`
   - Signature now matches `run_diagnostic_inspection()` exactly — both can be called serially in any parent analysis script without duplicating parameter handling
   - Dates are resolved internally via `get_ae_config()` (same as `run_diagnostic_inspection()`), not hardcoded
   - Returns output path as a string so callers can log it
   - `if __name__ == "__main__"` block preserved for standalone use

2. **Established workflow rule**: completed tasks leave `AE_claude_todo.md` entirely and are recorded here in `AE_claude_recentactions.md`. The todo file contains only forward-looking work.

3. **Updated `AE_claude_lessons.md` and `CLAUDE.md`** — added modularity rule

**Verification result:** `python 03_ae_plot_float_paths.py` → 4,348 rows, 99 floats, PNG saved to correct path.

---

## 2026-03-20 — Session 3 (physics history plots + AEResults path fix + repo hygiene)

**What was done:**

1. **Upgraded `plot_physics_history()` in `argoebus_gp_physics.py`**
   - Added `save_dir` and `run_id` parameters so figures are saved to disk headlessly
   - Added 4th subplot: Anisotropy Ratio (Lat_Scale / Lon_Scale) over time
   - Split the single 4-panel figure into 4 individual PNGs (one per metric) for easier viewing
   - Each figure saved as `{metric}_{run_id}.png` under `{save_dir}/`

2. **Created `03b_ae_plot_physics.py`** — standalone headless script
   - Loads existing audit CSV from `AEResults/aelogs/`
   - Calls `plot_physics_history()` to regenerate all 4 physics PNGs without re-running kriging
   - Useful for re-styling figures after the expensive analysis run is complete

3. **Moved `AEResults/` to correct location**
   - Was erroneously inside `ArgoEBUSCloud/AEResults/`; moved to `ArgoEBUSAnalysis/AEResults/` per `ae_file_structure.txt`
   - Fixed all path references in `03_ae_inspect_data.py`, `03b_ae_plot_physics.py`, and `ae_utils.py` (`ensure_ae_dirs`) to use `../AEResults/` from inside `ArgoEBUSCloud/`

4. **Renamed `claude_reports/` → `argo_claude_actions/`** with `AE_` file prefixes
   - `claude_lessons.md` → `AE_claude_lessons.md`
   - `claude_recentactions.md` → `AE_claude_recentactions.md`
   - `claude_todo.md` → `AE_claude_todo.md`

5. **Updated `CLAUDE.md`**
   - Added `## Hard-Won Rules` section at the bottom
   - Added `### 7. Python Environment` rule (always use `ebus-cloud-env`)
   - Updated Self-Improvement Loop (§3) to require dual updates: both `AE_claude_lessons.md` and `CLAUDE.md`
   - Added rule: `AEResults/` lives at `ArgoEBUSAnalysis/`, not inside `ArgoEBUSCloud/`

6. **Updated `ae_file_structure.txt`** — added `aelogs/` entry under `AEResults/`

**Verification result:** Physics PNGs (anisotropy, noise, length_scales, z_score) saved successfully for 2015 Skin Layer run.

---

## 2026-03-20 — Session 2 (get_float_history + float trajectory plot)

**What was done:**

1. **Added `get_float_history()` to `ae_utils.py`** (after `get_ae_config`)
   - Queries ERDDAP for raw per-dive float positions using `&distinct()` to collapse per-pressure rows
   - Returns 5-column DataFrame: `platform_number, lat, lon, time, time_days`
   - `time_days` uses same 1999-01-01 baseline as the OHC parquet

2. **Created `03_ae_plot_float_paths.py`** — standalone diagnostic script
   - Calls `get_float_history()`, prints shape and unique float count
   - Draws spaghetti map: each float as a distinct colored line over Cartopy basemap (PlateCarree, LAND + COASTLINE style matching `argoebus_gp_physics.py`)
   - Saves directly to `AEResults/aeplots/` (not inside a snapshot subfolder)
   - Filename mirrors `run_id`: `float_path_traj_california_20150101_20151231_res0_5x0_5_t30_0_d0_100.png`

3. **Filename correction** — initial attempt used a `day5844_6208` suffix; reverted to `run_id` suffix on user instruction (run_id already encodes dates, resolution, and depth cleanly)

4. **Updated `AE_claude_todo.md`** — marked both old Priority 1 tasks complete; promoted old Priority 4 (RMSRE Optimization) to Priority 1; Priority 2 and 3 unchanged

**Verification result:** 4,348 rows, 99 unique floats, figure saved to correct path.

**Bugs fixed during verification:**
- ERDDAP domain migration `www.ifremer.fr` → `erddap.ifremer.fr` (HTTP 302 → 400 chain); switched to `requests` with manual `%3C`/`%3E` percent-encoding to satisfy Tomcat 11 RFC 3986 strictness
- Matplotlib `cm.get_cmap` deprecation (→ `matplotlib.colormaps.get_cmap(...).resampled(...)`)

---

## 2026-03-19 — Session 1 (Onboarding)

**What was done:**

1. **Read the full codebase** — explored all Python files in `ArgoEBUSCloud/`, notebooks 1–5, helper modules
2. **Read the Gemini discussion log** (`Gemini-Testing Ocean Refugia Hypothesis March 19, 2026.txt`)
   - ~44,760 lines covering the full arc of scientific development with Gemini
   - Key science outcome: "Stealth Warming" 3-layer vertical fingerprinting study design
   - Identified the complete agenda of work still to be done
3. **Read the proposed CLAUDE.md** (`proposal_for_claudemd.txt`) and adapted it to this project
4. **Created `CLAUDE.md`** in the project root with:
   - Project mission statement (Ocean Refugia / Stealth Warming)
   - Workflow principles from the proposal
   - Scientific context (metrics, depth layer naming, key functions)
   - Repository structure map
5. **Created `claude_reports/` folder** with three files:
   - `claude_todo.md` — full agenda derived from Gemini session, prioritized
   - `claude_recentactions.md` — this file
   - `claude_lessons.md` — initially empty (no mistakes yet to document)
6. **Saved persistent memories** to `~/.claude/projects/.../memory/`

**Key scientific state understood:**
- 2015 Skin Layer (0–100m) is DONE: 23 snapshots, audit CSV, CV pickle all saved to S3/local
- Anisotropy Ratio in Skin Layer: ~0.36 (winter) → ~0.49 (summer) — atmospheric/zonal dominance
- Next critical run: Source Layer (150–400m) cloud job via Script 02
- RMSRE currently ~8%, target is <5%

**Nothing was modified in the codebase** — this was a read/onboard session only.

---

_Add new entries at the top after each session._

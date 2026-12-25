## 2026-12-25 — [4e81fa6] [fixes DONE, pull request open; WAITING ON THE USER: names decision, then the merge] Fixes before the branch merges to main
Plan: `.claude/plans/pre-merge-fixes-plan.md`; what was done: recentactions [4e81fa6].
1. Named advice from four people in the logs and one presentation doc: user asked 2026-12-25 to be reminded what it was; answer pending. Options: leave / reword current files to "a colleague" / also rewrite history (force-push, separate OK). Decide BEFORE merging: main does not have it yet.
2. Merge the pull request: user's call.
3. Not in the plan, noticed: the public page still says "54 tests" (suite is 246).
New data branch (OISST and others): user 2026-12-25, "We can talk about the new branch later". Do not create it; raise it after the merge.

---
## 2026-12-08 — [c55b151] [open decisions left by the Docker + uv work [01ff63f]; ASK the user, do nothing alone] Finish up the Docker + uv branch work
1. Push: approved by the user 2026-12-25 and done with [5c08e3d]. Still untracked, user to decide (public repo): Albion slides folder, `mds_for_export/`, `.claude/skills/` extras, `.local.md` pilot plan.
2. Merge to main / PR: the public page change (`docs/index.html:318`, uv env in manifests) goes live only when the branch reaches main. The branch is also meant for the layer-trend work, so the user decides when. Final review was a self-review only (no subagent without the user asking); offer a fresh reviewer before merge.
   Fresh review DONE 2026-12-25 (235 tests pass, ruff clean, fast-forward merge, CI green on 3e93544). (a)-(d), the `profile_ohc.py` note, the Holm text and the README count FIXED 2026-12-25 under [4e81fa6]; (e) open. Verdict was: fix or decide (a)-(e) before merging; no finding touches the kernel-redo scores. (a) Scripts 03, 04, 06 crash on the new `plot_kriging_snapshot` signature (also [16104f9]); (b) `kernel_type: rbf` passes config validation, then script 05 raises in the snapshot loop before saving the audit (`argoebus_gp_physics.py:1865`); (c) `docs/index.html:277` claims Source anisotropy >1.0, but the redo Matern M2 median ratio is 0.88 (M1 0.95); (d) the page's "v1: Current" scores come from the raw-cast Matern with a 1000 d time cap, while the shipped configs use bins and a 45 d cap; (e) advice from four named people is already public on this branch, not on main: user's call. Smaller: `profile_ohc.py:13` uses in-situ temperature, not the pipeline's conservative temperature (reviewer: about 0.1-1.3%), so do not mix the two in layer trends; the 2001 profile-pull config cannot complete; Holm text says 81 rows, code uses 27.
3. Deferred minors (fix only if wanted): (a) every ingestion manifest/registry entry records `s3_path: null` since 2026-05-04 (`ebus_core/runner.py:358,373` read it from a result dict that has none); (b) `compose.yaml` mounts `~/.aws` and `~/.config/dask`; on a machine without them Docker creates root-owned empty dirs; (c) README says "44 integration tests" for `test_mlops_foundation.py` (now 109; 235 in the suite).
4. Old offer, never answered: mark the stale Rossby "ACTIVE DIRECTION" todo entries (c1 [98b22bd], [a69efb5]) inactive; Rossby kernel was dropped 2026-11-15.
5. Plan workspace `.superpowers/sdd/make-a-plan-for-linear-fiddle-of-b92f50d9-bf2d-4269-b2eb-44af2d62bae2/` (gitignored: ledger, logs, `compare_jan_ingest.py`) kept; deleting it needs the user's OK.

---
## 2026-11-03 — [b3f6d21] [#2, user order 2026-12-08 (was pinned 2026-11-14); USER WILL CHECK CODE, user 2026-11-03 (confirm still true before starting); no fixes yet] Double-check three possible pipeline issues
1. **`ohc_per_m` low bias** (`ebus_core/argoebus_thermodynamics.py:279,289`): trapezoid over n cell centers spans n-1 cells, then divides by n cells. Synthetic uniform-water test: Skin 0.90, Source 0.96, Background 0.98 of true mean. A level empty across a whole partition loses its thickness (20 m gap: 0.88). Existing tests only check `ohc_per_m = ohc / thickness`. A fix changes stored S3 values, so plan first.
2. **Duplicate bins, unchecked** (`02_ae_cloud_run.py:97,145`): repartition before `map_partitions` could split one bin across partitions and write duplicate rows. Check stored parquet. Hint 2026-12-08 (Docker + uv Coiled check, `compare_jan_ingest.py`): the full-year 2015 Skin parquet `californiav3_20150101_20151231_res0_5x0_5_t10_0_d0_100` seems to hold one January (time_bin, lat_bin, lon_bin) key twice.
3. **Gibbs recalibration refit** (`ebus_core/argoebus_gp_physics.py:1714-1720`): comment says only noise changes, but kernel parameters are refit from config starts with no restarts. Confirmed on synthetic data only; effect on real `d_0` not measured.
Snapshot units issue is already in [a90c2e7]. Scratch test scripts were not kept in the repo.

---
## 2026-11-15 — [e98c09c] [#3, user order 2026-12-08; REMIND THE USER AT SESSION START, user order 2026-11-15] User's own careful audit of the model evaluation
User: "remind me to do a careful audit of the model evaluation. This is a regression, so I'm going to want to check LOFO, test/train, etc."
The USER does this audit; Claude reminds, points at the code, and answers questions. Do not mark it done on Claude's own checks.
Where to look, `ArgoEBUSCloud/ebus_core/kernel_evaluation.py`: `lofo_splits` :203, `kfold_splits` :217, `block_splits` :227 (how casts are held out); `smoothed_field_excluding` :248 (leak guard); `build_model` :298 (kernels, bounds); `score_sums` :377 and `pooled_scores` :406 (skill, RMSE, Std-Z, coverage); `fit_and_score_fold` :433 (refit per fold, what is scaled with which statistics); `baseline_fold` :475 (window mean, tilted plane); `old_protocol_score` :509 (replay of the old random-10% scoring). Driver loop: `ArgoEBUSCloud/11_ae_kernel_redo.py:348` `run_cv`. Tests: `ArgoEBUSCloud/test_kernel_evaluation.py` (27). Fold-level output: `AEResults/aelogs/kernel_redo_2015/cv_d*.csv`.
Points worth the user's eye (Claude has NOT re-verified these today; listed as questions, not findings): is the target standardised with training-fold statistics only; is skill measured against the training-fold mean; 34 windows overlap in time (45 d wide, 10 d step), so window counts are not independent; time-scale fits reach 1000 d from 45-day windows; LOFO exists for 2015 only; multi-start and time-profile checks cover 6 of 34 windows; sigma factor not yet checked for coverage after scaling.
2026-12-10, walked through with the user; Claude read the code (audit still the USER's, not done): training-fold-only scaling confirmed (`kernel_evaluation.py:452-453`); skill reference = training-fold mean (:396, :460); kernel refit in every fold (:454-458); B1 plane centred on training casts (:494); coordinate origin uses all window casts incl. held-out (`11_ae_kernel_redo.py:225`), a shift only, no leak for stationary Matern; window overlap handled by Diebold-Mariano + HLN, lag 4 (`12_ae_kernel_redo_plots.py:181-214`). Open: block folds group by 300 km square, not float, so a float crossing a block edge sits on both sides (not measured); sigma factors 1.27 / 1.29 / 1.17 came from a scratch script not kept in the repo (recentactions [16104f9]); restarts 3 per fit (`11_ae_kernel_redo.py:89`), 20 only on 6 of 34 windows; LOFO 2015 only (`11_ae_kernel_redo.py:269`).
2026-12-25: three open points measured [7d2b94e], results in `argo_claude_actions/2026-12-25_evaluation_audit_results.md`. Left from it: rescore ALL kernels on block folds that keep floats together before quoting any block result (Source "Gibbs better in 30 of 34" rests on leaky folds); refit the error-bar multiplier per year with its range. The audit itself stays the USER's.

---
## 2026-12-10 — [57290d5] [user order 2026-12-10: AFTER the evaluation audit [e98c09c] and the Docker + uv decisions [c55b151]; NEEDS BRAINSTORM + PLAN; not started] Estimate the deep ocean from near-surface data; Argo corrects
User 2026-12-10: "ECCO combines satellites, floats, and other data. I've only been using Argo." Wants: "SCCOOS gliders. Coastal buoys. Anything public. We talked about OISST a while ago." Plan in the user's words: "Train a model on Argo data using surface satellites, gliders, and other data types as input. Basically, estimate the deep from what happens near the surface, and use the available argo to supplement and correct. Still GPR potentially, but we have a ton more information at the top of the water column. Even if the grid is coarse like ECCO, it's likely more regular than ours. If we can match the top perfectly, that's more accuracy than we have at any layer."
Focus unchanged: layer trends (Source vs Background warming). Raised by Claude 2026-12-10 for the brainstorm (not decided): (1) a surface-to-deep model can only see deep warming that shows at the surface, and the hypothesis is warming that has NOT surfaced, so the trend may have to come from the Argo correction step; (2) reanalysis inputs (ECCO, GLORYS) already assimilated every Argo float, so they break leave-one-float-out; satellite, glider and buoy inputs do not; (3) ECCO cells are about 100 km, the undercurrent tens of km wide. Prior art to read: Copernicus ARMOR3D (satellite height + SST regressed to subsurface, then combined with in-situ). Touches realistic prior mean [5ed1d26], layer trends [48a9316], three-kernel comparison in other years [6b2f0d1].
2026-12-25: sources partly verified in the doc. OISST contains Argo from January 2016 (item (2) above is wrong for OISST); ESA SST CCI does not ingest in situ data; sea level carries more of the deep signal than SST. User is considering a branch for OISST and other sources: name, base and first inputs not decided.
SAVED AS DISCUSSION TOPIC 2026-12-10 (user: "save this as a discussion topic"): `argo_claude_actions/brainstorming/2026-12-10_surface_to_deep_data_fusion.md` (idea, sources table with facts to verify, risks, open questions). Same idea as the older entry [5890881] (Argo + OISST + CUGN hybrid, 2026-10-26, with leads: DBCP buoys, ship hydrography, seismic thermometry); whether to merge the two entries is the user's call.

---
## 2026-11-03 — [6b2f0d1] [#4, user order 2026-12-08: "Extend to other years and combine with the multilayer analysis"; NOT STARTED, needs a plan; runs together with [48a9316]] Matern vs Gibbs vs Rossby, LOFO + k-fold, in years beyond 2015
DONE for 2015 (2026-11-15, kernel redo [d91c4e7], commit `f2aaad0`, `argo_claude_actions/2026-11-15_kernel_redo_results.md`): raw casts, 34 windows x 3 layers, whole floats held out + random 5-fold + 300 km blocks. Matern lower error on unseen floats in 33 / 34 / 34 of 34 windows vs Gibbs (Holm p < 0.0001); Rossby kernel failed its pass condition. This entry predated that run and was not updated until 2026-12-08.
Now (user 2026-12-08): run the same three-kernel comparison in other years, combined with the multi-year layer analysis [48a9316] (#5). Thin years matter most: typical years have about half of 2015's casts, 2002-2006 a quarter or less, so 2015 scores must not be assumed. Per-cast inputs for 2002-2025: `AEResults/aelogs/rossby_record_2002_2025/cast_properties_<year>.parquet` (casts reaching 1000 dbar only). Open decisions: which years; all three kernels in every year or a sample of years.
Found 2026-12-08 (Docker + uv Task 4): the Gibbs fit depends on the software versions. Re-running stage `full` on 2015 under the uv env (scipy 1.18.1, scikit-learn 1.9.1; was 1.15.2 / 1.7.2) left Matern, Rossby and S2 identical but moved Gibbs G1 in 6 of 102 windows (both directions, up to +19.8 nats); Source window 6100 now prefers G1 over M2 by BIC. Results: `AEResults/aelogs/kernel_redo_2015_uv_check/` vs `kernel_redo_2015_conda_baseline/`. The re-run here should use multiple optimizer restarts for Gibbs before comparing kernels.
Closed 2026-12-08: the public page no longer says "leave-one-out" (`grep -i leave-one-out docs/index.html` empty).
Superseded by the raw-cast redo (reference only): binned-pipeline LOFO leak (bins keep the first `platform_number`, `argoebus_thermodynamics.py:295`); unused `LeaveOneGroupOut` code at `argoebus_gp_physics.py:408`, `:692`.

---
## 2026-11-15 — [48a9316] [#5, user order 2026-12-08: layer trends, tested on the longer time windows [1576f9e]; runs together with the three-kernel comparison [6b2f0d1]; NEEDS BRAINSTORM + PLAN with the user; not started] Multi-year layer maps and trends with Matern; add spice; literature audit
User 2026-11-15: Matern is the kernel for heat-content maps "for now". User is "no longer clear if the layer trends makes sense given the literature", which the project "has not done enough of an audit of". Wants: (a) heat-content maps of the layer trends over more years than 2015; (b) spice considered as a second trend variable; (c) a literature audit of the layer-trend framing (moved to #6 [939789a] by the user 2026-12-08, done after this item).
User question to answer inside this plan with a test, not an opinion: "Does matern get improved over the 20 year record by having ANY priors? dist to coast? mixed layer estimation?" Untested so far. Candidates Claude named (2026-11-15): Matern on anomalies from a multi-year mean + seasonal cycle built from the record itself; Matern with a mean function in latitude, longitude, coast distance (the tilted plane alone already reaches skill 0.65-0.87 on unseen floats); coast-dependent length scale under the Matern shape (only tried under the squared-exponential shape). Mixed-layer depth exists only at casts, so it needs a gridded climatology before it can enter a map.
Settled inputs: Matern with the time cap lifted to 1000 d; sigma multiplier per layer 1.27 / 1.29 / 1.17 (Skin / Source / Background) from whole-float hold-out, cross-fitted Std-Z 0.96-1.04 (2015 only: recheck per year). Raw profiles for 2001-2025 come from the pull in [e7a40b2].
HARD REQUIREMENT (user 2026-11-15: "What about LOFO testing? This is essential for making sure these models learn some physics."): LOFO (leave-one-float-out) plus k-fold in EVERY year for every model and every prior tested. Not optional, not a decision to offer. 2015 is the best-sampled year (2,291 casts; typical years about half, 2002-2006 a quarter or less), so the 2015 LOFO scores must not be assumed for thin years.
Open decisions for the user: years (record now 2002-2025); trend method (per-window maps then a fit per grid cell, or one space-time model); what the literature audit must cover.
User 2026-11-15: heat-content maps for the ENTIRE record "would be another good thing to do". "Especially for the time studies", clarified by the user as: "study the time trends of heat content in different layers at EBUS's". So the full-record maps are the input to the layer trend study, which is the point of the project. The user wrote EBUSs in the plural: whether regions beyond California (Humboldt, Canary, Benguela) come in now or later is an open decision to ask, not assume. None exist yet: only 2015 maps for two windows per layer (`AEResults/aeplots/kernel_redo_2015/fig10_maps_d*.png`). Raw material ready: per-cast layer temperatures for 2002-2025 in `AEResults/aelogs/rossby_record_2002_2025/cast_properties_<year>.parquet` (only casts reaching 1000 dbar; Skin and Source maps should rebuild the cast tables without that restriction).
Loose end from [e7a40b2] to fold in: wave speed and heat-content statistics are not separated by season.
---
## 2026-11-03 — [1576f9e] [part of #5, user order 2026-12-08: test the layer trends [48a9316] on these longer windows (was next to [6b2f0d1], user 2026-11-03); NOT STARTED, NOT APPROVED, needs brainstorm + plan] Test coarser time windows, 6 months and 1 year
**Why:** feedback from Paban Bhuyal and Albion Lawrence (story doc, "Presentation feedback, 2026-11-03"; recentactions [1a961b2]): less noise and better averages over time and space, at the cost of fewer data points.
**Now:** californiav3 uses `time_step` 10 d, `window_size_days` 45, `step_size_days` 10 (`configs/californiav3/californiav3_d500_1000_gibbs_timelsfix.yaml:8,18-19`). Window length is a config field on existing parquets. Changing `time_step` needs re-ingest (S3/Coiled, needs approval).
**Watch:** (1) Gibbs `time_ls_bounds_days` tops out at 200 d (same file:22-24), below a 1-year window, and fits already sit at bounds ([d4a17f3]). (2) 1-year windows average out seasons; 6-month windows need same-season comparison. (3) This config reads one yearly parquet, so long windows hit year edges; multi-year fits need joined data. (4) Estimate, not measured: 191-192 bins in the August 45 d window scales to about 770 at 6 months and 1,550 at 1 year, so about 64x and 512x per LML eval by n^3. (5) More bins per float means random-bin holdout likely leaks more; pair with [6b2f0d1].
**Open decisions:** (a) refit with longer windows, (b) replay existing 45 d fits from audit CSVs and average the maps, no refit, replay shown feasible in [d4a17f3], or (c) coarser bins. Also years, layers, kernels, and what result counts as better.

---
## 2026-12-08 — [939789a] [#6, user order 2026-12-08] Literature review: layer-trend audit, then the M1-M8 check
Covers two reviews, in this order: (1) literature audit of the layer-trend framing, part (c) of [48a9316], moved here by the user 2026-12-08 (user 2026-11-15: "no longer clear if the layer trends makes sense given the literature"); (2) the user's check of Antigravity report items M1-M8 [7b1e4c8], entry below.

---
## 2026-10-08 — [7b1e4c8] [part of #6 [939789a], user order 2026-12-08 (was #1 after [98b22bd], user 2026-10-26)] USER: check Antigravity report §5.1 literature items M1-M8
Report: `ae_plans/agy_research_reports/2026-10-08_argo_mld_pycnocline_and_baroclinic_modes_rossby_radius_review.md` §5.1 (Flierl interface depth, Houry 404 link, Chelton WKB stats, Ji/Romero tanh+beta*z, Chu & Fan vs Thomson & Fine, Gill §6.4, Holte description, "Stealth Warming confirmed"). Claude's evidence: recentactions [9d3f6a2].

---
## 2026-12-03 — [4193fb0] [#7, user order 2026-12-08; was number one by user order 2026-12-03: "put this as the new number 1 thing - to consider this advice"] Consider Jon Sharp's advice and meet John Lyman
Covers the three items below: meet John Lyman [987a93e], realistic prior mean [5ed1d26], Gaussian mixture profile classes [0ed146c]. "Consider" = think it through with the user; no code until a plan is approved.

---
## 2026-12-03 — [5ed1d26] [FROM SHARP MEETING, user report 2026-12-03; NOT STARTED; part of #7 [4193fb0]; feeds [48a9316]] Realistic prior mean instead of the window mean
Sharp: "use actual historical Argo, or time integrated average products as a realistic baseline. Since so many of the complicated models we try relax to an average, it might be better to have a realistic one."
Checked 2026-12-03 in code: GP prior mean = training-fold mean, a constant (`ArgoEBUSCloud/ebus_core/kernel_evaluation.py:452-458`, target standardised, zero prior). Far from casts, maps fall back to that one number. Skill is scored against the same training mean (:460). Baselines today: B0 window mean, B1 tilted plane (`baseline_fold` :475). No climatology anywhere (`climatology_source` is a label, recentactions [5427c2f]).
SETTLED by user 2026-12-03: "The baseline is a prior mean." So: krige anomalies from a realistic mean field (already a candidate in [48a9316]: "Matern on anomalies from a multi-year mean + seasonal cycle"). The other reading (climatology as an extra reference model in scoring) was not chosen.
User 2026-12-03: "We will think about climatology." Not decided yet; do not pick.
Open decisions: which climatology (RG / WOA vs a mean built from our own 2002-2025 casts); own-record climatology must exclude the held-out float in every LOFO fold, or it leaks. Tradeoff from Lyman & Johnson 2014 (J. Climate 27, 1946-1958; read from abstract and PMEL summary only): zero-anomaly gap fill makes the result depend on the climatology and tends to shrink trends; filling gaps with the sampled-area mean anomaly does not. Matters most for 2002-2006 (a quarter of 2015's casts or less).

---
## 2026-12-03 — [0ed146c] [FROM SHARP MEETING, user report 2026-12-03; NOT STARTED; part of #7 [4193fb0]; science call for user / Antigravity] Gaussian mixture classes of profiles before fitting
Sharp handled extreme BGC-Argo sparsity with a Gaussian mixture model to classify profiles, plus an MLP on T and S profiles: "there's so little data, let's immediately let the model know that there are specific types of fits."
Not checked: whether GOBAI-O2 itself uses a GMM (recentactions [5427c2f] read 7 fixed basins, not GMM; may be a different Sharp product or a later version).
Possible uses here (ideas, untested): class label from T/S profile shape (e.g. salty equatorial undercurrent water vs fresh subarctic California Current water) as a mean or kernel input, a piecewise alternative to the dropped Gibbs / Rossby kernels; class fraction per year as a trend variable next to spice [48a9316]. Any classifier must be fit on training floats only in each LOFO fold. Core Argo is less sparse than BGC (2,291 casts in 2015), so the gain is unknown.

---
## 2026-12-03 — [987a93e] [USER ACTION, from Sharp 2026-12-03; part of #7 [4193fb0]] Meet John Lyman
Sharp suggested the user talk to John Lyman. User 2026-12-03: "yes I want to meet Lyman". Lyman's published work (NOAA PMEL, with G. Johnson): ocean heat content maps from sparse in-situ data and how the baseline climatology changes the trend (Lyman & Johnson 2014), the same question as [5ed1d26]. Claude can draft an intro note or a question list if asked.

---
## 2026-12-01 — [2466d45] [below the user's top 7 since 2026-12-08 (user order; was number two from 2026-12-03, number one from 2026-12-01); Docker + uv (#1) would give it the Python 3.12 env; NOT STARTED; needs brainstorm + plan before any code change] Evaluate skgp (GP regression on JAX, no JAX coding needed) as a replacement for the scikit-learn GP code
User 2026-12-01: "a Gaussian Process regression model that has Jax in its kernel, without me needing to call Jax or learn it - skgp ... let's see if it's worth updating the sklearn code to use it."
Facts checked 2026-12-01 (PyPI metadata + README): `skgp` 0.1.0, released 2026-11-26, early 0.x (README: API can change between minor versions). By QuantClimate, source in their GPJax repo (github.com/QuantClimate/GPJax/tree/main/skgp), docs skgp.quantclimate.com. Wraps GPJax. API: `GPRegressor(features=[...], target=...)`, `.fit(df)` / `.predict(df)` on polars or pandas dataframes, returns mean, std, intervals; `SparseGPRegressor` for tables past ~10k rows (exact fit is cubic in rows); save with pickle.
BLOCKER found 2026-12-01: skgp needs Python >=3.12, numpy >=2.4.6, scikit-learn >=1.9.1, jax >=0.10.2, gpjax 1.x. `ebus-cloud-env` has Python 3.10.19, numpy 2.2.6, scikit-learn 1.7.2. Cannot go into the current env; needs a separate env for the test. Ties into the Docker + uv migration [01ff63f].
UNBLOCKED 2026-12-08 by the uv env (Docker + uv [01ff63f] done): Python 3.12.16, numpy 2.5.5, scikit-learn 1.9.1 meet skgp's floors. jax, gpjax and skgp are NOT installed; adding them (likely a separate dependency group in `pyproject.toml`) belongs to this item's plan.
Questions the evaluation must answer (none checked yet): (1) can skgp express our kernel: Matern with separate space and time length scales (km), time cap 1000 d, fitted noise; custom kernels (GibbsKernel) probably not; (2) inventory of every scikit-learn GP call site first (start at `ArgoEBUSCloud/ebus_core/kernel_evaluation.py` `build_model` :298); (3) on the 2015 kernel-redo run, does it match scikit-learn hyperparameters and LOFO + k-fold scores (LOFO mandatory, user hard ruling); (4) is it faster, and does the sparse option make full-record (2002-2025) maps practical for [48a9316]; (5) is the dataframe API a fit for `fit_and_score_fold`, or would GPJax directly fit better.

---
## 2026-11-15 — [16104f9] [mostly closed 2026-11-15; leftovers only] Kernel redo leftovers
Closed by user 2026-11-15: kernel = Matern; Rossby-radius kernel DROPPED ("I guess drop it"); stale claims fixed; committed.
Left: (1) ruff style findings in the new files (18: import order, `dict()` calls, redundant `int()`, one broad `except`), fix only if wanted; (2) public page `docs/index.html` anisotropy card and "Vertical Anisotropy Fingerprint" section still claim meridional dominance in the Source layer (redo Matern north-south / east-west scale ratio, medians: 0.91 Skin, 1.07 Source, 0.70 Background): NOT edited, needs the user; (3) snapshot-fix leftovers carried from [3b7f1d2]: old callers `03_ae_inspect_data.py`, `04_ae_testmatern_and_3dwindow.py`, `06_ae_plot_august2015.py` fail with a Python argument error; `05_ae_update_tomatern0.5.py` saves snapshots before the audit CSV; unused RBF copy `ArgoEBUSCloud/ebus_core/argoebus_plotting.py:26` needs user OK to delete; no real-data snapshot run yet; (4) found 2026-12-02: `AEResults/aeplots/kernel_redo_2015/README.md` status table still marks fig01-07, 09, 10 "pending" though recentactions Step 8 says all were drawn and checked 2026-11-15 (folder gitignored, local only).
---
## 2026-11-14 — [a78a109] [trace DONE; deletes, public page, snapshot code DONE 2026-11-14] Provenance audit: remaining fixes
Done items are in recentactions (2026-11-14). Still open:
1. `std_z` and `noise_val` are tuned on the held-out bins (`argoebus_gp_physics.py:1690-1723`), so Std-Z is not independent validation. Fix needs a plan.
2. Public page `docs/index.html` stat cards still claim Std Z "≈1.0" (tuned on test bins) and anisotropy ">1.0, CUC fingerprint". Ask user.
3. `compare_kernels.py`: Source verdict "SUPERIOR p<0.05" uses the one-sided p (two-sided 0.075); Background reads the superseded 700 km Gibbs run, not `_timelsfix_d1500`.
4. Anisotropy PARKED by user 2026-11-14 ("Fuck the anisotropy ratio for now"). When resumed: Matern ratio is degrees, Gibbs km; use km only.
5. `rmsre_overlay_*` variants (C1-C5) chosen on the same 10% hold-out; `docs/images/rmsre_cv_overlay.png` still on the public page. `vertical_delta_analysis.py` has no OHC trend.
6. "Temperature zero point": user does not know what it is; explain plainly before asking (RMSRE divides by the true value, so it depends on where the OHC zero is set).
7. Unverified: empty `cv_details` pickles beyond the 6 checked.

---
## 2026-10-26 — [98b22bd] [IN PROGRESS, plan APPROVED 2026-10-26] Per-profile c1 over 0-1000 dbar (Rossby step 4, D1 = a)
**Plan: `.claude/plans/rossby-c1-0-1000-plan.md`.** Negative N^2 kept (not clipped) + per-profile diagnostics. Hard stop at Step 2b: user manually reviews
`ebus_core/baroclinic_modes.py` + `test_baroclinic_modes.py` before any driver / real-data run. Steps done are logged in recentactions; this entry shrinks as they finish.
**User 2026-11-15:** Step 2b manual review is DEFERRED until after the kernel redo [d91c4e7] runs the solver on 2015 casts; review stays owed. Results until then are provisional.
**Status 2026-10-26 end of day:** Steps 0, 1, 2, 2a DONE and committed (default solver = sparse; 20 tests; full suite 162). NOW AT Step 2b: user reviews both
files (both solvers; saved evidence in `AEResults/aelogs/c1_solver_review_2026-10-26/`). REMAINING after user says review is done: Step 3 driver
`ArgoEBUSCloud/compute_profile_c1.py` + real 2015 run (c1 0-1000, dist to coast, truncation check c1_1000/c1_2000 on the 710 deep profiles,
negative-N^2 summary by coast band / month / lat band), Step 4 verify, Step 5 log.

---
## 2026-11-03 — [c7e41a9] [below the user's top 7 since 2026-12-08 (was: below [98b22bd] and [7b1e4c8], above Docker + uv, user 2026-11-03); NOT STARTED, NOT APPROVED, needs brainstorm + detailed plan] Depth-resolved multi-year stratification (N^2) study from Argo profiles
**Why:** after the 2026-11-03 literature check, stratification is a candidate Argo can measure directly (Garcia-Reyes 2023; Di Lorenzo 2005; Meinvielle & Johnson 2013 para 19). Not an established cause: Garcia-Reyes attribute California summer/fall contraction mainly to heatwave + El Nino; Xiu 2018 finds stratification not dominant for nutrients.
**Must be depth-resolved:** Meinvielle report potential vorticity rising near the surface and falling in the undercurrent core, so signs can differ by depth. `argo_gemini_actions/AE_gemini_todo.md:110` frames N^2 weakening; the papers frame near-surface strengthening. Measure both, do not assume a sign.
**Exists:** `ebus_core/profile_mld.py` (`gsw.Nsquared`, MLD, pycnocline depth), `ebus_core/baroclinic_modes.py`, `profile_pull` config kind (only 2015 pulled). Keep negative N^2 (lesson #11). Upwelled water comes from ~100-200 m (Meinvielle para 2), which falls between Skin and Source.
**Open decisions:** period; coastal vs offshore split given Argo coverage; whether the same pull also delivers spiciness and isopycnal depth. Science calls: user + Antigravity (ask it to argue against, require citations).

---
## 2026-10-12 — [4bd0c8a] [user 2026-11-14: keep DM tests + `compare_kernels` on the books as needed, but kernels have not paid off yet; lower urgency] [PLAN DRAFTED 2026-11-05, saved for later by user, NOT APPROVED; remind user] Test gaps found during lint sweep (from [e4b07a2])
**Plan: `.claude/plans/test-gaps-compare-kernels-cli-plan.md`** (CLI fix via `cwd=` repo root + 9 tests for `compare_kernels.py`). Bug reproduced 2026-11-05: `-k cli` 8 passed from root, 7 failed from inside `ArgoEBUSCloud/`.
Flagged in plan, not fixed: `dm_test` may use h = lag (4) in the HLN factor where the paper gives h = 5 (from memory, verify), and Bartlett weights (DM/HLN use equal weights). Plan's Monte Carlo size test measures both.
1. `compare_kernels.py` (DM + HLN harness for Rossby vs plain GPR) has no tests. Add a small synthetic test before trusting its verdicts.
2. CLI tests in `ArgoEBUSCloud/test_mlops_foundation.py` (~:1093 onward) call root-relative `ArgoEBUSCloud/aebus_cli.py`. 7 fail spuriously if pytest runs from inside `ArgoEBUSCloud/`.
   Fix: anchor the path to `__file__`. Until then run `conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud -q` from the repo root (baseline 142 passed).

---
## 2026-11-02 — [cbd63ca] [position OK per user 2026-11-02] Resolve open checks on the presentation story before any talk
Doc: `docs/presentations/2026-11-02-ebus-physics-and-warming-story.md`, "Check before presenting", items 1-7 and 9. Science calls go to user + Antigravity.
Biggest: define a number for "faster than expected" (item 1; user kept that hypothesis line 2026-11-03, so this stays needed), seasonal timing vs source water (item 9), read McCreary et al. 1987 on the shelf (item 5). Garcia-Reyes et al. 2023 is read in full; only the user can settle whether it was the origin (item 3).

---
## 2026-10-08 — [tabled pending science input] [e5a2b8c] Resolve how best to use Argo to identify the mixed layer / pycnocline (blocks Rossby steps 2-4)
Tanh-fit spike (a) failed to find the step; threshold MLDs are fragile on weak-gradient/barrier-layer profiles (details: recentactions 2026-10-08 [b7e2a41], [c4d91e7]; question sent to Antigravity as Priority 0 in `argo_gemini_actions/AE_gemini_todo.md`, user also researching).
**Status:** Antigravity answered; Claude verified [9d3f6a2]; waiting on [7b1e4c8] + decisions D2-D3 (report §5.3: tanh fate, feedback route). No code until then.
**D1 DECIDED (user, 2026-10-26): (a) c1 over 0-1000 dbar for every profile.** Plan [98b22bd] `.claude/plans/rossby-c1-0-1000-plan.md` APPROVED 2026-10-26, in progress (top of this file).

---
## 2026-10-07 — [0a434b0] [IN PROGRESS, plan APPROVED] `profile_pull` config kind + Holte per-profile MLD comparison
**Plan: `.claude/plans/okay-i-agee-with-merry-wall.md`.** DONE 2026-10-07: A1-A7 and B1 (see recentactions; 119 tests pass, 2015 pull reproduced 715,942 / 2,291 / 55). COMMITTED: A-part code in 3f23ede, docs + config in 571dd88.
Also DONE 2026-10-07: B2/B3 Holte per-profile comparison (93.5% match, our B MLD ~1 dbar shallower than Holte dt_mld, agrees with their hybrid da_mld within ~1 dbar) and clean `ebus_core/profile_mld.py` (user chose this over copying scripts). COMMITTED: profile_mld.py, compare_holte_mld.py and both test files in 1b3ab1d.
**REMAINING:** (1) DONE 2026-10-08 [b7e2a41] worst-disagreement investigation (weak-gradient/barrier-layer profiles; method difference, not a bug); (2) B4 gridded climatology comparison (Holte monthlyclim + de Boyer v2023) = separate approval;
(3) A8 remainder: the exploration plot scripts (`rossby_2015_plots.py`, `mld_sensitivity_2015.py`) still live in the gitignored dir with their own copies of the MLD logic: repoint to `profile_mld`, move into tracked code, fix hardcoded `REPO`; mark `pull_2015_adjusted.py` superseded, do NOT delete. Small: collision message says "bump run_suffix" but profile_pull has none (`manifest.py`).
Stay on branch `feat/rossby_deform_radius_gp`. No S3/Coiled, no deletes, no new branch, no commit/push unless asked. Holte files (433 MB) are in the scratchpad `holte_mld/`; re-download from `mixedlayer.ucsd.edu/data/` if gone.
Steps done are logged in `AE_claude_recentactions.md`; this entry shrinks as they finish.

---
## 2026-09-20 — [a69efb5] [ACTIVE DIRECTION, was top] Rossby-radius (R_d) kernel  (branch `feat/rossby_deform_radius_gp`; brainstorm in progress, NOT approved for code)

**Live plan (user's pasted sketch kept verbatim + task order + CV ruling): `.claude/plans/rossby-radius-kernel-plan.md`. Keep it current.**
Goal: replace the unstable distance-to-coast Gibbs lengthscale with R_d = c1/f from per-profile Argo stratification. DuckDB parts deferred.
**Task order (user, 2026-09-20):**
1. MLD and N^2: compute + profiles for >=1 year, look at seasons and their variability. (Absorbs the former tabled MLD/N2 item.)
2. Check how well tanh fits the density profiles. FIRST confirm we store DENSITY (sigma_theta) before estimating N^2 numerically.
3. Compare MLD and stratification to the three layers (Skin 0-100, Source 150-400, Background 500-1000 m).
4. Phase speed c1: sech fit OR two-layer approx (add an independent vertical-mode/WKB check).
5. Kernel integration + validation (kernel design discussed closer to here).
**HARD RULING (user): LOFO AND k-fold are mandatory validation for the Rossby kernel, actively run, even if scores look worse.** Prefer raw
temperature readings; fallback = pick a few regions where OHC is computed and refit on them. Existing CV (random 90/10 `train_test_split`,
`argoebus_gp_physics.py:1559`; random `KFold`, `:2416`) holds out random binned OHC cells, not floats -> published RMSRE/Std-Z are likely optimistic.
Test the Rossby kernel against PLAIN GPR with `compare_kernels.py` (DM + HLN, already implemented and tracked).
## NEXT SESSION, in this order (user directive 2026-09-20, session paused after turn 18)
1. **Published MLD climatology to compare against** [PARTLY DONE 2026-10-07: Holte per-profile comparison B2/B3, 93.5% match, see `profile_pull` item; gridded comparison B4 still open]. Candidates (original notes):
   de Boyer Montegut et al. 2004 (JGR): 2x2 deg monthly climatology from ~5M profiles of all instrument types (1941-2002); 0.03 kg/m3 density and 0.2 C temperature criteria, 10 m reference;
   hosted by IFREMER (user was recommended this one). Holte & Talley 2009 (JAOT) / Holte et al. 2017 (GRL): Argo-only monthly MLD climatology + profile database (Scripps) using a hybrid
   algorithm (threshold + gradient + curve-fit); same instrument as ours and may cover 2015, so it may be the closer comparison. Compare per month and latitude band against our A/B/C/T medians.
2. **Fit tanh to sigma0** per profile [SPIKE (a) top-300 done 2026-10-08 [c4d91e7]: fits whole thermocline, zp median 92, delta ~69, misses sharp step; next try b/c or tanh+linear background] (pasted plan step 1: quality gate >= 4-5 points within ~2 delta of z_p, threshold-crossing fallback, store fit covariance). Compare fitted z_p with the
   max-N2 depth Z and with MLD definitions A/B/C/T. Density is derived, not stored: `sigma0 = gsw.sigma0(SA, CT)` from `_adjusted` T/S/P (the old parquets hold no density).
3. **Split MLD by region**: coastal vs offshore (dist_to_coast), latitude bands, and season, to see whether the pooled median (67% of 2015 profiles at 30-36N) misleads.
Then: compare MLD/stratification to the 3 layers (steps 3 above), c1 (step 4), kernel + LOFO/k-fold validation (step 5). Design spec + user approval needed before any repo code.
**Findings so far (2015, adjusted, lenient QC, local, $0; details in recentactions):** 2,170 profiles; MLD medians 30-43 dbar depending on definition (winter 41-71, July 13-22);
pycnocline (max N2) 76-80 dbar winter-spring, 28 in July, always below the MLD; both stay above 150 m so the Source layer sits under both.
**Open from the data audit:** (a) 15% of profiles have >5% density-inversion levels and a few have 40-80% and passed QC: find which floats (b) decide QC filter (lenient 1|2 keeps 95% of profiles,
strict 1 keeps 86%) (c) real-time (R) fallback for live use (adjusted absent on R; 0.4% of 2015, most of recent months) (d) N2 depth-slice n drops at 750/900/1000 m (coarse vertical sampling).
**Housekeeping:** all of the above is COMMITTED on the Rossby branch (b5a1c92 pilot docs/hints, 3448186 rules/logs; pushed 2026-11-03, no PR). Untracked on purpose: `.claude/skills/` extras and the `.local.md` pilot plan. Exploration scripts
(`pull_2015_adjusted.py`, `rossby_2015_plots.py`, `mld_sensitivity_2015.py`) live in the scratchpad (ephemeral); copies are in `AEResults/aeplots/rossby_profiles_2015/` (gitignored, local only).
**Needs approval before any S3/Coiled profile pull (cost).** Old branch `feat/spatial-window-gp` was deleted 2026-09-20 with user OK (tip was an ancestor of the Rossby branch).

---
## 2026-09-19 — [SUPERSEDED 2026-09-20, reference only] Spatial moving-window GP pilot (its branch `feat/spatial-window-gp` is DELETED; all 11 commits live on the Rossby branch)
**Option 4 (cross-shore sliding window) and coastal strips SCRAPPED by user 2026-09-20.** Pilot square-box results (551 boxes h1.5/90d, 614 boxes h2.0/45d; Source layer,
2010-2020) stay useful as a reference: once an R_d field exists, test whether their fitted `theta_lat_km`/`theta_lon_km` track R_d (and beat a latitude-only trend).
Code + tests + docstrings (STATUS blocks) are on the branch: `argoebus_gp_physics.py` pilot section, `run_local_window_pilot.py`, `test_local_window_gp.py` (8 tests pass).
Plan `.claude/plans/we-need-to-look-mutable-rabbit.md` (S5 vs Gibbs, S6 physical read, S7 PR are NOT done and NOT planned).
**Deferred by user:** AWS/Coiled optimizer test; 32 remaining LML sweeps. **Small items still open:** fix stale comment in `GibbsKernel` header (says
Matern-0.5-like, formula is squared-exponential); delete `origin/feat/github-pages-portfolio`? (asks user).

---

## 2026-09-17 — [72333ab] [#2] `d_transition_km` (d_0) is not a reliably identified parameter — do not report per-layer d_0 medians as a physical claim

**Status 2026-09-18:** multi-year evidence collected, sweep only sanity-run once. Full record in
`AE_claude_recentactions.md` (2026-09-18 entry). Summary:
- 2010-2020 x 3 layers (378 windows/layer): pooled CV of d_0 = 0.76 Skin / 0.69 Source / 0.57 Background (per-year
  0.21-1.14). Windows pinned at lower (50 km) / upper bound: Skin 22% / 15%, Source 25% / 38%, Background 9% / 36%
  (upper = 1500 km even after widening). Figure `AEResults/aeplots/vertical_delta/d0_distribution_2010_2020.png`,
  stats `AEResults/aelogs/d0_distribution_multiyear_stats.csv`.
- LML sweep run for one layer-year only (2015 Source): clamp works; LML is NOT flat (median 9.8 nats swing across
  the 6-value grid) but no consistent winner (best d_0 counts at 50/100/200/400/800/1500 km = 4/2/4/10/8/6 of 34;
  14/34 prefer >=800 km, above Source's 700 km bound); 12/34 windows where a clamped fit beats the free fit by
  >1 nat. So "flat likelihood" is not confirmed as the whole story; optimizer failure is a second suspect (multi-start test deferred 2026-09-19).
- User goal: d_0 as a structural, fit-improving parameter (not a reported metric) => leading option is a constant
  or pooled d_0 across layers, decided after the sweep/optimizer evidence.

**Priority:** Highest. Blocks the vertical-fingerprint narrative (Skin/Source coastally-confined
vs. Background basin-scale) from being used in any external-facing claim until resolved.

**Finding:** Coefficient of variation on `d_transition_km` across the 34 rolling-CV windows is
0.6–0.74 in **all three layers** (Skin 0.67, Source 0.74, Background 0.61) — window-to-window
scatter of ±60–75% of the mean. Background still pins 29% of windows at its (already-widened,
50–1500km) upper bound. Diagnostic added in `vertical_delta_analysis.py`
(`analyze_d0_distribution()`) flags all 3 layers as "not reliably identified." Full writeup:
`argo_claude_actions/AE_claude_recentactions.md` (2026-09-17 entry). Evidence:
`AEResults/aeplots/vertical_delta/vertical_delta_d0_distribution.png`,
`AEResults/aelogs/vertical_delta_d0_distribution_stats.csv`.

**Why this matters:** same failure class as the `time_ls` units bug (session 19) that already
retracted one published claim — a per-window optimizer output that looks like a clean physical
number but isn't actually identified by the data. `AE_gemini_todo.md` line 17 already asserts
the now-suspect d_0 values as "AUDITED & STATISTICALLY PROVEN" (session 20) — that claim needs
correcting once science review lands (see `[For Antigravity]` request in `AE_gemini_todo.md`).

**Candidate next steps (need a decision before implementing):**
1. Not yet made (was in the approved plan, step 6): per-layer LML-vs-d_0 curve plots (normalized per window)
   under `AEResults/aeplots/d0_sweep/`.
3. Decide the d_0 treatment: constant d_0 across layers (hard-fix via narrow bounds, or a fixed-parameter option in
   `GibbsKernel`) vs pooled fit across layers/windows (sum of LML) vs regularize toward a prior. User wants d_0 kept
   as a structural fit-improving parameter, not reported as a headline metric; anisotropy ratio alone does not give that.
4. Re-check Skin/Source bounds: Source has 38% of windows at the 700 km upper bound and 14/34 (2015) prefer >=800 km
   in the sweep — the 700 km bound is likely truncating.
5. Send the new evidence to Antigravity (existing `[For Antigravity]` science review item in `AE_gemini_todo.md`).
6. (carried 2026-10-08 from the old Gemini-briefing item, never answered) `anisotropy_lat_lon_ratio` lower bound 1.0 hit on
   ~40% of Source windows: allow down to 0.5?

**Config/script changes from this study are COMMITTED (5bf18b9, 2026-09-19):**
`configs/californiav3/californiav3_d500_1000_gibbs_timelsfix.yaml` (bound widened 700→1500km,
grounded in domain's actual max dist_to_coast of 1404.8km) and `vertical_delta_analysis.py`
(background folder pointer + new `analyze_d0_distribution()` diagnostic).

---

## 2026-09-18 — [cdd06c5] [#3] Loose ends from the 2010-2020 d_0 session (small, forward-looking)

1. **Ingest manifests have no S3 info:** `run_ingestion_pipeline` (`02_ae_cloud_run.py:173`) returns `{}`, so
   `run_ingestion` records `s3_path: null` and no etag/size (pre-existing; still true 2026-10-08). Offered to fix; user has not answered.
2. **Coiled/Dask ingest flakiness:** 5 of 29 first-pass ingests died with `unpack requires a buffer of N bytes`
   (N varied: 105712, 416, 50592, 448). Retrying fixed 4; one (d500_1000 2014) failed twice and left a partial write
   before succeeding when run alone. Root cause not investigated (suspect worker comms/memory with many parallel clusters).

---

## 2026-08-30 — [e66a2df] [ACTIVE #-2] Engine test coverage: only `test_pipeline.py` left

**Status 2026-10-08:** all 6 planned suites exist (GibbsKernel, thermodynamics golden values, config->dispatch, ERDDAP URL,
repo layout, signature drift = `test_pipeline_entrypoints_share_first_five_param_contract`, `test_mlops_foundation.py:1039`, commit 9a40339).
Moved to recentactions 2026-10-08 [3c8f1a6]. **Still open:** wire `ArgoEBUSCloud/test_pipeline.py` (live-network Dask smoke script,
not pytest, not in CI) into the pytest run as a trimmed offline version, or replace it with a mocked-ERDDAP integration test
(deleting it needs explicit permission).

---

## 2026-07-17 — [f03d5dc] [ACTIVE #0] Resume LinkedIn post on Gibbs kernel results

**Status:** Paused mid-session 19 (time_ls investigation resolved; Antigravity reviewed the Gibbs results 2026-07-17).
**Caution (2026-10-08):** the RMSRE numbers come from random-bin CV, likely optimistic (user HARD RULING 2026-09-20: LOFO + k-fold).
Re-check before posting. Parked idea carried from the 2026-04-11 entry: interactive focus-slider demo (Gibbs vs global smoothing).

Post drafted (RMSRE + Z-std calibration charts built, real-fitted-kernel field/uncertainty
illustration built — see session 19 recentactions for file paths, all in scratchpad, not yet
moved into the repo). Core claims (RMSRE down 18–27%, calibration spread ~10x tighter) are
still valid post-fix. Drop the time-persistence angle entirely — do not resurrect the
"44d→54d→58d, increasing with depth" framing (session 19 lesson #6).

Next step: decide whether to keep the post as RMSRE + calibration only (2 charts + field
illustration), or fold in a short "found and fixed a units bug mid-illustration" angle as
its own point of engineering credibility. Re-generate any charts/images since prior session's
scratchpad files are ephemeral (session-scoped tmp dir, will not persist).

Last updated: 2026-07-17 (session 19)

---

## 2026-05-26 — [b93bf47] [ACTIVE #2] Update github.io portfolio with Gibbs results

Gemini/Antigravity sign-off DONE 2026-07-17 (audit in `AE_gemini_recentactions.md`); `docs/index.html:451` still says "v2: In Progress".
**Caution (2026-10-08):** same random-bin CV caveat as the LinkedIn item; d_0 item [#2] blocks the vertical-fingerprint narrative. Update `docs/index.html`:
- Replace Matérn baseline metrics with Gibbs numbers in the Results section
- Add 3-layer Gibbs vs Matérn comparison table (RMSRE + Z-score)
- Add new kriging heat map snapshots (Gibbs versions) if visually cleaner
- Update "What's Next" Gibbs v2 card to reflect implementation complete

Last updated: 2026-05-26 (session 17)

---

## Priority 3: Analysis and Comparison

- [ ] [cf98940] **Seasonal Anisotropy Report**
  - From the Skin Layer audit, compare Jan vs. Aug Anisotropy Ratios
  - Already partially done: confirmed ratio ~0.36 Jan, ~0.49 Aug from 2015 logs
  - Formalize this into a plot showing ratio vs. month for a full year

- [ ] [8aca047] **Longer-term Vertical Sandwich Analysis** — extend `vertical_delta_analysis.py`
  (currently single-year californiav3 2015) to a multi-year time series, Source vs.
  Background. Scope (year range, whether new multi-year ingestion runs are needed) not
  yet decided — pending its own approved plan. **Blocks SST cross-validation below** (user
  decision 2026-09-16: do this first).

- [ ] [d6a356b] **SST Cross-Validation: Argo Surface vs. Satellite SST** — **deferred until the
  longer-term Vertical Sandwich analysis above is done.**
  - Collocate Argo Skin Layer (0–100m) binned temperature against OISST or MUR SST
    for the California region, 2015.
  - **OISST** (NOAA OI, 0.25°/daily, 1981–present): available via ERDDAP at
    `https://coastwatch.pfeg.noaa.gov/erddap/`. Coarser but long record — good match
    to the 0.5° Argo grid.
  - **MUR** (NASA, 0.01°/daily, 2002–present): available via NASA PODAAC ERDDAP.
    Finer resolution but more processing overhead.
  - Compute: bias, RMSE, and Pearson r between collocated pairs, by month.
  - Purpose: builds confidence that the Argo binning + OHC pipeline is capturing
    the correct SST signal before the deeper-layer stealth warming comparison is trusted.
  - Recommended start: OISST (resolution matches Argo grid; same ERDDAP infrastructure
    already used for float trajectories).

- [ ] [5890881] **Future data sources: Argo + OISST + CUGN hybrid** — idea only, NOT started. 2026-12-10: the user revived this idea as [57290d5] (near top; discussion doc `argo_claude_actions/brainstorming/2026-12-10_surface_to_deep_data_fusion.md`)
  (user, 2026-10-26). Combine California Underwater Glider Network (CUGN) glider profiles and
  the low-res satellite (OISST, above) with Argo as a hybrid data product.
  - **User action:** look into other candidate sources beyond these three. Leads on file:
    DBCP buoys (next bullet) and ship-based hydrography (from cancelled AGU plan [7b66a68],
    `ae_plans/2026-10-15_agu2026_poster_story_and_work_plan.md:51`, which also suggests
    adding inputs as GP covariates or co-kriging).
  - **DBCP floating buoys** (lead, user 2026-11-03): Global Ocean Observing System (GOOS)
    material discusses Data Buoy Cooperation Panel buoys, which seem to have good coverage in
    our region. Worth looking into alongside the gliders and OISST. Claude has not checked coverage.
    From memory, VERIFY: drifting buoys report mainly SST, surface pressure and surface currents,
    with no subsurface profiles. If so, they help the Skin layer / SST only, not Source or Background.
  - **Seismic ocean thermometry** (lead, user 2026-11-03): Jorn Callies has temperature estimates
    in water from seismographs. Claude has not checked this. From memory, VERIFY: Wu, Zhan, Peng,
    Ni, Callies 2020, *Science*, uses earthquake T-wave travel times, which give path-averaged and
    depth-weighted temperature change over long ranges. If so, it would not resolve 0.5 deg bins
    or the coastal Source layer. Whether any useful path crosses our region is unknown.
  - Glider lead is SCCOOS gliders (user confirmed 2026-11-03). Likely the same Spray data as
    CUGN. VERIFY.
  - Facts from memory, VERIFY before planning: Scripps Spray gliders on CalCOFI lines
    66.7 / 80 / 90, since ~2006, profiles to ~500 m. If 500 m holds, CUGN covers Skin +
    Source layers but not Background (500–1000 m).
  - Open questions: data access (portal/format), fusion method (pooled obs vs. co-kriging
    vs. covariate), glider vs. float error weighting, line-sampling bias in GP fit.
  - Needs its own brainstorm + approved plan.


---

## Priority 4 (lowest): GPR Speed-Up Evaluation

- [ ] [5f2c9a8] **Evaluate George (or tinygp) to speed up GPR fits** — idea only, NOT started.
  Needs user go-ahead + its own approved plan before anything runs.
  - Facts gathered 2026-10-14 (not yet tested locally):
    - George 0.4.4 (Apr 2025) has cp310 manylinux wheels; not installed in `ebus-cloud-env`.
    - George kernels are compiled C++; custom kernels need recompile. `GibbsKernel`
      (`argoebus_gp_physics.py`) and the planned Rossby R_d kernel cannot run in George as-is.
      Only stationary built-ins (Exp = Matern-0.5, Matern32/52, ExpSquared) via + and *.
    - George speed gain = HODLR solver (approximate), pays off only at n ~ thousands per window.
      Must re-check RMSRE / Std-Z vs sklearn baseline if used.
    - Suspected Gibbs bottleneck (unmeasured): `_gibbs_optimizer` finite-diff gradients
      (~5 LML evals/step, up to 50 iters) + numpy (n, n, 2) kernel build.
    - Alternative: tinygp 0.3.1 (JAX) supports custom Python kernels + autodiff gradients;
      needs Python >= 3.11 (env is 3.10), so it ties to the Docker + uv migration.
  - Proposed first step when picked up: time one Gibbs window + one Matern window (record n,
    kernel build vs Cholesky vs optimizer evals), then benchmark George ExpKernel on the
    Matern window. Decide George / tinygp / fix Gibbs optimizer / no change.

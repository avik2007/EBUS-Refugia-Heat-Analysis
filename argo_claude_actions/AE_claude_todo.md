## 2026-10-07 — [TOP] Migrate env management to Docker + uv; remove conda  (NOT STARTED, NOT APPROVED, needs brainstorm + detailed plan)

**Goal (user, 2026-10-07):** convert everything to Docker and uv as much as possible. Remove conda.
**Scope to inventory first (read-only, no edits):** every `conda run -n ebus-cloud-env` reference (CLAUDE.md, global rules, docs, README, `configs/README.md`, manifest env capture in `ebus_core/manifest.py`, tests, scripts),
env spec files (`environment*.yml` etc.), Coiled software-env definitions (Coiled workers may need a Docker image or pip/uv-built env instead of conda), cartopy/GEOS/PROJ system deps (the usual reason conda was used; must go in the Dockerfile via apt).
**Open decisions (ask user, do not pick silently):** (1) uv project layout (`pyproject.toml` + `uv.lock`) vs `requirements.txt`; (2) what runs in Docker (everything, or only CI/Coiled/prod runs with uv locally for dev);
(3) Coiled: custom Docker image vs `coiled` package-sync; (4) manifest "conda env" capture becomes uv lock hash / image digest; (5) update the "Always use `ebus-cloud-env`" hard-won rule and lessons file once done.
**Hard stops:** no branch creation, no file/env deletion (including the conda env itself), no implementation until the plan is approved in full. Tie-in: this is the MLOps "C-tier" (Docker) item from the 2026-04-25 spec.

---
## 2026-10-07 — [IN PROGRESS, plan APPROVED] `profile_pull` config kind + Holte per-profile MLD comparison
**Plan: `.claude/plans/okay-i-agee-with-merry-wall.md`.** DONE 2026-10-07: A1-A7 and B1 (see recentactions; 119 tests pass, 2015 pull reproduced 715,942 / 2,291 / 55). UNCOMMITTED: all A-part code + docs + config (ask user for commit grouping).
Also DONE 2026-10-07: B2/B3 Holte per-profile comparison (93.5% match, our B MLD ~1 dbar shallower than Holte dt_mld, agrees with their hybrid da_mld within ~1 dbar) and clean `ebus_core/profile_mld.py` (user chose this over copying scripts). UNCOMMITTED: profile_mld.py, compare_holte_mld.py and both new test files (ask user).
**REMAINING:** (1) investigate the worst Holte disagreements (floats 5904021, 5904107, 5903601 in `AEResults/aeplots/holte_compare/worst_profiles.csv`; ties to the density-inversion/QC audit); (2) B4 gridded climatology comparison (Holte monthlyclim + de Boyer v2023) = separate approval;
(3) A8 remainder: the exploration plot scripts (`rossby_2015_plots.py`, `mld_sensitivity_2015.py`) still live in the gitignored dir with their own copies of the MLD logic: repoint to `profile_mld`, move into tracked code, fix hardcoded `REPO`; mark `pull_2015_adjusted.py` superseded, do NOT delete. Small: collision message says "bump run_suffix" but profile_pull has none (`manifest.py`).
Stay on branch `feat/rossby_deform_radius_gp`. No S3/Coiled, no deletes, no new branch, no commit/push unless asked. Holte files (433 MB) are in the scratchpad `holte_mld/`; re-download from `mixedlayer.ucsd.edu/data/` if gone.
Steps done are logged in `AE_claude_recentactions.md`; this entry shrinks as they finish.

---
## 2026-09-20 — [ACTIVE DIRECTION, was top] Rossby-radius (R_d) kernel  (branch `feat/rossby_deform_radius_gp`; brainstorm in progress, NOT approved for code)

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
1. **Published MLD climatology to compare against** (user will look, or Claude looks; nothing downloaded yet). Candidates, described from memory and UNVERIFIED until looked up:
   de Boyer Montegut et al. 2004 (JGR): 2x2 deg monthly climatology from ~5M profiles of all instrument types (1941-2002); 0.03 kg/m3 density and 0.2 C temperature criteria, 10 m reference;
   hosted by IFREMER (user was recommended this one). Holte & Talley 2009 (JAOT) / Holte et al. 2017 (GRL): Argo-only monthly MLD climatology + profile database (Scripps) using a hybrid
   algorithm (threshold + gradient + curve-fit); same instrument as ours and may cover 2015, so it may be the closer comparison. Compare per month and latitude band against our A/B/C/T medians.
2. **Fit tanh to sigma0** per profile (pasted plan step 1: quality gate >= 4-5 points within ~2 delta of z_p, threshold-crossing fallback, store fit covariance). Compare fitted z_p with the
   max-N2 depth Z and with MLD definitions A/B/C/T. Density is derived, not stored: `sigma0 = gsw.sigma0(SA, CT)` from `_adjusted` T/S/P (the old parquets hold no density).
3. **Split MLD by region**: coastal vs offshore (dist_to_coast), latitude bands, and season, to see whether the pooled median (67% of 2015 profiles at 30-36N) misleads.
Then: compare MLD/stratification to the 3 layers (steps 3 above), c1 (step 4), kernel + LOFO/k-fold validation (step 5). Design spec + user approval needed before any repo code.
**Findings so far (2015, adjusted, lenient QC, local, $0; details in recentactions):** 2,170 profiles; MLD medians 30-43 dbar depending on definition (winter 41-71, July 13-22);
pycnocline (max N2) 76-80 dbar winter-spring, 28 in July, always below the MLD; both stay above 150 m so the Source layer sits under both.
**Open from the data audit:** (a) 15% of profiles have >5% density-inversion levels and a few have 40-80% and passed QC: find which floats (b) decide QC filter (lenient 1|2 keeps 95% of profiles,
strict 1 keeps 86%) (c) real-time (R) fallback for live use (adjusted absent on R; 0.4% of 2015, most of recent months) (d) N2 depth-slice n drops at 750/900/1000 m (coarse vertical sampling).
**Housekeeping:** all of the above is COMMITTED on the Rossby branch (b5a1c92 pilot docs/hints, 3448186 rules/logs; not pushed, no PR). Untracked on purpose: `.claude/skills/` extras and the `.local.md` pilot plan. Exploration scripts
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
## 2026-09-19 — [MERGED 2026-09-20 into the Rossby-radius item above: steps 1-3] MLD, N2 and their seasonality from Argo T/S/P  (NOT STARTED)

**PLAN (look this up first): `.claude/plans/mld-n2-seasonality-plan.md`** (DRAFT, not approved; needs brainstorm M0 + user approval).
**Scope (user, updated 2026-09-19):** MLD, N^2 (stratification) and the SEASONALITY of both; time-series-analysis practice on them;
cross-shore SST gradient. "Heating trends" REMOVED from this item: that is OHC, covered by the spatial-window GP / Gibbs work.
**Decisions so far:** compute BOTH density-threshold and temperature-threshold MLD, prioritize density. SST: Argo-first (shallowest
Argo level), optionally combine/compare with OISST later. Data: NEW profile-level T, S, pressure product from the raw Argo zarr
(CORRECTED 2026-09-20: source is Ifremer ERDDAP `ArgoFloats`, NOT the zarr; request `_adjusted` + `_qc` + `data_mode`; local pull, see rossby plan) so potential density (`gsw.sigma0`) and N^2 can be computed;
`gsw` already installed and used for OHC. Existing parquets only have binned `ohc_per_m`, so they cannot give MLD.
**First actions when resumed:** M0 brainstorm (open decisions listed in the plan file), M1 read-only sizing of the profile-level table,
then tests-first. Any S3 write / Coiled run needs explicit approval (cost). Log to recentactions after EACH step.

---



## 2026-09-17 — [#2] `d_transition_km` (d_0) is not a reliably identified parameter — do not report per-layer d_0 medians as a physical claim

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

**Config/script changes this session held uncommitted pending this review:**
`configs/californiav3/californiav3_d500_1000_gibbs_timelsfix.yaml` (bound widened 700→1500km,
grounded in domain's actual max dist_to_coast of 1404.8km) and `vertical_delta_analysis.py`
(background folder pointer + new `analyze_d0_distribution()` diagnostic).

---

## 2026-09-18 — [#3] Loose ends from the 2010-2020 d_0 session (small, forward-looking)

1. **Uncommitted work, nothing committed this session:** on branch `fix/restore-antigravity-hln-vertical-delta` —
   modified `02_ae_cloud_run.py`, `05_ae_update_tomatern0.5.py`, `ebus_core/runner.py`,
   `ebus_core/argoebus_gp_physics.py`, `test_mlops_foundation.py`, plus older held changes
   (`configs/californiav3/californiav3_d500_1000_gibbs_timelsfix.yaml`, `vertical_delta_analysis.py`); new untracked:
   `d0_lml_sweep.py`, `d0_distribution_multiyear.py`, 30 `californiav3_<YYYYMMDD>_<YYYYMMDD>_..._ingest.yaml`,
   33 `californiav3_<year>_<layer>_gibbs_lml.yaml`, `CONTEXT.md`. Decide commit grouping (date-plumbing fix + tests
   and `lml` recording are independent of the study scripts/configs) and whether new branches are wanted (hard stop:
   needs explicit permission).
2. **Ingest manifests have no S3 info:** `run_ingestion_pipeline` (`02_ae_cloud_run.py`) returns `{}`, so
   `run_ingestion` records `s3_path: null` and no etag/size (pre-existing). Offered to fix; user has not answered.
3. **Coiled/Dask ingest flakiness:** 5 of 29 first-pass ingests died with `unpack requires a buffer of N bytes`
   (N varied: 105712, 416, 50592, 448). Retrying fixed 4; one (d500_1000 2014) failed twice and left a partial write
   before succeeding when run alone. Root cause not investigated (suspect worker comms/memory with many parallel clusters).
4. **Signature-drift test** (see [ACTIVE #-2] status): still missing.

---

## 2026-08-30 — [ACTIVE #-2] Add test coverage for the physics/GPR engine (MOSTLY DONE — see status)

**Status 2026-09-18 (verified by grep/git this session; user caught this item was stale):** suites 1-5 below
already exist — (1) GibbsKernel: 13 `test_gibbs_kernel_*` tests, `ArgoEBUSCloud/test_mlops_foundation.py:1381-1563`;
(2) thermodynamics: `ArgoEBUSCloud/test_thermodynamics.py` (16 tests; commit 9a40339 "close remaining engine
test-coverage gaps"); (3) config->dispatch contract: e.g. `test_run_analysis_dispatch_kwargs_full_unconditional_set`;
(4) ERDDAP URL: `test_erddap_url_uses_correct_host_and_encoding`; (5) repo layout:
`test_get_project_paths_root_is_repo_root_not_cloud_dir`. **Still open (nothing found by grep):** (6) signature-drift
test, and the "wire or replace `test_pipeline.py`" note. Suites 1-5 text left below until user confirms it can move to
recent actions (todo is forward-looking only). Full suite this session: `test_mlops_foundation.py` +
`test_thermodynamics.py` = 96 passed (run from repo root).

**Priority (original, 2026-08-30):** Highest. Do before further kernel tuning or any external-facing claim.
The whole GPR + thermodynamics core has zero unit coverage — only the MLOps wrapper
(`test_mlops_foundation.py`, ~66 tests) is tested. `test_pipeline.py` is a live-network
Dask smoke script, not pytest, and is not wired to CI.

**Why now:** history review (session 2026-08-30) found every serious silent bug landed in
the untested engine. The `GibbsKernel` `time_ls` units bug (056c34f) corrupted a published
LinkedIn/interview claim (44d→54d→58d depth trend, since retracted). `lat_ls_bounds`/
`lon_ls_bounds` were silently ignored for weeks (be013be, Gap 1) — engine used a hardcoded
default. Neither had a test.

**Priority order for new suites:**
1. **`GibbsKernel` unit tests** (`argoebus_gp_physics.py`). Pure function, trivial to test.
   - `k(Δt = half-window)` == `exp(-half_window_days / time_ls)` — the exact units bug (fix
     added `test_gibbs_kernel_time_ls_converts_normalized_dt_to_days`; extend it).
   - Gibbs vs Matérn path parity: near-equal `K` when lengthscales set equal; `np.isfinite(K).all()`.
   - `get_params` / `clone_with_theta` round-trip preserves every constructor arg (incl. `window_size_days`).
   - PSD check: `K` symmetric, eigenvalues ≥ -1e-8 on a small random `X`.
2. **`argoebus_thermodynamics.py` golden values.** Highest blast radius, currently unguarded.
   - Hand-computed T/S/P profile → known OHC in J/m² (assert to tolerance).
   - Unit check (`units == 'J/m^2'`), monotonicity (warmer water → more OHC).
   - Depth clipping: `depth_min`/`depth_max` actually respected (the "CRITICAL: Respecting
     chosen depth" comments in Script 02 mark the anxiety).
3. **config → dispatch contract tests** (`runner.py`). "Is every config field actually
   threaded to the engine?" — the Gap 1 class of bug. Bounds present → correct kwarg;
   null bounds → key absent (be013be already added a version of this — generalise it).
4. **ERDDAP URL-builder unit test** (`02_ae_cloud_run.py`). Offline, no network.
   - Assert `>`/`<` encoded as `%3E`/`%3C` (fsspec treats bare ones as glob).
   - Assert host is `erddap.ifremer.fr` (www→erddap redirect not followed with comparison ops).
5. **Repo-layout test.** Resolved output dir `== repo_root/AEResults` (lesson #2, commit 74d20c2
   — silent writes into `ArgoEBUSCloud/AEResults/`).
6. **Signature-drift test.** Each pipeline entry fn matches `(region, lat_step, lon_step,
   time_step, depth_range)` (lesson #3).

**Also:** wire `test_pipeline.py` (or a trimmed offline version) into the same pytest run,
or delete it and replace with a mocked-ERDDAP integration test.

Last updated: 2026-08-30

---

## 2026-07-17 — [ACTIVE #0] Resume LinkedIn post on Gibbs kernel results

**Status:** Paused mid-session 19, pending the time_ls investigation (now resolved, see #1 below).

Post drafted (RMSRE + Z-std calibration charts built, real-fitted-kernel field/uncertainty
illustration built — see session 19 recentactions for file paths, all in scratchpad, not yet
moved into the repo). Core claims (RMSRE down 18–27%, calibration spread ~10x tighter) are
still valid post-fix. Drop the time-persistence angle entirely — do not resurrect the
"44d→54d→58d, increasing with depth" framing (see #1 below, session 19 lesson #6).

Next step: decide whether to keep the post as RMSRE + calibration only (2 charts + field
illustration), or fold in a short "found and fixed a units bug mid-illustration" angle as
its own point of engineering credibility. Re-generate any charts/images since prior session's
scratchpad files are ephemeral (session-scoped tmp dir, will not persist).

Last updated: 2026-07-17 (session 19)

---

## 2026-07-17 — [ACTIVE #1] Brief Gemini on Gibbs 3-layer results (time_ls claim CORRECTED session 19)

**Priority:** Do this first next session before any further tuning.

Gemini needs to see the full Gibbs vs Matérn comparison and weigh in on:
1. **Z-score calibration improvement**: Gibbs collapses std_Z to mean~0.98, std~0.07–0.10 across all layers.
   Matérn had mean 1.13–1.72, std up to 2.63, max 11.35 (Background Blob windows). Unaffected by
   session 19's fix — reconfirmed post-fix (see recentactions 2026-07-17).
2. **RMSRE gains**: Skin 4.25%→3.49%, Source 3.05%→2.54%, Background 2.50%→1.84%. Unaffected by
   session 19's fix — reconfirmed post-fix (3.71% / 2.63% / 2.03%, same ballpark).
3. **SUPERSEDED — do NOT brief Gemini on this as stated**: "Time persistence now learnable... Skin
   44d, Source 54d, Background 58d — increasing with depth" was based on a units bug in `GibbsKernel`
   (dt normalized vs time_ls in days — see lesson #6 in `AE_claude_lessons.md`). Fixed in session 19.
   Post-fix, `time_ls` pegs at whatever bound is given (tested to 200d) for the large majority of
   windows in all 3 layers — it is **not currently resolvable** with a 45-day rolling window. If
   briefing Gemini on temporal persistence, report it as "≥200d, unresolvable at this window width"
   for all three layers, not a graded depth trend. Open question for Gemini: is widening
   `window_size_days` itself (a bigger methodological change, deferred in session 19) worth pursuing
   to actually resolve this, or is "unresolvable at 45d" itself a usable/interesting finding?
4. **Remaining convergence warnings** (bounds still being hit):
   - `d_transition_bounds_km` upper bound 700km saturating on some windows → widen to 1000–1500km?
   - `anisotropy_lat_lon_ratio` lower bound 1.0 hit on ~40% of Source windows → allow down to 0.5?
5. **Science verdict**: Is Gibbs ready to be called the canonical kernel? Or more tuning first?

Audit CSVs (original, pre-fix): `AEResults/aelogs/californiav3_..._d{layer}_3dgibbs_w45/audit_*.csv`.
Audit CSVs (post-fix, session 19): `AEResults/aelogs/californiav3_..._d{layer}_3dgibbs_w45_timelsfix/audit_*.csv`.

Last updated: 2026-07-17 (session 19)

---

## 2026-05-26 — [ACTIVE #2] Update github.io portfolio with Gibbs results

After Gemini sign-off, update `docs/index.html`:
- Replace Matérn baseline metrics with Gibbs numbers in the Results section
- Add 3-layer Gibbs vs Matérn comparison table (RMSRE + Z-score)
- Add new kriging heat map snapshots (Gibbs versions) if visually cleaner
- Update "What's Next" Gibbs v2 card to reflect implementation complete

Last updated: 2026-05-26 (session 17)

---

## 2026-05-26 — [DONE] Presentation Slides

**Status:** COMPLETE (done before session 17).

Last updated: 2026-05-26 (session 17)

---

## 2026-05-26 — [DONE] Gibbs Post-Implementation: Validate, Scale, Tune

**Status:** COMPLETE (session 17, 2026-05-26).
- Temporal persistence plot fix: `scale_time_bin` was NaN on gibbs path → now stores `time_ls_days`
- `--force-overwrite` bug fixed in `runner.py` (verdict unbound, collision raised before delete)
- `time_ls_bounds_days` widened 45→90d in all 3 gibbs configs
- Skin + Background gibbs configs created and run
- Full 3-layer comparison: Gibbs beats Matérn on RMSRE and Z-calibration across all layers

Last updated: 2026-05-26 (session 17)

---

## 2026-05-04 — [DONE] RG-Gibbs Kernel Implementation

**Status:** COMPLETE. All 9 tasks done (session 16, 2026-05-26).
- `GibbsKernel` in `argoebus_gp_physics.py`: sigmoid l(x), learnable `[d_0, k, time_ls, anisotropy_ratio]`
- 12 new TDD tests (60 total, 5 pre-existing CLI failures unchanged)
- `configs/californiav3/californiav3_d150_400_gibbs.yaml` + smoke run: 32/34 pass, RMSRE 2.54%
- Kriging NaN bug fixed (effective scale at median dist_to_coast stored in `scale_lat_bin/lon_bin`)
- anisotropy_ratio made learnable (bounds 1.0–4.0); `_gibbs_optimizer` uses scipy L-BFGS-B + jac='2-point'

Last updated: 2026-05-26 (session 16)

---

## 2026-05-03 — [DONE] californiav3 Matérn Baseline Run (Path A)

**Context:** Float census done (09c, committed). californiav3 bounds confirmed in `ae_utils.py`
(Lat [30,48], Lon [-135,-115]).

**Steps:**
1. [x] Write 3 analysis YAMLs + 3 ingestion YAMLs in `configs/californiav3/` — all validate clean.
2. [x] Run ingestion — all 3 parquets on S3, registered in run_registry.jsonl.
3. [x] Run GPR — all 3 layers complete (session 11, 2026-05-03).
       YAML fix applied: `time_ls_bounds_days: [15.0, 45.0]` in all 3 analysis configs.
4. [x] Review results:
       Skin  0-100m:   median RMSRE 4.25%, max 6.45%, 27/35 pass. Z chronic 0.5-0.9 + spikes 5.77, 4.35.
       Source 150-400m: median RMSRE 3.05%, max 5.38%, 32/35 pass. Z chronic 0.5-0.9 + spikes 5.14, 4.94 (Aug-Sep).
       Background 500-1000m: median RMSRE 2.50%, max 3.92%, 35/35 pass. Z chronic low + extreme spikes 11.35, 9.28, 9.11 (Blob onset).
       Domain fix validated: Source improved from 8.13% (californiav2) → 3.05%.
       Cross-layer Z pattern: stationary Matérn cannot adapt near shelf-break — dist_to_coast Gibbs motivated.
5. [x] Share results with Gemini for science verdict — DONE 2026-05-04. Verdict: Gibbs green-lit
       with dist_to_coast as l(x) coordinate. Background Z-spikes confirmed as Pacific Blob.
       See `argo_gemini_actions/AE_gemini_recentactions.md` 2026-05-04 entry.

**Pipeline fixes landed in session 10 (54 tests still passing):**
- `02_ae_cloud_run.py`: `run_ingestion_pipeline()` wrapper (absorbs runner extras)
- `02_ae_cloud_run.py`: ERDDAP URL — encode `>/%3E`, `</%3C`; point to `erddap.ifremer.fr`
- `02_ae_cloud_run.py`: try/finally cluster cleanup wraps all post-cluster code
- `02_ae_cloud_run.py`: `client.run(_warm_cartopy_cache)` pre-warms coastline on workers
- `05_ae_update_tomatern0.5.py`: `**_` absorbs unknown runner kwargs (mode, kernel_type, etc.)

Last updated: 2026-05-04 (session 12)

---

## 2026-05-02 — [DONE] MLOps Foundation + All Gemini Audit Gaps — COMPLETE

**Status:** COMPLETE. main has 54 tests. All 5 Gemini audit gaps fixed and merged.

- PR #1 (`feat/mlops-phase2`): Phases 1–5 + Gap 1 fix — merged 2026-05-02
- PR #2 (`fix/mlops-audit-gaps-2-5`): Gaps 2–5 — merged 2026-05-02
- Plan: `docs/superpowers/plans/2026-05-02-mlops-audit-gaps-2-5.md`

Last updated: 2026-05-02 (session 9)

---

## 2026-04-26 — [HISTORICAL] MLOps Foundation: Phase 1+ resume (superseded by session-3 entry above)

---

## 2026-04-25 — [SUPERSEDED 2026-04-26] Execute MLOps Foundation Plan

**Status:** Spec + plan written, committed (commit `d119377`). Implementation NOT started.
Brainstorm phase from 2026-04-24 entry below is COMPLETE and superseded by this entry.

**Spec:** `docs/superpowers/specs/2026-04-25-mlops-foundation-design.md`
**Plan:** `docs/superpowers/plans/2026-04-25-mlops-foundation.md`

**What this delivers:** A-tier of the MLOps showcase — config-driven runs (YAML per
region/layer/experiment) + reproducibility manifests (config hash, git SHA, conda env,
S3 lineage) + thin `aebus` CLI. Additive layer atop existing scripts; no refactor.
B-tier (MLflow/W&B) and C-tier (pip pkg + Docker + dashboard) deferred to future specs.

**How to resume next session:**
1. Read the plan top-to-bottom before touching anything.
2. Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` skill.
3. Per project CLAUDE.md hard stop: do NOT start implementation until Avik approves the plan in the new session.

**Phase order (16 tasks total, ~6-7 days solo):**
- Phase 0: install pydantic + pytest into `ebus-cloud-env`, update env spec files (1 task)
- Phase 1: config_schema.py + manifest.py (8 tasks: schema, validators, YAML loader, hash, git/env capture, manifest IO, collision detector, registry)
- Phase 2: runner.py wrappers around existing GPR + ingestion fns (5 tasks)
- Phase 3: aebus CLI — validate / analyze / ingest / list / show (3 tasks)
- Phase 4: backfill `configs/` from existing AEResults/aelogs/ (2 tasks)
- Phase 5: docs (README + CLAUDE.md + ae_file_structure.txt + recentactions) (3 tasks)

**Open dependency for Task 2.5:** verify `02_ae_cloud_run.py` exposes a top-level
`run_ingestion_pipeline(**kwargs)` callable. If not, surgical extract from `__main__`
required as a separate commit before runner can dispatch.

**Pending Gemini review:** spec entry at top of `argo_gemini_actions/AE_gemini_todo.md`
asks Gemini to flag any science / reproducibility gaps before implementation begins.
Worth checking Gemini's response before starting Phase 1.

**Hard stop reminder (project CLAUDE.md):** even within an approved plan, every
sub-step must be announced verbosely before execution. Per-task TDD discipline
(write failing test → run → implement → run → commit) is non-negotiable.

Last updated: 2026-04-25

---

## 2026-04-24 — [SUPERSEDED 2026-04-25] Engineering & MLOps Showcase Brainstorm

**Status: COMPLETE.** Brainstorm session 2026-04-25 produced spec + plan
above. This entry retained for historical context only.

Original goal: project must double as MLOps demo. Brainstorm scoped sequenced
practitioner-first → hiring-target showcase, identified region scaling +
reproducibility as top pains, decomposed into A/B/C tiers (A = this spec,
B = MLflow/W&B next, C = pkg + Docker + dashboard long-term).

Last updated: 2026-04-25

---

## 2026-04-11 — [NEW DIRECTIVE] The RG-Gibbs Non-Stationary Model (Approved)

**Draft spec:** `docs/superpowers/specs/2026-04-11-rg-gibbs-nonstationary-gpr-design.md`

### Decisions locked
- [x] Stay in sklearn — custom `GibbsKernel` subclass, no GPflow/TF
- [x] Approach B — new `validate_moving_window_nonstationary()`, existing function untouched
- [x] RG climatology → S3 Zarr via `00_ae_rg_climatology_ingest.py`
- [x] New cloud ingestion run with `californiav3`, depths `d0_100` / `d100_500` / `d500_1500`
- [x] `get_vertical_layers()` → Response [0,100], Source [100,500], Background [500,1500]
- [x] Interactive focus slider scoped separately (see LinkedIn demo task below)

### [BLOCKED] Open question — GibbsKernel: l(x) functional form
Brainstorming paused here. Avik reviewing GP oceanography literature.
Gemini science input also requested (see AE_gemini_todo.md).

**The issue:** Any fixed functional form (sigmoid, linear ramp, dist_to_coast profile) 
prescribes where and how the lengthscale transitions — which contradicts the Gibbs 
motivation. Candidate approaches:
1. Data-density-driven l(x): l = l_max − (l_max−l_min) × normalized_float_density(x)
2. Fully learnable parametric: expose l_min, l_max, rate α to sklearn optimizer
3. Literature-guided: adopt established GP oceanography practice

**Resume point:** Section 3 of brainstorm — GibbsKernel class design.
Run `/brainstorm` and reference `docs/superpowers/specs/2026-04-11-rg-gibbs-nonstationary-gpr-design.md`.

### Remaining implementation tasks (do NOT start until l(x) resolved)
- [ ] **`00_ae_rg_climatology_ingest.py`** — Copernicus fetch → S3 Zarr
- [ ] **Cloud ingestion run** — californiav3 + new layer bounds
- [ ] **`GibbsKernel` class** — in `argoebus_gp_physics.py`
- [ ] **`load_rg_mean()` helper** — S3 Zarr read + interpolation
- [ ] **`validate_moving_window_nonstationary()`** — full Gibbs + RG mean GPR engine
- [ ] **`get_vertical_layers()` update** — ae_utils.py

### LinkedIn Demo (scope separately, after GPR is validated)
- [ ] **Interactive Focus Slider** — browser demo showing Gibbs kernel resolution vs.
  standard global smoothing. Publish to LinkedIn once RG-Gibbs model is validated.

Last updated: 2026-04-11

---


## Priority 3: Analysis and Comparison

- [ ] **Seasonal Anisotropy Report**
  - From the Skin Layer audit, compare Jan vs. Aug Anisotropy Ratios
  - Already partially done: confirmed ratio ~0.36 Jan, ~0.49 Aug from 2015 logs
  - Formalize this into a plot showing ratio vs. month for a full year

- [ ] **Longer-term Vertical Sandwich Analysis** — extend `vertical_delta_analysis.py`
  (currently single-year californiav3 2015) to a multi-year time series, Source vs.
  Background. Scope (year range, whether new multi-year ingestion runs are needed) not
  yet decided — pending its own approved plan. **Blocks SST cross-validation below** (user
  decision 2026-09-16: do this first).

- [ ] **SST Cross-Validation: Argo Surface vs. Satellite SST** — **deferred until the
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


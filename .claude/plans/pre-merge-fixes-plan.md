# Plan: fixes before `layer_trends_prior_mean` merges to main [4e81fa6]

**Status:** APPROVED by the user 2026-12-25 with D1, D2, D4 as recommended, and executed. D3 still open. From the fresh review of 2026-12-25 (todo [c55b151] item 2).

## A. Code
**Cause.** `plot_kriging_snapshot` (`ebus_core/argoebus_gp_physics.py:1806`) now draws the real fitted Matern or Gibbs map. The version it
replaced drew a stand-in RBF map. Scripts 03, 04 and 06 still call it the old way with 2D RBF results, which it cannot draw.

1. **Tests first** in `ArgoEBUSCloud/test_mlops_foundation.py`, offline, with the fit, S3 read and plotting replaced by stubs:
   - script 05 with `kernel_type="rbf"` writes its audit CSV and does not raise;
   - script 05 with Matern writes the audit CSV before the first snapshot (a snapshot that raises must not lose it);
   - scripts 03 and 04 contain no call to `plot_kriging_snapshot` (parsed with `ast`);
   - script 06 stops with a message naming script 05.
2. **`05_ae_update_tomatern0.5.py`:** move the block "SAVE NUMERICAL DATA" above the snapshot loop. For `rbf`, skip the snapshots and print why.
3. **`03_ae_inspect_data.py`, `04_ae_testmatern_and_3dwindow.py`:** remove the snapshot step and its unused imports. Audit CSVs, pickles and physics plots stay.
4. **`06_ae_plot_august2015.py`:** its only output is the stand-in map. Make it exit at the top with "retired: use the snapshots script 05 draws". File kept.
5. Verify: full suite, ruff, `aebus_cli.py validate` on the one committed `rbf` config. No S3 run.

Not proposed: bringing the old RBF map back. Its images were deleted in November because they were not the model's maps.

## B. Public page, `docs/index.html`
6. **Line 277 card** ("Anisotropy ratio >1.0, meridional dominance"): remove the card. The Matern quoted beside it has a Source median of 0.88, above 1 in 47% of windows.
7. **Section "Vertical Anisotropy Fingerprint" (:363 onward)** and the pipeline line at :161 make the same claim. Remove the section and reword :161 to
   "Ratio of north-south to east-west length scale per window".
8. **Scores (:256-271, :412):** add one sentence: "Scores use individual 2015 profiles and a time scale of up to 1000 days; the standard pipeline runs use
   gridded bins and a 45-day limit and have not been scored on held-out floats."
9. Error bars: "about 20% too narrow" stays; the audit found 1.17-1.29 pooled. No change.

## C. Small text fixes
10. `profile_ohc.py:13-14, :111`: say it uses in-situ temperature while the binned pipeline uses conservative temperature. Comment only.
11. `2026-11-15_kernel_redo_results.md`: Holm correction is over 27 rows per hold-out scheme, not 81. Mark the block-scheme claims as resting on folds that share floats, with a link to the audit results.
12. README: the test count.

## Decisions for the user
- **D1. Scripts 03 / 04 / 06:** as above (recommended), or keep a legacy copy of the old map function so they run as before.
- **D2. Anisotropy section:** remove (recommended), or keep it with a note that the result depends on the kernel.
- **D3. Named advice** (four people): already public on this branch. (a) Leave; (b) reword to "a colleague" in current files, while the
  old text stays in git history; (c) rewrite history, which needs a force-push and your separate OK.
- **D4. Merge route:** pull request (recommended, CI runs on it) or direct merge.

## Not in scope
Lifting the 45-day cap in the configs, the `ohc_per_m` low bias, duplicate bins, the new data branch. No deletes, no new branch.

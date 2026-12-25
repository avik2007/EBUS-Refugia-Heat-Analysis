# Plan: three measurements for the evaluation audit [7d2b94e]

**Status:** APPROVED by the user 2026-12-25 and executed the same day. Results: `argo_claude_actions/2026-12-25_evaluation_audit_results.md`. Feeds the user's own audit [e98c09c]; it does not replace it.

## Why
The 2015 kernel scores decide which model maps every later year. Three parts of the scoring are unmeasured:
1. Block folds hold out 300 km squares, not floats. A float that crosses a square's edge can sit in training and test at once (`kernel_evaluation.py:227`).
2. The error-bar multipliers 1.27 / 1.29 / 1.17 (Skin / Source / Background) came from a scratch script that was not kept. Coverage after scaling was never computed.
3. The 20-start optimizer check ran on Gibbs and Rossby only, in 6 of 34 windows. **Matern, the kernel we use for maps, was never checked.**

Found while planning (read-only, `AEResults/aelogs/kernel_redo_2015/`):
- Matern noise sits on its lower bound (1e-5) in 17 of 34 Source windows and 8 of 34 Background windows. Skin: 0. Its error bars then come almost only from distance to data.
- Matern time scale sits on its 1000 d cap in 12 of 34 Background and 3 of 34 Skin windows.
- The old cross-check of the multipliers split odd from even windows. Windows are 45 d long and start every 10 d, so odd and even windows share casts. That check was not independent.

## Files
- NEW `ArgoEBUSCloud/13_ae_evaluation_audit.py`: driver. Stages `blocks`, `sigma`, `starts`. Functions take the common `(region, lat_step, lon_step, time_step, depth_range)` signature. It imports `load_layer`, `layer_windows`, `load_gibbs_cfg` from script 11 through `importlib`, because that file name starts with a digit.
- EDIT `ArgoEBUSCloud/ebus_core/kernel_evaluation.py`: three small functions added, nothing existing changed:
  - `shared_float_fraction(floats, train_idx, test_idx) -> float`: share of held-out casts whose float also has casts in training.
  - `drop_test_floats(floats, train_idx, test_idx) -> np.ndarray`: training casts left after removing every float that appears in the test block.
  - `predict_fold(...) -> pd.DataFrame`: same fit as `fit_and_score_fold`, but returns truth, mean and std per held-out cast.
- NEW `ArgoEBUSCloud/test_evaluation_audit.py`: tests, written first.
- OUTPUT `AEResults/aelogs/evaluation_audit_2015/` (new folder; the kernel redo folder is only read).
- NEW `argo_claude_actions/<run date>_evaluation_audit_results.md`.

All new code gets full docstrings with units, inline comments and type hints.

## Steps
**1. Tests first (must fail before the code exists).**
- `shared_float_fraction`: 0 for whole-float folds; exact value on a hand-made case with one crossing float.
- `drop_test_floats`: no test float left in training; no other cast removed.
- `predict_fold`: sums rebuilt from its rows equal `fit_and_score_fold` to 1e-9 on synthetic data.
- Multiplier: draws with a known error-bar underestimate of 1.3 give back 1.3 within sampling error.

**2. Block folds (`blocks`).** For 34 windows x 3 layers, same folds as the redo:
- share of held-out casts with a float on both sides;
- Matern refitted twice per fold: as in the redo, and with the test floats removed from training. Report RMSE, skill and Std-Z for both.
- Caveat: removing floats also removes data, so a worse score mixes less leakage with fewer casts. A control removes the same number of random other training casts.

**3. Error-bar multiplier (`sigma`).** Whole-float hold-out, Matern, per-cast predictions saved:
- must reproduce 1.272 / 1.287 / 1.166 within 0.01, else stop and report;
- 68% and 95% coverage before and after scaling;
- independent cross-check: multiplier from windows ending before mid-year applied to windows starting after it, and the reverse, with overlapping windows dropped. Also a split by float;
- the same numbers split by noise on its bound or not, to see whether those Source windows drive the 1.29.

**4. Optimizer starts (`starts`).** 20 starts, all 34 windows, 3 layers, Matern and Gibbs:
- how far the redo's fit falls below the best likelihood found (nats);
- how far length scales (km), time scale (days) and noise move between them.
- If any Matern window gains more than 1 nat, rescore that window's whole-float folds from the better start and report the change. No silent replacement of old results.

**5. Verify and log.** Full test suite, ruff, results file, todo and recentactions after each step.

## Cost
Local only, $0: no S3, no Coiled. About 10 minutes of compute on 16 cores, projected from the redo's own fit times (Matern about 1.3 s per fold, Gibbs about 6 s, 4 starts each, about 1,170 whole-float folds per layer).

## Success criteria
- New tests go red then green; the existing suite stays green; ruff clean.
- Every window and layer has a row; failed fits are counted, not dropped.
- The old multipliers are reproduced, or the mismatch is explained.
- Results state plainly whether each of the three points changes "Matern for maps".

## Not in scope
Years beyond 2015, new kernels, changing bounds or defaults, editing old result files.

## Decisions for the user
1. Include Gibbs in step 4? Recommended yes: it is most of that step's compute but only minutes, and the multi-year comparison [6b2f0d1] needs it.
2. Edit `kernel_evaluation.py` (recommended: testable, reusable for other years) or keep everything in the new script.

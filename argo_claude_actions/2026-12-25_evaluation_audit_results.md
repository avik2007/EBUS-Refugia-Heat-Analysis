# Evaluation audit: three measurements on the 2015 kernel redo [7d2b94e]

**Date:** 2026-12-25. **Plan:** `.claude/plans/evaluation-audit-measurements-plan.md` (approved 2026-12-25).
**Code:** `ArgoEBUSCloud/13_ae_evaluation_audit.py`. **Data:** `AEResults/aelogs/evaluation_audit_2015/` (local only).
**Scope:** Matern, californiav3, 2015, 34 windows x 3 layers. This feeds the user's audit [e98c09c]; it does not close it.

## Short version
1. **The whole-float scores stand.** Repeated to 3e-8. The case for Matern over Gibbs rests on these.
2. **The 300 km block scores were too good.** About a third of held-out casts had their own float in training.
3. **The error-bar multipliers are repeated but not stable.** Treat them as rough, not as three-digit numbers.
4. **Matern's optimizer is fine.** All 102 windows reach the same best fit from 20 starts. Gibbs does not.

## 1. Block folds share floats
| | Skin | Source | Background |
|---|---|---|---|
| Held-out casts whose float is also in training | 33% | 33% | 32% |
| Median error (RMSE, J/m^3), redo folds | 4.13e6 | 1.70e6 | 5.52e5 |
| Same folds, shared floats removed | 5.21e6 (+26%) | 1.94e6 (+14%) | 6.61e5 (+20%) |
| Windows where the error grows | 34 of 34 | 31 of 34 | 32 of 34 |

The table uses the November folds. The driver's own folds (newer scikit-learn, below) give +35% / +18% / +12%, and there
removing the same number of unrelated casts raises the median error by only about 1%. So the loss comes from the floats, not from having less data.

**Version trap found on the way:** scikit-learn changed how it orders equal-sized groups (1.7.2 to 1.9.1), so the uv env deals
the same squares into different folds. Folds rebuilt in the old conda env repeat all 510 stored scores to 3e-6.

**Consequence:** any claim that rests on block scores alone needs a rerun with whole floats kept together. In the redo report that
includes "under 300 km blocks in Source, Gibbs is better in 30 of 34" (section 5). Gibbs and the other kernels were NOT rescored here.

## 2. Error-bar multipliers
| | Skin | Source | Background |
|---|---|---|---|
| Multiplier, all casts | 1.271 | 1.287 | 1.166 |
| November value | 1.272 | 1.287 | 1.166 |
| Range over the four cross-checks | 1.16-1.36 | 1.21-1.29 | 1.04-1.25 |
| 68% interval holds, before / after | 62 / 71% | 65 / 75% | 64 / 71% |
| 95% interval holds, before / after | 87 / 94% | 89 / 94% | 91 / 94% |

- Cross-checks: early against late windows (no shared days), and one random half of the floats against the other.
- When a multiplier from one half is applied to the other, Std-Z lands at 0.86-1.17 (Skin), 0.98-1.02 (Source), 0.83-1.20 (Background).
  November's 0.96-1.04 came from odd against even windows, which share most of their casts.
- Five of 52 floats supply 43% / 42% / 27% of the squared z-values with 17-19% of the casts. A few floats set the multiplier.
- After scaling, the 68% interval is a little too wide and the 95% a little too narrow: the errors have heavier tails than a Gaussian.
- **Claude's guess in the plan was wrong.** Noise sitting on its lower bound does not cause the narrow error bars in Source: those folds
  need 1.14, the others 1.40.

## 3. Optimizer starts (20 per window)
- **Matern:** 0 of 102 windows improve; the median window reaches the best fit from 20 of 20 starts. No rescoring was needed.
- **Gibbs:** 2 Skin and 5 Source windows improve by more than 1 nat (up to 19.8), and the coast-switch distance moves by up to about 1,000 km when they do.
  In 2 Skin and 3 Source windows even 20 starts end more than 1 nat BELOW the November fit. Background is stable.
- For the multi-year comparison [6b2f0d1]: Gibbs needs more than 20 starts, or a better optimizer.

## What this changes
- "Matern for maps": unchanged. It rests on whole-float scores.
- Future years: always report whole-float scores; keep floats together in block folds; refit the multiplier per year and quote its range.

## Limits
One year. Windows overlap, so pooled counts are not independent casts. Early/late halves still share some floats. The random float split was drawn once.

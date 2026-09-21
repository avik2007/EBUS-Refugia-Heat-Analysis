# Session Context (2026-09-20, paused after turn 18)

## Current Task
Rossby-radius (R_d = c1/f) kernel to replace the Gibbs distance-to-coast lengthscale. Branch `feat/rossby_deform_radius_gp` (old pilot branch deleted,
its 11 commits are here). Live plan: `.claude/plans/rossby-radius-kernel-plan.md`. Brainstorm/spec stage, NO repo code approved yet.

## Key Decisions
- Option 4 and coastal strips scrapped. Data source is Ifremer ERDDAP (not the zarr); use `_adjusted` values + QC; local pulls, no Coiled.
- HARD RULING: LOFO + k-fold both mandatory for validating the Rossby kernel (existing CV is random binned cells, likely optimistic).
- All new/changed code needs verbose docstrings, comments AND type hints (CLAUDE.md + lesson #9); done-check before reporting.

## Next Steps
- (1) Compare 2015 MLD to a published climatology (de Boyer Montegut 2004 or Holte et al. 2017), (2) fit tanh to sigma0, (3) split MLD by region.
- 2015 results: 2,170 QC profiles; MLD medians 30-43 dbar by definition; pycnocline 28-80 dbar. Figures in `AEResults/aeplots/rossby_profiles_2015/`.
- All work committed on the branch (b5a1c92, 3448186), not pushed, no PR. Push/PR only when the user asks.

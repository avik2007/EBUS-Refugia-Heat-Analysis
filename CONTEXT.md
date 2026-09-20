# Session Context (2026-09-19)

## Current Task
Spatial moving-window GP pilot on branch `feat/spatial-window-gp` (git cleanup DONE; PR #10 merged, main b6bdb33).

## Key Decisions
- d_0 must become physical (coast vs gyre / undercurrent vs CCS); copying Kuusela & Stein 2018. Gaussian noise only.
- Pool 11 years (2010-2020) as replicates; boxes +-1.5 deg/90 d and +-2.0 deg/45 d (one year is far too thin).
- No RG mean in our pipeline (StandardScaler only). AWS/Coiled test + 32 LML sweeps deferred.

## Next Steps
- Plan: `.claude/plans/we-need-to-look-mutable-rabbit.md`; S1 done, next S2 (tests first). Log after every step.
- Small open items listed at top of `argo_claude_actions/AE_claude_todo.md`.

Details: `argo_claude_actions/AE_claude_recentactions.md` (2026-09-19).

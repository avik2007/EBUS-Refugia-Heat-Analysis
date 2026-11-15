# Session Context (2026-11-15)

## Current Task
Kernel redo [d91c4e7] finished: Matern vs Gibbs vs Rossby scored on unseen floats, 2015. Results await the user.

## Key Decisions
- Matern beats Gibbs and Rossby on unseen floats in all 3 layers; old Gibbs win came from Matern's 45 d time cap.
- Rossby-radius kernel failed its pass condition (provisional, c1 solver unreviewed).
- Nothing committed; stale Gibbs claims in the 2026-11-14 results file and `docs/index.html` not edited.

## Next Steps
- Show `argo_claude_actions/2026-11-15_kernel_redo_results.md`; user picks the kernel (todo [16104f9]).
- Ask user about the 2001-2025 Rossby record launch [e7a40b2].
- Older top items still open: snapshot fix review [3b7f1d2], show 2026-11-14 results [5c2e9b7].

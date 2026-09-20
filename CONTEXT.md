# Session Context (2026-09-19, paused for fresh session)

## Current Task
Spatial moving-window GP pilot on branch `feat/spatial-window-gp` (9 commits ahead of main, NOT pushed, no PR yet).
Built + tested: `select_box_window`, `fit_shared_local_gp`, `local_box_cv`, `analyze_local_window_gp`, `run_local_window_pilot.py`.

## Key Decisions
- Kuusela & Stein style, Gaussian noise, years 2010-2020 pooled as replicates, Source d150_400, no RG mean.
- Square boxes lose 83-88% of coastal boxes (only 12-17% usable) -> coast-vs-offshore reading NOT established.
- User rejected coastal strips (fixed regimes). Recommended option 4: cross-shore sliding window, theta(d0), d0 0-800 km step 50,
  +-75 km cross-shore, +-3 deg along-shore, 90 d. Awaiting user go-ahead, then tests first.
- MLD monitoring (density + temp threshold, N2, seasonality, time-series practice) TABLED below the pilot in the todo.
- AWS/Coiled test and 32 LML sweeps deferred.

## Next Steps
- Read top of `argo_claude_actions/AE_claude_todo.md`; confirm option 4; implement tests-first; then S5 (heavy-tail, vs Gibbs), S6.
- Open small items in todo (`.claude/skills/`, NIPS PDF, WHOI jpg, stale Gibbs comment). Push + PR only when the user asks.

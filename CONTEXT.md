# Session Context (2026-11-15)

## Current Task
Kernel redo and the 2002-2025 wave-speed record are finished and committed. Next: plan multi-year layer maps and trends [48a9316].

## Key Decisions
- Matern (time cap lifted) is the kernel for heat-content maps; Rossby-radius kernel dropped.
- LOFO (leave-one-float-out) + k-fold mandatory in every year for every model and prior (user hard ruling).
- Record starts 2002; trend-map plan must cover spice and a literature audit of the layer-trend framing.

## Next Steps
- Brainstorm + plan [48a9316] with the user: years, trend method, priors to test (anomaly from climatology first), literature audit scope.
- Leftovers [16104f9]: anisotropy claim on public page, ruff style findings, snapshot-fix loose ends.
- Wave-speed solver review by the user [98b22bd] still owed; all Rossby numbers provisional until then.

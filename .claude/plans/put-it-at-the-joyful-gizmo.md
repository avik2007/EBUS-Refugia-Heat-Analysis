# Plan: park George GPR speed-up idea at bottom of todo

## Context
User asked about the George GPR library (Flatiron/Simons) for faster fits. User does not want any
investigation run now. Only action: record the idea as the LAST item in
`argo_claude_actions/AE_claude_todo.md`, below the SST Cross-Validation item.

## Change (one file, append only)
File: `argo_claude_actions/AE_claude_todo.md`. Append after the final line (end of the SST item).
Touch no other lines. New hex ID `[5f2c9a8]` (checked unique against todo + recentactions).

Text to append:

```markdown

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
```

## After the edit
- Call `graph_register_edit` on `argo_claude_actions/AE_claude_todo.md`.
- No code, no installs, no runs, no commit.

## Verification
- `tail -n 25 argo_claude_actions/AE_claude_todo.md` shows the new item as the last block.
- `git diff --stat` shows only `AE_claude_todo.md` changed, additions only.

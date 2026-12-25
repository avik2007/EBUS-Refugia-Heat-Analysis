# Plan: test gaps from the lint sweep (todo [4bd0c8a])

Status: DRAFT 2026-11-05, awaiting user approval. Direction approved by user 2026-10-12.
Branch: stay on `feat/rossby_deform_radius_gp`. No new branch, no deletes, no commit unless asked, no S3/Coiled.

## Evidence gathered 2026-11-05 (read-only)

- 7 CLI tests call the root-relative path `"ArgoEBUSCloud/aebus_cli.py"`:
  `ArgoEBUSCloud/test_mlops_foundation.py:1093, 1104, 1156, 1174, 1198, 2085, 2096`.
- Reproduced: `-k cli` from repo root gives 8 passed. From inside `ArgoEBUSCloud/` it gives 7 failed, 1 passed.
- `aebus_cli.py:31` `DEFAULT_REGISTRY = Path("AEResults/run_registry.jsonl")` is cwd-relative.
  `test_cli_analyze_collision_aborts` (`:1111`) passes no `--registry`, so the cwd decides which registry it sees.
- `compare_kernels.py` sits at the repo root. Its `__main__` guard makes import safe. No tests reference it.
- `statsmodels` is not in `ebus-cloud-env`, so the reference HAC variance is computed by hand in the test, using a different formula.
- Full-suite baseline on 2026-11-03: 177 passed (recentactions [d4a17f3]). Re-measure in Step 0.

## Success criteria

1. All 8 CLI tests pass when pytest runs from the repo root AND from inside `ArgoEBUSCloud/`.
2. New `ArgoEBUSCloud/test_compare_kernels.py` passes from both dirs. The Monte Carlo size test (T6) is the exception: if it fails, that is a finding about `dm_test`, reported to the user. The band is not tuned after seeing results.
3. Full suite from repo root = baseline + 9 new tests, with no new failures.
4. Every function I write or modify has a docstring and type hints (checked with `ast`). Ruff is clean (`uvx ruff@0.6.9`, default rules + W605).
5. Steps logged in `AE_claude_recentactions.md`, todo [4bd0c8a] moved out of the todo file.

## Step 0: baseline

Run the full suite from the repo root: `conda run -n ebus-cloud-env python -m pytest ArgoEBUSCloud -q`. Record the count.

## Step 1: CLI path fix (`ArgoEBUSCloud/test_mlops_foundation.py`)

- Next to `import subprocess as _subprocess` (`:1076`), add `_REPO_ROOT = Path(__file__).resolve().parents[1]`, with a comment explaining why.
- Add `cwd=_REPO_ROOT` to each of the 7 `_subprocess.run(...)` calls. The script path string stays as it is.
  Why cwd and not an anchored script path: the default registry is cwd-relative (`aebus_cli.py:31`). Setting cwd keeps the
  subprocess exactly as it runs today from the repo root. Anchoring only the script path would point the collision test at a different registry.
- Rule (modified code needs docs + hints): add docstrings and `(tmp_path: Path) -> None` hints to the 5 CLI tests that lack them
  (`test_cli_validate_prints_run_id`, `test_cli_validate_bad_yaml_exits_2`, `test_cli_analyze_collision_aborts` (hints only, it has a docstring),
  `test_cli_list_filters_by_region`, `test_cli_show_prints_manifest_json`). Test logic and assertions stay unchanged.
- Not changing: `"python"` as the executable. `sys.executable` would be more robust, but that is a separate change.
- Verify: `-k cli` from both dirs gives 8 passed.

## Step 2: tests for `compare_kernels.py` (new file `ArgoEBUSCloud/test_compare_kernels.py`)

Load the module with `importlib.util.spec_from_file_location` from `Path(__file__).resolve().parents[1] / "compare_kernels.py"`.
This matches how `test_mlops_foundation.py` loads `02`/`05`, and works from both dirs. The tests use their own `np.random.default_rng`, because
`block_bootstrap_ci` calls `np.random.seed(42)` (a global RNG side effect, flagged and not changed).
Each test gets a module docstring plus a function docstring and type hints.

- T1 `dm_test` known answer: seeded series, N=34, lag=4 given explicitly. The reference variance is the double-sum Bartlett form
  `(1/N) * sum_i sum_j w(|i-j|) (d_i - m)(d_j - m)`, which is independent of the code's loop. Assert that `dm_stat` matches to 1e-12, and that
  both p-values equal `t(N-1)` tail values of the returned `dm_stat_hln`.
- T2 default lag: 45/10 at N=34 gives lag 4. N=5 clamps to N-2=3. Window 5 / step 10 gives floor 0, clamped to 1.
- T3 direction: Gibbs lower by a steady margin gives `dm_stat_hln > 0`, `p_one < 0.05`, `p_two < 0.05`. With the inputs swapped, `p_one > 0.95`.
- T4 identical inputs: `dm_stat == 0`, `p_two == 1.0`.
- T5 N < 2 raises `ValueError`.
- T6 Monte Carlo size under the null, on overlapping windows like the real runs: daily iid N(0,1) loss differences, 45 d window means
  at a 10 d step, giving N=34 per replicate. 2,000 seeded reps. Two-sided HLN rejection rate at 0.05 must fall in [0.025, 0.10].
  This test decides whether the verdicts can be trusted. If it fails, stop and report the rate.
- T7 `block_bootstrap_ci`, constant difference c: CI == (c, c).
- T8 `block_bootstrap_ci`, reproducible (same input gives the same CI). With a shift of 0.01 and small noise, the CI holds the sample mean and excludes 0.
- T9 `compare_layers` smoke test: `monkeypatch.chdir(tmp_path)`, write synthetic audit CSVs under the hardcoded folder names for 2 layers
  (Gibbs lower), leave the 3rd missing. Use `capsys` to assert "N = 34 matched windows" twice, a "STATISTICALLY SUPERIOR" verdict, and "Missing data" for the 3rd layer.

Order: write the tests first and run them against the unchanged `compare_kernels.py`. This module already exists, so a pass is the expected result.
A failure is a finding about the module and gets reported. The module is not fixed silently.

## Step 3: STATUS docstring in `compare_kernels.py`

Change the line "No tests cover this file." to point at `ArgoEBUSCloud/test_compare_kernels.py`. Only that line changes.

## Step 4: verify

The `-k cli` and new test file from both dirs, the full suite from the root, the `ast` docstring/hint check on touched functions, and ruff.

## Step 5: log

Recentactions entry with evidence under [4bd0c8a]. Remove [4bd0c8a] from the todo file. Fix the stale "baseline 142" note.

## Possible issues in `dm_test`, found while planning (not fixing, user + Antigravity call)

1. HLN horizon convention. From memory of Harvey, Leybourne & Newbold 1997, to verify against the paper: the variance uses autocovariances
   up to lag h-1, and the correction factor uses h. The code uses the max lag (4) as h in the factor (`compare_kernels.py`, `h = lag`).
   By that reading h should be 5. At N=34 the factor is 0.897 vs 0.868, so the code corrects the DM statistic about 3% less.
2. Weights. The DM/HLN tests use equal (rectangular) weights. The code uses Newey-West Bartlett weights, which down-weight lags 1-4.
   For overlapping 45 d / 10 d windows the true lag-1 to lag-4 autocorrelations are high (about 0.78, 0.56, 0.33, 0.11), so Bartlett likely
   underestimates the variance. That makes the test reject too often.
T6 measures the combined practical effect of both. If its rate is inside the band, both issues are cosmetic. If not, fixing them is a separate decision.

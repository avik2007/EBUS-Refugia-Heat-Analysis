# Codex Export Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the Claude context files bundled in `mds_for_export/` into a Codex-only set under `mds_for_export/codex/`, plus `instructions_Readme.md` saying where each file goes.

**Architecture:** Option 1 ("separate Codex copy"), picked by user 2026-12-08. The Claude copies in `mds_for_export/home|project|memory/` stay untouched as source. The new tree `mds_for_export/codex/` is laid out exactly as the files sit on disk once installed, so installing is `cp -r`.

**Tech Stack:** Markdown only. Codex CLI discovery rules checked 2026-12-08 against the official docs (agents-md guide, build-skills page).

**Spec:** this file, "Design" section below. Inputs: `mds_for_export/README.md` (cut and scrub list) and the chat decisions of 2026-12-08.

---

## Design (short)

**Intent.** New project runs Codex only. Carry over user's general working rules (approval protocol, ask-first list, hex-ID task logs, documentation rules, verify-before-claim rules). Leave behind everything ArgoEBUS-specific and everything Claude-specific.

**Codex facts this rests on (official docs, 2026-12-08):**
- Global: `~/.codex/AGENTS.override.md`, otherwise `~/.codex/AGENTS.md` (`CODEX_HOME` overrides `~/.codex`). Codex loads only the first non-empty file.
- Project: walks from the git root down to the current folder. In each folder it checks `AGENTS.override.md`, then `AGENTS.md`, then `project_doc_fallback_filenames`. At most one file per folder; files are joined top-down and the closer file wins.
- Combined cap: `project_doc_max_bytes`, 32 KiB by default.
- Skills: one folder per skill holding `SKILL.md`, with `name` and `description` in its front matter. User level: `~/.agents/skills/`. Repo level: `.agents/skills/` in every folder from the current one up to the repo root. Explicit use: `$name` or `/skills`. Codex also picks a skill itself when a task matches its description.
- `~/.codex/skills` and `.codex/skills` are NOT on the official page (that page was truncated in the fetch). Not used here.

**Approaches considered:**
1. Separate Codex copy in `mds_for_export/codex/`. **Picked.** Claude copies stay for comparison.
2. Convert the bundled copies in place. Also safe, since the originals live at their real paths. The user leaned this way but chose 1.
3. One merged project AGENTS.md. Rejected: global rules would not reach future Codex projects.

**Decisions (user approved the defaults 2026-12-08):**
- Drop `~/CLAUDE.md` (Codex never reads `~/AGENTS.md` above the git root; it only holds the graph block).
- Fold the 3 memory files into AGENTS.md. Two repeat existing rules; `reference_session_transcripts.md` is Claude-only and is dropped.
- Hooks are not ported. Rules that relied on them become plain instructions. The 20-turn `/clear` reminder goes.
- Graph-tool rules are out (code-review-graph, dual-graph, token-counter). The 4 graph skills are out too (my call; see Task 3).
- Plans go to `plans/` in the repo.
- The 4 judgment-call rules are kept.
- Placeholders: the global file keeps `{prefix}` as a per-project variable, as the original does. The project file uses `<prefix>` / `<PREFIX>`, replaced once at install.
- Action folder renamed `{prefix}_claude_actions/` -> `{prefix}_codex_actions/`; files `{PREFIX}_codex_todo.md`, `{PREFIX}_codex_recentactions.md`, `{PREFIX}_codex_lessons.md` (my call).
- "Claude" in rule text becomes "you" (the agent).

**Non-goals:** no edits to the live `~/.claude`, `~/.codex`, `~/.agents` or `ArgoEBUSAnalysis/CLAUDE.md`; no install; no git commits (`mds_for_export/` stays untracked unless the user asks).

## Global Constraints

- Every output file lives under `/home/avik2007/ArgoEBUSAnalysis/mds_for_export/codex/`.
- Source files in `mds_for_export/{home,project,memory}/` are read only. Never modified.
- Combined size of `codex/home/.codex/AGENTS.md` + `codex/project/AGENTS.md` < 32768 bytes.
- No output file may contain: Claude/Anthropic names, ArgoEBUS terms, Antigravity/Gemini/Qwen/aider, graph-tool names, `/clear`. The check in Task 5 enforces this.
- Every `SKILL.md` front matter holds exactly `name` (kebab-case) and `description`.
- Narrate each step before doing it (project CLAUDE.md). Log each finished task to `argo_claude_actions/AE_claude_recentactions.md` under a new hex ID.

## Review Focus

1. **Silent overwrite at install.** The user may already have `~/.codex/AGENTS.md` or `~/.agents/skills/caveman/`. `instructions_Readme.md` must say to check before copying and use `cp -i`.
2. **Leftover `<prefix>` placeholders** make a project AGENTS.md that points at folders that don't exist. The readme gives a `sed` command plus a `grep` to confirm none remain.
3. **Caveman not active at session start.** Codex loads skills on demand, not at startup. Task 1 puts the core caveman rules straight into the global AGENTS.md; the readme gives a startup check.
4. **Size cap creep.** If the user later adds to the files and passes 32 KiB, Codex silently drops the rest. The readme names `project_doc_max_bytes` in `~/.codex/config.toml`.
5. **An `AGENTS.override.md` somewhere** would hide the new files. The readme tells the user to check for one.

---

### Task 1: Global AGENTS.md

**Files:**
- Read: `mds_for_export/home/.claude/CLAUDE.md`
- Create: `mds_for_export/codex/home/.codex/AGENTS.md`

**Interfaces:**
- Produces: the action-file names `{prefix}_codex_actions/{PREFIX}_codex_todo.md`, `..._recentactions.md`, `..._lessons.md`, used by Task 2 and Task 4.

- [ ] **Step 1: Build the file from the source, section by section**
  - Title: `# Global Codex Guidelines`; scope line: "Applies to all projects unless overridden by a project-level AGENTS.md."
  - **Session Management:** drop the 20-turn `/clear` paragraph. Add: "At session start, read `CONTEXT.md` in the project root if it exists. When context runs long or before starting a fresh session, update `{prefix}_codex_actions/{PREFIX}_codex_todo.md` and `{PREFIX}_codex_recentactions.md` first." Keep "Periodic Todo/Recentactions Sync" (every 4-5 user messages) and "Task Hexcode IDs", with paths renamed. Drop the line "Backfilled on avik's order 2026-11-14"; keep "Every active todo item must carry an ID."
  - **Response Style:** "Default to caveman-speak." Inline the Strip / Keep intact / Style rule lists from the caveman skill (no examples). Add "Full rules and examples: `$caveman` skill."
  - **Behavioral Rules, Consulting the User (including the 2026-09-22 process-kill incident), Coding Standards:** keep verbatim except "Claude" -> "you".
  - **New Project Setup:** keep "ask the user for the project prefix" and "create `{prefix}_codex_actions/` with empty todo, recentactions, lessons files". Drop the graperoot and code-review-graph setup commands.
  - **Session End:** keep the `CONTEXT.md` rules (Current Task / Key Decisions / Next Steps, under 20 lines) from the dual-graph section as their own section.
  - Drop: "MCP Tools: code-review-graph", the rest of "Dual-Graph Context Policy", "Token Usage", "Context Store".

- [ ] **Step 2: Verify**
  Run: `grep -niE 'claude|anthropic|code-review-graph|dual-graph|graph_|token-counter|/clear|graperoot' mds_for_export/codex/home/.codex/AGENTS.md`
  Expected: no output.
  Run: `grep -c 'codex_actions' mds_for_export/codex/home/.codex/AGENTS.md` -> at least 3.

- [ ] **Step 3: Log** to recentactions; `graph_register_edit`.

### Task 2: Project AGENTS.md

**Files:**
- Read: `mds_for_export/project/CLAUDE.md`, `mds_for_export/memory/feedback_code_documentation.md`, `mds_for_export/memory/feedback_plain_task_names.md`
- Create: `mds_for_export/codex/project/AGENTS.md`

**Interfaces:**
- Consumes: action-file names from Task 1, written with `<prefix>` / `<PREFIX>` placeholders.

- [ ] **Step 1: Build the file**
  - Title: `# AGENTS.md — <project name>`. One placeholder line for "Project Mission: <fill in>".
  - **Plan Storage:** "All plans go to `plans/` in this repo."
  - **Workflow Principles:** keep 1 (plan for 3+ step tasks), 3 (after a correction update `<PREFIX>_codex_lessons.md` AND this file), 4 (verification), 5 (elegance), 6 (autonomous bug fixing). Drop 2 (Claude subagents). Rewrite 7 as "when context is nearly full, pause, log to recentactions, move unfinished work to the top of todo". Rewrite 8 without `/clear` or turn counts.
  - **Autonomy & Approval Protocol:** keep in full; "Claude" -> "you".
  - **Style Preferences:** keep. Delete "(Violated 2026-09-20 ... `AE_claude_lessons.md`.)". From `feedback_code_documentation.md` add one line: "Write docs and hints while writing the code, not after being told." Keep the "inputs mean physically (with units)" wording.
  - **Hard-Won Rules**, these 9 only, examples and lesson numbers stripped:
    1. Completed tasks leave todo and go to recentactions.
    2. Verify a todo item is still open (git log, tests) before presenting it; cite the evidence.
    3. `$interrupt` stops work and writes a checkpoint.
    4. Log after every step; never batch to the end.
    5. Name tasks in plain words; hex code in parentheses at most. Add from `feedback_plain_task_names.md`: "Track tasks by stable ID; the ID never replaces saying what the task is."
    6. Verify pipeline claims against code, not specs.
    7. Verify definitions by parsing (`ast`, ruff F821/F841), not text search.
    8. Never clip or drop anomalous physical values by default; keep them, record diagnostics, offer any clip as a tradeoff.
    9. Name artifacts by full path.
  - Drop everything else (Mission text, Config workflow, Scientific Context, Repo Structure, other Hard-Won Rules, both code-review-graph blocks, Dual-Graph block).

- [ ] **Step 2: Verify**
  Run: `grep -niE 'claude|anthropic|argo|ebus|\bAE_|antigravity|gemini|qwen|aider|rossby|stealth|N\^2|N²|RG mean|StandardScaler|code-review-graph|dual-graph|graph_|/clear' mds_for_export/codex/project/AGENTS.md`
  Expected: no output.
  Run: `wc -c mds_for_export/codex/home/.codex/AGENTS.md mds_for_export/codex/project/AGENTS.md` -> total < 32768.

- [ ] **Step 3: Log** to recentactions; `graph_register_edit`.

### Task 3: Skills

**Files:**
- Read: `mds_for_export/home/.claude/skills/caveman/SKILL.md`, `mds_for_export/project/.claude/skills/interrupt.md`
- Create: `mds_for_export/codex/home/.agents/skills/caveman/SKILL.md`
- Create: `mds_for_export/codex/project/.agents/skills/interrupt/SKILL.md`
- Not carried over (my call): `debug-issue`, `explore-codebase`, `refactor-safely`, `review-changes`. All 4 only call code-review-graph tools, which are out. Codex can pick a skill on its own when a task matches its description, so these would call tools that don't exist. The readme says how to bring them back.

- [ ] **Step 1: caveman.** Copy the body unchanged. In the description, change "invokes /caveman" to "invokes $caveman". Front matter `name: caveman`.
- [ ] **Step 2: interrupt.** Front matter `name: interrupt` plus the description; drop `type: rigid`. Body: `/interrupt` -> `$interrupt`; `argo_claude_actions/checkpoint.md` -> `<prefix>_codex_actions/checkpoint.md` (both places); "run_id context" -> "run context"; replace "type `/resume`" with "describe what they want next to continue".
- [ ] **Step 3: Verify**
  Run: `for f in $(find mds_for_export/codex -name SKILL.md); do echo $f; sed -n '1,4p' $f; done`
  Expected: each file starts `---`, `name: <kebab>`, `description: ...`, `---`.
  Run: `grep -rniE 'claude|argo|run_id|/interrupt|/resume|/caveman' mds_for_export/codex/*/.agents` -> no output.
- [ ] **Step 4: Log** to recentactions; `graph_register_edit`.

### Task 4: instructions_Readme.md

**Files:**
- Create: `mds_for_export/codex/instructions_Readme.md`
- Modify: `mds_for_export/README.md` (add one line at the top: "Codex version: see `codex/instructions_Readme.md`.")

- [ ] **Step 1: Write the readme.** Sections:
  1. **What's here:** tree of `codex/` with each file's install destination.
  2. **Before copying:** check for existing files: `ls -la ~/.codex/AGENTS.md ~/.codex/AGENTS.override.md ~/.agents/skills/caveman 2>/dev/null`. If `CODEX_HOME` is set, use it instead of `~/.codex`.
  3. **Install global (once per machine):** `mkdir -p ~/.codex ~/.agents/skills`, then `cp -i codex/home/.codex/AGENTS.md ~/.codex/`, then `cp -ri codex/home/.agents/skills/caveman ~/.agents/skills/`.
  4. **Install per project:** `cp -i codex/project/AGENTS.md <repo>/`, `mkdir -p <repo>/.agents/skills`, `cp -ri codex/project/.agents/skills/interrupt <repo>/.agents/skills/`. Then replace placeholders: `sed -i 's/<prefix>/xyz/g; s/<PREFIX>/XYZ/g; s/<project name>/My Project/' <repo>/AGENTS.md <repo>/.agents/skills/interrupt/SKILL.md`, and confirm with `grep -rn '<prefix>\|<PREFIX>' <repo>/AGENTS.md <repo>/.agents` (expect no output). Fill in the Project Mission line. Create `<repo>/<prefix>_codex_actions/` with empty `<PREFIX>_codex_todo.md`, `..._recentactions.md`, `..._lessons.md`, plus an empty `plans/`.
  5. **Check it loaded:** run `codex` in the repo. Ask "Summarize the instructions you loaded and where from." Expect both AGENTS.md files named and caveman-style replies. Run `/skills`; expect `caveman` and `interrupt`.
  6. **Limits and options:** the 32 KiB cap and `project_doc_max_bytes` in `~/.codex/config.toml`; an `AGENTS.override.md` hides `AGENTS.md`; hooks not ported (turn counter, auto `CONTEXT.md`); graph tools and the 4 graph skills left out, with their Claude originals in `mds_for_export/project/.claude/skills/` (move each to `.agents/skills/<name>/SKILL.md` with a kebab-case `name` once code-review-graph is set up in Codex's MCP config).
  7. **Sources:** the two official doc URLs.
- [ ] **Step 2: Verify:** every path named in the readme exists in `codex/` (`find mds_for_export/codex -type f | sort` matches section 1).
- [ ] **Step 3: Log** to recentactions; `graph_register_edit`.

### Task 5: Whole-tree check

- [ ] **Step 1:** `find mds_for_export/codex -type f | sort`. Expected exactly:
  ```
  mds_for_export/codex/home/.agents/skills/caveman/SKILL.md
  mds_for_export/codex/home/.codex/AGENTS.md
  mds_for_export/codex/instructions_Readme.md
  mds_for_export/codex/project/.agents/skills/interrupt/SKILL.md
  mds_for_export/codex/project/AGENTS.md
  ```
- [ ] **Step 2:** `grep -rniE 'claude|anthropic|argo|ebus|antigravity|gemini|qwen|aider' mds_for_export/codex --exclude=instructions_Readme.md`. Expected: no output. (The readme may name `.claude` source paths on purpose.)
- [ ] **Step 3:** `git status --short mds_for_export` shows the folder untracked. Source copies unchanged: `cmp` each against its live original (as on 2026-12-08). Expected: all match.
- [ ] **Step 4:** Final recentactions entry; report to user with the full paths.

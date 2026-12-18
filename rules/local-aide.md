# Local-Aide (Cheat Sheet)

**Opt-out:** `/local-aide` disables local-aide for the current session.
**Lockout:** No local LLM calls during LoRA training or `00:30-06:00` (`Asia/Shanghai`).

## Consolidated MCP Tools (v4)
- `local_analyze` (read-only): `prompt`, `files`, `read_smart`, `skeleton`, `repomap`, `search`, `diff`, `compact`, `investigate`, `code_review`.
- `local_execute`: `run_triage`, `write_file`, `edit_file`, `apply_patch` (batched + syntaxCheck), `test_fix_loop`, `git` (`status`/`commit`/`push`/`commit_and_push`).
- `local_agent`: `start` (up to 5 parallel local `qwen4` workers), `status`, `wait`, `swarm`.

## Guard Thresholds & Routing
1. **Reads:** Full reads `<=350` lines and ranged reads `<=250` lines are allowed directly; larger source files clamp to 200 lines (Antigravity) or route to `local_analyze(mode="read_smart"|"skeleton")`.
2. **Writes:** Edits and new files `<=150` lines are allowed directly; larger new source files route to `local_execute(mode="write_file"|"apply_patch")`.
3. **Swarm Stage 1:** First 5 agents **MUST** be local `qwen4` via `local_agent(action="start", ...)` for tedious/long tasks.
4. **Swarm Stage 2:** Dynamic routing by complexity (cloud workers stepped down one tier, floored at `Gemini 4 Hydrogen (Medium)`).
5. **Diagnostics:** Run `node scripts/doctor.mjs` (or `local-aide.ps1 -Doctor`) to inspect endpoints, lockouts, hooks, and NAS mirror parity.

**Full details:** See `skills/local-aide/SKILL.md`.

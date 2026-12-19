---
name: local-aide
description: Full reference manual for local-aide MCP tools, /swarm Stage 1-2 routing, cache-shield limits, diagnostics, and NAS mirror sync
---

# Local-Aide Reference Manual (v4)

Routes heavy code reading, search, git diffs, summaries, batched edits, and background subagent work to ServerPC's local `qwen4-35b-a3b:iq4xs` over direct LAN, authenticated HTTPS Cloudflare Tunnel, or offline zero-LLM tools.

## MCP Tools & Exact Parameters

### 1. `local_analyze` (Strictly Read-Only)
`mode` (required):
- `"prompt"` / `"files"`: Analyze text or bounded files (`prompt`, `files`, `systemPrompt`).
- `"read_smart"`: Smart bounded read / skeleton / targeted query (`files`, `query`, `maxLines`).
- `"skeleton"`: Zero-LLM symbol outline (`files`, `maxLines`).
- `"repomap"`: Zero-LLM workspace outline (`dir`, `maxFiles`).
- `"search"`: Local search + optional `qwen4` summary (`dir`, `pattern`, `prompt`).
- `"diff"`: Git diff summary (`repoDir`, `staged`, `prompt`).
- `"compact"`: Distill verbose text (`text`, `prompt`).
- `"investigate"`: Graphify-aware multi-file investigation (`dir`, `goal`, `maxFiles`).
- `"code_review"`: Read-only git diff review (`repoDir`, `staged`, `focus`). Note: `autoFix: true` is refused on `local_analyze`; apply fixes via `local_execute(mode="apply_patch")`.

### 2. `local_execute` (Execution & Disk Edits)
`mode` (required):
- `"run_triage"`: Run shell command and summarize/compact output (`command`, `cwd`, `prompt`). Falls back to deterministic compacted output when Ollama is offline or circuit breaker is open.
- `"write_file"`: Generate and write a file (`path`, `instruction`, `contextFiles`, `overwrite`, `systemPrompt`).
- `"edit_file"`: Surgical EOL-safe edits (`path`, `instruction`, `startLine`, `endLine`, `contextFiles`).
- `"apply_patch"`: Batched multi-file patches with syntax check + automatic rollback on syntax error (`edits`, `syntaxCheck`).
- `"test_fix_loop"`: Closed-loop test runner and iterative fixer (`command`, `cwd`, `files`, `maxIters`).
- `"git"`: Stage, draft commit message, commit, push, or inspect status (`repoDir`, `action`: `"status"|"commit"|"push"|"commit_and_push"`, `files`, `message`, `remote`, `branch`).

### 3. `local_agent` (Up to 5 Parallel Local Workers)
`action` (required):
- `"start"`: Launch up to 5 background `qwen4` workers (`tasks`: `[{ name, prompt, owns, workspace, maxSteps }]`).
- `"status"`: Check running/finished jobs (`jobIds`).
- `"wait"`: Block up to 50s until `"any"` or `"all"` jobs finish (`jobIds`, `waitMode`, `timeoutSec`).
- `"swarm"`: Run up to 3 one-shot parallel prompts (`tasks`: `[{ name, prompt, files }]`, `systemPrompt`).

## Guard Hooks & Fail-Open Invariants
- `guard-read-hook.mjs`: Allows reads `<=350` lines (full) or `<=250` lines (ranged); clamps larger Antigravity reads to 200 lines; fails open on outage, lockout, or timeout.
- `guard-write-hook.mjs`: Allows all incremental edits and new files `<=150` lines; blocks large un-offloaded writes when ServerPC is online.
- `guard-command-hook.mjs`: Routes workspace grep/diff/build/commit to local tools and caps `cat`/`Get-Content`/`docker logs` cleanly on both Windows and POSIX.
- `guard-swarm-hook.mjs`: Enforces Stage 1 (5 local agents first) and Stage 2 (dynamic routing + 1-tier cloud step-down).
- `post-compress-hook.mjs`: Archives outputs `>2KB` to `state/tool-cache/` and distills verbose outputs while preserving short `<=120`-line source reads verbatim.

## Operations & Troubleshooting
- **Health & Drift Diagnostics:** `node scripts/doctor.mjs` (or `--offline`, `--json`, or `local-aide.ps1 -Doctor`).
- **Engine Switch / Rollback (ServerPC):** `node engine/switch-engine.mjs --engine llama-server` (5 unified-KV slots via `llama-router.mjs` on `:11434`) or `--engine ollama` for 1-command rollback.
- **Publish Verified NAS Mirror:** `node scripts/sync-to-nas.mjs --prune` then `node monitor/verify-mirror.mjs`.
- **Re-configure IDE Hooks Safely (Merge-Only):** `node scripts/install-config.mjs --root <local-aide-dir>`.
- **Disable Post-Compress Temporarily:** `LOCAL_AIDE_DISABLE_POST_COMPRESS=1`.
- **Session Opt-Out:** Prefix a chat message with `/local-aide`.

## Training Pipeline & Auto-Cleanup Safeguards
- **Promoted Parity:** Resumes only from `active-model.json` + `promoted.ok` + PEFT shape parity (ignores stale `adapters/latest.txt`).
- **Isolated Eval & Hard AA Gate:** Evaluates `live` vs `candidate` on isolated `127.0.0.1:11439` native Ollama (rejecting `*-llama-router`) via 88-probe side-by-side AA non-regression (`probe_grader.py`), keeping `OLLAMA_HOST` isolated and failing closed on `EvalInfraError`.
- **Rebrand & Auto-Cleanup:** Promotions overwrite `qwen4-35b-a3b:iq4xs` and remove non-live tags; post-run cleanup (`cleanup-storage.ps1` + `dataset_stream.py`) deletes `round_tmp`, `hf-cache\{datasets,hub,xet}`, `train.jsonl`, `holdout.jsonl`, rejected adapters (`keep_rejected_count: 0`), and old promoted adapters (`keep_promoted_peft_count: 1`).
- **Engine Handoff & Rejection Circuit:** `switch-engine.mjs --ensure` reloads on digest drift and checks PID-alive `run-lock.json` / active training state; 3 consecutive rejections pause continuous mode (`paused_rejections`), blocking `AutoResume` and showing amber/red status on Monitor.
- **Deploy & Parity:** Use `training-staging/deploy-training.ps1` (excludes `engine/engine-config.json`) and `node scripts/verify-training-parity.mjs`.

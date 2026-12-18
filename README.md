# local-aide

Local-first AI assistant, 5-slot native Windows C++ `llama-server` + `llama-router` inference stack, MCP server (`scripts/local-aide-mcp.mjs`), IDE token-saving hooks, 5-slot WPF Monitor (`monitor/`), and nightly LoRA trainer (`training-staging/`).

> **Part of the 4-Repo AI Stack:**
> 1. **[local-aide-server](https://github.com/robloxbot012-wq/local-aide-server)** — Windows Server PC optimization (RAM cleanup, zero-sleep/PCIe power tuning, LAN firewall, health diagnostics)
> 2. **[local-aide](https://github.com/robloxbot012-wq/local-aide)** *(this repo)* — 5-slot native C++ `llama-server` engine, MCP server, token-saving hooks, 5-slot WPF Monitor & nightly LoRA trainer
> 3. **[JStack-Skills](https://github.com/robloxbot012-wq/JStack-Skills)** — Unified skills, rules, agents, `/bro`, `/newproject`, `/grill-me` & Prompt Translator for Cursor & Antigravity
> 4. **[graphify](https://github.com/robloxbot012-wq/graphify)** — Deterministic AST codebase knowledge graph

## Canonical Architecture & NAS Mirror

- **Single Source of Truth:** `C:\Users\Jaydon\local-aide` (git repository) holds all runtime scripts, IDE hook/rule/skill/agent templates, installers, Monitor source, Python training scripts, and verification suites.
- **Verified NAS Mirror:** `N:\Local aides` is published atomically from `mirror-manifest.json` via `scripts/sync-to-nas.mjs` and verified byte-for-byte with SHA-256 via `monitor/verify-mirror.mjs`.

```powershell
# Publish canonical repo to N:\Local aides and prune stale legacy files
node scripts/sync-to-nas.mjs --prune

# Verify SHA-256 parity between repo and NAS
node monitor/verify-mirror.mjs
```

## Health & Self-Diagnostics (`doctor`)

```powershell
# Full live check (endpoints, lockouts, circuit breaker, IDE hooks, NAS mirror, graphify)
node scripts/doctor.mjs
# Or via PowerShell CLI:
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\local-aide.ps1 -Doctor

# Fast offline check (CI / off-LAN)
node scripts/doctor.mjs --offline --json
```

Exit codes: `0` = healthy, `1` = degraded/warnings (e.g. ServerPC asleep or quiet hours), `2` = hard failure (broken JSON, missing script, secret leak, CRLF `install.sh`, or NAS drift).

## Consolidated MCP Tools (v4)

- `local_analyze` *(strictly read-only)*: `prompt`, `files`, `read_smart`, `skeleton`, `repomap`, `search`, `diff`, `compact`, `investigate`, `code_review`.
- `local_execute`: `run_triage`, `write_file`, `edit_file`, `apply_patch` (EOL-safe + syntax rollback), `test_fix_loop`, `git` (`status`, `commit`, `push`, `commit_and_push`).
- `local_agent`: `start` (up to 5 parallel local `qwen4` workers), `status`, `wait`, `swarm`.

## Native C++ Inference Engine (`engine/`)

ServerPC runs Ollama's bundled native Windows C++ CUDA `llama-server.exe` (`cuda_v13`, 5 parallel unified-KV slots) behind `engine/llama-router.mjs` on port `11434` (providing full Ollama `/api/*` + OpenAI `/v1/*` compatibility, Priority Lane 0 interactive routing, `X-Aide-Prefix-Hash` slot affinity, disconnect cancellation, and quiet-hours/LoRA training lockouts).

```powershell
# Switch ServerPC between native llama-server and legacy Ollama (1-command rollback)
node engine/switch-engine.mjs --engine llama-server
node engine/switch-engine.mjs --engine ollama

# Reproducible throughput, VRAM, burst-stress, and 10-case coding parity benchmark
node scripts/bench-engine.mjs --url http://192.168.137.1:11434
```

## Endpoint Resolution Order

`scripts/runtime-config.mjs` (`resolveOllamaEndpoint`) probes LAN hosts in parallel while preserving priority:

1. **Local / LAN (`127.0.0.1`, `192.168.137.1`, `192.168.1.29`, or custom `config.json` `hosts`)** — direct TCP probe on port `11434` (plus LocalAideMonitor on `11435`).
2. **Remote HTTPS (`LOCAL_AIDE_URL` + `LOCAL_AIDE_TOKEN`, or `config.json`)** — Bearer-authenticated HTTPS gateway when off-LAN or `LOCAL_AIDE_FORCE_REMOTE=1`.
3. **Offline Zero-LLM Fallback** — `skeleton`, `repomap`, `search`, and `diff` still run locally with zero LLM calls, while IDE hooks fail open within strict wall-clock deadlines.

## Multi-Device Installation (Merge-Only, BOM-Free)

- **Windows (from NAS or repo):**
  ```powershell
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "N:\Local aides\install-from-nas.ps1"
  ```
- **Linux / macOS / Cursor Cloud (Node.js >= 18, zero PowerShell):**
  ```bash
  LOCAL_AIDE_URL="https://your-tunnel.trycloudflare.com" \
  LOCAL_AIDE_TOKEN="<gateway-token>" \
  bash ./install.sh
  ```
Both installers delegate IDE JSON merging to `scripts/install-config.mjs`, which merges only `local-aide` entries atomically without UTF-8 BOMs and preserves all third-party hooks and MCP servers.

## Verification

```powershell
# All offline Node.js suites (100% isolated temp state)
node scripts/run-all-verify.mjs --unit

# .NET Monitor tests & staged --self-test (does not kill running tray)
dotnet test monitor/Tests/LocalAideMonitor.Tests.csproj
powershell.exe -NoProfile -ExecutionPolicy Bypass -File monitor/rebuild-and-deploy.ps1 -StageOnly

# Python training & fit-control unit tests
python -B -m unittest discover -s training-staging/tests -v
```

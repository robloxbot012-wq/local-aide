# Gates: Local-First /swarm & Tiered Cloud Workers

OWNS: swarm-config.json, scripts/local-agent-runner.mjs, scripts/local-aide-mcp.mjs, scripts/guard-swarm-hook.mjs, scripts/track-local-call.mjs, monitor/MainWindow.xaml.cs, GATES-swarm.md

Scope: Implement 3 real tool-calling local qwen4 agents (local_agent_start/status/wait) with workspace/owns/command sandboxing, enforce local-first + one-tier-lower cloud worker model rewriting in guard-swarm-hook.mjs, update rules/agents/monitor UI, and verify end-to-end.

- [x] G1: guard-swarm-hook.mjs passes all 6 unit tests (local-first deny/allow, tier-down model rewrites, auto transcript lookup, /local-aide opt-out)
  CHECK: node scripts/verify-swarm-hook.mjs
  EXPECT: SWARM_HOOK_VERIFIED_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=f3c2021e08b3cd2ac3f5e079d9774326abd77f77dce85e0616f72b78d0d835b5; exit=0; EXPECT=matched; output-sha256=0a449f2fd62de56dac74b9c8150f9ae8c6f7267bbf220416668a21f332f52c88; output-bytes=54; shell=C:\WINDOWS\system32\cmd.exe; cwd=C:\Users\Jaydon\local-aide; path=22017c814bc7/29 entries

- [x] G2: local-agent-runner.mjs sandbox tests pass (fixes broken script via qwen4 tool-calling, blocks writes outside owns, blocks rm/curl, enforces step cap)
  CHECK: node scripts/verify-local-agent.mjs
  EXPECT: LOCAL_AGENT_VERIFIED_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=e50784a7a0d533c0fd8b3ce7f3a55ee2965a1d89b97fc9c7a7a5eed030175605; exit=0; EXPECT=matched; output-sha256=cdabb9e410444720c6d8cd7def0c84ba1214fe9e675475a0316a51c93f27ef66; output-bytes=281; shell=C:\WINDOWS\system32\cmd.exe; cwd=C:\Users\Jaydon\local-aide; path=22017c814bc7/29 entries

- [x] G3: local-aide-mcp.mjs exposes all 11 tools including local_agent_start/status/wait, start returns in <1s, and wait returns results
  CHECK: node scripts/verify-mcp-agents.mjs
  EXPECT: MCP_AGENTS_VERIFIED_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=8d4d1cb669cb6c80fd8582aaa847f8e34a96a3e9016b60680ffe83e9891b42d4; exit=0; EXPECT=matched; output-sha256=9c5a0973b40ed87f38e60132dffb612eb8d76ffa4b6069eb143c9b78e1c7bc26; output-bytes=85; shell=C:\WINDOWS\system32\cmd.exe; cwd=C:\Users\Jaydon\local-aide; path=22017c814bc7/29 entries

- [x] G4: LocalAideMonitor builds cleanly in Release mode and displays local-agent telemetry on ServerPC :11435/stats
  CHECK: dotnet build monitor/LocalAideMonitor.csproj -c Release --nologo
  EXPECT: Build succeeded.
  EVIDENCE: automatic-evidence=v1; definition-sha256=ed339d18d5f5e4206ce3b1eafba5dd6469c3ef55939a0540bdcf7b2129df4409; exit=0; EXPECT=matched; output-sha256=806193a13f041c1826c0f0bcfffce16cfcc36a465e2f98fcdecb1748075efa32; output-bytes=270; shell=C:\WINDOWS\system32\cmd.exe; cwd=C:\Users\Jaydon\local-aide; path=22017c814bc7/29 entries

> Note (v4 consolidation): Legacy 11-tool MCP names remain supported for backward-compatible dispatch; `tools/list` now exposes the 3 consolidated meta-tools (`local_analyze`, `local_execute`, `local_agent`) with 5 parallel Stage 1 local workers (backed by native C++ `llama-server.exe` + `llama-router.mjs`).

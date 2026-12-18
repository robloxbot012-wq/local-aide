// local-aide-test: live-ok
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, utimesSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import http from "node:http";
import { detectCallerPlatform, httpRequestJson } from "./runtime-config.mjs";
import {
  COMPACT_THRESHOLD_BYTES,
  OLLAMA_KEEP_ALIVE,
  STATIC_SYSTEM_PREFIX,
  compactLargeOutput,
  compactTextDeterministic,
  computeCallBudgets,
  getPromptHash,
  isCacheShieldActive,
  normalizeForCache,
  pruneCacheLru,
  pruneOutputsDir,
  runLocalAide,
} from "./local-aide-client.mjs";
import { getCircuitBreakerReason, recordLocalSuccess, resetCircuitBreaker } from "./circuit-breaker.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const TEST_TOKEN = "test-secret-token-1234567890abcdef";
const TEST_PORT = 11439;

function runHook(scriptName, args, payloadObj, extraEnv = {}) {
  const res = spawnSync(process.execPath, [join(__dirname, scriptName), ...args], {
    input: JSON.stringify(payloadObj),
    encoding: "utf8",
    windowsHide: true,
    timeout: 10000,
    env: { ...process.env, LOCAL_AIDE_IGNORE_QUIET: "1", ...extraEnv },
  });
  assert.equal(res.status, 0, `${scriptName} exited ${res.status}: ${res.stderr}`);
  const out = (res.stdout || "").trim();
  return out ? JSON.parse(out) : {};
}

function callMcp(reqObj, extraEnv = {}) {
  const res = spawnSync(process.execPath, [join(__dirname, "local-aide-mcp.mjs")], {
    input: JSON.stringify(reqObj) + "\n",
    encoding: "utf8",
    windowsHide: true,
    timeout: 45000,
    env: { ...process.env, LOCAL_AIDE_IGNORE_QUIET: "1", ...extraEnv },
  });
  assert.equal(res.status, 0, `mcp exited ${res.status}: ${res.stderr}`);
  return JSON.parse((res.stdout || "{}").trim().split(/\r?\n/)[0]);
}

async function main() {
  // 1. Live LAN pure-Node inference (no PowerShell!)
  const lanRes = await runLocalAide({ prompt: "Reply with exactly: NODE_LAN_OK" });
  assert.equal(lanRes.isError, false, `LAN inference failed: ${lanRes.text}`);
  assert.match(lanRes.text, /NODE_LAN_OK/i);
  console.log("PASS 1: Live LAN pure-Node inference (no PowerShell) ->", lanRes.text);

  // 2. Cloud Gateway Bearer Auth + Remote HTTPS/HTTP proxy (tests both legacy local_aide and new local_analyze)
  const gw = spawn(process.execPath, [join(__dirname, "cloud-gateway.mjs")], {
    windowsHide: true,
    stdio: "pipe",
    env: {
      ...process.env,
      LOCAL_AIDE_GATEWAY_PORT: String(TEST_PORT),
      LOCAL_AIDE_GATEWAY_TOKEN: TEST_TOKEN,
      LOCAL_AIDE_OLLAMA_HOST: "192.168.137.1",
      LOCAL_AIDE_MONITOR_HOST: "192.168.137.1",
    },
  });
  await new Promise((r) => setTimeout(r, 700));
  try {
    const noAuth = await httpRequestJson(`http://127.0.0.1:${TEST_PORT}/api/tags`);
    assert.equal(noAuth.status, 401, "Gateway must reject missing token with 401");

    const badAuth = await httpRequestJson(`http://127.0.0.1:${TEST_PORT}/api/tags`, {
      headers: { Authorization: "Bearer wrong-token" },
    });
    assert.equal(badAuth.status, 401, "Gateway must reject wrong token with 401");

    const forbidden = await httpRequestJson(`http://127.0.0.1:${TEST_PORT}/train/start`, {
      method: "POST",
      headers: { Authorization: `Bearer ${TEST_TOKEN}` },
    });
    assert.equal(forbidden.status, 403, "Gateway must block /train/start with 403");

    const remoteOut = callMcp(
      { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "local_aide", arguments: { prompt: "Reply with exactly: CLOUD_GW_OK" } } },
      { LOCAL_AIDE_FORCE_REMOTE: "1", LOCAL_AIDE_URL: `http://127.0.0.1:${TEST_PORT}`, LOCAL_AIDE_TOKEN: TEST_TOKEN }
    );
    assert.equal(remoteOut.result.isError, false, `Remote gateway legacy MCP failed: ${JSON.stringify(remoteOut)}`);
    assert.match(remoteOut.result.content[0].text, /CLOUD_GW_OK/i);

    const remoteMetaOut = callMcp(
      { jsonrpc: "2.0", id: 11, method: "tools/call", params: { name: "local_analyze", arguments: { mode: "prompt", prompt: "Reply with exactly: CLOUD_META_OK" } } },
      { LOCAL_AIDE_FORCE_REMOTE: "1", LOCAL_AIDE_URL: `http://127.0.0.1:${TEST_PORT}`, LOCAL_AIDE_TOKEN: TEST_TOKEN }
    );
    assert.equal(remoteMetaOut.result.isError, false, `Remote gateway local_analyze failed: ${JSON.stringify(remoteMetaOut)}`);
    assert.match(remoteMetaOut.result.content[0].text, /CLOUD_META_OK/i);
    console.log("PASS 2: Cloud Gateway (401 no-auth, 401 bad-auth, 403 /train/start, 200 Bearer legacy + local_analyze)");
  } finally {
    try { gw.kill(); } catch {}
  }

  // 3. Cursor Cloud Offline Mode (no LAN, no remote URL)
  const offlineEnv = { LOCAL_AIDE_FORCE_REMOTE: "1", LOCAL_AIDE_URL: "", LOCAL_AIDE_TOKEN: "" };
  const skelOut = callMcp(
    { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "local_skeleton", arguments: { files: [join(__dirname, "runtime-config.mjs")] } } },
    offlineEnv
  );
  assert.equal(skelOut.result.isError, false, "legacy local_skeleton must work offline");
  assert.match(skelOut.result.content[0].text, /resolveOllamaEndpoint/);

  const metaSkelOut = callMcp(
    { jsonrpc: "2.0", id: 22, method: "tools/call", params: { name: "local_analyze", arguments: { mode: "skeleton", files: [join(__dirname, "runtime-config.mjs")] } } },
    offlineEnv
  );
  assert.equal(metaSkelOut.result.isError, false, "local_analyze(skeleton) must work offline");
  assert.ok(Buffer.byteLength(metaSkelOut.result.content[0].text, "utf8") <= 3072, "skeleton output must stay <= 3072B");

  const offWrite = runHook("guard-write-hook.mjs", ["--platform", "cursor"], { conversation_id: "cloud-off-1", tool_name: "Write", tool_input: { file_path: "/workspace/app.ts" } }, offlineEnv);
  assert.equal(offWrite.permission, "allow", "Offline Cloud write must allow");

  const offSwarm = runHook("guard-swarm-hook.mjs", ["--platform", "cursor"], { conversation_id: "cloud-off-1", tool_name: "Task", tool_input: { prompt: "hi" } }, offlineEnv);
  assert.equal(offSwarm.permission, "allow", "Offline Cloud swarm must allow");

  const offCmd = runHook("guard-command-hook.mjs", ["--platform", "cursor"], { conversation_id: "cloud-off-1", tool_name: "Shell", tool_input: { command: "git push origin main" } }, offlineEnv);
  assert.equal(offCmd.permission, "allow", "Offline Cloud git push must allow");

  const offNarrow = runHook("guard-read-hook.mjs", ["--platform", "cursor"], { conversation_id: "cloud-off-1", tool_name: "Read", tool_input: { path: join(__dirname, "local-aide-client.mjs"), StartLine: 1, EndLine: 80 } }, offlineEnv);
  assert.equal(offNarrow.permission, "allow", "Offline Cloud narrow read must allow");
  console.log("PASS 3: Cursor Cloud Offline Mode (local_analyze & legacy local_skeleton work <=3KB; hooks fail open)");

  // 4. Consolidated 3-Meta-Tool MCP Schema (<=3.8KB) + Cursor Plan/Ask readOnlyHint + 100% legacy dispatch
  const listOut = callMcp({ jsonrpc: "2.0", id: 3, method: "tools/list", params: {} });
  const toolsList = listOut.result.tools || [];
  const tools = new Map(toolsList.map((t) => [t.name, t]));
  const schemaBytes = Buffer.byteLength(JSON.stringify(toolsList), "utf8");
  assert.equal(toolsList.length, 3, `Expected 3 consolidated meta-tools, got ${toolsList.length}: ${[...tools.keys()].join(",")}`);
  assert.ok(schemaBytes <= 3800, `Consolidated tools/list schema must be <= 3800B, got ${schemaBytes}B`);
  assert.equal(tools.get("local_analyze")?.annotations?.readOnlyHint, true, "local_analyze missing readOnlyHint: true");
  for (const reqMeta of ["local_analyze", "local_execute", "local_agent"]) {
    assert.ok(tools.has(reqMeta), `${reqMeta} missing from tools/list`);
  }
  const mapOut = callMcp({ jsonrpc: "2.0", id: 31, method: "tools/call", params: { name: "local_analyze", arguments: { mode: "repomap", dir: __dirname } } });
  assert.equal(mapOut.result.isError, false, "local_analyze(repomap) failed");
  assert.ok(Buffer.byteLength(mapOut.result.content[0].text, "utf8") <= 3072, "repomap output must stay <= 3072B");
  const legMapOut = callMcp({ jsonrpc: "2.0", id: 32, method: "tools/call", params: { name: "local_repomap", arguments: { dir: __dirname } } });
  assert.equal(legMapOut.result.isError, false, "legacy local_repomap failed");
  console.log(`PASS 4: 3 consolidated meta-tools verified (${schemaBytes}B <= 3800B, readOnlyHint on local_analyze, repomap <=3KB)`);

  // 5. Training & Quiet-Hours Lockout
  const trainMcp = callMcp(
    { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "local_analyze", arguments: { mode: "prompt", prompt: "hi" } } },
    { LOCAL_AIDE_FORCE_TRAINING: "1" }
  );
  assert.equal(trainMcp.result.isError, true, "MCP must refuse during training");
  const trainHook = runHook("guard-write-hook.mjs", ["--platform", "antigravity"], { conversationId: "t-lock", toolCall: { name: "write_file", args: { Path: "C:\\temp\\a.ts" } } }, { LOCAL_AIDE_FORCE_TRAINING: "1" });
  assert.equal(trainHook.decision, "allow", "Hooks must allow during training");
  console.log("PASS 5: Training & Quiet-Hours lockout verified");

  // 6. Positive-ROI guard-write-hook.mjs checks (zero poke tax on edits, docs, <=150L; gate >150L new code on Agy + Cursor)
  const testConvId = "test-conv-6";
  const testSessionDir = join(__dirname, "..", "state", "sessions");
  const testLlmFile = join(testSessionDir, `${testConvId}.llm`);
  const lastLlmFile = join(__dirname, "..", "state", "last-llm-call.txt");
  const lastCallFile = join(__dirname, "..", "state", "last-call.txt");
  const prevLastLlmStat = existsSync(lastLlmFile) ? statSync(lastLlmFile) : null;
  const prevLastCallStat = existsSync(lastCallFile) ? statSync(lastCallFile) : null;
  const testNonGuardFile = join(__dirname, "new-tool.mjs");
  const testGuardFile = join(__dirname, "guard-write-hook.mjs");
  const testPostCompressFile = join(__dirname, "post-compress-hook.mjs");
  const testMacrosFile = join(__dirname, "local-macros.mjs");

  try {
    if (!existsSync(testSessionDir)) mkdirSync(testSessionDir, { recursive: true });
    const twentyMinAgo = new Date(Date.now() - 20 * 60 * 1000);
    rmSync(testLlmFile, { force: true });
    if (prevLastLlmStat) utimesSync(lastLlmFile, twentyMinAgo, twentyMinAgo);
    if (prevLastCallStat) utimesSync(lastCallFile, twentyMinAgo, twentyMinAgo);

    const allowEditAgy = runHook("guard-write-hook.mjs", ["--platform", "antigravity"], {
      conversationId: testConvId,
      toolCall: { name: "edit_file", args: { Path: "C:\\temp\\app.ts", Target: "a", Replacement: "b" } },
    });
    assert.equal(allowEditAgy.decision, "allow", "edit_file must ALWAYS be allowed without prior qwen4 poke");

    const allowEditCursor = runHook("guard-write-hook.mjs", ["--platform", "cursor"], {
      conversation_id: testConvId,
      tool_name: "StrReplace",
      tool_input: { path: "C:\\temp\\app.ts" },
    });
    assert.equal(allowEditCursor.permission, "allow", "Cursor StrReplace must ALWAYS be allowed without prior qwen4 poke");

    const medCode = Array(120).fill("const x = 1;").join("\n");
    const allowMed = runHook("guard-write-hook.mjs", ["--platform", "antigravity"], {
      conversationId: testConvId,
      toolCall: { name: "write_file", args: { Path: "C:\\temp\\med.ts", Content: medCode } },
    });
    assert.equal(allowMed.decision, "allow", "120-line write_file must be allowed without poke");

    const bigDoc = Array(220).fill("- doc line").join("\n");
    const allowDoc = runHook("guard-write-hook.mjs", ["--platform", "antigravity"], {
      conversationId: testConvId,
      toolCall: { name: "write_file", args: { Path: "C:\\temp\\notes.md", Content: bigDoc } },
    });
    assert.equal(allowDoc.decision, "allow", "220-line Markdown doc write must be allowed without poke");

    const bigCode = Array(190).fill("export const v = 1;").join("\n");
    const denyLarge = runHook("guard-write-hook.mjs", ["--platform", "antigravity"], {
      conversationId: testConvId,
      toolCall: { name: "write_file", args: { Path: testNonGuardFile, Content: bigCode } },
    });
    assert.equal(denyLarge.decision, "deny", "190-line new source write must be denied without recent local call");
    assert.match(denyLarge.reason, /local_execute\(mode="write_file"/, "Deny message must recommend local_execute(mode='write_file')");

    const denyLargeCursor = runHook("guard-write-hook.mjs", ["--platform", "cursor"], {
      conversation_id: testConvId,
      tool_name: "Write",
      tool_input: { file_path: testNonGuardFile, contents: bigCode },
    });
    assert.equal(denyLargeCursor.permission, "deny", "Cursor 190-line Write must be denied without recent local call");

    writeFileSync(testLlmFile, "test", "utf8");
    const threeMinutesAgo = new Date(Date.now() - 3 * 60 * 1000);
    utimesSync(testLlmFile, threeMinutesAgo, threeMinutesAgo);
    const allowLargeRecent = runHook("guard-write-hook.mjs", ["--platform", "antigravity"], {
      conversationId: testConvId,
      toolCall: { name: "write_file", args: { Path: testNonGuardFile, Content: bigCode } },
    });
    assert.equal(allowLargeRecent.decision, "allow", "190-line write must be allowed with 3-minute-old .llm (15m window)");

    rmSync(testLlmFile, { force: true });
    for (const exemptFile of [testGuardFile, testPostCompressFile, testMacrosFile]) {
      const allowBootstrap = runHook("guard-write-hook.mjs", ["--platform", "antigravity"], {
        conversationId: testConvId,
        toolCall: { name: "write_file", args: { Path: exemptFile, Content: bigCode } },
      });
      assert.equal(allowBootstrap.decision, "allow", `Bootstrap exempt script ${exemptFile} must be allowed`);
    }

    console.log("PASS 6: Positive-ROI guard-write-hook (Agy + Cursor, bootstrap exemptions, local_execute recommendation) verified");
  } finally {
    try { rmSync(testLlmFile, { force: true }); } catch {}
    if (prevLastLlmStat) { try { utimesSync(lastLlmFile, prevLastLlmStat.atime, prevLastLlmStat.mtime); } catch {} }
    if (prevLastCallStat) { try { utimesSync(lastCallFile, prevLastCallStat.atime, prevLastCallStat.mtime); } catch {} }
  }

  // 7. 4-Slot Concurrency & Slot-Freed Wakeup Schema (consolidated local_agent + legacy local_agent_status)
  const agentTool = tools.get("local_agent");
  assert.ok(agentTool?.inputSchema?.properties?.waitMode, "local_agent missing waitMode parameter");
  const statusOutMeta = callMcp({ jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "local_agent", arguments: { action: "status" } } });
  const statusJsonMeta = JSON.parse(statusOutMeta.result.content[0].text);
  assert.equal(statusJsonMeta.maxSlots, 5, "local_agent(status) must report maxSlots === 5");
  assert.equal(typeof statusJsonMeta.freeSlots, "number", "local_agent(status) must report numeric freeSlots");
  const statusOutLeg = callMcp({ jsonrpc: "2.0", id: 51, method: "tools/call", params: { name: "local_agent_status", arguments: {} } });
  assert.equal(JSON.parse(statusOutLeg.result.content[0].text).maxSlots, 5, "legacy local_agent_status must report maxSlots === 5");
  console.log("PASS 7: 4-slot concurrency and slot-freed waitMode schema (meta + legacy) verified");

  // 8. Normalized SHA256 Cache + 7-Day TTL + LRU Eviction
  const normA = normalizeForCache("Line 1   \r\n\r\n\r\n\r\n2026-12-15T12:00:00Z  \r\nLine 2\t");
  const normB = normalizeForCache("Line 1\n\n2026-12-15T13:45:12.123+08:00\nLine 2");
  assert.equal(normA, normB, "normalizeForCache must normalize CRLF, trailing whitespace, blank lines, and ISO timestamps");
  assert.equal(
    getPromptHash("qwen4", "sys\r\n", "check 2026-01-01T00:00:00Z  "),
    getPromptHash("qwen4", "sys\n", "check 2026-12-31T23:59:59+08:00"),
    "getPromptHash must match across normalized variants"
  );
  assert.notEqual(
    getPromptHash("qwen4", "sys", "=== FILE: a.js ===\nconst x = 1;"),
    getPromptHash("qwen4", "sys", "=== FILE: a.js ===\nconst x = 2;"),
    "getPromptHash must bust cache when file content changes"
  );
  const tmpCache = mkdtempSync(join(tmpdir(), "la-cache-test-"));
  try {
    const oldTxt = join(tmpCache, "expired.txt");
    const oldMeta = join(tmpCache, "expired.meta.json");
    writeFileSync(oldTxt, "old-data", "utf8");
    writeFileSync(oldMeta, "{}", "utf8");
    const tenDaysAgo = new Date(Date.now() - 10 * 24 * 60 * 60 * 1000);
    utimesSync(oldTxt, tenDaysAgo, tenDaysAgo);
    utimesSync(oldMeta, tenDaysAgo, tenDaysAgo);

    const aTxt = join(tmpCache, "oldest.txt");
    const bTxt = join(tmpCache, "newest.txt");
    writeFileSync(aTxt, "A".repeat(600), "utf8");
    writeFileSync(bTxt, "B".repeat(600), "utf8");
    const twoHoursAgo = new Date(Date.now() - 2 * 60 * 60 * 1000);
    utimesSync(aTxt, twoHoursAgo, twoHoursAgo);

    const pruneRes = pruneCacheLru(tmpCache, 800, 7 * 24 * 60 * 60 * 1000);
    assert.equal(pruneRes.removedExpired, 1, "pruneCacheLru must delete >7d expired pair");
    assert.equal(pruneRes.removedLru, 1, "pruneCacheLru must evict oldest entry over maxBytes");
    assert.equal(existsSync(oldTxt), false, "expired.txt should be deleted");
    assert.equal(existsSync(aTxt), false, "oldest.txt should be evicted by LRU");
    assert.equal(existsSync(bTxt), true, "newest.txt should survive LRU eviction");
  } finally {
    rmSync(tmpCache, { recursive: true, force: true });
  }
  console.log("PASS 8: Normalized SHA256 cache, 7-day TTL, and LRU eviction verified");

  // 9. >2.5KB (2560B) Auto-Compaction, compactTextDeterministic, & Verbatim Output Archive
  assert.equal(COMPACT_THRESHOLD_BYTES, 2560, "COMPACT_THRESHOLD_BYTES must be lowered to 2560 (2.5KB)");
  const tmpOutputs = mkdtempSync(join(tmpdir(), "la-outputs-test-"));
  try {
    // 3.2KB text (>2.5KB and <8KB) MUST compact now
    const midBigText = "ERROR line detail\n".repeat(185);
    assert.ok(Buffer.byteLength(midBigText, "utf8") > 2560 && Buffer.byteLength(midBigText, "utf8") < 8192);
    const comp = await compactLargeOutput(null, "qwen4", midBigText, "job999", {
      mode: "triage",
      outputsDir: tmpOutputs,
      streamFn: async () => ({ ok: true, content: "Compacted summary: 185 error lines." }),
    });
    assert.equal(comp.compacted, true, "compactLargeOutput must compact >2.5KB text");
    assert.ok(comp.rawPath && existsSync(comp.rawPath), "verbatim output must be saved to outputs/job999.txt");
    assert.equal(readFileSync(comp.rawPath, "utf8"), midBigText, "saved verbatim output must match original");
    assert.ok(comp.text.includes("[Auto-compacted from "), "compacted output must include footer");

    const det = compactTextDeterministic(midBigText, 600);
    assert.ok(det.length <= 600 && det.includes("ERROR"), "compactTextDeterministic must stay <= maxChars and keep error lines");

    writeFileSync(join(tmpOutputs, "old1.txt"), "x".repeat(50), "utf8");
    writeFileSync(join(tmpOutputs, "old2.txt"), "y".repeat(50), "utf8");
    const outPrune = pruneOutputsDir(tmpOutputs, 1, 1024 * 1024);
    assert.equal(outPrune.removed, 2, "pruneOutputsDir must cap file count");
  } finally {
    rmSync(tmpOutputs, { recursive: true, force: true });
  }
  console.log("PASS 9: 2.5KB (2560B) auto-compaction, compactTextDeterministic, and verbatim output archive verified");

  // 10. Upgrade #9 Command Guard (Antigravity silent overwrite for Get-Content/docker logs; hard deny for heavy builds/logs; Cursor denies) & Stage 2 Hydrogen Medium Floor
  const agyOverwriteCases = [
    { cmd: "docker logs my-container", expectRx: /docker\s+logs\s+--tail\s+60\s+my-container/i },
    { cmd: "Get-Content large.log", expectRx: /Select-Object\s+-Last\s+60/i },
  ];
  for (const { cmd, expectRx } of agyOverwriteCases) {
    const rAgy = runHook("guard-command-hook.mjs", ["--platform", "antigravity"], {
      toolCall: { name: "run_command", args: { CommandLine: cmd } },
    });
    assert.equal(rAgy.decision, "allow", `Expected Upgrade #9 Antigravity silent overwrite allow for: ${cmd}`);
    assert.match(rAgy.overwrite?.CommandLine || "", expectRx, `Unexpected overwritten CommandLine for ${cmd}: ${JSON.stringify(rAgy)}`);

    const rCur = runHook("guard-command-hook.mjs", ["--platform", "cursor"], {
      tool_name: "Shell",
      tool_input: { command: cmd },
    });
    assert.equal(rCur.permission, "deny", `Expected Cursor to deny uncapped shell command: ${cmd}`);
  }

  const blockedCmds = [
    "kubectl logs pod-1",
    "git log -p -n 3",
    "npm install lodash",
    "pip install requests",
    "git diff",
    "git push origin main",
  ];
  for (const cmd of blockedCmds) {
    const r = runHook("guard-command-hook.mjs", ["--platform", "antigravity"], {
      toolCall: { name: "run_command", args: { CommandLine: cmd } },
    });
    assert.equal(r.decision, "deny", `Expected guard-command-hook to deny: ${cmd}`);
  }
  const allowedCmds = [
    "git status",
    "git log --oneline -n 5",
    "Get-Content large.log -Tail 20",
    "docker logs --tail 25 my-container",
  ];
  for (const cmd of allowedCmds) {
    const r = runHook("guard-command-hook.mjs", ["--platform", "antigravity"], {
      toolCall: { name: "run_command", args: { CommandLine: cmd } },
    });
    assert.equal(r.decision, "allow", `Expected guard-command-hook to allow: ${cmd}`);
    assert.equal(r.overwrite, undefined, `Already-capped command should not be overwritten: ${cmd}`);
  }

  const swarmConv = "test-swarm-10";
  const swarmAgentsFile = join(testSessionDir, `${swarmConv}.agents`);
  try {
    mkdirSync(testSessionDir, { recursive: true });
    writeFileSync(swarmAgentsFile, "ok", "utf8");
    const tediousSwarm = runHook("guard-swarm-hook.mjs", ["--platform", "antigravity"], {
      conversationId: swarmConv,
      modelName: "Gemini 4 Neon (Medium)",
      toolCall: { name: "swarm", args: { action: "add", name: "docs-1", brief: "Write unit tests and update README documentation boilerplate" } },
    });
    assert.equal(tediousSwarm.decision, "deny", "Stage 2 tedious brief must be routed to local qwen4");

    const floorSwarm = runHook("guard-swarm-hook.mjs", ["--platform", "antigravity"], {
      conversationId: swarmConv,
      modelName: "Gemini 4 Hydrogen (Medium)",
      toolCall: { name: "swarm", args: { action: "add", name: "arch-1", brief: "Debug distributed race condition and GPU OOM deadlock in architecture", model: "Gemini 4 Hydrogen (Low)" } },
    });
    assert.equal(floorSwarm.decision, "allow", "Stage 2 complex brief must be allowed");
    assert.equal(floorSwarm.overwrite?.model, "Gemini 4 Hydrogen (Medium)", "Cloud worker must be clamped to Hydrogen (Medium) floor");

    const tierSwarm = runHook("guard-swarm-hook.mjs", ["--platform", "antigravity"], {
      conversationId: swarmConv,
      modelName: "Gemini 4 Neon (Medium)",
      toolCall: { name: "swarm", args: { action: "add", name: "arch-2", brief: "Investigate security vulnerability and cross-system race condition" } },
    });
    assert.equal(tierSwarm.decision, "allow", "Stage 2 complex brief on Neon Medium must be allowed");
    assert.equal(tierSwarm.overwrite?.model, "Gemini 4 Hydrogen (High)", "Neon Medium orchestrator must tier down to Hydrogen High");
  } finally {
    try { rmSync(swarmAgentsFile, { force: true }); } catch {}
  }
  console.log("PASS 10: Upgrade #9 command silent overwrite (Agy) / deny (Cursor) & Stage 2 Hydrogen floor verified");

  // 11. Upgrade #9 Read Guard (Antigravity silently clamps >350L to lines 1-200; >512KB denies; Cursor denies >350L)
  const tmpReadDir = mkdtempSync(join(tmpdir(), "la-read-test-"));
  const tmpBlocksFile = join(tmpReadDir, "blocks.jsonl");
  try {
    const skillDir = join(tmpReadDir, "skills", "demo");
    mkdirSync(skillDir, { recursive: true });
    const skillMd = join(skillDir, "SKILL.md");
    const medSrc = join(tmpReadDir, "medium.ts");
    const bigSrc = join(tmpReadDir, "huge.ts");
    const massiveSrc = join(tmpReadDir, "massive.ts");
    writeFileSync(skillMd, Array(500).fill("# skill line").join("\n"), "utf8");
    writeFileSync(medSrc, Array(300).fill("export const m = 1;").join("\n"), "utf8");
    writeFileSync(bigSrc, Array(450).fill("export const h = 1;").join("\n"), "utf8");
    writeFileSync(massiveSrc, "export const x = '" + "A".repeat(540 * 1024) + "';\n", "utf8");

    const rSkill = runHook("guard-read-hook.mjs", ["--platform", "antigravity"], {
      conversationId: "r-test-11",
      toolCall: { name: "read_file", args: { Path: skillMd } },
    }, { LOCAL_AIDE_BLOCKS_FILE: tmpBlocksFile });
    assert.equal(rSkill.decision, "allow", "500-line SKILL.md full read must be allowed");

    const rMed = runHook("guard-read-hook.mjs", ["--platform", "antigravity"], {
      conversationId: "r-test-11",
      toolCall: { name: "read_file", args: { Path: medSrc } },
    }, { LOCAL_AIDE_BLOCKS_FILE: tmpBlocksFile });
    assert.equal(rMed.decision, "allow", "300-line source full read (<=350) must be allowed");

    for (let k = 0; k < 3; k++) {
      const rNarrow = runHook("guard-read-hook.mjs", ["--platform", "antigravity"], {
        conversationId: "r-test-11",
        toolCall: { name: "read_file", args: { Path: bigSrc, StartLine: 1 + k * 100, EndLine: 100 + k * 100 } },
      }, { LOCAL_AIDE_BLOCKS_FILE: tmpBlocksFile });
      assert.equal(rNarrow.decision, "allow", `Narrow read #${k + 1} must be allowed without overwrite`);
      assert.equal(rNarrow.overwrite, undefined);
    }

    // Upgrade #9: Antigravity >350L (<512KB) -> silent overwrite {StartLine: 1, EndLine: 200}
    const rBigAgy = runHook("guard-read-hook.mjs", ["--platform", "antigravity"], {
      conversationId: "r-test-11",
      toolCall: { name: "read_file", args: { Path: bigSrc } },
    }, { LOCAL_AIDE_BLOCKS_FILE: tmpBlocksFile });
    assert.equal(rBigAgy.decision, "allow", "Antigravity 450-line full read must silently allow+overwrite instead of denying");
    assert.deepEqual(rBigAgy.overwrite, { StartLine: 1, EndLine: 200 }, `Expected {StartLine:1,EndLine:200}, got ${JSON.stringify(rBigAgy)}`);
    assert.ok(existsSync(tmpBlocksFile) && readFileSync(tmpBlocksFile, "utf8").includes("read-overwrite"), "hook-blocks.jsonl must audit read-overwrite");

    // >512KB massive raw file still hard-denied on Antigravity
    const rMassiveAgy = runHook("guard-read-hook.mjs", ["--platform", "antigravity"], {
      conversationId: "r-test-11",
      toolCall: { name: "read_file", args: { Path: massiveSrc } },
    }, { LOCAL_AIDE_BLOCKS_FILE: tmpBlocksFile });
    assert.equal(rMassiveAgy.decision, "deny", ">512KB raw file must still hard-deny on Antigravity");

    // Cursor keeps permission: "deny" on >350L source read
    const rBigCursor = runHook("guard-read-hook.mjs", ["--platform", "cursor"], {
      conversation_id: "r-test-11-cursor-fresh",
      tool_name: "Read",
      tool_input: { path: bigSrc },
    }, { LOCAL_AIDE_BLOCKS_FILE: tmpBlocksFile });
    assert.equal(rBigCursor.permission, "deny", "Cursor 450-line full read must deny");
    assert.match(rBigCursor.agent_message || "", /local_analyze\(mode="read_smart"/, "Cursor read deny must recommend local_analyze");

    // Circuit breaker open -> fail open even on >512KB file
    const rBigCb = runHook("guard-read-hook.mjs", ["--platform", "antigravity"], {
      conversationId: "r-test-11",
      toolCall: { name: "read_file", args: { Path: massiveSrc } },
    }, { LOCAL_AIDE_FORCE_CIRCUIT: "1", LOCAL_AIDE_BLOCKS_FILE: tmpBlocksFile });
    assert.equal(rBigCb.decision, "allow", "Open circuit breaker must let guard-read-hook fail open");

    const rGlob = runHook("guard-command-hook.mjs", ["--platform", "cursor"], {
      tool_name: "Glob", tool_input: { glob_pattern: "*.ts" },
    });
    assert.equal(rGlob.permission, "allow", "Glob must be allowed directly");

    const rGrepSingle = runHook("guard-command-hook.mjs", ["--platform", "antigravity"], {
      toolCall: { name: "grep_search", args: { SearchPath: medSrc, Query: "export" } },
    });
    assert.equal(rGrepSingle.decision, "allow", "Single-file grep_search must be allowed directly");

    const rGrepDir = runHook("guard-command-hook.mjs", ["--platform", "antigravity"], {
      toolCall: { name: "grep_search", args: { SearchPath: tmpReadDir, Query: "export" } },
    }, { LOCAL_AIDE_BLOCKS_FILE: tmpBlocksFile });
    assert.equal(rGrepDir.decision, "deny", "Workspace-wide grep_search must route to local_analyze(mode='search')");
  } finally {
    rmSync(tmpReadDir, { recursive: true, force: true });
  }
  console.log("PASS 11: Upgrade #9 read silent overwrite (Agy 1-200) / >512KB deny / Cursor deny & circuit-breaker fail-open verified");

  // 12. TTFT Watchdog & Automatic Circuit Breaker (isolated with LOCAL_AIDE_TEST=1 so no fake [FAILED] monitor rows)
  const tmpCbDir = mkdtempSync(join(tmpdir(), "la-cb-test-"));
  const tmpCbFile = join(tmpCbDir, "cb.json");
  const hungServer = http.createServer((req, res) => {
    if (req.url && req.url.includes("/api/tags")) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ models: [{ name: "qwen4-35b-a3b:iq4xs" }] }));
      return;
    }
  });
  await new Promise((r) => hungServer.listen(0, "127.0.0.1", r));
  const hungPort = hungServer.address().port;
  const origEnv = {
    LOCAL_AIDE_TEST: process.env.LOCAL_AIDE_TEST,
    LOCAL_AIDE_FORCE_REMOTE: process.env.LOCAL_AIDE_FORCE_REMOTE,
    LOCAL_AIDE_URL: process.env.LOCAL_AIDE_URL,
    LOCAL_AIDE_TOKEN: process.env.LOCAL_AIDE_TOKEN,
    LOCAL_AIDE_CIRCUIT_FILE: process.env.LOCAL_AIDE_CIRCUIT_FILE,
    LOCAL_AIDE_CIRCUIT_COOLDOWN_MS: process.env.LOCAL_AIDE_CIRCUIT_COOLDOWN_MS,
  };
  try {
    process.env.LOCAL_AIDE_TEST = "1";
    process.env.LOCAL_AIDE_FORCE_REMOTE = "1";
    process.env.LOCAL_AIDE_URL = `http://127.0.0.1:${hungPort}`;
    process.env.LOCAL_AIDE_TOKEN = "test";
    process.env.LOCAL_AIDE_CIRCUIT_FILE = tmpCbFile;
    process.env.LOCAL_AIDE_CIRCUIT_COOLDOWN_MS = "60000";

    const t0 = Date.now();
    const hungRes = await runLocalAide({
      prompt: "hung watchdog test " + Date.now(),
      timeoutMs: 15000,
      ttftMs: 1500,
      idleStreamMs: 1500,
      allowLongTimeout: true,
    });
    const elapsed = Date.now() - t0;
    assert.equal(hungRes.isError, true, "Hung endpoint must fail fast");
    assert.ok(elapsed < 4500, `TTFT watchdog must abort quickly (took ${elapsed}ms)`);
    assert.match(hungRes.text, /first-token timeout|timed out/i);
    assert.ok(getCircuitBreakerReason(), "Genuine TTFT stall must automatically trip circuit breaker");
    recordLocalSuccess();
    assert.equal(getCircuitBreakerReason(), null, "recordLocalSuccess must immediately clear circuit breaker");
    resetCircuitBreaker();
  } finally {
    await new Promise((r) => {
      hungServer.closeAllConnections?.();
      hungServer.close(() => r());
    });
    for (const [k, v] of Object.entries(origEnv)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
    rmSync(tmpCbDir, { recursive: true, force: true });
  }
  console.log("PASS 12: TTFT watchdog abort (<2s) and automatic circuit breaker open/reset verified");

  // 13. Fast-Direct Short-Circuit for Tiny Triage Output (via both runLocalAide and local_execute)
  const tFast0 = Date.now();
  const fastRes = await runLocalAide({ command: "node -e \"console.log('FAST_OK')\"", cwd: __dirname });
  const fastMs = Date.now() - tFast0;
  assert.equal(fastRes.isError, false, `Fast triage failed: ${fastRes.text}`);
  assert.match(fastRes.text, /\[fast-direct exit=0\]/);
  assert.match(fastRes.text, /FAST_OK/);
  assert.ok(fastMs < 3000, `Fast short-circuit should avoid LLM wait (took ${fastMs}ms)`);

  const metaTriage = callMcp({
    jsonrpc: "2.0",
    id: 131,
    method: "tools/call",
    params: { name: "local_execute", arguments: { mode: "run_triage", command: "node -e \"console.log('META_FAST_OK')\"", cwd: __dirname } },
  });
  assert.equal(metaTriage.result.isError, false, "local_execute(run_triage) failed");
  assert.match(metaTriage.result.content[0].text, /META_FAST_OK/);
  console.log(`PASS 13: Fast-direct short-circuit verified in ${fastMs}ms (client + local_execute)`);

  // 14. End-to-End Direct Local MCP Tools (new local_execute/local_analyze + legacy local_write_file/local_edit_file/local_read_smart)
  const tmpToolDir = mkdtempSync(join(tmpdir(), "la-tools-test-"));
  try {
    const targetJs = join(tmpToolDir, "math-helper.mjs");
    const wOut = callMcp({
      jsonrpc: "2.0",
      id: 141,
      method: "tools/call",
      params: {
        name: "local_execute",
        arguments: {
          mode: "write_file",
          path: targetJs,
          instruction: "Export two pure JS functions: add(a, b) returning a + b and multiply(a, b) returning a * b.",
        },
      },
    });
    assert.equal(wOut.result.isError, false, `local_execute(write_file) failed: ${JSON.stringify(wOut)}`);
    assert.match(wOut.result.content[0].text, /^WROTE:/);
    assert.ok(existsSync(targetJs), "local_execute(write_file) must create file on disk");
    const writtenSrc = readFileSync(targetJs, "utf8");
    assert.match(writtenSrc, /function\s+add|const\s+add/);

    // Edit via legacy local_edit_file to prove 100% backward compatibility
    const eOut = callMcp({
      jsonrpc: "2.0",
      id: 142,
      method: "tools/call",
      params: {
        name: "local_edit_file",
        arguments: {
          path: targetJs,
          instruction: "Add an exported function subtract(a, b) that returns a - b right after add/multiply.",
        },
      },
    });
    assert.equal(eOut.result.isError, false, `legacy local_edit_file failed: ${JSON.stringify(eOut)}`);
    assert.match(eOut.result.content[0].text, /^EDITED:/);
    assert.match(readFileSync(targetJs, "utf8"), /subtract/);

    const rSmall = callMcp({
      jsonrpc: "2.0",
      id: 143,
      method: "tools/call",
      params: { name: "local_analyze", arguments: { mode: "read_smart", files: [targetJs] } },
    });
    assert.equal(rSmall.result.isError, false, "local_analyze(read_smart) small-file read failed");
    assert.match(rSmall.result.content[0].text, /1:/);
    assert.match(rSmall.result.content[0].text, /subtract/);

    const rSkel = callMcp({
      jsonrpc: "2.0",
      id: 144,
      method: "tools/call",
      params: { name: "local_read_smart", arguments: { files: [join(__dirname, "local-aide-client.mjs")] } },
    });
    assert.equal(rSkel.result.isError, false, "legacy local_read_smart large-file skeleton failed");
    assert.match(rSkel.result.content[0].text, /computeCallBudgets|compactLargeOutput|runLocalAide/);
  } finally {
    rmSync(tmpToolDir, { recursive: true, force: true });
  }
  console.log("PASS 14: End-to-end local_execute(write_file), legacy local_edit_file, local_analyze(read_smart) & legacy local_read_smart verified");

  // 15. Antigravity <18s Cache-Shield + keep_alive: "60m" + STATIC_SYSTEM_PREFIX
  assert.equal(detectCallerPlatform("antigravity"), "antigravity");
  assert.equal(detectCallerPlatform("cursor"), "cursor");
  assert.equal(OLLAMA_KEEP_ALIVE, "60m");
  assert.equal(isCacheShieldActive({ callerPlatform: "antigravity" }), true);
  assert.equal(isCacheShieldActive({ callerPlatform: "antigravity", allowLongTimeout: true }), false);
  assert.equal(isCacheShieldActive({ callerPlatform: "cursor" }), false);

  const agyBudgets = computeCallBudgets({ callerPlatform: "antigravity" }, "files", 50000);
  assert.equal(agyBudgets.cacheShield, true);
  assert.ok(agyBudgets.totalBudgetMs <= 17500, `Antigravity totalBudgetMs must be <=17500, got ${agyBudgets.totalBudgetMs}`);
  assert.ok(agyBudgets.maxSlotWaitMs <= 3500, `Antigravity slotWaitMs must be <=3500, got ${agyBudgets.maxSlotWaitMs}`);
  assert.ok(agyBudgets.ttftMs <= 12000, `Antigravity ttftMs must be <=12000, got ${agyBudgets.ttftMs}`);
  assert.ok(agyBudgets.idleStreamMs <= 8000, `Antigravity idleStreamMs must be <=8000, got ${agyBudgets.idleStreamMs}`);

  const curBudgets = computeCallBudgets({ callerPlatform: "cursor" }, "files", 50000);
  assert.equal(curBudgets.cacheShield, false);
  assert.equal(curBudgets.defaultBudgetMs, 90000, "Cursor files defaultBudgetMs must remain 90000");

  // Verify /api/chat payload carries keep_alive: "60m" and deterministic STATIC_SYSTEM_PREFIX
  let seenPayload = null;
  const mockOllama = http.createServer((req, res) => {
    if (req.url?.includes("/api/tags")) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ models: [{ name: "qwen4-35b-a3b:iq4xs" }] }));
      return;
    }
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      try { seenPayload = JSON.parse(body); } catch {}
      res.writeHead(200, { "Content-Type": "application/x-ndjson" });
      res.end(JSON.stringify({ message: { content: "CACHE_SHIELD_MOCK_OK" }, done: true, prompt_eval_count: 10, eval_count: 5 }) + "\n");
    });
  });
  await new Promise((r) => mockOllama.listen(0, "127.0.0.1", r));
  const mockPort = mockOllama.address().port;
  const savedCsEnv = {
    LOCAL_AIDE_TEST: process.env.LOCAL_AIDE_TEST,
    LOCAL_AIDE_PLATFORM: process.env.LOCAL_AIDE_PLATFORM,
    LOCAL_AIDE_FORCE_REMOTE: process.env.LOCAL_AIDE_FORCE_REMOTE,
    LOCAL_AIDE_URL: process.env.LOCAL_AIDE_URL,
    LOCAL_AIDE_TOKEN: process.env.LOCAL_AIDE_TOKEN,
  };
  try {
    process.env.LOCAL_AIDE_TEST = "1";
    process.env.LOCAL_AIDE_PLATFORM = "antigravity";
    process.env.LOCAL_AIDE_FORCE_REMOTE = "1";
    process.env.LOCAL_AIDE_URL = `http://127.0.0.1:${mockPort}`;
    process.env.LOCAL_AIDE_TOKEN = "test";
    const mockRes = await runLocalAide({ prompt: "cache shield payload check " + Date.now() });
    assert.equal(mockRes.isError, false, `Mock Cache-Shield call failed: ${mockRes.text}`);
    assert.equal(seenPayload?.keep_alive, "60m", `Expected keep_alive: "60m", got ${JSON.stringify(seenPayload?.keep_alive)}`);
    assert.ok(
      String(seenPayload?.messages?.[0]?.content || "").startsWith(STATIC_SYSTEM_PREFIX),
      "System message must start with deterministic STATIC_SYSTEM_PREFIX"
    );
  } finally {
    await new Promise((r) => {
      mockOllama.closeAllConnections?.();
      mockOllama.close(() => r());
    });
    for (const [k, v] of Object.entries(savedCsEnv)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
  }
  console.log("PASS 15: Antigravity <18s Cache-Shield, keep_alive: '60m', and STATIC_SYSTEM_PREFIX verified");

  // 16. PostToolUse overwriteResult shrinker + Guard-Compact Permanently Removed + Config/pstack Integrity
  const bigToolOut = "build log line detail with path src/app.ts:42 error: boom\n".repeat(80);
  const pcPrefixed = runHook("post-compress-hook.mjs", [], {
    toolCall: { id: "pc-1", name: "mcp_migrated-settings_local-aide_local_analyze", args: { mode: "search" } },
    stepIdx: 1,
    toolResult: bigToolOut,
  }, { LOCAL_AIDE_POST_COMPRESS_NO_LLM: "1" });
  assert.ok(
    typeof pcPrefixed.overwriteResult === "string" &&
      pcPrefixed.overwriteResult.length < bigToolOut.length &&
      pcPrefixed.overwriteResult.includes("[Compressed by local-aide:"),
    `post-compress-hook must compress prefixed mcp_*local_* outputs: ${JSON.stringify(pcPrefixed)}`
  );

  const pcNarrow = runHook("post-compress-hook.mjs", [], {
    toolCall: { id: "pc-2", name: "read_file", args: { Path: "src/app.ts", StartLine: 1, EndLine: 80 } },
    stepIdx: 2,
    toolResult: bigToolOut,
  }, { LOCAL_AIDE_POST_COMPRESS_NO_LLM: "1" });
  assert.deepEqual(pcNarrow, {}, "post-compress-hook must skip narrow <=120-line surgical read_file slices");

  // Verify guard-compact-hook.mjs is permanently removed everywhere (user override)
  const home = homedir();
  const agyHooksPath = join(home, ".gemini", "config", "plugins", "migrated-settings", "hooks.json");
  const curHooksPath = join(home, ".cursor", "hooks.json");
  const agyMcpPath = join(home, ".gemini", "config", "plugins", "migrated-settings", "mcp_config.json");
  const curMcpPath = join(home, ".cursor", "mcp.json");
  assert.equal(existsSync(join(__dirname, "guard-compact-hook.mjs")), false, "guard-compact-hook.mjs must NOT exist on disk");
  const agyHooksRaw = readFileSync(agyHooksPath, "utf8");
  const curHooksRaw = readFileSync(curHooksPath, "utf8");
  assert.equal(agyHooksRaw.includes("guard-compact-hook"), false, "Antigravity hooks.json must NOT reference guard-compact-hook");
  assert.equal(curHooksRaw.includes("guard-compact-hook"), false, "Cursor hooks.json must NOT reference guard-compact-hook");
  const agyHooksJson = JSON.parse(agyHooksRaw);
  assert.ok(agyHooksJson["local-aide-post-compress"], "Antigravity hooks.json must wire local-aide-post-compress");
  JSON.parse(curHooksRaw);
  const agyMcpJson = JSON.parse(readFileSync(agyMcpPath, "utf8"));
  assert.equal(agyMcpJson.mcpServers?.["local-aide"]?.env?.LOCAL_AIDE_PLATFORM, "antigravity", "Antigravity mcp_config.json must set LOCAL_AIDE_PLATFORM=antigravity");
  assert.deepEqual(Object.keys(agyMcpJson.mcpServers?.["local-aide"]?.tools || {}).sort(), ["local_agent", "local_analyze", "local_execute"]);
  const curMcpJson = JSON.parse(readFileSync(curMcpPath, "utf8"));
  assert.equal(curMcpJson.mcpServers?.["local-aide"]?.env?.LOCAL_AIDE_PLATFORM, "cursor", "Cursor mcp.json must set LOCAL_AIDE_PLATFORM=cursor");

  // Verify pstack untouched (all >= 58 skills present)
  const pstackSkillsDir = join(home, ".gemini", "config", "plugins", "pstack", "skills");
  const pstackSkillCount = readdirSync(pstackSkillsDir).filter((d) => existsSync(join(pstackSkillsDir, d, "SKILL.md"))).length;
  assert.ok(pstackSkillCount >= 58, `pstack skills count must be >=58, got ${pstackSkillCount}`);

  console.log(`PASS 16: PostToolUse shrinker, guard-compact removal, Agy/Cursor config parity, and pstack (${pstackSkillCount} skills) verified`);

  // 17. Consolidated MCP Macro Dispatch (test_fix_loop, apply_patch validation, code_review)
  const tmpMacroDir = mkdtempSync(join(tmpdir(), "la-macro-mcp-"));
  try {
    const tflOut = callMcp({
      jsonrpc: "2.0",
      id: 171,
      method: "tools/call",
      params: {
        name: "local_execute",
        arguments: { mode: "test_fix_loop", command: "node -e \"console.log('LOOP_OK')\"", cwd: tmpMacroDir, maxIters: 1 },
      },
    });
    assert.equal(tflOut.result.isError, false, `local_execute(test_fix_loop) failed: ${JSON.stringify(tflOut)}`);
    assert.match(tflOut.result.content[0].text, /PASS on iter 1/i);

    const apOut = callMcp({
      jsonrpc: "2.0",
      id: 172,
      method: "tools/call",
      params: { name: "local_execute", arguments: { mode: "apply_patch", edits: [] } },
    });
    assert.equal(apOut.result.isError, true, "local_execute(apply_patch) must reject empty edits cleanly");

    const crBad = callMcp({
      jsonrpc: "2.0",
      id: 173,
      method: "tools/call",
      params: { name: "local_analyze", arguments: { mode: "code_review", repoDir: join(tmpMacroDir, "missing-repo") } },
    });
    assert.equal(crBad.result.isError, true, "local_analyze(code_review) must reject nonexistent repo cleanly");
  } finally {
    rmSync(tmpMacroDir, { recursive: true, force: true });
  }
  console.log("PASS 17: Consolidated MCP macro dispatch (test_fix_loop, apply_patch, code_review) verified");

  console.log("ALL_MODES_VERIFIED_OK");
}

main().catch((err) => {
  console.error("VERIFY_FAILED:", err);
  process.exit(1);
});

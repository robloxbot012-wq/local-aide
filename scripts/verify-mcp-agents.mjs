import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const UNIT_ONLY = process.argv.includes("--unit-only");
const node = process.execPath;
const mcp = join(__dirname, "local-aide-mcp.mjs");
const testStateDir = mkdtempSync(join(tmpdir(), "mcp-agent-state-"));
const agentsDir = join(testStateDir, "agents");

function assert(cond, msg) {
  if (!cond) {
    console.error("FAIL:", msg);
    process.exit(1);
  }
}

function rpc(reqs, extraEnv = {}) {
  const raw = execFileSync(node, [mcp], {
    input: reqs.map((r) => JSON.stringify(r)).join("\n") + "\n",
    encoding: "utf8",
    timeout: 65000,
    env: {
      ...process.env,
      LOCAL_AIDE_TEST: "1",
      LOCAL_AIDE_STATE_DIR: testStateDir,
      LOCAL_AIDE_IGNORE_QUIET: "1",
      ...extraEnv,
    },
  });
  return raw
    .trim()
    .split(/\r?\n/)
    .filter(Boolean)
    .map((l) => JSON.parse(l));
}

const ws = mkdtempSync(join(tmpdir(), "mcp-agent-test-"));
const diagJobId = `la-verify-diag-${Date.now().toString(36)}`;
const diagJobFile = join(agentsDir, `${diagJobId}.json`);

try {
  writeFileSync(join(ws, "hello.txt"), "hello world\n", "utf8");
  writeFileSync(join(ws, "sample.mjs"), "export function greet(name) { return `hi ${name}`; }\n", "utf8");
  mkdirSync(agentsDir, { recursive: true });
  writeFileSync(
    diagJobFile,
    JSON.stringify({
      jobId: diagJobId,
      label: "local-1",
      name: "diag-check",
      status: "error",
      step: 60,
      maxSteps: 60,
      lastAction: "step 60/60: search missing",
      filesChanged: [],
      tokensPerSec: 42.1,
      summary: "",
      error: "Reached maxSteps (60) without calling finish()",
      lastToolError: "search: (no matches)",
      recentActions: [
        "step 53: search missing -> err/empty",
        "step 54: search missing -> loop-blocked",
        "step 55: list_dir . -> ok",
        "step 56: read_file README.md -> ok",
        "step 57: search missing -> loop-blocked",
        "step 58: search missing -> loop-blocked",
        "step 59: search missing -> loop-blocked",
        "step 60: search missing -> loop-blocked",
      ],
    }),
    "utf8"
  );

  // 1. tools/list consolidated 3-meta-tool schema checks + both new & legacy status/skeleton/repomap dispatch
  const [, listResp, metaStatusResp, legacyStatusResp, metaSkelResp, legacySkelResp, metaMapResp, legacyMapResp, unknownResp] = rpc([
    { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
    { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} },
    {
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: { name: "local_agent", arguments: { action: "status", jobIds: [diagJobId] } },
    },
    {
      jsonrpc: "2.0",
      id: 4,
      method: "tools/call",
      params: { name: "local_agent_status", arguments: { jobIds: [diagJobId] } },
    },
    {
      jsonrpc: "2.0",
      id: 5,
      method: "tools/call",
      params: { name: "local_analyze", arguments: { mode: "skeleton", files: [join(ws, "sample.mjs")] } },
    },
    {
      jsonrpc: "2.0",
      id: 6,
      method: "tools/call",
      params: { name: "local_skeleton", arguments: { files: [join(ws, "sample.mjs")] } },
    },
    {
      jsonrpc: "2.0",
      id: 7,
      method: "tools/call",
      params: { name: "local_analyze", arguments: { mode: "repomap", dir: ws } },
    },
    {
      jsonrpc: "2.0",
      id: 8,
      method: "tools/call",
      params: { name: "local_repomap", arguments: { dir: ws } },
    },
    {
      jsonrpc: "2.0",
      id: 9,
      method: "tools/call",
      params: { name: "nonexistent_tool", arguments: {} },
    },
  ]);

  const tools = listResp?.result?.tools || [];
  const toolNames = tools.map((t) => t.name);
  const toolsJsonBytes = Buffer.byteLength(JSON.stringify(tools), "utf8");
  assert(
    toolNames.length === 3 &&
      toolNames.includes("local_analyze") &&
      toolNames.includes("local_execute") &&
      toolNames.includes("local_agent"),
    `Expected exactly 3 consolidated MCP meta-tools (local_analyze, local_execute, local_agent), got ${toolNames.length}: ${toolNames.join(",")}`
  );
  assert(toolsJsonBytes <= 3800, `Expected consolidated tools JSON <= 3800B, got ${toolsJsonBytes}B`);

  const analyzeTool = tools.find((t) => t.name === "local_analyze");
  assert(analyzeTool?.annotations?.readOnlyHint === true, "local_analyze must declare annotations.readOnlyHint === true");
  const analyzeModes = analyzeTool?.inputSchema?.properties?.mode?.enum || [];
  for (const m of ["prompt", "files", "read_smart", "skeleton", "repomap", "search", "diff", "compact", "investigate", "code_review"]) {
    assert(analyzeModes.includes(m), `local_analyze missing mode: ${m}`);
  }

  const executeTool = tools.find((t) => t.name === "local_execute");
  const executeModes = executeTool?.inputSchema?.properties?.mode?.enum || [];
  for (const m of ["run_triage", "write_file", "edit_file", "apply_patch", "test_fix_loop", "git"]) {
    assert(executeModes.includes(m), `local_execute missing mode: ${m}`);
  }

  const agentTool = tools.find((t) => t.name === "local_agent");
  const agentActions = agentTool?.inputSchema?.properties?.action?.enum || [];
  for (const a of ["start", "status", "wait", "swarm"]) {
    assert(agentActions.includes(a), `local_agent missing action: ${a}`);
  }
  const maxStepsDesc = agentTool?.inputSchema?.properties?.tasks?.items?.properties?.maxSteps?.description || "";
  assert(maxStepsDesc.includes("60"), `Expected local_agent maxSteps schema to mention 60, got: ${maxStepsDesc}`);
  assert((agentTool?.description || "").includes("5"), `Expected local_agent description to mention 5 parallel slots`);
  assert(Boolean(agentTool?.inputSchema?.properties?.waitMode), `Expected local_agent schema to expose waitMode`);

  for (const [label, resp] of [["local_agent(status)", metaStatusResp], ["legacy local_agent_status", legacyStatusResp]]) {
    const statusPayload = JSON.parse(resp.result.content[0].text);
    const diagAgent = statusPayload.agents?.[0];
    assert(statusPayload.maxSlots === 5, `${label}: expected maxSlots === 5`);
    assert(diagAgent?.jobId === diagJobId, `${label}: expected diag agent ${diagJobId}, got ${JSON.stringify(diagAgent)}`);
    assert(diagAgent.lastToolError === "search: (no matches)", `${label}: expected lastToolError surfaced`);
    assert(
      Array.isArray(diagAgent.recentActions) && diagAgent.recentActions.length === 6 && diagAgent.recentActions[5].includes("step 60"),
      `${label}: expected recentActions capped to last 6`
    );
  }

  assert(!metaSkelResp.result.isError && metaSkelResp.result.content[0].text.includes("greet"), "local_analyze(skeleton) failed");
  assert(!legacySkelResp.result.isError && legacySkelResp.result.content[0].text.includes("greet"), "legacy local_skeleton failed");
  assert(!metaMapResp.result.isError && metaMapResp.result.content[0].text.includes("sample.mjs"), "local_analyze(repomap) failed");
  assert(!legacyMapResp.result.isError && legacyMapResp.result.content[0].text.includes("sample.mjs"), "legacy local_repomap failed");
  assert(unknownResp?.error?.code === -32601, `Expected -32601 for unknown tool, got ${JSON.stringify(unknownResp)}`);

  console.log(`MCP offline schema & diagnostics verified (3 meta-tools, ${toolsJsonBytes}B <= 3800B, legacy dispatch parity, maxSteps=60, lastToolError + recentActions[6]).`);
  if (UNIT_ONLY) {
    console.log("MCP_AGENTS_UNIT_VERIFIED_OK");
    process.exit(0);
  }

  // 2. Live consolidated local_agent(action="start") + local_agent(action="wait")
  const t0 = Date.now();
  const [, startResp] = rpc([
    { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
    {
      jsonrpc: "2.0",
      id: 2,
      method: "tools/call",
      params: {
        name: "local_agent",
        arguments: {
          action: "start",
          tasks: [
            {
              name: "hello-reader-meta",
              prompt: "Read hello.txt and immediately call finish(summary) with its exact content.",
              owns: [],
              workspace: ws,
              maxSteps: 6,
            },
          ],
        },
      },
    },
  ]);
  const startMs = Date.now() - t0;

  assert(startMs < 3000, `local_agent(start) took too long (${startMs}ms)`);
  assert(!startResp.result.isError, `local_agent(start) error: ${startResp.result.content[0].text}`);
  const started = JSON.parse(startResp.result.content[0].text);
  assert(started.jobIds.length === 1, `Expected 1 jobId, got ${JSON.stringify(started)}`);
  assert(started.agents?.[0]?.maxSteps === 6, `Expected explicit maxSteps=6 preserved, got ${JSON.stringify(started.agents?.[0])}`);

  const [, waitResp] = rpc([
    { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
    {
      jsonrpc: "2.0",
      id: 2,
      method: "tools/call",
      params: { name: "local_agent", arguments: { action: "wait", jobIds: started.jobIds, timeoutSec: 45 } },
    },
  ]);
  const waited = JSON.parse(waitResp.result.content[0].text);
  const firstAgent = Array.isArray(waited) ? waited[0] : waited.agents?.[0];
  assert(firstAgent?.status === "done", `Expected done from local_agent(wait), got ${JSON.stringify(waited)}`);

  // 3. Live legacy local_agent_start + local_agent_wait backward compatibility
  const [, legStartResp] = rpc([
    { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
    {
      jsonrpc: "2.0",
      id: 2,
      method: "tools/call",
      params: {
        name: "local_agent_start",
        arguments: {
          tasks: [
            {
              name: "hello-reader-legacy",
              prompt: "Read hello.txt and immediately call finish(summary) with its exact content.",
              owns: [],
              workspace: ws,
              maxSteps: 6,
            },
          ],
        },
      },
    },
  ]);
  assert(!legStartResp.result.isError, `legacy local_agent_start error: ${legStartResp.result.content[0].text}`);
  const legStarted = JSON.parse(legStartResp.result.content[0].text);
  const [, legWaitResp] = rpc([
    { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
    {
      jsonrpc: "2.0",
      id: 2,
      method: "tools/call",
      params: { name: "local_agent_wait", arguments: { jobIds: legStarted.jobIds, timeoutSec: 45 } },
    },
  ]);
  const legWaited = JSON.parse(legWaitResp.result.content[0].text);
  const legAgent = Array.isArray(legWaited) ? legWaited[0] : legWaited.agents?.[0];
  assert(legAgent?.status === "done", `Expected done from legacy local_agent_wait, got ${JSON.stringify(legWaited)}`);

  console.log(`MCP 3 meta-tools (${toolsJsonBytes}B) + legacy agent dispatch verified; start=${startMs}ms; summary: ${firstAgent.summary}`);
  console.log("MCP_AGENTS_VERIFIED_OK");
} finally {
  try { unlinkSync(diagJobFile); } catch {}
  rmSync(ws, { recursive: true, force: true });
}

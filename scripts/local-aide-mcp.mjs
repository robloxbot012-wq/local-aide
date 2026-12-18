import { execFileSync, spawn } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, extname, join, relative, resolve } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { runLocalAide } from "./local-aide-client.mjs";
import {
  runLocalApplyPatch,
  runLocalCodeReview,
  runLocalInvestigate,
  runLocalTestFixLoop,
} from "./local-macros.mjs";
import { applyTextPatches } from "./patch-utils.mjs";
import {
  detectCallerPlatform,
  getCallerTag,
  getMachineName,
  httpRequestJson,
  isTestIsolated,
  resolveMonitorEndpoint,
  resolveStateDir,
  setDetectedMcpClientName,
  writeFileAtomic,
} from "./runtime-config.mjs";
import { getLocalAiDisabledReason } from "./training-guard.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, "..");
const STATE_DIR = resolveStateDir();
const LAST_CALL_FILE = join(STATE_DIR, "last-call.txt");
const LAST_SWARM_FILE = join(STATE_DIR, "last-swarm.txt");
const LAST_AGENTS_FILE = join(STATE_DIR, "last-agents.txt");
const AGENTS_DIR = join(STATE_DIR, "agents");
const RUNNER_SCRIPT = join(__dirname, "local-agent-runner.mjs");
const CONFIG_PATH = join(ROOT_DIR, "swarm-config.json");
const USAGE_LOG_FILE = join(STATE_DIR, "usage.log");
const TELEMETRY_FILE = join(STATE_DIR, "telemetry.jsonl");
const MAX_SKELETON_BYTES = 2 * 1024 * 1024;
const MAX_LOCAL_OUTPUT_BYTES = 3072;

const SENSITIVE_WRITE_PATH_RX = /(?:^|[\\/])(?:\.ssh|\.gnupg|\.aws|\.git[\\/]hooks)(?:[\\/]|$)|^[a-z]:[\\/]windows(?:[\\/]|$)|^\/(?:etc|bin|sbin|usr|boot|sys|proc)(?:\/|$)/i;

function isSensitiveWritePath(targetPath) {
  const abs = resolve(String(targetPath || ""));
  return SENSITIVE_WRITE_PATH_RX.test(abs);
}

function assertSafeGitRef(name, label) {
  const val = String(name || "").trim();
  if (!val || val.startsWith("-") || /[\s\r\n\0]/.test(val)) {
    throw new Error(`Invalid git ${label}: "${name}"`);
  }
  return val;
}

function getMaxLocalSlots() {
  try {
    if (existsSync(CONFIG_PATH)) {
      const cfg = JSON.parse(readFileSync(CONFIG_PATH, "utf8"));
      const n = Number(cfg?.localAgentsFirst || 5);
      if (Number.isInteger(n) && n >= 1 && n <= 16) return n;
    }
  } catch {}
  return 5;
}

const SKIP_DIRS = new Set([
  "node_modules", ".git", "dist", "build", "out", ".next", ".venv", "venv",
  "__pycache__", "target", "bin", "obj", ".idea", ".vscode", ".cursor", "coverage"
]);

const CODE_EXTS = new Set([
  ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".py", ".ps1", ".psm1",
  ".go", ".rs", ".cs", ".java", ".kt", ".cpp", ".c", ".h", ".hpp", ".md"
]);

const SYMBOL_REGEXES = [
  /^\s*(export\s+)?(async\s+)?function\s+([A-Za-z0-9_$]+)\s*\([^)]*\)/,
  /^\s*(export\s+)?(default\s+)?(abstract\s+)?(class|interface|type|enum|struct|trait)\s+([A-Za-z0-9_$]+)/,
  /^\s*(export\s+)?const\s+([A-Za-z0-9_$]+)\s*(?::[^=]+)?=\s*(async\s+)?(\([^)]*\)|[A-Za-z0-9_$]+)(?:\s*:\s*[^=>{]+)?\s*=>/,
  /^\s*(async\s+)?def\s+([A-Za-z0-9_]+)\s*\([^)]*\)/,
  /^\s*function\s+([A-Za-z0-9_-]+)\s*(\([^)]*\))?/,
  /^\s*param\s*\(/i,
  /^\s*(pub\s+)?(async\s+)?fn\s+([A-Za-z0-9_]+)/,
  /^\s*func\s+(\([^)]+\)\s*)?([A-Za-z0-9_]+)\s*\(/,
  /^\s*(public|private|protected|internal)\s+(static\s+)?(async\s+)?[A-Za-z0-9_<>\[\]]+\s+([A-Za-z0-9_]+)\s*\(/,
  /^\s*#{1,3}\s+.+/,
];

function countBpeTokens(text) {
  if (!text) return 0;
  const parts = String(text).match(/[A-Za-z]+|\d{1,3}|[^\sA-Za-z0-9]|\r?\n/g);
  return parts ? parts.length : 0;
}

function recordLocalTool(mode, savedTokens, durationMs, inBytes, outBytes, summary = "") {
  if (isTestIsolated()) return;
  try {
    mkdirSync(STATE_DIR, { recursive: true });
    const now = new Date().toISOString();
    writeFileSync(LAST_CALL_FILE, now, "utf8");
    const host = getMachineName();
    const line = `${now}\t${host}\tin-process\t${mode}\t${inBytes}\t${outBytes}\n`;
    appendFileSync(USAGE_LOG_FILE, line, "utf8");
    const rec = {
      ts: now,
      jobId: Math.random().toString(16).slice(2, 14),
      slot: 0,
      sourceHost: host,
      caller: getCallerTag(),
      targetHost: "in-process",
      model: "zero-llm-parser",
      mode,
      summary: (summary || `${mode} scan`).slice(0, 90),
      promptTokens: Math.max(0, savedTokens),
      completionTokens: 0,
      tokensPerSec: 0,
      durationMs: Math.max(1, Math.round(durationMs)),
      cacheHit: false,
      status: "done",
    };
    const body = JSON.stringify(rec);
    appendFileSync(TELEMETRY_FILE, body + "\n", "utf8");
    resolveMonitorEndpoint()
      .then((ep) => {
        if (ep?.baseUrl) {
          return httpRequestJson(`${ep.baseUrl}/ingest/finish`, {
            method: "POST",
            headers: ep.headers || {},
            body: rec,
            timeoutMs: 1000,
          });
        }
      })
      .catch(() => {});
  } catch {}
}

function defaultWorkspace() {
  return process.env.WORKSPACE_FOLDER || process.env.CURSOR_WORKSPACE || process.cwd();
}

function loadSwarmConfig() {
  const candidates = [CONFIG_PATH];
  const home = process.env.USERPROFILE || process.env.HOME || "";
  if (home) candidates.push(join(home, "local-aide", "swarm-config.json"));
  for (const p of candidates) {
    try {
      if (existsSync(p)) return JSON.parse(readFileSync(p, "utf8"));
    } catch {}
  }
  return { localAgentsFirst: 5, agent: { maxSteps: 60, maxMinutes: 30 } };
}

function normalizeMaxSteps(requested, fallback = 60) {
  const def = Number.isFinite(Number(fallback)) && Number(fallback) > 0 ? Math.round(Number(fallback)) : 60;
  const raw = Number(requested);
  const chosen = Number.isFinite(raw) && raw > 0 ? Math.round(raw) : def;
  return Math.min(100, Math.max(1, chosen));
}

function formatAgentStatus(st) {
  if (!st || st.status === "not_found" || st.status === "read_error") return st;
  const out = {
    jobId: st.jobId,
    label: st.label,
    name: st.name,
    status: st.status,
    step: st.step,
    maxSteps: st.maxSteps,
    lastAction: st.lastAction,
    filesChanged: st.filesChanged || [],
    tokensPerSec: st.tokensPerSec || 0,
    summary: st.summary || "",
    error: st.error || "",
  };
  if (st.lastToolError) out.lastToolError = st.lastToolError;
  if (Array.isArray(st.recentActions) && st.recentActions.length > 0) {
    out.recentActions = st.recentActions.slice(-6);
  }
  return out;
}

function capOutputBytes(text, maxBytes = MAX_LOCAL_OUTPUT_BYTES) {
  const s = String(text ?? "");
  const totalBytes = Buffer.byteLength(s, "utf8");
  if (totalBytes <= maxBytes) return s;
  const note = `\n... (truncated from ${totalBytes}B to ${maxBytes}B cap)`;
  const budget = Math.max(0, maxBytes - Buffer.byteLength(note, "utf8"));
  const lines = s.split("\n");
  const kept = [];
  let used = 0;
  for (const line of lines) {
    const addBytes = Buffer.byteLength(line, "utf8") + (kept.length > 0 ? 1 : 0);
    if (used + addBytes > budget) break;
    kept.push(line);
    used += addBytes;
  }
  if (kept.length > 0) return kept.join("\n") + note;
  let out = "";
  let bytes = 0;
  for (const ch of s) {
    const b = Buffer.byteLength(ch, "utf8");
    if (bytes + b > budget) break;
    out += ch;
    bytes += b;
  }
  return out + note;
}

function normalizeMacroResult(res) {
  if (typeof res === "string") return { isError: false, text: res };
  if (res && typeof res === "object") {
    const isError = typeof res.isError === "boolean" ? res.isError : res.ok === false;
    if (typeof res.text === "string") return { isError, text: res.text };
    if (typeof res.output === "string") return { isError, text: res.output };
    if (typeof res.error === "string" && isError) return { isError: true, text: res.error };
    return { isError, text: JSON.stringify(res, null, 2) };
  }
  return { isError: false, text: String(res ?? "") };
}

function extractSkeleton(filePath, maxLines = 60) {
  if (!existsSync(filePath)) return `=== ${filePath} (not found) ===`;
  const st = statSync(filePath);
  if (!st.isFile()) return `=== ${filePath} (not a file) ===`;
  if (st.size > MAX_SKELETON_BYTES) return `=== ${filePath} (skipped: ${(st.size / 1048576).toFixed(1)}MB > 2MB) ===`;
  const lines = readFileSync(filePath, "utf8").split(/\r?\n/);
  const out = [`=== SKELETON: ${filePath} (${lines.length} lines) ===`];
  let count = 0;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (SYMBOL_REGEXES.some((re) => re.test(line))) {
      out.push(`L${i + 1}: ${line.trimEnd().slice(0, 100)}`);
      count++;
      if (count >= maxLines) {
        out.push(`... (truncated at ${maxLines} symbols)`);
        break;
      }
    }
  }
  if (count === 0) {
    out.push(`(no top-level symbols matched; preview first 15 lines)`);
    for (let i = 0; i < Math.min(15, lines.length); i++) {
      out.push(`L${i + 1}: ${lines[i].trimEnd().slice(0, 100)}`);
    }
  }
  return capOutputBytes(out.join("\n"), MAX_LOCAL_OUTPUT_BYTES);
}

function buildRepoMap(rootDir, maxFiles = 40) {
  if (!existsSync(rootDir)) return `Directory not found: ${rootDir}`;
  const files = [];
  const queue = [rootDir];
  while (queue.length > 0 && files.length < maxFiles) {
    const dir = queue.shift();
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const ent of entries) {
      if (files.length >= maxFiles) break;
      if (ent.isDirectory()) {
        if (!SKIP_DIRS.has(ent.name)) queue.push(join(dir, ent.name));
      } else if (ent.isFile()) {
        const ext = extname(ent.name).toLowerCase();
        if (CODE_EXTS.has(ext)) files.push(join(dir, ent.name));
      }
    }
  }
  const blocks = [`=== REPOMAP: ${rootDir} (${files.length} files) ===`];
  for (const f of files) {
    try {
      const st = statSync(f);
      if (st.size > 512 * 1024) continue;
      const lines = readFileSync(f, "utf8").split(/\r?\n/);
      const syms = [];
      for (let i = 0; i < lines.length && syms.length < 6; i++) {
        const l = lines[i];
        if (SYMBOL_REGEXES.some((re) => re.test(l))) {
          syms.push(`L${i + 1}:${l.trim().slice(0, 60)}`);
        }
      }
      const rel = relative(rootDir, f) || f;
      blocks.push(`${rel} (${lines.length}L)${syms.length ? " -> " + syms.join(" | ") : ""}`);
    } catch {}
  }
  return capOutputBytes(blocks.join("\n"), MAX_LOCAL_OUTPUT_BYTES);
}

function stripOuterCodeFence(rawText) {
  const s = String(rawText || "").trim();
  const m = s.match(/^```[a-zA-Z0-9_+-]*\r?\n([\s\S]*?)\r?\n```\s*$/);
  return m ? m[1] : s;
}

function parseJsonObjectLoose(rawText) {
  const cleaned = stripOuterCodeFence(rawText);
  try {
    return JSON.parse(cleaned);
  } catch {}
  const first = cleaned.indexOf("{");
  const last = cleaned.lastIndexOf("}");
  if (first >= 0 && last > first) {
    try {
      return JSON.parse(cleaned.slice(first, last + 1));
    } catch {}
  }
  return null;
}

function buildCompactDiffSummary(beforeText, afterText, maxLines = 24) {
  const oldLines = beforeText.split(/\r?\n/);
  const newLines = afterText.split(/\r?\n/);
  let prefix = 0;
  while (prefix < oldLines.length && prefix < newLines.length && oldLines[prefix] === newLines[prefix]) {
    prefix++;
  }
  let oldEnd = oldLines.length - 1;
  let newEnd = newLines.length - 1;
  while (oldEnd >= prefix && newEnd >= prefix && oldLines[oldEnd] === newLines[newEnd]) {
    oldEnd--;
    newEnd--;
  }
  const removed = oldLines.slice(prefix, oldEnd + 1);
  const added = newLines.slice(prefix, newEnd + 1);
  const preview = [];
  for (const l of removed.slice(0, Math.floor(maxLines / 2))) preview.push(`- ${l}`);
  for (const l of added.slice(0, Math.floor(maxLines / 2))) preview.push(`+ ${l}`);
  const more = removed.length + added.length - preview.length;
  if (more > 0) preview.push(`... (${more} more changed line(s))`);
  return {
    addedCount: added.length,
    removedCount: removed.length,
    startLine: prefix + 1,
    preview: preview.join("\n"),
  };
}

function touchLocalSessionFiles(includeLlm = true) {
  if (isTestIsolated()) return;
  try {
    mkdirSync(STATE_DIR, { recursive: true });
    const now = new Date().toISOString();
    writeFileSync(LAST_CALL_FILE, now, "utf8");
    if (includeLlm) writeFileSync(join(STATE_DIR, "last-llm-call.txt"), now, "utf8");
  } catch {}
}

function send(msg) {
  process.stdout.write(JSON.stringify(msg) + "\n");
}

function runPsJson(payloadObj) {
  return runLocalAide({ callerPlatform: detectCallerPlatform(), ...payloadObj });
}

const TOOLS = [
  {
    name: "local_analyze",
    description:
      "Read-only local qwen4 analysis (0 cloud tokens). Modes: prompt|files, read_smart (<=150L/skeleton/query), skeleton, repomap, search, diff, compact, investigate (graphify+files), code_review.",
    annotations: { readOnlyHint: true },
    inputSchema: {
      type: "object",
      properties: {
        mode: {
          type: "string",
          enum: ["prompt", "files", "read_smart", "skeleton", "repomap", "search", "diff", "compact", "investigate", "code_review"],
        },
        prompt: { type: "string" },
        files: { type: "array", items: { type: "string" } },
        dir: { type: "string" },
        pattern: { type: "string" },
        repoDir: { type: "string" },
        staged: { type: "boolean" },
        text: { type: "string" },
        goal: { type: "string" },
        query: { type: "string" },
        maxLines: { type: "number" },
        maxFiles: { type: "number" },
        focus: { type: "string" },
        autoFix: { type: "boolean" },
        systemPrompt: { type: "string" },
      },
      required: ["mode"],
    },
  },
  {
    name: "local_execute",
    description:
      "Local qwen4 execution & file edits. Modes: run_triage, write_file, edit_file, apply_patch (batched+syntaxCheck), test_fix_loop, git (stage/commit/push/status).",
    inputSchema: {
      type: "object",
      properties: {
        mode: {
          type: "string",
          enum: ["run_triage", "write_file", "edit_file", "apply_patch", "test_fix_loop", "git"],
        },
        command: { type: "string" },
        cwd: { type: "string" },
        prompt: { type: "string" },
        path: { type: "string" },
        instruction: { type: "string" },
        contextFiles: { type: "array", items: { type: "string" } },
        overwrite: { type: "boolean" },
        startLine: { type: "number" },
        endLine: { type: "number" },
        edits: { type: "array", items: { type: "object" } },
        files: { type: "array", items: { type: "string" } },
        maxIters: { type: "number" },
        syntaxCheck: { type: "boolean" },
        repoDir: { type: "string" },
        action: { type: "string", enum: ["commit_and_push", "commit", "push", "status"] },
        message: { type: "string" },
        remote: { type: "string" },
        branch: { type: "string" },
      },
      required: ["mode"],
    },
  },
  {
    name: "local_agent",
    description:
      "Manage up to 5 parallel local qwen4 agents (0 cloud tokens). Actions: start (tasks=[{name,prompt,owns,workspace,maxSteps}]), status, wait (waitMode='any'|'all', <=50s), swarm.",
    inputSchema: {
      type: "object",
      properties: {
        action: { type: "string", enum: ["start", "status", "wait", "swarm"] },
        tasks: {
          type: "array",
          description: "start: up to 5 agent tasks. swarm: up to 3 one-shot prompts ({name,prompt,files}).",
          items: {
            type: "object",
            properties: {
              name: { type: "string", description: "Short role name (e.g. 'parser-fix')." },
              prompt: { type: "string", description: "Full task brief." },
              owns: { type: "array", items: { type: "string" }, description: "Workspace-relative paths/globs this agent may edit." },
              workspace: { type: "string", description: "Absolute workspace root." },
              files: { type: "array", items: { type: "string" }, description: "swarm only: local files to read." },
              maxSteps: { type: "number", description: "Optional step cap (default 30, max 60)." },
            },
            required: ["prompt"],
          },
        },
        jobIds: { type: "array", items: { type: "string" } },
        timeoutSec: { type: "number" },
        waitMode: { type: "string", enum: ["any", "all"] },
        systemPrompt: { type: "string" },
      },
      required: ["action"],
    },
  },
];

const LEGACY_TOOL_OP = {
  local_aide: "analyze:prompt",
  local_skeleton: "analyze:skeleton",
  local_repomap: "analyze:repomap",
  local_search: "analyze:search",
  local_diff: "analyze:diff",
  local_compact: "analyze:compact",
  local_read_smart: "analyze:read_smart",
  local_run_triage: "execute:run_triage",
  local_write_file: "execute:write_file",
  local_edit_file: "execute:edit_file",
  local_git: "execute:git",
  local_swarm: "agent:swarm",
  local_agent_start: "agent:start",
  local_agent_status: "agent:status",
  local_agent_wait: "agent:wait",
};

const ANALYZE_MODES = new Set([
  "prompt",
  "files",
  "read_smart",
  "skeleton",
  "repomap",
  "search",
  "diff",
  "compact",
  "investigate",
  "code_review",
]);

const EXECUTE_MODES = new Set([
  "run_triage",
  "write_file",
  "edit_file",
  "apply_patch",
  "test_fix_loop",
  "git",
]);

const AGENT_ACTIONS = new Set(["start", "status", "wait", "swarm"]);

function resolveOperation(toolName, args) {
  if (toolName === "local_analyze") {
    const mode = String(args?.mode ?? "").trim().toLowerCase();
    if (!mode) return { errorText: "local_analyze: mode is required" };
    if (!ANALYZE_MODES.has(mode)) return { errorText: `local_analyze: unknown mode '${mode}'` };
    return { op: mode === "files" ? "analyze:prompt" : `analyze:${mode}` };
  }
  if (toolName === "local_execute") {
    const mode = String(args?.mode ?? "").trim().toLowerCase();
    if (!mode) return { errorText: "local_execute: mode is required" };
    if (!EXECUTE_MODES.has(mode)) return { errorText: `local_execute: unknown mode '${mode}'` };
    return { op: `execute:${mode}` };
  }
  if (toolName === "local_agent") {
    const action = String(args?.action ?? "").trim().toLowerCase();
    if (!action) return { errorText: "local_agent: action is required" };
    if (!AGENT_ACTIONS.has(action)) return { errorText: `local_agent: unknown action '${action}'` };
    return { op: `agent:${action}` };
  }
  if (Object.prototype.hasOwnProperty.call(LEGACY_TOOL_OP, toolName)) {
    return { op: LEGACY_TOOL_OP[toolName] };
  }
  return { unknownTool: true };
}

const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

rl.on("line", async (line) => {
  if (!line.trim()) return;
  let req;
  try {
    req = JSON.parse(line);
  } catch {
    return;
  }

  const { id, method, params } = req;

  if (method === "initialize") {
    if (params?.clientInfo?.name) {
      setDetectedMcpClientName(params.clientInfo.name);
    }
    send({
      jsonrpc: "2.0",
      id,
      result: {
        protocolVersion: "2024-11-05",
        capabilities: { tools: {} },
        serverInfo: { name: "local-aide", version: "4.0.0" },
      },
    });
    return;
  }

  if (method === "notifications/initialized" || id === undefined) return;

  if (method === "tools/list") {
    send({ jsonrpc: "2.0", id, result: { tools: TOOLS } });
    return;
  }

  if (method === "tools/call") {
    try {
      const a = params?.arguments ?? {};
      const name = params?.name;
      const resolved = resolveOperation(name, a);
      if (resolved.unknownTool) {
        send({ jsonrpc: "2.0", id, error: { code: -32601, message: `Unknown tool: ${name}` } });
        return;
      }
      if (resolved.errorText) {
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: resolved.errorText }], isError: true } });
        return;
      }
      const op = resolved.op;

      if (op === "analyze:skeleton") {
        const t0 = performance.now();
        const files = Array.isArray(a.files) ? a.files.map(String) : [];
        const maxLines = Number(a.maxLines || 60);
        const text = capOutputBytes(files.map((f) => extractSkeleton(f, maxLines)).join("\n\n"), MAX_LOCAL_OUTPUT_BYTES);
        let inBytes = 0;
        let rawTokens = 0;
        for (const f of files) {
          try {
            if (existsSync(f)) {
              const st = statSync(f);
              inBytes += st.size;
              if (st.size <= MAX_SKELETON_BYTES) rawTokens += countBpeTokens(readFileSync(f, "utf8"));
            }
          } catch {}
        }
        const outTokens = countBpeTokens(text);
        const savedTokens = Math.max(0, rawTokens - outTokens);
        const label = files.length === 1 ? `Outlined ${files[0].split(/[\\/]/).pop()}` : `Outlined ${files.length} files`;
        recordLocalTool("skeleton", savedTokens, performance.now() - t0, inBytes, Buffer.byteLength(text, "utf8"), label);
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text }], isError: false } });
        return;
      }

      if (op === "analyze:repomap") {
        const t0 = performance.now();
        const dir = String(a.dir || a.repoDir || defaultWorkspace());
        const text = buildRepoMap(dir, Number(a.maxFiles || 40));
        const outTokens = countBpeTokens(text);
        const label = `Mapped ${dir.split(/[\\/]/).filter(Boolean).pop() || dir}`;
        recordLocalTool("repomap", outTokens, performance.now() - t0, Buffer.byteLength(dir, "utf8"), Buffer.byteLength(text, "utf8"), label);
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text }], isError: false } });
        return;
      }

      if (op === "analyze:investigate") {
        const rawRes = await runLocalInvestigate({
          query: a.query || a.prompt,
          dir: a.dir || a.repoDir || defaultWorkspace(),
          maxFiles: a.maxFiles || 6,
        });
        const { isError, text } = normalizeMacroResult(rawRes);
        if (!isError) touchLocalSessionFiles(true);
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text }], isError } });
        return;
      }

      if (op === "analyze:code_review") {
        if (Boolean(a.autoFix)) {
          send({
            jsonrpc: "2.0",
            id,
            result: {
              content: [{
                type: "text",
                text: "local_analyze is strictly read-only (readOnlyHint: true) and refuses autoFix=true. Run local_analyze(mode=\"code_review\", autoFix=false) first, then apply desired edits via local_execute(mode=\"apply_patch\").",
              }],
              isError: true,
            },
          });
          return;
        }
        const rawRes = await runLocalCodeReview({
          repoDir: a.repoDir || a.dir || defaultWorkspace(),
          staged: Boolean(a.staged),
          autoFix: false,
          focus: String(a.focus || a.prompt || ""),
        });
        const { isError, text } = normalizeMacroResult(rawRes);
        if (!isError) touchLocalSessionFiles(true);
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text }], isError } });
        return;
      }

      if (op === "execute:apply_patch") {
        const rawRes = await runLocalApplyPatch({
          edits: a.edits,
          syntaxCheck: a.syntaxCheck !== false,
        });
        const { isError, text } = normalizeMacroResult(rawRes);
        if (!isError) touchLocalSessionFiles(true);
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text }], isError } });
        return;
      }

      if (op === "execute:test_fix_loop") {
        const rawRes = await runLocalTestFixLoop({
          command: a.command,
          cwd: a.cwd || defaultWorkspace(),
          files: a.files || [],
          maxIters: a.maxIters || 4,
        });
        const { isError, text } = normalizeMacroResult(rawRes);
        if (!isError) touchLocalSessionFiles(true);
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text }], isError } });
        return;
      }

      if (op === "agent:start") {
        const disabled = await getLocalAiDisabledReason();
        if (disabled) {
          send({
            jsonrpc: "2.0",
            id,
            result: {
              content: [{ type: "text", text: `Local AI disabled (${disabled}). Local models cannot be used and are not required right now—proceed directly on the cloud model.` }],
              isError: true,
            },
          });
          return;
        }
        const swarmCfg = loadSwarmConfig();
        const MAX_LOCAL_SLOTS = Math.max(1, Math.min(8, Number(swarmCfg?.localAgentsFirst || 5)));
        const defaultMaxSteps = swarmCfg?.agent?.maxSteps || 60;
        const tasks = Array.isArray(a.tasks) ? a.tasks.slice(0, MAX_LOCAL_SLOTS) : [];
        if (tasks.length === 0) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: "local_agent_start: empty tasks array" }], isError: true } });
          return;
        }
        mkdirSync(AGENTS_DIR, { recursive: true });
        const launched = [];
        for (let i = 0; i < tasks.length; i++) {
          const t = tasks[i] || {};
          const jobId = `la-${Date.now().toString(36)}-${i + 1}-${Math.random().toString(16).slice(2, 6)}`;
          const label = `local-${i + 1}`;
          const ws = String(t.workspace || defaultWorkspace()).trim() || defaultWorkspace();
          const owns = Array.isArray(t.owns) ? t.owns.map((x) => String(x || "").trim()).filter(Boolean) : [];
          const maxSteps = normalizeMaxSteps(t.maxSteps, defaultMaxSteps);
          const initState = {
            jobId,
            label,
            name: String(t.name || label),
            prompt: String(t.prompt || "").trim(),
            owns,
            workspace: ws,
            maxSteps,
            status: "queued",
            step: 0,
            lastAction: "queued",
            recentActions: [],
            filesChanged: [],
            summary: "",
            error: "",
            lastToolError: "",
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString(),
          };
          const jobFile = join(AGENTS_DIR, `${jobId}.json`);
          writeFileSync(jobFile, JSON.stringify(initState, null, 2), "utf8");
          const child = spawn(process.execPath, [RUNNER_SCRIPT, "--job-file", jobFile], {
            detached: true,
            stdio: "ignore",
            windowsHide: true,
          });
          child.unref();
          launched.push({ jobId, label, name: initState.name, owns, workspace: ws, maxSteps });
        }
        try {
          const now = new Date().toISOString();
          writeFileSync(LAST_AGENTS_FILE, now, "utf8");
          writeFileSync(LAST_CALL_FILE, now, "utf8");
        } catch {}
        const freeSlots = Math.max(0, MAX_LOCAL_SLOTS - launched.length);
        send({
          jsonrpc: "2.0",
          id,
          result: {
            content: [
              {
                type: "text",
                text: JSON.stringify(
                  {
                    jobIds: launched.map((x) => x.jobId),
                    maxSlots: MAX_LOCAL_SLOTS,
                    freeSlots,
                    agents: launched,
                  },
                  null,
                  2
                ),
              },
            ],
            isError: false,
          },
        });
        return;
      }

      if (op === "agent:status") {
        const MAX_LOCAL_SLOTS = getMaxLocalSlots();
        mkdirSync(AGENTS_DIR, { recursive: true });
        let ids = Array.isArray(a.jobIds) ? a.jobIds.map(String).filter(Boolean) : [];
        if (ids.length === 0) {
          ids = readdirSync(AGENTS_DIR)
            .filter((f) => f.endsWith(".json"))
            .map((f) => ({ f, m: statSync(join(AGENTS_DIR, f)).mtimeMs }))
            .sort((x, y) => y.m - x.m)
            .slice(0, 8)
            .map((x) => x.f.replace(/\.json$/, ""));
        }
        const statuses = ids.map((jid) => {
          const fp = join(AGENTS_DIR, `${jid}.json`);
          if (!existsSync(fp)) return { jobId: jid, status: "not_found" };
          try {
            const st = JSON.parse(readFileSync(fp, "utf8"));
            return formatAgentStatus(st);
          } catch (e) {
            return { jobId: jid, status: "read_error", error: e.message };
          }
        });
        const activeCount = statuses.filter((s) => s.status === "queued" || s.status === "running").length;
        const completedJobIds = statuses.filter((s) => s.status === "done" || s.status === "error").map((s) => s.jobId);
        const freeSlots = Math.max(0, MAX_LOCAL_SLOTS - activeCount);
        const payload = {
          activeCount,
          maxSlots: MAX_LOCAL_SLOTS,
          freeSlots,
          completedJobIds,
          slotAvailableNotice: freeSlots > 0 ? `${freeSlots} of ${MAX_LOCAL_SLOTS} local qwen4 slots are free for the next tedious task.` : "",
          agents: statuses,
        };
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: JSON.stringify(payload, null, 2) }], isError: false } });
        return;
      }

      if (op === "agent:wait") {
        const MAX_LOCAL_SLOTS = getMaxLocalSlots();
        const ids = Array.isArray(a.jobIds) ? a.jobIds.map(String).filter(Boolean) : [];
        if (ids.length === 0) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: "local_agent_wait: empty jobIds" }], isError: true } });
          return;
        }
        const waitMode = String(a.waitMode || (ids.length > 1 ? "any" : "all")).toLowerCase() === "all" ? "all" : "any";
        const timeoutSec = Math.min(50, Math.max(1, Number(a.timeoutSec || 45)));
        const deadline = Date.now() + timeoutSec * 1000;
        const readAll = () =>
          ids.map((jid) => {
            const fp = join(AGENTS_DIR, `${jid}.json`);
            if (!existsSync(fp)) return { jobId: jid, status: "not_found" };
            try { return JSON.parse(readFileSync(fp, "utf8")); } catch { return { jobId: jid, status: "running" }; }
          });
        const isActive = (s) => s.status === "queued" || s.status === "running";
        let cur = readAll();
        const shouldContinue = (list) =>
          waitMode === "any"
            ? list.every(isActive)
            : list.some(isActive);
        while (Date.now() < deadline && shouldContinue(cur)) {
          await new Promise((r) => setTimeout(r, 400));
          cur = readAll();
        }
        const out = cur.map(formatAgentStatus);
        const activeCount = out.filter(isActive).length;
        const newlyCompleted = out.filter((s) => !isActive(s)).map((s) => s.jobId);
        const freeSlots = Math.max(0, MAX_LOCAL_SLOTS - activeCount);
        const payload = {
          waitMode,
          newlyCompleted,
          activeCount,
          maxSlots: MAX_LOCAL_SLOTS,
          freeSlots,
          slotAvailableNotice: freeSlots > 0 ? `${freeSlots} of ${MAX_LOCAL_SLOTS} local qwen4 slots are free — orchestrator may assign the next tedious task.` : "",
          agents: out,
        };
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: JSON.stringify(payload, null, 2) }], isError: false } });
        return;
      }

      if (op === "agent:swarm") {
        const disabled = await getLocalAiDisabledReason();
        if (disabled) {
          send({
            jsonrpc: "2.0",
            id,
            result: {
              content: [{ type: "text", text: `Local AI disabled (${disabled}). Local models cannot be used and are not required right now—proceed directly on the cloud model.` }],
              isError: true,
            },
          });
          return;
        }
        const tasks = Array.isArray(a.tasks) ? a.tasks : [];
        if (tasks.length === 0) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: "local_swarm: empty tasks array" }], isError: true } });
          return;
        }
        const sysPrompt = String(a.systemPrompt ?? "");
        const results = [];
        for (let i = 0; i < tasks.length; i += 4) {
          const batch = tasks.slice(i, i + 4);
          const batchOut = await Promise.all(
            batch.map(async (t, idx) => {
              const label = String(t?.name || `local-worker-${i + idx + 1}`);
              const prompt = String(t?.prompt ?? "").trim();
              const files = Array.isArray(t?.files) ? t.files.map(String).filter(Boolean) : [];
              if (!prompt && files.length === 0) return `### ${label}\n[error] empty prompt`;
              const res = await runPsJson({ prompt, files, systemPrompt: sysPrompt });
              return `### ${label}${res.isError ? " [error]" : ""}\n${res.text}`;
            })
          );
          results.push(...batchOut);
        }
        if (!isTestIsolated()) {
          try {
            mkdirSync(STATE_DIR, { recursive: true });
            const now = new Date().toISOString();
            writeFileSync(LAST_SWARM_FILE, now, "utf8");
            writeFileSync(LAST_CALL_FILE, now, "utf8");
          } catch {}
        }
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: results.join("\n\n") }], isError: false } });
        return;
      }

      if (op === "execute:git") {
        const repoDir = String(a.repoDir || a.cwd || defaultWorkspace());
        const action = String(a.action || "commit_and_push").toLowerCase();
        const remote = assertSafeGitRef(a.remote || "origin", "remote");
        const branch = assertSafeGitRef(a.branch || "HEAD", "branch");
        const files = Array.isArray(a.files) ? a.files.map(String).filter(Boolean) : [];
        const runGit = (gitArgs) =>
          execFileSync("git", ["-C", repoDir, ...gitArgs], {
            encoding: "utf8",
            windowsHide: true,
            timeout: 60000,
          }).trim();

        if (action === "status") {
          const st = runGit(["status", "--short"]);
          const head = runGit(["log", "-n", "3", "--oneline"]);
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `STATUS:\n${st || "(clean)"}\n\nRECENT:\n${head}` }], isError: false } });
          return;
        }

        const explicitMsg = String(a.message || "").trim();
        const needsLlm = (action === "commit" || action === "commit_and_push") && !explicitMsg;
        if (needsLlm) {
          const disabled = await getLocalAiDisabledReason();
          if (disabled) {
            send({
              jsonrpc: "2.0",
              id,
              result: {
                content: [{ type: "text", text: `Local AI disabled (${disabled}). Pass 'message' or run git directly on the cloud model.` }],
                isError: true,
              },
            });
            return;
          }
        }

        let usedLlm = false;
        const outLines = [];
        if (action === "commit" || action === "commit_and_push") {
          if (files.length > 0) {
            runGit(["add", "--", ...files]);
          } else {
            runGit(["add", "-A"]);
          }
          const stagedList = runGit(["diff", "--staged", "--name-only"]);
          if (!stagedList) {
            outLines.push("Nothing staged to commit.");
          } else {
            let commitMsg = explicitMsg;
            if (!commitMsg) {
              const draft = await runPsJson({
                gitDiff: true,
                modeOverride: "git",
                repoDir,
                staged: true,
                prompt:
                  "Write ONLY a single concise imperative git commit subject line (<=72 characters, no quotes, no markdown, no code fences, no body) summarizing these staged changes.",
              });
              if (!draft.isError && draft.text) {
                commitMsg = draft.text.split(/\r?\n/)[0].replace(/^["'`]+|["'`]+$/g, "").trim().slice(0, 72);
                if (commitMsg) usedLlm = true;
              }
              if (!commitMsg) commitMsg = "Update project files";
            }
            const commitOut = runGit(["commit", "-m", commitMsg]);
            outLines.push(`COMMITTED: ${commitMsg}`);
            outLines.push(commitOut.split(/\r?\n/)[0] || "");
          }
        }

        if (action === "push" || action === "commit_and_push") {
          const pushOut = runGit(["push", "--", remote, branch]);
          outLines.push(`PUSHED: ${remote} ${branch}${pushOut ? ` (${pushOut})` : ""}`);
        }

        const head = runGit(["log", "-n", "1", "--oneline"]);
        outLines.push(`HEAD: ${head}`);
        touchLocalSessionFiles(usedLlm);
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: outLines.filter(Boolean).join("\n") }], isError: false } });
        return;
      }

      if (op === "analyze:read_smart") {
        const t0 = performance.now();
        const files = Array.isArray(a.files) ? a.files.map((x) => String(x || "").trim()).filter(Boolean) : [];
        if (files.length === 0) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: "local_read_smart: files array is required" }], isError: true } });
          return;
        }
        const missing = files.filter((f) => !existsSync(f));
        if (missing.length > 0) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `local_read_smart: file not found: ${missing.join(", ")}` }], isError: true } });
          return;
        }
        const query = String(a.query ?? "").trim();
        const maxLines = Math.max(20, Math.min(400, Number(a.maxLines || 150)));
        let totalLines = 0;
        let totalBytes = 0;
        let rawTokens = 0;
        const smallBlocks = [];
        for (const f of files) {
          const st = statSync(f);
          totalBytes += st.size;
          if (st.size <= 256 * 1024) {
            const content = readFileSync(f, "utf8");
            const lines = content.split(/\r?\n/);
            totalLines += lines.length;
            rawTokens += countBpeTokens(content);
            if (!query && totalLines <= maxLines) {
              const numbered = lines.map((l, idx) => `${idx + 1}: ${l}`).join("\n");
              smallBlocks.push(`=== FILE: ${f} (${lines.length} lines) ===\n${numbered}`);
            }
          } else {
            totalLines += maxLines + 1;
          }
        }
        if (!query && totalLines <= maxLines && smallBlocks.length === files.length) {
          const outText = smallBlocks.join("\n\n");
          touchLocalSessionFiles(false);
          recordLocalTool("read-smart", 0, performance.now() - t0, totalBytes, Buffer.byteLength(outText, "utf8"), `Instant read: ${files.map((f) => basename(f)).join(", ")}`);
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: outText }], isError: false } });
          return;
        }
        if (!query) {
          const skelText = capOutputBytes(files.map((f) => extractSkeleton(f, 60)).join("\n\n"), MAX_LOCAL_OUTPUT_BYTES);
          const outTokens = countBpeTokens(skelText);
          const savedTokens = Math.max(0, rawTokens - outTokens);
          touchLocalSessionFiles(false);
          recordLocalTool("read-smart", savedTokens, performance.now() - t0, totalBytes, Buffer.byteLength(skelText, "utf8"), `Smart skeleton: ${files.map((f) => basename(f)).join(", ")}`);
          send({
            jsonrpc: "2.0",
            id,
            result: {
              content: [{ type: "text", text: `${skelText}\n\n[Tip: Pass query="..." to local_analyze(mode="read_smart") to extract specific logic via qwen4, or use read_file with StartLine/EndLine.]` }],
              isError: false,
            },
          });
          return;
        }
        const disabled = await getLocalAiDisabledReason();
        if (disabled) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `Local AI disabled (${disabled}). Proceed directly on the cloud model.` }], isError: true } });
          return;
        }
        const { isError, text } = await runPsJson({
          modeOverride: "files",
          files,
          systemPrompt:
            "You are a precise code extractor. Answer the query concisely using ONLY facts from the provided files, citing exact file paths and approximate line numbers / symbol names. Keep output compact.",
          prompt: `Query: ${query}`,
          summaryOverride: `Smart read (${files.map((f) => basename(f)).join(", ")}): ${query.slice(0, 45)}`,
        });
        if (!isError) touchLocalSessionFiles(true);
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text }], isError } });
        return;
      }

      if (op === "execute:write_file") {
        const targetPath = String(a.path ?? "").trim();
        const instruction = String(a.instruction ?? "").trim();
        const overwrite = a.overwrite !== false;
        const contextFiles = Array.isArray(a.contextFiles) ? a.contextFiles.map((x) => String(x || "").trim()).filter(Boolean) : [];
        if (!targetPath || !instruction) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: "local_write_file: both 'path' and 'instruction' are required" }], isError: true } });
          return;
        }
        if (isSensitiveWritePath(targetPath)) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `local_write_file: refused sensitive system/credential path: ${targetPath}` }], isError: true } });
          return;
        }
        if (!overwrite && existsSync(targetPath)) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `local_write_file: file already exists and overwrite=false: ${targetPath}` }], isError: true } });
          return;
        }
        const disabled = await getLocalAiDisabledReason();
        if (disabled) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `Local AI disabled (${disabled}). Proceed directly on the cloud model.` }], isError: true } });
          return;
        }
        const extraSys = String(a.systemPrompt ?? "").trim();
        const sys = [
          "You are a senior software engineer authoring a complete production file.",
          "Output ONLY the exact raw file contents to write to disk.",
          "Do NOT include prose, explanations, or markdown commentary outside the file contents.",
          extraSys,
        ].filter(Boolean).join("\n");
        const { isError, text } = await runPsJson({
          modeOverride: "write",
          files: contextFiles,
          systemPrompt: sys,
          prompt: `Target file path: ${targetPath}\n\nInstruction:\n${instruction}`,
          noAutoCompact: true,
          numPredict: 8192,
          summaryOverride: `Local write: ${basename(targetPath)}`,
        });
        if (isError || !text.trim()) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: text || "local_write_file: empty model output" }], isError: true } });
          return;
        }
        const finalBody = stripOuterCodeFence(text);
        mkdirSync(dirname(targetPath), { recursive: true });
        writeFileSync(targetPath, finalBody.endsWith("\n") ? finalBody : finalBody + "\n", "utf8");
        touchLocalSessionFiles(true);
        const lineCount = finalBody.split(/\r?\n/).length;
        const byteCount = Buffer.byteLength(finalBody, "utf8");
        const skel = extractSkeleton(targetPath, 40);
        const manifest = `WROTE: ${targetPath} (${lineCount} lines, ${byteCount} bytes)\n${skel}`;
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: manifest }], isError: false } });
        return;
      }

      if (op === "execute:edit_file") {
        const targetPath = String(a.path ?? "").trim();
        const instruction = String(a.instruction ?? "").trim();
        const contextFiles = Array.isArray(a.contextFiles) ? a.contextFiles.map((x) => String(x || "").trim()).filter(Boolean) : [];
        if (!targetPath || !instruction) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: "local_edit_file: both 'path' and 'instruction' are required" }], isError: true } });
          return;
        }
        if (isSensitiveWritePath(targetPath)) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `local_edit_file: refused sensitive system/credential path: ${targetPath}` }], isError: true } });
          return;
        }
        if (!existsSync(targetPath)) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `local_edit_file: file not found: ${targetPath}` }], isError: true } });
          return;
        }
        const disabled = await getLocalAiDisabledReason();
        if (disabled) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `Local AI disabled (${disabled}). Proceed directly on the cloud model.` }], isError: true } });
          return;
        }
        const original = readFileSync(targetPath, "utf8");
        const origLines = original.split(/\r?\n/);
        const startLine = Math.max(1, Number(a.startLine || 1));
        const endLine = Math.min(origLines.length, Number(a.endLine || origLines.length));
        const snippet = origLines.slice(startLine - 1, endLine).join("\n");
        const sys = [
          "You are a precise code editor. Return ONLY a valid JSON object (no prose) of the form:",
          '{"summary":"one concise sentence","edits":[{"target":"exact verbatim substring from the file","replacement":"replacement text"}]}',
          "Rules: Every 'target' MUST appear verbatim and uniquely in the target file snippet (include 1-2 surrounding lines if needed for uniqueness). Preserve indentation and line endings.",
        ].join("\n");
        const editPrompt = [
          `Target file: ${targetPath} (lines ${startLine}-${endLine} of ${origLines.length})`,
          `Instruction: ${instruction}`,
          "",
          `=== TARGET FILE SNIPPET ===`,
          snippet,
        ].join("\n");
        const { isError, text } = await runPsJson({
          modeOverride: "edit",
          files: contextFiles,
          systemPrompt: sys,
          prompt: editPrompt,
          noAutoCompact: true,
          numPredict: 6144,
          summaryOverride: `Local edit: ${basename(targetPath)}`,
        });
        if (isError || !text.trim()) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: text || "local_edit_file: empty model output" }], isError: true } });
          return;
        }
        const parsed = parseJsonObjectLoose(text);
        const edits = Array.isArray(parsed?.edits) ? parsed.edits : [];
        if (edits.length === 0) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `local_edit_file: model returned no valid edits JSON. Raw snippet: ${text.slice(0, 300)}` }], isError: true } });
          return;
        }
        // Validate every target before mutating disk (atomic EOL-safe apply)
        const applied = applyTextPatches(original, edits);
        if (!applied.ok) {
          send({
            jsonrpc: "2.0",
            id,
            result: {
              content: [{ type: "text", text: `local_edit_file: ${applied.errors.join("; ")} (file unchanged)` }],
              isError: true,
            },
          });
          return;
        }
        const working = applied.content;
        writeFileAtomic(targetPath, working);
        touchLocalSessionFiles(true);
        const diff = buildCompactDiffSummary(original, working, 24);
        const summaryLine = String(parsed?.summary || `Applied ${edits.length} edit(s)`).trim();
        const out = `EDITED: ${targetPath} (${edits.length} edit(s), +${diff.addedCount}/-${diff.removedCount} lines near L${diff.startLine})\nSummary: ${summaryLine}\n${diff.preview}`;
        send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: out }], isError: false } });
        return;
      }

      let psPayload = null;
      if (op === "analyze:prompt") {
        const prompt = String(a.prompt ?? "").trim();
        const files = Array.isArray(a.files) ? a.files.map(String).filter(Boolean) : [];
        if (!prompt && files.length === 0) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `${name}: empty prompt` }], isError: true } });
          return;
        }
        psPayload = { prompt, files, systemPrompt: String(a.systemPrompt ?? "") };
      } else if (op === "analyze:search") {
        const pattern = String(a.pattern ?? "").trim();
        if (!pattern) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `${name}: empty pattern` }], isError: true } });
          return;
        }
        psPayload = {
          searchDir: String(a.dir || a.searchDir || a.repoDir || defaultWorkspace()),
          pattern,
          prompt: String(a.prompt ?? "").trim() || "Summarize matches.",
        };
      } else if (op === "analyze:diff") {
        psPayload = {
          gitDiff: true,
          repoDir: String(a.repoDir || a.dir || defaultWorkspace()),
          staged: Boolean(a.staged),
          prompt: String(a.prompt ?? "").trim() || "Summarize and review this git diff.",
        };
      } else if (op === "execute:run_triage") {
        const command = String(a.command ?? "").trim();
        if (!command) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `${name}: empty command` }], isError: true } });
          return;
        }
        psPayload = {
          command,
          cwd: String(a.cwd || a.repoDir || defaultWorkspace()),
          prompt: String(a.prompt ?? "").trim() || "Triage this command output.",
        };
      } else if (op === "analyze:compact") {
        const rawText = String(a.text ?? "").trim();
        if (!rawText) {
          send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `${name}: empty text` }], isError: true } });
          return;
        }
        const goal = a.goal ? ` Preserve: ${a.goal}` : "";
        psPayload = {
          systemPrompt: "Compress the input into a dense, factual bullet summary under 200 tokens. Keep file paths, symbols, errors, and decisions; drop filler.",
          prompt: `Compact this context.${goal}\n\n${rawText}`,
        };
      } else {
        send({ jsonrpc: "2.0", id, error: { code: -32601, message: `Unknown tool: ${name}` } });
        return;
      }

      const disabled = await getLocalAiDisabledReason();
      if (disabled) {
        send({
          jsonrpc: "2.0",
          id,
          result: {
            content: [{ type: "text", text: `Local AI disabled (${disabled}). Local models cannot be used and are not required right now—proceed directly on the cloud model.` }],
            isError: true,
          },
        });
        return;
      }

      const { isError, text } = await runPsJson(psPayload);
      send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text }], isError } });
    } catch (err) {
      send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: err?.message || "internal error" }], isError: true } });
    }
    return;
  }

  send({ jsonrpc: "2.0", id, error: { code: -32601, message: `Method not found: ${method}` } });
});

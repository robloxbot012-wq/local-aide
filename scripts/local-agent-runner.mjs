import { execFileSync, spawnSync } from "node:child_process";
import {
  appendFileSync,
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  realpathSync,
  statSync,
  unlinkSync,
  writeFileSync,
  writeSync,
} from "node:fs";
import http from "node:http";
import https from "node:https";
import { createHash } from "node:crypto";
import { homedir } from "node:os";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { applyTextPatches } from "./patch-utils.mjs";
import {
  getMachineName,
  getModelName,
  httpRequestJson,
  isPidAlive,
  isTestIsolated,
  resolveOllamaEndpoint,
  resolveStateDir,
  writeFileAtomic,
} from "./runtime-config.mjs";
import { getLocalAiDisabledReason, inQuietHours } from "./training-guard.mjs";
import { getCircuitBreakerReason, recordLocalFailure, recordLocalSuccess } from "./circuit-breaker.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, "..");
const STATE_DIR = resolveStateDir();
const SLOTS_DIR = join(STATE_DIR, "slots");
const USAGE_LOG_FILE = join(STATE_DIR, "usage.log");
const TELEMETRY_FILE = join(STATE_DIR, "telemetry.jsonl");
const LAST_CALL_FILE = join(STATE_DIR, "last-call.txt");
const CONFIG_PATH = join(ROOT_DIR, "swarm-config.json");

const OLLAMA_PORT = 11434;
const TELEMETRY_PORT = 11435;
const MODEL = getModelName();
const MAX_SLOTS = 5;

const KEEP_ALIVE_HTTP_AGENT = new http.Agent({ keepAlive: true, maxSockets: 16 });
const KEEP_ALIVE_HTTPS_AGENT = new https.Agent({ keepAlive: true, maxSockets: 16 });
const SKIP_DIRS = new Set(["node_modules", ".git", "bin", "obj", "dist", ".venv", "venv", "__pycache__"]);

const FALLBACK_CONFIG_PATH = join(homedir(), "local-aide", "swarm-config.json");

export function loadSwarmConfig() {
  for (const cfgPath of [CONFIG_PATH, FALLBACK_CONFIG_PATH]) {
    try {
      if (existsSync(cfgPath)) return JSON.parse(readFileSync(cfgPath, "utf8"));
    } catch {}
  }
  return {
    localAgentsFirst: 5,
    modelLadder: [
      "Claude Opus 5.5 (High)",
      "Gemini 4 Carbon (High)",
      "Gemini 4 Carbon (Medium)",
      "Gemini 4 Neon (High)",
      "Gemini 4 Neon (Medium)",
      "Gemini 4 Hydrogen (High)",
      "Gemini 4 Hydrogen (Medium)",
      "Gemini 4 Hydrogen (Low)",
    ],
    tiersBelowOrchestrator: 1,
    agent: {
      maxSteps: 60,
      maxMinutes: 30,
      commandAllowList: [
        "dotnet build",
        "dotnet test",
        "npm test",
        "npm run",
        "node",
        "npx",
        "python -m pytest",
        "python -m py_compile",
        "pytest",
        "powershell -NoProfile -Command",
        "pwsh",
        "cargo check",
        "cargo test",
        "go test",
        "git status",
        "git diff",
      ],
    },
  };
}

export { inQuietHours };

function normSlash(p) {
  return String(p || "").replace(/\\/g, "/").replace(/\/+$/, "");
}

function resolveRealAncestor(absPath) {
  let cur = absPath;
  const tail = [];
  while (!existsSync(cur)) {
    const parent = dirname(cur);
    if (parent === cur) break;
    tail.unshift(cur.slice(parent.length + (parent.endsWith(sep) ? 0 : 1)));
    cur = parent;
  }
  let realBase = cur;
  try {
    if (existsSync(cur)) realBase = realpathSync(cur);
  } catch {}
  return tail.length ? join(realBase, ...tail) : realBase;
}

export function resolveInsideWorkspace(workspace, targetPath) {
  const wsAbs = resolve(workspace);
  const wsReal = resolveRealAncestor(wsAbs);
  const candidate = isAbsolute(String(targetPath || ""))
    ? resolve(String(targetPath))
    : resolve(wsAbs, String(targetPath || "."));
  const rel = relative(wsAbs, candidate);
  if (rel.startsWith("..") || isAbsolute(rel)) {
    throw new Error(`Path "${targetPath}" escapes workspace "${wsAbs}"`);
  }
  const realCandidate = resolveRealAncestor(candidate);
  const realRel = relative(wsReal, realCandidate);
  if (realRel.startsWith("..") || isAbsolute(realRel)) {
    throw new Error(`Path "${targetPath}" escapes workspace "${wsAbs}" via symlink`);
  }
  return candidate;
}

function globToRegex(glob) {
  const g = normSlash(glob).replace(/^\.\//, "");
  let re = "^";
  for (let i = 0; i < g.length; i++) {
    const ch = g[i];
    if (ch === "*" && g[i + 1] === "*") {
      if (g[i + 2] === "/") {
        re += "(?:.*/)?";
        i += 2;
      } else {
        re += ".*";
        i += 1;
      }
    } else if (ch === "*") {
      re += "[^/]*";
    } else if (ch === "?") {
      re += "[^/]";
    } else if (/[.+^${}()|[\]\\]/.test(ch)) {
      re += "\\" + ch;
    } else {
      re += ch;
    }
  }
  re += "$";
  return new RegExp(re, "i");
}

export function isPathOwned(workspace, absPath, owns) {
  if (!Array.isArray(owns) || owns.length === 0) return false;
  const wsAbs = resolve(workspace);
  const rel = normSlash(relative(wsAbs, absPath));
  const absNorm = normSlash(absPath);
  for (const rawPattern of owns) {
    const pat = String(rawPattern || "").trim();
    if (!pat) continue;
    const patNorm = normSlash(pat);
    if (isAbsolute(pat)) {
      if (absNorm.toLowerCase() === patNorm.toLowerCase() || absNorm.toLowerCase().startsWith(patNorm.toLowerCase() + "/")) {
        return true;
      }
      const patRel = normSlash(relative(wsAbs, resolve(pat)));
      if (!patRel.startsWith("..") && globToRegex(patRel).test(rel)) return true;
    } else {
      const clean = patNorm.replace(/^\.\//, "");
      if (rel.toLowerCase() === clean.toLowerCase() || rel.toLowerCase().startsWith(clean.toLowerCase() + "/")) {
        return true;
      }
      if (globToRegex(clean).test(rel)) return true;
    }
  }
  return false;
}

const UNQUOTED_SHELL_OP_RE = /([;&|><`]|[$]\()/;
const BLOCKED_BIN_RE = /(?:^|\s)(rm|del|erase|rmdir|rd|remove-item|curl|wget|invoke-webrequest|iwr|irm|ssh|scp|cmd)(?=$|\s)/i;
const BLOCKED_SHELL_BIN_RE = /(?:^|\s)(powershell|pwsh)(?=$|\s)/i;
const BLOCKED_INLINE_PS_RE = /(?:^|[\s;|&"'()])(remove-item|ri|iex|invoke-expression|start-process|saps|set-content|sc|out-file|new-object|webclient|new-webserviceproxy|invoke-webrequest|invoke-restmethod|iwr|irm|curl|wget|rm|del|erase|rmdir|rd|ssh|scp|cmd\.exe|-enc(?:odedcommand)?)(?=$|[\s;|&"'()])|\[(?:system\.)?io\.file\]|\[(?:system\.)?net\.webclient\]/i;
const BLOCKED_NODE_EVAL_RE = /\b(?:require\s*\(\s*['"](?:node:)?(?:fs|child_process|http|https|net|dgram)['"]\s*\)|import\s*\(\s*['"](?:node:)?(?:fs|child_process|http|https|net|dgram)['"]\s*\)|unlinkSync|rmSync|writeFileSync|execSync|spawnSync)\b/i;

function scanUnquotedCommand(cmd) {
  let unquoted = "";
  let quote = null;
  for (let i = 0; i < cmd.length; i++) {
    const c = cmd[i];
    if (quote) {
      if (c === "\\" && cmd[i + 1] === quote) {
        i++;
      } else if (c === "\\" && cmd[i + 1] === "\\" && cmd[i + 2] === quote) {
        i++;
      } else if (c === quote) {
        quote = null;
        unquoted += " ";
      }
    } else if (c === '"' || c === "'") {
      quote = c;
      unquoted += " ";
    } else {
      unquoted += c;
    }
  }
  return { unquoted, unclosedQuote: quote };
}

export function validateCommand(command, allowList) {
  const cmd = String(command || "").trim();
  if (!cmd) return { ok: false, reason: "Empty command" };
  if (/[\r\n]/.test(cmd)) {
    return { ok: false, reason: "Command contains forbidden newline character" };
  }
  const lower = cmd.toLowerCase();
  const matchedPrefix = (allowList || [])
    .map((p) => String(p || "").trim())
    .find((p) => p && (lower === p.toLowerCase() || lower.startsWith(p.toLowerCase() + " ")));
  if (!matchedPrefix) {
    return {
      ok: false,
      reason: `Command does not start with an allowed prefix: [${(allowList || []).join(", ")}]`,
    };
  }
  const { unquoted, unclosedQuote } = scanUnquotedCommand(cmd);
  if (unclosedQuote) {
    return { ok: false, reason: `Command has unclosed ${unclosedQuote} quote` };
  }
  const opMatch = unquoted.match(UNQUOTED_SHELL_OP_RE);
  if (opMatch) {
    return {
      ok: false,
      reason: `Command contains forbidden unquoted shell operator "${opMatch[1]}" (quote inline code arguments or run a single command)`,
    };
  }
  const binMatch = unquoted.match(BLOCKED_BIN_RE);
  if (binMatch) {
    return { ok: false, reason: `Command contains blocked executable "${binMatch[1]}"` };
  }
  const isPsPrefix = /^(powershell|pwsh)(\s|$)/i.test(matchedPrefix);
  if (!isPsPrefix) {
    const shMatch = unquoted.match(BLOCKED_SHELL_BIN_RE);
    if (shMatch) {
      return { ok: false, reason: `Command contains blocked shell executable "${shMatch[1]}"` };
    }
    if (/^(node|npx)(\s|$)/i.test(matchedPrefix) && /(?:^|\s)(?:-e|--eval)(?=$|\s)/i.test(unquoted)) {
      const nodeBad = cmd.match(BLOCKED_NODE_EVAL_RE);
      if (nodeBad) {
        return { ok: false, reason: `Node inline eval contains blocked API "${nodeBad[0]}"` };
      }
    }
  } else {
    if (cmd.includes("`")) {
      return { ok: false, reason: "PowerShell command contains backtick escape obfuscation" };
    }
    const psDangerous = cmd.match(BLOCKED_INLINE_PS_RE);
    if (psDangerous) {
      return { ok: false, reason: `PowerShell command contains blocked destructive/network cmdlet "${psDangerous[0].trim()}"` };
    }
  }
  return { ok: true };
}

export function splitArgs(cmd) {
  const out = [];
  let cur = "";
  let quote = null;
  let hasToken = false;
  for (let i = 0; i < cmd.length; i++) {
    const c = cmd[i];
    if (quote) {
      if (c === "\\" && cmd[i + 1] === quote) {
        cur += quote;
        i++;
      } else if (c === "\\" && cmd[i + 1] === "\\" && cmd[i + 2] === quote) {
        cur += "\\";
        i++;
      } else if (c === quote) {
        quote = null;
      } else {
        cur += c;
      }
    } else if (c === '"' || c === "'") {
      quote = c;
      hasToken = true;
    } else if (/\s/.test(c)) {
      if (hasToken) {
        out.push(cur);
        cur = "";
        hasToken = false;
      }
    } else {
      cur += c;
      hasToken = true;
    }
  }
  if (hasToken) out.push(cur);
  return out;
}

export function isToolResultErrorOrEmpty(toolOut) {
  const s = String(toolOut ?? "").trim();
  if (!s) return true;
  return /^(Error:|Disallowed|Command not allowed|No matches|\(no matches\)|\[\]|exit=[1-9]\d*\b)/i.test(s);
}

export function executeTool(toolName, args, ctx) {
  const { workspace, owns, allowList, filesChanged } = ctx;
  if (toolName === "list_dir") {
    const dir = resolveInsideWorkspace(workspace, args?.path || ".");
    if (!existsSync(dir)) return `Error: directory not found: ${dir}`;
    const entries = readdirSync(dir, { withFileTypes: true })
      .filter((e) => !SKIP_DIRS.has(e.name))
      .slice(0, 200)
      .map((e) => (e.isDirectory() ? `${e.name}/` : e.name));
    return entries.length ? entries.join("\n") : "(empty directory)";
  }

  if (toolName === "read_file") {
    const filePath = resolveInsideWorkspace(workspace, args?.path);
    if (!existsSync(filePath)) return `Error: file not found: ${args?.path}`;
    const st = statSync(filePath);
    if (!st.isFile()) return `Error: not a file: ${args?.path}`;
    if (st.size > 2 * 1024 * 1024) return `Error: file too large (>2MB): ${args?.path}`;
    const allLines = readFileSync(filePath, "utf8").split(/\r?\n/);
    const start = Math.max(1, Number(args?.startLine || 1));
    const end = Math.min(allLines.length, Number(args?.endLine || Math.min(allLines.length, start + 299)));
    const cappedEnd = Math.min(end, start + 299);
    const out = [`File: ${relative(workspace, filePath)} (showing L${start}-L${cappedEnd} of ${allLines.length})`];
    for (let i = start; i <= cappedEnd; i++) {
      out.push(`L${i}: ${allLines[i - 1]}`);
    }
    return out.join("\n");
  }

  if (toolName === "search") {
    const dir = resolveInsideWorkspace(workspace, args?.dir || ".");
    const pattern = String(args?.pattern || "").trim();
    if (!pattern) return "Error: empty search pattern";
    const rg = spawnSync("rg", ["-n", "--max-count", "100", "--no-heading", "--fixed-strings", "--", pattern, dir], {
      encoding: "utf8",
      timeout: 15000,
      windowsHide: true,
    });
    if (!rg.error && (rg.status === 0 || rg.status === 1)) {
      const txt = (rg.stdout || "").trim();
      return txt ? txt.split(/\r?\n/).slice(0, 100).join("\n") : "(no matches)";
    }
    // Pure JS fallback
    const hits = [];
    const queue = [dir];
    while (queue.length && hits.length < 100) {
      const cur = queue.shift();
      let ents = [];
      try { ents = readdirSync(cur, { withFileTypes: true }); } catch { continue; }
      for (const e of ents) {
        if (hits.length >= 100) break;
        if (e.isDirectory()) {
          if (!SKIP_DIRS.has(e.name)) queue.push(join(cur, e.name));
        } else if (e.isFile()) {
          const fp = join(cur, e.name);
          try {
            if (statSync(fp).size > 512 * 1024) continue;
            const ls = readFileSync(fp, "utf8").split(/\r?\n/);
            for (let i = 0; i < ls.length && hits.length < 100; i++) {
              if (ls[i].includes(pattern)) hits.push(`${relative(workspace, fp)}:${i + 1}:${ls[i].slice(0, 160)}`);
            }
          } catch {}
        }
      }
    }
    return hits.length ? hits.join("\n") : "(no matches)";
  }

  if (toolName === "write_file") {
    const filePath = resolveInsideWorkspace(workspace, args?.path);
    if (!isPathOwned(workspace, filePath, owns)) {
      return `Error: write refused — "${args?.path}" is outside owns [${owns.join(", ")}]`;
    }
    mkdirSync(dirname(filePath), { recursive: true });
    writeFileSync(filePath, String(args?.content ?? ""), "utf8");
    const rel = normSlash(relative(workspace, filePath));
    if (!filesChanged.includes(rel)) filesChanged.push(rel);
    return `Wrote ${rel} (${Buffer.byteLength(String(args?.content ?? ""), "utf8")} bytes)`;
  }

  if (toolName === "edit_file") {
    const filePath = resolveInsideWorkspace(workspace, args?.path);
    if (!isPathOwned(workspace, filePath, owns)) {
      return `Error: edit refused — "${args?.path}" is outside owns [${owns.join(", ")}]`;
    }
    if (!existsSync(filePath)) return `Error: file not found: ${args?.path}`;
    const target = String(args?.target ?? "");
    const replacement = String(args?.replacement ?? "");
    if (!target) return "Error: empty target string";
    const cur = readFileSync(filePath, "utf8");
    const applied = applyTextPatches(cur, [{ target, replacement }], { requireUnique: true });
    if (!applied.ok) return `Error: ${applied.errors.join("; ")} in ${args?.path}`;
    writeFileSync(filePath, applied.content, "utf8");
    const rel = normSlash(relative(workspace, filePath));
    if (!filesChanged.includes(rel)) filesChanged.push(rel);
    return `Edited ${rel}`;
  }

  if (toolName === "run_command") {
    const check = validateCommand(args?.command, allowList);
    if (!check.ok) return `Error: command refused — ${check.reason}`;
    const parts = splitArgs(String(args.command));
    const exe = parts[0];
    const cmdArgs = parts.slice(1);
    const res = spawnSync(exe, cmdArgs, {
      cwd: resolve(workspace),
      encoding: "utf8",
      timeout: 5 * 60 * 1000,
      windowsHide: true,
      shell: false,
    });
    if (res.error) return `Error running "${exe}": ${res.error.message}`;
    const combined = `${res.stdout || ""}${res.stderr ? "\n" + res.stderr : ""}`.trim();
    const trimmed = combined.length > 8000 ? combined.slice(0, 8000) + "\n...(truncated)" : combined;
    return `exit=${res.status ?? 0}\n${trimmed || "(no output)"}`;
  }

  if (toolName === "finish") {
    return `__FINISH__:${String(args?.summary || "Completed.")}`;
  }

  return `Error: unknown tool "${toolName}"`;
}

const TOOL_DEFS = [
  {
    type: "function",
    function: {
      name: "list_dir",
      description: "List files and subdirectories inside the workspace.",
      parameters: { type: "object", properties: { path: { type: "string", description: "Relative path inside workspace (default '.')." } } },
    },
  },
  {
    type: "function",
    function: {
      name: "read_file",
      description: "Read up to 300 lines of a file inside the workspace with line numbers.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          startLine: { type: "integer" },
          endLine: { type: "integer" },
        },
        required: ["path"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "search",
      description: "Search for literal text inside the workspace (max 100 matches).",
      parameters: {
        type: "object",
        properties: {
          pattern: { type: "string" },
          dir: { type: "string" },
        },
        required: ["pattern"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "write_file",
      description: "Create or overwrite a file inside your assigned owns paths.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          content: { type: "string" },
        },
        required: ["path", "content"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "edit_file",
      description: "Replace an exact target string inside a file within your assigned owns paths.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          target: { type: "string" },
          replacement: { type: "string" },
        },
        required: ["path", "target", "replacement"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "run_command",
      description: "Run an allow-listed build/test/inspect command inside the workspace.",
      parameters: {
        type: "object",
        properties: { command: { type: "string" } },
        required: ["command"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "finish",
      description: "Finish the task and report a concise summary of what you did and verified.",
      parameters: {
        type: "object",
        properties: { summary: { type: "string" } },
        required: ["summary"],
      },
    },
  },
];

async function resolveOllamaHost() {
  return resolveOllamaEndpoint();
}

function postTelemetry(endpoint, path, obj) {
  if (isTestIsolated() || !endpoint?.monitorBaseUrl) return Promise.resolve();
  return httpRequestJson(`${endpoint.monitorBaseUrl}${path}`, {
    method: "POST",
    headers: endpoint.headers || {},
    body: obj,
    timeoutMs: 1500,
  }).catch(() => {});
}

async function acquireSlot(deadlineMs) {
  mkdirSync(SLOTS_DIR, { recursive: true });
  const host = getMachineName();
  while (Date.now() < deadlineMs) {
    for (let idx = 1; idx <= MAX_SLOTS; idx++) {
      const slotPath = join(SLOTS_DIR, `slot-${idx}.lock`);
      if (existsSync(slotPath)) {
        try {
          const st = statSync(slotPath);
          const ageMin = (Date.now() - st.mtimeMs) / 60000;
          let stale = ageMin > 95;
          if (!stale) {
            const txt = readFileSync(slotPath, "utf8");
            const m = txt.match(/^([^:]+):(\d+)/);
            if (m && m[1].toLowerCase() === host.toLowerCase() && !isPidAlive(Number(m[2]))) stale = true;
          }
          if (stale) unlinkSync(slotPath);
        } catch {}
      }
      try {
        const fd = openSync(slotPath, "wx");
        writeSync(fd, `${host}:${process.pid}\n`);
        closeSync(fd);
        return { slotPath, slotNum: idx };
      } catch {}
    }
    await new Promise((r) => setTimeout(r, 25));
  }
  return null;
}

function releaseSlot(slotPath) {
  if (!slotPath) return;
  try { unlinkSync(slotPath); } catch {}
}

function callOllamaChat(endpoint, messages, onTick, prefixHash = "") {
  return new Promise((resolvePromise, reject) => {
    const parsed = new URL(`${endpoint.ollamaBaseUrl}/api/chat`);
    const mod = parsed.protocol === "https:" ? https : http;
    const body = JSON.stringify({
      model: MODEL,
      messages,
      tools: TOOL_DEFS,
      stream: true,
      think: false,
      options: { temperature: 0 },
    });
    const req = mod.request(
      {
        protocol: parsed.protocol,
        hostname: parsed.hostname,
        port: parsed.port || (parsed.protocol === "https:" ? 443 : 80),
        path: parsed.pathname + parsed.search,
        method: "POST",
        timeout: 300000,
        agent: parsed.protocol === "https:" ? KEEP_ALIVE_HTTPS_AGENT : KEEP_ALIVE_HTTP_AGENT,
        headers: {
          ...(endpoint.headers || {}),
          "Content-Type": "application/json; charset=utf-8",
          "Content-Length": Buffer.byteLength(body, "utf8"),
          "X-Aide-Priority": "swarm",
          ...(prefixHash ? { "X-Aide-Prefix-Hash": prefixHash } : {}),
        },
      },
      (res) => {
        res.setEncoding("utf8");
        let rawErr = "";
        let buf = "";
        let content = "";
        const toolCalls = [];
        let promptEvalCount = 0;
        let evalCount = 0;
        let evalDuration = 0;
        let tokChunks = 0;
        let firstTokMs = -1;
        let lastTickMs = 0;
        let prevTickChunks = 0;
        const startMs = Date.now();

        const processLine = (line) => {
          const trimmed = line.trim();
          if (!trimmed) return;
          let chunk;
          try { chunk = JSON.parse(trimmed); } catch { return; }
          const m = chunk?.message;
          if (m) {
            let hasTok = false;
            if (typeof m.content === "string" && m.content.length > 0) {
              content += m.content;
              hasTok = true;
            } else if (typeof m.thinking === "string" && m.thinking.length > 0) {
              hasTok = true;
            }
            if (Array.isArray(m.tool_calls) && m.tool_calls.length > 0) {
              for (const tc of m.tool_calls) toolCalls.push(tc);
              hasTok = true;
            }
            if (Number(chunk?._tool_tokens || 0) > 0) {
              hasTok = true;
            }
            if (hasTok) {
              const now = Date.now();
              if (firstTokMs < 0) {
                firstTokMs = now;
                lastTickMs = now;
              }
              if (Number(chunk?._tool_tokens || 0) > 0) {
                tokChunks += Number(chunk._tool_tokens);
              } else {
                tokChunks++;
              }
            }
          }
          const now = Date.now();
          if (onTick && firstTokMs >= 0 && now - lastTickMs >= 500 && tokChunks > prevTickChunks) {
            const dtSec = (now - lastTickMs) / 1000;
            const delta = tokChunks - prevTickChunks;
            const liveTps = (delta >= 3 && dtSec >= 0.25)
              ? Math.round((delta / dtSec) * 10) / 10
              : Math.round((tokChunks / Math.max(0.1, (now - firstTokMs) / 1000)) * 10) / 10;
            lastTickMs = now;
            prevTickChunks = tokChunks;
            try { onTick(liveTps); } catch {}
          }
          if (chunk?.done === true) {
            if (chunk.prompt_eval_count) promptEvalCount = Number(chunk.prompt_eval_count);
            if (chunk.eval_count) evalCount = Number(chunk.eval_count);
            if (chunk.eval_duration) evalDuration = Number(chunk.eval_duration);
          }
        };

        res.on("data", (chunk) => {
          if (res.statusCode < 200 || res.statusCode >= 300) {
            rawErr += chunk;
            return;
          }
          buf += chunk;
          let nl;
          while ((nl = buf.indexOf("\n")) >= 0) {
            processLine(buf.slice(0, nl));
            buf = buf.slice(nl + 1);
          }
        });
        res.on("end", () => {
          if (res.statusCode < 200 || res.statusCode >= 300) {
            return reject(new Error(`Ollama HTTP ${res.statusCode}: ${rawErr.slice(0, 240)}`));
          }
          if (buf.trim()) processLine(buf);
          resolvePromise({
            message: {
              role: "assistant",
              content,
              ...(toolCalls.length ? { tool_calls: toolCalls } : {}),
            },
            prompt_eval_count: promptEvalCount,
            eval_count: evalCount,
            eval_duration: evalDuration,
            elapsed_ms: Date.now() - startMs,
          });
        });
      }
    );
    req.on("timeout", () => { req.destroy(); reject(new Error("Ollama request timed out")); });
    req.on("error", reject);
    req.write(body, "utf8");
    req.end();
  });
}

function saveState(jobFile, state) {
  state.updatedAt = new Date().toISOString();
  writeFileAtomic(jobFile, JSON.stringify(state, null, 2));
}

function recordTelemetryFinish(endpoint, state, totalPromptTok, totalCompTok, lastTps, durationMs) {
  if (isTestIsolated()) return;
  const now = new Date().toISOString();
  const srcHost = getMachineName();
  const targetHost = endpoint?.host || "offline";
  const rec = {
    ts: now,
    jobId: state.jobId,
    slot: state.slot || 0,
    sourceHost: srcHost,
    targetHost,
    model: MODEL,
    mode: "local-agent",
    summary: `${state.label}: ${state.summary || state.error || state.lastAction || "finished"}`.slice(0, 90),
    promptTokens: totalPromptTok,
    completionTokens: totalCompTok,
    tokensPerSec: lastTps,
    durationMs,
    cacheHit: false,
    status: state.status,
  };
  try {
    mkdirSync(STATE_DIR, { recursive: true });
    appendFileSync(TELEMETRY_FILE, JSON.stringify(rec) + "\n", "utf8");
    appendFileSync(USAGE_LOG_FILE, `${now}\t${srcHost}\t${targetHost}\tlocal-agent\t${totalPromptTok * 4}\t${totalCompTok * 4}\n`, "utf8");
    writeFileSync(LAST_CALL_FILE, now, "utf8");
    writeFileSync(join(STATE_DIR, "last-llm-call.txt"), now, "utf8");
  } catch {}
  return postTelemetry(endpoint, "/ingest/finish", rec);
}

export async function runAgentJob(jobFile) {
  const state = JSON.parse(readFileSync(jobFile, "utf8"));
  const cfg = loadSwarmConfig();
  const maxSteps = Math.max(1, Number(state.maxSteps || cfg.agent?.maxSteps || 60));
  const maxMinutes = Math.max(1, Number(state.maxMinutes || cfg.agent?.maxMinutes || 30));
  const allowList = Array.isArray(cfg.agent?.commandAllowList) ? cfg.agent.commandAllowList : [];
  const startMs = Date.now();
  const deadlineMs = startMs + maxMinutes * 60 * 1000;

  state.status = "running";
  state.step = 0;
  state.maxSteps = maxSteps;
  state.filesChanged = state.filesChanged || [];
  state.recentActions = Array.isArray(state.recentActions) ? state.recentActions : [];
  state.lastAction = "starting";
  saveState(jobFile, state);

  const disabledReason = await getLocalAiDisabledReason();
  if (disabledReason) {
    state.status = "error";
    state.error = `Local AI disabled (${disabledReason}) — cannot run during training or quiet hours`;
    saveState(jobFile, state);
    return state;
  }

  const breakerReason = getCircuitBreakerReason();
  if (breakerReason) {
    state.status = "error";
    state.error = `Local AI paused (${breakerReason})`;
    saveState(jobFile, state);
    return state;
  }

  const host = await resolveOllamaHost();
  if (!host) {
    recordLocalFailure("ServerPC Ollama (11434) unreachable", { immediateOpen: false });
    state.status = "error";
    state.error = "ServerPC Ollama (11434) unreachable";
    saveState(jobFile, state);
    return state;
  }

  const slot = await acquireSlot(deadlineMs);
  if (!slot) {
    state.status = "error";
    state.error = `Timed out waiting for one of the ${MAX_SLOTS} local qwen4 slots`;
    saveState(jobFile, state);
    return state;
  }
  state.slot = slot.slotNum;
  saveState(jobFile, state);

  postTelemetry(host, "/ingest/start", {
    ts: new Date().toISOString(),
    jobId: state.jobId,
    slot: slot.slotNum,
    sourceHost: getMachineName(),
    targetHost: host.host,
    model: MODEL,
    mode: "local-agent",
    summary: `${state.label}: step 0/${maxSteps} — ${String(state.prompt || "").split(/\r?\n/)[0].slice(0, 60)}`,
    status: "running",
  });

  const owns = Array.isArray(state.owns) ? state.owns : [];
  const messages = [
    {
      role: "system",
      content: [
        `You are local agent "${state.label}" running on qwen4.`,
        `Workspace root: ${resolve(state.workspace)}`,
        `Owned paths you may write/edit: ${owns.length ? owns.join(", ") : "(read-only — no write paths owned)"}`,
        `Allowed run_command prefixes: ${allowList.join(", ")}`,
        `Rules: You are built to handle long, tedious, multi-file tasks thoroughly with 0 cloud tokens. Inspect files using tools, make complete edits ONLY to owned paths, verify with an allowed run_command when appropriate (run_command uses shell=false, so pass a single command starting with an allowed prefix and quote inline code arguments cleanly), NEVER repeat a failed, blocked, or empty tool call (if search returns "(no matches)" or a command fails, move on immediately), and call finish(summary) as soon as the task is complete.`,
      ].join("\n"),
    },
    { role: "user", content: String(state.prompt || "") },
  ];

  let totalPromptTok = 0;
  let totalCompTok = 0;
  let lastTps = 0;
  let consecutiveFailCount = 0;
  const callSigCounts = new Map();
  const callSigLastFail = new Map();
  const ctx = { workspace: state.workspace, owns, allowList, filesChanged: state.filesChanged };

  const jobPrefixHash = createHash("sha256").update(`agent:${state.jobId}`).digest("hex").slice(0, 16);

  try {
    for (let step = 1; step <= maxSteps; step++) {
      const midDisabled = await getLocalAiDisabledReason();
      if (midDisabled) {
        state.status = "error";
        state.error = `Yielded GPU: ${midDisabled}`;
        break;
      }
      if (Date.now() >= deadlineMs) {
        state.status = "error";
        state.error = `Exceeded ${maxMinutes}m time limit at step ${step - 1}`;
        break;
      }
      state.step = step;
      state.lastAction = `step ${step}/${maxSteps}: generating`;
      saveState(jobFile, state);
      const srcHost = getMachineName();
      postTelemetry(host, "/ingest/tick", {
        jobId: state.jobId,
        slot: slot.slotNum,
        sourceHost: srcHost,
        mode: "local-agent",
        tokensPerSec: lastTps,
        summary: `${state.label}: ${state.lastAction}`,
      });

      const resp = await callOllamaChat(host, messages, (liveTps) => {
        state.tokensPerSec = liveTps;
        postTelemetry(host, "/ingest/tick", {
          jobId: state.jobId,
          slot: slot.slotNum,
          sourceHost: srcHost,
          mode: "local-agent",
          tokensPerSec: liveTps,
          summary: `${state.label}: ${state.lastAction}`,
        });
      }, jobPrefixHash);
      const pTok = Number(resp.prompt_eval_count || 0);
      const cTok = Number(resp.eval_count || 0);
      totalPromptTok += pTok;
      totalCompTok += cTok;
      if (Number(resp.eval_duration || 0) > 0 && cTok > 0) {
        lastTps = Math.round((cTok / (Number(resp.eval_duration) / 1e9)) * 10) / 10;
      }
      state.tokensPerSec = lastTps;

      const msg = resp.message || {};
      const toolCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
      messages.push({
        role: "assistant",
        content: String(msg.content || ""),
        ...(toolCalls.length ? { tool_calls: toolCalls } : {}),
      });

      if (toolCalls.length === 0) {
        state.status = "done";
        state.summary = String(msg.content || "Completed without explicit finish() call.").trim().slice(0, 1200);
        state.lastAction = `step ${step}/${maxSteps}: completed`;
        break;
      }

      let finished = false;
      let escalateLoopBreaker = false;
      for (const tc of toolCalls) {
        const fnName = tc?.function?.name || "";
        let fnArgs = tc?.function?.arguments ?? {};
        if (typeof fnArgs === "string") {
          try { fnArgs = JSON.parse(fnArgs); } catch { fnArgs = {}; }
        }
        const targetHint = fnArgs?.path || fnArgs?.command || fnArgs?.pattern || "";
        state.lastAction = `step ${step}/${maxSteps}: ${fnName}${targetHint ? " " + String(targetHint).slice(0, 40) : ""}`;
        saveState(jobFile, state);
        postTelemetry(host, "/ingest/tick", {
          jobId: state.jobId,
          slot: slot.slotNum,
          sourceHost: srcHost,
          mode: "local-agent",
          tokensPerSec: 0,
          summary: `${state.label}: ${state.lastAction}`,
        });

        const callSig = `${fnName}:${JSON.stringify(fnArgs).slice(0, 500)}`;
        const prevCount = callSigCounts.get(callSig) || 0;
        const prevWasFail = callSigLastFail.get(callSig) === true;
        let result;
        let shortCircuited = false;
        if (fnName !== "finish" && ((prevCount >= 2 && prevWasFail) || prevCount >= 3)) {
          shortCircuited = true;
          result = `[LOOP-BREAKER] Refused to re-run identical ${fnName} call (already attempted ${prevCount} times with ${prevWasFail ? "error/empty result" : "identical result"}). STOP retrying this call. Use a different approach, proceed directly with editing your owned files, or call finish(summary) immediately if your work is complete.`;
        } else {
          try {
            result = executeTool(fnName, fnArgs, ctx);
          } catch (err) {
            result = `Error: ${err.message}`;
          }
        }

        if (typeof result === "string" && result.startsWith("__FINISH__:")) {
          state.status = "done";
          state.summary = result.slice("__FINISH__:".length).trim();
          state.lastAction = `step ${step}/${maxSteps}: finished`;
          state.recentActions.push(`step ${step}: finish -> ok`);
          if (state.recentActions.length > 6) state.recentActions = state.recentActions.slice(-6);
          finished = true;
          break;
        }

        let toolOut = String(result);
        const isEmptyOrErr = shortCircuited || isToolResultErrorOrEmpty(toolOut);
        callSigCounts.set(callSig, prevCount + 1);
        callSigLastFail.set(callSig, isEmptyOrErr);

        const actionEntry = `step ${step}: ${fnName}${targetHint ? " " + String(targetHint).slice(0, 50) : ""} -> ${shortCircuited ? "loop-blocked" : isEmptyOrErr ? "err/empty" : "ok"}`;
        state.recentActions.push(actionEntry);
        if (state.recentActions.length > 6) state.recentActions = state.recentActions.slice(-6);

        if (!isEmptyOrErr && (fnName === "write_file" || fnName === "edit_file")) {
          callSigCounts.clear();
          callSigLastFail.clear();
        }

        if (isEmptyOrErr) {
          consecutiveFailCount++;
          state.lastToolError = `${fnName}: ${toolOut.replace(/\s+/g, " ").trim().slice(0, 240)}`;
          if (!shortCircuited && consecutiveFailCount >= 3 && consecutiveFailCount < 5) {
            toolOut +=
              "\n\n[LOOP-BREAKER] Multiple consecutive tool calls failed, were disallowed, or returned empty results. STOP retrying this lookup/command. Proceed directly with editing your owned files using the information you have, or call finish(summary) immediately if your file changes are already complete.";
          }
          if (consecutiveFailCount >= 5) {
            escalateLoopBreaker = true;
          }
        } else {
          consecutiveFailCount = 0;
        }

        messages.push({ role: "tool", content: toolOut });
      }
      if (finished) break;

      const remaining = maxSteps - step;
      const wrapUpAt = maxSteps >= 6 ? 3 : maxSteps >= 3 ? 1 : 0;
      if (escalateLoopBreaker) {
        messages.push({
          role: "user",
          content:
            `[LOOP-BREAKER] You have hit ${consecutiveFailCount} consecutive failed, blocked, or empty tool calls. STOP retrying commands or searches immediately. Make any remaining edits to your owned files now, or call finish(summary) immediately summarizing what you completed and any blocker.`,
        });
      } else if (wrapUpAt > 0 && remaining === wrapUpAt) {
        messages.push({
          role: "user",
          content: `[STEP BUDGET] Only ${remaining} step(s) remaining (${step}/${maxSteps}). Stop exploring or retrying commands. Finish any remaining edits to your owned files now and call finish(summary).`,
        });
      } else if (maxSteps >= 6 && remaining === 1) {
        messages.push({
          role: "user",
          content: `[FINAL STEP] This is your final step (${maxSteps}/${maxSteps}). Call finish(summary) immediately summarizing what you changed and verified.`,
        });
      }

      if (step === maxSteps) {
        if (Array.isArray(state.filesChanged) && state.filesChanged.length > 0) {
          state.status = "done";
          state.summary = `Completed edits to ${state.filesChanged.join(", ")} (reached step cap ${maxSteps}/${maxSteps}; auto-wrapped).`;
          state.lastAction = `step ${step}/${maxSteps}: auto-wrapped`;
        } else {
          state.status = "error";
          state.error = `Reached maxSteps (${maxSteps}) without calling finish()`;
        }
      }
    }
  } catch (err) {
    state.status = "error";
    state.error = err?.message || String(err);
  } finally {
    releaseSlot(slot.slotPath);
    state.durationMs = Date.now() - startMs;
    saveState(jobFile, state);
    await recordTelemetryFinish(host, state, totalPromptTok, totalCompTok, lastTps, state.durationMs);
  }
  return state;
}

// CLI entrypoint
const isDirect = process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url));
if (isDirect) {
  const idx = process.argv.indexOf("--job-file");
  const jobFile = idx >= 0 ? process.argv[idx + 1] : "";
  if (!jobFile || !existsSync(jobFile)) {
    process.stderr.write("Usage: node local-agent-runner.mjs --job-file <path>\n");
    process.exit(2);
  }
  runAgentJob(jobFile)
    .then(() => process.exit(0))
    .catch((err) => {
      process.stderr.write((err?.message || String(err)) + "\n");
      process.exit(1);
    });
}

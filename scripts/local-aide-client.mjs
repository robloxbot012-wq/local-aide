import { execFileSync, spawnSync } from "node:child_process";
import crypto from "node:crypto";
import {
  appendFileSync,
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  statSync,
  unlinkSync,
  utimesSync,
  writeFileSync,
  writeSync,
} from "node:fs";
import http from "node:http";
import https from "node:https";
import { join, resolve } from "node:path";
import {
  detectCallerPlatform,
  getCallerTag,
  getMachineName,
  getModelName,
  httpRequestJson,
  invalidateEndpointCache,
  isPidAlive,
  isTestIsolated,
  resolveOllamaEndpoint,
  STATE_DIR,
} from "./runtime-config.mjs";
import { getLocalAiDisabledReason } from "./training-guard.mjs";
import { getCircuitBreakerReason, recordLocalFailure, recordLocalSuccess } from "./circuit-breaker.mjs";

const CACHE_DIR = join(STATE_DIR, "cache");
const OUTPUTS_DIR = join(STATE_DIR, "outputs");
const SLOTS_DIR = join(STATE_DIR, "slots");
const USAGE_LOG = join(STATE_DIR, "usage.log");
const TELEMETRY_LOG = join(STATE_DIR, "telemetry.jsonl");
const LAST_CALL_FILE = join(STATE_DIR, "last-call.txt");
const LAST_LLM_CALL_FILE = join(STATE_DIR, "last-llm-call.txt");
const MAX_SLOTS = 5;
const KEEP_ALIVE_HTTP_AGENT = new http.Agent({ keepAlive: true, maxSockets: 16 });
const MAX_FILES_CHARS = 80000;
const SLOT_WAIT_MAX_MS = 12000;
const SHORT_CIRCUIT_MAX_CHARS = 1800;
const SHORT_CIRCUIT_MAX_LINES = 40;
const CACHE_TTL_MS = 7 * 24 * 60 * 60 * 1000;
const CACHE_MAX_BYTES = 250 * 1024 * 1024;
const CACHE_PRUNE_INTERVAL_MS = 5 * 60 * 1000;
export const COMPACT_THRESHOLD_BYTES = 2560;
export const OLLAMA_KEEP_ALIVE = "60m";
export const STATIC_SYSTEM_PREFIX =
  "You are Local Aide on ServerPC. Follow user instructions precisely and concisely. Cite exact file paths, line numbers, symbols, exit codes, and error lines when relevant. Output only what is requested with zero filler.";
const CACHE_SHIELD_DEFAULT_CAP_MS = 17500;
const CACHE_SHIELD_SLOT_WAIT_MS = 3500;
const CACHE_SHIELD_TTFT_MS = 12000;
const CACHE_SHIELD_IDLE_MS = 8000;
const CACHE_SHIELD_SECONDARY_MIN_MS = 5000;
const OUTPUTS_MAX_FILES = 100;
const OUTPUTS_MAX_BYTES = 50 * 1024 * 1024;
let _lastCachePruneMs = 0;

function getKeepAlive() {
  const raw = String(process.env.LOCAL_AIDE_KEEP_ALIVE || "").trim();
  return raw || OLLAMA_KEEP_ALIVE;
}

function buildSystemPrompt(extraSystemPrompt = "") {
  const extra = String(extraSystemPrompt || "").trim();
  if (!extra) return STATIC_SYSTEM_PREFIX;
  if (extra.startsWith(STATIC_SYSTEM_PREFIX)) return extra;
  return `${STATIC_SYSTEM_PREFIX}\n\n${extra}`;
}

export function isCacheShieldActive(input = {}) {
  if (input?.allowLongTimeout === true) return false;
  return detectCallerPlatform(input?.callerPlatform) === "antigravity";
}

export function computeCallBudgets(input = {}, modeTag = "prompt", promptBytes = 0) {
  const cacheShield = isCacheShieldActive(input);
  const envBudgetMs = Number(process.env.LOCAL_AIDE_TIMEOUT_MS || 0);
  const rawDefaultBudgetMs = modeTag === "files" || modeTag === "write" || modeTag === "edit" ? 90000 : 60000;
  const rawSyncCap = Number(process.env.LOCAL_AIDE_SYNC_CAP_MS || 0);
  const syncCapMs =
    Number.isFinite(rawSyncCap) && rawSyncCap >= 1000
      ? Math.min(95000, Math.round(rawSyncCap))
      : CACHE_SHIELD_DEFAULT_CAP_MS;

  const defaultBudgetMs = cacheShield ? Math.min(syncCapMs, rawDefaultBudgetMs) : rawDefaultBudgetMs;
  const requestedBudgetMs = Number(input.timeoutMs || envBudgetMs || defaultBudgetMs);
  const minBudgetMs = cacheShield ? Math.min(5000, syncCapMs) : 5000;
  const maxBudgetMs = cacheShield ? syncCapMs : 95000;
  const totalBudgetMs = Math.max(minBudgetMs, Math.min(maxBudgetMs, requestedBudgetMs));

  const maxSlotWaitMs = cacheShield ? CACHE_SHIELD_SLOT_WAIT_MS : SLOT_WAIT_MAX_MS;
  const envTtftMs = Number(process.env.LOCAL_AIDE_TTFT_MS || 0);
  const envIdleMs = Number(process.env.LOCAL_AIDE_IDLE_MS || 0);
  const baseTtftMs = Number(input.ttftMs || envTtftMs || (promptBytes > 40000 ? 35000 : 25000));
  const baseIdleMs = Number(input.idleStreamMs || envIdleMs || 15000);
  const ttftMs = cacheShield ? Math.min(CACHE_SHIELD_TTFT_MS, baseTtftMs) : baseTtftMs;
  const idleStreamMs = cacheShield ? Math.min(CACHE_SHIELD_IDLE_MS, baseIdleMs) : baseIdleMs;

  return {
    cacheShield,
    syncCapMs,
    defaultBudgetMs,
    totalBudgetMs,
    maxSlotWaitMs,
    ttftMs,
    idleStreamMs,
    secondaryMinMs: CACHE_SHIELD_SECONDARY_MIN_MS,
  };
}
const SKIP_DIRS = new Set([
  "node_modules", ".git", "dist", "build", "out", ".next", ".venv", "venv",
  "__pycache__", "target", "bin", "obj", ".idea", ".vscode", ".cursor", "coverage",
]);

async function acquireSlot(timeoutMs = SLOT_WAIT_MAX_MS) {
  mkdirSync(SLOTS_DIR, { recursive: true });
  const deadline = Date.now() + timeoutMs;
  const host = getMachineName();
  while (Date.now() < deadline) {
    for (let i = 1; i <= MAX_SLOTS; i++) {
      const slotPath = join(SLOTS_DIR, `slot-${i}.lock`);
      if (existsSync(slotPath)) {
        try {
          const st = statSync(slotPath);
          const ageMs = Date.now() - st.mtimeMs;
          let stale = ageMs > 95 * 60 * 1000;
          if (!stale) {
            const owner = readFileSync(slotPath, "utf8").trim();
            const m = owner.match(/^([^:]+):(\d+)/);
            if (m && m[1] === host && !isPidAlive(Number(m[2]))) stale = true;
          }
          if (stale) unlinkSync(slotPath);
        } catch {}
      }
      try {
        const fd = openSync(slotPath, "wx");
        writeSync(fd, `${host}:${process.pid}\n`);
        closeSync(fd);
        return { slotNum: i, slotPath };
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

export function normalizeForCache(text) {
  return String(text || "")
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map((line) => line.replace(/[ \t]+$/, ""))
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .replace(/\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})/g, "<ISO_TS>")
    .trim();
}

export function getActiveModelGeneration() {
  try {
    const amPath = join(STATE_DIR, "active-model.json");
    if (existsSync(amPath)) {
      const am = JSON.parse(readFileSync(amPath, "utf8"));
      const ver = String(am?.version || "base").trim() || "base";
      const dig = String(am?.digest || "").replace(/^sha256:/i, "").trim().slice(0, 12);
      return dig ? `${ver}@${dig}` : ver;
    }
  } catch {}
  return "base";
}

export function getPromptHash(model, sys, usr) {
  const normSys = normalizeForCache(sys);
  const normUsr = normalizeForCache(usr);
  const modelGen = getActiveModelGeneration();
  const raw = `v3|${model.length}:${model}@${modelGen}|${normSys.length}:${normSys}|${normUsr.length}:${normUsr}`;
  return crypto.createHash("sha256").update(raw, "utf8").digest("hex");
}

export function pruneCacheLru(cacheDir = CACHE_DIR, maxBytes = CACHE_MAX_BYTES, ttlMs = CACHE_TTL_MS) {
  let removedExpired = 0;
  let removedLru = 0;
  let remainingBytes = 0;
  try {
    if (!existsSync(cacheDir)) return { removedExpired, removedLru, remainingBytes };
    const now = Date.now();
    const groups = new Map();
    for (const name of readdirSync(cacheDir)) {
      let base = null;
      if (name.endsWith(".meta.json")) base = name.slice(0, -10);
      else if (name.endsWith(".txt")) base = name.slice(0, -4);
      else continue;
      const fullPath = join(cacheDir, name);
      try {
        const st = statSync(fullPath);
        if (!st.isFile()) continue;
        let g = groups.get(base);
        if (!g) {
          g = { files: [], totalBytes: 0, mtimeMs: 0 };
          groups.set(base, g);
        }
        g.files.push(fullPath);
        g.totalBytes += st.size;
        if (st.mtimeMs > g.mtimeMs) g.mtimeMs = st.mtimeMs;
      } catch {}
    }

    const active = [];
    for (const g of groups.values()) {
      if (now - g.mtimeMs > ttlMs) {
        for (const f of g.files) {
          try { unlinkSync(f); } catch {}
        }
        removedExpired++;
      } else {
        active.push(g);
        remainingBytes += g.totalBytes;
      }
    }

    if (remainingBytes > maxBytes) {
      active.sort((a, b) => a.mtimeMs - b.mtimeMs);
      for (const g of active) {
        if (remainingBytes <= maxBytes) break;
        for (const f of g.files) {
          try { unlinkSync(f); } catch {}
        }
        remainingBytes -= g.totalBytes;
        removedLru++;
      }
    }
  } catch {}
  return { removedExpired, removedLru, remainingBytes: Math.max(0, remainingBytes) };
}

export function pruneOutputsDir(outputsDir = OUTPUTS_DIR, maxFiles = OUTPUTS_MAX_FILES, maxBytes = OUTPUTS_MAX_BYTES) {
  let removed = 0;
  try {
    if (!existsSync(outputsDir)) return { removed };
    const entries = [];
    let totalBytes = 0;
    for (const name of readdirSync(outputsDir)) {
      if (!name.endsWith(".txt")) continue;
      const fullPath = join(outputsDir, name);
      try {
        const st = statSync(fullPath);
        if (!st.isFile()) continue;
        entries.push({ fullPath, size: st.size, mtimeMs: st.mtimeMs });
        totalBytes += st.size;
      } catch {}
    }
    if (entries.length <= maxFiles && totalBytes <= maxBytes) return { removed };
    entries.sort((a, b) => a.mtimeMs - b.mtimeMs);
    let remainingCount = entries.length;
    for (const e of entries) {
      if (remainingCount <= maxFiles && totalBytes <= maxBytes) break;
      try { unlinkSync(e.fullPath); } catch {}
      remainingCount--;
      totalBytes -= e.size;
      removed++;
    }
  } catch {}
  return { removed };
}

const ERROR_SIGNAL_RE =
  /(?:\b(?:error|err|fail(?:ed|ure)?|exception|traceback|panic|fatal|assert(?:ion)?|denied|timeout|timed out|refused|cannot|undefined|syntaxerror|typeerror|referenceerror|enoent|econnrefused|exit(?:ed)?\s*(?:code\s*)?[=:]\s*[1-9])\b|^\s*at\s+\S+:\d+|\S+\.(?:mjs|cjs|js|ts|tsx|py|cs|go|rs|java|cpp|c):\d+|ERR!|FAIL\b|[✗✘])/i;

export function compactTextDeterministic(text, maxChars = 1800) {
  const raw = String(text ?? "");
  const limit = Math.max(60, Math.floor(Number(maxChars) || 1800));
  if (raw.length <= limit) return raw;

  const cleaned = raw
    .replace(/\x1b\[[0-9;]*[a-zA-Z]/g, "")
    .replace(/\r\n?/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  if (cleaned.length <= limit) return cleaned;

  const lines = cleaned.split("\n");
  const truncateLine = (line, cap = 220) =>
    line.length > cap ? line.slice(0, Math.max(20, cap - 3)) + "..." : line;

  if (lines.length <= 4) {
    const marker = `\n... [omitted ${cleaned.length - limit} chars] ...\n`;
    const avail = Math.max(20, limit - marker.length);
    const headLen = Math.ceil(avail * 0.55);
    const tailLen = Math.max(0, avail - headLen);
    return `${cleaned.slice(0, headLen)}${marker}${tailLen > 0 ? cleaned.slice(-tailLen) : ""}`.slice(0, limit);
  }

  const maxLineCap = Math.min(220, Math.max(60, Math.floor(limit / 6)));
  const headBudget = Math.floor(limit * 0.34);
  const tailBudget = Math.floor(limit * 0.34);

  const headLines = [];
  let headUsed = 0;
  let headEndIdx = 0;
  for (let i = 0; i < lines.length; i++) {
    const l = truncateLine(lines[i], maxLineCap);
    const add = l.length + (headLines.length ? 1 : 0);
    if (headLines.length > 0 && headUsed + add > headBudget) break;
    if (headLines.length === 0 && add > headBudget) {
      headLines.push(l.slice(0, Math.max(20, headBudget - 3)) + "...");
      headUsed = headLines[0].length;
      headEndIdx = i + 1;
      break;
    }
    headLines.push(l);
    headUsed += add;
    headEndIdx = i + 1;
  }

  const tailLines = [];
  let tailUsed = 0;
  let tailStartIdx = lines.length;
  for (let i = lines.length - 1; i >= headEndIdx; i--) {
    const l = truncateLine(lines[i], maxLineCap);
    const add = l.length + (tailLines.length ? 1 : 0);
    if (tailLines.length > 0 && tailUsed + add > tailBudget) break;
    if (tailLines.length === 0 && add > tailBudget) {
      tailLines.unshift("..." + l.slice(-Math.max(20, tailBudget - 3)));
      tailUsed = tailLines[0].length;
      tailStartIdx = i;
      break;
    }
    tailLines.unshift(l);
    tailUsed += add;
    tailStartIdx = i;
  }

  const midCount = Math.max(0, tailStartIdx - headEndIdx);
  const signalEntries = [];
  const seenSignals = new Map();
  for (let i = headEndIdx; i < tailStartIdx; i++) {
    const rawLine = lines[i].trim();
    if (!rawLine || !ERROR_SIGNAL_RE.test(rawLine)) continue;
    const norm = rawLine.replace(/\s+/g, " ");
    const existingIdx = seenSignals.get(norm);
    if (existingIdx !== undefined) {
      signalEntries[existingIdx].count++;
    } else {
      seenSignals.set(norm, signalEntries.length);
      signalEntries.push({ lineNo: i + 1, text: truncateLine(rawLine, maxLineCap), count: 1 });
    }
  }

  const headBlock = headLines.join("\n");
  const tailBlock = tailLines.join("\n");
  const markerReserve = 96;
  const midBudget = Math.max(0, limit - headBlock.length - tailBlock.length - markerReserve);

  const pickedSignals = [];
  let midUsed = 0;
  for (const entry of signalEntries) {
    const suffix = entry.count > 1 ? ` (x${entry.count})` : "";
    const formatted = `L${entry.lineNo}: ${entry.text}${suffix}`;
    const add = formatted.length + (pickedSignals.length ? 1 : 0);
    if (midUsed + add > midBudget) break;
    pickedSignals.push(formatted);
    midUsed += add;
  }

  let out;
  if (pickedSignals.length > 0) {
    const header = `... [omitted ${midCount} middle lines; ${pickedSignals.length} key error/signal line(s)] ...`;
    out = `${headBlock}\n${header}\n${pickedSignals.join("\n")}\n... [tail] ...\n${tailBlock}`;
  } else {
    const extraEach = Math.floor(Math.max(0, limit - headBlock.length - tailBlock.length - 64) / 2);
    if (extraEach > 40) {
      let extraHeadUsed = 0;
      while (headEndIdx < tailStartIdx) {
        const l = truncateLine(lines[headEndIdx], maxLineCap);
        if (extraHeadUsed + l.length + 1 > extraEach) break;
        headLines.push(l);
        extraHeadUsed += l.length + 1;
        headEndIdx++;
      }
      let extraTailUsed = 0;
      while (tailStartIdx - 1 >= headEndIdx) {
        const l = truncateLine(lines[tailStartIdx - 1], maxLineCap);
        if (extraTailUsed + l.length + 1 > extraEach) break;
        tailLines.unshift(l);
        extraTailUsed += l.length + 1;
        tailStartIdx--;
      }
    }
    const omittedFinal = Math.max(0, tailStartIdx - headEndIdx);
    const marker = `\n... [omitted ${omittedFinal} lines] ...\n`;
    out = `${headLines.join("\n")}${marker}${tailLines.join("\n")}`;
  }

  if (out.length <= limit) return out;
  const clampMarker = "\n... [truncated] ...\n";
  const avail = Math.max(10, limit - clampMarker.length);
  const h = Math.ceil(avail * 0.55);
  const t = Math.max(0, avail - h);
  return `${out.slice(0, h)}${clampMarker}${t > 0 ? out.slice(-t) : ""}`.slice(0, limit);
}

function archiveRawOutput(outputsDir, jobId, text) {
  try {
    mkdirSync(outputsDir, { recursive: true });
    const rawPath = join(outputsDir, `${jobId}.txt`);
    writeFileSync(rawPath, text, "utf8");
    pruneOutputsDir(outputsDir);
    return rawPath;
  } catch {
    return null;
  }
}

export async function compactLargeOutput(
  endpoint,
  model,
  rawText,
  jobId,
  {
    mode = "prompt",
    thresholdBytes = COMPACT_THRESHOLD_BYTES,
    outputsDir = OUTPUTS_DIR,
    streamFn = streamOllamaChat,
    timeoutMs = 45000,
    skipLlm = false,
    fallbackDeterministic = true,
    maxDeterministicChars = 1800,
  } = {}
) {
  const text = String(rawText || "");
  const rawBytes = Buffer.byteLength(text, "utf8");
  if (mode === "compact" || mode === "git" || rawBytes <= thresholdBytes) {
    return { compacted: false, text, rawPath: null, rawBytes, compactBytes: rawBytes };
  }

  const rawPath = archiveRawOutput(outputsDir, jobId, text);
  const savedRef = rawPath ? `; full verbatim output saved to ${rawPath}` : "";

  const buildDeterministicResult = () => {
    const detBody = compactTextDeterministic(text, maxDeterministicChars);
    const compactBytes = Buffer.byteLength(detBody, "utf8");
    const footer = `\n\n[Auto-compacted (deterministic) from ${(rawBytes / 1024).toFixed(1)}KB -> ${(compactBytes / 1024).toFixed(1)}KB${savedRef}]`;
    return { compacted: true, deterministic: true, text: `${detBody}${footer}`, rawPath, rawBytes, compactBytes };
  };

  if (skipLlm || timeoutMs < CACHE_SHIELD_SECONDARY_MIN_MS || (!endpoint && streamFn === streamOllamaChat)) {
    return buildDeterministicResult();
  }

  try {
    const compPayload = {
      model,
      keep_alive: getKeepAlive(),
      messages: [
        {
          role: "system",
          content: buildSystemPrompt(
            "You are a technical output compactor. Preserve all exact file paths, line numbers, symbol names, error messages, exit codes, and key facts. Strip repetitive noise, progress bars, and boilerplate. Keep the result concise and under 500 tokens. Output only the compacted summary."
          ),
        },
        { role: "user", content: text.slice(0, 48000) },
      ],
      stream: true,
      think: false,
      options: { temperature: 0, num_predict: 512 },
    };
    const compRes = await streamFn(endpoint, compPayload, {
      timeoutMs,
      ttftMs: Math.min(timeoutMs, 10000),
      idleStreamMs: Math.min(timeoutMs, 8000),
    });
    const compactedBody = String(compRes?.content || "").trim();
    const compactBytes = Buffer.byteLength(compactedBody, "utf8");
    if (!compRes?.ok || !compactedBody || compactBytes >= rawBytes) {
      return fallbackDeterministic
        ? buildDeterministicResult()
        : { compacted: false, text, rawPath, rawBytes, compactBytes: rawBytes };
    }
    const footer = `\n\n[Auto-compacted from ${(rawBytes / 1024).toFixed(1)}KB -> ${(compactBytes / 1024).toFixed(1)}KB${savedRef}]`;
    return { compacted: true, text: `${compactedBody}${footer}`, rawPath, rawBytes, compactBytes };
  } catch {
    return fallbackDeterministic
      ? buildDeterministicResult()
      : { compacted: false, text, rawPath, rawBytes, compactBytes: rawBytes };
  }
}

function getTaskSummary(rawPrompt, mode) {
  const first = String(rawPrompt || "")
    .split(/\r?\n/)
    .find((l) => l.trim().length > 0) || `${mode} task`;
  const clean = first.replace(/\s+/g, " ").trim();
  return clean.length > 90 ? clean.slice(0, 87) + "..." : clean;
}

function redactTrainingText(text) {
  if (!text) return "";
  let s = String(text);
  s = s.replace(/-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----/g, "[REDACTED_PRIVATE_KEY]");
  s = s.replace(/\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp|mssql):\/\/[^\s"'<>]+/gi, "[REDACTED_DB_URI]");
  s = s.replace(/\bsk-ant-[A-Za-z0-9_-]{20,}/g, "[REDACTED_ANTHROPIC_KEY]");
  s = s.replace(/\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}/g, "[REDACTED_API_KEY]");
  s = s.replace(/\bAIza[0-9A-Za-z_-]{30,}/g, "[REDACTED_GOOGLE_KEY]");
  s = s.replace(/\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}/g, "[REDACTED_GH_TOKEN]");
  s = s.replace(/\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/g, "[REDACTED_AWS_KEY]");
  s = s.replace(/\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g, "[REDACTED_JWT]");
  s = s.replace(/\bBearer\s+[A-Za-z0-9._~+/-]{16,}=*/gi, "Bearer [REDACTED_TOKEN]");
  s = s.replace(/\b(password|passwd|secret|api_?key|access_?token|auth_?token)\s*([=:])\s*["']?[^\s"',;]{6,}["']?/gi, "$1$2[REDACTED]");
  return s;
}

// LOCAL_AIDE_TEST=1 isolates verify-*/test runs: no production telemetry, usage.log,
// last-call stamps, or circuit-breaker writes. Prevents test LLM calls with tiny
// budgets from showing up as [FAILED] rows in the monitor or tripping the breaker.
export function isLocalAideTestMode() {
  return process.env.LOCAL_AIDE_TEST === "1";
}

// Timeouts shorter than this cannot distinguish "slow model" from "dead server",
// so they never count against the circuit breaker.
const BREAKER_MIN_BUDGET_MS = 15000;

function sendTelemetry(endpoint, pathSuffix, obj) {
  if (isLocalAideTestMode()) return Promise.resolve();
  if (!endpoint?.monitorBaseUrl) return Promise.resolve();
  return httpRequestJson(`${endpoint.monitorBaseUrl}${pathSuffix}`, {
    method: "POST",
    headers: endpoint.headers || {},
    body: obj,
    timeoutMs: 1500,
  }).catch(() => {});
}

function writeLocalLogs(mode, targetHost, promptBytes, replyBytes, rec) {
  if (isLocalAideTestMode()) return;
  try {
    mkdirSync(STATE_DIR, { recursive: true });
    const now = new Date().toISOString();
    appendFileSync(USAGE_LOG, `${now}\t${getMachineName()}\t${targetHost}\t${mode}\t${promptBytes}\t${replyBytes}\n`, "utf8");
    appendFileSync(TELEMETRY_LOG, JSON.stringify(rec) + "\n", "utf8");
    if (process.env.LOCAL_AIDE_BACKGROUND !== "1") {
      writeFileSync(LAST_CALL_FILE, now, "utf8");
      writeFileSync(LAST_LLM_CALL_FILE, now, "utf8");
    }
  } catch {}
}

function searchDirectoryFallback(dir, pattern, maxMatches = 100) {
  const matches = [];
  let rx = null;
  try { rx = new RegExp(pattern, "i"); } catch {}
  const walk = (d, depth) => {
    if (depth > 8 || matches.length >= maxMatches) return;
    let entries = [];
    try { entries = readdirSync(d, { withFileTypes: true }); } catch { return; }
    for (const ent of entries) {
      if (matches.length >= maxMatches) break;
      const full = join(d, ent.name);
      if (ent.isDirectory()) {
        if (!SKIP_DIRS.has(ent.name)) walk(full, depth + 1);
      } else if (ent.isFile()) {
        try {
          if (statSync(full).size > 512 * 1024) continue;
          const lines = readFileSync(full, "utf8").split(/\r?\n/);
          for (let i = 0; i < lines.length && matches.length < maxMatches; i++) {
            const hit = rx ? rx.test(lines[i]) : lines[i].toLowerCase().includes(pattern.toLowerCase());
            if (hit) matches.push(`${full}:${i + 1}:${lines[i]}`);
          }
        } catch {}
      }
    }
  };
  walk(resolve(dir), 0);
  return matches.join("\n");
}

function runLocalSearch(searchDir, pattern, timeoutMs = 20000) {
  try {
    const rg = spawnSync("rg", ["-n", "--max-count", "50", "--no-heading", pattern, searchDir], {
      encoding: "utf8",
      windowsHide: true,
      timeout: timeoutMs,
    });
    if (!rg.error && (rg.status === 0 || rg.status === 1)) {
      return (rg.stdout || "").trim();
    }
  } catch {}
  return searchDirectoryFallback(searchDir, pattern, 100);
}

function runLocalGitDiff(repoDir, staged, timeoutMs = 20000) {
  const args = ["-C", repoDir, "diff"];
  if (staged) args.push("--staged");
  try {
    return execFileSync("git", args, { encoding: "utf8", windowsHide: true, timeout: timeoutMs }).trim();
  } catch (err) {
    return String(err?.stdout || err?.stderr || err?.message || "").trim();
  }
}

const DIRECT_BIN_ALLOW = new Set(["git", "node", "python", "dotnet", "rg", "npm", "npx", "pytest", "cargo", "go"]);

function trySplitSimpleCommand(command) {
  const trimmed = String(command || "").trim();
  if (!trimmed || /[|&;><$`()\r\n]/.test(trimmed)) return null;
  const parts = [];
  let cur = "";
  let quote = null;
  for (let i = 0; i < trimmed.length; i++) {
    const ch = trimmed[i];
    if (quote) {
      if (ch === quote) quote = null;
      else cur += ch;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (/\s/.test(ch)) {
      if (cur) { parts.push(cur); cur = ""; }
    } else {
      cur += ch;
    }
  }
  if (quote) return null;
  if (cur) parts.push(cur);
  if (parts.length === 0) return null;
  const exe = parts[0].toLowerCase().replace(/\.exe$/, "");
  if (!DIRECT_BIN_ALLOW.has(exe)) return null;
  return { exe: parts[0], args: parts.slice(1) };
}

function runLocalCommand(command, cwd, timeoutMs = 60000) {
  const direct = trySplitSimpleCommand(command);
  if (direct) {
    const res = spawnSync(direct.exe, direct.args, {
      cwd: cwd || process.cwd(),
      encoding: "utf8",
      windowsHide: true,
      timeout: timeoutMs,
    });
    if (!res.error) {
      const out = `${res.stdout || ""}${res.stderr ? "\n" + res.stderr : ""}`.trim();
      return { code: typeof res.status === "number" ? res.status : 1, out };
    }
  }
  const isWin = process.platform === "win32";
  const shell = isWin ? "powershell.exe" : "/bin/sh";
  const shellArgs = isWin ? ["-NoProfile", "-Command", command] : ["-c", command];
  const res = spawnSync(shell, shellArgs, {
    cwd: cwd || process.cwd(),
    encoding: "utf8",
    windowsHide: true,
    timeout: timeoutMs,
  });
  const out = `${res.stdout || ""}${res.stderr ? "\n" + res.stderr : ""}`.trim();
  return { code: typeof res.status === "number" ? res.status : 1, out };
}

function readFileBounded(filePath, maxBytes = MAX_FILES_CHARS) {
  const st = statSync(filePath);
  if (st.size <= maxBytes) return readFileSync(filePath, "utf8");
  const fd = openSync(filePath, "r");
  try {
    const buf = Buffer.alloc(maxBytes);
    const bytesRead = readSync(fd, buf, 0, maxBytes, 0);
    return buf.toString("utf8", 0, bytesRead) + `\n...(truncated from ${Math.round(st.size / 1024)}KB to ${Math.round(maxBytes / 1024)}KB)`;
  } finally {
    closeSync(fd);
  }
}

function streamOllamaChat(
  endpoint,
  payloadObj,
  { timeoutMs = 60000, ttftMs = 25000, idleStreamMs = 15000, onTick = null } = {}
) {
  return new Promise((resolvePromise) => {
    const urlStr = `${endpoint.ollamaBaseUrl}/api/chat`;
    let parsed;
    try {
      parsed = new URL(urlStr);
    } catch {
      return resolvePromise({ ok: false, status: 0, error: "invalid ollama url" });
    }
    const mod = parsed.protocol === "https:" ? https : http;
    const bodyBuf = Buffer.from(JSON.stringify(payloadObj), "utf8");
    const sysMsg = Array.isArray(payloadObj?.messages) ? payloadObj.messages.find((m) => m?.role === "system") : null;
    const prefixHash = sysMsg && typeof sysMsg.content === "string" && sysMsg.content.length >= 64
      ? crypto.createHash("sha256").update(sysMsg.content.slice(0, 8192)).digest("hex").slice(0, 16)
      : "";
    const headers = {
      ...(endpoint.headers || {}),
      "Content-Type": "application/json; charset=utf-8",
      Accept: "application/x-ndjson",
      "Content-Length": bodyBuf.length,
      "X-Aide-Priority": "interactive",
      ...(prefixHash ? { "X-Aide-Prefix-Hash": prefixHash } : {}),
    };

    const effectiveTtftMs = Math.max(1000, Math.min(timeoutMs, ttftMs));
    const effectiveIdleMs = Math.max(1000, Math.min(timeoutMs, idleStreamMs));
    let done = false;
    let hardTimer = null;
    let stallTimer = null;
    let req = null;
    let receivedTokens = false;

    const finish = (val) => {
      if (!done) {
        done = true;
        if (hardTimer) clearTimeout(hardTimer);
        if (stallTimer) clearTimeout(stallTimer);
        resolvePromise(val);
      }
    };

    const abortRequest = (reason, stalled = false) => {
      if (done) return;
      if (req) {
        req.removeAllListeners("error");
        req.on("error", () => {});
        try { req.destroy(); } catch {}
      }
      finish({ ok: false, status: 0, timedOut: true, stalled, receivedTokens, error: reason });
    };

    const resetStallTimer = (ms, label) => {
      if (stallTimer) clearTimeout(stallTimer);
      stallTimer = setTimeout(() => abortRequest(label, true), ms);
    };

    req = mod.request(
      {
        protocol: parsed.protocol,
        hostname: parsed.hostname,
        port: parsed.port || (parsed.protocol === "https:" ? 443 : 80),
        path: parsed.pathname + parsed.search,
        method: "POST",
        timeout: Math.min(timeoutMs, Math.max(effectiveTtftMs, effectiveIdleMs) + 2000),
        headers,
      },
      (res) => {
        res.setEncoding("utf8");
        let rawErr = "";
        let buf = "";
        let content = "";
        let promptTokens = 0;
        let completionTokens = 0;
        let evalDuration = 0;
        let tokChunks = 0;
        let firstTokMs = -1;
        let lastTickMs = 0;
        let prevTickChunks = 0;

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
            if (hasTok) {
              receivedTokens = true;
              const now = Date.now();
              if (firstTokMs < 0) {
                firstTokMs = now;
                lastTickMs = now;
              }
              tokChunks++;
              resetStallTimer(effectiveIdleMs, `stream stalled (${Math.round(effectiveIdleMs / 1000)}s idle)`);
            }
          }
          const now = Date.now();
          if (onTick && firstTokMs >= 0 && now - lastTickMs >= 500 && tokChunks > prevTickChunks) {
            const dtSec = (now - lastTickMs) / 1000;
            const delta = tokChunks - prevTickChunks;
            const liveTps =
              delta >= 3 && dtSec >= 0.25
                ? Math.round((delta / dtSec) * 10) / 10
                : Math.round((tokChunks / Math.max(0.1, (now - firstTokMs) / 1000)) * 10) / 10;
            lastTickMs = now;
            prevTickChunks = tokChunks;
            try { onTick(liveTps); } catch {}
          }
          if (chunk?.done === true) {
            if (chunk.prompt_eval_count) promptTokens = Number(chunk.prompt_eval_count);
            if (chunk.eval_count) completionTokens = Number(chunk.eval_count);
            if (chunk.eval_duration) evalDuration = Number(chunk.eval_duration);
          }
        };

        res.on("data", (chunk) => {
          if ((res.statusCode || 0) < 200 || (res.statusCode || 0) >= 300) {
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
          if ((res.statusCode || 0) < 200 || (res.statusCode || 0) >= 300) {
            return finish({ ok: false, status: res.statusCode || 0, error: rawErr.slice(0, 300) || `HTTP ${res.statusCode}` });
          }
          if (buf.trim()) processLine(buf);
          finish({ ok: true, status: 200, content: content.trim(), promptTokens, completionTokens, evalDuration });
        });
        res.on("error", (err) => finish({ ok: false, status: 0, error: err?.message || "response stream error" }));
      }
    );

    hardTimer = setTimeout(() => {
      abortRequest(`timed out after ${Math.round(timeoutMs / 1000)}s`, false);
    }, timeoutMs);
    resetStallTimer(effectiveTtftMs, `first-token timeout after ${Math.round(effectiveTtftMs / 1000)}s`);

    req.on("timeout", () => {
      abortRequest("stream stalled (socket timeout)", true);
    });
    req.on("error", (err) => finish({ ok: false, status: 0, error: err?.message || "network error" }));
    req.write(bodyBuf);
    req.end();
  });
}

async function generatePlainSummary(endpoint, model, rawPrompt, mode, fallback, timeoutMs = 3000) {
  try {
    const snippet = rawPrompt.length > 450 ? rawPrompt.slice(0, 450) : rawPrompt;
    const res = await httpRequestJson(`${endpoint.ollamaBaseUrl}/api/chat`, {
      method: "POST",
      headers: endpoint.headers || {},
      timeoutMs,
      body: {
        model,
        keep_alive: getKeepAlive(),
        messages: [
          {
            role: "system",
            content: STATIC_SYSTEM_PREFIX,
          },
          {
            role: "user",
            content: `In 5-10 words of plain English (past tense, e.g. 'Summarized serial driver reliability fixes'), state what this task did. Output ONLY that one short phrase.\n\nMode: ${mode}\nPrompt: ${snippet}`,
          },
        ],
        stream: false,
        think: false,
        options: { temperature: 0, num_predict: 28 },
      },
    });
    const text = String(res?.json?.message?.content || "").replace(/\s+/g, " ").trim().replace(/^["']+|["']+$/g, "");
    if (text) return text.length > 90 ? text.slice(0, 87) + "..." : text;
  } catch {}
  return fallback;
}

export async function runLocalAide(input = {}) {
  const overallStartedMs = Date.now();
  const disabled = await getLocalAiDisabledReason();
  if (disabled) {
    return {
      isError: true,
      text: `Local AI disabled (${disabled}). Local models cannot be used and are not required right now—proceed directly on the cloud model.`,
    };
  }

  const initialBudgets = computeCallBudgets(input, "prompt", 0);
  const localCmdTimeoutMs = initialBudgets.cacheShield
    ? Math.max(3000, Math.min(12000, initialBudgets.syncCapMs - 3000))
    : 60000;
  const localFastOpTimeoutMs = initialBudgets.cacheShield
    ? Math.max(2000, Math.min(8000, initialBudgets.syncCapMs - 3000))
    : 20000;

  let rawCmdOut = "";
  let rawCmdCode = 0;
  let modeTag = "prompt";
  let prompt = String(input.prompt || "");
  const systemPrompt = String(input.systemPrompt || "");

  const rawUserPrompt = String(input.prompt || "").trim();
  const wantsDeepAnalysis = /\b(explain|analyze|why|fix|diagnose|compare|bugs?|review|audit|refactor|root\s+cause)\b/i.test(rawUserPrompt);
  const isCompactText = (txt) =>
    txt.length <= SHORT_CIRCUIT_MAX_CHARS && txt.split(/\r?\n/).length <= SHORT_CIRCUIT_MAX_LINES;

  const returnFastDirect = (mode, header, bodyText, summary) => {
    const outText = header ? `${header}\n${bodyText}` : bodyText;
    const outBytes = Buffer.byteLength(outText, "utf8");
    const rec = {
      ts: new Date().toISOString(),
      jobId: crypto.randomBytes(6).toString("hex"),
      slot: 0,
      sourceHost: getMachineName(),
      caller: getCallerTag(input?.callerPlatform),
      targetHost: "fast-direct",
      model: "fast-direct",
      mode,
      summary: summary.slice(0, 90),
      promptTokens: 0,
      completionTokens: 0,
      tokensPerSec: 0,
      durationMs: 1,
      cacheHit: false,
      status: "done",
    };
    writeLocalLogs(`fast-direct:${mode}`, "fast-direct", outBytes, outBytes, rec);
    return { isError: false, text: outText };
  };

  if (input.searchDir && input.pattern) {
    modeTag = "search";
    let searchOut = runLocalSearch(String(input.searchDir), String(input.pattern), localFastOpTimeoutMs);
    if (!searchOut) searchOut = "(no matches)";
    if (searchOut === "(no matches)" || (!wantsDeepAnalysis && isCompactText(searchOut))) {
      return returnFastDirect(
        "search",
        `[fast-direct search: "${input.pattern}" in ${input.searchDir}]`,
        searchOut,
        `Fast search for '${input.pattern}'`
      );
    }
    if (searchOut.length > 24000) searchOut = searchOut.slice(0, 24000) + "\n...(truncated)";
    if (!prompt.trim()) prompt = `Summarize matches for pattern '${input.pattern}' concisely.`;
    prompt = `${prompt}\n\n=== SEARCH MATCHES (${input.pattern} in ${input.searchDir}) ===\n${searchOut}`;
  } else if (input.gitDiff) {
    modeTag = "diff";
    let diffOut = runLocalGitDiff(String(input.repoDir || "."), Boolean(input.staged), localFastOpTimeoutMs);
    if (!diffOut) diffOut = "(no diff)";
    if (diffOut === "(no diff)" || (!wantsDeepAnalysis && !rawUserPrompt && isCompactText(diffOut))) {
      return returnFastDirect(
        "diff",
        `[fast-direct git diff${input.staged ? " --staged" : ""}]`,
        diffOut,
        "Fast git diff check"
      );
    }
    if (diffOut.length > 24000) diffOut = diffOut.slice(0, 24000) + "\n...(truncated)";
    if (!prompt.trim()) prompt = "Summarize and review this git diff concisely.";
    prompt = `${prompt}\n\n=== GIT DIFF ===\n${diffOut}`;
  } else if (input.command) {
    modeTag = "triage";
    const { code, out } = runLocalCommand(String(input.command), String(input.cwd || "."), localCmdTimeoutMs);
    rawCmdCode = code;
    rawCmdOut = out;
    if (code === 0 && !wantsDeepAnalysis && isCompactText(out)) {
      return returnFastDirect(
        "triage",
        `[fast-direct exit=0]`,
        out || "(no output)",
        `Fast command: ${String(input.command).replace(/\s+/g, " ").trim().slice(0, 65)}`
      );
    }
    let cmdOut = out;
    if (cmdOut.length > 24000) cmdOut = cmdOut.slice(0, 24000) + "\n...(truncated)";
    if (!prompt.trim()) prompt = `Triage this command output (exit code ${code}) concisely.`;
    prompt = `${prompt}\n\n=== COMMAND (${input.command}, exit=${code}) ===\n${cmdOut}`;
  }

  if (Array.isArray(input.files) && input.files.length > 0) {
    modeTag = "files";
    const blocks = [];
    let remainingChars = MAX_FILES_CHARS;
    for (const f of input.files) {
      const p = String(f || "").trim();
      if (!p) continue;
      if (!existsSync(p)) return { isError: true, text: `local-aide: file not found: ${p}` };
      if (remainingChars <= 500) {
        blocks.push(`=== FILE: ${p} ===\n...(omitted: combined ${Math.round(MAX_FILES_CHARS / 1024)}KB budget reached)`);
        continue;
      }
      const chunk = readFileBounded(p, remainingChars);
      remainingChars -= chunk.length;
      blocks.push(`=== FILE: ${p} ===\n${chunk}`);
    }
    if (blocks.length > 0) {
      let joined = blocks.join("\n\n");
      if (joined.length > MAX_FILES_CHARS + 2000) {
        joined = joined.slice(0, MAX_FILES_CHARS) + `\n...(truncated at ${Math.round(MAX_FILES_CHARS / 1024)}KB to keep latency bounded)`;
      }
      prompt = prompt.trim() ? `${prompt}\n\n${joined}` : joined;
    }
  }

  if (!prompt.trim()) return { isError: true, text: "local-aide: empty prompt" };

  if (input.modeOverride) modeTag = String(input.modeOverride);
  const model = getModelName();
  const effectiveSystemPrompt = buildSystemPrompt(systemPrompt);
  const promptBytes = Buffer.byteLength(prompt, "utf8");
  const jobId = crypto.randomBytes(6).toString("hex");
  const startedMs = Date.now();
  const taskSummary = getTaskSummary(prompt, modeTag);

  // Normalized SHA256 cache check (with 7-day TTL & LRU touch)
  const cacheHash = getPromptHash(model, effectiveSystemPrompt, prompt);
  const cacheFile = join(CACHE_DIR, `${cacheHash}.txt`);
  const cacheMetaFile = join(CACHE_DIR, `${cacheHash}.meta.json`);
  if (existsSync(cacheFile)) {
    try {
      const st = statSync(cacheFile);
      if (Date.now() - st.mtimeMs > CACHE_TTL_MS) {
        try { unlinkSync(cacheFile); } catch {}
        try { if (existsSync(cacheMetaFile)) unlinkSync(cacheMetaFile); } catch {}
      } else {
        const cached = readFileSync(cacheFile, "utf8").trimEnd();
        if (cached) {
          try {
            const now = new Date();
            utimesSync(cacheFile, now, now);
            if (existsSync(cacheMetaFile)) utimesSync(cacheMetaFile, now, now);
          } catch {}
          let pTok = 0;
          let cTok = 0;
          let summary = taskSummary;
          if (existsSync(cacheMetaFile)) {
            try {
              const meta = JSON.parse(readFileSync(cacheMetaFile, "utf8"));
              pTok = Number(meta?.promptTokens || 0);
              cTok = Number(meta?.completionTokens || 0);
              if (meta?.summary) summary = String(meta.summary);
            } catch {}
          }
          const replyBytes = Buffer.byteLength(cached, "utf8");
          const rec = {
            ts: new Date().toISOString(),
            jobId,
            slot: 0,
            sourceHost: getMachineName(),
            caller: getCallerTag(input?.callerPlatform),
            targetHost: "cache",
            model,
            mode: modeTag,
            summary,
            promptTokens: pTok,
            completionTokens: cTok,
            tokensPerSec: 0,
            durationMs: Math.max(1, Date.now() - startedMs),
            cacheHit: true,
            status: "done",
          };
          writeLocalLogs(`cache-hit:${modeTag}`, "cache", promptBytes, replyBytes, rec);
          const ep = await resolveOllamaEndpoint();
          if (ep) sendTelemetry(ep, "/ingest/finish", rec);
          return { isError: false, text: cached };
        }
      }
    } catch {}
  }

  if (process.env.LOCAL_AIDE_OFFLINE === "1") {
    return {
      isError: true,
      text: "local-aide: offline (LOCAL_AIDE_OFFLINE=1) — no LLM call made. Proceed directly on the cloud model.",
    };
  }

  const formatTriageDirect = (reasonLabel) => {
    const rawCmdBytes = Buffer.byteLength(rawCmdOut, "utf8");
    let directOut = rawCmdOut;
    if (rawCmdBytes > COMPACT_THRESHOLD_BYTES) {
      const savedPath = isTestIsolated() ? "" : archiveRawOutput(OUTPUTS_DIR, jobId, rawCmdOut);
      const det = compactTextDeterministic(rawCmdOut, 2400);
      const savedRef = savedPath ? `; full verbatim output saved to ${savedPath}` : "";
      directOut = `${det}\n\n[Auto-compacted (deterministic) from ${(rawCmdBytes / 1024).toFixed(1)}KB -> ${(Buffer.byteLength(det, "utf8") / 1024).toFixed(1)}KB${savedRef}]`;
    } else {
      directOut = compactTextDeterministic(rawCmdOut, 2400);
    }
    return {
      isError: false,
      text: `[triage-direct: ${reasonLabel}; returning compacted output, exit=${rawCmdCode}]\n${directOut}`,
    };
  };

  const breakerReason = getCircuitBreakerReason();
  if (breakerReason) {
    if (modeTag === "triage") {
      return formatTriageDirect(breakerReason);
    }
    return {
      isError: true,
      text: `local-aide: ${breakerReason}. Proceed directly on the cloud model.`,
    };
  }

  const endpoint = await resolveOllamaEndpoint();
  if (!endpoint) {
    if (!input.bestEffort) {
      recordLocalFailure("ServerPC Ollama unreachable", { immediateOpen: false });
    }
    if (modeTag === "triage") {
      return formatTriageDirect("ServerPC Ollama unreachable");
    }
    return {
      isError: true,
      text: "local-aide: ServerPC Ollama unreachable (checked localhost, LAN, and LOCAL_AIDE_URL). Proceed directly on the cloud model.",
    };
  }

  const budgets = computeCallBudgets(input, modeTag, promptBytes);
  const { cacheShield, totalBudgetMs, maxSlotWaitMs, ttftMs, idleStreamMs } = budgets;
  const callDeadlineMs = (cacheShield ? overallStartedMs : startedMs) + totalBudgetMs;

  const slotWaitMs = Math.min(
    maxSlotWaitMs,
    Math.max(cacheShield ? 500 : 2000, callDeadlineMs - Date.now() - (cacheShield ? 2000 : 3000))
  );
  const slot = await acquireSlot(slotWaitMs);
  if (!slot) {
    recordLocalFailure("all local-aide slots busy", { immediateOpen: false });
    return {
      isError: true,
      text: `local-aide: all ${MAX_SLOTS} local-aide slots busy (failed fast after ${Math.max(1, Math.round(slotWaitMs / 1000))}s) — proceed directly on the cloud model.`,
    };
  }

  const messages = [
    { role: "system", content: effectiveSystemPrompt },
    { role: "user", content: prompt },
  ];
  const payload = {
    model,
    keep_alive: getKeepAlive(),
    messages,
    stream: true,
    think: false,
    options: { temperature: 0, num_predict: Number(input.numPredict || 4096) },
  };

  const isBestEffort = input.bestEffort === true;
  if (!isBestEffort) {
    sendTelemetry(endpoint, "/ingest/start", {
      ts: new Date().toISOString(),
      jobId,
      slot: slot.slotNum,
      sourceHost: getMachineName(),
      caller: getCallerTag(input?.callerPlatform),
      targetHost: endpoint.host,
      model,
      mode: modeTag,
      summary: taskSummary,
      status: "running",
    });
  }

  const remainingMs = cacheShield
    ? Math.max(1000, callDeadlineMs - Date.now())
    : Math.max(4000, callDeadlineMs - Date.now());
  const genStart = Date.now();
  let res;
  try {
    res = await streamOllamaChat(endpoint, payload, {
      timeoutMs: remainingMs,
      ttftMs,
      idleStreamMs,
      onTick: isBestEffort
        ? undefined
        : (liveTps) => {
            sendTelemetry(endpoint, "/ingest/tick", {
              jobId,
              slot: slot.slotNum,
              sourceHost: getMachineName(),
              mode: modeTag,
              summary: taskSummary,
              tokensPerSec: liveTps,
            });
          },
    });
  } finally {
    releaseSlot(slot.slotPath);
  }

  const durationMs = Date.now() - genStart;
  if (!res.ok || !res.content) {
    if (!res.status) invalidateEndpointCache();
    // A timeout caused by the caller's own short budget (hard timer, or a TTFT watchdog
    // no shorter than the budget) says nothing about server health — don't trip the breaker.
    const budgetLimited = Boolean(
      res.timedOut && totalBudgetMs < BREAKER_MIN_BUDGET_MS && (!res.stalled || ttftMs >= remainingMs)
    );
    // bestEffort callers (e.g. post-compress hook) have a deterministic fallback, so a
    // miss is not a failure: no breaker hit and no [FAILED] row in the monitor.
    const bestEffort = input.bestEffort === true;
    if (!budgetLimited && !bestEffort) {
      const immediateOpen = Boolean(res.timedOut && (!cacheShield || !res.receivedTokens || res.stalled));
      recordLocalFailure(res.error || "empty completion", { immediateOpen });
    }
    if (bestEffort && modeTag !== "triage") {
      return { isError: true, text: `local-aide: ${res.error || "empty completion"} (best-effort; caller falls back)` };
    }
    if (modeTag === "triage") {
      const rawCmdBytes = Buffer.byteLength(rawCmdOut, "utf8");
      let directOut = rawCmdOut;
      if (rawCmdBytes > COMPACT_THRESHOLD_BYTES) {
        const savedPath = archiveRawOutput(OUTPUTS_DIR, jobId, rawCmdOut);
        const det = compactTextDeterministic(rawCmdOut, 1800);
        const savedRef = savedPath ? `; full verbatim output saved to ${savedPath}` : "";
        directOut = `${det}\n\n[Auto-compacted (deterministic) from ${(rawCmdBytes / 1024).toFixed(1)}KB -> ${(Buffer.byteLength(det, "utf8") / 1024).toFixed(1)}KB${savedRef}]`;
      }
      const fallbackRec = {
        ts: new Date().toISOString(),
        jobId,
        slot: slot.slotNum,
        sourceHost: getMachineName(),
        caller: getCallerTag(input?.callerPlatform),
        targetHost: endpoint.host,
        model: "triage-direct",
        mode: modeTag,
        summary: `${taskSummary} (direct fallback: ${res.error || "ollama unavailable"})`.slice(0, 90),
        promptTokens: 0,
        completionTokens: 0,
        tokensPerSec: 0,
        durationMs,
        cacheHit: false,
        status: "done",
      };
      writeLocalLogs(modeTag, endpoint.host, promptBytes, Buffer.byteLength(directOut, "utf8"), fallbackRec);
      sendTelemetry(endpoint, "/ingest/finish", fallbackRec);
      return {
        isError: false,
        text: `[triage-direct: Ollama unavailable (${res.error || "empty completion"}); returning compacted output, exit=${rawCmdCode}]\n${directOut}`,
      };
    }
    const errRec = {
      ts: new Date().toISOString(),
      jobId,
      slot: slot.slotNum,
      sourceHost: getMachineName(),
      caller: getCallerTag(input?.callerPlatform),
      targetHost: endpoint.host,
      model,
      mode: modeTag,
      summary: taskSummary,
      promptTokens: 0,
      completionTokens: 0,
      tokensPerSec: 0,
      durationMs,
      cacheHit: false,
      status: "error",
    };
    writeLocalLogs(modeTag, endpoint.host, promptBytes, 0, errRec);
    sendTelemetry(endpoint, "/ingest/finish", errRec);
    const shieldNote =
      cacheShield && res.timedOut && !res.stalled
        ? " (Antigravity Cache-Shield sync cap — proceed on cloud model or run async via local_agent)"
        : "";
    return { isError: true, text: `local-aide: ${res.error || "empty completion"}${shieldNote}` };
  }

  recordLocalSuccess();
  const pTok = res.promptTokens || 0;
  const cTok = res.completionTokens || 0;
  let tps = 0;
  if (res.evalDuration > 0 && cTok > 0) {
    tps = Math.round((cTok / (res.evalDuration / 1e9)) * 100) / 100;
  } else if (durationMs > 50 && cTok > 0) {
    tps = Math.round((cTok / (durationMs / 1000)) * 100) / 100;
  }

  const rawReplyBytes = Buffer.byteLength(res.content, "utf8");
  const needsCompaction =
    !input.noAutoCompact &&
    modeTag !== "compact" &&
    modeTag !== "git" &&
    rawReplyBytes > COMPACT_THRESHOLD_BYTES;

  const budgetLeftAfterGen = callDeadlineMs - Date.now();
  const minSummaryBudgetMs = cacheShield
    ? (needsCompaction ? 8500 : budgets.secondaryMinMs)
    : 15000;
  const plainSummary = input.summaryOverride
    ? String(input.summaryOverride).replace(/\s+/g, " ").trim().slice(0, 90)
    : (modeTag === "git"
      ? `Git commit & push: ${res.content.split(/\r?\n/)[0].replace(/^["'`]+|["'`]+$/g, "").trim()}`.slice(0, 90)
      : (budgetLeftAfterGen >= minSummaryBudgetMs
        ? await generatePlainSummary(
            endpoint,
            model,
            prompt,
            modeTag,
            taskSummary,
            cacheShield ? Math.min(2500, Math.max(1000, budgetLeftAfterGen - 1500)) : 3000
          )
        : taskSummary));

  const budgetLeftForCompact = callDeadlineMs - Date.now();
  const minCompactLlmMs = cacheShield ? budgets.secondaryMinMs : 12000;
  const compactResult = !needsCompaction
    ? { compacted: false, text: res.content }
    : (budgetLeftForCompact >= minCompactLlmMs
      ? await compactLargeOutput(endpoint, model, res.content, jobId, {
          mode: modeTag,
          timeoutMs: Math.min(45000, Math.max(3500, budgetLeftForCompact - 800)),
          fallbackDeterministic: true,
        })
      : await compactLargeOutput(endpoint, model, res.content, jobId, {
          mode: modeTag,
          skipLlm: true,
          fallbackDeterministic: true,
        }));
  const finalContent = compactResult.text;
  const replyBytes = Buffer.byteLength(finalContent, "utf8");

  if (!isTestIsolated()) {
    try {
      mkdirSync(CACHE_DIR, { recursive: true });
      writeFileSync(cacheFile, finalContent, "utf8");
      writeFileSync(cacheMetaFile, JSON.stringify({ promptTokens: pTok, completionTokens: cTok, summary: plainSummary }), "utf8");
      if (Date.now() - _lastCachePruneMs > CACHE_PRUNE_INTERVAL_MS) {
        _lastCachePruneMs = Date.now();
        pruneCacheLru();
      }
    } catch {}
  }

  const doneRec = {
    ts: new Date().toISOString(),
    jobId,
    slot: slot.slotNum,
    sourceHost: getMachineName(),
    caller: getCallerTag(input?.callerPlatform),
    targetHost: endpoint.host,
    model,
    mode: modeTag,
    summary: plainSummary,
    promptTokens: pTok,
    completionTokens: cTok,
    tokensPerSec: tps,
    durationMs,
    cacheHit: false,
    status: "done",
  };
  writeLocalLogs(modeTag, endpoint.host, promptBytes, replyBytes, doneRec);
  sendTelemetry(endpoint, "/ingest/finish", doneRec);

  // Forward redacted training sample
  if (rawReplyBytes >= 40 && promptBytes <= 48000) {
    const redactedSystem = redactTrainingText(systemPrompt);
    sendTelemetry(endpoint, "/ingest/sample", {
      ts: new Date().toISOString(),
      sourceHost: getMachineName(),
      mode: modeTag,
      model,
      systemPrompt: redactedSystem,
      system: redactedSystem,
      prompt: redactTrainingText(prompt),
      response: redactTrainingText(res.content),
      tps,
    });
  }

  return { isError: false, text: finalContent };
}

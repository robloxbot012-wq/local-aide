import { existsSync, mkdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import http from "node:http";
import https from "node:https";
import net from "node:net";
import os from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
export const ROOT_DIR = resolve(__dirname, "..");
export const PROD_STATE_DIR = join(ROOT_DIR, "state");
export const STATE_DIR = process.env.LOCAL_AIDE_STATE_DIR
  ? resolve(process.env.LOCAL_AIDE_STATE_DIR)
  : PROD_STATE_DIR;
export const CONFIG_PATH = join(ROOT_DIR, "config.json");

export const DEFAULT_MODEL = "qwen4-35b-a3b:iq4xs";
export const DEFAULT_OLLAMA_PORT = 11434;
export const DEFAULT_MONITOR_PORT = 11435;
export const DEFAULT_LAN_HOSTS = ["127.0.0.1", "192.168.137.1", "192.168.1.29"];
export const ENDPOINT_CACHE_TTL_MS = 5000;

export function resolveStateDir() {
  return process.env.LOCAL_AIDE_STATE_DIR
    ? resolve(process.env.LOCAL_AIDE_STATE_DIR)
    : PROD_STATE_DIR;
}

export function isTestIsolated(overridePath = "") {
  if (process.env.LOCAL_AIDE_TEST !== "1") return false;
  if (overridePath) return false;
  if (process.env.LOCAL_AIDE_STATE_DIR && resolve(process.env.LOCAL_AIDE_STATE_DIR) !== PROD_STATE_DIR) {
    return false;
  }
  return true;
}

export function isPidAlive(pid) {
  const n = Number(pid || 0);
  if (!Number.isInteger(n) || n <= 0) return false;
  try {
    process.kill(n, 0);
    return true;
  } catch (err) {
    // EPERM means the process exists under another/elevated security token
    if (err && err.code === "EPERM") return true;
    return false;
  }
}

export function writeFileAtomic(filePath, content) {
  const dir = dirname(filePath);
  mkdirSync(dir, { recursive: true });
  const tmp = `${filePath}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}.tmp`;
  try {
    writeFileSync(tmp, content, "utf8");
    renameSync(tmp, filePath);
  } catch (err) {
    try { unlinkSync(tmp); } catch {}
    throw err;
  }
}

let _ollamaEndpointCache = null;
let _ollamaEndpointInFlight = null;
let _monitorEndpointCache = null;
let _monitorEndpointInFlight = null;

function getEndpointCacheKey() {
  let cfgSig = "";
  try {
    if (existsSync(CONFIG_PATH)) {
      const st = statSync(CONFIG_PATH);
      cfgSig = `${st.mtimeMs}:${st.size}`;
    }
  } catch {}
  return [
    process.env.LOCAL_AIDE_FORCE_REMOTE ?? "",
    process.env.LOCAL_AIDE_URL ?? "",
    process.env.LOCAL_AIDE_TOKEN ?? "",
    cfgSig,
  ].join("|");
}

function shouldBypassEndpointCache(opts = {}) {
  return Boolean(
    opts?.bypassCache ||
    process.env.LOCAL_AIDE_FORCE_REMOTE === "1" ||
    process.env.LOCAL_AIDE_NO_ENDPOINT_CACHE === "1"
  );
}

function cloneEndpoint(ep) {
  if (!ep) return null;
  return { ...ep, headers: { ...(ep.headers || {}) } };
}

export function invalidateEndpointCache() {
  _ollamaEndpointCache = null;
  _monitorEndpointCache = null;
}

let _detectedMcpClientName = "";

export function setDetectedMcpClientName(name = "") {
  const s = String(name || "").trim();
  if (!s) return;
  _detectedMcpClientName = s;
  if (!process.env.LOCAL_AIDE_MCP_CLIENT) {
    process.env.LOCAL_AIDE_MCP_CLIENT = s;
  }
}

function classifyClientHint(raw = "") {
  const v = String(raw || "").trim().toLowerCase();
  if (!v) return "";
  if (v === "antigravity" || v === "agy" || v === "gemini" || v.includes("antigravity") || v.includes("gemini")) return "antigravity";
  if (v === "grok" || v === "grok-build" || v === "grok_build" || v === "grokbuild" || v.includes("grok") || v.includes("xai")) return "grok";
  if (v === "cursor" || v.includes("cursor")) return "cursor";
  if (v === "cli" || v === "terminal" || v === "shell") return "cli";
  return "";
}

export function detectCallerPlatform(explicitPlatform = "") {
  const direct = classifyClientHint(explicitPlatform || process.env.LOCAL_AIDE_PLATFORM || "");
  if (direct) return direct;

  const argv = Array.isArray(process.argv) ? process.argv : [];
  for (let i = 0; i < argv.length; i++) {
    const arg = String(argv[i] || "");
    if (arg === "--platform" && argv[i + 1]) {
      const v = classifyClientHint(argv[i + 1]);
      if (v) return v;
    } else if (arg.startsWith("--platform=")) {
      const v = classifyClientHint(arg.slice("--platform=".length));
      if (v) return v;
    }
  }

  const mcpHint = classifyClientHint(_detectedMcpClientName || process.env.LOCAL_AIDE_MCP_CLIENT || "");
  if (mcpHint) return mcpHint;

  if (
    process.env.ANTIGRAVITY_CONVERSATION_ID ||
    process.env.ANTIGRAVITY_AGENT ||
    process.env.ANTIGRAVITY_SESSION_ID ||
    process.env.ANTIGRAVITY_WORKSPACE ||
    process.env.AGY_CONVERSATION_ID ||
    process.env.AGY_AGENT_ID
  ) {
    return "antigravity";
  }

  if (
    process.env.GROK_SESSION_ID ||
    process.env.GROK_AGENT_ID ||
    process.env.GROK_CLI ||
    process.env.GROK_BUILD ||
    process.env.XAI_AGENT ||
    String(process.env.TERM_PROGRAM || "").toLowerCase().includes("grok")
  ) {
    return "grok";
  }

  if (
    process.env.CURSOR_WORKSPACE ||
    process.env.CURSOR_TRACE_ID ||
    process.env.CURSOR_AGENT ||
    process.env.CURSOR_SESSION_ID ||
    process.env.CURSOR_VERSION ||
    String(process.env.TERM_PROGRAM || "").toLowerCase() === "cursor" ||
    String(process.env.VSCODE_GIT_ASKPASS_NODE || "").toLowerCase().includes("cursor") ||
    String(process.env.VSCODE_IPC_HOOK_CLI || "").toLowerCase().includes("cursor")
  ) {
    return "cursor";
  }

  return "cli";
}

export function getCallerTag(explicitPlatform = "") {
  const p = detectCallerPlatform(explicitPlatform);
  if (p === "antigravity") return "gemini";
  if (p === "grok") return "grok";
  if (p === "cursor") return "cursor";
  return "cli";
}

export function getMachineName() {
  return process.env.COMPUTERNAME || os.hostname() || "local";
}

export function loadUserConfig() {
  try {
    if (existsSync(CONFIG_PATH)) {
      return JSON.parse(readFileSync(CONFIG_PATH, "utf8")) || {};
    }
  } catch {}
  return {};
}

export function getModelName() {
  const cfg = loadUserConfig();
  return String(process.env.LOCAL_AIDE_MODEL || cfg.model || DEFAULT_MODEL).trim() || DEFAULT_MODEL;
}

export function getLanHosts() {
  const cfg = loadUserConfig();
  const hosts = [];
  if (Array.isArray(cfg.hosts)) {
    for (const h of cfg.hosts) {
      const s = String(h || "").trim();
      if (s && !hosts.includes(s)) hosts.push(s);
    }
  }
  for (const h of DEFAULT_LAN_HOSTS) {
    if (!hosts.includes(h)) hosts.push(h);
  }
  return hosts;
}

export function getRemoteConfig() {
  const cfg = loadUserConfig();
  const rawUrl = String(process.env.LOCAL_AIDE_URL || cfg.remoteUrl || "").trim().replace(/\/+$/, "");
  const token = String(process.env.LOCAL_AIDE_TOKEN || cfg.remoteToken || "").trim();
  if (!rawUrl || !/^https?:\/\//i.test(rawUrl)) return null;
  return { url: rawUrl, token };
}

export function checkTcpPort(host, port, timeoutMs = 250) {
  return new Promise((resolvePromise) => {
    const sock = new net.Socket();
    let done = false;
    const finish = (ok) => {
      if (!done) {
        done = true;
        sock.destroy();
        resolvePromise(ok);
      }
    };
    sock.setTimeout(timeoutMs);
    sock.once("connect", () => finish(true));
    sock.once("timeout", () => finish(false));
    sock.once("error", () => finish(false));
    try {
      sock.connect(port, host);
    } catch {
      finish(false);
    }
  });
}

export function httpRequestJson(urlStr, { method = "GET", headers = {}, body = null, timeoutMs = 1500 } = {}) {
  return new Promise((resolvePromise) => {
    let parsed;
    try {
      parsed = new URL(urlStr);
    } catch {
      return resolvePromise({ ok: false, status: 0, text: "invalid url", json: null });
    }
    const mod = parsed.protocol === "https:" ? https : http;
    const reqHeaders = { ...headers };
    let bodyBuf = null;
    if (body !== null && body !== undefined) {
      bodyBuf = Buffer.from(typeof body === "string" ? body : JSON.stringify(body), "utf8");
      if (!reqHeaders["Content-Type"]) reqHeaders["Content-Type"] = "application/json; charset=utf-8";
      reqHeaders["Content-Length"] = bodyBuf.length;
    }

    let done = false;
    let totalTimer = null;
    const finish = (res) => {
      if (!done) {
        done = true;
        if (totalTimer) clearTimeout(totalTimer);
        resolvePromise(res);
      }
    };

    const req = mod.request(
      {
        protocol: parsed.protocol,
        hostname: parsed.hostname,
        port: parsed.port || (parsed.protocol === "https:" ? 443 : 80),
        path: parsed.pathname + parsed.search,
        method,
        timeout: timeoutMs,
        headers: reqHeaders,
      },
      (res) => {
        let data = "";
        res.setEncoding("utf8");
        res.on("data", (chunk) => {
          data += chunk;
          if (data.length > 2 * 1024 * 1024) {
            req.destroy();
            finish({ ok: false, status: res.statusCode || 0, text: "response too large", json: null });
          }
        });
        res.on("end", () => {
          let json = null;
          try { json = JSON.parse(data); } catch {}
          const status = res.statusCode || 0;
          finish({ ok: status >= 200 && status < 300, status, text: data, json });
        });
      }
    );
    totalTimer = setTimeout(() => {
      req.destroy();
      finish({ ok: false, status: 0, text: "timeout", json: null });
    }, Math.max(50, Number(timeoutMs) || 1500));
    if (typeof totalTimer.unref === "function") totalTimer.unref();
    req.on("timeout", () => {
      req.destroy();
      finish({ ok: false, status: 0, text: "timeout", json: null });
    });
    req.on("error", (err) => finish({ ok: false, status: 0, text: err?.message || "error", json: null }));
    if (bodyBuf) req.write(bodyBuf);
    req.end();
  });
}

async function probeOllamaEndpointUncached() {
  const cfg = loadUserConfig();
  const ollamaPort = Number(cfg.ollamaPort || DEFAULT_OLLAMA_PORT);
  const monitorPort = Number(cfg.monitorPort || DEFAULT_MONITOR_PORT);

  // 1. Fast local / LAN parallel probe (preserves deterministic priority order)
  if (process.env.LOCAL_AIDE_FORCE_REMOTE !== "1") {
    const hosts = getLanHosts();
    const results = await Promise.all(
      hosts.map((host) =>
        checkTcpPort(host, ollamaPort, host === "127.0.0.1" ? 150 : 280).then((ok) => ({ host, ok }))
      )
    );
    const hit = results.find((r) => r.ok);
    if (hit) {
      return {
        mode: hit.host === "127.0.0.1" ? "local" : "lan",
        host: hit.host,
        ollamaBaseUrl: `http://${hit.host}:${ollamaPort}`,
        monitorBaseUrl: `http://${hit.host}:${monitorPort}`,
        headers: {},
      };
    }
  }

  // 2. Remote HTTPS fallback (Cursor Cloud Mode or off-LAN PCs — zero Tailscale/VPN)
  const remote = getRemoteConfig();
  if (remote) {
    const headers = remote.token ? { Authorization: `Bearer ${remote.token}` } : {};
    const probe = await httpRequestJson(`${remote.url}/api/tags`, { headers, timeoutMs: 1200 });
    if (probe.ok) {
      return {
        mode: "remote",
        host: new URL(remote.url).hostname,
        ollamaBaseUrl: remote.url,
        monitorBaseUrl: remote.url,
        headers,
      };
    }
  }

  return null;
}

export async function resolveOllamaEndpoint(opts = {}) {
  const bypass = shouldBypassEndpointCache(opts);
  const key = getEndpointCacheKey();
  const now = Date.now();

  if (!bypass && _ollamaEndpointCache && _ollamaEndpointCache.key === key && now < _ollamaEndpointCache.expiresAt) {
    return cloneEndpoint(_ollamaEndpointCache.value);
  }
  if (!bypass && _ollamaEndpointInFlight && _ollamaEndpointInFlight.key === key) {
    return cloneEndpoint(await _ollamaEndpointInFlight.promise);
  }

  const promise = probeOllamaEndpointUncached();
  if (!bypass) {
    _ollamaEndpointInFlight = { key, promise };
  }
  try {
    const res = await promise;
    if (!bypass && !shouldBypassEndpointCache(opts) && getEndpointCacheKey() === key) {
      _ollamaEndpointCache = { key, expiresAt: Date.now() + ENDPOINT_CACHE_TTL_MS, value: res };
    }
    return cloneEndpoint(res);
  } finally {
    if (_ollamaEndpointInFlight?.promise === promise) {
      _ollamaEndpointInFlight = null;
    }
  }
}

async function probeMonitorEndpointUncached() {
  const cfg = loadUserConfig();
  const monitorPort = Number(cfg.monitorPort || DEFAULT_MONITOR_PORT);

  if (process.env.LOCAL_AIDE_FORCE_REMOTE !== "1") {
    const hosts = getLanHosts();
    const results = await Promise.all(
      hosts.map((host) =>
        httpRequestJson(`http://${host}:${monitorPort}/stats`, {
          timeoutMs: host === "127.0.0.1" ? 150 : 350,
        }).then((res) => ({ host, res }))
      )
    );
    const hit = results.find((r) => r.res.ok && r.res.json && typeof r.res.json === "object");
    if (hit) {
      return { baseUrl: `http://${hit.host}:${monitorPort}`, headers: {}, snapshot: hit.res.json };
    }
  }

  const remote = getRemoteConfig();
  if (remote) {
    const headers = remote.token ? { Authorization: `Bearer ${remote.token}` } : {};
    const res = await httpRequestJson(`${remote.url}/stats`, { headers, timeoutMs: 1200 });
    if (res.ok && res.json && typeof res.json === "object") {
      return { baseUrl: remote.url, headers, snapshot: res.json };
    }
  }

  return null;
}

export async function resolveMonitorEndpoint(opts = {}) {
  const bypass = shouldBypassEndpointCache(opts);
  const key = getEndpointCacheKey();
  const now = Date.now();

  if (!bypass && _monitorEndpointCache && _monitorEndpointCache.key === key && now < _monitorEndpointCache.expiresAt) {
    return cloneEndpoint(_monitorEndpointCache.value);
  }
  if (!bypass && _monitorEndpointInFlight && _monitorEndpointInFlight.key === key) {
    return cloneEndpoint(await _monitorEndpointInFlight.promise);
  }

  const promise = probeMonitorEndpointUncached();
  if (!bypass) {
    _monitorEndpointInFlight = { key, promise };
  }
  try {
    const res = await promise;
    if (!bypass && !shouldBypassEndpointCache(opts) && getEndpointCacheKey() === key) {
      _monitorEndpointCache = { key, expiresAt: Date.now() + ENDPOINT_CACHE_TTL_MS, value: res };
    }
    return cloneEndpoint(res);
  } finally {
    if (_monitorEndpointInFlight?.promise === promise) {
      _monitorEndpointInFlight = null;
    }
  }
}

export async function isOllamaReachable(opts = {}) {
  return Boolean(await resolveOllamaEndpoint(opts));
}

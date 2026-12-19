#!/usr/bin/env node
/**
 * switch-engine.mjs — Atomic 1-command switch & instant rollback on ServerPC.
 * Modes:
 *   --engine canary        : Stop Ollama, launch bundled llama-server.exe on :11438 (mode="canary")
 *   --engine llama-server  : Stop Ollama, launch llama-server.exe (:11436) + llama-router.mjs (:11434)
 *   --engine ollama        : Instant rollback — stop router + llama-server.exe, restore ollama.exe serve (:11434)
 *   --ensure               : Idempotently reconcile running processes to match engine-config.json mode
 *   --drain-for-lora       : Stop llama-server.exe cleanly so A:\qwen4-lora gets 100% free VRAM
 */
import http from "node:http";
import { readFileSync, writeFileSync, existsSync, openSync, readdirSync, mkdirSync, unlinkSync, linkSync, renameSync, rmSync, statSync } from "node:fs";
import { execFileSync, spawn } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const CONFIG_PATH = join(__dirname, "engine-config.json");
const SHARDS_MANIFEST_PATH = join(__dirname, "active-shards.manifest.json");
const ROUTER_SCRIPT = join(__dirname, "llama-router.mjs");
const LOG_DIR = join(dirname(__dirname), "state");

const args = process.argv.slice(2);
function getArg(flag, fallback = "") {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
}
const hasFlag = (f) => args.includes(f);

function readConfig() {
  return JSON.parse(readFileSync(CONFIG_PATH, "utf8").replace(/^\uFEFF/, ""));
}
function saveConfigIfModeChanged(cfg, prevMode) {
  if (cfg.mode !== prevMode) {
    writeFileSync(CONFIG_PATH, JSON.stringify(cfg, null, 2) + "\n", "utf8");
  }
}
function readJsonSafe(p) {
  try {
    if (!p || !existsSync(p)) return null;
    return JSON.parse(readFileSync(p, "utf8").replace(/^\uFEFF/, ""));
  } catch { return null; }
}
function writeJsonAtomic(p, obj) {
  const tmp = `${p}.tmp-${process.pid}`;
  writeFileSync(tmp, JSON.stringify(obj, null, 2) + "\n", "utf8");
  renameSync(tmp, p);
}
function readActiveDigestAndVersion(cfg) {
  for (const p of [cfg.activeModelFile, "C:\\Users\\Jaydon\\local-aide\\state\\active-model.json"]) {
    const j = readJsonSafe(p);
    const digest = String(j?.digest || "").replace(/^sha256:/, "").trim();
    if (digest) return { digest, version: String(j?.version || "active"), model: String(j?.model || cfg.modelTag || "qwen4-35b-a3b:iq4xs") };
  }
  return { digest: "", version: "unknown", model: String(cfg.modelTag || "qwen4-35b-a3b:iq4xs") };
}
function restorePrevShardsIfMissing(baseDir = __dirname) {
  const cur = join(baseDir, "active-shards");
  const prev = join(baseDir, "active-shards.prev");
  if (!existsSync(cur) && existsSync(prev)) renameSync(prev, cur);
}

export function stageShardsFromManifest(blobsDir, modelLayers, baseDir = __dirname, meta = {}) {
  restorePrevShardsIfMissing(baseDir);
  const tmpDir = join(baseDir, `active-shards.tmp-${process.pid}`);
  const curDir = join(baseDir, "active-shards");
  const prevDir = join(baseDir, "active-shards.prev");
  rmSync(tmpDir, { recursive: true, force: true });
  mkdirSync(tmpDir, { recursive: true });
  const totalPad = String(modelLayers.length).padStart(5, "0");
  const staged = [];
  let totalBytes = 0;
  try {
    for (let i = 0; i < modelLayers.length; i++) {
      const layer = modelLayers[i];
      const srcBlob = join(blobsDir, String(layer.digest).replace(":", "-"));
      if (!existsSync(srcBlob)) throw new Error(`Missing GGUF shard blob: ${srcBlob}`);
      const st = statSync(srcBlob);
      if (Number(layer.size || 0) > 0 && st.size !== Number(layer.size)) throw new Error(`Shard size mismatch for ${srcBlob}`);
      const name = `model-${String(i + 1).padStart(5, "0")}-of-${totalPad}.gguf`;
      linkSync(srcBlob, join(tmpDir, name));
      totalBytes += st.size;
      staged.push({ name, size: st.size, digest: layer.digest });
    }
    rmSync(prevDir, { recursive: true, force: true });
    if (existsSync(curDir)) renameSync(curDir, prevDir);
    try { renameSync(tmpDir, curDir); } catch (err) {
      if (existsSync(prevDir) && !existsSync(curDir)) renameSync(prevDir, curDir);
      throw err;
    }
    rmSync(prevDir, { recursive: true, force: true });
    const firstShard = join(curDir, staged[0].name);
    writeJsonAtomic(join(baseDir, "active-shards.manifest.json"), {
      model: meta.model || "", version: meta.version || "", digest: meta.digest || "",
      modelPath: firstShard, shardCount: staged.length, totalBytes, shards: staged,
      updatedUtc: new Date().toISOString(),
    });
    return firstShard;
  } catch (err) { rmSync(tmpDir, { recursive: true, force: true }); throw err; }
}

function resolveModelBlobPath(cfg, allowFallback = hasFlag("--allow-fallback")) {
  restorePrevShardsIfMissing(__dirname);
  const blobsDir = cfg.ollamaBlobsDir || "C:\\Users\\Jaydon\\.ollama\\models\\blobs";
  for (const p of [cfg.activeModelFile, "C:\\Users\\Jaydon\\local-aide\\state\\active-model.json"]) {
    try {
      const j = readJsonSafe(p);
      const digest = String(j?.digest || "").replace(/^sha256:/, "").trim();
      if (!digest) continue;
      const manifestPath = join(blobsDir, `sha256-${digest}`);
      if (!existsSync(manifestPath)) continue;
      const head = readFileSync(manifestPath).subarray(0, 4).toString("ascii");
      const meta = { model: j?.model || cfg.modelTag || "qwen4-35b-a3b:iq4xs", version: j?.version || "active", digest };
      if (head === "GGUF") {
        const st = statSync(manifestPath);
        writeJsonAtomic(SHARDS_MANIFEST_PATH, { ...meta, modelPath: manifestPath, shardCount: 1, totalBytes: st.size, shards: [{ name: `sha256-${digest}`, size: st.size, digest: `sha256:${digest}` }], updatedUtc: new Date().toISOString() });
        return manifestPath;
      }
      const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
      const modelLayers = (manifest.layers || []).filter((l) => l.mediaType === "application/vnd.ollama.image.model" && l.digest);
      if (modelLayers.length >= 1) return stageShardsFromManifest(blobsDir, modelLayers, __dirname, meta);
    } catch (err) {
      console.error(`[switch-engine] resolveModelBlobPath error (${p}): ${err.message}`);
    }
  }
  if (allowFallback && cfg.fallbackModelPath && existsSync(cfg.fallbackModelPath)) return cfg.fallbackModelPath;
  throw new Error("Could not locate active qwen4 GGUF blob on disk (pass --allow-fallback to permit fallbackModelPath)");
}

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

function httpOk(urlStr, timeoutMs = 2500) {
  return new Promise((resolve) => {
    const u = new URL(urlStr);
    const req = http.request(
      { hostname: u.hostname, port: u.port, path: u.pathname, method: "GET" },
      (res) => {
        res.resume();
        resolve(res.statusCode >= 200 && res.statusCode < 300);
      }
    );
    req.setTimeout(timeoutMs, () => { req.destroy(); resolve(false); });
    req.on("error", () => resolve(false));
    req.end();
  });
}

async function waitForUrl(urlStr, maxSec = 60) {
  const deadline = Date.now() + maxSec * 1000;
  while (Date.now() < deadline) {
    if (await httpOk(urlStr)) return true;
    await sleep(500);
  }
  return false;
}

function stopProcessByMatch(psFilter) {
  try {
    execFileSync(
      "powershell.exe",
      ["-NoProfile", "-Command", psFilter],
      { stdio: "ignore", timeout: 15000 }
    );
  } catch {}
}

function stopOllama() {
  try {
    execFileSync("ollama", ["stop", "qwen4-35b-a3b:iq4xs"], { stdio: "ignore", timeout: 10000 });
  } catch {}
  for (const img of ["ollama app.exe", "ollama.exe", "llama-server.exe"]) {
    try { execFileSync("taskkill", ["/F", "/T", "/IM", img], { stdio: "ignore", timeout: 8000 }); } catch {}
  }
}

function stopRouterAndLlama() {
  stopProcessByMatch(
    "Get-CimInstance Win32_Process -Filter \"Name='node.exe'\" | Where-Object { $_.CommandLine -match 'llama-router\\.mjs' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; " +
    "Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue"
  );
}

function spawnDetached(exe, spawnArgs, envExtra, logName, cwdOverride = undefined) {
  const outFd = openSync(join(LOG_DIR, logName), "a");
  const child = spawn(exe, spawnArgs, {
    cwd: cwdOverride,
    detached: true,
    stdio: ["ignore", outFd, outFd],
    windowsHide: true,
    env: { ...process.env, ...envExtra },
  });
  child.unref();
  return child.pid;
}

function resolveCudaRuntimeEnv(cfg) {
  const libDir = dirname(cfg.engineExe);
  const cuda13 = join(libDir, "cuda_v13");
  const cuda12 = join(libDir, "cuda_v12");
  const useDir = existsSync(cuda13) ? cuda13 : (existsSync(cuda12) ? cuda12 : libDir);
  const pathKey = Object.keys(process.env).find((k) => k.toLowerCase() === "path") || "PATH";
  const curPath = process.env[pathKey] || "";
  return {
    cwd: useDir,
    env: {
      [pathKey]: `${useDir};${libDir};${curPath}`,
      GGML_CUDA_ENABLE_UNIFIED_MEMORY: "0",
    },
  };
}

function buildLlamaServerArgs(cfg, host, port) {
  const modelPath = resolveModelBlobPath(cfg);
  const a = [
    "--host", host,
    "--port", String(port),
    "--model", modelPath,
    "--no-webui",
    "--offline",
    "--load-mode", cfg.loadMode || "none",
    "--log-verbosity", "4",
    "-ngl", "99",
    "-np", String(cfg.nParallel || 5),
    "-c", String(cfg.ctxTotal || 163840),
    "-b", String(cfg.batchSize || 2048),
    "-ub", String(cfg.ubatchSize || 512),
    "--flash-attn", cfg.flashAttn !== false ? "on" : "off",
    "--cache-type-k", cfg.kvType || "q8_0",
    "--cache-type-v", cfg.kvType || "q8_0",
    "--context-shift",
    "--keep", "4",
    "--slot-prompt-similarity", String(cfg.slotPromptSimilarity ?? 0.5),
    "--slots",
    "--metrics",
  ];
  if (cfg.contBatching !== false) a.push("-cb");
  if (cfg.kvUnified) {
    a.push("-kvu");
    if (cfg.kvUnifiedPerSlot) a.push("--kv-unified-per-slot", String(cfg.kvUnifiedPerSlot));
  }
  if (Number(cfg.threads || 0) > 0) a.push("-t", String(Number(cfg.threads)));
  if (Number.isFinite(Number(cfg.prio))) a.push("--prio", String(Number(cfg.prio)));
  if (Number.isFinite(Number(cfg.poll))) a.push("--poll", String(Number(cfg.poll)));
  if (cfg.specType && String(cfg.specType) !== "none") {
    a.push("--spec-type", String(cfg.specType));
    if (Number(cfg.specDraftMax || 0) > 0) a.push("--spec-draft-n-max", String(Number(cfg.specDraftMax)));
  }
  if (Number(cfg.cacheReuse || 0) > 0) a.push("--cache-reuse", String(cfg.cacheReuse));
  const cacheRamMiB = Number.isFinite(Number(cfg.cacheRamMiB)) ? Number(cfg.cacheRamMiB) : 0;
  a.push("-cram", String(Math.max(0, cacheRamMiB)));
  if (cfg.cacheIdleSlots === false || cacheRamMiB === 0) a.push("--no-cache-idle-slots");
  if (cfg.loraPath && existsSync(cfg.loraPath)) {
    const scale = Number(cfg.loraScale ?? 1.0);
    a.push("--lora-scaled", `${cfg.loraPath}:${scale}`);
  }
  return a;
}

function boostLlamaPriority() {
  stopProcessByMatch(
    "Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | ForEach-Object { try { $_.PriorityClass = 'High' } catch {} }"
  );
}

function getFreeVramMiB() {
  try {
    const out = execFileSync(
      "nvidia-smi",
      ["--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
      { encoding: "utf8", timeout: 4000 }
    ).trim();
    const [used, free, total] = out.split(",").map((x) => Number(x.trim()));
    return { used, free, total };
  } catch {
    return null;
  }
}

async function waitForVramFree(minFreeMiB = 18000, maxSec = 15) {
  const deadline = Date.now() + maxSec * 1000;
  while (Date.now() < deadline) {
    const v = getFreeVramMiB();
    if (!v || v.free >= minFreeMiB) return v;
    await sleep(500);
  }
  return getFreeVramMiB();
}

async function startCanary(cfg) {
  const prevMode = cfg.mode;
  cfg.mode = "canary";
  saveConfigIfModeChanged(cfg, prevMode);
  stopRouterAndLlama();
  stopOllama();
  await waitForVramFree(18000, 15);
  const host = cfg.canaryHost || "0.0.0.0";
  const port = Number(cfg.canaryPort || 11438);
  const lsArgs = buildLlamaServerArgs(cfg, host, port);
  const cuda = resolveCudaRuntimeEnv(cfg);
  const pid = spawnDetached(cfg.engineExe, lsArgs, cuda.env, "llama-server-canary.log", cuda.cwd);
  if (!(await waitForUrl(`http://127.0.0.1:${port}/health`, 90))) throw new Error(`Canary llama-server failed to become healthy on :${port}`);
  boostLlamaPriority();
  console.log(JSON.stringify({ action: "canary", ok: true, pid, port, vram: getFreeVramMiB() }));
}

async function startLlamaProd(cfg) {
  const prevMode = cfg.mode;
  cfg.mode = "llama-server";
  saveConfigIfModeChanged(cfg, prevMode);
  stopRouterAndLlama();
  stopOllama();
  await waitForVramFree(18000, 15);
  const eHost = cfg.engineHost || "127.0.0.1";
  const ePort = Number(cfg.enginePort || 11436);
  const rPort = Number(cfg.routerPort || 11434);
  const lsArgs = buildLlamaServerArgs(cfg, eHost, ePort);
  const cuda = resolveCudaRuntimeEnv(cfg);
  const lsPid = spawnDetached(cfg.engineExe, lsArgs, cuda.env, "llama-server-prod.log", cuda.cwd);
  if (!(await waitForUrl(`http://127.0.0.1:${ePort}/health`, 90))) throw new Error(`Prod llama-server failed to become healthy on :${ePort}`);
  boostLlamaPriority();
  const routerPid = spawnDetached(process.execPath, [ROUTER_SCRIPT], { LOCAL_AIDE_ENGINE_CONFIG: CONFIG_PATH }, "llama-router.log");
  if (!(await waitForUrl(`http://127.0.0.1:${rPort}/router/health`, 15))) throw new Error(`llama-router failed to become healthy on :${rPort}`);
  console.log(JSON.stringify({ action: "llama-server", ok: true, llamaPid: lsPid, routerPid, enginePort: ePort, routerPort: rPort, vram: getFreeVramMiB() }));
}

async function rollbackToOllama(cfg) {
  const prevMode = cfg.mode;
  cfg.mode = "ollama";
  saveConfigIfModeChanged(cfg, prevMode);
  stopRouterAndLlama();
  await sleep(1200);
  const localAppData = process.env.LOCALAPPDATA || "C:\\Users\\Jaydon\\AppData\\Local";
  const ollamaExe = join(localAppData, "Programs", "Ollama", "ollama.exe");
  const pid = spawnDetached(existsSync(ollamaExe) ? ollamaExe : "ollama", ["serve"], { OLLAMA_HOST: "0.0.0.0:11434" }, "ollama-rollback.log");
  if (!(await waitForUrl("http://127.0.0.1:11434/api/tags", 20))) throw new Error("Ollama failed to become healthy on :11434 during rollback");
  console.log(JSON.stringify({ action: "ollama-rollback", ok: true, pid, port: 11434 }));
}

async function main() {
  const cfg = readConfig();
  if (hasFlag("--drain-for-lora")) {
    stopRouterAndLlama();
    stopOllama();
    await sleep(1500);
    console.log(JSON.stringify({ action: "drain-for-lora", ok: true, vram: getFreeVramMiB() }));
    return;
  }
  if (hasFlag("--ensure")) {
    const lkPath = "A:\\qwen4-lora\\state\\run-lock.json";
    const lk = readJsonSafe(lkPath);
    let lockAlive = false;
    if (lk && Number(lk.pid) > 0) {
      try { process.kill(Number(lk.pid), 0); lockAlive = true; } catch (e) { if (e?.code === "EPERM") lockAlive = true; }
      if (!lockAlive) { try { unlinkSync(lkPath); } catch {} }
    }
    const ts = readJsonSafe("A:\\qwen4-lora\\state\\training-status.json");
    const tsState = String(ts?.state || "").toLowerCase();
    const lockActive = lockAlive || tsState === "running" || tsState === "evaluating" || tsState === "training";
    if (lockActive && !hasFlag("--force")) {
      console.log(JSON.stringify({ action: "ensure", skipped: true, reason: "training_or_diag_active", state: tsState || "run_lock" }));
      return;
    }
    if (cfg.mode === "llama-server") {
      const eOk = await httpOk(`http://127.0.0.1:${cfg.enginePort || 11436}/health`);
      const rOk = await httpOk(`http://127.0.0.1:${cfg.routerPort || 11434}/router/health`);
      const active = readActiveDigestAndVersion(cfg);
      const loaded = readJsonSafe(SHARDS_MANIFEST_PATH);
      const loadedDigest = String(loaded?.digest || "").replace(/^sha256:/, "").trim();
      const digestMatch = Boolean(active.digest && loadedDigest && active.digest === loadedDigest);
      if (eOk && rOk && digestMatch) {
        console.log(JSON.stringify({ action: "ensure", mode: "llama-server", alreadyHealthy: true, digest: loadedDigest }));
        return;
      }
      console.log(JSON.stringify({ action: "ensure", mode: "llama-server", reloading: true, eOk, rOk, digestMatch, activeDigest: active.digest, loadedDigest }));
      await startLlamaProd(cfg);
      return;
    }
    if (cfg.mode === "ollama") {
      if (await httpOk("http://127.0.0.1:11434/api/tags")) {
        console.log(JSON.stringify({ action: "ensure", mode: "ollama", alreadyHealthy: true }));
        return;
      }
      await rollbackToOllama(cfg);
      return;
    }
    console.log(JSON.stringify({ action: "ensure", mode: cfg.mode, skipped: true }));
    return;
  }

  const target = getArg("--engine", "");
  if (target === "canary") return startCanary(cfg);
  if (target === "llama-server") return startLlamaProd(cfg);
  if (target === "ollama") return rollbackToOllama(cfg);

  console.error("Usage: node switch-engine.mjs --engine <canary|llama-server|ollama> | --ensure | --drain-for-lora");
  process.exit(2);
}

const isMain = process.argv[1] && fileURLToPath(import.meta.url).toLowerCase() === process.argv[1].toLowerCase();
if (isMain) {
  main().catch((err) => {
    console.error("SWITCH_ENGINE_FATAL:", err?.message || err);
    process.exit(1);
  });
}

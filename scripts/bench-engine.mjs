#!/usr/bin/env node
/**
 * bench-engine.mjs — Reproducible throughput, VRAM, and multi-language coding parity harness.
 * Supports both Ollama (/api/chat) and OpenAI/llama-server (/v1/chat/completions) endpoints.
 * Zero external dependencies (Node.js 18+ ESM).
 */
import http from "node:http";
import https from "node:https";
import { writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { execFileSync } from "node:child_process";

const args = process.argv.slice(2);
function getArg(flag, fallback) {
  const idx = args.indexOf(flag);
  if (idx === -1 || idx + 1 >= args.length) return fallback;
  return args[idx + 1];
}
const hasFlag = (flag) => args.includes(flag);

const BASE_URL = (getArg("--url", "http://192.168.137.1:11434")).replace(/\/+$/, "");
const STATS_URL = (getArg("--stats-url", "http://192.168.137.1:11435/stats"));
const PROTOCOL = getArg("--protocol", "ollama"); // "ollama" | "openai"
const MODEL = getArg("--model", "qwen4-35b-a3b:iq4xs");
const LABEL = getArg("--label", PROTOCOL);
const TRIALS = Math.max(1, Number(getArg("--trials", "3")));
const CONCURRENCY = Math.max(1, Number(getArg("--concurrency", "5")));
const BURSTS = Math.max(0, Number(getArg("--bursts", "0")));
const NUM_PREDICT = Math.max(32, Number(getArg("--max-tokens", "128")));
const OUT_PATH = getArg("--out", "");
const RUN_PARITY = hasFlag("--parity");
const SKIP_PERF = hasFlag("--skip-perf");
const LOCAL_SMI = hasFlag("--local-smi");

const keepAliveAgent = new http.Agent({ keepAlive: true, maxSockets: 16 });

function median(nums) {
  if (!nums.length) return 0;
  const s = [...nums].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}
function round2(n) { return Math.round(n * 100) / 100; }

function requestJson(urlStr, method, bodyObj, timeoutMs = 120000) {
  return new Promise((resolve, reject) => {
    const u = new URL(urlStr);
    const isHttps = u.protocol === "https:";
    const payload = bodyObj ? JSON.stringify(bodyObj) : null;
    const req = (isHttps ? https : http).request(
      {
        hostname: u.hostname,
        port: u.port || (isHttps ? 443 : 80),
        path: u.pathname + u.search,
        method,
        agent: isHttps ? undefined : keepAliveAgent,
        headers: payload
          ? { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(payload) }
          : {},
      },
      (res) => {
        const chunks = [];
        res.on("data", (c) => chunks.push(c));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          if (res.statusCode < 200 || res.statusCode >= 300) {
            return reject(new Error(`HTTP ${res.statusCode}: ${text.slice(0, 300)}`));
          }
          try {
            resolve(JSON.parse(text));
          } catch (err) {
            reject(new Error(`Invalid JSON from ${urlStr}: ${text.slice(0, 200)}`));
          }
        });
      }
    );
    req.setTimeout(timeoutMs, () => {
      req.destroy(new Error(`Timeout after ${timeoutMs}ms on ${urlStr}`));
    });
    req.on("error", reject);
    if (payload) req.write(payload);
    req.end();
  });
}

async function sampleGpu() {
  if (LOCAL_SMI) {
    try {
      const out = execFileSync(
        "nvidia-smi",
        ["--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
        { encoding: "utf8", timeout: 5000 }
      ).trim();
      const [used, free, total, util, power] = out.split(",").map((v) => Number(v.trim()));
      return { usedMiB: used, freeMiB: free, totalMiB: total, gpuPct: util, powerW: power };
    } catch {
      return null;
    }
  }
  try {
    const st = await requestJson(STATS_URL, "GET", null, 5000);
    const g = st?.gpu;
    if (!g) return null;
    return {
      usedMiB: Number(g.vramUsedMb ?? g.VramUsedMb ?? 0),
      totalMiB: Number(g.vramTotalMb ?? g.VramTotalMb ?? 0),
      freeMiB: Number(g.vramTotalMb ?? 0) - Number(g.vramUsedMb ?? 0),
      gpuPct: Number(g.utilizationPct ?? g.UtilizationPct ?? 0),
      powerW: Number(g.powerWatts ?? g.PowerWatts ?? 0),
    };
  } catch {
    return null;
  }
}

async function chatOnce(messages, maxTokens = NUM_PREDICT, opts = {}) {
  const t0 = performance.now();
  if (PROTOCOL === "ollama") {
    const body = {
      model: MODEL,
      messages,
      stream: false,
      think: false,
      options: { num_predict: maxTokens, temperature: 0, seed: 42 },
    };
    const res = await requestJson(`${BASE_URL}/api/chat`, "POST", body, 120000);
    const wallMs = performance.now() - t0;
    const content = res?.message?.content ?? "";
    const evalCount = Number(res?.eval_count || 0);
    const evalSec = Number(res?.eval_duration || 0) / 1e9;
    const promptCount = Number(res?.prompt_eval_count || 0);
    const promptSec = Number(res?.prompt_eval_duration || 0) / 1e9;
    return {
      content,
      wallMs: round2(wallMs),
      evalTokens: evalCount,
      promptTokens: promptCount,
      genTps: evalSec > 0 ? round2(evalCount / evalSec) : round2(evalCount / (wallMs / 1000)),
      ppTps: promptSec > 0 ? round2(promptCount / promptSec) : 0,
      promptMs: round2(promptSec * 1000),
    };
  }

  // OpenAI / llama-server /v1/chat/completions
  const body = {
    model: MODEL,
    messages,
    stream: false,
    max_tokens: maxTokens,
    temperature: 0,
    seed: 42,
    cache_prompt: true,
    chat_template_kwargs: { enable_thinking: false },
  };
  if (typeof opts.slotId === "number") body.id_slot = opts.slotId;
  const res = await requestJson(`${BASE_URL}/v1/chat/completions`, "POST", body, 120000);
  const wallMs = performance.now() - t0;
  const content = res?.choices?.[0]?.message?.content ?? "";
  const t = res?.timings || {};
  const usage = res?.usage || {};
  const evalCount = Number(t.predicted_n ?? usage.completion_tokens ?? 0);
  const promptCount = Number(t.prompt_n ?? usage.prompt_tokens ?? 0);
  const genTps = Number(t.predicted_per_second || (evalCount > 0 ? evalCount / (wallMs / 1000) : 0));
  const ppTps = Number(t.prompt_per_second || 0);
  const promptMs = Number(t.prompt_ms || 0);
  return {
    content,
    wallMs: round2(wallMs),
    evalTokens: evalCount,
    promptTokens: promptCount,
    cachedTokens: Number(t.cache_n || 0),
    genTps: round2(genTps),
    ppTps: round2(ppTps),
    promptMs: round2(promptMs),
  };
}

// ~1,800-token deterministic shared coding prefix to simulate real local-aide agent turns
const SHARED_CODING_SYSTEM_PREFIX =
  "You are an expert systems and software engineer working inside a Windows 11 polyglot repository (C#, Node.js ESM, Python 3.12, C++20, PowerShell 5.1). " +
  "Rules: never emit fabricated data, keep edits minimal, preserve strict typing and error handling, avoid external dependencies when stdlib suffices. " +
  Array.from({ length: 45 }, (_, i) =>
    `[ModuleRef-${i + 1}] service_${i + 1}(ctx: Context, payload: Buffer): Result<MetricsSnapshot, EngineError> validates invariants, enforces timeout <= 15000ms, tracks token counters, and preserves idempotent retry semantics across process restarts.`
  ).join(" ");

async function runSingleSlotTrials() {
  const results = [];
  for (let i = 0; i < TRIALS; i++) {
    const r = await chatOnce([
      { role: "system", content: "Be concise and technically accurate." },
      { role: "user", content: `Trial ${i + 1}: Explain in ~95 words how lock-free ring buffers prevent producer-consumer races.` },
    ]);
    results.push(r);
  }
  const genArr = results.map((r) => r.genTps);
  const ppArr = results.map((r) => r.ppTps).filter((v) => v > 0);
  return {
    trials: TRIALS,
    medianGenTps: round2(median(genArr)),
    minGenTps: round2(Math.min(...genArr)),
    maxGenTps: round2(Math.max(...genArr)),
    medianPpTps: ppArr.length ? round2(median(ppArr)) : 0,
    raw: results.map(({ content, ...rest }) => rest),
  };
}

async function runConcurrentTrials() {
  const trials = [];
  const prompts = [
    "Write a concise C# method that parses a CSV line with quoted commas into List<string>.",
    "Write a concise Python function implementing an LRU cache using OrderedDict with O(1) get/put.",
    "Write a concise Node.js ESM function that retries an async call with exponential backoff and jitter.",
    "Write a concise C++20 function that trims ASCII whitespace from std::string_view without allocating.",
    "Write a concise PowerShell 5.1 function that atomically writes UTF-8 text via a temp file rename.",
  ];

  let peakVramMiB = 0;
  let minFreeVramMiB = Infinity;
  let errors = 0;

  for (let t = 0; t < TRIALS; t++) {
    const t0 = performance.now();
    const promises = Array.from({ length: CONCURRENCY }, (_, idx) => {
      const p = prompts[idx % prompts.length];
      return chatOnce(
        [
          { role: "system", content: SHARED_CODING_SYSTEM_PREFIX },
          { role: "user", content: `[Trial ${t + 1}, Agent ${idx + 1}] ${p}` },
        ],
        NUM_PREDICT,
        { slotId: idx }
      ).catch((err) => {
        errors++;
        return { error: err.message, evalTokens: 0, genTps: 0, wallMs: 0, promptMs: 0 };
      });
    });

    const gpuDuring = sampleGpu();
    const settled = await Promise.all(promises);
    const wallMs = performance.now() - t0;
    const gpuSnap = await gpuDuring;
    if (gpuSnap) {
      if (gpuSnap.usedMiB > peakVramMiB) peakVramMiB = gpuSnap.usedMiB;
      if (gpuSnap.freeMiB < minFreeVramMiB) minFreeVramMiB = gpuSnap.freeMiB;
    }

    const totalEvalTokens = settled.reduce((s, r) => s + (r.evalTokens || 0), 0);
    const aggTps = round2(totalEvalTokens / (wallMs / 1000));
    const perSlotGen = settled.map((r) => r.genTps || 0);
    const cachedList = settled.map((r) => r.cachedTokens || 0);
    trials.push({
      trial: t + 1,
      wallMs: round2(wallMs),
      totalEvalTokens,
      aggTps,
      avgSlotWallTps: round2(aggTps / CONCURRENCY),
      medianSlotGenTps: round2(median(perSlotGen)),
      medianPromptMs: round2(median(settled.map((r) => r.promptMs || 0))),
      cachedTokens: cachedList,
      gpu: gpuSnap,
      errors: settled.filter((r) => r.error).map((r) => r.error),
    });
  }

  const aggArr = trials.map((x) => x.aggTps);
  const firstPromptMs = trials[0]?.medianPromptMs || 0;
  const lastPromptMs = trials[trials.length - 1]?.medianPromptMs || 0;

  return {
    concurrency: CONCURRENCY,
    trialsCount: TRIALS,
    medianAggTps: round2(median(aggArr)),
    minAggTps: round2(Math.min(...aggArr)),
    maxAggTps: round2(Math.max(...aggArr)),
    medianPerSlotWallTps: round2(median(aggArr) / CONCURRENCY),
    turn1MedianPromptMs: firstPromptMs,
    turnNMedianPromptMs: lastPromptMs,
    peakVramMiB,
    minFreeVramMiB: minFreeVramMiB === Infinity ? null : minFreeVramMiB,
    totalErrors: errors,
    trials,
  };
}

async function runBurstStress() {
  if (BURSTS <= 0) return null;
  let totalErrors = 0;
  let totalTokens = 0;
  const t0 = performance.now();
  for (let b = 0; b < BURSTS; b++) {
    const settled = await Promise.all(
      Array.from({ length: CONCURRENCY }, (_, idx) =>
        chatOnce(
          [
            { role: "system", content: "Reply with a short code snippet only." },
            { role: "user", content: `Burst ${b + 1} slot ${idx + 1}: return sum of integers 1..${10 + idx} in Python.` },
          ],
          48,
          { slotId: idx }
        ).catch(() => {
          totalErrors++;
          return { evalTokens: 0 };
        })
      )
    );
    totalTokens += settled.reduce((s, r) => s + (r.evalTokens || 0), 0);
  }
  const wallSec = (performance.now() - t0) / 1000;
  return {
    bursts: BURSTS,
    totalRequests: BURSTS * CONCURRENCY,
    totalErrors,
    totalTokens,
    wallSec: round2(wallSec),
    sustainedAggTps: round2(totalTokens / wallSec),
  };
}

const PARITY_CASES = [
  {
    id: "py_merge_intervals",
    lang: "python",
    prompt: "Output ONLY a Python function `def merge_intervals(intervals):` that merges overlapping [start, end] integer intervals and returns them sorted. No markdown fences, no prose.",
    check: (txt) => /def\s+merge_intervals\s*\(/.test(txt) && /sort/.test(txt) && /return/.test(txt),
  },
  {
    id: "py_topo_sort",
    lang: "python",
    prompt: "Output ONLY a Python function `def has_cycle(n, edges):` returning True if a directed graph with nodes 0..n-1 and directed edges (u, v) has a cycle, else False. No prose.",
    check: (txt) => /def\s+has_cycle\s*\(/.test(txt) && /(indeg|color|state|vis|queue|deque)/.test(txt) && /return/.test(txt),
  },
  {
    id: "js_debounce",
    lang: "javascript",
    prompt: "Output ONLY an ESM JavaScript function `export function debounce(fn, delayMs)` that delays invoking fn until delayMs ms after the last call. No prose.",
    check: (txt) => /export\s+function\s+debounce\s*\(/.test(txt) && /clearTimeout/.test(txt) && /setTimeout/.test(txt),
  },
  {
    id: "ts_result_type",
    lang: "typescript",
    prompt: "Output ONLY TypeScript code defining a discriminated union `type Result<T, E>` and a function `mapResult<T, U, E>(r: Result<T, E>, fn: (v: T) => U): Result<U, E>`. No prose.",
    check: (txt) => /type\s+Result\s*</.test(txt) && /function\s+mapResult/.test(txt) && /ok/.test(txt),
  },
  {
    id: "cs_threadsafe_counter",
    lang: "csharp",
    prompt: "Output ONLY a C# class `SlidingWindowRateLimiter` using `lock` or `Interlocked` with `bool TryAcquire(DateTime utcNow)` allowing maxRequests per TimeSpan window. No prose.",
    check: (txt) => /class\s+SlidingWindowRateLimiter/.test(txt) && /bool\s+TryAcquire\s*\(/.test(txt) && /(lock|Interlocked|ConcurrentQueue)/.test(txt),
  },
  {
    id: "cs_async_timeout",
    lang: "csharp",
    prompt: "Output ONLY a C# static async method `Task<T> WithTimeoutAsync<T>(Func<CancellationToken, Task<T>> action, TimeSpan timeout)` using `CancellationTokenSource.CreateLinkedTokenSource` or `CancelAfter`. No prose.",
    check: (txt) => /WithTimeoutAsync\s*<\s*T\s*>/.test(txt) && /CancellationTokenSource/.test(txt) && /await/.test(txt),
  },
  {
    id: "cpp_raii_handle",
    lang: "cpp",
    prompt: "Output ONLY a C++20 move-only RAII wrapper class `UniqueFd` managing an `int` file descriptor (deleted copy ctor/assign, move ctor/assign, destructor calling close if >= 0). No prose.",
    check: (txt) => /class\s+UniqueFd/.test(txt) && /=\s*delete/.test(txt) && /~UniqueFd/.test(txt) && /&&/.test(txt),
  },
  {
    id: "cpp_binary_search",
    lang: "cpp",
    prompt: "Output ONLY a C++20 function `int lower_bound_idx(const std::vector<int>& a, int target)` returning the first index with a[i] >= target using overflow-safe midpoint `lo + (hi - lo) / 2`. No prose.",
    check: (txt) => /lower_bound_idx/.test(txt) && /lo\s*\+\s*\(\s*hi\s*-\s*lo\s*\)\s*\/\s*2|left\s*\+\s*\(\s*right\s*-\s*left\s*\)\s*\/\s*2/.test(txt),
  },
  {
    id: "ps_atomic_json",
    lang: "powershell",
    prompt: "Output ONLY a PowerShell 5.1 function `function Write-AtomicJson([string]$Path, $Object)` that serializes with `ConvertTo-Json -Depth 10`, writes a `.tmp` file in UTF-8, and replaces `$Path`. No prose.",
    check: (txt) => /function\s+Write-AtomicJson/i.test(txt) && /ConvertTo-Json/i.test(txt) && /(Move-Item|Replace)/i.test(txt),
  },
  {
    id: "ps_retry_http",
    lang: "powershell",
    prompt: "Output ONLY a PowerShell 5.1 function `function Invoke-RetryGet([string]$Uri, [int]$MaxAttempts = 3)` using `Invoke-RestMethod` inside a try/catch loop with `Start-Sleep`. No prose.",
    check: (txt) => /function\s+Invoke-RetryGet/i.test(txt) && /Invoke-RestMethod/i.test(txt) && /Start-Sleep/i.test(txt),
  },
];

async function runParitySuite() {
  const items = [];
  let passed = 0;
  for (const c of PARITY_CASES) {
    const r = await chatOnce(
      [
        { role: "system", content: "Return strictly valid, clean, idiomatic code matching the prompt requirements." },
        { role: "user", content: c.prompt },
      ],
      256
    );
    const ok = c.check(r.content);
    if (ok) passed++;
    items.push({
      id: c.id,
      lang: c.lang,
      passed: ok,
      evalTokens: r.evalTokens,
      genTps: r.genTps,
      wallMs: r.wallMs,
      snippetPreview: r.content.slice(0, 140).replace(/\r?\n/g, " "),
    });
  }
  return {
    total: PARITY_CASES.length,
    passed,
    passRatePct: round2((passed / PARITY_CASES.length) * 100),
    items,
  };
}

async function main() {
  const report = {
    tsUtc: new Date().toISOString(),
    label: LABEL,
    url: BASE_URL,
    protocol: PROTOCOL,
    model: MODEL,
    gpuBefore: await sampleGpu(),
  };

  if (!SKIP_PERF) {
    report.singleSlot = await runSingleSlotTrials();
    report.concurrent = await runConcurrentTrials();
    if (BURSTS > 0) report.burstStress = await runBurstStress();
  }
  if (RUN_PARITY) {
    report.codingParity = await runParitySuite();
  }
  report.gpuAfter = await sampleGpu();

  if (OUT_PATH) {
    mkdirSync(dirname(OUT_PATH), { recursive: true });
    writeFileSync(OUT_PATH, JSON.stringify(report, null, 2), "utf8");
  }
  console.log(JSON.stringify(report, null, 2));
}

main().catch((err) => {
  console.error("BENCH_FATAL:", err?.stack || err?.message || err);
  process.exit(1);
});

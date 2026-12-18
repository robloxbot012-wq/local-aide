using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed class TelemetryStore
{
    private readonly object _lock = new();
    private readonly string _stateDir;
    private readonly string _telemetryPath;
    private readonly string _usageLogPath;
    private readonly string _slotsDir;

    private readonly Dictionary<string, ActiveJob> _activeJobs = new();
    private readonly List<TelemetryEvent> _events = new();
    private readonly HashSet<string> _seenKeys = new();
    private readonly Queue<double> _tpsSeries = new();
    private readonly Queue<double> _gpuSeries = new();
    private readonly Queue<double> _vramSeries = new();
    private const int SeriesCapacity = 120;
    private long _lastTelemetryFileLen = -1;

    public TelemetryStore(string stateDir)
    {
        _stateDir = stateDir;
        _telemetryPath = Path.Combine(stateDir, "telemetry.jsonl");
        _usageLogPath = Path.Combine(stateDir, "usage.log");
        _slotsDir = Path.Combine(stateDir, "slots");
        Directory.CreateDirectory(stateDir);
        ReloadFromDisk();
    }

    public void RecordTick(TelemetryEvent ev)
    {
        if (string.IsNullOrWhiteSpace(ev.JobId)) return;
        lock (_lock)
        {
            if (!_activeJobs.TryGetValue(ev.JobId, out var job))
            {
                job = new ActiveJob
                {
                    JobId = ev.JobId,
                    Slot = ev.Slot > 0 ? ev.Slot : 1,
                    SourceHost = string.IsNullOrWhiteSpace(ev.SourceHost) ? Environment.MachineName : ev.SourceHost,
                    Mode = string.IsNullOrWhiteSpace(ev.Mode) ? "prompt" : ev.Mode,
                    Summary = string.IsNullOrWhiteSpace(ev.Summary) ? "Running local task..." : ev.Summary,
                    StartedUtc = DateTime.UtcNow
                };
                _activeJobs[ev.JobId] = job;
            }
            job.LiveTps = Math.Max(0, Math.Round(ev.TokensPerSec, 1));
            if (!string.IsNullOrWhiteSpace(ev.Summary)) job.Summary = ev.Summary;
            if (ev.Slot > 0) job.Slot = ev.Slot;
        }
    }

    public void RecordTick(string jobId, double liveTps, string? summary = null)
    {
        RecordTick(new TelemetryEvent { JobId = jobId, TokensPerSec = liveTps, Summary = summary ?? "" });
    }

    public void SampleTick(GpuInfo gpu)
    {
        lock (_lock)
        {
            var now = DateTime.UtcNow;
            double liveTps = _activeJobs.Values.Sum(j => j.LiveTps);
            if (liveTps <= 0.05)
            {
                var last = _events.LastOrDefault(e => e.TokensPerSec > 0.1);
                if (last != null && DateTimeOffset.TryParse(last.Ts, out var dto) && (now - dto.UtcDateTime).TotalSeconds <= 2.5)
                {
                    liveTps = last.TokensPerSec;
                }
            }
            EnqueueCapped(_tpsSeries, Math.Round(liveTps, 1));
            EnqueueCapped(_gpuSeries, gpu.Available ? gpu.UtilizationPct : 0);
            double vramPct = (gpu.Available && gpu.VramTotalMb > 0) ? Math.Round(gpu.VramUsedMb * 100.0 / gpu.VramTotalMb, 1) : 0;
            EnqueueCapped(_vramSeries, vramPct);
        }
    }

    private static void EnqueueCapped(Queue<double> q, double val)
    {
        q.Enqueue(val);
        while (q.Count > SeriesCapacity) q.Dequeue();
    }

    public void RecordStart(TelemetryEvent ev)
    {
        if (string.IsNullOrWhiteSpace(ev.JobId)) ev.JobId = Guid.NewGuid().ToString("N")[..12];
        lock (_lock)
        {
            _activeJobs[ev.JobId] = new ActiveJob
            {
                JobId = ev.JobId,
                Slot = ev.Slot,
                SourceHost = string.IsNullOrWhiteSpace(ev.SourceHost) ? Environment.MachineName : ev.SourceHost,
                Mode = string.IsNullOrWhiteSpace(ev.Mode) ? "prompt" : ev.Mode,
                Summary = string.IsNullOrWhiteSpace(ev.Summary) ? "Running local task..." : ev.Summary,
                StartedUtc = DateTime.UtcNow
            };
        }
    }

    public void RecordFinish(TelemetryEvent ev, bool persistToDisk)
    {
        if (string.IsNullOrWhiteSpace(ev.Ts)) ev.Ts = DateTimeOffset.UtcNow.ToString("o");
        if (string.IsNullOrWhiteSpace(ev.JobId)) ev.JobId = Guid.NewGuid().ToString("N")[..12];
        lock (_lock)
        {
            _activeJobs.Remove(ev.JobId);
            var key = $"{ev.JobId}|{ev.Ts}|{ev.Mode}";
            if (_seenKeys.Add(key))
            {
                _events.Add(ev);
                if (persistToDisk)
                {
                    try
                    {
                        File.AppendAllText(_telemetryPath, JsonSerializer.Serialize(ev) + Environment.NewLine);
                        _lastTelemetryFileLen = new FileInfo(_telemetryPath).Length;
                    }
                    catch { }
                }
            }
        }
    }

    public void ReloadFromDisk()
    {
        lock (_lock)
        {
            if (File.Exists(_telemetryPath))
            {
                var len = new FileInfo(_telemetryPath).Length;
                if (len != _lastTelemetryFileLen)
                {
                    _lastTelemetryFileLen = len;
                    try
                    {
                        using var fs = new FileStream(_telemetryPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                        using var sr = new StreamReader(fs);
                        string? line;
                        while ((line = sr.ReadLine()) != null)
                        {
                            if (string.IsNullOrWhiteSpace(line)) continue;
                            try
                            {
                                var ev = JsonSerializer.Deserialize<TelemetryEvent>(line);
                                if (ev == null) continue;
                                var key = $"{ev.JobId}|{ev.Ts}|{ev.Mode}";
                                if (_seenKeys.Add(key)) _events.Add(ev);
                            }
                            catch { }
                        }
                    }
                    catch { }
                }
            }

            // Only real measured telemetry.jsonl records are loaded (never estimated bytes/4 usage.log backfill)
        }
    }

    public static bool IsQuietHours()
    {
        var utc8 = DateTime.UtcNow.AddHours(8);
        int hm = utc8.Hour * 100 + utc8.Minute;
        return hm >= 30 && hm < 600;
    }

    public StatsSnapshot BuildSnapshot(string source, string serverHost, bool serverOnline, GpuInfo gpu, List<OllamaModelInfo> loadedModels)
    {
        ReloadFromDisk();
        lock (_lock)
        {
            var now = DateTime.UtcNow;
            foreach (var staleId in _activeJobs.Where(kv => (now - kv.Value.StartedUtc).TotalMinutes > 15).Select(kv => kv.Key).ToList())
                _activeJobs.Remove(staleId);

            var activeList = _activeJobs.Values
                .OrderBy(j => j.Slot)
                .Select(j => new ActiveJob
                {
                    JobId = j.JobId,
                    Slot = j.Slot,
                    SourceHost = j.SourceHost,
                    Mode = j.Mode,
                    Summary = j.Summary,
                    StartedUtc = j.StartedUtc,
                    ElapsedSec = Math.Max(0, (int)(now - j.StartedUtc).TotalSeconds),
                    LiveTps = j.LiveTps
                })
                .ToList();

            // Also check slot lock files if activeJobs is empty
            int lockCount = 0;
            if (Directory.Exists(_slotsDir))
            {
                try { lockCount = Directory.GetFiles(_slotsDir, "slot-*.lock").Length; } catch { }
            }

            var tpsEvents = _events.Where(e => e.TokensPerSec > 0.1).ToList();
            var tpsHistory = _tpsSeries.ToList();
            var gpuHistory = _gpuSeries.ToList();
            var vramHistory = _vramSeries.ToList();
            int effectiveActive = Math.Max(activeList.Count, lockCount);
            double streamingTps = activeList.Sum(j => j.LiveTps);
            double lastTps = tpsEvents.Count > 0 ? Math.Round(tpsEvents[^1].TokensPerSec, 1) : 0;
            bool recentlyActive = tpsEvents.Count > 0 && DateTimeOffset.TryParse(tpsEvents[^1].Ts, out var lastDto) && (now - lastDto.UtcDateTime).TotalSeconds <= 2.5;
            double currentTps = streamingTps > 0.1 ? Math.Round(streamingTps, 1) : (recentlyActive ? lastTps : 0);
            double avgTps = tpsEvents.Count > 0 ? Math.Round(tpsEvents.Average(e => e.TokensPerSec), 1) : 0;
            double peakTps = Math.Max(tpsEvents.Count > 0 ? Math.Round(tpsEvents.Max(e => e.TokensPerSec), 1) : 0, tpsHistory.Count > 0 ? tpsHistory.Max() : 0);

            var todayUtc8 = now.AddHours(8).Date;
            long todaySaved = 0;
            long totalSaved = 0;
            int cacheHits = 0;
            var modeMap = new Dictionary<string, (int count, long saved)>(StringComparer.OrdinalIgnoreCase);

            foreach (var ev in _events)
            {
                bool isSuccess = !string.Equals(ev.Status, "error", StringComparison.OrdinalIgnoreCase);
                long saved = isSuccess ? (ev.PromptTokens + ev.CompletionTokens) : 0;
                totalSaved += saved;
                if (ev.CacheHit) cacheHits++;
                if (isSuccess && DateTimeOffset.TryParse(ev.Ts, out var dto) && dto.ToOffset(TimeSpan.FromHours(8)).Date == todayUtc8)
                    todaySaved += saved;

                var m = string.IsNullOrWhiteSpace(ev.Mode) ? "prompt" : ev.Mode;
                if (!modeMap.TryGetValue(m, out var cur)) cur = (0, 0);
                modeMap[m] = (cur.count + 1, cur.saved + saved);
            }

            int totalCalls = _events.Count;
            double hitRate = totalCalls > 0 ? Math.Round((cacheHits * 100.0) / totalCalls, 1) : 0;

            return new StatsSnapshot
            {
                GeneratedUtc = now,
                Source = source,
                ServerOnline = serverOnline,
                QuietHours = IsQuietHours(),
                ServerHost = serverHost,
                MaxSlots = 5,
                ActiveSlots = Math.Max(activeList.Count, lockCount),
                CurrentTps = currentTps,
                AvgTps = avgTps,
                PeakTps = peakTps,
                TpsHistory = tpsHistory,
                GpuHistory = gpuHistory,
                VramHistory = vramHistory,
                TotalCalls = totalCalls,
                CacheHits = cacheHits,
                CacheHitRatePct = hitRate,
                TodayTokensSaved = todaySaved,
                TotalTokensSaved = totalSaved,
                Gpu = gpu,
                LoadedModels = loadedModels,
                ActiveJobs = activeList,
                ModeBreakdown = modeMap
                    .OrderByDescending(kv => kv.Value.count)
                    .Take(8)
                    .Select(kv => new ModeStat { Mode = kv.Key, Count = kv.Value.count, TokensSaved = kv.Value.saved })
                    .ToList(),
                RecentJobs = _events.AsEnumerable().Reverse().Take(40).ToList()
            };
        }
    }
}

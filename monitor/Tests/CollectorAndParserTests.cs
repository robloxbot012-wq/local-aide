using System;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Services.Collectors;
using Microsoft.Data.Sqlite;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class CollectorAndParserTests
{
    [Fact]
    public void AntigravityParser_AddsUncachedInputAndCacheRead_WithoutDoubleCounting()
    {
        string tmp = Path.Combine(Path.GetTempPath(), $"ag-test-{Guid.NewGuid():N}.jsonl");
        try
        {
            File.WriteAllText(tmp,
                "{\"type\":\"USER_INPUT\",\"content\":\"Active Workspaces:\\n- c:\\\\Users\\\\Jaydon\\\\Token monitor\"}\n" +
                "{\"type\":\"PLANNER_RESPONSE\",\"created_at\":\"2026-12-16T10:00:00Z\",\"model\":\"gemini-4-neon-xhigh\",\"input_tokens\":2185,\"cache_read_tokens\":49142,\"output_tokens\":800}\n");

            var buckets = AntigravityCollector.ParseTranscriptFile(tmp, null, CancellationToken.None);
            var b = Assert.Single(buckets);
            Assert.Equal(AiTool.Antigravity, b.Tool);
            Assert.Equal(ModelFamily.Gemini, b.Family);
            Assert.Equal("Token monitor", b.ProjectName);
            Assert.Equal(2185L, b.UncachedInputTokens);
            Assert.Equal(49142L, b.CacheReadTokens);
            Assert.Equal(800L, b.OutputTokens);
            Assert.Equal(DataProvenance.Exact, b.Provenance);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    [Fact]
    public async Task LocalAideAdapter_NeverDoubleCountsCacheHits()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"la-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        string tel = Path.Combine(dir, "telemetry.jsonl");
        try
        {
            File.WriteAllText(tel,
                "{\"ts\":\"2026-12-16T08:00:00Z\",\"model\":\"qwen4-35b-a3b:iq4xs\",\"promptTokens\":1200,\"completionTokens\":300,\"cacheHit\":true,\"status\":\"done\"}\n" +
                "{\"ts\":\"2026-12-16T08:10:00Z\",\"model\":\"qwen4-35b-a3b:iq4xs\",\"promptTokens\":800,\"completionTokens\":200,\"cacheHit\":false,\"status\":\"done\"}\n");

            var cache = new IncrementalCacheStore(dir);
            var adapter = new LocalAideUsageAdapter(tel);
            var res = await adapter.CollectAsync(AppSettings.Default, cache, CancellationToken.None);

            long total = res.Records.Sum(r => r.TotalTokens);
            long cacheRead = res.Records.Sum(r => r.CacheReadTokens);
            long uncached = res.Records.Sum(r => r.UncachedInputTokens);
            long output = res.Records.Sum(r => r.OutputTokens);

            Assert.Equal(1200L, cacheRead);
            Assert.Equal(800L, uncached);
            Assert.Equal(500L, output);
            Assert.Equal(2500L, total);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void SafeSqliteReader_ReadsWalDatabaseWithoutLocking()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"sql-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        string dbPath = Path.Combine(dir, "test.db");
        try
        {
            using (var conn = new SqliteConnection($"Data Source={dbPath}"))
            {
                conn.Open();
                using var cmd = conn.CreateCommand();
                cmd.CommandText = "PRAGMA journal_mode=WAL; CREATE TABLE ai_code_hashes (hash TEXT, source TEXT, fileName TEXT, requestId TEXT, conversationId TEXT, model TEXT, timestamp INTEGER, createdAt INTEGER); INSERT INTO ai_code_hashes VALUES ('h1','composer','C:/Users/Jaydon/Token monitor/a.cs','req1','conv1','grok-4.7',1797000000000,1797000000000);";
                cmd.ExecuteNonQuery();
            }

            // Hold open write connection while reading via SafeSqliteReader
            using var openWriter = new SqliteConnection($"Data Source={dbPath}");
            openWriter.Open();

            var buckets = CursorCollector.ParseCursorTrackingDb(dbPath, CancellationToken.None);
            var b = Assert.Single(buckets);
            Assert.Equal("Token monitor", b.ProjectName);
            Assert.Equal(ModelFamily.Grok, b.Family);
            Assert.Equal(0L, b.UncachedInputTokens);
            Assert.Equal(0L, b.CacheReadTokens);
            Assert.Equal(0L, b.OutputTokens);
            Assert.Equal(1, b.RequestCount);
            Assert.Null(b.ExactCostUsd);
            Assert.Equal(0m, b.EstimatedCostUsd);
            Assert.Equal(DataProvenance.Exact, b.Provenance);
        }
        finally
        {
            SqliteConnection.ClearAllPools();
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public async Task LiveLocalDiscovery_WarmCacheRefreshIsSub200Ms()
    {
        string stateDir = Path.Combine(Path.GetTempPath(), $"coord-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(stateDir);
        try
        {
            var settingsStore = new SettingsStore(stateDir);
            using var coord = new CloudTelemetryCoordinator(settingsStore);

            var cold = await coord.RefreshAsync(CancellationToken.None);
            var warm = await coord.RefreshAsync(CancellationToken.None);

            var allTime = warm.ByWindow[TimeWindow.AllTime];
            Assert.True(allTime.CloudTotals.TotalTokens > 0 || allTime.LocalTotals.TotalTokens > 0, "Expected non-empty usage on this workstation");
            Assert.True(warm.LastScanDurationMs < 200, $"Expected warm incremental refresh < 200ms, got {warm.LastScanDurationMs}ms");

            long sumTools = allTime.ToolSummaries.Sum(t => t.Totals.TotalTokens);
            long grand = allTime.LocalTotals.TotalTokens + allTime.CloudTotals.TotalTokens;
            Assert.Equal(grand, sumTools);
        }
        finally
        {
            if (Directory.Exists(stateDir)) Directory.Delete(stateDir, true);
        }
    }
}

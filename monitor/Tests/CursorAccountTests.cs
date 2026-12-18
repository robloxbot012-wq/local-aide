using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Services.Collectors;
using LocalAideMonitor.Views;
using Microsoft.Data.Sqlite;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class CursorAccountTests
{
    [Fact]
    public void ZeroCents_UsePriceTable_AndHybridProvenance()
    {
        string json = Events(
            "{\"timestamp\":\"1765920000000\",\"model\":\"grok-4.7\",\"kind\":\"USAGE_EVENT_KIND_INCLUDED_IN_PRO\",\"usageEventId\":\"evt-zero\",\"chargedCents\":0,\"tokenUsage\":{\"inputTokens\":1000000,\"outputTokens\":0,\"cacheReadTokens\":0,\"totalCents\":0}}");
        Assert.True(CursorUsageEventParser.TryParse(json, out var records));
        var row = Assert.Single(records);
        Assert.Equal(AiTool.Cursor, row.Tool);
        Assert.Equal(1_000_000L, row.UncachedInputTokens);
        Assert.Equal(0L, row.CacheReadTokens);
        Assert.Equal(0L, row.OutputTokens);
        Assert.Null(row.ExactCostUsd);
        Assert.Equal(DataProvenance.Hybrid, row.Provenance);
        Assert.Equal(3.00m, row.EstimatedCostUsd);
        Assert.Equal(PricingTable.EstimateCostUsd("grok-4.7", row.Family, 1_000_000, 0, 0), row.EstimatedCostUsd);
        Assert.Equal("cursor-api:evt-zero", row.SourceId);
    }

    [Fact]
    public void ChargedCents_SetExactCost()
    {
        string json = Events(
            "{\"timestamp\":\"1765920000000\",\"model\":\"grok-4.7\",\"usageEventId\":\"evt-exact\",\"chargedCents\":250,\"tokenUsage\":{\"inputTokens\":10,\"outputTokens\":5,\"cacheReadTokens\":1,\"totalCents\":0}}");
        Assert.True(CursorUsageEventParser.TryParse(json, out var records));
        var row = Assert.Single(records);
        Assert.Equal(2.50m, row.ExactCostUsd);
        Assert.Equal(DataProvenance.Exact, row.Provenance);
    }

    [Fact]
    public void CacheWriteTokens_AreAddedToUncachedInput()
    {
        string json = Events(
            "{\"timestamp\":\"1765920000000\",\"model\":\"grok-4.7\",\"usageEventId\":\"evt-cache\",\"chargedCents\":0,\"tokenUsage\":{\"inputTokens\":100,\"outputTokens\":5,\"cacheWriteTokens\":40,\"cacheReadTokens\":10,\"totalCents\":0}}");
        Assert.True(CursorUsageEventParser.TryParse(json, out var records));
        var row = Assert.Single(records);
        Assert.Equal(140L, row.UncachedInputTokens);
        Assert.Equal(10L, row.CacheReadTokens);
        Assert.Equal(5L, row.OutputTokens);
    }

    [Fact]
    public void ErroredAndAbortedZeroTokenEvents_AreSkipped()
    {
        string json = Events(
            "{\"timestamp\":\"1765920000000\",\"model\":\"grok-4.7\",\"kind\":\"USAGE_EVENT_KIND_ERRORED\",\"usageEventId\":\"bad\",\"chargedCents\":0,\"tokenUsage\":{\"inputTokens\":0,\"outputTokens\":0,\"cacheReadTokens\":0}}," +
            "{\"timestamp\":\"1765920001000\",\"model\":\"grok-4.7\",\"kind\":\"USAGE_EVENT_KIND_ABORTED\",\"usageEventId\":\"abort\",\"chargedCents\":0,\"tokenUsage\":{\"inputTokens\":0,\"outputTokens\":0,\"cacheReadTokens\":0}}," +
            "{\"timestamp\":\"1765920002000\",\"model\":\"grok-4.7\",\"kind\":\"USAGE_EVENT_KIND_INCLUDED_IN_PRO\",\"usageEventId\":\"keep\",\"chargedCents\":0,\"tokenUsage\":{\"inputTokens\":3,\"outputTokens\":1,\"cacheReadTokens\":0}}");
        Assert.True(CursorUsageEventParser.TryParse(json, out var records));
        var row = Assert.Single(records);
        Assert.Equal("cursor-api:keep", row.SourceId);
    }

    [Fact]
    public void DefaultCollectors_OmitGrok_AndCloudFilterHasNoGrokChip()
    {
        string dir = Path.Combine(Path.GetTempPath(), "cur-list-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var collectors = CloudTelemetryCoordinator.CreateDefaultCollectors(new SettingsStore(dir));
            Assert.DoesNotContain(collectors, c => c.GetType().Name == "GrokCollector" || c.Name == "Grok CLI");
            Assert.Contains(collectors, c => c is CursorCollector);
            Assert.DoesNotContain(CloudView.ProviderFilterLabels, label => label == "Grok");
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void CacheRoundTrip_KeepsAccountSourceId_AndLoadsOldBuckets()
    {
        string dir = Path.Combine(Path.GetTempPath(), "cur-cache-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var cache = new IncrementalCacheStore(dir);
            cache.Put("account", 10, 1, new[]
            {
                new CachedFileBucket(100, AiTool.Cursor, ModelFamily.Grok, "grok-4.7", "Grok 4.7", "Cursor IDE", 5, 1, 2, 1, null, 0.1m, DataProvenance.Hybrid)
                {
                    SourceId = "cursor-api:round"
                }
            });
            cache.Save();

            var loaded = new IncrementalCacheStore(dir);
            Assert.True(loaded.TryGetAny("account", out var buckets));
            Assert.Equal("cursor-api:round", Assert.Single(buckets).SourceId);

            File.WriteAllText(Path.Combine(dir, "cloud-cache.json"),
                "{\"Version\":3,\"Entries\":[{\"Path\":\"legacy\",\"LastWriteTicksUtc\":5,\"LengthBytes\":1,\"ParserVersion\":3,\"Buckets\":[{\"HourBucketUnixSec\":50,\"Tool\":2,\"Family\":2,\"RawModelId\":\"grok-4.7\",\"CanonicalModelName\":\"Grok 4.7\",\"ProjectName\":\"p\",\"UncachedInputTokens\":4,\"CacheReadTokens\":0,\"OutputTokens\":1,\"RequestCount\":1,\"ExactCostUsd\":null,\"EstimatedCostUsd\":0.2,\"Provenance\":2}]}]}");
            var legacy = new IncrementalCacheStore(dir);
            Assert.True(legacy.TryGetAny("legacy", out var oldBuckets));
            Assert.Null(Assert.Single(oldBuckets).SourceId);
            Assert.Equal(4L, oldBuckets[0].UncachedInputTokens);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public async Task HourGate_PullsOncePerHour()
    {
        string dir = Path.Combine(Path.GetTempPath(), "cur-hour-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        var handler = new ScriptedHandler();
        handler.Enqueue(Ok(Events(OneEvent("evt-hour"))));
        var now = new DateTimeOffset(2026, 12, 18, 3, 0, 0, TimeSpan.Zero);
        try
        {
            var cache = new IncrementalCacheStore(dir);
            var collector = new CursorCollector(new SettingsStore(dir), Path.Combine(dir, "missing.db"), handler, () => now, _ => new StoredAuthRead(Auth(), null));
            var first = await collector.CollectAsync(AppSettings.Default, cache, CancellationToken.None);
            var second = await collector.CollectAsync(AppSettings.Default, cache, CancellationToken.None);
            Assert.Single(handler.Requests);
            Assert.Contains(first.Records, r => r.SourceId == "cursor-api:evt-hour");
            Assert.Contains(second.Records, r => r.SourceId == "cursor-api:evt-hour");
            Assert.Equal(12L, first.Records.Single(r => r.SourceId == "cursor-api:evt-hour").UncachedInputTokens);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public async Task AuthFailure_KeepsPreviousRows_AndDoesNotRefreshOrLogSecrets()
    {
        string dir = Path.Combine(Path.GetTempPath(), "cur-auth-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string dbPath = Path.Combine(dir, "tracking.db");
        using (var conn = new SqliteConnection("Data Source=" + dbPath))
        {
            conn.Open();
            using var cmd = conn.CreateCommand();
            cmd.CommandText = "CREATE TABLE ai_code_hashes (hash TEXT, source TEXT, fileName TEXT, requestId TEXT, conversationId TEXT, model TEXT, timestamp INTEGER, createdAt INTEGER); INSERT INTO ai_code_hashes VALUES ('h1','composer','C:/Users/Jaydon/Token monitor/a.cs','req1','conv1','grok-4.7',1797000000000,1797000000000);";
            cmd.ExecuteNonQuery();
        }

        var now = new DateTimeOffset(2026, 12, 18, 4, 0, 0, TimeSpan.Zero);
        var cache = new IncrementalCacheStore(dir);
        cache.Put(CursorAccountUsage.CacheKey, now.AddHours(-2).UtcTicks, 1, new[]
        {
            new CachedFileBucket(now.AddHours(-3).ToUnixTimeSeconds(), AiTool.Cursor, ModelFamily.Grok, "grok-4.7", "Grok 4.7", "Cursor IDE", 8, 0, 2, 1, null, 0.1m, DataProvenance.Hybrid)
            {
                SourceId = "cursor-api:prev"
            }
        });
        cache.Save();

        var handler = new ScriptedHandler();
        handler.Enqueue(Text(HttpStatusCode.Unauthorized, "{\"details\":[{\"debug\":{\"error\":\"ERROR_NOT_LOGGED_IN\"}}]}"));
        var material = Auth();
        try
        {
            var collector = new CursorCollector(new SettingsStore(dir), dbPath, handler, () => now, _ => new StoredAuthRead(material, null));
            var result = await collector.CollectAsync(AppSettings.Default, cache, CancellationToken.None);
            Assert.Contains(result.Records, r => r.SourceId == "cursor-api:prev");
            Assert.Contains(result.Records, r => r.Tool == AiTool.Cursor && r.TotalTokens == 0);
            Assert.Contains(result.Warnings, w => w.Contains("ERROR_NOT_LOGGED_IN", StringComparison.Ordinal));
            Assert.DoesNotContain(handler.Requests, r => r.Contains("refresh", StringComparison.OrdinalIgnoreCase));
            string cacheText = File.ReadAllText(Path.Combine(dir, "cloud-cache.json"));
            string warnings = string.Join("\n", result.Warnings);
            Assert.DoesNotContain("sentinel-access-token", warnings, StringComparison.Ordinal);
            Assert.DoesNotContain("sentinel-access-token", cacheText, StringComparison.Ordinal);
            Assert.DoesNotContain(material.PrivateKeyD, cacheText, StringComparison.Ordinal);
            Assert.DoesNotContain(material.PrivateKeyD, warnings, StringComparison.Ordinal);
        }
        finally
        {
            SqliteConnection.ClearAllPools();
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public async Task NonceChallenge_RetriesOnce()
    {
        string dir = Path.Combine(Path.GetTempPath(), "cur-nonce-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        var handler = new ScriptedHandler();
        var denied = Text(HttpStatusCode.Unauthorized, "{\"details\":[{\"debug\":{\"error\":\"ERROR_NOT_LOGGED_IN\"}}]}");
        denied.Headers.TryAddWithoutValidation("DPoP-Nonce", "nonce-1");
        handler.Enqueue(denied);
        handler.Enqueue(Ok(Events(OneEvent("evt-nonce"))));
        var now = new DateTimeOffset(2026, 12, 18, 5, 0, 0, TimeSpan.Zero);
        try
        {
            var collector = new CursorCollector(
                new SettingsStore(dir),
                Path.Combine(dir, "missing.db"),
                handler,
                () => now,
                _ => new StoredAuthRead(Auth(), null));
            var result = await collector.CollectAsync(AppSettings.Default, new IncrementalCacheStore(dir), CancellationToken.None);
            Assert.Equal(2, handler.Requests.Count);
            Assert.Contains(result.Records, r => r.SourceId == "cursor-api:evt-nonce");
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public async Task CursorAccountPull_ContinuesPagingWhenZeroTokenEventsReduceParsedCount()
    {
        var handler = new ScriptedHandler();
        var page1Items = new List<string>(CursorAccountUsage.PageSize);
        for (int i = 0; i < CursorAccountUsage.PageSize - 1; i++)
            page1Items.Add(OneEvent("p1-" + i));
        // One zero-token event so parsed count is PageSize - 1, while raw count is PageSize
        page1Items.Add("{\"timestamp\":\"1766000000000\",\"model\":\"grok-4.7\",\"usageEventId\":\"p1-empty\",\"tokenUsage\":{}}");
        string page1Json = "{\"totalUsageEventsCount\":" + (CursorAccountUsage.PageSize + 2) + ",\"usageEventsDisplay\":[" + string.Join(",", page1Items) + "]}";
        string page2Json = "{\"totalUsageEventsCount\":" + (CursorAccountUsage.PageSize + 2) + ",\"usageEventsDisplay\":[" + OneEvent("p2-0") + "," + OneEvent("p2-1") + "]}";
        handler.Enqueue(Ok(page1Json));
        handler.Enqueue(Ok(page2Json));

        var pull = await new CursorAccountUsage(new HttpClient(handler, disposeHandler: false))
            .PullAsync(Auth(), DateTimeOffset.UnixEpoch, new DateTimeOffset(2026, 12, 18, 12, 0, 0, TimeSpan.Zero), CancellationToken.None);

        Assert.True(pull.Ok);
        Assert.Equal(2, handler.Requests.Count);
        Assert.Equal(CursorAccountUsage.PageSize + 1, pull.Records.Count);
        Assert.Contains(pull.Records, r => r.SourceId == "cursor-api:p2-1");
    }

    private static string Events(string body) => "{\"usageEventsDisplay\":[" + body + "]}";

    private static string OneEvent(string id) =>
        "{\"timestamp\":\"1766000000000\",\"model\":\"grok-4.7\",\"usageEventId\":\"" + id + "\",\"chargedCents\":0,\"tokenUsage\":{\"inputTokens\":10,\"outputTokens\":5,\"cacheWriteTokens\":2,\"cacheReadTokens\":1}}";

    private static CursorAuthMaterial Auth()
    {
        using var ec = ECDsa.Create(ECCurve.NamedCurves.nistP256);
        var parameters = ec.ExportParameters(true);
        return new CursorAuthMaterial(
            "sentinel-access-token",
            Base64Url(parameters.D!),
            Base64Url(parameters.Q.X!),
            Base64Url(parameters.Q.Y!),
            "https://api2.cursor.sh");
    }

    private static HttpResponseMessage Ok(string json) => Text(HttpStatusCode.OK, json);

    private static HttpResponseMessage Text(HttpStatusCode status, string json)
    {
        return new HttpResponseMessage(status)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json")
        };
    }

    private static string Base64Url(byte[] data)
        => Convert.ToBase64String(data).TrimEnd('=').Replace('+', '-').Replace('/', '_');

    private sealed class ScriptedHandler : HttpMessageHandler
    {
        private readonly Queue<HttpResponseMessage> _responses = new();
        public List<string> Requests { get; } = new();

        public void Enqueue(HttpResponseMessage response) => _responses.Enqueue(response);

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Requests.Add(request.RequestUri?.AbsoluteUri ?? string.Empty);
            if (_responses.Count == 0)
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.InternalServerError));
            return Task.FromResult(_responses.Dequeue());
        }
    }
}

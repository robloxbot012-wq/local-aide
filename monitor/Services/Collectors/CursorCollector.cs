using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Security.Cryptography;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services.Collectors;

public sealed class CursorCollector : IUsageCollector
{
    private static readonly HttpClient SharedHttp = new HttpClient(new HttpClientHandler { AllowAutoRedirect = false })
    {
        Timeout = TimeSpan.FromSeconds(30)
    };

    private readonly SettingsStore _settingsStore;
    private readonly string? _dbOverride;
    private readonly HttpClient _http;
    private readonly Func<DateTimeOffset> _now;
    private readonly Func<DateTimeOffset, StoredAuthRead> _auth;

    public CursorCollector(SettingsStore settingsStore, string? dbPathOverride = null)
        : this(settingsStore, dbPathOverride, null, null, null)
    {
    }

    internal CursorCollector(
        SettingsStore settingsStore,
        string? dbPathOverride,
        HttpMessageHandler? handler,
        Func<DateTimeOffset>? clock,
        Func<DateTimeOffset, StoredAuthRead>? authReader)
    {
        _settingsStore = settingsStore;
        _dbOverride = dbPathOverride;
        _http = handler == null ? SharedHttp : new HttpClient(handler, disposeHandler: false) { Timeout = TimeSpan.FromSeconds(30) };
        _now = clock ?? (() => DateTimeOffset.UtcNow);
        _auth = authReader ?? CursorAccountUsage.ReadStoredAuth;
    }

    public string Name => "Cursor";

    public async Task<CollectResult> CollectAsync(AppSettings settings, IncrementalCacheStore cache, CancellationToken ct)
    {
        var records = new List<UsageRecord>();
        var warnings = new List<string>();

        var csvRows = _settingsStore.LoadImportedCursorRecords();
        records.AddRange(csvRows);

        if (string.IsNullOrWhiteSpace(_dbOverride))
            TryCollectAutoDetectedCsvs(records, cache, warnings, ct);

        string dbPath = !string.IsNullOrWhiteSpace(_dbOverride) ? _dbOverride
            : !string.IsNullOrWhiteSpace(settings.CursorTrackingDbPath) ? settings.CursorTrackingDbPath
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cursor", "ai-tracking", "ai-code-tracking.db");

        if (File.Exists(dbPath))
        {
            try
            {
                var (ticks, len) = SafeSqliteReader.GetSignatureWithWal(dbPath);
                if (cache.TryGetFresh(dbPath, ticks, len, out var cached))
                    records.AddRange(IncrementalCacheStore.MaterializeRecords(cached, "cur-c"));
                else
                {
                    var buckets = ParseCursorTrackingDb(dbPath, ct);
                    cache.Put(dbPath, ticks, len, buckets);
                    records.AddRange(IncrementalCacheStore.MaterializeRecords(buckets, "cur"));
                }
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception ex)
            {
                warnings.Add($"Cursor tracking DB scan error: {ex.Message}");
            }
        }

        await CollectAccountAsync(records, warnings, cache, ct);
        return new CollectResult(records, warnings);
    }

    private async Task CollectAccountAsync(
        List<UsageRecord> records,
        List<string> warnings,
        IncrementalCacheStore cache,
        CancellationToken ct)
    {
        DateTimeOffset now = _now();
        if (cache.TryGetWithin(CursorAccountUsage.CacheKey, CursorAccountUsage.MinimumInterval, now, out var fresh))
        {
            records.AddRange(IncrementalCacheStore.MaterializeRecords(fresh, "cur-api"));
            return;
        }

        cache.TryGetAny(CursorAccountUsage.CacheKey, out var previous);
        bool incremental = previous.Count > 0;
        cache.MarkAttempt(CursorAccountUsage.CacheKey, now);
        cache.Save();

        try
        {
            StoredAuthRead auth = _auth(now);
            if (auth.Material == null)
            {
                if (!string.IsNullOrWhiteSpace(auth.Warning)) warnings.Add(auth.Warning);
                records.AddRange(IncrementalCacheStore.MaterializeRecords(previous, "cur-api"));
                return;
            }

            var start = incremental ? now - CursorAccountUsage.RecentWindow : DateTimeOffset.UnixEpoch;
            var pull = await new CursorAccountUsage(_http).PullAsync(auth.Material, start, now, ct);
            if (!string.IsNullOrWhiteSpace(pull.Warning)) warnings.Add(pull.Warning);
            if (!pull.Ok)
            {
                records.AddRange(IncrementalCacheStore.MaterializeRecords(previous, "cur-api"));
                return;
            }

            long windowStart = start.ToUnixTimeSeconds();
            var merged = MergeAccountBuckets(previous, pull.Records, incremental, windowStart);
            cache.Put(CursorAccountUsage.CacheKey, now.UtcTicks, merged.Count, merged);
            records.AddRange(IncrementalCacheStore.MaterializeRecords(merged, "cur-api"));
        }
        catch (OperationCanceledException) { throw; }
        catch (CryptographicException)
        {
            warnings.Add("Cursor account: DPoP key unreadable.");
            records.AddRange(IncrementalCacheStore.MaterializeRecords(previous, "cur-api"));
        }
        catch
        {
            warnings.Add("Cursor account: usage request failed (network).");
            records.AddRange(IncrementalCacheStore.MaterializeRecords(previous, "cur-api"));
        }
    }

    private static List<CachedFileBucket> MergeAccountBuckets(
        IReadOnlyList<CachedFileBucket> previous,
        IReadOnlyList<UsageRecord> fresh,
        bool incremental,
        long windowStartSec)
    {
        var map = new Dictionary<string, CachedFileBucket>(StringComparer.Ordinal);
        if (incremental)
        {
            foreach (var bucket in previous)
            {
                if (bucket.HourBucketUnixSec >= windowStartSec) continue;
                string id = string.IsNullOrEmpty(bucket.SourceId)
                    ? "cursor-api:legacy:" + bucket.HourBucketUnixSec.ToString() + ":" + bucket.RawModelId
                    : bucket.SourceId;
                map[id] = bucket;
            }
        }

        foreach (var record in fresh)
        {
            map[record.SourceId] = new CachedFileBucket(
                HourBucketUnixSec: record.TimestampUtc.ToUnixTimeSeconds(),
                Tool: record.Tool,
                Family: record.Family,
                RawModelId: record.RawModelId,
                CanonicalModelName: record.CanonicalModelName,
                ProjectName: record.ProjectName,
                UncachedInputTokens: record.UncachedInputTokens,
                CacheReadTokens: record.CacheReadTokens,
                OutputTokens: record.OutputTokens,
                RequestCount: record.RequestCount,
                ExactCostUsd: record.ExactCostUsd,
                EstimatedCostUsd: record.EstimatedCostUsd,
                Provenance: record.Provenance)
            {
                SourceId = record.SourceId
            };
        }

        return new List<CachedFileBucket>(map.Values);
    }

    public static IReadOnlyList<CachedFileBucket> ParseCursorTrackingDb(string dbPath, CancellationToken ct)
    {
        var clusters = SafeSqliteReader.ReadWithSnapshot(dbPath, conn =>
        {
            var list = new List<(long TsMs, string Model, string FileName, int HashCount)>();
            using var cmd = conn.CreateCommand();
            cmd.CommandText = @"
                SELECT MIN(COALESCE(NULLIF(timestamp, 0), createdAt)) AS ts_ms,
                       MAX(COALESCE(model, '')) AS model,
                       MAX(COALESCE(fileName, '')) AS file_name,
                       COUNT(*) AS cnt
                FROM ai_code_hashes
                GROUP BY COALESCE(NULLIF(requestId, ''), COALESCE(conversationId, '') || ':' || CAST(COALESCE(NULLIF(timestamp, 0), createdAt) / 120000 AS TEXT))
                HAVING ts_ms > 0;";
            using var rdr = cmd.ExecuteReader();
            while (rdr.Read())
            {
                ct.ThrowIfCancellationRequested();
                long tsMs = rdr.IsDBNull(0) ? 0L : rdr.GetInt64(0);
                string model = rdr.IsDBNull(1) ? "" : rdr.GetString(1);
                string file = rdr.IsDBNull(2) ? "" : rdr.GetString(2);
                int cnt = rdr.IsDBNull(3) ? 1 : rdr.GetInt32(3);
                if (tsMs > 0)
                    list.Add((tsMs, model, file, cnt));
            }
            return list;
        });

        if (clusters == null || clusters.Count == 0)
            return Array.Empty<CachedFileBucket>();

        var accMap = new Dictionary<(long Hour, string Model, string Project), int>();
        foreach (var c in clusters)
        {
            var ts = DateTimeOffset.FromUnixTimeMilliseconds(c.TsMs);
            long hour = IncrementalCacheStore.ToHourBucketUnixSec(ts);
            string rawModel = string.IsNullOrWhiteSpace(c.Model) ? "cursor-composer" : c.Model;
            string project = ExtractProjectFromFilePath(c.FileName);

            var key = (hour, rawModel, project);
            accMap[key] = accMap.TryGetValue(key, out int prev) ? prev + 1 : 1;
        }

        // 100% real data only: Cursor's local DB records real composer ops & models, NOT token counts.
        // Tokens remain 0 until exact Cursor Usage CSV is imported in Settings.
        var result = new List<CachedFileBucket>(accMap.Count);
        foreach (var (key, reqCount) in accMap)
        {
            var (family, canonical) = ModelNormalizer.Normalize(key.Model, AiTool.Cursor);
            result.Add(new CachedFileBucket(
                HourBucketUnixSec: key.Hour,
                Tool: AiTool.Cursor,
                Family: family,
                RawModelId: key.Model,
                CanonicalModelName: canonical,
                ProjectName: key.Project,
                UncachedInputTokens: 0,
                CacheReadTokens: 0,
                OutputTokens: 0,
                RequestCount: reqCount,
                ExactCostUsd: null,
                EstimatedCostUsd: 0m,
                Provenance: DataProvenance.Exact));
        }

        return result;
    }

    public static string ExtractProjectFromFilePath(string? filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath)) return "Cursor Workspace";
        string norm = filePath.Replace('/', '\\').Trim();
        const string usersPrefix = @"\Users\";
        int idx = norm.IndexOf(usersPrefix, StringComparison.OrdinalIgnoreCase);
        if (idx >= 0)
        {
            string rest = norm[(idx + usersPrefix.Length)..];
            var parts = rest.Split('\\', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length >= 2)
            {
                if (parts[1].Equals("workspace", StringComparison.OrdinalIgnoreCase) && parts.Length >= 3)
                    return parts[2];
                return parts[1];
            }
        }
        return "Cursor Workspace";
    }

    private static void TryCollectAutoDetectedCsvs(
        List<UsageRecord> records,
        IncrementalCacheStore cache,
        List<string> warnings,
        CancellationToken ct)
    {
        try
        {
            string downloads = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Downloads");
            if (!Directory.Exists(downloads)) return;

            var candidates = Directory.EnumerateFiles(downloads, "*.csv", SearchOption.TopDirectoryOnly)
                .Where(p =>
                {
                    string name = Path.GetFileName(p);
                    return name.StartsWith("usage-events", StringComparison.OrdinalIgnoreCase)
                        || (name.Contains("cursor", StringComparison.OrdinalIgnoreCase) && name.Contains("usage", StringComparison.OrdinalIgnoreCase));
                })
                .OrderByDescending(File.GetLastWriteTimeUtc)
                .Take(3)
                .ToList();

            foreach (string csvPath in candidates)
            {
                ct.ThrowIfCancellationRequested();
                var fi = new FileInfo(csvPath);
                if (!fi.Exists || fi.Length == 0) continue;

                string cacheKey = csvPath + "#cursor-csv";
                if (cache.TryGetFresh(cacheKey, fi.LastWriteTimeUtc.Ticks, fi.Length, out var cached))
                {
                    records.AddRange(IncrementalCacheStore.MaterializeRecords(cached, "cur-dl"));
                    continue;
                }

                var parsed = CursorCsvParser.ParseCsv(File.ReadAllText(csvPath));
                if (parsed.Count == 0) continue;

                var buckets = parsed.Select(r => new CachedFileBucket(
                    HourBucketUnixSec: IncrementalCacheStore.ToHourBucketUnixSec(r.TimestampUtc),
                    Tool: AiTool.Cursor,
                    Family: r.Family,
                    RawModelId: r.RawModelId,
                    CanonicalModelName: r.CanonicalModelName,
                    ProjectName: r.ProjectName,
                    UncachedInputTokens: r.UncachedInputTokens,
                    CacheReadTokens: r.CacheReadTokens,
                    OutputTokens: r.OutputTokens,
                    RequestCount: r.RequestCount,
                    ExactCostUsd: r.ExactCostUsd,
                    EstimatedCostUsd: r.EstimatedCostUsd,
                    Provenance: DataProvenance.Exact)).ToList();

                cache.Put(cacheKey, fi.LastWriteTimeUtc.Ticks, fi.Length, buckets);
                records.AddRange(parsed);
            }
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception ex)
        {
            warnings.Add($"Cursor Downloads CSV scan error: {ex.Message}");
        }
    }
}

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

public static class CursorUsageEventParser
{
    public const string SourcePrefix = "cursor-api:";

    public static bool TryParse(string json, out IReadOnlyList<UsageRecord> records)
        => TryParse(json, out records, out _);

    public static bool TryParse(string json, out IReadOnlyList<UsageRecord> records, out int rawEventCount)
    {
        records = Array.Empty<UsageRecord>();
        rawEventCount = 0;
        if (string.IsNullOrWhiteSpace(json)) return false;

        try
        {
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return false;
            if (!doc.RootElement.TryGetProperty("usageEventsDisplay", out var events)
                || events.ValueKind != JsonValueKind.Array)
                return false;

            rawEventCount = events.GetArrayLength();
            var list = new List<UsageRecord>();
            foreach (var ev in events.EnumerateArray())
            {
                if (ev.ValueKind != JsonValueKind.Object) continue;
                if (TryMapEvent(ev, out var record))
                    list.Add(record);
            }

            records = list;
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static bool TryMapEvent(JsonElement ev, out UsageRecord record)
    {
        record = null!;
        if (!TryReadTimestamp(ev, out var timestamp)) return false;

        long input = ReadLong(ev, "tokenUsage", "inputTokens");
        long cacheWrite = ReadLong(ev, "tokenUsage", "cacheWriteTokens");
        long cacheRead = ReadLong(ev, "tokenUsage", "cacheReadTokens");
        long output = ReadLong(ev, "tokenUsage", "outputTokens");
        long uncached = ClampNonNegative(input) + ClampNonNegative(cacheWrite);
        cacheRead = ClampNonNegative(cacheRead);
        output = ClampNonNegative(output);
        if (uncached == 0 && cacheRead == 0 && output == 0) return false;

        string rawModel = ReadString(ev, "model");
        var (family, canonical) = ModelNormalizer.Normalize(rawModel, AiTool.Cursor);
        decimal? exactCents = FirstPositive(ReadDecimal(ev, "chargedCents"), ReadDecimal(TokenUsage(ev), "totalCents"));
        decimal? exactUsd = exactCents.HasValue ? exactCents.Value / 100m : null;
        decimal estimated = PricingTable.EstimateCostUsd(rawModel, family, uncached, cacheRead, output);
        string eventId = FirstNonEmpty(
            ReadString(ev, "usageEventId"),
            ReadString(ev, "id"),
            ReadString(ev, "requestId"));
        string sourceId = eventId.Length > 0
            ? SourcePrefix + eventId
            : SourcePrefix
                + timestamp.ToUnixTimeMilliseconds().ToString(CultureInfo.InvariantCulture) + ":"
                + rawModel + ":"
                + uncached.ToString(CultureInfo.InvariantCulture) + ":"
                + cacheRead.ToString(CultureInfo.InvariantCulture) + ":"
                + output.ToString(CultureInfo.InvariantCulture);

        record = new UsageRecord(
            TimestampUtc: timestamp,
            Tool: AiTool.Cursor,
            Family: family,
            RawModelId: rawModel,
            CanonicalModelName: canonical,
            ProjectName: "Cursor IDE",
            UncachedInputTokens: uncached,
            CacheReadTokens: cacheRead,
            OutputTokens: output,
            RequestCount: 1,
            ExactCostUsd: exactUsd,
            EstimatedCostUsd: estimated,
            Provenance: exactUsd.HasValue ? DataProvenance.Exact : DataProvenance.Hybrid,
            SourceId: sourceId);
        return true;
    }

    private static bool TryReadTimestamp(JsonElement ev, out DateTimeOffset timestamp)
    {
        timestamp = default;
        if (!ev.TryGetProperty("timestamp", out var el)) return false;
        long raw;
        if (el.ValueKind == JsonValueKind.Number)
        {
            if (!el.TryGetInt64(out raw)) return false;
        }
        else if (el.ValueKind == JsonValueKind.String)
        {
            if (!long.TryParse(el.GetString(), NumberStyles.Integer, CultureInfo.InvariantCulture, out raw))
                return false;
        }
        else return false;

        if (raw <= 0) return false;
        timestamp = raw >= 10_000_000_000L
            ? DateTimeOffset.FromUnixTimeMilliseconds(raw)
            : DateTimeOffset.FromUnixTimeSeconds(raw);
        return true;
    }

    private static JsonElement TokenUsage(JsonElement ev)
    {
        if (ev.TryGetProperty("tokenUsage", out var tokenUsage) && tokenUsage.ValueKind == JsonValueKind.Object)
            return tokenUsage;
        return default;
    }

    private static long ReadLong(JsonElement ev, string objectName, string name)
    {
        if (!ev.TryGetProperty(objectName, out var obj) || obj.ValueKind != JsonValueKind.Object)
            return 0;
        return ReadLongValue(obj, name);
    }

    private static long ReadLongValue(JsonElement obj, string name)
    {
        if (!obj.TryGetProperty(name, out var el)) return 0;
        if (el.ValueKind == JsonValueKind.Number && el.TryGetInt64(out long n)) return n;
        if (el.ValueKind == JsonValueKind.String
            && long.TryParse(el.GetString(), NumberStyles.Integer, CultureInfo.InvariantCulture, out long parsed))
            return parsed;
        return 0;
    }

    private static decimal? ReadDecimal(JsonElement obj, string name)
    {
        if (obj.ValueKind != JsonValueKind.Object || !obj.TryGetProperty(name, out var el)) return null;
        if (el.ValueKind == JsonValueKind.Number && el.TryGetDecimal(out decimal n)) return n;
        if (el.ValueKind == JsonValueKind.String
            && decimal.TryParse(el.GetString(), NumberStyles.Number, CultureInfo.InvariantCulture, out decimal parsed))
            return parsed;
        return null;
    }

    private static decimal? FirstPositive(decimal? primary, decimal? fallback)
    {
        if (primary is > 0) return primary;
        if (fallback is > 0) return fallback;
        return null;
    }

    private static string ReadString(JsonElement obj, string name)
    {
        if (!obj.TryGetProperty(name, out var el)) return string.Empty;
        if (el.ValueKind == JsonValueKind.String) return el.GetString() ?? string.Empty;
        if (el.ValueKind == JsonValueKind.Number) return el.GetRawText();
        return string.Empty;
    }

    private static string FirstNonEmpty(params string[] values)
    {
        foreach (var value in values)
        {
            if (!string.IsNullOrWhiteSpace(value)) return value.Trim();
        }
        return string.Empty;
    }

    private static long ClampNonNegative(long value) => value < 0 ? 0 : value;
}

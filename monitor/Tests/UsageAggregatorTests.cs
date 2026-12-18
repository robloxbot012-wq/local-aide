using System;
using System.Collections.Generic;
using System.Linq;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class UsageAggregatorTests
{
    [Fact]
    public void Aggregate_PreventsDoubleCounting_BetweenToolsAndModelFamilies()
    {
        var now = new DateTimeOffset(2026, 12, 16, 12, 0, 0, TimeSpan.Zero);
        var records = new[]
        {
            new UsageRecord(now.AddHours(-1), AiTool.Antigravity, ModelFamily.Gemini, "gemini-4-neon-xhigh", "Gemini 4 Neon (xHigh)", "Token monitor", 1000, 9000, 500, 1, null, 0.01m, DataProvenance.Exact, "ag:1"),
            new UsageRecord(now.AddHours(-2), AiTool.GrokCli, ModelFamily.Grok, "grok-4.7-build", "Grok 4.7 Build", "Token monitor", 2000, 8000, 400, 1, 0.02m, 0.02m, DataProvenance.Exact, "gk:1"),
            new UsageRecord(now.AddHours(-3), AiTool.LocalAide, ModelFamily.QwenLocal, "qwen4-35b-a3b:iq4xs", "Qwen4 35B-A3B (Local)", "Token monitor", 3000, 0, 600, 1, 0m, 0m, DataProvenance.Exact, "la:1"),
        };

        var snap = UsageAggregator.Aggregate(records, AppSettings.Default, now);
        var w = snap.ByWindow[TimeWindow.Today];

        long sumTools = w.ToolSummaries.Sum(t => t.Totals.TotalTokens);
        long grandTotal = w.LocalTotals.TotalTokens + w.CloudTotals.TotalTokens;
        long sumModels = w.TopModels.Sum(m => m.TotalTokens);

        Assert.Equal(24500L, grandTotal);
        Assert.Equal(grandTotal, sumTools);
        Assert.Equal(grandTotal, sumModels);
        Assert.Equal(3600L, w.LocalTotals.TotalTokens);
        Assert.Equal(20900L, w.CloudTotals.TotalTokens);
        Assert.Equal(3600L, w.LocalTotals.MainTokens);
        Assert.Equal(3900L, w.CloudTotals.MainTokens);
        Assert.Equal(w.LocalTotals.MainTokens + w.CloudTotals.MainTokens, w.TopModels.Sum(m => m.MainTokens));
        Assert.Equal("PEAK HOURS (TODAY)", snap.ByWindow[TimeWindow.Today].PeakTitle);
        Assert.Equal(24, snap.ByWindow[TimeWindow.Today].PeakSeries.Count);
        Assert.Equal("PEAK DAY (7D)", snap.ByWindow[TimeWindow.Days7].PeakTitle);
        Assert.Equal(7, snap.ByWindow[TimeWindow.Days7].PeakSeries.Count);
        Assert.Equal("PEAK WEEK (30D)", snap.ByWindow[TimeWindow.Days30].PeakTitle);
        Assert.Equal(5, snap.ByWindow[TimeWindow.Days30].PeakSeries.Count);
        Assert.Equal("PEAK MONTH (ALL-TIME)", snap.ByWindow[TimeWindow.AllTime].PeakTitle);
        Assert.Equal(0.03m, w.CloudTotals.EffectiveCostUsd);
        Assert.True(w.CloudTotals.HasEstimatedCost);
        Assert.All(w.TopModels, m => Assert.InRange(m.SharePct, 0.0, 100.0));
        Assert.All(w.TopTools, t => Assert.InRange(t.SharePct, 0.0, 100.0));
        Assert.All(w.TopProjects, p => Assert.InRange(p.SharePct, 0.0, 100.0));
    }

    [Fact]
    public void CursorCsvOverride_SuppressesHeuristicRecordsInCsvDateRange()
    {
        var day1 = new DateTimeOffset(2026, 12, 14, 10, 0, 0, TimeSpan.Zero);
        var day2 = new DateTimeOffset(2026, 12, 16, 10, 0, 0, TimeSpan.Zero);

        var records = new[]
        {
            new UsageRecord(day1, AiTool.Cursor, ModelFamily.Grok, "grok-4.7", "Grok 4.7", "proj", 5000, 10000, 1000, 1, null, 0.05m, DataProvenance.Estimated, "cur-db:1"),
            new UsageRecord(day1.AddHours(1), AiTool.Cursor, ModelFamily.Claude, "claude-sonnet-4", "Claude Sonnet", "Cursor IDE", 1200, 8000, 300, 1, 0.02m, 0.02m, DataProvenance.Exact, "cursor-csv:1"),
            new UsageRecord(day2, AiTool.Cursor, ModelFamily.Grok, "grok-4.7", "Grok 4.7", "proj", 4000, 5000, 800, 1, null, 0.03m, DataProvenance.Estimated, "cur-db:2")
        };

        var deduped = UsageAggregator.DeduplicateAndSuppressCursorOverrides(records);
        Assert.Equal(2, deduped.Count);
        Assert.DoesNotContain(deduped, r => r.SourceId == "cur-db:1");
        Assert.Contains(deduped, r => r.SourceId == "cursor-csv:1");
        Assert.Contains(deduped, r => r.SourceId == "cur-db:2");

        var snap = UsageAggregator.Aggregate(records, AppSettings.Default, day2.AddHours(2));
        var cursorSummary = snap.ByWindow[TimeWindow.Days7].ToolSummaries.First(t => t.Tool == AiTool.Cursor);
        Assert.Equal(DataProvenance.Hybrid, cursorSummary.Provenance);
    }

    [Fact]
    public void ApiTokenSpan_DropsLocalRowsInsideSpan_AndKeepsRowsOutsideIt()
    {
        var day0 = new DateTimeOffset(2026, 12, 13, 10, 0, 0, TimeSpan.Zero);
        var day1 = new DateTimeOffset(2026, 12, 14, 10, 0, 0, TimeSpan.Zero);
        var day3 = new DateTimeOffset(2026, 12, 16, 10, 0, 0, TimeSpan.Zero);
        var day4 = new DateTimeOffset(2026, 12, 17, 10, 0, 0, TimeSpan.Zero);
        var records = new[]
        {
            new UsageRecord(day1, AiTool.Cursor, ModelFamily.Grok, "grok-4.7", "Grok 4.7", "Cursor IDE", 100, 0, 50, 1, null, 0.01m, DataProvenance.Hybrid, "cursor-api:1"),
            new UsageRecord(day1, AiTool.Cursor, ModelFamily.Grok, "grok-4.7", "Grok 4.7", "proj", 0, 0, 0, 1, null, 0m, DataProvenance.Exact, "cur:local-inside"),
            new UsageRecord(day0, AiTool.Cursor, ModelFamily.Grok, "grok-4.7", "Grok 4.7", "proj", 0, 0, 0, 1, null, 0m, DataProvenance.Exact, "cur:local-before"),
            new UsageRecord(day4, AiTool.Cursor, ModelFamily.Grok, "grok-4.7", "Grok 4.7", "proj", 0, 0, 0, 1, null, 0m, DataProvenance.Exact, "cur:local-after"),
            new UsageRecord(day1.AddHours(1), AiTool.Cursor, ModelFamily.Claude, "claude", "Claude", "Cursor IDE", 10, 0, 10, 1, 0.02m, 0.02m, DataProvenance.Exact, "cursor-csv:covered"),
            new UsageRecord(day3, AiTool.Cursor, ModelFamily.Claude, "claude", "Claude", "Cursor IDE", 10, 0, 10, 1, 0.02m, 0.02m, DataProvenance.Exact, "cursor-csv:gap")
        };

        var deduped = UsageAggregator.DeduplicateAndSuppressCursorOverrides(records);
        Assert.Contains(deduped, r => r.SourceId == "cursor-api:1");
        Assert.DoesNotContain(deduped, r => r.SourceId == "cur:local-inside");
        Assert.Contains(deduped, r => r.SourceId == "cur:local-before");
        Assert.Contains(deduped, r => r.SourceId == "cur:local-after");
        Assert.DoesNotContain(deduped, r => r.SourceId == "cursor-csv:covered");
        Assert.Contains(deduped, r => r.SourceId == "cursor-csv:gap");
    }

    [Fact]
    public void HybridCursorRows_MarkDollarsEstimated()
    {
        var now = new DateTimeOffset(2026, 12, 16, 12, 0, 0, TimeSpan.Zero);
        var records = new[]
        {
            new UsageRecord(now, AiTool.Cursor, ModelFamily.Grok, "grok-4.7", "Grok 4.7", "Cursor IDE", 1000, 0, 100, 1, null, 0.02m, DataProvenance.Hybrid, "cursor-api:est")
        };
        var snap = UsageAggregator.Aggregate(records, AppSettings.Default, now);
        var cursor = snap.ByWindow[TimeWindow.AllTime].ToolSummaries.First(t => t.Tool == AiTool.Cursor);
        Assert.Equal(DataProvenance.Hybrid, cursor.Provenance);
        Assert.Contains("estimated", cursor.ProvenanceNote, StringComparison.OrdinalIgnoreCase);
        Assert.True(cursor.Totals.HasEstimatedCost);
    }

    [Fact]
    public void StreaksAndPeakHours_ComputeCorrectly()
    {
        var today = new DateOnly(2026, 12, 16);
        var dates = new[]
        {
            today.AddDays(-10), today.AddDays(-9), today.AddDays(-8), today.AddDays(-7),
            today.AddDays(-2), today.AddDays(-1), today
        };
        var (current, longest) = UsageAggregator.ComputeStreaks(dates, today);
        Assert.Equal(3, current);
        Assert.Equal(4, longest);
    }
}

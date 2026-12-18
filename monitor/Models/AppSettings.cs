using System;

namespace LocalAideMonitor.Models;

public sealed record AppSettings
{
    public string AntigravityBrainPath { get; init; } = "";
    public string AntigravitySummariesDbPath { get; init; } = "";
    public string CursorTrackingDbPath { get; init; } = "";
    public string GeminiCliPath { get; init; } = "";

    public int CloudRefreshIntervalSeconds { get; init; } = 60;
    public int GitHubRefreshIntervalSeconds { get; init; } = 600;

    public decimal LocalSavingsInputRatePer1M { get; init; } = 1.25m;
    public decimal LocalSavingsOutputRatePer1M { get; init; } = 5.00m;

    public string LastCursorCsvFileName { get; init; } = "";
    public DateTimeOffset? LastCursorCsvImportedUtc { get; init; }
    public int ImportedCursorRowCount { get; init; }

    public static AppSettings Default { get; } = new();
}

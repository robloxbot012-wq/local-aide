using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using LocalAideMonitor.Controls;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Views;

public partial class CloudView : UserControl
{
    public static readonly string[] ProviderFilterLabels = { "All Cloud", "Antigravity", "Gemini Family", "Cursor" };

    private enum CloudFilter { All, Antigravity, Gemini, Cursor }

    private readonly ProvenanceBadge _overallBadge = new();
    private CloudDashboardSnapshot _lastSnap = CloudDashboardSnapshot.Empty;
    private TimeWindow _lastWindow = TimeWindow.Days7;
    private CloudFilter _filter = CloudFilter.All;
    private bool _showProjectsInsteadOfTools;

    public event Action? ImportCursorCsvRequested;

    public CloudView()
    {
        InitializeComponent();
        OverallProvenanceSlot.Content = _overallBadge;

        ProviderFilterSegmented.SetItems(ProviderFilterLabels);
        ProviderFilterSegmented.SelectionChanged += idx =>
        {
            _filter = (CloudFilter)idx;
            Render(_lastSnap, _lastWindow);
        };

        RightListToggle.SetItems("Tools", "Projects");
        RightListToggle.SelectionChanged += idx =>
        {
            _showProjectsInsteadOfTools = idx == 1;
            Render(_lastSnap, _lastWindow);
        };
    }

    private void ImportCsvButton_Click(object sender, RoutedEventArgs e) => ImportCursorCsvRequested?.Invoke();

    private void OpenCursorUsageButton_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo
            {
                FileName = "https://cursor.com/dashboard?tab=usage",
                UseShellExecute = true
            });
        }
        catch
        {
        }
    }

    public void Render(CloudDashboardSnapshot snap, TimeWindow window)
    {
        _lastSnap = snap;
        _lastWindow = window;
        var agg = snap.ByWindow[window];

        var cloudTools = agg.ToolSummaries.Where(t => t.Tool != AiTool.LocalAide).ToList();
        var filteredModels = FilterModels(agg.TopModels, _filter).ToList();

        long inTok = filteredModels.Sum(m => m.InputTokens);
        long cacheTok = filteredModels.Sum(m => m.CacheReadTokens);
        long outTok = filteredModels.Sum(m => m.OutputTokens);
        long mainTok = inTok + outTok;
        int reqs = filteredModels.Sum(m => m.RequestCount);
        decimal cost = filteredModels.Sum(m => m.EffectiveCostUsd);

        FilterCaptionText.Text = _filter switch
        {
            CloudFilter.Gemini => "Showing all Gemini-family models (primarily run inside Antigravity) — totals never double-counted.",
            CloudFilter.Cursor => "Showing Cursor account usage. CSV import fills dates the account pull does not cover.",
            CloudFilter.Antigravity => "Showing exact token counts streamed from Antigravity transcript logs.",
            _ => "Combining Antigravity, Gemini, and Cursor."
        };

        KpiCloudTotal.Text = Formatters.FormatCount(mainTok);
        KpiCloudReqs.Text = $"{reqs:N0} request{(reqs == 1 ? "" : "s")} (In + Out)";
        KpiInOut.Text = $"{Formatters.FormatCount(inTok)} / {Formatters.FormatCount(outTok)}";
        double outRatio = (inTok + outTok) > 0 ? Math.Clamp(outTok * 100.0 / (inTok + outTok), 0.0, 100.0) : 0.0;
        KpiOutRatio.Text = $"{outRatio.ToString("0.0", CultureInfo.InvariantCulture)}% output share";
        KpiCacheRead.Text = Formatters.FormatCount(cacheTok);
        long totalIn = inTok + cacheTok;
        double cacheHit = totalIn > 0 ? Math.Clamp(cacheTok * 100.0 / totalIn, 0.0, 100.0) : 0.0;
        KpiCacheHitShare.Text = totalIn > 0 ? $"{cacheHit.ToString("0.0", CultureInfo.InvariantCulture)}% of total input cached" : "0.0% cached";

        var prov = filteredModels.Count == 0
            ? DataProvenance.Unavailable
            : (filteredModels.All(m => m.Provenance == DataProvenance.Exact) ? DataProvenance.Exact
                : filteredModels.All(m => m.Provenance == DataProvenance.Estimated) ? DataProvenance.Estimated
                : DataProvenance.Hybrid);

        bool hasApiRateCost = cloudTools.Any(t => t.Totals.HasEstimatedCost && filteredModels.Any(m => m.PrimaryTool == t.Tool));
        KpiCloudCost.Text = Formatters.FormatCost(cost, hasApiRateCost);
        _overallBadge.SetProvenance(prov);

        RenderProviderCards(cloudTools);
        DailyCloudChart.SetDailyTokenSeries(
            "DAILY MAIN TOKENS (CLOUD VS. LOCAL)",
            agg.DailySeries,
            $"{agg.DailySeries.Count}d trend · hover bars for cache & details");

        RenderModelLeaderboard(filteredModels, Math.Max(1L, mainTok));
        RenderRightLeaderboard(agg);

        // Bottom Cloud Efficiency Strip
        KpiCloudAvgTok.Text = reqs > 0 ? Formatters.FormatCount(mainTok / reqs) : "0";
        decimal costPer1M = mainTok > 0 ? (cost / (mainTok / 1_000_000m)) : 0m;
        KpiCloudCostPer1M.Text = Formatters.FormatCost(costPer1M, hasApiRateCost);
        var topM = filteredModels.FirstOrDefault();
        KpiTopCloudModel.Text = topM?.DisplayName ?? "—";
        KpiTopCloudModelSub.Text = topM != null
            ? (topM.MainTokens > 0 ? $"{Formatters.FormatCount(topM.MainTokens)} main · {topM.RequestCount:N0} req" : $"{topM.RequestCount:N0} ops")
            : "No cloud usage in window";
        int cloudProjects = agg.TopProjects.Count(p => p.PrimaryTool != AiTool.LocalAide);
        KpiCloudProjects.Text = cloudProjects.ToString("N0");
    }

    private static IEnumerable<LeaderboardEntry> FilterModels(IReadOnlyList<LeaderboardEntry> models, CloudFilter filter)
    {
        var cloudOnly = models.Where(m => m.Family != ModelFamily.QwenLocal && m.PrimaryTool != AiTool.LocalAide);
        return filter switch
        {
            CloudFilter.Antigravity => cloudOnly.Where(m => m.PrimaryTool == AiTool.Antigravity),
            CloudFilter.Gemini => cloudOnly.Where(m => m.Family == ModelFamily.Gemini),
            CloudFilter.Cursor => cloudOnly.Where(m => m.PrimaryTool == AiTool.Cursor),
            _ => cloudOnly
        };
    }

    private void RenderProviderCards(List<ProviderSummary> cloudTools)
    {
        ProviderCardsGrid.Children.Clear();
        var targets = new[] { AiTool.Antigravity, AiTool.Cursor };
        for (int i = 0; i < targets.Length; i++)
        {
            var tool = targets[i];
            var summary = cloudTools.FirstOrDefault(t => t.Tool == tool);
            var card = new Border
            {
                Style = (Style)FindResource("AppleCardStyle"),
                Padding = new Thickness(14, 12, 14, 12),
                Margin = i == 0 ? new Thickness(0, 0, 6, 0) : new Thickness(6, 0, 0, 0)
            };
            var sp = new StackPanel();
            var top = new DockPanel();
            var badge = new ProvenanceBadge();
            badge.SetProvenance(summary?.Provenance ?? DataProvenance.Unavailable, summary?.ProvenanceNote);
            DockPanel.SetDock(badge, Dock.Right);
            top.Children.Add(badge);
            top.Children.Add(new TextBlock
            {
                Text = ModelNormalizer.ToolDisplayName(tool),
                Style = (Style)FindResource("TypeTitle2"),
                VerticalAlignment = VerticalAlignment.Center
            });
            sp.Children.Add(top);

            long tok = summary?.Totals.MainTokens ?? 0;
            int reqCount = summary?.Totals.RequestCount ?? 0;
            decimal cost = summary?.Totals.EffectiveCostUsd ?? 0m;
            string kpiLine = tok == 0 && reqCount > 0
                ? $"{reqCount:N0} ops  ·  CSV for tokens"
                : $"{Formatters.FormatCount(tok)} main  ·  {Formatters.FormatCost(cost, summary?.Totals.HasEstimatedCost == true)}";
            sp.Children.Add(new TextBlock
            {
                Text = kpiLine,
                Style = (Style)FindResource("TypeKpiValue"),
                Margin = new Thickness(0, 6, 0, 2)
            });
            sp.Children.Add(new TextBlock
            {
                Text = summary?.ProvenanceNote ?? "No data detected",
                Style = (Style)FindResource("TypeCallout"),
                TextTrimming = TextTrimming.CharacterEllipsis
            });
            card.Child = sp;
            ProviderCardsGrid.Children.Add(card);
        }
    }

    private void RenderModelLeaderboard(List<LeaderboardEntry> models, long totalWindowTokens)
    {
        ModelsLeaderboardPanel.Children.Clear();
        if (models.Count == 0)
        {
            ModelsLeaderboardPanel.Children.Add(new TextBlock
            {
                Text = "No cloud model usage matches this filter in the selected window.",
                Style = (Style)FindResource("TypeCallout")
            });
            return;
        }

        foreach (var m in models.Take(10))
        {
            var row = new Grid { Margin = new Thickness(0, 0, 0, 9) };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(95) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(72) });

            var left = new StackPanel();
            left.Children.Add(new TextBlock { Text = m.DisplayName, Style = (Style)FindResource("TypeBody"), FontWeight = FontWeights.SemiBold });
            left.Children.Add(new TextBlock
            {
                Text = $"{m.Subtitle} · {m.RequestCount:N0} req · In {Formatters.FormatCount(m.InputTokens)} / Out {Formatters.FormatCount(m.OutputTokens)}",
                Style = (Style)FindResource("TypeCaption")
            });
            Grid.SetColumn(left, 0);

            var badge = new ProvenanceBadge();
            badge.SetProvenance(m.Provenance);
            badge.Margin = new Thickness(6, 0, 8, 0);
            Grid.SetColumn(badge, 1);

            double pct = totalWindowTokens > 0 ? Math.Clamp(m.MainTokens * 100.0 / totalWindowTokens, 0.0, 100.0) : 0.0;
            var tokTb = new TextBlock
            {
                Text = m.MainTokens > 0
                    ? $"{Formatters.FormatCount(m.MainTokens)} ({pct.ToString("0.0", CultureInfo.InvariantCulture)}%)"
                    : $"{m.RequestCount:N0} ops",
                Style = (Style)FindResource("TypeBody"),
                FontWeight = FontWeights.SemiBold,
                HorizontalAlignment = HorizontalAlignment.Right,
                VerticalAlignment = VerticalAlignment.Center
            };
            Grid.SetColumn(tokTb, 2);

            var costTb = new TextBlock
            {
                Text = m.EffectiveCostUsd > 0m ? Formatters.FormatCost(m.EffectiveCostUsd, m.PrimaryTool == AiTool.Antigravity) : "—",
                Style = (Style)FindResource("TypeCallout"),
                HorizontalAlignment = HorizontalAlignment.Right,
                VerticalAlignment = VerticalAlignment.Center
            };
            Grid.SetColumn(costTb, 3);

            row.Children.Add(left);
            row.Children.Add(badge);
            row.Children.Add(tokTb);
            row.Children.Add(costTb);
            ModelsLeaderboardPanel.Children.Add(row);
        }
    }

    private void RenderRightLeaderboard(WindowAggregate agg)
    {
        RightLeaderboardPanel.Children.Clear();
        var items = (_showProjectsInsteadOfTools ? agg.TopProjects : agg.TopTools)
            .Where(e => e.PrimaryTool != AiTool.LocalAide || _showProjectsInsteadOfTools)
            .Take(8)
            .ToList();

        if (items.Count == 0)
        {
            RightLeaderboardPanel.Children.Add(new TextBlock { Text = "No entries in this window.", Style = (Style)FindResource("TypeCallout") });
            return;
        }

        long maxTok = Math.Max(1L, items.Max(x => x.MainTokens));
        foreach (var item in items)
        {
            var sp = new StackPanel { Margin = new Thickness(0, 0, 0, 9) };
            var dp = new DockPanel();
            var right = new TextBlock
            {
                Text = item.MainTokens > 0
                    ? $"{Formatters.FormatCount(item.MainTokens)} · {Math.Clamp(item.SharePct, 0.0, 100.0).ToString("0.0", CultureInfo.InvariantCulture)}%"
                    : $"{item.RequestCount:N0} ops",
                Style = (Style)FindResource("TypeBody"),
                FontWeight = FontWeights.SemiBold
            };
            DockPanel.SetDock(right, Dock.Right);
            dp.Children.Add(right);
            dp.Children.Add(new TextBlock { Text = item.DisplayName, Style = (Style)FindResource("TypeBody"), TextTrimming = TextTrimming.CharacterEllipsis });
            sp.Children.Add(dp);

            var track = new Border
            {
                Height = 5,
                CornerRadius = new CornerRadius(2.5),
                Background = (Brush)FindResource("SurfaceControl"),
                Margin = new Thickness(0, 4, 0, 0)
            };
            track.Child = new Border
            {
                Height = 5,
                CornerRadius = new CornerRadius(2.5),
                HorizontalAlignment = HorizontalAlignment.Left,
                Background = (Brush)FindResource("AccentPrimary"),
                Width = Math.Max(8, 220.0 * item.TotalTokens / maxTok)
            };
            sp.Children.Add(track);
            RightLeaderboardPanel.Children.Add(sp);
        }
    }
}

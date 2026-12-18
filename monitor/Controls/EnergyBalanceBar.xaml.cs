using System;
using System.Globalization;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Motion;

namespace LocalAideMonitor.Controls;

public partial class EnergyBalanceBar : UserControl
{
    private readonly ProvenanceBadge _badge = new();
    private readonly SpringChannel _localFracSpring;
    private readonly SpringChannel _gemFracSpring;

    private double _targetLocal;
    private double _targetGem;
    private double _targetOther;
    private bool _hasAnimatedOnce;

    public EnergyBalanceBar()
    {
        InitializeComponent();
        ProvenanceSlot.Content = _badge;

        _localFracSpring = new SpringChannel(0.0, _ => ApplySegmentWidths(), SpringSpec.UiDefault, 0.0005, 0.005);
        _gemFracSpring = new SpringChannel(0.0, _ => ApplySegmentWidths(), SpringSpec.UiDefault, 0.0005, 0.005);
    }

    public void Update(WindowAggregate agg, string windowLabel)
    {
        TitleLabel.Text = $"LOCAL VS. CLOUD MAIN TOKENS ({windowLabel.ToUpperInvariant()})";
        _badge.SetProvenance(agg.OverallCloudProvenance);

        long loc = agg.LocalTotals.MainTokens;
        long cld = agg.CloudTotals.MainTokens;
        long grand = loc + cld;

        double locPct = grand > 0 ? Math.Clamp((loc * 100.0) / grand, 0.0, 100.0) : 0.0;
        double cldPct = grand > 0 ? Math.Clamp(100.0 - locPct, 0.0, 100.0) : 0.0;

        LocalShareBig.Text = locPct.ToString("0.0", CultureInfo.InvariantCulture) + "%";
        LocalTokensSubtitle.Text = $" Local ({Formatters.FormatCount(loc)})";
        CloudShareBig.Text = cldPct.ToString("0.0", CultureInfo.InvariantCulture) + "%";
        CloudTokensSubtitle.Text = $" Cloud ({Formatters.FormatCount(cld)})";

        long totalCache = agg.LocalTotals.CacheReadTokens + agg.CloudTotals.CacheReadTokens;
        SavingsText.Text = $"Cache Read: {Formatters.FormatCount(totalCache)}";

        var agSum = agg.ToolSummaries.FirstOrDefault(t => t.Tool == AiTool.Antigravity);
        var gemSum = agg.ToolSummaries.FirstOrDefault(t => t.Tool == AiTool.GeminiCli);

        long agTok = agSum?.Totals.MainTokens ?? 0;
        long gemCliTok = gemSum?.Totals.MainTokens ?? 0;
        long geminiTotal = agTok + gemCliTok;
        long otherTok = Math.Max(0, cld - geminiTotal);

        LegendLocal.Text = $"Local-Aide {Formatters.FormatCount(loc)} ($0)";
        LegendGemini.Text = $"Antigravity / Gemini {Formatters.FormatCount(geminiTotal)}";

        if (grand <= 0)
        {
            _targetLocal = _targetGem = _targetOther = 0.0;
        }
        else
        {
            _targetLocal = loc / (double)grand;
            _targetGem = geminiTotal / (double)grand;
            _targetOther = otherTok / (double)grand;
        }

        if (!_hasAnimatedOnce)
        {
            _localFracSpring.SetImmediate(_targetLocal);
            _gemFracSpring.SetImmediate(_targetGem);
            _hasAnimatedOnce = true;
            ApplySegmentWidths();
        }
        else
        {
            _localFracSpring.SetTarget(_targetLocal);
            _gemFracSpring.SetTarget(_targetGem);
        }
    }

    private void BarHostGrid_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        double w = BarHostGrid.ActualWidth;
        if (w > 0)
        {
            Canvas.SetLeft(Tick25, w * 0.25);
            Canvas.SetLeft(Tick50, w * 0.50);
            Canvas.SetLeft(Tick75, w * 0.75);
        }
        ApplySegmentWidths();
    }

    private void ApplySegmentWidths()
    {
        double w = BarHostGrid.ActualWidth;
        if (w <= 0) return;

        double lW = Math.Clamp(_localFracSpring.Value, 0, 1) * w;
        double gW = Math.Clamp(_gemFracSpring.Value, 0, 1) * w;
        double oW = Math.Max(0.0, w - (lW + gW)) * (_targetOther > 0.001 ? 1.0 : 0.0);

        LocalSegment.Width = lW;
        GeminiSegment.Width = gW;
        OtherCloudSegment.Width = oW;
    }
}

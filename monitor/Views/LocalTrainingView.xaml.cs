using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Media;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Motion;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Views;

public partial class LocalTrainingView : UserControl
{
    private readonly SpringChannel _progressWidthSpring;
    private StatsSnapshot _lastSnap = new();
    private double _lastProgressPct;
    private string _lastProgressState = "idle";
    private string _lastLogFingerprint = "";
    private string _lastRunDetailsFingerprint = "";

    public event Action? PopOutLossGraphRequested;

    public LocalTrainingView()
    {
        InitializeComponent();
        _progressWidthSpring = new SpringChannel(0.0, w => TrainProgressFill.Width = Math.Max(0.0, w), SpringSpec.UiDefault, 0.2, 0.5);
        Loaded += (_, _) => ThemeManager.Instance.ThemeChanged += OnThemeChanged;
        Unloaded += (_, _) => ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
    }

    private void OnThemeChanged(AppAppearance _)
    {
        _lastLogFingerprint = "";
        _lastRunDetailsFingerprint = "";
        Render(_lastSnap);
    }

    private void OpenSavedLossGraphButton_Click(object sender, RoutedEventArgs e) => PopOutLossGraphRequested?.Invoke();
    private void Charts_SizeChanged(object sender, SizeChangedEventArgs e) => DrawCharts(_lastSnap);
    private void TrainProgressTrack_SizeChanged(object sender, SizeChangedEventArgs e) => UpdateTrainingProgressBar(_lastProgressPct, _lastProgressState, animate: false);

    public void Render(StatsSnapshot s)
    {
        _lastSnap = s;
        var ts = s.TrainingStatus ?? new TrainingStatus();
        var tState = (ts.State ?? "idle").Trim().ToLowerInvariant();
        bool isActive = tState == "running" || tState == "evaluating";
        var lossHist = ts.LossHistory ?? new List<double>();

        double? curLoss = ts.Loss ?? (lossHist.Count > 0 ? lossHist[^1] : null);
        double? startLoss = ts.StartLoss ?? (lossHist.Count > 0 ? lossHist[0] : null);
        double? bestLoss = ts.BestLoss ?? (lossHist.Count > 0 ? lossHist.Min() : null);

        TrainKpiLoss.Text = curLoss.HasValue ? $"{curLoss.Value:0.000}" : "—";
        TrainKpiLoss.Foreground = (Brush)FindResource(curLoss.HasValue ? "SignalGitHub" : "TextSecondary");

        if (curLoss.HasValue && startLoss.HasValue && startLoss.Value > 0.0001 && lossHist.Count >= 2)
        {
            double pctChange = (curLoss.Value - startLoss.Value) / startLoss.Value * 100.0;
            if (pctChange <= -0.1)
            {
                TrainKpiLossDelta.Text = $"↓ {Math.Abs(pctChange):0.#}%";
                TrainKpiLossDelta.Foreground = (Brush)FindResource("SignalLocal");
            }
            else if (pctChange >= 0.1)
            {
                TrainKpiLossDelta.Text = $"↑ {pctChange:0.#}%";
                TrainKpiLossDelta.Foreground = (Brush)FindResource("SignalWarning");
            }
            else TrainKpiLossDelta.Text = "";
        }
        else TrainKpiLossDelta.Text = "";

        string startLossStr = startLoss.HasValue ? $"{startLoss.Value:0.000}" : "—";
        string bestLossStr = bestLoss.HasValue ? $"{bestLoss.Value:0.000}" : "—";
        TrainKpiLossSub.Text = $"Start {startLossStr} → Best {bestLossStr}";

        var testHist = ts.TestingLossHistory ?? new List<double>();
        double? curTestLoss = ts.TestingLoss ?? (testHist.Count > 0 ? testHist[^1] : ts.LiveTestingLoss);
        double? refBaseTest = ts.BaseTestingLoss ?? ts.LiveTestingLoss ?? (testHist.Count > 0 ? testHist[0] : null);
        double? bestTestLoss = ts.BestTestingLoss ?? (testHist.Count > 0 ? testHist.Min() : curTestLoss);

        TrainKpiTestLoss.Text = curTestLoss.HasValue ? $"{curTestLoss.Value:0.000}" : "—";
        TrainKpiTestLoss.Foreground = (Brush)FindResource(curTestLoss.HasValue ? "SignalCursor" : "TextSecondary");

        if (curTestLoss.HasValue && refBaseTest.HasValue && Math.Abs(curTestLoss.Value - refBaseTest.Value) >= 0.0005)
        {
            double diffTest = curTestLoss.Value - refBaseTest.Value;
            TrainKpiTestLossDelta.Text = diffTest < 0 ? $"↓ {Math.Abs(diffTest):0.000}" : $"↑ +{diffTest:0.000}";
            TrainKpiTestLossDelta.Foreground = (Brush)FindResource(diffTest < 0 ? "SignalLocal" : "SignalDanger");
        }
        else TrainKpiTestLossDelta.Text = "";

        string baseTestStr = refBaseTest.HasValue ? $"{refBaseTest.Value:0.000}" : "—";
        string bestTestStr = bestTestLoss.HasValue ? $"{bestTestLoss.Value:0.000}" : "—";
        string ciStr = ts.TestingLossCi95.HasValue ? $" ±{ts.TestingLossCi95.Value:0.000}" : "";
        string testRowsStr = ts.TestRows > 0 ? $"{ts.TestRows} tests" : "frozen test";
        TrainKpiTestLossSub.Text = ts.FreshTestingLoss.HasValue
            ? $"Best {bestTestStr}{ciStr} • Fresh {ts.FreshTestingLoss.Value:0.000}"
            : $"Base {baseTestStr} → Best {bestTestStr}{ciStr} • {testRowsStr}";

        double pct = Math.Clamp(ts.ProgressPct, 0, 100);
        if (pct <= 0.01 && ts.DownloadTotalGb > 0 && ts.Step == 0)
            pct = Math.Clamp(ts.DownloadGb / ts.DownloadTotalGb * 100.0, 0, 100);
        else if (pct <= 0.01 && ts.TotalSteps > 0 && ts.Step > 0)
            pct = Math.Clamp(ts.Step * 100.0 / ts.TotalSteps, 0, 100);
        else if (pct <= 0.01 && (tState == "promoted" || tState == "completed" || tState == "done"))
            pct = 100.0;

        if (ts.DownloadTotalGb > 0 && ts.Step == 0)
        {
            TrainKpiStep.Text = $"{ts.DownloadGb:0.0} / {ts.DownloadTotalGb:0.0} GB";
            TrainKpiStep.Foreground = (Brush)FindResource("AccentPrimary");
        }
        else if (ts.Round > 0 && ts.TotalSteps > 0)
        {
            TrainKpiStep.Text = $"R{ts.Round} • {ts.Step}/{ts.TotalSteps}";
            TrainKpiStep.Foreground = (Brush)FindResource("AccentPrimary");
        }
        else if (ts.TotalSteps > 0)
        {
            TrainKpiStep.Text = $"Step {ts.Step} / {ts.TotalSteps}";
            TrainKpiStep.Foreground = (Brush)FindResource("AccentPrimary");
        }
        else if (ts.Step > 0)
        {
            TrainKpiStep.Text = $"Step {ts.Step}";
            TrainKpiStep.Foreground = (Brush)FindResource("AccentPrimary");
        }
        else
        {
            TrainKpiStep.Text = ts.Round > 0 ? $"Round {ts.Round}" : "—";
            TrainKpiStep.Foreground = (Brush)FindResource(ts.Round > 0 ? "AccentPrimary" : "TextSecondary");
        }

        string etaStr = Formatters.FormatDuration(ts.EtaSec);
        TrainKpiStepSub.Text = $"Promoted {ts.PromotedCount} • {pct:0.#}% • ETA {etaStr}";

        if (ts.TrainTokensPerSec > 0.05)
        {
            TrainKpiSpeed.Text = $"{ts.TrainTokensPerSec:0.0}";
            TrainKpiSpeedUnit.Text = " tok/s";
            TrainKpiSpeed.Foreground = (Brush)FindResource("SignalLocal");
        }
        else if (ts.SamplesPerSec > 0.001)
        {
            TrainKpiSpeed.Text = $"{ts.SamplesPerSec:0.00}";
            TrainKpiSpeedUnit.Text = " it/s";
            TrainKpiSpeed.Foreground = (Brush)FindResource("SignalLocal");
        }
        else
        {
            TrainKpiSpeed.Text = "—";
            TrainKpiSpeedUnit.Text = "";
            TrainKpiSpeed.Foreground = (Brush)FindResource("TextSecondary");
        }

        if (ts.CurrentIntelligenceScore.HasValue)
        {
            double curI = ts.CurrentIntelligenceScore.Value;
            TrainKpiIntel.Text = $"{curI:0.0}";
            TrainKpiIntel.Foreground = (Brush)FindResource(curI >= 75 ? "SignalLocal" : "AccentPrimary");
            if (ts.BaseIntelligenceScore.HasValue)
            {
                double deltaI = curI - ts.BaseIntelligenceScore.Value;
                string sign = deltaI >= 0 ? "+" : "";
                TrainKpiIntelDelta.Text = $"{sign}{deltaI:0.0}";
                TrainKpiIntelDelta.Foreground = (Brush)FindResource(deltaI > 0.05 ? "SignalLocal" : (deltaI < -0.05 ? "SignalWarning" : "TextSecondary"));
            }
            else TrainKpiIntelDelta.Text = "";
        }
        else
        {
            TrainKpiIntel.Text = "—";
            TrainKpiIntel.Foreground = (Brush)FindResource("TextSecondary");
            TrainKpiIntelDelta.Text = "";
        }

        string baseIntelStr = ts.BaseIntelligenceScore.HasValue ? $"{ts.BaseIntelligenceScore.Value:0.0}" : "—";
        string pillarStr = ts.IntelligenceBreakdown != null
            ? $"C:{ts.IntelligenceBreakdown.Coding:0} W:{ts.IntelligenceBreakdown.KnowledgeWork:0} S:{ts.IntelligenceBreakdown.Science:0} G:{ts.IntelligenceBreakdown.General:0}"
            : "4-pillar AA";
        TrainKpiIntelSub.Text = $"Base {baseIntelStr}/100 • {pillarStr}";

        string lrStr = FormatLearningRate(ts.LearningRate);
        string gradStr = ts.GradNorm.HasValue ? $"{ts.GradNorm.Value:0.00}" : "—";
        TrainKpiSpeedSub.Text = $"LR {lrStr} • Grad {gradStr}";

        double vramPct = (s.Gpu.Available && s.Gpu.VramTotalMb > 0) ? (s.Gpu.VramUsedMb * 100.0 / s.Gpu.VramTotalMb) : 0;
        TrainKpiGpu.Text = s.Gpu.Available ? $"{s.Gpu.UtilizationPct}%" : "—";
        TrainKpiTemp.Text = (s.Gpu.Available && s.Gpu.TempC > 0.1) ? $"{s.Gpu.TempC:0.0}°C" : "";
        TrainKpiGpuSub.Text = s.Gpu.Available
            ? $"VRAM {s.Gpu.VramUsedMb / 1024.0:0.0}/{s.Gpu.VramTotalMb / 1024.0:0.0}GB • {vramPct:0.0}%"
            : "GPU telemetry unavailable";

        string nowLossStr = curLoss.HasValue ? $"{curLoss.Value:0.000}" : "—";
        string nowTestStr = curTestLoss.HasValue ? $"{curTestLoss.Value:0.000}" : "—";
        TrainLossChartLabel.Text = $"Train {nowLossStr} • Test {nowTestStr} (Best {bestTestStr})";
        TrainGpuChartLabel.Text = $"GPU {(s.Gpu.Available ? s.Gpu.UtilizationPct : 0)}% • VRAM {vramPct:0.0}%";

        int stageTotal = ts.StageTotal > 0 ? ts.StageTotal : 5;
        int stageIdx = ResolveStageIndex(ts);

        (TrainPipelineBadge.Text, string badgeColorKey) = tState switch
        {
            "running" => ($"Stage {Math.Max(1, stageIdx)} / {stageTotal} • RUNNING", "AccentPrimary"),
            "evaluating" => ($"Stage {Math.Max(1, stageIdx)} / {stageTotal} • EVALUATING", "SignalGitHub"),
            "promoted" => ("PROMOTED • 100%", "SignalLocal"),
            "completed" => ("COMPLETED • 100%", "SignalLocal"),
            "failed" => (stageIdx > 0 ? $"FAILED AT STAGE {stageIdx} / {stageTotal}" : "FAILED", "SignalDanger"),
            "stopped" => (stageIdx > 0 ? $"STOPPED AT STAGE {stageIdx} / {stageTotal}" : "STOPPED", "SignalWarning"),
            _ => ("Idle", "TextSecondary")
        };
        TrainPipelineBadge.Foreground = (Brush)FindResource(badgeColorKey);

        UpdateStageBadges(stageIdx, tState);
        UpdateTrainingProgressBar(pct, tState, animate: Visibility == Visibility.Visible);

        string detailText = !string.IsNullOrWhiteSpace(ts.StageDetail)
            ? ts.StageDetail
            : (isActive
                ? FormatTrainingStage(ts.Stage ?? "", tState)
                : (!string.IsNullOrWhiteSpace(ts.LastResult)
                    ? ts.LastResult
                    : "Idle — click Train Now to start a LoRA training run."));
        TrainStageDetailText.Text = detailText;
        TrainStageDetailText.ToolTip = detailText;

        int elapsedSec = ts.ElapsedSec;
        if (isActive && elapsedSec <= 0 && !string.IsNullOrWhiteSpace(ts.StartedUtc) &&
            DateTimeOffset.TryParse(ts.StartedUtc, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var startedDto))
        {
            elapsedSec = Math.Max(0, (int)(DateTimeOffset.UtcNow - startedDto).TotalSeconds);
        }
        string elapsedStr = elapsedSec > 0 ? Formatters.FormatDuration(elapsedSec) : "0s";
        TrainTimingText.Text = $"Elapsed {elapsedStr} • ETA {etaStr} • {pct:0.#}%";

        RenderFitCard(ts);
        RenderRunDetails(ts, tState);
        RenderTrainingLogs(ts);
        DrawCharts(s);
    }

    public void DrawCharts(StatsSnapshot s)
    {
        if (Visibility != Visibility.Visible) return;

        var ts = s.TrainingStatus ?? new TrainingStatus();
        var lossHist = ts.LossHistory ?? new List<double>();
        var testHist = ts.TestingLossHistory ?? new List<double>();
        List<double> plotLoss = lossHist.Count == 1 ? new List<double> { lossHist[0], lossHist[0] } : lossHist;

        double maxTrain = plotLoss.Count > 0 ? plotLoss.Max() : 0.0;
        double maxTest = testHist.Count > 0 ? testHist.Max() : 0.0;
        double lossMax = Math.Max(0.2, Math.Max(maxTrain, maxTest) * 1.15);
        if (plotLoss.Count == 0 && testHist.Count == 0) lossMax = 2.5;

        (double frac, string text)[] lossXTicks = lossHist.Count >= 2
            ? new[]
            {
                (0.0, "step 1"),
                (0.5, $"step {Math.Max(1, lossHist.Count / 2)}"),
                (1.0, ts.Round > 0 ? $"R{ts.Round} • {lossHist.Count} pts" : $"step {lossHist.Count}")
            }
            : (ts.Step > 0
                ? new[] { (0.0, "step 1"), (0.5, $"step {Math.Max(1, ts.Step / 2)}"), (1.0, $"step {ts.Step}") }
                : new[] { (0.0, "start"), (0.5, "mid"), (1.0, "now") });

        var purple = LocalChartRenderer.GetBrushColor(this, "SignalGitHub", Color.FromRgb(192, 132, 252));
        var cyan = LocalChartRenderer.GetBrushColor(this, "SignalCursor", Color.FromRgb(56, 189, 248));
        var blue = LocalChartRenderer.GetBrushColor(this, "AccentPrimary", Color.FromRgb(71, 163, 255));

        LocalChartRenderer.DrawHighFidelityChart(
            this, TrainLossCanvas, plotLoss, null, lossMax, purple, cyan, "loss",
            fitToWidth: true, customXTicks: lossXTicks,
            emptyMessage: testHist.Count > 0 ? "" : "Waiting for training & testing loss steps...");

        LocalChartRenderer.DrawTestingLossOverlay(TrainLossCanvas, testHist, ts.TestingLossStepIndices, lossHist.Count, lossMax, cyan);
        LocalChartRenderer.DrawHighFidelityChart(this, TrainGpuCanvas, s.GpuHistory, s.VramHistory, 100.0, blue, purple, "%");
    }

    private void UpdateStageBadges(int stageIdx, string tState)
    {
        var badges = new[] { StageBadge1, StageBadge2, StageBadge3, StageBadge4, StageBadge5 };
        var dots = new[] { StageDot1, StageDot2, StageDot3, StageDot4, StageDot5 };
        var texts = new[] { StageText1, StageText2, StageText3, StageText4, StageText5 };

        var bgPending = (Brush)FindResource("SurfaceCardElevated");
        var borderPending = (Brush)FindResource("BorderHairline");
        var textPending = (Brush)FindResource("TextSecondary");

        var green = (Brush)FindResource("SignalLocal");
        var blue = (Brush)FindResource("AccentPrimary");
        var purple = (Brush)FindResource("SignalGitHub");
        var red = (Brush)FindResource("SignalDanger");
        var amber = (Brush)FindResource("SignalWarning");

        var doneBg = (Brush)FindResource("TintLocalBg");
        var activeBlueBg = (Brush)FindResource("TintBlueBg");
        var activePurpleBg = (Brush)FindResource("TintPurpleBg");
        var failBg = (Brush)FindResource("TintDangerBg");
        var stopBg = (Brush)FindResource("TintWarningBg");

        for (int i = 0; i < 5; i++)
        {
            int num = i + 1;
            Brush bg = bgPending, border = borderPending, fg = textPending;

            if (tState == "promoted" || tState == "completed")
            {
                if (stageIdx <= 0 || num <= stageIdx || stageIdx >= 5) { bg = doneBg; border = green; fg = green; }
            }
            else if (tState == "running" || tState == "evaluating")
            {
                int activeNum = Math.Max(1, stageIdx);
                if (num < activeNum) { bg = doneBg; border = green; fg = green; }
                else if (num == activeNum)
                {
                    bool usePurple = tState == "evaluating" || activeNum == 5;
                    bg = usePurple ? activePurpleBg : activeBlueBg;
                    border = usePurple ? purple : blue;
                    fg = usePurple ? purple : blue;
                }
            }
            else if (tState == "failed")
            {
                int failNum = Math.Max(1, stageIdx);
                if (num < failNum) { bg = doneBg; border = green; fg = green; }
                else if (num == failNum) { bg = failBg; border = red; fg = red; }
            }
            else if (tState == "stopped" && stageIdx > 0)
            {
                if (num < stageIdx) { bg = doneBg; border = green; fg = green; }
                else if (num == stageIdx) { bg = stopBg; border = amber; fg = amber; }
            }

            badges[i].Background = bg;
            badges[i].BorderBrush = border;
            dots[i].Fill = fg;
            texts[i].Foreground = fg;
        }
    }

    private void UpdateTrainingProgressBar(double pct, string tState, bool animate)
    {
        _lastProgressPct = Math.Clamp(pct, 0, 100);
        _lastProgressState = tState;

        TrainProgressFill.Background = tState switch
        {
            "promoted" or "completed" => (Brush)FindResource("SignalLocal"),
            "failed" => (Brush)FindResource("SignalDanger"),
            "stopped" => (Brush)FindResource("SignalWarning"),
            "running" or "evaluating" => CreateTrainBarGradient(),
            _ => (Brush)FindResource("BorderHairline")
        };

        double innerW = Math.Max(0, TrainProgressTrack.ActualWidth - 2);
        double targetW = innerW * (_lastProgressPct / 100.0);
        if (_lastProgressPct > 0.1 && targetW < 6 && innerW >= 6) targetW = 6;

        if (animate && innerW > 0) _progressWidthSpring.SetTarget(targetW, SpringSpec.UiDefault);
        else _progressWidthSpring.SetImmediate(targetW);
    }

    private Brush CreateTrainBarGradient()
    {
        var c1 = LocalChartRenderer.GetBrushColor(this, "AccentPrimary", Color.FromRgb(71, 163, 255));
        var c2 = LocalChartRenderer.GetBrushColor(this, "SignalGitHub", Color.FromRgb(192, 132, 252));
        return new LinearGradientBrush(c1, c2, new Point(0, 0.5), new Point(1, 0.5));
    }

    private void RenderFitCard(TrainingStatus ts)
    {
        var fit = ts.Fit;
        if (fit == null)
        {
            var warmBrush = (Brush)FindResource("FitWarming");
            FitVerdictBadge.Background = (Brush)FindResource("TintPurpleBg");
            FitVerdictBadge.BorderBrush = warmBrush;
            FitVerdictDot.Fill = warmBrush;
            FitVerdictText.Foreground = warmBrush;
            FitVerdictText.Text = "WAITING FOR FIT DATA";
            FitConfidenceText.Text = "—";
            FitSignalsText.Text = "Gap Δ — • Test Slope — • Train Slope — • Gen Ratio —";
            FitExplanationText.Text = "Run continuous training to collect authoritative ServerPC fit verdicts.";
            FitLeversText.Text = $"LR {FormatLearningRate(ts.LearningRate)} • WD {(ts.WeightDecay.HasValue ? ts.WeightDecay.Value.ToString("0.###", CultureInfo.InvariantCulture) : "—")} • Steps {(ts.RoundSteps.HasValue ? ts.RoundSteps.Value.ToString(CultureInfo.InvariantCulture) : "—")} • Reuse {(ts.ReuseFraction.HasValue ? $"{ts.ReuseFraction.Value * 100:0}%" : "—")}";
            FitLastCorrectionText.Text = "Auto-controller: standby";
            return;
        }

        string st = (fit.State ?? "warming_up").Trim().ToLowerInvariant();
        bool pausedRej = string.Equals(ts.LoopHealth, "paused_rejections", StringComparison.OrdinalIgnoreCase)
            || string.Equals(ts.State, "paused_rejections", StringComparison.OrdinalIgnoreCase);
        bool rejStreak = !pausedRej && ts.ConsecutiveRejections > 0 && st == "healthy";
        (string fgKey, string bgKey) = pausedRej
            ? ("FitOverfit", "TintDangerBg")
            : (rejStreak
                ? ("FitUnderfit", "TintWarningBg")
                : st switch
                {
                    "healthy" => ("FitHealthy", "TintLocalBg"),
                    "overfitting" => ("FitOverfit", "TintDangerBg"),
                    "underfitting" => ("FitUnderfit", "TintWarningBg"),
                    "plateau" => ("FitPlateau", "TintBlueBg"),
                    _ => ("FitWarming", "TintPurpleBg")
                });
        var fg = (Brush)FindResource(fgKey);
        FitVerdictBadge.Background = (Brush)FindResource(bgKey);
        FitVerdictBadge.BorderBrush = fg;
        FitVerdictDot.Fill = fg;
        FitVerdictText.Foreground = fg;
        string lbl = pausedRej
            ? $"PAUSED • REJECTIONS ({ts.ConsecutiveRejections}/{Math.Max(1, ts.MaxConsecutiveRejections)})"
            : LossHistoryStore.FormatFitLabel(fit.State, fit.Subtype).ToUpperInvariant();
        if (!pausedRej && rejStreak) lbl += $" • {ts.ConsecutiveRejections}/{Math.Max(1, ts.MaxConsecutiveRejections)} REJ";
        if (!pausedRej && st == "warming_up") lbl = $"WARMING UP ({fit.NValid}/{Math.Max(1, fit.WarmupTarget)})";
        if (!pausedRej && fit.IsPartial) lbl += " • PARTIAL";
        FitVerdictText.Text = lbl;
        FitConfidenceText.Text = $"{(int)Math.Round(Math.Clamp(fit.Confidence, 0.0, 1.0) * 100)}%";

        var sig = fit.Signals;
        string gapDeltaStr = sig?.GapDelta.HasValue == true ? $"{sig.GapDelta.Value:+0.000;-0.000}" : "—";
        string testSlopeStr = sig?.TestSlope.HasValue == true
            ? $"{sig.TestSlope.Value:+0.0000;-0.0000}/rd{(sig.TestZ.HasValue ? $" (z {sig.TestZ.Value:+0.0;-0.0})" : "")}"
            : "—";
        string trainSlopeStr = sig?.TrainSlope.HasValue == true ? $"{sig.TrainSlope.Value:+0.0000;-0.0000}/rd" : "—";
        string genRatioStr = sig?.GeneralizationRatio.HasValue == true ? $"{sig.GeneralizationRatio.Value:0.00}x" : "—";
        FitSignalsText.Text = $"Gap Δ {gapDeltaStr} • Test {testSlopeStr} • Train {trainSlopeStr} • Ratio {genRatioStr}";
        FitExplanationText.Text = string.IsNullOrWhiteSpace(fit.Explanation) ? "Monitoring fit signals." : fit.Explanation;

        var ctrl = fit.Controller;
        var lev = ctrl?.Levers;
        string lrStr = FormatLearningRate(lev?.Lr ?? ts.LearningRate);
        string wdStr = (lev?.Wd ?? ts.WeightDecay) is double wd ? wd.ToString("0.###", CultureInfo.InvariantCulture) : "—";
        string stepsStr = (lev?.RoundSteps ?? ts.RoundSteps) is int rs ? rs.ToString(CultureInfo.InvariantCulture) : "—";
        string reuseStr = (lev?.ReuseFraction ?? ts.ReuseFraction) is double rf ? $"{rf * 100:0}%" : "—";
        string modeStr = string.IsNullOrWhiteSpace(ctrl?.Mode) ? "act" : ctrl!.Mode;
        string phaseStr = ctrl == null ? "idle" : ctrl.Phase switch
        {
            "trial" => $"trial {ctrl.TrialProgress ?? ""}".Trim(),
            "cooldown" => $"cooldown ({ctrl.CooldownLeft} rd)",
            _ => "idle"
        };
        FitLeversText.Text = $"LR {lrStr} • WD {wdStr} • Steps {stepsStr} • Reuse {reuseStr} • {modeStr}/{phaseStr}";

        if (ctrl?.LastEvent != null && !string.IsNullOrWhiteSpace(ctrl.LastEvent.Label))
        {
            FitLastCorrectionText.Text = $"Last action: {ctrl.LastEvent.Label}";
            FitLastCorrectionText.Foreground = string.Equals(ctrl.LastEvent.Kind, "revert", StringComparison.OrdinalIgnoreCase)
                ? (Brush)FindResource("FitOverfit")
                : (Brush)FindResource("TextPrimary");
        }
        else
        {
            FitLastCorrectionText.Text = $"Auto-controller ({phaseStr}) — no corrections triggered yet.";
            FitLastCorrectionText.Foreground = (Brush)FindResource("TextSecondary");
        }
    }

    private void RenderRunDetails(TrainingStatus ts, string tState)
    {
        string baseModel = string.IsNullOrWhiteSpace(ts.BaseModelLabel) ? "—" : ts.BaseModelLabel;
        string loraCfg = string.IsNullOrWhiteSpace(ts.LoraConfigSummary) ? "—" : ts.LoraConfigSummary;
        string datasetStr = (ts.DatasetRows > 0 || ts.HoldoutRows > 0) ? $"{ts.DatasetRows:N0} train / {ts.HoldoutRows:N0} holdout" : "—";
        string candidateVer = !string.IsNullOrWhiteSpace(ts.CandidateVersion)
            ? ts.CandidateVersion
            : (ts.HighestVersionNum > 0 ? $"v{ts.HighestVersionNum}" : (string.IsNullOrWhiteSpace(ts.AdapterVersion) ? "—" : ts.AdapterVersion));
        string activeVer = string.IsNullOrWhiteSpace(ts.ActiveVersion) ? "base" : ts.ActiveVersion;
        int roundsDone = ts.CompletedRounds > 0 ? ts.CompletedRounds : Math.Max(0, ts.Round > 0 ? ts.Round - 1 : 0);
        string batchesDetail = ts.GlobalStep > 0
            ? $"{roundsDone} rounds • {ts.GlobalStep:N0} batches/steps"
            : (roundsDone > 0 ? $"{roundsDone} rounds" : "—");
        string baseScoreStr = ts.BaselineScore.HasValue ? $"{ts.BaselineScore.Value:0.##}" : "—";
        string lastScoreStr = ts.LastScore.HasValue ? $"{ts.LastScore.Value:0.##}" : "—";
        string baseIntelVal = ts.BaseIntelligenceScore.HasValue ? $"{ts.BaseIntelligenceScore.Value:0.0}" : "—";
        string curIntelVal = ts.CurrentIntelligenceScore.HasValue ? $"{ts.CurrentIntelligenceScore.Value:0.0}" : "—";
        string intelPillars = ts.IntelligenceBreakdown != null
            ? $"Code {ts.IntelligenceBreakdown.Coding:0} • Work {ts.IntelligenceBreakdown.KnowledgeWork:0} • Sci {ts.IntelligenceBreakdown.Science:0} • Gen {ts.IntelligenceBreakdown.General:0}"
            : "—";
        string lastResult = string.IsNullOrWhiteSpace(ts.LastResult) ? "—" : ts.LastResult.Replace("\r", " ").Replace("\n", " ");
        string contModeStr = ts.StopRequested ? "Stopping & Finalizing Best..." : (ts.ContinuousEnabled ? $"Armed Across Reboots (Round {ts.Round})" : "Off (Manual)");
        string testLossDetail = ts.TestingLoss.HasValue
            ? $"{ts.TestingLoss.Value:0.000} • Best {(ts.BestTestingLoss ?? ts.TestingLoss.Value):0.000} • Live {(ts.LiveTestingLoss ?? ts.BaseTestingLoss ?? ts.TestingLoss.Value):0.000}"
            : (ts.LiveTestingLoss.HasValue ? $"Live {ts.LiveTestingLoss.Value:0.000}" : "—");
        string tagsStr = ts.OllamaQwenTags > 0 ? ts.OllamaQwenTags.ToString(CultureInfo.InvariantCulture) : "—";
        string storageDetail = $"Freed {ts.DiskFreedGb:0.00} GB • Ollama Qwen4 tags: {tagsStr}";
        string shortDigest = string.IsNullOrWhiteSpace(ts.ActiveModelDigest)
            ? ""
            : " @" + (ts.ActiveModelDigest.Replace("sha256:", "") is { Length: > 10 } ds ? ds[..10] : ts.ActiveModelDigest);
        string syncDetail = $"{activeVer}{shortDigest}";

        string fitSummary = ts.Fit != null
            ? $"{LossHistoryStore.FormatFitLabel(ts.Fit.State, ts.Fit.Subtype)} ({(int)Math.Round(ts.Fit.Confidence * 100)}%)"
            : "—";
        string ctrlSummary = ts.Fit?.Controller?.LastEvent?.Label
            ?? (ts.Fit?.Controller != null ? $"{ts.Fit.Controller.Mode} • {ts.Fit.Controller.Phase}" : "—");
        string fp = $"{tState}|{baseModel}|{loraCfg}|{datasetStr}|{batchesDetail}|{candidateVer}|{syncDetail}|{contModeStr}|{testLossDetail}|{storageDetail}|{baseScoreStr}|{lastScoreStr}|{baseIntelVal}|{curIntelVal}|{intelPillars}|{fitSummary}|{ctrlSummary}|{lastResult}|{ts.ConsecutiveRejections}|{ts.LoopHealth}";
        if (fp == _lastRunDetailsFingerprint && RunDetailsPanel.Children.Count > 0) return;
        _lastRunDetailsFingerprint = fp;

        RunDetailsPanel.Children.Clear();

        var textPrimary = (Brush)FindResource("TextPrimary");
        var textSecondary = (Brush)FindResource("TextSecondary");
        var accentBlue = (Brush)FindResource("AccentPrimary");
        var accentPurple = (Brush)FindResource("SignalGitHub");
        var accentGreen = (Brush)FindResource("SignalLocal");
        var accentAmber = (Brush)FindResource("SignalWarning");
        var accentRed = (Brush)FindResource("SignalDanger");
        var accentCyan = (Brush)FindResource("SignalCursor");

        string scoreDisplay;
        Brush scoreBrush;
        if (ts.BaselineScore.HasValue && ts.LastScore.HasValue)
        {
            double delta = ts.LastScore.Value - ts.BaselineScore.Value;
            scoreDisplay = $"{baseScoreStr} → {lastScoreStr} ({(delta >= 0 ? "+" : "")}{delta:0.##})";
            scoreBrush = delta > 0.001 ? accentGreen : (delta < -0.001 ? accentAmber : textPrimary);
        }
        else if (ts.BaselineScore.HasValue || ts.LastScore.HasValue)
        {
            scoreDisplay = $"{baseScoreStr} → {lastScoreStr}";
            scoreBrush = textPrimary;
        }
        else { scoreDisplay = "— → —"; scoreBrush = textSecondary; }

        Brush resultBrush = tState switch
        {
            "promoted" or "completed" or "done" => accentGreen,
            "failed" => accentRed,
            "stopped" => accentAmber,
            _ => lastResult == "—" ? textSecondary : textPrimary
        };

        string intelDisplay = (ts.BaseIntelligenceScore.HasValue && ts.CurrentIntelligenceScore.HasValue)
            ? $"{baseIntelVal} → {curIntelVal} / 100 ({(ts.CurrentIntelligenceScore.Value - ts.BaseIntelligenceScore.Value >= 0 ? "+" : "")}{ts.CurrentIntelligenceScore.Value - ts.BaseIntelligenceScore.Value:0.0})"
            : $"{baseIntelVal} → {curIntelVal} / 100";
        Brush intelBrush = (ts.BaseIntelligenceScore.HasValue && ts.CurrentIntelligenceScore.HasValue)
            ? ((ts.CurrentIntelligenceScore.Value - ts.BaseIntelligenceScore.Value) > 0.05 ? accentGreen
                : ((ts.CurrentIntelligenceScore.Value - ts.BaseIntelligenceScore.Value) < -0.05 ? accentAmber : accentBlue))
            : textSecondary;

        string freshDetail = "—";
        Brush freshBrush = textSecondary;
        if (ts.FreshTestingLoss.HasValue)
        {
            string driftPart = ts.AnchorFreshDrift.HasValue
                ? $" (drift {(ts.AnchorFreshDrift.Value >= 0 ? "+" : "")}{ts.AnchorFreshDrift.Value:0.000})"
                : "";
            freshDetail = $"{ts.FreshTestingLoss.Value:0.000}{driftPart}";
            freshBrush = ts.AnchorFreshDrift.HasValue && ts.AnchorFreshDrift.Value > 0.035
                ? accentAmber
                : accentCyan;
        }

        string catDetail = FormatTestingLossCategories(ts.TestingLossCategories);
        Brush catBrush = catDetail == "—" ? textSecondary : textPrimary;

        string auditDetail = "—";
        Brush auditBrush = textSecondary;
        if (ts.LiveAuditTestingLoss.HasValue || ts.AuditTestingLoss.HasValue)
        {
            string liveAud = ts.LiveAuditTestingLoss.HasValue ? $"{ts.LiveAuditTestingLoss.Value:0.000}" : "—";
            string candAud = ts.AuditTestingLoss.HasValue ? $"{ts.AuditTestingLoss.Value:0.000}" : "—";
            if (ts.LiveAuditTestingLoss.HasValue && ts.AuditTestingLoss.HasValue && Math.Abs(ts.AuditTestingLoss.Value - ts.LiveAuditTestingLoss.Value) > 1e-6)
            {
                string sePart = ts.AuditPairedSe.HasValue ? $"±{ts.AuditPairedSe.Value * 1.96:0.000}" : "";
                string zPart = ts.AuditPairedZ.HasValue ? $"z={ts.AuditPairedZ.Value:+0.0;-0.0}" : "";
                string paren = string.Join(", ", new[] { sePart, zPart }.Where(x => !string.IsNullOrEmpty(x)));
                auditDetail = string.IsNullOrEmpty(paren)
                    ? $"Live {liveAud} → Cand {candAud}"
                    : $"Live {liveAud} → Cand {candAud} ({paren})";
                double deltaAud = ts.AuditTestingLoss.Value - ts.LiveAuditTestingLoss.Value;
                auditBrush = deltaAud < -0.002 ? accentGreen : (deltaAud > 0.005 ? accentAmber : textPrimary);
            }
            else
            {
                auditDetail = $"Live {liveAud} (sealed)";
                auditBrush = accentBlue;
            }
        }

        AddDetailRow("Continuous Mode", contModeStr, ts.ContinuousEnabled ? accentGreen : (ts.StopRequested ? accentAmber : textSecondary), true);
        AddDetailRow("Base Model", baseModel, baseModel == "—" ? textSecondary : textPrimary, true);
        AddDetailRow("LoRA Config", loraCfg, loraCfg == "—" ? textSecondary : textPrimary, true);
        AddDetailRow("Streaming & Test", ts.TestRows > 0 ? $"{datasetStr} • {ts.TestRows} frozen test" : datasetStr, datasetStr == "—" && ts.TestRows == 0 ? textSecondary : textPrimary, true);
        AddDetailRow("Testing Loss", testLossDetail, ts.TestingLoss.HasValue ? accentCyan : textSecondary, true);
        AddDetailRow("Fresh Unseen (32)", freshDetail, freshBrush, true);
        AddDetailRow("Test Categories", catDetail, catBrush, true);
        AddDetailRow("Blind Audit (128)", auditDetail, auditBrush, true);
        AddDetailRow("Fit Verdict", fitSummary, ts.Fit != null ? (Brush)FindResource(ts.Fit.State.ToLowerInvariant() switch { "healthy" => "FitHealthy", "overfitting" => "FitOverfit", "underfitting" => "FitUnderfit", "plateau" => "FitPlateau", _ => "FitWarming" }) : textSecondary, true);
        AddDetailRow("Auto-Controller", ctrlSummary, ctrlSummary == "—" ? textSecondary : textPrimary, true);
        AddDetailRow("Training Batches", batchesDetail, ts.GlobalStep > 0 ? accentCyan : textSecondary, true);
        AddDetailRow("Current Version", syncDetail, activeVer == "base" ? accentBlue : accentGreen, true);
        AddDetailRow("Latest Version", candidateVer == "—" ? activeVer : $"{candidateVer}{(string.Equals(candidateVer, activeVer, StringComparison.OrdinalIgnoreCase) ? " (live)" : " (candidate)")}", candidateVer == "—" ? textSecondary : accentPurple, true);
        AddDetailRow("Storage & Ollama", storageDetail, accentBlue, true);
        AddDetailRow("Intelligence (AA)", intelDisplay, intelBrush, true);
        AddDetailRow("AA Pillars (25% ea)", intelPillars, intelPillars == "—" ? textSecondary : textPrimary, true);
        AddDetailRow("Probe Score", scoreDisplay, scoreBrush, true);
        if (ts.AaProbeDelta != null)
        {
            var ad = ts.AaProbeDelta;
            string aaDeltaStr = $"+{ad.Wins}/-{ad.Losses}/={ad.Ties} (raw Δ {ad.RawDelta:+0.000;-0.000})";
            AddDetailRow("AA Probe Delta", aaDeltaStr, ad.RawDelta >= 0 ? accentGreen : accentAmber, true);
        }
        if (ts.ConsecutiveRejections > 0 || string.Equals(ts.LoopHealth, "paused_rejections", StringComparison.OrdinalIgnoreCase))
        {
            string streakStr = $"{ts.ConsecutiveRejections}/{Math.Max(1, ts.MaxConsecutiveRejections)} ({(string.IsNullOrWhiteSpace(ts.LoopHealth) ? "rejection_streak" : ts.LoopHealth)})";
            AddDetailRow("Rejection Streak", streakStr, accentAmber, true);
        }
        if (ts.DiskWarnings != null && ts.DiskWarnings.Count > 0)
        {
            AddDetailRow("Disk Warning", string.Join(" | ", ts.DiskWarnings), accentAmber, true);
        }
        AddDetailRow("Last Result", lastResult, resultBrush, false);
    }

    private void AddDetailRow(string label, string value, Brush valueBrush, bool showDivider)
    {
        var rowGrid = new Grid();
        rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        var keyTb = LocalChartRenderer.CreateSelectableBox(this, label, (Brush)FindResource("TextSecondary"), 11.5, margin: new Thickness(0, 0, 10, 0));
        Grid.SetColumn(keyTb, 0);

        var valTb = LocalChartRenderer.CreateSelectableBox(this, value, valueBrush, 11.5, fontFamily: new FontFamily("Consolas"), hAlign: HorizontalAlignment.Right, tooltip: value);
        Grid.SetColumn(valTb, 1);

        rowGrid.Children.Add(keyTb);
        rowGrid.Children.Add(valTb);

        RunDetailsPanel.Children.Add(new Border
        {
            BorderBrush = showDivider ? (Brush)FindResource("BorderHairline") : Brushes.Transparent,
            BorderThickness = showDivider ? new Thickness(0, 0, 0, 1) : new Thickness(0),
            Padding = new Thickness(0, 5, 0, 5),
            Child = rowGrid
        });
    }

    private void RenderTrainingLogs(TrainingStatus ts)
    {
        var lines = ts.LogTail ?? new List<string>();
        string updatedHint = "";
        if (!string.IsNullOrWhiteSpace(ts.UpdatedUtc) &&
            DateTimeOffset.TryParse(ts.UpdatedUtc, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var dto))
            updatedHint = $" • {dto.ToLocalTime():HH:mm:ss}";
        TrainLogMetaText.Text = $"{lines.Count} line{(lines.Count == 1 ? "" : "s")}{updatedHint}";

        string fingerprint = string.Join("\n", lines);
        if (fingerprint == _lastLogFingerprint && TrainLogBox.Document.Blocks.Count > 0) return;
        _lastLogFingerprint = fingerprint;

        bool stickToBottom = TrainLogBox.ExtentHeight <= TrainLogBox.ViewportHeight + 1
            || (TrainLogBox.ExtentHeight - TrainLogBox.ViewportHeight - TrainLogBox.VerticalOffset) < 28;

        var doc = new FlowDocument { PagePadding = new Thickness(2), FontFamily = new FontFamily("Consolas"), FontSize = 11.5 };
        if (lines.Count == 0)
        {
            doc.Blocks.Add(new Paragraph(new Run("No training logs yet. Start a run to stream live output.") { Foreground = (Brush)FindResource("TextSecondary") }) { Margin = new Thickness(0) });
            TrainLogBox.Document = doc;
            return;
        }

        var textPrimary = (Brush)FindResource("TextPrimary");
        var accentRed = (Brush)FindResource("SignalDanger");
        var accentBlue = (Brush)FindResource("AccentPrimary");
        var accentGreen = (Brush)FindResource("SignalLocal");

        foreach (var rawLine in lines)
        {
            var line = rawLine ?? "";
            Brush lineBrush = ClassifyLogLineBrush(line, accentRed, accentGreen, accentBlue, textPrimary);
            doc.Blocks.Add(new Paragraph(new Run(line) { Foreground = lineBrush }) { Margin = new Thickness(0, 0, 0, 2), LineHeight = 16 });
        }

        TrainLogBox.Document = doc;
        if (stickToBottom) TrainLogBox.ScrollToEnd();
    }

    private static Brush ClassifyLogLineBrush(string line, Brush red, Brush green, Brush blue, Brush fallback)
    {
        if (line.Contains("ERROR", StringComparison.Ordinal) || line.Contains("FAIL", StringComparison.Ordinal) ||
            line.Contains("Traceback", StringComparison.OrdinalIgnoreCase) || line.Contains("error:", StringComparison.OrdinalIgnoreCase))
            return red;
        if (line.Contains("loss=", StringComparison.OrdinalIgnoreCase) || line.Contains("Promoted", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("Saved", StringComparison.OrdinalIgnoreCase) || line.Contains("completed", StringComparison.OrdinalIgnoreCase))
            return green;
        if (line.Contains("[prepare_dataset]", StringComparison.OrdinalIgnoreCase) || line.Contains("[train_lora]", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("[export_adapter]", StringComparison.OrdinalIgnoreCase) || line.Contains("[eval_and_promote]", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("Stage", StringComparison.OrdinalIgnoreCase))
            return blue;
        return fallback;
    }

    public static string FormatTrainingStage(string stage, string state) => stage.ToLowerInvariant() switch
    {
        "starting" => "Starting...",
        "init" => "Initializing",
        "freeing_vram" or "free_vram" => "Freeing VRAM",
        "prepare_dataset" or "dataset" => "Preparing Data",
        "downloading_model" or "download_model" => "Downloading Base Model",
        "train_lora" or "training" => "Training LoRA",
        "export_adapter" or "merge_gguf" or "merge" => "Exporting GGUF",
        "eval_and_promote" or "evaluating" => "Evaluating",
        "finalize" => "Finalizing",
        "" => state == "evaluating" ? "Evaluating" : "Training",
        _ => stage
    };

    private static int ResolveStageIndex(TrainingStatus ts)
    {
        if (ts.StageIndex >= 1 && ts.StageIndex <= 5) return ts.StageIndex;
        return (ts.Stage ?? "").Trim().ToLowerInvariant() switch
        {
            "starting" or "init" or "freeing_vram" or "free_vram" => 1,
            "prepare_dataset" or "dataset" => 2,
            "downloading_model" or "download_model" or "train_lora" or "training" => 3,
            "export_adapter" or "merge_gguf" or "merge" or "export" => 4,
            "eval_and_promote" or "evaluating" or "finalize" or "promote" => 5,
            _ => 0
        };
    }

    private static string FormatTestingLossCategories(Dictionary<string, TestingLossCategoryModel>? categories)
    {
        if (categories == null || categories.Count == 0) return "—";
        var order = new (string Key, string Label)[]
        {
            ("coding", "Code"),
            ("reasoning", "Reason"),
            ("science", "Sci"),
            ("general", "Gen"),
            ("local_aide", "Local"),
        };
        var parts = new List<string>();
        foreach (var (key, label) in order)
        {
            if (categories.TryGetValue(key, out var st) && st != null && st.Count > 0)
            {
                parts.Add($"{label} {st.MacroLoss:0.00}");
            }
        }
        return parts.Count > 0 ? string.Join(" • ", parts) : "—";
    }

    private static string FormatLearningRate(double? lr)
    {
        if (!lr.HasValue || lr.Value <= 0) return "—";
        return lr.Value < 0.01 ? lr.Value.ToString("0.0e-0", CultureInfo.InvariantCulture) : lr.Value.ToString("0.####", CultureInfo.InvariantCulture);
    }
}

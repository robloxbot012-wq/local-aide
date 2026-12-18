using System;
using System.ComponentModel;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Motion;
using LocalAideMonitor.Services;
using LocalAideMonitor.Services.Collectors;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor;

public partial class MainWindow : Window
{
    public static readonly RoutedCommand NavCommand = new();
    public static readonly RoutedCommand ToggleSidebarCommand = new();
    public static readonly RoutedCommand OpenSettingsCommand = new();
    public static readonly RoutedCommand RefreshCommand = new();
    public static readonly RoutedCommand ToggleMiniBarCommand = new();
    public static readonly RoutedCommand EscapeCommand = new();

    private readonly StatsPoller _poller;
    private readonly SettingsStore? _settingsStore;
    private readonly CloudTelemetryCoordinator? _cloudCoord;
    private readonly GitHubCollector? _githubCollector;

    private readonly SpringChannel _navPillY;
    private readonly SpringChannel _sidebarWidthSpring;

    private NavSection _activeSection = NavSection.Overview;
    private TimeWindow _activeWindow = TimeWindow.Days7;
    private bool _sidebarCollapsed;
    private bool _manualSidebarOverride;

    private CloudDashboardSnapshot _lastCloudSnap = CloudDashboardSnapshot.Empty;
    private GitHubSnapshot _lastGitHubSnap = GitHubSnapshot.Empty;

    public MainWindow(
        StatsPoller poller,
        SettingsStore? settingsStore = null,
        CloudTelemetryCoordinator? cloudCoord = null,
        GitHubCollector? githubCollector = null)
    {
        InitializeComponent();
        _poller = poller;
        _settingsStore = settingsStore;
        _cloudCoord = cloudCoord;
        _githubCollector = githubCollector;

        ThemeManager.Instance.RegisterWindow(this, BackdropKind.Mica);

        _navPillY = new SpringChannel(0.0, y => ActiveNavPillTransform.Y = y, SpringSpec.Indicator, 0.05, 0.05);
        _sidebarWidthSpring = new SpringChannel(212.0, w => SidebarColumn.Width = new GridLength(Math.Max(58.0, w)), SpringSpec.UiDefault, 0.2, 0.5);

        LocalPanel.AttachPoller(_poller);

        TimeWindowSegmented.SetItems("Today", "7d", "30d", "All");
        TimeWindowSegmented.SelectIndex(1, raiseEvent: false);
        TimeWindowSegmented.SelectionChanged += idx =>
        {
            _activeWindow = idx switch
            {
                0 => TimeWindow.Today,
                1 => TimeWindow.Days7,
                2 => TimeWindow.Days30,
                _ => TimeWindow.AllTime
            };
            RenderCloudAndGitHub();
        };

        OverviewPanel.NavigateRequested += sec => NavigateTo(sec);
        CloudPanel.ImportCursorCsvRequested += () =>
        {
            if (_settingsStore != null && _cloudCoord != null)
                SettingsOverlay.TriggerCursorCsvImport(_settingsStore, _cloudCoord);
        };
        GitHubPanel.RefreshRequested += async () =>
        {
            if (_githubCollector != null)
                await _githubCollector.RefreshAsync();
        };

        WireCommands();

        _poller.SnapshotUpdated += snap => Dispatcher.BeginInvoke(new Action(() => OnLocalSnapshot(snap)));
        if (_cloudCoord != null)
        {
            _lastCloudSnap = _cloudCoord.Latest;
            _cloudCoord.SnapshotUpdated += snap => Dispatcher.BeginInvoke(new Action(() =>
            {
                _lastCloudSnap = snap;
                RenderCloudAndGitHub();
            }));
        }
        if (_githubCollector != null)
        {
            _lastGitHubSnap = _githubCollector.Latest;
            _githubCollector.SnapshotUpdated += snap => Dispatcher.BeginInvoke(new Action(() =>
            {
                _lastGitHubSnap = snap;
                RenderCloudAndGitHub();
            }));
        }

        ApplySection(animate: false);
        RenderCloudAndGitHub();
    }

    public static string FormatCount(long n) => Formatters.FormatCount(n);

    public void NavigateTo(NavSection section)
    {
        _activeSection = section;
        ApplySection(animate: true);
    }

    public void OpenSettings()
    {
        if (_settingsStore != null && _cloudCoord != null)
            SettingsOverlay.Open(_settingsStore, _cloudCoord);
    }

    protected override void OnClosing(CancelEventArgs e)
    {
        e.Cancel = true;
        Hide();
    }

    private void WireCommands()
    {
        CommandBindings.Add(new CommandBinding(NavCommand, (_, args) =>
        {
            if (args.Parameter is string s && Enum.TryParse<NavSection>(s, out var sec))
                NavigateTo(sec);
        }));
        CommandBindings.Add(new CommandBinding(ToggleSidebarCommand, (_, _) =>
        {
            _manualSidebarOverride = true;
            SetSidebarCollapsed(!_sidebarCollapsed, animate: true);
        }));
        CommandBindings.Add(new CommandBinding(OpenSettingsCommand, (_, _) => OpenSettings()));
        CommandBindings.Add(new CommandBinding(RefreshCommand, async (_, _) => await RefreshAllAsync()));
        CommandBindings.Add(new CommandBinding(ToggleMiniBarCommand, (_, _) => (System.Windows.Application.Current as App)?.ToggleMiniBar()));
        CommandBindings.Add(new CommandBinding(EscapeCommand, (_, _) =>
        {
            if (SettingsOverlay.Visibility == Visibility.Visible)
                SettingsOverlay.Dismiss();
        }));
    }

    private void NavOverview_Click(object sender, RoutedEventArgs e) => NavigateTo(NavSection.Overview);
    private void NavLocal_Click(object sender, RoutedEventArgs e) => NavigateTo(NavSection.Local);
    private void NavCloud_Click(object sender, RoutedEventArgs e) => NavigateTo(NavSection.Cloud);
    private void NavGitHub_Click(object sender, RoutedEventArgs e) => NavigateTo(NavSection.GitHub);
    private void SettingsButton_Click(object sender, RoutedEventArgs e) => OpenSettings();
    private void MiniBarButton_Click(object sender, RoutedEventArgs e) => (System.Windows.Application.Current as App)?.ToggleMiniBar();

    private async void RefreshButton_Click(object sender, RoutedEventArgs e) => await RefreshAllAsync();

    private async System.Threading.Tasks.Task RefreshAllAsync()
    {
        var t1 = _poller.PollOnceAsync();
        var t2 = _cloudCoord != null ? _cloudCoord.RefreshAsync() : System.Threading.Tasks.Task.CompletedTask;
        var t3 = _githubCollector != null ? _githubCollector.RefreshAsync() : System.Threading.Tasks.Task.CompletedTask;
        await System.Threading.Tasks.Task.WhenAll(t1, t2, t3);
    }

    private void SidebarToggle_Click(object sender, RoutedEventArgs e)
    {
        _manualSidebarOverride = true;
        SetSidebarCollapsed(!_sidebarCollapsed, animate: true);
    }

    private void MainWindow_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        if (_manualSidebarOverride) return;
        bool shouldCollapse = ActualWidth < 940;
        if (shouldCollapse != _sidebarCollapsed)
            SetSidebarCollapsed(shouldCollapse, animate: true);
    }

    private void SetSidebarCollapsed(bool collapsed, bool animate)
    {
        _sidebarCollapsed = collapsed;
        double targetW = collapsed ? 64.0 : 212.0;
        if (animate) _sidebarWidthSpring.SetTarget(targetW, SpringSpec.UiDefault);
        else _sidebarWidthSpring.SetImmediate(targetW);

        var vis = collapsed ? Visibility.Collapsed : Visibility.Visible;
        BrandTitleGroup.Visibility = vis;
        NavOverviewLabel.Visibility = vis;
        NavLocalLabel.Visibility = vis;
        NavCloudLabel.Visibility = vis;
        NavGitHubLabel.Visibility = vis;
        SidebarStatusCard.Visibility = vis;
    }

    private void ApplySection(bool animate)
    {
        OverviewPanel.Visibility = _activeSection == NavSection.Overview ? Visibility.Visible : Visibility.Collapsed;
        LocalPanel.Visibility = _activeSection == NavSection.Local ? Visibility.Visible : Visibility.Collapsed;
        CloudPanel.Visibility = _activeSection == NavSection.Cloud ? Visibility.Visible : Visibility.Collapsed;
        GitHubPanel.Visibility = _activeSection == NavSection.GitHub ? Visibility.Visible : Visibility.Collapsed;

        // TimeWindow segmented picker applies to Overview, Cloud, and GitHub (Local is real-time)
        TimeWindowSegmented.Visibility = _activeSection == NavSection.Local ? Visibility.Collapsed : Visibility.Visible;

        (PageTitleText.Text, PageSubtitleText.Text) = _activeSection switch
        {
            NavSection.Local => ("Local LLMs & Training", "Live ServerPC inference slots, LoRA training & saved loss history"),
            NavSection.Cloud => ("Cloud AI Usage", "Cursor, Antigravity, and Gemini token breakdown"),
            NavSection.GitHub => ("GitHub Activity", "Pushes, commits & pull requests across repositories"),
            _ => ("Overview", "Unified Local vs. Cloud token share, streaks & GitHub pulse")
        };

        var buttons = new[] { NavOverviewButton, NavLocalButton, NavCloudButton, NavGitHubButton };
        int idx = (int)_activeSection;
        for (int i = 0; i < buttons.Length; i++)
        {
            bool active = i == idx;
            buttons[i].FontWeight = active ? FontWeights.SemiBold : FontWeights.Medium;
            buttons[i].SetResourceReference(Control.ForegroundProperty, active ? "TextPrimary" : "TextSecondary");
        }

        double pillTargetY = idx * 40.0;
        if (animate) _navPillY.SetTarget(pillTargetY, SpringSpec.Indicator);
        else _navPillY.SetImmediate(pillTargetY);
    }

    private void OnLocalSnapshot(StatsSnapshot s)
    {
        LocalPanel.RenderSnapshot(s);

        if (s.ActiveSlots > 0)
        {
            SidebarLocalBadge.Visibility = Visibility.Visible;
            SidebarLocalBadgeText.Text = $"{s.ActiveSlots}/{s.MaxSlots}";
        }
        else
        {
            SidebarLocalBadge.Visibility = Visibility.Collapsed;
        }

        var trainState = (s.TrainingStatus?.State ?? "idle").Trim().ToLowerInvariant();
        bool isTraining = trainState == "running" || trainState == "evaluating";
        bool hostReachable = (s.Source ?? "").StartsWith("serverpc", StringComparison.OrdinalIgnoreCase);

        if (s.QuietHours)
        {
            SideDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "SignalWarning");
            SideServerText.Text = "Quiet Hours";
        }
        else if (isTraining)
        {
            SideDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "AccentPrimary");
            SideServerText.Text = "ServerPC Training";
        }
        else if (s.ServerOnline)
        {
            SideDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "SignalLocal");
            SideServerText.Text = "ServerPC Online";
        }
        else if (hostReachable)
        {
            SideDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "SignalWarning");
            SideServerText.Text = "Ollama Paused";
        }
        else
        {
            SideDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "SignalDanger");
            SideServerText.Text = "ServerPC Offline";
        }

        SideLiveMetrics.Text = $"{s.ActiveSlots}/{s.MaxSlots} slots · {s.CurrentTps:0.0} t/s";
        SideGpuMetrics.Text = s.Gpu.Available ? $"GPU {s.Gpu.UtilizationPct}% · {s.Gpu.TempC:0.#}°C" : "GPU unavailable";
    }

    private void RenderCloudAndGitHub()
    {
        OverviewPanel.Render(_lastCloudSnap, _lastGitHubSnap, _activeWindow);
        CloudPanel.Render(_lastCloudSnap, _activeWindow);
        GitHubPanel.Render(_lastGitHubSnap, _activeWindow, _lastCloudSnap);
    }
}

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed class LanStatsServer : IDisposable
{
    public const int DefaultPort = 11435;
    internal const int MaxRequestBytes = 512 * 1024;
    internal const int MaxSampleBodyBytes = 64 * 1024;
    private const string DefaultPrewarmModel = "qwen4-35b-a3b:iq4xs";

    private readonly TelemetryStore _store;
    private readonly int _port;
    private readonly bool _enableBackgroundServices;
    private readonly HttpClient _http = new() { Timeout = TimeSpan.FromSeconds(2) };
    private readonly CancellationTokenSource _cts = new();
    private TcpListener? _listener;
    private readonly object _sampleWriteLock = new();

    internal string? SampleInboxPathOverride { get; set; }
    internal bool BackgroundServicesEnabled => _enableBackgroundServices;
    internal int BoundPort => (_listener?.LocalEndpoint as IPEndPoint)?.Port ?? _port;

    private GpuInfo _latestGpu = new();
    private List<OllamaModelInfo> _latestModels = new();
    private bool _ollamaOnline;

    private const string TrainingStatusPath = @"A:\qwen4-lora\state\training-status.json";
    private const string ContinuousModePath = @"A:\qwen4-lora\state\continuous-mode.json";
    private const string ContinuousMetricsPath = @"A:\qwen4-lora\state\continuous-metrics.json";
    private const string StopFlagPath = @"A:\qwen4-lora\state\stop-requested.flag";
    private const string ActiveModelPath = @"A:\qwen4-lora\state\active-model.json";
    private const string TrainingScriptPath = @"A:\qwen4-lora\run-training.ps1";
    private const string TrainingWorkDir = @"A:\qwen4-lora";
    private const string TrainingLogsDir = @"A:\qwen4-lora\logs";
    private readonly object _trainLock = new();
    private readonly LossHistoryStore _lossHistory = new(isServerHost: true);
    private int _launchedTrainPid;

    public LossHistoryStore LossHistory => _lossHistory;
    private static readonly JsonSerializerOptions _jsonOpts = new()
    {
        PropertyNameCaseInsensitive = true,
        NumberHandling = JsonNumberHandling.AllowReadingFromString
    };

    public LanStatsServer(TelemetryStore store, int port = DefaultPort, bool enableBackgroundServices = true)
    {
        _store = store;
        _port = port;
        _enableBackgroundServices = enableBackgroundServices;
    }

    public bool IsRunning => _listener != null;

    public void Start()
    {
        try
        {
            _listener = new TcpListener(IPAddress.Any, _port);
            _listener.Start();
            _ = Task.Run(() => AcceptLoopAsync(_cts.Token));
        }
        catch
        {
            _listener = null;
        }
        if (_enableBackgroundServices)
        {
            _ = Task.Run(() => HardwarePollLoopAsync(_cts.Token));
            _ = Task.Run(() => AutoResumeContinuousIfArmedAsync(_cts.Token));
        }
    }

    private static (bool Enabled, string PauseReason) ReadContinuousModeState()
    {
        try
        {
            if (!File.Exists(ContinuousModePath)) return (false, "");
            using var doc = JsonDocument.Parse(File.ReadAllText(ContinuousModePath, Encoding.UTF8));
            bool enabled = doc.RootElement.TryGetProperty("continuousEnabled", out var ce)
                && (ce.ValueKind == JsonValueKind.True || ce.ValueKind == JsonValueKind.False)
                && ce.GetBoolean();
            string reason = doc.RootElement.TryGetProperty("pauseReason", out var pr) && pr.ValueKind == JsonValueKind.String
                ? (pr.GetString() ?? "")
                : "";
            return (enabled, reason);
        }
        catch { }
        return (false, "");
    }

    private static bool ReadContinuousModeEnabled() => ReadContinuousModeState().Enabled;

    private static void WriteContinuousModeEnabled(bool enabled)
    {
        try
        {
            var dir = Path.GetDirectoryName(ContinuousModePath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            var json = JsonSerializer.Serialize(new
            {
                continuousEnabled = enabled,
                updatedUtc = DateTimeOffset.UtcNow.ToString("o")
            }, new JsonSerializerOptions { WriteIndented = true });
            var tmp = ContinuousModePath + ".tmp";
            File.WriteAllText(tmp, json, new UTF8Encoding(false));
            File.Move(tmp, ContinuousModePath, overwrite: true);
        }
        catch { }
    }

    private async Task AutoResumeContinuousIfArmedAsync(CancellationToken ct)
    {
        try
        {
            await Task.Delay(4000, ct);
            // Wait up to 30s for drive A:\ to come online after ServerPC cold reboot
            for (int i = 0; i < 13 && !ct.IsCancellationRequested; i++)
            {
                if (File.Exists(TrainingScriptPath)) break;
                await Task.Delay(2000, ct);
            }
            if (ct.IsCancellationRequested) return;
            var (contEnabled, pauseReason) = ReadContinuousModeState();
            if (!contEnabled) return;
            if (string.Equals(pauseReason, "max_consecutive_rejections", StringComparison.OrdinalIgnoreCase)) return;
            if (File.Exists(StopFlagPath)) return;
            var cur = ReadTrainingStatus();
            if (string.Equals(cur.State, "paused_rejections", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(cur.LoopHealth, "paused_rejections", StringComparison.OrdinalIgnoreCase))
                return;
            int pid = cur.Pid ?? 0;
            bool alive = pid > 0 && IsProcessAlive(pid);
            if (!alive && !(_launchedTrainPid > 0 && IsProcessAlive(_launchedTrainPid)))
            {
                HandleTrainStart(autoResume: true);
            }
        }
        catch { }
    }

    public StatsSnapshot GetSnapshot()
    {
        var trainingStatus = ReadTrainingStatus();
        var trainState = (trainingStatus.State ?? "idle").Trim().ToLowerInvariant();
        bool isTrainingActive = trainState == "running" || trainState == "evaluating";
        bool serverOnline = _ollamaOnline || isTrainingActive;
        var snap = _store.BuildSnapshot("serverpc-host", Environment.MachineName, serverOnline, _latestGpu, _latestModels);
        snap.TrainingStatus = trainingStatus;
        _lossHistory.IngestTrainingStatus(snap.TrainingStatus);
        return snap;
    }

    private TrainingStatus ReadTrainingStatus()
    {
        TrainingStatus status = new();
        try
        {
            if (File.Exists(TrainingStatusPath))
            {
                using var fs = new FileStream(TrainingStatusPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                using var sr = new StreamReader(fs, Encoding.UTF8);
                var raw = sr.ReadToEnd();
                if (!string.IsNullOrWhiteSpace(raw))
                {
                    status = ParseTrainingStatusTolerant(raw);
                }
            }
        }
        catch { }

        NormalizeTrainingStatus(status);

        bool isActiveState = string.Equals(status.State, "running", StringComparison.OrdinalIgnoreCase)
            || string.Equals(status.State, "evaluating", StringComparison.OrdinalIgnoreCase);

        if (isActiveState)
        {
            int pid = status.Pid ?? 0;
            if (pid > 0 && !IsProcessAlive(pid))
            {
                if (_launchedTrainPid > 0 && IsProcessAlive(_launchedTrainPid))
                {
                    status.Pid = _launchedTrainPid;
                }
                else
                {
                    status.State = "stopped";
                    status.Pid = 0;
                    isActiveState = false;
                }
            }
        }

        if (isActiveState && !string.IsNullOrWhiteSpace(status.StartedUtc) &&
            DateTimeOffset.TryParse(
                status.StartedUtc,
                CultureInfo.InvariantCulture,
                DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal,
                out var startedDto))
        {
            status.ElapsedSec = Math.Max(0, (int)(DateTimeOffset.UtcNow - startedDto).TotalSeconds);
        }

        if (isActiveState || status.LogTail.Count == 0)
        {
            var freshTail = ReadNewestTrainingLogTail(16);
            if (freshTail.Count > 0) status.LogTail = freshTail;
        }

        // Hydrate Artificial Analysis Intelligence Index scores from latest report if absent in status file
        if (!status.BaseIntelligenceScore.HasValue || !status.CurrentIntelligenceScore.HasValue)
        {
            HydrateIntelligenceScores(status);
        }
        // Hydrate cumulative batches/steps and latest candidate version from continuous-metrics.json if missing
        try
        {
            const string metricsPath = @"A:\qwen4-lora\state\continuous-metrics.json";
            if ((status.GlobalStep == 0 || status.CompletedRounds == 0 || status.HighestVersionNum == 0) && File.Exists(metricsPath))
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(metricsPath, Encoding.UTF8));
                var r = doc.RootElement;
                if (status.GlobalStep == 0 && r.TryGetProperty("globalStep", out var gs) && gs.TryGetInt32(out var gsv)) status.GlobalStep = gsv;
                if (status.CompletedRounds == 0 && r.TryGetProperty("round", out var rd) && rd.TryGetInt32(out var rdv)) status.CompletedRounds = rdv;
                if (status.HighestVersionNum == 0 && r.TryGetProperty("highestVersionNum", out var hv) && hv.TryGetInt32(out var hvv)) status.HighestVersionNum = hvv;
            }
        }
        catch { }

        status.ContinuousEnabled = ReadContinuousModeEnabled();
        status.StopRequested = File.Exists(StopFlagPath);
        if (File.Exists(ActiveModelPath))
        {
            try
            {
                using var amDoc = JsonDocument.Parse(File.ReadAllText(ActiveModelPath, Encoding.UTF8));
                var r = amDoc.RootElement;
                if (r.TryGetProperty("version", out var v) && v.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(v.GetString()))
                    status.ActiveVersion = v.GetString()!;
                if (r.TryGetProperty("digest", out var d) && d.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(d.GetString()))
                    status.ActiveModelDigest = d.GetString()!;
                if (!status.LiveTestingLoss.HasValue && r.TryGetProperty("testingLoss", out var tl) && tl.TryGetDouble(out var tlv) && double.IsFinite(tlv))
                    status.LiveTestingLoss = tlv;
            }
            catch { }
        }

        return status;
    }

    private static void HydrateIntelligenceScores(TrainingStatus status)
    {
        const string intelPath = @"A:\qwen4-lora\reports\intelligence_latest.json";
        try
        {
            if (!File.Exists(intelPath)) return;
            using var doc = JsonDocument.Parse(File.ReadAllText(intelPath, Encoding.UTF8));
            var root = doc.RootElement;
            if (!status.BaseIntelligenceScore.HasValue && root.TryGetProperty("baseIntelligenceScore", out var b) && b.TryGetDouble(out var bv))
                status.BaseIntelligenceScore = Math.Round(bv, 1);
            if (!status.CurrentIntelligenceScore.HasValue && root.TryGetProperty("currentIntelligenceScore", out var c) && c.TryGetDouble(out var cv))
                status.CurrentIntelligenceScore = Math.Round(cv, 1);
            if (status.IntelligenceBreakdown == null && root.TryGetProperty("intelligenceBreakdown", out var br) && br.ValueKind == JsonValueKind.Object)
            {
                status.IntelligenceBreakdown = new IntelligenceBreakdown
                {
                    Coding = br.TryGetProperty("coding", out var c1) && c1.TryGetDouble(out var v1) ? Math.Round(v1, 1) : 0,
                    KnowledgeWork = br.TryGetProperty("knowledgeWork", out var c2) && c2.TryGetDouble(out var v2) ? Math.Round(v2, 1) : 0,
                    Science = br.TryGetProperty("science", out var c3) && c3.TryGetDouble(out var v3) ? Math.Round(v3, 1) : 0,
                    General = br.TryGetProperty("general", out var c4) && c4.TryGetDouble(out var v4) ? Math.Round(v4, 1) : 0
                };
            }
        }
        catch { }
    }

    internal static TrainingStatus ParseTrainingStatusTolerant(string raw)
    {
        var s = new TrainingStatus();
        using var doc = JsonDocument.Parse(raw);
        var root = doc.RootElement;
        if (root.ValueKind != JsonValueKind.Object) return s;

        bool TryProp(string name, out JsonElement el)
        {
            if (root.TryGetProperty(name, out el)) return true;
            foreach (var p in root.EnumerateObject())
            {
                if (string.Equals(p.Name, name, StringComparison.OrdinalIgnoreCase))
                {
                    el = p.Value;
                    return true;
                }
            }
            el = default;
            return false;
        }

        string GetStr(string name, string def = "")
        {
            if (!TryProp(name, out var el) || el.ValueKind == JsonValueKind.Null) return def;
            return el.ValueKind == JsonValueKind.String ? (el.GetString() ?? def) : el.ToString();
        }

        int? GetInt(string name)
        {
            if (!TryProp(name, out var el) || el.ValueKind == JsonValueKind.Null) return null;
            if (el.ValueKind == JsonValueKind.Number)
            {
                if (el.TryGetInt32(out var iv)) return iv;
                if (el.TryGetDouble(out var dv) && double.IsFinite(dv)) return (int)Math.Round(dv);
            }
            else if (el.ValueKind == JsonValueKind.String && double.TryParse(el.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var sv) && double.IsFinite(sv))
            {
                return (int)Math.Round(sv);
            }
            return null;
        }

        double? GetDbl(string name)
        {
            if (!TryProp(name, out var el) || el.ValueKind == JsonValueKind.Null) return null;
            if (el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out var dv) && double.IsFinite(dv)) return dv;
            if (el.ValueKind == JsonValueKind.String && double.TryParse(el.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var sv) && double.IsFinite(sv)) return sv;
            return null;
        }

        List<double> GetDblList(string name)
        {
            var list = new List<double>();
            if (!TryProp(name, out var el) || el.ValueKind != JsonValueKind.Array) return list;
            foreach (var item in el.EnumerateArray())
            {
                if (item.ValueKind == JsonValueKind.Number && item.TryGetDouble(out var d) && double.IsFinite(d))
                    list.Add(d);
            }
            return list;
        }

        List<string> GetStrList(string name)
        {
            var list = new List<string>();
            if (!TryProp(name, out var el) || el.ValueKind != JsonValueKind.Array) return list;
            foreach (var item in el.EnumerateArray())
            {
                var txt = item.ValueKind == JsonValueKind.String ? item.GetString() : (item.ValueKind == JsonValueKind.Null ? null : item.ToString());
                if (!string.IsNullOrWhiteSpace(txt)) list.Add(txt);
            }
            return list;
        }

        bool GetBool(string name, bool def = false)
        {
            if (!TryProp(name, out var el) || el.ValueKind == JsonValueKind.Null) return def;
            if (el.ValueKind == JsonValueKind.True) return true;
            if (el.ValueKind == JsonValueKind.False) return false;
            if (el.ValueKind == JsonValueKind.String && bool.TryParse(el.GetString(), out var b)) return b;
            return def;
        }

        List<int> GetIntList(string name)
        {
            var list = new List<int>();
            if (!TryProp(name, out var el) || el.ValueKind != JsonValueKind.Array) return list;
            foreach (var item in el.EnumerateArray())
            {
                if (item.ValueKind == JsonValueKind.Number && item.TryGetInt32(out var iv)) list.Add(iv);
            }
            return list;
        }

        s.State = GetStr("state", "idle");
        s.Stage = GetStr("stage");
        s.StageDetail = GetStr("stageDetail");
        s.StageIndex = GetInt("stageIndex") ?? 0;
        s.StageTotal = GetInt("stageTotal") ?? 5;
        s.StartedUtc = GetStr("startedUtc");
        s.UpdatedUtc = GetStr("updatedUtc");
        s.ElapsedSec = GetInt("elapsedSec") ?? 0;
        s.EtaSec = GetInt("etaSec");
        s.Step = GetInt("step") ?? 0;
        s.TotalSteps = GetInt("totalSteps") ?? 0;
        s.Epoch = GetDbl("epoch") ?? 0;
        s.TotalEpochs = GetDbl("totalEpochs") ?? 0;
        s.ProgressPct = GetDbl("progressPct") ?? 0;
        s.Loss = GetDbl("loss");
        s.StartLoss = GetDbl("startLoss");
        s.BestLoss = GetDbl("bestLoss");
        s.EvalLoss = GetDbl("evalLoss");
        s.LearningRate = GetDbl("learningRate");
        s.GradNorm = GetDbl("gradNorm");
        s.TrainTokensPerSec = GetDbl("trainTokensPerSec") ?? 0;
        s.SamplesPerSec = GetDbl("samplesPerSec") ?? 0;
        s.LossHistory = GetDblList("lossHistory");
        s.EvalLossHistory = GetDblList("evalLossHistory");
        s.DatasetRows = GetInt("datasetRows") ?? 0;
        s.HoldoutRows = GetInt("holdoutRows") ?? 0;
        s.AdapterVersion = GetStr("adapterVersion");
        s.BaseModelLabel = GetStr("baseModelLabel");
        s.LoraConfigSummary = GetStr("loraConfigSummary");
        s.DownloadGb = GetDbl("downloadGb") ?? 0;
        s.DownloadTotalGb = GetDbl("downloadTotalGb") ?? 0;
        s.BaselineScore = GetDbl("baselineScore");
        s.BaseIntelligenceScore = GetDbl("baseIntelligenceScore");
        s.CurrentIntelligenceScore = GetDbl("currentIntelligenceScore");
        if (TryProp("intelligenceBreakdown", out var ib) && ib.ValueKind == JsonValueKind.Object)
        {
            s.IntelligenceBreakdown = new IntelligenceBreakdown
            {
                Coding = ib.TryGetProperty("coding", out var c1) && c1.TryGetDouble(out var v1) ? Math.Round(v1, 1) : 0,
                KnowledgeWork = ib.TryGetProperty("knowledgeWork", out var c2) && c2.TryGetDouble(out var v2) ? Math.Round(v2, 1) : 0,
                Science = ib.TryGetProperty("science", out var c3) && c3.TryGetDouble(out var v3) ? Math.Round(v3, 1) : 0,
                General = ib.TryGetProperty("general", out var c4) && c4.TryGetDouble(out var v4) ? Math.Round(v4, 1) : 0
            };
        }
        s.LogTail = GetStrList("logTail");
        s.LastResult = GetStr("lastResult");
        s.LastScore = GetDbl("lastScore");
        s.ActiveVersion = GetStr("activeVersion", "base");
        s.Pid = GetInt("pid") ?? 0;
        s.ContinuousEnabled = GetBool("continuousEnabled", false);
        s.StopRequested = GetBool("stopRequested", false);
        s.Round = GetInt("round") ?? 0;
        s.PromotedCount = GetInt("promotedCount") ?? 0;
        s.ImprovedSincePromote = GetInt("improvedSincePromote") ?? 0;
        s.TestingLoss = GetDbl("testingLoss");
        s.BaseTestingLoss = GetDbl("baseTestingLoss");
        s.BestTestingLoss = GetDbl("bestTestingLoss");
        s.LiveTestingLoss = GetDbl("liveTestingLoss");
        s.FreshTestingLoss = GetDbl("freshTestingLoss");
        s.MicroTestingLoss = GetDbl("microTestingLoss");
        s.TestingLossCi95 = GetDbl("testingLossCi95");
        s.TestingLossPairedSe = GetDbl("testingLossPairedSe");
        s.TestingLossPairedZ = GetDbl("testingLossPairedZ");
        s.AnchorFreshDrift = GetDbl("anchorFreshDrift");
        s.AnchorFreshDriftEma = GetDbl("anchorFreshDriftEma");
        s.AuditTestingLoss = GetDbl("auditTestingLoss");
        s.LiveAuditTestingLoss = GetDbl("liveAuditTestingLoss");
        s.AuditPairedSe = GetDbl("auditPairedSe");
        s.AuditPairedZ = GetDbl("auditPairedZ");
        s.EvalSchemaVersion = GetInt("evalSchemaVersion") ?? 1;
        if (TryProp("testingLossCategories", out var catEl) && catEl.ValueKind == JsonValueKind.Object)
        {
            var catMap = new Dictionary<string, TestingLossCategoryModel>(StringComparer.OrdinalIgnoreCase);
            foreach (var prop in catEl.EnumerateObject())
            {
                if (prop.Value.ValueKind != JsonValueKind.Object) continue;
                try
                {
                    var cm = JsonSerializer.Deserialize<TestingLossCategoryModel>(prop.Value.GetRawText());
                    if (cm != null)
                    {
                        if (string.IsNullOrWhiteSpace(cm.Category)) cm.Category = prop.Name;
                        catMap[prop.Name] = cm;
                    }
                }
                catch { }
            }
            s.TestingLossCategories = catMap;
        }
        s.TestingLossHistory = GetDblList("testingLossHistory");
        s.TestingLossStepIndices = GetIntList("testingLossStepIndices");
        s.LossStepIndices = GetIntList("lossStepIndices");
        s.LossHistoryStartStep = GetInt("lossHistoryStartStep") ?? 0;
        s.GlobalStep = GetInt("globalStep") ?? 0;
        s.CompletedRounds = GetInt("completedRounds") ?? 0;
        s.HighestVersionNum = GetInt("highestVersionNum") ?? 0;
        s.CandidateVersion = GetStr("candidateVersion");
        s.ConsecutiveRejections = GetInt("consecutiveRejections") ?? 0;
        s.MaxConsecutiveRejections = GetInt("maxConsecutiveRejections") ?? 3;
        s.LoopHealth = GetStr("loopHealth");
        if (TryProp("diskWarnings", out var dwEl) && dwEl.ValueKind == JsonValueKind.Array)
        {
            var dw = new List<string>();
            foreach (var item in dwEl.EnumerateArray())
                if (item.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(item.GetString()))
                    dw.Add(item.GetString()!);
            s.DiskWarnings = dw;
        }
        if (TryProp("aaProbeDelta", out var aaEl) && aaEl.ValueKind == JsonValueKind.Object)
        {
            try { s.AaProbeDelta = JsonSerializer.Deserialize<AaProbeDeltaModel>(aaEl.GetRawText()); }
            catch { s.AaProbeDelta = null; }
        }
        s.TestRows = GetInt("testRows") ?? 0;
        s.DiskFreedGb = GetDbl("diskFreedGb") ?? 0;
        s.OllamaQwenTags = GetInt("ollamaQwenTags") ?? 1;
        s.ActiveModelDigest = GetStr("activeModelDigest");
        s.WeightDecay = GetDbl("weightDecay");
        s.RoundSteps = GetInt("roundSteps");
        s.ReuseFraction = GetDbl("reuseFraction");
        if (TryProp("fit", out var fitEl) && fitEl.ValueKind == JsonValueKind.Object)
        {
            try
            {
                s.Fit = JsonSerializer.Deserialize<FitStatusModel>(fitEl.GetRawText());
            }
            catch { s.Fit = null; }
        }
        if (TryProp("fitTimeline", out var ftEl) && ftEl.ValueKind == JsonValueKind.Array)
        {
            var list = new List<FitTimelinePointModel>();
            foreach (var item in ftEl.EnumerateArray())
            {
                if (item.ValueKind != JsonValueKind.Object) continue;
                try
                {
                    var pt = JsonSerializer.Deserialize<FitTimelinePointModel>(item.GetRawText());
                    if (pt != null && !string.IsNullOrWhiteSpace(pt.State))
                    {
                        pt.Confidence = Math.Clamp(pt.Confidence, 0.0, 1.0);
                        list.Add(pt);
                    }
                }
                catch { }
            }
            s.FitTimeline = list;
        }
        return s;
    }

    internal static void NormalizeTrainingStatus(TrainingStatus status)
    {
        status.State ??= "idle";
        status.Stage ??= "";
        status.StageDetail ??= "";
        if (status.StageTotal <= 0) status.StageTotal = 5;
        status.StartedUtc ??= "";
        status.UpdatedUtc ??= "";
        status.AdapterVersion ??= "";
        status.BaseModelLabel ??= "";
        status.LoraConfigSummary ??= "";
        status.LastResult ??= "";
        status.ActiveVersion = string.IsNullOrWhiteSpace(status.ActiveVersion) ? "base" : status.ActiveVersion;
        status.ActiveModelDigest ??= "";
        status.LossHistory ??= new List<double>();
        status.EvalLossHistory ??= new List<double>();
        status.TestingLossHistory ??= new List<double>();
        status.TestingLossStepIndices ??= new List<int>();
        status.TestingLossCategories ??= new Dictionary<string, TestingLossCategoryModel>();
        status.LogTail ??= new List<string>();
        status.FitTimeline ??= new List<FitTimelinePointModel>();
        if (status.Fit != null)
        {
            status.Fit.State = string.IsNullOrWhiteSpace(status.Fit.State) ? "warming_up" : status.Fit.State;
            status.Fit.Severity = string.IsNullOrWhiteSpace(status.Fit.Severity) ? "neutral" : status.Fit.Severity;
            status.Fit.Explanation ??= "";
            status.Fit.Confidence = Math.Clamp(status.Fit.Confidence, 0.0, 1.0);
        }
    }

    private static List<string> ReadNewestTrainingLogTail(int maxLines = 16)
    {
        var result = new List<string>();
        try
        {
            if (!Directory.Exists(TrainingLogsDir)) return result;

            FileInfo? newest = null;
            foreach (var path in Directory.EnumerateFiles(TrainingLogsDir, "train-*.log"))
            {
                var fi = new FileInfo(path);
                if (newest == null || fi.LastWriteTimeUtc > newest.LastWriteTimeUtc)
                {
                    newest = fi;
                }
            }

            if (newest == null || newest.Length == 0) return result;

            using var fs = new FileStream(newest.FullName, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            const long maxTailBytes = 32 * 1024;
            bool seeked = fs.Length > maxTailBytes;
            if (seeked)
            {
                fs.Seek(-maxTailBytes, SeekOrigin.End);
            }

            using var sr = new StreamReader(fs, Encoding.UTF8, detectEncodingFromByteOrderMarks: !seeked);
            if (seeked)
            {
                _ = sr.ReadLine(); // Discard partial line after seek
            }

            var queue = new Queue<string>(maxLines + 1);
            string? line;
            while ((line = sr.ReadLine()) != null)
            {
                var trimmed = line.TrimEnd('\r', '\n');
                if (string.IsNullOrWhiteSpace(trimmed)) continue;
                if (queue.Count >= maxLines) queue.Dequeue();
                queue.Enqueue(trimmed);
            }
            result.AddRange(queue);
        }
        catch { }
        return result;
    }

    private static void SweepLingeringTrainingPython()
    {
        try
        {
            const string script =
                "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" -ErrorAction SilentlyContinue | " +
                "Where-Object { $_.CommandLine -and $_.CommandLine.IndexOf('A:\\qwen4-lora\\scripts\\', [System.StringComparison]::OrdinalIgnoreCase) -ge 0 } | " +
                "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }";
            var encoded = Convert.ToBase64String(Encoding.Unicode.GetBytes(script));
            var psi = new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand {encoded}",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            using var p = Process.Start(psi);
            p?.WaitForExit(5000);
        }
        catch { }
    }

    private static void WriteTrainingStatusFile(TrainingStatus status)
    {
        try
        {
            var dir = Path.GetDirectoryName(TrainingStatusPath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            var json = JsonSerializer.Serialize(status, new JsonSerializerOptions { WriteIndented = true });
            var tmp = TrainingStatusPath + ".monitor.tmp";
            File.WriteAllText(tmp, json, new UTF8Encoding(false));
            File.Move(tmp, TrainingStatusPath, overwrite: true);
        }
        catch { }
    }

    private static bool IsProcessAlive(int pid)
    {
        if (pid <= 0) return false;
        try
        {
            using var p = Process.GetProcessById(pid);
            return !p.HasExited;
        }
        catch
        {
            return false;
        }
    }

    internal (string HttpStatus, string JsonBody) HandleTrainStart(bool autoResume = false)
    {
        lock (_trainLock)
        {
            var current = ReadTrainingStatus();
            int existingPid = current.Pid ?? 0;
            bool isRunning = (string.Equals(current.State, "running", StringComparison.OrdinalIgnoreCase)
                              || string.Equals(current.State, "evaluating", StringComparison.OrdinalIgnoreCase))
                             && existingPid > 0 && IsProcessAlive(existingPid);

            if (!isRunning && _launchedTrainPid > 0 && IsProcessAlive(_launchedTrainPid))
            {
                isRunning = true;
                existingPid = _launchedTrainPid;
            }

            if (isRunning)
            {
                WriteContinuousModeEnabled(true);
                return ("409 Conflict", JsonSerializer.Serialize(new { ok = false, error = "Training already running", pid = existingPid }));
            }

            if (!File.Exists(TrainingScriptPath))
            {
                return ("404 Not Found", JsonSerializer.Serialize(new { ok = false, error = $"Training script not found: {TrainingScriptPath}" }));
            }

            try
            {
                WriteContinuousModeEnabled(true);
                try { if (File.Exists(StopFlagPath)) File.Delete(StopFlagPath); } catch { }

                if (!autoResume && File.Exists(ContinuousMetricsPath))
                {
                    try
                    {
                        using var mdoc = JsonDocument.Parse(File.ReadAllText(ContinuousMetricsPath, Encoding.UTF8));
                        var mr = mdoc.RootElement;
                        double? btl = mr.TryGetProperty("baseTestingLoss", out var p1) && p1.TryGetDouble(out var v1) ? v1 : current.BaseTestingLoss;
                        double? ltl = mr.TryGetProperty("liveTestingLoss", out var p2) && p2.TryGetDouble(out var v2) ? v2 : current.LiveTestingLoss;
                        int pc = mr.TryGetProperty("promotedCount", out var p3) && p3.TryGetInt32(out var v3) ? v3 : current.PromotedCount;
                        double dfg = mr.TryGetProperty("diskFreedGb", out var p4) && p4.TryGetDouble(out var v4) ? v4 : current.DiskFreedGb;
                        int esv = mr.TryGetProperty("evalSchemaVersion", out var p5) && p5.TryGetInt32(out var v5) ? v5 : current.EvalSchemaVersion;
                        double? latl = mr.TryGetProperty("liveAuditTestingLoss", out var p6) && p6.TryGetDouble(out var v6) ? v6 : current.LiveAuditTestingLoss;
                        object? lTaskLosses = mr.TryGetProperty("liveTaskLosses", out var p7) && p7.ValueKind == JsonValueKind.Object
                            ? JsonSerializer.Deserialize<Dictionary<string, double>>(p7.GetRawText())
                            : null;
                        object? lAuditTaskLosses = mr.TryGetProperty("liveAuditTaskLosses", out var p8) && p8.ValueKind == JsonValueKind.Object
                            ? JsonSerializer.Deserialize<Dictionary<string, double>>(p8.GetRawText())
                            : null;
                        var resetObj = new Dictionary<string, object?>
                        {
                            ["round"] = 0,
                            ["globalStep"] = 0,
                            ["evalSchemaVersion"] = esv,
                            ["baseTestingLoss"] = btl,
                            ["liveTestingLoss"] = ltl,
                            ["bestTestingLoss"] = ltl,
                            ["liveTaskLosses"] = lTaskLosses ?? new Dictionary<string, double>(),
                            ["bestTaskLosses"] = lTaskLosses ?? new Dictionary<string, double>(),
                            ["liveAuditTestingLoss"] = latl,
                            ["auditTestingLoss"] = latl,
                            ["liveAuditTaskLosses"] = lAuditTaskLosses ?? new Dictionary<string, double>(),
                            ["improvedSincePromote"] = 0,
                            ["worseStreak"] = 0,
                            ["lossHistory"] = Array.Empty<double>(),
                            ["testingLossHistory"] = Array.Empty<double>(),
                            ["testingLossStepIndices"] = Array.Empty<int>(),
                            ["promotedCount"] = pc,
                            ["diskFreedGb"] = dfg,
                            ["startLoss"] = null,
                            ["bestTrainLoss"] = null,
                            ["currentLr"] = null,
                            ["currentWeightDecay"] = null,
                            ["currentRoundSteps"] = null,
                            ["currentReuseFraction"] = null,
                            ["fit"] = null
                        };
                        var tmpM = ContinuousMetricsPath + ".tmp";
                        File.WriteAllText(tmpM, JsonSerializer.Serialize(resetObj, new JsonSerializerOptions { WriteIndented = true }), new UTF8Encoding(false));
                        File.Move(tmpM, ContinuousMetricsPath, overwrite: true);
                    }
                    catch { }
                }

                var psi = new ProcessStartInfo
                {
                    FileName = "powershell.exe",
                    Arguments = $"-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File \"{TrainingScriptPath}\" -Force -Continuous",
                    WorkingDirectory = Directory.Exists(TrainingWorkDir) ? TrainingWorkDir : Environment.CurrentDirectory,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
                var proc = Process.Start(psi);
                if (proc == null)
                {
                    return ("500 Internal Server Error", "{\"ok\":false,\"error\":\"Failed to start training process\"}");
                }

                _launchedTrainPid = proc.Id;
                var nowIso = DateTimeOffset.UtcNow.ToString("o");
                var next = new TrainingStatus
                {
                    State = "running",
                    Stage = "starting",
                    StageDetail = autoResume ? "Auto-resumed continuous rsLoRA pipeline after ServerPC startup..." : "Launching continuous rsLoRA pipeline...",
                    StageIndex = 1,
                    StageTotal = 5,
                    StartedUtc = nowIso,
                    UpdatedUtc = nowIso,
                    ElapsedSec = 0,
                    EtaSec = null,
                    Step = 0,
                    TotalSteps = 0,
                    Epoch = 0,
                    TotalEpochs = 0,
                    ProgressPct = 0,
                    Loss = null,
                    StartLoss = null,
                    BestLoss = null,
                    EvalLoss = null,
                    LearningRate = null,
                    GradNorm = null,
                    TrainTokensPerSec = 0,
                    SamplesPerSec = 0,
                    LossHistory = new List<double>(),
                    EvalLossHistory = new List<double>(),
                    TestingLoss = current.LiveTestingLoss ?? current.TestingLoss,
                    BaseTestingLoss = current.BaseTestingLoss,
                    BestTestingLoss = current.LiveTestingLoss ?? current.BestTestingLoss,
                    LiveTestingLoss = current.LiveTestingLoss,
                    FreshTestingLoss = current.FreshTestingLoss,
                    MicroTestingLoss = current.MicroTestingLoss,
                    TestingLossCi95 = current.TestingLossCi95,
                    TestingLossPairedSe = current.TestingLossPairedSe,
                    TestingLossPairedZ = current.TestingLossPairedZ,
                    AnchorFreshDrift = current.AnchorFreshDrift,
                    AnchorFreshDriftEma = current.AnchorFreshDriftEma,
                    TestingLossCategories = current.TestingLossCategories ?? new Dictionary<string, TestingLossCategoryModel>(),
                    AuditTestingLoss = current.AuditTestingLoss ?? current.LiveAuditTestingLoss,
                    LiveAuditTestingLoss = current.LiveAuditTestingLoss,
                    AuditPairedSe = current.AuditPairedSe,
                    AuditPairedZ = current.AuditPairedZ,
                    EvalSchemaVersion = current.EvalSchemaVersion,
                    TestingLossHistory = new List<double>(),
                    TestingLossStepIndices = new List<int>(),
                    TestRows = current.TestRows,
                    PromotedCount = current.PromotedCount,
                    DiskFreedGb = current.DiskFreedGb,
                    OllamaQwenTags = current.OllamaQwenTags > 0 ? current.OllamaQwenTags : 1,
                    ActiveModelDigest = current.ActiveModelDigest ?? "",
                    ContinuousEnabled = true,
                    StopRequested = false,
                    DatasetRows = 0,
                    HoldoutRows = current.HoldoutRows,
                    AdapterVersion = "",
                    BaseModelLabel = "",
                    LoraConfigSummary = "",
                    DownloadGb = 0,
                    DownloadTotalGb = 0,
                    BaselineScore = current.BaselineScore,
                    BaseIntelligenceScore = current.BaseIntelligenceScore,
                    CurrentIntelligenceScore = current.CurrentIntelligenceScore,
                    IntelligenceBreakdown = current.IntelligenceBreakdown,
                    LogTail = new List<string>(),
                    LastResult = current.LastResult ?? "",
                    LastScore = current.LastScore,
                    ActiveVersion = string.IsNullOrWhiteSpace(current.ActiveVersion) ? "base" : current.ActiveVersion,
                    Pid = proc.Id
                };
                WriteTrainingStatusFile(next);
                return ("200 OK", JsonSerializer.Serialize(new { ok = true, pid = proc.Id, state = "running", continuousEnabled = true, autoResume }));
            }
            catch (Exception ex)
            {
                return ("500 Internal Server Error", JsonSerializer.Serialize(new { ok = false, error = ex.Message }));
            }
        }
    }

    internal (string HttpStatus, string JsonBody) HandleTrainStop(bool force = false)
    {
        lock (_trainLock)
        {
            WriteContinuousModeEnabled(false);

            var current = ReadTrainingStatus();
            int pid = current.Pid ?? 0;
            if (pid <= 0 || !IsProcessAlive(pid))
            {
                pid = (_launchedTrainPid > 0 && IsProcessAlive(_launchedTrainPid)) ? _launchedTrainPid : 0;
            }

            bool wasActiveState = string.Equals(current.State, "running", StringComparison.OrdinalIgnoreCase)
                || string.Equals(current.State, "evaluating", StringComparison.OrdinalIgnoreCase);

            if (!force && pid > 0 && IsProcessAlive(pid))
            {
                try
                {
                    var dir = Path.GetDirectoryName(StopFlagPath);
                    if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
                    File.WriteAllText(StopFlagPath, DateTimeOffset.UtcNow.ToString("o"), new UTF8Encoding(false));
                }
                catch { }

                current.ContinuousEnabled = false;
                current.StopRequested = true;
                current.Stage = "stopping";
                current.StageDetail = "Stopping after current step & finalizing best adapter...";
                current.UpdatedUtc = DateTimeOffset.UtcNow.ToString("o");
                WriteTrainingStatusFile(current);
                return ("200 OK", JsonSerializer.Serialize(new { ok = true, graceful = true, state = "stopping", pid }));
            }

            if (pid <= 0 && !wasActiveState)
            {
                _launchedTrainPid = 0;
                try { if (File.Exists(StopFlagPath)) File.Delete(StopFlagPath); } catch { }
                current.ContinuousEnabled = false;
                current.StopRequested = false;
                WriteTrainingStatusFile(current);
                return ("200 OK", "{\"ok\":true,\"state\":\"stopped\",\"disarmed\":true}");
            }

            if (pid > 0)
            {
                try
                {
                    using var proc = Process.GetProcessById(pid);
                    proc.Kill(entireProcessTree: true);
                }
                catch (ArgumentException) { }
                catch (InvalidOperationException) { }
                catch (Exception ex)
                {
                    SweepLingeringTrainingPython();
                    return ("500 Internal Server Error", JsonSerializer.Serialize(new { ok = false, error = ex.Message }));
                }
            }

            SweepLingeringTrainingPython();
            try { if (File.Exists(StopFlagPath)) File.Delete(StopFlagPath); } catch { }

            _launchedTrainPid = 0;
            int finalElapsed = current.ElapsedSec;
            if (!string.IsNullOrWhiteSpace(current.StartedUtc) &&
                DateTimeOffset.TryParse(
                    current.StartedUtc,
                    CultureInfo.InvariantCulture,
                    DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal,
                    out var startedDto))
            {
                finalElapsed = Math.Max(finalElapsed, Math.Max(0, (int)(DateTimeOffset.UtcNow - startedDto).TotalSeconds));
            }

            var updated = new TrainingStatus
            {
                State = "stopped",
                Stage = "stopped",
                StageDetail = force ? "Force stopped by user" : "Stopped by user",
                StageIndex = current.StageIndex,
                StageTotal = current.StageTotal > 0 ? current.StageTotal : 5,
                StartedUtc = current.StartedUtc ?? "",
                UpdatedUtc = DateTimeOffset.UtcNow.ToString("o"),
                ElapsedSec = finalElapsed,
                EtaSec = null,
                Step = current.Step,
                TotalSteps = current.TotalSteps,
                Epoch = current.Epoch,
                TotalEpochs = current.TotalEpochs,
                ProgressPct = current.ProgressPct,
                Loss = current.Loss,
                StartLoss = current.StartLoss,
                BestLoss = current.BestLoss,
                EvalLoss = current.EvalLoss,
                TestingLoss = current.TestingLoss,
                BaseTestingLoss = current.BaseTestingLoss,
                BestTestingLoss = current.BestTestingLoss,
                LiveTestingLoss = current.LiveTestingLoss,
                FreshTestingLoss = current.FreshTestingLoss,
                MicroTestingLoss = current.MicroTestingLoss,
                TestingLossCi95 = current.TestingLossCi95,
                TestingLossPairedSe = current.TestingLossPairedSe,
                TestingLossPairedZ = current.TestingLossPairedZ,
                AnchorFreshDrift = current.AnchorFreshDrift,
                AnchorFreshDriftEma = current.AnchorFreshDriftEma,
                TestingLossCategories = current.TestingLossCategories ?? new Dictionary<string, TestingLossCategoryModel>(),
                AuditTestingLoss = current.AuditTestingLoss,
                LiveAuditTestingLoss = current.LiveAuditTestingLoss,
                AuditPairedSe = current.AuditPairedSe,
                AuditPairedZ = current.AuditPairedZ,
                EvalSchemaVersion = current.EvalSchemaVersion,
                TestingLossHistory = current.TestingLossHistory ?? new List<double>(),
                TestingLossStepIndices = current.TestingLossStepIndices ?? new List<int>(),
                TestRows = current.TestRows,
                Round = current.Round,
                PromotedCount = current.PromotedCount,
                ImprovedSincePromote = current.ImprovedSincePromote,
                DiskFreedGb = current.DiskFreedGb,
                OllamaQwenTags = current.OllamaQwenTags,
                ActiveModelDigest = current.ActiveModelDigest ?? "",
                ContinuousEnabled = false,
                StopRequested = false,
                LearningRate = current.LearningRate,
                WeightDecay = current.WeightDecay,
                RoundSteps = current.RoundSteps,
                ReuseFraction = current.ReuseFraction,
                Fit = current.Fit,
                FitTimeline = current.FitTimeline ?? new List<FitTimelinePointModel>(),
                GradNorm = current.GradNorm,
                TrainTokensPerSec = current.TrainTokensPerSec,
                SamplesPerSec = current.SamplesPerSec,
                LossHistory = current.LossHistory ?? new List<double>(),
                EvalLossHistory = current.EvalLossHistory ?? new List<double>(),
                DatasetRows = current.DatasetRows,
                HoldoutRows = current.HoldoutRows,
                AdapterVersion = current.AdapterVersion ?? "",
                BaseModelLabel = current.BaseModelLabel ?? "",
                LoraConfigSummary = current.LoraConfigSummary ?? "",
                DownloadGb = current.DownloadGb,
                DownloadTotalGb = current.DownloadTotalGb,
                BaselineScore = current.BaselineScore,
                BaseIntelligenceScore = current.BaseIntelligenceScore,
                CurrentIntelligenceScore = current.CurrentIntelligenceScore,
                IntelligenceBreakdown = current.IntelligenceBreakdown,
                LogTail = current.LogTail ?? new List<string>(),
                LastResult = force ? "Force stopped by user" : "Stopped by user",
                LastScore = current.LastScore,
                ActiveVersion = string.IsNullOrWhiteSpace(current.ActiveVersion) ? "base" : current.ActiveVersion,
                Pid = 0
            };
            WriteTrainingStatusFile(updated);

            if (_enableBackgroundServices)
                _ = Task.Run(() => RecoverOllamaAfterStopAsync(_cts.Token));

            return ("200 OK", JsonSerializer.Serialize(new { ok = true, stoppedPid = pid, state = "stopped" }));
        }
    }

    private int _ollamaRecoveryInFlight = 0;
    private int _prewarmInFlight = 0;
    private int _ollamaOfflineStreak = 0;
    private DateTime _lastRecoveryAttemptUtc = DateTime.MinValue;
    private DateTime _lastPrewarmAttemptUtc = DateTime.MinValue;
    private readonly HttpClient _prewarmHttp = new() { Timeout = TimeSpan.FromSeconds(90) };

    internal static string ResolvePrewarmModelName(string? configPath = null)
    {
        try
        {
            var path = configPath ?? Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                "local-aide", "config.json");
            if (File.Exists(path))
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(path, Encoding.UTF8));
                if (doc.RootElement.ValueKind == JsonValueKind.Object &&
                    doc.RootElement.TryGetProperty("model", out var m) &&
                    m.ValueKind == JsonValueKind.String)
                {
                    var val = (m.GetString() ?? "").Trim();
                    if (!string.IsNullOrWhiteSpace(val)) return val;
                }
            }
        }
        catch { }
        return DefaultPrewarmModel;
    }

    private bool IsTrainingOrQuietLocked()
    {
        if (TelemetryStore.IsQuietHours()) return true;
        if (ReadContinuousModeEnabled()) return true;
        try
        {
            if (_launchedTrainPid > 0 && IsProcessAlive(_launchedTrainPid)) return true;
            if (!File.Exists(TrainingStatusPath)) return false;
            using var fs = new FileStream(TrainingStatusPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            using var doc = JsonDocument.Parse(fs);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return false;
            string state = "";
            int pid = 0;
            foreach (var prop in root.EnumerateObject())
            {
                if (prop.Name.Equals("state", StringComparison.OrdinalIgnoreCase) && prop.Value.ValueKind == JsonValueKind.String)
                {
                    state = (prop.Value.GetString() ?? "").Trim();
                }
                else if (prop.Name.Equals("pid", StringComparison.OrdinalIgnoreCase))
                {
                    if (prop.Value.ValueKind == JsonValueKind.Number && prop.Value.TryGetInt32(out var iv))
                        pid = iv;
                    else if (prop.Value.ValueKind == JsonValueKind.String && int.TryParse(prop.Value.GetString(), out var sv))
                        pid = sv;
                }
            }
            if (state.Equals("running", StringComparison.OrdinalIgnoreCase) ||
                state.Equals("evaluating", StringComparison.OrdinalIgnoreCase))
            {
                return pid <= 0 || IsProcessAlive(pid);
            }
        }
        catch { }
        return false;
    }

    private async Task PrewarmQwen4Async(CancellationToken ct)
    {
        if (ct.IsCancellationRequested || IsTrainingOrQuietLocked()) return;
        if ((DateTime.UtcNow - _lastPrewarmAttemptUtc).TotalSeconds < 90) return;
        if (Interlocked.CompareExchange(ref _prewarmInFlight, 1, 0) != 0) return;
        _lastPrewarmAttemptUtc = DateTime.UtcNow;
        try
        {
            var bodyJson = JsonSerializer.Serialize(new
            {
                model = ResolvePrewarmModelName(),
                prompt = "",
                keep_alive = "60m"
            });
            using var content = new StringContent(bodyJson, Encoding.UTF8, "application/json");
            using var resp = await _prewarmHttp.PostAsync("http://127.0.0.1:11434/api/generate", content, ct);
        }
        catch { }
        finally
        {
            Interlocked.Exchange(ref _prewarmInFlight, 0);
        }
    }

    private string _cachedEngineMode = "ollama";
    private DateTime _engineModeReadUtc = DateTime.MinValue;
    private int _loraDrainDoneForWindow = 0;

    private string GetConfiguredEngineMode()
    {
        if ((DateTime.UtcNow - _engineModeReadUtc).TotalSeconds < 5)
            return _cachedEngineMode;
        _engineModeReadUtc = DateTime.UtcNow;
        try
        {
            var cfgPath = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                "local-aide", "engine", "engine-config.json");
            if (File.Exists(cfgPath))
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(cfgPath));
                if (doc.RootElement.TryGetProperty("mode", out var mProp) && mProp.ValueKind == JsonValueKind.String)
                {
                    var m = (mProp.GetString() ?? "ollama").Trim().ToLowerInvariant();
                    if (m is "ollama" or "llama-server" or "canary")
                    {
                        _cachedEngineMode = m;
                        return _cachedEngineMode;
                    }
                }
            }
        }
        catch { }
        _cachedEngineMode = "ollama";
        return _cachedEngineMode;
    }

    private static string ResolveNodeExe()
    {
        var candidates = new[]
        {
            @"C:\Program Files\nodejs\node.exe",
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".grok", "tools", "node-v22.22.0-win-x64", "node.exe"),
        };
        foreach (var c in candidates)
            if (File.Exists(c)) return c;
        return "node";
    }

    private async Task InvokeSwitchEngineAsync(string switchArgs, CancellationToken ct)
    {
        var scriptPath = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "local-aide", "engine", "switch-engine.mjs");
        if (!File.Exists(scriptPath)) return;
        try
        {
            using var proc = Process.Start(new ProcessStartInfo
            {
                FileName = ResolveNodeExe(),
                Arguments = $"\"{scriptPath}\" {switchArgs}",
                UseShellExecute = false,
                CreateNoWindow = true,
                WindowStyle = ProcessWindowStyle.Hidden
            });
            if (proc != null)
            {
                using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                timeoutCts.CancelAfter(TimeSpan.FromSeconds(110));
                try { await proc.WaitForExitAsync(timeoutCts.Token); } catch { }
            }
        }
        catch { }
    }

    private async Task<bool> AnyLlamaSlotProcessingAsync(CancellationToken ct)
    {
        try
        {
            using var resp = await _livenessHttp.GetAsync("http://127.0.0.1:11436/slots", ct);
            if (!resp.IsSuccessStatusCode) return false;
            var json = await resp.Content.ReadAsStringAsync(ct);
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.ValueKind != JsonValueKind.Array) return false;
            foreach (var slot in doc.RootElement.EnumerateArray())
            {
                if (slot.TryGetProperty("is_processing", out var ip) && ip.ValueKind == JsonValueKind.True)
                    return true;
                if (slot.TryGetProperty("state", out var st) && st.ValueKind == JsonValueKind.Number && st.GetInt32() != 0)
                    return true;
            }
        }
        catch { }
        return false;
    }

    private async Task RecoverOllamaAfterStopAsync(CancellationToken ct)
    {
        if (ct.IsCancellationRequested || IsTrainingOrQuietLocked()) return;
        var mode = GetConfiguredEngineMode();
        if (mode == "canary") return;
        if (Interlocked.CompareExchange(ref _ollamaRecoveryInFlight, 1, 0) != 0) return;
        _lastRecoveryAttemptUtc = DateTime.UtcNow;
        try
        {
            if (mode == "llama-server")
            {
                await InvokeSwitchEngineAsync("--ensure", ct);
                return;
            }
            bool alreadyUp = false;
            try
            {
                using var resp = await _http.GetAsync("http://127.0.0.1:11434/api/tags", ct);
                alreadyUp = resp.IsSuccessStatusCode;
            }
            catch { }

            if (!alreadyUp && !ct.IsCancellationRequested)
            {
                var localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
                var ollamaCliExe = Path.Combine(localAppData, "Programs", "Ollama", "ollama.exe");
                var ollamaAppExe = Path.Combine(localAppData, "Programs", "Ollama", "ollama app.exe");

                static ProcessStartInfo MakeServePsi(string fileName)
                {
                    var psi = new ProcessStartInfo
                    {
                        FileName = fileName,
                        Arguments = "serve",
                        UseShellExecute = false,
                        CreateNoWindow = true,
                        WindowStyle = ProcessWindowStyle.Hidden
                    };
                    psi.Environment["OLLAMA_HOST"] = "0.0.0.0:11434";
                    return psi;
                }

                try
                {
                    if (File.Exists(ollamaCliExe))
                        Process.Start(MakeServePsi(ollamaCliExe))?.Dispose();
                    else
                        Process.Start(MakeServePsi("ollama"))?.Dispose();
                }
                catch { }

                for (int i = 0; i < 10 && !ct.IsCancellationRequested; i++)
                {
                    await Task.Delay(1000, ct);
                    try
                    {
                        using var verifyResp = await _http.GetAsync("http://127.0.0.1:11434/api/tags", ct);
                        if (verifyResp.IsSuccessStatusCode) { alreadyUp = true; break; }
                    }
                    catch { }
                }

                if (!alreadyUp && !ct.IsCancellationRequested && File.Exists(ollamaAppExe))
                {
                    try
                    {
                        Process.Start(new ProcessStartInfo
                        {
                            FileName = ollamaAppExe,
                            WorkingDirectory = Path.GetDirectoryName(ollamaAppExe) ?? "",
                            UseShellExecute = true
                        })?.Dispose();
                        for (int i = 0; i < 8 && !ct.IsCancellationRequested; i++)
                        {
                            await Task.Delay(1000, ct);
                            try
                            {
                                using var verifyResp = await _http.GetAsync("http://127.0.0.1:11434/api/tags", ct);
                                if (verifyResp.IsSuccessStatusCode) { alreadyUp = true; break; }
                            }
                            catch { }
                        }
                    }
                    catch { }
                }
            }

            if (alreadyUp && !ct.IsCancellationRequested && !IsTrainingOrQuietLocked())
            {
                _ = Task.Run(() => PrewarmQwen4Async(ct), ct);
            }
        }
        catch { }
        finally
        {
            Interlocked.Exchange(ref _ollamaRecoveryInFlight, 0);
        }
    }

    private GpuInfo _lastValidGpu = new();
    private int _gpuMissStreak = 0;

    private int _livenessInFlight = 0;
    private int _livenessFailStreak = 0;
    private DateTime _lastLivenessProbeUtc = DateTime.UtcNow;
    private readonly HttpClient _livenessHttp = new() { Timeout = TimeSpan.FromSeconds(10) };

    private async Task CheckInferenceLivenessAsync(CancellationToken ct)
    {
        if (ct.IsCancellationRequested || IsTrainingOrQuietLocked()) return;
        var mode = GetConfiguredEngineMode();
        if (mode == "canary") return;
        if (!_ollamaOnline || _latestModels.Count == 0 || _latestGpu.UtilizationPct >= 5) return;
        if (Interlocked.CompareExchange(ref _livenessInFlight, 1, 0) != 0) return;
        _lastLivenessProbeUtc = DateTime.UtcNow;
        try
        {
            if (mode == "llama-server" && await AnyLlamaSlotProcessingAsync(ct))
            {
                _livenessFailStreak = 0;
                return;
            }
            var bodyJson = JsonSerializer.Serialize(new
            {
                model = ResolvePrewarmModelName(),
                messages = new[] { new { role = "user", content = "1" } },
                stream = false,
                think = false,
                keep_alive = "60m",
                options = new { num_predict = 1, temperature = 0 }
            });
            using var content = new StringContent(bodyJson, Encoding.UTF8, "application/json");
            using var resp = await _livenessHttp.PostAsync("http://127.0.0.1:11434/api/chat", content, ct);
            if (resp.IsSuccessStatusCode)
            {
                _livenessFailStreak = 0;
                return;
            }
            _livenessFailStreak++;
        }
        catch
        {
            if (ct.IsCancellationRequested || IsTrainingOrQuietLocked()) return;
            if (_latestGpu.UtilizationPct < 5)
                _livenessFailStreak++;
        }
        finally
        {
            Interlocked.Exchange(ref _livenessInFlight, 0);
        }

        if (_livenessFailStreak >= 2 && !IsTrainingOrQuietLocked() && _latestGpu.UtilizationPct < 5 &&
            (DateTime.UtcNow - _lastRecoveryAttemptUtc).TotalSeconds >= 60)
        {
            _livenessFailStreak = 0;
            if (mode == "llama-server")
            {
                await InvokeSwitchEngineAsync("--engine llama-server", ct);
                return;
            }
            try
            {
                foreach (var pname in new[] { "llama-server", "ollama" })
                {
                    foreach (var p in Process.GetProcessesByName(pname))
                    {
                        try { p.Kill(entireProcessTree: true); } catch { }
                        finally { p.Dispose(); }
                    }
                }
            }
            catch { }
            await Task.Delay(1500, ct);
            await RecoverOllamaAfterStopAsync(ct);
        }
    }

    private async Task HardwarePollLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            try
            {
                await RefreshHardwareOnceAsync(ct);
                _store.SampleTick(_latestGpu);

                var engineMode = GetConfiguredEngineMode();
                if (!IsTrainingOrQuietLocked())
                {
                    Interlocked.Exchange(ref _loraDrainDoneForWindow, 0);
                    if (engineMode != "canary")
                    {
                        if (!_ollamaOnline)
                        {
                            _livenessFailStreak = 0;
                            _ollamaOfflineStreak++;
                            if (_ollamaOfflineStreak >= 10 && (DateTime.UtcNow - _lastRecoveryAttemptUtc).TotalSeconds >= 30)
                            {
                                _ollamaOfflineStreak = 0;
                                _ = Task.Run(() => RecoverOllamaAfterStopAsync(ct), ct);
                            }
                        }
                        else
                        {
                            _ollamaOfflineStreak = 0;
                            if (engineMode == "ollama" && _latestModels.Count == 0 && _latestGpu.Available && _latestGpu.VramTotalMb >= 20000 &&
                                (DateTime.UtcNow - _lastPrewarmAttemptUtc).TotalSeconds >= 90)
                            {
                                _ = Task.Run(() => PrewarmQwen4Async(ct), ct);
                            }
                            else if (_latestModels.Count > 0 && _latestGpu.UtilizationPct < 5 &&
                                (DateTime.UtcNow - _lastLivenessProbeUtc).TotalSeconds >= 60 &&
                                GetSnapshot().ActiveSlots == 0)
                            {
                                _ = Task.Run(() => CheckInferenceLivenessAsync(ct), ct);
                            }
                        }
                    }
                }
                else
                {
                    _ollamaOfflineStreak = 0;
                    _livenessFailStreak = 0;
                    if (engineMode == "llama-server" && Interlocked.CompareExchange(ref _loraDrainDoneForWindow, 1, 0) == 0)
                    {
                        _ = Task.Run(() => InvokeSwitchEngineAsync("--drain-for-lora", ct), ct);
                    }
                }
            }
            catch { }
            try { await Task.Delay(1000, ct); } catch { break; }
        }
    }

    public Task RefreshHardwareOnceAsync() => RefreshHardwareOnceAsync(CancellationToken.None);

    public async Task RefreshHardwareOnceAsync(CancellationToken ct)
    {
        try
        {
            var resp = await _http.GetStringAsync("http://127.0.0.1:11434/api/ps", ct);
            _ollamaOnline = true;
            _latestModels = ParseOllamaPs(resp);
        }
        catch
        {
            _ollamaOnline = false;
            _latestModels = new();
        }
        var queried = QueryNvidiaSmi();
        if (queried.Available)
        {
            _lastValidGpu = queried;
            _gpuMissStreak = 0;
            _latestGpu = queried;
        }
        else
        {
            _gpuMissStreak++;
            _latestGpu = (_lastValidGpu.Available && _gpuMissStreak <= 3) ? _lastValidGpu : queried;
        }
    }

    public static List<OllamaModelInfo> ParseOllamaPs(string json)
    {
        var list = new List<OllamaModelInfo>();
        try
        {
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.TryGetProperty("models", out var models) && models.ValueKind == JsonValueKind.Array)
            {
                foreach (var m in models.EnumerateArray())
                {
                    var name = m.TryGetProperty("name", out var n) ? n.GetString() ?? "" : "";
                    long vramBytes = m.TryGetProperty("size_vram", out var sv) && sv.TryGetInt64(out var svVal) ? svVal : 0;
                    int ctx = m.TryGetProperty("context_length", out var cl) && cl.TryGetInt32(out var clVal) ? clVal : 0;
                    list.Add(new OllamaModelInfo { Name = name, SizeVramMb = vramBytes / (1024 * 1024), ContextLength = ctx });
                }
            }
        }
        catch { }
        return list;
    }

    private static GpuInfo QueryNvidiaSmi()
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "nvidia-smi",
                Arguments = "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits",
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using var proc = Process.Start(psi);
            if (proc == null) return new GpuInfo();
            var stdoutTask = proc.StandardOutput.ReadToEndAsync();
            var stderrTask = proc.StandardError.ReadToEndAsync();
            if (!proc.WaitForExit(2500))
            {
                try { proc.Kill(entireProcessTree: true); } catch { try { proc.Kill(); } catch { } }
                return new GpuInfo();
            }
            var output = stdoutTask.Wait(500) ? stdoutTask.Result : "";
            try { stderrTask.Wait(200); } catch { }
            var line = output
                .Split(new[] { "\r\n", "\n" }, StringSplitOptions.RemoveEmptyEntries)
                .FirstOrDefault()?.Trim();
            if (string.IsNullOrWhiteSpace(line)) return new GpuInfo();
            var parts = line.Split(',');
            if (parts.Length < 5) return new GpuInfo();
            return new GpuInfo
            {
                Available = true,
                Name = parts[0].Trim(),
                UtilizationPct = double.TryParse(parts[1].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var u) ? (int)Math.Round(u) : 0,
                VramUsedMb = double.TryParse(parts[2].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var vu) ? (int)Math.Round(vu) : 0,
                VramTotalMb = double.TryParse(parts[3].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var vt) ? (int)Math.Round(vt) : 0,
                TempC = double.TryParse(parts[4].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var t) ? Math.Round(t, 1) : 0.0
            };
        }
        catch
        {
            return new GpuInfo();
        }
    }

    private async Task AcceptLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested && _listener != null)
        {
            try
            {
                var client = await _listener.AcceptTcpClientAsync(ct);
                _ = Task.Run(() => HandleClientAsync(client), ct);
            }
            catch { break; }
        }
    }

    internal enum HttpReadOutcome
    {
        Ok,
        Empty,
        PayloadTooLarge,
        TimedOut
    }

    internal sealed record HttpReadResult(
        HttpReadOutcome Outcome,
        string Method,
        string Path,
        Dictionary<string, string> Headers,
        string Body);

    internal static bool IsLoopbackIp(IPAddress? ip)
    {
        if (ip == null) return false;
        if (ip.IsIPv4MappedToIPv6) ip = ip.MapToIPv4();
        return IPAddress.IsLoopback(ip);
    }

    internal static bool IsTrustedLanOrLoopback(IPAddress? ip)
    {
        if (ip == null) return false;
        if (ip.IsIPv4MappedToIPv6) ip = ip.MapToIPv4();
        if (IPAddress.IsLoopback(ip)) return true;

        if (ip.AddressFamily == AddressFamily.InterNetwork)
        {
            var b = ip.GetAddressBytes();
            if (b.Length != 4) return false;
            if (b[0] == 127) return true;                                // 127.0.0.0/8 loopback
            if (b[0] == 10) return true;                                 // 10.0.0.0/8 RFC1918
            if (b[0] == 172 && b[1] >= 16 && b[1] <= 31) return true;    // 172.16.0.0/12 RFC1918
            if (b[0] == 192 && b[1] == 168) return true;                 // 192.168.0.0/16 RFC1918
            if (b[0] == 100 && (b[1] & 0xC0) == 64) return true;         // 100.64.0.0/10 Tailscale CGNAT
        }
        return false;
    }

    private static string? ReadGatewayToken()
    {
        try
        {
            var tokPath = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                "local-aide", "state", "gateway-token.txt");
            if (!File.Exists(tokPath)) return null;
            var tok = File.ReadAllText(tokPath, Encoding.UTF8).Trim();
            return tok.Length >= 24 ? tok : null;
        }
        catch
        {
            return null;
        }
    }

    private static bool ConstantTimeEquals(string a, string b)
    {
        var aBytes = Encoding.UTF8.GetBytes(a);
        var bBytes = Encoding.UTF8.GetBytes(b);
        return aBytes.Length == bBytes.Length && CryptographicOperations.FixedTimeEquals(aBytes, bBytes);
    }

    internal static (bool Allowed, string HttpStatus, string ErrorJson) AuthorizeMutatingRequest(
        IPAddress? remoteIp,
        IReadOnlyDictionary<string, string> headers,
        string? expectedToken,
        bool requireLanToken)
    {
        if (!IsTrustedLanOrLoopback(remoteIp))
            return (false, "403 Forbidden", "{\"error\":\"forbidden\"}");

        if (IsLoopbackIp(remoteIp))
            return (true, "200 OK", "");

        string? providedToken = null;
        if (headers.TryGetValue("Authorization", out var authHeader) &&
            authHeader.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
        {
            providedToken = authHeader["Bearer ".Length..].Trim();
        }
        else if (headers.TryGetValue("X-Local-Aide-Token", out var customToken))
        {
            providedToken = customToken.Trim();
        }

        bool hasExpectedToken = !string.IsNullOrWhiteSpace(expectedToken) && expectedToken.Length >= 24;
        if (!string.IsNullOrEmpty(providedToken))
        {
            if (hasExpectedToken && !ConstantTimeEquals(providedToken, expectedToken!))
                return (false, "401 Unauthorized", "{\"error\":\"unauthorized\"}");
            return (true, "200 OK", "");
        }

        if (requireLanToken && hasExpectedToken)
            return (false, "401 Unauthorized", "{\"error\":\"token required\"}");

        return (true, "200 OK", "");
    }

    internal static (bool Ok, string HttpStatus, string ErrorJson, string? CompactLine) ValidateAndCompactSampleJson(string body)
    {
        if (Encoding.UTF8.GetByteCount(body) > MaxSampleBodyBytes)
            return (false, "413 Payload Too Large", "{\"error\":\"sample exceeds 64KB limit\"}", null);

        if (string.IsNullOrWhiteSpace(body))
            return (false, "400 Bad Request", "{\"error\":\"empty sample body\"}", null);

        try
        {
            using var doc = JsonDocument.Parse(body);
            if (doc.RootElement.ValueKind != JsonValueKind.Object)
                return (false, "400 Bad Request", "{\"error\":\"sample must be a JSON object\"}", null);

            var compact = JsonSerializer.Serialize(doc.RootElement);
            if (compact.IndexOf('\n') >= 0 || compact.IndexOf('\r') >= 0)
                return (false, "400 Bad Request", "{\"error\":\"invalid sample serialization\"}", null);

            return (true, "200 OK", "", compact);
        }
        catch (JsonException)
        {
            return (false, "400 Bad Request", "{\"error\":\"invalid JSON object\"}", null);
        }
    }

    private async Task HandleClientAsync(TcpClient client)
    {
        using (client)
        {
            client.ReceiveTimeout = 5000;
            client.SendTimeout = 2000;
            try
            {
                using var stream = client.GetStream();
                var req = await ReadHttpRequestAsync(stream, _cts.Token);
                if (req.Outcome == HttpReadOutcome.PayloadTooLarge)
                {
                    await WriteResponseAsync(stream, "413 Payload Too Large", "{\"error\":\"payload too large\"}");
                    return;
                }
                if (req.Outcome != HttpReadOutcome.Ok || string.IsNullOrEmpty(req.Method) || string.IsNullOrEmpty(req.Path))
                    return;

                var method = req.Method;
                var path = req.Path;
                var bodyPart = req.Body;

                bool isMutating = method.Equals("POST", StringComparison.OrdinalIgnoreCase) &&
                                  (path.StartsWith("/ingest/", StringComparison.OrdinalIgnoreCase) ||
                                   path.StartsWith("/train/", StringComparison.OrdinalIgnoreCase));
                if (isMutating)
                {
                    var remoteIp = (client.Client.RemoteEndPoint as IPEndPoint)?.Address;
                    var requireTok = string.Equals(Environment.GetEnvironmentVariable("LOCAL_AIDE_REQUIRE_LAN_TOKEN"), "1", StringComparison.Ordinal);
                    var (allowed, errStatus, errJson) = AuthorizeMutatingRequest(remoteIp, req.Headers, ReadGatewayToken(), requireTok);
                    if (!allowed)
                    {
                        await WriteResponseAsync(stream, errStatus, errJson);
                        return;
                    }
                }

                if (method == "GET" && (path == "/stats" || path == "/"))
                {
                    var json = JsonSerializer.Serialize(GetSnapshot());
                    await WriteResponseAsync(stream, "200 OK", json);
                }
                else if (method == "GET" && path == "/train/loss-history")
                {
                    var json = JsonSerializer.Serialize(_lossHistory.GetSnapshot());
                    await WriteResponseAsync(stream, "200 OK", json);
                }
                else if (method == "POST" && path == "/ingest/start")
                {
                    var ev = JsonSerializer.Deserialize<TelemetryEvent>(bodyPart);
                    if (ev != null) _store.RecordStart(ev);
                    await WriteResponseAsync(stream, "200 OK", "{\"ok\":true}");
                }
                else if (method == "POST" && path == "/ingest/sample")
                {
                    var (ok, errStatus, errJson, compactLine) = ValidateAndCompactSampleJson(bodyPart);
                    if (!ok || compactLine == null)
                    {
                        await WriteResponseAsync(stream, errStatus, errJson);
                        return;
                    }
                    try
                    {
                        var inboxPath = SampleInboxPathOverride ?? Path.Combine(
                            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                            "local-aide", "state", "training-inbox.jsonl");
                        var dir = Path.GetDirectoryName(inboxPath);
                        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
                        lock (_sampleWriteLock)
                        {
                            File.AppendAllText(inboxPath, compactLine + "\n", new UTF8Encoding(false));
                        }
                    }
                    catch
                    {
                        await WriteResponseAsync(stream, "500 Internal Server Error", "{\"error\":\"failed to persist sample\"}");
                        return;
                    }
                    await WriteResponseAsync(stream, "200 OK", "{\"ok\":true}");
                }
                else if (method == "POST" && path == "/ingest/tick")
                {
                    var ev = JsonSerializer.Deserialize<TelemetryEvent>(bodyPart);
                    if (ev != null) _store.RecordTick(ev);
                    await WriteResponseAsync(stream, "200 OK", "{\"ok\":true}");
                }
                else if (method == "POST" && path == "/ingest/finish")
                {
                    var ev = JsonSerializer.Deserialize<TelemetryEvent>(bodyPart);
                    if (ev != null) _store.RecordFinish(ev, persistToDisk: true);
                    await WriteResponseAsync(stream, "200 OK", "{\"ok\":true}");
                }
                else if (method == "POST" && path == "/train/start")
                {
                    var (status, json) = HandleTrainStart();
                    await WriteResponseAsync(stream, status, json);
                }
                else if (method == "POST" && path.StartsWith("/train/stop", StringComparison.OrdinalIgnoreCase))
                {
                    bool force = path.Contains("force=1", StringComparison.OrdinalIgnoreCase)
                                 || path.Contains("force=true", StringComparison.OrdinalIgnoreCase);
                    var (status, json) = HandleTrainStop(force);
                    await WriteResponseAsync(stream, status, json);
                }
                else
                {
                    await WriteResponseAsync(stream, "404 Not Found", "{\"error\":\"not found\"}");
                }
            }
            catch { }
        }
    }

    private static readonly byte[] HeaderTerminator = { (byte)'\r', (byte)'\n', (byte)'\r', (byte)'\n' };

    private static int FindHeaderTerminator(byte[] buffer, int length)
        => new ReadOnlySpan<byte>(buffer, 0, length).IndexOf(HeaderTerminator);

    internal static async Task<HttpReadResult> ReadHttpRequestAsync(
        Stream stream,
        CancellationToken serverCt,
        TimeSpan? readTimeout = null)
    {
        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(serverCt);
        timeoutCts.CancelAfter(readTimeout ?? TimeSpan.FromSeconds(5));

        using var ms = new MemoryStream();
        var buf = new byte[4096];
        int headerEndByte = -1;
        int contentLength = 0;
        string method = "";
        string path = "";
        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        while (true)
        {
            int n;
            try
            {
                n = await stream.ReadAsync(buf.AsMemory(0, buf.Length), timeoutCts.Token);
            }
            catch (OperationCanceledException) when (!serverCt.IsCancellationRequested)
            {
                return new HttpReadResult(HttpReadOutcome.TimedOut, "", "", headers, "");
            }

            if (n <= 0) break;

            if (ms.Length + n > MaxRequestBytes)
                return new HttpReadResult(HttpReadOutcome.PayloadTooLarge, method, path, headers, "");

            ms.Write(buf, 0, n);

            if (headerEndByte < 0)
            {
                headerEndByte = FindHeaderTerminator(ms.GetBuffer(), (int)ms.Length);
                if (headerEndByte >= 0)
                {
                    var headerText = Encoding.UTF8.GetString(ms.GetBuffer(), 0, headerEndByte);
                    var lines = headerText.Split("\r\n");
                    if (lines.Length > 0)
                    {
                        var firstParts = lines[0].Split(' ', StringSplitOptions.RemoveEmptyEntries);
                        if (firstParts.Length >= 2)
                        {
                            method = firstParts[0];
                            path = firstParts[1];
                        }
                    }
                    for (int i = 1; i < lines.Length; i++)
                    {
                        int colon = lines[i].IndexOf(':');
                        if (colon > 0)
                        {
                            var k = lines[i][..colon].Trim();
                            var v = lines[i][(colon + 1)..].Trim();
                            headers[k] = v;
                        }
                    }
                    if (headers.TryGetValue("Content-Length", out var clStr) && int.TryParse(clStr, out var cl) && cl > 0)
                    {
                        contentLength = cl;
                    }
                    if ((long)headerEndByte + 4L + contentLength > MaxRequestBytes)
                        return new HttpReadResult(HttpReadOutcome.PayloadTooLarge, method, path, headers, "");
                }
            }

            if (headerEndByte >= 0)
            {
                int bodyStart = headerEndByte + 4;
                int receivedBodyBytes = (int)ms.Length - bodyStart;
                if (receivedBodyBytes >= contentLength)
                {
                    int decodeLen = contentLength > 0 ? Math.Min(contentLength, receivedBodyBytes) : 0;
                    var body = decodeLen > 0
                        ? Encoding.UTF8.GetString(ms.GetBuffer(), bodyStart, decodeLen)
                        : "";
                    return new HttpReadResult(HttpReadOutcome.Ok, method, path, headers, body);
                }
            }
        }

        if (ms.Length == 0 || headerEndByte < 0)
            return new HttpReadResult(HttpReadOutcome.Empty, method, path, headers, "");

        int finalBodyStart = headerEndByte + 4;
        int finalBodyLen = Math.Max(0, (int)ms.Length - finalBodyStart);
        if (contentLength > 0 && finalBodyLen > contentLength)
            finalBodyLen = contentLength;
        var finalBody = finalBodyLen > 0
            ? Encoding.UTF8.GetString(ms.GetBuffer(), finalBodyStart, finalBodyLen)
            : "";
        return new HttpReadResult(HttpReadOutcome.Ok, method, path, headers, finalBody);
    }

    private static async Task WriteResponseAsync(NetworkStream stream, string status, string json)
    {
        var bodyBytes = Encoding.UTF8.GetBytes(json);
        var header = $"HTTP/1.1 {status}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {bodyBytes.Length}\r\nConnection: close\r\n\r\n";
        var headerBytes = Encoding.ASCII.GetBytes(header);
        await stream.WriteAsync(headerBytes, 0, headerBytes.Length);
        await stream.WriteAsync(bodyBytes, 0, bodyBytes.Length);
    }

    public void Dispose()
    {
        _cts.Cancel();
        try { _listener?.Stop(); } catch { }
        _http.Dispose();
        _prewarmHttp.Dispose();
        _livenessHttp.Dispose();
        _cts.Dispose();
    }
}

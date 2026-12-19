[CmdletBinding()]
param(
    [switch]$Force,
    [int]$MaxSteps = 0,
    [switch]$DryRun,
    [switch]$Continuous,
    [int]$MaxRounds = 0,
    [switch]$StageOnExit
)

$ErrorActionPreference = "Stop"

$BaseDir    = "A:\qwen4-lora"
$StateDir   = Join-Path $BaseDir "state"
$LogsDir    = Join-Path $BaseDir "logs"
$ReportsDir = Join-Path $BaseDir "reports"
$ScriptsDir = Join-Path $BaseDir "scripts"
$ConfigPath = Join-Path $BaseDir "config.json"

$ContinuousModeFile = Join-Path $StateDir "continuous-mode.json"
$ContinuousMetricsFile = Join-Path $StateDir "continuous-metrics.json"
$PendingPromotionFile = Join-Path $StateDir "pending-promotion.json"
$StopFlagFile = Join-Path $StateDir "stop-requested.flag"
$ActiveModelFile = Join-Path $StateDir "active-model.json"
$RunLockFile = Join-Path $StateDir "run-lock.json"
$script:LastChildExitCode = 0
$script:LastChildErrorLine = ""
$script:EvalOllamaProc = $null
$script:OwnsRunLock = $false
$script:ContinuousDisabledByRun = $false
$EvalOllamaPort = 11439
$EngineConfigPath = "C:\Users\Jaydon\local-aide\engine\engine-config.json"
$SwitchEngineScript = "C:\Users\Jaydon\local-aide\engine\switch-engine.mjs"
$MaxConsecRejections = 3
$CWarnFreeGb = 40.0

foreach ($dir in @($BaseDir, $StateDir, $LogsDir, $ReportsDir)) {
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
}

# Load config.json defaults
$PythonExe      = Join-Path $BaseDir ".venv\Scripts\python.exe"
$HfHome         = Join-Path $BaseDir "hf-cache"
$StatusPath     = Join-Path $StateDir "training-status.json"
$TrainJsonl     = Join-Path $BaseDir "datasets\train.jsonl"
$OllamaLiveTag  = "qwen4-35b-a3b:iq4xs"
$OllamaBaseTag  = "qwen4-35b-a3b:iq4xs-base"
$OllamaCandTag  = "qwen4-35b-a3b:iq4xs-candidate"

if (Test-Path $ConfigPath) {
    try {
        $cfg = Get-Content -Path $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($cfg.python_exe)           { $PythonExe     = [string]$cfg.python_exe }
        if ($cfg.hf_home)              { $HfHome        = [string]$cfg.hf_home }
        if ($cfg.status_file)          { $StatusPath    = [string]$cfg.status_file }
        if ($cfg.dataset_train_path)   { $TrainJsonl    = [string]$cfg.dataset_train_path }
        if ($cfg.ollama_live_tag)      { $OllamaLiveTag = [string]$cfg.ollama_live_tag }
        if ($cfg.ollama_base_tag)      { $OllamaBaseTag = [string]$cfg.ollama_base_tag }
        if ($cfg.ollama_candidate_tag) { $OllamaCandTag = [string]$cfg.ollama_candidate_tag }
        if ($cfg.eval_ollama_port)     { $EvalOllamaPort = [int]$cfg.eval_ollama_port }
        if ($cfg.engine_config_path)   { $EngineConfigPath = [string]$cfg.engine_config_path }
        if ($cfg.switch_engine_script) { $SwitchEngineScript = [string]$cfg.switch_engine_script }
        if ($cfg.max_consecutive_rejections) { $MaxConsecRejections = [int]$cfg.max_consecutive_rejections }
        if ($cfg.c_drive_warn_free_gb) { $CWarnFreeGb = [double]$cfg.c_drive_warn_free_gb }
    } catch {
        Write-Output "[run-training] Warning: failed to parse config.json, using defaults: $($_.Exception.Message)"
    }
}
$EvalOllamaUrl = "http://127.0.0.1:$EvalOllamaPort"

$StatusParent = Split-Path -Parent $StatusPath
if ($StatusParent -and -not (Test-Path $StatusParent)) {
    New-Item -ItemType Directory -Path $StatusParent -Force | Out-Null
}

$RunStamp    = (Get-Date).ToString("yyyyMMdd-HHmmss")
$LogPath     = Join-Path $LogsDir "train-$RunStamp.log"
$RunStartDt  = [DateTime]::UtcNow
$StartedUtc  = $RunStartDt.ToString("o")

$script:LogTail            = New-Object 'System.Collections.Generic.List[string]'
$script:ActiveChildProcess = $null
$script:AnsiRegex          = [regex]'\x1B\[[0-9;?]*[ -/]*[@-~]'
$script:LastTailFlush      = [DateTime]::MinValue

function Strip-Ansi {
    param([string]$Text)
    if ($null -eq $Text) { return "" }
    $s = $script:AnsiRegex.Replace($Text, "")
    $s = $s -replace "`r", ""
    return $s.TrimEnd()
}

function Add-LogTailLine {
    param([string]$Line)
    if ([string]::IsNullOrWhiteSpace($Line)) { return }
    $clean = $Line
    if ($clean.Length -gt 240) { $clean = $clean.Substring(0, 237) + "..." }
    $script:LogTail.Add($clean)
    while ($script:LogTail.Count -gt 16) {
        $script:LogTail.RemoveAt(0)
    }
}

function Write-Log {
    param(
        [string]$Message,
        [switch]$NoTail
    )
    $clean = Strip-Ansi $Message
    if ([string]::IsNullOrWhiteSpace($clean)) { return }
    $line = "[{0}] {1}" -f (Get-Date).ToString("yyyy-MM-dd HH:mm:ss"), $clean
    Write-Output $line
    try {
        [System.IO.File]::AppendAllText($LogPath, $line + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
    } catch { }
    if (-not $NoTail) {
        Add-LogTailLine $line
    }
}

function Convert-JsonObjectToOrdered {
    param($Obj)
    $ht = [ordered]@{}
    if ($null -eq $Obj) { return $ht }
    foreach ($p in $Obj.PSObject.Properties) {
        $ht[$p.Name] = $p.Value
    }
    return $ht
}

function Read-TrainingStatus {
    if (Test-Path $StatusPath) {
        for ($i = 0; $i -lt 5; $i++) {
            try {
                $raw = [System.IO.File]::ReadAllText($StatusPath, [System.Text.UTF8Encoding]::new($false))
                if (-not [string]::IsNullOrWhiteSpace($raw)) {
                    return ($raw | ConvertFrom-Json)
                }
            } catch {
                Start-Sleep -Milliseconds 30
            }
        }
    }
    return $null
}

function Invoke-StatusWriterPatch {
    param([string]$TargetFile, [hashtable]$Fields, [switch]$NoTimestamp)
    $swScript = Join-Path $ScriptsDir "status_writer.py"
    if ((Test-Path -LiteralPath $PythonExe) -and (Test-Path -LiteralPath $swScript)) {
        $tmpPatch = Join-Path $StateDir ("patch.$PID." + [Guid]::NewGuid().ToString("N") + ".json")
        try {
            $patchJson = $Fields | ConvertTo-Json -Depth 12 -Compress
            [System.IO.File]::WriteAllText($tmpPatch, $patchJson, [System.Text.UTF8Encoding]::new($false))
            $argsList = @("-B", $swScript, "--file", $TargetFile, "--patch-json", "@$tmpPatch")
            if ($NoTimestamp) { $argsList += "--no-timestamp" }
            & $PythonExe @argsList | Out-Null
            if ($LASTEXITCODE -eq 0) { return $true }
        } finally {
            if (Test-Path -LiteralPath $tmpPatch) { Remove-Item -LiteralPath $tmpPatch -Force -ErrorAction SilentlyContinue }
        }
    }
    return $false
}

function Update-TrainingStatus {
    param([hashtable]$Fields = @{}, [switch]$IncludeLogTail)
    $patch = @{}
    foreach ($key in $Fields.Keys) { $patch[$key] = $Fields[$key] }
    if ($IncludeLogTail) { $patch["logTail"] = @($script:LogTail.ToArray()) }
    $patch["elapsedSec"] = [math]::Round(([DateTime]::UtcNow - $RunStartDt).TotalSeconds, 1)
    foreach ($arrKey in @("lossHistory", "lossStepIndices", "testingLossHistory", "testingLossStepIndices", "evalLossHistory", "logTail", "diskWarnings")) {
        if ($patch.ContainsKey($arrKey) -and $null -ne $patch[$arrKey]) { $patch[$arrKey] = @($patch[$arrKey]) }
    }
    if (Invoke-StatusWriterPatch -TargetFile $StatusPath -Fields $patch) { return }
    $data = Convert-JsonObjectToOrdered (Read-TrainingStatus)
    foreach ($key in $patch.Keys) { $data[$key] = $patch[$key] }
    $data["updatedUtc"] = [DateTime]::UtcNow.ToString("o")
    $json = $data | ConvertTo-Json -Depth 12
    $tmpPath = "$StatusPath.tmp.$PID.$([DateTime]::UtcNow.Ticks)"
    try {
        [System.IO.File]::WriteAllText($tmpPath, $json, [System.Text.UTF8Encoding]::new($false))
        Move-Item -Path $tmpPath -Destination $StatusPath -Force
    } finally {
        if (Test-Path $tmpPath) { Remove-Item -Path $tmpPath -Force -ErrorAction SilentlyContinue }
    }
}

function Format-WindowsArg {
    param([string]$Arg)
    if ($null -eq $Arg -or $Arg.Length -eq 0) { return '""' }
    if ($Arg -notmatch '[\s"]') { return $Arg }
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    $bsCount = 0
    for ($i = 0; $i -lt $Arg.Length; $i++) {
        $ch = $Arg[$i]
        if ($ch -eq '\') {
            $bsCount++
        } elseif ($ch -eq '"') {
            [void]$sb.Append('\', $bsCount * 2 + 1)
            [void]$sb.Append('"')
            $bsCount = 0
        } else {
            if ($bsCount -gt 0) {
                [void]$sb.Append('\', $bsCount)
                $bsCount = 0
            }
            [void]$sb.Append($ch)
        }
    }
    if ($bsCount -gt 0) { [void]$sb.Append('\', $bsCount * 2) }
    [void]$sb.Append('"')
    return $sb.ToString()
}

function Stop-ActiveChild {
    $proc = $script:ActiveChildProcess
    if ($null -eq $proc) { return }
    try {
        if (-not $proc.HasExited) {
            $cid = $proc.Id
            Write-Log "Terminating active child process PID=$cid ..."
            try {
                $tk = Start-Process -FilePath "taskkill.exe" -ArgumentList @("/T", "/F", "/PID", "$cid") -NoNewWindow -PassThru -Wait -ErrorAction SilentlyContinue
            } catch { }
            try {
                if (-not $proc.HasExited) { $proc.Kill() }
            } catch { }
        }
    } catch { }
    try { $proc.Dispose() } catch { }
    $script:ActiveChildProcess = $null
}

function Invoke-ProcessClean {
    param(
        [string]$Tag,
        [string]$FilePath,
        [string[]]$ArgumentList,
        [hashtable]$ExtraEnv = @{},
        [switch]$IgnoreExitCode,
        [switch]$UpdateChildPid
    )

    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $FilePath
    $psi.Arguments = (($ArgumentList | ForEach-Object { Format-WindowsArg ([string]$_) }) -join ' ')
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $psi.StandardOutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $psi.StandardErrorEncoding = [System.Text.UTF8Encoding]::new($false)

    # Clean PATH (strip Cua mount points and prepend venv Scripts)
    $cleanPathParts = @()
    $venvScripts = Split-Path -Parent $PythonExe
    if ($venvScripts -and (Test-Path $venvScripts)) { $cleanPathParts += $venvScripts }
    foreach ($seg in ($env:PATH -split ';')) {
        if ($seg -and ($seg -notmatch 'Cua') -and ($seg -ne $venvScripts)) {
            $cleanPathParts += $seg
        }
    }
    $psi.EnvironmentVariables["PATH"] = ($cleanPathParts -join ';')

    foreach ($k in $ExtraEnv.Keys) {
        $psi.EnvironmentVariables[$k] = [string]$ExtraEnv[$k]
    }

    $proc = [System.Diagnostics.Process]::new()
    $proc.StartInfo = $psi
    if (-not $proc.Start()) {
        throw "$Tag failed to start process: $FilePath"
    }

    if ($UpdateChildPid) {
        $script:ActiveChildProcess = $proc
        Update-TrainingStatus -Fields @{ childPid = $proc.Id } -IncludeLogTail
    }

    $lastErr = ""
    $dirtyTail = $false

    try {
        $outTask = $proc.StandardOutput.ReadLineAsync()
        $errTask = $proc.StandardError.ReadLineAsync()

        while ($null -ne $outTask -or $null -ne $errTask) {
            $pending = New-Object 'System.Collections.Generic.List[System.Threading.Tasks.Task]'
            if ($null -ne $outTask) { [void]$pending.Add($outTask) }
            if ($null -ne $errTask) { [void]$pending.Add($errTask) }
            $any = [System.Threading.Tasks.Task]::WhenAny($pending.ToArray())
            [void]$any.Wait(250)

            if ($null -ne $outTask -and $outTask.IsCompleted) {
                $line = $outTask.GetAwaiter().GetResult()
                if ($null -eq $line) {
                    $outTask = $null
                } else {
                    $clean = Strip-Ansi $line
                    if (-not [string]::IsNullOrWhiteSpace($clean)) {
                        Write-Log "[$Tag] $clean"
                        $dirtyTail = $true
                        if ($clean -match '(Error:|Exception:|FATAL|ERROR:|Traceback)') { $lastErr = $clean }
                    }
                    $outTask = $proc.StandardOutput.ReadLineAsync()
                }
            }

            if ($null -ne $errTask -and $errTask.IsCompleted) {
                $line = $errTask.GetAwaiter().GetResult()
                if ($null -eq $line) {
                    $errTask = $null
                } else {
                    $clean = Strip-Ansi $line
                    if (-not [string]::IsNullOrWhiteSpace($clean)) {
                        if (($Tag -in @('train_lora', 'continuous_trainer')) -and $clean -match 'Loading weights:\s*(\d+)%.*?(\d+/\d+)') {
                            $loadPct = [int]$Matches[1]
                            $loadFrac = $Matches[2]
                            $script:PendingLoadFields = @{
                                stageDetail = "Loading local Qwen4 GGUF weights: $loadPct% ($loadFrac)"
                                progressPct = [Math]::Round($loadPct * 0.20, 1)
                            }
                            $dirtyTail = $true
                        } elseif ($clean -match '^remark:\s*<unknown>:') {
                            # Skip noisy Triton/LLVM PTXAS remark spam in dashboard logTail
                        } else {
                            Write-Log "[$Tag] $clean"
                            $dirtyTail = $true
                        }
                        if ($clean -match '(Error:|Exception:|FATAL|ERROR:|Traceback|RuntimeError|ValueError|StopIteration|ModuleNotFoundError|FileNotFoundError)') {
                            $lastErr = $clean
                        }
                    }
                    $errTask = $proc.StandardError.ReadLineAsync()
                }
            }

            if ($dirtyTail -and (([DateTime]::UtcNow - $script:LastTailFlush).TotalMilliseconds -ge 750)) {
                if ($script:PendingLoadFields) {
                    Update-TrainingStatus -Fields $script:PendingLoadFields
                    $script:PendingLoadFields = $null
                } elseif (-not $UpdateChildPid) {
                    Update-TrainingStatus -IncludeLogTail
                }
                $script:LastTailFlush = [DateTime]::UtcNow
                $dirtyTail = $false
            }
        }

        $proc.WaitForExit()
        $code = $proc.ExitCode
    } finally {
        if ($UpdateChildPid) {
            if (-not $proc.HasExited) {
                Stop-ActiveChild
            } else {
                $script:ActiveChildProcess = $null
                try { $proc.Dispose() } catch { }
            }
            Update-TrainingStatus -Fields @{ childPid = 0 } -IncludeLogTail
        } else {
            try {
                if (-not $proc.HasExited) { $proc.Kill() }
                $proc.Dispose()
            } catch { }
        }
    }

    if ($dirtyTail) {
        Update-TrainingStatus -IncludeLogTail
        $script:LastTailFlush = [DateTime]::UtcNow
    }

    $script:LastChildExitCode = $code
    $script:LastChildErrorLine = $lastErr
    if (-not $IgnoreExitCode -and $code -ne 0) {
        if ($lastErr) { throw "$Tag failed (exit $code): $lastErr" }
        throw "$Tag exited with code $code"
    }
}

function Test-ContinuousEnabled {
    if ($script:ContinuousDisabledByRun) { return $false }
    if ($Continuous) { return $true }
    if (Test-Path -LiteralPath $ContinuousModeFile) {
        try {
            $cm = Get-Content -LiteralPath $ContinuousModeFile -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($null -ne $cm -and $cm.continuousEnabled -eq $true) { return $true }
        } catch { }
    }
    return $false
}

function Set-ContinuousModeState([bool]$Enabled, [string]$PauseReason = "") {
    if (-not $Enabled) { $script:ContinuousDisabledByRun = $true }
    try {
        $obj = [ordered]@{
            continuousEnabled = $Enabled
            updatedUtc        = [DateTimeOffset]::UtcNow.ToString("o")
        }
        if ($PauseReason) { $obj["pauseReason"] = $PauseReason }
        $tmp = "$ContinuousModeFile.tmp.$PID"
        [System.IO.File]::WriteAllText($tmp, ($obj | ConvertTo-Json -Depth 4), [System.Text.UTF8Encoding]::new($false))
        Move-Item -LiteralPath $tmp -Destination $ContinuousModeFile -Force
    } catch { }
}

function Get-EngineMode {
    if (Test-Path -LiteralPath $EngineConfigPath) {
        try {
            $ec = Get-Content -LiteralPath $EngineConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($ec.mode) { return [string]$ec.mode }
        } catch { }
    }
    return "ollama"
}

function Write-DiskWarningIfLow {
    try {
        $cFreeGb = [math]::Round((Get-PSDrive -Name C -ErrorAction Stop).Free / 1GB, 1)
        if ($cFreeGb -lt $CWarnFreeGb) {
            $w = ("LOW_DISK (C:\): {0:N1} GB free < {1:N1} GB threshold (existing Ollama blobs left untouched)." -f $cFreeGb, $CWarnFreeGb)
            Write-Log "DISK_WARN $w"
            return @($w)
        }
    } catch { }
    return @()
}

function Invoke-PyStep {
    param([string]$Tag, [string[]]$PyArgs)
    $pyEnv = @{
        "HF_HOME"                        = $HfHome
        "HUGGINGFACE_HUB_CACHE"          = (Join-Path $HfHome "hub")
        "HF_DATASETS_CACHE"              = (Join-Path $HfHome "datasets")
        "HF_HUB_DISABLE_SYMLINKS_WARNING" = "1"
        "HF_HUB_DISABLE_TELEMETRY"       = "1"
        "TOKENIZERS_PARALLELISM"         = "false"
        "PYTHONUNBUFFERED"               = "1"
        "PYTHONUTF8"                     = "1"
        "PYTHONIOENCODING"               = "utf-8"
    }
    Invoke-ProcessClean -Tag $Tag -FilePath $PythonExe -ArgumentList $PyArgs -ExtraEnv $pyEnv -UpdateChildPid
}

function Test-PastCutoff {
    if ($Force -or (Test-ContinuousEnabled)) { return $false }
    $now = Get-Date
    return (($now.Hour * 100) + $now.Minute) -ge 545
}

function Test-QuietHoursShanghai {
    try {
        $tz = [System.TimeZoneInfo]::FindSystemTimeZoneById("China Standard Time")
        $shanghai = [System.TimeZoneInfo]::ConvertTimeFromUtc([DateTime]::UtcNow, $tz)
    } catch {
        $shanghai = Get-Date
    }
    $hhmm = ($shanghai.Hour * 100) + $shanghai.Minute
    return ($hhmm -ge 30 -and $hhmm -lt 600)
}

$script:OllamaWasRunning = $false

function Stop-OllamaForTraining {
    if ($DryRun) { return }
    [void](Write-DiskWarningIfLow)
    if ((Get-EngineMode) -eq "llama-server" -and (Test-Path -LiteralPath $SwitchEngineScript)) {
        Write-Log "Draining llama-router + llama-server.exe via switch-engine.mjs --drain-for-lora..."
        try {
            $nodeExe = (Get-Command node -ErrorAction SilentlyContinue).Source
            if ($nodeExe) { & $nodeExe $SwitchEngineScript --drain-for-lora | ForEach-Object { Write-Log "[switch-engine] $_" } }
        } catch { Write-Log "WARN: switch-engine drain failed: $($_.Exception.Message)" }
    }
    $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($ollamaCmd -and (Get-Process -Name "ollama" -ErrorAction SilentlyContinue)) {
        Invoke-ProcessClean -Tag "ollama" -FilePath $ollamaCmd.Source -ArgumentList @("stop", $OllamaLiveTag) -IgnoreExitCode
        Invoke-ProcessClean -Tag "ollama" -FilePath $ollamaCmd.Source -ArgumentList @("stop", $OllamaCandTag) -IgnoreExitCode
        Start-Sleep -Seconds 1
    }
    foreach ($procName in @("ollama app", "ollama", "llama-server", "ollama_llama_server")) {
        $procs = Get-Process -Name $procName -ErrorAction SilentlyContinue
        if ($procs) {
            Write-Log "Pausing $procName ($($procs.Count) proc) to protect GPU VRAM and host RAM during training..."
            $procs | Stop-Process -Force -ErrorAction SilentlyContinue
        }
    }
    Start-Sleep -Seconds 2
    for ($vi = 0; $vi -lt 10; $vi++) {
        try {
            $nv = (& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null | Select-Object -First 1).Trim()
            if ($nv -and ([int]$nv -ge 18000)) { Write-Log "VRAM ready: ${nv} MiB free"; return }
            Write-Log "Waiting for GPU VRAM release (${nv} MiB free < 18000 MiB)..."
        } catch { return }
        Start-Sleep -Seconds 2
    }
    throw "GPU VRAM did not clear above 18000 MiB after draining; aborting to avoid driver crash."
}

function Ensure-OllamaRunning {
    if ($DryRun) { return $true }
    try {
        [void](Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 4 -ErrorAction Stop)
        return $true
    } catch { }

    Write-Log "Ollama recovery: starting Ollama daemon..."
    # Ensure Machine + User OLLAMA_* env vars are set in current process so child inherits them
    foreach ($scope in @("Machine", "User")) {
        foreach ($entry in [Environment]::GetEnvironmentVariables($scope).GetEnumerator()) {
            if ($entry.Key -like "OLLAMA*") {
                [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, "Process")
            }
        }
    }

    $ollamaExe = $null
    $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($ollamaCmd) { $ollamaExe = $ollamaCmd.Source }
    if (-not $ollamaExe) {
        $candExe = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
        if (Test-Path $candExe) { $ollamaExe = $candExe }
    }
    if (-not $ollamaExe) {
        Write-Log "Ollama recovery warning: ollama.exe executable not found."
        return $false
    }

    $launched = $false
    try {
        # Detached via WMI Win32_Process.Create so it works identically in interactive, SSH, and Task Scheduler sessions
        $startup = New-CimInstance -ClassName Win32_ProcessStartup -Property @{ ShowWindow = [uint16]0 } -ClientOnly
        $wmiRes = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
            CommandLine               = "`"$ollamaExe`" serve"
            ProcessStartupInformation = $startup
        }
        if ($wmiRes -and $wmiRes.ReturnValue -eq 0) {
            Write-Log "Ollama recovery: launched detached ollama.exe serve (PID=$($wmiRes.ProcessId))."
            $launched = $true
        }
    } catch {
        Write-Log "Ollama recovery WMI fallback: $($_.Exception.Message)"
    }
    if (-not $launched) {
        Start-Process -FilePath $ollamaExe -ArgumentList @("serve") -WindowStyle Hidden
    }

    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Seconds 1
        try {
            [void](Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 3 -ErrorAction Stop)
            Write-Log "Ollama recovery: API is back online."
            return $true
        } catch { }
    }
    Write-Log "Ollama recovery warning: timed out waiting for http://127.0.0.1:11434/api/tags"
    return $false
}

function Stop-EvalOllama {
    if ($null -ne $script:EvalOllamaProc) {
        try { if (-not $script:EvalOllamaProc.HasExited) { & taskkill /F /T /PID $script:EvalOllamaProc.Id 2>$null | Out-Null } } catch { }
        try { $script:EvalOllamaProc.Dispose() } catch { }
        $script:EvalOllamaProc = $null
    }
}

function Start-EvalOllama {
    if ($DryRun) { return $true }
    Stop-EvalOllama
    $exe = (Get-Command ollama -ErrorAction SilentlyContinue).Source
    if (-not $exe) { $cand = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"; if (Test-Path -LiteralPath $cand) { $exe = $cand } }
    if (-not $exe) { throw "Eval Ollama binary not found." }
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $exe; $psi.Arguments = "serve"; $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
    foreach ($scope in @("Machine", "User")) {
        foreach ($entry in [Environment]::GetEnvironmentVariables($scope).GetEnumerator()) {
            if ($entry.Key -like "OLLAMA*") { $psi.EnvironmentVariables[$entry.Key] = [string]$entry.Value }
        }
    }
    $psi.EnvironmentVariables["OLLAMA_HOST"] = "127.0.0.1:$EvalOllamaPort"
    $proc = [System.Diagnostics.Process]::Start($psi)
    $script:EvalOllamaProc = $proc
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        try {
            $ver = [string](Invoke-RestMethod -Uri "$EvalOllamaUrl/api/version" -TimeoutSec 2 -ErrorAction Stop).version
            if ($ver -match "llama-router") { throw "Port $EvalOllamaPort returned llama-router ($ver)!" }
            if ($ver) { Write-Log "Isolated eval Ollama ready on $EvalOllamaUrl (PID=$($proc.Id), version=$ver)"; return $true }
        } catch { }
    }
    Stop-EvalOllama; throw "Timed out waiting for isolated native Ollama on $EvalOllamaUrl"
}

function Invoke-OllamaRecovery {
    if ($DryRun) { return }
    try {
        if (-not (Ensure-OllamaRunning)) { return }
        $tagsResp = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 10 -ErrorAction Stop
        $tagNames = @()
        if ($tagsResp -and $tagsResp.models) {
            $tagNames = @($tagsResp.models | ForEach-Object { $_.name })
        }
        Write-Log "Ollama recovery: API reachable ($($tagNames.Count) tags)."
        if (Test-QuietHoursShanghai) {
            Write-Log "Ollama recovery: inside quiet hours (00:30-06:00 Asia/Shanghai); skipping model warm-up."
            return
        }
        Write-Log "Ollama recovery: warming $OllamaLiveTag (1-token keep_alive)..."
        $body = @{
            model      = $OllamaLiveTag
            prompt     = "ok"
            stream     = $false
            keep_alive = "30m"
            options    = @{
                num_predict = 1
                temperature = 0
            }
        } | ConvertTo-Json -Depth 4
        $warm = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/generate" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 180 -ErrorAction Stop
        Write-Log "Ollama recovery: warmed $OllamaLiveTag (done=$($warm.done))."
    } catch {
        Write-Log "Ollama recovery warning: $($_.Exception.Message)"
    }
}

function Invoke-EngineRecovery {
    if ($DryRun) { return }
    Stop-EvalOllama
    $mode = Get-EngineMode
    if ($mode -eq "llama-server" -and (Test-Path -LiteralPath $SwitchEngineScript)) {
        try {
            $nodeExe = (Get-Command node -ErrorAction SilentlyContinue).Source
            if (-not $nodeExe) { throw "node.exe not found for switch-engine recovery." }
            Write-Log "Engine recovery: reconciling llama-server + llama-router via switch-engine.mjs --ensure..."
            & $nodeExe $SwitchEngineScript --ensure --force | ForEach-Object { Write-Log "[switch-engine] $_" }
            $eh = Invoke-RestMethod -Uri "http://127.0.0.1:11436/health" -TimeoutSec 5 -ErrorAction Stop
            $rh = Invoke-RestMethod -Uri "http://127.0.0.1:11434/router/health" -TimeoutSec 5 -ErrorAction Stop
            $rv = [string](Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version" -TimeoutSec 5 -ErrorAction Stop).version
            $tags = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 5 -ErrorAction Stop
            $tagDigest = [string]($tags.models | Select-Object -First 1).digest
            $activeDigest = ""
            if (Test-Path -LiteralPath $ActiveModelFile) {
                $activeDigest = ([string](Get-Content -LiteralPath $ActiveModelFile -Raw -Encoding UTF8 | ConvertFrom-Json).digest) -replace '^sha256:', ''
            }
            Write-Log "Engine recovery verified: engine=$($eh.status) routerOk=$($rh.ok) version=$rv tagDigestMatch=$($activeDigest -and ($tagDigest -replace '^sha256:','') -eq $activeDigest)"
        } catch {
            Write-Log "ERROR: Engine recovery (llama-server) failed: $($_.Exception.Message)"
        }
        return
    }
    Invoke-OllamaRecovery
}

if (Test-Path -LiteralPath $RunLockFile) {
    try {
        $lk = Get-Content -LiteralPath $RunLockFile -Raw -Encoding UTF8 | ConvertFrom-Json
        $lkPid = [int]$lk.pid
        if ($lkPid -gt 0 -and $lkPid -ne $PID) {
            $lp = Get-Process -Id $lkPid -ErrorAction SilentlyContinue
            if ($lp -and ((-not $lk.startUtc) -or $lp.StartTime.ToUniversalTime().ToString("o") -eq [string]$lk.startUtc)) {
                Write-Log "Another training run owns run-lock.json (PID $lkPid). Exiting."
                exit 0
            }
        }
    } catch { }
}
try {
    $myStart = (Get-Process -Id $PID).StartTime.ToUniversalTime().ToString("o")
    $lkObj = [ordered]@{ pid = $PID; startUtc = $myStart; startedUtc = $StartedUtc }
    [System.IO.File]::WriteAllText("$RunLockFile.tmp.$PID", ($lkObj | ConvertTo-Json -Compress), [System.Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath "$RunLockFile.tmp.$PID" -Destination $RunLockFile -Force
    $script:OwnsRunLock = $true
} catch { }

function Release-RunLock {
    if ($script:OwnsRunLock -and (Test-Path -LiteralPath $RunLockFile)) {
        try {
            $lk = Get-Content -LiteralPath $RunLockFile -Raw -Encoding UTF8 | ConvertFrom-Json
            if ([int]$lk.pid -eq $PID) { Remove-Item -LiteralPath $RunLockFile -Force -ErrorAction SilentlyContinue }
        } catch { }
        $script:OwnsRunLock = $false
    }
}

$prev = Read-TrainingStatus
$lastResult    = if ($prev -and $prev.lastResult) { [string]$prev.lastResult } else { "" }
$lastScore     = if ($prev -and $null -ne $prev.lastScore) { $prev.lastScore } else { $null }
$baselineScore = if ($prev -and $null -ne $prev.baselineScore) { $prev.baselineScore } else { $null }
$activeVersion = if ($prev -and $prev.activeVersion) { [string]$prev.activeVersion } else { "base" }

if ($prev -and ($prev.state -in @("running", "evaluating")) -and $prev.pid -and ([int]$prev.pid -ne $PID)) {
    if (Get-Process -Id ([int]$prev.pid) -ErrorAction SilentlyContinue) {
        Write-Log "Another training run is already active (PID $($prev.pid), stage=$($prev.stage)). Exiting."
        exit 0
    }
}

$IsContinuousMode = Test-ContinuousEnabled
if ($Continuous -and -not (Test-Path -LiteralPath $StopFlagFile)) {
    Set-ContinuousModeState $true
    $IsContinuousMode = $true
}

if (Test-PastCutoff) {
    $msg = "Skipped: past 05:45 local cutoff (use -Force to override)"
    Write-Log $msg
    Update-TrainingStatus -Fields @{
        state         = "idle"
        stage         = "cutoff_0545"
        stageDetail   = $msg
        startedUtc    = $StartedUtc
        lastResult    = $msg
        lastScore     = $lastScore
        activeVersion = $activeVersion
        pid           = 0
        childPid      = 0
    } -IncludeLogTail
    exit 0
}

if (-not (Test-Path $PythonExe)) {
    $errMsg = "Python venv not found at $PythonExe (run A:\qwen4-lora\setup-venv.ps1 first)"
    Write-Log "ERROR: $errMsg"
    Update-TrainingStatus -Fields @{
        state         = "failed"
        stage         = "init"
        stageDetail   = $errMsg
        startedUtc    = $StartedUtc
        lastResult    = $errMsg
        lastScore     = $lastScore
        activeVersion = $activeVersion
        pid           = 0
        childPid      = 0
    } -IncludeLogTail
    exit 1
}

$currentStage = "init"
$finalWritten = $false
$exitCode = 0

function Update-ContinuousMetricsAfterEval([bool]$Promoted, $NewTestingLoss, [int]$DeltaPromoted) {
    if (-not (Test-Path -LiteralPath $ContinuousMetricsFile)) { return }
    try {
        $cm = Get-Content -LiteralPath $ContinuousMetricsFile -Raw -Encoding UTF8 | ConvertFrom-Json
        $patch = @{ improvedSincePromote = 0; worseStreak = 0 }
        if ($Promoted) {
            if ($null -ne $NewTestingLoss) {
                $patch["liveTestingLoss"] = [double]$NewTestingLoss
                $patch["bestTestingLoss"] = [double]$NewTestingLoss
            }
            $patch["fit"] = $null
            $patch["consecutiveRejections"] = 0
            $patch["promotedCount"] = ([int]$cm.promotedCount) + $DeltaPromoted
        } else {
            if ($null -ne $cm.liveTestingLoss) { $patch["bestTestingLoss"] = [double]$cm.liveTestingLoss }
            if ($null -ne $cm.liveTaskLosses) { $patch["bestTaskLosses"] = $cm.liveTaskLosses }
            # Preserve FitController window across rejections; mark reload so trainer skips jump penalty cleanly
            $patch["pendingReloadRestored"] = $true
        }
        [void](Invoke-StatusWriterPatch -TargetFile $ContinuousMetricsFile -Fields $patch -NoTimestamp)
    } catch { }
}

if ($IsContinuousMode -and -not $DryRun) {
    try {
        Write-Log "Starting CONTINUOUS Qwen4 rsLoRA supervisor (PID=$PID, MaxRounds=$MaxRounds)"
        $crashRetries = 0
        $continuousProfileIdx = 0
        $maxProfileIdx = if ($cfg -and $cfg.gpu_saturation_profiles) { [Math]::Max(0, $cfg.gpu_saturation_profiles.Count - 1) } else { 4 }
        $finalState = "stopped"
        $finalMsg = "Stopped by user"

        while ($true) {
            if ((Test-Path -LiteralPath $StopFlagFile) -or -not (Test-ContinuousEnabled)) {
                $finalState = "stopped"
                $finalMsg = "Stopped by user"
                break
            }

            $currentStage = "freeing_vram"
            Update-TrainingStatus -Fields @{
                state             = "running"
                stage             = "freeing_vram"
                stageIndex        = 1
                stageTotal        = 5
                stageDetail       = "Freeing VRAM & suspending Ollama for continuous rsLoRA..."
                startedUtc        = $StartedUtc
                continuousEnabled = $true
                stopRequested     = $false
                pid               = $PID
                childPid          = 0
            } -IncludeLogTail
            Stop-OllamaForTraining

            $currentStage = "train_lora"
            $pyArgs = @((Join-Path $ScriptsDir "continuous_trainer.py"), "--config", $ConfigPath, "--profile-index", "$continuousProfileIdx")
            if ($MaxRounds -gt 0) { $pyArgs += @("--max-rounds", "$MaxRounds") }
            if ($StageOnExit) { $pyArgs += "--stage-on-exit" }

            $pyEnv = @{
                "HF_HOME"                         = $HfHome
                "HUGGINGFACE_HUB_CACHE"           = (Join-Path $HfHome "hub")
                "HF_DATASETS_CACHE"               = (Join-Path $HfHome "datasets")
                "HF_HUB_DISABLE_SYMLINKS_WARNING" = "1"
                "HF_HUB_DISABLE_TELEMETRY"        = "1"
                "TOKENIZERS_PARALLELISM"          = "false"
                "PYTORCH_CUDA_ALLOC_CONF"         = "max_split_size_mb:128,garbage_collection_threshold:0.8"
                "UNSLOTH_GC_PINNED_MAX_GB"        = $(if ($cfg -and $null -ne $cfg.gc_pinned_max_gb) { "$($cfg.gc_pinned_max_gb)" } else { "4" })
                "PYTHONUNBUFFERED"                = "1"
                "PYTHONUTF8"                      = "1"
                "PYTHONIOENCODING"                = "utf-8"
            }
            Invoke-ProcessClean -Tag "continuous_trainer" -FilePath $PythonExe -ArgumentList $pyArgs -ExtraEnv $pyEnv -IgnoreExitCode -UpdateChildPid
            $rc = [int]$script:LastChildExitCode
            Write-Log "continuous_trainer.py exited with code $rc"

            if ($rc -eq 42 -or $rc -eq 43) {
                $crashRetries = 0
                if (-not (Test-Path -LiteralPath $PendingPromotionFile)) {
                    Write-Log "WARN: exit code $rc without pending-promotion.json; continuing/stopping safely."
                    if ($rc -eq 43) { $finalState = "stopped"; $finalMsg = "Stopped cleanly"; break }
                    continue
                }
                $pend = Get-Content -LiteralPath $PendingPromotionFile -Raw -Encoding UTF8 | ConvertFrom-Json
                $candVer = [string]$pend.version
                $candTestLoss = $pend.testingLoss

                $currentStage = "export_adapter"
                Update-TrainingStatus -Fields @{
                    state       = "evaluating"
                    stage       = "export_adapter"
                    stageIndex  = 5
                    stageTotal  = 5
                    stageDetail = "Exporting $candVer (rsLoRA + shared_expert), creating Ollama candidate & freeing merged GGUF..."
                } -IncludeLogTail
                [void](Start-EvalOllama)
                try {
                    Invoke-PyStep "export_adapter" @((Join-Path $ScriptsDir "export_adapter.py"), "--config", $ConfigPath, "--version", $candVer, "--candidate-tag", $OllamaCandTag, "--ollama-url", $EvalOllamaUrl)
                    $currentStage = "eval_and_promote"
                    Update-TrainingStatus -Fields @{
                        state = "evaluating"; stage = "eval_and_promote"; stageIndex = 5; stageTotal = 5
                        stageDetail = "Evaluating $candVer on 10 probes + 88 AA probes (isolated :$EvalOllamaPort)..."
                    } -IncludeLogTail
                    $evalArgs = @(
                        (Join-Path $ScriptsDir "eval_and_promote.py"), "--config", $ConfigPath, "--version", $candVer,
                        "--live-tag", $OllamaLiveTag, "--base-tag", $OllamaBaseTag, "--candidate-tag", $OllamaCandTag,
                        "--ollama-url", $EvalOllamaUrl, "--pending-promotion", $PendingPromotionFile
                    )
                    if ($null -ne $candTestLoss) { $evalArgs += @("--testing-loss", "$candTestLoss") }
                    if ($null -ne $pend.auditLoss) { $evalArgs += @("--audit-loss", "$($pend.auditLoss)") }
                    if ($null -ne $pend.liveAuditLoss) { $evalArgs += @("--live-audit-loss", "$($pend.liveAuditLoss)") }
                    if ($null -ne $pend.auditPairedSe) { $evalArgs += @("--audit-paired-se", "$($pend.auditPairedSe)") }
                    if ($null -ne $pend.auditPairedZ) { $evalArgs += @("--audit-paired-z", "$($pend.auditPairedZ)") }
                    Invoke-PyStep "eval_and_promote" $evalArgs
                } finally { Stop-EvalOllama }

                Remove-Item -LiteralPath $PendingPromotionFile -Force -ErrorAction SilentlyContinue

                $wasPromoted = $false
                $latestRep = Join-Path $ReportsDir "latest.json"
                $consecRej = 0
                if (Test-Path -LiteralPath $latestRep) {
                    try {
                        $rep = Get-Content -LiteralPath $latestRep -Raw -Encoding UTF8 | ConvertFrom-Json
                        $wasPromoted = ($rep.promoted -eq $true)
                        if ($null -ne $rep.consecutive_rejections) { $consecRej = [int]$rep.consecutive_rejections }
                        if ($wasPromoted) {
                            $activeVersion = $candVer; $finalState = "promoted"
                            $finalMsg = "Promoted $candVer (overwrote $OllamaLiveTag & synced local-aide)"
                        } else {
                            $finalMsg = "Kept $activeVersion ($($rep.decision))"
                        }
                    } catch { }
                }
                Update-ContinuousMetricsAfterEval -Promoted $wasPromoted -NewTestingLoss $candTestLoss -DeltaPromoted $(if ($wasPromoted) { 1 } else { 0 })
                if (-not $wasPromoted -and $consecRej -ge $MaxConsecRejections) {
                    Set-ContinuousModeState $false "max_consecutive_rejections"
                    $finalState = "paused_rejections"
                    $finalMsg = "Paused after $consecRej consecutive rejections (active=$activeVersion)"
                    Update-TrainingStatus -Fields @{ loopHealth = "paused_rejections"; consecutiveRejections = $consecRej } -IncludeLogTail
                    break
                }
                if ($rc -eq 43 -or (Test-Path -LiteralPath $StopFlagFile) -or -not (Test-ContinuousEnabled)) {
                    if (-not $wasPromoted) { $finalState = "done" }
                    break
                }
                if ($MaxRounds -gt 0) {
                    Set-ContinuousModeState $false "max_rounds_complete"
                    if (-not $wasPromoted) { $finalState = "done" }
                    break
                }
                continue
            }

            if ($rc -eq 44) {
                if ($continuousProfileIdx -lt $maxProfileIdx) {
                    $continuousProfileIdx++
                    $crashRetries = 0
                    Write-Log "CUDA OOM step-down requested (exit 44); relaunching continuous_trainer cleanly at profile-index=$continuousProfileIdx/$maxProfileIdx..."
                    Update-TrainingStatus -Fields @{
                        state       = "running"
                        stage       = "train_lora"
                        stageDetail = "CUDA OOM recovery: stepping down to VRAM profile #$continuousProfileIdx..."
                    } -IncludeLogTail
                    Start-Sleep -Seconds 5
                    continue
                }
                throw "continuous_trainer exhausted all VRAM saturation profiles with CUDA OOM (exit 44)"
            }

            if ($rc -eq 0) {
                if ($MaxRounds -gt 0) { Set-ContinuousModeState $false "max_rounds_complete" }
                $finalState = "stopped"
                $finalMsg = "Stopped cleanly"
                break
            }

            if ((Test-Path -LiteralPath $StopFlagFile) -or -not (Test-ContinuousEnabled)) {
                $finalState = "stopped"
                $finalMsg = "Stopped by user"
                break
            }
            $crashRetries++
            Write-Log "WARN: continuous_trainer unexpected exit $rc (retry $crashRetries/3)"
            if ($crashRetries -ge 3) {
                throw "continuous_trainer crashed 3 consecutive times (last exit=$rc)"
            }
            Start-Sleep -Seconds 15
        }

        Remove-Item -LiteralPath $StopFlagFile -Force -ErrorAction SilentlyContinue
        $curAfter = Read-TrainingStatus
        Update-TrainingStatus -Fields @{
            state             = $finalState
            stage             = "done"
            stageDetail       = $finalMsg
            stageIndex        = 5
            stageTotal        = 5
            progressPct       = 100
            etaSec            = 0
            continuousEnabled = (Test-ContinuousEnabled)
            stopRequested     = $false
            lastResult        = $finalMsg
            activeVersion     = if ($curAfter -and $curAfter.activeVersion) { [string]$curAfter.activeVersion } else { $activeVersion }
            pid               = 0
            childPid          = 0
        } -IncludeLogTail
        $finalWritten = $true
        Write-Log "Continuous supervisor finished cleanly: state=$finalState, result=$finalMsg"
    } catch {
        $errMsg = $_.Exception.Message
        Write-Log "ERROR (continuous): $errMsg"
        Remove-Item -LiteralPath $StopFlagFile -Force -ErrorAction SilentlyContinue
        Update-TrainingStatus -Fields @{
            state             = "failed"
            stage             = $currentStage
            stageDetail       = $errMsg
            lastResult        = $errMsg
            continuousEnabled = (Test-ContinuousEnabled)
            stopRequested     = $false
            pid               = 0
            childPid          = 0
        } -IncludeLogTail
        $finalWritten = $true
        $exitCode = 1
    } finally {
        Stop-ActiveChild
        if (-not $finalWritten) {
            Update-TrainingStatus -Fields @{
                state             = "stopped"
                stage             = $currentStage
                stageDetail       = "Interrupted"
                lastResult        = "Interrupted"
                continuousEnabled = (Test-ContinuousEnabled)
                stopRequested     = $false
                pid               = 0
                childPid          = 0
            } -IncludeLogTail
        }
        Invoke-EngineRecovery
        $cleanupScript = Join-Path $BaseDir "cleanup-storage.ps1"
        if (-not $DryRun -and (Test-Path -LiteralPath $cleanupScript)) {
            try {
                Write-Log "Running post-training storage cleanup (downloaded data + superseded adapters)..."
                & $cleanupScript -ConfigPath $ConfigPath -KeepPromotedPeftCount 1 -KeepRejectedCount 0 -CleanDownloadedData -PruneUnpromoted | ForEach-Object { Write-Log "[cleanup] $_" }
            } catch { Write-Log "WARN: post-training cleanup note: $($_.Exception.Message)" }
        }
        Release-RunLock
    }
    exit $exitCode
}

try {
    Write-Log "Starting Local-Aide Qwen4 LoRA pipeline (PID=$PID, Python=$PythonExe, Force=$Force, MaxSteps=$MaxSteps, DryRun=$DryRun)"
    Update-TrainingStatus -Fields @{
        state             = "running"
        stage             = "freeing_vram"
        stageDetail       = "Freeing GPU VRAM for training..."
        stageIndex        = 1
        stageTotal        = 5
        startedUtc        = $StartedUtc
        etaSec            = $null
        step              = 0
        totalSteps        = 0
        epoch             = 0.0
        totalEpochs       = 0.0
        progressPct       = 0
        loss              = $null
        startLoss         = $null
        bestLoss          = $null
        evalLoss          = $null
        learningRate      = $null
        gradNorm          = $null
        trainTokensPerSec = $null
        samplesPerSec     = $null
        lossHistory       = @()
        evalLossHistory   = @()
        downloadGb        = 0.0
        downloadTotalGb   = 0.0
        baselineScore     = $baselineScore
        lastScore         = $lastScore
        lastResult        = ""
        activeVersion     = $activeVersion
        pid               = $PID
        childPid          = 0
    } -IncludeLogTail

    # Stage 1: Free VRAM & pause Ollama daemon so LAN traffic cannot reload model mid-training
    $currentStage = "freeing_vram"
    Stop-OllamaForTraining

    # Stage 2: Prepare dataset
    $currentStage = "prepare_dataset"
    Update-TrainingStatus -Fields @{
        state       = "running"
        stage       = $currentStage
        stageIndex  = 2
        stageTotal  = 5
        stageDetail = "Preparing, redacting, and filtering dataset..."
        progressPct = 0
    } -IncludeLogTail
    Invoke-PyStep "prepare_dataset" @((Join-Path $ScriptsDir "prepare_dataset.py"), "--status-file", $StatusPath)

    if (-not $DryRun -and (-not (Test-Path $TrainJsonl) -or (Get-Item $TrainJsonl).Length -eq 0)) {
        $msg = "Skipped: no new training rows in $TrainJsonl yet"
        Write-Log $msg
        Update-TrainingStatus -Fields @{
            state         = "idle"
            stage         = "no_new_data"
            stageDetail   = $msg
            lastResult    = $msg
            lastScore     = $lastScore
            activeVersion = $activeVersion
            pid           = 0
            childPid      = 0
        } -IncludeLogTail
        $finalWritten = $true
        exit 0
    }

    # Stage 3: Train LoRA (with automatic process-level CUDA OOM step-down retry)
    $currentStage = "train_lora"
    $maxProfileIdx = if ($cfg -and $cfg.gpu_saturation_profiles) { [Math]::Max(0, $cfg.gpu_saturation_profiles.Count - 1) } else { 4 }
    $trainPyEnv = @{
        "HF_HOME"                         = $HfHome
        "HUGGINGFACE_HUB_CACHE"           = (Join-Path $HfHome "hub")
        "HF_DATASETS_CACHE"               = (Join-Path $HfHome "datasets")
        "HF_HUB_DISABLE_SYMLINKS_WARNING" = "1"
        "HF_HUB_DISABLE_TELEMETRY"        = "1"
        "TOKENIZERS_PARALLELISM"          = "false"
        "PYTORCH_CUDA_ALLOC_CONF"         = "max_split_size_mb:128,garbage_collection_threshold:0.8"
        "UNSLOTH_GC_PINNED_MAX_GB"        = $(if ($cfg -and $null -ne $cfg.gc_pinned_max_gb) { "$($cfg.gc_pinned_max_gb)" } else { "4" })
        "PYTHONUNBUFFERED"                = "1"
        "PYTHONUTF8"                      = "1"
        "PYTHONIOENCODING"                = "utf-8"
    }
    $trainProfileIdx = 0
    while ($true) {
        Update-TrainingStatus -Fields @{
            state       = "running"
            stage       = $currentStage
            stageIndex  = 3
            stageTotal  = 5
            stageDetail = $(if ($trainProfileIdx -eq 0) { "Launching Unsloth Direct-GGUF QLoRA trainer..." } else { "CUDA OOM recovery: retrying train_lora on VRAM profile #$trainProfileIdx..." })
            progressPct = 0
        } -IncludeLogTail
        $trainArgs = @((Join-Path $ScriptsDir "train_lora.py"), "--config", $ConfigPath, "--profile-index", "$trainProfileIdx")
        if ($MaxSteps -gt 0) { $trainArgs += @("--max-steps", "$MaxSteps") }
        if ($DryRun) { $trainArgs += "--dry-run" }
        Invoke-ProcessClean -Tag "train_lora" -FilePath $PythonExe -ArgumentList $trainArgs -ExtraEnv $trainPyEnv -IgnoreExitCode -UpdateChildPid
        $trainRc = [int]$script:LastChildExitCode
        if ($trainRc -eq 0) {
            break
        }
        if ($trainRc -eq 44 -and -not $DryRun -and $trainProfileIdx -lt $maxProfileIdx) {
            $trainProfileIdx++
            Write-Log "CUDA OOM step-down requested by train_lora (exit 44); relaunching cleanly at profile-index=$trainProfileIdx/$maxProfileIdx..."
            Start-Sleep -Seconds 5
            continue
        }
        $detail = if ($script:LastChildErrorLine) { ": $($script:LastChildErrorLine)" } else { "" }
        throw "train_lora failed (exit $trainRc)$detail"
    }

    $mid = Read-TrainingStatus
    if ($mid -and $mid.activeVersion) { $activeVersion = [string]$mid.activeVersion }

    # Stage 4: Export adapter (start isolated eval Ollama so `ollama create` never hits llama-router)
    $currentStage = "export_adapter"
    if (-not $DryRun) { [void](Start-EvalOllama) }
    try {
        Update-TrainingStatus -Fields @{
            state = "running"; stage = $currentStage; stageIndex = 4; stageTotal = 5
            stageDetail = "Exporting PEFT adapter to GGUF and merging shard 1..."; progressPct = 0
        } -IncludeLogTail
        $exportArgs = @((Join-Path $ScriptsDir "export_adapter.py"), "--config", $ConfigPath, "--candidate-tag", $OllamaCandTag, "--ollama-url", $EvalOllamaUrl)
        if ($DryRun) { $exportArgs += "--dry-run" }
        Invoke-PyStep "export_adapter" $exportArgs

        # Stage 5: Evaluate & Promote
        $finalState = "idle"
        $finalMsg   = "Dry run completed successfully"
        if (-not $DryRun) {
            $currentStage = "eval_and_promote"
            Update-TrainingStatus -Fields @{
                state = "evaluating"; stage = $currentStage; stageIndex = 5; stageTotal = 5
                stageDetail = "Evaluating live vs candidate on probes (isolated :$EvalOllamaPort)..."; progressPct = 0
            } -IncludeLogTail
            Invoke-PyStep "eval_and_promote" @(
                (Join-Path $ScriptsDir "eval_and_promote.py"), "--config", $ConfigPath,
                "--live-tag", $OllamaLiveTag, "--base-tag", $OllamaBaseTag,
                "--candidate-tag", $OllamaCandTag, "--ollama-url", $EvalOllamaUrl
            )

        $latestRep = Join-Path $ReportsDir "latest.json"
        if (Test-Path $latestRep) {
            try {
                $rep = Get-Content $latestRep -Raw -Encoding UTF8 | ConvertFrom-Json
                $candScore = $null
                if ($rep.candidate) {
                    if ($null -ne $rep.candidate.score)     { $candScore = $rep.candidate.score }
                    elseif ($null -ne $rep.candidate.score_pct) { $candScore = $rep.candidate.score_pct }
                }
                $liveScore = $null
                if ($rep.live) {
                    if ($null -ne $rep.live.score)     { $liveScore = $rep.live.score }
                    elseif ($null -ne $rep.live.score_pct) { $liveScore = $rep.live.score_pct }
                }
                if ($null -ne $liveScore) { $baselineScore = $liveScore }

                if ($rep.promoted -eq $true) {
                    $finalState = "promoted"
                    $finalMsg   = "Promoted candidate adapter"
                    if ($null -ne $candScore) { $lastScore = $candScore }
                    $latestPtr = Join-Path $BaseDir "adapters\latest.txt"
                    if (Test-Path $latestPtr) {
                        $verTxt = (Get-Content $latestPtr -Raw -Encoding UTF8).Trim()
                        if ($verTxt) { $activeVersion = $verTxt }
                    }
                    Write-Log "Promotion succeeded; committing trained inbox hashes..."
                    Invoke-PyStep "commit_hashes" @((Join-Path $ScriptsDir "prepare_dataset.py"), "--commit-hashes", "--status-file", $StatusPath)
                } else {
                    $finalState = "idle"
                    $finalMsg   = "Completed; kept current live model ($($rep.decision))"
                    if ($null -ne $liveScore) { $lastScore = $liveScore }
                }
            } catch {
                $finalMsg = "Evaluation finished (report parse note: $($_.Exception.Message))"
            }
        }
        }
    } finally {
        Stop-EvalOllama
    }

    Update-TrainingStatus -Fields @{
        state         = $finalState
        stage         = "done"
        stageDetail   = $finalMsg
        stageIndex    = 5
        stageTotal    = 5
        progressPct   = 100
        etaSec        = 0
        baselineScore = $baselineScore
        lastScore     = $lastScore
        lastResult    = $finalMsg
        activeVersion = $activeVersion
        pid           = 0
        childPid      = 0
    } -IncludeLogTail
    $finalWritten = $true
    Write-Log "Pipeline finished: state=$finalState, result=$finalMsg"
    exit 0
} catch {
    $errMsg = $_.Exception.Message
    Write-Log "ERROR: $errMsg"
    Update-TrainingStatus -Fields @{
        state         = "failed"
        stage         = $currentStage
        stageDetail   = $errMsg
        lastResult    = $errMsg
        lastScore     = $lastScore
        activeVersion = $activeVersion
        pid           = 0
        childPid      = 0
    } -IncludeLogTail
    $finalWritten = $true
    exit 1
} finally {
    Stop-ActiveChild
    if (-not $finalWritten) {
        Update-TrainingStatus -Fields @{
            state         = "stopped"
            stage         = $currentStage
            stageDetail   = "Interrupted"
            lastResult    = "Interrupted"
            lastScore     = $lastScore
            activeVersion = $activeVersion
            pid           = 0
            childPid      = 0
        } -IncludeLogTail
    }
    Invoke-EngineRecovery
    Release-RunLock
}

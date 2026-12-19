param(
    [string]$SourceRoot = "C:\Users\Jaydon\local-aide",
    [string]$RemoteHost = "serverpc",
    [string]$RemoteBase = "A:\qwen4-lora",
    [string]$RemoteEngine = "C:\Users\Jaydon\local-aide\engine",
    [switch]$SkipVerify
)
$ErrorActionPreference = "Stop"
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$staging = Join-Path $SourceRoot "training-staging"
$stamp = (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmss")
$backupDir = "$RemoteBase\state\deploy-backup-$stamp"
$scriptFiles = @(
    "adapter_state.py", "probe_grader.py", "status_writer.py", "eval_metrics.py",
    "export_adapter.py", "aa_intelligence_eval.py", "eval_and_promote.py",
    "train_lora.py", "continuous_trainer.py", "fit_control.py", "dataset_stream.py"
)
$rootFiles = @("config.json", "run-training.ps1", "cleanup-storage.ps1")
$benchFiles = @("aa_intelligence_probes.jsonl", "aa_probe_fixtures.jsonl")
$engineFiles = @("switch-engine.mjs", "llama-router.mjs") # Explicitly excludes engine-config.json!

function Normalize-And-Hash([string]$Path) {
    $bytes = [System.IO.File]::ReadAllBytes($Path)
    if ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) {
        $bytes = $bytes[3..($bytes.Length - 1)]
    }
    $norm = [System.Text.Encoding]::UTF8.GetString($bytes) -replace "`r`n", "`n"
    $tmp = [System.IO.Path]::GetTempFileName()
    [System.IO.File]::WriteAllText($tmp, $norm, $utf8NoBom)
    return $tmp
}
function Invoke-RemotePs([string]$Script) {
    $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($Script))
    ssh $RemoteHost powershell -NoProfile -EncodedCommand $enc
    if ($LASTEXITCODE -ne 0) { throw "Remote PowerShell failed (exit $LASTEXITCODE)" }
}
function Send-File([string]$Local, [string]$RemoteWin) {
    $tmp = Normalize-And-Hash $Local
    try {
        $rDir = [System.IO.Path]::GetDirectoryName($RemoteWin)
        Invoke-RemotePs "New-Item -ItemType Directory -Force -Path '$rDir' | Out-Null" | Out-Null
        $scpDst = "${RemoteHost}:/" + ($RemoteWin -replace "\\", "/")
        scp -q $tmp $scpDst
        if ($LASTEXITCODE -ne 0) { throw "scp failed for $Local -> $scpDst" }
    } finally { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue }
}
Invoke-RemotePs @"
New-Item -ItemType Directory -Force -Path '$backupDir\scripts','$backupDir\benchmarks','$backupDir\engine' | Out-Null
if (Test-Path '$RemoteBase\scripts') { Copy-Item '$RemoteBase\scripts\*.py' '$backupDir\scripts\' -Force -ErrorAction SilentlyContinue }
foreach (`$rf in @('config.json','run-training.ps1','cleanup-storage.ps1')) {
  `$p = Join-Path '$RemoteBase' `$rf; if (Test-Path `$p) { Copy-Item `$p '$backupDir\' -Force }
}
if (Test-Path '$RemoteBase\benchmarks') { Copy-Item '$RemoteBase\benchmarks\*.jsonl' '$backupDir\benchmarks\' -Force -ErrorAction SilentlyContinue }
foreach (`$ef in @('switch-engine.mjs','llama-router.mjs')) {
  `$p = Join-Path '$RemoteEngine' `$ef; if (Test-Path `$p) { Copy-Item `$p '$backupDir\engine\' -Force }
}
"@ | Out-Null
foreach ($f in $scriptFiles) { $p = Join-Path $staging $f; if (Test-Path -LiteralPath $p) { Send-File $p "$RemoteBase\scripts\$f" } }
foreach ($f in $rootFiles) { $p = Join-Path $staging $f; if (Test-Path -LiteralPath $p) { Send-File $p "$RemoteBase\$f" } }
foreach ($f in $benchFiles) { $p = Join-Path $staging "benchmarks\$f"; if (Test-Path -LiteralPath $p) { Send-File $p "$RemoteBase\benchmarks\$f" } }
foreach ($f in $engineFiles) { $p = Join-Path $SourceRoot "engine\$f"; if (Test-Path -LiteralPath $p) { Send-File $p "$RemoteEngine\$f" } }
Write-Output "DEPLOY_OK backup=$backupDir (engine-config.json excluded)"
if (-not $SkipVerify) {
    node (Join-Path $SourceRoot "scripts\verify-training-parity.mjs") --host $RemoteHost
    if ($LASTEXITCODE -ne 0) { throw "verify-training-parity.mjs failed after deploy!" }
}

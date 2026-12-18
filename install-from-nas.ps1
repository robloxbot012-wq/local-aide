# Copy local-aide v4 from NAS mirror (N:\Local aides) or repo to local disk (%USERPROFILE%\local-aide)
# Run once on ServerPC or any Windows PC so it runs 100% locally with zero runtime NAS dependency.
param(
    [string]$Destination = (Join-Path $env:USERPROFILE 'local-aide'),
    [switch]$SkipMonitor,
    [switch]$SkipIdeConfig
)

$ErrorActionPreference = 'Stop'
$src = $PSScriptRoot
$dst = $Destination

New-Item -ItemType Directory -Path "$dst\engine", "$dst\scripts", "$dst\state\cache", "$dst\state\slots", "$dst\state\optout", "$dst\device-modes", "$dst\hooks", "$dst\rules", "$dst\agents", "$dst\skills\local-aide", "$dst\monitor" -Force | Out-Null

$manifestPath = Join-Path $src 'mirror-manifest.json'
if (Test-Path -LiteralPath $manifestPath) {
    $manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($rel in $manifest.files) {
        $relWin = $rel -replace '/', '\'
        $srcFile = Join-Path $src $relWin
        $dstFile = Join-Path $dst $relWin
        if (Test-Path -LiteralPath $srcFile) {
            $parent = Split-Path -Parent $dstFile
            if ($parent -and -not (Test-Path -LiteralPath $parent)) {
                New-Item -ItemType Directory -Path $parent -Force | Out-Null
            }
            Copy-Item -LiteralPath $srcFile -Destination $dstFile -Force
        }
    }
} else {
    Copy-Item "$src\local-aide.ps1", "$src\stats.ps1", "$src\busy-work.ps1", "$src\chat-title.ps1", "$src\swarm-config.json", "$src\README.md" -Destination $dst -Force -ErrorAction SilentlyContinue
    Copy-Item "$src\scripts\*.mjs", "$src\scripts\*.ps1" -Destination "$dst\scripts" -Force -ErrorAction SilentlyContinue
    foreach ($sub in @('device-modes', 'hooks', 'rules', 'agents', 'skills')) {
        $subSrc = Join-Path $src $sub
        if (Test-Path -LiteralPath $subSrc) {
            Copy-Item -Path $subSrc -Destination $dst -Recurse -Force
        }
    }
}

if (-not $SkipMonitor -and (Test-Path -LiteralPath "$src\monitor\dist\LocalAideMonitor.exe")) {
    New-Item -ItemType Directory -Path "$dst\monitor\dist" -Force | Out-Null
    $running = Get-Process -Name 'LocalAideMonitor' -ErrorAction SilentlyContinue
    if ($running) {
        $running | Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 600
    }
    Get-ChildItem -Path "$dst\monitor\dist" -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in @('.dll', '.pdb', '.json') } | Remove-Item -Force -ErrorAction SilentlyContinue
    Copy-Item -LiteralPath "$src\monitor\dist\LocalAideMonitor.exe" -Destination "$dst\monitor\dist\LocalAideMonitor.exe" -Force
    if (Test-Path -LiteralPath "$src\monitor\register-startup.ps1") {
        Copy-Item -LiteralPath "$src\monitor\register-startup.ps1" -Destination "$dst\monitor\register-startup.ps1" -Force
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$dst\monitor\register-startup.ps1"
    }
    Start-Process -FilePath (Join-Path "$dst\monitor\dist" 'LocalAideMonitor.exe') -ArgumentList '--minimized'
}

$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
$nodeExe = if ($nodeCmd) { $nodeCmd.Source } else { Join-Path $env:USERPROFILE '.grok\tools\node-v22.22.0-win-x64\node.exe' }
if (-not (Test-Path -LiteralPath $nodeExe)) {
    Write-Warning "node.exe not found on PATH or at $nodeExe. Install Node.js >= 18 and re-run."
    exit 1
}

if (-not $SkipIdeConfig) {
    $installConfig = Join-Path $dst 'scripts\install-config.mjs'
    & $nodeExe $installConfig --root $dst --node $nodeExe
    if ($LASTEXITCODE -ne 0) {
        throw "install-config.mjs failed with exit code $LASTEXITCODE"
    }
}

$doctorScript = Join-Path $dst 'scripts\doctor.mjs'
if (Test-Path -LiteralPath $doctorScript) {
    & $nodeExe $doctorScript --offline
}

Write-Host "Installed local-aide v4 to $dst (zero runtime NAS dependency)."

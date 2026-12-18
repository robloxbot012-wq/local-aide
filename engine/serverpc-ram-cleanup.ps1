# ServerPC Startup RAM Optimizer for Local-Aide
# Frees RAM consumed by unused desktop/background apps on startup so qwen4's
# host-RAM Per-Layer Embeddings stay 100% resident with zero Windows Memory Compression.
# Strictly preserves all AI, tunnel, NAS, VPN, SSH, and FanControl services.
param(
    [switch]$DisableStartupBloat,
    [switch]$CloseRunningBloat,
    [switch]$RegisterTask
)

$ErrorActionPreference = 'Continue'
$logDir = 'C:\Users\Jaydon\local-aide\engine\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir 'ram-cleanup.log'

function Write-Log([string]$msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    Add-Content -Path $logFile -Value $line -Encoding UTF8 -ErrorAction SilentlyContinue
    Write-Output $line
}

if (-not $DisableStartupBloat -and -not $CloseRunningBloat -and -not $RegisterTask) {
    $DisableStartupBloat = $true
    $CloseRunningBloat = $true
}

$osBefore = Get-CimInstance Win32_OperatingSystem
$freeBefore = [int]($osBefore.FreePhysicalMemory / 1024)
Write-Log "START FreeRAM=${freeBefore}MB"

if ($DisableStartupBloat) {
    # 1. Disable unused HKCU Run bloat entries (reversible via backup JSON)
    $runPath = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
    $bloatRunNames = @('Docker Desktop', 'OneDrive', 'AMDNoiseSuppression', 'GrokRemote')
    $backupPath = Join-Path $logDir 'disabled-startup-backup.json'
    $backup = @{}
    if (Test-Path $backupPath) {
        try {
            $prev = Get-Content $backupPath -Raw | ConvertFrom-Json
            foreach ($p in $prev.PSObject.Properties) { $backup[$p.Name] = $p.Value }
        } catch {}
    }
    foreach ($name in $bloatRunNames) {
        try {
            $val = (Get-ItemProperty -Path $runPath -Name $name -ErrorAction SilentlyContinue).$name
            if ($val) {
                $backup[$name] = $val
                Remove-ItemProperty -Path $runPath -Name $name -ErrorAction SilentlyContinue
                Write-Log "Disabled HKCU Run: $name"
            }
        } catch {}
    }
    if ($backup.Count -gt 0) {
        $backup | ConvertTo-Json -Depth 3 | Set-Content -Path $backupPath -Encoding UTF8
    }

    # 2. Remove dead GrokRemote.vbs stub in Startup folder (target grok-local was deleted)
    $deadStub = Join-Path "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup" 'GrokRemote.vbs'
    if (Test-Path $deadStub) {
        Remove-Item -LiteralPath $deadStub -Force -ErrorAction SilentlyContinue
        Write-Log "Removed dead Startup stub: GrokRemote.vbs"
    }

    # 3. Disable non-essential background scheduled tasks (bloat/updaters/dead stubs)
    $bloatTasks = @(
        'StartCN',
        'StartDVR',
        'Launch Adobe CCXProcess',
        'AMD Install Manager - Check For Updates',
        'AMD Install Manager - Install Updates',
        'GrokRemoteOrigin',
        'OneDrive Startup Task-S-1-5-21-1726365257-2173202618-2385509659-1001',
        'OneDrive Reporting Task-S-1-5-21-1726365257-2173202618-2385509659-1001',
        'OneDrive Standalone Update Task-S-1-5-21-1726365257-2173202618-2385509659-1001'
    )
    foreach ($tn in $bloatTasks) {
        try {
            $t = Get-ScheduledTask -TaskName $tn -ErrorAction SilentlyContinue
            if ($t -and $t.State -ne 'Disabled') {
                Disable-ScheduledTask -TaskName $tn -ErrorAction SilentlyContinue | Out-Null
                Write-Log "Disabled ScheduledTask: $tn"
            }
        } catch {}
    }
}

if ($CloseRunningBloat) {
    # 1. Stop unused background desktop bloat processes
    $bloatProcs = @(
        'Docker Desktop', 'com.docker.backend', 'com.docker.build', 'docker-scout',
        'OneDrive', 'AMDNoiseSuppression', 'RadeonSoftware', 'AMDRSServ', 'AMDRSSrcExt',
        'CCXProcess', 'Creative Cloud', 'AdobeIPCBroker',
        'chrome', 'msedge', 'msedgewebview2', 'PhoneExperienceHost', 'Widgets', 'GameBar'
    )
    foreach ($pn in $bloatProcs) {
        $procs = Get-Process -Name $pn -ErrorAction SilentlyContinue
        if ($procs) {
            $mb = [int](($procs | Measure-Object WorkingSet64 -Sum).Sum / 1MB)
            $procs | Stop-Process -Force -ErrorAction SilentlyContinue
            Write-Log "Closed $pn (count=$($procs.Count), WS=${mb}MB)"
        }
    }

    # 2. Shut down idle WSL / docker-desktop VM (~3 GB RAM)
    $wslProc = Get-Process -Name 'vmmemWSL' -ErrorAction SilentlyContinue
    if ($wslProc) {
        $wmb = [int]($wslProc.WorkingSet64 / 1MB)
        try { & wsl --shutdown 2>$null } catch {}
        Write-Log "Ran wsl --shutdown (was WS=${wmb}MB)"
    }

    # 3. Close runaway idle WindowsTerminal instances (>500 MB PM and no non-shell child jobs)
    $wtProcs = Get-Process -Name 'WindowsTerminal' -ErrorAction SilentlyContinue
    foreach ($wt in $wtProcs) {
        $pmMb = [int]($wt.PrivateMemorySize64 / 1MB)
        if ($pmMb -ge 500) {
            $children = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($wt.Id)" -ErrorAction SilentlyContinue
            $shellPids = @($children | Where-Object { $_.Name -match '^(powershell|pwsh|cmd)\.exe$' } | ForEach-Object { $_.ProcessId })
            $grandChildren = @()
            if ($shellPids.Count -gt 0) {
                $grandChildren = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $shellPids -contains $_.ParentProcessId })
            }
            $nonShellChildren = @($children | Where-Object { $_.Name -notmatch '^(OpenConsole|conhost|powershell|pwsh|cmd)\.exe$' })
            if ($grandChildren.Count -eq 0 -and $nonShellChildren.Count -eq 0) {
                Stop-Process -Id $wt.Id -Force -ErrorAction SilentlyContinue
                Write-Log "Closed idle runaway WindowsTerminal PID=$($wt.Id) (PM=${pmMb}MB)"
            } else {
                Write-Log "Kept active WindowsTerminal PID=$($wt.Id) (active children=$($nonShellChildren.Count + $grandChildren.Count))"
            }
        }
    }
}

if ($RegisterTask) {
    $cmdPath = 'C:\Users\Jaydon\local-aide\engine\serverpc-ram-cleanup.cmd'
    "@echo off`r`npowershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File C:\Users\Jaydon\local-aide\engine\serverpc-ram-cleanup.ps1 -DisableStartupBloat -CloseRunningBloat`r`n" | Set-Content -Path $cmdPath -Encoding Ascii
    $action = New-ScheduledTaskAction -Execute $cmdPath
    $trigger = New-ScheduledTaskTrigger -AtLogOn
    $trigger.Delay = 'PT45S'
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
    Register-ScheduledTask -TaskName 'LocalAideServerPcRamGuard' -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
    Write-Log "Registered logon task LocalAideServerPcRamGuard (45s delay)"
}

Start-Sleep -Seconds 2
$osAfter = Get-CimInstance Win32_OperatingSystem
$freeAfter = [int]($osAfter.FreePhysicalMemory / 1024)
Write-Log "DONE FreeRAM=${freeAfter}MB (freed $($freeAfter - $freeBefore)MB)"

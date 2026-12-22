param(
    [string]$Checkpoint = "hf:e9_20b_1636",
    [int]$EnginePort = 8771,
    [int]$HudPort = 8770,
    [string]$Profile = ""
)

$ErrorActionPreference = "Stop"
$RepoWin = Split-Path -Parent $PSScriptRoot
$EngineUrl = "http://127.0.0.1:$EnginePort"
$PyWin = Join-Path $RepoWin ".venv\Scripts\python.exe"

# 0. Stop any previous steam_passplay.py instance listening on HudPort
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'steam_passplay\.py' } | ForEach-Object {
    Write-Host "[start_steam_passplay] Stopping previous steam_passplay.py (PID $($_.ProcessId))..." -ForegroundColor Yellow
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Milliseconds 400

# 1. Start Shadow Engine server if not already listening (prefer native Windows ts_engine*.pyd; fallback to WSL2)
$engineUp = $false
try {
    $null = Invoke-RestMethod -Uri "$EngineUrl/health" -TimeoutSec 2
    $engineUp = $true
    Write-Host "[start_steam_passplay] Reusing running Shadow Engine at $EngineUrl" -ForegroundColor Green
} catch {
    $engineUp = $false
}

if (-not $engineUp) {
    $nativePyd = Get-ChildItem -Path (Join-Path $RepoWin "external\DeepStruggle\build\release") -Filter "ts_engine*.pyd" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($nativePyd -and (Test-Path $PyWin)) {
        Write-Host "[start_steam_passplay] Starting native Windows Shadow Engine ($Checkpoint) on $EngineUrl ..." -ForegroundColor Cyan
        Start-Process -FilePath $PyWin -ArgumentList @(
            (Join-Path $RepoWin "scripts\shadow_engine_server.py"),
            "--checkpoint", $Checkpoint,
            "--host", "127.0.0.1",
            "--port", "$EnginePort",
            "--device", "cpu"
        ) -WorkingDirectory $RepoWin -WindowStyle Minimized
    } else {
        Write-Host "[start_steam_passplay] Starting WSL2 Shadow Engine ($Checkpoint) on $EngineUrl ..." -ForegroundColor Cyan
        $wslRepo = ($RepoWin -replace '^([A-Za-z]):', { '/mnt/' + $_.Groups[1].Value.ToLower() }) -replace '\\', '/'
        $wslCmd = "cd '$wslRepo' && exec `"`$HOME/.venvs/alpha-struggle/bin/python`" scripts/shadow_engine_server.py --checkpoint '$Checkpoint' --host 127.0.0.1 --port $EnginePort --device cpu"
        Start-Process wsl.exe -ArgumentList @("-e", "bash", "-lc", $wslCmd) -WindowStyle Minimized
    }

    for ($i = 0; $i -lt 45; $i++) {
        Start-Sleep -Seconds 1
        try {
            $null = Invoke-RestMethod -Uri "$EngineUrl/health" -TimeoutSec 2
            $engineUp = $true
            break
        } catch {}
    }
    if (-not $engineUp) {
        throw "Shadow Engine failed to start on $EngineUrl"
    }
}

# 2. Launch Steam Pass & Play Vision Driver on the interactive Windows desktop
Write-Host "[start_steam_passplay] Serving HUD at http://127.0.0.1:$HudPort (PrintWindow + AutoFocus enabled)..." -ForegroundColor Green
Start-Process "http://127.0.0.1:$HudPort"
$hudArgs = @((Join-Path $RepoWin "scripts\steam_passplay.py"), "--engine-url", $EngineUrl, "--host", "127.0.0.1", "--port", "$HudPort")
if ($Profile) {
    $hudArgs += @("--profile", $Profile)
}
& $PyWin @hudArgs

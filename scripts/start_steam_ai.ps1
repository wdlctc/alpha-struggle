param(
    [string]$Checkpoint = "",
    [string]$Mode = "auto",
    [string]$Side = "US",
    [int]$Games = 1,
    [int]$EnginePort = 8771,
    [int]$HudPort = 8770,
    [string]$Profile = "",
    [switch]$Mcts,
    [switch]$OpenHud
)

$ErrorActionPreference = "Stop"
$RepoWin = Split-Path -Parent $PSScriptRoot
$PyWin = Join-Path $RepoWin ".venv\Scripts\python.exe"
if (-not (Test-Path $PyWin)) {
    throw "Python virtualenv not found at $PyWin"
}

$argsList = @(
    "-u",
    (Join-Path $RepoWin "scripts\launch_steam_ai.py"),
    "--mode", $Mode,
    "--side", $Side,
    "--games", "$Games",
    "--engine-port", "$EnginePort",
    "--hud-port", "$HudPort",
    "--keep-daemons"
)
if ($Checkpoint) {
    $argsList += @("--checkpoint", $Checkpoint)
}
if ($Profile) {
    $argsList += @("--profile", $Profile)
}
if ($Mcts) {
    $argsList += "--mcts"
}
if ($OpenHud) {
    Start-Process "http://127.0.0.1:$HudPort"
}

Write-Host "[start_steam_ai] Launching AlphaStruggle Steam AI (side=$Side, mode=$Mode, games=$Games)..." -ForegroundColor Cyan
Set-Location $RepoWin
& $PyWin @argsList
exit $LASTEXITCODE

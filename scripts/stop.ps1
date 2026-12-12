<#
.SYNOPSIS
    Stops the MTG-GPT backend and frontend dev servers. Elasticsearch is left running by
    default (it's slow to cold-start and your indexed data persists in its docker volume
    either way) — pass -Docker to also stop it.

.NOTES
    Run with `pwsh`, not legacy Windows `powershell` (5.1) — see start.ps1's .NOTES.

.EXAMPLE
    pwsh -ExecutionPolicy Bypass -File scripts/stop.ps1
    pwsh -ExecutionPolicy Bypass -File scripts/stop.ps1 -Docker
#>

param(
    [switch]$Docker
)

$root = Split-Path -Parent $PSScriptRoot
$pidDir = Join-Path $root ".dev-pids"

function Stop-DevServer($pidFile, $port, $label) {
    $path = Join-Path $pidDir $pidFile
    $targetPid = $null

    if (Test-Path $path) {
        $targetPid = Get-Content $path
        Remove-Item $path -Force
    }
    if (-not $targetPid) {
        $conn = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($conn) { $targetPid = $conn.OwningProcess }
    }

    if ($targetPid) {
        Write-Host "Stopping $label (PID $targetPid)..."
        taskkill /PID $targetPid /T /F 2>$null | Out-Null
    } else {
        Write-Host "$label not running."
    }
}

Stop-DevServer "frontend.pid" 5173 "frontend"
Stop-DevServer "backend.pid" 8000 "backend"

if ($Docker) {
    Write-Host "Stopping Elasticsearch (docker compose stop)..."
    Push-Location $root
    docker compose stop
    Pop-Location
} else {
    Write-Host "Elasticsearch left running (use -Docker to stop it too)."
}

Write-Host "Done."

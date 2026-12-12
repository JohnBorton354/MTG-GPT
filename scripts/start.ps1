<#
.SYNOPSIS
    Starts the MTG-GPT dev environment: Elasticsearch, the FastAPI backend, and the Vite
    frontend, then opens the app in your default browser. Safe to re-run — it skips any
    piece that's already listening on its port.

.NOTES
    Run with `pwsh`, not legacy Windows `powershell` (5.1) — the latter has a bug where,
    invoked with `-File`, it silently fails to launch background processes that redirect
    their own output (confirmed via instrumented tracing; `pwsh` and direct dot-sourcing
    both work correctly).

.EXAMPLE
    pwsh -ExecutionPolicy Bypass -File scripts/start.ps1
#>

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$pidDir = Join-Path $root ".dev-pids"
$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Force -Path $pidDir, $logDir | Out-Null

function Test-PortOpen($port) {
    return [bool](Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
}

function Wait-ForPort($port, $timeoutSeconds) {
    $deadline = (Get-Date).AddSeconds($timeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if (Test-PortOpen $port) { return $true }
        Start-Sleep -Seconds 1
    }
    return $false
}

# 1. Elasticsearch
if (Test-PortOpen 9200) {
    Write-Host "[1/3] Elasticsearch already up on :9200."
} else {
    Write-Host "[1/3] Starting Elasticsearch (docker compose up -d)..."
    Push-Location $root
    docker compose up -d
    Pop-Location
    if (-not (Wait-ForPort 9200 90)) {
        Write-Warning "Elasticsearch didn't come up on :9200 within 90s — check 'docker compose logs'."
    }
}

# 2. Backend (FastAPI via uvicorn)
if (Test-PortOpen 8000) {
    Write-Host "[2/3] Backend already up on :8000."
} else {
    Write-Host "[2/3] Starting FastAPI backend on :8000..."
    $backendParams = @{
        FilePath               = Join-Path $root ".venv\Scripts\python.exe"
        ArgumentList           = @("-m", "uvicorn", "mtg_rag.api:app", "--port", "8000")
        WorkingDirectory       = $root
        WindowStyle            = "Hidden"
        PassThru               = $true
        RedirectStandardOutput = Join-Path $logDir "backend.log"
        RedirectStandardError  = Join-Path $logDir "backend.err.log"
    }
    $backend = Start-Process @backendParams
    $backend.Id | Out-File (Join-Path $pidDir "backend.pid")
    if (-not (Wait-ForPort 8000 30)) {
        Write-Warning "Backend didn't come up on :8000 within 30s — check logs/backend.err.log."
    }
}

# 3. Frontend (Vite dev server)
if (Test-PortOpen 5173) {
    Write-Host "[3/3] Frontend already up on :5173."
} else {
    Write-Host "[3/3] Starting Vite frontend on :5173..."
    $frontendParams = @{
        FilePath               = "cmd.exe"
        ArgumentList           = @("/c", "npm run dev")
        WorkingDirectory       = Join-Path $root "frontend"
        WindowStyle            = "Hidden"
        PassThru               = $true
        RedirectStandardOutput = Join-Path $logDir "frontend.log"
        RedirectStandardError  = Join-Path $logDir "frontend.err.log"
    }
    $frontend = Start-Process @frontendParams
    $frontend.Id | Out-File (Join-Path $pidDir "frontend.pid")
    if (-not (Wait-ForPort 5173 30)) {
        Write-Warning "Frontend didn't come up on :5173 within 30s — check logs/frontend.err.log."
    }
}

Start-Process "http://localhost:5173"
Write-Host "Done. Opened http://localhost:5173 in your default browser."

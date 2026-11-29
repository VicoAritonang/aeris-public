<#
.SYNOPSIS
    Start Aeris (API + web UI) and open it in the browser.

.EXAMPLE
    .\start.ps1                  # start on http://127.0.0.1:8765 and open the browser
    .\start.ps1 -Port 9000       # other port
    .\start.ps1 -NoBrowser       # do not open the browser
    .\start.ps1 -Sync            # re-install dependencies first (uv sync)
#>
param(
    [int]$Port = 8765,
    [switch]$NoBrowser,
    [switch]$Sync
)

$ErrorActionPreference = "Stop"
$backend = Join-Path $PSScriptRoot "backend"
$url = "http://127.0.0.1:$Port"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv was not found. Install it with:" -ForegroundColor Red
    Write-Host '  powershell -c "irm https://astral.sh/uv/install.ps1 | iex"'
    exit 1
}

# Already running? Just open it.
try {
    $health = Invoke-RestMethod -Uri "$url/api/health" -TimeoutSec 2
    if ($health.status -eq "ok") {
        Write-Host "Aeris is already running at $url" -ForegroundColor Green
        if (-not $NoBrowser) { Start-Process $url }
        exit 0
    }
} catch { }

Push-Location $backend
try {
    # First run (or -Sync): create the environment. The Rust kernels (ADR-0009) are added when cargo exists.
    if ($Sync -or -not (Test-Path (Join-Path $backend ".venv"))) {
        $extras = @("--extra", "dl")
        if (Get-Command cargo -ErrorAction SilentlyContinue) {
            $extras += @("--extra", "native")
        } else {
            Write-Host "cargo not found: using the NumPy fallback instead of the Rust kernels." -ForegroundColor Yellow
        }
        Write-Host "Installing dependencies (uv sync $($extras -join ' ')) ..." -ForegroundColor Cyan
        & uv sync @extras
        if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }
    }

    if (-not (Test-Path (Join-Path $backend "aeris\web\static\index.html"))) {
        Write-Host "Web UI is not built (backend\aeris\web\static). Build it with: cd frontend; pnpm install; pnpm build" -ForegroundColor Yellow
        Write-Host "The API still starts; docs at $url/api/docs" -ForegroundColor Yellow
    }

    Write-Host "Starting Aeris at $url  (Ctrl+C to stop)" -ForegroundColor Green
    $serveArgs = @("run", "--no-sync", "aeris", "serve", "--port", "$Port")
    if (-not $NoBrowser) { $serveArgs += "--open" }
    & uv @serveArgs
} finally {
    Pop-Location
}

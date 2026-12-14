$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if (Test-Path (Join-Path $scriptDir "frontend")) {
    Set-Location (Join-Path $scriptDir "frontend")
} else {
    Set-Location $scriptDir
}

if (-not (Test-Path "node_modules")) {
    Write-Host "Installing frontend dependencies..."
    npm install
}

Write-Host "Starting DataDesk frontend server on http://127.0.0.1:5500 ..."
node server.mjs

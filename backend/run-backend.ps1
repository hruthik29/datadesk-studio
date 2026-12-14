$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"

# Use the project's own environment if it exists, otherwise Python from PATH
if (Test-Path $venvPython) {
    $pythonPath = $venvPython
} else {
    $systemPython = Get-Command python -ErrorAction SilentlyContinue
    if (-not $systemPython) { throw "Python 3 is required. Please install Python 3.11." }
    $pythonPath = $systemPython.Source
}

if (-not $env:DATADESK_BACKEND_PORT) {
    $env:DATADESK_BACKEND_PORT = "5501"
}
if (-not $env:DATADESK_BACKEND_HOST) {
    $env:DATADESK_BACKEND_HOST = "127.0.0.1"
}

Write-Host "Using Python: $pythonPath"
Write-Host "Starting Flask backend at http://$($env:DATADESK_BACKEND_HOST):$($env:DATADESK_BACKEND_PORT)"
& $pythonPath (Join-Path $projectRoot "app.py")


$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPath = Join-Path $projectRoot ".venv"
$pythonPath = Join-Path $venvPath "Scripts\python.exe"

$venvReady = $false
if (Test-Path $pythonPath) {
    try {
        & $pythonPath --version *> $null
        $venvReady = $LASTEXITCODE -eq 0
    } catch {
        $venvReady = $false
    }
}

if (-not $venvReady) {
    $systemPython = Get-Command python -ErrorAction SilentlyContinue
    if ($systemPython) {
        & $systemPython.Source -m venv --clear $venvPath
    } else {
        $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
        if ($pyLauncher) {
            & $pyLauncher.Source -3 -m venv --clear $venvPath
        } else {
            throw "Python 3 is required. Install Python, then rerun .\run.ps1."
        }
    }
}

& $pythonPath -m pip install -r (Join-Path $projectRoot "requirements.txt")

if (-not $env:DATADESK_BACKEND_PORT) {
    $env:DATADESK_BACKEND_PORT = "5501"
}
if (-not $env:DATADESK_BACKEND_HOST) {
    $env:DATADESK_BACKEND_HOST = "127.0.0.1"
}

& $pythonPath (Join-Path $projectRoot "app.py")

param([switch]$StartMLflow = $true, [switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot
$pythonExe = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $pythonExe)) { throw 'Create .venv and install requirements-platform.txt before starting the platform.' }
$required = @('fastapi','uvicorn','streamlit','plotly','mlflow','multipart')
$missing = & $pythonExe -c "import importlib.util as u; print(' '.join(x for x in '$($required -join ' ')'.split() if not u.find_spec(x)))"
if ($missing.Trim()) { throw "Missing platform packages: $missing. Install them with: .\.venv\Scripts\python.exe -m pip install -r requirements-platform.txt" }
if (-not $CheckOnly) {
foreach ($port in @(8000,8501,5000)) {
    $listener = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if ($listener) { throw "Port $port is already in use. Stop that service or configure another port before starting LightShift." }
}
$env:LIGHTSHIFT_API_URL = 'http://localhost:8000'
$env:LIGHTSHIFT_DB_PATH = 'data/platform/monitoring.sqlite3'
$env:MLFLOW_TRACKING_URI = 'http://localhost:5000'
New-Item -ItemType Directory -Force -Path 'data/platform' | Out-Null
$logs = Join-Path $repoRoot 'data/platform/logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
Start-Process -FilePath $pythonExe -ArgumentList @('-m','uvicorn','api.main:app','--host','127.0.0.1','--port','8000') -WorkingDirectory $repoRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logs 'api.out.log') -RedirectStandardError (Join-Path $logs 'api.err.log')
Start-Process -FilePath $pythonExe -ArgumentList @('-m','streamlit','run','frontend/app.py','--server.address=127.0.0.1','--server.port=8501','--server.headless=true') -WorkingDirectory $repoRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logs 'frontend.out.log') -RedirectStandardError (Join-Path $logs 'frontend.err.log')
if ($StartMLflow) {
    Start-Process -FilePath $pythonExe -ArgumentList @('-m','mlflow','server','--host','127.0.0.1','--port','5000','--backend-store-uri','sqlite:///data/platform/mlflow.db','--default-artifact-root','data/platform/mlflow-artifacts') -WorkingDirectory $repoRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logs 'mlflow.out.log') -RedirectStandardError (Join-Path $logs 'mlflow.err.log')
}
}
$urls = if ($StartMLflow) { @('http://127.0.0.1:8000/health','http://127.0.0.1:8501/_stcore/health','http://127.0.0.1:5000/health') } else { @('http://127.0.0.1:8000/health','http://127.0.0.1:8501/_stcore/health') }
foreach ($url in $urls) {
    $ready = $false
    for ($attempt=0; $attempt -lt 40; $attempt++) {
        try {
            & $pythonExe -c "import requests,sys; sys.exit(0 if requests.get('$url',timeout=2).ok else 1)" *> $null
            if ($LASTEXITCODE -eq 0) { $ready=$true; break }
            Start-Sleep -Seconds 1
        } catch { Start-Sleep -Seconds 1 }
    }
    if (-not $ready) { throw "Service did not become healthy at $url. Review $logs" }
}
Write-Host 'LightShift local services are healthy:'
Write-Host '  Streamlit  http://127.0.0.1:8501'
Write-Host '  FastAPI    http://127.0.0.1:8000/docs'
if ($StartMLflow) { Write-Host '  MLflow     http://127.0.0.1:5000' }

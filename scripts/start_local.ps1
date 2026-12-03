# Start DJI Air 3S Surveillance System (MediaMTX + FastAPI YOLO Dashboard)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

# Redirect all Python/Torch/YOLO/UV caches to E: project folder to keep C: drive free
$env:UV_CACHE_DIR = Join-Path $ProjectRoot ".cache\uv"
$env:PIP_CACHE_DIR = Join-Path $ProjectRoot ".cache\pip"
$env:TORCH_HOME = Join-Path $ProjectRoot ".cache\torch"
$env:YOLO_CONFIG_DIR = Join-Path $ProjectRoot ".ultralytics"

$MediaMtxExe = Join-Path $ProjectRoot "bin\mediamtx\mediamtx.exe"
$MediaMtxCfg = Join-Path $ProjectRoot "mediamtx.yml"

if (-not (Test-Path $MediaMtxExe)) {
    Write-Host "[INFO] MediaMTX belum ditemukan. Menjalankan setup_mediamtx.ps1..." -ForegroundColor Yellow
    & (Join-Path $PSScriptRoot "setup_mediamtx.ps1")
}

# Resolve Python interpreter: 1) Project .venv, 2) Active Conda env, 3) System Python
$PythonExe = $null
$LocalVenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (Test-Path $LocalVenvPython) {
    $PythonExe = $LocalVenvPython
} elseif ($env:CONDA_PREFIX -and (Test-Path (Join-Path $env:CONDA_PREFIX "python.exe"))) {
    $PythonExe = Join-Path $env:CONDA_PREFIX "python.exe"
} else {
    $CmdPython = Get-Command python -ErrorAction SilentlyContinue
    if ($CmdPython) { $PythonExe = $CmdPython.Source }
}

if (-not $PythonExe) {
    throw "Python tidak ditemukan. Aktifkan environment Conda Anda terlebih dahulu, atau jalankan scripts\setup_env.ps1."
}

$LanIP = (Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.InterfaceAlias -notmatch "Loopback|vEthernet|WSL|Docker" -and $_.IPAddress -notmatch "^169\.254\." } |
    Select-Object -First 1 -ExpandProperty IPAddress)
if (-not $LanIP) { $LanIP = "127.0.0.1" }

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  DJI AIR 3S REAL-TIME AI SURVEILLANCE SYSTEM (V1)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Python : $PythonExe" -ForegroundColor DarkGray
Write-Host "  1. URL RTMP untuk DJI Fly (RC-N3 / RC 2):" -ForegroundColor White
Write-Host "     rtmp://$($LanIP):1935/live/drone" -ForegroundColor Green
Write-Host ""
Write-Host "  2. Dashboard AI (Laptop & HP):" -ForegroundColor White
Write-Host "     http://localhost:8000" -ForegroundColor Yellow
Write-Host "     http://$($LanIP):8000" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Tekan Ctrl+C untuk menghentikan seluruh layanan." -ForegroundColor DarkGray
Write-Host ""

$MtxProc = Start-Process -FilePath $MediaMtxExe -ArgumentList "`"$MediaMtxCfg`"" -PassThru -NoNewWindow

try {
    Start-Sleep -Seconds 1
    & $PythonExe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
}
finally {
    if ($MtxProc -and -not $MtxProc.HasExited) {
        Write-Host "`n[INFO] Menghentikan MediaMTX..." -ForegroundColor Yellow
        Stop-Process -Id $MtxProc.Id -Force -ErrorAction SilentlyContinue
    }
}

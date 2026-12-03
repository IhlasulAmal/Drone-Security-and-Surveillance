# Installer environment terisolasi (.venv) untuk sistem klien/utama yang belum memiliki Conda/Python packages.
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$env:UV_CACHE_DIR = Join-Path $ProjectRoot ".cache\uv"
$env:PIP_CACHE_DIR = Join-Path $ProjectRoot ".cache\pip"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "Perintah 'uv' belum terpasang. Install uv atau gunakan pip / conda env."
}

$VenvDir = Join-Path $ProjectRoot ".venv"
if (-not (Test-Path $VenvDir)) {
    Write-Host "[INFO] Membuat virtual environment Python 3.11 di $VenvDir ..." -ForegroundColor Cyan
    uv venv --python 3.11 "$VenvDir"
}

$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
Write-Host "[INFO] Memasang dependensi proyek ke .venv (cache di .cache\uv)..." -ForegroundColor Cyan
uv pip install --python "$VenvPython" -r (Join-Path $ProjectRoot "requirements.txt")
Write-Host "[OK] Selesai! Jalankan scripts\Mulai_Surveillance.bat untuk memulai." -ForegroundColor Green

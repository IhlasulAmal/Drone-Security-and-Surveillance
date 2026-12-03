# Opsional: Pasang PyTorch dengan dukungan NVIDIA CUDA (untuk akselerasi GPU)
# Semua cache unduhan diarahkan ke folder .cache\ di dalam proyek (drive E:).
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:UV_CACHE_DIR = Join-Path $ProjectRoot ".cache\uv"
$env:PIP_CACHE_DIR = Join-Path $ProjectRoot ".cache\pip"

$PythonExe = $null
$LocalVenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (Test-Path $LocalVenvPython) {
    $PythonExe = $LocalVenvPython
} elseif ($env:CONDA_PREFIX -and (Test-Path (Join-Path $env:CONDA_PREFIX "python.exe"))) {
    $PythonExe = Join-Path $env:CONDA_PREFIX "python.exe"
} else {
    throw "Aktifkan Conda env atau buat .venv dulu sebelum mengaktifkan GPU."
}

Write-Host "[INFO] Memasang PyTorch CUDA 12.4 ke $PythonExe ..." -ForegroundColor Cyan
uv pip install --python "$PythonExe" --reinstall --index-url https://download.pytorch.org/whl/cu124 torch torchvision
Write-Host "[OK] Selesai! Jalankan ulang start_local.ps1 untuk menggunakan GPU." -ForegroundColor Green

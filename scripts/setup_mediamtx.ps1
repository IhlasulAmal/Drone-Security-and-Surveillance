# Download MediaMTX for Windows into bin/mediamtx/ (without hitting GitHub API rate limits)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$BinDir = Join-Path $ProjectRoot "bin\mediamtx"
$ExePath = Join-Path $BinDir "mediamtx.exe"

if (Test-Path $ExePath) {
    Write-Host "[OK] MediaMTX sudah ada di: $ExePath" -ForegroundColor Green
    exit 0
}

New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$Version = "v1.12.2"
Write-Host "[1/3] Mengecek versi terbaru MediaMTX..." -ForegroundColor Cyan
try {
    $Req = [System.Net.HttpWebRequest]::Create("https://github.com/bluenviron/mediamtx/releases/latest")
    $Req.AllowAutoRedirect = $false
    $Req.UserAgent = "drone-surveillance-setup"
    $Resp = $Req.GetResponse()
    $Loc = $Resp.Headers["Location"]
    $Resp.Close()
    if ($Loc -match "/tag/(v[0-9]+\.[0-9]+\.[0-9]+)$") {
        $Version = $Matches[1]
    }
} catch {
    Write-Host "[INFO] Menggunakan versi default stabil: $Version" -ForegroundColor Yellow
}

$FileName = "mediamtx_${Version}_windows_amd64.zip"
$DownloadUrl = "https://github.com/bluenviron/mediamtx/releases/download/${Version}/${FileName}"
$ZipPath = Join-Path $BinDir $FileName

Write-Host "[2/3] Mengunduh $FileName ($Version)..." -ForegroundColor Cyan
Invoke-WebRequest -Uri $DownloadUrl -OutFile $ZipPath -UseBasicParsing

Write-Host "[3/3] Mengekstrak MediaMTX..." -ForegroundColor Cyan
Expand-Archive -Path $ZipPath -DestinationPath $BinDir -Force
Remove-Item -Path $ZipPath -Force

if (Test-Path $ExePath) {
    Write-Host "[OK] MediaMTX $Version berhasil terpasang di: $ExePath" -ForegroundColor Green
} else {
    throw "Ekstraksi selesai tetapi mediamtx.exe tidak ditemukan."
}

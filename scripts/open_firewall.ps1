# Jalankan sebagai Administrator jika HP (DJI Fly) tidak bisa konek ke RTMP di PC Windows
# Klik kanan PowerShell -> Run as Administrator, lalu jalankan script ini.
$ErrorActionPreference = "Stop"

$Rules = @(
    @{ Name = "Drone Surveillance RTMP (1935)"; Port = 1935; Protocol = "TCP" },
    @{ Name = "Drone Surveillance RTSP (8554)"; Port = 8554; Protocol = "TCP" },
    @{ Name = "Drone Surveillance WebRTC (8889)"; Port = 8889; Protocol = "TCP" },
    @{ Name = "Drone Surveillance Dashboard (8000)"; Port = 8000; Protocol = "TCP" }
)

foreach ($r in $Rules) {
    if (-not (Get-NetFirewallRule -DisplayName $r.Name -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -DisplayName $r.Name -Direction Inbound -Protocol $r.Protocol -LocalPort $r.Port -Action Allow | Out-Null
        Write-Host "[OK] Firewall dibuka: $($r.Name)" -ForegroundColor Green
    } else {
        Write-Host "[SKIP] Aturan sudah ada: $($r.Name)" -ForegroundColor Yellow
    }
}

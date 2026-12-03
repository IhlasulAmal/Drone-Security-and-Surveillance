# DJI Air 3S — Real-Time AI Surveillance System

Sistem *surveillance* mandiri untuk menerima *live stream* **RTMP** dari **DJI Air 3S (RC-N3 / RC 2)**, menjalankan deteksi objek AI *real-time* (**YOLO11** — orang, mobil, motor, truk, bus, dll.), dan menampilkannya di dashboard web lokal maupun server VPS via Docker.

## Arsitektur
```text
DJI Air 3S + RC-N3 (DJI Fly App)
  └── RTMP Push (port 1935) ──► MediaMTX
                                  ├── RTSP (port 8554) ──► Python YOLO11 AI Engine ──► Web Dashboard (port 8000)
                                  └── WebRTC (port 8889) ─► Raw Low-Latency Browser View
```

## 1. Menjalankan Secara Lokal di Windows
1. Pastikan dependensi Python (`.venv`) dan MediaMTX (`bin/mediamtx/mediamtx.exe`) sudah terpasang.
2. Jalankan perintah berikut di PowerShell dari folder proyek:
   ```powershell
   .\scripts\start_local.ps1
   ```
3. Buka Dashboard AI di browser: `http://localhost:8000`
4. **Koneksi dari DJI Air 3S (RC-N3 + HP):**
   - Sambungkan **HP** dan **PC** ke jaringan **Wi-Fi / Hotspot yang sama**.
   - Buka aplikasi **DJI Fly** → ikon titik tiga `(...)` → **Transmission** → **Live Streaming Platforms** → **RTMP**.
   - Masukkan URL RTMP yang tampil di terminal / dashboard, contoh:
     ```text
     rtmp://<IP-PC-ANDA>:1935/live/drone
     ```
   - Pilih resolusi **720p** atau **1080p** (bitrate 3–5 Mbps) → klik **Start**.
   - *Tips:* Jika HP tidak bisa tersambung ke PC karena diblokir Windows Firewall, jalankan `.\scripts\open_firewall.ps1` sebagai **Administrator**.

## 2. Deploy ke Server / VPS Linux (Docker)
Salin folder proyek ini ke VPS Linux, lalu jalankan:
```bash
# Mode CPU
docker compose up -d --build

# Atau Mode GPU (jika VPS punya NVIDIA GPU + NVIDIA Container Toolkit)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```
Pastikan port **1935 (TCP)** dan **8000 (TCP)** dibuka di firewall VPS, lalu di DJI Fly masukkan:
```text
rtmp://<IP-PUBLIK-VPS>:1935/live/drone
```
> **Keamanan VPS:** Aktifkan `publishUser` dan `publishPass` pada file `mediamtx.yml` agar tidak sembarang orang bisa mengirim stream ke server Anda.

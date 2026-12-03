# Rancangan Eksekusi V1 — Sistem Surveilans Drone AI (DJI Air 3S)

> **Versi dokumen:** Revisi 1 (2 Desember 2026)
> **Lokasi proyek:** `E:\01_Projects\Drone\object detection`
> **Status:** Rancangan, belum dieksekusi. Tahap 1 dimulai setelah dokumen ini disetujui.

Dokumen ini menjadi panduan pembangunan **Versi 1 (V1)**. Prinsipnya: kode bersih tanpa file khusus IDE (bisa dibuka di PyCharm, VS Code, atau terminal), hemat ruang drive `C:`, modular supaya mudah direvisi, dan bisa langsung dipakai petugas keamanan.

---

## 1. Tujuan & Ruang Lingkup V1

**Target utama:** video *live* dari **DJI Air 3S** masuk ke laptop secara *real-time* (RTMP → MediaMTX), diproses model YOLO, lalu tampil di **Web Dashboard** yang bisa dibuka di monitor laptop maupun HP petugas. Petugas bisa mengganti *task* saat drone sedang terbang tanpa memutus video.

**Yang termasuk V1:**

* 5 *task*: Deteksi Orang, People Counting, Parkir Liar, Deteksi Api & Asap (menunggu model), Pantau Semua.
* Sumber video: DJI RTMP (via MediaMTX), webcam, video demo `.mp4`, URL kustom.
* Video ke browser memakai **MJPEG** (`/video_feed`), output di-*resize* maksimal lebar 1280 px (720p), JPEG kualitas 75. Angka dan alarm dikirim lewat **WebSocket** (`/ws/status`).
* Gambar zona (poligon parkir, garis hitung) langsung di atas video, bisa dengan mouse atau sentuhan jari.
* Launcher 1-klik untuk petugas.

**Yang tidak termasuk V1** (lihat Bagian 9): model api siap pakai, *fine-tuning* VisDrone, WebRTC, database, login, notifikasi Telegram, koordinat GPS objek.

**Perangkat target:**

| Peran | Perangkat |
| :--- | :--- |
| Udara & pilot | DJI Air 3S + RC-N3 + HP Android (RTMP sampai 1080p), atau DJI RC 2 (RTMP 720p) |
| Server pos pantau | Laptop Windows, NVIDIA GTX 1650 Ti 4 GB, Wi-Fi 5 GHz |
| Pengawas tambahan | Browser HP/tablet di Wi-Fi yang sama: `http://<IP-LAPTOP>:8000` |

---

## 2. Arsitektur Aliran Data V1

```text
[DJI Air 3S] --(O4)--> [RC-N3 + HP 1 (DJI Fly)] --(RTMP :1935, Wi-Fi 5 GHz)--> [MediaMTX]
                                                                                   |
                                                              RTSP :8554 (127.0.0.1, TCP)
                                                                                   v
+------------------------------------------------------------------------------------------+
| E:\01_Projects\Drone\object detection  (Python + FastAPI + Ultralytics)                  |
|                                                                                          |
|  [1. StreamIngestor] --> [2. Engine + TaskRegistry] <--> [3. ModelPool]                  |
|   thread baca, simpan     people_detect | people_count     general: yolo11n              |
|   1 frame terbaru,        illegal_parking | fire_alert     fire: fire_best.pt (opsional) |
|   auto-reconnect          general                                                        |
|                                   |                                                      |
|                  resize <=1280 px + encode JPEG (sekali per frame baru)                  |
|                                   v                                                      |
|  [4. FastAPI 0.0.0.0:8000]  /video_feed (MJPEG)  +  /ws/status (JSON angka & alarm)      |
+-----------------------------------+------------------------------+-----------------------+
                                    v                              v
                       [Monitor laptop pos]             [HP 2 / tablet petugas]
                       http://localhost:8000            http://<IP-LAPTOP>:8000
```

**Aturan ganti *task*:** perubahan berlaku pada frame berikutnya (target di bawah 100 ms) karena semua model sudah dimuat sejak awal. Tidak ada *reload* model dan video tidak terputus.

**Aturan *state* per *task*:**

* Tiap *task* menyimpan *state*-nya sendiri (penghitung, zona, tracker).
* Saat *task* diaktifkan kembali, tracker di-*reset* (ID lama sudah tidak valid), tetapi angka penghitung tetap disimpan sampai petugas menekan **Reset**.
* Saat sumber video diganti, semua tracker di-*reset*.

---

## 3. Kebijakan Storage & Migrasi dari `C:` ke `E:`

### 3.1 Kondisi saat ini (hasil pengecekan)

| Lokasi di `C:` | Isi | Ukuran |
| :--- | :--- | :--- |
| `C:\Users\ASUS\.gemini\antigravity\scratch\drone-surveillance\.venv` | Python env lama (torch CPU, ultralytics, fastapi, dll.) | ±930 MB |
| `...\drone-surveillance\bin\mediamtx` | `mediamtx.exe` | ±55 MB |
| `...\drone-surveillance\models` | `yolo11n.pt` | ±5,4 MB |
| `C:\Users\ASUS\AppData\Local\uv\cache` | Cache unduhan `uv` (berisi *wheel* torch, dll.) | belum diukur |
| `C:\Users\ASUS\AppData\Roaming\uv\python` | Interpreter dasar Python 3.11 yang dipakai `.venv` | ±100 MB (perkiraan) |

### 3.2 Aturan migrasi

1. **Satu lokasi induk.** Kode, biner, `.venv`, model, snapshot, video demo, dan eksperimen semuanya di `E:\01_Projects\Drone\object detection`.
2. **Pindah, bukan salin.** `mediamtx.exe`, `yolo11n.pt`, `mediamtx.yml`, file Docker, dan skrip dipindahkan ke `E:`.
3. **`.venv` dibuat ulang di `E:`, tidak dipindah.** `.venv` di Windows menyimpan path absolut (misalnya di `uvicorn.exe` dan skrip *activate*), jadi memindahkan foldernya akan merusak sebagian *launcher*.
4. **Urutan supaya tidak kehilangan apa pun:**
   1. Buat `.venv` baru di `E:` memakai cache `uv` yang **masih ada di `C:`** (mode *offline*). Jika ada paket yang tidak ada di cache, instalasi butuh internet.
   2. Verifikasi `.venv` di `E:` (import semua paket, jalankan server sebentar).
   3. Baru setelah lolos, hapus folder lama `C:\...\drone-surveillance` (membebaskan ±990 MB).
   4. Setelah itu arahkan cache ke `E:` untuk instalasi berikutnya.
   5. Opsional: jalankan `uv cache clean` untuk mengosongkan cache lama di `C:`. Konsekuensinya, instalasi berikutnya harus mengunduh ulang dari internet.
5. **Cache yang dialihkan ke `E:`** (disetel di `scripts\start_local.ps1` dan skrip instalasi):

   | Variabel | Tujuan |
   | :--- | :--- |
   | `UV_CACHE_DIR` | `E:\01_Projects\Drone\object detection\.cache\uv` |
   | `PIP_CACHE_DIR` | `E:\01_Projects\Drone\object detection\.cache\pip` |
   | `TORCH_HOME` | `E:\01_Projects\Drone\object detection\.cache\torch` |
   | `YOLO_CONFIG_DIR` | `E:\01_Projects\Drone\object detection\.ultralytics` |

6. **Yang masih tetap di `C:`:** interpreter dasar Python 3.11 milik `uv` (±100 MB). Bisa dipindah dengan `UV_PYTHON_INSTALL_DIR` ke `E:`, tetapi perlu mengunduh ulang Python (butuh internet). Untuk V1 dibiarkan dulu.

### 3.3 Nasib file lama

| File lama | Tindakan |
| :--- | :--- |
| `app/config.py`, `app/stream.py`, `app/models_pool.py`, `app/tracker.py` (draf yang sudah dibuat) | Dipindah ke `E:` lalu **direview ulang** sebelum dipakai. Temuan awal: `models_pool.py` meng-*import* Ultralytics sebelum `YOLO_CONFIG_DIR` disetel, dan logika *half precision*-nya perlu dirapikan. |
| `app/detector.py` | Diganti oleh `app/engine.py` + `app/tasks/`. Dihapus setelah V1 lolos verifikasi. |
| `app/main.py`, `app/static/index.html` | Ditulis ulang sesuai V1. |
| `scripts/setup_mediamtx.ps1`, `open_firewall.ps1`, `enable_gpu.ps1`, `start_local.ps1` | Dipindah dan diperbarui (path `E:`, pengalihan cache). |
| Diagram HTML di folder percakapan | Disalin ke `docs/` (ukurannya hanya beberapa KB; file aslinya bagian dari riwayat percakapan). |

---

## 4. Susunan Direktori Proyek

```text
E:\01_Projects\Drone\object detection\
├── .cache\                     # Cache uv/pip/torch (di E:)
├── .ultralytics\               # Konfigurasi lokal Ultralytics
├── .venv\                      # Python 3.11 virtual environment
├── bin\mediamtx\               # mediamtx.exe
├── models\                     # yolo11n.pt (+ nanti fire_best.pt / visdrone)
├── snapshots\                  # Foto bukti pelanggaran & snapshot manual
├── samples\                    # Video .mp4 untuk demo/uji tanpa drone
├── docs\                       # Dokumen ini + diagram arsitektur
├── experiments\                # Generator video simulasi & skrip verifikasi
├── scripts\
│   ├── start_local.ps1         # Setel env cache, jalankan MediaMTX + FastAPI
│   ├── Mulai_Surveillance.bat  # Launcher 1-klik petugas (buka browser otomatis)
│   ├── setup_mediamtx.ps1      # Unduh MediaMTX jika belum ada
│   ├── enable_gpu.ps1          # Pasang PyTorch CUDA (cache ke E:)
│   └── open_firewall.ps1       # Buka port inbound (jalankan sekali sebagai Admin)
├── mediamtx.yml
├── requirements.txt
├── .env.example                # Template konfigurasi (masuk repo)
├── .env                        # Konfigurasi lokal (tidak masuk repo)
├── .gitignore
├── Dockerfile, docker-compose.yml, docker-compose.gpu.yml
├── README.md
└── app\
    ├── __init__.py             # Setel YOLO_CONFIG_DIR sebelum modul lain di-import
    ├── config.py               # Path, parameter, IP LAN, zona default (0.0–1.0)
    ├── stream.py               # StreamIngestor
    ├── models_pool.py          # ModelPool
    ├── tracker.py              # MultiObjectTracker (NumPy, offline)
    ├── engine.py               # Koordinator pipeline, encoder JPEG, log & snapshot
    ├── main.py                 # FastAPI endpoints & WebSocket
    ├── tasks\
    │   ├── __init__.py         # TaskRegistry
    │   ├── base.py             # BaseTask, TaskResult, utilitas geometri
    │   ├── people_detect.py
    │   ├── people_count.py
    │   ├── illegal_parking.py
    │   ├── fire_alert.py
    │   └── general.py
    └── static\
        ├── index.html          # Command Center UI
        └── vendor\             # Library JS lokal jika diperlukan (tanpa CDN)
```

**`.gitignore` ditambah:** `.cache/`, `.ultralytics/`, `samples/*.mp4`, `snapshots/*.jpg`, `models/*.pt`, `models/*.onnx`, `models/*.engine`, `.env`, `.venv/`, `bin/`.

---

## 5. Konvensi Teknis

1. **Path mengandung spasi** (`object detection`). Semua skrip `.ps1` dan `.bat` wajib memberi tanda kutip pada path. Kode Python memakai `pathlib`, bukan gabungan string.
2. **Tidak ada path absolut di kode.** Semua path diturunkan dari lokasi `app/config.py`, sehingga folder proyek bisa dipindah tanpa mengubah kode.
3. **Konfigurasi hanya di `.env` dan skrip**, bukan di *run configuration* IDE, agar perilaku sama di PyCharm, terminal, maupun laptop klien.
4. **`YOLO_CONFIG_DIR` disetel sebelum Ultralytics di-import** (di `app/__init__.py` dan `start_local.ps1`). Tanpa ini Ultralytics mencoba menulis ke `AppData\Roaming\Ultralytics` dan gagal (*Access is denied*, sudah terjadi saat pengecekan).
5. **Tanpa CDN di UI.** Dashboard harus jalan di lapangan tanpa internet, jadi tidak ada `<script src="https://...">`.
6. **Skrip PowerShell** disimpan dalam ASCII atau UTF-8 dengan BOM agar karakter tidak rusak di Windows PowerShell 5.1.
7. **Dependensi baru:** `segno` (pembuat QR Code, Python murni tanpa dependensi lain) untuk QR akses HP secara *offline*. Jika belum bisa dipasang, UI menampilkan alamat IP sebagai teks.

---

## 6. Rencana Eksekusi Bertahap (5 Tahap, 17 Proses)

### Tahap 1 — Migrasi Aset & Setup Environment di `E:`

| No | Proses | Rincian Kerja | Kriteria Selesai |
| :--- | :--- | :--- | :--- |
| 1 | Struktur folder | Buat semua folder sesuai Bagian 4. | Semua subfolder ada di `E:\01_Projects\Drone\object detection`. |
| 2 | Pindahkan aset | Pindahkan `mediamtx.exe`, `yolo11n.pt`, `mediamtx.yml`, file Docker, skrip, dan 4 file draf. Bandingkan ukuran file sebelum/sesudah. | File ada di `E:`, ukuran sama, tidak ada sisa di `C:` kecuali `.venv` lama. |
| 3 | `.venv` baru & bersihkan `C:` | Buat `.venv` Python 3.11 di `E:` dari cache `uv` yang ada (urutan di Bagian 3.2). Uji import `fastapi`, `uvicorn`, `ultralytics`, `cv2`, `torch`, `websockets`. Setelah lolos, hapus folder lama di `C:`. | `E:\...\.venv\Scripts\python.exe` berjalan; folder lama di `C:` terhapus. |

### Tahap 2 — Lapisan Inti

| No | Proses | Rincian Kerja | Kriteria Selesai |
| :--- | :--- | :--- | :--- |
| 4 | `app/__init__.py`, `config.py`, `.env.example` | Path relatif proyek, daftar kelas, zona default ternormalisasi, `PARKING_DWELL_SECONDS=15`, `HALF=auto`, `detect_lan_ip()`. | Tidak ada path `C:` atau path absolut di kode. |
| 5 | `app/stream.py` | `StreamIngestor`: simpan hanya 1 frame terbaru, RTSP lewat TCP, mode `drone`/`webcam`/`demo`/`custom`, video demo diputar ulang dengan kecepatan aslinya, *auto-reconnect*. | Stream dimatikan lalu dinyalakan lagi → tersambung otomatis dalam ±5 detik tanpa *restart* server. |
| 6 | `app/models_pool.py` | Muat `yolo11n` sekali saat *startup* (pakai `.engine`/`.onnx` jika ada), *warmup*, muat `fire_best.pt` jika tersedia. *Half precision* diatur lewat `.env`. | Model dimuat sekali; jika model api tidak ada, server tetap jalan. |
| 7 | `app/tracker.py` | Tracker IoU + jarak pusat objek, toleransi objek hilang beberapa frame, satu instance per *task*. | ID objek stabil pada video uji; bisa di-*reset* per *task*. |

### Tahap 3 — *Task* Modular & Engine

| No | Proses | Rincian Kerja | Kriteria Selesai |
| :--- | :--- | :--- | :--- |
| 8 | `tasks/base.py` | `BaseTask`, `TaskResult`, konversi koordinat 0.0–1.0 ke piksel, `point_in_polygon`, cek garis berpotongan, fungsi gambar kotak/zona/HUD. | Zona tampil di posisi yang sama pada resolusi 720p dan 1080p. |
| 9 | `tasks/people_detect.py` | Filter kelas orang, hitung jumlah di frame. | Kotak dan jumlah orang tampil. |
| 10 | `tasks/people_count.py` | Tracker + garis hitung: Masuk, Keluar, Total. Satu ID hanya dihitung sekali per arah. | Uji simulasi: N orang melintas → hitungan tepat N. |
| 11 | `tasks/illegal_parking.py` | Tracker kendaraan (`car`, `motorcycle`, `truck`, `bus`), cek di dalam poligon, ukur lama diam. Lewat ambang → kotak merah "PARKIR LIAR", alarm, snapshot. | Uji simulasi: kendaraan melintas → tidak ada alarm; kendaraan diam ≥ ambang → alarm sekali + 1 snapshot. |
| 12 | `tasks/fire_alert.py` | Pakai model slot `fire`, konfirmasi N frame berturut-turut. Tanpa model: tampilkan pesan "Model api belum terpasang". | Tidak *crash* tanpa model; alarm hanya setelah konfirmasi. |
| 13 | `tasks/general.py`, `tasks/__init__.py` | Mode Pantau Semua dan `TaskRegistry`. | Ganti *task* tidak memutus video. |
| 14 | `app/engine.py` | Hubungkan stream → *task* aktif → resize → JPEG → `frame_seq`. Log kejadian (maks. 100 entri di memori) dan *auto-snapshot* dengan *cooldown*. | Memori stabil saat berjalan 30 menit dengan video demo. |

### Tahap 4 — Server, UI & Pengemasan

| No | Proses | Rincian Kerja | Kriteria Selesai |
| :--- | :--- | :--- | :--- |
| 15 | `app/main.py` | Endpoint: `GET /health`, `GET /api/status`, `WS /ws/status`, `GET /video_feed`, `POST /api/task`, `POST /api/zones`, `POST /api/source`, `POST /api/config`, `GET /api/demo-videos`, `POST /api/reset-counters`, `POST /api/snapshot`, `GET /snapshots/{file}`, `GET /api/qr`. MJPEG hanya mengirim saat `frame_seq` berubah. Nama file snapshot divalidasi (anti *path traversal*). | Semua endpoint merespons sesuai skema; input tidak valid ditolak dengan pesan jelas. |
| 16 | `index.html` & `scripts/` | UI responsif: 5 tombol *task* besar, kanvas gambar zona (*Pointer Events*), pilihan sumber + daftar video demo, QR akses HP, alarm suara (Web Audio API, aktif setelah petugas menekan tombol sekali karena aturan *autoplay* browser), panel log & snapshot. Launcher `.bat`. | UI nyaman di laptop dan HP; launcher menjalankan semua layanan dan membuka browser. |

### Tahap 5 — Simulasi & Verifikasi

| No | Proses | Rincian Kerja | Kriteria Selesai |
| :--- | :--- | :--- | :--- |
| 17 | `experiments/` & uji sistem | Generator video simulasi (objek bergerak melintasi garis, objek diam di zona) ke `samples/`. Skrip `experiments/verify_v1.py` menguji modul, ganti 5 *task*, logika counting dan parkir, serta endpoint *live*. Uji stream RTMP lokal (mis. FFmpeg/OBS → MediaMTX) sebelum uji drone. | Semua tes lolos; Kriteria Penerimaan (Bagian 7) terpenuhi kecuali yang butuh drone. |

---

## 7. Kriteria Penerimaan V1 (Definition of Done)

| Kriteria | Target | Cara Uji |
| :--- | :--- | :--- |
| Video drone tampil di dashboard | Stream RTMP dari DJI Fly tampil di laptop dan HP | Uji lapangan |
| Latensi total (kejadian → layar) | ≤ 1,5 detik di Wi-Fi 5 GHz lokal | Rekam stopwatch di depan kamera drone |
| FPS pemrosesan (CPU) | ≥ 8 FPS pada `imgsz=640` | Angka FPS di HUD |
| FPS pemrosesan (GPU GTX 1650 Ti) | ≥ 20 FPS pada `imgsz=640` | Angka FPS di HUD setelah `enable_gpu.ps1` |
| Ganti *task* | Berlaku di frame berikutnya, video tidak putus | Uji manual + `verify_v1.py` |
| *Reconnect* | Tersambung kembali ≤ 5 detik setelah stream kembali | Matikan/nyalakan live stream DJI Fly |
| People Counting | Hitungan tepat pada video simulasi | `verify_v1.py` |
| Parkir Liar | Tidak ada alarm untuk kendaraan melintas; alarm untuk kendaraan diam ≥ ambang | `verify_v1.py` |
| Stabilitas | 30 menit tanpa *crash*, memori tidak terus naik | Jalankan dengan video demo |
| Akses HP | Dashboard terbuka di HP lewat IP/QR | Uji manual |

---

## 8. Risiko & Mitigasi

| Risiko | Dampak | Mitigasi |
| :--- | :--- | :--- |
| DJI Fly menolak *live streaming* jika HP tidak punya akses internet (dilaporkan komunitas, perlu dibuktikan) | Stream tidak bisa dimulai di lapangan | Uji lebih dulu. Jika terjadi: hotspot laptop dengan berbagi internet, atau router portabel yang punya internet. |
| Android memindahkan trafik ke data seluler karena Wi-Fi "tanpa internet" | Stream RTMP gagal ke laptop | Pilih "tetap terhubung" pada Wi-Fi tersebut; matikan data seluler saat uji. |
| DJI RC 2 butuh mikrofon eksternal untuk memulai *live stream* pada versi DJI Fly tertentu (info komunitas) | Stream tidak mulai | Utamakan RC-N3 + HP; uji RC 2 terpisah. |
| Windows Firewall memblokir port (profil hotspot biasanya "Public") | HP tidak bisa kirim RTMP / buka dashboard | `open_firewall.ps1` membuka port untuk semua profil. |
| *Half precision* (FP16) pada GTX 16xx memberi hasil deteksi kosong/NaN (masalah yang pernah dilaporkan pengguna YOLO pada seri ini) | Tidak ada deteksi saat pakai GPU | `HALF=auto` mematikan FP16 untuk GTX 16xx; uji FP16 dan FP32 dan pilih yang benar. |
| Versi CUDA PyTorch tidak cocok dengan driver | GPU tidak terdeteksi | Pilih *build* CUDA sesuai versi driver di `nvidia-smi`, bukan angka tetap. |
| `.venv` di `E:` tidak bisa dibuat *offline* karena paket tidak ada di cache | Tahap 1 tertahan | Instalasi dengan internet (butuh izin jaringan). Folder lama di `C:` baru dihapus setelah `.venv` baru lolos uji. |
| Path dengan spasi | Skrip gagal | Semua path dikutip; diuji di Tahap 5. |
| Zona menempel di layar, drone bergeser | Hitungan/parkir salah | SOP: drone *hover* di titik pantau; tombol "Reset Zona". |

---

## 9. Batasan V1 & Rencana Revisi

| Aspek | V1 | Revisi berikutnya (V1.1 → V2) |
| :--- | :--- | :--- |
| Model | `yolo11n.pt` (COCO). Akurat di ketinggian ±10–35 m. *Task* api menunggu `fire_best.pt`. | Model api (D-Fire/FLAME), *fine-tune* VisDrone untuk >40 m. |
| Akselerasi | Mulai di CPU; `enable_gpu.ps1` tersedia (unduhan ±2,4 GB, butuh internet). | GPU CUDA, ekspor ONNX/TensorRT. |
| Zona | Menempel di koordinat layar. | Stabilisasi berbasis fitur latar jika diperlukan. |
| Distribusi video | MJPEG, optimal 1–3 layar di Wi-Fi lokal. | WebRTC MediaMTX + overlay kanvas untuk 4G / banyak pengawas. |
| Data | Snapshot `.jpg` permanen; log teks hanya di memori sesi. | SQLite, laporan PDF/Excel, Telegram Bot, login. |
| Lokasi | Tidak ada GPS objek (DJI Air 3S tanpa SDK). | Bergantung perangkat (mis. seri Enterprise). |

---

## 10. SOP Uji Coba dengan DJI Air 3S (setelah V1 selesai)

**Persiapan sekali saja:**

1. Jalankan `scripts\open_firewall.ps1` sebagai Administrator.
2. (Opsional) Jalankan `scripts\enable_gpu.ps1` untuk mengaktifkan GPU.

**Setiap kali patroli:**

1. Nyalakan Mobile Hotspot 5 GHz di laptop, atau sambungkan laptop dan HP ke Wi-Fi 5 GHz yang sama.
2. Klik ganda `scripts\Mulai_Surveillance.bat`. MediaMTX dan server AI menyala, browser membuka `http://localhost:8000`.
3. Di HP pilot (RC-N3 + DJI Fly): **Settings (…) → Transmission → Live Streaming → RTMP**, isi URL yang tampil di dashboard (`rtmp://<IP-LAPTOP>:1935/live/drone`), pilih 1080p atau 720p, tekan **Start**.
4. Pengawas di HP memindai QR di dashboard. Petugas memilih *task* dan menggambar zona setelah drone *hover* di titik pantau.

**Port yang dipakai:**

| Port | Protokol | Arah | Wajib di V1 |
| :--- | :--- | :--- | :--- |
| 1935 | TCP | HP pilot → laptop (RTMP) | Ya |
| 8000 | TCP | Browser HP → laptop (dashboard) | Ya |
| 8554 | TCP | Lokal saja (MediaMTX → Python) | Tidak perlu dibuka di firewall |
| 8889 + 8189 | TCP + UDP | WebRTC mentah (opsional) | Tidak |

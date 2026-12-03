from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from app.config import DEFAULT_STREAM_URL, SAMPLES_DIR

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;500000",
)

logger = logging.getLogger("drone-surveillance.stream")


def scan_camera_indices(max_index: int = 5) -> list[dict[str, object]]:
    """Probe local video capture indices (0=Webcam, 1+=USB HDMI Capture Cards)."""
    found: list[dict[str, object]] = []
    backend = cv2.CAP_DSHOW if os.name == "nt" else 0
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            label = f"Kamera {idx} ({'Webcam Bawaan' if idx == 0 else 'USB / HDMI Capture'})"
            if w > 0 and h > 0:
                label += f" [{w}x{h}]"
            found.append({"index": idx, "label": label})
            cap.release()
    return found


def detect_active_mediamtx_rtsp(fallback_url: str) -> str:
    """Auto-detect active MediaMTX RTSP path (handles both 'live/drone' and 'livedrone')."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:9997/v3/paths/list", timeout=0.6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = data.get("items") or []
        ready_names = [str(it.get("name", "")) for it in items if it.get("ready")]
        if "live/drone" in ready_names:
            return "rtsp://127.0.0.1:8554/live/drone"
        if "livedrone" in ready_names:
            return "rtsp://127.0.0.1:8554/livedrone"
        if ready_names:
            return f"rtsp://127.0.0.1:8554/{ready_names[0]}"
    except Exception:
        pass
    return fallback_url


class StreamIngestor:
    """Zero-queue background frame ingestor with auto-reconnect and MP4 pacing."""

    def __init__(self, initial_source: str = DEFAULT_STREAM_URL) -> None:
        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()

        self._source_mode: str = "drone"  # "drone" | "webcam" | "hdmi" | "demo" | "custom"
        self._stream_source: str = initial_source
        self._camera_index: int = 1
        self._connected: bool = False
        self._status_message: str = "Menunggu stream RTMP dari DJI Air 3S..."

        self._latest_frame: np.ndarray | None = None
        self._frame_id: int = 0

        self._stop_event = threading.Event()
        self._reconnect_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop, name="stream-ingestor", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._reconnect_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        self._clear_frame()
        with self._lock:
            self._connected = False

    def set_source(
        self,
        source_mode: str,
        custom_url: str | None = None,
        camera_index: int | None = None,
    ) -> bool:
        """Switch video source ('drone', 'webcam', 'hdmi', 'demo', 'custom')."""
        mode = source_mode.strip().lower()
        idx = self._camera_index if camera_index is None else max(0, int(camera_index))
        new_src = self._resolve_source(mode, custom_url, idx)
        with self._lock:
            changed = (
                (new_src != self._stream_source)
                or (mode != self._source_mode)
                or (idx != self._camera_index)
            )
            self._source_mode = mode
            self._camera_index = idx
            self._stream_source = new_src
        if changed:
            self._clear_frame()
            self._reconnect_event.set()
        return changed

    @staticmethod
    def _resolve_source(mode: str, custom_url: str | None, camera_index: int) -> str:
        if mode == "drone":
            return DEFAULT_STREAM_URL
        if mode == "webcam":
            return "0"
        if mode == "hdmi":
            return str(camera_index)
        if mode == "demo":
            if custom_url:
                candidate = Path(custom_url.strip())
                if not candidate.is_absolute():
                    candidate = SAMPLES_DIR / candidate.name
                return str(candidate)
            demos = sorted(SAMPLES_DIR.glob("*.mp4"))
            return str(demos[0]) if demos else ""
        if mode == "custom" and custom_url:
            return custom_url.strip()
        return DEFAULT_STREAM_URL

    def get_source_info(self) -> tuple[str, str, int, bool, str]:
        with self._lock:
            return (
                self._source_mode,
                self._stream_source,
                self._camera_index,
                self._connected,
                self._status_message,
            )

    def get_latest_frame(self) -> tuple[np.ndarray | None, int]:
        with self._frame_lock:
            if self._latest_frame is None:
                return None, self._frame_id
            return self._latest_frame.copy(), self._frame_id

    def _clear_frame(self) -> None:
        with self._frame_lock:
            self._latest_frame = None

    @staticmethod
    def _is_video_file(src: str) -> bool:
        if not src or src.isdigit() or "://" in src:
            return False
        return Path(src).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".ts"}

    def _open_capture(self, source: str, mode: str) -> cv2.VideoCapture | None:
        if not source:
            return None
        if source.isdigit():
            cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW if os.name == "nt" else 0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920 if mode == "hdmi" else 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080 if mode == "hdmi" else 720)
        elif self._is_video_file(source):
            if not Path(source).is_file():
                return None
            cap = cv2.VideoCapture(source)
        else:
            effective = detect_active_mediamtx_rtsp(source) if mode == "drone" else source
            cap = cv2.VideoCapture(effective, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            self._reconnect_event.clear()
            with self._lock:
                src = self._stream_source
                mode = self._source_mode
                self._connected = False
                if mode == "webcam":
                    self._status_message = "Menghubungkan ke webcam lokal..."
                elif mode == "hdmi":
                    self._status_message = f"Menghubungkan ke HDMI Capture (Kamera {src})..."
                elif mode == "demo":
                    self._status_message = (
                        f"Memuat video demo ({Path(src).name})..."
                        if src
                        else "Belum ada file .mp4 di folder samples/"
                    )
                else:
                    self._status_message = f"Menunggu stream RTMP ({src})..."

            cap = self._open_capture(src, mode)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                self._clear_frame()
                self._reconnect_event.wait(timeout=2.0)
                continue

            is_file = self._is_video_file(src)
            file_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if file_fps <= 1.0 or file_fps > 120.0:
                file_fps = 25.0
            frame_interval = 1.0 / file_fps if is_file else 0.0

            with self._lock:
                self._connected = True
                if is_file:
                    self._status_message = f"DEMO - {Path(src).name}"
                elif mode == "hdmi":
                    self._status_message = f"HDMI LIVE (Kamera {src})"
                else:
                    self._status_message = "LIVE - Stream aktif"

            consecutive_failures = 0
            next_tick = time.perf_counter()

            while not self._stop_event.is_set() and not self._reconnect_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    if is_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        next_tick = time.perf_counter()
                        continue
                    consecutive_failures += 1
                    if consecutive_failures >= 15:
                        logger.warning("Stream lost (%s). Reconnecting...", src)
                        break
                    time.sleep(0.05)
                    continue

                consecutive_failures = 0
                with self._frame_lock:
                    self._latest_frame = frame
                    self._frame_id += 1

                if is_file and frame_interval > 0:
                    next_tick += frame_interval
                    sleep_s = next_tick - time.perf_counter()
                    if sleep_s > 0:
                        time.sleep(min(sleep_s, 0.1))
                    else:
                        next_tick = time.perf_counter()

            cap.release()
            self._clear_frame()
            with self._lock:
                self._connected = False
            if not self._stop_event.is_set() and not self._reconnect_event.is_set():
                self._reconnect_event.wait(timeout=1.5)

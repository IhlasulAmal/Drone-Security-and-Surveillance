from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from app.config import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_COUNTING_LINE,
    DEFAULT_DWELL_SECONDS,
    DEFAULT_IMGSZ,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_OUTPUT_MAX_WIDTH,
    DEFAULT_PARKING_POLYGON,
    DEFAULT_TARGET_CLASSES,
    DEFAULT_TASK_ID,
    GENERAL_MODEL_OPTIONS,
    SAMPLES_DIR,
    SNAPSHOTS_DIR,
    SURVEILLANCE_CLASSES,
    detect_lan_ip,
)
from app.models_pool import ModelPool
from app.stream import StreamIngestor, scan_camera_indices
from app.tasks import TaskRegistry
from app.tasks.base import TaskResult, ZoneState

logger = logging.getLogger("drone-surveillance.engine")


@dataclass
class DetectionEvent:
    timestamp: str
    task_id: str
    summary: str
    alert: bool = False
    snapshot: str | None = None


@dataclass
class EngineConfigState:
    active_tasks: list[str] = field(default_factory=lambda: [DEFAULT_TASK_ID])
    ai_enabled: bool = True
    conf_threshold: float = DEFAULT_CONF_THRESHOLD
    imgsz: int = DEFAULT_IMGSZ
    target_classes: list[str] = field(default_factory=lambda: list(DEFAULT_TARGET_CLASSES))
    auto_snapshot: bool = False
    auto_snapshot_cooldown: float = 10.0
    counting_line: list[list[float]] = field(
        default_factory=lambda: [list(pt) for pt in DEFAULT_COUNTING_LINE]
    )
    parking_polygon: list[list[float]] = field(
        default_factory=lambda: [list(pt) for pt in DEFAULT_PARKING_POLYGON]
    )
    dwell_seconds: float = DEFAULT_DWELL_SECONDS


class SurveillanceEngine:
    """Coordinates StreamIngestor, ModelPool, multi-task TaskRegistry, and MJPEG output."""

    def __init__(self) -> None:
        self.stream = StreamIngestor()
        self.models = ModelPool()
        self.tasks = TaskRegistry()
        self.cfg = EngineConfigState()
        self.lan_ip = detect_lan_ip()

        self._lock = threading.Lock()
        self._out_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._out_lock)
        self._frame_seq: int = 0
        self._paused: bool = False

        self._annotated_frame: np.ndarray | None = None
        self._annotated_jpeg: bytes = self._encode_jpeg(self._build_standby_frame())

        self._fps: float = 0.0
        self._inference_ms: float = 0.0
        self._frame_resolution: str = "-"
        self._last_result = TaskResult()
        self._events: deque[DetectionEvent] = deque(maxlen=100)
        self._last_event_ts: float = 0.0
        self._last_auto_snap_ts: float = 0.0

        self._stop_event = threading.Event()
        self._infer_thread: threading.Thread | None = None

    def start(self) -> None:
        if not self._paused:
            self.stream.start()
        if self._infer_thread and self._infer_thread.is_alive():
            return
        self._stop_event.clear()
        self._infer_thread = threading.Thread(
            target=self._inference_loop, name="task-pipeline", daemon=True
        )
        self._infer_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.stream.stop()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._infer_thread:
            self._infer_thread.join(timeout=3.0)

    def start_stream(self) -> dict[str, Any]:
        """Resume video ingest and GPU/CPU inference."""
        with self._lock:
            self._paused = False
        self.tasks.reset_all_trackers()
        self.stream.start()
        return self.get_status()

    def stop_stream(self) -> dict[str, Any]:
        """Pause video ingest and AI inference to free GPU/CPU resources."""
        with self._lock:
            self._paused = True
        self.stream.stop()
        self.tasks.reset_all_trackers()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        self._publish_standby()
        return self.get_status()

    def switch_task(self, task_id: str) -> dict[str, Any]:
        """Switch to a single active task, or 'none' for raw monitor mode."""
        cleaned = task_id.strip().lower()
        if cleaned in ("none", "raw", ""):
            return self.set_active_tasks([])
        if not self.tasks.exists(cleaned):
            raise ValueError(f"Task '{task_id}' tidak dikenal.")
        return self.set_active_tasks([cleaned])

    def set_active_tasks(self, task_ids: list[str]) -> dict[str, Any]:
        """Set zero (raw monitor), one, or multiple active tasks simultaneously."""
        normalized: list[str] = []
        for tid in task_ids:
            cleaned = tid.strip().lower()
            if not cleaned or cleaned in ("none", "raw"):
                continue
            if not self.tasks.exists(cleaned):
                raise ValueError(f"Task '{tid}' tidak dikenal.")
            if cleaned not in normalized:
                normalized.append(cleaned)

        with self._lock:
            prev = set(self.cfg.active_tasks)
            self.cfg.active_tasks = normalized
            for tid in normalized:
                if tid not in prev:
                    self.tasks.get(tid).reset_tracker()
            self._last_result = TaskResult()
        return self.get_status()

    def update_zones(
        self,
        *,
        counting_line: list[list[float]] | None = None,
        parking_polygon: list[list[float]] | None = None,
        dwell_seconds: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if counting_line is not None and len(counting_line) >= 2:
                self.cfg.counting_line = [
                    [max(0.0, min(1.0, float(p[0]))), max(0.0, min(1.0, float(p[1])))]
                    for p in counting_line[:2]
                ]
                self.tasks.get("people_count").reset_tracker()
            if parking_polygon is not None and len(parking_polygon) >= 3:
                self.cfg.parking_polygon = [
                    [max(0.0, min(1.0, float(p[0]))), max(0.0, min(1.0, float(p[1])))]
                    for p in parking_polygon
                ]
                self.tasks.get("illegal_parking").reset_tracker()
            if dwell_seconds is not None:
                self.cfg.dwell_seconds = max(2.0, min(300.0, float(dwell_seconds)))
        return self.get_status()

    def update_config(
        self,
        *,
        conf_threshold: float | None = None,
        imgsz: int | None = None,
        device: str | None = None,
        general_model: str | None = None,
        target_classes: list[str] | None = None,
        ai_enabled: bool | None = None,
        auto_snapshot: bool | None = None,
        source_mode: str | None = None,
        custom_url: str | None = None,
        camera_index: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if conf_threshold is not None:
                self.cfg.conf_threshold = max(0.05, min(0.95, float(conf_threshold)))
            if imgsz is not None:
                allowed = (480, 640, 800, 960, 1280)
                self.cfg.imgsz = min(allowed, key=lambda v: abs(v - int(imgsz)))
            if target_classes is not None:
                self.cfg.target_classes = [c.strip().lower() for c in target_classes if c.strip()]
            if ai_enabled is not None:
                self.cfg.ai_enabled = bool(ai_enabled)
            if auto_snapshot is not None:
                self.cfg.auto_snapshot = bool(auto_snapshot)

        if device is not None:
            self.models.set_device(device)

        if general_model is not None:
            self.models.set_general_model(general_model)
            self.tasks.reset_all_trackers()

        if source_mode is not None:
            changed = self.stream.set_source(source_mode, custom_url, camera_index)
            if changed:
                self.tasks.reset_all_trackers()
        return self.get_status()

    def reset_counters(self, task_id: str | None = None) -> dict[str, Any]:
        self.tasks.reset_counters(task_id)
        with self._lock:
            self._last_result = TaskResult()
        return self.get_status()

    def _run_active_tasks(
        self,
        frame: np.ndarray,
        task_ids: list[str],
        *,
        conf: float,
        imgsz: int,
        target_classes: set[str],
        zones: ZoneState,
    ) -> TaskResult:
        if not task_ids:
            return TaskResult()
        if len(task_ids) == 1:
            return self.tasks.get(task_ids[0]).process(
                frame,
                self.models,
                conf=conf,
                imgsz=imgsz,
                target_classes=target_classes,
                zones=zones,
            )

        merged_counts: dict[str, int] = {}
        merged_metrics: dict[str, Any] = {}
        alerts: list[str] = []
        summaries: list[str] = []
        alert_active = False

        for tid in task_ids:
            res = self.tasks.get(tid).process(
                frame,
                self.models,
                conf=conf,
                imgsz=imgsz,
                target_classes=target_classes,
                zones=zones,
            )
            for k, v in res.counts.items():
                merged_counts[k] = max(merged_counts.get(k, 0), v)
            for k, v in res.metrics.items():
                merged_metrics[k] = v
            if res.alert_active:
                alert_active = True
                if res.alert_message:
                    alerts.append(res.alert_message)
            if res.summary:
                summaries.append(res.summary)

        return TaskResult(
            counts=merged_counts,
            metrics=merged_metrics,
            alert_active=alert_active,
            alert_message=" | ".join(alerts),
            summary=" | ".join(summaries),
        )

    def _inference_loop(self) -> None:
        try:
            self.models.load_all()
        except Exception:
            return

        last_frame_id = -1
        last_standby_ts = 0.0
        fps_ema = 0.0
        last_tick = time.perf_counter()

        while not self._stop_event.is_set():
            with self._lock:
                paused = self._paused
            if paused:
                now_p = time.perf_counter()
                if (now_p - last_standby_ts) >= 1.0:
                    last_standby_ts = now_p
                    self._publish_standby()
                time.sleep(0.1)
                continue

            frame, frame_id = self.stream.get_latest_frame()
            if frame is None or frame_id == last_frame_id:
                _, _, _, connected, _ = self.stream.get_source_info()
                now_idle = time.perf_counter()
                if not connected and (last_frame_id != -2 or (now_idle - last_standby_ts) >= 1.0):
                    last_frame_id = -2
                    last_standby_ts = now_idle
                    self._publish_standby()
                time.sleep(0.01)
                continue

            last_frame_id = frame_id
            h, w = frame.shape[:2]

            with self._lock:
                task_ids = list(self.cfg.active_tasks)
                ai_enabled = self.cfg.ai_enabled and len(task_ids) > 0
                conf = self.cfg.conf_threshold
                imgsz = self.cfg.imgsz
                target_classes = set(self.cfg.target_classes)
                auto_snap = self.cfg.auto_snapshot
                cooldown = self.cfg.auto_snapshot_cooldown
                zones = ZoneState(
                    counting_line=[list(p) for p in self.cfg.counting_line],
                    parking_polygon=[list(p) for p in self.cfg.parking_polygon],
                    dwell_seconds=self.cfg.dwell_seconds,
                )

            t0 = time.perf_counter()
            if ai_enabled:
                result = self._run_active_tasks(
                    frame,
                    task_ids,
                    conf=conf,
                    imgsz=imgsz,
                    target_classes=target_classes,
                    zones=zones,
                )
            else:
                result = TaskResult()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            now = time.perf_counter()
            dt = max(now - last_tick, 1e-4)
            last_tick = now
            fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * (1.0 / dt))

            if not task_ids:
                mode_label = "MONITOR MURNI"
            elif not self.cfg.ai_enabled:
                mode_label = "AI OFF"
            elif len(task_ids) == 1:
                mode_label = self.tasks.get(task_ids[0]).name.upper()
            else:
                mode_label = f"MULTI-TASK ({len(task_ids)})"

            display_frame = self._resize_for_display(frame)
            self._draw_hud(display_frame, mode_label, fps_ema, infer_ms, result, ai_enabled)

            jpeg = self._encode_jpeg(display_frame, DEFAULT_JPEG_QUALITY)
            with self._frame_cond:
                self._annotated_frame = display_frame
                self._annotated_jpeg = jpeg
                self._frame_seq += 1
                self._frame_cond.notify_all()

            with self._lock:
                self._fps = round(fps_ema, 1)
                self._inference_ms = round(infer_ms, 1)
                self._frame_resolution = f"{w}x{h}"
                self._last_result = result

            task_label_id = "+".join(task_ids) if task_ids else "none"
            self._record_event_if_needed(
                display_frame, task_label_id, result, now, auto_snap, cooldown
            )

    def _record_event_if_needed(
        self,
        frame: np.ndarray,
        task_id: str,
        result: TaskResult,
        now: float,
        auto_snap: bool,
        cooldown: float,
    ) -> None:
        should_log = result.alert_active or (bool(result.summary) and (now - self._last_event_ts) >= 2.5)
        if not should_log:
            return
        if result.alert_active and (now - self._last_event_ts) < 1.5 and not result.summary:
            return
        if (now - self._last_event_ts) < 2.0 and not result.alert_active:
            return

        self._last_event_ts = now
        snap_name: str | None = None
        if (auto_snap or result.alert_active) and (now - self._last_auto_snap_ts) >= cooldown:
            self._last_auto_snap_ts = now
            snap_name = self._save_frame(
                frame, prefix="alert" if result.alert_active else "auto"
            )

        summary_text = result.alert_message or result.summary
        if not summary_text:
            return
        with self._lock:
            self._events.appendleft(
                DetectionEvent(
                    timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    task_id=task_id,
                    summary=summary_text,
                    alert=result.alert_active,
                    snapshot=snap_name,
                )
            )

    def _publish_standby(self) -> None:
        standby = self._build_standby_frame()
        jpeg = self._encode_jpeg(standby, DEFAULT_JPEG_QUALITY)
        with self._frame_cond:
            self._annotated_frame = standby
            self._annotated_jpeg = jpeg
            self._frame_seq += 1
            self._frame_cond.notify_all()
        with self._lock:
            self._fps = 0.0
            self._inference_ms = 0.0
            self._last_result = TaskResult()

    @staticmethod
    def _resize_for_display(frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if w <= DEFAULT_OUTPUT_MAX_WIDTH:
            return frame
        scale = DEFAULT_OUTPUT_MAX_WIDTH / float(w)
        return cv2.resize(frame, (DEFAULT_OUTPUT_MAX_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _draw_hud(
        frame: np.ndarray,
        mode_label: str,
        fps: float,
        infer_ms: float,
        result: TaskResult,
        ai_enabled: bool,
    ) -> None:
        _h, w = frame.shape[:2]
        overlay = frame.copy()
        bar_color = (30, 27, 75) if result.alert_active else (15, 23, 42)
        cv2.rectangle(overlay, (0, 0), (w, 36), bar_color, -1)
        cv2.addWeighted(overlay, 0.74, frame, 0.26, 0, frame)

        ts = datetime.now().strftime("%H:%M:%S")
        left = f"DJI AIR 3S | {mode_label} | {ts}"
        right = f"FPS: {fps:.1f} | {infer_ms:.0f}ms" if ai_enabled else f"FPS: {fps:.1f} | RAW"
        if result.alert_active:
            right = f"ALERT! | {right}"

        cv2.putText(frame, left, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (226, 232, 240), 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2 if result.alert_active else 1)
        right_color = (100, 100, 255) if result.alert_active else (56, 189, 248)
        cv2.putText(
            frame,
            right,
            (max(12, w - tw - 12), 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            right_color,
            2 if result.alert_active else 1,
            cv2.LINE_AA,
        )

    def _build_standby_frame(self) -> np.ndarray:
        frame = np.full((540, 960, 3), (23, 18, 15), dtype=np.uint8)
        for x in range(0, 960, 48):
            cv2.line(frame, (x, 0), (x, 540), (35, 30, 26), 1)
        for y in range(0, 540, 48):
            cv2.line(frame, (0, y), (960, y), (35, 30, 26), 1)

        rtmp_url = f"rtmp://{self.lan_ip}:1935/live/drone"
        with self._lock:
            paused = self._paused
        title_line = (
            "SISTEM DIJEDA (STOP) - GPU ISTIRAHAT"
            if paused
            else "MENUNGGU STREAM VIDEO DJI AIR 3S"
        )
        hint_line = (
            "Klik tombol START di pojok kanan atas untuk mengaktifkan kembali kamera & AI"
            if paused
            else "Atau pilih Webcam / HDMI Capture / Video Demo di menu 2. Drone Streaming"
        )
        lines = [
            (title_line, 0.90, (250, 204, 21) if paused else (56, 189, 248), 2, 175),
            ("DJI Fly > Settings (...) > Transmission > Live Streaming > Custom RTMP", 0.56, (203, 213, 225), 1, 235),
            (f"RTMP URL:  {rtmp_url}", 0.72, (74, 222, 128), 2, 290),
            ("Pastikan HP/RC2 & Laptop terhubung di Wi-Fi / Hotspot yang sama", 0.52, (148, 163, 184), 1, 345),
            (hint_line, 0.50, (148, 163, 184), 1, 380),
        ]
        for text, scale, color, thick, y in lines:
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            x = max(20, (960 - tw) // 2)
            cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        return frame

    @staticmethod
    def _encode_jpeg(frame: np.ndarray, quality: int = 75) -> bytes:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else b""

    def wait_next_jpeg(self, last_seq: int, timeout: float = 0.5) -> tuple[bytes, int]:
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._annotated_jpeg, self._frame_seq

    def _save_frame(self, frame: np.ndarray, prefix: str = "snap") -> str:
        filename = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}.jpg"
        cv2.imwrite(str(SNAPSHOTS_DIR / filename), frame)
        return filename

    def take_snapshot(self) -> str | None:
        with self._out_lock:
            frame = self._annotated_frame.copy() if self._annotated_frame is not None else None
        if frame is None:
            return None
        return self._save_frame(frame, prefix="manual")

    def list_snapshots(self, limit: int = 12) -> list[str]:
        files = sorted(SNAPSHOTS_DIR.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [f.name for f in files[:limit]]

    def list_demo_videos(self) -> list[str]:
        return [p.name for p in sorted(SAMPLES_DIR.glob("*.mp4"))]

    @staticmethod
    def scan_cameras() -> list[dict[str, object]]:
        return scan_camera_indices()

    def get_status(self) -> dict[str, Any]:
        source_mode, stream_source, camera_index, connected, status_message = self.stream.get_source_info()
        with self._lock:
            running = not self._paused
            active_tasks = list(self.cfg.active_tasks)
            return {
                "running": running,
                "connected": connected and running,
                "status_message": "DIJEDA (STOP) - GPU Istirahat" if not running else status_message,
                "source_mode": source_mode,
                "stream_source": stream_source,
                "camera_index": camera_index,
                "rtmp_url": f"rtmp://{self.lan_ip}:1935/live/drone",
                "webrtc_url": f"http://{self.lan_ip}:8889/live/drone",
                "dashboard_lan_url": f"http://{self.lan_ip}:8000",
                "lan_ip": self.lan_ip,
                "device": self.models.device_label,
                "device_mode": "cuda" if self.models.device_id != "cpu" else "cpu",
                "cuda_available": self.models.cuda_available,
                "imgsz": self.cfg.imgsz,
                "general_model": self.models.general_model_name,
                "available_general_models": list(GENERAL_MODEL_OPTIONS),
                "models_loaded": self.models.loaded_models_summary(),
                "model_error": self.models.load_error,
                "active_task": active_tasks[0] if active_tasks else "none",
                "active_tasks": active_tasks,
                "available_tasks": self.tasks.list_metadata(),
                "ai_enabled": self.cfg.ai_enabled,
                "conf_threshold": self.cfg.conf_threshold,
                "target_classes": list(self.cfg.target_classes),
                "auto_snapshot": self.cfg.auto_snapshot,
                "zones": {
                    "counting_line": [list(p) for p in self.cfg.counting_line],
                    "parking_polygon": [list(p) for p in self.cfg.parking_polygon],
                    "dwell_seconds": self.cfg.dwell_seconds,
                },
                "fps": self._fps,
                "inference_ms": self._inference_ms,
                "frame_resolution": self._frame_resolution,
                "counts": dict(self._last_result.counts),
                "metrics": dict(self._last_result.metrics),
                "alert_active": self._last_result.alert_active,
                "alert_message": self._last_result.alert_message,
                "events": [
                    {
                        "timestamp": e.timestamp,
                        "task_id": e.task_id,
                        "summary": e.summary,
                        "alert": e.alert,
                        "snapshot": e.snapshot,
                    }
                    for e in self._events
                ],
                "snapshots": self.list_snapshots(),
                "demo_videos": self.list_demo_videos(),
                "available_classes": [
                    {"key": k, "label": v["label_id"]}
                    for k, v in SURVEILLANCE_CLASSES.items()
                ],
            }

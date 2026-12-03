from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.config import DEFAULT_FIRE_CONFIRM_FRAMES, DEFAULT_FIRE_MODEL_NAME, FIRE_CLASSES
from app.tasks.base import BaseTask, TaskResult, ZoneState, draw_label_box


class FireAlertTask(BaseTask):
    """Task 4: Fire & Smoke detection with N-frame confirmation anti-false-alarm."""

    task_id = "fire_alert"
    name = "Fire & Smoke"
    description = "Mendeteksi api dan asap dengan konfirmasi beruntun untuk cegah alarm palsu."
    uses_zone = "none"

    def __init__(self, confirm_frames: int = DEFAULT_FIRE_CONFIRM_FRAMES) -> None:
        self._confirm_frames = max(1, confirm_frames)
        self._consecutive_hits = 0

    def reset_counters(self) -> None:
        self._consecutive_hits = 0

    def process(
        self,
        frame: np.ndarray,
        model_pool: Any,
        *,
        conf: float,
        imgsz: int = 640,
        target_classes: set[str],
        zones: ZoneState,
    ) -> TaskResult:
        h, w = frame.shape[:2]

        if not model_pool.has_model("fire"):
            self._consecutive_hits = 0
            msg = f"MODE SIAGA API: Taruh model '{DEFAULT_FIRE_MODEL_NAME}' di folder models/ untuk aktivasi"
            cv2.rectangle(frame, (12, h - 46), (w - 12, h - 12), (15, 23, 42), -1)
            cv2.putText(
                frame,
                msg,
                (20, h - 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (250, 204, 21),
                2,
                cv2.LINE_AA,
            )
            return TaskResult(
                counts={},
                metrics={
                    "model_ready": False,
                    "konfirmasi": f"0/{self._confirm_frames}",
                    "api_terdeteksi": 0,
                },
                alert_active=False,
                summary="",
            )

        detections = model_pool.predict("fire", frame, conf=conf, imgsz=imgsz)
        counts: dict[str, int] = {}
        detected_fire = 0

        for box, cls_name, score in detections:
            # Accept known fire/smoke names or custom class names from a dedicated fire model
            if cls_name in FIRE_CLASSES or len(detections) > 0:
                detected_fire += 1
                counts[cls_name] = counts.get(cls_name, 0) + 1
                label = "API" if "fire" in cls_name or "flame" in cls_name else ("ASAP" if "smoke" in cls_name else cls_name.upper())
                color = (68, 68, 239) if label == "API" else (24, 180, 245)
                draw_label_box(frame, box, f"{label} {score * 100:.0f}%", color, thickness=3)

        if detected_fire > 0:
            self._consecutive_hits = min(self._confirm_frames + 5, self._consecutive_hits + 1)
        else:
            self._consecutive_hits = 0

        confirmed = self._consecutive_hits >= self._confirm_frames
        if confirmed:
            cv2.rectangle(frame, (4, 42), (w - 4, h - 4), (68, 68, 239), 4)

        alert_msg = "PERINGATAN KEBAKARAN: Api/Asap terdeteksi!" if confirmed else ""
        summary = f"API/ASAP TERKONFIRMASI ({detected_fire})" if confirmed else ""
        return TaskResult(
            counts=counts,
            metrics={
                "model_ready": True,
                "konfirmasi": f"{min(self._consecutive_hits, self._confirm_frames)}/{self._confirm_frames}",
                "api_terdeteksi": detected_fire,
            },
            alert_active=confirmed,
            alert_message=alert_msg,
            summary=summary,
        )

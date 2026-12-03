from __future__ import annotations

from typing import Any

import numpy as np

from app.config import PERSON_CLASSES, SURVEILLANCE_CLASSES
from app.tasks.base import BaseTask, TaskResult, ZoneState, draw_label_box


class PeopleDetectionTask(BaseTask):
    """Task 1: Detect people from drone video and show active headcount."""

    task_id = "people_detect"
    name = "Deteksi Orang"
    description = "Mendeteksi keberadaan orang secara real-time di area pantau."
    uses_zone = "none"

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
        detections = model_pool.predict("general", frame, conf=conf, imgsz=imgsz)
        color = tuple(SURVEILLANCE_CLASSES["person"]["color"])  # type: ignore[arg-type]

        person_count = 0
        for box, cls_name, score in detections:
            if cls_name not in PERSON_CLASSES:
                continue
            person_count += 1
            draw_label_box(frame, box, f"Orang {score * 100:.0f}%", color)

        summary = f"Orang: {person_count}" if person_count else ""
        return TaskResult(
            counts={"person": person_count},
            metrics={"orang_terdeteksi": person_count},
            summary=summary,
        )

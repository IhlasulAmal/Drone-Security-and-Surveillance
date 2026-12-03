from __future__ import annotations

from typing import Any

import numpy as np

from app.config import SURVEILLANCE_CLASSES
from app.tasks.base import BaseTask, TaskResult, ZoneState, draw_label_box


class GeneralSurveillanceTask(BaseTask):
    """Task 5: Multi-class surveillance (people + vehicles filtered by target_classes)."""

    task_id = "general"
    name = "Deteksi Objek"
    description = "Deteksi objek terpilih (Orang, Mobil, Motor, Sepeda, Kucing, dll)."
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
        counts: dict[str, int] = {}

        for box, cls_name, score in detections:
            if target_classes and cls_name not in target_classes:
                continue
            counts[cls_name] = counts.get(cls_name, 0) + 1
            meta = SURVEILLANCE_CLASSES.get(cls_name)
            label_name = str(meta["label_id"]) if meta else cls_name
            color = tuple(meta["color"]) if meta else (56, 189, 248)  # type: ignore[arg-type]
            draw_label_box(frame, box, f"{label_name} {score * 100:.0f}%", color)

        parts = [
            f"{SURVEILLANCE_CLASSES.get(k, {}).get('label_id', k)}: {v}"
            for k, v in sorted(counts.items(), key=lambda x: -x[1])
        ]
        return TaskResult(
            counts=counts,
            metrics={"total_objek": sum(counts.values())},
            summary=", ".join(parts),
        )

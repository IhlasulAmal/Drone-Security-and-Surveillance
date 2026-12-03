from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.config import PERSON_CLASSES
from app.tasks.base import (
    BaseTask,
    TaskResult,
    ZoneState,
    denormalize_points,
    draw_label_box,
    line_side,
)
from app.tracker import MultiObjectTracker


class PeopleCountingTask(BaseTask):
    """Task 2: Track unique person IDs and count virtual line crossings."""

    task_id = "people_count"
    name = "People Counting"
    description = "Menghitung orang unik di area serta arus masuk/keluar melewati garis."
    uses_zone = "line"

    def __init__(self) -> None:
        self._tracker = MultiObjectTracker(iou_threshold=0.2, max_lost_frames=20)
        self._prev_side: dict[int, float] = {}
        self._counted_in: set[int] = set()
        self._counted_out: set[int] = set()

    def reset_tracker(self) -> None:
        self._tracker.reset()
        self._prev_side.clear()

    def reset_counters(self) -> None:
        self._tracker.reset()
        self._prev_side.clear()
        self._counted_in.clear()
        self._counted_out.clear()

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
        raw_dets = model_pool.predict("general", frame, conf=conf, imgsz=imgsz)
        person_dets = [d for d in raw_dets if d[1] in PERSON_CLASSES]
        tracks = self._tracker.update(person_dets)

        line_px = denormalize_points(zones.counting_line, w, h)
        has_line = len(line_px) >= 2
        if has_line:
            p1, p2 = line_px[0], line_px[1]
            cv2.line(frame, p1, p2, (250, 204, 21), 3, cv2.LINE_AA)
            cv2.circle(frame, p1, 5, (250, 204, 21), -1)
            cv2.circle(frame, p2, 5, (250, 204, 21), -1)
            cv2.putText(
                frame,
                "GARIS HITUNG",
                (p1[0] + 6, max(24, p1[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (250, 204, 21),
                2,
                cv2.LINE_AA,
            )

        for trk in tracks:
            draw_label_box(frame, trk.box, f"ID#{trk.track_id} ({trk.conf * 100:.0f}%)", (56, 189, 248))
            cx, cy = int(trk.center[0]), int(trk.center[1])
            cv2.circle(frame, (cx, cy), 4, (250, 204, 21), -1)

            if has_line and trk.hits >= 2:
                curr_side = line_side(trk.center, line_px[0], line_px[1])
                prev_side = self._prev_side.get(trk.track_id)
                if prev_side is not None and prev_side != 0 and curr_side != 0:
                    if prev_side < 0 and curr_side > 0 and trk.track_id not in self._counted_in:
                        self._counted_in.add(trk.track_id)
                    elif prev_side > 0 and curr_side < 0 and trk.track_id not in self._counted_out:
                        self._counted_out.add(trk.track_id)
                if curr_side != 0:
                    self._prev_side[trk.track_id] = curr_side

        in_total = len(self._counted_in)
        out_total = len(self._counted_out)
        cross_total = in_total + out_total
        active_now = len(tracks)

        # Draw compact counter banner on bottom-left
        banner = f"Area: {active_now} | Masuk: {in_total} | Keluar: {out_total} | Total Lintasan: {cross_total}"
        cv2.rectangle(frame, (10, h - 42), (min(w - 10, 560), h - 10), (15, 23, 42), -1)
        cv2.putText(
            frame, banner, (18, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (250, 204, 21), 2, cv2.LINE_AA
        )

        summary = f"Orang di area: {active_now} (Masuk: {in_total}, Keluar: {out_total})" if active_now or cross_total else ""
        return TaskResult(
            counts={"person": active_now},
            metrics={
                "orang_area": active_now,
                "masuk": in_total,
                "keluar": out_total,
                "total_lintasan": cross_total,
            },
            summary=summary,
        )

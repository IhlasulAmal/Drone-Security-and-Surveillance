from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from app.config import PARKING_CAR_CLASSES, SURVEILLANCE_CLASSES
from app.tasks.base import (
    BaseTask,
    TaskResult,
    ZoneState,
    denormalize_points,
    draw_label_box,
    draw_polygon_zone,
    point_in_polygon,
)
from app.tracker import MultiObjectTracker


@dataclass
class _ParkingRecord:
    anchor_center: tuple[float, float]
    stationary_since: float


class IllegalParkingTask(BaseTask):
    """Task 3: Detect cars stopping inside a no-parking polygon beyond dwell threshold."""

    task_id = "illegal_parking"
    name = "Parkir Liar (Mobil)"
    description = "Mendeteksi mobil berhenti di zona terlarang melebihi batas waktu."
    uses_zone = "polygon"

    def __init__(self, move_tolerance_ratio: float = 0.018) -> None:
        self._tracker = MultiObjectTracker(iou_threshold=0.25, max_lost_frames=22)
        self._records: dict[int, _ParkingRecord] = {}
        self._move_tolerance_ratio = move_tolerance_ratio

    def reset_tracker(self) -> None:
        self._tracker.reset()
        self._records.clear()

    def reset_counters(self) -> None:
        self._tracker.reset()
        self._records.clear()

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
        now = time.monotonic()
        move_tol_px = max(8.0, min(w, h) * self._move_tolerance_ratio)

        raw_dets = model_pool.predict("general", frame, conf=conf, imgsz=imgsz)
        vehicle_dets = [d for d in raw_dets if d[1] in PARKING_CAR_CLASSES]
        tracks = self._tracker.update(vehicle_dets)

        poly_px = denormalize_points(zones.parking_polygon, w, h)
        in_zone_count = 0
        violations = 0
        counts: dict[str, int] = {}
        active_ids: set[int] = set()

        for trk in tracks:
            active_ids.add(trk.track_id)
            counts[trk.cls_name] = counts.get(trk.cls_name, 0) + 1
            meta = SURVEILLANCE_CLASSES.get(trk.cls_name)
            cls_label = str(meta["label_id"]) if meta else trk.cls_name

            x1, y1, x2, y2 = trk.box
            # Ground-contact anchor near bottom center of vehicle bounding box
            ground_pt = ((x1 + x2) * 0.5, y2 - 0.12 * (y2 - y1))
            inside = point_in_polygon(ground_pt, poly_px)

            if inside:
                in_zone_count += 1
                rec = self._records.get(trk.track_id)
                if rec is None:
                    rec = _ParkingRecord(anchor_center=ground_pt, stationary_since=now)
                    self._records[trk.track_id] = rec
                else:
                    dist = math.hypot(
                        ground_pt[0] - rec.anchor_center[0],
                        ground_pt[1] - rec.anchor_center[1],
                    )
                    if dist > move_tol_px:
                        # Vehicle is still moving through the zone; reset stationary timer
                        rec.anchor_center = ground_pt
                        rec.stationary_since = now

                dwell = now - rec.stationary_since
                if dwell >= zones.dwell_seconds:
                    violations += 1
                    draw_label_box(
                        frame,
                        trk.box,
                        f"PARKIR LIAR #{trk.track_id} ({dwell:.0f}s)",
                        (68, 68, 239),
                        thickness=3,
                    )
                else:
                    draw_label_box(
                        frame,
                        trk.box,
                        f"{cls_label} #{trk.track_id} ({dwell:.0f}/{zones.dwell_seconds:.0f}s)",
                        (24, 180, 245),
                    )
            else:
                self._records.pop(trk.track_id, None)
                draw_label_box(frame, trk.box, f"{cls_label} #{trk.track_id}", (74, 222, 128))

        # Prune stale records for vanished tracks
        for tid in list(self._records):
            if tid not in active_ids:
                del self._records[tid]

        zone_color = (68, 68, 239) if violations > 0 else (24, 180, 245)
        zone_title = (
            f"ZONA LARANGAN PARKIR - {violations} PELANGGARAN!"
            if violations > 0
            else f"ZONA LARANGAN PARKIR (Batas {zones.dwell_seconds:.0f}s)"
        )
        draw_polygon_zone(frame, poly_px, zone_color, zone_title)

        alert_msg = f"Pelanggaran Parkir Liar: {violations} kendaraan" if violations > 0 else ""
        summary = (
            f"PARKIR LIAR: {violations} kendaraan"
            if violations > 0
            else (f"Kendaraan di area: {sum(counts.values())} (di zona: {in_zone_count})" if counts else "")
        )
        return TaskResult(
            counts=counts,
            metrics={
                "kendaraan_total": sum(counts.values()),
                "di_zona": in_zone_count,
                "pelanggaran": violations,
                "batas_detik": zones.dwell_seconds,
            },
            alert_active=violations > 0,
            alert_message=alert_msg,
            summary=summary,
        )

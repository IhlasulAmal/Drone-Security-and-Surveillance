from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class TrackedObject:
    """Tracked detection with persistent ID and smoothed center point."""

    track_id: int
    box: tuple[int, int, int, int]
    cls_name: str
    conf: float
    center: tuple[float, float]
    hits: int = 1
    age_lost: int = 0


class MultiObjectTracker:
    """Lightweight pure-NumPy IoU + proximity tracker isolated per task.

    Keeps tracker state decoupled from shared YOLO models and avoids external
    C-extension requirements (such as `lap`) for reliable offline operation.
    """

    def __init__(
        self,
        *,
        iou_threshold: float = 0.25,
        max_lost_frames: int = 18,
        center_dist_weight: float = 0.15,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_lost_frames = max_lost_frames
        self.center_dist_weight = center_dist_weight
        self._next_id = 1
        self._tracks: dict[int, TrackedObject] = {}

    def reset(self) -> None:
        """Reset all tracks (e.g., when switching video source or resetting counts)."""
        self._tracks.clear()
        self._next_id = 1

    @staticmethod
    def _center_of(box: tuple[int, int, int, int]) -> tuple[float, float]:
        x1, y1, x2, y2 = box
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @staticmethod
    def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
        ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
        bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

        ix1 = np.maximum(ax1, bx1)
        iy1 = np.maximum(ay1, by1)
        ix2 = np.minimum(ax2, bx2)
        iy2 = np.minimum(ay2, by2)

        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        area_a = np.maximum(0.0, (ax2 - ax1) * (ay2 - ay1))
        area_b = np.maximum(0.0, (bx2 - bx1) * (by2 - by1))
        return inter / (area_a + area_b - inter + 1e-6)

    def update(
        self,
        detections: list[tuple[tuple[int, int, int, int], str, float]],
    ) -> list[TrackedObject]:
        """Match current frame detections [(box, cls_name, conf), ...] to active tracks."""
        if not detections:
            for tid in list(self._tracks):
                self._tracks[tid].age_lost += 1
                if self._tracks[tid].age_lost > self.max_lost_frames:
                    del self._tracks[tid]
            return []

        if not self._tracks:
            active: list[TrackedObject] = []
            for box, cls_name, conf in detections:
                tid = self._next_id
                self._next_id += 1
                trk = TrackedObject(
                    track_id=tid,
                    box=box,
                    cls_name=cls_name,
                    conf=conf,
                    center=self._center_of(box),
                )
                self._tracks[tid] = trk
                active.append(trk)
            return active

        track_ids = list(self._tracks.keys())
        track_boxes = np.array([self._tracks[tid].box for tid in track_ids], dtype=np.float32)
        det_boxes = np.array([d[0] for d in detections], dtype=np.float32)

        iou_mat = self._iou_matrix(track_boxes, det_boxes)
        track_centers = np.array([self._tracks[tid].center for tid in track_ids], dtype=np.float32)
        det_centers = np.array([self._center_of(d[0]) for d in detections], dtype=np.float32)

        diag = np.maximum(
            1.0,
            np.hypot(track_boxes[:, 2] - track_boxes[:, 0], track_boxes[:, 3] - track_boxes[:, 1])[:, None],
        )
        dist = np.hypot(
            track_centers[:, 0:1] - det_centers[:, 0],
            track_centers[:, 1:2] - det_centers[:, 1],
        )
        proximity = np.maximum(0.0, 1.0 - (dist / (diag * 1.8)))
        score_mat = iou_mat + self.center_dist_weight * proximity

        pairs: list[tuple[float, int, int]] = []
        for ti in range(len(track_ids)):
            for di in range(len(detections)):
                if iou_mat[ti, di] >= self.iou_threshold or proximity[ti, di] >= 0.72:
                    pairs.append((float(score_mat[ti, di]), ti, di))
        pairs.sort(key=lambda item: item[0], reverse=True)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        active_results: list[TrackedObject] = []

        for _score, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            tid = track_ids[ti]
            box, cls_name, conf = detections[di]
            trk = self._tracks[tid]
            cx, cy = self._center_of(box)
            trk.center = (0.65 * cx + 0.35 * trk.center[0], 0.65 * cy + 0.35 * trk.center[1])
            trk.box = box
            trk.cls_name = cls_name
            trk.conf = conf
            trk.hits += 1
            trk.age_lost = 0
            matched_tracks.add(ti)
            matched_dets.add(di)
            active_results.append(trk)

        for ti, tid in enumerate(track_ids):
            if ti not in matched_tracks:
                self._tracks[tid].age_lost += 1
                if self._tracks[tid].age_lost > self.max_lost_frames:
                    del self._tracks[tid]

        for di, (box, cls_name, conf) in enumerate(detections):
            if di not in matched_dets:
                tid = self._next_id
                self._next_id += 1
                trk = TrackedObject(
                    track_id=tid,
                    box=box,
                    cls_name=cls_name,
                    conf=conf,
                    center=self._center_of(box),
                )
                self._tracks[tid] = trk
                active_results.append(trk)

        return active_results

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class ZoneState:
    """Normalized (0.0 .. 1.0) spatial zones shared across Laptop and Mobile UI."""

    counting_line: list[list[float]]
    parking_polygon: list[list[float]]
    dwell_seconds: float = 15.0


@dataclass
class TaskResult:
    """Standardized output produced by every surveillance task."""

    counts: dict[str, int] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    alert_active: bool = False
    alert_message: str = ""
    summary: str = ""


class BaseTask(ABC):
    """Contract that all modular surveillance tasks must implement."""

    task_id: str = ""
    name: str = ""
    description: str = ""
    uses_zone: str = "none"  # "none" | "line" | "polygon"

    @abstractmethod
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
        """Analyze and annotate a single BGR frame."""

    def reset_tracker(self) -> None:
        """Reset transient tracking state (e.g., on video source change)."""

    def reset_counters(self) -> None:
        """Reset user-facing counters/timers when operator clicks Reset."""


def denormalize_points(
    points: list[list[float]], width: int, height: int
) -> list[tuple[int, int]]:
    """Convert normalized [[x, y], ...] coordinates to pixel tuples."""
    result: list[tuple[int, int]] = []
    for pt in points:
        if len(pt) < 2:
            continue
        px = int(max(0.0, min(1.0, float(pt[0]))) * (width - 1))
        py = int(max(0.0, min(1.0, float(pt[1]))) * (height - 1))
        result.append((px, py))
    return result


def point_in_polygon(point: tuple[float, float], polygon_px: list[tuple[int, int]]) -> bool:
    """Return True if pixel point lies inside or on the boundary of polygon_px."""
    if len(polygon_px) < 3:
        return False
    contour = np.array(polygon_px, dtype=np.int32).reshape((-1, 1, 2))
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0


def line_side(
    point: tuple[float, float], p1: tuple[int, int], p2: tuple[int, int]
) -> float:
    """Signed cross product indicating which side of directed segment p1->p2 the point is on."""
    return (p2[0] - p1[0]) * (point[1] - p1[1]) - (p2[1] - p1[1]) * (point[0] - p1[0])


def draw_label_box(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
    *,
    thickness: int = 2,
) -> None:
    """Draw a clean bounding box with high-contrast label badge."""
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    y_label = max(y1 - 6, th + 8)
    cv2.rectangle(frame, (x1, y_label - th - 6), (x1 + tw + 10, y_label + 2), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 5, y_label - 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (15, 23, 42),
        2,
        cv2.LINE_AA,
    )


def draw_polygon_zone(
    frame: np.ndarray,
    polygon_px: list[tuple[int, int]],
    color: tuple[int, int, int],
    label: str,
    *,
    fill_alpha: float = 0.16,
) -> None:
    """Draw translucent polygon overlay for no-parking / restricted zones."""
    if len(polygon_px) < 3:
        return
    pts = np.array(polygon_px, dtype=np.int32).reshape((-1, 1, 2))
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, fill_alpha, frame, 1.0 - fill_alpha, 0, frame)
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
    lx, ly = polygon_px[0]
    cv2.putText(
        frame,
        label,
        (lx + 6, max(24, ly - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )

"""End-to-end verification suite for DJI Air 3S AI Surveillance V1."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["YOLO_CONFIG_DIR"] = str(PROJECT_ROOT / ".ultralytics")
os.environ["TORCH_HOME"] = str(PROJECT_ROOT / ".cache" / "torch")

from fastapi.testclient import TestClient  # noqa: E402

from app.config import DEFAULT_COUNTING_LINE, DEFAULT_PARKING_POLYGON  # noqa: E402
from app.main import app  # noqa: E402
from app.tasks import TaskRegistry  # noqa: E402
from app.tasks.base import ZoneState  # noqa: E402
from app.tasks.fire_alert import FireAlertTask  # noqa: E402


class _MockModelPool:
    """Deterministic mock ModelPool for testing task logic without live camera."""

    def __init__(self, *, has_fire: bool = False) -> None:
        self._has_fire = has_fire
        self.next_dets: list[tuple[tuple[int, int, int, int], str, float]] = []

    def has_model(self, slot: str) -> bool:
        if slot == "general":
            return True
        if slot == "fire":
            return self._has_fire
        return False

    def predict(self, slot: str, frame: np.ndarray, *, conf: float, imgsz: int = 640):
        return list(self.next_dets)


def test_task_registry_and_counting() -> None:
    registry = TaskRegistry()
    tasks = [t["id"] for t in registry.list_metadata()]
    assert tasks == ["people_detect", "people_count", "illegal_parking", "fire_alert", "general"]

    pool = _MockModelPool()
    zones = ZoneState(
        counting_line=[[0.1, 0.5], [0.9, 0.5]],
        parking_polygon=DEFAULT_PARKING_POLYGON,
        dwell_seconds=0.3,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Person moves smoothly across the line (y=240) at realistic per-frame steps
    count_task = registry.get("people_count")
    for y in range(160, 321, 20):
        pool.next_dets = [((280, y - 30, 340, y + 30), "person", 0.91)]
        res = count_task.process(frame.copy(), pool, conf=0.35, target_classes=set(), zones=zones)

    assert res.metrics["total_lintasan"] == 1, f"Expected 1 crossing, got {res.metrics}"
    print("[PASS] PeopleCounting line-crossing logic")


def test_illegal_parking_dwell_time() -> None:
    registry = TaskRegistry()
    pool = _MockModelPool()
    zones = ZoneState(
        counting_line=DEFAULT_COUNTING_LINE,
        parking_polygon=[[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
        dwell_seconds=0.25,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    parking_task = registry.get("illegal_parking")

    # Non-car vehicles (motorcycle, truck) inside zone must NOT trigger car-only parking alert
    pool.next_dets = [
        ((240, 200, 310, 280), "motorcycle", 0.90),
        ((320, 210, 420, 330), "truck", 0.87),
    ]
    res_non_car_1 = parking_task.process(frame.copy(), pool, conf=0.35, target_classes=set(), zones=zones)
    time.sleep(0.32)
    res_non_car_2 = parking_task.process(frame.copy(), pool, conf=0.35, target_classes=set(), zones=zones)
    assert not res_non_car_1.alert_active and not res_non_car_2.alert_active, "Non-car should not trigger alert"
    assert res_non_car_2.metrics["pelanggaran"] == 0, f"Expected 0 violations for non-cars, got {res_non_car_2.metrics}"

    # Car inside zone at initial timestamp -> not violating yet
    pool.next_dets = [((250, 200, 390, 320), "car", 0.88)]
    res1 = parking_task.process(frame.copy(), pool, conf=0.35, target_classes=set(), zones=zones)
    assert not res1.alert_active, "Car should not violate immediately"

    time.sleep(0.32)
    res2 = parking_task.process(frame.copy(), pool, conf=0.35, target_classes=set(), zones=zones)
    assert res2.alert_active and res2.metrics["pelanggaran"] == 1, f"Expected violation, got {res2.metrics}"
    print("[PASS] IllegalParking car-only + dwell-time violation logic")


def test_general_classes_cat_motorcycle_bicycle() -> None:
    registry = TaskRegistry()
    pool = _MockModelPool()
    zones = ZoneState(DEFAULT_COUNTING_LINE, DEFAULT_PARKING_POLYGON)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    general_task = registry.get("general")

    pool.next_dets = [
        ((50, 50, 120, 140), "cat", 0.85),
        ((160, 80, 260, 200), "motorcycle", 0.91),
        ((300, 100, 380, 210), "bicycle", 0.89),
        ((400, 120, 500, 240), "truck", 0.82),
    ]
    res = general_task.process(
        frame.copy(),
        pool,
        conf=0.35,
        target_classes={"cat", "motorcycle", "bicycle"},
        zones=zones,
        imgsz=960,
    )
    assert res.metrics["total_objek"] == 3, f"Expected 3 filtered objects, got {res.metrics}"
    assert res.counts["cat"] == 1 and res.counts["motorcycle"] == 1 and res.counts["bicycle"] == 1
    assert "truck" not in res.counts
    print("[PASS] GeneralSurveillance cat, motorcycle, and bicycle class filtering")


def test_fire_confirmation() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Standby when fire model missing
    pool_no_fire = _MockModelPool(has_fire=False)
    fire_task = FireAlertTask(confirm_frames=3)
    res_idle = fire_task.process(frame.copy(), pool_no_fire, conf=0.35, target_classes=set(), zones=ZoneState(DEFAULT_COUNTING_LINE, DEFAULT_PARKING_POLYGON))
    assert not res_idle.alert_active and res_idle.metrics["model_ready"] is False

    # Active confirmation after 3 consecutive frames
    pool_fire = _MockModelPool(has_fire=True)
    pool_fire.next_dets = [((180, 140, 300, 280), "fire", 0.87)]
    zones = ZoneState(DEFAULT_COUNTING_LINE, DEFAULT_PARKING_POLYGON)
    r1 = fire_task.process(frame.copy(), pool_fire, conf=0.35, target_classes=set(), zones=zones)
    r2 = fire_task.process(frame.copy(), pool_fire, conf=0.35, target_classes=set(), zones=zones)
    r3 = fire_task.process(frame.copy(), pool_fire, conf=0.35, target_classes=set(), zones=zones)
    assert not r1.alert_active and not r2.alert_active and r3.alert_active
    print("[PASS] FireAlert standby + 3-frame confirmation")


def test_fastapi_endpoints() -> None:
    # Patch heavy background loops so FastAPI API tests run cleanly & deterministically
    with patch("app.engine.SurveillanceEngine.start"), patch("app.engine.SurveillanceEngine.stop"):
        with TestClient(app) as client:
            r = client.get("/health")
            assert r.status_code == 200 and r.json()["status"] == "ok"

            r_home = client.get("/")
            assert r_home.status_code == 200 and "AIR3S-STUDIO" in r_home.text
            assert "4. Virtual Tour 3D" in r_home.text

            r_tour = client.get("/virtual-tour/")
            assert r_tour.status_code in (200, 404)  # 200 when viewer dir exists locally

            r_stop = client.post("/api/stream/stop")
            assert r_stop.status_code == 200 and r_stop.json()["running"] is False

            r_start = client.post("/api/stream/start")
            assert r_start.status_code == 200 and r_start.json()["running"] is True

            r_qr = client.get("/api/qr")
            assert r_qr.status_code == 200 and "<svg" in r_qr.text

            r_task = client.post("/api/task", json={"task": "illegal_parking"})
            assert r_task.status_code == 200 and r_task.json()["active_task"] == "illegal_parking"

            r_tasks = client.post("/api/tasks", json={"tasks": ["people_count", "illegal_parking"]})
            assert r_tasks.status_code == 200 and r_tasks.json()["active_tasks"] == ["people_count", "illegal_parking"]

            r_none = client.post("/api/task", json={"task": "none"})
            assert r_none.status_code == 200
            assert r_none.json()["active_tasks"] == [] and r_none.json()["active_task"] == "none"

            r_bad_task = client.post("/api/task", json={"task": "invalid_task"})
            assert r_bad_task.status_code == 400

            r_zones = client.post(
                "/api/zones",
                json={"dwell_seconds": 20.0, "counting_line": [[0.1, 0.4], [0.9, 0.4]]},
            )
            assert r_zones.status_code == 200 and r_zones.json()["zones"]["dwell_seconds"] == 20.0

            r_cfg = client.post(
                "/api/config",
                json={
                    "conf_threshold": 0.45,
                    "ai_enabled": True,
                    "imgsz": 960,
                    "device": "cpu",
                    "source_mode": "hdmi",
                    "camera_index": 1,
                },
            )
            assert r_cfg.status_code == 200
            cfg_json = r_cfg.json()
            assert cfg_json["conf_threshold"] == 0.45
            assert cfg_json["imgsz"] == 960
            assert cfg_json["device_mode"] == "cpu"
            assert cfg_json["source_mode"] == "hdmi"
            assert cfg_json["camera_index"] == 1

            with patch("app.engine.ModelPool.set_general_model", return_value="yolo11s.pt") as mock_mdl:
                r_mdl = client.post("/api/config", json={"general_model": "yolo11s.pt"})
                assert r_mdl.status_code == 200
                mock_mdl.assert_called_once_with("yolo11s.pt")

            r_bad_mdl = client.post("/api/config", json={"general_model": "yolo99z.pt"})
            assert r_bad_mdl.status_code == 400

            with patch("app.engine.scan_camera_indices", return_value=[{"index": 0, "label": "Kamera #0", "resolution": "1920x1080"}]):
                r_cams = client.get("/api/cameras")
                assert r_cams.status_code == 200 and len(r_cams.json()["cameras"]) == 1

            # Verify standby MJPEG frame streams cleanly
            with client.stream("GET", "/video_feed") as stream_resp:
                assert stream_resp.status_code == 200
                chunk = next(stream_resp.iter_bytes())
                assert b"--frame" in chunk

    print("[PASS] FastAPI endpoints, task switching, zone update, QR SVG, and MJPEG stream")


if __name__ == "__main__":
    test_task_registry_and_counting()
    test_illegal_parking_dwell_time()
    test_general_classes_cat_motorcycle_bicycle()
    test_fire_confirmation()
    test_fastapi_endpoints()
    print("\nALL V1 VERIFICATION CHECKS PASSED!")

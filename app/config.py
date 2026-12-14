from __future__ import annotations

import os
import socket
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

CACHE_DIR = BASE_DIR / ".cache"
MODELS_DIR = BASE_DIR / "models"
SNAPSHOTS_DIR = BASE_DIR / "snapshots"
SAMPLES_DIR = BASE_DIR / "samples"
EXPERIMENTS_DIR = BASE_DIR / "experiments"
DOCS_DIR = BASE_DIR / "docs"
ULTRALYTICS_CFG_DIR = BASE_DIR / ".ultralytics"
VIRTUAL_TOUR_DIR = Path(
    os.getenv("VIRTUAL_TOUR_DIR", str(BASE_DIR / "app" / "static" / "virtual_tour"))
)

for _directory in (
    CACHE_DIR,
    MODELS_DIR,
    SNAPSHOTS_DIR,
    SAMPLES_DIR,
    EXPERIMENTS_DIR,
    DOCS_DIR,
    ULTRALYTICS_CFG_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

# Runtime settings (overridable via .env)
DEFAULT_STREAM_URL = os.getenv("STREAM_URL", "rtsp://127.0.0.1:8554/live/drone")
DEFAULT_MODEL_NAME = os.getenv("MODEL_NAME", "yolo11n.pt")
GENERAL_MODEL_OPTIONS: tuple[str, ...] = ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt")
DEFAULT_FIRE_MODEL_NAME = os.getenv("FIRE_MODEL_NAME", "fire_best.pt")
DEFAULT_CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.35"))
DEFAULT_DEVICE = os.getenv("DEVICE", "auto")
DEFAULT_HALF_MODE = os.getenv("HALF", "auto").strip().lower()
DEFAULT_IMGSZ = int(os.getenv("IMGSZ", "640"))
DEFAULT_TASK_ID = os.getenv("DEFAULT_TASK", "people_detect")
DEFAULT_DWELL_SECONDS = float(os.getenv("PARKING_DWELL_SECONDS", "15.0"))
DEFAULT_FIRE_CONFIRM_FRAMES = int(os.getenv("FIRE_CONFIRM_FRAMES", "5"))
DEFAULT_OUTPUT_MAX_WIDTH = int(os.getenv("OUTPUT_MAX_WIDTH", "1280"))
DEFAULT_JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "75"))
PUBLIC_HOST = os.getenv("PUBLIC_HOST", "").strip()

_raw_classes = os.getenv(
    "TARGET_CLASSES", "person,car,motorcycle,bicycle,cat,truck,bus"
).strip()
DEFAULT_TARGET_CLASSES = (
    [c.strip().lower() for c in _raw_classes.split(",") if c.strip()]
    if _raw_classes
    else ["person", "car", "motorcycle", "bicycle", "cat", "truck", "bus"]
)

SURVEILLANCE_CLASSES: dict[str, dict[str, object]] = {
    "person": {"label_id": "Orang", "color": (56, 189, 248)},
    "car": {"label_id": "Mobil", "color": (74, 222, 128)},
    "motorcycle": {"label_id": "Motor", "color": (250, 204, 21)},
    "bicycle": {"label_id": "Sepeda", "color": (45, 212, 191)},
    "cat": {"label_id": "Kucing", "color": (244, 114, 182)},
    "truck": {"label_id": "Truk", "color": (251, 146, 60)},
    "bus": {"label_id": "Bus", "color": (192, 132, 252)},
    "boat": {"label_id": "Perahu", "color": (96, 165, 250)},
    "backpack": {"label_id": "Tas", "color": (248, 113, 113)},
}

# Illegal parking strictly targets cars ("mobil saja") per user requirement
PARKING_CAR_CLASSES: frozenset[str] = frozenset({"car"})
VEHICLE_CLASSES: frozenset[str] = frozenset({"car", "motorcycle", "bicycle", "truck", "bus"})
PERSON_CLASSES: frozenset[str] = frozenset({"person", "pedestrian", "people"})
FIRE_CLASSES: frozenset[str] = frozenset({"fire", "flame", "smoke"})

DEFAULT_COUNTING_LINE: list[list[float]] = [[0.15, 0.55], [0.85, 0.55]]
DEFAULT_PARKING_POLYGON: list[list[float]] = [
    [0.25, 0.35],
    [0.75, 0.35],
    [0.80, 0.80],
    [0.20, 0.80],
]


def detect_lan_ip() -> str:
    """Detect primary LAN IPv4 address for DJI Fly RTMP & mobile dashboard access."""
    if PUBLIC_HOST:
        return PUBLIC_HOST
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"

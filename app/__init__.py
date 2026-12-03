"""DJI Air 3S AI Surveillance System (V1)."""

from __future__ import annotations

import os
from pathlib import Path

_BASE_DIR = Path(__file__).resolve().parent.parent
_ULTRALYTICS_DIR = _BASE_DIR / ".ultralytics"
_TORCH_CACHE_DIR = _BASE_DIR / ".cache" / "torch"

_ULTRALYTICS_DIR.mkdir(parents=True, exist_ok=True)
_TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Must be set before ultralytics or torch is imported anywhere in the process.
os.environ.setdefault("YOLO_CONFIG_DIR", str(_ULTRALYTICS_DIR))
os.environ.setdefault("TORCH_HOME", str(_TORCH_CACHE_DIR))

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO

from app.config import (
    DEFAULT_DEVICE,
    DEFAULT_FIRE_MODEL_NAME,
    DEFAULT_HALF_MODE,
    DEFAULT_MODEL_NAME,
    GENERAL_MODEL_OPTIONS,
    MODELS_DIR,
)

logger = logging.getLogger("drone-surveillance.models")


def resolve_device(requested: str) -> tuple[str, str]:
    """Return (device_id, human_readable_label)."""
    req = requested.strip().lower()
    if req in ("auto", "cuda", "gpu", "0") and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        return "0", f"CUDA ({gpu_name})"
    return "cpu", "CPU"


def resolve_half_precision(device_id: str, half_mode: str) -> bool:
    """Resolve FP16 safely; GTX 16xx GPUs can produce empty/NaN detections in FP16."""
    if device_id == "cpu":
        return False
    if half_mode == "true":
        return True
    if half_mode == "false":
        return False
    gpu_name = torch.cuda.get_device_name(0).upper()
    if "GTX 16" in gpu_name:
        logger.info("GTX 16xx detected (%s); defaulting HALF=False (FP32) for stability.", gpu_name)
        return False
    return True


class ModelPool:
    """Pre-loads and warms up YOLO models in memory for instant task & device switching."""

    def __init__(self) -> None:
        self.requested_device = DEFAULT_DEVICE.strip().lower()
        self.device_id, self.device_label = resolve_device(self.requested_device)
        self.use_half = resolve_half_precision(self.device_id, DEFAULT_HALF_MODE)
        self.general_model_name = DEFAULT_MODEL_NAME
        self.fire_model_name = DEFAULT_FIRE_MODEL_NAME

        self._lock = threading.Lock()
        self._models: dict[str, YOLO] = {}
        self._load_error: str | None = None
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def cuda_available(self) -> bool:
        return torch.cuda.is_available()

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def has_model(self, slot: str) -> bool:
        return slot in self._models

    def loaded_models_summary(self) -> dict[str, str]:
        summary: dict[str, str] = {}
        if "general" in self._models:
            summary["general"] = self.general_model_name
        if "fire" in self._models:
            summary["fire"] = self.fire_model_name
        return summary

    def set_device(self, requested: str) -> tuple[str, str]:
        """Switch inference device dynamically ('auto', 'cuda', or 'cpu')."""
        req = requested.strip().lower()
        new_id, new_label = resolve_device(req)
        new_half = resolve_half_precision(new_id, DEFAULT_HALF_MODE)
        with self._lock:
            self.requested_device = req
            self.device_id = new_id
            self.device_label = new_label
            self.use_half = new_half
        logger.info("Inference device switched to %s (half=%s).", new_label, new_half)
        return new_id, new_label

    def set_general_model(self, model_name: str) -> str:
        """Switch the general YOLO11 model ('yolo11n.pt', 'yolo11s.pt', 'yolo11m.pt')."""
        clean = model_name.strip().lower()
        aliases = {
            "11n": "yolo11n.pt",
            "n": "yolo11n.pt",
            "yolo11n": "yolo11n.pt",
            "11s": "yolo11s.pt",
            "s": "yolo11s.pt",
            "yolo11s": "yolo11s.pt",
            "11m": "yolo11m.pt",
            "m": "yolo11m.pt",
            "yolo11m": "yolo11m.pt",
        }
        normalized = aliases.get(clean, clean)
        if normalized not in GENERAL_MODEL_OPTIONS:
            raise ValueError(
                f"Model '{model_name}' tidak didukung. Pilihan: {', '.join(GENERAL_MODEL_OPTIONS)}"
            )

        with self._lock:
            if normalized == self.general_model_name and "general" in self._models:
                return self.general_model_name
            device_id = self.device_id
            use_half = self.use_half
            device_label = self.device_label

        preferred = self._resolve_preferred_path(normalized)
        target_path = preferred if preferred is not None else (MODELS_DIR / normalized)
        logger.info(
            "Switching general YOLO model to '%s' on %s (half=%s)...",
            target_path,
            device_label,
            use_half,
        )
        new_model = YOLO(str(target_path))
        dummy = np.zeros((384, 640, 3), dtype=np.uint8)
        new_model.predict(
            dummy,
            device=device_id,
            half=use_half,
            verbose=False,
        )

        with self._lock:
            self._models["general"] = new_model
            self.general_model_name = target_path.name if preferred else normalized
            self._load_error = None
            return self.general_model_name

    def _resolve_preferred_path(self, filename: str) -> Path | None:
        base = MODELS_DIR / filename
        stem = base.stem
        for ext in (".engine", ".onnx", ".pt"):
            candidate = MODELS_DIR / f"{stem}{ext}"
            if candidate.exists():
                return candidate
        return base if base.exists() else None

    def load_all(self) -> None:
        """Load general model (required) and optional fire model (if placed in models/)."""
        with self._lock:
            if self._ready:
                return
            try:
                general_path = self._resolve_preferred_path(self.general_model_name)
                target = str(general_path if general_path else self.general_model_name)
                logger.info(
                    "Loading general YOLO model '%s' on %s (half=%s)...",
                    target,
                    self.device_label,
                    self.use_half,
                )
                general_model = YOLO(target)

                dummy = np.zeros((384, 640, 3), dtype=np.uint8)
                general_model.predict(
                    dummy,
                    device=self.device_id,
                    half=self.use_half,
                    verbose=False,
                )
                self._models["general"] = general_model
                if general_path:
                    self.general_model_name = general_path.name

                fire_path = self._resolve_preferred_path(self.fire_model_name)
                if fire_path:
                    logger.info("Loading Fire & Smoke model '%s'...", fire_path)
                    fire_model = YOLO(str(fire_path))
                    fire_model.predict(
                        dummy,
                        device=self.device_id,
                        half=self.use_half,
                        verbose=False,
                    )
                    self._models["fire"] = fire_model
                    self.fire_model_name = fire_path.name
                else:
                    logger.info(
                        "Optional fire model '%s' not found in models/. Fire task stays in standby.",
                        self.fire_model_name,
                    )

                self._ready = True
                self._load_error = None
                logger.info("ModelPool ready on %s.", self.device_label)
            except Exception as exc:
                self._load_error = str(exc)
                logger.exception("Failed to initialize ModelPool: %s", exc)
                raise

    def predict(
        self,
        slot: str,
        frame: np.ndarray,
        *,
        conf: float,
        imgsz: int = 640,
    ) -> list[tuple[tuple[int, int, int, int], str, float]]:
        """Run thread-safe prediction on currently selected device and return boxes."""
        with self._lock:
            model = self._models.get(slot)
            device_id = self.device_id
            use_half = self.use_half

        if model is None:
            return []

        results = model.predict(
            frame,
            conf=conf,
            device=device_id,
            half=use_half,
            imgsz=imgsz,
            verbose=False,
        )
        detections: list[tuple[tuple[int, int, int, int], str, float]] = []
        if not results:
            return detections

        res = results[0]
        names: dict[int, Any] = res.names or {}
        for box in res.boxes:
            cls_idx = int(box.cls[0])
            cls_name = str(names.get(cls_idx, cls_idx)).lower()
            score = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append(((x1, y1, x2, y2), cls_name, score))
        return detections

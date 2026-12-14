from __future__ import annotations

import asyncio
import io
import logging
import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import SNAPSHOTS_DIR, VIRTUAL_TOUR_DIR
from app.engine import SurveillanceEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
engine = SurveillanceEngine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.start()
    yield
    engine.stop()


app = FastAPI(
    title="DJI Air 3S AI Surveillance System (V1)",
    version="1.1.0",
    lifespan=lifespan,
)

for _ext in (".ply", ".splat", ".ksplat", ".sog"):
    mimetypes.add_type("application/octet-stream", _ext)

if VIRTUAL_TOUR_DIR.is_dir():
    app.mount(
        "/virtual-tour",
        StaticFiles(directory=str(VIRTUAL_TOUR_DIR), html=True),
        name="virtual-tour",
    )


class TaskSwitchPayload(BaseModel):
    task: str


class MultiTaskPayload(BaseModel):
    tasks: list[str]


class ZonesPayload(BaseModel):
    counting_line: list[list[float]] | None = None
    parking_polygon: list[list[float]] | None = None
    dwell_seconds: float | None = Field(default=None, ge=2.0, le=300.0)


class ConfigUpdate(BaseModel):
    conf_threshold: float | None = Field(default=None, ge=0.05, le=0.95)
    imgsz: int | None = Field(default=None, ge=320, le=1280)
    device: str | None = None  # "auto" | "cuda" | "cpu"
    general_model: str | None = None  # "yolo11n.pt" | "yolo11s.pt" | "yolo11m.pt"
    target_classes: list[str] | None = None
    ai_enabled: bool | None = None
    auto_snapshot: bool | None = None
    source_mode: str | None = None  # "drone" | "webcam" | "hdmi" | "demo" | "custom"
    custom_url: str | None = None
    camera_index: int | None = Field(default=None, ge=0, le=16)


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "device": engine.models.device_label,
        "models": engine.models.loaded_models_summary(),
    }


@app.get("/api/status")
async def get_status() -> dict:
    return engine.get_status()


@app.post("/api/task")
async def switch_task(payload: TaskSwitchPayload) -> dict:
    try:
        return engine.switch_task(payload.task)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/tasks")
async def set_tasks(payload: MultiTaskPayload) -> dict:
    try:
        return engine.set_active_tasks(payload.tasks)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/zones")
async def update_zones(payload: ZonesPayload) -> dict:
    return engine.update_zones(
        counting_line=payload.counting_line,
        parking_polygon=payload.parking_polygon,
        dwell_seconds=payload.dwell_seconds,
    )


@app.post("/api/config")
async def update_config(payload: ConfigUpdate) -> dict:
    try:
        return engine.update_config(
            conf_threshold=payload.conf_threshold,
            imgsz=payload.imgsz,
            device=payload.device,
            general_model=payload.general_model,
            target_classes=payload.target_classes,
            ai_enabled=payload.ai_enabled,
            auto_snapshot=payload.auto_snapshot,
            source_mode=payload.source_mode,
            custom_url=payload.custom_url,
            camera_index=payload.camera_index,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/reset-counters")
async def reset_counters(task: str | None = None) -> dict:
    return engine.reset_counters(task)


@app.post("/api/stream/start")
async def start_stream() -> dict:
    return engine.start_stream()


@app.post("/api/stream/stop")
async def stop_stream() -> dict:
    return engine.stop_stream()


@app.get("/api/cameras")
async def list_cameras() -> dict[str, list[dict[str, object]]]:
    cameras = await asyncio.to_thread(engine.scan_cameras)
    return {"cameras": cameras}


@app.get("/api/demo-videos")
async def list_demo_videos() -> dict[str, list[str]]:
    return {"videos": engine.list_demo_videos()}


@app.post("/api/snapshot")
async def take_snapshot() -> dict[str, str]:
    filename = engine.take_snapshot()
    if not filename:
        raise HTTPException(status_code=409, detail="Belum ada frame aktif untuk disimpan.")
    return {"filename": filename, "url": f"/snapshots/{filename}"}


@app.get("/snapshots/{filename}")
async def get_snapshot(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = (SNAPSHOTS_DIR / safe_name).resolve()
    if not target.is_file() or target.parent != SNAPSHOTS_DIR.resolve():
        raise HTTPException(status_code=404, detail="Snapshot tidak ditemukan.")
    return FileResponse(target, media_type="image/jpeg")


@app.get("/api/qr")
async def get_qr_svg() -> Response:
    """Generate offline SVG QR code pointing to the LAN dashboard URL."""
    url = f"http://{engine.lan_ip}:8000"
    try:
        import segno  # type: ignore[import-not-found]

        buf = io.BytesIO()
        segno.make(url).save(buf, kind="svg", scale=4, border=2, dark="#e2e8f0", light="#0f172a")
        return Response(content=buf.getvalue(), media_type="image/svg+xml")
    except ImportError:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="180" height="60" viewBox="0 0 180 60">'
            '<rect width="180" height="60" rx="8" fill="#0f172a" stroke="#334155"/>'
            f'<text x="12" y="25" fill="#94a3b8" font-size="11" font-family="sans-serif">Buka di HP:</text>'
            f'<text x="12" y="45" fill="#38bdf8" font-size="12" font-family="monospace">{url}</text>'
            "</svg>"
        )
        return Response(content=svg, media_type="image/svg+xml")


@app.websocket("/ws/status")
async def ws_status(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(engine.get_status())
            await asyncio.sleep(0.35)
    except WebSocketDisconnect:
        return


async def _mjpeg_generator() -> AsyncGenerator[bytes, None]:
    last_seq = -1
    while True:
        jpeg, seq = await asyncio.to_thread(engine.wait_next_jpeg, last_seq, 0.5)
        if jpeg and seq != last_seq:
            last_seq = seq
            header = (
                f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
            ).encode("ascii")
            yield header + jpeg + b"\r\n"
        else:
            await asyncio.sleep(0.01)


@app.get("/video_feed")
async def video_feed() -> StreamingResponse:
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )

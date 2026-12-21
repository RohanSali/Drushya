"""Standalone Web Demo FastAPI server: MiDaS Real-Data Studio + HTTP/WS client to Drushya Core."""
import asyncio
import base64
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Set
import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import httpx
import numpy as np
from pydantic import BaseModel, Field
import websockets

from web_demo.config import (
    DRUSHYA_CORE_HTTP_URL,
    DRUSHYA_CORE_WS_URL,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    MAX_DEPTH,
)
from web_demo.depth.midas import MidasDepthEstimator, TracerPoint, colorize_depth_preview
from web_demo.depth.packet_encoder import (
    build_camera_metadata_dict,
    default_four_camera_presets,
    encode_rgbd_packet_v2,
)

logger = logging.getLogger(__name__)
_STATIC_DIR = Path(__file__).resolve().parent / "static"


class TemperatureRequest(BaseModel):
    temperature: int = Field(..., ge=0, le=100)


def _mode_label(temp: int) -> str:
    if temp <= 30:
        return "Simple"
    if temp >= 70:
        return "Complex"
    return "Balanced"


class WebDemoService:
    """Owns local MiDaS depth estimation, depth preview cache, and Core HTTP/WS relay."""

    def __init__(
        self,
        core_http_url: str = DRUSHYA_CORE_HTTP_URL,
        core_ws_url: str = DRUSHYA_CORE_WS_URL,
        allow_midas_download: bool = True,
        http_client_factory: Optional[Callable[[], httpx.AsyncClient]] = None,
    ) -> None:
        self.core_http_url = core_http_url.rstrip("/")
        self.core_ws_url = core_ws_url.rstrip("/")
        self.midas = MidasDepthEstimator(allow_download=allow_midas_download)
        self._client_factory = http_client_factory or (
            lambda: httpx.AsyncClient(base_url=self.core_http_url, timeout=30.0)
        )
        self.viewers: Set[WebSocket] = set()
        self._latest_core_payload: Optional[str] = None
        self._last_depth_previews: Dict[str, str] = {}
        self._last_depth_ms: float = 0.0
        self._relay_task: Optional[asyncio.Task] = None

    def make_client(self) -> httpx.AsyncClient:
        return self._client_factory()

    async def broadcast_to_viewers(self, text: str) -> None:
        self._latest_core_payload = text
        if not self.viewers:
            return
        dead: List[WebSocket] = []
        for ws in list(self.viewers):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.viewers.discard(ws)


def create_app(
    core_http_url: str = DRUSHYA_CORE_HTTP_URL,
    core_ws_url: str = DRUSHYA_CORE_WS_URL,
    allow_midas_download: bool = True,
    enable_core_ws_relay: bool = True,
    http_client_factory: Optional[Callable[[], httpx.AsyncClient]] = None,
) -> FastAPI:
    svc = WebDemoService(
        core_http_url=core_http_url,
        core_ws_url=core_ws_url,
        allow_midas_download=allow_midas_download,
        http_client_factory=http_client_factory,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async def _relay_core_stream():
            stream_url = f"{svc.core_ws_url}/v1/stream"
            while True:
                try:
                    async with websockets.connect(stream_url, max_size=None) as core_ws:
                        logger.info("Connected to Drushya Core stream at %s", stream_url)
                        async for message in core_ws:
                            if isinstance(message, str):
                                await svc.broadcast_to_viewers(message)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("Core stream relay waiting (%s)", exc)
                    await asyncio.sleep(1.5)

        if enable_core_ws_relay:
            svc._relay_task = asyncio.create_task(_relay_core_stream())
        try:
            yield
        finally:
            if svc._relay_task is not None:
                svc._relay_task.cancel()

    app = FastAPI(title="Drushya Web Demo & Real-Data Studio", lifespan=lifespan)
    app.state.service = svc

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(str(_STATIC_DIR / "index.html"))

    @app.get("/api/status")
    async def get_status():
        core_status: Dict[str, Any] = {
            "core_connected": False,
            "stats": {},
            "active_producer": {"connected": False, "cameras": []},
            "complexity_temperature": 50,
            "mode_label": _mode_label(50),
        }
        try:
            async with svc.make_client() as client:
                resp = await client.get("/v1/status")
                if resp.status_code == 200:
                    data = resp.json()
                    core_status.update(data)
                    core_status["core_connected"] = True
        except Exception as exc:
            logger.debug("Drushya Core unreachable at %s: %s", svc.core_http_url, exc)

        return {
            **core_status,
            "midas_backend": svc.midas.backend,
            "presets": {
                "inward_ring": default_four_camera_presets("inward_ring"),
                "room_corners": default_four_camera_presets("room_corners"),
            },
        }

    @app.post("/api/temperature")
    async def set_temperature(req: TemperatureRequest):
        try:
            async with svc.make_client() as client:
                resp = await client.post("/v1/config/temperature", json={"temperature": req.temperature})
                if resp.status_code != 200:
                    raise HTTPException(status_code=resp.status_code, detail=resp.text)
                return resp.json()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Drushya Core unavailable: {exc}") from exc

    @app.post("/api/reconstruct-images")
    async def reconstruct_images(
        images: List[UploadFile] = File(...),
        cameras: str = Form(...),
        temperature: int = Form(50),
    ):
        if len(images) != 4:
            raise HTTPException(status_code=400, detail=f"Expected exactly 4 images, got {len(images)}.")

        try:
            cam_configs = json.loads(cameras)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid cameras JSON: {exc}") from exc

        if not isinstance(cam_configs, list) or len(cam_configs) != 4:
            raise HTTPException(status_code=400, detail="cameras must be a JSON list of 4 camera configs.")

        t_depth0 = time.perf_counter()
        temp = int(max(0, min(100, round(temperature))))
        metadata_list: List[Dict[str, Any]] = []
        packet_files: List[tuple] = []
        depth_previews: Dict[str, str] = {}

        for idx, (up_file, cam_cfg) in enumerate(zip(images, cam_configs)):
            raw_bytes = await up_file.read()
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise HTTPException(status_code=400, detail=f"Image {idx} could not be decoded.")

            cam_id = int(cam_cfg.get("camera_id", idx))
            fov = float(cam_cfg.get("fov", 60.0))
            pos = [
                float(cam_cfg.get("x", 0.0)),
                float(cam_cfg.get("y", 1.6)),
                float(cam_cfg.get("z", 0.0)),
            ]
            yaw_deg = float(cam_cfg.get("yaw_deg", 0.0))
            pitch_deg = float(cam_cfg.get("pitch_deg", 0.0))

            tracers_raw = cam_cfg.get("tracers") or []
            tracers = [
                TracerPoint(
                    u=float(t.get("u", FRAME_WIDTH * 0.5)),
                    v=float(t.get("v", FRAME_HEIGHT * 0.5)),
                    distance_m=float(t.get("distance_m", 3.0)),
                )
                for t in tracers_raw
            ]

            bgr_std = cv2.resize(bgr, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
            depth_m = svc.midas.estimate_metric_depth(bgr_std, tracers, max_depth=MAX_DEPTH)
            preview_bytes = colorize_depth_preview(depth_m)
            depth_previews[str(cam_id)] = base64.b64encode(preview_bytes).decode("ascii")

            meta_dict = build_camera_metadata_dict(
                camera_id=cam_id,
                position=pos,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                fov=fov,
            )
            pkt_bytes = encode_rgbd_packet_v2(
                camera_id=cam_id,
                frame_id=1,
                sync_id=1,
                timestamp_ms=int(time.time() * 1000) & 0xFFFFFFFF,
                rgb_bgr=bgr_std,
                depth_meters=depth_m,
            )
            metadata_list.append(meta_dict)
            packet_files.append(("packets", (f"cam{cam_id}.drs2", pkt_bytes, "application/octet-stream")))

        depth_ms = (time.perf_counter() - t_depth0) * 1000.0
        svc._last_depth_previews = depth_previews
        svc._last_depth_ms = depth_ms

        try:
            async with svc.make_client() as client:
                resp = await client.post(
                    "/v1/reconstruct",
                    data={"metadata": json.dumps(metadata_list), "temperature": str(temp)},
                    files=packet_files,
                )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Drushya Core unavailable: {exc}") from exc

        if resp.status_code != 200:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise HTTPException(status_code=resp.status_code, detail=detail)

        core_res = resp.json()
        timings = dict(core_res.get("timings", {}))
        timings["depth_ms"] = round(depth_ms, 1)
        core_res["timings"] = timings
        core_res["depth_previews"] = depth_previews
        core_res["backend"] = svc.midas.backend
        return core_res

    @app.post("/api/reconstruct-cached")
    async def reconstruct_cached(req: TemperatureRequest):
        try:
            async with svc.make_client() as client:
                resp = await client.post("/v1/reconstruct/cached", json={"temperature": req.temperature})
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Drushya Core unavailable: {exc}") from exc

        if resp.status_code != 200:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise HTTPException(status_code=resp.status_code, detail=detail)

        core_res = resp.json()
        timings = dict(core_res.get("timings", {}))
        timings["depth_ms"] = round(svc._last_depth_ms, 1)
        core_res["timings"] = timings
        core_res["depth_previews"] = svc._last_depth_previews
        core_res["backend"] = svc.midas.backend
        return core_res

    @app.websocket("/ws/viewer")
    async def viewer_socket(websocket: WebSocket):
        await websocket.accept()
        svc.viewers.add(websocket)
        try:
            if svc._latest_core_payload is not None:
                await websocket.send_text(svc._latest_core_payload)
            else:
                try:
                    async with svc.make_client() as client:
                        r = await client.get("/v1/scene")
                        if r.status_code == 200:
                            await websocket.send_text(r.text)
                except Exception:
                    pass

            while True:
                msg = await websocket.receive_text()
                try:
                    data = json.loads(msg)
                    if isinstance(data, dict) and "temperature" in data:
                        async with svc.make_client() as client:
                            await client.post(
                                "/v1/config/temperature",
                                json={"temperature": int(data["temperature"])},
                            )
                except Exception:
                    pass
        except WebSocketDisconnect:
            pass
        finally:
            svc.viewers.discard(websocket)

    return app


app = create_app()

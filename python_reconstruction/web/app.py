"""FastAPI web server hosting Live Monitor, Real-Data MiDaS Studio, and WebSocket bridges."""
import asyncio
import base64
from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set
import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field

from app.runtime import DrushyaRuntime, PipelineOutput
from config.settings import FRAME_HEIGHT, FRAME_WIDTH, MAX_DEPTH, POINT_STRIDE, TARGET_CAMERA_IDS, WS_HOST, WS_PORT
from depth.midas import MidasDepthEstimator, TracerPoint, colorize_depth_preview
from depth.packet_encoder import build_camera_metadata_dict, default_four_camera_presets, encode_rgbd_packet_v2
from perception.config import PerceptionConfig, complexity_mode_label
from perception.pipeline import ScenePerceptionPipeline
from processing.fusion import fuse_frameset
from tracking.tracker import SceneTracker
from utils.logging import get_logger
from web.serializer import _encode_cloud, serialize_pipeline_output
from websocket import server as ws_server
from websocket.server import (
    get_active_client_info,
    handle_client,
    ingest_validated_metadata,
    ingest_validated_packet,
    is_producer_connected,
)

logger = get_logger(__name__)
_STATIC_DIR = Path(__file__).resolve().parent / "static"


class TemperatureRequest(BaseModel):
    temperature: int = Field(..., ge=0, le=100)


class CachedReconstructRequest(BaseModel):
    temperature: int = Field(..., ge=0, le=100)


class DrushyaWebService:
    """Holds shared runtime, MiDaS depth estimator, viewer sockets, and cached studio frames."""

    def __init__(self, allow_midas_download: bool = True) -> None:
        self.runtime = DrushyaRuntime()
        self.midas = MidasDepthEstimator(allow_download=allow_midas_download)
        self.viewers: Set[WebSocket] = set()
        self._studio_cache: Optional[Dict[str, Any]] = None
        self._ws_task: Optional[asyncio.Task] = None
        self._broadcast_task: Optional[asyncio.Task] = None

    def snapshot_live_frames(self) -> Dict[int, dict]:
        return {
            cid: ws_server.camera_frames[cid]
            for cid in TARGET_CAMERA_IDS
            if cid in ws_server.camera_frames
        }

    def build_live_payload(self, include_thumbnails: bool = True) -> Dict[str, Any]:
        out = self.runtime.output()
        return serialize_pipeline_output(
            output=out,
            live_frames=self.snapshot_live_frames(),
            stats=self.runtime.stats(),
            active_producer=get_active_client_info(),
            include_thumbnails=include_thumbnails,
        )

    async def broadcast_live(self) -> None:
        if not self.viewers:
            return
        payload = json.dumps(self.build_live_payload(include_thumbnails=True))
        dead: List[WebSocket] = []
        for ws in list(self.viewers):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.viewers.discard(ws)

    def reconstruct_from_studio_cache(self, temperature: int) -> Dict[str, Any]:
        if self._studio_cache is None:
            raise HTTPException(status_code=404, detail="No real-image studio session cached yet.")

        temp = int(max(0, min(100, round(temperature))))
        cfg = PerceptionConfig.from_temperature(temp)
        frames = self._studio_cache["frames"]
        metadata = self._studio_cache["metadata"]
        depth_previews = self._studio_cache["depth_previews"]
        depth_ms = self._studio_cache["depth_ms"]
        backend = self._studio_cache["backend"]

        t_f = time.perf_counter()
        fused = fuse_frameset(frames, metadata, stride=POINT_STRIDE, max_depth=MAX_DEPTH)
        fuse_ms = (time.perf_counter() - t_f) * 1000.0

        pipe = ScenePerceptionPipeline(cfg)
        res = pipe.process(fused, semantic=None)

        t_tr = time.perf_counter()
        tracker = SceneTracker(cfg)
        scene = tracker.update(res, confirm_immediately=True)
        track_ms = (time.perf_counter() - t_tr) * 1000.0

        timings = dict(res.timings)
        timings["depth_ms"] = round(depth_ms, 1)
        timings["fuse_ms"] = round(fuse_ms, 1)
        timings["track_ms"] = round(track_ms, 1)
        timings["total_ms"] = round(timings.get("total_ms", 0.0) + fuse_ms + track_ms, 1)

        return {
            "scene": scene.to_dict(),
            "cloud": _encode_cloud(fused.points, fused.colors, max_points=30_000),
            "depth_previews": depth_previews,
            "timings": timings,
            "debug_counts": res.debug_counts,
            "backend": backend,
            "temperature": temp,
            "mode_label": complexity_mode_label(temp),
        }


def create_app(allow_midas_download: bool = True, start_ws_ingest: bool = True) -> FastAPI:
    service = DrushyaWebService(allow_midas_download=allow_midas_download)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.runtime.start()
        if start_ws_ingest:
            service._ws_task = asyncio.create_task(
                ws_server.start_server(
                    on_frame=service.runtime.on_frame,
                    on_connect=service.runtime.on_connect,
                    host=WS_HOST,
                    port=WS_PORT,
                )
            )

        async def _viewer_loop():
            last_key = None
            while True:
                await asyncio.sleep(0.22)
                if not service.viewers:
                    continue
                out = service.runtime.output()
                cur_key = (
                    out.seq if out is not None else 0,
                    out.produced_at if out is not None else 0.0,
                    service.runtime.complexity_temperature,
                    is_producer_connected(),
                )
                if cur_key != last_key:
                    last_key = cur_key
                    await service.broadcast_live()

        service._broadcast_task = asyncio.create_task(_viewer_loop())
        try:
            yield
        finally:
            if service._broadcast_task is not None:
                service._broadcast_task.cancel()
            if service._ws_task is not None:
                service._ws_task.cancel()
            service.runtime.stop()

    app = FastAPI(title="Drushya 3D Scene Regeneration", lifespan=lifespan)
    app.state.service = service

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(str(_STATIC_DIR / "index.html"))

    @app.get("/api/status")
    async def get_status():
        return {
            "stats": service.runtime.stats(),
            "active_producer": get_active_client_info(),
            "complexity_temperature": service.runtime.complexity_temperature,
            "mode_label": complexity_mode_label(service.runtime.complexity_temperature),
            "midas_backend": service.midas.backend,
            "presets": {
                "inward_ring": default_four_camera_presets("inward_ring"),
                "room_corners": default_four_camera_presets("room_corners"),
            },
        }

    @app.post("/api/temperature")
    async def set_temperature(req: TemperatureRequest):
        temp = service.runtime.set_complexity_temperature(req.temperature, reset_tracker=True)
        await service.broadcast_live()
        return {
            "temperature": temp,
            "mode_label": complexity_mode_label(temp),
        }

    @app.post("/api/reconstruct-images")
    async def reconstruct_images(
        images: List[UploadFile] = File(...),
        cameras: str = Form(...),
        temperature: int = Form(50),
    ):
        if is_producer_connected():
            raise HTTPException(
                status_code=409,
                detail="An active live producer client is currently connected. Disconnect it before running Real-Data Studio.",
            )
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
        parsed_frames: Dict[int, dict] = {}
        parsed_meta: Dict[int, dict] = {}
        depth_previews: Dict[str, str] = {}

        # Temporarily isolate ingestion buffers from live WS state
        ws_server.camera_frames.clear()
        ws_server.camera_metadata.clear()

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
            depth_m = service.midas.estimate_metric_depth(bgr_std, tracers, max_depth=MAX_DEPTH)
            preview_bytes = colorize_depth_preview(depth_m)
            depth_previews[str(cam_id)] = base64.b64encode(preview_bytes).decode("ascii")

            # Encode strictly into Unity-compatible metadata JSON + DRS2 binary packet,
            # then feed through the exact same receiver validation + ingestion pipeline.
            meta_dict = build_camera_metadata_dict(
                camera_id=cam_id,
                position=pos,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                fov=fov,
            )
            meta_reg = ingest_validated_metadata(json.dumps(meta_dict))
            if meta_reg is None:
                raise HTTPException(status_code=400, detail=f"Camera {cam_id} metadata failed validation.")

            pkt = encode_rgbd_packet_v2(
                camera_id=cam_id,
                frame_id=1,
                sync_id=1,
                timestamp_ms=int(time.time() * 1000) & 0xFFFFFFFF,
                rgb_bgr=bgr_std,
                depth_meters=depth_m,
            )
            rec = ingest_validated_packet(pkt)
            if rec is None:
                raise HTTPException(status_code=500, detail=f"Camera {cam_id} packet failed validation.")

            parsed_meta[cam_id] = meta_reg
            parsed_frames[cam_id] = rec

        depth_ms = (time.perf_counter() - t_depth0) * 1000.0
        service._studio_cache = {
            "frames": parsed_frames,
            "metadata": parsed_meta,
            "depth_previews": depth_previews,
            "depth_ms": depth_ms,
            "backend": service.midas.backend,
        }
        return service.reconstruct_from_studio_cache(temp)

    @app.post("/api/reconstruct-cached")
    async def reconstruct_cached(req: CachedReconstructRequest):
        return service.reconstruct_from_studio_cache(req.temperature)

    @app.websocket("/ws/viewer")
    async def viewer_socket(websocket: WebSocket):
        await websocket.accept()
        service.viewers.add(websocket)
        try:
            await websocket.send_text(json.dumps(service.build_live_payload(include_thumbnails=True)))
            while True:
                # Keep socket alive; optionally accept temperature messages from viewer
                msg = await websocket.receive_text()
                try:
                    data = json.loads(msg)
                    if isinstance(data, dict) and "temperature" in data:
                        service.runtime.set_complexity_temperature(int(data["temperature"]), reset_tracker=True)
                except Exception:
                    pass
        except WebSocketDisconnect:
            pass
        finally:
            service.viewers.discard(websocket)

    @app.websocket("/ws/ingest")
    async def ingest_socket(websocket: WebSocket):
        """Alternative single-port WebSocket ingest endpoint using the same single-producer guard."""
        await websocket.accept()

        class _FastAPIWSAdapter:
            def __init__(self, ws: WebSocket) -> None:
                self._ws = ws
                self.remote_address = ws.client

            async def close(self, code: int = 1000, reason: str = "") -> None:
                await self._ws.close(code=code, reason=reason)

            def __aiter__(self):
                return self

            async def __anext__(self):
                try:
                    msg = await self._ws.receive()
                except WebSocketDisconnect:
                    raise StopAsyncIteration
                if msg["type"] == "websocket.disconnect":
                    raise StopAsyncIteration
                if msg.get("text") is not None:
                    return msg["text"]
                if msg.get("bytes") is not None:
                    return msg["bytes"]
                raise StopAsyncIteration

        await handle_client(
            _FastAPIWSAdapter(websocket),
            on_frame=service.runtime.on_frame,
            on_connect=service.runtime.on_connect,
        )

    return app


app = create_app()

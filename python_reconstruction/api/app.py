"""Headless Drushya Core FastAPI service: single-producer WS ingest + client-agnostic REST/WS consumer API."""
import asyncio
from contextlib import asynccontextmanager
import json
import time
from typing import Any, Dict, List, Optional, Set
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from api.serializer import _encode_cloud, serialize_pipeline_output
from app.runtime import DrushyaRuntime
from cameras.receiver import parse_metadata, parse_rgbd_packet
from config.settings import (
    MAX_DEPTH,
    POINT_STRIDE,
    STREAM_MAX_CLOUD_POINTS,
    STREAM_MAX_HZ,
    TARGET_CAMERA_IDS,
    WS_HOST,
    WS_PORT,
)
from perception.config import PerceptionConfig, complexity_mode_label
from perception.pipeline import ScenePerceptionPipeline
from processing.fusion import fuse_frameset
from processing.helpers import calculate_intrinsics
from tracking.tracker import SceneTracker
from utils.logging import get_logger
from websocket import server as ws_server
from websocket.server import get_active_client_info, handle_client, is_producer_connected

logger = get_logger(__name__)


class TemperatureRequest(BaseModel):
    temperature: int = Field(..., ge=0, le=100)


class DrushyaCoreService:
    """Owns the shared DrushyaRuntime, output stream subscribers, and single-shot cache."""

    def __init__(self) -> None:
        self.runtime = DrushyaRuntime()
        self.subscribers: Set[WebSocket] = set()
        self._single_shot_cache: Optional[Dict[str, Any]] = None
        self._ws_task: Optional[asyncio.Task] = None
        self._broadcast_task: Optional[asyncio.Task] = None

    def snapshot_live_frames(self) -> Dict[int, dict]:
        return {
            cid: ws_server.camera_frames[cid]
            for cid in TARGET_CAMERA_IDS
            if cid in ws_server.camera_frames
        }

    def build_live_payload(self, include_thumbnails: bool = True) -> Dict[str, Any]:
        return serialize_pipeline_output(
            output=self.runtime.output(),
            live_frames=self.snapshot_live_frames(),
            stats=self.runtime.stats(),
            active_producer=get_active_client_info(),
            max_cloud_pts=STREAM_MAX_CLOUD_POINTS,
            include_thumbnails=include_thumbnails,
        )

    async def broadcast_live(self) -> None:
        if not self.subscribers:
            return
        payload = json.dumps(self.build_live_payload(include_thumbnails=True))
        dead: List[WebSocket] = []
        for ws in list(self.subscribers):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.subscribers.discard(ws)

    def run_single_shot(
        self,
        frames: Dict[int, dict],
        metadata: Dict[int, dict],
        temperature: int,
    ) -> Dict[str, Any]:
        temp = int(max(0, min(100, round(temperature))))
        cfg = PerceptionConfig.from_temperature(temp)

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
        timings["fuse_ms"] = round(fuse_ms, 1)
        timings["track_ms"] = round(track_ms, 1)
        timings["total_ms"] = round(timings.get("total_ms", 0.0) + fuse_ms + track_ms, 1)

        return {
            "scene": scene.to_dict(),
            "cloud": _encode_cloud(fused.points, fused.colors, max_points=STREAM_MAX_CLOUD_POINTS),
            "timings": timings,
            "debug_counts": res.debug_counts,
            "temperature": temp,
            "mode_label": complexity_mode_label(temp),
        }


def create_app(start_ws_ingest: bool = True) -> FastAPI:
    core = DrushyaCoreService()
    stream_interval = 1.0 / max(float(STREAM_MAX_HZ), 0.5)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        core.runtime.start()
        if start_ws_ingest:
            core._ws_task = asyncio.create_task(
                ws_server.start_server(
                    on_frame=core.runtime.on_frame,
                    on_connect=core.runtime.on_connect,
                    host=WS_HOST,
                    port=WS_PORT,
                )
            )

        async def _stream_loop():
            last_key = None
            while True:
                await asyncio.sleep(stream_interval)
                if not core.subscribers:
                    continue
                out = core.runtime.output()
                cur_key = (
                    out.seq if out is not None else 0,
                    out.produced_at if out is not None else 0.0,
                    core.runtime.complexity_temperature,
                    is_producer_connected(),
                )
                if cur_key != last_key:
                    last_key = cur_key
                    await core.broadcast_live()

        core._broadcast_task = asyncio.create_task(_stream_loop())
        try:
            yield
        finally:
            if core._broadcast_task is not None:
                core._broadcast_task.cancel()
            if core._ws_task is not None:
                core._ws_task.cancel()
            core.runtime.stop()

    app = FastAPI(title="Drushya Core 3D Reconstruction Service", lifespan=lifespan)
    app.state.core = core

    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "drushya-core"}

    @app.get("/v1/status")
    async def v1_status():
        temp = core.runtime.complexity_temperature
        return {
            "stats": core.runtime.stats(),
            "active_producer": get_active_client_info(),
            "complexity_temperature": temp,
            "mode_label": complexity_mode_label(temp),
        }

    @app.post("/v1/config/temperature")
    async def v1_set_temperature(req: TemperatureRequest):
        temp = core.runtime.set_complexity_temperature(req.temperature, reset_tracker=True)
        await core.broadcast_live()
        return {
            "temperature": temp,
            "mode_label": complexity_mode_label(temp),
        }

    @app.get("/v1/scene")
    async def v1_scene():
        return core.build_live_payload(include_thumbnails=True)

    @app.post("/v1/reconstruct")
    async def v1_reconstruct(
        metadata: str = Form(...),
        packets: List[UploadFile] = File(...),
        temperature: int = Form(50),
    ):
        """
        Client-agnostic single-shot 3D reconstruction endpoint.
        Accepts a JSON list of `camera_metadata` dicts and matching `DRS2`/v1 binary packets.
        """
        if is_producer_connected():
            raise HTTPException(
                status_code=409,
                detail="An active live producer client is connected. Disconnect it before single-shot reconstruction.",
            )

        try:
            meta_list = json.loads(metadata)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid metadata JSON: {exc}") from exc

        if not isinstance(meta_list, list) or not (1 <= len(meta_list) <= 4):
            raise HTTPException(status_code=400, detail="metadata must be a JSON list of 1..4 camera_metadata objects.")
        if len(packets) != len(meta_list):
            raise HTTPException(
                status_code=400,
                detail=f"Packet count ({len(packets)}) must match metadata count ({len(meta_list)}).",
            )

        validated_meta: Dict[int, dict] = {}
        for idx, meta_obj in enumerate(meta_list):
            parsed_m = parse_metadata(json.dumps(meta_obj))
            if parsed_m is None:
                raise HTTPException(status_code=400, detail=f"Invalid camera_metadata at index {idx}.")
            parsed_m["intrinsics"] = calculate_intrinsics(
                parsed_m["width"], parsed_m["height"], parsed_m["fov"]
            )
            validated_meta[parsed_m["camera_id"]] = parsed_m

        validated_frames: Dict[int, dict] = {}
        for idx, up_pkt in enumerate(packets):
            pkt_bytes = await up_pkt.read()
            parsed_p = parse_rgbd_packet(pkt_bytes)
            if parsed_p is None:
                raise HTTPException(status_code=400, detail=f"Invalid RGB-D packet at index {idx}.")
            cam_id = parsed_p["camera_id"]
            if cam_id not in validated_meta:
                raise HTTPException(
                    status_code=400,
                    detail=f"Packet {idx} references camera_id={cam_id} missing from metadata.",
                )
            validated_frames[cam_id] = {
                "frame_id": parsed_p["frame_id"],
                "sync_id": parsed_p["sync_id"],
                "timestamp_ms": parsed_p["timestamp_ms"],
                "protocol": parsed_p["protocol"],
                "rgb": parsed_p["rgb"],
                "depth": parsed_p["depth"],
            }

        core._single_shot_cache = {
            "frames": validated_frames,
            "metadata": validated_meta,
        }
        return core.run_single_shot(validated_frames, validated_meta, temperature)

    @app.post("/v1/reconstruct/cached")
    async def v1_reconstruct_cached(req: TemperatureRequest):
        if core._single_shot_cache is None:
            raise HTTPException(status_code=404, detail="No single-shot frames cached yet.")
        return core.run_single_shot(
            core._single_shot_cache["frames"],
            core._single_shot_cache["metadata"],
            req.temperature,
        )

    @app.websocket("/v1/stream")
    async def v1_stream(websocket: WebSocket):
        """Read-only live 3D reconstruction stream for any consumer app (Web, Mobile, etc.)."""
        await websocket.accept()
        core.subscribers.add(websocket)
        try:
            await websocket.send_text(json.dumps(core.build_live_payload(include_thumbnails=True)))
            while True:
                msg = await websocket.receive_text()
                try:
                    data = json.loads(msg)
                    if isinstance(data, dict) and "temperature" in data:
                        core.runtime.set_complexity_temperature(int(data["temperature"]), reset_tracker=True)
                        await core.broadcast_live()
                except Exception:
                    pass
        except WebSocketDisconnect:
            pass
        finally:
            core.subscribers.discard(websocket)

    @app.websocket("/ws/ingest")
    async def ws_ingest(websocket: WebSocket):
        """Single-producer WebSocket ingest endpoint on the API port."""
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
            on_frame=core.runtime.on_frame,
            on_connect=core.runtime.on_connect,
        )

    return app


app = create_app()

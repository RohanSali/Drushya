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
from web_demo.depth.alignment import auto_align_camera_poses
from web_demo.depth.midas import (
    MidasDepthEstimator,
    TracerPoint,
    center_crop_and_resize,
    clean_depth_for_point_cloud,
    colorize_depth_preview,
)
from web_demo.depth.packet_encoder import (
    MOBILE_CAMERA_PROFILES,
    build_camera_metadata_dict,
    compute_mobile_camera_metrics,
    default_four_camera_presets,
    encode_rgbd_packet_v2,
    world_basis_from_yaw_pitch,
)

logger = logging.getLogger(__name__)
_WEB_DEMO_DIR = Path(__file__).resolve().parent
_STATIC_DIR = _WEB_DEMO_DIR / "static"
_DEFAULT_SAMPLES_DIR = _WEB_DEMO_DIR / "samples"
_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


class TemperatureRequest(BaseModel):
    temperature: int = Field(..., ge=0, le=100)


def _mode_label(temp: int) -> str:
    if temp <= 30:
        return "Simple"
    if temp >= 70:
        return "Complex"
    return "Balanced"


def _discover_sample_preset_dir(preset_dir: Path, preset_id: str) -> Optional[Dict[str, Any]]:
    """Inspect a single preset subdirectory for `cam0..cam3` and optional `preset.json`."""
    if not preset_dir.is_dir():
        return None

    preset_override: Dict[str, Any] = {}
    preset_file = preset_dir / "preset.json"
    if preset_file.is_file():
        try:
            loaded = json.loads(preset_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                preset_override = loaded
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", preset_file, exc)

    by_stem: Dict[str, Path] = {}
    for entry in sorted(preset_dir.iterdir()):
        if entry.is_file() and entry.suffix.lower() in _IMAGE_EXTS:
            by_stem[entry.stem.lower()] = entry

    per_cam_overrides = {}
    if isinstance(preset_override.get("cameras"), list):
        for c in preset_override["cameras"]:
            if isinstance(c, dict) and "camera_id" in c:
                per_cam_overrides[int(c["camera_id"])] = c

    cameras: List[Dict[str, Any]] = []
    for cam_id in range(4):
        match = by_stem.get(f"cam{cam_id}")
        if match is None:
            continue
        ov = per_cam_overrides.get(cam_id, {})
        entry_info: Dict[str, Any] = {
            "camera_id": cam_id,
            "filename": match.name,
            "url": f"/api/samples/{preset_id}/{match.name}",
        }
        if "tracers" in ov and isinstance(ov["tracers"], list):
            entry_info["tracers"] = ov["tracers"]
        elif "tracer" in ov and isinstance(ov["tracer"], dict):
            entry_info["tracers"] = [ov["tracer"]]
        for pose_key in ("x", "y", "z", "yaw_deg", "pitch_deg", "fov"):
            if pose_key in ov and isinstance(ov[pose_key], (int, float)):
                entry_info[pose_key] = float(ov[pose_key])
        cameras.append(entry_info)

    if len(cameras) != 4:
        return None

    display_name = str(preset_override.get("name") or preset_id)
    return {
        "id": preset_id,
        "name": display_name,
        "available": True,
        "count": 4,
        "cameras": cameras,
        "preset": preset_override,
    }


def _discover_sample_photos(samples_dir: Path) -> Dict[str, Any]:
    """Scan `samples_dir` for preset subdirectories (`samples/<preset_id>/cam0..cam3`)."""
    presets: List[Dict[str, Any]] = []
    if samples_dir.is_dir():
        for child in sorted(samples_dir.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            found = _discover_sample_preset_dir(child, child.name)
            if found is not None:
                presets.append(found)

    return {
        "available": len(presets) > 0,
        "count": len(presets),
        "presets": presets,
    }


class WebDemoService:
    """Owns local MiDaS depth estimation, depth preview cache, and Core HTTP/WS relay."""

    def __init__(
        self,
        core_http_url: str = DRUSHYA_CORE_HTTP_URL,
        core_ws_url: str = DRUSHYA_CORE_WS_URL,
        allow_midas_download: bool = True,
        http_client_factory: Optional[Callable[[], httpx.AsyncClient]] = None,
        samples_dir: Path = _DEFAULT_SAMPLES_DIR,
    ) -> None:
        self.core_http_url = core_http_url.rstrip("/")
        self.core_ws_url = core_ws_url.rstrip("/")
        self.samples_dir = Path(samples_dir)
        self.midas = MidasDepthEstimator(allow_download=allow_midas_download)
        self._client_factory = http_client_factory or (
            lambda: httpx.AsyncClient(base_url=self.core_http_url, timeout=30.0)
        )
        self.viewers: Set[WebSocket] = set()
        self._latest_core_payload: Optional[str] = None
        self._last_depth_previews: Dict[str, str] = {}
        self._last_depth_ms: float = 0.0
        self._last_camera_poses: List[Dict[str, Any]] = []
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
    samples_dir: Optional[Path] = None,
) -> FastAPI:
    svc = WebDemoService(
        core_http_url=core_http_url,
        core_ws_url=core_ws_url,
        allow_midas_download=allow_midas_download,
        http_client_factory=http_client_factory,
        samples_dir=samples_dir if samples_dir is not None else _DEFAULT_SAMPLES_DIR,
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
    async def landing():
        landing_file = _STATIC_DIR / "landing.html"
        if landing_file.is_file():
            return FileResponse(str(landing_file))
        return FileResponse(str(_STATIC_DIR / "index.html"))

    @app.get("/app")
    @app.get("/demo")
    async def demo_app():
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

        mobile_profiles = {}
        for key, prof in MOBILE_CAMERA_PROFILES.items():
            metrics = compute_mobile_camera_metrics(
                focal_equiv_35mm=prof["focal_equiv_35mm"],
                width=FRAME_WIDTH,
                height=FRAME_HEIGHT,
            )
            mobile_profiles[key] = {**prof, **metrics}

        default_ring = default_four_camera_presets(
            preset="inward_ring",
            radius=3.0,
            height=1.5,
            target_y=0.5,
            focal_equiv_35mm=26.0,
        )

        return {
            **core_status,
            "midas_backend": svc.midas.backend,
            "units": "meters",
            "default_rig": {
                "preset": "inward_ring",
                "radius_m": 3.0,
                "height_m": 1.5,
                "target": [0.0, 0.5, 0.0],
                "mobile_profile": "mobile_1x_standard",
                "max_depth_m": 10.0,
            },
            "mobile_profiles": mobile_profiles,
            "presets": {
                "inward_ring": default_ring,
            },
            "samples": _discover_sample_photos(svc.samples_dir),
        }

    @app.get("/api/samples")
    async def get_samples():
        return _discover_sample_photos(svc.samples_dir)

    @app.get("/api/samples/{preset_id}/{filename}")
    async def get_sample_file(preset_id: str, filename: str):
        # Strictly prevent path traversal and only serve supported image files
        for part in (preset_id, filename):
            if "/" in part or "\\" in part or ".." in part:
                raise HTTPException(status_code=400, detail="Invalid sample path.")
        samples_root = svc.samples_dir.resolve()
        target = (samples_root / preset_id / filename).resolve()
        if (
            target.parent.parent != samples_root
            or target.suffix.lower() not in _IMAGE_EXTS
            or not target.is_file()
        ):
            raise HTTPException(status_code=404, detail="Sample photo not found.")
        return FileResponse(str(target))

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
        max_depth: float = Form(10.0),
        auto_align: bool = Form(True),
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
        eff_max_depth = float(np.clip(max_depth, 1.0, MAX_DEPTH))
        metadata_list: List[Dict[str, Any]] = []
        camera_poses: List[Dict[str, Any]] = []
        packet_files: List[tuple] = []
        depth_previews: Dict[str, str] = {}

        default_vfov = compute_mobile_camera_metrics(26.0)["vfov_deg"]
        bgr_list: List[np.ndarray] = []
        raw_depths: List[np.ndarray] = []
        clean_depths: List[np.ndarray] = []
        init_poses: List[Dict[str, Any]] = []
        tracers_per_cam: List[List[TracerPoint]] = []

        for idx, (up_file, cam_cfg) in enumerate(zip(images, cam_configs)):
            raw_bytes = await up_file.read()
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise HTTPException(status_code=400, detail=f"Image {idx} could not be decoded.")

            cam_id = int(cam_cfg.get("camera_id", idx))
            fov = float(cam_cfg.get("fov", default_vfov))
            init_poses.append(
                {
                    "camera_id": cam_id,
                    "x": float(cam_cfg.get("x", 0.0)),
                    "y": float(cam_cfg.get("y", 1.5)),
                    "z": float(cam_cfg.get("z", 0.0)),
                    "yaw_deg": float(cam_cfg.get("yaw_deg", 0.0)),
                    "pitch_deg": float(cam_cfg.get("pitch_deg", 0.0)),
                    "roll_deg": float(cam_cfg.get("roll_deg", 0.0)),
                    "fov": fov,
                }
            )

            tracers_raw = cam_cfg.get("tracers") or []
            tracers = [
                TracerPoint(
                    u=float(t.get("u", FRAME_WIDTH * 0.5)),
                    v=float(t.get("v", FRAME_HEIGHT * 0.5)),
                    distance_m=float(t.get("distance_m", 3.0)),
                )
                for t in tracers_raw
            ]
            tracers_per_cam.append(tracers)

            bgr_std = center_crop_and_resize(bgr, FRAME_WIDTH, FRAME_HEIGHT)
            bgr_list.append(bgr_std)

            # Calibrate full metric depth (keep unclipped up to MAX_DEPTH for floor-plane alignment)
            depth_full = svc.midas.estimate_metric_depth(bgr_std, tracers, max_depth=MAX_DEPTH)
            raw_depths.append(depth_full)

            is_neural = svc.midas.backend != "heuristic_fallback"
            edge_thresh = 0.08 if svc.midas.outputs_metric_depth else 0.16
            depth_m = clean_depth_for_point_cloud(
                depth_full,
                max_depth=eff_max_depth,
                min_depth=0.25 if is_neural else 0.15,
                remove_flying_edges=is_neural,
                edge_rel_threshold=edge_thresh,
            )
            clean_depths.append(depth_m)

            preview_bytes = colorize_depth_preview(depth_m, max_vis_depth=eff_max_depth)
            depth_previews[str(cam_id)] = base64.b64encode(preview_bytes).decode("ascii")

        # Refine handheld camera pitch/roll/height and tracer XZ alignment when enabled
        if auto_align and svc.midas.outputs_metric_depth:
            final_poses = auto_align_camera_poses(raw_depths, init_poses, tracers_per_cam)
        else:
            final_poses = init_poses

        for bgr_std, depth_m, pose in zip(bgr_list, clean_depths, final_poses):
            cam_id = int(pose["camera_id"])
            pos = [float(pose["x"]), float(pose["y"]), float(pose["z"])]
            yaw_deg = float(pose["yaw_deg"])
            pitch_deg = float(pose["pitch_deg"])
            roll_deg = float(pose.get("roll_deg", 0.0))
            fov = float(pose["fov"])

            meta_dict = build_camera_metadata_dict(
                camera_id=cam_id,
                position=pos,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                fov=fov,
                roll_deg=roll_deg,
            )
            right_rh, up_rh, fwd_rh = world_basis_from_yaw_pitch(yaw_deg, pitch_deg, roll_deg)
            optics = compute_mobile_camera_metrics(width=FRAME_WIDTH, height=FRAME_HEIGHT, vfov_deg=fov)
            camera_poses.append(
                {
                    "camera_id": cam_id,
                    "position": pos,
                    "right": [round(float(v), 5) for v in right_rh],
                    "up": [round(float(v), 5) for v in up_rh],
                    "forward": [round(float(v), 5) for v in fwd_rh],
                    "yaw_deg": yaw_deg,
                    "pitch_deg": pitch_deg,
                    "roll_deg": roll_deg,
                    **optics,
                }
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
        svc._last_camera_poses = camera_poses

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
        core_res["camera_poses"] = camera_poses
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
        core_res["camera_poses"] = svc._last_camera_poses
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

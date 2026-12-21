"""Compact JSON + base64 serialization of PipelineOutput for the web 3D viewer."""
import base64
from typing import Any, Dict, Optional
import cv2
import numpy as np

from app.runtime import PipelineOutput


def _encode_cloud(
    points: Optional[np.ndarray],
    colors: Optional[np.ndarray],
    max_points: int = 25_000,
) -> Dict[str, Any]:
    if points is None or len(points) == 0:
        return {"count": 0, "total_count": 0, "positions_b64": "", "colors_b64": ""}

    total = len(points)
    if total > max_points:
        # Uniform random sampling eliminates row-major scanline moire stripes
        rng = np.random.default_rng(0)
        idx = rng.choice(total, size=max_points, replace=False)
        pts = points[idx]
        cols = colors[idx] if colors is not None else None
    else:
        pts = points
        cols = colors

    pts_f32 = np.ascontiguousarray(pts, dtype=np.float32)
    if cols is not None and len(cols) == len(pts_f32):
        cols_u8 = np.ascontiguousarray(np.clip(cols * 255.0, 0.0, 255.0), dtype=np.uint8)
    else:
        cols_u8 = np.full((len(pts_f32), 3), 180, dtype=np.uint8)

    return {
        "count": int(len(pts_f32)),
        "total_count": int(total),
        "positions_b64": base64.b64encode(pts_f32.tobytes()).decode("ascii"),
        "colors_b64": base64.b64encode(cols_u8.tobytes()).decode("ascii"),
    }


def _encode_camera_thumbnails(live_frames: Dict[int, dict]) -> Dict[str, str]:
    thumbs: Dict[str, str] = {}
    for cam_id in sorted(live_frames.keys()):
        rec = live_frames[cam_id]
        rgb = rec.get("rgb")
        if rgb is None:
            continue
        small = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
        if ok:
            thumbs[str(cam_id)] = base64.b64encode(enc.tobytes()).decode("ascii")
    return thumbs


def serialize_pipeline_output(
    output: Optional[PipelineOutput],
    live_frames: Optional[Dict[int, dict]] = None,
    stats: Optional[Dict[str, Any]] = None,
    active_producer: Optional[Dict[str, Any]] = None,
    max_cloud_pts: int = 25_000,
    include_thumbnails: bool = True,
) -> Dict[str, Any]:
    """Serialize live PipelineOutput + camera thumbnails into a WebSocket/REST-ready payload."""
    fused = output.fused if output is not None else None
    scene = output.scene if output is not None else None

    cloud = _encode_cloud(
        fused.points if fused is not None else None,
        fused.colors if fused is not None else None,
        max_points=max_cloud_pts,
    )
    thumbs = _encode_camera_thumbnails(live_frames or {}) if include_thumbnails else {}

    return {
        "type": "scene_update",
        "seq": output.seq if output is not None else 0,
        "sync_id": output.sync_id if output is not None else 0,
        "complete": bool(output.complete) if output is not None else False,
        "skew_ms": round(output.skew_ms, 1) if (output is not None and output.skew_ms is not None) else None,
        "timings": dict(output.timings) if output is not None else {},
        "error": output.error if output is not None else None,
        "scene": scene.to_dict() if scene is not None else None,
        "cloud": cloud,
        "cameras": thumbs,
        "stats": dict(stats or {}),
        "active_producer": dict(active_producer or {}),
    }

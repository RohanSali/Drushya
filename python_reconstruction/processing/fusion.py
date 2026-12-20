"""Multi-camera point cloud fusion with per-point camera and pixel provenance."""
from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np

from processing.pipeline import reconstruct_single_camera


@dataclass
class FusedCloud:
    points: np.ndarray              # float32 (N, 3)
    colors: Optional[np.ndarray]    # float32 (N, 3) or None
    camera_ids: np.ndarray          # uint8 (N,)
    pixels: np.ndarray              # int32 (N, 2) (u, v)
    per_camera: Dict[int, dict]


def fuse_frameset(
    frames: Dict[int, dict],
    metadata: Dict[int, dict],
    stride: int = 2,
    max_depth: float = 50.0,
) -> FusedCloud:
    """Reconstruct and concatenate available camera frames with pixel provenance."""
    point_arrays = []
    color_arrays = []
    cam_id_arrays = []
    pixel_arrays = []
    per_camera: Dict[int, dict] = {}

    for camera_id in sorted(frames.keys()):
        if camera_id not in metadata:
            continue

        frame = frames[camera_id]
        result = reconstruct_single_camera(
            frame,
            metadata[camera_id],
            stride=stride,
            max_depth=max_depth,
            return_pixels=True,
        )

        pts = result["world_points"]
        cols = result["colors"]
        pix = result["pixels"]
        n = len(pts)

        per_camera[camera_id] = {
            "frame_id": frame.get("frame_id"),
            "point_count": n,
        }

        if n == 0:
            continue

        point_arrays.append(pts.astype(np.float32, copy=False))
        cam_id_arrays.append(np.full(n, camera_id, dtype=np.uint8))
        pixel_arrays.append(pix.astype(np.int32, copy=False))
        if cols is not None:
            color_arrays.append(cols.astype(np.float32, copy=False))

    if not point_arrays:
        return FusedCloud(
            points=np.empty((0, 3), dtype=np.float32),
            colors=None,
            camera_ids=np.empty((0,), dtype=np.uint8),
            pixels=np.empty((0, 2), dtype=np.int32),
            per_camera=per_camera,
        )

    fused_points = np.concatenate(point_arrays, axis=0)
    fused_colors = (
        np.concatenate(color_arrays, axis=0)
        if len(color_arrays) == len(point_arrays)
        else None
    )
    fused_cam_ids = np.concatenate(cam_id_arrays, axis=0)
    fused_pixels = np.concatenate(pixel_arrays, axis=0)

    return FusedCloud(
        points=fused_points,
        colors=fused_colors,
        camera_ids=fused_cam_ids,
        pixels=fused_pixels,
        per_camera=per_camera,
    )

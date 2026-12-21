"""Unity-compatible camera_metadata JSON and DRS2 binary RGB-D packet encoder."""
import math
import struct
from typing import Dict, List, Sequence, Tuple
import cv2
import numpy as np

from web_demo.config import FRAME_HEIGHT, FRAME_WIDTH, JPEG_QUALITY

_MAGIC_V2 = b"DRS2"


def _unity_basis_from_yaw_pitch(
    yaw_deg: float,
    pitch_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build orthonormal (right, up, forward) vectors in Unity's left-handed world space
    (+X right, +Y up, +Z forward).
    - yaw_deg = 0 looks toward +Z (North), 90 toward +X (East), 180 toward -Z (South), 270 toward -X (West).
    - positive pitch_deg tilts camera downward (-Y).
    """
    yaw = math.radians(float(yaw_deg))
    pitch = math.radians(float(np.clip(pitch_deg, -85.0, 85.0)))
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    forward = np.array([sy * cp, -sp, cy * cp], dtype=np.float64)
    forward /= max(float(np.linalg.norm(forward)), 1e-9)

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(world_up, forward)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= float(np.linalg.norm(right))

    up = np.cross(forward, right)
    up /= max(float(np.linalg.norm(up)), 1e-9)
    return right, up, forward


def _vec3_dict(vec: Sequence[float]) -> Dict[str, float]:
    return {"x": float(vec[0]), "y": float(vec[1]), "z": float(vec[2])}


def build_camera_metadata_dict(
    camera_id: int,
    position: Sequence[float],
    yaw_deg: float,
    pitch_deg: float = 0.0,
    fov: float = 60.0,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
) -> Dict[str, object]:
    """Build a camera_metadata JSON-serializable dict matching Unity's CameraStreamer format."""
    right, up, forward = _unity_basis_from_yaw_pitch(yaw_deg, pitch_deg)
    return {
        "type": "camera_metadata",
        "camera_id": int(camera_id),
        "width": int(width),
        "height": int(height),
        "fov": float(fov),
        "position": _vec3_dict(position),
        "right": _vec3_dict(right),
        "up": _vec3_dict(up),
        "forward": _vec3_dict(forward),
    }


def default_four_camera_presets(
    preset: str = "inward_ring",
    radius: float = 3.5,
    height: float = 1.6,
    fov: float = 60.0,
) -> List[Dict[str, float]]:
    """
    Return 4 default camera pose configs (position + yaw_deg + pitch_deg + fov)
    for real-world multi-view 4-image reconstruction.
    """
    r = float(max(0.5, radius))
    h = float(max(0.2, height))
    f = float(np.clip(fov, 20.0, 120.0))

    if preset == "room_corners":
        c = r / math.sqrt(2.0)
        pitch = math.degrees(math.atan2(max(h - 0.8, 0.0), r))
        # 4 corners looking inward toward origin (0, 0.8, 0)
        return [
            {"camera_id": 0, "name": "Corner NW", "x": -c, "y": h, "z": c, "yaw_deg": 135.0, "pitch_deg": pitch, "fov": f},
            {"camera_id": 1, "name": "Corner NE", "x": c, "y": h, "z": c, "yaw_deg": -135.0, "pitch_deg": pitch, "fov": f},
            {"camera_id": 2, "name": "Corner SE", "x": c, "y": h, "z": -c, "yaw_deg": -45.0, "pitch_deg": pitch, "fov": f},
            {"camera_id": 3, "name": "Corner SW", "x": -c, "y": h, "z": -c, "yaw_deg": 45.0, "pitch_deg": pitch, "fov": f},
        ]

    # Default "inward_ring": 4 cardinal cameras facing the scene center
    pitch = math.degrees(math.atan2(max(h - 0.8, 0.0), r)) * 0.5
    return [
        {"camera_id": 0, "name": "Camera 0 (South->North)", "x": 0.0, "y": h, "z": -r, "yaw_deg": 0.0, "pitch_deg": pitch, "fov": f},
        {"camera_id": 1, "name": "Camera 1 (West->East)", "x": -r, "y": h, "z": 0.0, "yaw_deg": 90.0, "pitch_deg": pitch, "fov": f},
        {"camera_id": 2, "name": "Camera 2 (North->South)", "x": 0.0, "y": h, "z": r, "yaw_deg": 180.0, "pitch_deg": pitch, "fov": f},
        {"camera_id": 3, "name": "Camera 3 (East->West)", "x": r, "y": h, "z": 0.0, "yaw_deg": 270.0, "pitch_deg": pitch, "fov": f},
    ]


def encode_rgbd_packet_v2(
    camera_id: int,
    frame_id: int,
    sync_id: int,
    timestamp_ms: int,
    rgb_bgr: np.ndarray,
    depth_meters: np.ndarray,
    jpeg_quality: int = JPEG_QUALITY,
) -> bytes:
    """
    Encode an RGB (BGR uint8) image and metric depth map (float32 meters) into
    the exact 28-byte 'DRS2' binary RGB-D packet format produced by Unity's CameraStreamer:
      - RGB resized to (FRAME_WIDTH, FRAME_HEIGHT) JPEG
      - Depth resized to (FRAME_HEIGHT, FRAME_WIDTH), vertically flipped (bottom-to-top
        like Unity Texture2D.GetPixels()), quantized to little-endian uint16 millimeters.
    """
    if rgb_bgr is None or rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
        raise ValueError("rgb_bgr must have shape (H, W, 3)")
    if depth_meters is None or depth_meters.ndim != 2:
        raise ValueError("depth_meters must be a 2D array (H, W)")

    if rgb_bgr.shape[1] != FRAME_WIDTH or rgb_bgr.shape[0] != FRAME_HEIGHT:
        rgb_resized = cv2.resize(rgb_bgr, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
    else:
        rgb_resized = rgb_bgr

    if depth_meters.shape[1] != FRAME_WIDTH or depth_meters.shape[0] != FRAME_HEIGHT:
        depth_resized = cv2.resize(
            depth_meters.astype(np.float32, copy=False),
            (FRAME_WIDTH, FRAME_HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        )
    else:
        depth_resized = depth_meters.astype(np.float32, copy=False)

    ok, enc = cv2.imencode(
        ".jpg",
        np.ascontiguousarray(rgb_resized, dtype=np.uint8),
        [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(jpeg_quality, 10, 100))],
    )
    if not ok:
        raise RuntimeError("Failed to JPEG-encode RGB frame")
    jpeg_bytes = enc.tobytes()

    # Unity orders pixels bottom-to-top; flip vertically so parse_rgbd_packet recovers top-to-bottom.
    depth_mm = np.clip(np.round(depth_resized * 1000.0), 0.0, 65535.0).astype("<u2")
    depth_unity = np.ascontiguousarray(np.flipud(depth_mm))
    depth_bytes = depth_unity.tobytes()

    header = struct.pack(
        ">4s6I",
        _MAGIC_V2,
        int(camera_id),
        int(frame_id),
        int(sync_id),
        int(timestamp_ms),
        len(jpeg_bytes),
        len(depth_bytes),
    )
    return header + jpeg_bytes + depth_bytes

"""Unity-compatible camera_metadata JSON, mobile optics calculator, and DRS2 RGB-D packet encoder."""
import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from web_demo.config import FRAME_HEIGHT, FRAME_WIDTH, JPEG_QUALITY

_MAGIC_V2 = b"DRS2"
_FULL_FRAME_DIAG_MM = math.hypot(36.0, 24.0)  # 43.2666 mm (35mm full-frame sensor diagonal)

# Generic smartphone camera lens profiles (35mm-equivalent focal length on native 4:3 sensor)
MOBILE_CAMERA_PROFILES: Dict[str, Dict[str, Any]] = {
    "mobile_1x_standard": {
        "id": "mobile_1x_standard",
        "label": "Smartphone 1x Main (26mm equiv)",
        "focal_equiv_35mm": 26.0,
        "sensor_aspect": "4:3",
    },
    "mobile_1x_wide": {
        "id": "mobile_1x_wide",
        "label": "Smartphone 1x Wide (24mm equiv)",
        "focal_equiv_35mm": 24.0,
        "sensor_aspect": "4:3",
    },
    "mobile_ultrawide": {
        "id": "mobile_ultrawide",
        "label": "Smartphone 0.5x Ultra-Wide (13mm equiv)",
        "focal_equiv_35mm": 13.0,
        "sensor_aspect": "4:3",
    },
    "mobile_tele_2x": {
        "id": "mobile_tele_2x",
        "label": "Smartphone 2x Telephoto (52mm equiv)",
        "focal_equiv_35mm": 52.0,
        "sensor_aspect": "4:3",
    },
}


def compute_mobile_camera_metrics(
    focal_equiv_35mm: float = 26.0,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
    vfov_deg: Optional[float] = None,
) -> Dict[str, float]:
    """
    Compute camera optical metrics (vFOV, hFOV, dFOV, fx, fy, cx, cy, 35mm-equiv focal length)
    for a generic mobile camera sensor at resolution `(width, height)`.
    """
    w = float(max(int(width), 1))
    h = float(max(int(height), 1))
    diag_px = math.hypot(w, h)

    if vfov_deg is None:
        f_eq = float(np.clip(focal_equiv_35mm, 8.0, 200.0))
        tan_half_d = (_FULL_FRAME_DIAG_MM * 0.5) / f_eq
        tan_half_v = tan_half_d * (h / diag_px)
        tan_half_h = tan_half_d * (w / diag_px)
        vfov = 2.0 * math.degrees(math.atan(tan_half_v))
        hfov = 2.0 * math.degrees(math.atan(tan_half_h))
        dfov = 2.0 * math.degrees(math.atan(tan_half_d))
    else:
        vfov = float(np.clip(vfov_deg, 15.0, 140.0))
        tan_half_v = math.tan(math.radians(vfov) * 0.5)
        tan_half_h = tan_half_v * (w / h)
        tan_half_d = math.hypot(tan_half_h, tan_half_v)
        hfov = 2.0 * math.degrees(math.atan(tan_half_h))
        dfov = 2.0 * math.degrees(math.atan(tan_half_d))
        f_eq = (_FULL_FRAME_DIAG_MM * 0.5) / max(tan_half_d, 1e-6)

    fy = (h * 0.5) / max(math.tan(math.radians(vfov) * 0.5), 1e-6)
    fx = fy  # Square pixels
    return {
        "width": int(w),
        "height": int(h),
        "focal_equiv_35mm": round(f_eq, 1),
        "vfov_deg": round(vfov, 2),
        "hfov_deg": round(hfov, 2),
        "dfov_deg": round(dfov, 2),
        "fx": round(fx, 2),
        "fy": round(fy, 2),
        "cx": round(w * 0.5, 2),
        "cy": round(h * 0.5, 2),
    }


def compute_look_at_angles(
    position: Sequence[float],
    target: Sequence[float] = (0.0, 0.5, 0.0),
) -> Dict[str, float]:
    """
    Compute yaw_deg, pitch_deg, and metric distances for a camera at `position`
    aimed at `target` in Right-Handed world space (meters; +X East/Right, +Y Up, +Z Front/South).
    - yaw_deg = 0 looks toward -Z (North), 90 toward +X (East), 180 toward +Z (South), 270 toward -X (West).
    - positive pitch_deg tilts camera downward (-Y).
    """
    dx = float(target[0]) - float(position[0])
    dy = float(target[1]) - float(position[1])
    dz = float(target[2]) - float(position[2])
    horiz = math.hypot(dx, dz)
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    yaw_deg = math.degrees(math.atan2(dx, -dz)) % 360.0 if horiz > 1e-9 else 0.0
    pitch_deg = math.degrees(math.atan2(-dy, max(horiz, 1e-9)))
    return {
        "yaw_deg": round(yaw_deg, 2),
        "pitch_deg": round(pitch_deg, 2),
        "distance_m": round(dist, 3),
        "horizontal_dist_m": round(horiz, 3),
    }


def world_basis_from_yaw_pitch(
    yaw_deg: float,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build orthonormal (right, up, forward) vectors in Right-Handed world space
    (+X East/Right, +Y Up, +Z Front/South — matching Three.js & Open3D).
    - yaw_deg = 0 looks toward -Z (North), 90 toward +X (East), 180 toward +Z (South), 270 toward -X (West).
    - positive pitch_deg tilts camera downward (-Y).
    - roll_deg rotates the camera around its optical axis (`forward`).
    """
    yaw = math.radians(float(yaw_deg))
    pitch = math.radians(float(np.clip(pitch_deg, -85.0, 85.0)))
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    forward = np.array([sy * cp, -sp, -cy * cp], dtype=np.float64)
    forward /= max(float(np.linalg.norm(forward)), 1e-9)

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= float(np.linalg.norm(right))

    up = np.cross(right, forward)
    up /= max(float(np.linalg.norm(up)), 1e-9)

    if abs(float(roll_deg)) > 1e-6:
        rr = math.radians(float(np.clip(roll_deg, -45.0, 45.0)))
        cr, sr = math.cos(rr), math.sin(rr)
        right_r = cr * right + sr * up
        up_r = -sr * right + cr * up
        right = right_r / max(float(np.linalg.norm(right_r)), 1e-9)
        up = up_r / max(float(np.linalg.norm(up_r)), 1e-9)
    return right, up, forward


def _vec3_dict(vec: Sequence[float]) -> Dict[str, float]:
    return {"x": float(vec[0]), "y": float(vec[1]), "z": float(vec[2])}


def _rh_to_unity_vec3(vec: Sequence[float]) -> Dict[str, float]:
    """Convert a Right-Handed world vector (x, y, z) to Unity Left-Handed (x, y, -z)."""
    return {"x": float(vec[0]), "y": float(vec[1]), "z": -float(vec[2])}


def build_camera_metadata_dict(
    camera_id: int,
    position: Sequence[float],
    yaw_deg: float,
    pitch_deg: float = 0.0,
    fov: float = 53.06,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
    roll_deg: float = 0.0,
) -> Dict[str, Any]:
    """
    Build a Unity-compatible `camera_metadata` JSON dict from Right-Handed world
    pose `(position, yaw_deg, pitch_deg, roll_deg)` in meters.

    Drushya Core's `camera_points_to_world` negates Z to convert Unity LH -> Open3D/Three.js RH,
    so negating Z here ensures every reconstructed point lands at the exact Right-Handed
    world coordinates displayed in the 3D Point Cloud viewport.
    """
    right_rh, up_rh, forward_rh = world_basis_from_yaw_pitch(yaw_deg, pitch_deg, roll_deg)
    return {
        "type": "camera_metadata",
        "camera_id": int(camera_id),
        "width": int(width),
        "height": int(height),
        "fov": float(fov),
        "position": _rh_to_unity_vec3(position),
        "right": _rh_to_unity_vec3(right_rh),
        "up": _rh_to_unity_vec3(up_rh),
        "forward": _rh_to_unity_vec3(forward_rh),
    }


def default_four_camera_presets(
    preset: str = "inward_ring",
    radius: float = 3.0,
    height: float = 1.5,
    fov: Optional[float] = None,
    target_y: float = 0.5,
    focal_equiv_35mm: float = 26.0,
) -> List[Dict[str, Any]]:
    """
    Return 4 default camera poses (in Right-Handed world meters, Y-up) surrounding
    the main object/scene at `(0, 0, 0)` and aimed at `(0, target_y, 0)`:
      - Default radius = 3.0 m in all 4 cardinal directions (Front, Left, Back, Right)
      - Default height = 1.5 m
      - Default target = (0.0, 0.5, 0.0) m (looking slightly higher than floor origin)
      - Default FOV computed from generic 26mm-equiv mobile 1x camera (~53.06 deg vFOV)
    """
    r = float(max(0.5, radius))
    h = float(max(0.2, height))
    ty = float(target_y)
    target = (0.0, ty, 0.0)
    optics = compute_mobile_camera_metrics(
        focal_equiv_35mm=focal_equiv_35mm,
        width=FRAME_WIDTH,
        height=FRAME_HEIGHT,
        vfov_deg=fov,
    )
    vfov = optics["vfov_deg"]

    if preset == "room_corners":
        c = r / math.sqrt(2.0)
        positions = [
            (0, "Cam 0 (SW -> NE)", (-c, h, c)),
            (1, "Cam 1 (NW -> SE)", (-c, h, -c)),
            (2, "Cam 2 (NE -> SW)", (c, h, -c)),
            (3, "Cam 3 (SE -> NW)", (c, h, c)),
        ]
    else:
        # Canonical 4-Cam Ring around (0, 0, 0): clockwise walk Front -> Left -> Back -> Right
        positions = [
            (0, "Cam 0 (Front / +Z)", (0.0, h, r)),
            (1, "Cam 1 (Left / -X)", (-r, h, 0.0)),
            (2, "Cam 2 (Back / -Z)", (0.0, h, -r)),
            (3, "Cam 3 (Right / +X)", (r, h, 0.0)),
        ]

    cams: List[Dict[str, Any]] = []
    for cam_id, name, pos in positions:
        aim = compute_look_at_angles(pos, target)
        cams.append(
            {
                "camera_id": cam_id,
                "name": name,
                "x": round(pos[0], 3),
                "y": round(pos[1], 3),
                "z": round(pos[2], 3),
                "yaw_deg": aim["yaw_deg"],
                "pitch_deg": aim["pitch_deg"],
                "fov": vfov,
                "hfov_deg": optics["hfov_deg"],
                "focal_equiv_35mm": optics["focal_equiv_35mm"],
                "fx": optics["fx"],
                "fy": optics["fy"],
                "target": [0.0, round(ty, 3), 0.0],
                "target_distance_m": aim["distance_m"],
            }
        )
    return cams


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

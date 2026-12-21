import json
import math
import struct
from typing import Any, Dict, Tuple
import cv2
import numpy as np

from config.settings import (
    FRAME_WIDTH,
    FRAME_HEIGHT,
)
from utils.logging import get_logger

logger = get_logger(__name__)

_MAGIC_V2 = b"DRS2"
_HEADER_V1_SIZE = 16
_HEADER_V2_SIZE = 28
_MAX_CAMERA_ID = 15


def parse_packet_header(message: bytes):
    """
    Parse either a v2 ('DRS2', 28-byte) or legacy v1 (16-byte) RGB-D packet header.

    Returns a dict with:
        protocol, header_size, camera_id, frame_id, sync_id,
        timestamp_ms, rgb_length, depth_length
    or None if the buffer is too small for a valid header.
    """
    if len(message) < _HEADER_V1_SIZE:
        print("[RGB-D] Packet too small.")
        return None

    if message[:4] == _MAGIC_V2:
        if len(message) < _HEADER_V2_SIZE:
            print("[RGB-D] Packet too small for v2 header.")
            return None
        camera_id, frame_id, sync_id, timestamp_ms, rgb_length, depth_length = struct.unpack(
            ">6I", message[4:_HEADER_V2_SIZE]
        )
        return {
            "protocol": 2,
            "header_size": _HEADER_V2_SIZE,
            "camera_id": camera_id,
            "frame_id": frame_id,
            "sync_id": sync_id,
            "timestamp_ms": timestamp_ms,
            "rgb_length": rgb_length,
            "depth_length": depth_length,
        }

    camera_id, frame_id, rgb_length, depth_length = struct.unpack(
        ">4I", message[:_HEADER_V1_SIZE]
    )
    return {
        "protocol": 1,
        "header_size": _HEADER_V1_SIZE,
        "camera_id": camera_id,
        "frame_id": frame_id,
        "sync_id": 0,
        "timestamp_ms": None,
        "rgb_length": rgb_length,
        "depth_length": depth_length,
    }


def parse_rgbd_packet(message: bytes):
    """
    Parse the binary RGB-D packet sent by Unity (v1 or v2).

    v1 layout (16B header):
        0-3    : Camera ID
        4-7    : Frame ID
        8-11   : RGB JPEG length
        12-15  : Depth data length
        16-... : RGB JPEG
        ...    : uint16 depth data

    v2 layout (28B header):
        0-3    : Magic 'DRS2'
        4-7    : Camera ID
        8-11   : Frame ID
        12-15  : Sync ID
        16-19  : Timestamp (ms)
        20-23  : RGB JPEG length
        24-27  : Depth data length
        28-... : RGB JPEG
        ...    : uint16 depth data
    """
    header = parse_packet_header(message)
    if header is None:
        return None

    header_size = header["header_size"]
    camera_id = header["camera_id"]
    frame_id = header["frame_id"]
    rgb_length = header["rgb_length"]
    depth_length = header["depth_length"]

    if not (0 <= camera_id <= _MAX_CAMERA_ID):
        logger.warning("[RGB-D] Invalid camera_id=%s (must be 0..%d)", camera_id, _MAX_CAMERA_ID)
        return None

    expected_depth_bytes = FRAME_WIDTH * FRAME_HEIGHT * 2
    if rgb_length <= 0 or depth_length != expected_depth_bytes:
        logger.warning(
            "[RGB-D] Invalid payload lengths rgb=%d depth=%d (expected depth=%d)",
            rgb_length,
            depth_length,
            expected_depth_bytes,
        )
        return None

    expected_size = header_size + rgb_length + depth_length
    if len(message) != expected_size:
        logger.warning(
            "[RGB-D] Invalid packet size. Expected=%d Received=%d",
            expected_size,
            len(message),
        )
        return None

    rgb_start = header_size
    rgb_end = rgb_start + rgb_length
    jpeg_data = message[rgb_start:rgb_end]

    depth_start = rgb_end
    depth_end = depth_start + depth_length
    depth_bytes = message[depth_start:depth_end]

    rgb_array = np.frombuffer(jpeg_data, dtype=np.uint8)
    rgb_frame = cv2.imdecode(rgb_array, cv2.IMREAD_COLOR)
    if rgb_frame is None:
        logger.warning("[RGB-D] Failed to decode RGB for Camera %s", camera_id)
        return None
    if rgb_frame.shape != (FRAME_HEIGHT, FRAME_WIDTH, 3):
        logger.warning(
            "[RGB-D] Unexpected RGB resolution %s (expected (%d, %d, 3))",
            rgb_frame.shape,
            FRAME_HEIGHT,
            FRAME_WIDTH,
        )
        return None

    depth_data = np.frombuffer(depth_bytes, dtype="<u2")
    depth_data = depth_data.astype(np.uint16)
    depth_data = depth_data.astype(np.float32) / 1000.0

    expected_depth_values = FRAME_WIDTH * FRAME_HEIGHT
    if len(depth_data) != expected_depth_values:
        print(
            f"[RGB-D] Unexpected depth size. "
            f"Expected={expected_depth_values}, "
            f"Received={len(depth_data)}"
        )
        return None

    # Unity Texture2D.GetPixels() orders pixels from bottom-to-top (row 0 is bottom),
    # whereas RGB images in OpenCV/standard format have row 0 at the top.
    # Flip vertically so depth_frame[y, x] aligns with rgb_frame[y, x].
    depth_frame = np.flipud(
        depth_data.reshape((FRAME_HEIGHT, FRAME_WIDTH))
    ).copy()

    return {
        "camera_id": camera_id,
        "frame_id": frame_id,
        "sync_id": header["sync_id"],
        "timestamp_ms": header["timestamp_ms"],
        "protocol": header["protocol"],
        "rgb": rgb_frame,
        "depth": depth_frame,
    }


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _extract_vec3(obj: Any) -> Tuple[bool, np.ndarray]:
    if not isinstance(obj, dict):
        return False, np.zeros(3, dtype=np.float64)
    if not all(_is_finite_num(obj.get(k)) for k in ("x", "y", "z")):
        return False, np.zeros(3, dtype=np.float64)
    return True, np.array([float(obj["x"]), float(obj["y"]), float(obj["z"])], dtype=np.float64)


def validate_metadata(data: Any) -> Tuple[bool, str]:
    """Validate camera_metadata payload structure, dimensions, FOV, and orthonormal basis."""
    if not isinstance(data, dict):
        return False, "metadata must be a JSON object"
    if data.get("type") != "camera_metadata":
        return False, f"unexpected type: {data.get('type')!r}"

    cam_id = data.get("camera_id")
    if not isinstance(cam_id, int) or isinstance(cam_id, bool) or not (0 <= cam_id <= _MAX_CAMERA_ID):
        return False, f"invalid camera_id: {cam_id!r}"

    width = data.get("width")
    height = data.get("height")
    if width != FRAME_WIDTH or height != FRAME_HEIGHT:
        return False, f"resolution {width}x{height} != {FRAME_WIDTH}x{FRAME_HEIGHT}"

    fov = data.get("fov")
    if not _is_finite_num(fov) or not (1.0 < float(fov) < 179.0):
        return False, f"invalid fov: {fov!r}"

    ok_pos, _ = _extract_vec3(data.get("position"))
    if not ok_pos:
        return False, "invalid or non-finite position vector"

    basis_vecs = []
    for key in ("right", "up", "forward"):
        ok_v, vec = _extract_vec3(data.get(key))
        if not ok_v:
            return False, f"invalid or non-finite {key} vector"
        if float(np.linalg.norm(vec)) <= 1e-3:
            return False, f"zero-length {key} vector"
        basis_vecs.append(vec / float(np.linalg.norm(vec)))

    det = float(np.linalg.det(np.column_stack(basis_vecs)))
    if abs(det) <= 0.2:
        return False, f"degenerate camera basis (det={det:.3f})"

    return True, "ok"


def parse_metadata(message: str):
    """Parse and strictly validate a camera metadata JSON message."""
    try:
        data = json.loads(message)
    except (json.JSONDecodeError, TypeError):
        logger.warning("[Metadata] Invalid JSON payload")
        return None

    ok, reason = validate_metadata(data)
    if not ok:
        logger.warning("[Metadata] Rejected metadata: %s", reason)
        return None

    return data


def parse_packet(message: bytes):
    """
    Parse:
        [4-byte camera ID][JPEG data]

    Returns:
        camera_id, jpeg_data
    """
    if len(message) < 4:
        return None, None

    camera_id = int.from_bytes(message[0:4], byteorder="big")
    jpeg_data = message[4:]
    return camera_id, jpeg_data


def decode_image(jpeg_data: bytes):
    """
    Decode JPEG bytes into an OpenCV image.
    """
    jpeg_array = np.frombuffer(jpeg_data, dtype=np.uint8)
    frame = cv2.imdecode(jpeg_array, cv2.IMREAD_COLOR)
    return frame

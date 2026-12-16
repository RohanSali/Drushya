import json
import struct
import cv2
import numpy as np

from config.settings import (
    FRAME_WIDTH,
    FRAME_HEIGHT,
)

_MAGIC_V2 = b"DRS2"
_HEADER_V1_SIZE = 16
_HEADER_V2_SIZE = 28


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

    expected_size = header_size + rgb_length + depth_length
    if len(message) != expected_size:
        print(
            f"[RGB-D] Invalid packet size. "
            f"Expected={expected_size}, "
            f"Received={len(message)}"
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
        print(
            f"[RGB-D] Failed to decode RGB "
            f"for Camera {camera_id}"
        )
        return None

    if depth_length % 2 != 0:
        print(
            f"[RGB-D] Invalid depth length: "
            f"{depth_length}"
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


def parse_metadata(message: str):
    """
    Parse a camera metadata JSON message.
    """
    try:
        data = json.loads(message)
    except json.JSONDecodeError:
        return None

    if data.get("type") != "camera_metadata":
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

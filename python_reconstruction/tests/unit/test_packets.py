import struct
import cv2
import numpy as np

from cameras.receiver import parse_packet_header, parse_rgbd_packet
from config.settings import FRAME_HEIGHT, FRAME_WIDTH


def _make_payload(depth_top=1.5, depth_bottom=3.5):
    rgb = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    rgb[:, :, 1] = 180
    ok, enc = cv2.imencode(".jpg", rgb)
    assert ok
    jpeg_bytes = enc.tobytes()

    # In Unity GetPixels(), row 0 is bottom of image.
    depth_m = np.empty((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.float32)
    depth_m[: FRAME_HEIGHT // 2, :] = depth_bottom
    depth_m[FRAME_HEIGHT // 2 :, :] = depth_top
    depth_u16 = np.round(depth_m * 1000.0).astype("<u2")
    depth_bytes = depth_u16.tobytes()
    return jpeg_bytes, depth_bytes


def test_parse_v2_packet():
    jpeg_bytes, depth_bytes = _make_payload(depth_top=1.2, depth_bottom=4.0)
    header = struct.pack(
        ">4s6I",
        b"DRS2",
        2,
        17,
        42,
        123456,
        len(jpeg_bytes),
        len(depth_bytes),
    )
    pkt = header + jpeg_bytes + depth_bytes

    hdr = parse_packet_header(pkt)
    assert hdr is not None
    assert hdr["protocol"] == 2
    assert hdr["sync_id"] == 42
    assert hdr["timestamp_ms"] == 123456

    parsed = parse_rgbd_packet(pkt)
    assert parsed is not None
    assert parsed["camera_id"] == 2
    assert parsed["frame_id"] == 17
    assert parsed["sync_id"] == 42
    assert parsed["timestamp_ms"] == 123456
    assert parsed["protocol"] == 2
    assert parsed["rgb"].shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert parsed["depth"].shape == (FRAME_HEIGHT, FRAME_WIDTH)
    # After flipud, row 0 (top) should have depth_top (1.2 m)
    assert np.isclose(parsed["depth"][0, 0], 1.2, atol=0.01)
    assert np.isclose(parsed["depth"][-1, 0], 4.0, atol=0.01)


def test_parse_legacy_v1_packet():
    jpeg_bytes, depth_bytes = _make_payload()
    header = struct.pack(">4I", 1, 9, len(jpeg_bytes), len(depth_bytes))
    pkt = header + jpeg_bytes + depth_bytes

    parsed = parse_rgbd_packet(pkt)
    assert parsed is not None
    assert parsed["protocol"] == 1
    assert parsed["camera_id"] == 1
    assert parsed["frame_id"] == 9
    assert parsed["sync_id"] == 0
    assert parsed["timestamp_ms"] is None


def test_parse_invalid_size_returns_none():
    jpeg_bytes, depth_bytes = _make_payload()
    header = struct.pack(">4s6I", b"DRS2", 0, 1, 1, 100, len(jpeg_bytes), len(depth_bytes))
    pkt = header + jpeg_bytes + depth_bytes[:-4]
    assert parse_rgbd_packet(pkt) is None
    assert parse_rgbd_packet(b"short") is None

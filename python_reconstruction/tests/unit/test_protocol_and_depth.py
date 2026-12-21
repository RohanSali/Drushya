import asyncio
import json
import struct
import numpy as np
import websockets

from cameras.receiver import parse_metadata, parse_rgbd_packet, validate_metadata
from config.settings import FRAME_HEIGHT, FRAME_WIDTH
from depth.midas import MidasDepthEstimator, TracerPoint, calibrate_relative_depth
from depth.packet_encoder import build_camera_metadata_dict, encode_rgbd_packet_v2
from websocket import server as ws_server


def test_strict_metadata_validation():
    good = build_camera_metadata_dict(0, [0.0, 1.6, -3.5], yaw_deg=0.0, pitch_deg=10.0, fov=60.0)
    ok, reason = validate_metadata(good)
    assert ok, reason
    assert parse_metadata(json.dumps(good)) is not None

    # Invalid FOV
    bad_fov = dict(good, fov=0.5)
    assert parse_metadata(json.dumps(bad_fov)) is None

    # Wrong resolution
    bad_res = dict(good, width=320)
    assert parse_metadata(json.dumps(bad_res)) is None

    # Invalid camera_id (bool or out of range)
    assert parse_metadata(json.dumps(dict(good, camera_id=True))) is None
    assert parse_metadata(json.dumps(dict(good, camera_id=99))) is None

    # Degenerate basis (zero or collinear)
    bad_basis = dict(good, forward={"x": 0.0, "y": 0.0, "z": 0.0})
    assert parse_metadata(json.dumps(bad_basis)) is None


def test_encode_rgbd_packet_v2_roundtrip_and_strict_checks():
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 255, size=(FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    depth_m = np.linspace(0.8, 6.0, FRAME_HEIGHT, dtype=np.float32)[:, None]
    depth_m = np.repeat(depth_m, FRAME_WIDTH, axis=1)

    pkt = encode_rgbd_packet_v2(
        camera_id=3,
        frame_id=12,
        sync_id=9,
        timestamp_ms=54321,
        rgb_bgr=rgb,
        depth_meters=depth_m,
    )
    parsed = parse_rgbd_packet(pkt)
    assert parsed is not None
    assert parsed["camera_id"] == 3
    assert parsed["frame_id"] == 12
    assert parsed["sync_id"] == 9
    assert parsed["rgb"].shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert parsed["depth"].shape == (FRAME_HEIGHT, FRAME_WIDTH)
    # Exact millimeter round-trip (top row 0.8 m, bottom row 6.0 m)
    assert np.allclose(parsed["depth"], depth_m, atol=0.002)

    # Reject out-of-range camera_id or zero-length JPEG
    bad_hdr = struct.pack(">4s6I", b"DRS2", 99, 1, 1, 1, 10, FRAME_WIDTH * FRAME_HEIGHT * 2)
    assert parse_rgbd_packet(bad_hdr + b"0" * (10 + FRAME_WIDTH * FRAME_HEIGHT * 2)) is None


def test_calibrate_relative_depth_one_and_two_tracers():
    # Inverse relative depth map r = 10 / true_d (larger = closer)
    y_true = np.linspace(1.5, 6.0, FRAME_HEIGHT, dtype=np.float64)[:, None]
    true_d = np.repeat(y_true, FRAME_WIDTH, axis=1)
    inv_rel = 10.0 / true_d

    # 1 tracer exact scale recovery (avoid boundary row 0 median shift by sampling interior row 10)
    d1 = calibrate_relative_depth(inv_rel, [TracerPoint(320, 10, float(true_d[10, 320]))])
    assert np.allclose(d1, true_d, atol=0.02)

    # 2 tracers affine recovery on shifted relative map
    inv_shifted = inv_rel + 2.5
    d2 = calibrate_relative_depth(
        inv_shifted,
        [
            TracerPoint(320, 10, float(true_d[10, 320])),
            TracerPoint(320, FRAME_HEIGHT - 11, float(true_d[FRAME_HEIGHT - 11, 320])),
        ],
    )
    assert np.allclose(d2, true_d, atol=0.03)


def test_midas_estimator_produces_valid_metric_depth():
    est = MidasDepthEstimator(allow_download=False)
    img = np.full((240, 320, 3), 128, dtype=np.uint8)
    depth = est.estimate_metric_depth(img, [TracerPoint(160, 120, 3.2)])
    assert depth.shape == (FRAME_HEIGHT, FRAME_WIDTH)
    assert depth.dtype == np.float32
    assert np.isclose(float(depth[FRAME_HEIGHT // 2, FRAME_WIDTH // 2]), 3.2, atol=0.05)


def test_single_producer_guard_rejects_second_client_and_allows_reconnect():
    async def _run():
        port = 18765
        server_task = asyncio.create_task(ws_server.start_server(host="127.0.0.1", port=port))
        await asyncio.sleep(0.25)
        try:
            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws1:
                await asyncio.sleep(0.1)
                assert ws_server.is_producer_connected() is True

                # Second concurrent producer must be rejected with code 4009
                async with websockets.connect(f"ws://127.0.0.1:{port}") as ws2:
                    try:
                        await asyncio.wait_for(ws2.recv(), timeout=1.5)
                        assert False, "Expected second client to be closed"
                    except websockets.ConnectionClosed as closed:
                        code = closed.rcvd.code if closed.rcvd is not None else None
                        assert code == 4009

            # After first client disconnects, a new producer can connect cleanly
            await asyncio.sleep(0.15)
            assert ws_server.is_producer_connected() is False
            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws3:
                await asyncio.sleep(0.1)
                assert ws_server.is_producer_connected() is True
        finally:
            server_task.cancel()
            try:
                await server_task
            except asyncio.CancelledError:
                pass

    asyncio.run(_run())

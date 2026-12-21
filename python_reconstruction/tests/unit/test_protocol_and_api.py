import asyncio
import json
import struct
import cv2
from fastapi.testclient import TestClient
import numpy as np
import websockets

from api.app import create_app
from cameras.receiver import parse_metadata, parse_rgbd_packet, validate_metadata
from config.settings import FRAME_HEIGHT, FRAME_WIDTH
from websocket import server as ws_server


def _sample_metadata(cam_id: int = 0) -> dict:
    return {
        "type": "camera_metadata",
        "camera_id": cam_id,
        "width": FRAME_WIDTH,
        "height": FRAME_HEIGHT,
        "fov": 60.0,
        "position": {"x": 0.0, "y": 1.6, "z": -3.5},
        "right": {"x": 1.0, "y": 0.0, "z": 0.0},
        "up": {"x": 0.0, "y": 1.0, "z": 0.0},
        "forward": {"x": 0.0, "y": 0.0, "z": 1.0},
    }


def _sample_drs2_packet(cam_id: int = 0, depth_val: float = 2.5) -> bytes:
    rgb = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 210, dtype=np.uint8)
    rgb[140:340, 220:420] = (170, 50, 170)
    ok, enc = cv2.imencode(".jpg", rgb)
    assert ok
    jpeg_bytes = enc.tobytes()
    depth_mm = np.full((FRAME_HEIGHT, FRAME_WIDTH), int(round(depth_val * 1000.0)), dtype="<u2")
    depth_bytes = np.flipud(depth_mm).tobytes()
    header = struct.pack(">4s6I", b"DRS2", cam_id, 1, 1, 1000, len(jpeg_bytes), len(depth_bytes))
    return header + jpeg_bytes + depth_bytes


def test_strict_metadata_and_packet_validation():
    good = _sample_metadata(0)
    ok, reason = validate_metadata(good)
    assert ok, reason
    assert parse_metadata(json.dumps(good)) is not None

    assert parse_metadata(json.dumps(dict(good, fov=0.5))) is None
    assert parse_metadata(json.dumps(dict(good, width=320))) is None
    assert parse_metadata(json.dumps(dict(good, camera_id=True))) is None
    assert parse_metadata(json.dumps(dict(good, camera_id=99))) is None
    assert parse_metadata(json.dumps(dict(good, forward={"x": 0.0, "y": 0.0, "z": 0.0}))) is None

    pkt = _sample_drs2_packet(2, 2.5)
    parsed = parse_rgbd_packet(pkt)
    assert parsed is not None
    assert parsed["camera_id"] == 2
    assert np.allclose(parsed["depth"], 2.5, atol=0.002)

    bad_hdr = struct.pack(">4s6I", b"DRS2", 99, 1, 1, 1, 10, FRAME_WIDTH * FRAME_HEIGHT * 2)
    assert parse_rgbd_packet(bad_hdr + b"0" * (10 + FRAME_WIDTH * FRAME_HEIGHT * 2)) is None


def test_single_producer_guard_rejects_second_client_and_allows_reconnect():
    async def _run():
        port = 18765
        server_task = asyncio.create_task(ws_server.start_server(host="127.0.0.1", port=port))
        await asyncio.sleep(0.25)
        try:
            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws1:
                await asyncio.sleep(0.1)
                assert ws_server.is_producer_connected() is True

                async with websockets.connect(f"ws://127.0.0.1:{port}") as ws2:
                    try:
                        await asyncio.wait_for(ws2.recv(), timeout=1.5)
                        assert False, "Expected second client to be closed"
                    except websockets.ConnectionClosed as closed:
                        code = closed.rcvd.code if closed.rcvd is not None else None
                        assert code == 4009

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


def test_core_microservice_rest_api_endpoints():
    app = create_app(start_ws_ingest=False)
    with TestClient(app) as client:
        r_h = client.get("/health")
        assert r_h.status_code == 200
        assert r_h.json()["status"] == "ok"

        r_st = client.get("/v1/status")
        assert r_st.status_code == 200
        assert r_st.json()["complexity_temperature"] == 50

        r_t = client.post("/v1/config/temperature", json={"temperature": 25})
        assert r_t.status_code == 200
        assert r_t.json()["temperature"] == 25
        assert r_t.json()["mode_label"] == "Simple"

        assert client.post("/v1/config/temperature", json={"temperature": 120}).status_code == 422

        # Single-shot reconstruction with valid metadata + DRS2 packets
        meta_list = [_sample_metadata(0), _sample_metadata(1)]
        meta_list[1]["position"] = {"x": -3.5, "y": 1.6, "z": 0.0}
        meta_list[1]["right"] = {"x": 0.0, "y": 0.0, "z": -1.0}
        meta_list[1]["forward"] = {"x": 1.0, "y": 0.0, "z": 0.0}

        pkts = [
            ("packets", ("cam0.drs2", _sample_drs2_packet(0, 2.5), "application/octet-stream")),
            ("packets", ("cam1.drs2", _sample_drs2_packet(1, 2.5), "application/octet-stream")),
        ]
        r_rec = client.post(
            "/v1/reconstruct",
            data={"metadata": json.dumps(meta_list), "temperature": "50"},
            files=pkts,
        )
        assert r_rec.status_code == 200, r_rec.text
        body = r_rec.json()
        assert body["scene"]["root"]["id"] == "Scene"
        assert body["cloud"]["count"] > 0

        r_cached = client.post("/v1/reconstruct/cached", json={"temperature": 80})
        assert r_cached.status_code == 200
        assert r_cached.json()["temperature"] == 80

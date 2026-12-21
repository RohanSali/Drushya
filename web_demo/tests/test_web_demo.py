import json
import sys
from pathlib import Path
import cv2
from fastapi.testclient import TestClient
import httpx
import numpy as np

# Ensure both repo root (for web_demo) and python_reconstruction (for Core in cross-service test) are importable
_REPO = Path(__file__).resolve().parents[2]
_CORE = _REPO / "python_reconstruction"
for p in (str(_REPO), str(_CORE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from api.app import create_app as create_core_app  # noqa: E402
from cameras.receiver import parse_rgbd_packet  # noqa: E402
from web_demo.app import create_app as create_web_app  # noqa: E402
from web_demo.config import FRAME_HEIGHT, FRAME_WIDTH  # noqa: E402
from web_demo.depth.midas import MidasDepthEstimator, TracerPoint, calibrate_relative_depth  # noqa: E402
from web_demo.depth.packet_encoder import default_four_camera_presets, encode_rgbd_packet_v2  # noqa: E402


def _make_png_bytes(color_bgr=(180, 90, 200)) -> bytes:
    img = np.full((240, 320, 3), 235, dtype=np.uint8)
    img[70:170, 100:220] = color_bgr
    ok, enc = cv2.imencode(".png", img)
    assert ok
    return enc.tobytes()


def test_packet_encoder_and_midas_calibration():
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 255, size=(FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    depth_m = np.linspace(0.8, 6.0, FRAME_HEIGHT, dtype=np.float32)[:, None]
    depth_m = np.repeat(depth_m, FRAME_WIDTH, axis=1)

    pkt = encode_rgbd_packet_v2(3, 12, 9, 54321, rgb, depth_m)
    parsed = parse_rgbd_packet(pkt)
    assert parsed is not None
    assert parsed["camera_id"] == 3
    assert np.allclose(parsed["depth"], depth_m, atol=0.002)

    y_true = np.linspace(1.5, 6.0, FRAME_HEIGHT, dtype=np.float64)[:, None]
    true_d = np.repeat(y_true, FRAME_WIDTH, axis=1)
    inv_rel = 10.0 / true_d
    d1 = calibrate_relative_depth(inv_rel, [TracerPoint(320, 10, float(true_d[10, 320]))])
    assert np.allclose(d1, true_d, atol=0.02)

    est = MidasDepthEstimator(allow_download=False)
    img = np.full((240, 320, 3), 128, dtype=np.uint8)
    d_est = est.estimate_metric_depth(img, [TracerPoint(160, 120, 3.2)])
    assert d_est.shape == (FRAME_HEIGHT, FRAME_WIDTH)
    assert np.isclose(float(d_est[FRAME_HEIGHT // 2, FRAME_WIDTH // 2]), 3.2, atol=0.05)


def test_web_demo_to_drushya_core_cross_service_flow():
    core_app = create_core_app(start_ws_ingest=False)
    transport = httpx.ASGITransport(app=core_app)

    web_app = create_web_app(
        allow_midas_download=False,
        enable_core_ws_relay=False,
        http_client_factory=lambda: httpx.AsyncClient(transport=transport, base_url="http://drushya-core"),
    )

    with TestClient(core_app), TestClient(web_app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "DRUSHYA 3D" in r_idx.text

        r_st = client.get("/api/status")
        assert r_st.status_code == 200
        st = r_st.json()
        assert st["core_connected"] is True
        assert st["complexity_temperature"] == 50

        r_temp = client.post("/api/temperature", json={"temperature": 20})
        assert r_temp.status_code == 200
        assert r_temp.json()["temperature"] == 20

        presets = default_four_camera_presets("inward_ring")
        for p in presets:
            p["tracers"] = [{"u": 320, "v": 240, "distance_m": 2.5}]

        png_bytes = _make_png_bytes()
        files = [("images", (f"cam{i}.png", png_bytes, "image/png")) for i in range(4)]
        r_rec = client.post(
            "/api/reconstruct-images",
            files=files,
            data={"cameras": json.dumps(presets), "temperature": "50"},
        )
        assert r_rec.status_code == 200, r_rec.text
        body = r_rec.json()
        assert body["scene"]["root"]["id"] == "Scene"
        assert body["cloud"]["count"] > 0
        assert len(body["depth_previews"]) == 4

        for temp in (15, 85):
            r_cached = client.post("/api/reconstruct-cached", json={"temperature": temp})
            assert r_cached.status_code == 200
            assert r_cached.json()["temperature"] == temp

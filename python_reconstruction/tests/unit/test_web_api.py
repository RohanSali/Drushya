import json
import cv2
from fastapi.testclient import TestClient
import numpy as np

from depth.packet_encoder import default_four_camera_presets
from web.app import create_app


def _make_png_bytes(color_bgr=(180, 90, 200)) -> bytes:
    img = np.full((240, 320, 3), 235, dtype=np.uint8)
    # Draw a colored box in the middle so depth & clustering have structure
    img[70:170, 100:220] = color_bgr
    ok, enc = cv2.imencode(".png", img)
    assert ok
    return enc.tobytes()


def test_web_api_status_temperature_and_real_image_studio():
    app = create_app(allow_midas_download=False, start_ws_ingest=False)
    with TestClient(app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "DRUSHYA 3D" in r_idx.text

        r_st = client.get("/api/status")
        assert r_st.status_code == 200
        st = r_st.json()
        assert st["complexity_temperature"] == 50
        assert st["active_producer"]["connected"] is False

        # Temperature update endpoint
        r_temp = client.post("/api/temperature", json={"temperature": 20})
        assert r_temp.status_code == 200
        assert r_temp.json()["temperature"] == 20
        assert r_temp.json()["mode_label"] == "Simple"

        # Invalid temperature rejected
        assert client.post("/api/temperature", json={"temperature": 150}).status_code == 422

        # Reconstruct from 4 uploaded images + distance tracers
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
        assert body["temperature"] == 50

        # Cached re-reconstruction at different temperatures
        for temp in (15, 85):
            r_cached = client.post("/api/reconstruct-cached", json={"temperature": temp})
            assert r_cached.status_code == 200
            assert r_cached.json()["temperature"] == temp
            assert r_cached.json()["scene"]["root"]["id"] == "Scene"

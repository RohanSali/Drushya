import json
import math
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
from processing.pipeline import reconstruct_single_camera  # noqa: E402
from web_demo.app import create_app as create_web_app  # noqa: E402
from web_demo.config import FRAME_HEIGHT, FRAME_WIDTH  # noqa: E402
from web_demo.depth.alignment import auto_align_camera_poses  # noqa: E402
from web_demo.depth.midas import (  # noqa: E402
    MidasDepthEstimator,
    TracerPoint,
    calibrate_metric_depth,
    calibrate_relative_depth,
    center_crop_and_resize,
    clean_depth_for_point_cloud,
)
from web_demo.depth.packet_encoder import (  # noqa: E402
    build_camera_metadata_dict,
    compute_mobile_camera_metrics,
    default_four_camera_presets,
    encode_rgbd_packet_v2,
)


def _make_png_bytes(color_bgr=(180, 90, 200), shape=(240, 320)) -> bytes:
    h, w = shape
    img = np.full((h, w, 3), 235, dtype=np.uint8)
    img[h // 4 : (3 * h) // 4, w // 3 : (2 * w) // 3] = color_bgr
    ok, enc = cv2.imencode(".png", img)
    assert ok
    return enc.tobytes()


def test_mobile_optics_and_preset_3d_alignment():
    opt_26 = compute_mobile_camera_metrics(focal_equiv_35mm=26.0, width=640, height=480)
    assert 52.5 < opt_26["vfov_deg"] < 53.6
    assert 66.8 < opt_26["hfov_deg"] < 67.8
    assert opt_26["fx"] == opt_26["fy"]

    # Round-trip from vFOV back to focal_equiv_35mm
    opt_rt = compute_mobile_camera_metrics(vfov_deg=opt_26["vfov_deg"], width=640, height=480)
    assert abs(opt_rt["focal_equiv_35mm"] - 26.0) <= 0.2

    presets = default_four_camera_presets("inward_ring")
    assert len(presets) == 4
    expected_dist = math.sqrt(3.0**2 + (1.5 - 0.5) ** 2)
    expected_pitch = math.degrees(math.atan2(1.0, 3.0))

    # Every camera in the default 3m ring (height 1.5m -> target (0, 0.5, 0)) must
    # unproject its optical center pixel (320, 240) at depth=sqrt(10) directly to (0, 0.5, 0)!
    rgb = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 180, dtype=np.uint8)
    depth = np.full((FRAME_HEIGHT, FRAME_WIDTH), expected_dist, dtype=np.float32)

    for p in presets:
        assert abs(p["y"] - 1.5) < 1e-6
        assert abs(p["pitch_deg"] - expected_pitch) < 0.05
        assert abs(p["target_distance_m"] - expected_dist) < 0.01
        meta = build_camera_metadata_dict(
            camera_id=p["camera_id"],
            position=[p["x"], p["y"], p["z"]],
            yaw_deg=p["yaw_deg"],
            pitch_deg=p["pitch_deg"],
            fov=p["fov"],
        )
        res = reconstruct_single_camera(
            {"rgb": rgb, "depth": depth},
            meta,
            stride=1,
            max_depth=20.0,
            return_pixels=True,
        )
        pix = res["pixels"]
        pts = res["world_points"]
        center_mask = (pix[:, 0] == FRAME_WIDTH // 2) & (pix[:, 1] == FRAME_HEIGHT // 2)
        center_pt = pts[center_mask][0]
        assert np.allclose(center_pt, [0.0, 0.5, 0.0], atol=1e-3), f"Cam {p['camera_id']} missed target: {center_pt}"

        # Verify right-of-center pixel (u > cx) maps to the expected right side in Three.js RH space
        right_mask = (pix[:, 0] == (FRAME_WIDTH // 2 + 100)) & (pix[:, 1] == FRAME_HEIGHT // 2)
        right_pt = pts[right_mask][0]
        if p["camera_id"] == 0:  # Front (+Z -> -Z): right is +X
            assert right_pt[0] > 0.3
        elif p["camera_id"] == 1:  # Left (-X -> +X): right is +Z
            assert right_pt[2] > 0.3
        elif p["camera_id"] == 2:  # Back (-Z -> +Z): right is -X
            assert right_pt[0] < -0.3
        elif p["camera_id"] == 3:  # Right (+X -> -X): right is -Z
            assert right_pt[2] < -0.3


def test_packet_encoder_crop_and_midas_calibration():
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 255, size=(FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    depth_m = np.linspace(0.8, 6.0, FRAME_HEIGHT, dtype=np.float32)[:, None]
    depth_m = np.repeat(depth_m, FRAME_WIDTH, axis=1)

    pkt = encode_rgbd_packet_v2(3, 12, 9, 54321, rgb, depth_m)
    parsed = parse_rgbd_packet(pkt)
    assert parsed is not None
    assert parsed["camera_id"] == 3
    assert np.allclose(parsed["depth"], depth_m, atol=0.002)

    # Verify non-4:3 images (16:9 landscape and 3:4 portrait) crop cleanly to 640x480
    img_16_9 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    img_portrait = np.zeros((1600, 1200, 3), dtype=np.uint8)
    assert center_crop_and_resize(img_16_9).shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert center_crop_and_resize(img_portrait).shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)

    # Verify out-of-range depth masking
    raw_d = np.array([[0.05, 2.5, 10.0, 25.0]], dtype=np.float32)
    cleaned = clean_depth_for_point_cloud(raw_d, max_depth=10.0, min_depth=0.15, remove_flying_edges=False)
    assert cleaned[0, 0] == 0.0
    assert np.isclose(cleaned[0, 1], 2.5)
    assert cleaned[0, 2] == 0.0
    assert cleaned[0, 3] == 0.0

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

    # Direct metric depth calibration (1 tracer and 2 tracers)
    raw_metric = np.linspace(1.2, 4.8, FRAME_HEIGHT, dtype=np.float32)[:, None]
    raw_metric = np.repeat(raw_metric, FRAME_WIDTH, axis=1)
    cal_1 = calibrate_metric_depth(raw_metric, [TracerPoint(320, 240, 1.5)])
    assert np.isclose(float(cal_1[240, 320]), 1.5, atol=1e-3)
    assert np.isclose(float(cal_1[-1, 320] / cal_1[0, 320]), 4.8 / 1.2, atol=1e-2)

    # Synthetic flat floor depth map at true pitch=36 deg, height=1.45 m: auto_align must recover pitch & height!
    opt = compute_mobile_camera_metrics(26.0)
    fx, fy, cx, cy = opt["fx"], opt["fy"], opt["cx"], opt["cy"]
    vv, uu = np.indices((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.float64)
    true_pitch = 36.0
    true_h = 1.45
    pr = math.radians(true_pitch)
    # World ray Y for yaw=0, roll=0: ry = -sin(p) + ((cy-v)/fy)*cos(p)
    ry = -math.sin(pr) + ((cy - vv) / fy) * math.cos(pr)
    flr_d = np.where(ry < -0.05, -true_h / ry, 6.0).astype(np.float32)
    init_poses = [
        {"camera_id": 0, "x": 0.0, "y": 1.5, "z": 1.0, "yaw_deg": 0.0, "pitch_deg": 45.0, "fov": opt["vfov_deg"]},
        {"camera_id": 1, "x": -1.0, "y": 1.5, "z": 0.0, "yaw_deg": 90.0, "pitch_deg": 45.0, "fov": opt["vfov_deg"]},
    ]
    aligned = auto_align_camera_poses(
        [flr_d, flr_d],
        init_poses,
        [[TracerPoint(320, 240, 1.5)], [TracerPoint(320, 240, 1.5)]],
    )
    assert abs(aligned[0]["pitch_deg"] - true_pitch) < 1.0
    assert abs(aligned[0]["y"] - true_h) < 0.05


def test_samples_api_discovery_and_security(tmp_path):
    # Empty samples dir reports unavailable
    web_app = create_web_app(
        allow_midas_download=False,
        enable_core_ws_relay=False,
        samples_dir=tmp_path,
    )
    with TestClient(web_app) as client:
        r0 = client.get("/api/samples")
        assert r0.status_code == 200
        assert r0.json()["available"] is False
        assert r0.json()["count"] == 0

        # Populate preset1/cam0..cam3 + preset.json
        p1 = tmp_path / "preset1"
        p1.mkdir()
        png = _make_png_bytes()
        for i in range(4):
            (p1 / f"cam{i}.png").write_bytes(png)
        (p1 / "preset.json").write_text(
            json.dumps(
                {
                    "name": "Test Chair",
                    "radius_m": 1.0,
                    "height_m": 1.5,
                    "target_y": 0.5,
                    "max_depth_m": 2.0,
                    "cameras": [{"camera_id": 0, "tracers": [{"u": 310, "v": 230, "distance_m": 1.5}]}],
                }
            ),
            encoding="utf-8",
        )

        r1 = client.get("/api/samples")
        assert r1.status_code == 200
        body = r1.json()
        assert body["available"] is True
        assert body["count"] == 1
        assert body["presets"][0]["id"] == "preset1"
        assert body["presets"][0]["name"] == "Test Chair"
        assert body["presets"][0]["cameras"][0]["filename"] == "cam0.png"
        assert body["presets"][0]["cameras"][0]["tracers"][0]["distance_m"] == 1.5

        r_img = client.get("/api/samples/preset1/cam0.png")
        assert r_img.status_code == 200
        assert len(r_img.content) > 50

        # Non-image / path traversal must be rejected
        assert client.get("/api/samples/preset1/preset.json").status_code == 404
        assert client.get("/api/samples/..%2F/config.py").status_code in (400, 404)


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
        assert "Drushya" in r_idx.text
        assert "/app" in r_idx.text
        assert "/static/assets/drushya-demo-showcase.jpg" in r_idx.text
        assert "—" not in r_idx.text and "&mdash;" not in r_idx.text

        r_app = client.get("/app")
        assert r_app.status_code == 200
        assert "Real-Data Studio" in r_app.text

        r_hero = client.get("/static/assets/drushya-demo-showcase.jpg")
        assert r_hero.status_code == 200
        assert len(r_hero.content) > 1000

        r_st = client.get("/api/status")
        assert r_st.status_code == 200
        st = r_st.json()
        assert st["core_connected"] is True
        assert st["complexity_temperature"] == 50
        assert st["units"] == "meters"
        assert st["default_rig"]["radius_m"] == 3.0
        assert st["default_rig"]["height_m"] == 1.5
        assert st["default_rig"]["target"] == [0.0, 0.5, 0.0]
        assert "mobile_1x_standard" in st["mobile_profiles"]

        r_temp = client.post("/api/temperature", json={"temperature": 20})
        assert r_temp.status_code == 200
        assert r_temp.json()["temperature"] == 20

        presets = default_four_camera_presets("inward_ring")
        for p in presets:
            p["tracers"] = [{"u": 320, "v": 240, "distance_m": 3.0}]

        png_bytes = _make_png_bytes(shape=(360, 640))  # 16:9 image to verify center-crop path
        files = [("images", (f"cam{i}.png", png_bytes, "image/png")) for i in range(4)]
        r_rec = client.post(
            "/api/reconstruct-images",
            files=files,
            data={"cameras": json.dumps(presets), "temperature": "50", "max_depth": "10.0"},
        )
        assert r_rec.status_code == 200, r_rec.text
        body = r_rec.json()
        assert body["scene"]["root"]["id"] == "Scene"
        assert body["cloud"]["count"] > 0
        assert len(body["depth_previews"]) == 4
        assert len(body["camera_poses"]) == 4

        for temp in (15, 85):
            r_cached = client.post("/api/reconstruct-cached", json={"temperature": temp})
            assert r_cached.status_code == 200
            assert r_cached.json()["temperature"] == temp

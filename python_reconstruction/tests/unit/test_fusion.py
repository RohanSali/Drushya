import numpy as np

from processing.fusion import fuse_frameset
from processing.helpers import calculate_intrinsics, depth_to_point_cloud


def test_depth_to_point_cloud_legacy_and_pixels():
    h, w = 24, 32
    depth = np.full((h, w), 2.0, dtype=np.float32)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 2] = 200
    k = calculate_intrinsics(w, h, 60.0)

    pts, cols = depth_to_point_cloud(depth, k, rgb_frame=rgb, stride=2)
    assert pts.shape == ((h // 2) * (w // 2), 3)
    assert cols.shape == pts.shape

    pts2, cols2, pix = depth_to_point_cloud(depth, k, rgb_frame=rgb, stride=2, return_pixels=True)
    assert np.allclose(pts, pts2)
    assert pix.shape == (len(pts), 2)
    assert pix.dtype == np.int32
    assert (pix[:, 0] >= 0).all() and (pix[:, 0] < w).all()
    assert (pix[:, 1] >= 0).all() and (pix[:, 1] < h).all()


def test_fuse_frameset_z_flip_and_provenance():
    h, w = 24, 32
    depth = np.full((h, w), 2.0, dtype=np.float32)
    rgb = np.full((h, w, 3), 128, dtype=np.uint8)
    frames = {
        0: {"frame_id": 1, "rgb": rgb, "depth": depth},
        1: {"frame_id": 1, "rgb": rgb, "depth": depth},
    }
    # Only camera 0 has metadata; camera 1 should be skipped cleanly.
    metadata = {
        0: {
            "position": {"x": 0.0, "y": 0.0, "z": 0.0},
            "right": {"x": 1.0, "y": 0.0, "z": 0.0},
            "up": {"x": 0.0, "y": 1.0, "z": 0.0},
            "forward": {"x": 0.0, "y": 0.0, "z": 1.0},
            "fov": 60.0,
        }
    }

    fused = fuse_frameset(frames, metadata, stride=2, max_depth=10.0)
    assert fused.points.shape == ((h // 2) * (w // 2), 3)
    assert fused.points.dtype == np.float32
    assert np.allclose(fused.points[:, 2], -2.0, atol=1e-4)
    assert fused.camera_ids.dtype == np.uint8
    assert (fused.camera_ids == 0).all()
    assert fused.pixels.shape == (len(fused.points), 2)
    assert 0 in fused.per_camera and 1 not in fused.per_camera

import numpy as np

from perception.config import PerceptionConfig
from perception.pipeline import ScenePerceptionPipeline
from processing.fusion import FusedCloud
from tools.synthetic_scene import compose, make_room, sample_box


def _fused(pts, cols):
    n = len(pts)
    return FusedCloud(
        points=pts,
        colors=cols,
        camera_ids=np.zeros(n, dtype=np.uint8),
        pixels=np.zeros((n, 2), dtype=np.int32),
        per_camera={},
    )


def test_tiny_cube_and_speckle_noise_filtered():
    pts, cols = compose(
        make_room((6.0, 6.0), 2.5),
        sample_box((0.0, 0.02, 0.0), (0.04, 0.04, 0.04), color=(0.9, 0.1, 0.1)),
        rng=np.random.default_rng(20),
    )
    rng = np.random.default_rng(21)
    speckle_pts = rng.uniform([-2.0, 0.2, -2.0], [2.0, 2.0, 2.0], size=(200, 3)).astype(np.float32)
    speckle_cols = rng.uniform(0.0, 1.0, size=(200, 3)).astype(np.float32)
    pts = np.vstack((pts, speckle_pts))
    cols = np.vstack((cols, speckle_cols))

    res = ScenePerceptionPipeline(PerceptionConfig()).process(_fused(pts, cols))
    assert len(res.object_detections) == 0


def test_cube_against_wall_still_detected():
    # Room west wall is at x = -3.0; place a 0.4 m cube flush against it at x = -2.75
    pts, cols = compose(
        make_room((6.0, 6.0), 2.5),
        sample_box((-2.75, 0.2, 0.0), (0.4, 0.4, 0.4), color=(0.8, 0.1, 0.1)),
        rng=np.random.default_rng(22),
    )
    res = ScenePerceptionPipeline(PerceptionConfig()).process(_fused(pts, cols))
    assert len(res.object_detections) == 1
    assert res.object_detections[0].kind == "cube"

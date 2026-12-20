import math
import numpy as np

from perception.config import PerceptionConfig
from perception.pipeline import ScenePerceptionPipeline
from perception.preprocess import voxelize
from perception.segmentation import segment_dominant_planes
from processing.fusion import FusedCloud
from tools.synthetic_scene import compose, make_room, sample_box, sample_floor


def _fused(pts, cols):
    n = len(pts)
    return FusedCloud(
        points=pts,
        colors=cols,
        camera_ids=np.zeros(n, dtype=np.uint8),
        pixels=np.zeros((n, 2), dtype=np.int32),
        per_camera={},
    )


def test_dominant_planes_horizontal_and_vertical():
    pts, cols = compose(make_room((6.0, 6.0), 2.5), rng=np.random.default_rng(1))
    cfg = PerceptionConfig()
    vox = voxelize(pts, cols, cfg.voxel_size)
    seg = segment_dominant_planes(vox, cfg)

    assert len(seg.surfaces) == 5  # 1 horizontal + 4 vertical, all generic 'cube'
    assert all(s.kind == "cube" and s.label == "cube" and s.is_surface for s in seg.surfaces)
    assert len(seg.horizontal_supports) == 1


def test_tilted_planar_surface_detected():
    # Build a tilted 3m x 2m ramp (30 deg around X) with no room at all
    u = np.linspace(-1.5, 1.5, 120, dtype=np.float32)
    v = np.linspace(-1.0, 1.0, 80, dtype=np.float32)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    ang = math.radians(30.0)
    pts = np.column_stack((
        uu.ravel(),
        1.0 + vv.ravel() * math.sin(ang),
        vv.ravel() * math.cos(ang),
    )).astype(np.float32)
    cols = np.full((len(pts), 3), 0.7, dtype=np.float32)

    cfg = PerceptionConfig()
    vox = voxelize(pts, cols, cfg.voxel_size)
    seg = segment_dominant_planes(vox, cfg)
    assert len(seg.surfaces) == 1
    assert seg.surfaces[0].rotation is not None
    assert seg.surfaces[0].kind == "cube"


def test_open_scene_with_no_walls_detects_objects():
    pts, cols = compose(
        sample_floor((6.0, 6.0), 0.0),
        sample_box((0.0, 0.25, 0.0), (0.5, 0.5, 0.5), color=(0.8, 0.1, 0.1)),
        rng=np.random.default_rng(3),
    )
    res = ScenePerceptionPipeline(PerceptionConfig()).process(_fused(pts, cols))
    assert len(res.surface_detections) == 1
    assert len(res.object_detections) == 1
    assert res.object_detections[0].kind == "cube"
    assert res.object_detections[0].label == "cube"

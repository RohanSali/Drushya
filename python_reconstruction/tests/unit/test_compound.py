import numpy as np

from perception.config import PerceptionConfig
from perception.pipeline import ScenePerceptionPipeline
from processing.fusion import FusedCloud
from scene.model import COMPOUND_PREFIX, GROUP
from tools.synthetic_scene import compose, make_room, make_table, sample_box


def _fused(pts, cols):
    n = len(pts)
    return FusedCloud(
        points=pts,
        colors=cols,
        camera_ids=np.zeros(n, dtype=np.uint8),
        pixels=np.zeros((n, 2), dtype=np.int32),
        per_camera={},
    )


def test_generic_compound_decomposition_of_multi_part_object():
    # A multi-part slab+posts object (synthetic table) is decomposed generically into compound_object
    pts, cols = compose(
        make_room((6.0, 6.0), 2.5),
        make_table(center_xz=(0.0, 0.0), top=(1.2, 0.05, 0.8), height=0.75),
        rng=np.random.default_rng(10),
    )
    res = ScenePerceptionPipeline(PerceptionConfig()).process(_fused(pts, cols))
    assert len(res.object_detections) == 1
    obj = res.object_detections[0]
    assert obj.kind == GROUP and obj.label == COMPOUND_PREFIX
    assert len(obj.children) == 5  # 1 slab + 4 legs, all basic primitives
    assert all(c.kind in ("cube", "cylinder", "sphere", "cone") for c in obj.children)


def test_object_on_slab_snaps_to_surface():
    pts, cols = compose(
        make_room((6.0, 6.0), 2.5),
        make_table(center_xz=(0.0, 0.0), top=(1.2, 0.05, 0.8), height=0.75, color=(0.6, 0.35, 0.2)),
        sample_box(center=(0.0, 0.87, 0.0), size=(0.24, 0.20, 0.24), color=(0.8, 0.1, 0.8)),
        rng=np.random.default_rng(12),
    )
    res = ScenePerceptionPipeline(PerceptionConfig()).process(_fused(pts, cols))
    compounds = [d for d in res.object_detections if d.kind == GROUP]
    cubes = [d for d in res.object_detections if d.kind == "cube"]
    assert len(compounds) == 1
    assert len(cubes) == 1

    # Highest flat slab inside the compound object
    slabs = [c for c in compounds[0].children if c.kind == "cube" and c.size[1] < 0.15]
    assert len(slabs) >= 1
    top_surface = max(float(s.center[1] + 0.5 * s.size[1]) for s in slabs)
    cube_bottom = float(cubes[0].center[1] - 0.5 * cubes[0].size[1])
    assert abs(cube_bottom - top_surface) <= 0.03

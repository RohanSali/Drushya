import re
import numpy as np
import pytest

from perception.config import PerceptionConfig
from perception.pipeline import ScenePerceptionPipeline
from processing.fusion import FusedCloud
from tracking.tracker import SceneTracker
from tools.synthetic_scene import (
    compose,
    make_room,
    make_table,
    sample_box,
    sample_cone,
    sample_cylinder,
    sample_sphere,
)


def _fused(pts, cols):
    n = len(pts)
    return FusedCloud(
        points=pts,
        colors=cols,
        camera_ids=np.zeros(n, dtype=np.uint8),
        pixels=np.zeros((n, 2), dtype=np.int32),
        per_camera={},
    )


@pytest.mark.parametrize(
    "case_name,part_fn,expected_id_re,expected_depth",
    [
        ("cube", lambda: sample_box((0.0, 0.2, 0.0), (0.4, 0.4, 0.4), color=(0.8, 0.15, 0.15)), r"^cube_\d{4}$", 1),
        ("box", lambda: sample_box((0.0, 0.15, 0.0), (0.8, 0.3, 0.5), yaw=0.4, color=(0.15, 0.8, 0.2)), r"^cube_\d{4}$", 1),
        ("sphere", lambda: sample_sphere((0.0, 0.25, 0.0), 0.25, color=(0.2, 0.5, 0.9)), r"^sphere_\d{4}$", 1),
        ("cylinder", lambda: sample_cylinder((0.0, 0.3, 0.0), 0.15, 0.6, color=(0.2, 0.85, 0.4)), r"^cylinder_\d{4}$", 1),
        ("cone", lambda: sample_cone((0.0, 0.3, 0.0), 0.25, 0.6, color=(0.9, 0.55, 0.1)), r"^cone_\d{4}$", 1),
        ("compound", lambda: make_table((0.0, 0.0), (1.2, 0.05, 0.8), 0.75, color=(0.6, 0.35, 0.2)), r"^compound_object_\d{4}$", 2),
    ],
)
def test_single_instance_end_to_end(case_name, part_fn, expected_id_re, expected_depth):
    cfg = PerceptionConfig()
    pipe = ScenePerceptionPipeline(cfg)
    tracker = SceneTracker(cfg)

    room = make_room((6.0, 6.0), 2.5)
    part = part_fn()

    ids_seen = []
    graphs = []
    for seed in range(4):
        pts, cols = compose(room, part, rng=np.random.default_rng(100 + seed))
        res = pipe.process(_fused(pts, cols))
        graph = tracker.update(res)
        graphs.append(graph)

        objs = [c for c in graph.root.children if not c.is_surface]
        if seed >= 1:
            assert len(objs) == 1, f"{case_name} pass {seed}: got {[o.id for o in objs]}"
            assert re.match(expected_id_re, objs[0].id)
            ids_seen.append(objs[0].id)

    assert len(set(ids_seen)) == 1
    assert graphs[-1].root.id == "Scene"
    assert graphs[-1].depth() == expected_depth

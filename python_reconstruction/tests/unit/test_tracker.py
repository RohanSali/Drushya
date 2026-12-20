import numpy as np

from perception.config import PerceptionConfig
from perception.pipeline import PerceptionResult
from scene.model import COMPOUND_PREFIX, Detection, GROUP, ROOT_ID
from tracking.tracker import SceneTracker


def _det(kind="cube", center=(0.0, 0.2, 0.0), size=(0.4, 0.4, 0.4), color=(0.8, 0.2, 0.2)):
    return Detection(
        kind=kind,
        label=kind,
        center=np.array(center, dtype=np.float64),
        size=np.array(size, dtype=np.float64),
        yaw=0.0,
        color=np.array(color, dtype=np.float32),
        confidence=0.9,
        point_count=100,
    )


def test_tentative_confirmation_and_occlusion_memory():
    cfg = PerceptionConfig(track_confirm_hits=2, track_max_misses=3)
    tracker = SceneTracker(cfg)

    g1 = tracker.update(PerceptionResult([], [_det()]))
    assert g1.root.id == ROOT_ID
    assert len(g1.root.children) == 0

    g2 = tracker.update(PerceptionResult([], [_det()]))
    assert len(g2.root.children) == 1
    assert g2.root.children[0].id == "cube_0001"
    assert g2.root.children[0].occluded is False

    for _ in range(3):
        g_miss = tracker.update(PerceptionResult([], []))
        assert len(g_miss.root.children) == 1
        assert g_miss.root.children[0].occluded is True

    g_gone = tracker.update(PerceptionResult([], []))
    assert len(g_gone.root.children) == 0


def test_tentative_seen_once_never_gets_id():
    cfg = PerceptionConfig(track_confirm_hits=2, track_max_misses=5)
    tracker = SceneTracker(cfg)

    tracker.update(PerceptionResult([], [_det()]))
    tracker.update(PerceptionResult([], []))
    g3 = tracker.update(PerceptionResult([], [_det()]))
    assert len(g3.root.children) == 0
    assert tracker.allocator.peek("cube") == 0


def test_hierarchical_agglomerative_grouping_multi_level():
    # Two touching cubes (gap 0) + a third cube 0.30 m away + a far sphere 3.0 m away
    # With levels=(0.06, 0.60):
    #   Level 1 (0.06): c1 + c2 -> compound_object_0001
    #   Level 2 (0.60): compound_object_0001 + c3 -> compound_object_0002
    #   Far sphere stays separate under Scene
    cfg = PerceptionConfig(track_confirm_hits=1, hierarchy_levels=(0.06, 0.60))
    tracker = SceneTracker(cfg)

    c1 = _det("cube", center=(0.0, 0.2, 0.0), size=(0.4, 0.4, 0.4))
    c2 = _det("cube", center=(0.0, 0.6, 0.0), size=(0.4, 0.4, 0.4))  # stacked on c1 (gap = 0)
    c3 = _det("cube", center=(0.7, 0.2, 0.0), size=(0.4, 0.4, 0.4))  # 0.3 m gap from c1
    s_far = _det("sphere", center=(3.5, 0.2, 0.0), size=(0.4, 0.4, 0.4))

    g1 = tracker.update(PerceptionResult([], [c1, c2, c3, s_far]))
    assert g1.root.id == "Scene"
    assert len(g1.root.children) == 2  # 1 nested compound group + 1 far sphere
    assert g1.depth() == 3             # Scene -> compound_0002 -> compound_0001 -> cube

    grp = next(c for c in g1.root.children if c.kind == GROUP)
    assert grp.label == COMPOUND_PREFIX
    assert grp.id.startswith("compound_object_")

    # Next update preserves the exact same hierarchical group IDs
    g2 = tracker.update(PerceptionResult([], [c1, c2, c3, s_far]))
    grp2 = next(c for c in g2.root.children if c.kind == GROUP)
    assert grp2.id == grp.id

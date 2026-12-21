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
    # 1. Two same-color touching cubes -> grouped into compound_object_0001
    # 2. Two different-color touching cubes with NO shared instance -> stay SEPARATE!
    # 3. Two different-color parts sharing the SAME semantic_instance -> grouped into compound_object!
    # 4. Two same-color touching parts with DIFFERENT semantic_instances -> stay SEPARATE!
    cfg = PerceptionConfig(track_confirm_hits=1, hierarchy_levels=(0.08,))
    tracker = SceneTracker(cfg)

    # Pair A: same red color, stacked (gap=0)
    a1 = _det("cube", center=(0.0, 0.2, 0.0), size=(0.4, 0.4, 0.4), color=(0.8, 0.2, 0.2))
    a2 = _det("cube", center=(0.0, 0.6, 0.0), size=(0.4, 0.4, 0.4), color=(0.8, 0.2, 0.2))
    # Pair B: touching, different colors (brown + purple), no shared semantic instance -> stay separate!
    b1 = _det("cube", center=(2.0, 0.2, 0.0), size=(0.4, 0.4, 0.4), color=(0.6, 0.35, 0.2))
    b2 = _det("cube", center=(2.0, 0.6, 0.0), size=(0.4, 0.4, 0.4), color=(0.75, 0.1, 0.75))
    # Pair C: different colors (dark + light), SAME semantic_instance=7 -> reunited into compound_object!
    c1 = _det("cube", center=(-2.0, 0.2, 0.0), size=(0.4, 0.4, 0.4), color=(0.1, 0.1, 0.1))
    c1.semantic_instance = 7
    c2 = _det("cylinder", center=(-2.0, 0.65, 0.0), size=(0.3, 0.4, 0.3), color=(0.9, 0.85, 0.2))
    c2.semantic_instance = 7
    # Pair D: same brown color, touching, DIFFERENT semantic_instances (10 vs 11) -> stay separate!
    d1 = _det("cube", center=(0.0, 0.2, 2.5), size=(0.4, 0.4, 0.4), color=(0.6, 0.35, 0.2))
    d1.semantic_instance = 10
    d2 = _det("cylinder", center=(0.0, 0.6, 2.5), size=(0.2, 0.4, 0.2), color=(0.6, 0.35, 0.2))
    d2.semantic_instance = 11

    g1 = tracker.update(PerceptionResult([], [a1, a2, b1, b2, c1, c2, d1, d2]))
    assert g1.root.id == "Scene"
    # Expected under Scene: Pair A (1 group) + Pair B (2 leaves) + Pair C (1 group) + Pair D (2 leaves) = 6
    assert len(g1.root.children) == 6
    groups = [c for c in g1.root.children if c.kind == GROUP]
    assert len(groups) == 2
    assert all(g.label == COMPOUND_PREFIX and g.id.startswith("compound_object_") for g in groups)

    # Next update preserves the exact same hierarchical group IDs
    g2 = tracker.update(PerceptionResult([], [a1, a2, b1, b2, c1, c2, d1, d2]))
    groups2 = [c for c in g2.root.children if c.kind == GROUP]
    assert {g.id for g in groups2} == {g.id for g in groups}

import json
import math
import numpy as np

from scene.ids import IdAllocator
from scene.model import (
    COMPOUND_PREFIX,
    GROUP,
    ROOT_ID,
    SceneGraph,
    SceneNode,
    canonicalize_box_yaw,
    recompute_group_bounds,
)


def test_id_allocator_uniqueness_and_prefixes():
    alloc = IdAllocator()
    assert alloc.next("Cube") == "cube_0001"
    assert alloc.next("cube") == "cube_0002"
    assert alloc.next(COMPOUND_PREFIX) == "compound_object_0001"
    assert alloc.peek("cube") == 2
    assert alloc.peek("sphere") == 0
    alloc.reset()
    assert alloc.next("cube") == "cube_0001"


def test_nested_scene_graph_and_json_roundtrip(tmp_path):
    part1 = SceneNode(
        id="cylinder_0001",
        kind="cylinder",
        label="cylinder",
        center=[0.0, 0.35, 0.0],
        size=[0.06, 0.70, 0.06],
        parent_id="compound_object_0001",
    )
    part2 = SceneNode(
        id="cube_0001",
        kind="cube",
        label="cube",
        center=[0.5, 0.725, 0.3],
        size=[1.2, 0.05, 0.8],
        parent_id="compound_object_0001",
    )
    compound = SceneNode(
        id="compound_object_0001",
        kind=GROUP,
        label=COMPOUND_PREFIX,
        center=[0.0, 0.0, 0.0],
        size=[1.0, 1.0, 1.0],
        children=[part2, part1],
        parent_id=ROOT_ID,
    )
    recompute_group_bounds(compound)
    root = SceneNode(
        id=ROOT_ID,
        kind=GROUP,
        label=ROOT_ID,
        center=[0.0, 1.0, 0.0],
        size=[6.0, 2.0, 6.0],
        children=[compound],
    )
    graph = SceneGraph(root=root, version=3)

    assert graph.root.id == "Scene"
    assert graph.depth() == 2
    assert graph.find("cylinder_0001") is part1
    assert graph.parent_of("cylinder_0001") is compound
    assert graph.parent_of("compound_object_0001") is root
    assert len(graph.leaves()) == 2

    out = tmp_path / "scene.json"
    graph.save_json(out)
    loaded = SceneGraph.from_dict(json.loads(out.read_text(encoding="utf-8")))
    assert loaded.version == 3
    assert loaded.depth() == 2
    assert loaded.find("cylinder_0001").parent_id == "compound_object_0001"


def test_canonicalize_box_yaw_swaps_sizes():
    size = np.array([1.0, 0.5, 0.4])
    y_c, s_c = canonicalize_box_yaw(math.radians(90.0), size)
    assert abs(y_c) < 1e-6
    assert np.allclose(s_c, [0.4, 0.5, 1.0])

    y_c2, s_c2 = canonicalize_box_yaw(math.radians(30.0), size)
    assert math.isclose(y_c2, math.radians(30.0), abs_tol=1e-6)
    assert np.allclose(s_c2, size)

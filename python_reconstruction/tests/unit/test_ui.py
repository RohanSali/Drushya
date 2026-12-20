import cv2
import numpy as np

from cameras.display import CLOUD_BG
from scene.model import COMPOUND_PREFIX, GROUP, ROOT_ID, SceneGraph, SceneNode
from ui.dashboard import Dashboard
from ui.hierarchy import HierarchyPanel, UIState, flatten
from world.renderer import WorldRenderer


def _sample_graph():
    part_b = SceneNode(
        id="cylinder_0001",
        kind="cylinder",
        label="cylinder",
        center=[0.4, 0.35, 0.3],
        size=[0.06, 0.7, 0.06],
        color=[0.6, 0.35, 0.2],
    )
    part_a = SceneNode(
        id="cube_0001",
        kind="cube",
        label="cube",
        center=[0.0, 0.725, 0.0],
        size=[1.2, 0.05, 0.8],
        color=[0.6, 0.35, 0.2],
    )
    compound = SceneNode(
        id="compound_object_0001",
        kind=GROUP,
        label=COMPOUND_PREFIX,
        center=[0.0, 0.375, 0.0],
        size=[1.2, 0.75, 0.8],
        color=[0.6, 0.35, 0.2],
        children=[part_a, part_b],
    )
    cube = SceneNode(
        id="cube_0002",
        kind="cube",
        label="cube",
        center=[1.5, 0.2, 0.0],
        size=[0.4, 0.4, 0.4],
        color=[0.9, 0.1, 0.1],
    )
    root = SceneNode(
        id=ROOT_ID,
        kind=GROUP,
        label=ROOT_ID,
        center=[0.0, 0.5, 0.0],
        size=[4.0, 1.0, 4.0],
        children=[compound, cube],
    )
    return SceneGraph(root=root, version=1)


def test_flatten_and_hide_group():
    graph = _sample_graph()
    ui = UIState()
    rows = flatten(graph, ui)
    assert [r.node.id for r in rows] == ["Scene", "compound_object_0001", "cube_0001", "cylinder_0001", "cube_0002"]
    assert all(r.effectively_visible for r in rows)

    ui.collapsed.add("compound_object_0001")
    rows_col = flatten(graph, ui)
    assert [r.node.id for r in rows_col] == ["Scene", "compound_object_0001", "cube_0002"]

    ui.collapsed.clear()
    panel = HierarchyPanel(0, 0, 770, 400)
    # Row 1 is compound_object_0001 (depth 1 -> x0 = 10 + 16 = 26; eye is at x0+18 = 44)
    panel.on_mouse(cv2.EVENT_LBUTTONDOWN, 44, 34 + 22 + 10, 0, graph, ui)
    assert "compound_object_0001" in ui.hidden
    rows_hid = flatten(graph, ui)
    by_id = {r.node.id: r for r in rows_hid}
    assert by_id["compound_object_0001"].effectively_visible is False
    assert by_id["cube_0001"].effectively_visible is False
    assert by_id["cube_0002"].effectively_visible is True

    # Select cube_0002 via click on text area (row 4)
    panel.on_mouse(cv2.EVENT_LBUTTONDOWN, 120, 34 + 4 * 22 + 10, 0, graph, ui)
    assert ui.selected == "cube_0002"

    # Key 'u' unhides all
    panel.on_key(ord("u"), graph, ui)
    assert len(ui.hidden) == 0


def test_world_renderer_draws_and_hides():
    graph = _sample_graph()
    ui = UIState()
    renderer = WorldRenderer()
    view = {"yaw": 42.0, "pitch": 25.0, "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}

    img = renderer.render(graph, ui, view, 640, 400)
    assert img.shape == (400, 640, 3)
    body = img[35:-40, 10:-60]
    red_mask = (body[:, :, 2] > 120) & (body[:, :, 1] < 60) & (body[:, :, 0] < 60)
    assert np.any(red_mask)

    ui.hidden.add("cube_0002")
    img2 = renderer.render(graph, ui, view, 640, 400)
    body2 = img2[35:-40, 10:-60]
    red_mask2 = (body2[:, :, 2] > 120) & (body2[:, :, 1] < 60) & (body2[:, :, 0] < 60)
    assert not np.any(red_mask2)
    assert np.any(body2 != CLOUD_BG[0])

    ui.hidden.add("Scene")
    img3 = renderer.render(graph, ui, view, 640, 400)
    body3 = img3[35:-40, 10:-60]
    is_colored = (body3[:, :, 0] != body3[:, :, 1]) | (body3[:, :, 1] != body3[:, :, 2])
    assert not np.any(is_colored)


def test_dashboard_compose_empty_live_data():
    dash = Dashboard(1280, 720)
    img = dash.compose({}, None, {})
    assert img.shape == (720, 1280, 3)


def test_unmounted_3d_reconstruction_mode():
    from app.runtime import DrushyaRuntime

    rt = DrushyaRuntime(mount_3d_reconstruction=False)
    assert rt.stats()["reconstruction_mounted"] is False
    assert rt._semantic_worker is None
    assert rt._perception_worker._pipeline is None
    assert rt._perception_worker._tracker is None

    dash = Dashboard(1280, 720)
    img = dash.compose({}, None, rt.stats())
    assert img.shape == (720, 1280, 3)

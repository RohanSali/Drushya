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


def test_reconnect_clears_old_output_and_resets_tracker():
    from app.runtime import DrushyaRuntime, PipelineOutput

    rt = DrushyaRuntime(mount_3d_reconstruction=True)
    rt._output.set(
        PipelineOutput(seq=5, sync_id=5, complete=True, skew_ms=1.0, fused=None, scene=_sample_graph())
    )
    assert rt.output() is not None
    rt.on_connect()
    assert rt.output() is None
    assert rt._perception_worker._reset_requested.is_set()


def test_complexity_temperature_bar_ui_and_runtime_binding():
    from app.runtime import DrushyaRuntime
    from perception.config import PerceptionConfig, complexity_mode_label

    # Verify config temperature profile monotonic behavior at 0, 50, 100
    c0 = PerceptionConfig.from_temperature(0)
    c50 = PerceptionConfig.from_temperature(50)
    c100 = PerceptionConfig.from_temperature(100)
    assert c0.complexity_temperature == 0 and complexity_mode_label(0) == "Simple"
    assert c50.complexity_temperature == 50 and complexity_mode_label(50) == "Balanced"
    assert c100.complexity_temperature == 100 and complexity_mode_label(100) == "Complex"
    assert c0.semantic_cuts_enabled is False
    assert c50.semantic_cuts_enabled is True and c100.semantic_cuts_enabled is True
    assert c0.color_merge_delta_e > c50.color_merge_delta_e > c100.color_merge_delta_e
    assert c0.voxel_size > c50.voxel_size > c100.voxel_size
    assert c0.object_min_extent > c50.object_min_extent > c100.object_min_extent
    assert c0.decompose_residual > c50.decompose_residual > c100.decompose_residual
    assert (
        c0.object_min_voxels * (c0.voxel_size ** 2)
        > c50.object_min_voxels * (c50.voxel_size ** 2)
        > c100.object_min_voxels * (c100.voxel_size ** 2)
    )
    assert c0.hollow_fill_threshold < c50.hollow_fill_threshold < c100.hollow_fill_threshold
    assert c0.consolidate_gap > c50.consolidate_gap > c100.consolidate_gap

    # Verify interactive slider mouse drag, double-click reset, keyboard shortcuts, and live runtime binding
    rt = DrushyaRuntime(mount_3d_reconstruction=True)
    dash = Dashboard(
        1540,
        800,
        initial_temperature=rt.complexity_temperature,
        on_temperature_change=rt.set_complexity_temperature,
    )
    assert dash.temperature == 50
    x0, x1, cy, _ = dash._slider_geometry()

    # Click left end -> 0
    dash.on_mouse(cv2.EVENT_LBUTTONDOWN, x0, cy, 0, None)
    dash.on_mouse(cv2.EVENT_LBUTTONUP, x0, cy, 0, None)
    assert dash.temperature == 0
    assert rt.complexity_temperature == 0

    # Drag to right end -> 100
    dash.on_mouse(cv2.EVENT_LBUTTONDOWN, x0, cy, 0, None)
    dash.on_mouse(cv2.EVENT_MOUSEMOVE, x1, cy, 0, None)
    dash.on_mouse(cv2.EVENT_LBUTTONUP, x1, cy, 0, None)
    assert dash.temperature == 100
    assert rt.complexity_temperature == 100

    # Double-click resets to 50
    dash.on_mouse(cv2.EVENT_LBUTTONDBLCLK, x1, cy, 0, None)
    assert dash.temperature == 50
    assert rt.complexity_temperature == 50

    # Keyboard shortcuts: [ (-5), ] (+5), 5 (reset 50)
    dash.on_key(ord("["), None)
    assert dash.temperature == 45 and rt.complexity_temperature == 45
    dash.on_key(ord("]"), None)
    assert dash.temperature == 50 and rt.complexity_temperature == 50
    dash.on_key(ord("]"), None)
    dash.on_key(ord("5"), None)
    assert dash.temperature == 50 and rt.complexity_temperature == 50

    # Dashboard renders cleanly with the temperature bar visible
    img = dash.compose({}, None, rt.stats())
    assert img.shape == (800, 1540, 3)

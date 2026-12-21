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


def test_perspective_sparse_ground_plane_and_floating_cube_sides_only():
    # Reproduce the 4-frustum open ground plane (sparse far out, 4 corner gaps)
    # plus a floating 1m cube seen only from its 4 vertical sides (no top/bottom).
    xs, zs = np.meshgrid(
        np.linspace(-9.0, 9.0, 220, dtype=np.float32),
        np.linspace(-9.0, 9.0, 220, dtype=np.float32),
        indexing="ij",
    )
    gx, gz = xs.ravel(), zs.ravel()
    # Keep only 4 perspective frustum wedges (|x| >= 0.45*|z| or |z| >= 0.45*|x|)
    in_frustum = (np.abs(gx) <= 1.2 * np.abs(gz) + 1.0) ^ (np.abs(gz) <= 1.2 * np.abs(gx) + 1.0)
    in_frustum |= (np.hypot(gx, gz) < 2.5)
    g_pts = np.column_stack((gx[in_frustum], np.zeros(in_frustum.sum(), dtype=np.float32), gz[in_frustum]))
    g_cols = np.full((len(g_pts), 3), 0.92, dtype=np.float32)

    # Floating 1m purple cube at y=1.0 (bottom at y=0.5), ONLY 4 vertical sides visible
    c_pts, c_cols, _ = sample_box(
        center=(0.0, 1.0, 0.0),
        size=(1.0, 1.0, 1.0),
        color=(0.65, 0.1, 0.65),
        spacing=0.015,
        skip_faces=("+y", "-y"),
    )

    pts = np.vstack((g_pts, c_pts)).astype(np.float32)
    cols = np.vstack((g_cols, c_cols)).astype(np.float32)

    res = ScenePerceptionPipeline(PerceptionConfig()).process(_fused(pts, cols))
    # Exactly 1 ground plane surface, zero jagged corner fragments
    assert len(res.surface_detections) == 1
    assert res.surface_detections[0].kind == "cube"
    # Exactly 1 solid floating cube (NOT split into 4 thin walls, NOT snapped to y=0)
    assert len(res.object_detections) == 1
    cube = res.object_detections[0]
    assert cube.kind == "cube"
    assert not cube.children
    assert np.allclose(cube.center, [0.0, 1.0, 0.0], atol=0.04)
    assert np.allclose(cube.size, [1.0, 1.0, 1.0], atol=0.04)


def test_complex_furnished_room_no_phantom_slabs_or_wall_stickers():
    from tools.synthetic_scene import make_table, sample_cylinder

    # Large 10m x 10m room with dining table, sofa, kitchen island, ottoman, and a flat wall poster
    vps = (
        np.array([-4.0, 2.2, -4.0], dtype=np.float32),
        np.array([4.0, 2.2, -4.0], dtype=np.float32),
        np.array([4.0, 2.2, 4.0], dtype=np.float32),
        np.array([-4.0, 2.2, 4.0], dtype=np.float32),
    )
    pts, cols = compose(
        make_room((10.0, 10.0), 3.0, spacing=0.03),
        make_table(center_xz=(0.0, 0.0), top=(1.4, 0.08, 0.9), height=0.78, color=(0.65, 0.42, 0.25)),
        sample_box((-2.8, 0.45, -1.5), (1.8, 0.90, 0.85), color=(0.35, 0.65, 0.58)),  # sofa
        sample_box((2.5, 0.48, -1.8), (2.0, 0.96, 0.90), color=(0.82, 0.82, 0.84)),   # kitchen island
        sample_cylinder((-3.2, 0.25, 0.2), 0.35, 0.50, color=(0.80, 0.65, 0.20)),     # ottoman
        sample_box((0.0, 1.6, -4.96), (1.0, 0.7, 0.02), color=(0.2, 0.2, 0.25)),      # flat wall poster
        rng=np.random.default_rng(77),
        viewpoints=vps,
    )
    res = ScenePerceptionPipeline(PerceptionConfig()).process(_fused(pts, cols))
    # Strictly 5 dominant surfaces (floor + 4 walls), zero phantom mid-room slabs!
    assert len(res.surface_detections) == 5
    # 4 real furniture objects (table, sofa, kitchen island, ottoman); wall poster dropped!
    assert len(res.object_detections) == 4
    groups = [d for d in res.object_detections if d.children]
    assert len(groups) == 1
    assert len(groups[0].children) == 5  # table top + 4 legs cleanly grouped!

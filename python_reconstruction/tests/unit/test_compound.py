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


def test_thick_shadowed_slab_produces_no_ghost_rim_slivers():
    # Thick 0.11 m slab with darker shadowed underside rim + 4 legs
    # Must produce 1 clean compound_object with 5 parts (1 slab + 4 legs), zero slivers!
    room = make_room((6.0, 6.0), 2.5)
    tbl_pts, tbl_cols, tbl_nrm = make_table(
        center_xz=(0.0, 0.0), top=(1.2, 0.11, 0.8), height=0.80, color=(0.70, 0.40, 0.24)
    )
    # Darken the bottom 4 cm of the tabletop rim AND the lower half of all 4 legs
    # (0.30x brightness) to simulate harsh cast shadows across legs & underside.
    under_rim = (tbl_pts[:, 1] >= 0.68) & (tbl_pts[:, 1] <= 0.73)
    lower_legs = tbl_pts[:, 1] < 0.35
    tbl_cols[under_rim] *= 0.45
    tbl_cols[lower_legs] *= 0.30

    pts, cols = compose(room, (tbl_pts, tbl_cols, tbl_nrm), rng=np.random.default_rng(33))
    res = ScenePerceptionPipeline(PerceptionConfig()).process(_fused(pts, cols))
    assert len(res.object_detections) == 1
    obj = res.object_detections[0]
    assert obj.kind == GROUP and obj.label == COMPOUND_PREFIX
    assert len(obj.children) == 5, f"Expected 5 parts (1 slab + 4 intact legs), got {len(obj.children)}"
    # Tabletop thickness must remain accurate (~0.11 m), not eat down into the legs!
    slabs = [c for c in obj.children if c.kind == "cube" and min(c.size[0], c.size[2]) > 0.5]
    assert len(slabs) == 1
    assert slabs[0].size[1] < 0.16


def test_resting_distinct_object_stays_separate_in_scene_graph():
    from tracking.tracker import SceneTracker

    cfg = PerceptionConfig(track_confirm_hits=1)
    pipe = ScenePerceptionPipeline(cfg)
    tracker = SceneTracker(cfg)

    pts, cols = compose(
        make_room((6.0, 6.0), 2.5),
        make_table(center_xz=(0.0, 0.0), top=(1.2, 0.08, 0.8), height=0.75, color=(0.65, 0.38, 0.22)),
        sample_box(center=(0.0, 0.85, 0.0), size=(0.24, 0.20, 0.24), color=(0.75, 0.10, 0.75)),
        rng=np.random.default_rng(44),
    )
    res = pipe.process(_fused(pts, cols))
    graph = tracker.update(res)
    top_objs = [c for c in graph.root.children if not c.is_surface]
    # The purple cube and brown compound object must be TWO separate siblings under Scene!
    assert len(top_objs) == 2
    kinds = sorted(o.kind for o in top_objs)
    assert kinds == ["cube", "group"]
    # Tabletop height must stay thin (~0.08 m), NOT stretch up to the purple cube!
    group = next(o for o in top_objs if o.kind == "group")
    slabs = [c for c in group.children if c.kind == "cube" and min(c.size[0], c.size[2]) > 0.5]
    assert len(slabs) == 1
    assert slabs[0].size[1] < 0.16


def test_coarse_yolo_table_mask_covering_resting_cube_still_separates_both():
    from perception.semantics import SemanticResult
    from tracking.tracker import SceneTracker

    cfg = PerceptionConfig(track_confirm_hits=1)
    pipe = ScenePerceptionPipeline(cfg)
    tracker = SceneTracker(cfg)

    pts, cols = compose(
        make_room((6.0, 6.0), 2.5),
        make_table(center_xz=(0.0, 0.0), top=(1.2, 0.08, 0.8), height=0.75, color=(0.65, 0.38, 0.22)),
        sample_box(center=(0.0, 0.85, 0.0), size=(0.24, 0.20, 0.24), color=(0.75, 0.10, 0.75)),
        rng=np.random.default_rng(45),
    )
    n = len(pts)
    # Give every point pixel (5, 5) on cam 0 and cover it with a coarse 2D "table" mask
    # (simulates YOLO painting both the table and the cube on top of it as "table")
    fused = FusedCloud(
        points=pts,
        colors=cols,
        camera_ids=np.zeros(n, dtype=np.uint8),
        pixels=np.full((n, 2), 5, dtype=np.int32),
        per_camera={},
    )
    coarse_mask = np.ones((20, 20), dtype=bool)
    sem = SemanticResult(sync_id=1, created_at=0.0, masks={0: [("table", 0.9, coarse_mask)]})

    res = pipe.process(fused, semantic=sem)
    graph = tracker.update(res)
    top_objs = [c for c in graph.root.children if not c.is_surface]
    assert len(top_objs) == 2
    kinds = sorted(o.kind for o in top_objs)
    assert kinds == ["cube", "group"]


def test_chair_with_shadowed_legs_decomposes_cleanly():
    from tools.synthetic_scene import sample_cylinder

    room = make_room((6.0, 6.0), 2.5)
    parts = [
        sample_box((0.0, 0.44, 0.0), (0.48, 0.05, 0.46), color=(0.65, 0.40, 0.22)),      # seat
        sample_box((0.0, 0.72, -0.21), (0.48, 0.50, 0.04), color=(0.65, 0.40, 0.22)),    # backrest
    ]
    parts += [
        sample_cylinder((sx, 0.21, sz), 0.025, 0.42, color=(0.65, 0.40, 0.22))
        for sx in (-0.20, 0.20)
        for sz in (-0.19, 0.19)
    ]
    cp = np.vstack([p[0] for p in parts])
    cc = np.vstack([p[1] for p in parts])
    cn = np.vstack([p[2] for p in parts])
    cc[cp[:, 1] < 0.22] *= 0.30  # harsh shadow on lower half of legs

    pts, cols = compose(room, (cp, cc, cn), rng=np.random.default_rng(99))
    res = ScenePerceptionPipeline(PerceptionConfig()).process(_fused(pts, cols))
    assert len(res.object_detections) == 1
    obj = res.object_detections[0]
    assert obj.kind == GROUP and obj.label == COMPOUND_PREFIX
    # Seat + backrest + 4 legs = 6 parts
    assert len(obj.children) == 6, f"Expected 6 chair parts (seat + backrest + 4 legs), got {len(obj.children)}"


def test_partially_observed_corner_cubes_never_shatter():
    # Corner cubes seen from only 1-2 vertical faces + top must remain clean solid cubes
    room = make_room((6.0, 6.0), 2.5)
    c1 = sample_box((-2.6, 0.15, -2.6), (0.30, 0.30, 0.30), color=(0.68, 0.08, 0.64), skip_faces=("-x", "-z", "-y"))
    c2 = sample_box((2.6, 0.15, -2.6), (0.30, 0.30, 0.30), color=(0.68, 0.08, 0.64), skip_faces=("+x", "-z", "-x", "-y"))
    pts, cols = compose(room, c1, c2, rng=np.random.default_rng(55))
    res = ScenePerceptionPipeline(PerceptionConfig()).process(_fused(pts, cols))
    assert len(res.object_detections) == 2
    for det in res.object_detections:
        assert det.kind == "cube" and not det.children, f"Corner cube shattered into {det.kind} ({len(det.children)} children)"
        assert np.all(det.size >= 0.22) and np.all(det.size <= 0.38)


def test_floating_pink_cube_on_white_plane_no_phantom_cylinder():
    from tools.synthetic_scene import sample_floor

    # Reproduces the exact user test scene: white open plane + floating pink cube viewed by 4 mid-height cameras
    vps = (
        np.array([-3.0, 1.0, 0.0], dtype=np.float32),
        np.array([3.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, -3.0], dtype=np.float32),
        np.array([0.0, 1.0, 3.0], dtype=np.float32),
    )
    plane = sample_floor((10.0, 10.0), y=0.0, color=(0.95, 0.95, 0.95), spacing=0.03)
    cube = sample_box((0.0, 0.85, 0.0), (0.90, 0.90, 0.90), color=(0.68, 0.08, 0.64), skip_faces=("-y",))
    pts, cols = compose(plane, cube, rng=np.random.default_rng(66), viewpoints=vps)
    res = ScenePerceptionPipeline(PerceptionConfig()).process(_fused(pts, cols))
    assert len(res.surface_detections) == 1
    assert len(res.object_detections) == 1
    det = res.object_detections[0]
    assert det.kind == "cube" and not det.children, f"Expected single solid cube, got {det.kind} with {len(det.children)} children"


def test_blue_skybox_shadowed_table_legs_stay_4_intact_cylinders():
    # Simulates Unity directional sunlight + cool blue skybox ambient shadow on lower legs
    room = make_room((6.0, 6.0), 2.5)
    tbl_pts, tbl_cols, tbl_nrm = make_table(
        center_xz=(0.0, 0.0), top=(1.2, 0.08, 0.8), height=0.80, color=(0.72, 0.42, 0.28), leg_shape="cylinder"
    )
    lower_legs = tbl_pts[:, 1] < 0.38
    tbl_cols[lower_legs] = np.array([0.22, 0.14, 0.13], dtype=np.float32)  # cool skybox shadow

    pts, cols = compose(room, (tbl_pts, tbl_cols, tbl_nrm), rng=np.random.default_rng(77))
    res = ScenePerceptionPipeline(PerceptionConfig()).process(_fused(pts, cols))
    assert len(res.object_detections) == 1
    obj = res.object_detections[0]
    assert obj.kind == GROUP and len(obj.children) == 5, f"Expected 5 parts (1 top + 4 intact legs), got {len(obj.children)}"
    cyls = [c for c in obj.children if c.kind == "cylinder"]
    assert len(cyls) == 4


def test_dining_table_and_touching_same_wood_chairs_no_giant_cylinder():
    from tools.synthetic_scene import sample_cylinder

    room = make_room((8.0, 8.0), 2.8, spacing=0.03)
    wood = (0.68, 0.45, 0.26)
    table = make_table(center_xz=(0.0, 0.0), top=(1.4, 0.07, 0.9), height=0.76, color=wood)

    # Place 2 wooden chairs right next to the table (almost touching, same wood color)
    def _chair(cx, cz, back_dz):
        parts = [
            sample_box((cx, 0.44, cz), (0.45, 0.05, 0.45), color=wood),
            sample_box((cx, 0.72, cz + back_dz), (0.45, 0.50, 0.04), color=wood),
        ]
        parts += [
            sample_cylinder((cx + sx, 0.21, cz + sz), 0.025, 0.42, color=wood)
            for sx in (-0.19, 0.19)
            for sz in (-0.19, 0.19)
        ]
        return (
            np.vstack([p[0] for p in parts]),
            np.vstack([p[1] for p in parts]),
            np.vstack([p[2] for p in parts]),
        )

    c1 = _chair(0.0, -0.72, -0.20)
    c2 = _chair(0.0, 0.72, 0.20)
    pts, cols = compose(room, table, c1, c2, rng=np.random.default_rng(88))
    res = ScenePerceptionPipeline(PerceptionConfig()).process(_fused(pts, cols))

    # Must NEVER produce a giant cylinder (>0.5 m diameter) swallowing the dining set!
    def _all_leaves(dets):
        out = []
        for d in dets:
            if d.children:
                out.extend(_all_leaves(d.children))
            else:
                out.append(d)
        return out

    leaves = _all_leaves(res.object_detections)
    giant_cyls = [l for l in leaves if l.kind == "cylinder" and max(l.size[0], l.size[2]) > 0.50]
    assert not giant_cyls, f"Unexpected giant cylinder(s): {[c.size.tolist() for c in giant_cyls]}"


def test_same_color_or_seam_bridged_cube_on_tabletop_never_stretches_tabletop():
    from tracking.tracker import SceneTracker

    # Even if a cube resting on top of a tabletop shares the EXACT SAME material color
    # (or is bridged via JPEG seam blur) and even if legs are detached, the tabletop must
    # stay thin (~0.10 m) and the resting cube must be reconstructed separately!
    cfg = PerceptionConfig(track_confirm_hits=1)
    pipe = ScenePerceptionPipeline(cfg)
    tracker = SceneTracker(cfg)

    room = make_room((10.0, 10.0), 4.0, spacing=0.03)
    wood = (0.70, 0.40, 0.24)
    table = make_table(center_xz=(0.0, 0.0), top=(2.0, 0.10, 1.2), height=1.05, leg=0.15, color=wood, leg_shape="cylinder")
    cube_on_top = sample_box(center=(0.0, 1.20, 0.0), size=(0.30, 0.30, 0.30), color=wood)

    vps = (
        np.array([-4.5, 2.8, 0.0], dtype=np.float32),
        np.array([4.5, 2.8, 0.0], dtype=np.float32),
        np.array([0.0, 2.8, -4.5], dtype=np.float32),
        np.array([0.0, 2.8, 4.5], dtype=np.float32),
    )
    pts, cols = compose(room, table, cube_on_top, rng=np.random.default_rng(123), viewpoints=vps)
    res = pipe.process(_fused(pts, cols))
    graph = tracker.update(res)

    top_objs = [c for c in graph.root.children if not c.is_surface]
    assert len(top_objs) == 2, f"Expected separate table + resting cube, got {[(o.id, o.kind) for o in top_objs]}"
    grp = next(o for o in top_objs if o.kind == GROUP)
    cb = next(o for o in top_objs if o.kind == "cube")

    slabs = [c for c in grp.children if c.kind == "cube" and min(c.size[0], c.size[2]) > 0.8]
    assert len(slabs) == 1
    assert slabs[0].size[1] < 0.16, f"Tabletop height stretched to {slabs[0].size[1]:.2f} m!"
    assert np.allclose(cb.size, [0.30, 0.30, 0.30], atol=0.06)


def test_isotropic_2d_downsampling_preserves_distant_objects_on_million_point_cloud():
    from perception.pipeline import _downsample_cloud_isotropically

    # Simulate a 640x480 x 4 camera (1,228,800-pt) row-major cloud with an object at 8 m distance
    w, h = 640, 480
    uu, vv = np.meshgrid(np.arange(w, dtype=np.int32), np.arange(h, dtype=np.int32))
    pix_1cam = np.column_stack((uu.ravel(), vv.ravel()))
    pixels = np.vstack([pix_1cam] * 4)
    cam_ids = np.repeat(np.arange(4, dtype=np.uint8), w * h)
    # 1.2 cm/pixel grid at 8 m distance
    pts_1cam = np.column_stack((
        (uu.ravel() - w / 2) * 0.012,
        (vv.ravel() - h / 2) * 0.012 + 1.5,
        np.full(w * h, 8.0, dtype=np.float32),
    )).astype(np.float32)
    points = np.vstack([pts_1cam] * 4)
    colors = np.full((len(points), 3), 0.5, dtype=np.float32)

    fused = FusedCloud(points=points, colors=colors, camera_ids=cam_ids, pixels=pixels, per_camera={})
    ds = _downsample_cloud_isotropically(fused)
    assert len(ds.points) == (w // 2) * (h // 2) * 4
    # Horizontal & vertical spacing on cam 0 must both be 2 * 1.2 = 2.4 cm (< 3 cm voxel size!)
    c0_pix = ds.pixels[ds.camera_ids == 0]
    row0_u = np.sort(c0_pix[c0_pix[:, 1] == 0, 0])
    col0_v = np.sort(c0_pix[c0_pix[:, 0] == 0, 1])
    assert int(np.median(np.diff(row0_u))) == 2
    assert int(np.median(np.diff(col0_v))) == 2


def test_simple_and_complex_scenes_across_temperature_regimes():
    from tools.synthetic_scene import sample_cylinder

    # 1. Simple scene with heavily shaded purple cube on top of table + corner cube:
    #    At Simple (10) and Balanced (50), the shaded purple cube MUST remain ONE single cube!
    room = make_room((6.0, 6.0), 2.5)
    tbl = make_table(center_xz=(0.0, 0.0), top=(1.2, 0.08, 0.8), height=0.75, color=(0.68, 0.38, 0.22), leg_shape="cylinder")
    ct_pts, ct_cols, ct_nrm = sample_box(center=(0.0, 0.90, 0.0), size=(0.30, 0.30, 0.30), color=(0.82, 0.08, 0.78))
    # Harsh skybox shadow on two sides of the purple cube
    ct_cols[ct_pts[:, 0] > 0.12] = np.array([0.16, 0.05, 0.22], dtype=np.float32)
    ct_cols[ct_pts[:, 2] > 0.12] = np.array([0.10, 0.02, 0.14], dtype=np.float32)
    c_corner = sample_box(center=(-2.5, 0.15, -2.5), size=(0.30, 0.30, 0.30), color=(0.68, 0.08, 0.64), skip_faces=("-x", "-z", "-y"))
    pts, cols = compose(room, tbl, (ct_pts, ct_cols, ct_nrm), c_corner, rng=np.random.default_rng(202))

    for temp in (10, 50):
        cfg = PerceptionConfig.from_temperature(temp)
        res = ScenePerceptionPipeline(cfg).process(_fused(pts, cols))
        groups = [d for d in res.object_detections if d.kind == GROUP]
        cubes = [d for d in res.object_detections if d.kind == "cube"]
        assert len(groups) == 1, f"temp={temp}: expected 1 compound table, got {len(groups)}"
        assert len(groups[0].children) == 5, f"temp={temp}: expected 5 table parts, got {len(groups[0].children)}"
        assert len(cubes) == 2, f"temp={temp}: expected 2 intact purple cubes (not fragmented!), got {len(cubes)}"

    # 2. Complex furnished scene with L-shaped sofa, chair, and small 12 cm table vase:
    #    High complexity (95) must produce strictly more structural detail than Low complexity (10)!
    sofa_parts = [
        sample_box((-1.8, 0.22, -1.2), (1.8, 0.44, 0.85), color=(0.32, 0.66, 0.56)),  # seat base
        sample_box((-1.8, 0.66, -1.52), (1.8, 0.44, 0.20), color=(0.28, 0.58, 0.49)), # backrest
        sample_box((-2.60, 0.56, -1.2), (0.20, 0.24, 0.85), color=(0.28, 0.58, 0.49)),# left arm
        sample_box((-1.00, 0.56, -1.2), (0.20, 0.24, 0.85), color=(0.28, 0.58, 0.49)),# right arm
    ]
    sofa = (
        np.vstack([p[0] for p in sofa_parts]),
        np.vstack([p[1] for p in sofa_parts]),
        np.vstack([p[2] for p in sofa_parts]),
    )
    chair_parts = [
        sample_box((1.5, 0.44, 0.0), (0.48, 0.05, 0.46), color=(0.65, 0.40, 0.22)),
        sample_box((1.5, 0.72, -0.21), (0.48, 0.50, 0.04), color=(0.65, 0.40, 0.22)),
    ] + [
        sample_cylinder((1.5 + sx, 0.21, sz), 0.025, 0.42, color=(0.65, 0.40, 0.22))
        for sx in (-0.20, 0.20)
        for sz in (-0.19, 0.19)
    ]
    chair = (
        np.vstack([p[0] for p in chair_parts]),
        np.vstack([p[1] for p in chair_parts]),
        np.vstack([p[2] for p in chair_parts]),
    )
    small_decor = sample_box((0.0, 0.07, 1.4), (0.13, 0.14, 0.13), color=(0.85, 0.20, 0.20))

    c_pts, c_cols = compose(make_room((8.0, 8.0), 2.8, spacing=0.025), sofa, chair, small_decor, rng=np.random.default_rng(303))
    res_low = ScenePerceptionPipeline(PerceptionConfig.from_temperature(10)).process(_fused(c_pts, c_cols))
    res_mid = ScenePerceptionPipeline(PerceptionConfig.from_temperature(50)).process(_fused(c_pts, c_cols))
    res_high = ScenePerceptionPipeline(PerceptionConfig.from_temperature(90)).process(_fused(c_pts, c_cols))

    def _leaf_count(dets):
        return sum(len(d.children) if d.children else 1 for d in dets)

    assert _leaf_count(res_low.object_detections) < _leaf_count(res_mid.object_detections) < _leaf_count(res_high.object_detections), (
        f"Expected strictly increasing detail across 10 -> 50 -> 90, got "
        f"{_leaf_count(res_low.object_detections)} -> {_leaf_count(res_mid.object_detections)} -> {_leaf_count(res_high.object_detections)}"
    )
    # At high complexity (90), BOTH sofa and chair decompose into compound objects!
    high_groups = [d for d in res_high.object_detections if d.kind == GROUP]
    assert len(high_groups) == 2, f"Expected both sofa and chair decomposed at temp=90, got {len(high_groups)}"

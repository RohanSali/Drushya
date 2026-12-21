import math
import numpy as np

from perception.primitives import select_primitive
from scene.model import angle_diff_box, canonicalize_box_yaw
from tools.synthetic_scene import (
    sample_box,
    sample_cone,
    sample_cylinder,
    sample_sphere,
)


def test_cube_and_rotated_box_are_both_cube():
    pts_cube, _, _ = sample_box((0.5, 0.2, -0.3), (0.4, 0.4, 0.4), yaw=0.0)
    fit = select_primitive(pts_cube)
    assert fit.kind == "cube"
    assert fit.label == "cube"
    assert np.allclose(fit.center, [0.5, 0.2, -0.3], atol=0.03)
    assert np.allclose(fit.size, [0.4, 0.4, 0.4], atol=0.03)

    yaw30 = math.radians(30.0)
    pts_box, _, _ = sample_box((0.0, 0.15, 0.0), (0.8, 0.3, 0.5), yaw=yaw30)
    fit_c = select_primitive(pts_box)
    assert fit_c.kind == "cube"
    assert fit_c.label == "cube"  # No "cuboid" label — always "cube"
    exp_yaw, exp_size = canonicalize_box_yaw(yaw30, np.array([0.8, 0.3, 0.5]))
    assert abs(angle_diff_box(fit_c.yaw, exp_yaw)) <= math.radians(4.0)
    assert np.allclose(fit_c.size, exp_size, atol=0.03)


def test_sphere_full_and_upper_hemisphere():
    pts, _, _ = sample_sphere((1.0, 0.25, -0.5), radius=0.25)
    fit = select_primitive(pts)
    assert fit.kind == "sphere"
    assert np.allclose(fit.center, [1.0, 0.25, -0.5], atol=0.03)
    assert np.allclose(fit.size, [0.5, 0.5, 0.5], atol=0.03)

    hemi = pts[pts[:, 1] >= 0.25]
    fit_h = select_primitive(hemi)
    assert fit_h.kind == "sphere"
    assert abs(fit_h.size[0] - 0.5) <= 0.04


def test_cylinder_and_cone():
    pts_cyl, _, _ = sample_cylinder((-0.6, 0.3, 0.4), radius=0.15, height=0.6)
    fit_cyl = select_primitive(pts_cyl)
    assert fit_cyl.kind == "cylinder"
    assert np.allclose(fit_cyl.center, [-0.6, 0.3, 0.4], atol=0.03)
    assert np.allclose(fit_cyl.size, [0.3, 0.6, 0.3], atol=0.03)

    pts_cone, _, _ = sample_cone((0.4, 0.3, 0.7), radius=0.25, height=0.6)
    fit_cone = select_primitive(pts_cone)
    assert fit_cone.kind == "cone"
    assert np.allclose(fit_cone.center, [0.4, 0.3, 0.7], atol=0.03)
    assert np.allclose(fit_cone.size, [0.5, 0.6, 0.5], atol=0.04)


def test_open_top_noisy_cube_and_l_wall_never_misclassified_as_cylinder():
    rng = np.random.default_rng(101)
    # Floating cube viewed from horizontal cameras (4 side walls only, no top/bottom) + depth jitter
    pts_walls, _, _ = sample_box((0.0, 1.0, 0.0), (1.0, 1.0, 1.0), skip_faces=("+y", "-y"))
    pts_noisy = pts_walls + rng.normal(0.0, 0.008, size=pts_walls.shape).astype(np.float32)
    fit = select_primitive(pts_noisy)
    assert fit.kind == "cube", f"Expected cube for 4-wall cube, got {fit.kind}"

    # Corner box (only 2 adjacent vertical faces + top) must stay cube, never giant cylinder
    pts_corner, _, _ = sample_box((2.5, 0.15, -2.5), (0.30, 0.30, 0.30), skip_faces=("-x", "-z", "-y"))
    fit_c = select_primitive(pts_corner)
    assert fit_c.kind == "cube", f"Expected cube for corner box, got {fit_c.kind}"

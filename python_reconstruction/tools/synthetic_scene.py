"""Synthetic 3D point-cloud scene generator for unit tests and benchmarking."""
from typing import Iterable, Optional, Sequence, Tuple
import numpy as np

from scene.model import rotation_matrix


DEFAULT_VIEWPOINTS = (
    np.array([-2.2, 2.0, -2.2], dtype=np.float32),
    np.array([2.2, 2.0, -2.2], dtype=np.float32),
    np.array([2.2, 2.0, 2.2], dtype=np.float32),
    np.array([-2.2, 2.0, 2.2], dtype=np.float32),
)


def _grid_2d(u_len: float, v_len: float, spacing: float) -> Tuple[np.ndarray, np.ndarray]:
    nu = max(2, int(round(u_len / spacing)) + 1)
    nv = max(2, int(round(v_len / spacing)) + 1)
    u = np.linspace(-0.5 * u_len, 0.5 * u_len, nu, dtype=np.float32)
    v = np.linspace(-0.5 * v_len, 0.5 * v_len, nv, dtype=np.float32)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    return uu.ravel(), vv.ravel()


def _color_array(n: int, color: Sequence[float]) -> np.ndarray:
    c = np.asarray(color, dtype=np.float32).reshape(1, 3)
    return np.repeat(c, n, axis=0)


def sample_box(
    center: Sequence[float],
    size: Sequence[float],
    yaw: float = 0.0,
    color: Sequence[float] = (0.8, 0.2, 0.2),
    spacing: float = 0.015,
    skip_faces: Iterable[str] = ("-y",),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample surface points and outward normals of a gravity-aligned box."""
    sx, sy, sz = [float(v) for v in size]
    skip = set(skip_faces)
    pts_list = []
    nrm_list = []

    face_defs = [
        ("+x", (1.0, 0.0, 0.0), 0.5 * sx, sy, sz, lambda a, b: np.column_stack((np.full_like(a, 0.5 * sx), a, b))),
        ("-x", (-1.0, 0.0, 0.0), -0.5 * sx, sy, sz, lambda a, b: np.column_stack((np.full_like(a, -0.5 * sx), a, b))),
        ("+y", (0.0, 1.0, 0.0), 0.5 * sy, sx, sz, lambda a, b: np.column_stack((a, np.full_like(a, 0.5 * sy), b))),
        ("-y", (0.0, -1.0, 0.0), -0.5 * sy, sx, sz, lambda a, b: np.column_stack((a, np.full_like(a, -0.5 * sy), b))),
        ("+z", (0.0, 0.0, 1.0), 0.5 * sz, sx, sy, lambda a, b: np.column_stack((a, b, np.full_like(a, 0.5 * sz)))),
        ("-z", (0.0, 0.0, -1.0), -0.5 * sz, sx, sy, lambda a, b: np.column_stack((a, b, np.full_like(a, -0.5 * sz)))),
    ]

    for name, nrm, _, l1, l2, builder in face_defs:
        if name in skip:
            continue
        a, b = _grid_2d(l1, l2, spacing)
        p = builder(a, b)
        n = np.repeat(np.asarray(nrm, dtype=np.float32).reshape(1, 3), len(p), axis=0)
        pts_list.append(p)
        nrm_list.append(n)

    if not pts_list:
        empty = np.empty((0, 3), dtype=np.float32)
        return empty, empty, empty

    local_pts = np.vstack(pts_list)
    local_nrm = np.vstack(nrm_list)
    rot = rotation_matrix(yaw).astype(np.float32)
    world_pts = (rot @ local_pts.T).T + np.asarray(center, dtype=np.float32)
    world_nrm = (rot @ local_nrm.T).T
    return world_pts, _color_array(len(world_pts), color), world_nrm


def sample_sphere(
    center: Sequence[float],
    radius: float,
    color: Sequence[float] = (0.2, 0.6, 0.9),
    spacing: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample surface points of a sphere using a Fibonacci lattice."""
    area = 4.0 * np.pi * radius * radius
    n = max(120, int(round(area / (spacing * spacing))))
    idx = np.arange(0, n, dtype=np.float32) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    nx = np.sin(phi) * np.cos(theta)
    ny = np.cos(phi)
    nz = np.sin(phi) * np.sin(theta)
    nrm = np.column_stack((nx, ny, nz)).astype(np.float32)
    pts = nrm * float(radius) + np.asarray(center, dtype=np.float32)
    return pts, _color_array(len(pts), color), nrm


def sample_cylinder(
    center: Sequence[float],
    radius: float,
    height: float,
    color: Sequence[float] = (0.2, 0.8, 0.35),
    spacing: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample side + top cap of a vertical cylinder."""
    c_arr = np.asarray(center, dtype=np.float32)
    circumference = 2.0 * np.pi * radius
    n_theta = max(16, int(round(circumference / spacing)))
    n_y = max(4, int(round(height / spacing)) + 1)

    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False, dtype=np.float32)
    ys = np.linspace(-0.5 * height, 0.5 * height, n_y, dtype=np.float32)
    tt, yy = np.meshgrid(thetas, ys, indexing="ij")
    nx = np.cos(tt.ravel())
    nz = np.sin(tt.ravel())
    side_pts = np.column_stack((radius * nx, yy.ravel(), radius * nz))
    side_nrm = np.column_stack((nx, np.zeros_like(nx), nz))

    # Top cap
    xs, zs = _grid_2d(2.0 * radius, 2.0 * radius, spacing)
    inside = (xs * xs + zs * zs) <= (radius * radius)
    cap_pts = np.column_stack((xs[inside], np.full(inside.sum(), 0.5 * height, dtype=np.float32), zs[inside]))
    cap_nrm = np.repeat(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), len(cap_pts), axis=0)

    pts = np.vstack((side_pts, cap_pts)) + c_arr
    nrm = np.vstack((side_nrm, cap_nrm))
    return pts.astype(np.float32), _color_array(len(pts), color), nrm.astype(np.float32)


def sample_cone(
    center: Sequence[float],
    radius: float,
    height: float,
    color: Sequence[float] = (0.9, 0.6, 0.2),
    spacing: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample the lateral surface of a vertical apex-up cone."""
    c_arr = np.asarray(center, dtype=np.float32)
    slant = float(np.hypot(radius, height))
    n_y = max(6, int(round(slant / spacing)) + 1)
    ys = np.linspace(-0.5 * height, 0.5 * height - spacing * 0.5, n_y, dtype=np.float32)
    pts_list = []
    nrm_list = []

    ny_comp = radius / slant
    nr_comp = height / slant

    for y in ys:
        t = (0.5 * height - y) / height  # 1 at base, 0 at apex
        r_y = max(0.005, float(radius * t))
        n_theta = max(12, int(round(2.0 * np.pi * r_y / spacing)))
        thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False, dtype=np.float32)
        cx = np.cos(thetas)
        cz = np.sin(thetas)
        p = np.column_stack((r_y * cx, np.full_like(cx, y), r_y * cz))
        n = np.column_stack((nr_comp * cx, np.full_like(cx, ny_comp), nr_comp * cz))
        pts_list.append(p)
        nrm_list.append(n)

    pts = np.vstack(pts_list) + c_arr
    nrm = np.vstack(nrm_list)
    return pts.astype(np.float32), _color_array(len(pts), color), nrm.astype(np.float32)


def sample_floor(
    size_xz: Tuple[float, float] = (6.0, 6.0),
    y: float = 0.0,
    color: Sequence[float] = (0.35, 0.36, 0.40),
    spacing: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a horizontal floor plane at height y."""
    xs, zs = _grid_2d(size_xz[0], size_xz[1], spacing)
    pts = np.column_stack((xs, np.full_like(xs, y), zs)).astype(np.float32)
    nrm = np.repeat(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), len(pts), axis=0)
    return pts, _color_array(len(pts), color), nrm


def sample_walls(
    size_xz: Tuple[float, float] = (6.0, 6.0),
    height: float = 2.5,
    color: Sequence[float] = (0.85, 0.80, 0.45),
    spacing: float = 0.02,
    gap_on_north: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample 4 inward-facing room walls enclosing size_xz."""
    wx, wz = float(size_xz[0]), float(size_xz[1])
    hx, hz = 0.5 * wx, 0.5 * wz
    pts_list = []
    nrm_list = []

    # North (z = -hz, normal +z), South (z = +hz, normal -z)
    for name, z_pos, nz in (("north", -hz, 1.0), ("south", hz, -1.0)):
        u, v = _grid_2d(wx, height, spacing)
        v = v + 0.5 * height
        if name == "north" and gap_on_north is not None:
            g0, g1 = gap_on_north
            keep = (u < g0) | (u > g1)
            u, v = u[keep], v[keep]
        p = np.column_stack((u, v, np.full_like(u, z_pos)))
        n = np.repeat(np.array([[0.0, 0.0, nz]], dtype=np.float32), len(p), axis=0)
        pts_list.append(p)
        nrm_list.append(n)

    # West (x = -hx, normal +x), East (x = +hx, normal -x)
    for x_pos, nx in ((-hx, 1.0), (hx, -1.0)):
        u, v = _grid_2d(wz, height, spacing)
        v = v + 0.5 * height
        p = np.column_stack((np.full_like(u, x_pos), v, u))
        n = np.repeat(np.array([[nx, 0.0, 0.0]], dtype=np.float32), len(p), axis=0)
        pts_list.append(p)
        nrm_list.append(n)

    pts = np.vstack(pts_list).astype(np.float32)
    nrm = np.vstack(nrm_list).astype(np.float32)
    return pts, _color_array(len(pts), color), nrm


def visible_from(
    points: np.ndarray,
    normals: np.ndarray,
    viewpoints: Sequence[Sequence[float]] = DEFAULT_VIEWPOINTS,
) -> np.ndarray:
    """Return boolean mask of points facing at least one viewpoint."""
    if len(points) == 0:
        return np.zeros((0,), dtype=bool)
    mask = np.zeros(len(points), dtype=bool)
    for vp in viewpoints:
        v = np.asarray(vp, dtype=np.float32).reshape(1, 3) - points
        mask |= (np.sum(normals * v, axis=1) > 0.0)
    return mask


def make_room(
    size: Tuple[float, float] = (6.0, 6.0),
    height: float = 2.5,
    wall_color: Sequence[float] = (0.85, 0.80, 0.45),
    floor_color: Sequence[float] = (0.35, 0.36, 0.40),
    spacing: float = 0.02,
    gap_on_north: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    fp, fc, fn = sample_floor(size, y=0.0, color=floor_color, spacing=spacing)
    wp, wc, wn = sample_walls(
        size, height=height, color=wall_color, spacing=spacing, gap_on_north=gap_on_north
    )
    return np.vstack((fp, wp)), np.vstack((fc, wc)), np.vstack((fn, wn))


def make_table(
    center_xz: Tuple[float, float] = (0.0, 0.0),
    top: Tuple[float, float, float] = (1.2, 0.05, 0.8),
    height: float = 0.75,
    leg: float = 0.06,
    color: Sequence[float] = (0.65, 0.38, 0.22),
    drop_legs: Iterable[int] = (),
    leg_shape: str = "cube",
    spacing: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a synthetic 4-legged table resting on y=0."""
    cx, cz = float(center_xz[0]), float(center_xz[1])
    tx, ty, tz = [float(v) for v in top]
    leg_h = height - ty
    drop = set(drop_legs)

    parts = []
    # Tabletop (include bottom face? skip_faces=('-y',) is fine since cameras are above, or keep all)
    parts.append(
        sample_box(
            center=(cx, height - 0.5 * ty, cz),
            size=(tx, ty, tz),
            yaw=0.0,
            color=color,
            spacing=spacing,
            skip_faces=(),
        )
    )

    dx = 0.5 * tx - 0.5 * leg - 0.02
    dz = 0.5 * tz - 0.5 * leg - 0.02
    leg_offsets = [(-dx, -dz), (dx, -dz), (dx, dz), (-dx, dz)]
    for idx, (ox, oz) in enumerate(leg_offsets):
        if idx in drop:
            continue
        lc = (cx + ox, 0.5 * leg_h, cz + oz)
        if leg_shape == "cylinder":
            parts.append(sample_cylinder(lc, 0.5 * leg, leg_h, color=color, spacing=spacing))
        else:
            parts.append(sample_box(lc, (leg, leg_h, leg), color=color, spacing=spacing, skip_faces=("-y",)))

    pts = np.vstack([p[0] for p in parts])
    cols = np.vstack([p[1] for p in parts])
    nrms = np.vstack([p[2] for p in parts])
    return pts, cols, nrms


def compose(
    *parts: Tuple[np.ndarray, np.ndarray, np.ndarray],
    noise_std: float = 0.003,
    color_jitter: float = 0.02,
    rng: Optional[np.random.Generator] = None,
    viewpoints: Optional[Sequence[Sequence[float]]] = DEFAULT_VIEWPOINTS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Combine parts, optionally cull back-facing points, and add sensor noise."""
    if not parts:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    pts = np.vstack([p[0] for p in parts]).astype(np.float32)
    cols = np.vstack([p[1] for p in parts]).astype(np.float32)
    nrms = np.vstack([p[2] for p in parts]).astype(np.float32)

    if viewpoints is not None:
        vis = visible_from(pts, nrms, viewpoints)
        pts = pts[vis]
        cols = cols[vis]

    if rng is None:
        rng = np.random.default_rng(0)

    if noise_std > 0 and len(pts):
        pts = pts + rng.normal(0.0, noise_std, size=pts.shape).astype(np.float32)
    if color_jitter > 0 and len(cols):
        cols = np.clip(
            cols + rng.normal(0.0, color_jitter, size=cols.shape).astype(np.float32),
            0.0,
            1.0,
        )

    return pts, cols

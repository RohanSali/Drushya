"""Primitive 3D triangle mesh builders for cube, sphere, cylinder, and cone."""
from typing import List, Sequence, Tuple
import numpy as np

from scene.model import SceneNode, rotation_matrix


def _cube_mesh(size: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = 0.5 * size[0], 0.5 * size[1], 0.5 * size[2]
    verts = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -z
            [4, 5, 6], [4, 6, 7],  # +z
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [0, 4, 7], [0, 7, 3],  # -x
            [1, 2, 6], [1, 6, 5],  # +x
        ],
        dtype=np.int32,
    )
    return verts, faces


def cube_subdivided_quads_world(
    node: SceneNode, max_tile: float = 0.65
) -> List[Tuple[np.ndarray, np.ndarray, Tuple[bool, bool, bool, bool]]]:
    """
    Build subdivided world-space quads for a cube/cuboid node so Painter's sorting
    handles large walls/floors cleanly without diagonal triangulation edges.

    Returns list of (quad_world (4, 3), normal_world (3,), boundary_flags (4,))
    where boundary_flags marks which of the 4 quad edges lie on the box's outer edges.
    """
    sx, sy, sz = float(node.size[0]), float(node.size[1]), float(node.size[2])
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    rot = node.rotation_mat().astype(np.float32)
    center = node.center.astype(np.float32)

    # Each face: (origin_corner, u_vec, v_vec, u_len, v_len, outward_normal)
    face_specs = [
        (np.array([-hx, -hy, -hz]), np.array([0, 1, 0]), np.array([1, 0, 0]), sy, sx, np.array([0, 0, -1])),
        (np.array([-hx, -hy, hz]), np.array([1, 0, 0]), np.array([0, 1, 0]), sx, sy, np.array([0, 0, 1])),
        (np.array([-hx, -hy, -hz]), np.array([1, 0, 0]), np.array([0, 0, 1]), sx, sz, np.array([0, -1, 0])),
        (np.array([-hx, hy, -hz]), np.array([0, 0, 1]), np.array([1, 0, 0]), sz, sx, np.array([0, 1, 0])),
        (np.array([-hx, -hy, -hz]), np.array([0, 0, 1]), np.array([0, 1, 0]), sz, sy, np.array([-1, 0, 0])),
        (np.array([hx, -hy, -hz]), np.array([0, 1, 0]), np.array([0, 0, 1]), sy, sz, np.array([1, 0, 0])),
    ]

    quads: List[Tuple[np.ndarray, np.ndarray, Tuple[bool, bool, bool, bool]]] = []
    for orig, u_dir, v_dir, u_len, v_len, n_loc in face_specs:
        nu = max(1, min(10, int(np.ceil(u_len / max_tile)))) if u_len > 0.85 else 1
        nv = max(1, min(10, int(np.ceil(v_len / max_tile)))) if v_len > 0.85 else 1
        n_w = (rot @ n_loc.astype(np.float32))
        du = u_dir.astype(np.float32) * (u_len / nu)
        dv = v_dir.astype(np.float32) * (v_len / nv)
        orig_f = orig.astype(np.float32)

        for i in range(nu):
            for j in range(nv):
                p00 = orig_f + i * du + j * dv
                p10 = p00 + du
                p11 = p10 + dv
                p01 = p00 + dv
                q_loc = np.vstack((p00, p10, p11, p01))
                q_w = (rot @ q_loc.T).T + center
                # Edge 0: p00->p10 (j==0), Edge 1: p10->p11 (i==nu-1),
                # Edge 2: p11->p01 (j==nv-1), Edge 3: p01->p00 (i==0)
                bflags = (j == 0, i == nu - 1, j == nv - 1, i == 0)
                quads.append((q_w, n_w, bflags))
    return quads


def _cylinder_mesh(size: np.ndarray, segments: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    rx = 0.5 * size[0]
    hy = 0.5 * size[1]
    rz = 0.5 * size[2]
    thetas = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False, dtype=np.float32)
    cx = rx * np.cos(thetas)
    cz = rz * np.sin(thetas)

    bot = np.column_stack((cx, np.full(segments, -hy, dtype=np.float32), cz))
    top = np.column_stack((cx, np.full(segments, hy, dtype=np.float32), cz))
    centers = np.array([[0.0, -hy, 0.0], [0.0, hy, 0.0]], dtype=np.float32)
    verts = np.vstack((bot, top, centers))
    bot_c = 2 * segments
    top_c = 2 * segments + 1

    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        bi, bj = i, j
        ti, tj = segments + i, segments + j
        faces.append([bi, bj, tj])
        faces.append([bi, tj, ti])
        faces.append([bot_c, bj, bi])
        faces.append([top_c, ti, tj])
    return verts, np.array(faces, dtype=np.int32)


def _cone_mesh(size: np.ndarray, segments: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    rx = 0.5 * size[0]
    hy = 0.5 * size[1]
    rz = 0.5 * size[2]
    thetas = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False, dtype=np.float32)
    cx = rx * np.cos(thetas)
    cz = rz * np.sin(thetas)

    bot = np.column_stack((cx, np.full(segments, -hy, dtype=np.float32), cz))
    apex = np.array([[0.0, hy, 0.0], [0.0, -hy, 0.0]], dtype=np.float32)
    verts = np.vstack((bot, apex))
    apex_idx = segments
    base_c = segments + 1

    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append([i, j, apex_idx])
        faces.append([base_c, j, i])
    return verts, np.array(faces, dtype=np.int32)


def _sphere_mesh(size: np.ndarray, u_seg: int = 16, v_seg: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    rx, ry, rz = 0.5 * size[0], 0.5 * size[1], 0.5 * size[2]
    verts = [[0.0, ry, 0.0]]  # north pole = 0
    for iv in range(1, v_seg):
        phi = np.pi * iv / v_seg
        sin_p = np.sin(phi)
        cos_p = np.cos(phi)
        for iu in range(u_seg):
            theta = 2.0 * np.pi * iu / u_seg
            verts.append([
                float(rx * sin_p * np.cos(theta)),
                float(ry * cos_p),
                float(rz * sin_p * np.sin(theta)),
            ])
    verts.append([0.0, -ry, 0.0])  # south pole = last
    south = len(verts) - 1

    faces = []
    for iu in range(u_seg):
        ju = (iu + 1) % u_seg
        faces.append([0, 1 + ju, 1 + iu])
    for iv in range(v_seg - 2):
        row0 = 1 + iv * u_seg
        row1 = 1 + (iv + 1) * u_seg
        for iu in range(u_seg):
            ju = (iu + 1) % u_seg
            faces.append([row0 + iu, row0 + ju, row1 + ju])
            faces.append([row0 + iu, row1 + ju, row1 + iu])
    last_row = 1 + (v_seg - 2) * u_seg
    for iu in range(u_seg):
        ju = (iu + 1) % u_seg
        faces.append([last_row + iu, last_row + ju, south])

    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)


def primitive_mesh(
    kind: str,
    size: Sequence[float],
    segments: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate local-space (vertices, faces) for a primitive kind."""
    sz = np.asarray(size, dtype=np.float32)
    if kind == "sphere":
        return _sphere_mesh(sz)
    if kind == "cylinder":
        return _cylinder_mesh(sz, segments=segments)
    if kind == "cone":
        return _cone_mesh(sz, segments=segments)
    return _cube_mesh(sz)


def node_world_mesh(node: SceneNode) -> Tuple[np.ndarray, np.ndarray]:
    """Return world-space (vertices, faces) for a leaf SceneNode."""
    v_local, faces = primitive_mesh(node.kind, node.size)
    rot = node.rotation_mat().astype(np.float32)
    v_world = (rot @ v_local.T).T + node.center.astype(np.float32)
    return v_world, faces

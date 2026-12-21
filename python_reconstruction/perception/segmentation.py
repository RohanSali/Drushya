"""Generic 3D planar surface segmentation (no room/wall/floor hardcoding)."""
from dataclasses import dataclass
import math
from typing import List, Tuple
import cv2
import numpy as np
from scipy.ndimage import label as nd_label

from perception.completion import representative_color
from perception.config import PerceptionConfig
from perception.preprocess import Voxels
from scene.model import Detection, canonicalize_box_yaw, rotation_matrix


@dataclass
class SegmentationResult:
    surfaces: List[Detection]
    surface_mask: np.ndarray                                # bool (M,)
    horizontal_supports: List[Tuple[np.ndarray, np.ndarray, float]]


def _canonical_plane_key(normal: np.ndarray, offset: float) -> Tuple[float, float, float, float]:
    """Sign-canonicalize (nx, ny, nz, d) so identical planes share the same key."""
    n = normal / max(float(np.linalg.norm(normal)), 1e-9)
    d = float(offset)
    # Deterministic sign convention: first non-negligible component is positive
    for c in n:
        if abs(c) > 0.1:
            if c < 0.0:
                n = -n
                d = -d
            break
    return (float(n[0]), float(n[1]), float(n[2]), d)


def _is_dense_contiguous_plane(
    u: np.ndarray, v: np.ndarray, span_u: float, span_v: float, cell: float = 0.25
) -> bool:
    """
    Validate that plane inliers form a real contiguous surface (even if perspective-sparse
    far from cameras) rather than a phantom plane slicing through scattered furniture.
    Requires >= 2 voxels per 25 cm coarse cell so isolated furniture edges cannot fake a plane.
    """
    if len(u) < 20 or span_u < 1e-3 or span_v < 1e-3:
        return False
    u_min, v_min = float(u.min()), float(v.min())
    iu = np.floor((u - u_min) / cell).astype(np.int32)
    iv = np.floor((v - v_min) / cell).astype(np.int32)
    nu = max(1, int(iu.max()) + 1)
    nv = max(1, int(iv.max()) + 1)
    if nu * nv > 400000:
        return False

    flat_idx = iu * nv + iv
    cell_counts = np.bincount(flat_idx, minlength=nu * nv).reshape(nu, nv)
    dense_grid = cell_counts >= 2
    dense_occ = int(dense_grid.sum())
    expected_cells = max((span_u / cell) * (span_v / cell), 1.0)
    dense_fill = dense_occ / expected_cells
    if dense_fill < 0.22:
        return False

    labeled, n_comp = nd_label(dense_grid, structure=np.ones((3, 3), dtype=np.int32))
    if n_comp == 0:
        return False
    comp_sizes = np.bincount(labeled.ravel())[1:]
    largest_frac = int(comp_sizes.max()) / float(max(dense_occ, 1))
    return largest_frac >= 0.45


def _is_duplicate_parallel_plane(candidate: Detection, existing: List[Detection]) -> bool:
    """Reject near-duplicate parallel planes (e.g. window trim or backsplash 10-25 cm from a wall)."""
    if candidate.plane_key is None:
        return False
    n1 = np.array(candidate.plane_key[:3], dtype=np.float64)
    d1 = candidate.plane_key[3]
    c_lo, c_hi = candidate.center - 0.5 * candidate.size, candidate.center + 0.5 * candidate.size
    for ex in existing:
        if ex.plane_key is None:
            continue
        n2 = np.array(ex.plane_key[:3], dtype=np.float64)
        d2 = ex.plane_key[3]
        dot_n = float(np.dot(n1, n2))
        if abs(dot_n) < 0.985:
            continue
        perp_dist = abs(d1 - (d2 if dot_n >= 0 else -d2))
        if perp_dist > 0.25:
            continue
        # Check if bounding boxes overlap along the plane
        e_lo, e_hi = ex.center - 0.5 * ex.size, ex.center + 0.5 * ex.size
        ov = np.maximum(0.0, np.minimum(c_hi, e_hi) - np.maximum(c_lo, e_lo))
        # At least 2 axes overlap significantly (in-plane dimensions)
        if int((ov > 0.30).sum()) >= 2:
            return True
    return False


def _plane_detection_from_inliers(
    pts: np.ndarray,
    cols: np.ndarray | None,
    normal: np.ndarray,
    offset: float,
    point_count: int,
    cfg: PerceptionConfig,
) -> Tuple[Detection | None, bool]:
    """
    Build a generic 'cube' Detection for a planar surface of any orientation.
    Returns (detection_or_None, is_horizontal).
    """
    n = normal / max(float(np.linalg.norm(normal)), 1e-9)
    abs_ny = abs(float(n[1]))

    # Case 1: Nearly horizontal surface (floor, ceiling, deck, platform)
    if abs_ny > 0.95:
        if n[1] < 0.0:
            n = -n
            offset = -offset
        xz = pts[:, [0, 2]].astype(np.float32)
        rect = cv2.minAreaRect(xz)
        box = cv2.boxPoints(rect).astype(np.float64)
        edge = box[1] - box[0]
        if np.linalg.norm(edge) < 1e-6:
            edge = box[2] - box[1]
        raw_yaw = math.atan2(-float(edge[1]), float(edge[0]))
        rot = rotation_matrix(raw_yaw)
        local = (rot.T @ pts.T).T
        lo = np.percentile(local, 0.5, axis=0)
        hi = np.percentile(local, 99.5, axis=0)
        ext = hi - lo
        if min(float(ext[0]), float(ext[2])) < cfg.plane_min_side:
            return None, True
        if not _is_dense_contiguous_plane(local[:, 0], local[:, 2], float(ext[0]), float(ext[2])):
            return None, True

        thickness = max(float(ext[1]), cfg.plane_min_thickness)
        y_surf = float(np.median(pts[:, 1]))
        # Place box thickness slightly below median surface so resting objects sit on top
        local_center = np.array([0.5 * (lo[0] + hi[0]), y_surf - 0.5 * thickness, 0.5 * (lo[2] + hi[2])], dtype=np.float64)
        world_center = rot @ local_center
        size = np.array([max(float(ext[0]), 0.1), thickness, max(float(ext[2]), 0.1)], dtype=np.float64)
        yaw_c, size_c = canonicalize_box_yaw(raw_yaw, size)

        det = Detection(
            kind="cube",
            label="cube",
            center=world_center,
            size=size_c,
            yaw=yaw_c,
            color=representative_color(cols),
            confidence=1.0,
            point_count=point_count,
            completed=False,
            is_surface=True,
            plane_key=_canonical_plane_key(n, offset),
        )
        return det, True

    # Case 2: Nearly vertical surface (walls, partitions, panels)
    if abs_ny < 0.15:
        n_xz = np.array([n[0], 0.0, n[2]], dtype=np.float64)
        n_xz /= max(float(np.linalg.norm(n_xz)), 1e-9)
        tangent = np.array([-n_xz[2], 0.0, n_xz[0]], dtype=np.float64)
        raw_yaw = math.atan2(-float(tangent[2]), float(tangent[0]))
        rot = rotation_matrix(raw_yaw)
        local = (rot.T @ pts.T).T
        lo = np.percentile(local, 0.5, axis=0)
        hi = np.percentile(local, 99.5, axis=0)
        ext = hi - lo
        if min(float(ext[0]), float(ext[1])) < cfg.plane_min_side:
            return None, False
        if not _is_dense_contiguous_plane(local[:, 0], local[:, 1], float(ext[0]), float(ext[1])):
            return None, False

        thickness = max(float(ext[2]), cfg.plane_min_thickness)
        local_center = 0.5 * (lo + hi)
        world_center = rot @ local_center
        size = np.array([max(float(ext[0]), 0.1), max(float(ext[1]), 0.1), thickness], dtype=np.float64)
        yaw_c, size_c = canonicalize_box_yaw(raw_yaw, size)

        det = Detection(
            kind="cube",
            label="cube",
            center=world_center,
            size=size_c,
            yaw=yaw_c,
            color=representative_color(cols),
            confidence=1.0,
            point_count=point_count,
            completed=False,
            is_surface=True,
            plane_key=_canonical_plane_key(n_xz, float(np.dot(n_xz, world_center))),
        )
        return det, False

    # Case 3: Tilted surface (ramps, sloped roofs, angled boards)
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u0 = np.cross(up_ref, n)
    u0 /= max(float(np.linalg.norm(u0)), 1e-9)
    v0 = np.cross(n, u0)
    v0 /= max(float(np.linalg.norm(v0)), 1e-9)
    basis_uv = np.column_stack((u0, v0))
    uv = pts @ basis_uv
    rect = cv2.minAreaRect(uv.astype(np.float32))
    box = cv2.boxPoints(rect).astype(np.float64)
    edge = box[1] - box[0]
    if np.linalg.norm(edge) < 1e-6:
        edge = box[2] - box[1]
    edge /= max(float(np.linalg.norm(edge)), 1e-9)
    u_rot = edge[0] * u0 + edge[1] * v0
    u_rot /= max(float(np.linalg.norm(u_rot)), 1e-9)
    v_rot = np.cross(n, u_rot)
    v_rot /= max(float(np.linalg.norm(v_rot)), 1e-9)
    rot3 = np.column_stack((u_rot, n, v_rot))
    if np.linalg.det(rot3) < 0:
        rot3[:, 2] *= -1.0

    local = (rot3.T @ pts.T).T
    lo = np.percentile(local, 0.5, axis=0)
    hi = np.percentile(local, 99.5, axis=0)
    ext = hi - lo
    if min(float(ext[0]), float(ext[2])) < cfg.plane_min_side:
        return None, False
    if not _is_dense_contiguous_plane(local[:, 0], local[:, 2], float(ext[0]), float(ext[2])):
        return None, False

    thickness = max(float(ext[1]), cfg.plane_min_thickness)
    world_center = rot3 @ (0.5 * (lo + hi))
    size = np.array([max(float(ext[0]), 0.1), thickness, max(float(ext[2]), 0.1)], dtype=np.float64)

    det = Detection(
        kind="cube",
        label="cube",
        center=world_center,
        size=size,
        yaw=0.0,
        color=representative_color(cols),
        confidence=1.0,
        point_count=point_count,
        completed=False,
        rotation=rot3,
        is_surface=True,
        plane_key=_canonical_plane_key(n, offset),
    )
    return det, False


def segment_dominant_planes(vox: Voxels, cfg: PerceptionConfig) -> SegmentationResult:
    """
    Extract dominant planar surfaces of arbitrary orientation via sequential
    3D RANSAC + PCA refinement.
    """
    m = len(vox.centers)
    if m == 0:
        return SegmentationResult(
            surfaces=[],
            surface_mask=np.zeros((0,), dtype=bool),
            horizontal_supports=[],
        )

    pts_all = vox.centers.astype(np.float64)
    remaining = np.arange(m, dtype=np.int32)
    surface_mask = np.zeros(m, dtype=bool)
    surfaces: List[Detection] = []
    horizontal_supports: List[Tuple[np.ndarray, np.ndarray, float]] = []
    rng = np.random.default_rng(42)

    # Scale minimum plane support with total scene voxels so large scenes don't create
    # phantom planes from small clusters of furniture points.
    eff_min_voxels = max(cfg.plane_min_voxels, int(0.015 * m))

    for _ in range(cfg.max_planes * 2):
        if len(surfaces) >= cfg.max_planes or len(remaining) < eff_min_voxels:
            break

        rem_pts = pts_all[remaining]
        n_rem = len(rem_pts)
        sub_cap = 3000
        if n_rem > sub_cap:
            sel = rng.integers(0, n_rem, size=sub_cap)
            sub_pts = rem_pts[sel].astype(np.float32, copy=False)
        else:
            sub_pts = rem_pts.astype(np.float32, copy=False)

        n_sub = len(sub_pts)
        n_hyp = 240
        i0 = rng.integers(0, n_sub, size=n_hyp)
        i1 = rng.integers(0, n_sub, size=n_hyp)
        i2 = rng.integers(0, n_sub, size=n_hyp)

        p0 = sub_pts[i0]
        v1 = sub_pts[i1] - p0
        v2 = sub_pts[i2] - p0
        normals = np.cross(v1, v2)
        norms = np.linalg.norm(normals, axis=1)
        valid_h = norms > 1e-3
        if not valid_h.any():
            break

        normals = normals[valid_h] / norms[valid_h, None]
        offsets = np.sum(normals * p0[valid_h], axis=1)

        dists = np.abs(sub_pts @ normals.T - offsets[None, :])
        counts_h = (dists <= cfg.plane_inlier_dist).sum(axis=0)
        best_h = int(np.argmax(counts_h))
        est_inliers = int(counts_h[best_h]) * (n_rem / float(n_sub))
        if est_inliers < eff_min_voxels * 0.5:
            break

        n_best = normals[best_h].astype(np.float64)
        d_best = float(offsets[best_h])

        inl_local = np.abs(rem_pts @ n_best - d_best) <= cfg.plane_inlier_dist
        if int(inl_local.sum()) < eff_min_voxels:
            break

        # Refine plane via PCA of inliers
        inl_pts = rem_pts[inl_local]
        mean = inl_pts.mean(axis=0)
        centered = inl_pts - mean
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        n_refit = eigvecs[:, int(np.argmin(eigvals))]
        n_refit /= max(float(np.linalg.norm(n_refit)), 1e-9)
        d_refit = float(np.dot(n_refit, mean))

        inl_local = np.abs(rem_pts @ n_refit - d_refit) <= cfg.plane_inlier_dist
        inl_global = remaining[inl_local]
        if len(inl_global) < eff_min_voxels:
            remaining = remaining[~inl_local]
            continue

        inl_cols = vox.colors[inl_global] if vox.colors is not None else None
        pt_count = int(vox.counts[inl_global].sum())
        det, is_horiz = _plane_detection_from_inliers(
            pts_all[inl_global], inl_cols, n_refit, d_refit, pt_count, cfg
        )

        # Always remove tested plane from remaining search pool so RANSAC advances
        remaining = remaining[~inl_local]

        if det is not None and not _is_duplicate_parallel_plane(det, surfaces):
            surfaces.append(det)
            surface_mask[inl_global] = True
            if is_horiz:
                horizontal_supports.append((det.center, det.size, det.yaw))

    return SegmentationResult(
        surfaces=surfaces,
        surface_mask=surface_mask,
        horizontal_supports=horizontal_supports,
    )

"""Generic compound object decomposition (internal plane peeling + DBSCAN + k-means fallback)."""
from typing import Dict, List, Optional
import cv2
import numpy as np

from perception.clustering import dbscan_cluster_voxels
from perception.completion import representative_color
from perception.config import PerceptionConfig
from perception.preprocess import voxelize
from perception.primitives import fit_cuboid, select_primitive
from scene.model import COMPOUND_PREFIX, Detection, GROUP


def _two_means_split(points: np.ndarray) -> np.ndarray:
    """Fast 2-means split seeded at extremes of longest axis (10 Lloyd iterations)."""
    mean = points.mean(axis=0)
    centered = points - mean
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    proj = centered @ axis
    c0 = points[int(np.argmin(proj))].copy()
    c1 = points[int(np.argmax(proj))].copy()

    assign = np.zeros(len(points), dtype=bool)
    for _ in range(10):
        d0 = np.sum((points - c0) ** 2, axis=1)
        d1 = np.sum((points - c1) ** 2, axis=1)
        new_assign = d1 < d0
        if np.array_equal(new_assign, assign):
            break
        assign = new_assign
        if (~assign).any():
            c0 = points[~assign].mean(axis=0)
        if assign.any():
            c1 = points[assign].mean(axis=0)
    return assign


def _fit_single_or_split(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    cfg: PerceptionConfig,
    depth: int = 0,
    semantic_votes: Optional[Dict[str, float]] = None,
) -> Detection:
    """Fit a basic primitive; if residual is too high, recursively split with 2-means."""
    fit = select_primitive(points)
    max_ext = float(np.max(np.ptp(points, axis=0)))
    col = representative_color(colors)
    conf = float(np.clip(1.0 - (fit.score / max(cfg.decompose_residual, 1e-4)) * 0.5, 0.1, 1.0))

    if (
        depth < cfg.max_split_depth
        and len(points) >= 150
        and max_ext > 0.25
        and fit.score > cfg.decompose_residual
    ):
        mask = _two_means_split(points)
        n0 = int((~mask).sum())
        n1 = int(mask.sum())
        if n0 >= 30 and n1 >= 30:
            c0 = colors[~mask] if colors is not None else None
            c1 = colors[mask] if colors is not None else None
            d0 = _fit_single_or_split(points[~mask], c0, cfg, depth + 1)
            d1 = _fit_single_or_split(points[mask], c1, cfg, depth + 1)
            children: List[Detection] = []
            for d in (d0, d1):
                if d.kind == GROUP:
                    children.extend(d.children)
                else:
                    children.append(d)
            lo = np.min([c.center - 0.5 * c.size for c in children], axis=0)
            hi = np.max([c.center + 0.5 * c.size for c in children], axis=0)
            return Detection(
                kind=GROUP,
                label=COMPOUND_PREFIX,
                center=0.5 * (lo + hi),
                size=np.maximum(hi - lo, 1e-3),
                yaw=0.0,
                color=col,
                confidence=float(np.mean([c.confidence for c in children])),
                point_count=len(points),
                completed=False,
                children=children,
                semantic_votes=dict(semantic_votes or {}),
            )

    return Detection(
        kind=fit.kind,
        label=fit.kind,
        center=fit.center,
        size=fit.size,
        yaw=fit.yaw,
        color=col,
        confidence=conf,
        point_count=len(points),
        completed=False,
        semantic_votes=dict(semantic_votes or {}),
    )


def _peel_internal_slabs(
    vox_pts: np.ndarray,
    cfg: PerceptionConfig,
) -> List[np.ndarray]:
    """
    Peel up to cfg.part_max_planes flat planar slabs from a compound object's voxels
    (e.g. a tabletop, seat, backrest, or shelf) using generic 3D RANSAC.
    Returns list of boolean masks (over vox_pts) for each accepted slab.
    """
    m = len(vox_pts)
    min_inl = max(15, int(m * cfg.part_plane_min_fraction))
    remaining = np.arange(m, dtype=np.int32)
    slabs: List[np.ndarray] = []
    rng = np.random.default_rng(7)
    slab_tol = max(cfg.part_voxel_size * 1.5, 0.03)

    for _ in range(cfg.part_max_planes * 2):
        if len(slabs) >= cfg.part_max_planes or len(remaining) < min_inl:
            break

        rem_pts = vox_pts[remaining].astype(np.float32)
        n_rem = len(rem_pts)
        n_hyp = 120
        i0 = rng.integers(0, n_rem, size=n_hyp)
        i1 = rng.integers(0, n_rem, size=n_hyp)
        i2 = rng.integers(0, n_rem, size=n_hyp)

        p0 = rem_pts[i0]
        normals = np.cross(rem_pts[i1] - p0, rem_pts[i2] - p0)
        norms = np.linalg.norm(normals, axis=1)
        valid_h = norms > 1e-4
        if not valid_h.any():
            break

        normals = normals[valid_h] / norms[valid_h, None]
        offsets = np.sum(normals * p0[valid_h], axis=1)

        dists = np.abs(rem_pts @ normals.T - offsets[None, :])
        counts_h = (dists <= slab_tol).sum(axis=0)
        best_h = int(np.argmax(counts_h))
        if int(counts_h[best_h]) < min_inl:
            break

        n_best = normals[best_h].astype(np.float64)
        d_best = float(offsets[best_h])

        inl_local = np.abs(vox_pts[remaining] @ n_best - d_best) <= slab_tol
        if int(inl_local.sum()) < min_inl:
            break

        # Refine plane via PCA
        inl_pts = vox_pts[remaining[inl_local]]
        mean = inl_pts.mean(axis=0)
        centered = inl_pts - mean
        eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
        n_ref = eigvecs[:, int(np.argmin(eigvals))]
        n_ref /= max(float(np.linalg.norm(n_ref)), 1e-9)
        d_ref = float(np.dot(n_ref, mean))

        # Check slab geometry: wide in-plane, thin along normal
        slab_band = np.abs(vox_pts[remaining] @ n_ref - d_ref) <= 0.06
        band_pts = vox_pts[remaining[slab_band]]
        # Project onto two orthogonal axes in the plane
        u = eigvecs[:, 2]
        v = eigvecs[:, 1]
        uv = np.column_stack(((band_pts - mean) @ u, (band_pts - mean) @ v)).astype(np.float32)
        rect = cv2.minAreaRect(uv)
        side_a, side_b = float(rect[1][0]), float(rect[1][1])
        thick = float(np.ptp((band_pts - mean) @ n_ref))

        is_thin_slab = (
            min(side_a, side_b) >= cfg.part_plane_min_side
            and thick <= 0.14
            and thick < 0.35 * max(min(side_a, side_b), 1e-4)
        )

        # Remove tested band from pool
        inl_global = remaining[slab_band]
        remaining = remaining[~slab_band]

        if is_thin_slab and len(inl_global) >= min_inl:
            mask = np.zeros(m, dtype=bool)
            mask[inl_global] = True
            slabs.append(mask)

    return slabs


def decompose_object(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    cfg: PerceptionConfig,
    semantic_votes: Optional[Dict[str, float]] = None,
) -> Detection:
    """
    Generic object detector for one clustered point cloud:
    1. If a single basic primitive fits within cfg.decompose_residual, return it.
    2. Otherwise peel internal planar slabs (e.g. tabletop, seat, shelf) and run
       DBSCAN on the remaining voxels to isolate sub-parts (e.g. legs, posts),
       fitting a basic primitive to each part to build a compound_object.
    3. If slab peeling doesn't separate multiple parts, fall back to recursive
       2-means OBB splitting.
    """
    orig_count = len(points)
    if orig_count > 6000:
        step = max(1, orig_count // 6000)
        pts_use = points[::step]
        cols_use = colors[::step] if colors is not None else None
    else:
        pts_use = points
        cols_use = colors

    # Fast path: single basic primitive already explains the cluster well
    whole_fit = select_primitive(pts_use)
    col_whole = representative_color(cols_use)

    # Check whether a box fit is genuinely solid vs. hollow/compound (e.g. table, chair, shelf)
    # Use full uncapped points at voxel_size on the middle 50% height band so solid cubes
    # with occluded top/bottom faces (horizontal camera views) are never over-split.
    is_hollow_box = False
    if whole_fit.kind == "cube" and float(np.min(whole_fit.size)) >= 0.20:
        sx, sy, sz = [float(v) for v in whole_fit.size]
        y_lo = float(whole_fit.center[1] - 0.25 * sy)
        y_hi = float(whole_fit.center[1] + 0.25 * sy)
        mid_mask = (points[:, 1] >= y_lo) & (points[:, 1] <= y_hi)
        if mid_mask.any():
            mid_vox = voxelize(points[mid_mask], None, cfg.voxel_size)
            expected_mid_sides = (2.0 * (0.5 * sy) * (sx + sz)) / (cfg.voxel_size ** 2)
            side_cov = len(mid_vox.centers) / max(expected_mid_sides, 1.0)
            is_hollow_box = side_cov < 0.38
        else:
            is_hollow_box = True

    if (whole_fit.score <= cfg.decompose_residual and not is_hollow_box) or len(pts_use) < 80:
        conf = float(
            np.clip(1.0 - (whole_fit.score / max(cfg.decompose_residual, 1e-4)) * 0.5, 0.1, 1.0)
        )
        return Detection(
            kind=whole_fit.kind,
            label=whole_fit.kind,
            center=whole_fit.center,
            size=whole_fit.size,
            yaw=whole_fit.yaw,
            color=col_whole,
            confidence=conf,
            point_count=orig_count,
            completed=False,
            semantic_votes=dict(semantic_votes or {}),
        )

    # Complex / hollow shape: peel internal slabs and DBSCAN-cluster remaining parts
    vox = voxelize(pts_use, cols_use, cfg.part_voxel_size)
    slabs = _peel_internal_slabs(vox.centers.astype(np.float64), cfg)

    parts: List[Detection] = []
    used_vox = np.zeros(len(vox.centers), dtype=bool)
    slab_bottoms: List[float] = []

    for s_mask in slabs:
        used_vox |= s_mask
        pt_m = s_mask[vox.inverse]
        s_pts = pts_use[pt_m]
        if len(s_pts) < 12:
            continue
        s_cols = cols_use[pt_m] if cols_use is not None else None
        s_fit = fit_cuboid(s_pts)
        slab_bottoms.append(float(s_fit.center[1] - 0.5 * s_fit.size[1]))
        parts.append(
            Detection(
                kind="cube",
                label="cube",
                center=s_fit.center,
                size=s_fit.size,
                yaw=s_fit.yaw,
                color=representative_color(s_cols),
                confidence=max(0.4, 1.0 - s_fit.score),
                point_count=int(pt_m.sum()),
                completed=False,
            )
        )

    # Cluster remaining non-slab voxels via grid DBSCAN
    rem_mask = ~used_vox
    if rem_mask.sum() >= cfg.part_min_voxels:
        # Leave a 2 cm margin away from slab faces so attached legs separate cleanly
        sub_labels = dbscan_cluster_voxels(
            vox,
            rem_mask,
            delta_e=cfg.color_merge_delta_e * 1.5,
            min_pts=2,
            min_voxels=cfg.part_min_voxels,
            min_extent=0.05,
            max_extent=cfg.object_max_extent,
        )
        n_sub = int(sub_labels.max()) + 1 if (sub_labels >= 0).any() else 0
        for sid in range(n_sub):
            pt_m = sub_labels[vox.inverse] == sid
            p_pts = pts_use[pt_m]
            if len(p_pts) < 10:
                continue
            p_cols = cols_use[pt_m] if cols_use is not None else None
            p_det = _fit_single_or_split(p_pts, p_cols, cfg, depth=1)

            # If a sub-part stops just below a peeled slab, close the small gap cleanly
            if not p_det.children and slab_bottoms:
                p_top = float(p_det.center[1] + 0.5 * p_det.size[1])
                for sb in slab_bottoms:
                    gap_up = sb - p_top
                    if 0.005 < gap_up <= 0.12:
                        p_bot = float(p_det.center[1] - 0.5 * p_det.size[1])
                        p_det.size[1] = sb - p_bot
                        p_det.center[1] = 0.5 * (p_bot + sb)
                        if gap_up > 0.04:
                            p_det.completed = True
                        break

            if p_det.kind == GROUP:
                parts.extend(p_det.children)
            else:
                parts.append(p_det)

    if len(parts) >= 2:
        lo = np.min([c.center - 0.5 * c.size for c in parts], axis=0)
        hi = np.max([c.center + 0.5 * c.size for c in parts], axis=0)
        return Detection(
            kind=GROUP,
            label=COMPOUND_PREFIX,
            center=0.5 * (lo + hi),
            size=np.maximum(hi - lo, 1e-3),
            yaw=0.0,
            color=col_whole,
            confidence=float(np.mean([c.confidence for c in parts])),
            point_count=orig_count,
            completed=any(c.completed for c in parts),
            children=parts,
            semantic_votes=dict(semantic_votes or {}),
        )

    # Fallback: recursive 2-means splitting
    det = _fit_single_or_split(pts_use, cols_use, cfg, depth=0, semantic_votes=semantic_votes)
    det.point_count = orig_count
    return det

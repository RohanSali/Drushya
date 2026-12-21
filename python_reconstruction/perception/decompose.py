"""Generic compound object decomposition (slab peeling, sliver absorption, resting-object detachment)."""
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from perception.clustering import chroma_distance, dbscan_cluster_voxels
from perception.completion import representative_color
from perception.config import PerceptionConfig
from perception.preprocess import voxelize
from perception.primitives import fit_cuboid, select_primitive
from scene.model import COMPOUND_PREFIX, Detection, GROUP, rotation_matrix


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
    semantic_instance: Optional[int] = None,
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
            d0 = _fit_single_or_split(points[~mask], c0, cfg, depth + 1, semantic_instance=semantic_instance)
            d1 = _fit_single_or_split(points[mask], c1, cfg, depth + 1, semantic_instance=semantic_instance)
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
                semantic_instance=semantic_instance,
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
        semantic_instance=semantic_instance,
    )


def _peel_internal_slabs(
    vox_pts: np.ndarray,
    cfg: PerceptionConfig,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Peel up to cfg.part_max_planes flat planar slabs from a compound object's voxels
    (e.g. a tabletop, seat, backrest, or shelf) using generic 3D RANSAC.

    Grows each slab along its normal up to 14 cm to capture the full slab thickness
    (including shadowed vertical side/underside rims) without eating narrower posts.
    Returns list of (voxel_mask, unit_normal).
    """
    m = len(vox_pts)
    min_inl = max(15, int(m * cfg.part_plane_min_fraction))
    remaining = np.arange(m, dtype=np.int32)
    slabs: List[Tuple[np.ndarray, np.ndarray]] = []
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
        if abs(n_ref[1]) > 0.8 and n_ref[1] < 0:
            n_ref = -n_ref
        d_ref = float(np.dot(n_ref, mean))

        # Measure core slab 2D footprint, trimming protruding coplanar posts/legs
        # (e.g. chair back legs lying in the same vertical plane as a chair backrest).
        core_band = np.abs(vox_pts[remaining] @ n_ref - d_ref) <= 0.04
        core_idx = np.flatnonzero(core_band)
        if len(core_idx) < min_inl:
            remaining = remaining[~core_band]
            continue

        u = eigvecs[:, 2]
        v = eigvecs[:, 1]
        core_pts = vox_pts[remaining[core_idx]]
        cu = (core_pts - mean) @ u
        cv = (core_pts - mean) @ v
        span_u0 = max(float(np.ptp(cu)), 1e-4)
        span_v0 = max(float(np.ptp(cv)), 1e-4)
        nu0 = max(3, int(round(span_u0 / 0.05)))
        nv0 = max(3, int(round(span_v0 / 0.05)))
        bu0 = np.clip(((cu - float(cu.min())) / span_u0 * nu0).astype(np.int32), 0, nu0 - 1)
        bv0 = np.clip(((cv - float(cv.min())) / span_v0 * nv0).astype(np.int32), 0, nv0 - 1)
        grid0 = np.zeros((nu0, nv0), dtype=bool)
        grid0[bu0, bv0] = True
        u_solid = grid0.mean(axis=1) >= 0.45
        v_solid = grid0.mean(axis=0) >= 0.45
        if u_solid.any() and v_solid.any():
            keep_core = u_solid[bu0] & v_solid[bv0]
            if int(keep_core.sum()) >= min_inl:
                core_pts = core_pts[keep_core]
                cu = cu[keep_core]
                cv = cv[keep_core]

        core_uv = np.column_stack((cu, cv)).astype(np.float32)
        rect = cv2.minAreaRect(core_uv)
        side_a, side_b = float(rect[1][0]), float(rect[1][1])
        core_span_u = float(np.ptp(cu))
        core_span_v = float(np.ptp(cv))
        cu_min, cu_max = float(cu.min()), float(cu.max())
        cv_min, cv_max = float(cv.min()), float(cv.max())
        u_lo, u_hi = cu_min - 0.025, cu_max + 0.025
        v_lo, v_hi = cv_min - 0.025, cv_max + 0.025

        # Grow slab thickness along -n_ref in 2 cm slices ONLY while both u and v
        # axes remain well-covered (solid slab side/bottom walls), stopping immediately
        # when coverage drops to sparse pillars/legs underneath.
        rem_rel = vox_pts[remaining] - mean
        rem_n = rem_rel @ n_ref
        rem_u = rem_rel @ u
        rem_v = rem_rel @ v
        in_foot = (rem_u >= u_lo) & (rem_u <= u_hi) & (rem_v >= v_lo) & (rem_v <= v_hi)

        n_bins_u = max(4, int(round(core_span_u / 0.06)))
        n_bins_v = max(4, int(round(core_span_v / 0.06)))

        def _slice_is_solid(lo_n: float, hi_n: float) -> bool:
            sl_m = in_foot & (rem_n >= lo_n) & (rem_n <= hi_n)
            if int(sl_m.sum()) < 10:
                return False
            bu = np.clip(((rem_u[sl_m] - cu_min) / max(core_span_u, 1e-4) * n_bins_u).astype(np.int32), 0, n_bins_u - 1)
            bv = np.clip(((rem_v[sl_m] - cv_min) / max(core_span_v, 1e-4) * n_bins_v).astype(np.int32), 0, n_bins_v - 1)
            return (len(np.unique(bu)) / n_bins_u >= 0.55) and (len(np.unique(bv)) / n_bins_v >= 0.55)

        slab_lo = -0.04
        slab_hi = 0.025
        for step_d in (0.06, 0.08, 0.10, 0.12, 0.14):
            if not _slice_is_solid(-step_d, -step_d + 0.02):
                break
            slab_lo = -step_d

        # For vertical/tilted slabs (e.g. chair backrest), also capture the opposite face
        # up to +0.06 m so front and back faces aren't peeled as two duplicate thin sheets.
        if abs(n_ref[1]) <= 0.8:
            slab_hi = 0.04
            for step_d in (0.06, 0.08):
                if not _slice_is_solid(step_d - 0.02, step_d):
                    break
                slab_hi = step_d

        slab_band = in_foot & (rem_n >= slab_lo) & (rem_n <= slab_hi)
        thick = float(slab_hi - slab_lo)

        is_thin_slab = (
            min(side_a, side_b) >= cfg.part_plane_min_side
            and thick <= 0.18
            and thick < 0.45 * max(min(side_a, side_b), 1e-4)
        )

        inl_global = remaining[slab_band]
        remaining = remaining[~slab_band]

        if is_thin_slab and len(inl_global) >= min_inl:
            mask = np.zeros(m, dtype=bool)
            mask[inl_global] = True
            slabs.append((mask, n_ref))

    return slabs


def _in_slab_xz(det: Detection, slab: Detection, margin: float = 0.08) -> bool:
    dx = float(det.center[0] - slab.center[0])
    dz = float(det.center[2] - slab.center[2])
    rot = rotation_matrix(slab.yaw)
    lx = float(rot[0, 0] * dx + rot[2, 0] * dz)
    lz = float(rot[0, 2] * dx + rot[2, 2] * dz)
    return (abs(lx) <= 0.5 * float(slab.size[0]) + margin) and (abs(lz) <= 0.5 * float(slab.size[2]) + margin)


def _is_resting_separate_object(
    part: Detection,
    slabs: List[Detection],
    cfg: PerceptionConfig,
    slab_inst: Optional[int],
    part_inst: Optional[int],
) -> bool:
    """
    Detect a distinct object resting ON TOP of a horizontal slab that ended up in the
    same cluster (via JPEG-blurred seam voxels, similar material color, or coarse 2D masks).
    Never detaches full-width edge backrests (e.g. a chair backrest spanning the seat width).
    """
    for slab in slabs:
        if slab.size[1] > 0.20:
            continue
        if not _in_slab_xz(part, slab, margin=0.05):
            continue
        s_top = float(slab.center[1] + 0.5 * slab.size[1])
        p_bot = float(part.center[1] - 0.5 * part.size[1])
        p_top = float(part.center[1] + 0.5 * part.size[1])
        if p_bot >= s_top - 0.05 and p_top > s_top + 0.04:
            # 1. Distinct material chromaticity resting on top -> always separate object
            if chroma_distance(part.color, slab.color) > 16.0:
                return True
            # 2. Different confident 3D semantic instance -> separate object
            if slab_inst is not None and part_inst is not None and slab_inst != part_inst:
                return True
            # 3. Compact resting object strictly smaller than the slab footprint (not a full-width backrest)
            area_p = float(part.size[0] * part.size[2])
            area_s = float(slab.size[0] * slab.size[2])
            p_max_h = max(float(part.size[0]), float(part.size[2]))
            s_min_h = min(float(slab.size[0]), float(slab.size[2]))
            if area_p < 0.35 * area_s and p_max_h < 0.70 * s_min_h:
                return True
    return False


def _is_rim_sliver(part: Detection, slabs: List[Detection], parent_points: int) -> Optional[Detection]:
    """
    Check if a sub-part is a thin horizontal shadow/edge-peel sliver right against an
    extracted slab (NOT a tall vertical leg/post). Returns the slab to absorb it into, or None.
    """
    p_h = float(part.size[1])
    max_dim = float(np.max(part.size))
    for slab in slabs:
        if not _in_slab_xz(part, slab, margin=0.10):
            continue
        s_bot = float(slab.center[1] - 0.5 * slab.size[1])
        s_top = float(slab.center[1] + 0.5 * slab.size[1])
        p_bot = float(part.center[1] - 0.5 * part.size[1])
        p_top = float(part.center[1] + 0.5 * part.size[1])
        v_gap = max(0.0, s_bot - p_top, p_bot - s_top)

        # Flat horizontal pancake/strip flush against or just underneath a slab
        if v_gap <= 0.06 and p_h < 0.10 and p_top <= s_top + 0.04:
            return slab
        # Tiny low-point edge/corner chip embedded in or flush against a slab (never absorb legs)
        if v_gap <= 0.04 and max_dim < 0.18 and part.point_count < max(35, int(0.025 * parent_points)):
            return slab
    return None


def _dominant_instance(pt_instances: Optional[np.ndarray], mask: Optional[np.ndarray] = None) -> Optional[int]:
    if pt_instances is None:
        return None
    arr = pt_instances if mask is None else pt_instances[mask]
    if len(arr) == 0:
        return None
    valid = arr[arr >= 0]
    if len(valid) < 0.35 * len(arr):
        return None
    vals, counts = np.unique(valid, return_counts=True)
    best = int(np.argmax(counts))
    if counts[best] >= 0.35 * len(arr):
        return int(vals[best])
    return None


def _check_hollow_box(
    v_pts: np.ndarray,
    whole_fit,
    fill_thresh: float = 0.50,
    min_major_dim: float = 0.42,
    detect_l_shape: bool = False,
) -> bool:
    """
    Distinguish a genuinely hollow or stepped compound structure (table, chair, bench,
    L-shaped sofa, or a tabletop/counter with a smaller object resting on top) from a
    solid box (even a partially-observed corner cube seen from only 1 vertical face + top).

    Projects voxels in BOTH lower [10%, 42%] and upper [58%, 90%] height bands onto
    local vertical planes (XY front/back and ZY left/right) on a 4 cm grid:
    - A solid box (1..4 visible faces) has >=1 solid face in BOTH bands (min_max >= fill_thresh).
    - A table/chair is open underneath in the lower band (max_lo < fill_thresh).
    - A tabletop/counter with a smaller cube/object resting on top is sparse in the
      upper band (max_hi < fill_thresh).
    - At high complexity (`detect_l_shape=True`), an L-shaped/stepped object (e.g. sofa,
      sectional, desk with hutch) whose lower base is observed on BOTH vertical faces
      (min_lo >= 0.55) but whose upper profile steps back on one side (min_hi < 0.48)
      also triggers multi-part decomposition.
    """
    if whole_fit.kind != "cube":
        return False
    sx, sy, sz = [float(v) for v in whole_fit.size]
    if min(sx, sy, sz) < 0.20 or max(sx, sy, sz) < min_major_dim:
        return False
    if len(v_pts) < 12:
        return False

    y_min = float(whole_fit.center[1] - 0.5 * sy)
    vy = v_pts[:, 1]
    rel = v_pts - whole_fit.center
    rot = rotation_matrix(whole_fit.yaw)
    lx = rel[:, 0] * rot[0, 0] + rel[:, 2] * rot[2, 0]
    lz = rel[:, 0] * rot[0, 2] + rel[:, 2] * rot[2, 2]

    cell = 0.04
    nbx = max(4, int(round(sx / cell)))
    nbz = max(4, int(round(sz / cell)))

    def _band_face_fills(a: float, b: float) -> Tuple[float, float]:
        m = (vy >= a) & (vy <= b)
        if int(m.sum()) < 6:
            return 0.0, 0.0
        band_h = max(b - a, 1e-4)
        nby = max(2, int(round(band_h / cell)))
        bx = np.clip(((lx[m] + 0.5 * sx) / max(sx, 1e-4) * nbx).astype(np.int32), 0, nbx - 1)
        bz = np.clip(((lz[m] + 0.5 * sz) / max(sz, 1e-4) * nbz).astype(np.int32), 0, nbz - 1)
        by = np.clip(((vy[m] - a) / band_h * nby).astype(np.int32), 0, nby - 1)
        xy_fill = len(np.unique(bx * nby + by)) / float(nbx * nby)
        zy_fill = len(np.unique(bz * nby + by)) / float(nbz * nby)
        return xy_fill, zy_fill

    xy_lo, zy_lo = _band_face_fills(y_min + 0.10 * sy, y_min + 0.42 * sy)
    xy_hi, zy_hi = _band_face_fills(y_min + 0.58 * sy, y_min + 0.90 * sy)
    if min(max(xy_lo, zy_lo), max(xy_hi, zy_hi)) < fill_thresh:
        return True
    if detect_l_shape and max(sx, sy, sz) >= 0.85 and min(xy_lo, zy_lo) >= 0.55:
        # Either one upper vertical profile steps back (<0.48), OR the top-down XZ footprint
        # in the upper 30% is open (e.g. sofa seating cavity between armrests & backrest).
        if min(xy_hi, zy_hi) < 0.48:
            return True
        if min(xy_hi, zy_hi) < 0.80:
            m_top = vy >= (y_min + 0.65 * sy)
            if int(m_top.sum()) >= 6:
                bx_t = np.clip(((lx[m_top] + 0.5 * sx) / max(sx, 1e-4) * nbx).astype(np.int32), 0, nbx - 1)
                bz_t = np.clip(((lz[m_top] + 0.5 * sz) / max(sz, 1e-4) * nbz).astype(np.int32), 0, nbz - 1)
                top_xz_fill = len(np.unique(bx_t * nbz + bz_t)) / float(nbx * nbz)
                if top_xz_fill < 0.55:
                    return True
    return False


def _merge_coaxial_parts(parts: List[Detection]) -> List[Detection]:
    """
    Merge vertically stacked coaxial slender parts (e.g. a table/chair leg split in
    half by a harsh cast shadow or grazing depth gap) into a single continuous pillar.
    """
    def _is_slender_post(d: Detection) -> bool:
        if d.children:
            return False
        w = max(float(d.size[0]), float(d.size[2]))
        h = float(d.size[1])
        return (w < 0.24) and (h >= 0.10) and (d.kind == "cylinder" or h >= 1.15 * w)

    merged = list(parts)
    changed = True
    while changed:
        changed = False
        n = len(merged)
        for i in range(n):
            a = merged[i]
            if not _is_slender_post(a):
                continue
            for j in range(i + 1, n):
                b = merged[j]
                if not _is_slender_post(b):
                    continue
                dx = float(a.center[0] - b.center[0])
                dz = float(a.center[2] - b.center[2])
                horiz = float(np.hypot(dx, dz))
                rad_ref = 0.5 * max(float(a.size[0]), float(a.size[2]), float(b.size[0]), float(b.size[2]))
                if horiz > max(0.08, 1.1 * rad_ref):
                    continue
                a_bot, a_top = float(a.center[1] - 0.5 * a.size[1]), float(a.center[1] + 0.5 * a.size[1])
                b_bot, b_top = float(b.center[1] - 0.5 * b.size[1]), float(b.center[1] + 0.5 * b.size[1])
                v_gap = max(0.0, a_bot - b_top, b_bot - a_top)
                if v_gap > 0.14:
                    continue

                new_bot = min(a_bot, b_bot)
                new_top = max(a_top, b_top)
                tot_pts = a.point_count + b.point_count
                wa = a.point_count / float(max(tot_pts, 1))
                wb = 1.0 - wa
                cx = wa * float(a.center[0]) + wb * float(b.center[0])
                cz = wa * float(a.center[2]) + wb * float(b.center[2])
                kind = "cylinder" if (a.kind == "cylinder" or b.kind == "cylinder") else "cube"
                if kind == "cylinder":
                    diam = max(
                        wa * float(a.size[0]) + wb * float(b.size[0]),
                        wa * float(a.size[2]) + wb * float(b.size[2]),
                    )
                    new_size = np.array([diam, new_top - new_bot, diam], dtype=np.float64)
                    new_yaw = 0.0
                else:
                    new_size = np.array(
                        [max(float(a.size[0]), float(b.size[0])), new_top - new_bot, max(float(a.size[2]), float(b.size[2]))],
                        dtype=np.float64,
                    )
                    new_yaw = a.yaw if a.point_count >= b.point_count else b.yaw
                # Prefer the brighter (unshadowed) part's color
                col = a.color.copy() if float(a.color.mean()) >= float(b.color.mean()) else b.color.copy()
                comb = Detection(
                    kind=kind,
                    label=kind,
                    center=np.array([cx, 0.5 * (new_bot + new_top), cz], dtype=np.float64),
                    size=new_size,
                    yaw=new_yaw,
                    color=col,
                    confidence=max(a.confidence, b.confidence),
                    point_count=tot_pts,
                    completed=a.completed or b.completed or (v_gap > 0.02),
                    semantic_instance=a.semantic_instance if a.semantic_instance is not None else b.semantic_instance,
                )
                merged[i] = comb
                merged.pop(j)
                changed = True
                break
            if changed:
                break
    return merged


def _make_whole_detection(
    whole_fit,
    col_whole: np.ndarray,
    orig_count: int,
    cfg: PerceptionConfig,
    semantic_votes: Optional[Dict[str, float]],
    whole_inst: Optional[int],
) -> Detection:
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
        semantic_instance=whole_inst,
    )


def decompose_object(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    cfg: PerceptionConfig,
    semantic_votes: Optional[Dict[str, float]] = None,
    point_instances: Optional[np.ndarray] = None,
    cluster_voxels: Optional[np.ndarray] = None,
    decomp_depth: int = 0,
) -> List[Detection]:
    """
    Generic object detector for one clustered point cloud.
    Returns a list of 1+ Detections (multiple only if a distinct object resting
    on top of or touching beside a compound object was detached).
    """
    orig_count = len(points)
    if orig_count > 12000:
        rng_sub = np.random.default_rng(0)
        idx_sub = rng_sub.choice(orig_count, size=12000, replace=False)
        pts_use = points[idx_sub]
        cols_use = colors[idx_sub] if colors is not None else None
        inst_use = point_instances[idx_sub] if point_instances is not None else None
    else:
        pts_use = points
        cols_use = colors
        inst_use = point_instances

    whole_inst = _dominant_instance(inst_use)
    whole_fit = select_primitive(pts_use)
    col_whole = representative_color(cols_use)

    v_pts = cluster_voxels if (cluster_voxels is not None and len(cluster_voxels) > 0) else pts_use
    is_hollow_box = _check_hollow_box(
        v_pts,
        whole_fit,
        cfg.hollow_fill_threshold,
        cfg.hollow_min_major_dim,
        detect_l_shape=(cfg.complexity_temperature >= 65),
    )

    if (whole_fit.score <= cfg.decompose_residual and not is_hollow_box) or len(pts_use) < 80:
        return [_make_whole_detection(whole_fit, col_whole, orig_count, cfg, semantic_votes, whole_inst)]

    # Complex / hollow shape: peel internal slabs and DBSCAN-cluster remaining parts
    vox = voxelize(pts_use, cols_use, cfg.part_voxel_size)
    slabs_raw = _peel_internal_slabs(vox.centers.astype(np.float64), cfg)

    slab_dets: List[Detection] = []
    slab_insts: List[Optional[int]] = []
    used_vox = np.zeros(len(vox.centers), dtype=bool)

    for s_mask, _ in slabs_raw:
        used_vox |= s_mask
        pt_m = s_mask[vox.inverse]
        s_pts = pts_use[pt_m]
        if len(s_pts) < 15:
            continue
        s_cols = cols_use[pt_m] if cols_use is not None else None
        s_fit = fit_cuboid(s_pts)
        s_inst = _dominant_instance(inst_use, pt_m)
        slab_insts.append(s_inst)
        slab_dets.append(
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
                semantic_instance=s_inst,
            )
        )

    parts: List[Detection] = list(slab_dets)
    detached: List[Detection] = []
    primary_slab_inst = slab_insts[0] if slab_insts else whole_inst
    slab_bottoms = [float(s.center[1] - 0.5 * s.size[1]) for s in slab_dets]

    # Cluster remaining non-slab voxels via grid DBSCAN (scales with complexity temperature)
    rem_mask = ~used_vox
    if rem_mask.sum() >= cfg.part_min_voxels:
        sub_delta_e = max(cfg.color_merge_delta_e * 1.6, 22.0)
        sub_labels = dbscan_cluster_voxels(
            vox,
            rem_mask,
            delta_e=sub_delta_e,
            min_pts=2,
            min_voxels=cfg.part_min_voxels,
            min_extent=0.06,
            max_extent=cfg.object_max_extent,
        )
        n_sub = int(sub_labels.max()) + 1 if (sub_labels >= 0).any() else 0
        for sid in range(n_sub):
            pt_m = sub_labels[vox.inverse] == sid
            p_pts = pts_use[pt_m]
            if len(p_pts) < 20:
                continue
            p_cols = cols_use[pt_m] if cols_use is not None else None
            p_inst = _dominant_instance(inst_use, pt_m)

            # If a large non-slab sub-cluster (e.g. a chair tucked beside a dining table)
            # is itself a hollow compound object, decompose it recursively once.
            sub_ext = float(np.max(np.ptp(p_pts, axis=0)))
            if decomp_depth < cfg.max_decomp_depth and len(p_pts) >= 250 and sub_ext >= 0.45:
                sub_vox = vox.centers[sub_labels == sid]
                sub_fit = select_primitive(p_pts)
                if _check_hollow_box(sub_vox, sub_fit, cfg.hollow_fill_threshold, cfg.hollow_min_major_dim):
                    sub_dets = decompose_object(
                        p_pts,
                        p_cols,
                        cfg,
                        point_instances=inst_use[pt_m] if inst_use is not None else None,
                        cluster_voxels=sub_vox,
                        decomp_depth=1,
                    )
                    for sd in sub_dets:
                        if slab_dets and not any(_in_slab_xz(sd, s, margin=0.05) for s in slab_dets):
                            detached.append(sd)
                        elif sd.kind == GROUP:
                            parts.extend(sd.children)
                        else:
                            parts.append(sd)
                    continue

            p_det = _fit_single_or_split(p_pts, p_cols, cfg, depth=1, semantic_instance=p_inst)

            # 1. Detach distinct objects resting ON TOP of a slab
            if slab_dets and _is_resting_separate_object(p_det, slab_dets, cfg, primary_slab_inst, p_inst):
                detached.append(p_det)
                continue

            # 2. Absorb thin rim/shadow slivers right under or flush with a slab
            host_slab = _is_rim_sliver(p_det, slab_dets, len(pts_use)) if slab_dets else None
            if host_slab is not None:
                p_bot = float(p_det.center[1] - 0.5 * p_det.size[1])
                s_bot = float(host_slab.center[1] - 0.5 * host_slab.size[1])
                s_top = float(host_slab.center[1] + 0.5 * host_slab.size[1])
                new_bot = min(s_bot, max(p_bot, s_top - 0.16))
                host_slab.size[1] = max(s_top - new_bot, float(host_slab.size[1]))
                host_slab.center[1] = 0.5 * (new_bot + s_top)
                host_slab.point_count += p_det.point_count
                continue

            # 3. Close small vertical gap between a supporting part and a peeled slab above it
            if not p_det.children and slab_bottoms:
                p_top = float(p_det.center[1] + 0.5 * p_det.size[1])
                for sb in slab_bottoms:
                    gap_up = sb - p_top
                    if 0.005 < gap_up <= 0.14:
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

    # Merge any vertically stacked coaxial posts/legs split by harsh shadows
    if len(parts) >= 2:
        parts = _merge_coaxial_parts(parts)

    # Boundary-sheet guard: never shatter a non-hollow solid box into thin outer-face sheets
    if (
        not is_hollow_box
        and whole_fit.kind == "cube"
        and whole_fit.score <= cfg.decompose_residual * 1.4
        and not detached
        and len(parts) >= 2
        and all(float(np.min(p.size)) < 0.09 for p in parts)
    ):
        return [_make_whole_detection(whole_fit, col_whole, orig_count, cfg, semantic_votes, whole_inst)]

    results: List[Detection] = []
    if len(parts) >= 2:
        lo = np.min([c.center - 0.5 * c.size for c in parts], axis=0)
        hi = np.max([c.center + 0.5 * c.size for c in parts], axis=0)
        main_col = slab_dets[0].color.copy() if slab_dets else col_whole
        results.append(
            Detection(
                kind=GROUP,
                label=COMPOUND_PREFIX,
                center=0.5 * (lo + hi),
                size=np.maximum(hi - lo, 1e-3),
                yaw=0.0,
                color=main_col,
                confidence=float(np.mean([c.confidence for c in parts])),
                point_count=orig_count,
                completed=any(c.completed for c in parts),
                children=parts,
                semantic_votes=dict(semantic_votes or {}),
                semantic_instance=primary_slab_inst,
            )
        )
    elif len(parts) == 1:
        results.append(parts[0])
    else:
        det = _fit_single_or_split(
            pts_use, cols_use, cfg, depth=0, semantic_votes=semantic_votes, semantic_instance=whole_inst
        )
        det.point_count = orig_count
        results.append(det)

    results.extend(detached)
    return results

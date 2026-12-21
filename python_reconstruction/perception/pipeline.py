"""Generic 3D scene perception pipeline: Preprocess -> Segment -> Cluster -> Detect."""
from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

from perception.clustering import chroma_distance, dbscan_cluster_voxels
from perception.completion import cube_prior, snap_to_support
from perception.config import PerceptionConfig
from perception.decompose import decompose_object
from perception.preprocess import voxelize
from perception.primitives import select_primitive
from perception.segmentation import segment_dominant_planes
from perception.semantics import SemanticResult, lift_votes, lift_voxel_instances
from processing.fusion import FusedCloud
from scene.model import Detection

_MAX_INPUT_POINTS = 350_000


def _consolidate_fragmented_primitives(
    dets: List[Detection],
    max_gap: float,
    max_combined_size: float,
    color_delta_e: float,
) -> List[Detection]:
    """
    Merge touching/overlapping compact leaf fragments of similar hue into a single
    predicted primitive (prevents a shaded cube or simplified block from fragmenting
    into multiple small cubes at low/balanced complexity).
    Never merges compound objects, different hues, or thin vertical posts into slabs.
    """
    if max_gap <= 0.0 or max_combined_size <= 0.0 or len(dets) < 2:
        return dets

    merged = list(dets)
    changed = True
    while changed:
        changed = False
        n = len(merged)
        for i in range(n):
            a = merged[i]
            if a.children or a.is_surface:
                continue
            lo_a, hi_a = a.center - 0.5 * a.size, a.center + 0.5 * a.size
            for j in range(i + 1, n):
                b = merged[j]
                if b.children or b.is_surface:
                    continue
                if chroma_distance(a.color, b.color) > max(color_delta_e * 1.15, 28.0):
                    continue
                lo_b, hi_b = b.center - 0.5 * b.size, b.center + 0.5 * b.size
                gap_vec = np.maximum(0.0, np.maximum(lo_a - hi_b, lo_b - hi_a))
                if float(np.linalg.norm(gap_vec)) > max_gap:
                    continue

                comb_lo = np.minimum(lo_a, lo_b)
                comb_hi = np.maximum(hi_a, hi_b)
                comb_size = np.maximum(comb_hi - comb_lo, 1e-3)
                if float(np.max(comb_size)) > max_combined_size:
                    continue
                # Never merge a compact resting object onto a wide flat slab (e.g. same-color box on table)
                a_flat = float(a.size[1]) < 0.18 and min(float(a.size[0]), float(a.size[2])) > 0.50
                b_flat = float(b.size[1]) < 0.18 and min(float(b.size[0]), float(b.size[2])) > 0.50
                if a_flat != b_flat:
                    continue

                tot_pts = a.point_count + b.point_count
                # Prefer the brighter (unshadowed) face's color
                col = a.color.copy() if float(a.color.mean()) >= float(b.color.mean()) else b.color.copy()
                # Preserve cylindrical/spherical kind only if both agree; otherwise predict canonical cube
                kind = a.kind if a.kind == b.kind else "cube"
                comb_yaw = a.yaw if a.point_count >= b.point_count else b.yaw
                if kind in ("sphere", "cylinder", "cone"):
                    comb_yaw = 0.0
                comb_det = Detection(
                    kind=kind,
                    label=kind,
                    center=0.5 * (comb_lo + comb_hi),
                    size=comb_size,
                    yaw=comb_yaw,
                    color=col,
                    confidence=max(a.confidence, b.confidence),
                    point_count=tot_pts,
                    completed=True,
                    semantic_votes={**a.semantic_votes, **b.semantic_votes},
                    semantic_instance=a.semantic_instance if a.semantic_instance is not None else b.semantic_instance,
                )
                merged[i] = comb_det
                merged.pop(j)
                changed = True
                break
            if changed:
                break
    return merged


def _downsample_cloud_isotropically(fused: FusedCloud) -> FusedCloud:
    """
    Downsample ultra-dense RGB-D clouds (>350k pts) isotropically in 2D image space
    so horizontal and vertical neighbor spacing stays uniform (<3 cm even at 10 m).
    Avoids row-major 1D slicing (`[::step]`), which drops entire columns when image
    width is divisible by step (e.g. 640 % 5 == 0) and fragments distant furniture.
    """
    raw_n = len(fused.points)
    if raw_n <= _MAX_INPUT_POINTS:
        return fused

    pix = fused.pixels
    if pix is not None and len(pix) == raw_n and int(pix[:, 0].max()) > 0 and int(pix[:, 1].max()) > 0:
        # 2x2 grid stride in pixel space: 4x fewer points, only 2x spacing in both u and v
        keep = ((pix[:, 0] & 1) == 0) & ((pix[:, 1] & 1) == 0)
        n_keep = int(keep.sum())
        if 50_000 <= n_keep < int(0.9 * raw_n):
            return FusedCloud(
                points=fused.points[keep],
                colors=fused.colors[keep] if fused.colors is not None else None,
                camera_ids=fused.camera_ids[keep],
                pixels=pix[keep],
                per_camera=fused.per_camera,
            )

    # Fallback for synthetic clouds without pixel coordinates: deterministic uniform random subsample
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(raw_n, size=300_000, replace=False))
    return FusedCloud(
        points=fused.points[idx],
        colors=fused.colors[idx] if fused.colors is not None else None,
        camera_ids=fused.camera_ids[idx],
        pixels=pix[idx] if pix is not None else np.zeros((len(idx), 2), dtype=np.int32),
        per_camera=fused.per_camera,
    )


@dataclass
class PerceptionResult:
    surface_detections: List[Detection]
    object_detections: List[Detection]
    timings: Dict[str, float] = field(default_factory=dict)
    debug_counts: Dict[str, int] = field(default_factory=dict)


def _is_flat_surface_sticker(det: Detection, surfaces: List[Detection]) -> bool:
    """
    Filter paper-thin decorative items or shadow strips plastered flush against a
    dominant surface (e.g. wall posters, picture frames, floor rugs, window trim).
    Never drops genuine 3D objects or multi-part compound objects.
    """
    if det.children or not surfaces:
        return False
    min_dim = float(np.min(det.size))
    max_dim = float(np.max(det.size))
    if min_dim >= 0.045 or max_dim >= 2.0:
        return False
    c = det.center
    for surf in surfaces:
        if surf.plane_key is None:
            continue
        n = np.array(surf.plane_key[:3], dtype=np.float64)
        d = surf.plane_key[3]
        perp = abs(float(np.dot(n, c)) - d)
        if perp <= 0.08:
            return True
    return False


class ScenePerceptionPipeline:
    """
    Generalized scene regeneration pipeline:
      1. Preprocessing   : 3D voxelization (with uniform stride cap for >400k-pt clouds)
      2. Segmentation    : dominant planar surfaces (any orientation, no duplicates/phantoms)
      3. Clustering      : grid DBSCAN (density + shadow-resistant Lab color)
      4. Object Detection: part decomposition, sliver absorption, resting-object detachment,
                           surface-sticker filtering, primitive fitting, and geometric completion
    """

    def __init__(self, cfg: Optional[PerceptionConfig] = None) -> None:
        self.cfg = cfg or PerceptionConfig()

    def process(
        self,
        fused: FusedCloud,
        semantic: Optional[SemanticResult] = None,
    ) -> PerceptionResult:
        cfg = self.cfg
        timings: Dict[str, float] = {}

        # Isotropically downsample ultra-dense clouds (>350k pts, e.g. POINT_STRIDE=1)
        # in 2D pixel space to preserve distant object connectivity while keeping real-time speed.
        raw_n = len(fused.points)
        work_cloud = _downsample_cloud_isotropically(fused)

        # 1. Preprocessing: voxelization
        t0 = time.perf_counter()
        vox = voxelize(work_cloud.points, work_cloud.colors, cfg.voxel_size)
        timings["voxelize_ms"] = (time.perf_counter() - t0) * 1000.0

        if len(vox.centers) == 0:
            return PerceptionResult(
                surface_detections=[],
                object_detections=[],
                timings=timings,
                debug_counts={"points": raw_n, "voxels": 0, "surfaces": 0, "clusters": 0, "objects": 0},
            )

        # 2. Segmentation: dominant planar surfaces
        t1 = time.perf_counter()
        seg = segment_dominant_planes(vox, cfg)
        timings["segment_ms"] = (time.perf_counter() - t1) * 1000.0

        # 3. Clustering: density + shadow-resistant Lab color grid DBSCAN
        t2 = time.perf_counter()
        cand_mask = ~seg.surface_mask
        vox_sem = lift_voxel_instances(
            semantic, work_cloud, vox.inverse, len(vox.centers), candidate_mask=cand_mask
        )
        if cfg.semantic_cuts_enabled and vox_sem.instance_labels:
            if cfg.semantic_cut_min_conf > 0.0:
                vox_sem_cut = lift_voxel_instances(
                    semantic,
                    work_cloud,
                    vox.inverse,
                    len(vox.centers),
                    candidate_mask=cand_mask,
                    min_conf=cfg.semantic_cut_min_conf,
                )
                cut_inst = vox_sem_cut.instance_ids if vox_sem_cut.instance_labels else None
            else:
                cut_inst = vox_sem.instance_ids
        else:
            cut_inst = None

        cluster_labels = dbscan_cluster_voxels(
            vox,
            cand_mask,
            delta_e=cfg.color_merge_delta_e,
            min_pts=cfg.dbscan_min_pts,
            min_voxels=cfg.object_min_voxels,
            min_extent=cfg.object_min_extent,
            max_extent=cfg.object_max_extent,
            voxel_instances=cut_inst,
        )
        timings["cluster_ms"] = (time.perf_counter() - t2) * 1000.0

        # 4. Object Detection: decompose clusters into primitives + complete geometry
        t3 = time.perf_counter()
        votes_by_cluster = (
            lift_votes(semantic, work_cloud, vox.inverse, cluster_labels)
            if semantic is not None
            else {}
        )

        pt_labels = cluster_labels[vox.inverse]
        pt_instances = vox_sem.instance_ids[vox.inverse] if vox_sem.instance_labels else None
        valid_pt_mask = pt_labels >= 0
        object_dets: List[Detection] = []
        n_clusters = int(cluster_labels.max()) + 1 if (cluster_labels >= 0).any() else 0

        if valid_pt_mask.any():
            # Pre-group voxel centers per cluster once
            vox_valid_idx = np.flatnonzero(cluster_labels >= 0)
            vox_cids = cluster_labels[vox_valid_idx]
            v_order = np.argsort(vox_cids)
            v_sorted_idx = vox_valid_idx[v_order]
            v_sorted_cids = vox_cids[v_order]
            v_splits = np.flatnonzero(np.diff(v_sorted_cids)) + 1
            v_groups = np.split(v_sorted_idx, v_splits)
            vox_by_cid = {
                int(v_sorted_cids[0] if i == 0 else v_sorted_cids[v_splits[i - 1]]): vox.centers[vg]
                for i, vg in enumerate(v_groups)
            }

            valid_idx = np.flatnonzero(valid_pt_mask)
            valid_cids = pt_labels[valid_idx]
            order = np.argsort(valid_cids)
            sorted_idx = valid_idx[order]
            sorted_cids = valid_cids[order]
            splits = np.flatnonzero(np.diff(sorted_cids)) + 1
            groups = np.split(sorted_idx, splits)
            group_cids = [int(sorted_cids[0])] + [int(sorted_cids[s]) for s in splits]

            for cid, pt_idx in zip(group_cids, groups):
                c_pts = work_cloud.points[pt_idx].astype(np.float64)
                c_cols = work_cloud.colors[pt_idx] if work_cloud.colors is not None else None
                c_votes = votes_by_cluster.get(cid, {})
                c_insts = pt_instances[pt_idx] if pt_instances is not None else None

                dets = decompose_object(
                    c_pts,
                    c_cols,
                    cfg,
                    semantic_votes=c_votes,
                    point_instances=c_insts,
                    cluster_voxels=vox_by_cid.get(cid),
                )
                for det in dets:
                    if not det.children and det.point_count < 25:
                        continue
                    if _is_flat_surface_sticker(det, seg.surfaces):
                        continue
                    cube_prior(det, max_thin=cfg.cube_prior_max_thin)
                    object_dets.append(det)

        # Consolidate fragmented compact primitives (e.g. shadow-split faces of a cube, or
        # simplified furniture blocks at low complexity).
        if cfg.consolidate_gap > 0.0 and len(object_dets) >= 2:
            object_dets = _consolidate_fragmented_primitives(
                object_dets,
                max_gap=cfg.consolidate_gap,
                max_combined_size=cfg.consolidate_max_size,
                color_delta_e=cfg.color_merge_delta_e,
            )

        # Generic support snapping: use all horizontal planes + horizontal object slabs
        supports: List[Tuple[np.ndarray, np.ndarray, float]] = list(seg.horizontal_supports)
        for d in object_dets:
            if d.children:
                for c in d.children:
                    if c.kind == "cube" and c.size[1] < 0.20 and min(c.size[0], c.size[2]) >= 0.20:
                        supports.append((c.center, c.size, c.yaw))
            elif d.kind == "cube":
                supports.append((d.center, d.size, d.yaw))

        for d in object_dets:
            snap_to_support(d, supports, max_gap=cfg.support_snap_max)

        timings["detect_ms"] = (time.perf_counter() - t3) * 1000.0
        timings["total_ms"] = sum(timings.values())

        return PerceptionResult(
            surface_detections=seg.surfaces,
            object_detections=object_dets,
            timings=timings,
            debug_counts={
                "points": raw_n,
                "voxels": len(vox.centers),
                "surfaces": len(seg.surfaces),
                "clusters": n_clusters,
                "objects": len(object_dets),
            },
        )

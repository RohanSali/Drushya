"""Generic 3D scene perception pipeline: Preprocess -> Segment -> Cluster -> Detect."""
from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

from perception.clustering import dbscan_cluster_voxels
from perception.completion import cube_prior, snap_to_support
from perception.config import PerceptionConfig
from perception.decompose import decompose_object
from perception.preprocess import voxelize
from perception.segmentation import segment_dominant_planes
from perception.semantics import SemanticResult, lift_votes
from processing.fusion import FusedCloud
from scene.model import Detection


@dataclass
class PerceptionResult:
    surface_detections: List[Detection]
    object_detections: List[Detection]
    timings: Dict[str, float] = field(default_factory=dict)
    debug_counts: Dict[str, int] = field(default_factory=dict)


class ScenePerceptionPipeline:
    """
    Generalized scene regeneration pipeline:
      1. Preprocessing  : 3D voxelization
      2. Segmentation   : dominant planar surfaces (any orientation)
      3. Clustering     : grid DBSCAN (density + Lab color) on remaining voxels
      4. Object Detection: part decomposition, primitive fitting, geometric completion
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

        # 1. Preprocessing: voxelization
        t0 = time.perf_counter()
        vox = voxelize(fused.points, fused.colors, cfg.voxel_size)
        timings["voxelize_ms"] = (time.perf_counter() - t0) * 1000.0

        if len(vox.centers) == 0:
            return PerceptionResult(
                surface_detections=[],
                object_detections=[],
                timings=timings,
                debug_counts={"points": 0, "voxels": 0, "surfaces": 0, "clusters": 0, "objects": 0},
            )

        # 2. Segmentation: dominant planar surfaces
        t1 = time.perf_counter()
        seg = segment_dominant_planes(vox, cfg)
        timings["segment_ms"] = (time.perf_counter() - t1) * 1000.0

        # 3. Clustering: density + color-aware grid DBSCAN on non-surface voxels
        t2 = time.perf_counter()
        cand_mask = ~seg.surface_mask
        cluster_labels = dbscan_cluster_voxels(
            vox,
            cand_mask,
            delta_e=cfg.color_merge_delta_e,
            min_pts=cfg.dbscan_min_pts,
            min_voxels=cfg.object_min_voxels,
            min_extent=cfg.object_min_extent,
            max_extent=cfg.object_max_extent,
        )
        timings["cluster_ms"] = (time.perf_counter() - t2) * 1000.0

        # 4. Object Detection: decompose clusters into primitives + complete geometry
        t3 = time.perf_counter()
        votes_by_cluster = (
            lift_votes(semantic, fused, vox.inverse, cluster_labels)
            if semantic is not None
            else {}
        )

        pt_labels = cluster_labels[vox.inverse]
        valid_pt_mask = pt_labels >= 0
        object_dets: List[Detection] = []
        n_clusters = int(cluster_labels.max()) + 1 if (cluster_labels >= 0).any() else 0

        if valid_pt_mask.any():
            valid_idx = np.flatnonzero(valid_pt_mask)
            valid_cids = pt_labels[valid_idx]
            order = np.argsort(valid_cids)
            sorted_idx = valid_idx[order]
            sorted_cids = valid_cids[order]
            splits = np.flatnonzero(np.diff(sorted_cids)) + 1
            groups = np.split(sorted_idx, splits)
            group_cids = [int(sorted_cids[0])] + [int(sorted_cids[s]) for s in splits]

            for cid, pt_idx in zip(group_cids, groups):
                c_pts = fused.points[pt_idx].astype(np.float64)
                c_cols = fused.colors[pt_idx] if fused.colors is not None else None
                c_votes = votes_by_cluster.get(cid, {})

                det = decompose_object(c_pts, c_cols, cfg, semantic_votes=c_votes)
                cube_prior(det)
                object_dets.append(det)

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
                "points": len(fused.points),
                "voxels": len(vox.centers),
                "surfaces": len(seg.surfaces),
                "clusters": n_clusters,
                "objects": len(object_dets),
            },
        )

"""Configuration dataclass for the generic scene regeneration pipeline."""
from dataclasses import dataclass
from typing import Tuple

from config import settings


@dataclass
class PerceptionConfig:
    # Preprocessing
    voxel_size: float = settings.VOXEL_SIZE

    # Segmentation (dominant planes)
    plane_inlier_dist: float = settings.PLANE_INLIER_DIST
    plane_min_side: float = settings.PLANE_MIN_SIDE
    plane_min_voxels: int = settings.PLANE_MIN_VOXELS
    max_planes: int = settings.MAX_PLANES
    plane_min_thickness: float = settings.PLANE_MIN_THICKNESS

    # Clustering (grid DBSCAN)
    dbscan_min_pts: int = settings.DBSCAN_MIN_PTS
    color_merge_delta_e: float = settings.COLOR_MERGE_DELTA_E
    object_min_voxels: int = settings.OBJECT_MIN_VOXELS
    object_min_extent: float = settings.OBJECT_MIN_EXTENT
    object_max_extent: float = settings.OBJECT_MAX_EXTENT

    # Object detection
    part_voxel_size: float = settings.PART_VOXEL_SIZE
    part_plane_min_side: float = settings.PART_PLANE_MIN_SIDE
    part_plane_min_fraction: float = settings.PART_PLANE_MIN_FRACTION
    part_max_planes: int = settings.PART_MAX_PLANES
    part_min_voxels: int = settings.PART_MIN_VOXELS
    decompose_residual: float = settings.DECOMPOSE_RESIDUAL
    max_split_depth: int = settings.MAX_SPLIT_DEPTH
    support_snap_max: float = settings.SUPPORT_SNAP_MAX

    # Tracking
    track_confirm_hits: int = settings.TRACK_CONFIRM_HITS
    track_max_misses: int = settings.TRACK_MAX_MISSES
    pose_smoothing: float = settings.POSE_SMOOTHING
    track_gate: float = settings.TRACK_GATE

    # Hierarchy
    hierarchy_levels: Tuple[float, ...] = tuple(settings.HIERARCHY_LEVELS)

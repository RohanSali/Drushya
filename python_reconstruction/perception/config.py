"""Configuration dataclass for the generic scene regeneration pipeline."""
from dataclasses import dataclass, replace
from typing import Tuple

from config import settings


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def complexity_mode_label(temperature: int) -> str:
    """Human-readable complexity band label for UI display."""
    temp = int(max(0, min(100, round(temperature))))
    if temp <= 30:
        return "Simple"
    if temp >= 70:
        return "Complex"
    return "Balanced"


@dataclass
class PerceptionConfig:
    # Complexity temperature (0 = simple primitive scenes, 50 = balanced tradeoff, 100 = dense complex rooms)
    complexity_temperature: int = settings.COMPLEXITY_TEMPERATURE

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
    semantic_cuts_enabled: bool = True
    semantic_cut_min_conf: float = 0.62

    # Object detection
    part_voxel_size: float = settings.PART_VOXEL_SIZE
    part_plane_min_side: float = settings.PART_PLANE_MIN_SIDE
    part_plane_min_fraction: float = settings.PART_PLANE_MIN_FRACTION
    part_max_planes: int = settings.PART_MAX_PLANES
    part_min_voxels: int = settings.PART_MIN_VOXELS
    decompose_residual: float = settings.DECOMPOSE_RESIDUAL
    hollow_fill_threshold: float = 0.50
    hollow_min_major_dim: float = 0.42
    max_decomp_depth: int = 1
    max_split_depth: int = settings.MAX_SPLIT_DEPTH
    support_snap_max: float = settings.SUPPORT_SNAP_MAX
    cube_prior_max_thin: float = 0.08
    consolidate_gap: float = 0.04
    consolidate_max_size: float = 0.48

    # Tracking
    track_confirm_hits: int = settings.TRACK_CONFIRM_HITS
    track_max_misses: int = settings.TRACK_MAX_MISSES
    pose_smoothing: float = settings.POSE_SMOOTHING
    track_gate: float = settings.TRACK_GATE

    # Hierarchy
    hierarchy_levels: Tuple[float, ...] = tuple(settings.HIERARCHY_LEVELS)
    hierarchy_color_delta_e: float = settings.HIERARCHY_COLOR_DELTA_E

    @classmethod
    def from_temperature(cls, temperature: int, base: "PerceptionConfig | None" = None) -> "PerceptionConfig":
        """
        Build a PerceptionConfig with strong, clearly visible Level-of-Detail (LOD)
        and prediction control across `temperature` in [0, 100]:

        - 0..30   (Simple / High Prediction): coarse voxels (5.5->3.8 cm), very strong
          shadow tolerance (delta_e 42->30), direct canonical primitive prediction,
          fragment consolidation (zero split cubes!), coarse clutter filtering, and
          no YOLO slicing — even complex rooms render cleanly simplified.
        - 50      (Balanced): stable tradeoff (3.0 cm voxels, shadow-safe delta_e 26,
          clean tables/chairs + intact solid cubes, conservative semantic cuts).
        - 70..100 (Complex / High Detail): fine voxels (2.5->2.0 cm), tight color
          separation (delta_e 18->14), full semantic cuts, small-object retention
          (down to 8 cm), no aggressive merging, and deep multi-part decomposition
          for rich sofas, chairs, and fine scene details.
        """
        temp = int(max(0, min(100, round(temperature))))
        t = temp / 100.0
        src = base if base is not None else cls()

        def _interp(v0: float, v50: float, v100: float) -> float:
            if t <= 0.5:
                return _lerp(v0, v50, t * 2.0)
            return _lerp(v50, v100, (t - 0.5) * 2.0)

        vox = round(_interp(0.055, 0.030, 0.024), 4)
        part_vox = round(_interp(0.035, 0.020, 0.017), 4)
        hier_gap = round(_interp(0.14, 0.08, 0.05), 3)

        return replace(
            src,
            complexity_temperature=temp,
            voxel_size=vox,
            part_voxel_size=part_vox,
            plane_min_voxels=int(round(_interp(120.0, 300.0, 420.0))),
            dbscan_min_pts=3 if temp <= 20 else 4,
            color_merge_delta_e=round(_interp(42.0, 26.0, 16.0), 2),
            hierarchy_color_delta_e=round(_interp(36.0, 24.0, 16.0), 2),
            hierarchy_levels=(hier_gap,),
            object_min_voxels=int(round(_interp(14.0, 22.0, 20.0))),
            object_min_extent=round(_interp(0.22, 0.125, 0.09), 3),
            part_min_voxels=int(round(_interp(14.0, 12.0, 9.0))),
            part_plane_min_side=round(_interp(0.32, 0.20, 0.16), 3),
            decompose_residual=round(_interp(0.22, 0.115, 0.070), 3),
            hollow_fill_threshold=round(_interp(0.36, 0.50, 0.62), 3),
            hollow_min_major_dim=round(_interp(0.70, 0.42, 0.30), 3),
            max_decomp_depth=0 if temp < 45 else 1,
            max_split_depth=0 if temp < 40 else (1 if temp < 75 else 2),
            part_max_planes=1 if temp < 25 else (2 if temp < 45 else (3 if temp < 75 else 4)),
            semantic_cuts_enabled=(temp >= 45),
            semantic_cut_min_conf=round(_interp(0.90, 0.65, 0.35), 2),
            support_snap_max=round(_interp(0.22, 0.15, 0.10), 3),
            cube_prior_max_thin=round(_interp(0.14, 0.08, 0.04), 3),
            consolidate_gap=round(_interp(0.12, 0.04, 0.0), 3) if temp < 70 else 0.0,
            consolidate_max_size=round(_interp(1.60, 0.48, 0.0), 3) if temp < 70 else 0.0,
            pose_smoothing=round(_interp(0.25, 0.35, 0.45), 2),
        )

    def with_temperature(self, temperature: int) -> "PerceptionConfig":
        return PerceptionConfig.from_temperature(temperature, base=self)

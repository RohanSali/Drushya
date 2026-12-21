"""Semantic and appearance-aware agglomerative hierarchical clustering of 3D scene nodes."""
from typing import Callable, FrozenSet, List, Optional, Sequence
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from perception.clustering import chroma_distance
from scene.model import COMPOUND_PREFIX, GROUP, SceneNode, recompute_group_bounds

_NO_MERGE = 1e6


def aabb_gap_distance(a: SceneNode, b: SceneNode) -> float:
    """Euclidean surface-to-surface gap distance between two nodes' 3D AABBs (0 if touching/overlapping)."""
    lo_a, hi_a = a.aabb()
    lo_b, hi_b = b.aabb()
    gap = np.maximum(0.0, np.maximum(lo_a - hi_b, lo_b - hi_a))
    return float(np.linalg.norm(gap))


def _is_compact_resting_on(small: SceneNode, big: SceneNode) -> bool:
    """True if `small` is a compact separate item sitting ON TOP of `big` (not a full-width backrest)."""
    lo_s, hi_s = small.aabb()
    lo_b, hi_b = big.aabb()
    # Small sits on top of big's upper surface
    if not ((lo_s[1] >= hi_b[1] - 0.06) and (hi_s[1] > hi_b[1] + 0.04)):
        return False
    # Horizontally inside big's footprint
    if not (
        lo_s[0] >= lo_b[0] - 0.05
        and hi_s[0] <= hi_b[0] + 0.05
        and lo_s[2] >= lo_b[2] - 0.05
        and hi_s[2] <= hi_b[2] + 0.05
    ):
        return False
    area_s = float((hi_s[0] - lo_s[0]) * (hi_s[2] - lo_s[2]))
    area_b = float((hi_b[0] - lo_b[0]) * (hi_b[2] - lo_b[2]))
    s_max_h = max(float(hi_s[0] - lo_s[0]), float(hi_s[2] - lo_s[2]))
    b_min_h = min(float(hi_b[0] - lo_b[0]), float(hi_b[2] - lo_b[2]))
    return (area_s < 0.35 * max(area_b, 1e-6)) and (s_max_h < 0.70 * max(b_min_h, 1e-6))


def semantic_grouping_distance(
    a: SceneNode,
    b: SceneNode,
    color_delta_e: float = 16.0,
) -> float:
    """
    Compute affinity-gated grouping distance between two nodes:
      1. Compact resting object on top of a larger supporting object -> _NO_MERGE
         (prevents a box/mug/vase resting on a table from merging into the table, even
         under a coarse overlapping 2D mask or similar material color).
      2. Same 3D semantic instance (from 2D AI segmentation lifted to 3D) & nearby (<=0.35 m)
         -> 0.0 (unites multi-colored parts belonging to one semantic object).
      3. Different 3D semantic instances or conflicting semantic hints
         -> _NO_MERGE (prevents merging two distinct objects even when touching).
      4. Otherwise (no shared semantic mask) -> require matching material chromaticity
         (chroma_distance <= color_delta_e); if distinct colors, return _NO_MERGE.
    """
    if _is_compact_resting_on(a, b) or _is_compact_resting_on(b, a):
        return _NO_MERGE

    gap = aabb_gap_distance(a, b)

    ia, ib = a.semantic_instance, b.semantic_instance
    if ia is not None and ib is not None:
        if ia == ib:
            return 0.0 if gap <= 0.35 else _NO_MERGE
        return _NO_MERGE

    ha = a.attributes.get("semantic_hint")
    hb = b.attributes.get("semantic_hint")
    if ha is not None and hb is not None and ha != hb:
        return _NO_MERGE

    if chroma_distance(a.color, b.color) > color_delta_e:
        return _NO_MERGE

    return gap


def _leaf_id_set(node: SceneNode) -> FrozenSet[str]:
    if not node.children:
        return frozenset([node.id])
    ids = set()
    for c in node.children:
        ids.update(_leaf_id_set(c))
    return frozenset(ids)


def _shared_instance(members: List[SceneNode]) -> Optional[int]:
    insts = {m.semantic_instance for m in members if m.semantic_instance is not None}
    return next(iter(insts)) if len(insts) == 1 else None


def build_hierarchy(
    nodes: List[SceneNode],
    levels: Sequence[float],
    group_id_fn: Callable[[FrozenSet[str]], str],
    parent_id: str = "Scene",
    color_delta_e: float = 16.0,
) -> List[SceneNode]:
    """
    Group nodes bottom-up across ascending distance thresholds using
    semantic + appearance-gated single-linkage agglomerative clustering.

    - Singletons are left unwrapped.
    - Clusters of >= 2 compatible nodes become a compound_object group.
    - Unrelated objects merely resting on or near each other are kept separate.
    """
    current = list(nodes)
    for thresh in sorted(float(t) for t in levels if t >= 0.0):
        n = len(current)
        if n < 2:
            break

        dists = []
        for i in range(n):
            for j in range(i + 1, n):
                dists.append(semantic_grouping_distance(current[i], current[j], color_delta_e))
        dist_arr = np.asarray(dists, dtype=np.float64)

        if float(dist_arr.min()) > thresh:
            continue

        z_mat = linkage(dist_arr, method="single")
        cluster_ids = fcluster(z_mat, t=thresh, criterion="distance")

        groups_map = {}
        for idx, cid in enumerate(cluster_ids):
            groups_map.setdefault(int(cid), []).append(current[idx])

        next_level: List[SceneNode] = []
        for members in groups_map.values():
            if len(members) == 1:
                next_level.append(members[0])
                continue

            member_sig = frozenset().union(*(_leaf_id_set(m) for m in members))
            gid = group_id_fn(member_sig)
            for m in members:
                m.parent_id = gid

            avg_col = np.mean([m.color for m in members], axis=0).astype(np.float32)
            avg_conf = float(np.mean([m.confidence for m in members]))
            tot_pts = int(sum(m.point_count for m in members))
            grp = SceneNode(
                id=gid,
                kind=GROUP,
                label=COMPOUND_PREFIX,
                center=np.zeros(3, dtype=np.float64),
                size=np.ones(3, dtype=np.float64),
                yaw=0.0,
                color=avg_col,
                confidence=avg_conf,
                point_count=tot_pts,
                completed=any(m.completed for m in members),
                occluded=all(m.occluded for m in members),
                children=members,
                parent_id=parent_id,
                semantic_instance=_shared_instance(members),
            )
            recompute_group_bounds(grp)
            next_level.append(grp)

        current = next_level

    for node in current:
        node.parent_id = parent_id
    return current

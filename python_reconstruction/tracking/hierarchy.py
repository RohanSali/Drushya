"""Agglomerative hierarchical clustering of 3D scene nodes into compound_object groups."""
from typing import Callable, FrozenSet, List, Sequence
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from scene.model import COMPOUND_PREFIX, GROUP, SceneNode, recompute_group_bounds


def aabb_gap_distance(a: SceneNode, b: SceneNode) -> float:
    """Euclidean surface-to-surface gap distance between two nodes' 3D AABBs (0 if touching/overlapping)."""
    lo_a, hi_a = a.aabb()
    lo_b, hi_b = b.aabb()
    gap = np.maximum(0.0, np.maximum(lo_a - hi_b, lo_b - hi_a))
    return float(np.linalg.norm(gap))


def _leaf_id_set(node: SceneNode) -> FrozenSet[str]:
    if not node.children:
        return frozenset([node.id])
    ids = set()
    for c in node.children:
        ids.update(_leaf_id_set(c))
    return frozenset(ids)


def build_hierarchy(
    nodes: List[SceneNode],
    levels: Sequence[float],
    group_id_fn: Callable[[FrozenSet[str]], str],
    parent_id: str = "Scene",
) -> List[SceneNode]:
    """
    Group nodes bottom-up across ascending distance thresholds using
    single-linkage agglomerative hierarchical clustering (scipy.cluster.hierarchy).

    - Singletons are left unwrapped.
    - Clusters of >= 2 nodes become a compound_object group whose children are those nodes.
    - Supports arbitrary nesting depth (one level per threshold in `levels`).
    """
    current = list(nodes)
    for thresh in sorted(float(t) for t in levels if t >= 0.0):
        n = len(current)
        if n < 2:
            break

        # Condensed upper-triangular pairwise distance vector for scipy.linkage
        dists = []
        for i in range(n):
            for j in range(i + 1, n):
                dists.append(aabb_gap_distance(current[i], current[j]))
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
            )
            recompute_group_bounds(grp)
            next_level.append(grp)

        current = next_level

    for node in current:
        node.parent_id = parent_id
    return current

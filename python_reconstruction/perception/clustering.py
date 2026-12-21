"""Density-based grid DBSCAN clustering (26-connected + shadow-resistant Lab color + semantic cuts)."""
from typing import Optional
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from perception.preprocess import Voxels, encode_ijk

_FORWARD_OFFSETS = np.array(
    [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx > 0) or (dx == 0 and dy > 0) or (dx == 0 and dy == 0 and dz > 0)
    ],
    dtype=np.int32,
)

# Keep a small original-lightness term so true black vs. white can separate,
# while brightness-normalized RGB makes hue/chroma invariant to cast shadows (rgb -> k * rgb).
_L_WEIGHT = 0.20


def rgb_to_shadow_robust_lab(rgb: np.ndarray) -> np.ndarray:
    """
    Convert RGB (..., 3) in [0, 1] to a shadow-invariant Lab feature vector:
    normalizes brightness before extracting (a*, b*) so dark shadowed parts of a
    material stay identical to lit parts, while distinct hues stay far apart.
    """
    arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0).reshape(-1, 3)
    orig_lab = cv2.cvtColor(arr.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)

    # Normalize brightness to target mean ~0.55 (clamped so near-black noise doesn't explode)
    mean_rgb = np.maximum(arr.mean(axis=1, keepdims=True), 0.12)
    norm_rgb = np.clip(arr * (0.55 / mean_rgb), 0.0, 1.0)
    norm_lab = cv2.cvtColor(norm_rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)

    out = norm_lab.copy()
    out[:, 0] = orig_lab[:, 0] * _L_WEIGHT
    return out


def chroma_distance(rgb_a: np.ndarray, rgb_b: np.ndarray) -> float:
    """Shadow-resistant CIE Lab distance between two RGB colors in [0, 1]."""
    lab = rgb_to_shadow_robust_lab(np.vstack((rgb_a, rgb_b)))
    return float(np.linalg.norm(lab[0] - lab[1]))


def dbscan_cluster_voxels(
    vox: Voxels,
    candidate_mask: np.ndarray,
    delta_e: float = 15.0,
    min_pts: int = 5,
    min_voxels: int = 20,
    min_extent: float = 0.08,
    max_extent: float = 6.0,
    voxel_instances: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Grid-based DBSCAN over candidate voxels.

    Two voxels are neighbors iff they are 26-adjacent in the voxel grid AND:
    - If both carry DIFFERENT confident 3D semantic instance IDs -> edge is CUT
      (separates touching same-material objects like a wooden chair tucked against a table,
      while never cutting masked-to-unmasked edges so unmasked legs stay attached).
    - Shadow-resistant Lab color distance <= delta_e.

    Returns int32 array of shape (M,) with cluster IDs 0..K-1 and -1 for excluded/noise.
    """
    m = len(vox.centers)
    labels = np.full(m, -1, dtype=np.int32)
    cand_idx = np.flatnonzero(candidate_mask)
    n_cand = len(cand_idx)
    if n_cand < min_voxels:
        return labels

    cand_keys = vox.keys[cand_idx]  # sorted because vox.keys is sorted
    cand_ijk = vox.ijk[cand_idx]
    cand_inst = voxel_instances[cand_idx] if voxel_instances is not None else None

    if vox.colors is not None:
        lab = rgb_to_shadow_robust_lab(vox.colors[cand_idx])
    else:
        lab = None

    rows_list = []
    cols_list = []
    de2_base = float(delta_e) ** 2

    for dx, dy, dz in _FORWARD_OFFSETS:
        nbr_ijk = cand_ijk + np.array([dx, dy, dz], dtype=np.int32)
        nbr_codes = encode_ijk(nbr_ijk)
        pos = np.searchsorted(cand_keys, nbr_codes)
        valid = pos < n_cand
        if not valid.any():
            continue
        u = np.flatnonzero(valid)
        p = pos[u]
        match = cand_keys[p] == nbr_codes[u]
        if not match.any():
            continue
        u = u[match]
        v = p[match]

        if cand_inst is not None:
            iu = cand_inst[u]
            iv = cand_inst[v]
            # Only cut edges between two DIFFERENT confident 3D semantic instances
            diff_inst = (iu >= 0) & (iv >= 0) & (iu != iv)
            if diff_inst.any():
                keep_i = ~diff_inst
                u = u[keep_i]
                v = v[keep_i]
                if len(u) == 0:
                    continue

        if lab is not None:
            diff = lab[u] - lab[v]
            dist2 = np.sum(diff * diff, axis=1)
            keep = dist2 <= de2_base
            u = u[keep]
            v = v[keep]

        if len(u):
            rows_list.append(u)
            cols_list.append(v)

    if not rows_list:
        return labels

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)

    # Degree (number of neighbors in the undirected graph) + 1 (self)
    degree = np.bincount(rows, minlength=n_cand) + np.bincount(cols, minlength=n_cand)
    is_core = (degree + 1) >= max(1, int(min_pts))
    if not is_core.any():
        return labels

    # Connected components among core-to-core edges
    core_edge = is_core[rows] & is_core[cols]
    core_rows = rows[core_edge]
    core_cols = cols[core_edge]
    data = np.ones(len(core_rows), dtype=np.uint8)
    core_graph = coo_matrix((data, (core_rows, core_cols)), shape=(n_cand, n_cand))
    n_comp, comp_labels = connected_components(core_graph, directed=False)

    # Non-core voxels start unassigned (-1), then border voxels inherit adjacent core label
    db_labels = np.where(is_core, comp_labels, -1).astype(np.int32)

    border_u = (~is_core[rows]) & is_core[cols]
    if border_u.any():
        db_labels[rows[border_u]] = comp_labels[cols[border_u]]
    border_v = is_core[rows] & (~is_core[cols])
    if border_v.any():
        db_labels[cols[border_v]] = comp_labels[rows[border_v]]

    assigned = db_labels >= 0
    if not assigned.any():
        return labels

    comp_counts = np.bincount(db_labels[assigned], minlength=n_comp)
    keep_comps = np.flatnonzero(comp_counts >= min_voxels)
    if len(keep_comps) == 0:
        return labels

    next_id = 0
    cand_centers = vox.centers[cand_idx]
    for cid in keep_comps:
        c_mask = db_labels == cid
        pts_c = cand_centers[c_mask]
        extent = float(np.max(np.ptp(pts_c, axis=0)))
        if extent < min_extent or extent > max_extent:
            continue
        labels[cand_idx[c_mask]] = next_id
        next_id += 1

    return labels

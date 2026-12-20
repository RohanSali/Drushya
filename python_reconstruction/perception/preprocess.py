"""Fast vectorized voxel grid downsampling."""
from dataclasses import dataclass
from typing import Optional
import numpy as np

_OFFSET = 1 << 15  # 32768 -> supports +-32767 voxels per axis


@dataclass
class Voxels:
    keys: np.ndarray              # int64 (M,), sorted
    ijk: np.ndarray               # int32 (M, 3)
    centers: np.ndarray           # float32 (M, 3)
    colors: Optional[np.ndarray]  # float32 (M, 3) or None
    counts: np.ndarray            # int32 (M,)
    inverse: np.ndarray           # int32 (N,) point -> voxel index


def encode_ijk(ijk: np.ndarray) -> np.ndarray:
    """Encode integer voxel coordinates (M, 3) into unique sorted-orderable int64 keys."""
    shifted = ijk.astype(np.int64) + _OFFSET
    return (shifted[:, 0] << 32) | (shifted[:, 1] << 16) | shifted[:, 2]


def voxelize(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    voxel_size: float,
) -> Voxels:
    """Downsample points into a voxel grid, averaging position and color per voxel."""
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) == 0:
        return Voxels(
            keys=np.empty((0,), dtype=np.int64),
            ijk=np.empty((0, 3), dtype=np.int32),
            centers=np.empty((0, 3), dtype=np.float32),
            colors=None if colors is None else np.empty((0, 3), dtype=np.float32),
            counts=np.empty((0,), dtype=np.int32),
            inverse=np.empty((0,), dtype=np.int32),
        )

    ijk_all = np.floor(pts / float(voxel_size)).astype(np.int32)
    codes = encode_ijk(ijk_all)

    keys, first_idx, inverse, counts = np.unique(
        codes, return_index=True, return_inverse=True, return_counts=True
    )
    inverse = inverse.astype(np.int32, copy=False)
    counts = counts.astype(np.int32, copy=False)
    ijk = ijk_all[first_idx]

    m = len(keys)
    counts_f = counts.astype(np.float32)
    centers = np.empty((m, 3), dtype=np.float32)
    for d in range(3):
        centers[:, d] = np.bincount(inverse, weights=pts[:, d], minlength=m) / counts_f

    vox_colors = None
    if colors is not None and len(colors) == len(pts):
        cols = np.asarray(colors, dtype=np.float32)
        vox_colors = np.empty((m, 3), dtype=np.float32)
        for d in range(3):
            vox_colors[:, d] = np.bincount(inverse, weights=cols[:, d], minlength=m) / counts_f

    return Voxels(
        keys=keys,
        ijk=ijk,
        centers=centers,
        colors=vox_colors,
        counts=counts,
        inverse=inverse,
    )

"""Generic geometric completion, support snapping, and representative color estimation."""
from typing import List, Optional, Tuple
import cv2
import numpy as np

from scene.model import Detection


def representative_color(colors: Optional[np.ndarray]) -> np.ndarray:
    """Estimate a uniform RGB color (0..1) using median of brighter points (Lab L >= 30th pct)."""
    if colors is None or len(colors) == 0:
        return np.array([0.7, 0.7, 0.7], dtype=np.float32)

    cols = np.clip(np.asarray(colors, dtype=np.float32), 0.0, 1.0)
    if len(cols) > 2000:
        step = max(1, len(cols) // 2000)
        cols = cols[::step]
    if len(cols) < 5:
        return np.median(cols, axis=0).astype(np.float32)

    lab = cv2.cvtColor(cols.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)
    l_vals = lab[:, 0]
    thresh = float(np.percentile(l_vals, 30.0))
    bright = cols[l_vals >= thresh]
    if len(bright) == 0:
        bright = cols
    return np.median(bright, axis=0).astype(np.float32)


def _point_in_support_xz(
    x: float, z: float, sup_center: np.ndarray, sup_size: np.ndarray, sup_yaw: float
) -> bool:
    dx = x - float(sup_center[0])
    dz = z - float(sup_center[2])
    c = float(np.cos(-sup_yaw))
    s = float(np.sin(-sup_yaw))
    lx = c * dx + s * dz
    lz = -s * dx + c * dz
    return (abs(lx) <= 0.5 * float(sup_size[0]) + 0.03) and (abs(lz) <= 0.5 * float(sup_size[2]) + 0.03)


def snap_to_support(
    det: Detection,
    supports: List[Tuple[np.ndarray, np.ndarray, float]],
    max_gap: float = 0.15,
) -> None:
    """
    Extend a detection's bottom downward to rest on the highest valid horizontal
    support surface directly beneath it if 0 < gap <= max_gap.
    """
    if det.children:
        for child in det.children:
            snap_to_support(child, supports, max_gap=max_gap)
        lo = np.min([c.center - 0.5 * c.size for c in det.children], axis=0)
        hi = np.max([c.center + 0.5 * c.size for c in det.children], axis=0)
        det.center = 0.5 * (lo + hi)
        det.size = np.maximum(hi - lo, 1e-3)
        return

    if not supports:
        return

    bottom = float(det.center[1] - 0.5 * det.size[1])
    best_y: Optional[float] = None
    cx, cz = float(det.center[0]), float(det.center[2])

    for sup_center, sup_size, sup_yaw in supports:
        sup_top = float(sup_center[1] + 0.5 * sup_size[1])
        # Ignore self-support (within 1 cm of own top)
        if sup_top <= bottom + 0.05 and _point_in_support_xz(cx, cz, sup_center, sup_size, sup_yaw):
            if best_y is None or sup_top > best_y:
                best_y = sup_top

    if best_y is None:
        return

    gap = bottom - best_y
    if 0.005 < gap <= max_gap:
        new_bottom = best_y
        top = float(det.center[1] + 0.5 * det.size[1])
        new_h = max(top - new_bottom, float(det.size[1]))
        det.size[1] = new_h
        det.center[1] = 0.5 * (new_bottom + top)
        if det.kind == "sphere":
            det.size[:] = new_h
        if gap > 0.02:
            det.completed = True


def cube_prior(det: Detection, max_thin: float = 0.08) -> None:
    """
    If a compact standalone box was seen from only one side (one horizontal dim < max_thin)
    and the other two dims are within 22% (0.15..1.0 m), complete its missing depth as a cube.
    """
    if det.children:
        for c in det.children:
            cube_prior(c, max_thin=max_thin)
        return
    if det.kind != "cube" or det.is_surface:
        return
    sx, sy, sz = float(det.size[0]), float(det.size[1]), float(det.size[2])
    if sx < max_thin and 0.15 <= min(sy, sz) and max(sy, sz) <= 1.0 and abs(sy - sz) / max(sy, sz, 1e-6) <= 0.22:
        det.size[0] = 0.5 * (sy + sz)
        det.completed = True
    elif sz < max_thin and 0.15 <= min(sx, sy) and max(sx, sy) <= 1.0 and abs(sx - sy) / max(sx, sy, 1e-6) <= 0.22:
        det.size[2] = 0.5 * (sx + sy)
        det.completed = True

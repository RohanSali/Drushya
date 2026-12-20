"""Geometric primitive fitting (cuboid, sphere, cylinder, cone) and model selection."""
from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple
import cv2
import numpy as np

from scene.model import canonicalize_box_yaw, rotation_matrix

_PENALTIES = {
    "cube": 1.00,
    "sphere": 1.00,
    "cylinder": 1.05,
    "cone": 1.10,
}


@dataclass
class PrimitiveFit:
    kind: str
    center: np.ndarray
    size: np.ndarray
    yaw: float
    residual: float
    score: float
    valid: bool
    label: str


def _cap_points(points: np.ndarray, cap: int = 5000) -> np.ndarray:
    if len(points) <= cap:
        return np.asarray(points, dtype=np.float64)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(points), size=cap, replace=False)
    return np.asarray(points[idx], dtype=np.float64)


def _kasa_circle_fit(xz: np.ndarray) -> Tuple[float, float, float]:
    """Fit circle (cx, cz, r) to 2D points via algebraic least squares."""
    x = xz[:, 0]
    z = xz[:, 1]
    a = np.column_stack((x, z, np.ones_like(x)))
    b = x * x + z * z
    sol, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    cx = 0.5 * sol[0]
    cz = 0.5 * sol[1]
    r2 = sol[2] + cx * cx + cz * cz
    r = math.sqrt(max(float(r2), 0.0))
    return float(cx), float(cz), float(r)


def fit_cuboid(points: np.ndarray) -> PrimitiveFit:
    pts = _cap_points(points)
    xz = pts[:, [0, 2]].astype(np.float32)
    rect = cv2.minAreaRect(xz)
    box = cv2.boxPoints(rect).astype(np.float64)

    edge = box[1] - box[0]
    if np.linalg.norm(edge) < 1e-6:
        edge = box[2] - box[1]
    # Local +X maps to world XZ (cos yaw, -sin yaw) => yaw = atan2(-dir_z, dir_x)
    raw_yaw = math.atan2(-float(edge[1]), float(edge[0]))

    rot = rotation_matrix(raw_yaw)
    local = (rot.T @ pts.T).T
    lo = np.percentile(local, 0.5, axis=0)
    hi = np.percentile(local, 99.5, axis=0)
    size = np.maximum(hi - lo, 1e-3)
    local_center = 0.5 * (lo + hi)
    world_center = rot @ local_center

    yaw_c, size_c = canonicalize_box_yaw(raw_yaw, size)
    rot_c = rotation_matrix(yaw_c)
    local_c = (rot_c.T @ (pts - world_center).T).T
    half = 0.5 * size_c
    q = np.abs(local_c) - half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    sdf = np.abs(outside + inside)
    rms = float(np.sqrt(np.mean(sdf * sdf)))

    max_ext = float(np.max(size_c))
    label = "cube"
    score = (rms / max(max_ext, 0.05)) * _PENALTIES["cube"]

    return PrimitiveFit(
        kind="cube",
        center=world_center,
        size=size_c,
        yaw=yaw_c,
        residual=rms,
        score=score,
        valid=True,
        label=label,
    )


def fit_sphere(points: np.ndarray) -> PrimitiveFit:
    pts = _cap_points(points)
    ext = np.ptp(pts, axis=0)
    max_ext = float(np.max(ext))
    min_ext = float(np.min(ext))

    a = np.column_stack((2.0 * pts, np.ones(len(pts), dtype=np.float64)))
    b = np.sum(pts * pts, axis=1)
    sol, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    center = sol[:3]
    r2 = float(sol[3] + np.dot(center, center))
    r = math.sqrt(max(r2, 0.0))

    dists = np.abs(np.linalg.norm(pts - center, axis=1) - r)
    rms = float(np.sqrt(np.mean(dists * dists)))

    aspect_ok = (min_ext / max(max_ext, 1e-6)) >= 0.7 or rms < 0.015
    valid = (r > 1e-3) and (r < 1.5 * max(max_ext, 1e-3)) and aspect_ok
    d = 2.0 * r
    score = (rms / max(max_ext, 0.05)) * _PENALTIES["sphere"]

    return PrimitiveFit(
        kind="sphere",
        center=center,
        size=np.array([d, d, d], dtype=np.float64),
        yaw=0.0,
        residual=rms,
        score=score,
        valid=valid,
        label="sphere",
    )


def fit_cylinder(points: np.ndarray) -> PrimitiveFit:
    pts = _cap_points(points)
    xz = pts[:, [0, 2]]
    cx, cz, r = _kasa_circle_fit(xz)
    y_lo = float(np.percentile(pts[:, 1], 0.5))
    y_hi = float(np.percentile(pts[:, 1], 99.5))
    h = max(y_hi - y_lo, 1e-3)
    cy = 0.5 * (y_lo + y_hi)

    r_xz = np.hypot(xz[:, 0] - cx, xz[:, 1] - cz)
    d_side = np.abs(r_xz - r)
    inside_r = r_xz <= r
    d_top = np.where(inside_r, np.abs(pts[:, 1] - y_hi), np.inf)
    d_bot = np.where(inside_r, np.abs(pts[:, 1] - y_lo), np.inf)
    d_min = np.minimum(d_side, np.minimum(d_top, d_bot))
    rms = float(np.sqrt(np.mean(d_min * d_min)))

    max_ext = float(max(2.0 * r, h, float(np.max(np.ptp(pts, axis=0)))))
    xz_ext = float(max(np.ptp(xz[:, 0]), np.ptp(xz[:, 1]), 1e-3))
    valid = (r > 1e-3) and (r < 1.5 * xz_ext)
    score = (rms / max(max_ext, 0.05)) * _PENALTIES["cylinder"]

    return PrimitiveFit(
        kind="cylinder",
        center=np.array([cx, cy, cz], dtype=np.float64),
        size=np.array([2.0 * r, h, 2.0 * r], dtype=np.float64),
        yaw=0.0,
        residual=rms,
        score=score,
        valid=valid,
        label="cylinder",
    )


def fit_cone(points: np.ndarray) -> PrimitiveFit:
    pts = _cap_points(points)
    y = pts[:, 1]
    y_lo = float(np.percentile(y, 0.5))
    y_hi = float(np.percentile(y, 99.5))
    h = max(y_hi - y_lo, 1e-3)

    # Estimate center from lowest 30% of points
    y_cut = y_lo + 0.30 * h
    low_pts = pts[y <= y_cut]
    if len(low_pts) >= 6:
        cx, cz, _ = _kasa_circle_fit(low_pts[:, [0, 2]])
    else:
        cx, cz, _ = _kasa_circle_fit(pts[:, [0, 2]])

    r_xz = np.hypot(pts[:, 0] - cx, pts[:, 2] - cz)

    # Per-y-bin 90th-percentile radius
    n_bins = 10
    edges = np.linspace(y_lo, y_hi, n_bins + 1)
    bin_y = []
    bin_r = []
    for b in range(n_bins):
        mask = (y >= edges[b]) & (y <= edges[b + 1])
        if mask.sum() >= 3:
            bin_y.append(float(np.mean(y[mask])))
            bin_r.append(float(np.percentile(r_xz[mask], 90.0)))

    if len(bin_y) < 4:
        return PrimitiveFit(
            kind="cone",
            center=np.array([cx, 0.5 * (y_lo + y_hi), cz], dtype=np.float64),
            size=np.array([0.1, h, 0.1], dtype=np.float64),
            yaw=0.0,
            residual=1e6,
            score=1e6,
            valid=False,
            label="cone",
        )

    by = np.asarray(bin_y, dtype=np.float64)
    br = np.asarray(bin_r, dtype=np.float64)
    slope, intercept = np.polyfit(by, br, 1)
    pred = slope * by + intercept
    ss_res = float(np.sum((br - pred) ** 2))
    ss_tot = float(np.sum((br - np.mean(br)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    r_base = float(slope * y_lo + intercept)
    r_top = float(slope * y_hi + intercept)

    valid = (slope < -1e-3) and (r_base > 1e-3) and (r_top < 0.35 * r_base) and (r2 > 0.9)

    r_expected = np.maximum(0.0, slope * y + intercept)
    res_arr = np.abs(r_xz - r_expected)
    rms = float(np.sqrt(np.mean(res_arr * res_arr)))

    # Extrapolate apex y_apex = -intercept / slope if top is truncated
    y_apex = max(y_hi, -intercept / slope) if slope < -1e-6 else y_hi
    h_full = max(y_apex - y_lo, h)
    cy = 0.5 * (y_lo + y_apex)
    d = 2.0 * max(r_base, 1e-3)
    max_ext = max(d, h_full)
    score = (rms / max(max_ext, 0.05)) * _PENALTIES["cone"]

    return PrimitiveFit(
        kind="cone",
        center=np.array([cx, cy, cz], dtype=np.float64),
        size=np.array([d, h_full, d], dtype=np.float64),
        yaw=0.0,
        residual=rms,
        score=score,
        valid=valid,
        label="cone",
    )


def select_primitive(
    points: np.ndarray,
    allowed_kinds: Optional[Sequence[str]] = None,
) -> PrimitiveFit:
    """Fit candidate primitives and return the lowest-scoring valid fit."""
    fitters = {
        "cube": fit_cuboid,
        "sphere": fit_sphere,
        "cylinder": fit_cylinder,
        "cone": fit_cone,
    }
    kinds = allowed_kinds or ("cube", "sphere", "cylinder", "cone")
    candidates = [fitters[k](points) for k in kinds]
    valid = [c for c in candidates if c.valid]
    if not valid:
        return fit_cuboid(points)
    return min(valid, key=lambda c: c.score)

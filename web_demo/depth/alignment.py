"""General-purpose handheld camera pose refinement (floor-plane leveling + tracer alignment)."""
import math
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

from web_demo.config import FRAME_HEIGHT, FRAME_WIDTH
from web_demo.depth.midas import TracerPoint
from web_demo.depth.packet_encoder import compute_mobile_camera_metrics, world_basis_from_yaw_pitch


def _refine_camera_floor_pose(
    depth_m: np.ndarray,
    init_height: float,
    init_pitch_deg: float,
    fov_deg: float,
    max_pitch_delta: float = 15.0,
    max_roll_deg: float = 10.0,
    max_height_delta: float = 0.30,
) -> Tuple[float, float, float]:
    """
    Estimate true camera `(pitch_deg, roll_deg, height_m)` from the dominant flat ground
    plane in the lower portion of a metric depth map via RANSAC + SVD.

    Only applies corrections when the camera is tilted downward (`init_pitch_deg >= 10`)
    and a clean horizontal floor plane with strong inlier support is detected.
    """
    if init_pitch_deg < 10.0:
        return float(init_pitch_deg), 0.0, float(init_height)

    h_img, w_img = depth_m.shape[:2]
    opt = compute_mobile_camera_metrics(width=w_img, height=h_img, vfov_deg=fov_deg)
    fx, fy, cx, cy = opt["fx"], opt["fy"], opt["cx"], opt["cy"]

    stride = 6
    sd = depth_m[::stride, ::stride]
    vv, uu = np.indices(sd.shape)
    uu = uu * stride
    vv = vv * stride

    # Lower 45% of the frame where ground / floor surface is expected
    valid = (vv >= int(h_img * 0.56)) & np.isfinite(sd) & (sd > 0.25) & (sd < 6.0)
    if int(valid.sum()) < 80:
        return float(init_pitch_deg), 0.0, float(init_height)

    z = sd[valid].astype(np.float64)
    x = (uu[valid].astype(np.float64) - cx) * z / fx
    y = (cy - vv[valid].astype(np.float64)) * z / fy
    cand = np.column_stack([x, y, z])

    # Expected camera-space world-up unit vector from initial pitch
    pr0 = math.radians(float(init_pitch_deg))
    n0 = np.array([0.0, math.cos(pr0), -math.sin(pr0)], dtype=np.float64)
    cos_limit = math.cos(math.radians(22.0))

    rng = np.random.default_rng(42)
    best_score = -10**9
    best_n = n0
    best_d = -float(init_height)
    n_cand = len(cand)

    for _ in range(220):
        idx = rng.choice(n_cand, 3, replace=False)
        n = np.cross(cand[idx[1]] - cand[idx[0]], cand[idx[2]] - cand[idx[0]])
        ln = float(np.linalg.norm(n))
        if ln < 1e-6:
            continue
        n /= ln
        if n[1] < 0.0:
            n = -n
        if float(np.dot(n, n0)) < cos_limit:
            continue
        d_plane = -float(np.dot(n, cand[idx[0]]))
        signed = cand @ n + d_plane
        inliers = int(np.sum(np.abs(signed) < 0.035))
        below = int(np.sum(signed < -0.06))
        # Prefer the lowest major flat plane (floor), penalizing points far beneath it
        score = inliers - 2 * below
        if score > best_score:
            best_score = score
            best_n = n
            best_d = d_plane

    signed = cand @ best_n + best_d
    inl_mask = np.abs(signed) < 0.04
    inlier_ratio = float(inl_mask.mean())
    if int(inl_mask.sum()) < 50 or inlier_ratio < 0.25:
        return float(init_pitch_deg), 0.0, float(init_height)

    in_pts = cand[inl_mask]
    c_in = in_pts.mean(axis=0)
    _, _, vh = np.linalg.svd(in_pts - c_in, full_matrices=False)
    n = vh[-1]
    if n[1] < 0.0:
        n = -n
    if float(np.dot(n, n0)) < cos_limit:
        return float(init_pitch_deg), 0.0, float(init_height)

    est_pitch = math.degrees(math.atan2(-float(n[2]), max(float(n[1]), 1e-6)))
    est_roll = math.degrees(math.atan2(float(n[0]), max(float(n[1]), 1e-6)))
    est_h = abs(float(np.dot(n, c_in)))

    pitch = float(np.clip(est_pitch, init_pitch_deg - max_pitch_delta, init_pitch_deg + max_pitch_delta))
    roll = float(np.clip(est_roll, -max_roll_deg, max_roll_deg))
    height = float(np.clip(est_h, init_height - max_height_delta, init_height + max_height_delta))
    return round(pitch, 2), round(roll, 2), round(height, 3)


def auto_align_camera_poses(
    depths_m: Sequence[np.ndarray],
    poses: Sequence[Dict[str, Any]],
    tracers_per_cam: Sequence[Sequence[TracerPoint]],
    max_xz_shift_m: float = 0.35,
    max_tracer_cluster_radius_m: float = 0.65,
) -> List[Dict[str, Any]]:
    """
    Refine approximate handheld camera poses in two safe, general stages:
      1. **Floor-plane leveling:** Refines `(pitch_deg, roll_deg, y)` per camera so the
         reconstructed ground plane is flat and level at `Y = 0` across all views.
      2. **Tracer-point XZ alignment:** When all cameras have tracers whose unprojected XZ
         positions already cluster within `max_tracer_cluster_radius_m` (confirming multi-view
         capture of a shared central object), translates each camera gently in XZ (clamped to
         `max_xz_shift_m`) so the 4 views' object centers converge cleanly.
    """
    refined: List[Dict[str, Any]] = []
    tracer_worlds: List[Tuple[int, np.ndarray]] = []

    for idx, (depth_m, pose, tracers) in enumerate(zip(depths_m, poses, tracers_per_cam)):
        pos = np.array([float(pose["x"]), float(pose["y"]), float(pose["z"])], dtype=np.float64)
        yaw = float(pose["yaw_deg"])
        pitch = float(pose["pitch_deg"])
        fov = float(pose["fov"])

        ref_pitch, ref_roll, ref_h = _refine_camera_floor_pose(
            depth_m=depth_m,
            init_height=pos[1],
            init_pitch_deg=pitch,
            fov_deg=fov,
        )
        pos[1] = ref_h

        entry = {
            **pose,
            "x": round(float(pos[0]), 3),
            "y": round(float(pos[1]), 3),
            "z": round(float(pos[2]), 3),
            "yaw_deg": round(yaw, 2),
            "pitch_deg": ref_pitch,
            "roll_deg": ref_roll,
        }
        refined.append(entry)

        if tracers:
            t0 = tracers[0]
            opt = compute_mobile_camera_metrics(width=FRAME_WIDTH, height=FRAME_HEIGHT, vfov_deg=fov)
            r_v, u_v, f_v = world_basis_from_yaw_pitch(yaw, ref_pitch, ref_roll)
            d_t = float(t0.distance_m)
            xc = (float(t0.u) - opt["cx"]) * d_t / opt["fx"]
            yc = (opt["cy"] - float(t0.v)) * d_t / opt["fy"]
            p_w = pos + xc * r_v + yc * u_v + d_t * f_v
            tracer_worlds.append((idx, p_w))

    # Stage 2: Align shared central-object tracers in XZ if all cameras clicked the same object
    if len(tracer_worlds) == len(refined) and len(refined) >= 2:
        xz = np.array([[p[0], p[2]] for _, p in tracer_worlds], dtype=np.float64)
        centroid = xz.mean(axis=0)
        max_dev = float(np.max(np.linalg.norm(xz - centroid, axis=1)))
        if max_dev <= max_tracer_cluster_radius_m:
            # Target XZ is the shared origin (0, 0) if close to it, otherwise their mean centroid
            target_xz = np.array([0.0, 0.0]) if float(np.linalg.norm(centroid)) <= 0.35 else centroid
            for idx, p_w in tracer_worlds:
                delta_xz = target_xz - np.array([p_w[0], p_w[2]], dtype=np.float64)
                norm = float(np.linalg.norm(delta_xz))
                if norm > max_xz_shift_m:
                    delta_xz *= max_xz_shift_m / norm
                refined[idx]["x"] = round(float(refined[idx]["x"]) + float(delta_xz[0]), 3)
                refined[idx]["z"] = round(float(refined[idx]["z"]) + float(delta_xz[1]), 3)

    return refined

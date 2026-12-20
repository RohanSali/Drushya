"""Benchmark the 3D perception + tracking pipeline on a ~250k-point synthetic scene."""
from pathlib import Path
import sys
import time
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from perception.config import PerceptionConfig
from perception.pipeline import ScenePerceptionPipeline
from processing.fusion import FusedCloud
from tracking.tracker import SceneTracker
from tools.synthetic_scene import (
    compose,
    make_room,
    make_table,
    sample_box,
    sample_cone,
    sample_cylinder,
    sample_sphere,
)


def build_benchmark_scene(seed: int = 0):
    pts, cols = compose(
        make_room((6.0, 6.0), 2.5, spacing=0.02),
        make_table((0.0, 0.0), (1.2, 0.05, 0.8), 0.75, color=(0.65, 0.38, 0.22), spacing=0.015),
        sample_box((0.0, 0.85, 0.0), (0.20, 0.20, 0.20), color=(0.85, 0.15, 0.80), spacing=0.015),
        sample_box((-1.6, 0.20, -1.4), (0.40, 0.40, 0.40), color=(0.85, 0.20, 0.20), spacing=0.015),
        sample_box((1.5, 0.15, -1.3), (0.60, 0.30, 0.35), yaw=0.4, color=(0.20, 0.75, 0.30), spacing=0.015),
        sample_sphere((-1.5, 0.25, 1.5), 0.25, color=(0.20, 0.55, 0.90), spacing=0.015),
        sample_cylinder((1.6, 0.30, 1.4), 0.16, 0.60, color=(0.25, 0.80, 0.45), spacing=0.015),
        sample_cone((0.0, 0.30, 1.7), 0.24, 0.60, color=(0.90, 0.60, 0.15), spacing=0.015),
        rng=np.random.default_rng(seed),
    )
    n = len(pts)
    return FusedCloud(
        points=pts,
        colors=cols,
        camera_ids=np.zeros(n, dtype=np.uint8),
        pixels=np.zeros((n, 2), dtype=np.int32),
        per_camera={},
    )


def main():
    cfg = PerceptionConfig()
    pipe = ScenePerceptionPipeline(cfg)
    tracker = SceneTracker(cfg)

    fused = build_benchmark_scene(0)
    print(f"Benchmark scene points: {len(fused.points):,}")

    # Warmup
    res = pipe.process(fused)
    tracker.update(res)

    stages = ["voxelize_ms", "segment_ms", "cluster_ms", "detect_ms", "track_ms", "total_ms"]
    acc = {k: [] for k in stages}

    for i in range(10):
        res = pipe.process(fused)
        t0 = time.perf_counter()
        tracker.update(res)
        track_ms = (time.perf_counter() - t0) * 1000.0
        for k in ["voxelize_ms", "segment_ms", "cluster_ms", "detect_ms"]:
            acc[k].append(res.timings.get(k, 0.0))
        acc["track_ms"].append(track_ms)
        acc["total_ms"].append(res.timings.get("total_ms", 0.0) + track_ms)

    print("Mean timings over 10 passes:")
    for k in stages:
        print(f"  {k:14s}: {np.mean(acc[k]):6.2f} ms")


if __name__ == "__main__":
    main()

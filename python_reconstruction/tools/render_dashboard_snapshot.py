"""Render a synthetic 2x2 dashboard snapshot for visual verification."""
import argparse
from pathlib import Path
import sys
import cv2

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.runtime import PipelineOutput
from config.settings import DASHBOARD_HEIGHT, DASHBOARD_WIDTH
from perception.config import PerceptionConfig
from perception.pipeline import ScenePerceptionPipeline
from tools.benchmark_pipeline import build_benchmark_scene
from tracking.tracker import SceneTracker
from ui.dashboard import Dashboard


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="Output PNG path")
    args = parser.parse_args()

    cfg = PerceptionConfig()
    pipe = ScenePerceptionPipeline(cfg)
    tracker = SceneTracker(cfg)

    fused = build_benchmark_scene(0)
    graph = None
    res = None
    for _ in range(3):
        res = pipe.process(fused)
        graph = tracker.update(res)

    dash = Dashboard(DASHBOARD_WIDTH, DASHBOARD_HEIGHT)
    # Tilt view down so all interior objects + 4 walls are clearly visible
    dash.cloud_view["pitch"] = 52.0
    dash.world_view["pitch"] = 52.0
    dash.ui_state.show_labels = True
    # Select the first compound_object and hide one standalone non-surface cube if present
    for child in graph.root.children:
        if child.kind == "group" and dash.ui_state.selected is None:
            dash.ui_state.selected = child.id
        elif child.kind == "cube" and not child.is_surface and not dash.ui_state.hidden:
            dash.ui_state.hidden.add(child.id)

    out = PipelineOutput(
        seq=3,
        sync_id=3,
        complete=True,
        skew_ms=2.0,
        fused=fused,
        scene=graph,
        timings=res.timings if res else {},
        error=None,
    )
    img = dash.compose(
        live_frames={},
        output=out,
        stats={"perception_hz": 5.0, "semantic_enabled": False, "semantic_ms": 0.0},
        display_fps=30.0,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    print(f"Wrote dashboard snapshot to {out_path}")


if __name__ == "__main__":
    main()

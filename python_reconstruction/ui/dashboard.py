"""2x2 Dashboard compositor integrating camera feeds, fused cloud, 3D world, and hierarchy UI."""
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
import cv2
import numpy as np

from cameras.display import (
    BORDER,
    HEADER,
    build_dashboard,
    draw_placeholder,
    handle_point_cloud_mouse,
    render_point_cloud_preview,
)
from config.settings import SCENE_SNAPSHOT_DIR, TARGET_CAMERA_IDS
from ui.hierarchy import HierarchyPanel, UIState
from utils.logging import get_logger
from world.renderer import WorldRenderer

logger = get_logger(__name__)


class Dashboard:
    """Manages layout, view states, rendering, and user interaction for the 2x2 monitor."""

    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.pw = self.width // 2
        self.ph = self.height // 2

        self.cloud_view: Dict[str, Any] = {
            "panel_x": self.pw,
            "panel_y": 0,
            "panel_width": self.pw,
            "panel_height": self.ph,
            "yaw": 42.0,
            "pitch": 25.0,
            "zoom": 1.0,
            "pan_x": 0.0,
            "pan_y": 0.0,
            "drag_mode": None,
            "last_x": 0,
            "last_y": 0,
        }
        self.world_view: Dict[str, Any] = {
            "panel_x": 0,
            "panel_y": self.ph,
            "panel_width": self.pw,
            "panel_height": self.ph,
            "yaw": 42.0,
            "pitch": 25.0,
            "zoom": 1.0,
            "pan_x": 0.0,
            "pan_y": 0.0,
            "drag_mode": None,
            "last_x": 0,
            "last_y": 0,
        }

        self.ui_state = UIState()
        self.world_renderer = WorldRenderer()
        self.hierarchy_panel = HierarchyPanel(self.pw, self.ph, self.pw, self.ph)

    def compose(
        self,
        live_frames: Dict[int, dict],
        output: Any,
        stats: Optional[Dict[str, Any]] = None,
        display_fps: float = 0.0,
    ) -> np.ndarray:
        camera_panel = build_dashboard(
            frames=live_frames,
            target_camera_ids=TARGET_CAMERA_IDS,
            width=self.pw,
            height=self.ph,
        )

        fused = output.fused if output is not None else None
        scene = output.scene if output is not None else None

        if fused is not None and len(fused.points):
            cloud_panel = render_point_cloud_preview(
                fused.points,
                fused.colors,
                width=self.pw,
                height=self.ph,
                view_state=self.cloud_view,
            )
        else:
            cloud_panel = draw_placeholder(
                self.pw,
                self.ph,
                "Fused point cloud",
                "Waiting for camera feeds..." if not live_frames else "No valid depth geometry.",
            )

        merged_stats = dict(stats or {})
        recon_mounted = merged_stats.get("reconstruction_mounted", True)
        if output is not None:
            merged_stats["sync_id"] = output.sync_id
            merged_stats["complete"] = output.complete
            merged_stats["skew_ms"] = round(output.skew_ms, 1) if output.skew_ms is not None else None
            merged_stats["timings"] = output.timings
            merged_stats["error"] = output.error

        if recon_mounted:
            world_panel = self.world_renderer.render(
                scene, self.ui_state, self.world_view, self.pw, self.ph
            )
            hierarchy_panel = self.hierarchy_panel.render(
                scene, self.ui_state, merged_stats, self.pw, self.ph
            )
        else:
            world_panel = draw_placeholder(
                self.pw,
                self.ph,
                "Generated 3D World",
                "3D reconstruction unmounted (MOUNT_3D_RECONSTRUCTION = False)",
            )
            hierarchy_panel = draw_placeholder(
                self.pw,
                self.ph,
                "Scene Hierarchy",
                "Point-cloud-only mode active",
            )

        dashboard = np.vstack((
            np.hstack((camera_panel, cloud_panel)),
            np.hstack((world_panel, hierarchy_panel)),
        ))

        n_pts = len(fused.points) if fused is not None else 0
        n_objs = (
            sum(
                1 for c in scene.root.children
                if not c.is_surface
            )
            if scene is not None
            else 0
        )
        perc_hz = merged_stats.get("perception_hz", 0.0)
        sync_id = merged_stats.get("sync_id", 0)
        tot_ms = merged_stats.get("timings", {}).get("total_ms", 0.0)

        recon_str = f"Objects: {n_objs}" if recon_mounted else "3D Recon: OFF"
        status = (
            f"Display FPS: {display_fps:.1f} | "
            f"Perception: {perc_hz:.1f} Hz ({tot_ms:.0f} ms) | "
            f"Sync: {sync_id} | "
            f"Cameras: {len(live_frames)}/{len(TARGET_CAMERA_IDS)} | "
            f"Points: {n_pts:,} | "
            f"{recon_str}"
        )
        bar_h = 24
        cv2.rectangle(dashboard, (0, self.height - bar_h), (self.width - 1, self.height - 1), HEADER, -1)
        cv2.line(dashboard, (0, self.height - bar_h), (self.width - 1, self.height - bar_h), BORDER, 1)
        cv2.putText(
            dashboard,
            status,
            (12, self.height - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 232, 228),
            1,
            cv2.LINE_AA,
        )
        return dashboard

    def on_mouse(self, event: int, x: int, y: int, flags: int, output: Any) -> None:
        handle_point_cloud_mouse(event, x, y, flags, self.cloud_view)
        handle_point_cloud_mouse(event, x, y, flags, self.world_view)
        scene = output.scene if output is not None else None
        self.hierarchy_panel.on_mouse(event, x, y, flags, scene, self.ui_state)

    def on_key(self, key: int, output: Any) -> None:
        scene = output.scene if output is not None else None
        if self.hierarchy_panel.on_key(key, scene, self.ui_state):
            return
        if key == ord("s") and scene is not None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = Path(SCENE_SNAPSHOT_DIR) / f"scene_{stamp}.json"
            scene.save_json(out_path)
            logger.info("Saved scene snapshot to %s", out_path)

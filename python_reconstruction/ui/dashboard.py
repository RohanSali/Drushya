"""2x2 Dashboard compositor integrating camera feeds, fused cloud, 3D world, and hierarchy UI."""
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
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
from config.settings import COMPLEXITY_TEMPERATURE, SCENE_SNAPSHOT_DIR, TARGET_CAMERA_IDS
from perception.config import complexity_mode_label
from ui.hierarchy import HierarchyPanel, UIState
from utils.logging import get_logger
from world.renderer import WorldRenderer

logger = get_logger(__name__)

STATUS_BAR_H = 30


def _temp_bgr(frac: float) -> Tuple[int, int, int]:
    """Smooth cool-to-warm BGR gradient: 0.0=cool cyan-blue, 0.5=emerald green, 1.0=warm orange-red."""
    f = float(np.clip(frac, 0.0, 1.0))
    if f <= 0.5:
        u = f * 2.0
        # BGR: (230, 170, 55) -> (120, 210, 95)
        b = int(round(230 + (120 - 230) * u))
        g = int(round(170 + (210 - 170) * u))
        r = int(round(55 + (95 - 55) * u))
    else:
        u = (f - 0.5) * 2.0
        # BGR: (120, 210, 95) -> (65, 105, 240)
        b = int(round(120 + (65 - 120) * u))
        g = int(round(210 + (105 - 210) * u))
        r = int(round(95 + (240 - 95) * u))
    return (b, g, r)


class Dashboard:
    """Manages layout, view states, rendering, and user interaction for the 2x2 monitor."""

    def __init__(
        self,
        width: int,
        height: int,
        initial_temperature: int = COMPLEXITY_TEMPERATURE,
        on_temperature_change: Optional[Callable[[int, bool], Any]] = None,
    ) -> None:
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

        self.temperature: int = int(max(0, min(100, round(initial_temperature))))
        self._on_temperature_change = on_temperature_change
        self._temp_dragging: bool = False

    def _slider_geometry(self) -> Tuple[int, int, int, int]:
        """Return (track_x0, track_x1, track_cy, bar_top_y) for the complexity temperature slider."""
        bar_top_y = self.height - STATUS_BAR_H
        track_cy = bar_top_y + STATUS_BAR_H // 2
        # Place right-aligned inside the bottom status bar with room for numeric value + mode tag
        track_w = min(220, max(120, self.width // 7))
        track_x1 = self.width - 138
        track_x0 = track_x1 - track_w
        return track_x0, track_x1, track_cy, bar_top_y

    def _set_temperature(self, value: int, commit: bool = True) -> None:
        new_val = int(max(0, min(100, round(value))))
        changed = new_val != self.temperature
        self.temperature = new_val
        if self._on_temperature_change is not None and (changed or commit):
            self._on_temperature_change(new_val, commit)

    def _x_to_temperature(self, x: int) -> int:
        x0, x1, _, _ = self._slider_geometry()
        frac = (float(x) - float(x0)) / max(float(x1 - x0), 1.0)
        return int(round(float(np.clip(frac, 0.0, 1.0)) * 100.0))

    def _draw_temperature_bar(self, dashboard: np.ndarray) -> None:
        x0, x1, cy, _ = self._slider_geometry()
        track_h = 8
        y0 = cy - track_h // 2
        y1 = y0 + track_h

        # Left label
        cv2.putText(
            dashboard,
            "Complexity",
            (x0 - 92, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (210, 210, 215),
            1,
            cv2.LINE_AA,
        )
        # Endpoint markers "0" and "100"
        cv2.putText(
            dashboard,
            "0",
            (x0 - 14, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (150, 155, 165),
            1,
            cv2.LINE_AA,
        )

        # Smooth gradient track background
        track_w = max(1, x1 - x0)
        for dx in range(track_w):
            frac = dx / float(max(track_w - 1, 1))
            col = _temp_bgr(frac)
            # Dim right of the active handle slightly so active fill reads clearly
            if frac * 100.0 > self.temperature:
                col = (col[0] // 3, col[1] // 3, col[2] // 3)
            cv2.line(dashboard, (x0 + dx, y0), (x0 + dx, y1), col, 1)

        cv2.rectangle(dashboard, (x0, y0), (x1, y1), BORDER, 1)

        # Crisp center tick at 50 (balanced tradeoff reference)
        mid_x = (x0 + x1) // 2
        cv2.line(dashboard, (mid_x, y0 - 3), (mid_x, y1 + 3), (210, 210, 215), 1)

        # Draggable thumb handle
        frac_cur = self.temperature / 100.0
        thumb_x = int(round(x0 + frac_cur * track_w))
        thumb_col = _temp_bgr(frac_cur)
        cv2.circle(dashboard, (thumb_x, cy), 8, (245, 245, 248), -1, cv2.LINE_AA)
        cv2.circle(dashboard, (thumb_x, cy), 6, thumb_col, -1, cv2.LINE_AA)
        cv2.circle(dashboard, (thumb_x, cy), 8, (30, 32, 38), 1, cv2.LINE_AA)

        # Numeric readout + mode label on right
        mode = complexity_mode_label(self.temperature)
        cv2.putText(
            dashboard,
            f"{self.temperature:3d} ({mode})",
            (x1 + 12, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            thumb_col,
            1,
            cv2.LINE_AA,
        )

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
        merged_stats.setdefault("complexity_temperature", self.temperature)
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
        bar_top = self.height - STATUS_BAR_H
        cv2.rectangle(dashboard, (0, bar_top), (self.width - 1, self.height - 1), HEADER, -1)
        cv2.line(dashboard, (0, bar_top), (self.width - 1, bar_top), BORDER, 1)
        cv2.putText(
            dashboard,
            status,
            (12, bar_top + STATUS_BAR_H // 2 + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (235, 232, 228),
            1,
            cv2.LINE_AA,
        )
        if recon_mounted:
            self._draw_temperature_bar(dashboard)
        return dashboard

    def _hit_temperature_bar(self, x: int, y: int) -> bool:
        x0, x1, _, bar_top = self._slider_geometry()
        return (bar_top <= y < self.height) and (x0 - 12 <= x <= x1 + 12)

    def on_mouse(self, event: int, x: int, y: int, flags: int, output: Any) -> None:
        # Handle interactive Complexity Temperature Bar before forwarding to 3D panels
        if event == cv2.EVENT_LBUTTONDOWN and self._hit_temperature_bar(x, y):
            self._temp_dragging = True
            self._set_temperature(self._x_to_temperature(x), commit=False)
            return
        if event == cv2.EVENT_MOUSEMOVE and self._temp_dragging:
            self._set_temperature(self._x_to_temperature(x), commit=False)
            return
        if event == cv2.EVENT_LBUTTONUP and self._temp_dragging:
            self._temp_dragging = False
            self._set_temperature(self._x_to_temperature(x), commit=True)
            return
        if event == cv2.EVENT_LBUTTONDBLCLK and self._hit_temperature_bar(x, y):
            self._temp_dragging = False
            self._set_temperature(50, commit=True)
            return

        handle_point_cloud_mouse(event, x, y, flags, self.cloud_view)
        handle_point_cloud_mouse(event, x, y, flags, self.world_view)
        scene = output.scene if output is not None else None
        self.hierarchy_panel.on_mouse(event, x, y, flags, scene, self.ui_state)

    def on_key(self, key: int, output: Any) -> None:
        # Keyboard shortcuts for complexity temperature bar: [ / - (-5), ] / + (+5), 5 (reset 50)
        if key in (ord("["), ord("-")):
            self._set_temperature(self.temperature - 5, commit=True)
            return
        if key in (ord("]"), ord("="), ord("+")):
            self._set_temperature(self.temperature + 5, commit=True)
            return
        if key == ord("5"):
            self._set_temperature(50, commit=True)
            return

        scene = output.scene if output is not None else None
        if self.hierarchy_panel.on_key(key, scene, self.ui_state):
            return
        if key == ord("s") and scene is not None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = Path(SCENE_SNAPSHOT_DIR) / f"scene_{stamp}.json"
            scene.save_json(out_path)
            logger.info("Saved scene snapshot to %s", out_path)

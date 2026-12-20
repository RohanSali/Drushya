"""OpenCV Painter's-algorithm renderer for the simplified primitive 3D world."""
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from cameras.display import (
    BORDER,
    CLOUD_BG,
    FONT,
    HEADER_H,
    OK,
    WARN,
    _label,
    _panel_header,
)
from scene.model import SceneGraph, SceneNode
from world.meshes import cube_subdivided_quads_world, node_world_mesh


class WorldRenderer:
    """Renders a SceneGraph as shaded 3D primitives with orbit/pan/zoom and selection."""

    def __init__(self) -> None:
        self._cache_key: Optional[tuple] = None
        self._cache_img: Optional[np.ndarray] = None
        self._fit_center: Optional[np.ndarray] = None
        self._fit_span: Optional[np.ndarray] = None

    def _collect_visible_leaves(
        self,
        graph: SceneGraph,
        hidden: set,
        selected_id: Optional[str],
    ) -> List[Tuple[SceneNode, bool]]:
        leaves: List[Tuple[SceneNode, bool]] = []

        def _walk(node: SceneNode, ancestor_hidden: bool, ancestor_selected: bool) -> None:
            is_hidden = ancestor_hidden or (node.id in hidden)
            is_sel = ancestor_selected or (node.id == selected_id)
            if not node.children:
                if not is_hidden and node.kind != "group":
                    leaves.append((node, is_sel))
                return
            for ch in node.children:
                _walk(ch, is_hidden, is_sel)

        _walk(graph.root, False, False)
        return leaves

    def _update_aabb_fit(self, leaves: List[Tuple[SceneNode, bool]]) -> Tuple[np.ndarray, np.ndarray]:
        if not leaves:
            return np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32)
        aabbs = [n.aabb() for n, _ in leaves]
        lo = np.min([a[0] for a in aabbs], axis=0).astype(np.float32)
        hi = np.max([a[1] for a in aabbs], axis=0).astype(np.float32)
        center = 0.5 * (lo + hi)
        span = np.maximum(hi - lo, 0.5)

        if self._fit_center is None or self._fit_span is None:
            self._fit_center = center
            self._fit_span = span
        else:
            c_shift = float(np.linalg.norm(center - self._fit_center))
            s_ratio = float(np.max(np.abs(span - self._fit_span) / np.maximum(self._fit_span, 1e-3)))
            if c_shift > 0.10 * float(np.max(self._fit_span)) or s_ratio > 0.10:
                self._fit_center = center
                self._fit_span = span
        return self._fit_center, self._fit_span

    def render(
        self,
        graph: Optional[SceneGraph],
        ui_state: Any,
        view_state: Dict[str, Any],
        width: int,
        height: int,
    ) -> np.ndarray:
        yaw_deg = float(view_state.get("yaw", 42.0))
        pitch_deg = float(view_state.get("pitch", 25.0))
        zoom = float(view_state.get("zoom", 1.0))
        pan_x = float(view_state.get("pan_x", 0.0))
        pan_y = float(view_state.get("pan_y", 0.0))

        ui_key = (
            frozenset(ui_state.hidden),
            ui_state.selected,
            bool(ui_state.show_labels),
        )
        g_ver = graph.version if graph is not None else -1
        key = (g_ver, ui_key, yaw_deg, pitch_deg, zoom, pan_x, pan_y, width, height)
        if key == self._cache_key and self._cache_img is not None:
            return self._cache_img

        panel = np.empty((height, width, 3), dtype=np.uint8)
        panel[:] = CLOUD_BG
        cv2.rectangle(panel, (0, 0), (width - 1, height - 1), BORDER, 1)

        if graph is None:
            _panel_header(panel, "Generated 3D World", tag="waiting", tag_dot=WARN)
            msg = "Waiting for scene reconstruction..."
            tw = cv2.getTextSize(msg, FONT, 0.55, 1)[0][0]
            _label(panel, msg, ((width - tw) // 2, height // 2), color=(120, 120, 120), scale=0.55)
            self._cache_key = key
            self._cache_img = panel
            return panel

        leaves = self._collect_visible_leaves(graph, ui_state.hidden, ui_state.selected)
        n_top_objs = sum(
            1 for c in graph.root.children
            if (not c.is_surface) and c.id not in ui_state.hidden
        )
        _panel_header(
            panel,
            "Generated 3D World",
            "drag: orbit | wheel: zoom | right-drag: pan | L: labels",
            tag=f"{n_top_objs} objects",
            tag_dot=OK,
        )

        if not leaves:
            msg = "All objects hidden"
            tw = cv2.getTextSize(msg, FONT, 0.55, 1)[0][0]
            _label(panel, msg, ((width - tw) // 2, height // 2), color=(120, 120, 120), scale=0.55)
            self._cache_key = key
            self._cache_img = panel
            return panel

        fit_center, fit_span = self._update_aabb_fit(leaves)

        yaw = np.deg2rad(yaw_deg)
        pitch = np.deg2rad(pitch_deg)
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        rot_x = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
        rotation = rot_x @ rot_y

        hx, hy, hz = 0.5 * fit_span
        corners = np.array(
            [
                [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
            ],
            dtype=np.float32,
        )
        rot_corners = (rotation @ corners.T).T
        span_xy = np.maximum(np.ptp(rot_corners[:, :2], axis=0), 0.5)
        margin_x, margin_top, margin_bottom = 20, HEADER_H + 12, 32
        avail_w = width - 2 * margin_x
        avail_h = height - margin_top - margin_bottom
        scale = min(avail_w / float(span_xy[0]), avail_h / float(span_xy[1])) * zoom
        cx_px = width / 2.0 + pan_x
        cy_px = (margin_top + height - margin_bottom) / 2.0 + pan_y

        light_dir = np.array([0.35, 0.75, 0.55], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)

        # Each record: (z_depth, poly_2d, fill_col, is_sel, edge_flags_or_none)
        poly_records = []
        for node, is_sel in leaves:
            rgb = np.clip(node.color, 0.0, 1.0)
            bgr_base = np.array([rgb[2] * 255.0, rgb[1] * 255.0, rgb[0] * 255.0], dtype=np.float32)
            if node.occluded:
                bgr_base = bgr_base * 0.6 + 80.0 * 0.4

            if node.kind == "cube":
                for q_w, n_w, bflags in cube_subdivided_quads_world(node):
                    n_view = rotation @ n_w
                    if float(n_view[2]) <= -0.05:
                        continue
                    q_view = (rotation @ (q_w - fit_center).T).T
                    z_depth = float(q_view[:, 2].mean())
                    shade = 0.35 + 0.65 * max(0.0, float(np.dot(n_view, light_dir)))
                    col = tuple(int(c) for c in np.clip(bgr_base * shade, 0, 255))
                    px = (cx_px + q_view[:, 0] * scale).astype(np.int32)
                    py = (cy_px - q_view[:, 1] * scale).astype(np.int32)
                    poly = np.column_stack((px, py))
                    poly_records.append((z_depth, poly, col, is_sel, bflags))
                continue

            v_world, faces = node_world_mesh(node)
            v_view = (rotation @ (v_world - fit_center).T).T
            node_c_view = rotation @ (node.center.astype(np.float32) - fit_center)

            tris = v_view[faces]
            centroids = tris.mean(axis=1)
            e1 = tris[:, 1] - tris[:, 0]
            e2 = tris[:, 2] - tris[:, 0]
            normals = np.cross(e1, e2)
            norms = np.linalg.norm(normals, axis=1, keepdims=True)
            valid_n = norms[:, 0] > 1e-8
            normals[valid_n] /= norms[valid_n]

            outward = centroids - node_c_view[None, :]
            flip = np.sum(normals * outward, axis=1) < 0.0
            normals[flip] *= -1.0

            front_facing = valid_n & (normals[:, 2] > -0.05)
            for fi in np.flatnonzero(front_facing):
                z_depth = float(centroids[fi, 2])
                shade = 0.35 + 0.65 * max(0.0, float(np.dot(normals[fi], light_dir)))
                col = tuple(int(c) for c in np.clip(bgr_base * shade, 0, 255))
                pts_2d = tris[fi, :, :2]
                px = (cx_px + pts_2d[:, 0] * scale).astype(np.int32)
                py = (cy_px - pts_2d[:, 1] * scale).astype(np.int32)
                poly = np.column_stack((px, py))
                poly_records.append((z_depth, poly, col, is_sel, None))

        # Painter's algorithm: ascending z (back-to-front)
        poly_records.sort(key=lambda r: r[0])

        canvas = panel.copy()
        for _, poly, col, is_sel, bflags in poly_records:
            cv2.fillConvexPoly(canvas, poly, col, lineType=cv2.LINE_8)
            if bflags is not None:
                edge_col = (255, 255, 255) if is_sel else (45, 45, 45)
                thick = 2 if is_sel else 1
                for ei in range(4):
                    if bflags[ei]:
                        p0 = tuple(int(v) for v in poly[ei])
                        p1 = tuple(int(v) for v in poly[(ei + 1) % 4])
                        cv2.line(canvas, p0, p1, edge_col, thick, cv2.LINE_AA)
            elif is_sel:
                cv2.polylines(canvas, [poly], True, (255, 255, 255), 2, cv2.LINE_AA)

        panel[HEADER_H + 1 : height - 1, 1 : width - 1] = canvas[HEADER_H + 1 : height - 1, 1 : width - 1]
        cv2.rectangle(panel, (0, 0), (width - 1, height - 1), BORDER, 1)

        if ui_state.show_labels:
            for c in graph.root.children:
                if c.is_surface or c.id in ui_state.hidden:
                    continue
                cv_pos = rotation @ (c.center.astype(np.float32) - fit_center)
                lx = int(cx_px + cv_pos[0] * scale)
                ly = int(cy_px - cv_pos[1] * scale)
                if 10 <= lx < width - 80 and HEADER_H + 14 <= ly < height - 28:
                    _label(panel, c.id, (lx, ly), color=(30, 30, 30), scale=0.4, thickness=1)

        # Axis gizmo (bottom-right, clear of status bar)
        gx, gy, glen = width - 44, height - 42, 20
        for axis, color, name in (
            (np.array([1, 0, 0], np.float32), (90, 90, 240), "X"),
            (np.array([0, 1, 0], np.float32), (110, 210, 110), "Y"),
            (np.array([0, 0, 1], np.float32), (250, 160, 80), "Z"),
        ):
            v = rotation @ axis
            end = (int(gx + v[0] * glen), int(gy - v[1] * glen))
            cv2.line(panel, (gx, gy), end, color, 2, cv2.LINE_AA)
            _label(panel, name, (end[0] + 4, end[1] + 4), color=color, scale=0.4)

        self._cache_key = key
        self._cache_img = panel
        return panel

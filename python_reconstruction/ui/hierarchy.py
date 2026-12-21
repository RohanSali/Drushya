"""Interactive Scene Hierarchy tree panel, node inspector, and runtime stats."""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Set
import cv2
import numpy as np

from cameras.display import (
    ACCENT,
    BG,
    BORDER,
    FONT,
    HEADER_H,
    MUTED,
    OK,
    SURFACE,
    TEXT,
    WARN,
    _label,
    _panel_header,
)
from perception.config import complexity_mode_label
from scene.model import SceneGraph, SceneNode

ROW_H = 22
INDENT_PX = 16


@dataclass
class UIState:
    hidden: Set[str] = field(default_factory=set)
    collapsed: Set[str] = field(default_factory=set)
    selected: Optional[str] = None
    scroll: int = 0
    show_labels: bool = False


@dataclass
class HierarchyRow:
    node: SceneNode
    depth: int
    has_children: bool
    effectively_visible: bool


def flatten(graph: Optional[SceneGraph], ui_state: UIState) -> List[HierarchyRow]:
    """Flatten visible tree rows in DFS order, respecting collapsed groups."""
    if graph is None:
        return []
    rows: List[HierarchyRow] = []

    def _walk(node: SceneNode, depth: int, ancestor_hidden: bool) -> None:
        eff_vis = (not ancestor_hidden) and (node.id not in ui_state.hidden)
        has_ch = len(node.children) > 0
        rows.append(
            HierarchyRow(
                node=node,
                depth=depth,
                has_children=has_ch,
                effectively_visible=eff_vis,
            )
        )
        if has_ch and node.id not in ui_state.collapsed:
            for child in node.children:
                _walk(child, depth + 1, not eff_vis)

    _walk(graph.root, 0, False)
    return rows


class HierarchyPanel:
    """Renders and handles mouse/keyboard interaction for the Scene Hierarchy panel."""

    def __init__(self, panel_x: int, panel_y: int, width: int, height: int) -> None:
        self.panel_x = int(panel_x)
        self.panel_y = int(panel_y)
        self.width = int(width)
        self.height = int(height)
        self._last_rows: List[HierarchyRow] = []

    def _tree_width(self) -> int:
        return int(self.width * 0.58)

    def _max_visible_rows(self) -> int:
        avail_h = self.height - (HEADER_H + 10) - 32
        return max(1, avail_h // ROW_H)

    def render(
        self,
        graph: Optional[SceneGraph],
        ui_state: UIState,
        stats: Optional[Dict[str, Any]],
        width: int,
        height: int,
    ) -> np.ndarray:
        self.width = width
        self.height = height
        panel = np.empty((height, width, 3), dtype=np.uint8)
        panel[:] = SURFACE
        cv2.rectangle(panel, (0, 0), (width - 1, height - 1), BORDER, 1)

        rows = flatten(graph, ui_state)
        self._last_rows = rows
        n_total = sum(1 for _ in graph.iter_nodes()) if graph is not None else 0
        _panel_header(
            panel,
            "Scene Hierarchy",
            "click: select | eye: hide | H/U/E/C/S",
            tag=f"{n_total} nodes" if graph else "waiting",
            tag_dot=OK if graph else WARN,
        )

        tree_w = self._tree_width()
        top_y = HEADER_H + 6
        bottom_y = height - 32
        cv2.line(panel, (tree_w, HEADER_H + 1), (tree_w, bottom_y), BORDER, 1)

        # Left pane: hierarchy tree
        max_rows = self._max_visible_rows()
        max_scroll = max(0, len(rows) - max_rows)
        ui_state.scroll = int(np.clip(ui_state.scroll, 0, max_scroll))
        visible_rows = rows[ui_state.scroll : ui_state.scroll + max_rows]

        for idx, row in enumerate(visible_rows):
            ry = top_y + idx * ROW_H
            node = row.node
            is_selected = node.id == ui_state.selected
            if is_selected:
                cv2.rectangle(panel, (4, ry), (tree_w - 4, ry + ROW_H - 2), (65, 58, 50), -1)
                cv2.rectangle(panel, (4, ry), (tree_w - 4, ry + ROW_H - 2), ACCENT, 1)

            x0 = 10 + row.depth * INDENT_PX
            cy = ry + ROW_H // 2 - 1

            # Expand/collapse triangle
            if row.has_children:
                if node.id in ui_state.collapsed:
                    tri = np.array([[x0, cy - 4], [x0 + 6, cy], [x0, cy + 4]], dtype=np.int32)
                else:
                    tri = np.array([[x0 - 1, cy - 3], [x0 + 7, cy - 3], [x0 + 3, cy + 4]], dtype=np.int32)
                cv2.fillConvexPoly(panel, tri, TEXT, lineType=cv2.LINE_AA)

            # Eye visibility toggle icon
            eye_x = x0 + 18
            if row.effectively_visible:
                cv2.circle(panel, (eye_x, cy), 4, OK, -1, cv2.LINE_AA)
            else:
                cv2.circle(panel, (eye_x, cy), 4, MUTED, 1, cv2.LINE_AA)

            # Color swatch
            sw_x = eye_x + 12
            rgb = np.clip(node.color, 0.0, 1.0)
            bgr = (int(rgb[2] * 255), int(rgb[1] * 255), int(rgb[0] * 255))
            cv2.rectangle(panel, (sw_x, cy - 5), (sw_x + 10, cy + 5), bgr, -1)
            cv2.rectangle(panel, (sw_x, cy - 5), (sw_x + 10, cy + 5), BORDER, 1)

            # Text label (clean generic ID)
            suffix = " (pred)" if (node.completed or node.occluded) else ""
            txt = f"{node.id}{suffix}"
            fg = TEXT if row.effectively_visible else MUTED
            _label(panel, txt, (sw_x + 16, cy + 4), color=fg, scale=0.40)

        # Right pane: selected node details + pipeline stats
        rx = tree_w + 10
        iy = top_y + 12
        _label(panel, "Inspector", (rx, iy), color=ACCENT, scale=0.45)
        iy += 18

        sel_node = graph.find(ui_state.selected) if (graph is not None and ui_state.selected) else None
        if sel_node is not None:
            yaw_deg = math.degrees(sel_node.yaw)
            c = sel_node.center
            s = sel_node.size
            col = sel_node.color
            lines = [
                f"ID: {sel_node.id}",
                f"Label: {sel_node.label} ({sel_node.kind})",
                f"Pos: ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f})",
                f"Size: ({s[0]:.2f}, {s[1]:.2f}, {s[2]:.2f})",
                f"Yaw: {yaw_deg:.1f} deg",
                f"Color: ({col[0]:.2f}, {col[1]:.2f}, {col[2]:.2f})",
                f"Conf: {sel_node.confidence:.2f} | Pts: {sel_node.point_count}",
                f"Pred: {sel_node.completed} | Occl: {sel_node.occluded}",
                f"Children: {len(sel_node.children)}",
            ]
        else:
            lines = ["Select a node in the tree", "to inspect its properties."]

        for line in lines:
            _label(panel, line, (rx, iy), color=TEXT if sel_node else MUTED, scale=0.38)
            iy += 16

        iy += 8
        cv2.line(panel, (rx, iy - 6), (width - 10, iy - 6), BORDER, 1)
        _label(panel, "Pipeline Stats", (rx, iy + 8), color=ACCENT, scale=0.45)
        iy += 24

        st = stats or {}
        timings = st.get("timings", {})
        sem_on = st.get("semantic_enabled", False)
        sem_ms = st.get("semantic_ms", 0.0)
        temp_val = int(st.get("complexity_temperature", 50))
        stat_lines = [
            f"Complexity: {temp_val} ({complexity_mode_label(temp_val)})",
            f"Sync: {st.get('sync_id', 0)} ({'complete' if st.get('complete', False) else 'partial'})",
            f"Skew: {st.get('skew_ms') if st.get('skew_ms') is not None else '-'} ms",
            f"Perception: {st.get('perception_hz', 0.0):.1f} Hz ({timings.get('total_ms', 0.0):.1f} ms)",
            f"  vox:{timings.get('voxelize_ms', 0.0):.0f} seg:{timings.get('segment_ms', 0.0):.0f} cl:{timings.get('cluster_ms', 0.0):.0f} det:{timings.get('detect_ms', 0.0):.0f}",
            f"Semantics: {'ON' if sem_on else 'OFF'} ({sem_ms:.0f} ms)",
            f"Error: {st.get('error') or 'none'}",
        ]
        for line in stat_lines:
            if iy < bottom_y - 4:
                _label(panel, line, (rx, iy), color=TEXT, scale=0.36)
                iy += 15

        return panel

    def on_mouse(
        self,
        event: int,
        x: int,
        y: int,
        flags: int,
        graph: Optional[SceneGraph],
        ui_state: UIState,
    ) -> bool:
        if not (
            self.panel_x <= x < self.panel_x + self.width
            and self.panel_y <= y < self.panel_y + self.height
        ):
            return False

        lx = x - self.panel_x
        ly = y - self.panel_y
        tree_w = self._tree_width()

        if event == cv2.EVENT_MOUSEWHEEL and lx < tree_w:
            wheel_delta = (flags >> 16) & 0xFFFF
            if wheel_delta & 0x8000:
                wheel_delta -= 0x10000
            step = -1 if wheel_delta > 0 else 1
            ui_state.scroll = max(0, ui_state.scroll + step)
            return True

        if event == cv2.EVENT_LBUTTONDOWN and lx < tree_w:
            rows = flatten(graph, ui_state) if graph is not None else self._last_rows
            top_y = HEADER_H + 6
            idx = (ly - top_y) // ROW_H
            if 0 <= idx:
                row_idx = ui_state.scroll + idx
                if 0 <= row_idx < len(rows):
                    row = rows[row_idx]
                    node = row.node
                    x0 = 10 + row.depth * INDENT_PX
                    if row.has_children and (x0 - 4 <= lx <= x0 + 10):
                        if node.id in ui_state.collapsed:
                            ui_state.collapsed.remove(node.id)
                        else:
                            ui_state.collapsed.add(node.id)
                    elif x0 + 11 <= lx <= x0 + 26:
                        if node.id in ui_state.hidden:
                            ui_state.hidden.remove(node.id)
                        else:
                            ui_state.hidden.add(node.id)
                    else:
                        ui_state.selected = node.id
                    return True
        return False

    def on_key(self, key: int, graph: Optional[SceneGraph], ui_state: UIState) -> bool:
        if key == ord("h"):
            if ui_state.selected:
                if ui_state.selected in ui_state.hidden:
                    ui_state.hidden.remove(ui_state.selected)
                else:
                    ui_state.hidden.add(ui_state.selected)
            return True
        if key == ord("u"):
            ui_state.hidden.clear()
            return True
        if key == ord("e"):
            ui_state.collapsed.clear()
            return True
        if key == ord("c") and graph is not None:
            for node, _ in graph.iter_nodes():
                if node.children and node.id != graph.root.id:
                    ui_state.collapsed.add(node.id)
            return True
        if key == ord("l"):
            ui_state.show_labels = not ui_state.show_labels
            return True
        return False

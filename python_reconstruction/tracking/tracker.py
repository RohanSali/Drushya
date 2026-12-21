"""Generic temporal scene tracker with Hungarian association, EMA smoothing, and hierarchical grouping."""
import copy
from dataclasses import dataclass, field
import math
from typing import Dict, FrozenSet, List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.config import PerceptionConfig
from perception.pipeline import PerceptionResult
from scene.ids import IdAllocator
from scene.model import (
    COMPOUND_PREFIX,
    Detection,
    GROUP,
    ROOT_ID,
    SceneGraph,
    SceneNode,
    angle_diff_box,
    canonicalize_box_yaw,
    recompute_group_bounds,
)
from tracking.hierarchy import build_hierarchy


@dataclass
class _Track:
    track_id: Optional[str]
    kind: str
    center: np.ndarray
    size: np.ndarray
    yaw: float
    color: np.ndarray
    confidence: float
    point_count: int
    completed: bool
    occluded: bool = False
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    rotation: Optional[np.ndarray] = None
    is_surface: bool = False
    plane_key: Optional[Tuple[float, float, float, float]] = None
    semantic_votes: Dict[str, float] = field(default_factory=dict)
    semantic_instance: Optional[int] = None
    children: List["_Track"] = field(default_factory=list)


def _node_changed(a: SceneNode, b: SceneNode) -> bool:
    if a.id != b.id or a.kind != b.kind or a.label != b.label:
        return True
    if a.completed != b.completed or a.occluded != b.occluded:
        return True
    if np.linalg.norm(a.center - b.center) > 0.01:
        return True
    if np.linalg.norm(a.size - b.size) > 0.01:
        return True
    if abs(angle_diff_box(a.yaw, b.yaw)) > math.radians(1.0):
        return True
    if np.linalg.norm(a.color - b.color) > 0.01:
        return True
    if len(a.children) != len(b.children):
        return True
    return any(_node_changed(ca, cb) for ca, cb in zip(a.children, b.children))


class SceneTracker:
    """Associates frame detections into a persistent, ID-stable hierarchical SceneGraph."""

    def __init__(
        self,
        cfg: Optional[PerceptionConfig] = None,
        allocator: Optional[IdAllocator] = None,
    ) -> None:
        self.cfg = cfg or PerceptionConfig()
        self.allocator = allocator or IdAllocator()
        self._surface_tracks: List[_Track] = []
        self._object_tracks: List[_Track] = []
        self._hier_group_ids: Dict[FrozenSet[str], str] = {}
        self._version = 0
        self._last_graph: Optional[SceneGraph] = None

    def reset(self) -> None:
        """Clear all tracked objects, surfaces, hierarchy IDs, and allocator counters."""
        self.allocator.reset()
        self._surface_tracks.clear()
        self._object_tracks.clear()
        self._hier_group_ids.clear()
        self._version = 0
        self._last_graph = None

    def _allocate_id(self, track: _Track) -> str:
        prefix = COMPOUND_PREFIX if track.kind == GROUP else track.kind
        return self.allocator.next(prefix)

    def _confirm_track(self, track: _Track) -> None:
        if not track.confirmed:
            track.confirmed = True
            if track.track_id is None:
                track.track_id = self._allocate_id(track)
        for child in track.children:
            self._confirm_track(child)

    def _new_track_from_det(self, det: Detection, auto_confirm: bool = False) -> _Track:
        children = [self._new_track_from_det(c, auto_confirm=auto_confirm) for c in det.children]
        tr = _Track(
            track_id=None,
            kind=det.kind,
            center=det.center.astype(np.float64).copy(),
            size=det.size.astype(np.float64).copy(),
            yaw=float(det.yaw),
            color=det.color.astype(np.float32).copy(),
            confidence=float(det.confidence),
            point_count=int(det.point_count),
            completed=bool(det.completed),
            rotation=det.rotation.copy() if det.rotation is not None else None,
            is_surface=bool(det.is_surface),
            plane_key=det.plane_key,
            semantic_votes=dict(det.semantic_votes),
            semantic_instance=det.semantic_instance,
            children=children,
        )
        if auto_confirm or self.cfg.track_confirm_hits <= 1:
            self._confirm_track(tr)
        return tr

    def _ema_update_track(self, tr: _Track, det: Detection) -> None:
        alpha = float(self.cfg.pose_smoothing)
        tr.center = (1.0 - alpha) * tr.center + alpha * det.center
        tr.size = (1.0 - alpha) * tr.size + alpha * det.size
        tr.color = ((1.0 - alpha) * tr.color + alpha * det.color).astype(np.float32)

        if det.rotation is not None:
            tr.rotation = det.rotation.copy()
            tr.yaw = 0.0
        elif tr.kind == "cube":
            diff = angle_diff_box(det.yaw, tr.yaw)
            tr.yaw, tr.size = canonicalize_box_yaw(tr.yaw + alpha * diff, tr.size)
            tr.rotation = None
        else:
            tr.yaw = 0.0
            tr.rotation = None

        tr.confidence = float(det.confidence)
        tr.point_count = int(det.point_count)
        tr.completed = bool(det.completed)
        tr.occluded = False
        tr.hits += 1
        tr.misses = 0
        tr.plane_key = det.plane_key
        tr.semantic_instance = det.semantic_instance

        # Decay and accumulate semantic hints (stored as metadata only; never overrides generic naming)
        for k in list(tr.semantic_votes.keys()):
            tr.semantic_votes[k] *= 0.8
            if tr.semantic_votes[k] < 0.05:
                del tr.semantic_votes[k]
        for k, v in det.semantic_votes.items():
            tr.semantic_votes[k] = tr.semantic_votes.get(k, 0.0) + v

        if det.children:
            self._update_children(tr, det.children)

        if not tr.confirmed and tr.hits >= self.cfg.track_confirm_hits:
            self._confirm_track(tr)

    def _update_children(self, parent: _Track, det_children: List[Detection]) -> None:
        old_children = parent.children
        if not old_children:
            parent.children = [
                self._new_track_from_det(dc, auto_confirm=parent.confirmed)
                for dc in det_children
            ]
            return

        n_old = len(old_children)
        n_new = len(det_children)
        cost = np.full((n_old, n_new), 1e6, dtype=np.float64)
        for i, oc in enumerate(old_children):
            for j, dc in enumerate(det_children):
                dist = float(np.linalg.norm(oc.center - dc.center))
                if dist <= 0.5:
                    mismatch = 0.2 if oc.kind != dc.kind else 0.0
                    cost[i, j] = dist + mismatch

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_old = set()
        matched_new = set()
        new_children: List[_Track] = []
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < 1e5:
                matched_old.add(r)
                matched_new.add(c)
                self._ema_update_track(old_children[r], det_children[c])
                if parent.confirmed and not old_children[r].confirmed:
                    self._confirm_track(old_children[r])
                new_children.append(old_children[r])

        # Grace period for briefly occluded child parts so partial sync frames don't reset IDs
        for i, oc in enumerate(old_children):
            if i not in matched_old:
                oc.misses += 1
                oc.occluded = True
                if oc.confirmed and oc.misses <= 3:
                    new_children.append(oc)

        for j, dc in enumerate(det_children):
            if j not in matched_new:
                new_children.append(self._new_track_from_det(dc, auto_confirm=parent.confirmed))

        parent.children = new_children

    def _update_surfaces(self, dets: List[Detection]) -> None:
        if not self._surface_tracks:
            for d in dets:
                self._surface_tracks.append(self._new_track_from_det(d, auto_confirm=True))
            return

        n_t = len(self._surface_tracks)
        n_d = len(dets)
        matched_t = set()
        matched_d = set()

        if n_d > 0:
            cost = np.full((n_t, n_d), 1e6, dtype=np.float64)
            cos_thresh = math.cos(math.radians(15.0))
            for i, tr in enumerate(self._surface_tracks):
                if tr.plane_key is None:
                    continue
                n1 = np.array(tr.plane_key[:3], dtype=np.float64)
                o1 = tr.plane_key[3]
                for j, det in enumerate(dets):
                    if det.plane_key is None:
                        continue
                    n2 = np.array(det.plane_key[:3], dtype=np.float64)
                    o2 = det.plane_key[3]
                    dot_n = float(np.dot(n1, n2))
                    if abs(dot_n) < cos_thresh:
                        continue
                    do = abs(o1 - (o2 if dot_n >= 0 else -o2))
                    if do > 0.30:
                        continue
                    c_dist = float(np.linalg.norm(tr.center - det.center))
                    if c_dist > max(1.5, float(np.max(tr.size))):
                        continue
                    cost[i, j] = do + 0.1 * c_dist

            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < 1e5:
                    matched_t.add(r)
                    matched_d.add(c)
                    self._ema_update_track(self._surface_tracks[r], dets[c])

        surviving: List[_Track] = []
        for i, tr in enumerate(self._surface_tracks):
            if i in matched_t:
                surviving.append(tr)
            else:
                tr.misses += 1
                tr.occluded = True
                if tr.misses <= self.cfg.track_max_misses:
                    surviving.append(tr)

        for j, det in enumerate(dets):
            if j not in matched_d:
                surviving.append(self._new_track_from_det(det, auto_confirm=True))

        self._surface_tracks = surviving

    def _update_objects(self, dets: List[Detection]) -> None:
        if not self._object_tracks:
            for d in dets:
                self._object_tracks.append(self._new_track_from_det(d))
            return

        n_t = len(self._object_tracks)
        n_d = len(dets)
        matched_t = set()
        matched_d = set()

        if n_d > 0:
            cost = np.full((n_t, n_d), 1e6, dtype=np.float64)
            for i, tr in enumerate(self._object_tracks):
                gate = max(self.cfg.track_gate, 0.5 * float(np.max(tr.size)))
                for j, det in enumerate(dets):
                    # Keep structural consistency: never force a compound group onto a leaf or vice versa
                    if (tr.kind == GROUP) != (det.kind == GROUP):
                        continue
                    d_center = float(np.linalg.norm(tr.center - det.center))
                    if d_center > gate:
                        continue
                    d_col = float(np.linalg.norm(tr.color - det.color))
                    mismatch = 0.3 if tr.kind != det.kind else 0.0
                    cost[i, j] = d_center + 0.5 * d_col + mismatch

            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < 1e5:
                    matched_t.add(r)
                    matched_d.add(c)
                    self._ema_update_track(self._object_tracks[r], dets[c])

        surviving: List[_Track] = []
        for i, tr in enumerate(self._object_tracks):
            if i in matched_t:
                surviving.append(tr)
            else:
                tr.misses += 1
                tr.occluded = True
                if tr.confirmed and tr.misses <= self.cfg.track_max_misses:
                    surviving.append(tr)

        for j, det in enumerate(dets):
            if j not in matched_d:
                surviving.append(self._new_track_from_det(det))

        # Retire stale occluded tracks immediately if a newly active track replaced them at the same spot
        active_confirmed = [t for t in surviving if t.confirmed and t.misses == 0]
        cleaned: List[_Track] = []
        for tr in surviving:
            if tr.misses >= 2 and any(
                (t is not tr) and float(np.linalg.norm(t.center - tr.center)) <= 0.30
                for t in active_confirmed
            ):
                continue
            cleaned.append(tr)
        self._object_tracks = cleaned

    def _resolve_hier_group_id(self, member_sig: FrozenSet[str]) -> str:
        if member_sig in self._hier_group_ids:
            return self._hier_group_ids[member_sig]

        # Reuse existing group ID if Jaccard overlap >= 0.5
        best_sig = None
        best_iou = 0.0
        for sig in self._hier_group_ids:
            inter = len(sig & member_sig)
            union = len(sig | member_sig)
            iou = inter / float(union) if union else 0.0
            if iou >= 0.5 and iou > best_iou:
                best_iou = iou
                best_sig = sig

        if best_sig is not None:
            gid = self._hier_group_ids.pop(best_sig)
            self._hier_group_ids[member_sig] = gid
            return gid

        gid = self.allocator.next(COMPOUND_PREFIX)
        self._hier_group_ids[member_sig] = gid
        return gid

    def _track_to_node(self, tr: _Track, parent_id: str) -> SceneNode:
        assert tr.track_id is not None
        children = [
            self._track_to_node(c, tr.track_id)
            for c in tr.children
            if c.confirmed and c.track_id
        ]
        attrs: Dict[str, object] = {}
        if tr.semantic_votes:
            best_lbl, best_val = max(tr.semantic_votes.items(), key=lambda kv: kv[1])
            if best_val >= 1.0:
                attrs["semantic_hint"] = best_lbl

        label = COMPOUND_PREFIX if tr.kind == GROUP else tr.kind
        node = SceneNode(
            id=tr.track_id,
            kind=tr.kind,
            label=label,
            center=tr.center.copy(),
            size=tr.size.copy(),
            yaw=float(tr.yaw),
            color=tr.color.copy(),
            confidence=float(tr.confidence),
            point_count=int(tr.point_count),
            completed=bool(tr.completed),
            occluded=bool(tr.occluded),
            children=children,
            parent_id=parent_id,
            rotation=tr.rotation.copy() if tr.rotation is not None else None,
            is_surface=bool(tr.is_surface),
            semantic_instance=tr.semantic_instance,
            attributes=attrs,
        )
        if node.children:
            recompute_group_bounds(node)
        return node

    def update(self, result: PerceptionResult, confirm_immediately: bool = False) -> SceneGraph:
        prev_confirm = self.cfg.track_confirm_hits
        if confirm_immediately:
            self.cfg = copy.copy(self.cfg)
            self.cfg.track_confirm_hits = 1
        try:
            self._update_surfaces(result.surface_detections)
            self._update_objects(result.object_detections)
        finally:
            if confirm_immediately:
                self.cfg.track_confirm_hits = prev_confirm

        surface_nodes = [
            self._track_to_node(st, ROOT_ID)
            for st in self._surface_tracks
            if st.confirmed
        ]
        object_nodes = [
            self._track_to_node(ot, ROOT_ID)
            for ot in self._object_tracks
            if ot.confirmed
        ]

        # Semantic + appearance-aware agglomerative hierarchical grouping
        if self.cfg.hierarchy_levels and len(object_nodes) >= 2:
            grouped_objects = build_hierarchy(
                object_nodes,
                levels=self.cfg.hierarchy_levels,
                group_id_fn=self._resolve_hier_group_id,
                parent_id=ROOT_ID,
                color_delta_e=self.cfg.hierarchy_color_delta_e,
            )
        else:
            grouped_objects = object_nodes

        children = surface_nodes + grouped_objects
        root = SceneNode(
            id=ROOT_ID,
            kind=GROUP,
            label=ROOT_ID,
            center=np.zeros(3, dtype=np.float64),
            size=np.ones(3, dtype=np.float64),
            yaw=0.0,
            color=np.array([0.6, 0.6, 0.6], dtype=np.float32),
            confidence=1.0,
            point_count=sum(c.point_count for c in children),
            children=children,
        )
        if root.children:
            recompute_group_bounds(root)

        changed = self._last_graph is None or _node_changed(self._last_graph.root, root)
        if changed:
            self._version += 1

        graph = SceneGraph(root=root, version=self._version)
        self._last_graph = graph
        return copy.deepcopy(graph)

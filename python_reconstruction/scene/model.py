"""Generic hierarchical 3D scene representation."""
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
import numpy as np

PRIMITIVE_KINDS = ("cube", "sphere", "cylinder", "cone")
GROUP = "group"
ROOT_ID = "Scene"
COMPOUND_PREFIX = "compound_object"


def rotation_matrix(yaw: float) -> np.ndarray:
    """Return the 3x3 rotation matrix R_y(yaw) around +Y."""
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )


def canonicalize_box_yaw(yaw: float, size: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Canonicalize a gravity-aligned box yaw into [-pi/4, pi/4) by rotating
    in 90-degree increments and swapping (size_x, size_z) on odd 90-degree turns.
    """
    s = np.asarray(size, dtype=np.float64).copy()
    a = ((yaw + math.pi) % (2.0 * math.pi)) - math.pi
    quarter = math.pi / 2.0
    k = round(a / quarter)
    a_canon = a - k * quarter
    if a_canon >= math.pi / 4.0:
        a_canon -= quarter
        k += 1
    elif a_canon < -math.pi / 4.0:
        a_canon += quarter
        k -= 1
    if abs(k) % 2 == 1:
        s[0], s[2] = s[2], s[0]
    return float(a_canon), s


def angle_diff_box(a: float, b: float) -> float:
    """Smallest signed angular difference (a - b) modulo pi/2 in [-pi/4, pi/4)."""
    quarter = math.pi / 2.0
    diff = (a - b) % quarter
    if diff >= math.pi / 4.0:
        diff -= quarter
    return float(diff)


@dataclass
class Detection:
    """Frame-level pre-tracking detection produced by the perception pipeline."""

    kind: str
    label: str
    center: np.ndarray
    size: np.ndarray
    yaw: float
    color: np.ndarray
    confidence: float
    point_count: int
    completed: bool = False
    children: List["Detection"] = field(default_factory=list)
    rotation: Optional[np.ndarray] = None
    is_surface: bool = False
    plane_key: Optional[Tuple[float, float, float, float]] = None
    semantic_votes: Dict[str, float] = field(default_factory=dict)
    semantic_instance: Optional[int] = None


@dataclass
class SceneNode:
    """A node (basic 3D primitive leaf or compound_object group) in the Scene hierarchy."""

    id: str
    kind: str
    label: str
    center: np.ndarray
    size: np.ndarray
    yaw: float = 0.0
    color: np.ndarray = field(default_factory=lambda: np.array([0.7, 0.7, 0.7], dtype=np.float32))
    confidence: float = 1.0
    point_count: int = 0
    completed: bool = False
    occluded: bool = False
    children: List["SceneNode"] = field(default_factory=list)
    parent_id: Optional[str] = None
    rotation: Optional[np.ndarray] = None
    is_surface: bool = False
    semantic_instance: Optional[int] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, dtype=np.float64)
        self.size = np.asarray(self.size, dtype=np.float64)
        self.color = np.asarray(self.color, dtype=np.float32)
        if self.rotation is not None:
            self.rotation = np.asarray(self.rotation, dtype=np.float64)

    def rotation_mat(self) -> np.ndarray:
        """Return 3x3 world rotation matrix (custom 3D rotation if set, else R_y(yaw))."""
        if self.rotation is not None:
            return self.rotation
        return rotation_matrix(self.yaw)

    def aabb(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (min_xyz, max_xyz) world axis-aligned bounding box."""
        if self.kind == "cube":
            r = np.abs(self.rotation_mat())
            half = r @ (0.5 * self.size)
        else:
            half = 0.5 * self.size
        return self.center - half, self.center + half

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "center": [float(v) for v in self.center],
            "size": [float(v) for v in self.size],
            "yaw": float(self.yaw),
            "color": [float(v) for v in self.color],
            "confidence": float(self.confidence),
            "point_count": int(self.point_count),
            "completed": bool(self.completed),
            "occluded": bool(self.occluded),
            "is_surface": bool(self.is_surface),
            "parent_id": self.parent_id,
            "attributes": dict(self.attributes),
            "children": [child.to_dict() for child in self.children],
        }
        if self.rotation is not None:
            d["rotation"] = [[float(x) for x in row] for row in self.rotation]
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SceneNode":
        children = [cls.from_dict(c) for c in data.get("children", [])]
        rot = np.asarray(data["rotation"], dtype=np.float64) if "rotation" in data else None
        node = cls(
            id=data["id"],
            kind=data["kind"],
            label=data["label"],
            center=np.asarray(data["center"], dtype=np.float64),
            size=np.asarray(data["size"], dtype=np.float64),
            yaw=float(data.get("yaw", 0.0)),
            color=np.asarray(data.get("color", [0.7, 0.7, 0.7]), dtype=np.float32),
            confidence=float(data.get("confidence", 1.0)),
            point_count=int(data.get("point_count", 0)),
            completed=bool(data.get("completed", False)),
            occluded=bool(data.get("occluded", False)),
            children=children,
            parent_id=data.get("parent_id"),
            rotation=rot,
            is_surface=bool(data.get("is_surface", False)),
            attributes=dict(data.get("attributes", {})),
        )
        for c in node.children:
            c.parent_id = node.id
        return node


def recompute_group_bounds(node: SceneNode) -> None:
    """Recursively update group center/size from the AABB of its children."""
    if not node.children:
        return
    mins = []
    maxs = []
    for child in node.children:
        recompute_group_bounds(child)
        c_lo, c_hi = child.aabb()
        mins.append(c_lo)
        maxs.append(c_hi)
    lo = np.min(np.vstack(mins), axis=0)
    hi = np.max(np.vstack(maxs), axis=0)
    node.center = 0.5 * (lo + hi)
    node.size = np.maximum(hi - lo, 1e-4)
    node.yaw = 0.0
    node.rotation = None


class SceneGraph:
    """Hierarchical 3D scene graph rooted at Scene."""

    def __init__(self, root: SceneNode, version: int = 0) -> None:
        self.root = root
        self.version = int(version)

    def iter_nodes(self) -> Iterator[Tuple[SceneNode, int]]:
        """Yield (node, depth) in pre-order DFS starting at root (depth 0)."""
        def _walk(node: SceneNode, d: int) -> Iterator[Tuple[SceneNode, int]]:
            yield node, d
            for child in node.children:
                yield from _walk(child, d + 1)

        yield from _walk(self.root, 0)

    def find(self, node_id: str) -> Optional[SceneNode]:
        for node, _ in self.iter_nodes():
            if node.id == node_id:
                return node
        return None

    def parent_of(self, node_id: str) -> Optional[SceneNode]:
        def _walk(node: SceneNode) -> Optional[SceneNode]:
            for child in node.children:
                if child.id == node_id:
                    return node
                res = _walk(child)
                if res is not None:
                    return res
            return None

        return _walk(self.root)

    def leaves(self) -> List[SceneNode]:
        return [n for n, _ in self.iter_nodes() if not n.children]

    def depth(self) -> int:
        max_d = 0
        for _, d in self.iter_nodes():
            if d > max_d:
                max_d = d
        return max_d

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "root": self.root.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SceneGraph":
        return cls(
            root=SceneNode.from_dict(data["root"]),
            version=int(data.get("version", 0)),
        )

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

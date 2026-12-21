"""Optional 2D AI instance segmentation (Ultralytics YOLO-seg) lifted onto 3D voxels and clusters."""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from processing.fusion import FusedCloud
from utils.logging import get_logger

logger = get_logger(__name__)

# Normalized aliases for common COCO labels; all other indoor/outdoor COCO classes are kept as-is.
COCO_ALIASES: Dict[str, str] = {
    "dining table": "table",
    "couch": "sofa",
    "sports ball": "ball",
    "potted plant": "plant",
}


@dataclass
class SemanticResult:
    sync_id: int
    created_at: float
    masks: Dict[int, List[Tuple[str, float, np.ndarray]]]


@dataclass
class VoxelSemantics:
    instance_ids: np.ndarray                 # int32 (M,), -1 = unmasked
    instance_labels: Dict[int, Tuple[str, float]]  # inst_id -> (label, max_conf)


class SemanticSegmenter:
    """Lazy-loading wrapper around Ultralytics YOLO segmentation (all indoor & outdoor classes)."""

    def __init__(self, model_path: str, conf: float = 0.35, imgsz: int = 640) -> None:
        self.model_path = str(model_path)
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.available = False
        self._model = None

        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as exc:
            logger.warning("Semantic segmentation disabled (ultralytics unavailable: %s)", exc)
            return

        target = self.model_path if Path(self.model_path).is_file() else "yolo11n-seg.pt"
        try:
            self._model = YOLO(target)
            self.available = True
            logger.info("SemanticSegmenter loaded model: %s", target)
        except Exception as exc:
            logger.warning("Semantic segmentation disabled (failed to load %s: %s)", target, exc)
            self.available = False

    def infer(
        self, frames_by_cam: Dict[int, dict], sync_id: int = 0, created_at: float = 0.0
    ) -> Optional[SemanticResult]:
        if not self.available or self._model is None or not frames_by_cam:
            return None

        cam_ids = sorted(frames_by_cam.keys())
        images = [frames_by_cam[cid]["rgb"] for cid in cam_ids]
        results = self._model.predict(
            images,
            imgsz=self.imgsz,
            conf=self.conf,
            verbose=False,
            retina_masks=True,
        )

        masks_out: Dict[int, List[Tuple[str, float, np.ndarray]]] = {}
        for cid, res in zip(cam_ids, results):
            cam_masks: List[Tuple[str, float, np.ndarray]] = []
            if res.masks is not None and res.boxes is not None:
                m_data = res.masks.data.cpu().numpy() > 0.5
                cls_ids = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy().astype(float)
                names = res.names
                for mask_arr, cls_idx, conf_val in zip(m_data, cls_ids, confs):
                    raw_name = str(names.get(int(cls_idx), "")).strip().lower()
                    if not raw_name:
                        continue
                    mapped = COCO_ALIASES.get(raw_name, raw_name.replace(" ", "_"))
                    cam_masks.append((mapped, float(conf_val), mask_arr))
            masks_out[cid] = cam_masks

        return SemanticResult(sync_id=sync_id, created_at=created_at, masks=masks_out)


def lift_voxel_instances(
    result: Optional[SemanticResult],
    fused: FusedCloud,
    vox_inverse: np.ndarray,
    n_voxels: int,
    candidate_mask: Optional[np.ndarray] = None,
    min_conf: float = 0.0,
) -> VoxelSemantics:
    """
    Lift multi-view 2D instance masks into 3D-consistent per-voxel instance IDs.

    - Masks from different cameras with the same class and >=25% 3D voxel overlap
      are fused into a single 3D semantic instance.
    - Masks from different cameras with >=35% 3D voxel overlap (even with conflicting
      class guesses, e.g. a cube called "tv" vs "suitcase" from two views) are also
      fused under the higher-confidence label so cross-view misclassifications never
      slice a single physical object in half.
    - When two distinct instances overlap on a voxel (e.g. a small foreground object
      in front of a larger furniture mask), the tighter/higher-confidence instance wins.
    """
    inst_ids = np.full(n_voxels, -1, dtype=np.int32)
    inst_labels: Dict[int, Tuple[str, float]] = {}
    if result is None or len(fused.points) == 0 or n_voxels == 0:
        return VoxelSemantics(instance_ids=inst_ids, instance_labels=inst_labels)

    # Collect per-(cam, mask) 3D voxel sets
    raw_masks: List[Tuple[int, str, float, np.ndarray]] = []
    for cam_id, cam_detections in result.masks.items():
        if not cam_detections:
            continue
        in_cam = fused.camera_ids == cam_id
        if not in_cam.any():
            continue
        cam_pix = fused.pixels[in_cam]
        cam_vox = vox_inverse[in_cam]
        if candidate_mask is not None:
            keep = candidate_mask[cam_vox]
            if not keep.any():
                continue
            cam_pix = cam_pix[keep]
            cam_vox = cam_vox[keep]

        u = cam_pix[:, 0]
        v = cam_pix[:, 1]
        for label, conf, mask_2d in cam_detections:
            if conf < min_conf:
                continue
            mh, mw = mask_2d.shape[:2]
            in_bounds = (u >= 0) & (u < mw) & (v >= 0) & (v < mh)
            if not in_bounds.any():
                continue
            hit = mask_2d[v[in_bounds], u[in_bounds]]
            if not hit.any():
                continue
            v_set = np.unique(cam_vox[in_bounds][hit])
            if len(v_set) >= 8:
                raw_masks.append((cam_id, label, conf, v_set))

    if not raw_masks:
        return VoxelSemantics(instance_ids=inst_ids, instance_labels=inst_labels)

    # Union-find to fuse overlapping masks across cameras
    n_m = len(raw_masks)
    parent = list(range(n_m))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    vsets = [set(rm[3].tolist()) for rm in raw_masks]
    for i in range(n_m):
        cam_i, lbl_i = raw_masks[i][0], raw_masks[i][1]
        for j in range(i + 1, n_m):
            cam_j, lbl_j = raw_masks[j][0], raw_masks[j][1]
            inter = len(vsets[i] & vsets[j])
            if inter == 0:
                continue
            denom = min(len(vsets[i]), len(vsets[j]))
            overlap = inter / float(denom)
            union_sz = len(vsets[i]) + len(vsets[j]) - inter
            iou = inter / float(max(union_sz, 1))
            same_class_merge = (lbl_i == lbl_j) and (overlap >= 0.25)
            # Only fuse conflicting cross-view labels when they cover essentially the same 3D object
            # (high 3D IoU >= 0.55), never fusing a small foreground object into a large background one.
            cross_view_conflict_merge = (cam_i != cam_j) and (iou >= 0.55)
            if same_class_merge or cross_view_conflict_merge:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: Dict[int, List[int]] = {}
    for i in range(n_m):
        groups.setdefault(_find(i), []).append(i)

    # Merge voxel sets per 3D instance and paint voxels (prefer tighter/higher-conf masks)
    merged: List[Tuple[int, str, float, np.ndarray]] = []
    for new_id, idxs in enumerate(groups.values()):
        best_i = max(idxs, key=lambda idx: raw_masks[idx][2])
        lbl = raw_masks[best_i][1]
        max_conf = raw_masks[best_i][2]
        vox_union = np.unique(np.concatenate([raw_masks[i][3] for i in idxs]))
        merged.append((new_id, lbl, max_conf, vox_union))
        inst_labels[new_id] = (lbl, max_conf)

    # Sort largest first so smaller foreground instances overwrite larger background instances
    merged.sort(key=lambda item: (-len(item[3]), item[2]))
    for new_id, _, _, vox_union in merged:
        inst_ids[vox_union] = new_id

    return VoxelSemantics(instance_ids=inst_ids, instance_labels=inst_labels)


def lift_votes(
    result: Optional[SemanticResult],
    fused: FusedCloud,
    vox_inverse: np.ndarray,
    cluster_labels: np.ndarray,
) -> Dict[int, Dict[str, float]]:
    """
    Project 2D instance masks onto 3D clusters using per-point camera/pixel provenance.

    Returns {cluster_id: {label: score}} where score accumulates conf * inside_fraction.
    """
    votes: Dict[int, Dict[str, float]] = {}
    if result is None or len(fused.points) == 0:
        return votes

    pt_clusters = cluster_labels[vox_inverse]
    valid_pts = pt_clusters >= 0
    if not valid_pts.any():
        return votes

    unique_clusters = np.unique(pt_clusters[valid_pts])
    for cid in unique_clusters:
        cid_int = int(cid)
        c_mask = pt_clusters == cid_int
        c_cams = fused.camera_ids[c_mask]
        c_pix = fused.pixels[c_mask]
        n_total = int(c_mask.sum())
        if n_total == 0:
            continue

        label_scores: Dict[str, float] = {}
        for cam_id, cam_detections in result.masks.items():
            in_cam = c_cams == cam_id
            if not in_cam.any():
                continue
            pix_cam = c_pix[in_cam]
            u = pix_cam[:, 0]
            v = pix_cam[:, 1]
            for label, conf, mask_2d in cam_detections:
                mh, mw = mask_2d.shape[:2]
                in_bounds = (u >= 0) & (u < mw) & (v >= 0) & (v < mh)
                if not in_bounds.any():
                    continue
                hits = int(mask_2d[v[in_bounds], u[in_bounds]].sum())
                frac = hits / float(n_total)
                if frac >= 0.30:
                    label_scores[label] = label_scores.get(label, 0.0) + conf * frac

        if label_scores:
            votes[cid_int] = label_scores

    return votes

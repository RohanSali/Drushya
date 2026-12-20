"""Optional 2D AI instance segmentation (Ultralytics YOLO-seg) lifted onto 3D clusters."""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from processing.fusion import FusedCloud
from utils.logging import get_logger

logger = get_logger(__name__)

COCO_TO_LABEL: Dict[str, str] = {
    "dining table": "table",
    "chair": "chair",
    "couch": "sofa",
    "bed": "bed",
    "sports ball": "ball",
    "potted plant": "plant",
    "tv": "tv",
    "laptop": "laptop",
    "bottle": "bottle",
    "cup": "cup",
    "bowl": "bowl",
    "vase": "vase",
    "book": "book",
    "clock": "clock",
    "refrigerator": "refrigerator",
    "oven": "oven",
    "sink": "sink",
    "toilet": "toilet",
    "suitcase": "suitcase",
    "bench": "bench",
}

GROUP_WORTHY_LABELS = {
    "table", "chair", "sofa", "bed", "plant", "tv", "laptop",
    "refrigerator", "oven", "sink", "toilet", "bench", "suitcase",
}


@dataclass
class SemanticResult:
    sync_id: int
    created_at: float
    masks: Dict[int, List[Tuple[str, float, np.ndarray]]]


class SemanticSegmenter:
    """Lazy-loading wrapper around Ultralytics YOLO segmentation."""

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

    def infer(self, frames_by_cam: Dict[int, dict], sync_id: int = 0, created_at: float = 0.0) -> Optional[SemanticResult]:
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
                    raw_name = str(names.get(int(cls_idx), "")).lower()
                    mapped = COCO_TO_LABEL.get(raw_name)
                    if mapped is not None:
                        cam_masks.append((mapped, float(conf_val), mask_arr))
            masks_out[cid] = cam_masks

        return SemanticResult(sync_id=sync_id, created_at=created_at, masks=masks_out)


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

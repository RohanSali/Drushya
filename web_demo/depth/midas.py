"""Monocular metric depth estimation (Depth Anything V2 Metric Indoor Small + MiDaS fallback)."""
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence
import urllib.request
import cv2
import numpy as np

from web_demo.config import (
    DEPTH_ANYTHING_MODEL_PATH,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    MAX_DEPTH,
    MIDAS_MODEL_PATH,
)

logger = logging.getLogger(__name__)

# Depth Anything V2 Metric Indoor Small (INT8 quantized ONNX, 27.3 MB, Apache-2.0)
# Direct metric depth output in meters (trained on Hypersim indoor scenes, max ~20 m).
_DAV2_METRIC_ONNX_URL = (
    "https://huggingface.co/Rishabh12j/depth-anything-v2-metric-indoor-small-ONNX/resolve/main/onnx/model_quantized.onnx"
)
# 518 x 392 matches 4:3 aspect ratio and both dimensions are exact multiples of ViT patch size 14.
_DAV2_INPUT_W = 518
_DAV2_INPUT_H = 392

# Fallback: Official Intel ISL MiDaS v2.1 small ONNX export
_MIDAS_ONNX_URL = (
    "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx"
)
_MIDAS_INPUT_SIZE = 256
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class TracerPoint:
    """User-annotated pixel (u, v) with known ground-truth distance in meters."""

    u: float
    v: float
    distance_m: float


def center_crop_and_resize(
    rgb_bgr: np.ndarray,
    target_w: int = FRAME_WIDTH,
    target_h: int = FRAME_HEIGHT,
) -> np.ndarray:
    """
    Center-crop an arbitrary-aspect photo (4:3, 16:9, 3:4 portrait, etc.) to match
    `(target_w, target_h)` aspect ratio before resizing, preserving square pixels (`fx == fy`)
    and matching the frontend canvas `cover` projection 1:1.
    """
    if rgb_bgr is None or rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
        raise ValueError("rgb_bgr must have shape (H, W, 3)")
    h, w = rgb_bgr.shape[:2]
    target_aspect = float(target_w) / float(target_h)
    src_aspect = float(w) / float(max(h, 1))

    if abs(src_aspect - target_aspect) > 1e-3:
        if src_aspect > target_aspect:
            new_w = max(1, int(round(h * target_aspect)))
            x0 = (w - new_w) // 2
            rgb_bgr = rgb_bgr[:, x0 : x0 + new_w]
        else:
            new_h = max(1, int(round(w / target_aspect)))
            y0 = (h - new_h) // 2
            rgb_bgr = rgb_bgr[y0 : y0 + new_h, :]

    if rgb_bgr.shape[1] == target_w and rgb_bgr.shape[0] == target_h:
        return rgb_bgr.copy()
    return cv2.resize(rgb_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)


def clean_depth_for_point_cloud(
    depth_m: np.ndarray,
    max_depth: float = 12.0,
    min_depth: float = 0.25,
    remove_flying_edges: bool = True,
    edge_rel_threshold: float = 0.12,
) -> np.ndarray:
    """
    Prepare a metric depth map for clean 3D point cloud unprojection:
      - Sets out-of-range pixels (`< min_depth` or `>= max_depth`) to `0.0` so Drushya Core
        ignores distant sky/background noise instead of flattening it into a wall at max_depth.
      - Optionally removes single-pixel silhouette depth-jump artifacts ("flying pixels").
    """
    d = np.asarray(depth_m, dtype=np.float32).copy()
    invalid = (~np.isfinite(d)) | (d < float(min_depth)) | (d >= float(max_depth) - 1e-3)
    d[invalid] = 0.0

    if remove_flying_edges and d.shape[0] >= 3 and d.shape[1] >= 3:
        gx = np.abs(np.gradient(d, axis=1))
        gy = np.abs(np.gradient(d, axis=0))
        grad = np.maximum(gx, gy)
        # Reject sharp depth discontinuities between foreground and background
        flying = (d > 0.0) & (grad > (d * float(edge_rel_threshold)))
        d[flying] = 0.0

    return d


def _sample_patch_median(arr: np.ndarray, u: float, v: float, radius: int = 2) -> float:
    h, w = arr.shape[:2]
    # Support normalized [0, 1] coordinates if <= 1.0 and image is larger
    px = float(u * w) if (0.0 <= u <= 1.0 and w > 2 and u != int(u)) else float(u)
    py = float(v * h) if (0.0 <= v <= 1.0 and h > 2 and v != int(v)) else float(v)
    ix = int(np.clip(round(px), 0, w - 1))
    iy = int(np.clip(round(py), 0, h - 1))
    x0, x1 = max(0, ix - radius), min(w, ix + radius + 1)
    y0, y1 = max(0, iy - radius), min(h, iy + radius + 1)
    return float(np.median(arr[y0:y1, x0:x1]))


def calibrate_metric_depth(
    raw_depth_m: np.ndarray,
    tracers: Sequence[TracerPoint],
    max_depth: float = MAX_DEPTH,
    min_depth: float = 0.1,
) -> np.ndarray:
    """
    Fine-calibrate a direct metric depth prediction (larger = farther, in meters)
    using 1+ user-supplied TracerPoints `(u, v, distance_m)`.

    - 0 tracers: returns raw metric depth clipped to `[min_depth, max_depth]`.
    - 1 tracer: exact multiplicative scale `depth = raw * (d_ref / raw_ref)` (preserves
      flat planes and true 3D proportions without affine shift distortion).
    - 2+ tracers: linear fit `depth = a * raw + b` (falls back to median scale ratio if
      tracers collapse or produce negative slope).
    """
    d_raw = np.maximum(np.asarray(raw_depth_m, dtype=np.float64), 1e-4)
    if d_raw.ndim != 2:
        raise ValueError("raw_depth_m must be a 2D array")

    valid_tracers = [t for t in tracers if t.distance_m > 0.05]
    if not valid_tracers:
        return np.clip(d_raw, min_depth, max_depth).astype(np.float32)

    if len(valid_tracers) == 1:
        t0 = valid_tracers[0]
        raw_ref = max(_sample_patch_median(d_raw, t0.u, t0.v), 1e-4)
        scale = float(t0.distance_m) / raw_ref
        return np.clip(d_raw * scale, min_depth, max_depth).astype(np.float32)

    raw_vals = np.array([max(_sample_patch_median(d_raw, t.u, t.v), 1e-4) for t in valid_tracers], dtype=np.float64)
    gt_vals = np.array([float(t.distance_m) for t in valid_tracers], dtype=np.float64)

    if float(np.ptp(raw_vals)) > 1e-4:
        a, b = np.polyfit(raw_vals, gt_vals, 1)
        if a > 0.05:
            depth = a * d_raw + b
            return np.clip(depth, min_depth, max_depth).astype(np.float32)

    scale = float(np.median(gt_vals / raw_vals))
    return np.clip(d_raw * scale, min_depth, max_depth).astype(np.float32)


def calibrate_relative_depth(
    inv_rel: np.ndarray,
    tracers: Sequence[TracerPoint],
    max_depth: float = MAX_DEPTH,
    min_depth: float = 0.1,
) -> np.ndarray:
    """
    Convert a MiDaS-style relative inverse-depth map (larger = closer) into metric
    depth in meters using 1+ user-supplied TracerPoints `(u, v, distance_m)`.

    - 1 tracer: exact multiplicative scale `depth = (r_ref * d_ref) / r`.
    - 2+ tracers: affine inverse-depth fit `1/d = a * r + b` (falls back to median
      multiplicative scale if tracers collapse or produce negative slope).
    """
    rel = np.asarray(inv_rel, dtype=np.float64)
    if rel.ndim != 2:
        raise ValueError("inv_rel must be a 2D array")

    # Shift to strictly positive range while preserving relative ordering
    floor_val = float(np.percentile(rel, 1.0))
    if floor_val <= 1e-4:
        rel = rel - floor_val + 0.05
    rel = np.maximum(rel, 1e-4)

    valid_tracers = [t for t in tracers if t.distance_m > 0.05]
    if not valid_tracers:
        med_r = float(np.median(rel))
        depth = (med_r * 3.0) / rel
        return np.clip(depth, min_depth, max_depth).astype(np.float32)

    if len(valid_tracers) == 1:
        t0 = valid_tracers[0]
        r_ref = max(_sample_patch_median(rel, t0.u, t0.v), 1e-4)
        scale = r_ref * float(t0.distance_m)
        depth = scale / rel
        return np.clip(depth, min_depth, max_depth).astype(np.float32)

    r_vals = np.array([max(_sample_patch_median(rel, t.u, t.v), 1e-4) for t in valid_tracers], dtype=np.float64)
    inv_d = np.array([1.0 / float(t.distance_m) for t in valid_tracers], dtype=np.float64)

    if float(np.ptp(r_vals)) > 1e-5:
        a, b = np.polyfit(r_vals, inv_d, 1)
        if a > 1e-7:
            inv_est = np.maximum(a * rel + b, 1.0 / max_depth)
            depth = 1.0 / inv_est
            return np.clip(depth, min_depth, max_depth).astype(np.float32)

    scales = r_vals * np.array([float(t.distance_m) for t in valid_tracers], dtype=np.float64)
    scale = float(np.median(scales))
    depth = scale / rel
    return np.clip(depth, min_depth, max_depth).astype(np.float32)


def colorize_depth_preview(depth_m: np.ndarray, max_vis_depth: float = 10.0) -> bytes:
    """Render a metric depth map (meters) as a TURBO-colorized JPEG preview."""
    arr = np.asarray(depth_m, dtype=np.float32)
    valid = arr > 0.0
    d = np.clip(arr, 0.0, max_vis_depth)
    norm = (255.0 * (1.0 - d / max(float(max_vis_depth), 1e-3))).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    colored[~valid] = (18, 20, 24)
    ok, enc = cv2.imencode(".jpg", colored, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to encode depth preview")
    return enc.tobytes()


class MidasDepthEstimator:
    """
    Monocular metric depth estimator.
    Backend priority:
      1. `depth_anything_v2_metric` — Depth Anything V2 Metric Indoor Small ONNX via onnxruntime
         (direct metric depth in meters, sharp 518x392 4:3 resolution, zero affine shift error)
      2. `midas_onnx` — Intel ISL MiDaS v2.1 small via OpenCV DNN
      3. `midas_torch` — PyTorch hub MiDaS_small
      4. `heuristic_fallback` — offline geometric fallback for headless tests
    """

    def __init__(
        self,
        model_path: str = MIDAS_MODEL_PATH,
        dav2_model_path: str = DEPTH_ANYTHING_MODEL_PATH,
        allow_download: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.dav2_model_path = Path(dav2_model_path)
        self.allow_download = bool(allow_download)
        self._ort_session = None
        self._ort_input_name: Optional[str] = None
        self._net = None
        self._torch_model = None
        self._torch_transform = None
        self._backend: Optional[str] = None

    @property
    def backend(self) -> str:
        if self._backend is None:
            self._ensure_loaded()
        return self._backend or "heuristic_fallback"

    @property
    def outputs_metric_depth(self) -> bool:
        return self.backend == "depth_anything_v2_metric"

    def _ensure_loaded(self) -> None:
        if self._backend is not None:
            return

        # 1. Try Depth Anything V2 Metric Indoor Small ONNX via onnxruntime
        try:
            import onnxruntime as ort  # type: ignore

            if not self.dav2_model_path.is_file() and self.allow_download:
                try:
                    self.dav2_model_path.parent.mkdir(parents=True, exist_ok=True)
                    logger.info(
                        "Downloading Depth Anything V2 Metric Indoor Small ONNX to %s ...",
                        self.dav2_model_path,
                    )
                    urllib.request.urlretrieve(_DAV2_METRIC_ONNX_URL, str(self.dav2_model_path))
                except Exception as exc:
                    logger.warning("Could not download Depth Anything V2 ONNX (%s); falling back to MiDaS", exc)

            if self.dav2_model_path.is_file() and self.allow_download:
                # Only load cached ONNX weights when allow_download=True or explicitly present & requested
                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = ort.InferenceSession(
                    str(self.dav2_model_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                self._ort_session = sess
                self._ort_input_name = sess.get_inputs()[0].name
                self._backend = "depth_anything_v2_metric"
                logger.info("Loaded Depth Anything V2 Metric backend from %s", self.dav2_model_path)
                return
        except Exception as exc:
            logger.info("Depth Anything V2 ONNX unavailable (%s); trying MiDaS fallback", exc)

        # 2. Try OpenCV DNN MiDaS ONNX
        if not self.model_path.is_file() and self.allow_download:
            try:
                self.model_path.parent.mkdir(parents=True, exist_ok=True)
                logger.info("Downloading MiDaS v2.1 small ONNX to %s ...", self.model_path)
                urllib.request.urlretrieve(_MIDAS_ONNX_URL, str(self.model_path))
            except Exception as exc:
                logger.warning("Could not download MiDaS ONNX (%s); will try fallbacks", exc)

        if self.model_path.is_file() and self.allow_download:
            try:
                net = cv2.dnn.readNetFromONNX(str(self.model_path))
                self._net = net
                self._backend = "midas_onnx"
                logger.info("Loaded MiDaS ONNX backend from %s", self.model_path)
                return
            except Exception as exc:
                logger.warning("OpenCV failed to load MiDaS ONNX (%s)", exc)

        # 3. Try PyTorch + timm if allowed
        if self.allow_download:
            try:
                import torch  # type: ignore

                model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
                model.eval()
                transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
                self._torch_model = model
                self._torch_transform = transforms.small_transform
                self._backend = "midas_torch"
                logger.info("Loaded MiDaS PyTorch backend")
                return
            except Exception:
                pass

        # 4. Offline heuristic fallback (fast & deterministic for tests when allow_download=False)
        self._backend = "heuristic_fallback"
        logger.warning("Neural depth weights unavailable/disabled; using heuristic_fallback depth cue")

    def predict_raw(self, rgb_bgr: np.ndarray) -> np.ndarray:
        """
        Predict raw depth map of shape `(FRAME_HEIGHT, FRAME_WIDTH)`:
          - When `backend == "depth_anything_v2_metric"`: metric depth in meters (larger = farther).
          - Otherwise: relative inverse depth (larger = closer).
        """
        if rgb_bgr is None or rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
            raise ValueError("rgb_bgr must have shape (H, W, 3)")

        self._ensure_loaded()

        if self._backend == "depth_anything_v2_metric" and self._ort_session is not None:
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            resized = cv2.resize(rgb, (_DAV2_INPUT_W, _DAV2_INPUT_H), interpolation=cv2.INTER_CUBIC)
            norm = (resized - _IMAGENET_MEAN) / _IMAGENET_STD
            blob = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)
            out = self._ort_session.run(None, {self._ort_input_name: blob})[0]
            pred = np.squeeze(out).astype(np.float32)
            return np.maximum(
                cv2.resize(pred, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_CUBIC),
                0.05,
            )

        if self._backend == "midas_onnx" and self._net is not None:
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            resized = cv2.resize(rgb, (_MIDAS_INPUT_SIZE, _MIDAS_INPUT_SIZE), interpolation=cv2.INTER_CUBIC)
            norm = (resized - _IMAGENET_MEAN) / _IMAGENET_STD
            blob = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)
            self._net.setInput(blob)
            out = self._net.forward()
            pred = np.squeeze(out).astype(np.float32)
            return cv2.resize(pred, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_CUBIC)

        if self._backend == "midas_torch" and self._torch_model is not None:
            import torch  # type: ignore

            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            inp = self._torch_transform(rgb)
            with torch.no_grad():
                pred = self._torch_model(inp).squeeze().cpu().numpy().astype(np.float32)
            return cv2.resize(pred, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_CUBIC)

        # Heuristic fallback: smooth perspective gradient + edge-preserving luminance cue
        img = cv2.resize(rgb_bgr, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gray_smooth = cv2.bilateralFilter(gray, 9, 0.15, 15.0)
        y_ramp = np.linspace(0.25, 1.0, FRAME_HEIGHT, dtype=np.float32)[:, None]
        inv_rel = 0.75 * y_ramp + 0.25 * (1.0 - gray_smooth)
        return np.maximum(inv_rel, 0.05).astype(np.float32)

    def predict_relative(self, rgb_bgr: np.ndarray) -> np.ndarray:
        """Return relative inverse-depth representation (larger = closer)."""
        raw = self.predict_raw(rgb_bgr)
        if self.outputs_metric_depth:
            return (1.0 / np.maximum(raw, 0.05)).astype(np.float32)
        return raw

    def estimate_metric_depth(
        self,
        rgb_bgr: np.ndarray,
        tracers: Sequence[TracerPoint],
        max_depth: float = MAX_DEPTH,
    ) -> np.ndarray:
        """Run monocular depth estimation and calibrate to metric meters using `tracers`."""
        h_in, w_in = rgb_bgr.shape[:2]
        raw = self.predict_raw(rgb_bgr)
        h_out, w_out = raw.shape[:2]
        scaled_tracers = []
        for t in tracers:
            u, v = float(t.u), float(t.v)
            if (w_in, h_in) != (w_out, h_out) and w_in > 0 and h_in > 0:
                if not (0.0 <= u <= 1.0 and w_in > 2 and u != int(u)):
                    u = u * (w_out / float(w_in))
                if not (0.0 <= v <= 1.0 and h_in > 2 and v != int(v)):
                    v = v * (h_out / float(h_in))
            scaled_tracers.append(TracerPoint(u=u, v=v, distance_m=t.distance_m))

        if self.outputs_metric_depth:
            return calibrate_metric_depth(raw, scaled_tracers, max_depth=max_depth)
        return calibrate_relative_depth(raw, scaled_tracers, max_depth=max_depth)

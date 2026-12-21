"""MiDaS monocular depth estimation calibrated to metric meters via user tracer points."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence
import urllib.request
import cv2
import numpy as np

from config.settings import FRAME_HEIGHT, FRAME_WIDTH, MAX_DEPTH, MIDAS_MODEL_PATH
from utils.logging import get_logger

logger = get_logger(__name__)

# Official Intel ISL MiDaS v2.1 small ONNX export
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
        # Default fallback scale if no tracer provided: map median to ~3.0 m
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

    # Fallback: median multiplicative scale across all tracers
    scales = r_vals * np.array([float(t.distance_m) for t in valid_tracers], dtype=np.float64)
    scale = float(np.median(scales))
    depth = scale / rel
    return np.clip(depth, min_depth, max_depth).astype(np.float32)


def colorize_depth_preview(depth_m: np.ndarray, max_vis_depth: float = 10.0) -> bytes:
    """Render a metric depth map (meters) as a TURBO-colorized JPEG preview."""
    d = np.clip(np.asarray(depth_m, dtype=np.float32), 0.0, max_vis_depth)
    norm = (255.0 * (1.0 - d / max(float(max_vis_depth), 1e-3))).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    ok, enc = cv2.imencode(".jpg", colored, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to encode depth preview")
    return enc.tobytes()


class MidasDepthEstimator:
    """
    Monocular relative inverse-depth estimator using MiDaS v2.1 small (OpenCV DNN ONNX)
    with optional PyTorch hub fallback and an offline geometric heuristic fallback.
    """

    def __init__(
        self,
        model_path: str = MIDAS_MODEL_PATH,
        allow_download: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.allow_download = bool(allow_download)
        self._net = None
        self._torch_model = None
        self._torch_transform = None
        self._backend: Optional[str] = None

    @property
    def backend(self) -> str:
        if self._backend is None:
            self._ensure_loaded()
        return self._backend or "heuristic_fallback"

    def _ensure_loaded(self) -> None:
        if self._backend is not None:
            return

        # 1. Try OpenCV DNN ONNX (downloads MiDaS v2.1 small ONNX once if allowed)
        if not self.model_path.is_file() and self.allow_download:
            try:
                self.model_path.parent.mkdir(parents=True, exist_ok=True)
                logger.info("Downloading MiDaS v2.1 small ONNX to %s ...", self.model_path)
                urllib.request.urlretrieve(_MIDAS_ONNX_URL, str(self.model_path))
            except Exception as exc:
                logger.warning("Could not download MiDaS ONNX (%s); will try fallbacks", exc)

        if self.model_path.is_file():
            try:
                net = cv2.dnn.readNetFromONNX(str(self.model_path))
                self._net = net
                self._backend = "midas_onnx"
                logger.info("Loaded MiDaS ONNX backend from %s", self.model_path)
                return
            except Exception as exc:
                logger.warning("OpenCV failed to load MiDaS ONNX (%s)", exc)

        # 2. Try PyTorch + timm if available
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

        # 3. Offline heuristic fallback (keeps pipeline functional without weights)
        self._backend = "heuristic_fallback"
        logger.warning("MiDaS weights unavailable; using heuristic_fallback depth cue")

    def predict_relative(self, rgb_bgr: np.ndarray) -> np.ndarray:
        """
        Predict relative inverse depth (larger = closer) of shape (FRAME_HEIGHT, FRAME_WIDTH).
        """
        if rgb_bgr is None or rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
            raise ValueError("rgb_bgr must have shape (H, W, 3)")

        self._ensure_loaded()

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

    def estimate_metric_depth(
        self,
        rgb_bgr: np.ndarray,
        tracers: Sequence[TracerPoint],
        max_depth: float = MAX_DEPTH,
    ) -> np.ndarray:
        """Run relative depth estimation and calibrate to metric meters using `tracers`."""
        h_in, w_in = rgb_bgr.shape[:2]
        inv_rel = self.predict_relative(rgb_bgr)
        h_out, w_out = inv_rel.shape[:2]
        scaled_tracers = []
        for t in tracers:
            u, v = float(t.u), float(t.v)
            if (w_in, h_in) != (w_out, h_out) and w_in > 0 and h_in > 0:
                # Scale pixel coordinates from input image space to output (640x480) space
                if not (0.0 <= u <= 1.0 and w_in > 2 and u != int(u)):
                    u = u * (w_out / float(w_in))
                if not (0.0 <= v <= 1.0 and h_in > 2 and v != int(v)):
                    v = v * (h_out / float(h_in))
            scaled_tracers.append(TracerPoint(u=u, v=v, distance_m=t.distance_m))
        return calibrate_relative_depth(inv_rel, scaled_tracers, max_depth=max_depth)

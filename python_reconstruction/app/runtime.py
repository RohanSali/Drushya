"""Background perception & semantic workers feeding the real-time dashboard."""
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Dict, Generic, Optional, Tuple, TypeVar

from config.settings import (
    ENABLE_SEMANTICS,
    MAX_DEPTH,
    MOUNT_3D_RECONSTRUCTION,
    PERCEPTION_MAX_HZ,
    POINT_STRIDE,
    SEMANTIC_CONF,
    SEMANTIC_IMGSZ,
    SEMANTIC_MAX_AGE_S,
    SEMANTIC_MAX_HZ,
    SEMANTIC_MODEL_PATH,
    SYNC_MAX_PENDING,
    SYNC_MAX_WAIT_S,
    TARGET_CAMERA_IDS,
)
from ingest.synchronizer import FrameSynchronizer
from perception.config import PerceptionConfig
from perception.pipeline import ScenePerceptionPipeline
from perception.semantics import SemanticResult, SemanticSegmenter
from processing.fusion import FusedCloud, fuse_frameset
from scene.model import SceneGraph
from tracking.tracker import SceneTracker
from utils.logging import get_logger
from websocket import server as ws_server

logger = get_logger(__name__)
T = TypeVar("T")


class LatestValue(Generic[T]):
    """Lock-protected single-slot holder for immutable snapshots."""

    def __init__(self, initial: Optional[T] = None) -> None:
        self._lock = threading.Lock()
        self._value: Optional[T] = initial
        self._version = 0

    def set(self, value: T) -> None:
        with self._lock:
            self._value = value
            self._version += 1

    def get(self) -> Optional[T]:
        with self._lock:
            return self._value

    def clear(self) -> None:
        with self._lock:
            self._value = None
            self._version += 1

    def get_with_version(self) -> Tuple[Optional[T], int]:
        with self._lock:
            return self._value, self._version


@dataclass
class PipelineOutput:
    seq: int
    sync_id: int
    complete: bool
    skew_ms: Optional[float]
    fused: Optional[FusedCloud]
    scene: Optional[SceneGraph]
    timings: Dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None
    produced_at: float = 0.0


class SemanticWorker(threading.Thread):
    """Runs 2D instance segmentation asynchronously at <= SEMANTIC_MAX_HZ."""

    def __init__(
        self,
        synchronizer: FrameSynchronizer,
        segmenter: SemanticSegmenter,
        max_hz: float = SEMANTIC_MAX_HZ,
    ) -> None:
        super().__init__(name="SemanticWorker", daemon=True)
        self._sync = synchronizer
        self._segmenter = segmenter
        self._min_period = 1.0 / max(float(max_hz), 0.1)
        self._stop_event = threading.Event()
        self._latest: LatestValue[SemanticResult] = LatestValue()
        self._last_ms = 0.0

    def stop(self) -> None:
        self._stop_event.set()

    def reset(self) -> None:
        self._latest.clear()
        self._last_ms = 0.0

    def latest(self, max_age: float = SEMANTIC_MAX_AGE_S) -> Optional[SemanticResult]:
        res = self._latest.get()
        if res is None:
            return None
        if (time.monotonic() - res.created_at) > max_age:
            return None
        return res

    @property
    def last_ms(self) -> float:
        return self._last_ms

    def run(self) -> None:
        last_seq = 0
        last_run = 0.0
        while not self._stop_event.is_set():
            fs = self._sync.wait_for_newer(last_seq, timeout=0.5)
            if fs is None or self._stop_event.is_set():
                continue

            now = time.monotonic()
            rem = self._min_period - (now - last_run)
            if rem > 0:
                self._stop_event.wait(rem)
                if self._stop_event.is_set():
                    break
                newer = self._sync.latest()
                if newer is not None and newer.seq > fs.seq:
                    fs = newer

            last_seq = fs.seq
            last_run = time.monotonic()
            try:
                t0 = time.perf_counter()
                res = self._segmenter.infer(
                    fs.frames, sync_id=fs.sync_id, created_at=time.monotonic()
                )
                self._last_ms = (time.perf_counter() - t0) * 1000.0
                if res is not None:
                    self._latest.set(res)
            except Exception as exc:
                logger.warning("SemanticWorker error: %s", exc)


class PerceptionWorker(threading.Thread):
    """Consumes synchronized FrameSets, fuses clouds, runs perception + tracking."""

    def __init__(
        self,
        synchronizer: FrameSynchronizer,
        output_slot: LatestValue[PipelineOutput],
        cfg: Optional[PerceptionConfig] = None,
        semantic_worker: Optional[SemanticWorker] = None,
        max_hz: float = PERCEPTION_MAX_HZ,
        mount_3d_reconstruction: bool = MOUNT_3D_RECONSTRUCTION,
    ) -> None:
        super().__init__(name="PerceptionWorker", daemon=True)
        self._sync = synchronizer
        self._output = output_slot
        self._base_cfg = cfg or PerceptionConfig()
        self._cfg = PerceptionConfig.from_temperature(
            self._base_cfg.complexity_temperature, base=self._base_cfg
        )
        self._cfg_lock = threading.Lock()
        self._mount_3d = bool(mount_3d_reconstruction)
        self._pipeline = ScenePerceptionPipeline(self._cfg) if self._mount_3d else None
        self._tracker = SceneTracker(self._cfg) if self._mount_3d else None
        self._semantic_worker = semantic_worker if self._mount_3d else None
        self._min_period = 1.0 / max(float(max_hz), 0.1)
        self._stop_event = threading.Event()
        self._hz = 0.0
        self._ema_hz = 0.0
        self._carry_lock = threading.Lock()
        self._carry_frames: Dict[int, dict] = {}
        self._reset_requested = threading.Event()
        self._reprocess_requested = threading.Event()
        self._last_fs_meta: Tuple[int, int, bool, Optional[float]] = (0, 0, False, None)

    @property
    def complexity_temperature(self) -> int:
        with self._cfg_lock:
            return int(self._cfg.complexity_temperature)

    def set_complexity_temperature(self, temperature: int, reset_tracker: bool = True) -> int:
        """Update scene complexity temperature (0..100) live and trigger re-perception."""
        temp = int(max(0, min(100, round(temperature))))
        new_cfg = PerceptionConfig.from_temperature(temp, base=self._base_cfg)
        with self._cfg_lock:
            changed = new_cfg.complexity_temperature != self._cfg.complexity_temperature
            self._cfg = new_cfg
        if changed or reset_tracker:
            if reset_tracker:
                self._reset_requested.set()
            self._reprocess_requested.set()
        return temp

    def reset_session(self) -> None:
        """Clear old fused cloud, 3D scene output, carry frames, and schedule tracker reset."""
        with self._carry_lock:
            self._carry_frames.clear()
        self._output.clear()
        self._reset_requested.set()

    def stop(self) -> None:
        self._stop_event.set()

    @property
    def perception_hz(self) -> float:
        return self._ema_hz

    def run(self) -> None:
        last_seq = 0
        last_run = 0.0
        while not self._stop_event.is_set():
            fs = self._sync.wait_for_newer(last_seq, timeout=0.12)
            reprocess_only = False
            if fs is None:
                if self._stop_event.is_set():
                    continue
                if self._reprocess_requested.is_set():
                    with self._carry_lock:
                        has_carry = bool(self._carry_frames)
                    if not has_carry:
                        self._reprocess_requested.clear()
                        continue
                    reprocess_only = True
                else:
                    continue

            if not reprocess_only and fs is not None:
                now = time.monotonic()
                rem = self._min_period - (now - last_run)
                if rem > 0 and not self._reprocess_requested.is_set():
                    self._stop_event.wait(rem)
                    if self._stop_event.is_set():
                        break
                    newer = self._sync.latest()
                    if newer is not None and newer.seq > fs.seq:
                        fs = newer
                last_seq = fs.seq
                self._last_fs_meta = (fs.seq, fs.sync_id, fs.complete, fs.skew_ms)

            self._reprocess_requested.clear()
            cur_seq, cur_sync_id, cur_complete, cur_skew_ms = self._last_fs_meta

            t_start = time.monotonic()
            dt = t_start - last_run if last_run > 0 else 0.0
            last_run = t_start
            if dt > 1e-3:
                inst_hz = 1.0 / dt
                self._ema_hz = inst_hz if self._ema_hz == 0.0 else (0.7 * self._ema_hz + 0.3 * inst_hz)

            try:
                with self._cfg_lock:
                    active_cfg = self._cfg
                if self._pipeline is not None:
                    self._pipeline.cfg = active_cfg
                if self._tracker is not None:
                    self._tracker.cfg = active_cfg

                did_reset = False
                if self._reset_requested.is_set():
                    self._reset_requested.clear()
                    if self._tracker is not None:
                        self._tracker.reset()
                        did_reset = True

                meta_snap = dict(ws_server.camera_metadata)
                with self._carry_lock:
                    if fs is not None:
                        self._carry_frames.update(fs.frames)
                    frames_to_fuse = dict(self._carry_frames)
                t_f = time.perf_counter()
                fused = fuse_frameset(
                    frames_to_fuse,
                    meta_snap,
                    stride=POINT_STRIDE,
                    max_depth=MAX_DEPTH,
                )
                fuse_ms = (time.perf_counter() - t_f) * 1000.0

                if not self._mount_3d or self._pipeline is None or self._tracker is None:
                    self._output.set(
                        PipelineOutput(
                            seq=cur_seq,
                            sync_id=cur_sync_id,
                            complete=cur_complete,
                            skew_ms=cur_skew_ms,
                            fused=fused,
                            scene=None,
                            timings={"fuse_ms": fuse_ms, "total_ms": fuse_ms},
                            error=None,
                            produced_at=time.monotonic(),
                        )
                    )
                    continue

                sem = (
                    self._semantic_worker.latest(max_age=SEMANTIC_MAX_AGE_S)
                    if self._semantic_worker is not None
                    else None
                )
                res = self._pipeline.process(fused, semantic=sem)
                t_tr = time.perf_counter()
                scene = self._tracker.update(res, confirm_immediately=did_reset)
                track_ms = (time.perf_counter() - t_tr) * 1000.0

                timings = dict(res.timings)
                timings["fuse_ms"] = fuse_ms
                timings["track_ms"] = track_ms
                timings["total_ms"] = timings.get("total_ms", 0.0) + fuse_ms + track_ms

                self._output.set(
                    PipelineOutput(
                        seq=cur_seq,
                        sync_id=cur_sync_id,
                        complete=cur_complete,
                        skew_ms=cur_skew_ms,
                        fused=fused,
                        scene=scene,
                        timings=timings,
                        error=None,
                        produced_at=time.monotonic(),
                    )
                )
            except Exception as exc:
                logger.exception("PerceptionWorker error: %s", exc)
                prev = self._output.get()
                self._output.set(
                    PipelineOutput(
                        seq=cur_seq,
                        sync_id=cur_sync_id,
                        complete=cur_complete,
                        skew_ms=cur_skew_ms,
                        fused=prev.fused if prev else None,
                        scene=prev.scene if prev else None,
                        timings={},
                        error=str(exc),
                        produced_at=time.monotonic(),
                    )
                )


class DrushyaRuntime:
    """Owns FrameSynchronizer, SemanticWorker (optional), and PerceptionWorker."""

    def __init__(
        self,
        cfg: Optional[PerceptionConfig] = None,
        mount_3d_reconstruction: bool = MOUNT_3D_RECONSTRUCTION,
    ) -> None:
        self.cfg = cfg or PerceptionConfig()
        self.mount_3d_reconstruction = bool(mount_3d_reconstruction)
        self.synchronizer = FrameSynchronizer(
            TARGET_CAMERA_IDS,
            max_wait_s=SYNC_MAX_WAIT_S,
            max_pending=SYNC_MAX_PENDING,
        )
        self._output: LatestValue[PipelineOutput] = LatestValue()
        self._semantic_worker: Optional[SemanticWorker] = None

        if self.mount_3d_reconstruction and ENABLE_SEMANTICS:
            segmenter = SemanticSegmenter(
                model_path=SEMANTIC_MODEL_PATH,
                conf=SEMANTIC_CONF,
                imgsz=SEMANTIC_IMGSZ,
            )
            if segmenter.available:
                self._semantic_worker = SemanticWorker(
                    self.synchronizer, segmenter, max_hz=SEMANTIC_MAX_HZ
                )

        self._perception_worker = PerceptionWorker(
            self.synchronizer,
            self._output,
            cfg=self.cfg,
            semantic_worker=self._semantic_worker,
            max_hz=PERCEPTION_MAX_HZ,
            mount_3d_reconstruction=self.mount_3d_reconstruction,
        )

    def on_frame(self, frame: dict) -> None:
        self.synchronizer.add_frame(frame)

    def on_connect(self) -> None:
        """Clear old point cloud, 3D reconstruction, and sync state when Unity reconnects."""
        self.synchronizer.reset()
        self._perception_worker.reset_session()
        if self._semantic_worker is not None:
            self._semantic_worker.reset()

    def start(self) -> None:
        if self._semantic_worker is not None:
            self._semantic_worker.start()
        self._perception_worker.start()

    def stop(self) -> None:
        self._perception_worker.stop()
        if self._semantic_worker is not None:
            self._semantic_worker.stop()
        self._perception_worker.join(timeout=2.0)
        if self._semantic_worker is not None:
            self._semantic_worker.join(timeout=2.0)

    def output(self) -> Optional[PipelineOutput]:
        return self._output.get()

    @property
    def complexity_temperature(self) -> int:
        return self._perception_worker.complexity_temperature

    def set_complexity_temperature(self, temperature: int, reset_tracker: bool = True) -> int:
        """Adjust live scene complexity temperature (0..100) from the UI slider."""
        return self._perception_worker.set_complexity_temperature(
            temperature, reset_tracker=reset_tracker
        )

    def stats(self) -> Dict[str, Any]:
        return {
            "reconstruction_mounted": self.mount_3d_reconstruction,
            "complexity_temperature": self.complexity_temperature,
            "perception_hz": self._perception_worker.perception_hz,
            "semantic_enabled": self._semantic_worker is not None,
            "semantic_ms": self._semantic_worker.last_ms if self._semantic_worker else 0.0,
            "sync_stats": self.synchronizer.stats,
        }

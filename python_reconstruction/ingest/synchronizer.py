"""Thread-safe multi-camera frame synchronization."""
from dataclasses import dataclass
import threading
import time
from typing import Callable, Dict, Iterable, Optional

from config.settings import SYNC_MAX_PENDING, SYNC_MAX_WAIT_S


@dataclass(frozen=True)
class FrameSet:
    seq: int
    sync_id: int
    frames: Dict[int, dict]
    complete: bool
    synced: bool
    created_at: float
    skew_ms: Optional[float]


class FrameSynchronizer:
    """
    Groups incoming camera frames into synchronized FrameSets.

    Supports:
    - Synced v2 frames (sync_id > 0): groups by sync_id, emits complete sets as soon
      as all target cameras arrive, or emits the newest expired set as partial
      after max_wait_s.
    - Legacy unsynced frames (sync_id == 0 / None): keeps latest per camera, emits
      complete when all cameras have arrived and the (camera_id, frame_id) signature
      changes, or emits partial if a camera is missing past max_wait_s.
    """

    def __init__(
        self,
        camera_ids: Iterable[int],
        max_wait_s: float = SYNC_MAX_WAIT_S,
        max_pending: int = SYNC_MAX_PENDING,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._camera_ids = tuple(sorted(set(int(c) for c in camera_ids)))
        self._camera_set = set(self._camera_ids)
        self._max_wait_s = float(max_wait_s)
        self._max_pending = max(1, int(max_pending))
        self._clock = clock

        self._cond = threading.Condition()
        self._seq = 0
        self._latest: Optional[FrameSet] = None

        # Synced state: sync_id -> {"created_at": float, "frames": {cam_id: frame}}
        self._pending: Dict[int, dict] = {}
        self._last_emitted_sync_id = 0

        # Unsynced legacy state
        self._legacy_frames: Dict[int, dict] = {}
        self._legacy_first_at: Optional[float] = None
        self._last_legacy_signature: Optional[tuple] = None

        self._stats = {
            "emitted_complete": 0,
            "emitted_partial": 0,
            "dropped_stale": 0,
            "dropped_overflow": 0,
        }

    @property
    def stats(self) -> dict:
        with self._cond:
            return dict(self._stats)

    def _compute_skew_ms(self, frames: Dict[int, dict], complete: bool) -> Optional[float]:
        if not complete or not frames:
            return None
        timestamps = [
            f.get("timestamp_ms")
            for f in frames.values()
            if f.get("timestamp_ms") is not None
        ]
        if len(timestamps) != len(frames):
            return None
        return float(max(timestamps) - min(timestamps))

    def _emit_locked(self, sync_id: int, frames: Dict[int, dict], complete: bool, synced: bool, now: float) -> FrameSet:
        self._seq += 1
        skew_ms = self._compute_skew_ms(frames, complete)
        fs = FrameSet(
            seq=self._seq,
            sync_id=sync_id,
            frames=dict(frames),
            complete=complete,
            synced=synced,
            created_at=now,
            skew_ms=skew_ms,
        )
        self._latest = fs
        if complete:
            self._stats["emitted_complete"] += 1
        else:
            self._stats["emitted_partial"] += 1
        self._cond.notify_all()
        return fs

    def _expire_locked(self, now: float) -> Optional[FrameSet]:
        emitted = None

        # 1. Expire synced pending sets older than max_wait_s
        expired_ids = [
            sid
            for sid, entry in self._pending.items()
            if (now - entry["created_at"]) >= self._max_wait_s
        ]
        if expired_ids:
            newest_sid = max(expired_ids)
            if newest_sid > self._last_emitted_sync_id:
                frames = self._pending[newest_sid]["frames"]
                complete = len(frames) == len(self._camera_set)
                self._last_emitted_sync_id = newest_sid
                emitted = self._emit_locked(newest_sid, frames, complete, True, now)
            for sid in list(self._pending.keys()):
                if sid <= newest_sid:
                    del self._pending[sid]

        # 2. Enforce max_pending by dropping oldest
        while len(self._pending) > self._max_pending:
            oldest_sid = min(self._pending.keys())
            del self._pending[oldest_sid]
            self._stats["dropped_overflow"] += 1

        # 3. Expire legacy unsynced partial frameset
        if (
            self._legacy_frames
            and len(self._legacy_frames) < len(self._camera_set)
            and self._legacy_first_at is not None
            and (now - self._legacy_first_at) >= self._max_wait_s
        ):
            sig = tuple((cid, self._legacy_frames[cid].get("frame_id")) for cid in sorted(self._legacy_frames))
            if sig != self._last_legacy_signature:
                self._last_legacy_signature = sig
                emitted = self._emit_locked(0, self._legacy_frames, False, False, now)
            self._legacy_first_at = now

        return emitted

    def expire(self) -> Optional[FrameSet]:
        with self._cond:
            return self._expire_locked(self._clock())

    def reset(self) -> None:
        """Reset sync state (e.g. when Unity reconnects and restarts sync_id from 1)."""
        with self._cond:
            self._pending.clear()
            self._last_emitted_sync_id = 0
            self._legacy_frames.clear()
            self._legacy_first_at = None
            self._last_legacy_signature = None

    def add_frame(self, frame: dict) -> Optional[FrameSet]:
        if frame is None:
            return None
        cam_id = frame.get("camera_id")
        if cam_id not in self._camera_set:
            return None

        sync_id = frame.get("sync_id") or 0
        now = self._clock()

        with self._cond:
            if sync_id > 0:
                # Auto-detect sender restart (e.g. Unity Play Mode restarted with sync_id=1)
                if sync_id <= 3 and self._last_emitted_sync_id > 10:
                    self._pending.clear()
                    self._last_emitted_sync_id = 0

                if sync_id <= self._last_emitted_sync_id:
                    self._stats["dropped_stale"] += 1
                    self._expire_locked(now)
                    return None

                entry = self._pending.get(sync_id)
                if entry is None:
                    entry = {"created_at": now, "frames": {}}
                    self._pending[sync_id] = entry
                entry["frames"][cam_id] = frame

                if len(entry["frames"]) == len(self._camera_set):
                    frames = entry["frames"]
                    self._last_emitted_sync_id = sync_id
                    for sid in list(self._pending.keys()):
                        if sid <= sync_id:
                            del self._pending[sid]
                    return self._emit_locked(sync_id, frames, True, True, now)

                return self._expire_locked(now)

            # Unsynced legacy mode (sync_id == 0)
            if not self._legacy_frames:
                self._legacy_first_at = now
            self._legacy_frames[cam_id] = frame

            if len(self._legacy_frames) == len(self._camera_set):
                sig = tuple((cid, self._legacy_frames[cid].get("frame_id")) for cid in self._camera_ids)
                if sig != self._last_legacy_signature:
                    self._last_legacy_signature = sig
                    self._legacy_first_at = now
                    return self._emit_locked(0, self._legacy_frames, True, False, now)
                return None

            return self._expire_locked(now)

    def latest(self) -> Optional[FrameSet]:
        with self._cond:
            return self._latest

    def wait_for_newer(self, last_seq: int, timeout: float = 0.5) -> Optional[FrameSet]:
        wall_deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while True:
                if self._latest is not None and self._latest.seq > last_seq:
                    return self._latest

                self._expire_locked(self._clock())
                if self._latest is not None and self._latest.seq > last_seq:
                    return self._latest

                remaining = wall_deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=min(remaining, 0.05))

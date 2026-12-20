from ingest.synchronizer import FrameSynchronizer


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def _frame(cam_id, frame_id, sync_id, ts=None):
    return {
        "camera_id": cam_id,
        "frame_id": frame_id,
        "sync_id": sync_id,
        "timestamp_ms": ts,
    }


def test_synced_complete_out_of_order_and_skew():
    clk = FakeClock(10.0)
    sync = FrameSynchronizer([0, 1, 2, 3], max_wait_s=0.25, clock=clk)

    assert sync.add_frame(_frame(3, 1, 5, 1000)) is None
    assert sync.add_frame(_frame(1, 1, 5, 1002)) is None
    assert sync.add_frame(_frame(0, 1, 5, 1001)) is None
    fs = sync.add_frame(_frame(2, 1, 5, 1005))
    assert fs is not None
    assert fs.complete is True
    assert fs.synced is True
    assert fs.sync_id == 5
    assert fs.skew_ms == 5.0
    assert set(fs.frames.keys()) == {0, 1, 2, 3}
    assert sync.stats["emitted_complete"] == 1


def test_stale_sync_id_dropped():
    clk = FakeClock(0.0)
    sync = FrameSynchronizer([0, 1], max_wait_s=0.25, clock=clk)
    sync.add_frame(_frame(0, 1, 10, 100))
    fs = sync.add_frame(_frame(1, 1, 10, 100))
    assert fs is not None

    assert sync.add_frame(_frame(0, 1, 9, 90)) is None
    assert sync.add_frame(_frame(1, 1, 10, 100)) is None
    assert sync.stats["dropped_stale"] == 2


def test_partial_emitted_after_timeout():
    clk = FakeClock(0.0)
    sync = FrameSynchronizer([0, 1, 2, 3], max_wait_s=0.2, clock=clk)

    sync.add_frame(_frame(0, 1, 1, 100))
    sync.add_frame(_frame(1, 1, 1, 100))
    assert sync.expire() is None

    clk.advance(0.21)
    fs = sync.expire()
    assert fs is not None
    assert fs.complete is False
    assert fs.synced is True
    assert fs.sync_id == 1
    assert set(fs.frames.keys()) == {0, 1}
    assert fs.skew_ms is None
    assert sync.stats["emitted_partial"] == 1


def test_overflow_drops_oldest():
    clk = FakeClock(0.0)
    sync = FrameSynchronizer([0, 1], max_wait_s=10.0, max_pending=2, clock=clk)
    sync.add_frame(_frame(0, 1, 1))
    sync.add_frame(_frame(0, 2, 2))
    sync.add_frame(_frame(0, 3, 3))
    assert sync.stats["dropped_overflow"] == 1


def test_legacy_unsynced_mode():
    clk = FakeClock(0.0)
    sync = FrameSynchronizer([0, 1], max_wait_s=0.2, clock=clk)
    assert sync.add_frame(_frame(0, 1, 0)) is None
    fs = sync.add_frame(_frame(1, 1, 0))
    assert fs is not None
    assert fs.complete is True
    assert fs.synced is False
    assert fs.sync_id == 0

    # Same signature does not re-emit
    assert sync.add_frame(_frame(0, 1, 0)) is None
    # New frame_id emits again
    fs2 = sync.add_frame(_frame(0, 2, 0))
    assert fs2 is not None and fs2.seq == 2


def test_wait_for_newer():
    clk = FakeClock(0.0)
    sync = FrameSynchronizer([0, 1], max_wait_s=0.25, clock=clk)
    assert sync.wait_for_newer(0, timeout=0.02) is None

    sync.add_frame(_frame(0, 1, 1))
    sync.add_frame(_frame(1, 1, 1))
    fs = sync.wait_for_newer(0, timeout=0.05)
    assert fs is not None and fs.seq == 1
    assert sync.wait_for_newer(1, timeout=0.02) is None


def test_reconnect_reset_and_auto_restart_detection():
    clk = FakeClock(0.0)
    sync = FrameSynchronizer([0, 1], max_wait_s=0.25, clock=clk)

    # Simulate previous Unity session reaching sync_id=50
    sync.add_frame(_frame(0, 50, 50, 5000))
    fs1 = sync.add_frame(_frame(1, 50, 50, 5000))
    assert fs1 is not None and fs1.sync_id == 50

    # Unity restarts Play Mode and sends sync_id=1 -> auto-detected without dropping
    sync.add_frame(_frame(0, 1, 1, 100))
    fs2 = sync.add_frame(_frame(1, 1, 1, 100))
    assert fs2 is not None and fs2.sync_id == 1 and fs2.complete is True

    # Explicit reset() also clears state
    sync.reset()
    sync.add_frame(_frame(0, 1, 1, 200))
    fs3 = sync.add_frame(_frame(1, 1, 1, 200))
    assert fs3 is not None and fs3.sync_id == 1

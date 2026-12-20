import builtins
import numpy as np

from perception.semantics import SemanticResult, SemanticSegmenter, lift_votes
from processing.fusion import FusedCloud


def test_lift_votes_assigns_mask_label():
    # 10 points in cluster 0 at camera 0 pixels (10..19, 20)
    n = 10
    fused = FusedCloud(
        points=np.zeros((n, 3), dtype=np.float32),
        colors=np.zeros((n, 3), dtype=np.float32),
        camera_ids=np.zeros(n, dtype=np.uint8),
        pixels=np.column_stack((np.arange(10, 20, dtype=np.int32), np.full(n, 20, dtype=np.int32))),
        per_camera={},
    )
    vox_inverse = np.arange(n, dtype=np.int32)
    cluster_labels = np.zeros(n, dtype=np.int32)

    mask = np.zeros((40, 40), dtype=bool)
    mask[18:23, 8:22] = True
    sem = SemanticResult(sync_id=1, created_at=0.0, masks={0: [("chair", 0.85, mask)]})

    votes = lift_votes(sem, fused, vox_inverse, cluster_labels)
    assert 0 in votes
    assert "chair" in votes[0]
    assert np.isclose(votes[0]["chair"], 0.85, atol=1e-5)


def test_segmenter_handles_missing_ultralytics(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ultralytics" or name.startswith("ultralytics."):
            raise ImportError("no ultralytics")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    seg = SemanticSegmenter("nonexistent_model.pt")
    assert seg.available is False
    assert seg.infer({0: {"rgb": np.zeros((10, 10, 3), dtype=np.uint8)}}) is None

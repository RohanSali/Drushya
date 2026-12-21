import builtins
import numpy as np

from perception.semantics import SemanticResult, SemanticSegmenter, lift_votes, lift_voxel_instances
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


def test_lift_voxel_instances_fuses_across_views_and_prefers_foreground():
    # 20 voxels: voxels 0..19 seen by cam 0 and cam 1 under a large "table" mask;
    # voxels 10..19 also covered by a tighter foreground "cup" mask on cam 0.
    n_vox = 20
    pts_c0 = np.zeros((n_vox, 3), dtype=np.float32)
    pts_c1 = np.zeros((n_vox, 3), dtype=np.float32)
    fused = FusedCloud(
        points=np.vstack((pts_c0, pts_c1)),
        colors=np.zeros((2 * n_vox, 3), dtype=np.float32),
        camera_ids=np.concatenate((np.zeros(n_vox, dtype=np.uint8), np.ones(n_vox, dtype=np.uint8))),
        pixels=np.vstack((
            np.column_stack((np.arange(n_vox, dtype=np.int32), np.full(n_vox, 10, dtype=np.int32))),
            np.column_stack((np.arange(n_vox, dtype=np.int32), np.full(n_vox, 10, dtype=np.int32))),
        )),
        per_camera={},
    )
    vox_inv = np.concatenate((np.arange(n_vox, dtype=np.int32), np.arange(n_vox, dtype=np.int32)))

    mask_table = np.zeros((20, 30), dtype=bool)
    mask_table[8:13, 0:20] = True
    mask_cup = np.zeros((20, 30), dtype=bool)
    mask_cup[8:13, 10:20] = True

    sem = SemanticResult(
        sync_id=1,
        created_at=0.0,
        masks={
            0: [("table", 0.85, mask_table), ("cup", 0.90, mask_cup)],
            1: [("table", 0.80, mask_table)],
        },
    )
    vsem = lift_voxel_instances(sem, fused, vox_inv, n_vox)
    # 2 fused 3D instances (table across cam 0+1, cup on cam 0)
    assert len(vsem.instance_labels) == 2
    # Voxels 0..9 belong to table, voxels 10..19 belong to foreground cup
    assert len(set(vsem.instance_ids[:10])) == 1
    assert len(set(vsem.instance_ids[10:])) == 1
    assert vsem.instance_ids[0] != vsem.instance_ids[10]


def test_cross_view_conflicting_class_on_same_object_fuses():
    # Cam 0 calls a cube "tv" (voxels 0..17), Cam 1 calls the exact same cube "suitcase" (voxels 2..19)
    # High 3D IoU (16/20 = 0.80) -> must fuse into 1 instance so DBSCAN never slices the cube!
    n_vox = 20
    pts = np.zeros((2 * n_vox, 3), dtype=np.float32)
    fused = FusedCloud(
        points=pts,
        colors=np.zeros((2 * n_vox, 3), dtype=np.float32),
        camera_ids=np.concatenate((np.zeros(n_vox, dtype=np.uint8), np.ones(n_vox, dtype=np.uint8))),
        pixels=np.vstack((
            np.column_stack((np.arange(n_vox, dtype=np.int32), np.full(n_vox, 10, dtype=np.int32))),
            np.column_stack((np.arange(n_vox, dtype=np.int32), np.full(n_vox, 10, dtype=np.int32))),
        )),
        per_camera={},
    )
    vox_inv = np.concatenate((np.arange(n_vox, dtype=np.int32), np.arange(n_vox, dtype=np.int32)))

    mask_c0 = np.zeros((20, 30), dtype=bool)
    mask_c0[8:13, 0:18] = True
    mask_c1 = np.zeros((20, 30), dtype=bool)
    mask_c1[8:13, 2:20] = True

    sem = SemanticResult(
        sync_id=1,
        created_at=0.0,
        masks={0: [("tv", 0.55, mask_c0)], 1: [("suitcase", 0.72, mask_c1)]},
    )
    vsem = lift_voxel_instances(sem, fused, vox_inv, n_vox)
    assert len(vsem.instance_labels) == 1
    assert len(set(vsem.instance_ids.tolist())) == 1
    assert next(iter(vsem.instance_labels.values()))[0] == "suitcase"

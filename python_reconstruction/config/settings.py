import os
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE lines); real environment variables always win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# --- Drushya Core service endpoints -------------------------------------------
# Producer ingest (Unity / any client streaming camera_metadata + DRS2 packets)
HOST = os.environ.get("DRUSHYA_INGEST_HOST", "0.0.0.0")
PORT = int(os.environ.get("DRUSHYA_INGEST_PORT", "8765"))
WS_HOST = HOST
WS_PORT = PORT

# Consumer API (status, config, single-shot reconstruction, output stream)
API_HOST = os.environ.get("DRUSHYA_API_HOST", "0.0.0.0")
API_PORT = int(os.environ.get("DRUSHYA_API_PORT", "8080"))
STREAM_MAX_HZ = float(os.environ.get("DRUSHYA_STREAM_MAX_HZ", "5.0"))
STREAM_MAX_CLOUD_POINTS = int(os.environ.get("DRUSHYA_STREAM_MAX_CLOUD_POINTS", "25000"))

NUM_CAMERAS = 4
TARGET_CAMERA_IDS = [0, 1, 2, 3]

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

JPEG_QUALITY = 75
TARGET_FPS = 15

POINT_STRIDE = 1
MAX_DEPTH = 50.0

DASHBOARD_WIDTH = 1540
DASHBOARD_HEIGHT = 800
PROCESS_EVERY_SECONDS = 0.01

# Scene regeneration 
_ROOT = Path(__file__).resolve().parent.parent

# Mount/unmount the 3D scene reconstruction service:
MOUNT_3D_RECONSTRUCTION = True

# Scene complexity temperature (0 = simple primitive scenes, 50 = balanced tradeoff, 100 = dense complex rooms)
COMPLEXITY_TEMPERATURE = 50

PERCEPTION_MAX_HZ = 5.0

# 1. Preprocessing
VOXEL_SIZE = 0.03                # voxel edge (m); also defines the DBSCAN eps (sqrt(3) * voxel)

# 2. Segmentation: dominant planar surfaces (any orientation)
PLANE_INLIER_DIST = 0.04         # max point-to-plane distance (m)
PLANE_MIN_SIDE = 1.5             # both in-plane extents must be >= this (m) to count as a dominant surface
PLANE_MIN_VOXELS = 300           # minimum supporting voxels for a dominant surface
MAX_PLANES = 10                  # maximum dominant surfaces extracted per frame
PLANE_MIN_THICKNESS = 0.05       # thickness (m) given to a regenerated surface primitive

# 3. Clustering: grid DBSCAN (density + shadow-invariant colour aware)
DBSCAN_MIN_PTS = 4               # neighbours (incl. self) needed to be a core voxel
COLOR_MERGE_DELTA_E = 26.0       # max shadow-invariant Lab distance between neighbouring voxels
OBJECT_MIN_VOXELS = 22           # clusters smaller than this are fine-granularity noise
OBJECT_MIN_EXTENT = 0.125        # clusters whose largest extent is below this (m) are dropped
OBJECT_MAX_EXTENT = 6.0          # clusters larger than this (m) are ignored

# 4. Object detection: part decomposition + primitive fitting
PART_VOXEL_SIZE = 0.02           # finer voxel used to decompose one object into parts
PART_PLANE_MIN_SIDE = 0.20       # in-object planar slab must span at least this in both directions (m)
PART_PLANE_MIN_FRACTION = 0.15   # ... and hold at least this fraction of the object's voxels
PART_MAX_PLANES = 3              # max slabs peeled from one object
PART_MIN_VOXELS = 12             # parts smaller than this are absorbed/dropped (prevents rim slivers)
DECOMPOSE_RESIDUAL = 0.115       # normalised fit error above which a part is split further
MAX_SPLIT_DEPTH = 1              # k-means split depth for poorly fitting parts (keeps forms clean)
SUPPORT_SNAP_MAX = 0.15          # gap (m) closed between an object's bottom and the surface below

# 5. Tracking
TRACK_CONFIRM_HITS = 2
TRACK_MAX_MISSES = 15
POSE_SMOOTHING = 0.35
TRACK_GATE = 0.35

# 6. Hierarchy: semantic + appearance-aware agglomerative grouping
HIERARCHY_LEVELS = (0.08,)       # contact/near-contact gap (m) for same-material parts
HIERARCHY_COLOR_DELTA_E = 22.0   # max chroma Lab distance to group touching parts without shared mask

# Optional 2D semantic hints (labels are stored as hints only, not used for naming yet)
ENABLE_SEMANTICS = os.environ.get("DRUSHYA_ENABLE_SEMANTICS", "1") not in ("0", "false", "False")
SEMANTIC_MODEL_PATH = str(_ROOT / "models" / "yolo11n-seg.pt")
SEMANTIC_CONF = 0.35
SEMANTIC_IMGSZ = 640
SEMANTIC_MAX_HZ = 1.0
SEMANTIC_MAX_AGE_S = 1.5

SYNC_MAX_WAIT_S = 0.50
SYNC_MAX_PENDING = 16

SCENE_SNAPSHOT_DIR = str(_ROOT / "data" / "scene_snapshots")

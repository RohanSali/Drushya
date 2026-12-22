"""Configuration for the standalone Drushya Web Demo & Real-Data MiDaS Studio."""
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent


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


_load_dotenv(_ROOT / ".env")

WEB_DEMO_HOST = os.environ.get("WEB_DEMO_HOST", "0.0.0.0")
WEB_DEMO_PORT = int(os.environ.get("WEB_DEMO_PORT", "8000"))

DRUSHYA_CORE_HTTP_URL = os.environ.get("DRUSHYA_CORE_HTTP_URL", "http://127.0.0.1:8080").rstrip("/")
DRUSHYA_CORE_WS_URL = os.environ.get("DRUSHYA_CORE_WS_URL", "ws://127.0.0.1:8080").rstrip("/")

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
JPEG_QUALITY = 75
MAX_DEPTH = 50.0

MIDAS_MODEL_PATH = str(_ROOT / "models" / "midas_v21_small_256.onnx")
DEPTH_ANYTHING_MODEL_PATH = str(_ROOT / "models" / "depth_anything_v2_metric_indoor_small_q8.onnx")

"""Configuration for the standalone Drushya Web Demo & Real-Data MiDaS Studio."""
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent

WEB_DEMO_HOST = os.environ.get("WEB_DEMO_HOST", "0.0.0.0")
WEB_DEMO_PORT = int(os.environ.get("WEB_DEMO_PORT", "8000"))

DRUSHYA_CORE_HTTP_URL = os.environ.get("DRUSHYA_CORE_HTTP_URL", "http://127.0.0.1:8080").rstrip("/")
DRUSHYA_CORE_WS_URL = os.environ.get("DRUSHYA_CORE_WS_URL", "ws://127.0.0.1:8080").rstrip("/")

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
JPEG_QUALITY = 75
MAX_DEPTH = 50.0

MIDAS_MODEL_PATH = str(_ROOT / "models" / "midas_v21_small_256.onnx")

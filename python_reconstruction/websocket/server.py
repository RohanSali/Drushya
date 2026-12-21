import asyncio
from functools import partial
import time
from typing import Any, Callable, Dict, Optional
import websockets

from cameras.receiver import parse_rgbd_packet, parse_metadata
from config.settings import WS_HOST, WS_PORT
from processing.helpers import calculate_intrinsics
from utils.logging import get_logger

logger = get_logger(__name__)

# Latest RGB-D frame and metadata per camera.
# The receiver only updates these buffers; the main app owns all visualization.
camera_frames: Dict[int, dict] = {}
camera_metadata: Dict[int, dict] = {}

_producer_lock = asyncio.Lock()
_active_producer: Optional[Any] = None
active_client_info: Dict[str, Any] = {
    "connected": False,
    "remote": None,
    "connected_at": None,
    "cameras": [],
}


def is_producer_connected() -> bool:
    return _active_producer is not None


def get_active_client_info() -> Dict[str, Any]:
    return {
        **active_client_info,
        "cameras": sorted(camera_metadata.keys()),
    }


def ingest_validated_metadata(metadata_json: str) -> Optional[dict]:
    """Validate and register camera metadata JSON from any producer (Unity, Web, etc.)."""
    metadata = parse_metadata(metadata_json)
    if metadata is None:
        return None

    camera_id = metadata["camera_id"]
    metadata["intrinsics"] = calculate_intrinsics(
        metadata["width"],
        metadata["height"],
        metadata["fov"],
    )
    camera_metadata[camera_id] = metadata
    active_client_info["cameras"] = sorted(camera_metadata.keys())
    return metadata


def ingest_validated_packet(
    packet_bytes: bytes,
    on_frame: Optional[Callable[[dict], Any]] = None,
) -> Optional[dict]:
    """Validate and ingest a binary RGB-D packet from any producer."""
    rgbd_data = parse_rgbd_packet(packet_bytes)
    if rgbd_data is None:
        return None

    camera_id = rgbd_data["camera_id"]
    if camera_id is None:
        return None

    try:
        recv_at = asyncio.get_running_loop().time()
    except RuntimeError:
        recv_at = time.monotonic()

    record = {
        "frame_id": rgbd_data["frame_id"],
        "sync_id": rgbd_data["sync_id"],
        "timestamp_ms": rgbd_data["timestamp_ms"],
        "protocol": rgbd_data["protocol"],
        "rgb": rgbd_data["rgb"],
        "depth": rgbd_data["depth"],
        "received_at": recv_at,
    }
    camera_frames[camera_id] = record

    if on_frame is not None:
        try:
            on_frame({**record, "camera_id": camera_id})
        except Exception as exc:
            logger.warning("on_frame callback failed: %s", exc)
    return record


async def handle_client(
    websocket,
    on_frame: Optional[Callable[[dict], Any]] = None,
    on_connect: Optional[Callable[[], Any]] = None,
    on_disconnect: Optional[Callable[[], Any]] = None,
):
    global _active_producer

    async with _producer_lock:
        if _active_producer is not None:
            logger.warning("Rejected second producer client (%s): busy", getattr(websocket, "remote_address", None))
            await websocket.close(code=4009, reason="Another producer client is already connected")
            return
        _active_producer = websocket
        remote = getattr(websocket, "remote_address", None)
        active_client_info["connected"] = True
        active_client_info["remote"] = str(remote) if remote is not None else "unknown"
        active_client_info["connected_at"] = time.time()
        active_client_info["cameras"] = []

    print(f"Producer client connected ({active_client_info['remote']})")
    camera_frames.clear()
    camera_metadata.clear()
    if on_connect is not None:
        try:
            on_connect()
        except Exception as exc:
            logger.warning("on_connect callback failed: %s", exc)

    try:
        async for message in websocket:
            if isinstance(message, str):
                meta = ingest_validated_metadata(message)
                if meta is not None:
                    print(f"Received metadata for Camera {meta['camera_id']}")
                continue

            if isinstance(message, bytes):
                ingest_validated_packet(message, on_frame=on_frame)

    except websockets.ConnectionClosed:
        pass
    finally:
        async with _producer_lock:
            if _active_producer is websocket:
                _active_producer = None
                active_client_info["connected"] = False
                active_client_info["remote"] = None
                active_client_info["connected_at"] = None
                active_client_info["cameras"] = []
        print("Producer client disconnected")
        if on_disconnect is not None:
            try:
                on_disconnect()
            except Exception as exc:
                logger.warning("on_disconnect callback failed: %s", exc)


def get_camera_frame(camera_id):
    return camera_frames.get(camera_id)


async def start_server(
    on_frame=None,
    on_connect=None,
    on_disconnect=None,
    host: str = WS_HOST,
    port: int = WS_PORT,
):
    print(f"Starting WebSocket server on ws://{host}:{port}")
    handler = partial(
        handle_client,
        on_frame=on_frame,
        on_connect=on_connect,
        on_disconnect=on_disconnect,
    )
    async with websockets.serve(handler, host, port, max_size=None):
        print("Server is listening...")
        await asyncio.Future()

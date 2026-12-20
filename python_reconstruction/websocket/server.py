import asyncio
from functools import partial
import websockets

from cameras.receiver import parse_rgbd_packet, parse_metadata
from config.settings import HOST, PORT
from processing.helpers import calculate_intrinsics
from utils.logging import get_logger

logger = get_logger(__name__)

# Latest RGB-D frame and metadata per camera.
# The receiver only updates these buffers; the main app owns all visualization.
camera_frames = {}
camera_metadata = {}


async def handle_client(websocket, on_frame=None, on_connect=None):
    print("Unity client connected")
    camera_frames.clear()
    if on_connect is not None:
        try:
            on_connect()
        except Exception as exc:
            logger.warning("on_connect callback failed: %s", exc)
    try:
        async for message in websocket:
            if isinstance(message, str):
                metadata = parse_metadata(message)
                if metadata is None:
                    continue

                camera_id = metadata["camera_id"]
                metadata["intrinsics"] = calculate_intrinsics(
                    metadata["width"],
                    metadata["height"],
                    metadata["fov"],
                )
                camera_metadata[camera_id] = metadata
                print(f"Received metadata for Camera {camera_id}")
                continue

            if isinstance(message, bytes):
                rgbd_data = parse_rgbd_packet(message)
                if rgbd_data is None:
                    continue

                camera_id = rgbd_data["camera_id"]
                if camera_id is None:
                    continue

                record = {
                    "frame_id": rgbd_data["frame_id"],
                    "sync_id": rgbd_data["sync_id"],
                    "timestamp_ms": rgbd_data["timestamp_ms"],
                    "protocol": rgbd_data["protocol"],
                    "rgb": rgbd_data["rgb"],
                    "depth": rgbd_data["depth"],
                    "received_at": asyncio.get_running_loop().time(),
                }
                # Replacing the old record keeps only the latest frame.
                camera_frames[camera_id] = record

                if on_frame is not None:
                    try:
                        on_frame({**record, "camera_id": camera_id})
                    except Exception as exc:
                        logger.warning("on_frame callback failed: %s", exc)

    except websockets.ConnectionClosed:
        print("Unity client disconnected")


def get_camera_frame(camera_id):
    return camera_frames.get(camera_id)


async def start_server(on_frame=None, on_connect=None):
    print(f"Starting WebSocket server on ws://{HOST}:{PORT}")
    handler = partial(handle_client, on_frame=on_frame, on_connect=on_connect)
    async with websockets.serve(handler, HOST, PORT, max_size=None):
        print("Server is listening...")
        await asyncio.Future()

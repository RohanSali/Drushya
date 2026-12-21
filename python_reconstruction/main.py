import asyncio
import time
import cv2

from app.runtime import DrushyaRuntime
from config.settings import (
    DASHBOARD_HEIGHT,
    DASHBOARD_WIDTH,
    PROCESS_EVERY_SECONDS,
    TARGET_CAMERA_IDS,
)
from ui.dashboard import Dashboard
from websocket.server import camera_frames, start_server


def snapshot_live_frames():
    """Copy current frame references for non-blocking camera panel display."""
    frames = {}
    for camera_id in TARGET_CAMERA_IDS:
        frame = camera_frames.get(camera_id)
        if frame is not None:
            frames[camera_id] = frame
    return frames


async def main():
    runtime = DrushyaRuntime()
    server_task = asyncio.create_task(
        start_server(on_frame=runtime.on_frame, on_connect=runtime.on_connect)
    )
    runtime.start()

    window_name = "Drushya - Real-Time Monitor"
    dashboard = Dashboard(
        DASHBOARD_WIDTH,
        DASHBOARD_HEIGHT,
        initial_temperature=runtime.complexity_temperature,
        on_temperature_change=runtime.set_complexity_temperature,
    )
    last_output = None

    fps_start = time.perf_counter()
    displayed_frames = 0
    fps = 0.0

    print("Drushya real-time monitor starting.")
    camera_ids = ", ".join(str(camera_id) for camera_id in TARGET_CAMERA_IDS)
    print(f"Waiting for Unity cameras {camera_ids}...")
    print("3D panels: left-drag to orbit, wheel to zoom, right-drag to pan, double-click to reset.")
    print("Hierarchy & tools: H hide/unhide selected | U unhide all | E expand all | C collapse all | L labels | S save JSON | [ / ] complexity (-/+) | 5 reset complexity (50) | Q/Esc exit")

    def _mouse_cb(event, x, y, flags, _userdata):
        dashboard.on_mouse(event, x, y, flags, last_output)

    try:
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, _mouse_cb)

        while True:
            live_frames = snapshot_live_frames()
            last_output = runtime.output()
            image = dashboard.compose(
                live_frames=live_frames,
                output=last_output,
                stats=runtime.stats(),
                display_fps=fps,
            )

            displayed_frames += 1
            elapsed = time.perf_counter() - fps_start
            if elapsed >= 1.0:
                fps = displayed_frames / elapsed
                displayed_frames = 0
                fps_start = time.perf_counter()

            cv2.imshow(window_name, image)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key != 255:
                dashboard.on_key(key, last_output)

            await asyncio.sleep(PROCESS_EVERY_SECONDS)

    finally:
        cv2.destroyAllWindows()
        runtime.stop()
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass
        print("Drushya real-time monitor stopped.")


if __name__ == "__main__":
    asyncio.run(main())

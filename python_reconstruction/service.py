"""Launch the headless Drushya Core 3D Reconstruction microservice."""
import uvicorn

from config.settings import API_HOST, API_PORT, WS_HOST, WS_PORT


def main() -> None:
    print(f"Drushya Core Consumer API : http://{API_HOST}:{API_PORT} (WS /v1/stream, /ws/ingest)")
    print(f"Drushya Producer Ingest   : ws://{WS_HOST}:{WS_PORT}")
    uvicorn.run("api.app:app", host=API_HOST, port=API_PORT, log_level="info")


if __name__ == "__main__":
    main()

"""Launch the Drushya Web Monitor & Real-Data Studio alongside Unity WS ingest."""
import uvicorn

from config.settings import WEB_HOST, WEB_PORT, WS_HOST, WS_PORT


def main() -> None:
    print(f"Drushya Web UI  : http://localhost:{WEB_PORT} (bound {WEB_HOST}:{WEB_PORT})")
    print(f"Producer Ingest : ws://{WS_HOST}:{WS_PORT} (and /ws/ingest on web port)")
    uvicorn.run("web.app:app", host=WEB_HOST, port=WEB_PORT, log_level="info")


if __name__ == "__main__":
    main()

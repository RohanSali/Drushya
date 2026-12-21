"""Launch the standalone Drushya Web Demo & Real-Data Studio server."""
import sys
from pathlib import Path
import uvicorn

# Allow running both `python web_demo/run.py` from repo root and `python run.py` inside web_demo/
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from web_demo.config import DRUSHYA_CORE_HTTP_URL, WEB_DEMO_HOST, WEB_DEMO_PORT  # noqa: E402


def main() -> None:
    print(f"Drushya Web Demo : http://{WEB_DEMO_HOST}:{WEB_DEMO_PORT}")
    print(f"Drushya Core URL : {DRUSHYA_CORE_HTTP_URL}")
    uvicorn.run("web_demo.app:app", host=WEB_DEMO_HOST, port=WEB_DEMO_PORT, log_level="info")


if __name__ == "__main__":
    main()

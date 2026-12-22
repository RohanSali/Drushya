# Drushya 3D — Real-Time 3D Scene Regeneration

**Drushya** regenerates real-world and simulated environments into lightweight, hierarchically structured 3D worlds using canonical primitives (`cube`, `sphere`, `cylinder`, `cone`) and nested compound objects — powered by a decoupled **Drushya Core** microservice and showcased through **Drushya Web** (Live Monitor + Real-Data Monocular Studio).

- **In-Depth System Architecture & Algorithms:** [docs/Architecture.md](docs/Architecture.md)
- **Software Requirements Specification (SRS v3.0):** [docs/Drushya_SRS.md](docs/Drushya_SRS.md)

---

## What Drushya Includes

| Service / Folder | Role | Key Technologies |
|---|---|---|
| **`python_reconstruction/`** (`drushya-core`) | Client-agnostic headless 3D reconstruction microservice (`service.py`) + local desktop dashboard (`main.py`) | Python 3.11, FastAPI, WebSockets, OpenCV, NumPy, SciPy, Open3D, optional Ultralytics `YOLO11n-seg` |
| **`web_demo/`** (`drushya-web`) | Standalone web portal: Product Landing Page (`/`), Live 3D Monitor & Real-Data Studio (`/app`) | FastAPI, Three.js r160, **Depth Anything V2 Metric Indoor Small** (ONNX via `onnxruntime`, MiDaS fallback), handheld floor-plane Auto-Align |
| **`simulation/`** | Unity 4-camera RGB-D virtual environment for live streaming tests & demos | Unity `6000.5.3f1` (C# `CameraStreamer`, `WebSocketClient`, `EnvConfig`) |

---

## Key Capabilities

- **Client-Agnostic Microservice (`drushya-core`):** Accepts synchronized 4-camera RGB-D streams (`DRS2` binary protocol on WS `:8765` / `/ws/ingest`, strict single-producer lock code `4009`) or single-shot requests (`POST /v1/reconstruct`), and broadcasts live 3D worlds to any consumer (`WS /v1/stream`).
- **Generalized Perception Pipeline:** Multi-camera fusion → isotropic 2D downsampling & 3D voxelization → RANSAC multi-orientation plane segmentation → shadow-resistant CIELAB Grid DBSCAN (with optional 2D→3D lifted `YOLO11n-seg` instance cuts) → multi-part decomposition → canonical primitive fitting (`cube`, `sphere`, `cylinder`, `cone`) → geometric completion & support snapping → SciPy Agglomerative compound hierarchy → temporal tracking.
- **Complexity Temperature Dial (`0–100`):** Live Level-of-Detail control from **Simple (`0–30`)** high-prediction primitives to **Balanced (`50`)** and **Complex (`70–100`)** fine multi-part detail.
- **Real-Data Studio (`drushya-web`):** Turn 4 smartphone photos into a metric 3D point cloud and reconstructed 3D world using **Depth Anything V2 Metric Indoor Small**, metric tracer points, generic mobile optics (`26mm / 24mm / 13mm / 52mm`), automatic floor-plane leveling + tracer XZ alignment, live 3D camera frustum visualization, and ready-to-use presets in `web_demo/samples/`.

---

## Quick Start (Docker Compose — Recommended)

Runs both `drushya-core` and `drushya-web` on an isolated Docker bridge network:

```bash
docker compose up --build -d
```

- **Landing Page:** `http://localhost:8000/`
- **Interactive App (Live Monitor + Real-Data Studio):** `http://localhost:8000/app`
- **Drushya Core Consumer API:** `http://localhost:8080/health` (`GET /v1/status`, `GET /v1/scene`, `WS /v1/stream`)
- **Drushya Core Producer Ingest:** `ws://localhost:8765` (or `ws://localhost:8080/ws/ingest`)

To stop:

```bash
docker compose down
```

---

## Local Development (Without Docker)

Each service has its own isolated `requirements.txt` and `.env.example`:

### 1. Run Drushya Core (Headless Microservice)
```powershell
pip install -r python_reconstruction/requirements.txt
copy python_reconstruction\.env.example python_reconstruction\.env
python python_reconstruction/service.py
```

*(Or run the local 2×2 OpenCV desktop diagnostic dashboard instead: `python python_reconstruction/main.py`)*

### 2. Run Drushya Web (Landing Page + Live Monitor + Real-Data Studio)
```powershell
pip install -r web_demo/requirements.txt
copy web_demo\.env.example web_demo\.env
python web_demo/run.py
```

### 3. Connect Unity Simulation (Optional Live Demo Producer)
1. Copy `simulation/.env.example` → `simulation/.env` and set `DRUSHYA_WS_URL=ws://127.0.0.1:8765` (or your deployed `wss://<domain>/ws/ingest`).
2. Open `simulation/RoomSimulation` in Unity Editor `6000.5.3f1`, load a scene, and press **Play**.

---

## Adding Sample Presets to Real-Data Studio

Place 4 photos (`cam0..cam3` in `.jpg/.jpeg/.png/.webp`) and a `preset.json` inside `web_demo/samples/<preset_id>/` (see [web_demo/samples/README.md](web_demo/samples/README.md)). Every folder is automatically listed in the **Presets** dropdown with locked parameters.

---

## Running Tests

```powershell
# Drushya Core unit test suite (61 tests)
pytest python_reconstruction/tests/unit -v

# Drushya Web + cross-service integration tests (4 tests)
pytest web_demo/tests -v
```

---

## Repository Structure

```text
Drushya/
├── .github/workflows/
│   ├── ci-core.yml              # Core unit tests + compose & Docker build check
│   ├── ci-web-demo.yml          # Web Demo tests + Docker build check
│   └── cd-docker.yml            # GHCR publish + production server deploy
├── deploy/nginx/drushya.conf    # Reference Nginx reverse-proxy configuration
├── docs/
│   ├── Architecture.md          # Complete architecture, algorithms & protocols
│   └── Drushya_SRS.md           # Software Requirements Specification (v3.0)
├── python_reconstruction/       # Isolated Drushya Core microservice
│   ├── api/                     # FastAPI REST/WS consumer API + cloud serializer
│   ├── app/                     # Threaded runtime, SemanticWorker, PerceptionWorker
│   ├── cameras/                 # DRS2 binary packet & metadata validation
│   ├── config/                  # Settings & .env loader
│   ├── ingest/                  # Multi-camera FrameSynchronizer
│   ├── perception/              # Voxelization, planes, DBSCAN, YOLO11n-seg, primitives, completion
│   ├── processing/              # Intrinsics, RGB-D unprojection & fusion
│   ├── scene/                   # SceneGraph, SceneNode & primitive math
│   ├── tracking/                # Temporal SceneTracker & Agglomerative Hierarchy
│   ├── ui/                      # Local desktop 2x2 OpenCV/Open3D dashboard
│   ├── websocket/               # Single-producer WS ingest server (code 4009)
│   ├── service.py               # Headless microservice entrypoint
│   ├── main.py                  # Local desktop entrypoint
│   ├── Dockerfile
│   └── requirements.txt
├── web_demo/                    # Isolated Drushya Web portal & Real-Data Studio
│   ├── depth/                   # Depth Anything V2 Metric, MiDaS, Auto-Align, DRS2 encoder
│   ├── samples/                 # Folder-based sample presets (preset1/, ...)
│   ├── static/                  # Landing page (landing.html), App (index.html), Three.js (app.js)
│   ├── tests/                   # Web Demo & cross-service unit tests
│   ├── app.py                   # FastAPI server
│   ├── run.py                   # Uvicorn entrypoint
│   ├── Dockerfile
│   └── requirements.txt
├── simulation/                  # Unity 4-camera RGB-D simulator
├── docker-compose.yml           # Local multi-container stack
└── compose.production.yaml      # Production GHCR stack (Nginx Proxy Manager / Cloudflare)
```

# Software Requirements Specification (SRS) — Drushya

## Document Control

| Field | Details |
|---|---|
| **Project Title** | Real-Time Simplified 3D Scene Regeneration from Multi-Camera RGB-D & Monocular Feeds |
| **Project Name** | **Drushya** (`drushya-core` + `drushya-web` + Unity `simulation`) |
| **Document Type** | Software Requirements Specification (SRS) |
| **Version** | 3.0 |
| **Status** | Core microservice, real-time hierarchical 3D primitive world generation, Complexity Temperature LOD control, standalone Web Demo & Real-Data Studio (Depth Anything V2 Metric), Dockerized CI/CD, and production deployment implemented |
| **Last Updated** | 22 December 2026 |

---

## 1. Introduction

### 1.1 Purpose

**Drushya** is a real-time 3D scene regeneration platform that transforms multi-view camera observations into clean, lightweight, hierarchically structured 3D worlds built from canonical geometric primitives (`cube`, `sphere`, `cylinder`, `cone`) grouped into compound objects (`compound_object_XXXX`) under a `Scene` root.

Rather than producing heavy, noisy raw meshes or photorealistic textures, Drushya focuses on **spatial structure, accurate scale, metric placement, orientation, representative single-color appearance, and multi-level object hierarchy**. This makes the output immediately usable for spatial computing, robotics/simulation digital twins, interactive 3D visualization, and lightweight remote environment monitoring.

### 1.2 System Scope

Drushya comprises three cleanly isolated components:

1. **Drushya Core (`python_reconstruction/`)** — Client-agnostic headless 3D reconstruction microservice exposing WebSocket ingest (`DRS2` binary RGB-D + JSON metadata) and HTTP/WebSocket consumer APIs (`/v1/scene`, `/v1/stream`, `/v1/reconstruct`, `/v1/config/temperature`), plus a local desktop OpenCV/Open3D diagnostic dashboard (`main.py`).
2. **Drushya Web (`web_demo/`)** — Standalone web application hosting a product landing page (`/`), a real-time 3D **Live Monitor** (`/app`), and a **Real-Data Studio** capable of reconstructing real-world scenes from 4 ordinary photographs using **Depth Anything V2 Metric Indoor Small** (with MiDaS fallback), metric tracer calibration, automatic handheld pose leveling, and ready-to-run sample presets.
3. **Unity Simulation Client (`simulation/`)** — 4-camera RGB-D virtual environment streaming synchronized `DRS2` packets and camera metadata to Drushya Core for continuous live testing and demonstrations.

### 1.3 Intended Users

- **Developers & System Integrators** connecting live RGB-D cameras, simulators, mobile apps, or robotics feeds to `drushya-core` via REST/WebSocket APIs.
- **Researchers & Engineers** evaluating multi-camera geometric perception, monocular metric depth fusion, hierarchical primitive decomposition, and LOD complexity tradeoffs.
- **Demo Viewers & Stakeholders** exploring live 3D regeneration or uploading real-world photographs directly through the browser in Drushya Web.

### 1.4 Definitions & Acronyms

| Term | Definition |
|---|---|
| **Drushya Core** | Headless Python 3D reconstruction microservice (`python_reconstruction/`) |
| **Drushya Web** | Standalone FastAPI + Three.js web frontend & monocular depth studio (`web_demo/`) |
| **DRS2** | Drushya v2 binary RGB-D wire packet (28-byte big-endian header + JPEG + uint16 mm depth) |
| **Primitive** | Canonical 3D building block: `cube`, `sphere`, `cylinder`, or `cone` |
| **Compound Object** | Hierarchical group (`compound_object_XXXX`) combining multiple related primitives or sub-groups |
| **Complexity Temperature** | User-controlled `0–100` LOD dial balancing strong primitive prediction (`0`) vs. fine multi-part detail (`100`) |
| **Tracer Point** | User-annotated pixel `(u, v)` with a known real-world distance in meters used to calibrate monocular depth |

---

## 2. Overall Description

### 2.1 Product Philosophy: Observation → Understanding → Generation

Drushya treats the fused 3D point cloud as an **intermediate geometric observation**, not the final world:

1. **Acquire & Synchronize** multi-camera RGB-D frames (`FrameSynchronizer`, `sync_id`).
2. **Unproject & Fuse** metric depth maps into a unified Right-Handed world-space point cloud.
3. **Understand Structure** via voxelization, RANSAC dominant-plane segmentation, optional 2D→3D lifted YOLO11n-seg semantics, shadow-resistant CIELAB Grid DBSCAN clustering, multi-part decomposition, primitive fitting, and geometric completion.
4. **Organize & Track** into a persistent multi-level `Scene` hierarchy with stable IDs and pose smoothing.
5. **Serve Agnostically** over REST & WebSocket streams to any visualization or downstream application.

### 2.2 Operational Modes

| Mode | Producer | Core Entrypoint | Output Consumer |
|---|---|---|---|
| **Live Streaming** | Unity Simulator or external RGB-D rig | `WS :8765` or `WS /ws/ingest` | `WS /v1/stream` → Drushya Web Live Monitor / external apps |
| **Single-Shot Real Photos** | Drushya Web Real-Data Studio (4 photos + Depth Anything V2 Metric) | `POST /v1/reconstruct` & `POST /v1/reconstruct/cached` | Real-Data Studio 3D Point Cloud, Generated 3D World & Hierarchy |
| **Local Desktop Debug** | Unity Simulator | `python python_reconstruction/main.py` | Local 2×2 OpenCV + Open3D dashboard with live sliders & inspector |

---

## 3. Functional Requirements

### 3.1 Data Acquisition, Validation & Synchronization (Drushya Core)

- **FR-01 (Metadata Validation):** Core shall validate `camera_metadata` JSON messages for `camera_id ∈ [0..15]`, positive image dimensions, `fov ∈ (1°, 179°)`, finite positions, and non-degenerate orthonormal `(right, up, forward)` vectors.
- **FR-02 (DRS2 Packet Protocol):** Core shall parse both 28-byte `DRS2` (v2, with `sync_id` and `timestamp_ms`) and legacy 16-byte v1 binary RGB-D packets, verifying exact payload sizes and flipping Unity bottom-to-top depth scanlines into top-to-bottom float32 meter maps.
- **FR-03 (Single-Producer Lock):** Core shall allow at most one active live producer WebSocket at a time, rejecting additional producer connections with close code `4009` and returning HTTP `409` on single-shot requests while a live producer is connected.
- **FR-04 (Clean Reconnect Reset):** Upon producer reconnect, Core shall flush prior frames, synchronizer pending queues, point clouds, and tracker state so no stale geometry persists.
- **FR-05 (Multi-Camera Synchronization):** `FrameSynchronizer` shall group frames by `sync_id`, compute inter-camera skew (`skew_ms`), emit complete 4-camera sets immediately, and fall back to partial emission after `SYNC_MAX_WAIT_S` to guarantee liveness.

### 3.2 Geometry, Perception & World Regeneration (Drushya Core)

- **FR-06 (Metric Unprojection & Fusion):** Core shall compute camera intrinsics from `(width, height, fov)`, unproject valid depth into Unity camera space, transform into Right-Handed world space (Z-flip), and fuse all cameras with per-point `(camera_id, u, v)` provenance.
- **FR-07 (Mount / Unmount Switch):** Core shall expose `ENABLE_3D_RECONSTRUCTION` to cleanly mount full 3D world generation or unmount down to point-cloud-only mode without restarting ingest.
- **FR-08 (Dominant Surface Segmentation):** Core shall segment floors, walls, ceilings, and major supporting planes of any orientation via RANSAC without hardcoding room layouts.
- **FR-09 (Shadow-Resistant Clustering & Semantics):** Core shall cluster candidate voxels via Grid DBSCAN using CIELAB chromaticity distance to resist shadow-splitting, optionally augmented by asynchronous **YOLO11n-seg** instance masks lifted onto 3D voxels.
- **FR-10 (Canonical Primitives & Decomposition):** Core shall represent all reconstructed geometry exclusively with canonical primitives (`cube`, `sphere`, `cylinder`, `cone`), decomposing hollow/multi-part objects (e.g., tables, chairs, sofas) into constituent primitives while keeping compact resting items detached from supporting slabs.
- **FR-11 (Geometric Completion & Support Snapping):** Core shall complete partially occluded shells (`cube_prior`), filter paper-thin surface stickers, consolidate shadow-split fragments, and snap objects onto horizontal support planes.
- **FR-12 (Multi-Level Compound Hierarchy):** Core shall organize primitives into nested `compound_object_XXXX` groups under root `Scene` using affinity-gated SciPy Agglomerative Hierarchical Clustering, with no hardcoded object-class labels in node IDs.
- **FR-13 (Temporal Tracking):** Core shall maintain stable node IDs (`cube_0001`, `cylinder_0001`, `compound_object_0001`), smooth poses across updates, and handle temporary occlusion cleanly.
- **FR-14 (Complexity Temperature Dial):** Core shall expose a `0–100` complexity parameter (`Simple` 0–30, `Balanced` 31–69, `Complex` 70–100) dynamically adjusting voxel resolution, color tolerance, decomposition depth, and consolidation strength in real time.

### 3.3 Drushya Web — Landing Page, Live Monitor & Real-Data Studio

- **FR-15 (Landing Page):** Drushya Web shall serve a clear landing page at `/` explaining what Drushya Core is, its practical use cases, and a prominent visual hero showcase linking directly to the interactive application (`/app`).
- **FR-16 (Live Monitor Dashboard):** `/app` shall display 4 live camera feeds, an interactive Three.js Fused Point Cloud, an interactive Generated 3D World, a collapsible Scene Hierarchy with hide/show toggles and node Inspector, a live `0–100` Complexity slider, and producer/pipeline telemetry.
- **FR-17 (Real-Data Monocular Studio):** `/app` shall allow users to upload 4 real photographs (any aspect ratio, center-cropped 1:1 to 4:3), select generic smartphone lens optics (`26mm`, `24mm`, `13mm`, `52mm`, or custom FOV), configure a metric 4-camera rig (`radius`, `height`, `look-at Y`, `max depth`), place 1–2 metric depth tracers per image, and run end-to-end 3D reconstruction via Drushya Core.
- **FR-18 (Metric Depth & Handheld Auto-Alignment):** Drushya Web shall run **Depth Anything V2 Metric Indoor Small** (`onnxruntime`, with MiDaS fallback), calibrate to user tracers, apply flying-pixel and depth-range cleanup, and optionally auto-level handheld camera pitch/roll/height and shared tracer XZ offsets.
- **FR-19 (Live 3D Camera Frustum Rig):** The Real-Data Studio Point Cloud viewport shall render toggleable color-coded 3D camera models, exact-FOV wireframe frustums, optical rays, and the look-at target marker updating live as poses change.
- **FR-20 (Folder-Based Sample Presets):** Drushya Web shall auto-discover sample presets stored under `web_demo/samples/<preset_id>/` (`cam0..cam3` + `preset.json`), list them in a **Presets** dropdown, and lock predetermined UI parameters while a preset is active while keeping **Manual** mode fully editable with a **Reset Ring** default button.

---

## 4. Non-Functional Requirements

- **NFR-01 (Service Isolation):** `python_reconstruction/` and `web_demo/` shall maintain separate `Dockerfile`, `requirements.txt`, `.env`, `.gitignore`, and `.dockerignore` files with zero direct code imports across containers.
- **NFR-02 (Real-Time Responsiveness):** Live visualization and semantic segmentation shall run asynchronously so UI interaction or AI inference never stalls frame reception or drops point clouds.
- **NFR-03 (Coordinate & Metric Consistency):** All user-facing dimensions, positions, grids, and depth tracers shall use **meters (`m`)** in Right-Handed Y-up coordinates matching Three.js and Open3D.
- **NFR-04 (Security & Input Hardening):** Sample file serving shall strictly reject path traversal and non-image extensions; binary packet ingestion shall reject malformed lengths, out-of-range camera IDs, and non-finite metadata.
- **NFR-05 (Automated Verification & CI/CD):** Unit tests for both `python_reconstruction/tests/unit` (61 tests) and `web_demo/tests` (4 tests) shall execute automatically on every push/PR via GitHub Actions before container build and deployment.
- **NFR-06 (Graceful Degradation):** Missing optional AI weights (YOLO11n-seg or Depth Anything V2 ONNX) shall fall back gracefully (geometry-only perception or MiDaS/heuristic depth) without crashing the services.

---

## 5. Verification & Test Coverage

| Test Suite | Location | Scope |
|---|---|---|
| **Core Unit Tests** (61 tests) | `python_reconstruction/tests/unit/` | DRS2 packet parsing, metadata validation, `FrameSynchronizer`, RGB-D fusion, plane segmentation, DBSCAN clustering, primitive fitting, compound decomposition, semantics lifting, temporal tracking, single-instance pipeline, REST/WS API endpoints, local UI controls |
| **Web Demo & Cross-Service Tests** (4 tests) | `web_demo/tests/test_web_demo.py` | Mobile camera optics, 4-camera 3D unprojection alignment to `(0, 0.5, 0)`, 4:3 center-crop, metric & relative depth calibration, RANSAC floor-plane auto-alignment, `samples/<preset_id>/` discovery & path-traversal rejection, full `drushya-web` ↔ `drushya-core` HTTP reconstruction flow |
| **CI/CD Gates** | `.github/workflows/` | `ci-core.yml`, `ci-web-demo.yml`, `cd-docker.yml` (pytest + `docker compose config` + image builds + production health checks) |

---

## 6. Future Roadmap

1. **Semantic Object Naming & Labeling:** Upgrade generic `compound_object_XXXX` labels with multi-view semantic class names and confidence-weighted attributes.
2. **Multi-View ICP & Feature-Based Pose Refinement:** Add visual feature matching / colored point-to-plane ICP for even tighter alignment of unconstrained handheld smartphone photos.
3. **Physical Camera & Mobile App Producers:** Connect native RGB-D sensors (Intel RealSense, iPhone LiDAR / React Native client) directly to `drushya-core`'s `/ws/ingest` and `/v1/reconstruct` endpoints.
4. **3D Spatial Confidence & Coverage Heatmap:** Visualize per-voxel multi-camera observation coverage and completion uncertainty.

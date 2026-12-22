# Drushya — System Architecture & Technical Reference

This document describes the complete engineering architecture of **Drushya**, detailing its decoupled microservice design, wire protocols, mathematical coordinate transforms, every perception/AI algorithm inside **Drushya Core**, the **Drushya Web** client & monocular depth pipeline, and production container deployment.

---

## 1. High-Level Microservice Architecture

Drushya is engineered as a **client-agnostic 3D scene regeneration microservice (`drushya-core`)** strictly decoupled from presentation and sensor-adapter apps such as **Drushya Web (`drushya-web`)**, the **Unity RGB-D Simulator (`simulation/`)**, or future mobile/robotics clients.

- **Zero cross-service Python imports:** `python_reconstruction/` and `web_demo/` run in separate containers and communicate exclusively over documented HTTP/REST and WebSocket protocols.
- **Core responsibility boundary:** `drushya-core` expects calibrated RGB-D frames + camera metadata and outputs fused point clouds and hierarchical primitive-based 3D scenes. It never depends on how depth maps are created (Unity virtual depth, LiDAR/RealSense, or monocular AI depth in `drushya-web`).

```mermaid
flowchart LR
    subgraph Producers["RGB-D Data Producers"]
        Unity["Unity 4-Cam Simulator<br/>(C# CameraStreamer)"]
        WebStudio["Drushya Web Real-Data Studio<br/>(4 Photos + Depth Anything V2 Metric)"]
        FutureApp["Future Mobile / Robotics Clients<br/>(React Native / RealSense)"]
    end

    subgraph Core["drushya-core (python_reconstruction/)"]
        WS["WS Ingest (:8765 & /ws/ingest)<br/>Single-Producer Lock (4009)<br/>DRS2 Binary Validator"]
        Sync["FrameSynchronizer<br/>sync_id Grouping & Skew"]
        Fusion["RGB-D Unprojection &<br/>Multi-Camera Fusion"]
        Perception["ScenePerceptionPipeline<br/>Voxelize -> Segment -> Cluster<br/>-> Decompose -> Fit -> Complete"]
        Sem["Async SemanticWorker<br/>(YOLO11n-seg -> 3D Lift)"]
        Track["SceneTracker & Hierarchy<br/>(Agglomerative Compound Objects)"]
        API["FastAPI Consumer API (:8080)<br/>/v1/scene, /v1/reconstruct,<br/>/v1/stream, /v1/config/temperature"]
    end

    subgraph Web["drushya-web (web_demo/)"]
        Landing["Landing Page (/)"]
        DemoUI["Interactive App (/app)<br/>Live Monitor + Real-Data Studio"]
        Relay["WS Stream Relay (/ws/viewer)"]
        DepthAI["Depth Anything V2 Metric ONNX<br/>+ Tracer Calibration + Auto-Align"]
    end

    Unity -- "JSON metadata + DRS2 binary" --> WS
    WS --> Sync --> Fusion --> Perception
    Sync -. "RGB frames" .-> Sem -. "3D voxel instances" .-> Perception
    Perception --> Track --> API

    WebStudio --> DepthAI -- "POST /v1/reconstruct (DRS2)" --> API
    FutureApp -- "WS /ws/ingest or POST /v1/reconstruct" --> API
    API -- "WS /v1/stream" --> Relay --> DemoUI
    Landing --> DemoUI
```

---

## 2. Coordinate Systems & Wire Protocol

### 2.1 Coordinate System Conventions

| Space | Handedness | Axes | Used By |
|---|---|---|---|
| **Unity World Space** | Left-handed | `+X` Right, `+Y` Up, `+Z` Forward (North) | Unity `CameraStreamer`, `camera_metadata` wire payload |
| **Unity Camera Space** | Left-handed | `+X` Right, `+Y` Up, `+Z` Optical Depth | `depth_to_point_cloud` intermediate points |
| **Drushya World Space** | Right-handed | `+X` Right (East), `+Y` Up, `+Z` Front (South) | Open3D, Perception Pipeline, Scene Graph, Three.js Web Viewer |

To convert from Unity Left-Handed world space to Drushya Right-Handed world space, `camera_points_to_world()` (`python_reconstruction/processing/helpers.py`) transforms camera points using `R = [right | up | forward]` and then negates the `Z` axis (`z_rh = -z_unity`). This guarantees identical chirality, unmirrored geometry, and consistent text/wall orientation across Open3D and Three.js.

### 2.2 Camera Intrinsics (`calculate_intrinsics`)

Given frame dimensions `(W, H)` (default `640 × 480`) and vertical field of view $\text{vFOV}$ (degrees), assuming square pixels and principal point at image center:

$$f_y = f_x = \frac{H / 2}{\tan(\text{vFOV} / 2)}, \qquad c_x = \frac{W}{2}, \qquad c_y = \frac{H}{2}$$

Camera-space 3D unprojection for pixel $(u, v)$ with metric depth $Z$ (meters):

$$X_c = \frac{(u - c_x) \cdot Z}{f_x}, \qquad Y_c = \frac{(c_y - v) \cdot Z}{f_y}, \qquad Z_c = Z$$

### 2.3 Camera Metadata JSON Contract

Each camera registers its pose and optics via a validated JSON message (`cameras/receiver.py::parse_metadata`):

```json
{
  "type": "camera_metadata",
  "camera_id": 0,
  "width": 640,
  "height": 480,
  "fov": 60.0,
  "position": { "x": 0.0, "y": 1.5, "z": -3.0 },
  "right":    { "x": 1.0, "y": 0.0, "z": 0.0 },
  "up":       { "x": 0.0, "y": 1.0, "z": 0.0 },
  "forward":  { "x": 0.0, "y": 0.0, "z": 1.0 }
}
```

Strict validation verifies finite values, `camera_id ∈ [0..15]`, valid resolution, `fov ∈ (1°, 179°)`, and non-degenerate orthonormal basis vectors.

### 2.4 Binary RGB-D Packet Format (`DRS2`)

Frames are transmitted in a compact big-endian binary envelope (`DRS2`, 28-byte header; legacy 16-byte v1 also supported):

| Byte Offset | Size | Type | Field |
|---|---|---|---|
| `0..3` | 4 B | ASCII | Magic bytes `"DRS2"` |
| `4..7` | 4 B | `uint32` (BE) | `camera_id` (`0..15`) |
| `8..11` | 4 B | `uint32` (BE) | `frame_id` |
| `12..15` | 4 B | `uint32` (BE) | `sync_id` (shared across cameras captured at the same instant) |
| `16..19` | 4 B | `uint32` (BE) | `timestamp_ms` |
| `20..23` | 4 B | `uint32` (BE) | `rgb_length` (bytes) |
| `24..27` | 4 B | `uint32` (BE) | `depth_length` (`W × H × 2 = 614,400` bytes) |
| `28..` | `rgb_length` | JPEG | RGB image (`640 × 480`) |
| `28 + rgb_length..` | `depth_length` | `uint16` (LE) | Metric depth in millimeters (`0..65535 mm`, bottom-to-top Unity scanline order, flipped on decode) |

### 2.5 Single-Producer Enforcement & Reconnect Hygiene

- `websocket/server.py` enforces **one active live producer connection at a time** (rejecting concurrent producers with WebSocket close code **`4009`**).
- On producer reconnect (`DrushyaRuntime.on_connect`), all stale frames, synchronizer pending buffers, fused point clouds, and scene tracker state are cleanly wiped so the new stream starts fresh with zero ghost geometry.
- Single-shot REST reconstruction (`POST /v1/reconstruct`) returns HTTP `409 Conflict` if a live producer is actively streaming.

---

## 3. Drushya Core — Step-by-Step 3D Reconstruction Pipeline

Inside `python_reconstruction/`, incoming frames flow through an asynchronous, lock-free-friendly multi-threaded runtime (`app/runtime.py`) controlled by `ENABLE_3D_RECONSTRUCTION` (mount/unmount flag: when `False`, runs only up to fused point cloud generation).

```mermaid
flowchart TD
    A["1. FrameSynchronizer<br/>(ingest/synchronizer.py)"] --> B["2. Multi-Camera Fusion<br/>(processing/fusion.py)"]
    B --> C["3. Isotropic 2D Downsample & 3D Voxelization<br/>(perception/preprocess.py)"]
    C --> D["4. Dominant Planar Surface Segmentation<br/>(perception/segmentation.py)"]
    A -. "Latest RGB frames" .-> S["Async SemanticWorker<br/>YOLO11n-seg (perception/semantics.py)"]
    S -. "3D Voxel Instance Masks" .-> E
    D --> E["5. Shadow-Resistant 3D Grid DBSCAN<br/>(perception/clustering.py)"]
    E --> F["6. Object Decomposition & Primitive Fitting<br/>(perception/decompose.py & primitives.py)"]
    F --> G["7. Geometric Completion & Support Snapping<br/>(perception/completion.py)"]
    G --> H["8. Agglomerative Compound Hierarchy<br/>(tracking/hierarchy.py)"]
    H --> I["9. Temporal SceneTracker<br/>(tracking/tracker.py)"]
    I --> J["10. Serialization & Broadcast<br/>(api/serializer.py -> /v1/stream)"]
```

### Step 1: Multi-Camera Synchronization (`ingest/synchronizer.py`)
- Groups incoming camera packets by `sync_id`.
- Emits a **complete `FrameSet`** as soon as all 4 target camera IDs arrive, computing inter-camera timestamp skew (`skew_ms`).
- Drops stale/overflow frames and emits partial sets after `SYNC_MAX_WAIT_S` if one camera drops out, preventing pipeline stalls.

### Step 2: RGB-D Unprojection & Multi-Camera Fusion (`processing/pipeline.py`, `processing/fusion.py`)
- Unprojects each camera's valid depth pixels (`0 < Z <= MAX_DEPTH`) using `calculate_intrinsics` and `depth_to_point_cloud` (configurable `POINT_STRIDE`).
- Transforms camera-space points to Right-Handed world coordinates via `camera_points_to_world`.
- Concatenates all views into a `FusedCloud` retaining per-point `(x, y, z)`, RGB color, `camera_id`, and source pixel `(u, v)` provenance (used for 2D→3D semantic lifting and isotropic downsampling).

### Step 3: Isotropic 2D Pixel Downsampling & 3D Voxelization (`perception/pipeline.py`, `perception/preprocess.py`)
- If `len(points) > 350,000`, `_downsample_cloud_isotropically` applies a uniform 2×2 pixel-grid stride (`(u & 1) == 0 & (v & 1) == 0`) rather than 1D row slicing, avoiding moiré column drops on distant furniture.
- `voxelize()` quantizes points onto a regular 3D voxel grid (`voxel_size` controlled by the Complexity Temperature dial: `5.5 cm` at temp 0 → `3.0 cm` at temp 50 → `2.4 cm` at temp 100), computing voxel centroids, median/bright-biased Lab colors, point counts, and an inverse point-to-voxel map.

### Step 4: Dominant Planar Surface Segmentation (`perception/segmentation.py`)
- Iteratively extracts large planar structures (floors, walls, ceilings, large tables/platforms) of **any orientation** via RANSAC plane fitting on voxel centroids (`plane_inlier_dist`, `plane_min_side`, `plane_min_voxels`).
- Splits disconnected planar components, enforces minimum physical slab thickness (`plane_min_thickness`), removes duplicate/phantom back-planes, and records horizontal planes as `horizontal_supports` for downstream gravity snapping.

### Step 5: Optional 2D AI Instance Segmentation Lifted to 3D (`perception/semantics.py`, `app/runtime.py`)
- Runs asynchronously in `SemanticWorker` so heavy inference never blocks geometry updates (toggled via `DRUSHYA_ENABLE_SEMANTICS`).
- Model: **Ultralytics `YOLO11n-seg`** (instance segmentation masks across indoor & outdoor COCO classes).
- `lift_voxel_instances()` projects 2D segmentation masks onto 3D candidate voxels using each point's `(camera_id, u, v)` provenance, assigning per-voxel 3D semantic instance IDs and class confidence votes without hardcoding scene types.

### Step 6: Shadow-Resistant 3D Grid DBSCAN Clustering (`perception/clustering.py`)
- Clusters non-surface candidate voxels on the 26-connected voxel grid using density-based **Grid DBSCAN** (`dbscan_min_pts`).
- Appearance gating uses **CIELAB chromaticity distance (`chroma_distance`)**, which down-weights lightness (`L*`) relative to hue/chroma (`a*, b*`) so shadows cast across a uniform surface do not falsely split one object into fragments.
- When semantic cuts are active (`temperature >= 45` and confidence >= `semantic_cut_min_conf`), voxels belonging to distinct 3D semantic instances are prevented from merging even if touching.

### Step 7: Object Decomposition, Primitive Fitting & Geometric Completion (`perception/decompose.py`, `perception/primitives.py`, `perception/completion.py`)
- **Multi-part Decomposition (`decompose_object`):** Complex/hollow clusters (such as tables, chairs, sofas, shelving) whose bounding-box fill ratio is below `hollow_fill_threshold` or whose single-primitive residual exceeds `decompose_residual` are decomposed into clean sub-parts via iterative planar slab extraction (separating tabletops/seats/backrests from legs/supports), resting-object detachment (preventing objects sitting *on* a table from merging into the tabletop slab), and sliver absorption.
- **Canonical Primitive Fitting (`perception/primitives.py`):** Every leaf part is fitted against 4 canonical 3D primitives and selected by normalized signed-distance residual × complexity penalty:
  - **Cube / Oriented Box (`cube`, penalty `1.00`):** 2D `cv2.minAreaRect` OBB on outlier-trimmed XZ points (1st–99th percentile) + exact 3D box SDF residual.
  - **Sphere (`sphere`, penalty `1.02`):** Centroid + radius fit with spherical surface SDF.
  - **Cylinder (`cylinder`, penalty `1.08`):** Algebraic **Kåsa circle fit** on XZ cross-section + vertical extent.
  - **Cone (`cone`, penalty `1.12`):** Linearly tapering radius profile along height.
- **Artifact Filtering & Completion (`perception/completion.py`):**
  - `_is_flat_surface_sticker()` removes paper-thin decals/shadow strips (`< 4.5 cm`) flush against dominant walls/floors.
  - `cube_prior()` completes partially occluded thin cube shells captured from one side into solid volumetric cubes.
  - `_consolidate_fragmented_primitives()` merges touching same-hue leaf fragments (especially at low complexity) without ever merging resting items onto flat slabs.
  - `snap_to_support()` snaps floating bottoms downward onto nearby horizontal support surfaces (`support_snap_max`) for physical grounding.

### Step 8: Hierarchical Compound Grouping (`tracking/hierarchy.py`)
- Groups related primitives into nested **`compound_object_XXXX`** nodes under the root **`Scene`** node using **SciPy Agglomerative Hierarchical Clustering** (`scipy.cluster.hierarchy.linkage` + `fcluster`) over a custom affinity metric (`semantic_grouping_distance`):
  1. Compact object resting *on top of* a larger supporting slab → `_NO_MERGE` (keeps items on a table separate from the table).
  2. Same lifted 3D semantic instance within `0.35 m` → distance `0.0` (unites multi-colored parts of one object).
  3. Conflicting semantic instances/hints → `_NO_MERGE`.
  4. Otherwise → requires matching CIELAB chromaticity (`chroma_distance <= hierarchy_color_delta_e`) and uses 3D surface-to-surface AABB gap distance.

### Step 9: Temporal Multi-Object Tracking (`tracking/tracker.py`)
- Matches incoming detections across frames using spatial gating (`track_gate`), confirms persistent objects (`track_confirm_hits`), retains occluded objects up to `track_max_misses`, applies exponential pose smoothing (`pose_smoothing`), and assigns stable sequential IDs (`cube_0001`, `cylinder_0001`, `sphere_0001`, `cone_0001`, `compound_object_0001`).

### Step 10: Complexity Temperature LOD Dial (`0–100`) (`perception/config.py`)
A single user-facing dial (`0..100`) smoothly interpolates 20+ perception parameters via `PerceptionConfig.from_temperature(temp)`:

| Band | Range | Voxel Size | Color $\Delta E$ | Max Split / Decomp | Behavior |
|---|---|---|---|---|---|
| **Simple** | `0–30` | `5.5 → 3.8 cm` | `42 → 30` | `0 / 0` | Strong prediction, direct canonical primitives, aggressive fragment consolidation, clutter filtering, semantic cuts off |
| **Balanced** | `31–69` (default `50`) | `3.0 cm` | `26` | `1 / 1` | Stable tradeoff: intact simple cubes + structured compound furniture (tables/chairs) |
| **Complex** | `70–100` | `2.5 → 2.4 cm` | `18 → 16` | `2 / 1` | Fine detail retention (down to 9 cm), tight color separation, full semantic cuts, deep multi-part decomposition |

---

## 4. Drushya Core REST & WebSocket API (`python_reconstruction/api/app.py`)

| Endpoint | Protocol | Purpose |
|---|---|---|
| `GET /health` | HTTP | Container health probe (`{"status": "ok", "service": "drushya-core"}`) |
| `GET /v1/status` | HTTP | Runtime stats, active producer state, complexity temperature & mode label |
| `GET /v1/scene` | HTTP | Latest serialized `PipelineOutput` snapshot (scene tree + base64 cloud + thumbnails) |
| `POST /v1/config/temperature` | HTTP | Update complexity temperature (`0..100`) and broadcast updated scene |
| `POST /v1/reconstruct` | HTTP (multipart) | Client-agnostic single-shot reconstruction from `1..4` `camera_metadata` dicts + `DRS2` packets |
| `POST /v1/reconstruct/cached` | HTTP | Re-run perception/tracking on the last single-shot frameset at a new temperature without re-uploading |
| `WS /v1/stream` | WebSocket | Read-only live 3D reconstruction stream (throttled to `DRUSHYA_STREAM_MAX_HZ`, uniform random cloud sampling up to `60,000` pts) |
| `WS /ws/ingest` | WebSocket | Single-producer RGB-D ingest (also available directly on TCP port `8765`) |

---

## 5. Drushya Web Architecture (`web_demo/`)

**Drushya Web** is a standalone FastAPI + Three.js r160 application showcasing Drushya Core in two modes plus an introductory landing page:

### 5.1 Routes & Frontend Structure
- **`GET /`** (`web_demo/static/landing.html`): Product landing page explaining what Drushya Core does, real-world use cases, and an interactive hero showcase linking directly to the live demo application.
- **`GET /app`** (`web_demo/static/index.html`): Full interactive workspace with two tabs:
  1. **Live Monitor:** Connects via `/ws/viewer` (relayed from `drushya-core`'s `/v1/stream`) to render 4 live camera feeds, the fused point cloud (with sRGB→Linear vertex color conversion so Three.js r160 renders accurate colors), the interactive primitive 3D world, and a collapsible Scene Hierarchy & Inspector tree with per-node visibility toggles.
  2. **Real-Data Studio:** Reconstructs real-world scenes from 4 ordinary photographs (or locked sample presets from `web_demo/samples/<preset_id>/`).

### 5.2 Real-Data Studio Monocular Depth & Alignment Pipeline (`web_demo/depth/`)

1. **Aspect-Safe 4:3 Center Crop (`midas.py::center_crop_and_resize`):** Identical 4:3 `cover` crop on both frontend `<canvas>` and backend OpenCV pipeline, guaranteeing square pixels (`fx == fy`) and 1:1 tracer coordinate correspondence even for 16:9 or portrait smartphone photos.
2. **Monocular Metric Depth Estimation (`midas.py::MidasDepthEstimator`):**
   - **Primary:** **Depth Anything V2 Metric Indoor Small** (`depth_anything_v2_metric_indoor_small_q8.onnx`, 27.3 MB INT8 ONNX via `onnxruntime`, `518 × 392` 4:3 resolution) — outputs direct metric depth in meters with flat floors and zero affine shift error.
   - **Fallbacks:** Intel ISL **MiDaS v2.1 Small** (`midas_onnx` via OpenCV DNN), PyTorch Hub MiDaS (`midas_torch`), and offline geometric heuristic (`heuristic_fallback` for headless CI tests).
3. **Metric Tracer Calibration (`calibrate_metric_depth` / `calibrate_relative_depth`):**
   - Users click 1 primary tracer (`T1`) and optional 2nd tracer (`T2`, `Shift+Click`) with known distances in meters.
   - Applies multiplicative metric calibration (1 tracer) or linear fit (2+ tracers), followed by `clean_depth_for_point_cloud()` (depth cutoff at `max_depth_m` + gradient-based flying-pixel silhouette removal).
4. **Generic Mobile Optics Calculator (`packet_encoder.py::compute_mobile_camera_metrics`):**
   - Computes exact `vFOV`, `hFOV`, `dFOV`, `fx`, `fy`, `cx`, `cy` from standard smartphone 35mm-equivalent focal lengths (`26mm` 1x Standard, `24mm` 1x Wide, `13mm` 0.5x Ultra-Wide, `52mm` 2x Telephoto, or custom FOV).
5. **Automatic Handheld View Alignment (`alignment.py::auto_align_camera_poses`):**
   - **Stage A (Floor-Plane Leveling):** For downward-tilted shots (`pitch >= 10°`), runs RANSAC + SVD on the lower 45% of each metric depth map to refine `(pitch_deg, roll_deg, height_m)` so all 4 views share a flat `Y = 0` floor (clamped and inlier-gated).
   - **Stage B (Shared Tracer XZ Centering):** When all 4 cameras' unprojected tracers cluster within `0.65 m` (shared central object), shifts cameras gently in XZ (`±0.35 m` max) to eliminate handheld standing offsets.
6. **Live 3D Camera Frustum Rig (`app.js`):** Renders color-coded 3D camera bodies, exact-FOV wireframe frustums, optical sight rays, tripod drops, and look-at target markers directly inside the Real-Data Studio Point Cloud viewport.
7. **DRS2 Packet Encoding (`packet_encoder.py::encode_rgbd_packet_v2`):** Packages the calibrated RGB + metric depth into the exact Unity-compatible `DRS2` binary format and submits to `drushya-core`'s `POST /v1/reconstruct`.

---

## 6. Deployment & CI/CD Topology

| Layer | Local Development (`docker-compose.yml`) | Production Server (`compose.production.yaml`) |
|---|---|---|
| **Core Service** | `drushya-core` (`8080`, `8765` exposed) | `ghcr.io/<owner>/drushya-core:<sha>` (internal `drushya-net` + external `web` proxy network, zero public host ports) |
| **Web Service** | `drushya-web` (`8000` exposed) | `ghcr.io/<owner>/drushya-web:<sha>` with persistent `drushya-web-models` volume for cached ONNX weights |
| **Reverse Proxy & Edge** | Direct `http://localhost:8000` | Cloudflare Tunnel (`rohan-home-server`) → Nginx Proxy Manager (`localhost:8082`) → `drushya-web:8000` (UI/API), `drushya-core:8080` (`/ws/ingest`, `/v1/*`) |
| **CI/CD Workflows** | `.github/workflows/ci-core.yml`, `ci-web-demo.yml` | `.github/workflows/cd-docker.yml` (unit tests → GHCR build/push → SSH over Cloudflare Tunnel → compose deploy → health checks → old image prune) |

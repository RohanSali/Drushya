import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

function createViewport3D(container) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xffffff);

  const width = Math.max(container.clientWidth || 400, 100);
  const height = Math.max(container.clientHeight || 300, 100);
  const camera = new THREE.PerspectiveCamera(48, width / height, 0.05, 150);
  camera.position.set(5.5, 4.5, 5.5);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height);
  container.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 0.6, 0);

  const ambient = new THREE.AmbientLight(0xffffff, 0.72);
  scene.add(ambient);
  const dir = new THREE.DirectionalLight(0xffffff, 0.75);
  dir.position.set(6, 10, 5);
  scene.add(dir);

  const grid = new THREE.GridHelper(12, 12, 0xd0d4dc, 0xe8ebf0);
  scene.add(grid);
  const axes = new THREE.AxesHelper(0.8);
  scene.add(axes);

  const rootGroup = new THREE.Group();
  scene.add(rootGroup);

  const ro = new ResizeObserver(() => {
    const w = container.clientWidth;
    const h = container.clientHeight;
    if (w > 10 && h > 10) {
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }
  });
  ro.observe(container);

  function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  }
  animate();

  return { scene, camera, renderer, controls, rootGroup };
}

function disposeGroupChildren(group) {
  while (group.children.length > 0) {
    const child = group.children.pop();
    group.remove(child);
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
      else child.material.dispose();
    }
  }
}

function decodeBase64ToTypedArray(b64, ArrayType) {
  if (!b64) return new ArrayType(0);
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new ArrayType(bytes.buffer);
}

function renderPointCloud(vp, cloud) {
  disposeGroupChildren(vp.rootGroup);
  if (!cloud || !cloud.count || !cloud.positions_b64) return;

  const pos = decodeBase64ToTypedArray(cloud.positions_b64, Float32Array);
  const colU8 = decodeBase64ToTypedArray(cloud.colors_b64, Uint8Array);
  // Convert sRGB uint8 vertex colors to linear space so Three.js r160 doesn't double-gamma wash them out
  const colF32 = new Float32Array(colU8.length);
  for (let i = 0; i < colU8.length; i++) {
    const s = colU8[i] / 255.0;
    colF32[i] = s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(colF32, 3));
  const mat = new THREE.PointsMaterial({
    size: 0.11,
    sizeAttenuation: true,
    vertexColors: true,
  });
  vp.rootGroup.add(new THREE.Points(geom, mat));
}

function buildPrimitiveMesh(node, isSelected) {
  const [sx, sy, sz] = node.size || [0.2, 0.2, 0.2];
  let geom;
  if (node.kind === "sphere") {
    geom = new THREE.SphereGeometry(Math.max(sx, sy, sz) * 0.5, 20, 16);
  } else if (node.kind === "cylinder") {
    const r = Math.max(sx, sz) * 0.5;
    geom = new THREE.CylinderGeometry(r, r, Math.max(sy, 0.01), 20);
  } else if (node.kind === "cone") {
    const r = Math.max(sx, sz) * 0.5;
    geom = new THREE.ConeGeometry(r, Math.max(sy, 0.01), 20);
  } else {
    geom = new THREE.BoxGeometry(Math.max(sx, 0.01), Math.max(sy, 0.01), Math.max(sz, 0.01));
  }

  const [cr, cg, cb] = node.color || [0.7, 0.7, 0.7];
  const color = new THREE.Color(cr, cg, cb);
  const mat = new THREE.MeshLambertMaterial({
    color,
    emissive: isSelected ? new THREE.Color(0x224466) : new THREE.Color(0x000000),
  });
  const mesh = new THREE.Mesh(geom, mat);
  mesh.position.set(node.center[0], node.center[1], node.center[2]);

  if (node.rotation && Array.isArray(node.rotation) && node.rotation.length === 3) {
    const r = node.rotation;
    const m4 = new THREE.Matrix4().set(
      r[0][0], r[0][1], r[0][2], 0,
      r[1][0], r[1][1], r[1][2], 0,
      r[2][0], r[2][1], r[2][2], 0,
      0, 0, 0, 1
    );
    mesh.quaternion.setFromRotationMatrix(m4);
  } else if (node.yaw) {
    mesh.rotation.y = node.yaw;
  }

  const edges = new THREE.EdgesGeometry(geom);
  const line = new THREE.LineSegments(
    edges,
    new THREE.LineBasicMaterial({ color: isSelected ? 0x2299ff : 0x22262e })
  );
  mesh.add(line);
  return mesh;
}

function renderSceneGraph(vp, sceneDict, uiState) {
  disposeGroupChildren(vp.rootGroup);
  if (!sceneDict || !sceneDict.root) return;

  function walk(node, ancestorHidden) {
    const hidden = ancestorHidden || uiState.hidden.has(node.id);
    if (hidden) return;
    if (node.children && node.children.length > 0) {
      for (const ch of node.children) walk(ch, hidden);
      return;
    }
    if (node.kind === "group") return;
    vp.rootGroup.add(buildPrimitiveMesh(node, uiState.selected === node.id));
  }
  walk(sceneDict.root, false);
}

function findNodeById(node, id) {
  if (!node) return null;
  if (node.id === id) return node;
  for (const c of node.children || []) {
    const hit = findNodeById(c, id);
    if (hit) return hit;
  }
  return null;
}

function renderHierarchyTree(treeEl, inspectorEl, sceneDict, uiState, onRefresh) {
  treeEl.innerHTML = "";
  if (!sceneDict || !sceneDict.root) {
    inspectorEl.textContent = "Waiting for scene...";
    return;
  }

  function addRow(node, depth) {
    const hasChildren = (node.children || []).length > 0;
    const isCollapsed = uiState.collapsed.has(node.id);
    const isHidden = uiState.hidden.has(node.id);

    const row = document.createElement("div");
    row.className = "tree-row" + (uiState.selected === node.id ? " selected" : "");
    row.style.paddingLeft = `${8 + depth * 14}px`;

    const toggle = document.createElement("span");
    toggle.className = "tree-toggle";
    toggle.textContent = hasChildren ? (isCollapsed ? "▶" : "▼") : "";
    toggle.onclick = (e) => {
      e.stopPropagation();
      if (!hasChildren) return;
      if (isCollapsed) uiState.collapsed.delete(node.id);
      else uiState.collapsed.add(node.id);
      onRefresh();
    };

    const eye = document.createElement("span");
    eye.className = "tree-eye" + (isHidden ? " hidden" : "");
    eye.textContent = isHidden ? "○" : "●";
    eye.onclick = (e) => {
      e.stopPropagation();
      if (isHidden) uiState.hidden.delete(node.id);
      else uiState.hidden.add(node.id);
      onRefresh();
    };

    const swatch = document.createElement("span");
    swatch.className = "tree-swatch";
    const [r, g, b] = node.color || [0.7, 0.7, 0.7];
    swatch.style.background = `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;

    const lbl = document.createElement("span");
    const suffix = node.completed ? " (pred)" : "";
    lbl.textContent = `${node.id}${suffix}`;

    row.append(toggle, eye, swatch, lbl);
    row.onclick = () => {
      uiState.selected = node.id;
      onRefresh();
    };
    treeEl.appendChild(row);

    if (hasChildren && !isCollapsed) {
      for (const ch of node.children) addRow(ch, depth + 1);
    }
  }
  addRow(sceneDict.root, 0);

  const sel = uiState.selected ? findNodeById(sceneDict.root, uiState.selected) : null;
  if (!sel) {
    inspectorEl.textContent = "Click a node to inspect.";
  } else {
    const pos = sel.center.map((v) => v.toFixed(2)).join(", ");
    const sz = sel.size.map((v) => v.toFixed(2)).join(", ");
    const col = sel.color.map((v) => v.toFixed(2)).join(", ");
    inspectorEl.textContent =
      `ID: ${sel.id}\n` +
      `Kind: ${sel.kind}\n` +
      `Pos: (${pos})\n` +
      `Size: (${sz})\n` +
      `Yaw: ${(sel.yaw * 180 / Math.PI).toFixed(1)} deg\n` +
      `Color: (${col})\n` +
      `Conf: ${sel.confidence.toFixed(2)} | Pts: ${sel.point_count}\n` +
      `Pred: ${sel.completed} | Occl: ${sel.occluded}\n` +
      `Children: ${(sel.children || []).length}`;
  }
}

// --- Shared Temperature Slider ---
const tempSlider = document.getElementById("temp-slider");
const tempReadout = document.getElementById("temp-readout");
let currentTemp = 50;
let activeTab = "live";

function tempModeLabel(v) {
  if (v <= 30) return "Simple";
  if (v >= 70) return "Complex";
  return "Balanced";
}

function setTempUI(val) {
  currentTemp = Math.max(0, Math.min(100, Math.round(val)));
  tempSlider.value = String(currentTemp);
  tempReadout.textContent = `${currentTemp} (${tempModeLabel(currentTemp)})`;
}

// --- Tabs ---
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    activeTab = btn.dataset.tab;
    document.getElementById(`tab-${activeTab}`).classList.add("active");
  });
});

// --- TAB 1: LIVE MONITOR ---
const liveCloudVP = createViewport3D(document.getElementById("live-cloud-view"));
const liveWorldVP = createViewport3D(document.getElementById("live-world-view"));
const liveState = { hidden: new Set(), collapsed: new Set(), selected: null };
let lastLiveData = null;

function refreshLiveUI() {
  if (!lastLiveData) return;
  renderSceneGraph(liveWorldVP, lastLiveData.scene, liveState);
  renderHierarchyTree(
    document.getElementById("live-tree"),
    document.getElementById("live-inspector"),
    lastLiveData.scene,
    liveState,
    refreshLiveUI
  );
}

function applyLivePayload(data) {
  lastLiveData = data;
  const prod = data.active_producer || {};
  const pill = document.getElementById("producer-pill");
  const pText = document.getElementById("producer-text");
  if (prod.connected) {
    pill.classList.remove("idle");
    pill.classList.add("connected");
    pText.textContent = `Producer: Connected (${(prod.cameras || []).length} cams)`;
  } else {
    pill.classList.add("idle");
    pill.classList.remove("connected");
    pText.textContent = "Producer: Idle";
  }

  let online = 0;
  for (let i = 0; i < 4; i++) {
    const imgEl = document.getElementById(`live-cam-${i}`);
    const tile = imgEl.parentElement;
    const b64 = (data.cameras || {})[String(i)];
    if (b64) {
      imgEl.src = `data:image/jpeg;base64,${b64}`;
      tile.classList.add("has-img");
      online++;
    } else {
      tile.classList.remove("has-img");
    }
  }
  document.getElementById("live-cam-count").textContent = `${online}/4 online`;

  const cloud = data.cloud || {};
  document.getElementById("live-cloud-count").textContent = `${(cloud.total_count || 0).toLocaleString()} pts`;
  renderPointCloud(liveCloudVP, cloud);

  const objs = data.scene && data.scene.root ? data.scene.root.children.filter((n) => !n.is_surface).length : 0;
  document.getElementById("live-world-count").textContent = `${objs} objects`;
  document.getElementById("live-sync-tag").textContent = `Sync: ${data.sync_id || 0}`;

  const st = data.stats || {};
  const tm = data.timings || {};
  document.getElementById("live-stats").textContent =
    `Complexity: ${st.complexity_temperature ?? currentTemp} (${tempModeLabel(st.complexity_temperature ?? currentTemp)})\n` +
    `Perception: ${(st.perception_hz || 0).toFixed(1)} Hz (${(tm.total_ms || 0).toFixed(1)} ms)\n` +
    `  vox:${(tm.voxelize_ms || 0).toFixed(0)} seg:${(tm.segment_ms || 0).toFixed(0)} cl:${(tm.cluster_ms || 0).toFixed(0)} det:${(tm.detect_ms || 0).toFixed(0)}\n` +
    `Semantics: ${st.semantic_enabled ? "ON" : "OFF"} (${(st.semantic_ms || 0).toFixed(0)} ms)\n` +
    `Error: ${data.error || "none"}`;

  refreshLiveUI();
}

function connectViewerWS() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/viewer`);
  ws.onmessage = (ev) => {
    try {
      const data = JSON.parse(ev.data);
      if (data.type === "scene_update") applyLivePayload(data);
    } catch (_) {}
  };
  ws.onclose = () => setTimeout(connectViewerWS, 1500);
}
connectViewerWS();

// --- TAB 2: REAL-DATA STUDIO ---
const studioCloudVP = createViewport3D(document.getElementById("studio-cloud-view"));
const studioWorldVP = createViewport3D(document.getElementById("studio-world-view"));
const studioState = { hidden: new Set(), collapsed: new Set(), selected: null };
let studioResult = null;
let studioHasCache = false;
let studioPresets = {};

const studioCameras = [0, 1, 2, 3].map((i) => ({
  camera_id: i,
  file: null,
  img: null,
  tracers: [{ u: 320, v: 240, distance_m: 3.0 }],
  x: 0, y: 1.6, z: -3.5, yaw_deg: i * 90, pitch_deg: 10, fov: 60,
}));

function drawStudioCanvas(camIdx) {
  const cam = studioCameras[camIdx];
  const canvas = document.getElementById(`studio-canvas-${camIdx}`);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (cam.img) {
    ctx.drawImage(cam.img, 0, 0, canvas.width, canvas.height);
  } else {
    ctx.fillStyle = "#161920";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#7b8494";
    ctx.font = "18px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`Upload Image ${camIdx} & Click Tracer`, canvas.width / 2, canvas.height / 2);
  }

  cam.tracers.forEach((tr, ti) => {
    ctx.save();
    ctx.strokeStyle = ti === 0 ? "#00e5ff" : "#ffb300";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(tr.u, tr.v, 11, 0, Math.PI * 2);
    ctx.moveTo(tr.u - 16, tr.v); ctx.lineTo(tr.u + 16, tr.v);
    ctx.moveTo(tr.u, tr.v - 16); ctx.lineTo(tr.u, tr.v + 16);
    ctx.stroke();
    ctx.fillStyle = "rgba(12,14,18,0.8)";
    ctx.fillRect(tr.u + 12, tr.v - 20, 74, 20);
    ctx.fillStyle = "#ffffff";
    ctx.font = "12px monospace";
    ctx.fillText(`${tr.distance_m.toFixed(1)}m`, tr.u + 17, tr.v - 6);
    ctx.restore();
  });
}

function buildStudioCards() {
  const container = document.getElementById("studio-cards");
  container.innerHTML = "";
  studioCameras.forEach((cam, i) => {
    const card = document.createElement("div");
    card.className = "studio-cam-card";
    card.innerHTML = `
      <div class="studio-cam-head">
        <span>Camera ${i}</span>
        <input id="studio-file-${i}" type="file" accept="image/*" style="width:170px;font-size:11px;" />
      </div>
      <div class="canvas-wrap">
        <canvas id="studio-canvas-${i}" class="studio-canvas" width="640" height="480"></canvas>
      </div>
      <div class="tracer-row">
        <span id="studio-tracer-lbl-${i}">Tracer: (320, 240)</span>
        <label>Dist (m): <input id="studio-dist-${i}" type="number" step="0.1" min="0.1" max="50" value="3.0" /></label>
      </div>
      <img id="studio-depth-${i}" class="depth-preview" alt="Depth ${i}" />
      <details class="pose-details">
        <summary>Camera Pose (X, Y, Z, Yaw, Pitch, FOV)</summary>
        <div class="pose-grid">
          <label>X <input id="pose-x-${i}" type="number" step="0.1" value="${cam.x}" /></label>
          <label>Y <input id="pose-y-${i}" type="number" step="0.1" value="${cam.y}" /></label>
          <label>Z <input id="pose-z-${i}" type="number" step="0.1" value="${cam.z}" /></label>
          <label>Yaw <input id="pose-yaw-${i}" type="number" step="5" value="${cam.yaw_deg}" /></label>
          <label>Pitch <input id="pose-pitch-${i}" type="number" step="1" value="${cam.pitch_deg}" /></label>
          <label>FOV <input id="pose-fov-${i}" type="number" step="1" value="${cam.fov}" /></label>
        </div>
      </details>
    `;
    container.appendChild(card);

    const fileInput = document.getElementById(`studio-file-${i}`);
    fileInput.addEventListener("change", (ev) => {
      const f = ev.target.files[0];
      if (!f) return;
      cam.file = f;
      const img = new Image();
      img.onload = () => {
        cam.img = img;
        drawStudioCanvas(i);
      };
      img.src = URL.createObjectURL(f);
    });

    const canvas = document.getElementById(`studio-canvas-${i}`);
    canvas.addEventListener("click", (ev) => {
      const rect = canvas.getBoundingClientRect();
      const u = Math.round(((ev.clientX - rect.left) / rect.width) * canvas.width);
      const v = Math.round(((ev.clientY - rect.top) / rect.height) * canvas.height);
      const d = parseFloat(document.getElementById(`studio-dist-${i}`).value) || 3.0;
      cam.tracers = [{ u, v, distance_m: d }];
      document.getElementById(`studio-tracer-lbl-${i}`).textContent = `Tracer: (${u}, ${v})`;
      drawStudioCanvas(i);
    });

    document.getElementById(`studio-dist-${i}`).addEventListener("input", (ev) => {
      const d = parseFloat(ev.target.value) || 3.0;
      if (cam.tracers.length > 0) cam.tracers[0].distance_m = d;
      drawStudioCanvas(i);
    });

    drawStudioCanvas(i);
  });
}
buildStudioCards();

function applyPresetToCards(presetName) {
  const radius = parseFloat(document.getElementById("studio-radius").value) || 3.5;
  const height = parseFloat(document.getElementById("studio-height").value) || 1.6;
  const fov = parseFloat(document.getElementById("studio-fov").value) || 60;
  const baseList = studioPresets[presetName] || [];
  for (let i = 0; i < 4; i++) {
    const p = baseList[i];
    if (!p) continue;
    const scaleR = radius / 3.5;
    document.getElementById(`pose-x-${i}`).value = (p.x * scaleR).toFixed(2);
    document.getElementById(`pose-y-${i}`).value = height.toFixed(2);
    document.getElementById(`pose-z-${i}`).value = (p.z * scaleR).toFixed(2);
    document.getElementById(`pose-yaw-${i}`).value = p.yaw_deg.toFixed(1);
    document.getElementById(`pose-pitch-${i}`).value = p.pitch_deg.toFixed(1);
    document.getElementById(`pose-fov-${i}`).value = fov.toFixed(1);
  }
}

document.getElementById("studio-apply-preset").addEventListener("click", () => {
  applyPresetToCards(document.getElementById("studio-preset").value);
});

function refreshStudioUI() {
  if (!studioResult) return;
  renderSceneGraph(studioWorldVP, studioResult.scene, studioState);
  renderHierarchyTree(
    document.getElementById("studio-tree"),
    document.getElementById("studio-inspector"),
    studioResult.scene,
    studioState,
    refreshStudioUI
  );
}

function applyStudioResult(res) {
  studioResult = res;
  const cloud = res.cloud || {};
  document.getElementById("studio-cloud-count").textContent = `${(cloud.total_count || 0).toLocaleString()} pts`;
  renderPointCloud(studioCloudVP, cloud);

  const objs = res.scene && res.scene.root ? res.scene.root.children.filter((n) => !n.is_surface).length : 0;
  document.getElementById("studio-world-count").textContent = `${objs} objects`;
  document.getElementById("studio-timing-tag").textContent =
    `${(res.timings?.total_ms || 0).toFixed(0)} ms | ${res.backend}`;

  for (let i = 0; i < 4; i++) {
    const prev = document.getElementById(`studio-depth-${i}`);
    const b64 = (res.depth_previews || {})[String(i)];
    if (b64) {
      prev.src = `data:image/jpeg;base64,${b64}`;
      prev.classList.add("visible");
    }
  }
  refreshStudioUI();
}

function showStudioStatus(msg, isError = false) {
  const el = document.getElementById("studio-status");
  el.textContent = msg;
  el.classList.remove("hidden", "error");
  if (isError) el.classList.add("error");
}

document.getElementById("studio-reconstruct").addEventListener("click", async () => {
  const missing = studioCameras.filter((c) => !c.file).map((c) => c.camera_id);
  if (missing.length > 0) {
    showStudioStatus(`Please upload all 4 camera images first (missing: ${missing.join(", ")}).`, true);
    return;
  }
  const btn = document.getElementById("studio-reconstruct");
  btn.disabled = true;
  showStudioStatus("Running MiDaS depth estimation, tracer calibration, and 3D reconstruction...");

  try {
    const fd = new FormData();
    const camPayload = studioCameras.map((cam, i) => {
      fd.append("images", cam.file);
      return {
        camera_id: i,
        x: parseFloat(document.getElementById(`pose-x-${i}`).value) || 0,
        y: parseFloat(document.getElementById(`pose-y-${i}`).value) || 1.6,
        z: parseFloat(document.getElementById(`pose-z-${i}`).value) || 0,
        yaw_deg: parseFloat(document.getElementById(`pose-yaw-${i}`).value) || 0,
        pitch_deg: parseFloat(document.getElementById(`pose-pitch-${i}`).value) || 0,
        fov: parseFloat(document.getElementById(`pose-fov-${i}`).value) || 60,
        tracers: cam.tracers,
      };
    });
    fd.append("cameras", JSON.stringify(camPayload));
    fd.append("temperature", String(currentTemp));

    const resp = await fetch("/api/reconstruct-images", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Reconstruction failed");
    studioHasCache = true;
    applyStudioResult(data);
    showStudioStatus(`Reconstructed using ${data.backend} (${data.timings?.total_ms || 0} ms).`);
  } catch (err) {
    showStudioStatus(err.message, true);
  } finally {
    btn.disabled = false;
  }
});

// --- Temperature slider wiring for both tabs ---
let tempTimer = null;
tempSlider.addEventListener("input", () => {
  setTempUI(parseInt(tempSlider.value, 10));
  clearTimeout(tempTimer);
  tempTimer = setTimeout(async () => {
    await fetch("/api/temperature", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ temperature: currentTemp }),
    });
    if (activeTab === "studio" && studioHasCache) {
      const resp = await fetch("/api/reconstruct-cached", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ temperature: currentTemp }),
      });
      if (resp.ok) applyStudioResult(await resp.json());
    }
  }, 120);
});

// Initial status fetch
fetch("/api/status")
  .then((r) => r.json())
  .then((st) => {
    setTempUI(st.complexity_temperature ?? 50);
    document.getElementById("midas-badge").textContent = `MiDaS: ${st.midas_backend}`;
    studioPresets = st.presets || {};
    applyPresetToCards("inward_ring");
  })
  .catch(() => {});

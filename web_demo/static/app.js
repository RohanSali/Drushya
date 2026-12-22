import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const FRAME_W = 640;
const FRAME_H = 480;
const FULL_FRAME_DIAG_MM = Math.hypot(36.0, 24.0);

const CAM_COLORS = [0x00b4d8, 0xf59e0b, 0xec4899, 0x22c55e];
const CAM_COLOR_HEX = ["#00b4d8", "#f59e0b", "#ec4899", "#22c55e"];
const CAM_DIR_LABELS = ["Front (+Z)", "Left (-X)", "Back (-Z)", "Right (+X)"];

const MOBILE_LENS_FOCAL = {
  mobile_1x_standard: 26.0,
  mobile_1x_wide: 24.0,
  mobile_ultrawide: 13.0,
  mobile_tele_2x: 52.0,
};

function computeMobileOptics({ focalEquiv = 26.0, vfovDeg = null, width = FRAME_W, height = FRAME_H } = {}) {
  const diagPx = Math.hypot(width, height);
  let vfov, hfov, dfov, fEq;
  if (vfovDeg === null || Number.isNaN(vfovDeg)) {
    fEq = Math.max(8, Math.min(200, focalEquiv));
    const tanHalfD = (FULL_FRAME_DIAG_MM * 0.5) / fEq;
    const tanHalfV = tanHalfD * (height / diagPx);
    const tanHalfH = tanHalfD * (width / diagPx);
    vfov = (2 * Math.atan(tanHalfV) * 180) / Math.PI;
    hfov = (2 * Math.atan(tanHalfH) * 180) / Math.PI;
    dfov = (2 * Math.atan(tanHalfD) * 180) / Math.PI;
  } else {
    vfov = Math.max(15, Math.min(135, vfovDeg));
    const tanHalfV = Math.tan(((vfov * Math.PI) / 180) * 0.5);
    const tanHalfH = tanHalfV * (width / height);
    const tanHalfD = Math.hypot(tanHalfH, tanHalfV);
    hfov = (2 * Math.atan(tanHalfH) * 180) / Math.PI;
    dfov = (2 * Math.atan(tanHalfD) * 180) / Math.PI;
    fEq = (FULL_FRAME_DIAG_MM * 0.5) / Math.max(tanHalfD, 1e-6);
  }
  const fy = (height * 0.5) / Math.max(Math.tan(((vfov * Math.PI) / 180) * 0.5), 1e-6);
  return {
    focalEquiv: fEq,
    vfov,
    hfov,
    dfov,
    fx: fy,
    fy,
    cx: width * 0.5,
    cy: height * 0.5,
  };
}

function computeLookAt(pos, target) {
  const dx = target[0] - pos[0];
  const dy = target[1] - pos[1];
  const dz = target[2] - pos[2];
  const horiz = Math.hypot(dx, dz);
  const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
  let yaw = horiz > 1e-9 ? (Math.atan2(dx, -dz) * 180) / Math.PI : 0;
  if (yaw < 0) yaw += 360;
  const pitch = (Math.atan2(-dy, Math.max(horiz, 1e-9)) * 180) / Math.PI;
  return { yaw, pitch, dist, horiz };
}

function worldBasisFromYawPitch(yawDeg, pitchDeg, rollDeg = 0) {
  const yaw = (yawDeg * Math.PI) / 180;
  const pitch = (Math.max(-85, Math.min(85, pitchDeg)) * Math.PI) / 180;
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);

  const forward = new THREE.Vector3(sy * cp, -sp, -cy * cp).normalize();
  const worldUp = new THREE.Vector3(0, 1, 0);
  let right = new THREE.Vector3().crossVectors(forward, worldUp);
  if (right.lengthSq() < 1e-8) right.set(1, 0, 0);
  else right.normalize();
  let up = new THREE.Vector3().crossVectors(right, forward).normalize();

  if (Math.abs(rollDeg) > 1e-5) {
    const rr = (Math.max(-45, Math.min(45, rollDeg)) * Math.PI) / 180;
    const cr = Math.cos(rr), sr = Math.sin(rr);
    const r2 = right.clone().multiplyScalar(cr).addScaledVector(up, sr).normalize();
    const u2 = up.clone().multiplyScalar(cr).addScaledVector(right, -sr).normalize();
    right = r2;
    up = u2;
  }
  return { right, up, forward };
}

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

  const grid = new THREE.GridHelper(12, 12, 0xc8ced8, 0xe8ebf0);
  scene.add(grid);
  const axes = new THREE.AxesHelper(0.9);
  scene.add(axes);

  const rootGroup = new THREE.Group();
  scene.add(rootGroup);

  const overlayGroup = new THREE.Group();
  scene.add(overlayGroup);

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

  return { scene, camera, renderer, controls, rootGroup, overlayGroup };
}

function disposeObject3D(obj) {
  if (obj.children) {
    while (obj.children.length > 0) {
      const ch = obj.children.pop();
      obj.remove(ch);
      disposeObject3D(ch);
    }
  }
  if (obj.geometry) obj.geometry.dispose();
  if (obj.material) {
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    mats.forEach((m) => {
      if (m.map) m.map.dispose();
      m.dispose();
    });
  }
}

function disposeGroupChildren(group) {
  while (group.children.length > 0) {
    const child = group.children.pop();
    group.remove(child);
    disposeObject3D(child);
  }
}

function makeTextSprite(text, bgHex = "#1b1e24", borderHex = "#00b4d8") {
  const canvas = document.createElement("canvas");
  canvas.width = 280;
  canvas.height = 68;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = bgHex;
  ctx.strokeStyle = borderHex;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.roundRect(6, 6, canvas.width - 12, canvas.height - 12, 10);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 22px -apple-system, Segoe UI, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, canvas.width / 2, canvas.height / 2);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(1.25, 0.30, 1);
  return sprite;
}

function buildCameraGizmo(cam, colorInt, colorHex, targetVec) {
  const group = new THREE.Group();
  const pos = new THREE.Vector3(cam.x, cam.y, cam.z);
  const { right, up, forward } = worldBasisFromYawPitch(cam.yaw_deg, cam.pitch_deg, cam.roll_deg || 0);

  // Local camera frame in Three.js: +X = right, +Y = up, -Z = forward (so +Z = -forward)
  const negForward = forward.clone().negate();
  const rotM4 = new THREE.Matrix4().makeBasis(right, up, negForward);

  const camRig = new THREE.Group();
  camRig.position.copy(pos);
  camRig.quaternion.setFromRotationMatrix(rotM4);

  // Camera body + lens barrel
  const bodyGeom = new THREE.BoxGeometry(0.24, 0.16, 0.16);
  const bodyMat = new THREE.MeshLambertMaterial({ color: colorInt });
  const body = new THREE.Mesh(bodyGeom, bodyMat);
  body.position.set(0, 0, 0.08);
  camRig.add(body);

  const lensGeom = new THREE.ConeGeometry(0.085, 0.14, 14);
  lensGeom.rotateX(Math.PI / 2);
  const lensMat = new THREE.MeshLambertMaterial({ color: 0x22262e });
  const lens = new THREE.Mesh(lensGeom, lensMat);
  lens.position.set(0, 0, -0.05);
  camRig.add(lens);

  // Small "up" marker triangle on top of camera
  const upFinGeom = new THREE.ConeGeometry(0.045, 0.08, 4);
  const upFin = new THREE.Mesh(upFinGeom, new THREE.MeshBasicMaterial({ color: 0x111827 }));
  upFin.position.set(0, 0.12, 0.06);
  camRig.add(upFin);

  // Perspective wireframe frustum matching exact vFOV and 4:3 aspect
  const frustumDepth = 0.72;
  const halfH = Math.tan(((Math.max(15, Math.min(135, cam.fov)) * Math.PI) / 180) * 0.5) * frustumDepth;
  const halfW = halfH * (FRAME_W / FRAME_H);

  const fPts = [
    // 4 rays from apex (0,0,0) to far rectangle at z = -frustumDepth
    0, 0, 0, -halfW, halfH, -frustumDepth,
    0, 0, 0, halfW, halfH, -frustumDepth,
    0, 0, 0, halfW, -halfH, -frustumDepth,
    0, 0, 0, -halfW, -halfH, -frustumDepth,
    // Far rectangle edges
    -halfW, halfH, -frustumDepth, halfW, halfH, -frustumDepth,
    halfW, halfH, -frustumDepth, halfW, -halfH, -frustumDepth,
    halfW, -halfH, -frustumDepth, -halfW, -halfH, -frustumDepth,
    -halfW, -halfH, -frustumDepth, -halfW, halfH, -frustumDepth,
  ];
  const fGeom = new THREE.BufferGeometry();
  fGeom.setAttribute("position", new THREE.Float32BufferAttribute(fPts, 3));
  const fLine = new THREE.LineSegments(fGeom, new THREE.LineBasicMaterial({ color: colorInt }));
  camRig.add(fLine);

  // Subtle translucent frustum backplane to visualize camera orientation clearly
  const planeGeom = new THREE.PlaneGeometry(halfW * 2, halfH * 2);
  const planeMat = new THREE.MeshBasicMaterial({
    color: colorInt,
    transparent: true,
    opacity: 0.11,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const plane = new THREE.Mesh(planeGeom, planeMat);
  plane.position.set(0, 0, -frustumDepth);
  camRig.add(plane);

  group.add(camRig);

  // Dashed optical-axis sight ray from camera lens toward look-at distance
  const rayLen = Math.max(1.2, Math.min(pos.distanceTo(targetVec), 8.0));
  const rayEnd = pos.clone().addScaledVector(forward, rayLen);
  const rayGeom = new THREE.BufferGeometry().setFromPoints([pos, rayEnd]);
  const rayMat = new THREE.LineDashedMaterial({
    color: colorInt,
    dashSize: 0.16,
    gapSize: 0.10,
    transparent: true,
    opacity: 0.72,
  });
  const rayLine = new THREE.Line(rayGeom, rayMat);
  rayLine.computeLineDistances();
  group.add(rayLine);

  // Vertical tripod drop line to floor (Y = 0) so camera height in meters is crystal clear
  const floorPt = new THREE.Vector3(pos.x, 0, pos.z);
  const dropGeom = new THREE.BufferGeometry().setFromPoints([pos, floorPt]);
  const dropMat = new THREE.LineDashedMaterial({
    color: 0x9aa3b2,
    dashSize: 0.08,
    gapSize: 0.08,
  });
  const dropLine = new THREE.Line(dropGeom, dropMat);
  dropLine.computeLineDistances();
  group.add(dropLine);

  // Label sprite above camera
  const label = makeTextSprite(
    `Cam ${cam.camera_id} (${cam.x.toFixed(1)}, ${cam.y.toFixed(1)}, ${cam.z.toFixed(1)})m`,
    "rgba(20,24,31,0.92)",
    colorHex
  );
  label.position.set(pos.x, pos.y + 0.34, pos.z);
  group.add(label);

  return group;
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
      `Pos: (${pos}) m\n` +
      `Size: (${sz}) m\n` +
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
function activateTab(tabName) {
  if (tabName !== "live" && tabName !== "studio") return;
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  const layoutCtrl = document.getElementById("live-layout-control");
  if (layoutCtrl) layoutCtrl.classList.toggle("hidden", tabName !== "live");
  activeTab = tabName;
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => activateTab(btn.dataset.tab));
});

if (location.hash === "#studio") {
  activateTab("studio");
}

// --- TAB 1: LIVE MONITOR ---
const liveLayoutState = {
  mode: "2x2",
  slots: {
    "2x2": ["cameras", "cloud", "world", "hierarchy"],
    "2x1": ["cameras", "world"],
    "1": ["world"],
  },
};

function applyLiveLayout() {
  const grid = document.getElementById("live-grid");
  const mode = liveLayoutState.mode;
  const activeSlots = liveLayoutState.slots[mode];

  grid.classList.remove("layout-2x2", "layout-2x1", "layout-1");
  grid.classList.add(`layout-${mode}`);

  document.querySelectorAll(".layout-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.layout === mode);
  });

  grid.querySelectorAll(":scope > .card[data-panel]").forEach((card) => {
    const pid = card.dataset.panel;
    const slotIdx = activeSlots.indexOf(pid);
    const sel = card.querySelector(".card-title-select");
    if (sel) sel.value = pid;
    if (slotIdx === -1) {
      card.classList.add("panel-hidden");
      card.style.order = "";
    } else {
      card.classList.remove("panel-hidden");
      card.style.order = String(slotIdx);
    }
  });
}

document.querySelectorAll(".layout-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    liveLayoutState.mode = btn.dataset.layout;
    applyLiveLayout();
  });
});

document.querySelectorAll(".card-title-select").forEach((sel) => {
  sel.addEventListener("change", () => {
    const currentPanelId = sel.dataset.panelSelect;
    const chosenPanelId = sel.value;
    const activeSlots = liveLayoutState.slots[liveLayoutState.mode];
    const currentIdx = activeSlots.indexOf(currentPanelId);
    if (currentIdx === -1) return;

    const existingIdx = activeSlots.indexOf(chosenPanelId);
    if (existingIdx !== -1 && existingIdx !== currentIdx) {
      // Swap the two visible slots
      activeSlots[existingIdx] = currentPanelId;
    }
    activeSlots[currentIdx] = chosenPanelId;
    applyLiveLayout();
  });
});

const liveCloudVP = createViewport3D(document.getElementById("live-cloud-view"));
const liveWorldVP = createViewport3D(document.getElementById("live-world-view"));
applyLiveLayout();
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
studioCloudVP.camera.position.set(5.2, 4.2, 5.8);
studioCloudVP.controls.target.set(0, 0.7, 0);

const studioState = { hidden: new Set(), collapsed: new Set(), selected: null };
let studioResult = null;
let studioHasCache = false;
let studioPresetLocked = false;
let studioSamplePresets = [];

const defaultOptics = computeMobileOptics({ focalEquiv: 26.0 });
const studioCameras = [0, 1, 2, 3].map((i) => ({
  camera_id: i,
  file: null,
  img: null,
  tracers: [{ u: 320, v: 240, distance_m: 3.0 }],
  x: 0,
  y: 1.5,
  z: 3.0,
  yaw_deg: i * 90,
  pitch_deg: 18.43,
  fov: Number(defaultOptics.vfov.toFixed(2)),
}));

function getStudioTargetY() {
  const val = parseFloat(document.getElementById("studio-target-y").value);
  return Number.isFinite(val) ? val : 0.5;
}

function readCameraPoseFromDOM(i) {
  const cam = studioCameras[i];
  const x = parseFloat(document.getElementById(`pose-x-${i}`).value);
  const y = parseFloat(document.getElementById(`pose-y-${i}`).value);
  const z = parseFloat(document.getElementById(`pose-z-${i}`).value);
  const yaw = parseFloat(document.getElementById(`pose-yaw-${i}`).value);
  const pitch = parseFloat(document.getElementById(`pose-pitch-${i}`).value);
  const fov = parseFloat(document.getElementById(`pose-fov-${i}`).value);
  cam.x = Number.isFinite(x) ? x : cam.x;
  cam.y = Number.isFinite(y) ? y : cam.y;
  cam.z = Number.isFinite(z) ? z : cam.z;
  cam.yaw_deg = Number.isFinite(yaw) ? yaw : cam.yaw_deg;
  cam.pitch_deg = Number.isFinite(pitch) ? pitch : cam.pitch_deg;
  cam.fov = Number.isFinite(fov) ? fov : cam.fov;
  return cam;
}

function updateMetricsBar() {
  const r = parseFloat(document.getElementById("studio-radius").value) || 3.0;
  const h = parseFloat(document.getElementById("studio-height").value) || 1.5;
  const ty = getStudioTargetY();
  const vfov = parseFloat(document.getElementById("studio-fov").value) || defaultOptics.vfov;
  const optics = computeMobileOptics({ vfovDeg: vfov });
  const aim = computeLookAt([0, h, r], [0, ty, 0]);

  const bar = document.getElementById("studio-metrics-bar");
  bar.innerHTML =
    `<span>Object Origin: <strong>(0.0, 0.0, 0.0) m</strong> · Look-At: <strong>(0.0, ${ty.toFixed(2)}, 0.0) m</strong></span>` +
    `<span>Pitch: <strong>${aim.pitch.toFixed(1)}° ${aim.pitch >= 0 ? "down" : "up"}</strong> · Cam→Target: <strong>${aim.dist.toFixed(2)} m</strong></span>` +
    `<span>Mobile Optics (~${optics.focalEquiv.toFixed(0)}mm eq, 4:3): <strong>vFOV ${optics.vfov.toFixed(1)}°</strong> · hFOV ${optics.hfov.toFixed(1)}° · f = ${optics.fx.toFixed(1)} px</span>`;
}

function renderStudioCameraRig3D() {
  disposeGroupChildren(studioCloudVP.overlayGroup);
  const showCams = document.getElementById("studio-show-cameras").checked;
  if (!showCams) return;

  const ty = getStudioTargetY();
  const targetVec = new THREE.Vector3(0, ty, 0);

  // Scene origin floor ring at (0, 0, 0) (represents central object footprint)
  const ringGeom = new THREE.RingGeometry(0.32, 0.37, 36);
  ringGeom.rotateX(-Math.PI / 2);
  const ringMat = new THREE.MeshBasicMaterial({ color: 0x3b82f6, side: THREE.DoubleSide });
  const ring = new THREE.Mesh(ringGeom, ringMat);
  ring.position.y = 0.005;
  studioCloudVP.overlayGroup.add(ring);

  // Stem from (0, 0, 0) up to look-at target (0, target_y, 0) + target marker sphere
  const stemGeom = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0, 0),
    targetVec,
  ]);
  studioCloudVP.overlayGroup.add(
    new THREE.Line(stemGeom, new THREE.LineBasicMaterial({ color: 0xef4444 }))
  );

  const targetSphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.075, 16, 12),
    new THREE.MeshBasicMaterial({ color: 0xef4444 })
  );
  targetSphere.position.copy(targetVec);
  studioCloudVP.overlayGroup.add(targetSphere);

  const targetLbl = makeTextSprite(`Target (0, ${ty.toFixed(1)}, 0)m`, "rgba(127,29,29,0.92)", "#ef4444");
  targetLbl.scale.set(1.05, 0.25, 1);
  targetLbl.position.set(0, ty + 0.22, 0);
  studioCloudVP.overlayGroup.add(targetLbl);

  // Render all 4 camera rigs + frustums + optical sight rays
  for (let i = 0; i < 4; i++) {
    const cam = readCameraPoseFromDOM(i);
    const gizmo = buildCameraGizmo(cam, CAM_COLORS[i], CAM_COLOR_HEX[i], targetVec);
    studioCloudVP.overlayGroup.add(gizmo);
  }
}

function drawCoverImage(ctx, img, targetW, targetH) {
  const srcAspect = img.naturalWidth / Math.max(img.naturalHeight, 1);
  const dstAspect = targetW / targetH;
  let sx = 0, sy = 0, sw = img.naturalWidth, sh = img.naturalHeight;
  if (Math.abs(srcAspect - dstAspect) > 1e-3) {
    if (srcAspect > dstAspect) {
      sw = img.naturalHeight * dstAspect;
      sx = (img.naturalWidth - sw) * 0.5;
    } else {
      sh = img.naturalWidth / dstAspect;
      sy = (img.naturalHeight - sh) * 0.5;
    }
  }
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, targetW, targetH);
}

function drawStudioCanvas(camIdx) {
  const cam = studioCameras[camIdx];
  const canvas = document.getElementById(`studio-canvas-${camIdx}`);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (cam.img) {
    drawCoverImage(ctx, cam.img, canvas.width, canvas.height);
  } else {
    ctx.fillStyle = "#161920";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#7b8494";
    ctx.font = "18px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`Upload Cam ${camIdx} (${CAM_DIR_LABELS[camIdx]})`, canvas.width / 2, canvas.height / 2 - 10);
    ctx.font = "13px sans-serif";
    ctx.fillText("Click to place metric depth tracer", canvas.width / 2, canvas.height / 2 + 18);
  }

  cam.tracers.forEach((tr, ti) => {
    ctx.save();
    ctx.strokeStyle = ti === 0 ? "#00e5ff" : "#ffb300";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(tr.u, tr.v, 11, 0, Math.PI * 2);
    ctx.moveTo(tr.u - 16, tr.v); ctx.lineTo(tr.u + 16, tr.v);
    ctx.moveTo(tr.u, tr.v - 16); ctx.lineTo(tr.u, tr.v + 16);
    ctx.stroke();

    const tag = ti === 0 ? `T1: ${tr.distance_m.toFixed(2)}m` : `T2: ${tr.distance_m.toFixed(2)}m`;
    const bx = Math.min(tr.u + 12, canvas.width - 96);
    const by = Math.max(tr.v - 22, 6);
    ctx.fillStyle = "rgba(12,14,18,0.85)";
    ctx.fillRect(bx, by, 90, 21);
    ctx.fillStyle = ti === 0 ? "#e0faff" : "#ffe082";
    ctx.font = "bold 12px monospace";
    ctx.textAlign = "left";
    ctx.fillText(tag, bx + 5, by + 15);
    ctx.restore();
  });
}

function syncTracerUI(i) {
  const cam = studioCameras[i];
  const t1 = cam.tracers[0];
  document.getElementById(`studio-tracer-lbl-${i}`).textContent =
    `T1: (${Math.round(t1.u)}, ${Math.round(t1.v)})`;
  document.getElementById(`studio-dist-${i}`).value = t1.distance_m.toFixed(2);

  const row2 = document.getElementById(`studio-tracer2-row-${i}`);
  if (cam.tracers.length > 1) {
    const t2 = cam.tracers[1];
    row2.classList.add("visible");
    document.getElementById(`studio-tracer2-lbl-${i}`).textContent =
      `T2: (${Math.round(t2.u)}, ${Math.round(t2.v)})`;
    document.getElementById(`studio-dist2-${i}`).value = t2.distance_m.toFixed(2);
  } else {
    row2.classList.remove("visible");
  }
  drawStudioCanvas(i);
}

function aimCameraAtTarget(i) {
  const cam = readCameraPoseFromDOM(i);
  const ty = getStudioTargetY();
  const aim = computeLookAt([cam.x, cam.y, cam.z], [0, ty, 0]);
  cam.yaw_deg = Number(aim.yaw.toFixed(2));
  cam.pitch_deg = Number(aim.pitch.toFixed(2));
  document.getElementById(`pose-yaw-${i}`).value = cam.yaw_deg.toFixed(1);
  document.getElementById(`pose-pitch-${i}`).value = cam.pitch_deg.toFixed(1);
  document.getElementById(`pose-dist-${i}`).textContent = `Dist→Target: ${aim.dist.toFixed(2)} m`;
  renderStudioCameraRig3D();
}

function updateCamDistLabel(i) {
  const cam = readCameraPoseFromDOM(i);
  const aim = computeLookAt([cam.x, cam.y, cam.z], [0, getStudioTargetY(), 0]);
  document.getElementById(`pose-dist-${i}`).textContent = `Dist→Target: ${aim.dist.toFixed(2)} m`;
}

function buildStudioCards() {
  const container = document.getElementById("studio-cards");
  container.innerHTML = "";
  studioCameras.forEach((cam, i) => {
    const card = document.createElement("div");
    card.className = "studio-cam-card";
    card.style.borderTopColor = CAM_COLOR_HEX[i];
    card.innerHTML = `
      <div class="studio-cam-head">
        <span class="cam-title-wrap">
          <span class="cam-color-dot" style="background:${CAM_COLOR_HEX[i]}"></span>
          <span>Cam ${i} · ${CAM_DIR_LABELS[i]}</span>
        </span>
        <input id="studio-file-${i}" type="file" accept="image/*" style="width:155px;font-size:11px;" />
      </div>
      <div class="canvas-wrap">
        <canvas id="studio-canvas-${i}" class="studio-canvas" width="${FRAME_W}" height="${FRAME_H}"></canvas>
      </div>
      <div id="studio-aspect-warn-${i}" class="aspect-warn">Portrait photo cropped to 4:3 — landscape 4:3 gives exact FOV.</div>
      <div class="tracer-row">
        <span id="studio-tracer-lbl-${i}">T1: (320, 240)</span>
        <label>Dist (m): <input id="studio-dist-${i}" type="number" step="0.1" min="0.1" max="50" value="3.00" /></label>
      </div>
      <div id="studio-tracer2-row-${i}" class="tracer2-row">
        <span id="studio-tracer2-lbl-${i}">T2: (0, 0)</span>
        <label>Dist (m): <input id="studio-dist2-${i}" type="number" step="0.1" min="0.1" max="50" value="5.00" /></label>
        <button id="studio-clear-t2-${i}" class="btn-tiny" type="button" title="Remove 2nd tracer">×</button>
      </div>
      <div class="tracer-hint">Click = set T1 distance · Shift+Click = optional 2nd depth point</div>
      <img id="studio-depth-${i}" class="depth-preview" alt="Depth ${i}" />
      <details class="pose-details" open>
        <summary>
          <span>Camera Pose (meters / deg)</span>
          <span id="pose-dist-${i}">Dist→Target: 3.16 m</span>
        </summary>
        <div class="pose-grid">
          <label>X (m) <input id="pose-x-${i}" type="number" step="0.1" value="${cam.x}" /></label>
          <label>Y (m) <input id="pose-y-${i}" type="number" step="0.1" value="${cam.y}" /></label>
          <label>Z (m) <input id="pose-z-${i}" type="number" step="0.1" value="${cam.z}" /></label>
          <label>Yaw (°) <input id="pose-yaw-${i}" type="number" step="1" value="${cam.yaw_deg}" /></label>
          <label>Pitch (°) <input id="pose-pitch-${i}" type="number" step="0.5" value="${cam.pitch_deg}" /></label>
          <label>vFOV (°) <input id="pose-fov-${i}" type="number" step="0.5" value="${cam.fov}" /></label>
        </div>
        <div class="pose-actions">
          <button id="pose-aim-${i}" class="btn-tiny" type="button">Aim at Target</button>
          <label class="inline-toggle">
            <input id="pose-autoaim-${i}" type="checkbox" checked />
            <span>Auto-aim on move</span>
          </label>
        </div>
      </details>
    `;
    container.appendChild(card);

    const fileInput = document.getElementById(`studio-file-${i}`);
    fileInput.addEventListener("change", (ev) => {
      const f = ev.target.files[0];
      if (!f) return;
      loadImageFileIntoCamera(i, f);
    });

    const canvas = document.getElementById(`studio-canvas-${i}`);
    canvas.addEventListener("click", (ev) => {
      if (studioPresetLocked) return;
      const rect = canvas.getBoundingClientRect();
      const u = Math.round(((ev.clientX - rect.left) / rect.width) * canvas.width);
      const v = Math.round(((ev.clientY - rect.top) / rect.height) * canvas.height);
      if (ev.shiftKey) {
        const d2 = parseFloat(document.getElementById(`studio-dist2-${i}`).value) || 5.0;
        if (cam.tracers.length < 2) cam.tracers.push({ u, v, distance_m: d2 });
        else cam.tracers[1] = { u, v, distance_m: d2 };
      } else {
        const d1 = parseFloat(document.getElementById(`studio-dist-${i}`).value) || 3.0;
        cam.tracers[0] = { u, v, distance_m: d1 };
      }
      syncTracerUI(i);
    });

    document.getElementById(`studio-dist-${i}`).addEventListener("input", (ev) => {
      const d = parseFloat(ev.target.value);
      if (Number.isFinite(d) && d > 0) {
        cam.tracers[0].distance_m = d;
        drawStudioCanvas(i);
      }
    });

    document.getElementById(`studio-dist2-${i}`).addEventListener("input", (ev) => {
      const d = parseFloat(ev.target.value);
      if (Number.isFinite(d) && d > 0 && cam.tracers.length > 1) {
        cam.tracers[1].distance_m = d;
        drawStudioCanvas(i);
      }
    });

    document.getElementById(`studio-clear-t2-${i}`).addEventListener("click", () => {
      if (cam.tracers.length > 1) {
        cam.tracers = [cam.tracers[0]];
        syncTracerUI(i);
      }
    });

    // Live 3D camera rig update whenever user adjusts any pose field
    ["x", "y", "z"].forEach((axis) => {
      document.getElementById(`pose-${axis}-${i}`).addEventListener("input", () => {
        if (document.getElementById(`pose-autoaim-${i}`).checked) {
          aimCameraAtTarget(i);
        } else {
          updateCamDistLabel(i);
          renderStudioCameraRig3D();
        }
      });
    });

    ["yaw", "pitch", "fov"].forEach((field) => {
      document.getElementById(`pose-${field}-${i}`).addEventListener("input", () => {
        renderStudioCameraRig3D();
      });
    });

    document.getElementById(`pose-aim-${i}`).addEventListener("click", () => aimCameraAtTarget(i));

    drawStudioCanvas(i);
  });
}
buildStudioCards();

function loadImageFileIntoCamera(i, file) {
  const cam = studioCameras[i];
  cam.file = file;
  const img = new Image();
  img.onload = () => {
    cam.img = img;
    const warnEl = document.getElementById(`studio-aspect-warn-${i}`);
    if (img.naturalHeight > img.naturalWidth) warnEl.classList.add("visible");
    else warnEl.classList.remove("visible");
    drawStudioCanvas(i);
  };
  img.src = URL.createObjectURL(file);
}

function applyRingPresetToCards() {
  const radius = Math.max(0.5, parseFloat(document.getElementById("studio-radius").value) || 3.0);
  const height = Math.max(0.2, parseFloat(document.getElementById("studio-height").value) || 1.5);
  const ty = getStudioTargetY();
  const fov = Math.max(15, Math.min(135, parseFloat(document.getElementById("studio-fov").value) || defaultOptics.vfov));

  const ringPositions = [
    [0.0, height, radius],    // Cam 0: Front (+Z)
    [-radius, height, 0.0],   // Cam 1: Left (-X)
    [0.0, height, -radius],   // Cam 2: Back (-Z)
    [radius, height, 0.0],    // Cam 3: Right (+X)
  ];

  for (let i = 0; i < 4; i++) {
    const pos = ringPositions[i];
    const aim = computeLookAt(pos, [0, ty, 0]);
    document.getElementById(`pose-x-${i}`).value = pos[0].toFixed(2);
    document.getElementById(`pose-y-${i}`).value = pos[1].toFixed(2);
    document.getElementById(`pose-z-${i}`).value = pos[2].toFixed(2);
    document.getElementById(`pose-yaw-${i}`).value = aim.yaw.toFixed(1);
    document.getElementById(`pose-pitch-${i}`).value = aim.pitch.toFixed(1);
    document.getElementById(`pose-fov-${i}`).value = fov.toFixed(2);
    studioCameras[i].roll_deg = 0;
    document.getElementById(`pose-dist-${i}`).textContent = `Dist→Target: ${aim.dist.toFixed(2)} m`;
  }

  updateMetricsBar();
  renderStudioCameraRig3D();
}

// Toolbar live reactivity
document.getElementById("studio-lens").addEventListener("change", (ev) => {
  const key = ev.target.value;
  if (MOBILE_LENS_FOCAL[key]) {
    const opt = computeMobileOptics({ focalEquiv: MOBILE_LENS_FOCAL[key] });
    document.getElementById("studio-fov").value = opt.vfov.toFixed(2);
    applyRingPresetToCards();
  }
});

document.getElementById("studio-fov").addEventListener("input", () => {
  document.getElementById("studio-lens").value = "custom";
  applyRingPresetToCards();
});

["studio-radius", "studio-height", "studio-target-y"].forEach((id) => {
  document.getElementById(id).addEventListener("input", applyRingPresetToCards);
});

document.getElementById("studio-apply-preset").addEventListener("click", () => {
  if (studioPresetLocked) return;
  document.getElementById("studio-radius").value = "3.0";
  document.getElementById("studio-height").value = "1.5";
  document.getElementById("studio-target-y").value = "0.5";
  document.getElementById("studio-lens").value = "mobile_1x_standard";
  document.getElementById("studio-fov").value = defaultOptics.vfov.toFixed(2);
  document.getElementById("studio-max-depth").value = "10.0";
  applyRingPresetToCards();
});
document.getElementById("studio-show-cameras").addEventListener("change", renderStudioCameraRig3D);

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

  // Sync refined auto-aligned camera poses into the 3D rig overlay
  if (Array.isArray(res.camera_poses)) {
    res.camera_poses.forEach((p) => {
      const cid = p.camera_id;
      if (cid >= 0 && cid < 4 && Array.isArray(p.position)) {
        studioCameras[cid].x = p.position[0];
        studioCameras[cid].y = p.position[1];
        studioCameras[cid].z = p.position[2];
        studioCameras[cid].yaw_deg = p.yaw_deg;
        studioCameras[cid].pitch_deg = p.pitch_deg;
        studioCameras[cid].roll_deg = p.roll_deg || 0;
        document.getElementById(`pose-x-${cid}`).value = p.position[0].toFixed(2);
        document.getElementById(`pose-y-${cid}`).value = p.position[1].toFixed(2);
        document.getElementById(`pose-z-${cid}`).value = p.position[2].toFixed(2);
        document.getElementById(`pose-yaw-${cid}`).value = p.yaw_deg.toFixed(1);
        document.getElementById(`pose-pitch-${cid}`).value = p.pitch_deg.toFixed(1);
        updateCamDistLabel(cid);
      }
    });
  }
  renderStudioCameraRig3D();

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

function setStudioInputsLocked(locked) {
  studioPresetLocked = Boolean(locked);
  const toolbarIds = [
    "studio-radius",
    "studio-height",
    "studio-target-y",
    "studio-lens",
    "studio-fov",
    "studio-max-depth",
    "studio-apply-preset",
  ];
  toolbarIds.forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.disabled = studioPresetLocked;
  });

  for (let i = 0; i < 4; i++) {
    const perCamIds = [
      `studio-file-${i}`,
      `studio-dist-${i}`,
      `studio-dist2-${i}`,
      `studio-clear-t2-${i}`,
      `pose-x-${i}`,
      `pose-y-${i}`,
      `pose-z-${i}`,
      `pose-yaw-${i}`,
      `pose-pitch-${i}`,
      `pose-fov-${i}`,
      `pose-aim-${i}`,
      `pose-autoaim-${i}`,
    ];
    perCamIds.forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.disabled = studioPresetLocked;
    });
    const wrap = document.getElementById(`studio-canvas-${i}`)?.parentElement;
    if (wrap) wrap.classList.toggle("locked", studioPresetLocked);
  }
}

function populateSamplePresetsDropdown(info) {
  studioSamplePresets = (info && Array.isArray(info.presets)) ? info.presets : [];
  const sel = document.getElementById("studio-sample-preset");
  const prevVal = sel.value || "manual";
  sel.innerHTML = `<option value="manual">Manual (Custom Upload)</option>`;
  studioSamplePresets.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = p.name && p.name !== p.id ? `${p.id} — ${p.name}` : p.id;
    sel.appendChild(opt);
  });
  if ([...sel.options].some((o) => o.value === prevVal)) {
    sel.value = prevVal;
  }
}

async function applySamplePresetById(presetId) {
  if (presetId === "manual") {
    setStudioInputsLocked(false);
    showStudioStatus("Manual mode active — upload 4 images or adjust rig parameters freely.");
    return;
  }

  const entry = studioSamplePresets.find((p) => p.id === presetId);
  if (!entry) {
    setStudioInputsLocked(false);
    showStudioStatus(`Preset '${presetId}' not found.`, true);
    return;
  }

  try {
    const p = entry.preset || {};
    document.getElementById("studio-radius").value = typeof p.radius_m === "number" ? p.radius_m : 3.0;
    document.getElementById("studio-height").value = typeof p.height_m === "number" ? p.height_m : 1.5;
    document.getElementById("studio-target-y").value = typeof p.target_y === "number" ? p.target_y : 0.5;
    document.getElementById("studio-max-depth").value = typeof p.max_depth_m === "number" ? p.max_depth_m : 10.0;
    if (p.mobile_profile && MOBILE_LENS_FOCAL[p.mobile_profile]) {
      document.getElementById("studio-lens").value = p.mobile_profile;
      const opt = computeMobileOptics({ focalEquiv: MOBILE_LENS_FOCAL[p.mobile_profile] });
      document.getElementById("studio-fov").value = opt.vfov.toFixed(2);
    }
    applyRingPresetToCards();

    showStudioStatus(`Loading preset "${entry.name}"...`);
    const cacheBust = Date.now();
    await Promise.all(
      entry.cameras.map(async (item) => {
        const resp = await fetch(`${item.url}?t=${cacheBust}`, { cache: "no-store" });
        if (!resp.ok) throw new Error(`Failed to fetch ${item.filename}`);
        const blob = await resp.blob();
        const file = new File([blob], item.filename, { type: blob.type || "image/jpeg" });
        loadImageFileIntoCamera(item.camera_id, file);
        const cid = item.camera_id;
        let poseOverridden = false;
        if (typeof item.x === "number") { document.getElementById(`pose-x-${cid}`).value = item.x.toFixed(2); poseOverridden = true; }
        if (typeof item.y === "number") { document.getElementById(`pose-y-${cid}`).value = item.y.toFixed(2); poseOverridden = true; }
        if (typeof item.z === "number") { document.getElementById(`pose-z-${cid}`).value = item.z.toFixed(2); poseOverridden = true; }
        if (typeof item.yaw_deg === "number") { document.getElementById(`pose-yaw-${cid}`).value = item.yaw_deg.toFixed(1); poseOverridden = true; }
        if (typeof item.pitch_deg === "number") { document.getElementById(`pose-pitch-${cid}`).value = item.pitch_deg.toFixed(1); poseOverridden = true; }
        if (typeof item.fov === "number") { document.getElementById(`pose-fov-${cid}`).value = item.fov.toFixed(2); poseOverridden = true; }
        if (poseOverridden) updateCamDistLabel(cid);
        if (Array.isArray(item.tracers) && item.tracers.length > 0) {
          studioCameras[cid].tracers = item.tracers.map((t) => ({
            u: Number(t.u ?? 320),
            v: Number(t.v ?? 240),
            distance_m: Number(t.distance_m ?? 3.0),
          }));
          syncTracerUI(cid);
        }
      })
    );
    renderStudioCameraRig3D();
    setStudioInputsLocked(true);
    showStudioStatus(`Preset "${entry.name}" loaded (parameters locked). Click Generate Depth & Reconstruct 3D.`);
  } catch (err) {
    setStudioInputsLocked(false);
    showStudioStatus(err.message || "Failed to load preset.", true);
  }
}

document.getElementById("studio-sample-preset").addEventListener("change", (ev) => {
  applySamplePresetById(ev.target.value);
});

document.getElementById("studio-reconstruct").addEventListener("click", async () => {
  const missing = studioCameras.filter((c) => !c.file).map((c) => c.camera_id);
  if (missing.length > 0) {
    showStudioStatus(`Please upload all 4 camera images first (missing: Cam ${missing.join(", Cam ")}).`, true);
    return;
  }
  const btn = document.getElementById("studio-reconstruct");
  btn.disabled = true;
  showStudioStatus("Running MiDaS depth estimation, metric tracer calibration, and 3D reconstruction...");

  try {
    const fd = new FormData();
    const camPayload = studioCameras.map((cam, i) => {
      readCameraPoseFromDOM(i);
      fd.append("images", cam.file);
      return {
        camera_id: i,
        x: cam.x,
        y: cam.y,
        z: cam.z,
        yaw_deg: cam.yaw_deg,
        pitch_deg: cam.pitch_deg,
        fov: cam.fov,
        tracers: cam.tracers,
      };
    });
    const maxDepth = parseFloat(document.getElementById("studio-max-depth").value) || 10.0;
    const autoAlign = document.getElementById("studio-auto-align").checked;
    fd.append("cameras", JSON.stringify(camPayload));
    fd.append("temperature", String(currentTemp));
    fd.append("max_depth", String(maxDepth));
    fd.append("auto_align", autoAlign ? "true" : "false");

    const resp = await fetch("/api/reconstruct-images", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Reconstruction failed");
    studioHasCache = true;
    applyStudioResult(data);
    showStudioStatus(`Reconstructed in (${data.timings?.total_ms || 0} ms).`);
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

// Initialize default rig + 3D camera frustums immediately
applyRingPresetToCards();

// Initial status fetch
fetch("/api/status")
  .then((r) => r.json())
  .then((st) => {
    setTempUI(st.complexity_temperature ?? 50);
    document.getElementById("midas-badge").textContent = `Depth: ${st.midas_backend}`;
    populateSamplePresetsDropdown(st.samples);
    if (st.default_rig) {
      document.getElementById("studio-radius").value = st.default_rig.radius_m ?? 3.0;
      document.getElementById("studio-height").value = st.default_rig.height_m ?? 1.5;
      document.getElementById("studio-target-y").value = (st.default_rig.target || [0, 0.5, 0])[1];
      document.getElementById("studio-max-depth").value = st.default_rig.max_depth_m ?? 10.0;
      applyRingPresetToCards();
    }
  })
  .catch(() => {});

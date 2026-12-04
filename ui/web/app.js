/* ═══════════════════════════════════════════════════════════════════
   Visual-Inertial ArUco SLAM - Web Application Logic
   Three.js 3D Trajectory Renderer, WebSocket Telemetry, & Benchmark Modal
   ═══════════════════════════════════════════════════════════════════ */

let scene, camera, renderer, controls;
let slamLine, gtLine, baselineLine;
let cameraFrustum;
let markerMeshes = {};
let ws = null;
let totalScenarioFrames = 0;

// Trajectory Point Buffers
const slamPoints = [];
const gtPoints = [];
const baselinePoints = [];

// DOM Element References
const canvasEl = document.getElementById('canvas3d');
const cameraFeedImg = document.getElementById('cameraFeedImg');
const scenarioSelect = document.getElementById('scenarioSelect');
const btnPlay = document.getElementById('btnPlay');
const btnPause = document.getElementById('btnPause');
const btnStep = document.getElementById('btnStep');
const btnReset = document.getElementById('btnReset');
const btnBenchmark = document.getElementById('btnBenchmark');
const btnSaveMap = document.getElementById('btnSaveMap');
const btnLoadMap = document.getElementById('btnLoadMap');

const valSlamError = document.getElementById('valSlamError');
const valBaselineError = document.getElementById('valBaselineError');
const valVisibleMarkers = document.getElementById('valVisibleMarkers');
const valMappedLandmarks = document.getElementById('valMappedLandmarks');
const valPosX = document.getElementById('valPosX');
const valPosY = document.getElementById('valPosY');
const valPosZ = document.getElementById('valPosZ');
const valLoopClosures = document.getElementById('valLoopClosures');
const valFps = document.getElementById('valFps');
const valLatency = document.getElementById('valLatency');
const liveStatusText = document.getElementById('liveStatusText');
const frameCounterBadge = document.getElementById('frameCounterBadge');

const benchmarkModal = document.getElementById('benchmarkModal');
const btnCloseModal = document.getElementById('btnCloseModal');
const benchmarkTableBody = document.getElementById('benchmarkTableBody');
const modalLoading = document.getElementById('modalLoading');
const benchmarkResults = document.getElementById('benchmarkResults');

// Initialize 3D Scene
function initThree() {
  const width = canvasEl.parentElement.clientWidth;
  const height = canvasEl.parentElement.clientHeight;

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x080b12);

  camera = new THREE.PerspectiveCamera(50, width / height, 0.1, 100);
  camera.position.set(3.0, -4.5, 5.0);
  camera.up.set(0, 0, 1); // Z is UP in SLAM world frame

  renderer = new THREE.WebGLRenderer({ canvas: canvasEl, antialias: true });
  renderer.setSize(width, height);
  renderer.setPixelRatio(window.devicePixelRatio);

  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.target.set(3.0, 3.0, 1.2);
  controls.enableDamping = true;
  controls.dampingFactor = 0.05;

  // Lights
  const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
  scene.add(ambientLight);
  const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
  dirLight.position.set(5, 5, 10);
  scene.add(dirLight);

  // Room Wireframe & Grid Floor (6m x 6m x 2.8m)
  createRoomEnvironment(6.0, 6.0, 2.8);

  // Trajectory Lines
  const slamMat = new THREE.LineBasicMaterial({ color: 0x00e5ff, linewidth: 3 });
  const gtMat = new THREE.LineBasicMaterial({ color: 0x00e676, linewidth: 2 });
  const baselineMat = new THREE.LineDashedMaterial({ color: 0xff3366, linewidth: 2, dashSize: 0.1, gapSize: 0.05 });

  slamLine = new THREE.Line(new THREE.BufferGeometry(), slamMat);
  gtLine = new THREE.Line(new THREE.BufferGeometry(), gtMat);
  baselineLine = new THREE.Line(new THREE.BufferGeometry(), baselineMat);

  scene.add(slamLine);
  scene.add(gtLine);
  scene.add(baselineLine);

  // Camera Frustum Mesh
  cameraFrustum = createCameraFrustum();
  scene.add(cameraFrustum);

  // Resize handler
  window.addEventListener('resize', onWindowResize);

  // Render loop
  animate();
}

function createRoomEnvironment(length, width, height) {
  // Floor Grid
  const gridHelper = new THREE.GridHelper(Math.max(length, width), 12, 0x00e5ff, 0x1a2638);
  gridHelper.position.set(length / 2, width / 2, 0);
  gridHelper.rotation.x = Math.PI / 2;
  scene.add(gridHelper);

  // Room Bounding Box Outline
  const boxGeom = new THREE.BoxGeometry(length, width, height);
  const edges = new THREE.EdgesGeometry(boxGeom);
  const line = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: 0x24324a }));
  line.position.set(length / 2, width / 2, height / 2);
  scene.add(line);
}

function createCameraFrustum() {
  const group = new THREE.Group();
  
  // Pyramid wireframe for camera
  const geom = new THREE.ConeGeometry(0.18, 0.35, 4);
  geom.rotateX(Math.PI / 2);
  const mat = new THREE.MeshStandardMaterial({
    color: 0x00e5ff,
    wireframe: true,
    emissive: 0x0077aa,
    emissiveIntensity: 0.4
  });
  const mesh = new THREE.Mesh(geom, mat);
  group.add(mesh);

  // Coordinate axes indicator (X: Red, Y: Green, Z: Blue)
  const axes = new THREE.AxesHelper(0.3);
  group.add(axes);

  group.position.set(1.5, 1.5, 1.2);
  return group;
}

function updateRoomMarkers(markersDict) {
  // Remove existing
  Object.values(markerMeshes).forEach(mesh => scene.remove(mesh));
  markerMeshes = {};

  for (const [idStr, pos] of Object.entries(markersDict)) {
    const id = parseInt(idStr);
    const group = new THREE.Group();

    // Marker base square
    const geom = new THREE.PlaneGeometry(0.25, 0.25);
    const mat = new THREE.MeshStandardMaterial({
      color: 0xffab00,
      side: THREE.DoubleSide,
      emissive: 0xff8800,
      emissiveIntensity: 0.3
    });
    const plane = new THREE.Mesh(geom, mat);
    group.add(plane);

    // Text Sprite Label
    const sprite = makeTextSprite(`ID ${id}`);
    sprite.position.set(0, 0, 0.18);
    group.add(sprite);

    group.position.set(pos[0], pos[1], pos[2]);
    scene.add(group);
    markerMeshes[id] = group;
  }
}

function makeTextSprite(message) {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#ffffff';
  ctx.font = 'Bold 28px Inter, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(message, 64, 42);

  const texture = new THREE.CanvasTexture(canvas);
  const spriteMat = new THREE.SpriteMaterial({ map: texture });
  const sprite = new THREE.Sprite(spriteMat);
  sprite.scale.set(0.4, 0.2, 1.0);
  return sprite;
}

function updateTrajectory(geometry, points) {
  if (points.length < 2) return;
  const positions = new Float32Array(points.length * 3);
  for (let i = 0; i < points.length; i++) {
    positions[i * 3] = points[i][0];
    positions[i * 3 + 1] = points[i][1];
    positions[i * 3 + 2] = points[i][2];
  }
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setDrawRange(0, points.length);
  geometry.computeBoundingSphere();
}

function onWindowResize() {
  const width = canvasEl.parentElement.clientWidth;
  const height = canvasEl.parentElement.clientHeight;
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height);
}

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}

// WebSocket Telemetry Connection
function connectWebSocket() {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const url = `${protocol}//${window.location.host}/ws/telemetry`;
  ws = new WebSocket(url);

  ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.finished) {
      liveStatusText.textContent = "Finished Run";
      return;
    }
    if (data.type === 'init' || data.type === 'state_update') {
      if (data.total_frames !== undefined) {
        totalScenarioFrames = data.total_frames;
        frameCounterBadge.textContent = `${data.frame_idx || 0} / ${data.total_frames}`;
      }
      return;
    }
    handleTelemetryPacket(data);
  };

  ws.onclose = () => {
    setTimeout(connectWebSocket, 1500);
  };
}

function handleTelemetryPacket(pkt) {
  // Update Trajectory Arrays
  if (pkt.est_pos) {
    slamPoints.push(pkt.est_pos);
    updateTrajectory(slamLine.geometry, slamPoints);

    // Update Frustum
    cameraFrustum.position.set(pkt.est_pos[0], pkt.est_pos[1], pkt.est_pos[2]);
    if (pkt.est_quat) {
      cameraFrustum.quaternion.set(pkt.est_quat[0], pkt.est_quat[1], pkt.est_quat[2], pkt.est_quat[3]);
    }
  }

  if (pkt.gt_pos) {
    gtPoints.push(pkt.gt_pos);
    updateTrajectory(gtLine.geometry, gtPoints);
  }

  if (pkt.baseline_pos) {
    baselinePoints.push(pkt.baseline_pos);
    updateTrajectory(baselineLine.geometry, baselinePoints);
  }

  // Update Telemetry Cards
  if (pkt.metrics) {
    valSlamError.textContent = `${pkt.metrics.current_error_m.toFixed(3)} m`;
    valBaselineError.textContent = `${pkt.metrics.baseline_error_m.toFixed(3)} m`;
    valVisibleMarkers.textContent = pkt.metrics.visible_markers;
    valMappedLandmarks.textContent = pkt.metrics.mapped_landmarks;
    valLoopClosures.textContent = pkt.metrics.loop_closures;
    valFps.textContent = `${pkt.metrics.fps.toFixed(1)} FPS`;
    valLatency.textContent = `${pkt.metrics.latency_ms.toFixed(1)} ms`;
  }

  if (pkt.est_pos) {
    valPosX.textContent = `${pkt.est_pos[0].toFixed(2)} m`;
    valPosY.textContent = `${pkt.est_pos[1].toFixed(2)} m`;
    valPosZ.textContent = `${pkt.est_pos[2].toFixed(2)} m`;
  }

  if (pkt.status) {
    liveStatusText.textContent = pkt.status;
  }

  if (pkt.frame_idx !== undefined && pkt.total_frames !== undefined) {
    frameCounterBadge.textContent = `${pkt.frame_idx} / ${pkt.total_frames}`;
  } else if (pkt.frame_idx !== undefined) {
    frameCounterBadge.textContent = `Frame ${pkt.frame_idx}`;
  }

  // Update Camera View Inset
  if (pkt.preview_b64) {
    cameraFeedImg.src = `data:image/jpeg;base64,${pkt.preview_b64}`;
  }
}

// Initial System Status Fetch
async function fetchStatus() {
  const res = await fetch('/api/status');
  const data = await res.json();
  if (data.room_markers) {
    updateRoomMarkers(data.room_markers);
  }
}

// Dynamically load available recordings and scenarios
async function loadScenariosList() {
  try {
    const res = await fetch('/api/scenarios');
    const data = await res.json();
    if (!data) return;

    scenarioSelect.innerHTML = '';

    if (data.recordings && data.recordings.length > 0) {
      const groupRec = document.createElement('optgroup');
      groupRec.label = '📱 Recorded Phone Datasets (OnePlus 12R)';
      data.recordings.forEach(rec => {
        const opt = document.createElement('option');
        opt.value = rec.id;
        opt.textContent = rec.name;
        if (rec.id === data.current) opt.selected = true;
        groupRec.appendChild(opt);
      });
      scenarioSelect.appendChild(groupRec);
    }

    if (data.synthetic && data.synthetic.length > 0) {
      const groupSyn = document.createElement('optgroup');
      groupSyn.label = '🧪 Synthetic Simulation Scenarios';
      data.synthetic.forEach(syn => {
        const opt = document.createElement('option');
        opt.value = syn.id;
        opt.textContent = syn.name;
        if (syn.id === data.current) opt.selected = true;
        groupSyn.appendChild(opt);
      });
      scenarioSelect.appendChild(groupSyn);
    }
  } catch (err) {
    console.warn('Could not load scenario list dynamically:', err);
  }
}

// UI Event Handlers
btnPlay.addEventListener('click', async () => {
  liveStatusText.textContent = "Tracking";
  await fetch('/api/control/start', { method: 'POST' });
});

btnPause.addEventListener('click', async () => {
  await fetch('/api/control/pause', { method: 'POST' });
});

btnStep.addEventListener('click', async () => {
  const res = await fetch('/api/control/step', { method: 'POST' });
  const data = await res.json();
  if (data && data.telemetry) {
    handleTelemetryPacket(data.telemetry);
  }
});

btnReset.addEventListener('click', async () => {
  await fetch('/api/control/reset', { method: 'POST' });
  slamPoints.length = 0;
  gtPoints.length = 0;
  baselinePoints.length = 0;
  slamLine.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(), 3));
  gtLine.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(), 3));
  baselineLine.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(), 3));
  frameCounterBadge.textContent = `0 / ${totalScenarioFrames || 0}`;
});

scenarioSelect.addEventListener('change', async (e) => {
  const chosen = e.target.value;
  const res = await fetch(`/api/scenario/${chosen}`, { method: 'POST' });
  const data = await res.json();
  if (data && data.total_frames !== undefined) {
    totalScenarioFrames = data.total_frames;
  }
  btnReset.click();
});

btnSaveMap.addEventListener('click', async () => {
  const res = await fetch('/api/save_map', { method: 'POST' });
  const data = await res.json();
  alert(data.message);
});

btnLoadMap.addEventListener('click', async () => {
  const res = await fetch('/api/load_map', { method: 'POST' });
  const data = await res.json();
  alert(data.message);
});

// Benchmark Modal
btnBenchmark.addEventListener('click', async () => {
  benchmarkModal.style.display = 'flex';
  modalLoading.style.display = 'block';
  benchmarkResults.style.display = 'none';

  const res = await fetch('/api/benchmark', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ scenario_name: scenarioSelect.value })
  });

  const data = await res.json();
  modalLoading.style.display = 'none';
  benchmarkResults.style.display = 'block';

  renderBenchmarkTable(data);
});

btnCloseModal.addEventListener('click', () => {
  benchmarkModal.style.display = 'none';
});

function renderBenchmarkTable(data) {
  const s = data.proposed_slam;
  const b = data.baseline_vio;

  const rows = [
    { name: "Translational Error (ATE RMSE)", slam: `${s.ate_rmse_m.toFixed(4)} m`, base: `${b.ate_rmse_m.toFixed(4)} m`, red: `${data.improvement_pct.ate_rmse}%`, highlight: true },
    { name: "Mean Position Error", slam: `${s.ate_mean_m.toFixed(4)} m`, base: `${b.ate_mean_m.toFixed(4)} m`, red: "-" },
    { name: "Max Position Error", slam: `${s.ate_max_m.toFixed(4)} m`, base: `${b.ate_max_m.toFixed(4)} m`, red: "-" },
    { name: "Endpoint Drift", slam: `${s.endpoint_drift_m.toFixed(4)} m`, base: `${b.endpoint_drift_m.toFixed(4)} m`, red: `${data.improvement_pct.endpoint_drift}%`, highlight: true },
    { name: "Drift per Metre Travelled", slam: `${s.drift_per_meter_pct.toFixed(2)}%`, base: `${b.drift_per_meter_pct.toFixed(2)}%`, red: "-" },
    { name: "Mean Heading Error", slam: `${s.mean_heading_error_deg.toFixed(2)}°`, base: `${b.mean_heading_error_deg.toFixed(2)}°`, red: "-" },
    { name: "Marker Position Error (Mean)", slam: `${s.mean_marker_position_error_m.toFixed(4)} m`, base: "N/A (No Markers)", red: "-" },
    { name: "Processing Rate", slam: `${s.processing_fps.toFixed(1)} FPS`, base: `${b.processing_fps.toFixed(1)} FPS`, red: "-" },
  ];

  benchmarkTableBody.innerHTML = rows.map(r => `
    <tr class="${r.highlight ? 'highlight-row' : ''}">
      <td><strong>${r.name}</strong></td>
      <td style="color: var(--cyan-primary); font-family: var(--font-mono); font-weight: 600;">${r.slam}</td>
      <td style="color: var(--red-accent); font-family: var(--font-mono);">${r.base}</td>
      <td style="color: var(--green-accent); font-family: var(--font-mono); font-weight: 700;">${r.red}</td>
    </tr>
  `).join('');
}

// Bootstrap
window.addEventListener('DOMContentLoaded', () => {
  initThree();
  fetchStatus();
  loadScenariosList();
  connectWebSocket();
});

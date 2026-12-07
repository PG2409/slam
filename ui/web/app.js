/* ═══════════════════════════════════════════════════════════════════
   Visual-Inertial ArUco SLAM - Rich 3D Spatial Web Application Logic
   6-DOF Tube Trajectory, Elevation Colormap, MATLAB stem3 Drop Stems,
   Vertical Height Scale Ruler, Standing ArUco Anchors, & Phone Twin
   ═══════════════════════════════════════════════════════════════════ */

let scene, camera, renderer, controls;
let roomGroup, trajectoryGroup, markersGroup, phoneGroup, laserRaysGroup;
let gtLine, baselineLine;
let phoneMesh, cameraFrustum, floorReticle, phoneDropLine;
let ws = null;
let totalScenarioFrames = 0;
let followPhone = false;
let activeRoomMarkers = {};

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

const btn3DPerspective = document.getElementById('btn3DPerspective');
const btn3DTop = document.getElementById('btn3DTop');
const btn3DSide = document.getElementById('btn3DSide');
const btn3DFollow = document.getElementById('btn3DFollow');

const hudPos3d = document.getElementById('hudPos3d');
const hudTrackingMode = document.getElementById('hudTrackingMode');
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

// Convert SLAM World (X Right, Y Forward, Z Up) -> Three.js (X Right, Y Up, Z Backward)
function slamToThree(x, y, z = 1.2) {
  const pz = (z !== undefined && !isNaN(z)) ? z : 1.2;
  return new THREE.Vector3(x, pz, -y);
}

// Initialize Rich 3D Scene
function initThree() {
  const width = canvasEl.parentElement.clientWidth;
  const height = canvasEl.parentElement.clientHeight;

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x060913);
  scene.fog = new THREE.FogExp2(0x060913, 0.022);

  camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 200);
  camera.position.set(8.0, 5.2, 3.0);

  renderer = new THREE.WebGLRenderer({ canvas: canvasEl, antialias: true, powerPreference: 'high-performance' });
  renderer.setSize(width, height);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;

  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.target.set(3.0, 1.1, -3.0);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;

  // Lighting
  scene.add(new THREE.AmbientLight(0xffffff, 0.72));
  const dirLight1 = new THREE.DirectionalLight(0x00f2fe, 1.2);
  dirLight1.position.set(12, 18, 12);
  scene.add(dirLight1);
  const dirLight2 = new THREE.DirectionalLight(0x6366f1, 0.8);
  dirLight2.position.set(-12, -6, -12);
  scene.add(dirLight2);

  // Groups
  roomGroup = new THREE.Group();
  trajectoryGroup = new THREE.Group();
  markersGroup = new THREE.Group();
  phoneGroup = new THREE.Group();
  laserRaysGroup = new THREE.Group();

  scene.add(roomGroup);
  scene.add(trajectoryGroup);
  scene.add(markersGroup);
  scene.add(phoneGroup);
  scene.add(laserRaysGroup);

  buildRoomEnvironment();
  buildPhoneAndFrustum();

  // Reference comparison lines (Ground Truth green, Baseline crimson dashed)
  gtLine = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0x00e676, linewidth: 2, transparent: true, opacity: 0.75 })
  );
  baselineLine = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineDashedMaterial({ color: 0xf43f5e, dashSize: 0.14, gapSize: 0.07, linewidth: 2 })
  );
  scene.add(gtLine);
  scene.add(baselineLine);

  window.addEventListener('resize', onWindowResize);
  animate();
}

function buildRoomEnvironment() {
  roomGroup.clear();

  // 1. Metric Floor Grid (20m x 20m)
  const grid = new THREE.GridHelper(20, 20, 0x00f2fe, 0x1e293b);
  grid.position.set(3.0, 0.0, -3.0);
  roomGroup.add(grid);

  // 2. Origin Coordinate Axes
  const axes = new THREE.AxesHelper(1.6);
  axes.position.set(0, 0.02, 0);
  roomGroup.add(axes);

  // 3. Room Boundary Cage (6m x 2.8m x 6m)
  const roomGeo = new THREE.BoxGeometry(6.0, 2.8, 6.0);
  const roomEdges = new THREE.EdgesGeometry(roomGeo);
  const roomBox = new THREE.LineSegments(
    roomEdges,
    new THREE.LineBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.45 })
  );
  roomBox.position.set(3.0, 1.4, -3.0);
  roomGroup.add(roomBox);

  // 4. Vertical 3D Metric Height Scale Ruler at (0, 0, 0)
  buildVerticalHeightRuler(0, 0);
}

function buildVerticalHeightRuler(x, z) {
  const rulerGroup = new THREE.Group();
  rulerGroup.position.set(x, 0, z);

  const poleMat = new THREE.MeshStandardMaterial({ color: 0x00f2fe, emissive: 0x00f2fe, emissiveIntensity: 0.45 });
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, 2.5, 12), poleMat);
  pole.position.y = 1.25;
  rulerGroup.add(pole);

  const ticks = [
    { y: 0.0, label: '0.0m (Floor)' },
    { y: 0.5, label: '0.5m' },
    { y: 1.0, label: '1.0m (Waist)' },
    { y: 1.5, label: '1.5m (Eye)' },
    { y: 2.0, label: '2.0m' }
  ];

  ticks.forEach(t => {
    const peg = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.15, 8), poleMat);
    peg.rotation.z = Math.PI / 2;
    peg.position.set(0.075, t.y, 0);
    rulerGroup.add(peg);

    const canvasText = document.createElement('canvas');
    canvasText.width = 180;
    canvasText.height = 48;
    const ctx = canvasText.getContext('2d');
    ctx.fillStyle = '#060913';
    ctx.fillRect(0, 0, 180, 48);
    ctx.strokeStyle = '#00f2fe';
    ctx.lineWidth = 3;
    ctx.strokeRect(0, 0, 180, 48);
    ctx.fillStyle = '#00f2fe';
    ctx.font = 'bold 21px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(t.label, 90, 24);

    const texture = new THREE.CanvasTexture(canvasText);
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, opacity: 0.88 }));
    sprite.position.set(0.38, t.y, 0);
    sprite.scale.set(0.62, 0.17, 1.0);
    rulerGroup.add(sprite);
  });

  roomGroup.add(rulerGroup);
}

function buildPhoneAndFrustum() {
  phoneGroup.clear();
  phoneMesh = new THREE.Group();
  phoneGroup.add(phoneMesh);

  // Mini Phone Body
  const pw = 0.22, ph = 0.45, pd = 0.025;
  const phoneBody = new THREE.Mesh(
    new THREE.BoxGeometry(pw, ph, pd),
    new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.9, roughness: 0.15 })
  );
  phoneMesh.add(phoneBody);

  const screen = new THREE.Mesh(
    new THREE.PlaneGeometry(pw * 0.92, ph * 0.94),
    new THREE.MeshBasicMaterial({ color: 0x070b14 })
  );
  screen.position.z = pd / 2 + 0.001;
  phoneMesh.add(screen);

  // Rear Camera Ring + Frustum Pyramid
  const camRing = new THREE.Mesh(
    new THREE.CylinderGeometry(0.065, 0.065, 0.012, 24),
    new THREE.MeshStandardMaterial({ color: 0x020617, metalness: 0.95 })
  );
  camRing.rotation.x = Math.PI / 2;
  camRing.position.set(-0.035, 0.11, -pd / 2 - 0.006);
  phoneMesh.add(camRing);

  const fDist = 1.4, fW = 1.1, fH = 0.8;
  const frustumGeo = new THREE.BufferGeometry();
  frustumGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
    -0.035, 0.11, -pd / 2,  -fW / 2, -fH / 2 + 0.11, -fDist,
    -0.035, 0.11, -pd / 2,   fW / 2, -fH / 2 + 0.11, -fDist,
    -0.035, 0.11, -pd / 2,   fW / 2,  fH / 2 + 0.11, -fDist,
    -0.035, 0.11, -pd / 2,  -fW / 2,  fH / 2 + 0.11, -fDist,
    -fW / 2, -fH / 2 + 0.11, -fDist,   fW / 2, -fH / 2 + 0.11, -fDist,
     fW / 2, -fH / 2 + 0.11, -fDist,   fW / 2,  fH / 2 + 0.11, -fDist,
     fW / 2,  fH / 2 + 0.11, -fDist,  -fW / 2,  fH / 2 + 0.11, -fDist,
    -fW / 2,  fH / 2 + 0.11, -fDist,  -fW / 2, -fH / 2 + 0.11, -fDist
  ]), 3));
  cameraFrustum = new THREE.LineSegments(
    frustumGeo,
    new THREE.LineBasicMaterial({ color: 0x00f2fe, transparent: true, opacity: 0.78 })
  );
  phoneMesh.add(cameraFrustum);

  // Floor Reticle & Drop Line
  floorReticle = new THREE.Mesh(
    new THREE.RingGeometry(0.12, 0.15, 24),
    new THREE.MeshBasicMaterial({ color: 0x00f2fe, side: THREE.DoubleSide, transparent: true, opacity: 0.7 })
  );
  floorReticle.rotation.x = -Math.PI / 2;
  floorReticle.position.y = 0.02;
  phoneGroup.add(floorReticle);

  const dropGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 1.2, 0),
    new THREE.Vector3(0, 0.02, 0)
  ]);
  phoneDropLine = new THREE.Line(
    dropGeo,
    new THREE.LineDashedMaterial({ color: 0x00f2fe, dashSize: 0.08, gapSize: 0.05 })
  );
  phoneDropLine.computeLineDistances();
  phoneGroup.add(phoneDropLine);

  const initPos = slamToThree(1.5, 1.5, 1.2);
  phoneMesh.position.copy(initPos);
}

// Standing ArUco Marker Anchor Boards (Pole + Base Ring + Golden Plate + M# (Z: ...m) Label)
function renderMarkerStands(markersList) {
  markersGroup.clear();
  for (const m of markersList) {
    const mz = (m.z !== undefined && !isNaN(m.z)) ? m.z : 1.4;
    const mPos = slamToThree(m.x, m.y, mz);

    const markerGroup = new THREE.Group();
    markerGroup.position.copy(mPos);

    const poleHeight = Math.max(0.1, mPos.y);
    const pole = new THREE.Mesh(
      new THREE.CylinderGeometry(0.015, 0.015, poleHeight, 12),
      new THREE.MeshStandardMaterial({ color: 0x4d7c0f, emissive: 0x365314, emissiveIntensity: 0.35 })
    );
    pole.position.set(0, -poleHeight / 2, 0);
    markerGroup.add(pole);

    const baseDisc = new THREE.Mesh(
      new THREE.RingGeometry(0.12, 0.18, 24),
      new THREE.MeshBasicMaterial({ color: 0xfacc15, side: THREE.DoubleSide, transparent: true, opacity: 0.78 })
    );
    baseDisc.rotation.x = -Math.PI / 2;
    baseDisc.position.set(0, -poleHeight + 0.01, 0);
    markerGroup.add(baseDisc);

    const size = 0.34;
    const plateGeo = new THREE.PlaneGeometry(size, size);
    markerGroup.add(new THREE.Mesh(plateGeo, new THREE.MeshBasicMaterial({ color: 0x090e1a, side: THREE.DoubleSide })));
    markerGroup.add(new THREE.LineSegments(
      new THREE.EdgesGeometry(plateGeo),
      new THREE.LineBasicMaterial({ color: 0xfacc15, linewidth: 2 })
    ));

    const center = new THREE.Mesh(
      new THREE.PlaneGeometry(size * 0.45, size * 0.45),
      new THREE.MeshBasicMaterial({ color: 0xfacc15, side: THREE.DoubleSide })
    );
    center.position.z = 0.005;
    markerGroup.add(center);

    const canvasText = document.createElement('canvas');
    canvasText.width = 230;
    canvasText.height = 64;
    const ctx = canvasText.getContext('2d');
    ctx.fillStyle = '#090e1a';
    ctx.fillRect(0, 0, 230, 64);
    ctx.strokeStyle = '#facc15';
    ctx.lineWidth = 4;
    ctx.strokeRect(0, 0, 230, 64);
    ctx.fillStyle = '#facc15';
    ctx.font = 'bold 25px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`M${m.id} (Z: ${mz.toFixed(2)}m)`, 115, 32);

    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(canvasText) }));
    sprite.position.set(0, size / 2 + 0.22, 0);
    sprite.scale.set(0.75, 0.21, 1.0);
    markerGroup.add(sprite);

    markersGroup.add(markerGroup);
  }
}

function updateRoomMarkers(markersDict) {
  activeRoomMarkers = markersDict || {};
  const list = Object.entries(activeRoomMarkers).map(([idStr, pos]) => ({
    id: parseInt(idStr),
    x: pos[0],
    y: pos[1],
    z: pos[2]
  }));
  renderMarkerStands(list);
}

// Glowing 3D Tube Trajectory + Ground Shadow + stem3 Drop Stems
function rebuildSlamTube() {
  trajectoryGroup.clear();
  if (slamPoints.length < 2) return;

  let minZ = Infinity, maxZ = -Infinity;
  const deduped = [];
  for (const p of slamPoints) {
    if (!p || p.some(v => !isFinite(v))) continue;
    const z = p[2] !== undefined ? p[2] : 1.2;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
    const v3 = slamToThree(p[0], p[1], z);
    if (!deduped.length || deduped[deduped.length - 1].distanceTo(v3) > 1e-3) {
      deduped.push(v3);
    }
  }
  if (deduped.length < 2) return;
  const zSpan = Math.max(0.15, maxZ - minZ);

  const points3 = deduped;
  const curve = new THREE.CatmullRomCurve3(points3);
  const sampleCount = Math.min(500, points3.length * 2);

  // 1. Primary Glowing Elevation-Colored 3D Tube
  const tubeGeo = new THREE.TubeGeometry(curve, sampleCount, 0.032, 8, false);
  const count = tubeGeo.attributes.position.count;
  const colors = new Float32Array(count * 3);
  const posAttr = tubeGeo.attributes.position;
  const cLow = new THREE.Color(0x2563eb);
  const cMid = new THREE.Color(0x00f2fe);
  const cHigh = new THREE.Color(0xf59e0b);

  for (let i = 0; i < count; i++) {
    const y = posAttr.getY(i);
    const normZ = Math.max(0, Math.min(1, (y - minZ) / zSpan));
    const vc = normZ < 0.5
      ? cLow.clone().lerp(cMid, normZ * 2.0)
      : cMid.clone().lerp(cHigh, (normZ - 0.5) * 2.0);
    colors[i * 3] = vc.r;
    colors[i * 3 + 1] = vc.g;
    colors[i * 3 + 2] = vc.b;
  }
  tubeGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  const tubeMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.25,
    metalness: 0.55,
    emissive: 0x00a8ff,
    emissiveIntensity: 0.4
  });
  trajectoryGroup.add(new THREE.Mesh(tubeGeo, tubeMat));

  // 2. Ground Projection Shadow Track (Y = 0.01)
  const shadowPoints = deduped.map(v => new THREE.Vector3(v.x, 0.01, v.z));
  const shadowCurve = new THREE.CatmullRomCurve3(shadowPoints);
  const shadowGeo = new THREE.TubeGeometry(shadowCurve, sampleCount, 0.014, 6, false);
  trajectoryGroup.add(new THREE.Mesh(
    shadowGeo,
    new THREE.MeshBasicMaterial({ color: 0x00f2fe, transparent: true, opacity: 0.32 })
  ));

  // 3. Vertical Drop Stems (MATLAB stem3 style) + Floor Dots
  const stepInterval = Math.max(1, Math.floor(points3.length / 32));
  const stemPoints = [];
  for (let i = 0; i < points3.length; i += stepInterval) {
    const p3 = points3[i];
    const floor3 = new THREE.Vector3(p3.x, 0.01, p3.z);
    stemPoints.push(p3, floor3);

    const dot = new THREE.Mesh(
      new THREE.CircleGeometry(0.042, 12),
      new THREE.MeshBasicMaterial({ color: 0x00f2fe, side: THREE.DoubleSide, transparent: true, opacity: 0.72 })
    );
    dot.rotation.x = -Math.PI / 2;
    dot.position.copy(floor3);
    trajectoryGroup.add(dot);
  }
  if (stemPoints.length > 0) {
    const stemGeo = new THREE.BufferGeometry().setFromPoints(stemPoints);
    const stems = new THREE.LineSegments(
      stemGeo,
      new THREE.LineDashedMaterial({ color: 0x38bdf8, dashSize: 0.06, gapSize: 0.04, transparent: true, opacity: 0.55 })
    );
    stems.computeLineDistances();
    trajectoryGroup.add(stems);
  }

  // 4. Start & End Spheres
  const startSphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.09, 16, 16),
    new THREE.MeshStandardMaterial({ color: 0x10b981, emissive: 0x10b981, emissiveIntensity: 0.6 })
  );
  startSphere.position.copy(points3[0]);
  trajectoryGroup.add(startSphere);
}

function updateLineTrajectory(lineObj, points) {
  if (points.length < 2) return;
  const positions = new Float32Array(points.length * 3);
  for (let i = 0; i < points.length; i++) {
    const v = slamToThree(points[i][0], points[i][1], points[i][2]);
    positions[i * 3] = v.x;
    positions[i * 3 + 1] = v.y;
    positions[i * 3 + 2] = v.z;
  }
  lineObj.geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  lineObj.geometry.setDrawRange(0, points.length);
  lineObj.geometry.computeBoundingSphere();
  if (lineObj.material.isLineDashedMaterial) {
    lineObj.computeLineDistances();
  }
}

function setViewPreset(preset) {
  const tgt = controls.target.clone();
  if (preset === 'perspective') {
    followPhone = false;
    camera.position.set(tgt.x + 5.0, tgt.y + 4.1, tgt.z + 6.0);
  } else if (preset === 'top') {
    followPhone = false;
    camera.position.set(tgt.x, tgt.y + 10.5, tgt.z + 0.01);
  } else if (preset === 'side') {
    followPhone = false;
    camera.position.set(tgt.x + 8.5, tgt.y + 0.6, tgt.z);
  } else if (preset === 'follow') {
    followPhone = !followPhone;
  }
  btn3DFollow.classList.toggle('active', followPhone);
  controls.update();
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
  ws = new WebSocket(`${protocol}//${window.location.host}/ws/telemetry`);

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
      if (data.type === 'init' && data.slam_history && data.slam_history.length > 0) {
        slamPoints.length = 0;
        data.slam_history.forEach(p => slamPoints.push(p));
        rebuildSlamTube();

        if (data.gt_history && data.gt_history.length > 0) {
          gtPoints.length = 0;
          data.gt_history.forEach(p => gtPoints.push(p));
          updateLineTrajectory(gtLine, gtPoints);
        }
        if (data.baseline_history && data.baseline_history.length > 0) {
          baselinePoints.length = 0;
          data.baseline_history.forEach(p => baselinePoints.push(p));
          updateLineTrajectory(baselineLine, baselinePoints);
        }
        if (data.landmarks && data.landmarks.length > 0 && Object.keys(activeRoomMarkers).length === 0) {
          renderMarkerStands(data.landmarks.map(l => ({ id: l.id, x: l.pos[0], y: l.pos[1], z: l.pos[2] })));
        }
        const lastP = slamPoints[slamPoints.length - 1];
        const p3 = slamToThree(lastP[0], lastP[1], lastP[2]);
        phoneMesh.position.copy(p3);
        floorReticle.position.set(p3.x, 0.02, p3.z);
        hudPos3d.textContent = `X: ${lastP[0].toFixed(2)}m, Y: ${lastP[1].toFixed(2)}m, Z: ${lastP[2].toFixed(2)}m`;
      }
      return;
    }
    handleTelemetryPacket(data);
  };

  ws.onclose = () => setTimeout(connectWebSocket, 1500);
}

function handleTelemetryPacket(pkt) {
  if (pkt.est_pos) {
    slamPoints.push(pkt.est_pos);
    rebuildSlamTube();

    const p3 = slamToThree(pkt.est_pos[0], pkt.est_pos[1], pkt.est_pos[2]);
    phoneMesh.position.copy(p3);
    if (pkt.est_quat) {
      const q = pkt.est_quat;
      phoneMesh.quaternion.set(q[0], q[2], -q[1], q[3]);
    }
    floorReticle.position.set(p3.x, 0.02, p3.z);
    phoneDropLine.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
      p3.x, p3.y, p3.z,
      p3.x, 0.02, p3.z
    ]), 3));
    phoneDropLine.computeLineDistances();

    // Update live laser rays to detected markers
    laserRaysGroup.clear();
    if (pkt.landmarks && pkt.landmarks.length) {
      const detIds = new Set((pkt.detected_markers || []).map(d => d.id));
      for (const lm of pkt.landmarks) {
        if (!detIds.size || detIds.has(lm.id)) {
          const m3 = slamToThree(lm.pos[0], lm.pos[1], lm.pos[2]);
          if (p3.distanceTo(m3) < 8.0) {
            const rayGeo = new THREE.BufferGeometry().setFromPoints([p3, m3]);
            laserRaysGroup.add(new THREE.Line(
              rayGeo,
              new THREE.LineBasicMaterial({ color: 0xfacc15, transparent: true, opacity: 0.78 })
            ));
          }
        }
      }
      // If no static room markers (e.g. real OnePlus dataset), render discovered landmarks dynamically
      if (Object.keys(activeRoomMarkers).length === 0) {
        renderMarkerStands(pkt.landmarks.map(l => ({ id: l.id, x: l.pos[0], y: l.pos[1], z: l.pos[2] })));
      }
    }

    if (followPhone) {
      controls.target.copy(p3);
    }

    hudPos3d.textContent = `X: ${pkt.est_pos[0].toFixed(2)}m, Y: ${pkt.est_pos[1].toFixed(2)}m, Z: ${pkt.est_pos[2].toFixed(2)}m`;
    valPosX.textContent = `${pkt.est_pos[0].toFixed(2)} m`;
    valPosY.textContent = `${pkt.est_pos[1].toFixed(2)} m`;
    valPosZ.textContent = `${pkt.est_pos[2].toFixed(2)} m`;
  }

  if (pkt.gt_pos) {
    gtPoints.push(pkt.gt_pos);
    updateLineTrajectory(gtLine, gtPoints);
  }

  if (pkt.baseline_pos) {
    baselinePoints.push(pkt.baseline_pos);
    updateLineTrajectory(baselineLine, baselinePoints);
  }

  if (pkt.metrics) {
    valSlamError.textContent = `${pkt.metrics.current_error_m.toFixed(3)} m`;
    valBaselineError.textContent = `${pkt.metrics.baseline_error_m.toFixed(3)} m`;
    valVisibleMarkers.textContent = pkt.metrics.visible_markers;
    valMappedLandmarks.textContent = pkt.metrics.mapped_landmarks;
    valLoopClosures.textContent = pkt.metrics.loop_closures;
    valFps.textContent = `${pkt.metrics.fps.toFixed(1)} FPS`;
    valLatency.textContent = `${pkt.metrics.latency_ms.toFixed(1)} ms`;
  }

  if (pkt.status) {
    liveStatusText.textContent = pkt.status;
    hudTrackingMode.textContent = pkt.status;
  }

  if (pkt.frame_idx !== undefined && pkt.total_frames !== undefined) {
    frameCounterBadge.textContent = `${pkt.frame_idx} / ${pkt.total_frames}`;
  } else if (pkt.frame_idx !== undefined) {
    frameCounterBadge.textContent = `Frame ${pkt.frame_idx}`;
  }

  if (pkt.preview_b64) {
    cameraFeedImg.src = `data:image/jpeg;base64,${pkt.preview_b64}`;
  }
}

async function fetchStatus() {
  const res = await fetch('/api/status');
  const data = await res.json();
  if (data.room_markers) {
    updateRoomMarkers(data.room_markers);
  }
}

async function loadScenariosList() {
  try {
    const res = await fetch('/api/scenarios');
    const data = await res.json();
    if (!data) return;
    scenarioSelect.innerHTML = '';

    if (data.recordings && data.recordings.length > 0) {
      const groupRec = document.createElement('optgroup');
      groupRec.label = '📱 Recorded Phone Datasets (OnePlus CPH2585)';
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

function clear3DTrajectories() {
  slamPoints.length = 0;
  gtPoints.length = 0;
  baselinePoints.length = 0;
  trajectoryGroup.clear();
  laserRaysGroup.clear();
  gtLine.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(), 3));
  baselineLine.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(), 3));
  frameCounterBadge.textContent = `0 / ${totalScenarioFrames || 0}`;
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
  if (data && data.telemetry) handleTelemetryPacket(data.telemetry);
});

btnReset.addEventListener('click', async () => {
  await fetch('/api/control/reset', { method: 'POST' });
  clear3DTrajectories();
});

scenarioSelect.addEventListener('change', async (e) => {
  const chosen = e.target.value;
  const res = await fetch(`/api/scenario/${chosen}`, { method: 'POST' });
  const data = await res.json();
  if (data && data.total_frames !== undefined) {
    totalScenarioFrames = data.total_frames;
  }
  clear3DTrajectories();
  // Real recordings don't have fixed ground-truth synthetic room markers until discovered live
  if (chosen.startsWith('2026') || chosen === 'synthetic') {
    updateRoomMarkers({});
    controls.target.set(0, 1.0, 0);
    camera.position.set(5.5, 4.2, 5.5);
  } else {
    await fetchStatus();
    controls.target.set(3.0, 1.1, -3.0);
    camera.position.set(8.0, 5.2, 3.0);
  }
  controls.update();
});

btn3DPerspective.addEventListener('click', () => setViewPreset('perspective'));
btn3DTop.addEventListener('click', () => setViewPreset('top'));
btn3DSide.addEventListener('click', () => setViewPreset('side'));
btn3DFollow.addEventListener('click', () => setViewPreset('follow'));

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

window.addEventListener('DOMContentLoaded', () => {
  initThree();
  fetchStatus();
  loadScenariosList();
  connectWebSocket();
});

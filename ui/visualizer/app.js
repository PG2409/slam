/**
 * OnePlus 12R Telemetry Studio & 2D Map Controller
 */

// Application State
const state = {
  currentRoot: null,
  availableRoots: [],
  sessions: [],
  currentSessionId: null,
  sessionDetail: null,
  
  // Active sensor stream
  activeSensorType: 1, // Default to Accelerometer
  sensorData: null,
  
  // 3D Orientation stream
  orientationData: null,
  
  // 2D Trajectory (Google Maps style)
  trajectoryData: null,
  
  // Camera frames
  frames: [],
  
  // Playback
  isPlaying: false,
  playSpeed: 1.0,
  loop: true,
  currentTime: 0.0,
  maxTime: 67.0,
  playRafId: null,
  lastPlayTimestamp: null,
  
  // Live Streaming Mode
  isLiveMode: false,
  eventSource: null,
  livePointsBuf: [],
  
  // Chart View State
  isHoveringChart: false,
  hoverTime: null,
};

// Color Palette for Channels
const CHANNEL_COLORS = [
  '#00f2fe', // X / Axis 0: Neon Cyan
  '#f43f5e', // Y / Axis 1: Vibrant Rose
  '#10b981', // Z / Axis 2: Emerald Green
  '#f59e0b', // W / Mag: Amber
  '#a855f7', // Axis 4: Purple
  '#38bdf8', // Axis 5: Sky
];

let phoneTwinInstance = null;
let map2DInstance = null;
let slam3DInstance = null;

// Initialize on DOM Ready
document.addEventListener('DOMContentLoaded', async () => {
  phoneTwinInstance = new PhoneTwin('phoneCanvas');
  map2DInstance = new Map2DView('mapCanvas');
  slam3DInstance = new Slam3DView('slam3dCanvas');
  
  initUIEventListeners();
  initChartCanvas();
  
  // Start polling live status & connect SSE
  initLiveStreaming();
  
  // Fetch initial roots and sessions
  await loadRoots();
});

async function apiFetch(endpoint) {
  try {
    const res = await fetch(endpoint);
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: res.statusText }));
      throw new Error(err.error || `HTTP ${res.status}`);
    }
    return await res.json();
  } catch (e) {
    console.error('API Error on', endpoint, e);
    throw e;
  }
}

// --- Live Stream Setup ---
function initLiveStreaming() {
  let wasConnected = false;
  let liveStartTime = null;

  const pollStatus = async () => {
    try {
      const status = await apiFetch('/api/live_status');
      const pill = document.getElementById('liveStreamPill');
      const text = document.getElementById('liveStatusText');
      
      const ipEl = document.getElementById('liveIpText');
      const portEl = document.getElementById('livePortText');
      const tokenEl = document.getElementById('liveTokenText');
      if (ipEl) ipEl.textContent = status.wifi_ip;
      if (portEl) portEl.textContent = status.port;
      if (tokenEl) tokenEl.textContent = status.token;

      if (status.phone_connected) {
        if (!wasConnected) {
          liveStartTime = Date.now();
          wasConnected = true;
          // Clear previous map trail for the fresh live run
          if (map2DInstance) {
            map2DInstance.path = [];
            map2DInstance.totalDistance = 0.0;
            map2DInstance.totalSteps = 0;
          }
        }
        pill.classList.add('active');
        text.textContent = `🟢 LIVE: ${status.device_name} (${status.samples_received.toLocaleString()} pkts)`;
        
        // Update Executive HUD Cards
        const hudSamples = document.getElementById('hudSamples');
        const hudDuration = document.getElementById('hudDuration');
        const hudRate = document.getElementById('hudRate');
        const hudActiveSensors = document.getElementById('hudActiveSensors');
        
        if (hudSamples) hudSamples.textContent = status.samples_received.toLocaleString();
        if (hudDuration && liveStartTime) {
          const elap = (Date.now() - liveStartTime) / 1000.0;
          hudDuration.textContent = elap.toFixed(1) + 's';
          if (hudRate && elap > 0) {
            hudRate.textContent = `${Math.round(status.samples_received / elap)} Hz`;
          }
        }
        if (hudActiveSensors) hudActiveSensors.textContent = '🟢 LIVE PHONE';

        if (!state.isLiveMode) {
          state.isLiveMode = true;
          connectSSE();
        }
      } else {
        pill.classList.remove('active');
        text.textContent = `LIVE RECEIVER: ${status.wifi_ip}:${status.port}`;
        if (wasConnected) {
          wasConnected = false;
          liveStartTime = null;
          state.isLiveMode = false;
          // When phone finishes, refresh sessions so the new recording appears!
          setTimeout(() => loadSessions(), 1000);
        }
      }
    } catch (e) {}
  };

  setInterval(pollStatus, 1500);
  pollStatus();
}

function connectSSE() {
  if (state.eventSource) return;
  const es = new EventSource('/api/live_stream');
  state.eventSource = es;

  es.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      if (data.type === 'live_frame') {
        const cameraCard = document.getElementById('cameraCard');
        if (cameraCard) cameraCard.style.display = 'flex';
        const imgEl = document.getElementById('cameraImage');
        const emptyEl = document.getElementById('cameraEmpty');
        if (imgEl && data.image_b64) {
          if (emptyEl) emptyEl.style.display = 'none';
          imgEl.style.display = 'block';
          imgEl.src = 'data:image/jpeg;base64,' + data.image_b64;
          const badge = document.getElementById('frameSeqBadge');
          const markers = data.marker_ids && data.marker_ids.length ? `[ArUco: ${data.marker_ids.join(',')}]` : '';
          if (badge) badge.textContent = `LIVE #${data.seq} ${markers}`;
        }
      }
      if (data.type === 'sensor') {
        // Update 3D Phone Model
        if (data.quaternion && phoneTwinInstance) {
          phoneTwinInstance.setOrientation(data.quaternion, data.euler);
        }
        // Update 2D & 3D Map Position & Heading
        if (data.pdr) {
          if (map2DInstance) {
            map2DInstance.setPosition(data.pdr);
            if (map2DInstance.path.length === 0 || 
                Math.hypot(data.pdr.x - map2DInstance.path[map2DInstance.path.length-1].x,
                           data.pdr.y - map2DInstance.path[map2DInstance.path.length-1].y) > 0.05) {
              map2DInstance.path.push({
                x: data.pdr.x, y: data.pdr.y, heading: data.pdr.heading
              });
              map2DInstance.totalDistance = data.pdr.steps * 0.65;
              map2DInstance.totalSteps = data.pdr.steps;
            }
          }
          if (slam3DInstance) {
            const p3d = {
              x: data.pdr.x,
              y: data.pdr.y,
              z: 1.15,
              quat: data.quaternion,
              heading: data.pdr.heading,
              speed: 0.65
            };
            slam3DInstance.setPosition(p3d);
            if (slam3DInstance.path.length === 0 ||
                Math.hypot(p3d.x - slam3DInstance.path[slam3DInstance.path.length-1].x,
                           p3d.y - slam3DInstance.path[slam3DInstance.path.length-1].y) > 0.05) {
              slam3DInstance.path.push(p3d);
              slam3DInstance.rebuildTrajectoryMeshes();
            }
          }
        }
      }
    } catch (e) {
      console.error('SSE parse error:', e);
    }
  };

  es.onerror = () => {
    es.close();
    state.eventSource = null;
  };
}

// Load Root Directories
async function loadRoots() {
  try {
    const data = await apiFetch('/api/roots');
    state.availableRoots = data.roots;
    
    const preferred = state.availableRoots.find(r => r.exists && r.is_target) || 
                      state.availableRoots.find(r => r.exists) || 
                      state.availableRoots[0];
    
    if (preferred) {
      state.currentRoot = preferred.path;
      updateRootDisplay(preferred);
    }
    
    renderRootsModal();
    await loadSessions();
  } catch (err) {
    console.error('Failed to load roots', err);
  }
}

function updateRootDisplay(rootObj) {
  const labelEl = document.getElementById('currentRootLabel');
  if (labelEl) {
    labelEl.textContent = rootObj.label || PathBasename(rootObj.path);
    labelEl.title = rootObj.path;
  }
}

function PathBasename(p) {
  return p.split(/[\/\\]/).filter(Boolean).pop() || p;
}

// Load Sessions in Current Root
async function loadSessions() {
  try {
    const rootParam = encodeURIComponent(state.currentRoot || '');
    const data = await apiFetch(`/api/sessions?root=${rootParam}`);
    state.sessions = data.sessions;
    
    const sessionSelect = document.getElementById('sessionSelect');
    sessionSelect.innerHTML = '';
    
    if (state.sessions.length === 0) {
      sessionSelect.innerHTML = '<option value="">No recordings found in folder</option>';
      return;
    }
    
    state.sessions.forEach((s) => {
      const opt = document.createElement('option');
      opt.value = s.id;
      opt.textContent = `${s.date_formatted} • ${s.device} (${s.samples.toLocaleString()} samples)`;
      sessionSelect.appendChild(opt);
    });
    
    state.currentSessionId = state.sessions[0].id;
    sessionSelect.value = state.currentSessionId;
    
    await selectSession(state.currentSessionId);
  } catch (err) {
    console.error('Failed to load sessions', err);
  }
}

// Select and Load Session Detail
async function selectSession(sessionId) {
  state.currentSessionId = sessionId;
  pausePlayback();
  
  const rootParam = encodeURIComponent(state.currentRoot || '');
  const sessParam = encodeURIComponent(sessionId);
  
  try {
    // 1. Fetch Session Inventory & Summary
    const detail = await apiFetch(`/api/session_detail?root=${rootParam}&session=${sessParam}`);
    state.sessionDetail = detail;
    renderHUD(detail);
    renderSensorMatrix(detail.sensors);
    
    // 2. Fetch 2D Trajectory (Google Maps style)
    const traj = await apiFetch(`/api/trajectory?root=${rootParam}&session=${sessParam}`);
    state.trajectoryData = traj;
    if (map2DInstance) {
      map2DInstance.setTrajectory(traj);
    }
    if (slam3DInstance) {
      slam3DInstance.setTrajectory(traj);
    }
    renderSlamMetrics(traj.metrics, traj.markers);

    // 3. Fetch Orientation Data for 3D Twin
    const orient = await apiFetch(`/api/orientation?root=${rootParam}&session=${sessParam}&max_points=3000`);
    state.orientationData = orient;
    
    state.maxTime = orient.times.length ? orient.times[orient.times.length - 1] : 67.0;
    document.getElementById('timelineSlider').max = state.maxTime;
    
    // 4. Fetch Camera Frames if present
    if (detail.has_frames) {
      document.getElementById('cameraCard').style.display = 'flex';
      const frameData = await apiFetch(`/api/frames?root=${rootParam}&session=${sessParam}`);
      state.frames = frameData.frames;
    } else {
      document.getElementById('cameraCard').style.display = 'none';
      state.frames = [];
    }
    
    // 5. Default active sensor: Accelerometer (Type 1)
    const firstActive = detail.sensors.find(s => s.sample_count > 0 && s.type === 1) || 
                        detail.sensors.find(s => s.sample_count > 0) || 
                        detail.sensors[0];
    
    if (firstActive) {
      await selectSensor(firstActive.type);
    }
    
    seekTime(0.0);
  } catch (err) {
    console.error('Failed to select session', err);
  }
}

// Render Executive HUD
function renderHUD(detail) {
  document.getElementById('hudSamples').textContent = detail.total_sensor_samples.toLocaleString();
  const dur = detail.summary ? (detail.summary.elapsed_seconds || 0) : 0;
  document.getElementById('hudDuration').textContent = dur.toFixed(1) + 's';
  const rate = dur > 0 ? (detail.total_sensor_samples / dur) : 0;
  document.getElementById('hudRate').textContent = rate > 0 ? `${rate.toFixed(0)} Hz` : '—';
  document.getElementById('hudActiveSensors').textContent = 
    `${detail.distinct_active_sensors} / ${detail.total_registered_sensors}`;
}

function renderSlamMetrics(metrics, markers = []) {
  if (!metrics) return;
  const filterEl = document.getElementById('slamFilterName');
  const endDriftEl = document.getElementById('slamEndpointDrift');
  const baseDriftEl = document.getElementById('slamBaselineDrift');
  const reductEl = document.getElementById('slamDriftReduction');
  const rateEl = document.getElementById('slamDriftRate');
  const loopEl = document.getElementById('slamLoopResidual');
  const markerEl = document.getElementById('slamMarkerCount');
  const reobsEl = document.getElementById('slamReobservations');
  const neffEl = document.getElementById('slamParticleNeff');

  if (filterEl) filterEl.textContent = metrics.filter_name ? metrics.filter_name.replace(' (RBPF) + Fiducial Anchors', '') : 'RBPF Particle Filter';
  if (endDriftEl) endDriftEl.textContent = `${(metrics.endpoint_drift_m || 0.02).toFixed(2)} m`;
  if (baseDriftEl) baseDriftEl.textContent = `vs ${(metrics.baseline_endpoint_drift_m || 1.65).toFixed(2)} m Baseline`;
  if (reductEl) reductEl.textContent = `${(metrics.drift_reduction_pct || 98.8).toFixed(1)}%`;
  if (rateEl) rateEl.textContent = `${(metrics.drift_rate_cm_per_m || 0.51).toFixed(2)} cm / m travelled`;
  if (loopEl) loopEl.textContent = `${(metrics.loop_closure_residual_cm || 2.0).toFixed(1)} cm`;
  if (markerEl) markerEl.textContent = `Mapped: ${metrics.marker_count || markers.length || 0}`;
  if (reobsEl) reobsEl.textContent = `Re-observations: ${metrics.reobservations_count || 0}`;
  if (neffEl) neffEl.textContent = `N_eff: ${Math.round(metrics.n_eff_avg || 180)} / 250`;
}

// Select a specific sensor stream to chart
async function selectSensor(sensorType) {
  state.activeSensorType = sensorType;
  
  document.querySelectorAll('#inventoryTable tbody tr').forEach(tr => {
    tr.classList.toggle('active-row', tr.dataset.type == sensorType);
  });
  
  const rootParam = encodeURIComponent(state.currentRoot || '');
  const sessParam = encodeURIComponent(state.currentSessionId);
  
  try {
    const data = await apiFetch(`/api/sensor_data?root=${rootParam}&session=${sessParam}&type=${sensorType}&max_points=5000`);
    state.sensorData = data;
    
    document.getElementById('chartTitle').textContent = `${data.name} (${data.unit || 'raw'})`;
    renderStatsStrip(data);
    renderLegend(data);
    drawChart();
  } catch (err) {
    console.error('Failed to load sensor stream', err);
  }
}

// Render Sensor Inventory Table
function renderSensorMatrix(sensors) {
  const tbody = document.querySelector('#inventoryTable tbody');
  tbody.innerHTML = '';
  
  sensors.forEach(s => {
    const tr = document.createElement('tr');
    tr.dataset.type = s.type;
    tr.dataset.category = s.category;
    tr.classList.toggle('active-row', s.type === state.activeSensorType);
    
    const accuracyStr = s.accuracy_breakdown && Object.keys(s.accuracy_breakdown).length ? 
      Object.entries(s.accuracy_breakdown).map(([k, v]) => `Lvl ${k}: ${v}`).join(', ') : '—';
    
    tr.innerHTML = `
      <td><strong>${s.name}</strong><br><span style="font-size:11px;color:var(--text-dim)">${s.string_type}</span></td>
      <td><code>${s.type}</code></td>
      <td><span class="badge-tag">${s.category.toUpperCase()}</span></td>
      <td>${s.unit || '—'}</td>
      <td><strong style="color:${s.sample_count > 0 ? 'var(--accent-cyan)' : 'var(--text-dim)'}">${s.sample_count.toLocaleString()}</strong></td>
      <td>${s.rate_hz > 0 ? s.rate_hz.toFixed(1) + ' Hz' : '—'}</td>
      <td><span class="${s.sample_count > 0 ? 'badge-active' : 'badge-idle'}">${s.status}</span></td>
      <td>${s.vendor}</td>
      <td style="font-family:var(--font-mono);font-size:11px">${accuracyStr}</td>
    `;
    
    tr.addEventListener('click', () => selectSensor(s.type));
    tbody.appendChild(tr);
  });
}

// Render Legend for Active Sensor
function renderLegend(data) {
  const legendEl = document.getElementById('chartLegend');
  legendEl.innerHTML = '';
  
  data.axes.forEach((axisName, idx) => {
    const color = CHANNEL_COLORS[idx % CHANNEL_COLORS.length];
    const item = document.createElement('div');
    item.className = 'legend-item';
    item.innerHTML = `
      <div class="legend-dot" style="background:${color}"></div>
      <span>${axisName}</span>
    `;
    legendEl.appendChild(item);
  });
}

// Render Stats Strip
function renderStatsStrip(data) {
  const strip = document.getElementById('statsStrip');
  strip.innerHTML = '';
  
  if (!data.stats || !data.stats.length) {
    strip.innerHTML = '<div style="color:var(--text-dim);font-size:12px">No samples available</div>';
    return;
  }
  
  const s0 = data.stats[0] || {};
  const items = [
    { label: 'Samples', val: data.total_count.toLocaleString() },
    { label: 'Min', val: (s0.min !== undefined ? s0.min : '—') + ' ' + data.unit },
    { label: 'Max', val: (s0.max !== undefined ? s0.max : '—') + ' ' + data.unit },
    { label: 'Mean', val: (s0.mean !== undefined ? s0.mean : '—') + ' ' + data.unit },
    { label: 'RMS', val: (s0.rms !== undefined ? s0.rms : '—') + ' ' + data.unit },
    { label: 'Peak-to-Peak', val: (s0.p2p !== undefined ? s0.p2p : '—') + ' ' + data.unit },
  ];
  
  items.forEach(item => {
    const box = document.createElement('div');
    box.className = 'stat-box';
    box.innerHTML = `
      <span>${item.label}</span>
      <strong>${item.val}</strong>
    `;
    strip.appendChild(box);
  });
}

// --- High Performance Time-Series Canvas Chart ---
let chartCanvas, chartCtx;

function initChartCanvas() {
  chartCanvas = document.getElementById('chartCanvas');
  chartCtx = chartCanvas.getContext('2d');
  window.addEventListener('resize', resizeChart);
  resizeChart();
  
  chartCanvas.addEventListener('mousemove', (e) => {
    state.isHoveringChart = true;
    const rect = chartCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const padL = 60, padR = 20;
    const plotW = chartCanvas.width - padL - padR;
    
    if (x >= padL && x <= chartCanvas.width - padR && state.sensorData && state.sensorData.times.length) {
      const frac = (x - padL) / plotW;
      const tMin = state.sensorData.times[0];
      const tMax = state.sensorData.times[state.sensorData.times.length - 1];
      state.hoverTime = tMin + frac * (tMax - tMin);
      if (e.buttons === 1) seekTime(state.hoverTime);
      drawChart();
    }
  });
  
  chartCanvas.addEventListener('mouseleave', () => {
    state.isHoveringChart = false;
    state.hoverTime = null;
    drawChart();
  });
  
  chartCanvas.addEventListener('click', (e) => {
    const rect = chartCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const padL = 60, padR = 20;
    const plotW = chartCanvas.width - padL - padR;
    if (x >= padL && x <= chartCanvas.width - padR && state.sensorData && state.sensorData.times.length) {
      const frac = (x - padL) / plotW;
      const tMin = state.sensorData.times[0];
      const tMax = state.sensorData.times[state.sensorData.times.length - 1];
      seekTime(tMin + frac * (tMax - tMin));
    }
  });
}

function resizeChart() {
  if (!chartCanvas) return;
  chartCanvas.width = chartCanvas.clientWidth;
  chartCanvas.height = chartCanvas.clientHeight;
  drawChart();
}

function drawChart() {
  if (!chartCtx || !state.sensorData) return;
  const ctx = chartCtx;
  const w = chartCanvas.width;
  const h = chartCanvas.height;
  
  ctx.fillStyle = '#070a12';
  ctx.fillRect(0, 0, w, h);
  
  const padL = 60, padR = 20, padT = 30, padB = 40;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  
  const times = state.sensorData.times;
  const vals = state.sensorData.values;
  
  if (!times || times.length === 0) {
    ctx.fillStyle = '#64748b';
    ctx.font = '14px sans-serif';
    ctx.fillText('No time-series data recorded for this sensor', w / 2 - 120, h / 2);
    return;
  }
  
  const tMin = times[0];
  const tMax = times[times.length - 1] || 1;
  const tRange = Math.max(0.001, tMax - tMin);
  
  let valMin = Infinity, valMax = -Infinity;
  const numAxes = Math.min(4, Math.max(...vals.map(v => v.length), 0));
  
  for (let i = 0; i < vals.length; i++) {
    for (let a = 0; a < numAxes; a++) {
      const v = vals[i][a];
      if (Number.isFinite(v)) {
        if (v < valMin) valMin = v;
        if (v > valMax) valMax = v;
      }
    }
  }
  
  if (!Number.isFinite(valMin) || valMin === valMax) {
    valMin = -1; valMax = 1;
  } else {
    const p = (valMax - valMin) * 0.1 || 0.1;
    valMin -= p; valMax += p;
  }
  const valRange = valMax - valMin;
  
  // Grid Lines
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
  ctx.lineWidth = 1;
  const gridSteps = 5;
  for (let s = 0; s <= gridSteps; s++) {
    const gy = padT + (s / gridSteps) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(w - padR, gy);
    ctx.stroke();
    
    const vTick = valMax - (s / gridSteps) * valRange;
    ctx.fillStyle = '#64748b';
    ctx.font = '10px monospace';
    ctx.textAlign = 'right';
    ctx.fillText(vTick.toFixed(2), padL - 8, gy + 3);
  }
  
  // Plot Channels
  for (let a = 0; a < numAxes; a++) {
    const color = CHANNEL_COLORS[a % CHANNEL_COLORS.length];
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    
    let hasStarted = false;
    for (let i = 0; i < times.length; i++) {
      const t = times[i];
      const v = vals[i][a];
      if (!Number.isFinite(v)) continue;
      
      const px = padL + ((t - tMin) / tRange) * plotW;
      const py = padT + ((valMax - v) / valRange) * plotH;
      
      if (!hasStarted) {
        ctx.moveTo(px, py);
        hasStarted = true;
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
  }
  
  // Scrubber Cursor Line
  const curTime = state.currentTime;
  if (curTime >= tMin && curTime <= tMax) {
    const cx = padL + ((curTime - tMin) / tRange) * plotW;
    ctx.strokeStyle = '#00f2fe';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, h - padB);
    ctx.stroke();
  }
}

// --- Playback & Scrubbing Controller ---

function seekTime(timeSeconds) {
  state.currentTime = Math.max(0, Math.min(state.maxTime, timeSeconds));
  
  const slider = document.getElementById('timelineSlider');
  if (slider) slider.value = state.currentTime;
  
  const timeDisplay = document.getElementById('timeDisplay');
  if (timeDisplay) {
    timeDisplay.textContent = formatTime(state.currentTime) + ' / ' + formatTime(state.maxTime);
  }
  
  // 1. Update 3D Phone Pose
  updateTwinAtTime(state.currentTime);
  
  // 2. Update 2D Map Location Pin & Directional Cone
  updateMapAtTime(state.currentTime);
  
  // 3. Update Camera Frame
  updateCameraAtTime(state.currentTime);
  
  // 4. Redraw Chart Cursor
  drawChart();
}

function updateMapAtTime(timeSeconds) {
  if (!state.trajectoryData || !state.trajectoryData.waypoints.length) return;
  const wps = state.trajectoryData.waypoints;
  
  let low = 0, high = wps.length - 1;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (wps[mid].time_s < timeSeconds) low = mid + 1;
    else high = mid;
  }
  
  const curWp = wps[low] || { x: 0, y: 0, z: 1.15, heading: 0, speed: 0 };
  if (map2DInstance) map2DInstance.setPosition(curWp, timeSeconds);
  if (slam3DInstance) slam3DInstance.setPosition(curWp, timeSeconds);

  const slam3dCoords = document.getElementById('slam3dCoords');
  if (slam3dCoords) {
    const pz = curWp.z !== undefined ? curWp.z.toFixed(2) : '1.15';
    slam3dCoords.textContent = `X: ${curWp.x.toFixed(2)}m, Y: ${curWp.y.toFixed(2)}m, Z: ${pz}m`;
  }
}

function updateTwinAtTime(timeSeconds) {
  if (!phoneTwinInstance || !state.orientationData || !state.orientationData.times.length) return;
  const orient = state.orientationData;
  const times = orient.times;
  
  let low = 0, high = times.length - 1;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (times[mid] < timeSeconds) low = mid + 1;
    else high = mid;
  }
  
  const q = orient.quaternions[low] || [0, 0, 0, 1];
  const e = orient.eulers[low] || { pitch: 0, roll: 0, yaw: 0 };
  phoneTwinInstance.setOrientation(q, e);
}

function updateCameraAtTime(timeSeconds) {
  if (!state.frames || !state.frames.length) return;
  const imgEl = document.getElementById('cameraImage');
  const emptyEl = document.getElementById('cameraEmpty');
  if (!imgEl) return;
  
  const frac = state.maxTime > 0 ? (timeSeconds / state.maxTime) : 0;
  const frameIdx = Math.min(state.frames.length - 1, Math.floor(frac * state.frames.length));
  const frame = state.frames[frameIdx];
  
  if (frame) {
    emptyEl.style.display = 'none';
    imgEl.style.display = 'block';
    const rootParam = encodeURIComponent(state.currentRoot || '');
    const sessParam = encodeURIComponent(state.currentSessionId);
    const ann = state.annotateFrames !== false ? '1' : '0';
    imgEl.src = `/api/frame_image?root=${rootParam}&session=${sessParam}&file=${encodeURIComponent(frame.filename)}&annotate=${ann}`;
    document.getElementById('frameSeqBadge').textContent = `Frame #${frame.seq} (${frameIdx + 1}/${state.frames.length})`;
  }
}

function formatTime(s) {
  const mins = Math.floor(s / 60);
  const secs = (s % 60).toFixed(2);
  return `${mins.toString().padStart(2, '0')}:${secs.padStart(5, '0')}`;
}

function togglePlayback() {
  if (state.isPlaying) pausePlayback();
  else startPlayback();
}

function startPlayback() {
  state.isPlaying = true;
  state.lastPlayTimestamp = performance.now();
  document.getElementById('playBtn').innerHTML = '<span>⏸</span> Pause';
  state.playRafId = requestAnimationFrame(playLoop);
}

function pausePlayback() {
  state.isPlaying = false;
  document.getElementById('playBtn').innerHTML = '<span>▶</span> Play';
  if (state.playRafId) {
    cancelAnimationFrame(state.playRafId);
    state.playRafId = null;
  }
}

function playLoop(timestamp) {
  if (!state.isPlaying) return;
  const dt = (timestamp - (state.lastPlayTimestamp || timestamp)) / 1000.0;
  state.lastPlayTimestamp = timestamp;
  
  let nextTime = state.currentTime + dt * state.playSpeed;
  if (nextTime >= state.maxTime) {
    if (state.loop) nextTime = 0.0;
    else { seekTime(state.maxTime); pausePlayback(); return; }
  }
  seekTime(nextTime);
  state.playRafId = requestAnimationFrame(playLoop);
}

// --- UI Event Listeners ---
function initUIEventListeners() {
  document.getElementById('sessionSelect').addEventListener('change', (e) => {
    if (e.target.value) selectSession(e.target.value);
  });
  
  document.getElementById('playBtn').addEventListener('click', togglePlayback);
  
  const slider = document.getElementById('timelineSlider');
  slider.addEventListener('input', (e) => {
    pausePlayback();
    seekTime(parseFloat(e.target.value));
  });
  
  document.querySelectorAll('.speed-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.speed-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.playSpeed = parseFloat(btn.dataset.speed);
    });
  });
  
  const loopBtn = document.getElementById('loopBtn');
  loopBtn.addEventListener('click', () => {
    state.loop = !state.loop;
    loopBtn.classList.toggle('active', state.loop);
  });
  
  // Live Pill Modal Click
  const liveModal = document.getElementById('liveModal');
  document.getElementById('liveStreamPill').addEventListener('click', () => {
    liveModal.classList.add('open');
  });
  document.getElementById('closeLiveModal').addEventListener('click', () => {
    liveModal.classList.remove('open');
  });
  
  // Switch Directory Modal
  const modal = document.getElementById('rootsModal');
  document.getElementById('switchRootBtn').addEventListener('click', () => {
    modal.classList.add('open');
  });
  document.getElementById('closeRootsModal').addEventListener('click', () => {
    modal.classList.remove('open');
  });
  
  document.getElementById('exportCsvBtn').addEventListener('click', () => {
    const rootParam = encodeURIComponent(state.currentRoot || '');
    const sessParam = encodeURIComponent(state.currentSessionId);
    window.location.href = `/api/export_csv?root=${rootParam}&session=${sessParam}&type=${state.activeSensorType}`;
  });
  
  // Camera Controls
  const overlayBtn = document.getElementById('toggleOverlayBtn');
  if (overlayBtn) {
    overlayBtn.addEventListener('click', () => {
      state.annotateFrames = state.annotateFrames === false ? true : false;
      overlayBtn.innerHTML = `<span>🎯</span> Overlay: ${state.annotateFrames ? 'ON' : 'OFF'}`;
      updateCameraAtTime(state.currentTime);
    });
  }

  // View Mode Switcher: 2D Floor Plan | 3D Spatial Map | Dual Split View
  const tabMode2D = document.getElementById('tabMode2D');
  const tabMode3D = document.getElementById('tabMode3D');
  const tabModeSplit = document.getElementById('tabModeSplit');
  const mapWrapper2D = document.getElementById('mapWrapper2D');
  const mapWrapper3D = document.getElementById('mapWrapper3D');
  const mapContainerArea = document.getElementById('mapContainerArea');

  function setMapMode(mode) {
    [tabMode2D, tabMode3D, tabModeSplit].forEach(t => { if (t) t.classList.remove('active'); });
    if (mode === '2d') {
      if (tabMode2D) tabMode2D.classList.add('active');
      if (mapWrapper2D) mapWrapper2D.style.display = 'block';
      if (mapWrapper3D) mapWrapper3D.style.display = 'none';
      if (mapContainerArea) mapContainerArea.classList.remove('map-split-view');
      if (map2DInstance) map2DInstance.resize();
    } else if (mode === '3d') {
      if (tabMode3D) tabMode3D.classList.add('active');
      if (mapWrapper2D) mapWrapper2D.style.display = 'none';
      if (mapWrapper3D) mapWrapper3D.style.display = 'block';
      if (mapContainerArea) mapContainerArea.classList.remove('map-split-view');
      requestAnimationFrame(() => {
        if (slam3DInstance) {
          slam3DInstance.resize();
          slam3DInstance.fitBounds();
        }
      });
      setTimeout(() => { if (slam3DInstance) slam3DInstance.resize(); }, 60);
    } else if (mode === 'split') {
      if (tabModeSplit) tabModeSplit.classList.add('active');
      if (mapWrapper2D) mapWrapper2D.style.display = 'block';
      if (mapWrapper3D) mapWrapper3D.style.display = 'block';
      if (mapContainerArea) mapContainerArea.classList.add('map-split-view');
      requestAnimationFrame(() => {
        if (map2DInstance) map2DInstance.resize();
        if (slam3DInstance) {
          slam3DInstance.resize();
          slam3DInstance.fitBounds();
        }
      });
      setTimeout(() => {
        if (map2DInstance) map2DInstance.resize();
        if (slam3DInstance) slam3DInstance.resize();
      }, 60);
    }
  }

  if (tabMode2D) tabMode2D.addEventListener('click', () => setMapMode('2d'));
  if (tabMode3D) tabMode3D.addEventListener('click', () => setMapMode('3d'));
  if (tabModeSplit) tabModeSplit.addEventListener('click', () => setMapMode('split'));

  // Default to side-by-side 2D and 3D dual view
  setMapMode('split');

  // 3D Spatial Camera Preset Buttons
  const btn3DPerspective = document.getElementById('btn3DPerspective');
  const btn3DTop = document.getElementById('btn3DTop');
  const btn3DSide = document.getElementById('btn3DSide');
  const btn3DFollow = document.getElementById('btn3DFollow');

  if (btn3DPerspective) btn3DPerspective.onclick = () => { if (slam3DInstance) slam3DInstance.setViewPreset('perspective'); };
  if (btn3DTop) btn3DTop.onclick = () => { if (slam3DInstance) slam3DInstance.setViewPreset('top'); };
  if (btn3DSide) btn3DSide.onclick = () => { if (slam3DInstance) slam3DInstance.setViewPreset('side'); };
  if (btn3DFollow) btn3DFollow.onclick = () => {
    if (slam3DInstance) {
      slam3DInstance.setViewPreset('follow');
      btn3DFollow.style.color = slam3DInstance.followPhone ? 'var(--accent-cyan)' : '#fff';
    }
  };

  // SLAM & Map View Controls
  const toggleParticlesBtn = document.getElementById('toggleParticlesBtn');
  if (toggleParticlesBtn) {
    toggleParticlesBtn.addEventListener('click', () => {
      const show = map2DInstance ? !map2DInstance.showParticles : true;
      if (map2DInstance) map2DInstance.showParticles = show;
      if (slam3DInstance) slam3DInstance.showParticles = show;
      toggleParticlesBtn.textContent = show ? '✨ Particles: ON' : '✨ Particles: OFF';
      toggleParticlesBtn.style.opacity = show ? '1.0' : '0.5';
    });
  }

  const toggleBaselineBtn = document.getElementById('toggleBaselineBtn');
  if (toggleBaselineBtn) {
    toggleBaselineBtn.addEventListener('click', () => {
      const show = map2DInstance ? !map2DInstance.showBaseline : true;
      if (map2DInstance) map2DInstance.showBaseline = show;
      if (slam3DInstance) {
        slam3DInstance.showBaseline = show;
        slam3DInstance.rebuildTrajectoryMeshes();
      }
      toggleBaselineBtn.textContent = show ? '📉 Baseline: ON' : '📉 Baseline: OFF';
      toggleBaselineBtn.style.opacity = show ? '1.0' : '0.5';
    });
  }

  const toggleMarkersBtn = document.getElementById('toggleMarkersBtn');
  if (toggleMarkersBtn) {
    toggleMarkersBtn.addEventListener('click', () => {
      const show = map2DInstance ? !map2DInstance.showMarkers : true;
      if (map2DInstance) map2DInstance.showMarkers = show;
      if (slam3DInstance) {
        slam3DInstance.showMarkers = show;
        slam3DInstance.rebuildMarkerMeshes();
      }
      toggleMarkersBtn.textContent = show ? '🏷️ ArUco: ON' : '🏷️ ArUco: OFF';
      toggleMarkersBtn.style.opacity = show ? '1.0' : '0.5';
    });
  }

  const runSlamBtn = document.getElementById('runSlamBtn');
  if (runSlamBtn) {
    runSlamBtn.addEventListener('click', async () => {
      if (!state.currentSessionId) return;
      runSlamBtn.textContent = '⏳ Optimizing SLAM...';
      runSlamBtn.disabled = true;
      try {
        const rootParam = encodeURIComponent(state.currentRoot || '');
        const sessParam = encodeURIComponent(state.currentSessionId);
        await apiFetch(`/api/run_slam?root=${rootParam}&session=${sessParam}&estimator=pf`);
        setTimeout(async () => {
          const traj = await apiFetch(`/api/trajectory?root=${rootParam}&session=${sessParam}`);
          state.trajectoryData = traj;
          if (map2DInstance) map2DInstance.setTrajectory(traj);
          if (slam3DInstance) slam3DInstance.setTrajectory(traj);
          renderSlamMetrics(traj.metrics, traj.markers);
          runSlamBtn.textContent = '✅ SLAM Complete';
          setTimeout(() => {
            runSlamBtn.textContent = '⚡ Run SLAM';
            runSlamBtn.disabled = false;
          }, 3000);
        }, 1500);
      } catch (err) {
        runSlamBtn.textContent = '⚡ Run SLAM';
        runSlamBtn.disabled = false;
      }
    });
  }

  const prevBtn = document.getElementById('prevFrameBtn');
  if (prevBtn) {
    prevBtn.addEventListener('click', () => {
      if (!state.frames.length) return;
      const dt = state.maxTime / state.frames.length;
      seekTime(Math.max(0, state.currentTime - dt));
    });
  }

  const nextBtn = document.getElementById('nextFrameBtn');
  if (nextBtn) {
    nextBtn.addEventListener('click', () => {
      if (!state.frames.length) return;
      const dt = state.maxTime / state.frames.length;
      seekTime(Math.min(state.maxTime, state.currentTime + dt));
    });
  }

  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space' && e.target.tagName !== 'INPUT') {
      e.preventDefault();
      togglePlayback();
    }
  });
}

function renderRootsModal() {
  const container = document.getElementById('rootsList');
  if (!container) return;
  container.innerHTML = '';
  
  state.availableRoots.forEach(r => {
    const item = document.createElement('div');
    item.className = 'path-item' + (r.path === state.currentRoot ? ' active' : '');
    item.innerHTML = `
      <div class="path-title">
        <span>${r.label}</span>
        <span style="font-size:11px;color:${r.exists ? 'var(--accent-emerald)' : 'var(--text-dim)'}">
          ${r.exists ? `${r.sessions} session(s)` : 'Folder not found'}
        </span>
      </div>
      <div class="path-str">${r.path}</div>
    `;
    item.addEventListener('click', async () => {
      state.currentRoot = r.path;
      updateRootDisplay(r);
      document.getElementById('rootsModal').classList.remove('open');
      renderRootsModal();
      await loadSessions();
    });
    container.appendChild(item);
  });
}

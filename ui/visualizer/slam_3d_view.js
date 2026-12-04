/**
 * 3D Visual-Inertial SLAM & Spatial Room Map Studio
 * Full 6-DOF 3D Spatial Trajectory, Elevation Heatmap, Ground Shadows,
 * Vertical Drop Stems (MATLAB stem3 style), ArUco 3D Anchor Stands,
 * Moving Phone Twin with Camera Viewing Frustum, and Resilient Rendering.
 */

class Slam3DView {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    if (!this.canvas) return;

    this.useThree = typeof window.THREE !== 'undefined';
    if (!this.useThree) {
      console.warn('Three.js not found for Slam3DView, waiting for script load...');
      const checkTimer = setInterval(() => {
        if (typeof window.THREE !== 'undefined') {
          clearInterval(checkTimer);
          this.useThree = true;
          this.initThree();
          this.initEvents();
          this.animate();
        }
      }, 100);
      return;
    }

    // Trajectory & Marker State
    this.path = []; // [{ time_s, x, y, z, quat, heading, speed }]
    this.baselinePath = [];
    this.markers = [];
    this.particleCloud = [];
    this.activeParticles = [];
    this.currentPos = { x: 0, y: 0, z: 1.15, quat: [0, 0, 0, 1] };
    
    // Layer Toggles
    this.showTrajectory = true;
    this.showBaseline = true;
    this.showMarkers = true;
    this.showParticles = true;
    this.showFrustum = true;
    this.showGrid = true;
    this.followPhone = false;

    // Camera Orbit State
    this.orbit = {
      radius: 8.5,
      theta: Math.PI / 4, // 45 deg horizontal rotation
      phi: Math.PI / 3.0,  // 60 deg elevation
      target: new window.THREE.Vector3(0, 0.9, 0),
      isDragging: false,
      isPanning: false,
      prevMouse: { x: 0, y: 0 }
    };

    this.initThree();
    this.initEvents();
    this.animate();
  }

  initThree() {
    const THREE = window.THREE;
    const w = Math.max(300, this.canvas.clientWidth || 600);
    const h = Math.max(200, this.canvas.clientHeight || 460);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x060913);
    this.scene.fog = new THREE.FogExp2(0x060913, 0.025);

    this.camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 200);
    this.updateCameraOrbit();

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance'
    });
    this.renderer.setSize(w, h, false);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.1;

    // Lighting
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.7);
    this.scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0x00f2fe, 1.2);
    dirLight1.position.set(12, 18, 12);
    this.scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0x6366f1, 0.8);
    dirLight2.position.set(-12, -6, -12);
    this.scene.add(dirLight2);

    // Groups for modular rendering
    this.roomGroup = new THREE.Group();
    this.trajectoryGroup = new THREE.Group();
    this.markersGroup = new THREE.Group();
    this.particlesGroup = new THREE.Group();
    this.phoneGroup = new THREE.Group();
    this.laserRaysGroup = new THREE.Group();

    this.scene.add(this.roomGroup);
    this.scene.add(this.trajectoryGroup);
    this.scene.add(this.markersGroup);
    this.scene.add(this.particlesGroup);
    this.scene.add(this.phoneGroup);
    this.scene.add(this.laserRaysGroup);

    this.buildRoomEnvironment();
    this.buildPhoneAndFrustum();
  }

  buildRoomEnvironment() {
    const THREE = window.THREE;
    this.roomGroup.clear();

    // 1. Metric Floor Grid (20m x 20m, 1m major, 0.5m minor)
    const grid = new THREE.GridHelper(20, 20, 0x00f2fe, 0x1e293b);
    grid.position.y = 0.0;
    this.roomGroup.add(grid);

    // 2. Coordinate Axes at (0, 0, 0)
    const axes = new THREE.AxesHelper(1.8);
    axes.position.set(0, 0.02, 0);
    this.roomGroup.add(axes);

    // 3. Room Boundary Cage (12m x 3.5m x 12m)
    const roomGeo = new THREE.BoxGeometry(14, 3.5, 14);
    const roomEdges = new THREE.EdgesGeometry(roomGeo);
    const roomMat = new THREE.LineBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.35 });
    const roomBox = new THREE.LineSegments(roomEdges, roomMat);
    roomBox.position.set(0, 1.75, 0);
    this.roomGroup.add(roomBox);

    // 4. Vertical 3D Metric Height Scale Ruler at Origin (0, 0, 0)
    this.buildVerticalHeightRuler(0, 0);
  }

  buildVerticalHeightRuler(x, z) {
    const THREE = window.THREE;
    const rulerGroup = new THREE.Group();
    rulerGroup.position.set(x, 0, z);

    // Central Ruler Pole (0m to 2.5m)
    const poleGeo = new THREE.CylinderGeometry(0.015, 0.015, 2.5, 12);
    const poleMat = new THREE.MeshStandardMaterial({ color: 0x00f2fe, emissive: 0x00f2fe, emissiveIntensity: 0.4 });
    const pole = new THREE.Mesh(poleGeo, poleMat);
    pole.position.y = 1.25;
    rulerGroup.add(pole);

    // Metric Ticks and Sprite Badges every 0.5m
    const ticks = [
      { y: 0.0, label: '0.0m (Floor)' },
      { y: 0.5, label: '0.5m' },
      { y: 1.0, label: '1.0m (Waist)' },
      { y: 1.5, label: '1.5m (Eye)' },
      { y: 2.0, label: '2.0m' }
    ];

    ticks.forEach(t => {
      // Horizontal tick peg
      const pegGeo = new THREE.CylinderGeometry(0.008, 0.008, 0.15, 8);
      const peg = new THREE.Mesh(pegGeo, poleMat);
      peg.rotation.z = Math.PI / 2;
      peg.position.set(0.075, t.y, 0);
      rulerGroup.add(peg);

      // 3D Text Billboard Label
      const canvasText = document.createElement('canvas');
      canvasText.width = 160;
      canvasText.height = 48;
      const ctx = canvasText.getContext('2d');
      ctx.fillStyle = '#060913';
      ctx.fillRect(0, 0, 160, 48);
      ctx.strokeStyle = '#00f2fe';
      ctx.lineWidth = 3;
      ctx.strokeRect(0, 0, 160, 48);
      ctx.fillStyle = '#00f2fe';
      ctx.font = 'bold 22px monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(t.label, 80, 24);

      const texture = new THREE.CanvasTexture(canvasText);
      const spriteMat = new THREE.SpriteMaterial({ map: texture, transparent: true, opacity: 0.85 });
      const sprite = new THREE.Sprite(spriteMat);
      sprite.position.set(0.35, t.y, 0);
      sprite.scale.set(0.55, 0.18, 1.0);
      rulerGroup.add(sprite);
    });

    this.roomGroup.add(rulerGroup);
  }

  buildPhoneAndFrustum() {
    const THREE = window.THREE;
    this.phoneGroup.clear();

    // Container for position and orientation
    this.phoneMesh = new THREE.Group();
    this.phoneGroup.add(this.phoneMesh);

    // Mini Phone Body (OnePlus 12R: 0.22 x 0.45 x 0.025)
    const pw = 0.22, ph = 0.45, pd = 0.025;
    const bodyGeo = new THREE.BoxGeometry(pw, ph, pd);
    const bodyMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.9, roughness: 0.15 });
    const phoneBody = new THREE.Mesh(bodyGeo, bodyMat);
    this.phoneMesh.add(phoneBody);

    // Screen
    const screenGeo = new THREE.PlaneGeometry(pw * 0.92, ph * 0.94);
    const screenMat = new THREE.MeshBasicMaterial({ color: 0x070b14 });
    const screen = new THREE.Mesh(screenGeo, screenMat);
    screen.position.z = pd / 2 + 0.001;
    this.phoneMesh.add(screen);

    // Rear Camera Island
    const ringGeo = new THREE.CylinderGeometry(0.065, 0.065, 0.012, 24);
    const ringMat = new THREE.MeshStandardMaterial({ color: 0x020617, metalness: 0.95 });
    const camRing = new THREE.Mesh(ringGeo, ringMat);
    camRing.rotation.x = Math.PI / 2;
    camRing.position.set(-0.035, 0.11, -pd / 2 - 0.006);
    this.phoneMesh.add(camRing);

    // Camera Frustum Pyramid (projecting backward from rear camera)
    const fDist = 1.6;
    const fWidth = 1.3;
    const fHeight = 0.95;
    const frustumGeo = new THREE.BufferGeometry();
    const vertices = new Float32Array([
      -0.035, 0.11, -pd / 2,
      -fWidth / 2, -fHeight / 2 + 0.11, -fDist,
      -0.035, 0.11, -pd / 2,
      fWidth / 2, -fHeight / 2 + 0.11, -fDist,
      -0.035, 0.11, -pd / 2,
      fWidth / 2, fHeight / 2 + 0.11, -fDist,
      -0.035, 0.11, -pd / 2,
      -fWidth / 2, fHeight / 2 + 0.11, -fDist,
      -fWidth / 2, -fHeight / 2 + 0.11, -fDist,
      fWidth / 2, -fHeight / 2 + 0.11, -fDist,
      fWidth / 2, -fHeight / 2 + 0.11, -fDist,
      fWidth / 2, fHeight / 2 + 0.11, -fDist,
      fWidth / 2, fHeight / 2 + 0.11, -fDist,
      -fWidth / 2, fHeight / 2 + 0.11, -fDist,
      -fWidth / 2, fHeight / 2 + 0.11, -fDist,
      -fWidth / 2, -fHeight / 2 + 0.11, -fDist
    ]);
    frustumGeo.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
    const frustumMat = new THREE.LineBasicMaterial({ color: 0x00f2fe, transparent: true, opacity: 0.75 });
    this.cameraFrustum = new THREE.LineSegments(frustumGeo, frustumMat);
    this.phoneMesh.add(this.cameraFrustum);

    // Forward Spotlight
    this.cameraSpotlight = new THREE.SpotLight(0x00f2fe, 1.4, 8.0, Math.PI / 4, 0.4);
    this.cameraSpotlight.position.set(-0.035, 0.11, -pd / 2);
    this.phoneMesh.add(this.cameraSpotlight);

    // Moving Floor Target Reticle (Shadow beneath phone)
    const reticleGeo = new THREE.RingGeometry(0.12, 0.15, 24);
    const reticleMat = new THREE.MeshBasicMaterial({ color: 0x00f2fe, side: THREE.DoubleSide, transparent: true, opacity: 0.65 });
    this.floorReticle = new THREE.Mesh(reticleGeo, reticleMat);
    this.floorReticle.rotation.x = -Math.PI / 2;
    this.floorReticle.position.y = 0.02;
    this.phoneGroup.add(this.floorReticle);

    // Vertical Drop Line from phone down to floor reticle
    const dropLineGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, -1.2, 0)
    ]);
    const dropLineMat = new THREE.LineDashedMaterial({ color: 0x00f2fe, dashSize: 0.08, gapSize: 0.05 });
    this.phoneDropLine = new THREE.Line(dropLineGeo, dropLineMat);
    this.phoneDropLine.computeLineDistances();
    this.phoneGroup.add(this.phoneDropLine);
  }

  initEvents() {
    window.addEventListener('resize', () => this.resize());

    this.canvas.addEventListener('mousedown', (e) => {
      this.orbit.isDragging = e.button === 0;
      this.orbit.isPanning = e.button === 2 || (e.button === 0 && e.shiftKey);
      this.orbit.prevMouse = { x: e.clientX, y: e.clientY };
    });

    window.addEventListener('mouseup', () => {
      this.orbit.isDragging = false;
      this.orbit.isPanning = false;
    });

    window.addEventListener('mousemove', (e) => {
      if (!this.orbit.isDragging && !this.orbit.isPanning) return;
      const dx = e.clientX - this.orbit.prevMouse.x;
      const dy = e.clientY - this.orbit.prevMouse.y;
      this.orbit.prevMouse = { x: e.clientX, y: e.clientY };

      if (this.orbit.isPanning) {
        const panSpeed = 0.005 * this.orbit.radius;
        const forward = new window.THREE.Vector3().subVectors(this.camera.position, this.orbit.target).normalize();
        const right = new window.THREE.Vector3().crossVectors(new window.THREE.Vector3(0, 1, 0), forward).normalize();
        const up = new window.THREE.Vector3().crossVectors(forward, right);

        this.orbit.target.addScaledVector(right, -dx * panSpeed);
        this.orbit.target.addScaledVector(up, dy * panSpeed);
      } else if (this.orbit.isDragging) {
        this.orbit.theta -= dx * 0.008;
        this.orbit.phi = Math.max(0.04, Math.min(Math.PI / 2 - 0.02, this.orbit.phi + dy * 0.008));
      }
      this.updateCameraOrbit();
    });

    // Zoom
    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 0.9 : 1.1;
      this.orbit.radius = Math.max(1.2, Math.min(40.0, this.orbit.radius * factor));
      this.updateCameraOrbit();
    });

    this.canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  }

  resize() {
    if (!this.canvas || !this.renderer || !this.camera) return;
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (w < 20 || h < 20) return; // Prevent NaN when hidden

    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  updateCameraOrbit() {
    if (!this.camera || isNaN(this.orbit.target.x)) return;
    const r = this.orbit.radius;
    const t = this.orbit.theta;
    const p = this.orbit.phi;

    const x = this.orbit.target.x + r * Math.sin(p) * Math.sin(t);
    const y = this.orbit.target.y + r * Math.cos(p);
    const z = this.orbit.target.z + r * Math.sin(p) * Math.cos(t);

    this.camera.position.set(x, y, z);
    this.camera.lookAt(this.orbit.target);
  }

  // Convert SLAM Coordinates (X Right, Y Forward, Z Up) to Three.js (X Right, Y Up, Z Backward)
  slamToThree(x, y, z = 1.15) {
    const pz = (z !== undefined && !isNaN(z)) ? z : 1.15;
    return new window.THREE.Vector3(x, pz, -y);
  }

  setTrajectory(data) {
    this.path = data.waypoints || [];
    this.baselinePath = data.baseline_waypoints || [];
    this.markers = data.markers || [];
    this.particleCloud = data.particle_cloud || [];

    this.rebuildTrajectoryMeshes();
    this.rebuildMarkerMeshes();
    this.fitBounds(data.bounds);
  }

  rebuildTrajectoryMeshes() {
    const THREE = window.THREE;
    this.trajectoryGroup.clear();

    if (this.path.length < 2) return;

    // Determine Z elevation range for colormap
    let minZ = Infinity, maxZ = -Infinity;
    for (const p of this.path) {
      const z = p.z !== undefined ? p.z : 1.15;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
    const zSpan = Math.max(0.1, maxZ - minZ);

    const points = this.path.map(p => this.slamToThree(p.x, p.y, p.z));
    const curve = new THREE.CatmullRomCurve3(points);
    const sampleCount = Math.min(600, points.length * 3);

    // 1. Primary 3D Trajectory Tube with Elevation Heatmap
    const tubeGeo = new THREE.TubeGeometry(curve, sampleCount, 0.028, 8, false);
    
    // Apply vertex colors based on height Y in Three.js (which is SLAM Z)
    const count = tubeGeo.attributes.position.count;
    const colors = new Float32Array(count * 3);
    const posAttr = tubeGeo.attributes.position;

    // Elevation Color Palette:
    // Low: Deep Blue (0x2563eb) -> Mid: Cyan (0x00f2fe) -> High: Amber/Gold (0xf59e0b)
    const cLow = new THREE.Color(0x2563eb);
    const cMid = new THREE.Color(0x00f2fe);
    const cHigh = new THREE.Color(0xf59e0b);

    for (let i = 0; i < count; i++) {
      const y = posAttr.getY(i); // Three.js Y = SLAM Z
      const normZ = Math.max(0, Math.min(1, (y - minZ) / zSpan));
      let vertexColor;
      if (normZ < 0.5) {
        vertexColor = cLow.clone().lerp(cMid, normZ * 2.0);
      } else {
        vertexColor = cMid.clone().lerp(cHigh, (normZ - 0.5) * 2.0);
      }
      colors[i * 3] = vertexColor.r;
      colors[i * 3 + 1] = vertexColor.g;
      colors[i * 3 + 2] = vertexColor.b;
    }
    tubeGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const tubeMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.25,
      metalness: 0.6,
      emissive: 0x00a8ff,
      emissiveIntensity: 0.35
    });
    const tube = new THREE.Mesh(tubeGeo, tubeMat);
    this.trajectoryGroup.add(tube);

    // 2. Ground Projection Shadow Track (at Y = 0.01 on floor)
    const shadowPoints = this.path.map(p => this.slamToThree(p.x, p.y, 0.01));
    const shadowCurve = new THREE.CatmullRomCurve3(shadowPoints);
    const shadowGeo = new THREE.TubeGeometry(shadowCurve, sampleCount, 0.015, 6, false);
    const shadowMat = new THREE.MeshBasicMaterial({ color: 0x00f2fe, transparent: true, opacity: 0.35 });
    const shadowTrack = new THREE.Mesh(shadowGeo, shadowMat);
    this.trajectoryGroup.add(shadowTrack);

    // 3. Vertical Drop Stems (MATLAB stem3 style)
    // Connecting 3D waypoints down to the floor grid to provide instant 3D depth perception
    const stepInterval = Math.max(1, Math.floor(points.length / 35));
    const stemPoints = [];
    for (let i = 0; i < points.length; i += stepInterval) {
      const p3 = points[i];
      const floor3 = new THREE.Vector3(p3.x, 0.01, p3.z);
      stemPoints.push(p3, floor3);

      // Landing anchor dot on the floor
      const dotGeo = new THREE.CircleGeometry(0.045, 12);
      const dotMat = new THREE.MeshBasicMaterial({ color: 0x00f2fe, side: THREE.DoubleSide, transparent: true, opacity: 0.7 });
      const dot = new THREE.Mesh(dotGeo, dotMat);
      dot.rotation.x = -Math.PI / 2;
      dot.position.copy(floor3);
      this.trajectoryGroup.add(dot);
    }

    if (stemPoints.length > 0) {
      const stemGeo = new THREE.BufferGeometry().setFromPoints(stemPoints);
      const stemMat = new THREE.LineDashedMaterial({
        color: 0x38bdf8,
        dashSize: 0.06,
        gapSize: 0.04,
        transparent: true,
        opacity: 0.55
      });
      const stems = new THREE.LineSegments(stemGeo, stemMat);
      stems.computeLineDistances();
      this.trajectoryGroup.add(stems);
    }

    // 4. Start & Terminus Flags
    const pStart = points[0];
    const startSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.12, 16, 16),
      new THREE.MeshStandardMaterial({ color: 0x10b981, emissive: 0x10b981, emissiveIntensity: 0.6 })
    );
    startSphere.position.copy(pStart);
    this.trajectoryGroup.add(startSphere);

    const pEnd = points[points.length - 1];
    const endSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.12, 16, 16),
      new THREE.MeshStandardMaterial({ color: 0x00f2fe, emissive: 0x00f2fe, emissiveIntensity: 0.6 })
    );
    endSphere.position.copy(pEnd);
    this.trajectoryGroup.add(endSphere);

    // 5. Baseline Drift Trajectory (Crimson Dashed)
    if (this.showBaseline && this.baselinePath.length > 1) {
      const bPoints = this.baselinePath.map(p => this.slamToThree(p.x, p.y, p.z || 1.15));
      const bGeo = new THREE.BufferGeometry().setFromPoints(bPoints);
      const bMat = new THREE.LineDashedMaterial({
        color: 0xf43f5e,
        dashSize: 0.15,
        gapSize: 0.08,
        linewidth: 2
      });
      const bLine = new THREE.Line(bGeo, bMat);
      bLine.computeLineDistances();
      this.trajectoryGroup.add(bLine);
    }
  }

  rebuildMarkerMeshes() {
    const THREE = window.THREE;
    this.markersGroup.clear();

    for (const m of this.markers) {
      const mz = (m.z !== undefined && !isNaN(m.z)) ? m.z : 1.25;
      const mPos = this.slamToThree(m.x, m.y, mz);
      
      const markerGroup = new THREE.Group();
      markerGroup.position.copy(mPos);

      // 1. Vertical Metric Stand Pole down to floor (Y = 0)
      const poleHeight = Math.max(0.1, mPos.y);
      const poleGeo = new THREE.CylinderGeometry(0.015, 0.015, poleHeight, 12);
      const poleMat = new THREE.MeshStandardMaterial({ color: 0xfacc15, metalness: 0.8, roughness: 0.2 });
      const pole = new THREE.Mesh(poleGeo, poleMat);
      pole.position.set(0, -poleHeight / 2, 0);
      markerGroup.add(pole);

      // 2. Circular Base Ring on Floor
      const baseGeo = new THREE.RingGeometry(0.12, 0.18, 24);
      const baseMat = new THREE.MeshBasicMaterial({ color: 0xfacc15, side: THREE.DoubleSide, transparent: true, opacity: 0.75 });
      const baseDisc = new THREE.Mesh(baseGeo, baseMat);
      baseDisc.rotation.x = -Math.PI / 2;
      baseDisc.position.set(0, -poleHeight + 0.01, 0);
      markerGroup.add(baseDisc);

      // 3. ArUco Marker Square Plate
      const size = 0.38;
      const plateGeo = new THREE.PlaneGeometry(size, size);
      const plateMat = new THREE.MeshBasicMaterial({ color: 0x090e1a, side: THREE.DoubleSide });
      const plate = new THREE.Mesh(plateGeo, plateMat);
      markerGroup.add(plate);

      // Golden Edge Border
      const edges = new THREE.EdgesGeometry(plateGeo);
      const edgeMat = new THREE.LineBasicMaterial({ color: 0xfacc15, linewidth: 3 });
      const border = new THREE.LineSegments(edges, edgeMat);
      markerGroup.add(border);

      // Inner Pattern Accent
      const centerGeo = new THREE.PlaneGeometry(size * 0.45, size * 0.45);
      const centerMat = new THREE.MeshBasicMaterial({ color: 0xfacc15, side: THREE.DoubleSide });
      const center = new THREE.Mesh(centerGeo, centerMat);
      center.position.z = 0.005;
      markerGroup.add(center);

      // 4. 3D Billboard Label with Height: `M{id} • Z: {z}m`
      const canvasText = document.createElement('canvas');
      canvasText.width = 220;
      canvasText.height = 64;
      const ctx = canvasText.getContext('2d');
      ctx.fillStyle = '#090e1a';
      ctx.fillRect(0, 0, 220, 64);
      ctx.strokeStyle = '#facc15';
      ctx.lineWidth = 4;
      ctx.strokeRect(0, 0, 220, 64);
      ctx.fillStyle = '#facc15';
      ctx.font = 'bold 26px monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(`M${m.id} (Z: ${mz.toFixed(2)}m)`, 110, 32);

      const texture = new THREE.CanvasTexture(canvasText);
      const spriteMat = new THREE.SpriteMaterial({ map: texture });
      const sprite = new THREE.Sprite(spriteMat);
      sprite.position.set(0, size / 2 + 0.24, 0);
      sprite.scale.set(0.75, 0.22, 1.0);
      markerGroup.add(sprite);

      this.markersGroup.add(markerGroup);
    }
  }

  fitBounds(bounds) {
    if (!this.path.length && !this.markers.length) return;

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const p of this.path) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
      const z = p.z !== undefined ? p.z : 1.15;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
    for (const m of this.markers) {
      if (m.x < minX) minX = m.x;
      if (m.x > maxX) maxX = m.x;
      if (m.y < minY) minY = m.y;
      if (m.y > maxY) maxY = m.y;
      const z = m.z !== undefined ? m.z : 1.25;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }

    if (!isFinite(minX)) { minX = -3; maxX = 3; minY = -3; maxY = 3; minZ = 0.5; maxZ = 2.0; }

    const center = this.slamToThree(
      (minX + maxX) / 2,
      (minY + maxY) / 2,
      (minZ + maxZ) / 2
    );
    this.orbit.target.copy(center);

    const spanX = Math.max(3.0, maxX - minX);
    const spanY = Math.max(3.0, maxY - minY);
    const spanZ = Math.max(2.0, maxZ - minZ);
    const maxSpan = Math.max(spanX, spanY, spanZ);

    this.orbit.radius = Math.max(4.5, maxSpan * 1.55);
    this.updateCameraOrbit();
  }

  setPosition(pos, timeSeconds = 0.0) {
    this.currentPos = pos;
    const THREE = window.THREE;
    const pz = (pos.z !== undefined && !isNaN(pos.z)) ? pos.z : 1.15;

    // 1. Move mini 3D Phone & Frustum in space
    const threePos = this.slamToThree(pos.x, pos.y, pz);
    this.phoneMesh.position.copy(threePos);

    // 2. Position Floor Reticle and Drop Line directly below phone
    if (this.floorReticle) {
      this.floorReticle.position.set(threePos.x, 0.02, threePos.z);
    }
    if (this.phoneDropLine) {
      const linePositions = new Float32Array([
        threePos.x, threePos.y, threePos.z,
        threePos.x, 0.02, threePos.z
      ]);
      this.phoneDropLine.geometry.setAttribute('position', new THREE.BufferAttribute(linePositions, 3));
      this.phoneDropLine.computeLineDistances();
    }

    // 3. Rotate Phone with Quaternion or Heading
    if (pos.quat && pos.quat.length >= 4) {
      const q = pos.quat;
      this.phoneMesh.quaternion.set(q[0], q[2], -q[1], q[3]);
    } else if (pos.heading !== undefined) {
      this.phoneMesh.rotation.set(0, -pos.heading * Math.PI / 180, 0);
    }

    // 4. Render 3D Laser Sighting Rays to nearby visible markers
    this.laserRaysGroup.clear();
    for (const m of this.markers) {
      const mz = (m.z !== undefined && !isNaN(m.z)) ? m.z : 1.25;
      const mPos = this.slamToThree(m.x, m.y, mz);
      const dist = threePos.distanceTo(mPos);
      if (dist < 6.5) {
        const rayGeo = new THREE.BufferGeometry().setFromPoints([threePos, mPos]);
        const rayMat = new THREE.LineBasicMaterial({ color: 0xfacc15, transparent: true, opacity: 0.8 });
        const ray = new THREE.Line(rayGeo, rayMat);
        this.laserRaysGroup.add(ray);
      }
    }

    // 5. Render 3D Particle Cloud near this timestamp
    this.render3DParticles(timeSeconds, threePos);

    // Follow Phone Camera mode
    if (this.followPhone) {
      this.orbit.target.copy(threePos);
      this.updateCameraOrbit();
    }
  }

  render3DParticles(timeSeconds, centerPos) {
    const THREE = window.THREE;
    this.particlesGroup.clear();
    if (!this.showParticles || !this.particleCloud || !this.particleCloud.length) return;

    let closest = this.particleCloud[0];
    let minDt = Math.abs(closest.time_s - timeSeconds);
    for (let i = 1; i < this.particleCloud.length; i++) {
      const dt = Math.abs(this.particleCloud[i].time_s - timeSeconds);
      if (dt < minDt) { minDt = dt; closest = this.particleCloud[i]; }
    }

    const parts = closest.particles || [];
    if (!parts.length) return;

    const vertices = [];
    const colors = [];
    const cColor = new THREE.Color(0x38bdf8);

    for (const p of parts) {
      const pz = p.z !== undefined ? p.z : (centerPos.y + (Math.random() - 0.5) * 0.12);
      const p3 = this.slamToThree(p.x, p.y, pz);
      vertices.push(p3.x, p3.y, p3.z);
      colors.push(cColor.r, cColor.g, cColor.b);
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));

    const mat = new THREE.PointsMaterial({
      size: 0.08,
      vertexColors: true,
      transparent: true,
      opacity: 0.65
    });

    const pointCloud = new THREE.Points(geo, mat);
    this.particlesGroup.add(pointCloud);
  }

  setViewPreset(preset) {
    if (preset === 'perspective') {
      this.orbit.theta = Math.PI / 4;
      this.orbit.phi = Math.PI / 3.0; // 60 deg elevation
      this.followPhone = false;
    } else if (preset === 'top') {
      this.orbit.theta = 0;
      this.orbit.phi = 0.04; // Straight down
      this.followPhone = false;
    } else if (preset === 'side') {
      this.orbit.theta = Math.PI / 2;
      this.orbit.phi = Math.PI / 2 - 0.04; // Horizontal side view to inspect height profile
      this.followPhone = false;
    } else if (preset === 'follow') {
      this.followPhone = !this.followPhone;
    }
    this.updateCameraOrbit();
  }

  animate() {
    requestAnimationFrame(() => this.animate());

    // Auto-detect container dimension changes (e.g. when switched from hidden tab to visible)
    if (this.canvas && this.canvas.clientWidth > 20 && this.canvas.clientHeight > 20) {
      if (this.renderer && (this.canvas.width !== this.canvas.clientWidth || isNaN(this.camera.aspect))) {
        this.resize();
      }
    }

    if (this.renderer && this.scene && this.camera && !isNaN(this.camera.aspect)) {
      this.renderer.render(this.scene, this.camera);
    }
  }
}

window.Slam3DView = Slam3DView;

/**
 * OnePlus 12R 3D Digital Twin Attitude & Orientation Renderer
 * Uses Three.js when available, with a resilient 3D Canvas Fallback.
 */
class PhoneTwin {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.useThree = typeof window.THREE !== 'undefined';
    this.currentQuat = [0, 0, 0, 1];
    this.currentEuler = { pitch: 0, roll: 0, yaw: 0 };
    
    if (this.useThree) {
      this.initThree();
    } else {
      this.initCanvasFallback();
    }
  }

  initThree() {
    const THREE = window.THREE;
    const w = this.canvas.clientWidth || 400;
    const h = this.canvas.clientHeight || 380;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, w / h, 0.1, 100);
    this.camera.position.set(0, 0.5, 3.2);

    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: true });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

    // Lights
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.7);
    this.scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0x00f2fe, 1.2);
    dirLight1.position.set(3, 5, 4);
    this.scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0xeb0028, 0.6);
    dirLight2.position.set(-3, -3, -2);
    this.scene.add(dirLight2);

    // Grid Floor
    const grid = new THREE.GridHelper(4, 16, 0x00f2fe, 0x1e293b);
    grid.position.y = -1.0;
    this.scene.add(grid);

    // Root Orientation Container
    this.phoneContainer = new THREE.Group();
    this.scene.add(this.phoneContainer);

    // Phone Body (OnePlus 12R proportions: ~75mm x 163mm x 8.8mm => 0.75 x 1.63 x 0.09)
    const phoneW = 0.8;
    const phoneH = 1.7;
    const phoneD = 0.08;

    const bodyGeo = new THREE.BoxGeometry(phoneW, phoneH, phoneD);
    const bodyMat = new THREE.MeshStandardMaterial({
      color: 0x1e2638,
      metalness: 0.8,
      roughness: 0.2
    });
    const phoneBody = new THREE.Mesh(bodyGeo, bodyMat);
    this.phoneContainer.add(phoneBody);

    // Screen (Front Glass)
    const screenGeo = new THREE.PlaneGeometry(phoneW * 0.94, phoneH * 0.96);
    const screenMat = new THREE.MeshBasicMaterial({ color: 0x070b14 });
    const screen = new THREE.Mesh(screenGeo, screenMat);
    screen.position.z = phoneD / 2 + 0.002;
    this.phoneContainer.add(screen);

    // Circular Rear Camera Island (Iconic OnePlus 12R round camera bump)
    const camRingGeo = new THREE.CylinderGeometry(0.24, 0.24, 0.04, 32);
    const camRingMat = new THREE.MeshStandardMaterial({
      color: 0x0a0f1d,
      metalness: 0.9,
      roughness: 0.1
    });
    const camRing = new THREE.Mesh(camRingGeo, camRingMat);
    camRing.rotation.x = Math.PI / 2;
    camRing.position.set(-0.12, 0.42, -phoneD / 2 - 0.02);
    this.phoneContainer.add(camRing);

    // Lenses on island
    const lensGeo = new THREE.CylinderGeometry(0.06, 0.06, 0.045, 16);
    const lensMat = new THREE.MeshStandardMaterial({ color: 0x000000, metalness: 0.95, roughness: 0.05 });
    
    const lens1 = new THREE.Mesh(lensGeo, lensMat);
    lens1.rotation.x = Math.PI / 2;
    lens1.position.set(-0.18, 0.48, -phoneD / 2 - 0.025);
    this.phoneContainer.add(lens1);

    const lens2 = new THREE.Mesh(lensGeo, lensMat);
    lens2.rotation.x = Math.PI / 2;
    lens2.position.set(-0.06, 0.48, -phoneD / 2 - 0.025);
    this.phoneContainer.add(lens2);

    const lens3 = new THREE.Mesh(lensGeo, lensMat);
    lens3.rotation.x = Math.PI / 2;
    lens3.position.set(-0.12, 0.36, -phoneD / 2 - 0.025);
    this.phoneContainer.add(lens3);

    // Coordinate Axes (X: Red, Y: Green, Z: Blue)
    const axes = new THREE.AxesHelper(1.2);
    this.phoneContainer.add(axes);

    // Interactive Drag to Rotate Camera View
    this.isDragging = false;
    this.prevMouse = { x: 0, y: 0 };
    this.cameraRot = { x: 0, y: 0 };

    this.canvas.addEventListener('mousedown', (e) => {
      this.isDragging = true;
      this.prevMouse = { x: e.clientX, y: e.clientY };
    });

    window.addEventListener('mouseup', () => { this.isDragging = false; });
    this.canvas.addEventListener('mousemove', (e) => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.prevMouse.x;
      const dy = e.clientY - this.prevMouse.y;
      this.cameraRot.y += dx * 0.01;
      this.cameraRot.x += dy * 0.01;
      this.cameraRot.x = Math.max(-Math.PI/3, Math.min(Math.PI/3, this.cameraRot.x));
      this.prevMouse = { x: e.clientX, y: e.clientY };
      this.updateCameraPos();
    });

    // Resize handler
    window.addEventListener('resize', () => {
      const nw = this.canvas.clientWidth;
      const nh = this.canvas.clientHeight;
      if (nw && nh) {
        this.camera.aspect = nw / nh;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(nw, nh);
      }
    });

    this.renderLoop();
  }

  updateCameraPos() {
    const dist = 3.2;
    this.camera.position.x = dist * Math.sin(this.cameraRot.y) * Math.cos(this.cameraRot.x);
    this.camera.position.y = dist * Math.sin(this.cameraRot.x) + 0.3;
    this.camera.position.z = dist * Math.cos(this.cameraRot.y) * Math.cos(this.cameraRot.x);
    this.camera.lookAt(0, 0, 0);
  }

  renderLoop() {
    requestAnimationFrame(() => this.renderLoop());
    if (this.useThree && this.renderer) {
      this.renderer.render(this.scene, this.camera);
    }
  }

  setOrientation(quat, euler) {
    this.currentQuat = quat || [0, 0, 0, 1];
    this.currentEuler = euler || { pitch: 0, roll: 0, yaw: 0 };

    // Update overlay attitude numbers
    const rollEl = document.getElementById('valRoll');
    const pitchEl = document.getElementById('valPitch');
    const yawEl = document.getElementById('valYaw');
    if (rollEl) rollEl.textContent = (this.currentEuler.roll || 0).toFixed(1) + '°';
    if (pitchEl) pitchEl.textContent = (this.currentEuler.pitch || 0).toFixed(1) + '°';
    if (yawEl) yawEl.textContent = (this.currentEuler.yaw || 0).toFixed(1) + '°';

    if (this.useThree && this.phoneContainer) {
      // In Android coordinate frame:
      // x: right, y: up, z: out of screen
      // Three.js quaternion: (qx, qy, qz, qw)
      const q = new THREE.Quaternion(this.currentQuat[0], this.currentQuat[1], this.currentQuat[2], this.currentQuat[3]);
      this.phoneContainer.quaternion.copy(q);
    } else {
      this.drawCanvasFallback();
    }
  }

  // --- 2D/3D Wireframe Canvas Fallback (if Three.js is not loaded) ---
  initCanvasFallback() {
    this.ctx = this.canvas.getContext('2d');
    this.drawCanvasFallback();
  }

  drawCanvasFallback() {
    if (!this.ctx) return;
    const ctx = this.ctx;
    const w = this.canvas.width = this.canvas.clientWidth || 400;
    const h = this.canvas.height = this.canvas.clientHeight || 380;

    ctx.fillStyle = '#090e1a';
    ctx.fillRect(0, 0, w, h);

    const cx = w / 2;
    const cy = h / 2;
    const p = (this.currentEuler.pitch || 0) * Math.PI / 180;
    const r = (this.currentEuler.roll || 0) * Math.PI / 180;

    // Artificial horizon circle
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(r);

    // Sky / Ground split
    ctx.beginPath();
    ctx.arc(0, 0, 110, 0, Math.PI * 2);
    ctx.clip();

    ctx.fillStyle = '#0369a1';
    ctx.fillRect(-120, -120 + p * 2, 240, 120);

    ctx.fillStyle = '#854d0e';
    ctx.fillRect(-120, p * 2, 240, 120);

    // Horizon line
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(-110, p * 2);
    ctx.lineTo(110, p * 2);
    ctx.stroke();

    ctx.restore();

    // Border
    ctx.strokeStyle = '#00f2fe';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, 110, 0, Math.PI * 2);
    ctx.stroke();

    // Center Crosshair
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(cx - 30, cy);
    ctx.lineTo(cx - 10, cy);
    ctx.moveTo(cx + 10, cy);
    ctx.lineTo(cx + 30, cy);
    ctx.moveTo(cx, cy - 10);
    ctx.lineTo(cx, cy + 10);
    ctx.stroke();
  }
}

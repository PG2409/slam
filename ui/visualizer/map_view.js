/**
 * Google Maps-Style 2D Indoor Visual-Inertial ArUco SLAM & Particle Filter Map Studio.
 * Renders real-time location pin, directional heading cone, particle cloud distribution,
 * detected ArUco landmarks, baseline drift comparison, and multi-hypothesis SLAM trajectories.
 */

class Map2DView {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas.getContext('2d');
    
    // View Transform
    this.scale = 22.0; // pixels per meter
    this.pan = { x: 0, y: 0 };
    this.isDragging = false;
    this.prevMouse = { x: 0, y: 0 };
    
    // Path & Location State
    this.path = []; // Primary SLAM waypoints [{ time_s, x, y, heading, speed, sigma_x, sigma_y }]
    this.baselinePath = []; // Unconstrained baseline dead reckoning [{ time_s, x, y, heading }]
    this.msckfPath = []; // MSCKF smoothed path
    this.markers = []; // Detected ArUco landmarks [{ id, x, y, z, type, confidence }]
    this.particleCloud = []; // Time-series snapshots of particle cloud [{ time_s, particles: [{x, y, w}] }]
    this.activeParticles = []; // Particles for current time slice
    this.currentPos = { x: 0.0, y: 0.0, heading: 0.0, speed: 0.0, sigma_x: 0.05, sigma_y: 0.05 };
    this.totalDistance = 0.0;
    this.totalSteps = 0;
    
    // Layer visibility toggles
    this.showParticles = true;
    this.showBaseline = true;
    this.showMarkers = true;
    this.showRays = true;
    
    // Pulse animation phase
    this.pulsePhase = 0.0;
    
    this.initEvents();
    this.resize();
    this.animate();
  }

  initEvents() {
    window.addEventListener('resize', () => this.resize());
    
    // Drag to Pan
    this.canvas.addEventListener('mousedown', (e) => {
      this.isDragging = true;
      this.prevMouse = { x: e.clientX, y: e.clientY };
    });
    
    window.addEventListener('mouseup', () => { this.isDragging = false; });
    this.canvas.addEventListener('mousemove', (e) => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.prevMouse.x;
      const dy = e.clientY - this.prevMouse.y;
      this.pan.x += dx;
      this.pan.y += dy;
      this.prevMouse = { x: e.clientX, y: e.clientY };
    });
    
    // Mouse Wheel to Zoom
    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const zoomFactor = e.deltaY < 0 ? 1.15 : 0.87;
      const mouseX = e.offsetX;
      const mouseY = e.offsetY;
      
      this.pan.x = mouseX - (mouseX - this.pan.x) * zoomFactor;
      this.pan.y = mouseY - (mouseY - this.pan.y) * zoomFactor;
      this.scale = Math.max(4.0, Math.min(120.0, this.scale * zoomFactor));
    });

    // Control buttons
    const zoomInBtn = document.getElementById('mapZoomIn');
    const zoomOutBtn = document.getElementById('mapZoomOut');
    const centerBtn = document.getElementById('mapCenter');
    const resetBtn = document.getElementById('mapReset');

    if (zoomInBtn) zoomInBtn.onclick = () => { this.scale = Math.min(120, this.scale * 1.25); };
    if (zoomOutBtn) zoomOutBtn.onclick = () => { this.scale = Math.max(4, this.scale * 0.8); };
    if (centerBtn) centerBtn.onclick = () => this.centerOnPin();
    if (resetBtn) resetBtn.onclick = () => this.fitBounds();
  }

  resize() {
    if (!this.canvas) return;
    this.canvas.width = this.canvas.clientWidth;
    this.canvas.height = this.canvas.clientHeight;
    if (this.pan.x === 0 && this.pan.y === 0) {
      this.pan.x = this.canvas.width / 2;
      this.pan.y = this.canvas.height / 2;
    }
  }

  setTrajectory(data) {
    this.path = data.waypoints || [];
    this.baselinePath = data.baseline_waypoints || [];
    this.msckfPath = data.msckf_waypoints || [];
    this.markers = data.markers || [];
    this.particleCloud = data.particle_cloud || [];
    this.totalDistance = data.total_distance_m || 0.0;
    this.totalSteps = data.total_steps || 0;
    this.activeParticles = (this.particleCloud.length > 0) ? (this.particleCloud[0].particles || []) : [];
    this.fitBounds(data.bounds);
  }

  fitBounds(bounds) {
    const allPoints = [...this.path, ...this.markers];
    if (!allPoints.length) return;
    const w = this.canvas.width;
    const h = this.canvas.height;
    
    const xs = allPoints.map(p => p.x);
    const ys = allPoints.map(p => p.y);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    
    const spanX = Math.max(4.0, maxX - minX);
    const spanY = Math.max(4.0, maxY - minY);
    
    this.scale = Math.min(w / (spanX * 1.45), h / (spanY * 1.45), 55.0);
    const midX = (minX + maxX) / 2;
    const midY = (minY + maxY) / 2;
    
    this.pan.x = w / 2 - midX * this.scale;
    this.pan.y = h / 2 + midY * this.scale;
  }

  centerOnPin() {
    const w = this.canvas.width;
    const h = this.canvas.height;
    this.pan.x = w / 2 - this.currentPos.x * this.scale;
    this.pan.y = h / 2 + this.currentPos.y * this.scale;
  }

  setPosition(pos, timeSeconds = 0.0) {
    this.currentPos = pos;
    
    // Find active particle cloud snapshot near this time
    if (this.particleCloud && this.particleCloud.length > 0) {
      let closest = this.particleCloud[0];
      let minDt = Math.abs(closest.time_s - timeSeconds);
      for (let i = 1; i < this.particleCloud.length; i++) {
        const dt = Math.abs(this.particleCloud[i].time_s - timeSeconds);
        if (dt < minDt) {
          minDt = dt;
          closest = this.particleCloud[i];
        }
      }
      this.activeParticles = closest.particles || [];
    }

    // Update live HUD badges
    const distEl = document.getElementById('mapDistance');
    const headEl = document.getElementById('mapHeading');
    const stepEl = document.getElementById('mapSteps');
    const coordEl = document.getElementById('mapCoords');
    
    if (distEl) distEl.textContent = `${this.totalDistance.toFixed(1)} m`;
    if (headEl) headEl.textContent = `${Math.round(pos.heading)}° ${this.cardinalDirection(pos.heading)}`;
    if (stepEl) stepEl.textContent = `${this.totalSteps} steps`;
    if (coordEl) coordEl.textContent = `X: ${pos.x >= 0 ? '+' : ''}${pos.x.toFixed(2)}m, Y: ${pos.y >= 0 ? '+' : ''}${pos.y.toFixed(2)}m`;
  }

  cardinalDirection(deg) {
    deg = (deg % 360 + 360) % 360;
    const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
    return dirs[Math.round(deg / 45) % 8];
  }

  animate() {
    requestAnimationFrame(() => this.animate());
    this.pulsePhase = (this.pulsePhase + 0.03) % (Math.PI * 2);
    this.render();
  }

  toScreen(x, y) {
    return {
      x: this.pan.x + x * this.scale,
      y: this.pan.y - y * this.scale
    };
  }

  render() {
    if (!this.ctx) return;
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;

    // Dark Google Maps / Blueprint Canvas
    ctx.fillStyle = '#080c16';
    ctx.fillRect(0, 0, w, h);

    // 1. Metric Coordinate Grid Lines
    const stepMeters = this.scale > 30 ? 2.0 : (this.scale > 12 ? 5.0 : 10.0);
    const stepPx = stepMeters * this.scale;
    
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
    ctx.lineWidth = 1;
    
    const startX = this.pan.x % stepPx;
    for (let x = startX; x < w; x += stepPx) {
      ctx.beginPath();
      ctx.moveTo(x, 0); ctx.lineTo(x, h);
      ctx.stroke();
    }
    
    const startY = this.pan.y % stepPx;
    for (let y = startY; y < h; y += stepPx) {
      ctx.beginPath();
      ctx.moveTo(0, y); ctx.lineTo(w, y);
      ctx.stroke();
    }

    // Origin Axes
    const origin = this.toScreen(0, 0);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(origin.x, 0); ctx.lineTo(origin.x, h);
    ctx.moveTo(0, origin.y); ctx.lineTo(w, origin.y);
    ctx.stroke();

    // 2. Baseline Trajectory (Dead Reckoning without ArUco Markers - Crimson Dashed)
    if (this.showBaseline && this.baselinePath.length > 1) {
      ctx.save();
      ctx.strokeStyle = 'rgba(244, 63, 94, 0.65)';
      ctx.lineWidth = 2.0;
      ctx.setLineDash([6, 6]);
      ctx.beginPath();
      const bp0 = this.toScreen(this.baselinePath[0].x, this.baselinePath[0].y);
      ctx.moveTo(bp0.x, bp0.y);
      for (let i = 1; i < this.baselinePath.length; i++) {
        const bp = this.toScreen(this.baselinePath[i].x, this.baselinePath[i].y);
        ctx.lineTo(bp.x, bp.y);
      }
      ctx.stroke();
      ctx.restore();

      // Baseline endpoint flag
      if (this.baselinePath.length > 5) {
        const bLast = this.baselinePath[this.baselinePath.length - 1];
        const bpEnd = this.toScreen(bLast.x, bLast.y);
        ctx.fillStyle = 'rgba(244, 63, 94, 0.85)';
        ctx.font = '10px monospace';
        ctx.fillText(`⚠️ Baseline Drift (${Math.hypot(bLast.x, bLast.y).toFixed(2)}m)`, bpEnd.x + 8, bpEnd.y + 12);
      }
    }

    // 3. Primary SLAM Trajectory (ArUco Rao-Blackwellized Particle Filter / MSCKF - Sapphire Cyan)
    if (this.path.length > 1) {
      // Glow underlay
      ctx.strokeStyle = 'rgba(0, 242, 254, 0.18)';
      ctx.lineWidth = 9;
      ctx.beginPath();
      let p0 = this.toScreen(this.path[0].x, this.path[0].y);
      ctx.moveTo(p0.x, p0.y);
      for (let i = 1; i < this.path.length; i++) {
        let p = this.toScreen(this.path[i].x, this.path[i].y);
        ctx.lineTo(p.x, p.y);
      }
      ctx.stroke();

      // Sharp Core Line
      ctx.strokeStyle = '#00f2fe';
      ctx.lineWidth = 3.2;
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      for (let i = 1; i < this.path.length; i++) {
        let p = this.toScreen(this.path[i].x, this.path[i].y);
        ctx.lineTo(p.x, p.y);
      }
      ctx.stroke();

      // Start Marker Flag (0, 0)
      ctx.fillStyle = '#10b981';
      ctx.beginPath();
      ctx.arc(p0.x, p0.y, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = '#10b981';
      ctx.font = 'bold 11px monospace';
      ctx.fillText('🚩 Start (Room)', p0.x + 9, p0.y - 6);

      // Return Endpoint Flag
      if (this.path.length > 5) {
        let pEnd = this.toScreen(this.path[this.path.length - 1].x, this.path[this.path.length - 1].y);
        ctx.fillStyle = '#06b6d4';
        ctx.beginPath();
        ctx.arc(pEnd.x, pEnd.y, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.fillStyle = '#06b6d4';
        ctx.font = 'bold 11px monospace';
        ctx.fillText('🏁 Return (Room)', pEnd.x + 9, pEnd.y - 6);
      }
    }

    // 4. ArUco Landmark Anchors (Surveyed / Mapped Markers)
    if (this.showMarkers && this.markers.length > 0) {
      for (const m of this.markers) {
        const sm = this.toScreen(m.x, m.y);
        const curScr = this.toScreen(this.currentPos.x, this.currentPos.y);
        
        // Sighting Ray from camera to marker if within ~5m
        const distToMarker = Math.hypot(m.x - this.currentPos.x, m.y - this.currentPos.y);
        if (this.showRays && distToMarker < 5.5) {
          ctx.save();
          ctx.strokeStyle = 'rgba(250, 204, 21, 0.4)';
          ctx.lineWidth = 1.2;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(curScr.x, curScr.y);
          ctx.lineTo(sm.x, sm.y);
          ctx.stroke();
          ctx.restore();
        }

        // Fiducial Square
        const sqSize = 18;
        ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
        ctx.fillRect(sm.x - sqSize / 2, sm.y - sqSize / 2, sqSize, sqSize);
        ctx.strokeStyle = '#facc15'; // Neon Gold border
        ctx.lineWidth = 2.0;
        ctx.strokeRect(sm.x - sqSize / 2, sm.y - sqSize / 2, sqSize, sqSize);

        // Marker Inner Grid
        ctx.fillStyle = '#facc15';
        ctx.fillRect(sm.x - 3, sm.y - 3, 6, 6);

        // Marker Badge Label
        ctx.fillStyle = '#facc15';
        ctx.font = 'bold 11px monospace';
        ctx.fillText(`🏷️ M${m.id}`, sm.x + 12, sm.y + 4);
      }
    }

    // 5. Dynamic Particle Cloud Distribution (Rao-Blackwellized Belief)
    if (this.showParticles && this.activeParticles.length > 0) {
      ctx.save();
      for (const p of this.activeParticles) {
        const sp = this.toScreen(p.x, p.y);
        const alpha = Math.min(0.85, Math.max(0.15, p.w * 50.0));
        ctx.fillStyle = `rgba(56, 189, 248, ${alpha})`;
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 6. User Location Pin, Directional Cone, and Uncertainty Ellipse
    const cur = this.toScreen(this.currentPos.x, this.currentPos.y);
    const headingRad = (this.currentPos.heading || 0) * Math.PI / 180;

    // Uncertainty Ellipse (Covariance)
    const sigX = Math.max(0.04, this.currentPos.sigma_x || 0.05) * this.scale;
    const sigY = Math.max(0.04, this.currentPos.sigma_y || 0.05) * this.scale;
    ctx.save();
    ctx.strokeStyle = 'rgba(14, 165, 233, 0.35)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.ellipse(cur.x, cur.y, sigX * 2, sigY * 2, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    // Directional Flashlight Cone (60 degrees)
    const coneAngle = Math.PI / 3;
    const coneLen = 70;
    const dirAngle = -headingRad + Math.PI / 2;

    ctx.save();
    ctx.translate(cur.x, cur.y);
    ctx.rotate(dirAngle);

    const grad = ctx.createRadialGradient(0, 0, 5, 0, 0, coneLen);
    grad.addColorStop(0, 'rgba(56, 189, 248, 0.55)');
    grad.addColorStop(0.7, 'rgba(14, 165, 233, 0.18)');
    grad.addColorStop(1, 'transparent');

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.arc(0, 0, coneLen, -coneAngle / 2, coneAngle / 2);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // Pulsing Radar Ring
    const pulseR = 10 + (Math.sin(this.pulsePhase) + 1) * 8;
    const pulseAlpha = 0.5 - (pulseR - 10) / 24;
    ctx.fillStyle = `rgba(37, 99, 235, ${Math.max(0, pulseAlpha)})`;
    ctx.beginPath();
    ctx.arc(cur.x, cur.y, pulseR, 0, Math.PI * 2);
    ctx.fill();

    // Google Maps Royal Blue Pin
    ctx.fillStyle = '#2563eb';
    ctx.beginPath();
    ctx.arc(cur.x, cur.y, 8, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(cur.x, cur.y, 8, 0, Math.PI * 2);
    ctx.stroke();

    // 7. Map Scale Bar
    const scaleLenMeters = stepMeters;
    const scaleLenPx = scaleLenMeters * this.scale;
    const sbX = 20, sbY = h - 25;

    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(sbX, sbY - 5); ctx.lineTo(sbX, sbY);
    ctx.lineTo(sbX + scaleLenPx, sbY); ctx.lineTo(sbX + scaleLenPx, sbY - 5);
    ctx.stroke();

    ctx.fillStyle = '#e2e8f0';
    ctx.font = '11px monospace';
    ctx.fillText(`${scaleLenMeters} m`, sbX + scaleLenPx / 2 - 10, sbY - 8);

    // 8. Compass Rose
    const cpX = w - 40, cpY = 40;
    ctx.save();
    ctx.translate(cpX, cpY);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.75)';
    ctx.beginPath();
    ctx.arc(0, 0, 20, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = '#ef4444';
    ctx.beginPath();
    ctx.moveTo(0, -14); ctx.lineTo(-4, 2); ctx.lineTo(4, 2); ctx.closePath();
    ctx.fill();

    ctx.fillStyle = '#94a3b8';
    ctx.beginPath();
    ctx.moveTo(0, 14); ctx.lineTo(-4, -2); ctx.lineTo(4, -2); ctx.closePath();
    ctx.fill();

    ctx.fillStyle = '#fff';
    ctx.font = 'bold 9px sans-serif';
    ctx.fillText('N', -3, -16);
    ctx.restore();
  }
}

window.Map2DView = Map2DView;

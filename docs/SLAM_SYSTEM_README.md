# Visual-Inertial SLAM with Fiducial Landmark Anchors
**Course:** IE415: Control of Autonomous Systems  
**Project:** Visual-Inertial SLAM with Fiducial Landmark Anchors  
**Semester Project Handout Implementation**

---

## 1. Executive Summary
This project implements a complete, end-to-end visual-inertial indoor localization and mapping system that estimates the continuous trajectory of a sensing platform, constructs a persistent 3D map of ArUco fiducial landmarks, corrects long-term dead-reckoning drift via loop closures, and visualizes the reconstructed environment in a real-time interactive 3D web dashboard.

The system strictly adheres to all specifications from the **IE415 Course Project Handout**, providing:
- **Tightly Coupled State Estimation:** 15-DoF Error-State Kalman Filter (ES-EKF) fusing 100 Hz IMU propagation, monocular visual odometry, and 6-DoF ArUco landmark/anchor updates.
- **Marker Roles:** Dynamic Landmark Discovery, Global Anchor Attachment, Loop-Closure Optimization, and Multi-Run Relocalization.
- **Continuous Dead-Reckoning:** Trajectory estimation continues smoothly when markers are lost (tested via Marker-Loss Path).
- **All 5 Experimental Regimes:** Simple Path, Marker-Loss Path, Closed-Loop Path, Repeat Run, and Difficult Condition.
- **Rigorous Quantitative Evaluation:** ATE RMSE, Endpoint Drift, Drift per Metre, Loop-Closure Residuals, Processing FPS, and direct comparisons against a VIO-only Baseline.

---

## 2. Directory Layout
```
slam_system/
├── core/
│   ├── calibration.py          # Camera intrinsics K, distortion D, and camera-IMU extrinsics
│   ├── aruco_tracker.py        # OpenCV ArUco detector and solvePnP 6-DoF pose estimation
│   ├── visual_odometry.py      # KLT optical flow tracker & Essential matrix relative motion
│   ├── inertial_propagator.py  # High-rate 15-state IMU propagation & error covariance
│   ├── map_manager.py          # Persistent 3D landmark/anchor manager & JSON serialization
│   ├── vi_slam_estimator.py    # ES-EKF sensor fusion & pose-graph optimizer
│   └── pipeline.py             # High-level coordinator executing Proposed SLAM vs Baseline
├── scenarios/
│   └── dataset_generator.py    # Realistic multi-scenario synthesizer for all 5 PDF experiments
├── evaluation/
│   └── metrics.py              # Quantitative evaluation engine (ATE, endpoint drift, heading)
├── web/
│   ├── index.html              # Modern glassmorphism UI & Three.js 3D viewport
│   ├── style.css               # Design system, Outfit/Inter typography, neon accents
│   └── app.js                  # Three.js 3D rendering & WebSocket live telemetry client
├── data/
│   ├── aruco_markers/          # Printable high-resolution ArUco marker PNGs
│   ├── maps/                   # Saved landmark maps for relocalization runs
│   └── benchmark_results.json  # Comprehensive quantitative benchmark logs
├── tests/
│   └── test_slam_pipeline.py   # Automated pytest integration test suite
├── server.py                   # FastAPI & WebSocket backend server
├── cli.py                      # Command-line interface for batch benchmarking
├── Start-System.ps1            # One-click PowerShell launcher (starts server + opens browser)
├── Start-System.bat            # One-click Windows batch launcher
├── PROPOSAL.md                 # Deliverable 1: Proposal, Architecture, and Milestone Roadmap
├── SYSTEM_DESIGN.md            # Deliverable 2: Architecture, Coordinate Frames, Formulations
└── README.md                   # Deliverable 4: Build, Reproduction, and Usage Guide
```

---

## 3. Quick-Start Instructions

### Option A: One-Click Launcher (Recommended)
Double-click `Start-System.bat` or run in PowerShell:
```powershell
.\Start-System.ps1
```
This automatically launches the FastAPI/WebSocket backend and opens the interactive 3D visualizer at `http://localhost:8000`.

### Option B: Manual Launch
1. Ensure dependencies are installed:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the backend server:
   ```bash
   python server.py
   ```
3. Open your browser and navigate to:
   ```
   http://localhost:8000
   ```

---

## 4. Automated Testing & Verification
Run the automated pytest test suite to verify all mathematical and algorithmic modules:
```bash
python -m pytest tests/test_slam_pipeline.py -v
```
All 5 tests (projection, ArUco solvePnP, IMU propagation, map management, and closed-loop estimation accuracy) execute in under 5 seconds.

---

## 5. Quantitative Benchmarking & Course Evaluation
To run the automated benchmark comparing Proposed Visual-Inertial ArUco SLAM against the Baseline across all 5 course scenarios:
```bash
python cli.py benchmark --scenario all
```
To generate printable high-res ArUco markers for a physical room setup:
```bash
python cli.py generate-markers --count 10
```

---

## 6. Deliverable Compliance Matrix

| Handout Section | Requirement | Implementation Location |
| :--- | :--- | :--- |
| **Section 5** | Mathematical formulation ($x_k = [p, v, q, b_a, b_\omega]^T$, $^{C_k}T_{M_i}$) | [`core/inertial_propagator.py`](file:///c:/onep/new/a1/slam_system/core/inertial_propagator.py), [`core/vi_slam_estimator.py`](file:///c:/onep/new/a1/slam_system/core/vi_slam_estimator.py) |
| **Section 6** | Continuous trajectory during marker-loss | [`core/visual_odometry.py`](file:///c:/onep/new/a1/slam_system/core/visual_odometry.py) & Marker-Loss Path Scenario |
| **Section 6** | Comparison against at least one baseline | Dual-mode pipeline evaluating Proposed SLAM vs VIO-only Baseline |
| **Section 7** | Expected user-facing build & diagnostics | Modern 3D Three.js dashboard in [`web/`](file:///c:/onep/new/a1/slam_system/web/) and [`server.py`](file:///c:/onep/new/a1/slam_system/server.py) |
| **Section 8** | 5 Mandated Experiments | [`scenarios/dataset_generator.py`](file:///c:/onep/new/a1/slam_system/scenarios/dataset_generator.py) (Simple, Marker-Loss, Closed-Loop, Repeat, Difficult) |
| **Section 9** | Evaluation Metrics ($e_p(k)$, ATE RMSE, Endpoint drift) | [`evaluation/metrics.py`](file:///c:/onep/new/a1/slam_system/evaluation/metrics.py) & [`cli.py`](file:///c:/onep/new/a1/slam_system/cli.py) |
| **Section 11** | Deliverables (Proposal, Design Doc, Prototype, Tests) | `PROPOSAL.md`, `SYSTEM_DESIGN.md`, `README.md`, `tests/` |

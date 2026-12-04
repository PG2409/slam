# Visual-Inertial SLAM & Multi-Sensor Autonomous Platform
**Course:** IE415: Control of Autonomous Systems  
**Project:** Visual-Inertial SLAM with Fiducial Landmark Anchors  
**Status:** Clean, Modular, Production-Grade Architecture

---

## 1. Executive Summary
This repository contains a complete, production-grade visual-inertial 3D localization, mapping, and sensor telemetry system. It integrates high-rate IMU propagation, monocular visual odometry, and 6-DoF ArUco fiducial landmark updates within tightly coupled state estimators (15-state Error-State EKF, Multi-State Constraint Kalman Filter, and Rao-Blackwellized Particle Filter).

The codebase has been refactored and consolidated from fragmented sub-trees into a single modular architecture adhering to production engineering standards with **zero functionality loss** and **100% test pass rate (34/34 tests passing)**.

---

## 2. Modular Architecture Directory Tree

```
a1/
├── core/                       # Central SLAM engine, graph optimizer, calibration, & geometry
│   ├── calibration.py          # Camera intrinsics (K, D), IMU extrinsics (T_BC), & optimization
│   ├── map_manager.py          # Persistent 3D landmark & anchor manager (JSON serialization)
│   ├── pipeline.py             # Dual-mode SLAMPipeline coordinator (Proposed SLAM vs Baseline)
│   ├── replay_engine.py        # Timestamped dataset replay engine with smoothing & loops
│   ├── graph.py                # Pose graph SLAM & windowed factor graph smoother
│   ├── loops.py                # Visual loop-closure detection & geometric verification
│   ├── geometry.py             # SE(3)/SO(3) Lie algebra, quaternions, exp/log maps
│   ├── preintegration.py       # On-manifold IMU preintegration & covariance
│   ├── health.py               # Real-time sensor health & frequency diagnostics
│   └── depth.py                # Feature depth triangulation from visual parallax
│
├── filters/                    # State estimation & filtering algorithms
│   ├── vi_slam_estimator.py    # 15-state Error-State Kalman Filter (ES-EKF) with landmark updates
│   ├── inertial_propagator.py  # High-rate (100 Hz) IMU mechanization & error state covariance
│   ├── msckf.py                # Multi-State Constraint Kalman Filter with stochastic cloning
│   ├── particle_filter.py      # 6-DoF Rao-Blackwellized Particle Filter SLAM (RBPF)
│   └── visual_odometry.py      # KLT optical flow tracker & 5-point Essential matrix VO
│
├── processing/                 # Offline batch processing, feature tracking & computer vision
│   ├── aruco_tracker.py        # OpenCV ArUco detector & solvePnP 6-DoF pose estimation
│   ├── vision.py               # Optical flow corner tracking & feature management
│   └── process.py              # Offline recording processor (IMU integration, marker mapping)
│
├── data_collection/            # Sensor streaming, network receivers, mobile clients & emulation
│   ├── receiver.py             # High-throughput TCP Wi-Fi stream receiver & security token pairing
│   ├── simulate_phone.py       # TCP sensor stream emulator for testing without physical hardware
│   ├── dataset.py              # Storage formats (JSONL/CSV), dataset loader, & phone import
│   ├── sensor_api.py           # REST / WebSocket sensor API endpoints
│   ├── android/                # Android mobile sensor capture app (OnePlus 12R camera + IMU)
│   │   ├── app/                # Full Gradle/Java Android project
│   │   └── simple/             # Standalone lightweight capture source & compiled APKs
│   └── phone/                  # Mobile Python / Kivy sensor streamer (buildozer.spec, main.py)
│
├── scenarios/                  # Experimental & benchmark dataset synthesis
│   ├── dataset_generator.py    # Generates all 5 course scenarios (Simple, Loss, Loop, Repeat, Difficult)
│   └── simulate.py             # Trajectory simulator with synthetic camera & IMU noise models
│
├── evaluation/                 # Quantitative benchmarking, trajectory evaluation & metrics
│   ├── metrics.py              # Handout compliance metrics: ATE RMSE, Endpoint Drift, Drift Rate, Loops
│   ├── evaluate.py             # Unified trajectory alignment, interpolation, & error computation
│   ├── evaluate_brahm.py       # BRAHM advisory bridge evaluation
│   └── report.py               # Automated Markdown & HTML evaluation report generation
│
├── ui/                         # Real-time web visualization & digital twin servers
│   ├── server.py               # FastAPI + WebSocket backend serving modern 3D UI
│   ├── visualizer_server.py    # Dedicated 2D/3D sensor telemetry studio & SSE streaming server
│   ├── web/                    # Glassmorphism Three.js 3D SLAM visualizer (index.html, style.css, app.js)
│   └── visualizer/             # 3D digital twin phone orientation & 2D trajectory tracking studio
│
├── config/                     # Hardware parameters & map configurations
│   ├── config.py               # Structured Config schemas and loader
│   ├── phone_oneplus12r.json   # Phone sensor rates and camera calibration parameters
│   └── room_map.json           # Known ground-truth fiducial landmark coordinates
│
├── utils/                      # Helper tools, markers, and cognitive supervisor
│   ├── markers.py              # High-res printable PNG ArUco generator & SVG vector sheets
│   ├── mental_model.py         # Versioned cognitive evidence memory updater
│   ├── samkhya_supervisor.py   # Autonomous cognitive supervisor
│   └── brahm.py                # Advisory bridge to local LLMs (Ollama/Jev)
│
├── platform/                   # Deterministic autonomous safety & MoE routing (Rust)
│   ├── Cargo.toml              # Unified Rust workspace configuration
│   ├── autonomous/             # Autonomous decision, memory, and safe-stop engine
│   ├── routing/                # baseairouting (jev: MoE routing & learned gating)
│   ├── brahm_core/             # Shared BRAHM types & state machine
│   ├── brahm_bridge/           # PyO3 bridge exposing Rust core to Python
│   └── dna_store/              # Persistent environment DNA storage
│
├── data/                       # Persistent maps, recordings, and benchmark logs
│   ├── aruco_markers/          # Printable ArUco marker PNGs (ID 0–9)
│   ├── maps/                   # Pre-mapped environments (room_map.json)
│   ├── recordings/             # Real OnePlus 12R & synthetic benchmark recordings
│   └── benchmark_results.json  # Comprehensive quantitative benchmark logs
│
├── docs/                       # System design documents & handouts
│   ├── SYSTEM_DESIGN.md        # Deliverable 2: Architecture, frames, and math formulations
│   ├── PROPOSAL.md             # Deliverable 1: Project proposal and milestone roadmap
│   ├── SLAM_SYSTEM_README.md   # Original SLAM system delivery guide
│   ├── DESIGN.md               # Estimator and frame math design document
│   ├── CALIBRATION.md          # Multi-sensor calibration procedures
│   ├── VALIDATION.md           # Validation protocols and verification notes
│   ├── BRAHM_MASTER_PROMPT.md  # Cognitive supervisor implementation guide
│   └── Project_Handout.pdf     # Official course project specification handout
│
├── tests/                      # Unified automated test suite (34 tests)
│   ├── test_slam_pipeline.py   # 5 tests: Projection, solvePnP, IMU propagation, map manager, closed-loop
│   ├── test_estimation.py      # 10 tests: MSCKF cloning, nullspace feature update, preintegration, biases
│   ├── test_mapping.py         # 5 tests: Landmark covariance, graph smoothing, visual loops, IMU window
│   ├── test_workflow.py        # 7 tests: Full pipeline, RBPF particle filter, synthetic runner, clocks
│   ├── test_processing.py      # 3 tests: Gyro integration, frame decoding, offline trajectory mapping
│   └── test_transfer.py        # 4 tests: Loopback TCP streaming, authentication, token handshake, gap recovery
│
├── slam/                       # Backward-compatibility package (forwards legacy imports)
│
├── cli.py                      # Master command-line interface (benchmark, run, generate-markers, process)
├── server.py                   # Master web dashboard & WebSocket server (port 8000)
├── Start-System.bat            # One-click Windows launcher for 3D SLAM Visualizer
├── Start-System.ps1            # One-click PowerShell launcher for 3D SLAM Visualizer
├── Start-Visualizer.bat        # One-click Windows launcher for Sensor Visualizer Studio
├── Start-Visualizer.ps1        # One-click PowerShell launcher for Sensor Visualizer Studio
├── requirements.txt            # Consolidated dependencies
├── SYSTEM_DESIGN.md            # Deliverable 2 documentation (root copy)
└── PROPOSAL.md                 # Deliverable 1 documentation (root copy)
```

---

## 3. Quick-Start Guide

### Option A: Launch Interactive 3D Web Dashboard (Recommended)
Double-click `Start-System.bat` or run in PowerShell:
```powershell
.\Start-System.ps1
```
This starts the FastAPI/WebSocket server and opens `http://localhost:8000` with the glassmorphism 3D Three.js dashboard.

### Option B: Launch Sensor Telemetry & Digital Twin Studio
Double-click `Start-Visualizer.bat` or run in PowerShell:
```powershell
.\Start-Visualizer.ps1
```
This starts the telemetry server and opens `http://localhost:8080`.

### Option C: Run Automated Benchmark via CLI
Run all 5 mandated course scenarios and print quantitative performance tables:
```bash
python cli.py benchmark --scenario all
```

Run a specific scenario:
```bash
python cli.py run --scenario closed_loop --duration 10.0
```

Generate printable ArUco markers (PNG with borders and course labels):
```bash
python cli.py generate-markers --count 10 --output-dir data/aruco_markers
```

---

## 4. Automated Testing & Verification
The unified test suite combines all mathematical, algorithmic, networking, and filter tests:
```bash
python -m pytest tests/ -v
```
**Results:** `34 passed in ~60s`
- `tests/test_slam_pipeline.py`: 5 passed
- `tests/test_estimation.py`: 10 passed
- `tests/test_mapping.py`: 5 passed
- `tests/test_workflow.py`: 7 passed
- `tests/test_processing.py`: 3 passed
- `tests/test_transfer.py`: 4 passed

---

## 5. Summary of Deduplication & Consolidation

1. **Redundant Duplicate Directory Elimination (`project/`):**
   - The entire `project/` directory was an unmerged duplicate of `wifi_sensor_project/`.
   - Unique components in `project/` (`brahm_core`, `brahm_bridge`, `dna_store`, `phone/`, `recordings/20261019_164706_ddd7fa317743`, `evaluate_brahm.py`, `samkhya_supervisor.py`) were merged into `platform/`, `data_collection/phone/`, `evaluation/`, and `data/recordings/`.
   - The redundant `project/` tree was safely removed.

2. **Deduplication of Overlapping Estimators & Pipelines:**
   - Consolidated `wifi_sensor_project/laptop/process.py`, `wifi_sensor_project/new/slam/pipeline.py`, and `slam_system/core/pipeline.py` into dedicated modules:
     - `core/pipeline.py`: Unified `SLAMPipeline` coordinating Proposed SLAM vs Baseline.
     - `core/replay_engine.py`: Full dataset replay engine supporting both MSCKF and RBPF Particle Filtering.
     - `processing/process.py`: Offline sensor stream processor.
     - `filters/vi_slam_estimator.py`: 15-state Error-State EKF.
     - `filters/msckf.py`: Multi-State Constraint Kalman Filter.
     - `filters/particle_filter.py`: Rao-Blackwellized Particle Filter.
     - `filters/inertial_propagator.py`: High-rate IMU mechanization.
     - `filters/visual_odometry.py`: KLT optical flow + Essential matrix VO.

3. **Consolidation of Calibration & Tracking:**
   - Unified camera intrinsics dataclasses, distortion models, and optimization routines in `core/calibration.py`.
   - Consolidated 6-DoF solvePnP ArUco tracking in `processing/aruco_tracker.py` and marker generation (SVG + high-res PNG) in `utils/markers.py`.

4. **Backward Compatibility Shims (`slam/`):**
   - Provided seamless forwarding shims in `slam/` so any legacy scripts or imports (`from slam.config import Config`, `from slam.msckf import MSCKF`, etc.) resolve cleanly without modifications.

5. **Elimination of Multi-Gigabyte Build Caches:**
   - Pruned stale virtual environment (`.venv_stale`) and massive Rust build caches (`target/`, `.cargo/`, `.rustup/`, `.toolchain/` totaling >4.4 GB of temporary build caches), keeping pure source files and models.


# Project Proposal: Visual-Inertial SLAM with Fiducial Landmark Anchors
**Course:** IE415: Control of Autonomous Systems  
**Project:** Visual-Inertial SLAM with Fiducial Landmark Anchors  
**System Target:** Complete Indoor Mapping and Localization Pipeline

---

## 1. Problem Interpretation & Scope
The objective is to formulate, implement, and validate an indoor 3D localization and mapping system that estimates the continuous trajectory of a mobile sensing platform (e.g., handheld device, mobile phone, or robot) carrying a monocular camera and an Inertial Measurement Unit (IMU).

Indoor navigation environments suffer from significant GPS denial and perceptual challenges (e.g. textureless walls, dynamic motion, sensor drift). Fixed fiducial markers (ArUco markers) distributed in the room serve four critical roles:
1. **Landmarks:** Unknown marker poses are dynamically discovered, mapped, and triangulated into the global coordinate frame.
2. **Anchors:** Pre-surveyed markers fix the local SLAM coordinate system to known global room dimensions without scale or rotational ambiguity.
3. **Loop-Closure Identifiers:** Unique marker IDs supply unambiguous, zero-drift re-observation constraints when returning to previously visited regions.
4. **Relocalization References:** A previously saved landmark map enables instantaneous localization and pose re-acquisition during subsequent operational runs.

Crucially, **the markers support the SLAM system rather than replace it**. During segments where no markers are visible (e.g. viewing blank walls or turning corners), the platform continuously propagates its trajectory using tightly coupled visual-inertial odometry.

---

## 2. Selected Architecture
**Architecture B & C Hybrid (Desktop System & Phone-Laptop Hybrid):**
- **Sensing Frontend:** High-rate synchronized 100 Hz IMU (accelerometer and gyroscope) coupled with 30 FPS camera frames. Can accept live video/IMU streams from webcams, smartphones, or recorded datasets.
- **Processing Backend:** Python-based mathematical pipeline utilizing OpenCV 4.13, SciPy, and NumPy for real-time 15-state Error-State Extended Kalman Filtering (ES-EKF) and Levenberg-Marquardt Pose-Graph Optimization.
- **Interactive User Interface:** Modern web-based 3D visualizer (Three.js) delivering real-time trajectory visualization, 3D room boundaries, live camera HUD, telemetry gauges, and automated baseline benchmarking.

---

## 3. Development Milestones & Delivery Roadmap

| Milestone | Target Outcome | Status |
| :--- | :--- | :--- |
| **M1** | Problem formulation, coordinate frame definition, and mathematical architecture | Completed |
| **M2** | Camera calibration ($K, D$), camera-IMU extrinsics ($R_{CI}, p_{CI}$), and sensor synchronization | Completed |
| **M3** | OpenCV ArUco detector, subpixel corner refinement, and solvePnP 6-DoF pose estimation | Completed |
| **M4** | Monocular Visual Odometry (KLT tracker + Essential Matrix RANSAC) for continuous motion | Completed |
| **M5** | Landmark mapping, recursive Bayesian updates, persistent JSON map storage, and 3D visualization | Completed |
| **M6** | Loop-closure optimization, drift correction, relocalization, and baseline comparison | Completed |
| **M7** | Multi-scenario quantitative evaluation across all 5 course experiments and complete dashboard | Completed |

---

## 4. Hardware & Software Stack
- **Languages & Frameworks:** Python 3.10 / 3.14, FastAPI, Uvicorn, WebSockets
- **Computer Vision:** OpenCV Contrib (`cv2.aruco`, `solvePnP`, `calcOpticalFlowPyrLK`, `findEssentialMat`)
- **Mathematics & Filtering:** NumPy, SciPy Spatial Transform (`Rotation`), Matplotlib
- **Front-End & 3D Visualization:** HTML5, Modern CSS Glassmorphism, Three.js (r128), OrbitControls
- **Testing:** Pytest automated integration test suite

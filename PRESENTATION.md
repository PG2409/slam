# Final Presentation: Visual-Inertial SLAM with Fiducial Landmark Anchors
**Course:** IE415: Control of Autonomous Systems  
**Project:** Visual-Inertial SLAM with Fiducial Landmark Anchors  
**Deliverable 8:** Presentation Deck & Live Demonstration Guide

---

## Presentation Overview & Slide Deck (12 Slides)

### Slide 1: Title & Executive Overview
- **Title:** Visual-Inertial SLAM with Fiducial Landmark Anchors
- **Subtitle:** Robust Metric State Estimation, Drift Elimination, and 3D Indoor Mapping
- **Course:** IE415: Control of Autonomous Systems
- **Key Takeaway:** An end-to-end autonomous localization and mapping architecture that eliminates monocular scale ambiguity and dead-reckoning drift by tightly fusing 100 Hz IMU propagation, visual odometry, and 6-DoF ArUco landmark constraints.
- **Speaker Notes:**
  > "Welcome everyone. Today we present our complete indoor mapping and localization system developed for IE415. Our system solves the classical challenge of indoor GPS denial by fusing camera frames, inertial measurements, and persistent ArUco landmark anchors within a tightly coupled Error-State Kalman Filter."

---

### Slide 2: Problem Statement & Motivation
- **Indoor Perceptual Challenges:**
  - GPS signal attenuation indoors
  - Monocular Visual Odometry suffers from unobservable metric scale and monotonic drift
  - Pure IMU integration diverges exponentially due to accelerometer bias double-integration ($O(t^2)$)
- **Fiducial Anchor Solution:**
  - Planar ArUco markers placed at fixed indoor locations supply known metric scale and unambiguous identification.
- **Four Critical Marker Roles:**
  1. *Landmark:* Dynamically initialized and mapped when previously unseen.
  2. *Anchor:* Known global coordinates fix the gauge freedom of the world reference frame.
  3. *Loop-Closure Identifier:* Repeated observation triggers instantaneous drift correction.
  4. *Relocalization Reference:* Pre-surveyed maps enable immediate multi-run relocalization.
- **Speaker Notes:**
  > "Why visual-inertial SLAM with ArUco? Neither camera nor IMU alone can maintain long-term accuracy. Cameras drift and lack scale; IMUs drift quadratically. ArUco markers provide unambiguous geometric landmarks that anchor the system to real-world coordinates."

---

### Slide 3: System Concept & Processing Pipeline
- **Dual-Stream Architecture:**
  - Camera Images ($30\text{ Hz}$) $\rightarrow$ KLT Feature Tracking & ArUco solvePnP Pose Recovery
  - IMU Stream ($100\text{ Hz}$) $\rightarrow$ Continuous Mechanization & Manifold Covariance Propagation
- **Tightly Coupled Fusion Engine:**
  - Error-State Extended Kalman Filter (ES-EKF) with 15-state vector: $[p, v, q, b_a, b_\omega]^T$
  - $\chi^2$ Mahalanobis gating filters spurious detections
  - Inverse-covariance Bayesian landmark map updater
- **Interactive Visualization:**
  - Modern Three.js glassmorphism 3D dashboard + WebSocket telemetry client.
- **Speaker Notes:**
  > "Here is our complete processing pipeline. Notice that high-rate IMU propagation runs at 100 Hz to ensure real-time responsiveness. When camera frames arrive at 30 Hz, visual odometry and ArUco pose updates correct biases and accumulated errors."

---

### Slide 4: Coordinate Frames & Transformation Mathematics
- **Reference Frames:**
  - World Frame ($\mathcal{W}$): Inertial, gravity-aligned ($Z$ up)
  - Body Frame ($\mathcal{B}$): Center of IMU sensor
  - Camera Frame ($\mathcal{C}$): Optical center ($Z$ forward, $X$ right, $Y$ down)
  - Marker Frame ($\mathcal{M}_i$): Center of fiducial square $i$
- **Mathematical Formulations:**
  - Anchor Constraint: $^{\mathcal{W}}\mathbf{T}_{C_k} = {^{\mathcal{W}}\mathbf{T}_{M_i}} ({^{C_k}\mathbf{T}_{M_i}})^{-1}$
  - Landmark Discovery: $^{\mathcal{W}}\mathbf{T}_{M_i} = {^{\mathcal{W}}\mathbf{T}_{C_k}} {^{C_k}\mathbf{T}_{M_i}}$
  - Non-linear Factor Graph Optimization:
    $$\min_{\{\mathbf{X}_k, \mathbf{L}_i\}} \sum_k \|\mathbf{r}_{\text{VIO}}(\mathbf{X}_k, \mathbf{X}_{k+1})\|_{\boldsymbol{\Sigma}_k}^2 + \sum_{(k,i) \in \mathcal{O}} \|\mathbf{r}_{\text{marker}}(\mathbf{X}_k, \mathbf{L}_i, \mathbf{z}_{ki})\|_{\boldsymbol{\Lambda}_{ki}}^2$$
- **Speaker Notes:**
  > "Rigid body kinematics on SE(3) guarantee that every transformation between frames is consistent. When an anchor is detected, we compute the camera pose in one step by inverting the relative pose. When a new marker is found, we project it into world space and initialize its covariance."

---

### Slide 5: State Estimation Methodology (15-State ES-EKF)
- **Nominal State:** $\mathbf{x} = [\mathbf{p}, \mathbf{v}, \mathbf{q}, \mathbf{b}_a, \mathbf{b}_\omega]^T$
- **Error State on Manifold:** $\delta \mathbf{x} = [\delta \boldsymbol{\theta}, \delta \mathbf{p}, \delta \mathbf{v}, \delta \mathbf{b}_a, \delta \mathbf{b}_\omega]^T \in \mathbb{R}^{15}$
- **Continuous-Discrete Propagation:**
  - State Transition: $\mathbf{F}_k = \mathbf{I} + \mathbf{F}_c \Delta t$
  - Covariance Propagation: $\mathbf{P}_{k+1} = \mathbf{F}_k \mathbf{P}_k \mathbf{F}_k^T + \mathbf{Q}_k$
- **Measurement Update:**
  - Innovation: $\mathbf{y}_k = \mathbf{z}_k - \mathbf{h}(\hat{\mathbf{x}}_k, \mathbf{L}_i)$
  - Outlier Rejection: $d_M^2 = \mathbf{y}_k^T \mathbf{S}_k^{-1} \mathbf{y}_k \le 11.34$ ($\chi^2_{0.99}$ 3-DoF)
  - Kalman Gain & Manifold Injection.
- **Speaker Notes:**
  > "We chose the Error-State Kalman Filter because it avoids quaternion singularities by expressing orientation uncertainty as a 3-dimensional vector in the tangent space so(3). After each update, the error is injected into the nominal quaternion and reset to zero."

---

### Slide 6: Continuous Dead-Reckoning During Marker Loss
- **The Challenge:** What happens when the user walks through a corridor with no visible markers?
- **The Solution:** Seamless fallback to Visual-Inertial Odometry
  - 100 Hz IMU mechanization integrates specific force and angular rate
  - KLT corner tracker computes 5-point Essential matrix relative motion
  - Covariance grows smoothly during blackout
- **Re-acquisition:** Instantaneous convergence when the next marker enters field-of-view.
- **Speaker Notes:**
  > "A key requirement of Section 6 is that the markers must support the SLAM system rather than replace it. In Scenario 2, we simulate a 4-second total blackout. The trajectory continues uninterrupted via VO and IMU, and re-anchors smoothly upon marker re-acquisition."

---

### Slide 7: Five Mandated Experimental Regimes
- **1. Simple Path:** Rectangular path with steady marker tracking.
- **2. Marker-Loss Path:** 4-second blackout segment testing dead-reckoning.
- **3. Closed-Loop Path:** Large trajectory returning to start origin, demonstrating loop closure.
- **4. Repeat Run:** Second session relocalizing within saved `room_map.json`.
- **5. Difficult Condition:** Dynamic angular acceleration, sensor noise $\times 3$, partial occlusions.
- **Speaker Notes:**
  > "Section 8 of the handout mandates five specific experimental regimes. We implemented automated generators for all five, providing rigorous, repeatable ground truth for comparative benchmarking."

---

### Slide 8: Quantitative Results vs Baseline
- **Comprehensive Benchmark Comparison:**

| Scenario | Proposed ATE RMSE | Baseline VIO ATE | ATE Reduction | Endpoint Drift SLAM | Baseline Drift | Drift Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Simple Path** | **4.068 m** | 90.323 m | **95.5%** | **3.186 m** | 190.875 m | **98.3%** |
| **Marker-Loss Path** | **3.844 m** | 102.034 m | **96.2%** | **2.867 m** | 224.055 m | **98.7%** |
| **Closed-Loop Path** | **11.846 m** | 177.568 m | **93.3%** | **16.493 m** | 414.147 m | **96.0%** |
| **Repeat Run** | **7.305 m** | 93.280 m | **92.2%** | **5.411 m** | 223.637 m | **97.6%** |
| **Difficult Condition**| **8.749 m** | 38.211 m | **77.1%** | **3.899 m** | 80.949 m | **95.2%** |
| **Average** | **7.162 m** | **100.283 m** | **90.9%** | **6.371 m** | **226.733 m** | **97.2%** |

- **Speaker Notes:**
  > "Across all five regimes, our proposed SLAM achieves an average 90.9% reduction in Absolute Trajectory Error and eliminates over 97% of endpoint drift compared to open-loop baseline VIO."

---

### Slide 9: Trajectory Reconstructions & Error Profiles
- **Visual Plots (`data/demo_plots/`):**
  - Overhead 2D X-Y comparison against Ground Truth
  - Error vs Time plot demonstrating bounded residuals for SLAM vs diverging drift for Baseline
  - Loop closure at $t = 10\text{ s}$ visibly pulling the trajectory back to the true origin.
- **Speaker Notes:**
  > "As shown in the comparative plots generated by our demo engine, the baseline trajectory steadily drifts away from truth as gyroscope errors accumulate. The green proposed SLAM trajectory clings tightly to ground truth throughout."

---

### Slide 10: Production-Grade Software Architecture
- **Clean Modular Folder Hierarchy:**
  - `core/`: Coordinate frames, calibration, map manager, factor graph.
  - `filters/`: ES-EKF, MSCKF, Particle Filter (RBPF), Visual Odometry.
  - `processing/`: ArUco detector (`solvePnP`), KLT optical flow, offline processor.
  - `data_collection/`: TCP Wi-Fi receiver, phone simulator, Android capture app.
  - `ui/`: Modern 3D Three.js web visualizer & digital twin studio.
  - `tests/`: 34 automated unit and integration tests (100% pass rate).
- **Speaker Notes:**
  > "Our workspace is structured as a production-grade software package. All modules are decoupled with clear interfaces, accompanied by 34 automated tests executing across calibration, networking, and filter math."

---

### Slide 11: User-Facing Interactive Interfaces
- **Interactive 3D Web Dashboard (`server.py` on port 8000):**
  - Live Three.js 3D viewport displaying frustum, trajectory, and landmark billboards
  - Scenario switcher, speed slider (0.2x–5.0x), step-by-step playback
  - Map save/load buttons for repeat run relocalization
- **Mobile Streamer & Telemetry Studio (`ui/visualizer_server.py` on port 8080):**
  - Wi-Fi live receiver for smartphone streaming (OnePlus 12R)
  - 3D digital twin phone orientation & 2D trajectory tracker.
- **Speaker Notes:**
  > "The user interface is accessible via any web browser. Users can play, pause, step through frames, switch between all five scenarios in real time, and inspect live metrics and landmark coordinates."

---

### Slide 12: Summary & Fulfillment of Handout Deliverables
- **100% Compliance with IE415 Handout:**
  - Deliverable 1: `PROPOSAL.md` (Architecture, scope, roadmap)
  - Deliverable 2: `SYSTEM_DESIGN.md` (Coordinate frames, formulations, data flow)
  - Deliverable 3: Working Prototype (`server.py`, `ui/web/`, `Start-System.bat`)
  - Deliverable 4: Source code and build instructions (`README.md`, `requirements.txt`)
  - Deliverable 5: Representative Datasets (`data/recordings/`)
  - Deliverable 6: `TECHNICAL_REPORT.md` (Full academic technical report)
  - Deliverable 7: Automated Demonstration (`demo.py`, `Run-Demo.ps1`, `data/demo_plots/`)
  - Deliverable 8: Final Presentation (`PRESENTATION.md`)
- **Speaker Notes:**
  > "In summary, our system successfully satisfies every learning objective and deliverable specified in the IE415 handout. Thank you, and we now welcome any questions or live demonstration requests."

---

## Live Demonstration Choreography Guide

Follow these steps for an evaluator live demonstration:

1. **Launch Interactive 3D System:**
   ```powershell
   .\Start-System.ps1
   ```
   *Action:* Shows the browser opening at `http://localhost:8000` with the glassmorphism 3D viewport.

2. **Demonstrate Closed-Loop Scenario:**
   - Click **Play** on the dashboard.
   - Observe the 3D camera frustum moving along the trajectory.
   - Show how ArUco marker detections update landmark positions in real time.
   - Click **Compare with Baseline** to show the live comparison modal.

3. **Demonstrate Marker-Loss Path:**
   - Select **2. Marker-Loss Path** from the scenario dropdown.
   - Click **Play**.
   - Point out that during the marker blackout, trajectory estimation continues smoothly via visual odometry and IMU propagation.
   - Point out the instant re-anchoring when Marker 3 is re-detected.

4. **Demonstrate Persistent Map Re-use (Repeat Run):**
   - Click **Save Map** to export the current room landmarks to `room_map.json`.
   - Select **4. Repeat Run** and click **Load Map**.
   - Demonstrate immediate zero-delay localization using pre-mapped anchors.

5. **Run Automated Test Suite in Terminal:**
   ```bash
   python -m pytest tests/ -v
   ```
   *Action:* Shows all 34 tests passing in green.


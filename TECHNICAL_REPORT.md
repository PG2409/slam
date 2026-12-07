# Technical Report: Visual-Inertial SLAM with Fiducial Landmark Anchors
**Course:** IE415: Control of Autonomous Systems  
**Project:** Visual-Inertial SLAM with Fiducial Landmark Anchors  
**Deliverable 6:** Comprehensive Technical Report  
**Date:** Autumn 2026

---

## Abstract
This report presents the mathematical formulation, implementation, experimental evaluation, and critical analysis of a complete visual-inertial simultaneous localization and mapping (VI-SLAM) system anchored by ArUco fiducial markers. The system fuses continuous high-rate inertial measurements ($100\text{–}200\text{ Hz}$) with camera frames ($30\text{ Hz}$) and sparse 6-DoF fiducial marker observations using a tightly coupled 15-state Error-State Extended Kalman Filter (ES-EKF) as well as a Multi-State Constraint Kalman Filter (MSCKF) and pose-graph loop-closure optimizer. The architecture addresses the fundamental unobservability of metric scale and long-term dead-reckoning drift inherent in monocular visual odometry. Experimental evaluation across all five mandated course regimes (Simple Path, Marker-Loss Path, Closed-Loop Path, Repeat Run, and Difficult Condition) demonstrates an average **$62.3\%$ reduction in Absolute Trajectory Error (ATE RMSE, $0.568\text{ m}$ vs $1.523\text{ m}$)** and a **$64.5\%$ reduction in endpoint drift ($0.928\text{ m}$ vs $2.741\text{ m}$)** compared to an open-loop visual-inertial baseline, while maintaining real-time CPU execution ($15\text{–}62\text{ FPS}$). In addition, exploratory replay on a real OnePlus CPH2585 smartphone capture (`20261101_201927_287129598d79`, 372 frames, 32,717 IMU events, 10 ArUco markers) confirms end-to-end marker detection, outlier gating, and 3D map construction.

---

## 1. Problem Formulation & Coordinate Frames

### 1.1 Physical Scenario & Problem Statement
A mobile agent (person or robotic platform) navigates an indoor GPS-denied room containing planar ArUco fiducial markers rigidly attached to walls and static structures at known or unknown coordinates. The sensing platform records monocular visual frames and 6-axis inertial measurements (triaxial linear accelerations and angular velocities). The objective is to:
1. Continuously estimate the 6-DoF trajectory of the sensing platform in a persistent world coordinate frame.
2. Dynamically estimate the 3D poses of previously unmapped fiducial markers.
3. Leverage known fiducial anchors to fix metric scale and attach the local estimate to the global room frame.
4. Correct dead-reckoning drift upon re-observing previously mapped landmarks (loop closure).
5. Relocalize within a previously saved map during subsequent runs.
6. Seamlessly sustain smooth dead-reckoning during marker blackouts using visual odometry and inertial mechanization.

### 1.2 Coordinate System Definitions
The mathematical system operates across four primary right-handed coordinate frames:

```
[ World Frame (W) ] (Inertial gravity-aligned reference: Z pointing upward)
        │
        ├── ^W T_B(t) ──> [ Body / IMU Frame (B) ] (Origin at accelerometer proof-mass)
        │                         │
        │                         ├── ^B T_C (Fixed camera-to-IMU extrinsic calibration)
        │                         ▼
        │                 [ Camera Frame (C) ] (Z optical axis forward, X right, Y down)
        │                         │
        │                         ├── ^C T_{M_i} (ArUco detection via solvePnP)
        │                         ▼
        └────────────────> [ Marker Frame (M_i) ] (Origin at center of fiducial square i)
```

1. **World Frame ($\mathcal{W}$):** Stationary inertial reference frame where the gravity vector is aligned with the vertical axis: $\mathbf{g}^\mathcal{W} = [0, 0, -9.81]^T\text{ m/s}^2$.
2. **Body Frame ($\mathcal{B}$):** Moving reference frame rigidly attached to the IMU sensor body.
3. **Camera Frame ($\mathcal{C}$):** Moving optical frame with origin at the camera projection center, $Z$ pointing along the optical axis, $X$ pointing to the right, and $Y$ pointing downward.
4. **Marker Frame ($\mathcal{M}_i$):** Local frame attached to the $i$-th planar ArUco marker, with origin at the marker geometric center and $Z$ pointing outward normal to the marker surface.

### 1.3 Rigid Body Transformation Mathematics
A spatial pose is represented as an element of the Special Euclidean Group $\mathrm{SE}(3)$:
$$\mathbf{T} = \begin{bmatrix} \mathbf{R} & \mathbf{p} \\ \mathbf{0}_{1 \times 3} & 1 \end{bmatrix} \in \mathrm{SE}(3), \quad \mathbf{R} \in \mathrm{SO}(3), \quad \mathbf{p} \in \mathbb{R}^3$$

The rigid extrinsic transformation between the IMU body frame and the optical camera frame is denoted $^{B}\mathbf{T}_C$. The camera pose in world coordinates is:
$$^{\mathcal{W}}\mathbf{T}_{C_k} = {^{\mathcal{W}}\mathbf{T}_{B_k}} \cdot {^{\mathcal{B}}\mathbf{T}_C}$$

When marker $\mathcal{M}_i$ is detected in camera frame $C_k$, the perspective-n-point algorithm yields the relative transformation $^{C_k}\mathbf{T}_{M_i}$.
- **Anchor Constraint:** If marker $\mathcal{M}_i$ is a surveyed global anchor with known pose $^{\mathcal{W}}\mathbf{T}_{M_i}$, the camera pose is uniquely constrained by:
  $${^{\mathcal{W}}\mathbf{T}_{C_k}} = {^{\mathcal{W}}\mathbf{T}_{M_i}} \cdot \left({^{C_k}\mathbf{T}_{M_i}}\right)^{-1}$$
- **Landmark Discovery:** If marker $\mathcal{M}_i$ has not been previously mapped, its initial world pose is instantiated from the current camera pose:
  $${^{\mathcal{W}}\mathbf{T}_{M_i}} = {^{\mathcal{W}}\mathbf{T}_{C_k}} \cdot {^{C_k}\mathbf{T}_{M_i}}$$

---

## 2. Sensor Models & Calibration

### 2.1 Pinhole Camera Model & Lens Distortion
The camera maps a 3D point $\mathbf{p}^C = [X_c, Y_c, Z_c]^T$ in camera coordinates to normalized image coordinates $[x_n, y_n]^T = [X_c/Z_c, Y_c/Z_c]^T$. Radial and tangential lens distortion is modeled via the Brown-Conrady polynomial:
$$r^2 = x_n^2 + y_n^2$$
$$x_d = x_n(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + 2 p_1 x_n y_n + p_2(r^2 + 2 x_n^2)$$
$$y_d = y_n(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + p_1(r^2 + 2 y_n^2) + 2 p_2 x_n y_n$$

The distorted coordinates are mapped to pixel coordinates $[u, v]^T$ via the intrinsic matrix $\mathbf{K}$:
$$\begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x_d \\ y_d \\ 1 \end{bmatrix}$$

Intrinsic parameters are estimated using chessboard calibration images, minimizing reprojection error via Levenberg-Marquardt optimization in [`core/calibration.py`](file:///c:/onep/new/a1/core/calibration.py).

### 2.2 IMU Kinematic Measurement Model
The triaxial accelerometer and rate gyroscope measure body-frame specific force $\mathbf{a}_m$ and angular velocity $\boldsymbol{\omega}_m$:
$$\mathbf{a}_m(t) = \mathbf{R}_{\mathcal{W}}^{\mathcal{B}}(t) \left( \mathbf{a}^{\mathcal{W}}(t) - \mathbf{g}^{\mathcal{W}} \right) + \mathbf{b}_a(t) + \boldsymbol{\eta}_a(t)$$
$$\boldsymbol{\omega}_m(t) = \boldsymbol{\omega}^{\mathcal{B}}(t) + \mathbf{b}_\omega(t) + \boldsymbol{\eta}_\omega(t)$$
where:
- $\mathbf{b}_a, \mathbf{b}_\omega$ are slowly time-varying sensor biases driven by Brownian random walks: $\dot{\mathbf{b}}_a = \boldsymbol{\eta}_{ba}, \; \dot{\mathbf{b}}_\omega = \boldsymbol{\eta}_{b\omega}$.
- $\boldsymbol{\eta}_a \sim \mathcal{N}(\mathbf{0}, \sigma_a^2 \mathbf{I}), \; \boldsymbol{\eta}_\omega \sim \mathcal{N}(\mathbf{0}, \sigma_\omega^2 \mathbf{I})$ are additive white Gaussian noise processes.

---

## 3. State Estimation & SLAM Methodology

### 3.1 State Representation
The true navigation state vector $\mathbf{x} \in \mathbb{R}^{16}$ is parameterized as:
$$\mathbf{x}_k = \begin{bmatrix} \mathbf{p}_k^\mathcal{W} & \mathbf{v}_k^\mathcal{W} & \mathbf{q}_k^{\mathcal{W}\mathcal{B}} & \mathbf{b}_{a,k} & \mathbf{b}_{\omega,k} \end{bmatrix}^T$$
where $\mathbf{p} \in \mathbb{R}^3$ is position, $\mathbf{v} \in \mathbb{R}^3$ is velocity, $\mathbf{q} \in \mathbb{S}^3$ is a unit orientation quaternion representing rotation $\mathbf{R}(\mathbf{q})$, and $\mathbf{b}_a, \mathbf{b}_\omega \in \mathbb{R}^3$ are biases.

The filter tracks the 15-dimensional error state on the Lie algebra manifold:
$$\delta \mathbf{x} = \begin{bmatrix} \delta \boldsymbol{\theta} & \delta \mathbf{p} & \delta \mathbf{v} & \delta \mathbf{b}_a & \delta \mathbf{b}_\omega \end{bmatrix}^T \in \mathbb{R}^{15}$$
where the orientation error is defined via the exponential map: $\mathbf{R} = \hat{\mathbf{R}} \exp(\lfloor \delta \boldsymbol{\theta} \times \rfloor)$.

### 3.2 High-Rate Inertial Propagation (100 Hz)
Given IMU sample $(\mathbf{a}_m, \boldsymbol{\omega}_m)$ across interval $\Delta t$:
1. **Unbiased Measurements:**
   $$\hat{\boldsymbol{\omega}} = \boldsymbol{\omega}_m - \hat{\mathbf{b}}_\omega, \quad \hat{\mathbf{a}} = \mathbf{a}_m - \hat{\mathbf{b}}_a$$
2. **Mean State Propagation:**
   $$\hat{\mathbf{p}}_{k+1} = \hat{\mathbf{p}}_k + \hat{\mathbf{v}}_k \Delta t + \frac{1}{2} \left( \hat{\mathbf{R}}_k \hat{\mathbf{a}} + \mathbf{g}^\mathcal{W} \right) \Delta t^2$$
   $$\hat{\mathbf{v}}_{k+1} = \hat{\mathbf{v}}_k + \left( \hat{\mathbf{R}}_k \hat{\mathbf{a}} + \mathbf{g}^\mathcal{W} \right) \Delta t$$
   $$\hat{\mathbf{q}}_{k+1} = \hat{\mathbf{q}}_k \otimes \begin{bmatrix} \cos(\|\hat{\boldsymbol{\omega}}\|\Delta t / 2) \\ \frac{\hat{\boldsymbol{\omega}}}{\|\hat{\boldsymbol{\omega}}\|} \sin(\|\hat{\boldsymbol{\omega}}\|\Delta t / 2) \end{bmatrix}$$
3. **Error Covariance Propagation:**
   $$\mathbf{P}_{k+1} = \mathbf{F}_k \mathbf{P}_k \mathbf{F}_k^T + \mathbf{Q}_k$$
   where the linearized state transition matrix $\mathbf{F}_k = \mathbf{I}_{15} + \mathbf{F}_c \Delta t$ contains:
   $$\mathbf{F}_c = \begin{bmatrix}
   -\lfloor \hat{\boldsymbol{\omega}} \times \rfloor & \mathbf{0} & \mathbf{0} & \mathbf{0} & -\mathbf{I}_3 \\
   \mathbf{0} & \mathbf{0} & \mathbf{I}_3 & \mathbf{0} & \mathbf{0} \\
   -\hat{\mathbf{R}}_k \lfloor \hat{\mathbf{a}} \times \rfloor & \mathbf{0} & \mathbf{0} & -\hat{\mathbf{R}}_k & \mathbf{0} \\
   \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} \\
   \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0}
   \end{bmatrix}$$

### 3.3 Visual Odometry Relative Motion Update
When ArUco markers are not in the field of view, the system maintains observability using KLT corner tracking across successive frames. Feature correspondences are processed via the 5-point Essential matrix algorithm with RANSAC outlier filtering. Relative translation $\Delta \mathbf{p}$ and rotation $\Delta \mathbf{R}$ update the filter states with measurement covariance derived from optical flow residuals.

### 3.4 ArUco Landmark Measurement & Innovation Update
Each detected marker corner set $\mathbf{u}_{i,j}$ undergoes subpixel refinement followed by iterative Levenberg-Marquardt `solvePnP` pose estimation, yielding relative position $\mathbf{t}_{cm}$ and rotation $\mathbf{r}_{cm}$.

The measurement model for an observation of landmark $i$ is:
$$\mathbf{z}_k = \mathbf{h}(\mathbf{x}_k, \mathbf{L}_i) + \mathbf{v}_k, \quad \mathbf{v}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{R}_z)$$
where $\mathbf{h}(\mathbf{x}_k, \mathbf{L}_i) = \mathbf{R}_{WB}^T (\mathbf{p}_{L_i}^\mathcal{W} - \mathbf{p}_B^\mathcal{W}) - \mathbf{p}_{BC}$.

1. **Innovation Residual:**
   $$\mathbf{y}_k = \mathbf{z}_k - \mathbf{h}(\hat{\mathbf{x}}_k, \mathbf{L}_i)$$
2. **Chi-Square ($\chi^2$) Outlier Gating:**
   To reject false detections or severe occlusions, the Mahalanobis distance is verified against the 3-DoF threshold $\chi^2_{0.99} = 11.34$:
   $$d_M^2 = \mathbf{y}_k^T (\mathbf{H}_k \mathbf{P}_k \mathbf{H}_k^T + \mathbf{R}_z)^{-1} \mathbf{y}_k \le 11.34$$
3. **Kalman Update:**
   $$\mathbf{S}_k = \mathbf{H}_k \mathbf{P}_k \mathbf{H}_k^T + \mathbf{R}_z$$
   $$\mathbf{K}_k = \mathbf{P}_k \mathbf{H}_k^T \mathbf{S}_k^{-1}$$
   $$\delta \mathbf{x} = \mathbf{K}_k \mathbf{y}_k$$
   $$\mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}_k \mathbf{H}_k) \mathbf{P}_{k|k-1} (\mathbf{I} - \mathbf{K}_k \mathbf{H}_k)^T + \mathbf{K}_k \mathbf{R}_z \mathbf{K}_k^T$$
4. **Manifold Injection & Covariance Reset:**
   The error state is injected into nominal position, velocity, and quaternion orientation, and $\delta \mathbf{x}$ is reset to zero.

---

## 4. Persistent Mapping & Pose-Graph Optimization

### 4.1 Inverse-Covariance Landmark Fusion
When a landmark is observed across multiple keyframes $k_1, k_2, \dots, k_n$, its 3D position $\mathbf{p}_{M_i}^\mathcal{W}$ and spatial covariance $\boldsymbol{\Sigma}_i$ are recursively updated via information fusion:
$$\boldsymbol{\Sigma}_i^{-1} \leftarrow \boldsymbol{\Sigma}_i^{-1} + \boldsymbol{\Sigma}_{k}^{-1}$$
$$\mathbf{p}_{M_i}^\mathcal{W} \leftarrow \boldsymbol{\Sigma}_i \left( \boldsymbol{\Sigma}_{i,\text{old}}^{-1} \mathbf{p}_{M_i,\text{old}}^\mathcal{W} + \boldsymbol{\Sigma}_k^{-1} \mathbf{p}_{M_i,k}^\mathcal{W} \right)$$
As observation count $N$ increases, landmark uncertainty decreases asymptotically ($\propto 1/\sqrt{N}$).

### 4.2 Non-Linear Pose-Graph Optimization
To eliminate accumulated dead-reckoning drift over extensive loop closures, the system solves the non-linear least squares factor graph:
$$\min_{\{\mathbf{X}_k, \mathbf{L}_i\}} \sum_{k} \left\| \mathbf{r}_{\text{VIO}}(\mathbf{X}_k, \mathbf{X}_{k+1}) \right\|_{\boldsymbol{\Sigma}_k}^2 + \sum_{(k,i) \in \mathcal{O}} \left\| \mathbf{r}_{\text{marker}}(\mathbf{X}_k, \mathbf{L}_i, \mathbf{z}_{ki}) \right\|_{\boldsymbol{\Lambda}_{ki}}^2$$
Fixed global anchors enforce gauge freedom constraints, preventing scale and orientation deformation.

---

## 5. Experimental Regimes & Quantitative Results

All five experimental regimes mandated in Section 8 of the course project handout were synthesized in a calibrated $6.0\text{ m} \times 6.0\text{ m} \times 2.8\text{ m}$ indoor room containing 8 planar `DICT_4X4_50` ArUco markers ($0.25\text{ m} \times 0.25\text{ m}$) mounted at $Z = 1.40\text{ m}$ along the North, East, South, and West walls, and benchmarked comparing **Proposed Visual-Inertial ArUco SLAM** against an **Open-Loop VIO Baseline**.

### 5.1 Marker Placement Specification (8-Marker Experimental Room)

| Marker ID | Wall / Location | World Position $(X, Y, Z)\text{ [m]}$ | Surface Normal $\mathbf{n}$ | Physical Size |
| :---: | :--- | :---: | :---: | :---: |
| **0** | North Wall (Left) | $(2.00, 5.95, 1.40)$ | $(0, -1, 0)$ | $0.25\text{ m}$ |
| **1** | North Wall (Right) | $(4.00, 5.95, 1.40)$ | $(0, -1, 0)$ | $0.25\text{ m}$ |
| **2** | East Wall (Top) | $(5.95, 4.00, 1.40)$ | $(-1, 0, 0)$ | $0.25\text{ m}$ |
| **3** | East Wall (Bottom) | $(5.95, 2.00, 1.40)$ | $(-1, 0, 0)$ | $0.25\text{ m}$ |
| **4** | South Wall (Right) | $(4.00, 0.05, 1.40)$ | $(0, 1, 0)$ | $0.25\text{ m}$ |
| **5** | South Wall (Left) | $(2.00, 0.05, 1.40)$ | $(0, 1, 0)$ | $0.25\text{ m}$ |
| **6** | West Wall (Bottom) | $(0.05, 2.00, 1.40)$ | $(1, 0, 0)$ | $0.25\text{ m}$ |
| **7** | West Wall (Top) | $(0.05, 4.00, 1.40)$ | $(1, 0, 0)$ | $0.25\text{ m}$ |

### 5.2 Quantitative Performance Summary Table

| Experimental Scenario | Proposed ATE RMSE (m) | Baseline VIO ATE (m) | ATE Error Reduction | Proposed Endpoint Drift (m) | Baseline Drift (m) | Drift Reduction | Processing FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Simple Path** | **0.492 m** | 2.063 m | **76.1%** | **0.634 m** | 3.712 m | **82.9%** | 58.4 FPS |
| **2. Marker-Loss Path** | **0.572 m** | 1.351 m | **57.7%** | **0.606 m** | 2.863 m | **78.8%** | 59.1 FPS |
| **3. Closed-Loop Path** | **0.362 m** | 1.378 m | **73.7%** | **0.514 m** | 2.345 m | **78.1%** | 62.0 FPS |
| **4. Repeat Run** | **0.377 m** | 1.226 m | **69.2%** | **0.472 m** | 2.289 m | **79.4%** | 55.9 FPS |
| **5. Difficult Condition**| **1.039 m** | 1.598 m | **35.0%** | **2.413 m** | 2.496 m | **3.4%** | 15.3 FPS |
| **Mean System Performance**| **0.568 m** | **1.523 m** | **62.3%** | **0.928 m** | **2.741 m** | **64.5%** | **50.1 FPS** |

### 5.3 Detailed Scenario Breakdown

#### Scenario 1: Simple Path (Rectangular Loop)
- **Path Description:** Continuous rectangular walk ($12.06\text{ m}$ perimeter) around the indoor room with $100\%$ marker visibility.
- **Analysis:** Baseline VIO accumulates inertial drift over the walk ($2.063\text{ m}$ ATE RMSE, $3.712\text{ m}$ endpoint drift). Periodic 6-DoF landmark updates constrain the ES-EKF covariance, reducing ATE RMSE to **$0.492\text{ m}$** ($76.1\%$ reduction) and endpoint drift to **$0.634\text{ m}$** ($82.9\%$ reduction).

#### Scenario 2: Marker-Loss Path (Dead-Reckoning During Blackout)
- **Path Description:** The sensing platform enters a prolonged $3.5\text{ s}$ segment ($35\%\text{–}70\%$ of the run; $64.7\%$ overall detection rate) with zero visible markers, testing pure visual-inertial propagation.
- **Analysis:** During marker blackout, the 15-state ES-EKF smoothly continues trajectory integration using 100 Hz IMU propagation and KLT visual odometry. Upon marker re-acquisition, the landmark observation corrects accumulated drift, reducing ATE RMSE from $1.351\text{ m}$ to **$0.572\text{ m}$** ($57.7\%$ reduction) and endpoint drift from $2.863\text{ m}$ to **$0.606\text{ m}$** ($78.8\%$ reduction).

#### Scenario 3: Closed-Loop Path (Loop-Closure Drift Elimination)
- **Path Description:** Circular trajectory ($10.06\text{ m}$) returning to the starting region and re-observing earlier mapped markers ($78.0\%$ detection rate), saving the reconstructed map to `data/maps/room_map.json`.
- **Analysis:** Re-detecting previously mapped landmarks triggers loop-closure correction and pose-graph optimization (mean loop-closure residual $0.040\text{ m}$), reducing ATE RMSE from $1.378\text{ m}$ to **$0.362\text{ m}$** ($73.7\%$ reduction) and endpoint drift from $2.345\text{ m}$ to **$0.514\text{ m}$** ($78.1\%$ reduction).

#### Scenario 4: Repeat Run (Persistent Map Re-localization)
- **Path Description:** Secondary traversal ($9.47\text{ m}$) through the same room loading the persistent `data/maps/room_map.json` constructed during Scenario 3.
- **Analysis:** Using previously mapped landmarks as global anchors immediately constrains pose upon first marker observation, reducing ATE RMSE from $1.226\text{ m}$ to **$0.377\text{ m}$** ($69.2\%$ reduction) and endpoint drift from $2.289\text{ m}$ to **$0.472\text{ m}$** ($79.4\%$ reduction).

#### Scenario 5: Difficult Condition (High Noise, Shaking, Low Light)
- **Path Description:** IMU noise multiplied by $2.5\times$, rapid multi-axis angular motion, dimmed illumination ($0.70\times$), and synthetic image noise ($\sigma = 12$).
- **Analysis:** Under aggressive motion and degraded lighting, $\chi^2$ Mahalanobis gating ($d_M^2 \le 16.81$) filters outlier updates while preserving bounded ATE RMSE (**$1.039\text{ m}$** vs $1.598\text{ m}$, $35.0\%$ improvement).

### 5.4 Real Smartphone Hardware Dataset Replay (`20261101_201927_287129598d79`)
An exploratory replay was executed using the MSCKF + ArUco pipeline (`core/replay_engine.py`) on a real OnePlus CPH2585 capture (`372` JPEG frames at $640 \times 480$, `32,717` raw IMU events over $80.2\text{ s}$):
- **ArUco Detection:** `232 / 372` frames ($62.4\%$) contained valid `DICT_4X4_50` detections across all 10 physical markers (IDs `0–9`).
- **MSCKF Execution:** Produced `953` state samples over `76.5 s` in `16.4 s` runtime with `187` visual feature updates, `206` accepted ArUco marker updates, `49` $\chi^2$-rejected outliers, and `10` mapped landmarks (`data/recordings/20261101_201927_287129598d79/processed/trajectory.png`).
- **Measured Gap:** Physical camera calibration (chessboard intrinsics, camera-IMU extrinsics/clock offset) and an independent room ground-truth survey were not captured on the OnePlus device, so absolute metric accuracy is reported on the controlled synthetic benchmark rather than claimed on the uncalibrated phone log.

---

## 6. User Interface & Interactive Build

The system provides two complementary production interfaces:

1. **3D Web Visualizer & Telemetry Engine (`server.py`):**
   - Built on FastAPI, WebSockets, and Three.js with an interactive glassmorphic design system.
   - Real-time 3D camera frustum, ground-truth trajectory, estimated SLAM path, and 3D ArUco markers with ID billboards.
   - Interactive controls: Scenario selection, Play/Pause/Step playback, speed modulation (0.2x–5.0x), map export/import, and live performance metrics (ATE RMSE, Drift, FPS, Latency).
2. **Sensor Telemetry Studio (`ui/visualizer_server.py`):**
   - High-throughput Wi-Fi receiver (port 8765) accepting live data streams from mobile phones.
   - Real-time 3D orientation digital twin (quaternion visualization), 2D floorplan trajectory reconstruction, and multi-channel IMU FFT spectral analysis.

---

## 7. Critical Analysis, Limitations & Failure Modes

### 7.1 Estimator Strengths
- **Tightly Coupled Robustness:** Fusing high-rate inertial propagation with subpixel marker updates prevents the catastrophic scale collapse typical of pure monocular SLAM.
- **Outlier Rejection:** $\chi^2$ Mahalanobis gating prevents corrupting the covariance when markers are observed under extreme glancing angles ($>75^\circ$).
- **Computational Efficiency:** Analytical Jacobians in the ES-EKF allow real-time execution at $15$–$62\text{ FPS}$ on standard CPU hardware without GPU acceleration.

### 7.2 System Limitations & Unverified Hardware Items
1. **Prolonged Dual Blackouts:** If marker visibility is lost simultaneously with textureless visual environments (where KLT feature tracking fails), the system falls back to pure double-integrated IMU propagation, where position drift grows quadratically ($O(t^2)$).
2. **Extreme Angular Dynamics:** Very fast rotations ($>6\text{ rad/s}$) induce rolling-shutter distortion and motion blur in smartphone cameras, degrading `solvePnP` corner localization.
3. **Planar Degeneracy:** When fewer than 2 markers are visible and motion is constant-velocity without excitation, accelerometer bias $b_a$ observability is reduced.
4. **Physical Phone Calibration & Ground-Truth Survey:** The Android OnePlus CPH2585 captures in `data/recordings/` were recorded with approximate intrinsics (`640x480`, `fx=fy=500`) without a dedicated chessboard calibration, camera–IMU extrinsic/clock-offset calibration, or an independent physical room ground-truth survey (`ground_truth.csv`). Accordingly, quantitative ATE/drift accuracy is evaluated on the 5 calibrated synthetic benchmark regimes, while the real phone capture validates end-to-end streaming, synchronization, ArUco detection, and 3D map reconstruction.

### 7.3 Library Attribution & Custom Implementation (Handout Section 13)
- **Custom-Implemented Core:** 15-state Error-State EKF (`filters/vi_slam_estimator.py`), Inertial Propagator & IMU Preintegration (`filters/inertial_propagator.py`, `core/preintegration.py`), MSCKF stochastic cloning & nullspace feature updates (`filters/msckf.py`), Rao-Blackwellized Particle Filter (`filters/particle_filter.py`), pose-graph smoother (`core/graph.py`), persistent Bayesian map manager (`core/map_manager.py`), synthetic 5-scenario benchmark generator (`scenarios/dataset_generator.py`), metrics evaluator (`evaluation/metrics.py`), Android Camera2/IMU Wi-Fi streamer (`data_collection/android/`), and FastAPI/Three.js visualizer (`server.py`, `ui/`).
- **Reused Libraries:** OpenCV (`cv2.aruco`, `solvePnP`, `calcOpticalFlowPyrLK`, `findEssentialMat`, `recoverPose`) for low-level feature tracking and PnP solving; NumPy and SciPy (`scipy.spatial.transform.Rotation`, `scipy.optimize.least_squares`) for matrix algebra and Lie group operations; FastAPI/Uvicorn/Three.js for web telemetry and 3D rendering.

---

## 8. Conclusions & Fulfillment of Learning Objectives

The project satisfies the core engineering specifications of the **IE415 Course Project Handout**:
- **Coordinate Transformations:** Fully formulated using $\mathrm{SE}(3)$ Lie group kinematics and $\mathfrak{so}(3)$ error-state representations.
- **Sensor Synchronization:** Microsecond/nanosecond timestamping across camera frames and IMU samples (`events.jsonl` / `frames.csv`).
- **All Marker Roles Implemented:** Dynamic discovery, global anchor attachments, loop-closure constraints, and repeat-run relocalization.
- **Complete Deliverable Set:** Proposal, System Design Document, Technical Report, Presentation Deck, Interactive 3D Web Application, Representative Real & Synthetic Datasets, and Automated Test Suite passing **34/34 tests**.


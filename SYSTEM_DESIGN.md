# System Design Document: Visual-Inertial ArUco SLAM
**Course:** IE415: Control of Autonomous Systems  
**Deliverable 2:** Architecture, Coordinate Frames, Data Flow, Calibration, and State Estimation

---

## 1. System Architecture & Processing Pipeline

The visual-inertial SLAM system integrates high-rate inertial measurements with camera frames and fiducial marker observations. The data processing flow is structured as follows:

```
[ Camera Images (30 Hz) ] ──> [ ArUco Tracker (solvePnP) ] ──> [ Landmark Updates / Loops ] ──┐
             │                                                                                  │
             └──> [ Visual Odometry (KLT/Essential Matrix) ] ──> [ ES-EKF Fusion Engine ] <─────┤
                                                                         ▲                      │
[ IMU Samples (100 Hz) ] ───> [ Inertial Propagator (x_k) ] ─────────────┘                      │
                                                                                                ▼
                                                                                   [ Pose-Graph Optimization ]
                                                                                                │
                                                                                                ▼
                                                                                    [ 3D Web Visualizer & HUD ]
```

---

## 2. Coordinate Frames & Transformations

The system explicitly models four right-handed reference frames:

1. **World Frame ($\mathcal{W}$):** Fixed room reference frame. $+Z$ points vertically upward (against gravity), $+X$ points East along the room length, and $+Y$ points North along the room width.
2. **Body/IMU Frame ($\mathcal{B}$):** Fixed to the moving platform / smartphone body. $+X$ points forward, $+Y$ points left, $+Z$ points upward.
3. **Camera Optical Frame ($\mathcal{C}$):** Pinhole camera optical coordinate system. $+Z$ points along the optical axis into the scene (depth), $+X$ points right, $+Y$ points downward.
4. **Marker Frame ($\mathcal{M}_i$):** Local coordinate system centered at ArUco marker $i$. Corners lie on the $XY$ plane ($\pm s$ in $X$ and $Y$), and $+Z$ points normal outward from the mounting surface.

### Rigid-Body Transformations:
- **Body to Camera Extrinsics ($^B T_C$ or $^C T_B$):**
  $$R_{BC} = \begin{bmatrix} 0 & 0 & 1 \\ -1 & 0 & 0 \\ 0 & -1 & 0 \end{bmatrix}, \quad p_{BC} = [0, 0, 0]^T$$
  Relates vectors between the IMU body frame and the optical camera frame.

- **Camera to Marker Relative Pose ($^{C_k} T_{M_i}$):**
  Obtained via OpenCV Perspective-n-Point (`cv2.solvePnP`) using physical corner coordinates and camera intrinsics $(K, D)$:
  $$p_C = R_{CM} p_M + t_{CM}$$

- **Global Landmark Mapping:**
  When a new marker $M_i$ is observed at camera pose $^W T_{C_k}$:
  $$^W T_{M_i} = ^W T_{C_k} \cdot ^{C_k} T_{M_i}$$

- **Camera Pose Constraint from Known Anchor:**
  When an anchor marker $M_i$ with known global pose $^W T_{M_i}$ is re-observed:
  $$^W T_{C_k} = ^W T_{M_i} \cdot (^{C_k} T_{M_i})^{-1}$$

---

## 3. Mathematical State Representation

The navigation state vector $x_k \in \mathbb{R}^{16}$ (15-DoF error state) is represented as:
$$x_k = \begin{bmatrix} p_k^T & v_k^T & q_k^T & b_{a,k}^T & b_{\omega,k}^T \end{bmatrix}^T$$
where:
- $p_k \in \mathbb{R}^3$: Platform 3D position in World frame
- $v_k \in \mathbb{R}^3$: Linear velocity in World frame
- $q_k \in \mathbb{H}$: Unit quaternion representing orientation ($R_{WB}$)
- $b_{a,k} \in \mathbb{R}^3$: Accelerometer bias vector
- $b_{\omega,k} \in \mathbb{R}^3$: Gyroscope bias vector

### 3.1 Inertial Propagation
Given unbiased sensor measurements $\tilde{a} = a_m - b_a$ and $\tilde{\omega} = \omega_m - b_\omega$:
$$\dot{p} = v, \quad \dot{v} = R_{WB} \tilde{a} + g_W, \quad \dot{R}_{WB} = R_{WB} \lfloor \tilde{\omega} \times \rfloor$$
The discrete-time error-state covariance is propagated via:
$$P_{k+1} = F_k P_k F_k^T + Q_d$$

### 3.2 ArUco Marker Measurement Update
For an observed marker $M_i$ with estimated position $^W p_{M_i}$, the predicted observation is:
$$^C p_{M, pred} = R_{WC}^T (^W p_{M_i} - p_{WC})$$
The direct position innovation in world coordinates is:
$$z = (^W p_{M_i} - R_{WC} t_{CM}) - p_{WB}$$
The measurement Jacobian is $H = [I_{3\times 3} \quad 0_{3\times 12}]$. The Kalman gain and state correction are:
$$K = P H^T (H P H^T + R)^{-1}, \quad \delta x = K z$$
Covariance is updated using the numerically stable **Joseph form**:
$$P_{k|k} = (I - K H) P_{k|k-1} (I - K H)^T + K R K^T$$

### 3.3 Pose-Graph Optimization
When a loop closure is detected upon revisiting a known marker, the trajectory is optimized over keyframes $\{X_k\}$ and landmark poses $\{L_i\}$:
$$\min_{\{X_k, L_i\}} \sum_k \|r_{VIO}(X_k, X_{k+1})\|_{\Sigma_k}^2 + \sum_{(k,i)\in \mathcal{O}} \|r_{marker}(X_k, L_i, z_{ki})\|_{\Lambda_{ki}}^2$$

---

## 4. Calibration Procedures

1. **Camera Intrinsics ($K, D$):**
   - Standard pinhole model with plumb bob distortion ($k_1, k_2, p_1, p_2, k_3$).
   - Calibrated using a $9 \times 6$ checkerboard pattern across 25 poses covering diverse depths and tilt angles.
2. **Camera-IMU Extrinsics ($R_{BC}, p_{BC}$):**
   - Static body alignment matrix aligning body axes with camera optical axes.
   - Hand-eye calibration or CAD-surveyed physical dimensions.

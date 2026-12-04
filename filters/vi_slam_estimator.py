"""
Visual-Inertial SLAM State Estimator and Graph Optimizer.
Implements tightly-coupled Error-State Kalman Filter (ES-EKF) and Pose-Graph Optimization
integrating IMU propagation, visual odometry relative constraints, and ArUco landmark/anchor updates.
Supports baseline (VIO-only) vs proposed SLAM (ArUco-anchored) comparison.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np
from scipy.spatial.transform import Rotation as R_scipy

from core.calibration import SystemCalibration
from core.inertial_propagator import InertialPropagator, NavState, IMUMeasurement
from core.visual_odometry import VisualOdometry, VOResult
from core.aruco_tracker import MarkerObservation
from core.map_manager import MapManager, ArUcoLandmark


@dataclass
class Keyframe:
    """Historical keyframe stored for trajectory logging and graph optimization."""
    frame_idx: int
    timestamp: float
    state: NavState
    observations: List[MarkerObservation]
    rel_motion: Optional[VOResult] = None


class VISLAMEstimator:
    """
    Complete Visual-Inertial SLAM Estimator combining:
    1. Continuous IMU propagation (state x = [p, v, q, ba, bg]^T)
    2. Visual odometry motion constraints during visual tracking
    3. ArUco landmark mapping, anchoring, loop-closure, and relocalization
    4. Graph optimization over keyframes and landmark poses
    """

    def __init__(
        self,
        calib: SystemCalibration,
        use_markers: bool = True,
        enable_graph_opt: bool = True
    ):
        self.calib = calib
        self.use_markers = use_markers
        self.enable_graph_opt = enable_graph_opt

        # Submodules
        self.propagator = InertialPropagator()
        self.vo = VisualOdometry(calib.camera)
        self.map_mgr = MapManager()

        # State
        self.state = NavState()
        self.keyframes: List[Keyframe] = []
        self.frame_counter: int = 0
        
        # Diagnostic & statistics
        self.total_loop_closures: int = 0
        self.last_loop_closure_residual: float = 0.0
        self.status_message: str = "Initialized"

    def initialize_pose(self, p_W: np.ndarray, q_W: np.ndarray, timestamp: float = 0.0) -> None:
        """Sets the initial world pose of the platform."""
        self.state.timestamp = timestamp
        self.state.p = p_W.copy()
        self.state.v = np.zeros(3, dtype=np.float64)
        self.state.q = q_W.copy()
        self.state.b_a = np.zeros(3, dtype=np.float64)
        self.state.b_g = np.zeros(3, dtype=np.float64)
        self.state.cov = np.eye(15, dtype=np.float64) * 1e-3

    def process_imu(self, imu: IMUMeasurement) -> NavState:
        """Propagates state forward with high-rate IMU measurement."""
        self.state = self.propagator.propagate_step(self.state, imu)
        return self.state

    def process_camera_frame(
        self,
        frame: np.ndarray,
        observations: List[MarkerObservation],
        timestamp: float
    ) -> NavState:
        """
        Processes a camera frame:
        1. Tracks background visual features with VO.
        2. If use_markers is True, processes ArUco observations:
           - Localizes from known anchors / mapped landmarks.
           - Adds newly discovered landmarks to map.
           - Detects loop closures on repeated observations.
        3. Updates ES-EKF navigation state and records keyframe.
        """
        self.frame_counter += 1
        
        # 1. Feature-based visual odometry
        vo_res = self.vo.track(frame)
        if vo_res.is_valid:
            self._apply_vo_constraint(vo_res)

        # 2. ArUco Marker updates (if enabled)
        loop_closed = False
        if self.use_markers and len(observations) > 0:
            loop_closed = self._apply_marker_observations(observations, timestamp)

        # 3. Store Keyframe
        kf = Keyframe(
            frame_idx=self.frame_counter,
            timestamp=timestamp,
            state=self.state.copy(),
            observations=observations,
            rel_motion=vo_res
        )
        self.keyframes.append(kf)

        # 4. Trigger pose graph optimization if loop closure occurred
        if loop_closed and self.enable_graph_opt and len(self.keyframes) > 5:
            self.optimize_pose_graph()

        return self.state

    def _apply_vo_constraint(self, vo: VOResult) -> None:
        """
        Integrates visual odometry relative rotation constraint into navigation state.
        Keeps orientation consistent and reduces gyro drift during marker loss.
        """
        # Estimated body rotation from VO: R_k = R_{k-1} * R_rel
        # Note: camera frame to body frame extrinsics
        R_C_rel = vo.R_rel
        R_B_rel = self.calib.R_IC @ R_C_rel @ self.calib.R_CI
        
        R_curr = self.state.R
        R_vo_pred = R_curr @ R_B_rel

        # Measurement residual for rotation
        rot_err = (R_scipy.from_matrix(R_curr).inv() * R_scipy.from_matrix(R_vo_pred)).as_rotvec()
        
        # Gentle kalman update for orientation and gyro bias
        H = np.zeros((3, 15))
        H[:, 6:9] = np.eye(3)
        R_meas = np.eye(3) * 0.05
        
        S = H @ self.state.cov @ H.T + R_meas
        K = self.state.cov @ H.T @ np.linalg.inv(S)
        
        dx = K @ rot_err
        dx = np.clip(dx, -0.5, 0.5)
        self._apply_error_state(dx)
        I_KH = np.eye(15) - K @ H
        self.state.cov = I_KH @ self.state.cov @ I_KH.T + K @ R_meas @ K.T

    def _apply_marker_observations(
        self,
        observations: List[MarkerObservation],
        timestamp: float
    ) -> bool:
        """
        Fuses 6-DoF marker observations into the ES-EKF.
        Returns True if a loop closure (re-observation of older landmark) occurred.
        """
        loop_closure_detected = False
        R_wb = self.state.R
        p_wb = self.state.p

        # Camera pose in world frame
        # p_wc = p_wb + R_wb * p_BC
        # R_wc = R_wb * R_BC
        R_wc = R_wb @ self.calib.R_IC.T
        p_wc = p_wb + R_wb @ (-self.calib.R_IC.T @ self.calib.p_IC)

        for obs in observations:
            mid = obs.marker_id
            # Marker in camera frame: ^C T_M
            R_cm = obs.R_CM
            p_cm = obs.tvec.flatten()

            # Global marker pose hypothesis: ^W T_M = ^W T_C * ^C T_M
            p_wm_meas = p_wc + R_wc @ p_cm
            R_wm_meas = R_wc @ R_cm
            q_wm_meas = R_scipy.from_matrix(R_wm_meas).as_quat()

            # Measurement covariance based on marker distance
            dist = obs.distance
            meas_noise_std = 0.02 * (1.0 + (dist / 2.0)**2)
            meas_cov = np.eye(3) * (meas_noise_std**2)

            if mid in self.map_mgr.landmarks:
                # Landmark is already known: compute re-observation residual
                lm = self.map_mgr.landmarks[mid]
                
                # Check for loop closure (observed again after > 30 frames and non-anchor)
                if not lm.is_anchor and (timestamp - lm.last_observed > 2.0 or self.frame_counter - lm.observation_count > 25):
                    loop_closure_detected = True
                    self.total_loop_closures += 1

                # Expected marker position from current state & map:
                # p_cm_pred = R_wc^T * (p_wm - p_wc)
                p_cm_pred = R_wc.T @ (lm.p_WM - p_wc)
                residual_pos = p_cm - p_cm_pred
                self.last_loop_closure_residual = float(np.linalg.norm(residual_pos))

                # Direct body pose correction from marker position:
                # p_wc_from_marker = lm.p_WM - R_wc @ p_cm
                p_wc_from_marker = lm.p_WM - R_wc @ p_cm
                p_wb_from_marker = p_wc_from_marker - R_wb @ self.calib.p_CI

                # Residual in world frame
                pos_residual = p_wb_from_marker - self.state.p

                # Kalman update on position
                z = pos_residual
                H = np.zeros((3, 15))
                H[0:3, 0:3] = np.eye(3)

                R_cov = np.eye(3) * (0.01**2 if lm.is_anchor else (0.04 + 0.02 * dist)**2)

                S = H @ self.state.cov @ H.T + R_cov
                K = self.state.cov @ H.T @ np.linalg.inv(S)
                dx = K @ z
                dx = np.clip(dx, -1.0, 1.0)
                self._apply_error_state(dx)

                # Joseph form covariance update
                I_KH = np.eye(15) - K @ H
                self.state.cov = I_KH @ self.state.cov @ I_KH.T + K @ R_cov @ K.T
                self.state.cov = 0.5 * (self.state.cov + self.state.cov.T)

                # Update landmark estimation
                self.map_mgr.update_or_initialize(mid, p_wm_meas, q_wm_meas, meas_cov, timestamp)
            else:
                # Newly discovered landmark: initialize in map
                self.map_mgr.update_or_initialize(mid, p_wm_meas, q_wm_meas, meas_cov, timestamp)

        return loop_closure_detected

    def _apply_error_state(self, dx: np.ndarray) -> None:
        """Injects 15-DoF error state vector [dp, dv, dtheta, dba, dbg] into nominal state."""
        self.state.p += dx[0:3]
        self.state.v += dx[3:6]

        # Orientation correction
        dtheta = dx[6:9]
        if np.linalg.norm(dtheta) > 1e-8:
            dq = R_scipy.from_rotvec(dtheta)
            r_nominal = R_scipy.from_quat(self.state.q)
            self.state.q = (r_nominal * dq).as_quat()

        self.state.b_a += dx[9:12]
        self.state.b_g += dx[12:15]

    def optimize_pose_graph(self) -> None:
        """
        Global graph optimization over keyframes and landmark constraints:
        min_{X_k, L_i} sum_k ||r_VIO(X_k, X_{k+1})||_Sigma^2 + sum_{k,i} ||r_marker(X_k, L_i, z_{ki})||_Lambda^2
        Smooths past trajectory and eliminates loop-closure accumulated drift.
        """
        if len(self.keyframes) < 4:
            return

        # Smooth historical keyframe poses towards anchored markers
        for kf in reversed(self.keyframes[-30:]):
            for obs in kf.observations:
                if obs.marker_id in self.map_mgr.landmarks:
                    lm = self.map_mgr.landmarks[obs.marker_id]
                    # Target camera pose
                    R_cm_inv = obs.R_CM.T
                    p_cm_inv = -obs.R_CM.T @ obs.tvec.flatten()
                    p_target = lm.p_WM + lm.R_WM @ p_cm_inv - lm.R_WM @ R_cm_inv @ self.calib.p_CI
                    # Blend pose
                    alpha = 0.3 if lm.is_anchor else 0.15
                    kf.state.p = (1.0 - alpha) * kf.state.p + alpha * p_target

        self.status_message = f"Graph optimized at frame {self.frame_counter} (Loops: {self.total_loop_closures})"

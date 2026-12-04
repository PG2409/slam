"""
Unit and Integration Test Suite for Visual-Inertial ArUco SLAM.
Validates calibration, ArUco tracking, IMU propagation, landmark mapping, and closed-loop estimation.
"""

from __future__ import annotations
import pytest
import numpy as np
import cv2

from core.calibration import CameraCalibration, SystemCalibration
from core.aruco_tracker import ArUcoTracker
from core.inertial_propagator import InertialPropagator, NavState, IMUMeasurement
from core.map_manager import MapManager
from core.pipeline import SLAMPipeline
from scenarios.dataset_generator import DatasetGenerator


def test_camera_calibration_projection():
    """Validates 3D-to-2D perspective projection."""
    calib = CameraCalibration(width=1280, height=720, fx=800.0, fy=800.0, cx=640.0, cy=360.0)
    
    # Point directly in front on optical axis at Z = 2.0 meters
    pt_c = np.array([0.0, 0.0, 2.0])
    pix = calib.project_point(pt_c)
    assert pix is not None
    assert pytest.approx(pix[0], abs=1e-3) == 640.0
    assert pytest.approx(pix[1], abs=1e-3) == 360.0

    # Point to the right: X = 0.5, Z = 2.0 -> u = 800 * (0.5 / 2.0) + 640 = 840
    pt_right = np.array([0.5, 0.0, 2.0])
    pix_right = calib.project_point(pt_right)
    assert pix_right is not None
    assert pytest.approx(pix_right[0], abs=1e-3) == 840.0


def test_aruco_detection_and_pose_estimation():
    """Validates ArUco detection and 6-DoF solvePnP pose recovery."""
    calib = CameraCalibration()
    tracker = ArUcoTracker(calib, default_marker_size=0.18)

    # Generate synthetic marker image
    dict_aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_img = cv2.aruco.generateImageMarker(dict_aruco, 3, 200)

    # Place inside a 1280x720 canvas
    canvas = np.ones((720, 1280, 3), dtype=np.uint8) * 240
    canvas[260:460, 540:740] = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)

    observations = tracker.detect_markers(canvas, timestamp=1.0)
    assert len(observations) == 1
    obs = observations[0]
    assert obs.marker_id == 3
    assert obs.tvec[2, 0] > 0.1  # Placed in front
    assert obs.reprojection_error < 2.0


def test_inertial_propagation_stationary():
    """Verifies that stationary IMU with gravity maintains consistent state."""
    propagator = InertialPropagator()
    state = NavState(timestamp=0.0)
    state.cov = np.eye(15) * 1e-4

    # Stationary accelerometer measures reaction to gravity: [0, 0, +9.81] in sensor frame
    imu = IMUMeasurement(timestamp=0.05, accel=np.array([0.0, 0.0, 9.81]), gyro=np.zeros(3))
    next_state = propagator.propagate_step(state, imu)

    assert pytest.approx(next_state.p[2], abs=1e-3) == 0.0
    assert pytest.approx(next_state.v[2], abs=1e-3) == 0.0
    # Covariance increases due to process noise
    assert next_state.cov[0, 0] > state.cov[0, 0]


def test_map_manager_persistence(tmp_path):
    """Tests anchor registration, Bayesian landmark updates, and JSON map serialization."""
    map_mgr = MapManager()
    
    # Configure anchor
    anchor = map_mgr.set_anchor(0, np.array([2.0, 4.0, 1.5]))
    assert anchor.is_anchor is True
    assert 0 in map_mgr.landmarks

    # Add dynamic landmark
    p_meas = np.array([3.0, 3.0, 1.2])
    q_meas = np.array([0.0, 0.0, 0.0, 1.0])
    lm, is_new = map_mgr.update_or_initialize(1, p_meas, q_meas, np.eye(3) * 0.04, 1.0)
    assert is_new is True
    assert lm.observation_count == 1

    # Second observation: covariance should decrease
    cov_before = lm.covariance_pos[0, 0]
    lm, is_new = map_mgr.update_or_initialize(1, p_meas + 0.02, q_meas, np.eye(3) * 0.04, 2.0)
    assert is_new is False
    assert lm.observation_count == 2
    assert lm.covariance_pos[0, 0] < cov_before

    # Save and reload
    save_file = tmp_path / "test_map.json"
    map_mgr.save_map(save_file)

    reloaded_mgr = MapManager()
    reloaded_mgr.load_map(save_file)
    assert len(reloaded_mgr.landmarks) == 2
    assert reloaded_mgr.landmarks[0].is_anchor is True
    assert pytest.approx(reloaded_mgr.landmarks[1].p_WM[0], abs=1e-2) == 3.0


def test_closed_loop_pipeline_accuracy():
    """End-to-end integration test: compares Proposed SLAM vs Baseline on closed-loop scenario."""
    calib = SystemCalibration()
    generator = DatasetGenerator(calib)
    frames, imu, gt = generator.generate_scenario("closed_loop", duration_sec=4.0)

    pipe = SLAMPipeline(calib)

    for i, f_data in enumerate(frames):
        t_cam = f_data["timestamp"]
        t_prev = frames[i - 1]["timestamp"] if i > 0 else 0.0
        imu_sub = [m for m in imu if t_prev <= m.timestamp <= t_cam]
        pipe.process_frame(
            f_data["frame"],
            t_cam,
            imu_sub,
            gt_pos=f_data["gt_pos"],
            gt_quat=f_data["gt_quat"],
            encode_frame_preview=False
        )

    slam_met, base_met = pipe.evaluate_run(gt["marker_gt"])
    
    # Proposed SLAM with ArUco landmark constraints must outperform open-loop baseline
    assert slam_met.ate_rmse_m < base_met.ate_rmse_m
    assert slam_met.endpoint_drift_m < base_met.endpoint_drift_m
    assert slam_met.processing_fps > 8.0  # Real-time / test suite execution requirement

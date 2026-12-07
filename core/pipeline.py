"""
Unified SLAM Execution Pipeline.
Integrates sensor streams, ArUco tracking, state estimation, dual-mode execution (Proposed vs Baseline),
and quantitative benchmarking.
"""

from __future__ import annotations
import time
import base64
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import cv2

from core.calibration import SystemCalibration
from core.aruco_tracker import ArUcoTracker, MarkerObservation
from core.vi_slam_estimator import VISLAMEstimator, NavState
from core.inertial_propagator import IMUMeasurement
from evaluation.metrics import Evaluator, EvaluationMetrics
from scenarios.dataset_generator import DatasetGenerator


@dataclass
class PipelineStepResult:
    """Telemetry packet produced after processing each camera frame."""
    frame_idx: int
    timestamp: float
    est_pos: List[float]
    est_quat: List[float]
    gt_pos: Optional[List[float]]
    gt_quat: Optional[List[float]]
    baseline_pos: Optional[List[float]]
    detected_markers: List[dict]
    landmarks: List[dict]
    metrics: dict
    status: str
    annotated_frame_b64: Optional[str] = None

    def to_telemetry_dict(self) -> dict:
        return {
            "frame_idx": self.frame_idx,
            "timestamp": self.timestamp,
            "est_pos": self.est_pos,
            "est_quat": self.est_quat,
            "gt_pos": self.gt_pos,
            "gt_quat": self.gt_quat,
            "baseline_pos": self.baseline_pos,
            "detected_markers": self.detected_markers,
            "landmarks": self.landmarks,
            "metrics": self.metrics,
            "status": self.status,
            "preview_b64": self.annotated_frame_b64
        }


class SLAMPipeline:
    """
    High-level SLAM coordinator executing the full visual-inertial pipeline.
    Runs both the proposed ArUco-anchored SLAM and the VIO-only baseline for live comparison.
    """

    def __init__(
        self,
        calib: Optional[SystemCalibration] = None,
        use_anchors: bool = True,
        marker_size: float = 0.25,
        dictionary_name: str = "DICT_4X4_50"
    ):
        self.calib = calib or SystemCalibration()
        self.use_anchors = use_anchors

        self.tracker = ArUcoTracker(
            self.calib.camera,
            default_marker_size=marker_size,
            dictionary_name=dictionary_name
        )
        self.estimator_slam = VISLAMEstimator(self.calib, use_markers=True, enable_graph_opt=True)
        self.estimator_baseline = VISLAMEstimator(self.calib, use_markers=False, enable_graph_opt=False)

        # Trajectory logs
        self.timestamps: List[float] = []
        self.slam_positions: List[np.ndarray] = []
        self.slam_orientations: List[np.ndarray] = []
        self.baseline_positions: List[np.ndarray] = []
        self.baseline_orientations: List[np.ndarray] = []
        self.gt_positions: List[np.ndarray] = []
        self.gt_orientations: List[np.ndarray] = []

        self.step_runtimes: List[float] = []
        self.detection_frames_count: int = 0
        self.loop_residuals: List[float] = []

        self.is_initialized: bool = False

    @property
    def map_mgr(self):
        """MapManager instance from the proposed SLAM estimator."""
        return self.estimator_slam.map_mgr

    def initialize_anchors(self, known_anchors: Dict[int, np.ndarray]) -> None:
        """Sets known anchor landmark positions in the map manager."""
        for mid, pos in known_anchors.items():
            self.estimator_slam.map_mgr.set_anchor(mid, pos)

    def reset(self) -> None:
        """Resets all estimators and logs."""
        self.estimator_slam = VISLAMEstimator(self.calib, use_markers=True, enable_graph_opt=True)
        self.estimator_baseline = VISLAMEstimator(self.calib, use_markers=False, enable_graph_opt=False)
        self.timestamps.clear()
        self.slam_positions.clear()
        self.slam_orientations.clear()
        self.baseline_positions.clear()
        self.baseline_orientations.clear()
        self.gt_positions.clear()
        self.gt_orientations.clear()
        self.step_runtimes.clear()
        self.detection_frames_count = 0
        self.loop_residuals.clear()
        self.is_initialized = False

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        imu_samples: List[IMUMeasurement],
        gt_pos: Optional[np.ndarray] = None,
        gt_quat: Optional[np.ndarray] = None,
        encode_frame_preview: bool = True
    ) -> PipelineStepResult:
        """
        Processes synchronized IMU samples and a camera frame.
        """
        t_start = time.perf_counter()

        # Initialize starting poses if first step
        if not self.is_initialized:
            p0 = gt_pos.copy() if gt_pos is not None else np.array([0.0, 0.0, 1.2], dtype=np.float64)
            if gt_quat is not None:
                q0 = gt_quat.copy()
            elif len(imu_samples) > 0:
                from scipy.spatial.transform import Rotation as R_scipy
                a_mean = np.mean([m.accel for m in imu_samples], axis=0)
                a_norm = np.linalg.norm(a_mean)
                if a_norm > 1.0:
                    rot_align, _ = R_scipy.align_vectors([[0.0, 0.0, 1.0]], [a_mean / a_norm])
                    q0 = rot_align.as_quat()
                else:
                    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            else:
                q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            self.estimator_slam.initialize_pose(p0, q0, timestamp)
            self.estimator_baseline.initialize_pose(p0, q0, timestamp)
            self.is_initialized = True

        # 1. Propagate IMU samples through both estimators
        for imu in imu_samples:
            self.estimator_slam.process_imu(imu)
            self.estimator_baseline.process_imu(imu)

        # 2. Detect ArUco markers in current camera frame
        observations = self.tracker.detect_markers(frame, timestamp=timestamp)
        if len(observations) > 0:
            self.detection_frames_count += 1

        # 3. Process frame with proposed ArUco SLAM
        slam_state = self.estimator_slam.process_camera_frame(frame, observations, timestamp)
        
        # 4. Process frame with baseline (VIO only, no marker constraints)
        baseline_state = self.estimator_baseline.process_camera_frame(frame, [], timestamp)

        step_duration = time.perf_counter() - t_start
        self.step_runtimes.append(step_duration)

        # Record trajectory history
        self.timestamps.append(timestamp)
        self.slam_positions.append(slam_state.p.copy())
        self.slam_orientations.append(slam_state.q.copy())
        self.baseline_positions.append(baseline_state.p.copy())
        self.baseline_orientations.append(baseline_state.q.copy())
        if gt_pos is not None:
            self.gt_positions.append(gt_pos.copy())
        if gt_quat is not None:
            self.gt_orientations.append(gt_quat.copy())

        if self.estimator_slam.last_loop_closure_residual > 0.0:
            self.loop_residuals.append(self.estimator_slam.last_loop_closure_residual)

        # Quick real-time metrics
        cur_err = float(np.linalg.norm(slam_state.p - gt_pos)) if gt_pos is not None else 0.0
        base_err = float(np.linalg.norm(baseline_state.p - gt_pos)) if gt_pos is not None else 0.0

        # Prepare landmark list
        landmarks_data = []
        for mid, lm in self.estimator_slam.map_mgr.landmarks.items():
            landmarks_data.append({
                "id": mid,
                "pos": lm.p_WM.tolist(),
                "is_anchor": lm.is_anchor,
                "obs_count": lm.observation_count
            })

        # Detected markers info
        det_data = []
        for obs in observations:
            det_data.append({
                "id": obs.marker_id,
                "dist": round(obs.distance, 2),
                "rvec": obs.rvec.flatten().tolist(),
                "tvec": obs.tvec.flatten().tolist()
            })

        # Annotated image preview (optional base64 encoding for web visualizer)
        frame_b64 = None
        if encode_frame_preview:
            annotated = self.tracker.draw_detections(frame, observations, draw_axes=True)
            # Add trajectory HUD text
            hud_text = f"Pos: [{slam_state.p[0]:.2f}, {slam_state.p[1]:.2f}, {slam_state.p[2]:.2f}] | Markers: {len(observations)}"
            cv2.putText(annotated, hud_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            if gt_pos is not None:
                err_text = f"SLAM Err: {cur_err:.3f}m | Baseline Err: {base_err:.3f}m"
                cv2.putText(annotated, err_text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (50, 180, 255), 2)
            
            # Compress to JPEG
            _, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            frame_b64 = base64.b64encode(buf).decode("utf-8")

        return PipelineStepResult(
            frame_idx=self.estimator_slam.frame_counter,
            timestamp=timestamp,
            est_pos=slam_state.p.tolist(),
            est_quat=slam_state.q.tolist(),
            gt_pos=gt_pos.tolist() if gt_pos is not None else None,
            gt_quat=gt_quat.tolist() if gt_quat is not None else None,
            baseline_pos=baseline_state.p.tolist(),
            detected_markers=det_data,
            landmarks=landmarks_data,
            metrics={
                "current_error_m": round(cur_err, 4),
                "baseline_error_m": round(base_err, 4),
                "visible_markers": len(observations),
                "mapped_landmarks": len(self.estimator_slam.map_mgr.landmarks),
                "loop_closures": self.estimator_slam.total_loop_closures,
                "fps": round(1.0 / max(step_duration, 0.001), 1),
                "latency_ms": round(step_duration * 1000.0, 1)
            },
            status=self.estimator_slam.status_message,
            annotated_frame_b64=frame_b64
        )

    def evaluate_run(self, gt_marker_dict: Optional[Dict[int, np.ndarray]] = None) -> Tuple[EvaluationMetrics, EvaluationMetrics]:
        """
        Computes Section 9 quantitative comparison between:
        1. Proposed Visual-Inertial ArUco SLAM
        2. Baseline (Visual-Inertial Odometry only)
        """
        est_lm_positions = {mid: lm.p_WM for mid, lm in self.estimator_slam.map_mgr.landmarks.items()}

        slam_metrics = Evaluator.evaluate(
            est_timestamps=np.array(self.timestamps),
            est_positions=np.array(self.slam_positions),
            est_orientations=np.array(self.slam_orientations),
            gt_timestamps=np.array(self.timestamps),
            gt_positions=np.array(self.gt_positions),
            gt_orientations=np.array(self.gt_orientations),
            est_markers=est_lm_positions,
            gt_markers=gt_marker_dict,
            loop_residuals=self.loop_residuals,
            detection_counts=self.detection_frames_count,
            runtimes_sec=self.step_runtimes
        )

        baseline_metrics = Evaluator.evaluate(
            est_timestamps=np.array(self.timestamps),
            est_positions=np.array(self.baseline_positions),
            est_orientations=np.array(self.baseline_orientations),
            gt_timestamps=np.array(self.timestamps),
            gt_positions=np.array(self.gt_positions),
            gt_orientations=np.array(self.gt_orientations),
            est_markers=None,
            gt_markers=gt_marker_dict,
            loop_residuals=[],
            detection_counts=0,
            runtimes_sec=self.step_runtimes
        )

        return slam_metrics, baseline_metrics

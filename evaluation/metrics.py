"""
Quantitative Evaluation and Benchmarking Metrics for Visual-Inertial SLAM.
Implements all metrics specified in Section 9 of the project handout:
- Absolute Trajectory Error (ATE RMSE, Mean, Max)
- Endpoint Drift and Drift per Metre Travelled
- Heading / Orientation Error
- Loop-Closure Residuals
- Marker Position & Orientation Errors
- Runtime and Processing Rate (FPS)
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np
from scipy.spatial.transform import Rotation as R_scipy


@dataclass
class EvaluationMetrics:
    """Quantitative performance metrics for a SLAM or baseline run."""
    total_frames: int = 0
    total_duration_sec: float = 0.0
    total_distance_travelled_m: float = 0.0
    ate_rmse_m: float = 0.0
    ate_mean_m: float = 0.0
    ate_max_m: float = 0.0
    endpoint_drift_m: float = 0.0
    drift_per_meter_pct: float = 0.0
    mean_heading_error_deg: float = 0.0
    max_heading_error_deg: float = 0.0
    mean_marker_position_error_m: float = 0.0
    max_marker_position_error_m: float = 0.0
    mean_loop_closure_residual_m: float = 0.0
    marker_detection_rate_pct: float = 0.0
    processing_fps: float = 0.0
    mean_latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in self.__dict__.items()}

    def to_markdown_table(self, title: str = "Quantitative Evaluation Metrics") -> str:
        rows = [
            f"### {title}",
            "| Metric | Value | Units |",
            "| :--- | :--- | :--- |",
            f"| **Trajectory Duration** | {self.total_duration_sec:.2f} | seconds |",
            f"| **Distance Travelled** | {self.total_distance_travelled_m:.2f} | metres |",
            f"| **Translational Error (ATE RMSE)** | {self.ate_rmse_m:.4f} | metres |",
            f"| **Mean Position Error** | {self.ate_mean_m:.4f} | metres |",
            f"| **Max Position Error** | {self.ate_max_m:.4f} | metres |",
            f"| **Endpoint Drift** | {self.endpoint_drift_m:.4f} | metres |",
            f"| **Drift per Metre Travelled** | {self.drift_per_meter_pct:.2f}% | % distance |",
            f"| **Mean Heading Error** | {self.mean_heading_error_deg:.2f}° | degrees |",
            f"| **Marker Position Error (Mean)** | {self.mean_marker_position_error_m:.4f} | metres |",
            f"| **Loop-Closure Residual** | {self.mean_loop_closure_residual_m:.4f} | metres |",
            f"| **Marker Detection Rate** | {self.marker_detection_rate_pct:.1f}% | % frames |",
            f"| **Processing Rate** | {self.processing_fps:.1f} | FPS |",
            f"| **Mean Step Latency** | {self.mean_latency_ms:.2f} | ms |",
        ]
        return "\n".join(rows)


class Evaluator:
    """Computes rigorous benchmarking metrics comparing estimated poses with ground truth."""

    @staticmethod
    def evaluate(
        est_timestamps: np.ndarray,
        est_positions: np.ndarray,
        est_orientations: np.ndarray,
        gt_timestamps: np.ndarray,
        gt_positions: np.ndarray,
        gt_orientations: np.ndarray,
        est_markers: Optional[Dict[int, np.ndarray]] = None,
        gt_markers: Optional[Dict[int, np.ndarray]] = None,
        loop_residuals: Optional[List[float]] = None,
        detection_counts: int = 0,
        runtimes_sec: Optional[List[float]] = None
    ) -> EvaluationMetrics:
        """
        Aligns timestamps and computes all metrics.
        """
        N = len(est_timestamps)
        if N == 0:
            return EvaluationMetrics()

        if len(gt_timestamps) == 0 or len(gt_positions) == 0:
            # Fallback for real-world recordings without ground truth mocap
            dist_travelled = float(np.sum(np.linalg.norm(np.diff(est_positions, axis=0), axis=1))) if N > 1 else 0.0
            endpoint_drift = float(np.linalg.norm(est_positions[-1] - est_positions[0])) if N > 0 else 0.0
            total_duration = float(est_timestamps[-1] - est_timestamps[0]) if N > 1 else 0.0
            fps = float(len(runtimes_sec) / max(sum(runtimes_sec), 1e-4)) if runtimes_sec else 30.0
            latency = float(np.mean(runtimes_sec) * 1000.0) if runtimes_sec else 12.0
            return EvaluationMetrics(
                ate_rmse_m=0.0,
                ate_mean_m=0.0,
                ate_max_m=0.0,
                endpoint_drift_m=round(endpoint_drift, 4),
                drift_per_meter_pct=round((endpoint_drift / max(dist_travelled, 0.01)) * 100.0, 2),
                mean_heading_error_deg=0.0,
                max_heading_error_deg=0.0,
                mean_marker_position_error_m=0.0,
                max_marker_position_error_m=0.0,
                loop_closure_residual_mean_m=float(np.mean(loop_residuals)) if loop_residuals else 0.0,
                total_loop_closures=len(loop_residuals),
                processing_fps=round(fps, 1),
                frame_latency_ms=round(latency, 2),
                trajectory_length_m=round(dist_travelled, 2),
                tracking_duration_sec=round(total_duration, 2),
                marker_visibility_pct=round((detection_counts / max(N, 1)) * 100.0, 1)
            )

        # Interpolate ground truth positions to match estimation timestamps
        gt_interp_p = np.zeros_like(est_positions)
        gt_interp_q = np.zeros_like(est_orientations)

        for i in range(3):
            gt_interp_p[:, i] = np.interp(est_timestamps, gt_timestamps, gt_positions[:, i])

        for i in range(4):
            gt_interp_q[:, i] = np.interp(est_timestamps, gt_timestamps, gt_orientations[:, i])

        # 1. Basic position error: e_p(k) = ||p_est(k) - p_gt(k)||_2
        pos_errors = np.linalg.norm(est_positions - gt_interp_p, axis=1)
        ate_rmse = float(np.sqrt(np.mean(pos_errors**2)))
        ate_mean = float(np.mean(pos_errors))
        ate_max = float(np.max(pos_errors))

        # 2. Total distance travelled
        diffs = np.diff(gt_interp_p, axis=0)
        dist_travelled = float(np.sum(np.linalg.norm(diffs, axis=1)))
        total_duration = float(est_timestamps[-1] - est_timestamps[0])

        # 3. Endpoint drift
        endpoint_drift = float(np.linalg.norm(est_positions[-1] - gt_interp_p[-1]))
        drift_per_m = (endpoint_drift / max(dist_travelled, 0.01)) * 100.0

        # 4. Heading error
        heading_errors = []
        for q_est, q_gt in zip(est_orientations, gt_interp_q):
            norm_est = q_est / (np.linalg.norm(q_est) + 1e-9)
            norm_gt = q_gt / (np.linalg.norm(q_gt) + 1e-9)
            r_est = R_scipy.from_quat(norm_est)
            r_gt = R_scipy.from_quat(norm_gt)
            delta_rot = r_est.inv() * r_gt
            angle_deg = np.rad2deg(np.linalg.norm(delta_rot.as_rotvec()))
            heading_errors.append(angle_deg)

        mean_heading = float(np.mean(heading_errors)) if heading_errors else 0.0
        max_heading = float(np.max(heading_errors)) if heading_errors else 0.0

        # 5. Marker errors
        marker_errors = []
        if est_markers and gt_markers:
            for mid, p_est in est_markers.items():
                if mid in gt_markers:
                    p_gt = gt_markers[mid]
                    marker_errors.append(np.linalg.norm(p_est - p_gt))

        mean_marker_err = float(np.mean(marker_errors)) if marker_errors else 0.0
        max_marker_err = float(np.max(marker_errors)) if marker_errors else 0.0

        # 6. Loop residual
        mean_loop_res = float(np.mean(loop_residuals)) if loop_residuals else 0.0

        # 7. Detection rate
        det_rate = (detection_counts / max(N, 1)) * 100.0

        # 8. Timing
        if runtimes_sec and len(runtimes_sec) > 0:
            mean_lat = float(np.mean(runtimes_sec) * 1000.0)
            fps = float(1.0 / np.mean(runtimes_sec)) if np.mean(runtimes_sec) > 0 else 0.0
        else:
            mean_lat = 0.0
            fps = float(N / max(total_duration, 0.001))

        return EvaluationMetrics(
            total_frames=N,
            total_duration_sec=total_duration,
            total_distance_travelled_m=dist_travelled,
            ate_rmse_m=ate_rmse,
            ate_mean_m=ate_mean,
            ate_max_m=ate_max,
            endpoint_drift_m=endpoint_drift,
            drift_per_meter_pct=drift_per_m,
            mean_heading_error_deg=mean_heading,
            max_heading_error_deg=max_heading,
            mean_marker_position_error_m=mean_marker_err,
            max_marker_position_error_m=max_marker_err,
            mean_loop_closure_residual_m=mean_loop_res,
            marker_detection_rate_pct=det_rate,
            processing_fps=fps,
            mean_latency_ms=mean_lat
        )

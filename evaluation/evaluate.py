"""
Trajectory Evaluation Module.
Supports both nanosecond-stamped metric evaluation (offline sensor runs)
and high-rate timestamp-aligned SE(3) trajectory evaluation with Slerp interpolation.
"""

from __future__ import annotations
import csv
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _read_laptop_positions(path: Path | str, prefix: str = '') -> Tuple[np.ndarray, np.ndarray]:
    with Path(path).open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    required = ['timestamp_ns'] + [prefix + axis + '_m' for axis in 'xyz']
    if not rows or any(key not in rows[0] for key in required):
        raise ValueError(f'{path} needs columns: {", ".join(required)}')
    stamps = np.array([int(row['timestamp_ns']) for row in rows], np.int64)
    positions = np.array([[float(row[prefix + axis + '_m']) for axis in 'xyz'] for row in rows], float)
    if np.any(np.diff(stamps) <= 0) or not np.all(np.isfinite(positions)):
        raise ValueError('Timestamps must increase and positions must be finite')
    return stamps, positions


def evaluate_laptop_format(trajectory_path: Path | str, truth_path: Path | str) -> Dict[str, Any]:
    """Evaluation for offline sensor CSVs with timestamp_ns, x_m, y_m, z_m."""
    stamps, corrected = _read_laptop_positions(trajectory_path)
    has_baseline = True
    try:
        _, baseline = _read_laptop_positions(trajectory_path, 'baseline_')
    except Exception:
        has_baseline = False
        baseline = corrected

    truth_stamps, truth = _read_laptop_positions(truth_path)
    inside = (stamps >= truth_stamps[0]) & (stamps <= truth_stamps[-1])
    if not inside.any():
        raise ValueError('Ground truth does not overlap the recorded frame timestamps')
    target = np.column_stack([np.interp(stamps[inside], truth_stamps, truth[:, axis]) for axis in range(3)])

    def score(estimate: np.ndarray) -> Dict[str, float]:
        error = np.linalg.norm(estimate[inside] - target, axis=1)
        return {
            'mean_position_error_m': float(np.mean(error)),
            'rmse_position_m': float(np.sqrt(np.mean(error ** 2))),
            'median_position_error_m': float(np.median(error)),
            'endpoint_error_m': float(error[-1])
        }

    res = {
        'matched_frames': int(inside.sum()),
        'marker_corrected': score(corrected),
        'method': 'Timestamp interpolation of surveyed ground-truth positions'
    }
    if has_baseline:
        res['visual_gyro_baseline'] = score(baseline)
    return res


def table(path: Path | str) -> np.ndarray:
    """Reads trajectory table with timestamp_s, x, y, z."""
    with Path(path).open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return np.array([[float(r[k]) for k in ('timestamp_s', 'x', 'y', 'z')] for r in rows])


def evaluate_aligned(trajectory: Path | str, truth: Path | str, align: bool = False, max_gap: float = 0.2) -> Dict[str, Any]:
    """Timestamp-aligned trajectory evaluation with optional SE(3) Umeyama alignment."""
    estimate = table(trajectory)
    gt = table(truth)
    if len(gt) < 2 or np.any(np.diff(gt[:, 0]) <= 0):
        raise ValueError('Ground truth must have increasing timestamps')
    mask = (estimate[:, 0] >= gt[0, 0]) & (estimate[:, 0] <= gt[-1, 0])
    estimate = estimate[mask]
    right = np.clip(np.searchsorted(gt[:, 0], estimate[:, 0]), 1, len(gt) - 1)
    mask = (gt[right, 0] - gt[right - 1, 0]) <= max_gap
    estimate = estimate[mask]
    if len(estimate) < 3:
        raise ValueError('Insufficient time overlap / ground truth samples')
    reference = np.column_stack([np.interp(estimate[:, 0], gt[:, 0], gt[:, i]) for i in range(1, 4)])
    points = estimate[:, 1:].copy()
    alignment_rotation = np.eye(3)
    if align:
        a = points - points.mean(0)
        b = reference - reference.mean(0)
        u, _, vt = np.linalg.svd(a.T @ b)
        r = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
        points = a @ r.T + reference.mean(0)
        alignment_rotation = r
    error = np.linalg.norm(points - reference, axis=1)

    rpe = []
    for i, t in enumerate(estimate[:, 0]):
        j = np.searchsorted(estimate[:, 0], t + 1.0)
        if j < len(estimate) and abs(estimate[j, 0] - t - 1.0) < 0.1:
            rpe.append(np.linalg.norm((points[j] - points[i]) - (reference[j] - reference[i])))
    distance = float(np.linalg.norm(np.diff(reference, axis=0), axis=1).sum())
    result = {
        'samples': len(error),
        'alignment': 'rigid_SE3_no_scale' if align else 'none',
        'position_rmse_m': float(np.sqrt(np.mean(error ** 2))),
        'position_median_m': float(np.median(error)),
        'position_p95_m': float(np.percentile(error, 95)),
        'endpoint_error_m': float(error[-1]),
        'relative_displacement_1s_rmse_m': float(np.sqrt(np.mean(np.square(rpe)))) if rpe else None,
        'reference_distance_m': distance,
        'endpoint_error_per_m': float(error[-1] / distance) if distance > 0 else None
    }
    with Path(truth).open(newline='', encoding='utf-8') as f:
        truth_rows = list(csv.DictReader(f))
    with Path(trajectory).open(newline='', encoding='utf-8') as f:
        estimate_rows = list(csv.DictReader(f))
    qkeys = ('qx', 'qy', 'qz', 'qw')
    if all(k in truth_rows[0] and k in estimate_rows[0] for k in qkeys):
        truth_rot = Rotation.from_quat([[float(row[k]) for k in qkeys] for row in truth_rows])
        interpolated = Slerp(gt[:, 0], truth_rot)
        times = np.array([float(row['timestamp_s']) for row in estimate_rows])
        valid = (times >= gt[0, 0]) & (times <= gt[-1, 0])
        if valid.any():
            rotations = Rotation.from_quat(np.array([[float(row[k]) for k in qkeys] for row in estimate_rows])[valid])
            errors = (interpolated(times[valid]).inv() * Rotation.from_matrix(alignment_rotation) * rotations).magnitude()
            result['orientation_rmse_deg'] = float(np.rad2deg(np.sqrt(np.mean(errors ** 2))))
    return result


def evaluate(trajectory: Path | str, truth: Path | str, *args, **kwargs) -> Dict[str, Any]:
    """
    Unified entry point for trajectory evaluation.
    Auto-detects CSV schema (timestamp_ns / x_m vs timestamp_s / x).
    """
    with Path(truth).open(newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
    if 'timestamp_ns' in header or 'x_m' in header:
        return evaluate_laptop_format(trajectory, truth)
    else:
        return evaluate_aligned(trajectory, truth, *args, **kwargs)

"""
Persistent Landmark and Anchor Map Manager for Visual-Inertial SLAM.
Manages estimated 3D ArUco landmark poses, fixed global anchors, loop-closure associations,
and persistent map serialization for relocalization runs.
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from scipy.spatial.transform import Rotation as R_scipy


@dataclass
class ArUcoLandmark:
    """Represents an ArUco fiducial landmark in the 3D world coordinate frame."""
    marker_id: int
    p_WM: np.ndarray              # [X, Y, Z] in world frame (meters)
    q_WM: np.ndarray              # [qx, qy, qz, qw] world orientation quaternion
    is_anchor: bool = False       # True if pre-surveyed / fixed reference anchor
    observation_count: int = 1
    first_observed: float = 0.0
    last_observed: float = 0.0
    covariance_pos: np.ndarray = field(default_factory=lambda: np.eye(3) * 0.04)

    @property
    def R_WM(self) -> np.ndarray:
        return R_scipy.from_quat(self.q_WM).as_matrix()

    @property
    def T_WM(self) -> np.ndarray:
        """4x4 homogeneous transformation matrix in world frame."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R_WM
        T[:3, 3] = self.p_WM
        return T

    def to_dict(self) -> dict:
        return {
            "marker_id": int(self.marker_id),
            "p_WM": self.p_WM.tolist(),
            "q_WM": self.q_WM.tolist(),
            "is_anchor": bool(self.is_anchor),
            "observation_count": int(self.observation_count),
            "first_observed": float(self.first_observed),
            "last_observed": float(self.last_observed),
            "covariance_pos": self.covariance_pos.tolist()
        }

    @classmethod
    def from_dict(cls, data: dict) -> ArUcoLandmark:
        return cls(
            marker_id=int(data["marker_id"]),
            p_WM=np.array(data["p_WM"], dtype=np.float64),
            q_WM=np.array(data["q_WM"], dtype=np.float64),
            is_anchor=bool(data.get("is_anchor", False)),
            observation_count=int(data.get("observation_count", 1)),
            first_observed=float(data.get("first_observed", 0.0)),
            last_observed=float(data.get("last_observed", 0.0)),
            covariance_pos=np.array(data.get("covariance_pos", np.eye(3) * 0.04), dtype=np.float64)
        )


class MapManager:
    """Maintains the persistent 3D landmark map and handles anchor constraints."""

    def __init__(self):
        self.landmarks: Dict[int, ArUcoLandmark] = {}

    def set_anchor(
        self,
        marker_id: int,
        p_WM: np.ndarray,
        q_WM: Optional[np.ndarray] = None
    ) -> ArUcoLandmark:
        """Configures a pre-surveyed anchor marker with fixed, highly confident pose."""
        if q_WM is None:
            q_WM = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        
        landmark = ArUcoLandmark(
            marker_id=marker_id,
            p_WM=np.asarray(p_WM, dtype=np.float64),
            q_WM=np.asarray(q_WM, dtype=np.float64),
            is_anchor=True,
            observation_count=100,
            first_observed=0.0,
            last_observed=0.0,
            covariance_pos=np.eye(3) * 1e-6
        )
        self.landmarks[marker_id] = landmark
        return landmark

    def update_or_initialize(
        self,
        marker_id: int,
        p_WM_measured: np.ndarray,
        q_WM_measured: np.ndarray,
        meas_cov: np.ndarray,
        timestamp: float
    ) -> Tuple[ArUcoLandmark, bool]:
        """
        Updates an existing landmark with recursive Bayesian estimation or initializes a new landmark.
        Returns (landmark, is_new).
        """
        if marker_id in self.landmarks:
            lm = self.landmarks[marker_id]
            if lm.is_anchor:
                # Anchors have fixed ground truth positions
                lm.last_observed = timestamp
                lm.observation_count += 1
                return lm, False

            # Recursive Information / Kalman update for landmark position
            # K = P * (P + R)^-1
            P = lm.covariance_pos
            R = meas_cov
            K_gain = P @ np.linalg.inv(P + R)

            residual = p_WM_measured - lm.p_WM
            lm.p_WM = lm.p_WM + K_gain @ residual
            lm.covariance_pos = (np.eye(3) - K_gain) @ P
            
            # SLERP orientation smoothing
            r_old = R_scipy.from_quat(lm.q_WM)
            r_new = R_scipy.from_quat(q_WM_measured)
            # Weighted rotation step
            weight = 1.0 / min(lm.observation_count + 1, 20)
            diff_rot = (r_old.inv() * r_new).as_rotvec()
            smoothed_rot = r_old * R_scipy.from_rotvec(diff_rot * weight)
            lm.q_WM = smoothed_rot.as_quat()

            lm.observation_count += 1
            lm.last_observed = timestamp
            return lm, False
        else:
            # Initialize newly discovered landmark
            lm = ArUcoLandmark(
                marker_id=marker_id,
                p_WM=p_WM_measured.copy(),
                q_WM=q_WM_measured.copy(),
                is_anchor=False,
                observation_count=1,
                first_observed=timestamp,
                last_observed=timestamp,
                covariance_pos=meas_cov.copy()
            )
            self.landmarks[marker_id] = lm
            return lm, True

    def to_dict(self) -> dict:
        """Returns JSON-serializable dictionary of all mapped landmarks."""
        return {
            str(mid): lm.to_dict() for mid, lm in self.landmarks.items()
        }

    def save_map(self, filepath: str | Path) -> None:
        """Saves current landmark map to JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            str(mid): lm.to_dict() for mid, lm in self.landmarks.items()
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def load_map(self, filepath: str | Path) -> None:
        """Loads a persistent landmark map from JSON file."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Map file not found: {filepath}")
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.landmarks = {
            int(mid): ArUcoLandmark.from_dict(lm_data) for mid, lm_data in payload.items()
        }

    def clear(self) -> None:
        """Clears all landmarks."""
        self.landmarks.clear()

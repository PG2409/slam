"""
Camera and IMU Calibration Module for Visual-Inertial SLAM.
Handles intrinsics, lens distortion, camera-to-IMU rigid transformation, and projection models.
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple, Optional
import numpy as np
import cv2


@dataclass
class CameraCalibration:
    """Camera intrinsic and distortion parameters."""
    width: int = 1280
    height: int = 720
    fx: float = 800.0
    fy: float = 800.0
    cx: float = 640.0
    cy: float = 360.0
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    @property
    def K(self) -> np.ndarray:
        """3x3 Intrinsic camera matrix."""
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

    @property
    def D(self) -> np.ndarray:
        """5x1 Distortion coefficients [k1, k2, p1, p2, k3]."""
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3], dtype=np.float64)

    def project_point(self, pt_c: np.ndarray) -> Optional[Tuple[float, float]]:
        """Projects a 3D point in camera frame [X, Y, Z] to 2D pixel coordinates (u, v)."""
        if pt_c[2] <= 0.01:
            return None
        x_norm = pt_c[0] / pt_c[2]
        y_norm = pt_c[1] / pt_c[2]
        
        # Radial & tangential distortion
        r2 = x_norm**2 + y_norm**2
        radial = 1.0 + self.k1 * r2 + self.k2 * (r2**2) + self.k3 * (r2**3)
        x_dist = x_norm * radial + 2 * self.p1 * x_norm * y_norm + self.p2 * (r2 + 2 * x_norm**2)
        y_dist = y_norm * radial + self.p1 * (r2 + 2 * y_norm**2) + 2 * self.p2 * x_norm * y_norm

        u = self.fx * x_dist + self.cx
        v = self.fy * y_dist + self.cy

        if 0 <= u < self.width and 0 <= v < self.height:
            return float(u), float(v)
        return None

    def undistort_points(self, points_2d: np.ndarray) -> np.ndarray:
        """Undistorts 2D pixel points to normalized coordinates."""
        pts = points_2d.reshape(-1, 1, 2).astype(np.float32)
        undist = cv2.undistortPoints(pts, self.K, self.D)
        return undist.reshape(-1, 2)

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "k1": self.k1,
            "k2": self.k2,
            "p1": self.p1,
            "p2": self.p2,
            "k3": self.k3,
        }

    @classmethod
    def from_dict(cls, data: dict) -> CameraCalibration:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class SystemCalibration:
    """Complete sensor calibration: camera intrinsics and camera-IMU extrinsics."""
    camera: CameraCalibration = field(default_factory=CameraCalibration)
    
    # Camera to IMU rotation R_IC (maps vectors from camera frame to IMU body frame)
    # Camera frame: +Z forward, +X right, +Y down -> Body frame: +X forward, +Y left, +Z up
    R_IC: np.ndarray = field(default_factory=lambda: np.array([
        [ 0.0,  0.0,  1.0],
        [-1.0,  0.0,  0.0],
        [ 0.0, -1.0,  0.0]
    ], dtype=np.float64))
    
    # Camera to IMU translation p_IC in meters (lever arm)
    p_IC: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    
    # Time latency between IMU and Camera (t_imu = t_cam + time_offset)
    time_offset: float = 0.0

    @property
    def K(self) -> np.ndarray:
        """Convenience property for camera intrinsic matrix."""
        return self.camera.K

    @property
    def D(self) -> np.ndarray:
        """Convenience property for camera distortion coefficients."""
        return self.camera.D

    @property
    def R_CI(self) -> np.ndarray:
        """IMU to Camera rotation."""
        return self.R_IC.T

    @property
    def p_CI(self) -> np.ndarray:
        """IMU to Camera translation."""
        return -self.R_IC.T @ self.p_IC

    def save(self, filepath: str | Path) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "camera": self.camera.to_dict(),
            "R_IC": self.R_IC.tolist(),
            "p_IC": self.p_IC.tolist(),
            "time_offset": self.time_offset
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, filepath: str | Path) -> SystemCalibration:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        cam = CameraCalibration.from_dict(data["camera"])
        R_IC = np.array(data["R_IC"], dtype=np.float64)
        p_IC = np.array(data["p_IC"], dtype=np.float64)
        offset = float(data.get("time_offset", 0.0))
        return cls(camera=cam, R_IC=R_IC, p_IC=p_IC, time_offset=offset)

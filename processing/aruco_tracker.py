"""
ArUco Marker Detection and Pose Estimation Module.
Handles ArUco identification, subpixel corner refinement, and 6-DoF pose estimation (rvec, tvec).
Compliant with OpenCV 4.10+ and 4.13 API structures.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import numpy as np
import cv2

from core.calibration import CameraCalibration


@dataclass
class MarkerObservation:
    """Represents a single observation of an ArUco marker in a camera frame."""
    marker_id: int
    corners_2d: np.ndarray        # (4, 2) pixel coordinates [TL, TR, BR, BL]
    rvec: np.ndarray              # (3, 1) Rodrigues rotation vector (camera to marker)
    tvec: np.ndarray              # (3, 1) Translation vector (camera to marker in meters)
    reprojection_error: float     # Average pixel reprojection error
    marker_size: float            # Physical side length in meters
    timestamp: float              # Observation timestamp

    @property
    def R_CM(self) -> np.ndarray:
        """3x3 Rotation matrix from Marker frame to Camera frame."""
        R, _ = cv2.Rodrigues(self.rvec)
        return R

    @property
    def T_CM(self) -> np.ndarray:
        """4x4 Homogeneous transform: ^C T_M (maps marker-frame points to camera frame)."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R_CM
        T[:3, 3] = self.tvec.flatten()
        return T

    @property
    def center_c(self) -> np.ndarray:
        """3D marker center in camera frame [X, Y, Z]."""
        return self.tvec.flatten()

    @property
    def distance(self) -> float:
        """Distance from camera optical center to marker in meters."""
        return float(np.linalg.norm(self.tvec))


class ArUcoTracker:
    """Robust ArUco fiducial tracker for visual-inertial SLAM."""

    def __init__(
        self,
        calib: CameraCalibration,
        default_marker_size: float = 0.15,
        dictionary_name: str = "DICT_4X4_50",
        custom_marker_sizes: Optional[Dict[int, float]] = None
    ):
        self.calib = calib
        self.default_marker_size = default_marker_size
        self.custom_marker_sizes = custom_marker_sizes or {}

        # Resolve OpenCV ArUco dictionary
        dict_attr = getattr(cv2.aruco, dictionary_name, cv2.aruco.DICT_4X4_50)
        self.dictionary = cv2.aruco.getPredefinedDictionary(dict_attr)
        self.detector_params = cv2.aruco.DetectorParameters()
        
        # Robust parameters for indoor localization
        self.detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector_params.cornerRefinementWinSize = 5
        self.detector_params.cornerRefinementMaxIterations = 30
        self.detector_params.cornerRefinementMinAccuracy = 0.05
        
        # Instantiate modern ArucoDetector if available
        if hasattr(cv2.aruco, "ArucoDetector"):
            self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.detector_params)
        else:
            self.detector = None

    def detect_markers(
        self,
        frame: np.ndarray,
        timestamp: float = 0.0
    ) -> List[MarkerObservation]:
        """
        Detects all ArUco markers in the image and solves for their 6-DoF poses.
        Returns a list of MarkerObservation objects.
        """
        if frame is None or frame.size == 0:
            return []

        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        # Detect markers
        if self.detector is not None:
            corners, ids, rejected = self.detector.detectMarkers(gray)
        else:
            corners, ids, rejected = cv2.aruco.detectMarkers(
                gray, self.dictionary, parameters=self.detector_params
            )

        observations: List[MarkerObservation] = []
        if ids is None or len(ids) == 0:
            return observations

        for i, mid in enumerate(ids.flatten()):
            c_2d = corners[i].reshape(4, 2)
            marker_size = self.custom_marker_sizes.get(int(mid), self.default_marker_size)
            
            # Solve PnP for marker pose
            rvec, tvec, rep_err = self._solve_marker_pnp(c_2d, marker_size)
            if rvec is not None and tvec is not None:
                # Sanity check: marker must be in front of the camera
                if tvec[2, 0] > 0.05:
                    obs = MarkerObservation(
                        marker_id=int(mid),
                        corners_2d=c_2d,
                        rvec=rvec,
                        tvec=tvec,
                        reprojection_error=rep_err,
                        marker_size=marker_size,
                        timestamp=timestamp
                    )
                    observations.append(obs)

        return observations

    def _solve_marker_pnp(
        self,
        corners_2d: np.ndarray,
        marker_size: float
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """
        Solves Perspective-n-Point for planar marker corners with known 3D object geometry.
        Marker coordinate system: center is (0,0,0), corners are on XY plane, Z points outwards.
        """
        s = marker_size / 2.0
        obj_pts = np.array([
            [-s,  s, 0.0],
            [ s,  s, 0.0],
            [ s, -s, 0.0],
            [-s, -s, 0.0]
        ], dtype=np.float64)

        success, rvec, tvec = cv2.solvePnP(
            obj_pts,
            corners_2d.astype(np.float64),
            self.calib.K,
            self.calib.D,
            flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        
        if not success:
            # Fallback to standard iterative PnP
            success, rvec, tvec = cv2.solvePnP(
                obj_pts,
                corners_2d.astype(np.float64),
                self.calib.K,
                self.calib.D,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

        if not success:
            return None, None, float("inf")

        # Compute reprojection error
        proj_pts, _ = cv2.projectPoints(obj_pts, rvec, tvec, self.calib.K, self.calib.D)
        proj_pts = proj_pts.reshape(-1, 2)
        err = float(np.mean(np.linalg.norm(proj_pts - corners_2d, axis=1)))
        
        return rvec, tvec, err

    def draw_detections(
        self,
        frame: np.ndarray,
        observations: List[MarkerObservation],
        draw_axes: bool = True
    ) -> np.ndarray:
        """Annotates frame with detected ArUco bounding boxes, IDs, and 3D coordinate axes."""
        annotated = frame.copy()
        for obs in observations:
            c = obs.corners_2d.astype(np.int32)
            cv2.polylines(annotated, [c], isClosed=True, color=(0, 255, 0), thickness=2)
            
            # Corner markers
            cv2.circle(annotated, tuple(c[0]), 4, (0, 0, 255), -1)  # Top-left is red
            
            # Text ID and distance
            label = f"ID: {obs.marker_id} ({obs.distance:.2f}m)"
            cv2.putText(
                annotated,
                label,
                (c[0, 0], max(15, c[0, 1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            if draw_axes:
                cv2.drawFrameAxes(
                    annotated,
                    self.calib.K,
                    self.calib.D,
                    obs.rvec,
                    obs.tvec,
                    obs.marker_size * 0.75,
                    thickness=2
                )

        return annotated

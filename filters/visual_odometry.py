"""
Monocular Visual Odometry Module.
Tracks natural scene features (Lucas-Kanade optical flow) and computes relative camera motion
via Essential Matrix decomposition with RANSAC.
Enables continuous trajectory estimation during marker loss segments.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import cv2

from core.calibration import CameraCalibration


@dataclass
class VOResult:
    """Relative motion between two consecutive frames."""
    R_rel: np.ndarray             # 3x3 rotation from frame k-1 to frame k
    t_rel: np.ndarray             # 3x1 normalized translation direction
    inliers_count: int            # Number of feature inliers supporting the motion
    parallax_pixels: float        # Median pixel motion magnitude
    is_valid: bool                # Whether motion estimation succeeded


class VisualOdometry:
    """
    Feature-based visual odometry with subpixel Lucas-Kanade tracking
    and Essential Matrix relative pose recovery.
    """

    def __init__(
        self,
        calib: CameraCalibration,
        max_features: int = 250,
        min_features: int = 80,
        quality_level: float = 0.01,
        min_distance: float = 12.0
    ):
        self.calib = calib
        self.max_features = max_features
        self.min_features = min_features
        self.quality_level = quality_level
        self.min_distance = min_distance

        self.prev_gray: Optional[np.ndarray] = None
        self.prev_pts: Optional[np.ndarray] = None

        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )

    def reset(self) -> None:
        """Resets tracking state."""
        self.prev_gray = None
        self.prev_pts = None

    def _detect_features(self, gray: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Detects strong corner features."""
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_features,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=mask,
            blockSize=3
        )
        if pts is None:
            return np.empty((0, 1, 2), dtype=np.float32)
        return pts

    def track(
        self,
        frame: np.ndarray,
        marker_mask: Optional[np.ndarray] = None
    ) -> VOResult:
        """
        Processes a new camera frame, tracking features and estimating relative motion.
        marker_mask can be provided to exclude ArUco marker regions from background feature tracking.
        """
        if len(frame.shape) == 3:
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = frame

        # First frame initialization
        if self.prev_gray is None or self.prev_pts is None or len(self.prev_pts) < self.min_features:
            pts = self._detect_features(curr_gray, mask=marker_mask)
            self.prev_gray = curr_gray
            self.prev_pts = pts
            return VOResult(
                R_rel=np.eye(3),
                t_rel=np.zeros((3, 1)),
                inliers_count=len(pts),
                parallax_pixels=0.0,
                is_valid=False
            )

        # Track features with Lucas-Kanade optical flow
        curr_pts, status, err = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, curr_gray, self.prev_pts, None, **self.lk_params
        )

        if curr_pts is None or status is None:
            self.prev_gray = curr_gray
            self.prev_pts = self._detect_features(curr_gray, mask=marker_mask)
            return VOResult(
                R_rel=np.eye(3),
                t_rel=np.zeros((3, 1)),
                inliers_count=0,
                parallax_pixels=0.0,
                is_valid=False
            )

        good_prev = self.prev_pts[status.flatten() == 1]
        good_curr = curr_pts[status.flatten() == 1]

        # Calculate median parallax
        displacements = np.linalg.norm(good_curr - good_prev, axis=1)
        median_disp = float(np.median(displacements)) if len(displacements) > 0 else 0.0

        if len(good_prev) < 8:
            # Insufficient features: redetect
            self.prev_gray = curr_gray
            self.prev_pts = self._detect_features(curr_gray, mask=marker_mask)
            return VOResult(
                R_rel=np.eye(3),
                t_rel=np.zeros((3, 1)),
                inliers_count=len(good_prev),
                parallax_pixels=median_disp,
                is_valid=False
            )

        # Estimate Essential Matrix with RANSAC
        try:
            E, mask = cv2.findEssentialMat(
                good_curr,
                good_prev,
                self.calib.K,
                method=cv2.RANSAC,
                prob=0.999,
                threshold=1.5
            )
        except cv2.error:
            E, mask = None, None

        if E is None or mask is None:
            self.prev_gray = curr_gray
            self.prev_pts = self._detect_features(curr_gray, mask=marker_mask)
            return VOResult(
                R_rel=np.eye(3),
                t_rel=np.zeros((3, 1)),
                inliers_count=0,
                parallax_pixels=median_disp,
                is_valid=False
            )

        inliers = mask.flatten() == 1
        num_inliers = int(np.sum(inliers))

        if num_inliers < 8:
            self.prev_gray = curr_gray
            self.prev_pts = self._detect_features(curr_gray, mask=marker_mask)
            return VOResult(
                R_rel=np.eye(3),
                t_rel=np.zeros((3, 1)),
                inliers_count=num_inliers,
                parallax_pixels=median_disp,
                is_valid=False
            )

        # Recover relative pose
        try:
            _, R_rel, t_rel, pose_mask = cv2.recoverPose(
                E,
                good_curr[inliers],
                good_prev[inliers],
                self.calib.K
            )
        except cv2.error:
            R_rel = np.eye(3)
            t_rel = np.zeros((3, 1))

        # Check if feature replenishment is needed
        tracked_curr = good_curr[inliers]
        if len(tracked_curr) < self.min_features:
            # Create a mask around existing points to prevent clustering
            occ_mask = np.ones_like(curr_gray, dtype=np.uint8) * 255
            for pt in tracked_curr:
                p_flat = np.asarray(pt).ravel()
                cv2.circle(occ_mask, (int(p_flat[0]), int(p_flat[1])), int(self.min_distance), 0, -1)
            if marker_mask is not None:
                occ_mask = cv2.bitwise_and(occ_mask, marker_mask)
            
            new_pts = self._detect_features(curr_gray, mask=occ_mask)
            if len(new_pts) > 0:
                tracked_curr = np.vstack([tracked_curr.reshape(-1, 2), new_pts.reshape(-1, 2)])

        self.prev_gray = curr_gray
        self.prev_pts = tracked_curr.reshape(-1, 1, 2).astype(np.float32)

        return VOResult(
            R_rel=R_rel,
            t_rel=t_rel,
            inliers_count=num_inliers,
            parallax_pixels=median_disp,
            is_valid=True
        )

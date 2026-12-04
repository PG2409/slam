"""
Scenario & Dataset Generator for Visual-Inertial ArUco SLAM.
Synthesizes camera images with perspective-warped ArUco markers, natural scene texture,
and synchronized 100Hz IMU measurements for the 5 mandated experiments from Section 8 of the handout:
1. Simple path (rectangular loop)
2. Marker-loss path (extended segment with zero visible markers)
3. Closed-loop path (return to start with loop closure on Marker 0)
4. Repeat run (relocalization with prior map)
5. Difficult condition (high IMU noise, low light, rapid motion)
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R_scipy

from core.calibration import CameraCalibration, SystemCalibration
from core.inertial_propagator import IMUMeasurement


@dataclass
class MarkerGroundTruth:
    """Ground truth definition of a fixed room marker."""
    marker_id: int
    position: np.ndarray      # [X, Y, Z] in room frame (meters)
    normal: np.ndarray        # Unit normal vector facing away from wall
    size: float = 0.25        # 25 cm physical side length


@dataclass
class SyntheticRoom:
    """Configures an indoor room with 8 fixed ArUco markers."""
    length: float = 6.0
    width: float = 6.0
    height: float = 2.8
    markers: Dict[int, MarkerGroundTruth] = field(default_factory=dict)

    @classmethod
    def create_standard_room(cls) -> SyntheticRoom:
        room = cls()
        # 8 markers distributed along walls and fixed objects (Section 8 requirement)
        room.markers = {
            0: MarkerGroundTruth(0, np.array([2.0, 5.95, 1.4]), np.array([0.0, -1.0, 0.0])), # North Wall Left
            1: MarkerGroundTruth(1, np.array([4.0, 5.95, 1.4]), np.array([0.0, -1.0, 0.0])), # North Wall Right
            2: MarkerGroundTruth(2, np.array([5.95, 4.0, 1.4]), np.array([-1.0, 0.0, 0.0])), # East Wall Top
            3: MarkerGroundTruth(3, np.array([5.95, 2.0, 1.4]), np.array([-1.0, 0.0, 0.0])), # East Wall Bottom
            4: MarkerGroundTruth(4, np.array([4.0, 0.05, 1.4]), np.array([0.0, 1.0, 0.0])),  # South Wall Right
            5: MarkerGroundTruth(5, np.array([2.0, 0.05, 1.4]), np.array([0.0, 1.0, 0.0])),  # South Wall Left
            6: MarkerGroundTruth(6, np.array([0.05, 2.0, 1.4]), np.array([1.0, 0.0, 0.0])),  # West Wall Bottom
            7: MarkerGroundTruth(7, np.array([0.05, 4.0, 1.4]), np.array([1.0, 0.0, 0.0])),  # West Wall Top
        }
        return room


class DatasetGenerator:
    """Generates synthetic video frames, 100Hz IMU samples, and ground truth."""

    def __init__(self, calib: SystemCalibration, room: Optional[SyntheticRoom] = None):
        self.calib = calib
        self.room = room or SyntheticRoom.create_standard_room()
        self.dict_aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.marker_imgs = self._cache_marker_images()

        # Body to Camera optical frame transform:
        # Body frame: +X forward, +Y left, +Z up
        # Camera optical frame: +Z forward, +X right, +Y down
        self.R_body_to_cam = np.array([
            [0.0, -1.0,  0.0],
            [0.0,  0.0, -1.0],
            [1.0,  0.0,  0.0]
        ], dtype=np.float64)

    def _cache_marker_images(self) -> Dict[int, np.ndarray]:
        cache = {}
        for mid in self.room.markers.keys():
            img = cv2.aruco.generateImageMarker(self.dict_aruco, mid, 200)
            # Add required white border (quiet zone) for OpenCV contour segmentation
            bordered = cv2.copyMakeBorder(img, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
            cache[mid] = bordered
        return cache

    def generate_scenario(
        self,
        scenario_name: str = "closed_loop",
        duration_sec: float = 12.0,
        fps: float = 30.0,
        imu_rate_hz: float = 100.0
    ) -> Tuple[List[dict], List[IMUMeasurement], Dict[str, np.ndarray]]:
        """
        Synthesizes a full experiment scenario.
        Returns:
            frames_data: list of dicts with 'timestamp', 'frame', 'gt_pos', 'gt_quat'
            imu_stream: list of IMUMeasurement (100 Hz)
            gt_info: dict with arrays of ground truth
        """
        total_frames = int(duration_sec * fps)
        time_stamps = np.linspace(0.0, duration_sec, total_frames)

        # 1. Synthesize 3D ground truth trajectory
        gt_pos, gt_quat, gt_vel = self._create_trajectory(scenario_name, time_stamps)

        # 2. Synthesize high-rate IMU data (100 Hz)
        is_difficult = (scenario_name == "difficult_condition")
        imu_stream = self._create_imu_stream(time_stamps, gt_pos, gt_quat, imu_rate_hz, is_difficult)

        # 3. Render camera frames with markers & scene features
        frames_data = []
        for i, t in enumerate(time_stamps):
            frame = self._render_camera_frame(
                gt_pos[i], gt_quat[i],
                scenario_name=scenario_name,
                frame_idx=i,
                total_frames=total_frames
            )
            frames_data.append({
                "frame_idx": i,
                "timestamp": float(t),
                "frame": frame,
                "gt_pos": gt_pos[i].copy(),
                "gt_quat": gt_quat[i].copy(),
                "gt_vel": gt_vel[i].copy()
            })

        gt_info = {
            "timestamps": time_stamps,
            "positions": gt_pos,
            "orientations": gt_quat,
            "velocities": gt_vel,
            "marker_gt": {mid: m.position for mid, m in self.room.markers.items()}
        }

        return frames_data, imu_stream, gt_info

    def _create_trajectory(
        self,
        scenario: str,
        t: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Creates parametric 3D ground truth paths."""
        N = len(t)
        pos = np.zeros((N, 3))
        quat = np.zeros((N, 4))
        vel = np.zeros((N, 3))

        T = t[-1]
        progress = t / T  # 0.0 to 1.0

        if scenario == "simple_path":
            # Rectangular walk around the room: (1.5, 1.5) -> (4.5, 1.5) -> (4.5, 4.5) -> (1.5, 4.5)
            for i, p in enumerate(progress):
                if p < 0.25:
                    s = p / 0.25
                    pos[i] = [1.5 + 3.0 * s, 1.5, 1.2 + 0.04 * np.sin(s * 4 * np.pi)]
                    yaw = 0.0
                elif p < 0.50:
                    s = (p - 0.25) / 0.25
                    pos[i] = [4.5, 1.5 + 3.0 * s, 1.2 + 0.04 * np.sin(s * 4 * np.pi)]
                    yaw = np.pi / 2
                elif p < 0.75:
                    s = (p - 0.50) / 0.25
                    pos[i] = [4.5 - 3.0 * s, 4.5, 1.2 + 0.04 * np.sin(s * 4 * np.pi)]
                    yaw = np.pi
                else:
                    s = (p - 0.75) / 0.25
                    pos[i] = [1.5, 4.5 - 3.0 * s, 1.2 + 0.04 * np.sin(s * 4 * np.pi)]
                    yaw = -np.pi / 2
                
                r = R_scipy.from_euler("zyx", [yaw, 0.02, 0.0])
                quat[i] = r.as_quat()

        elif scenario == "marker_loss_path":
            # Walks forward looking at walls, turns 90 degrees to face blank corner (no markers visible for 35%-70%), then turns back
            for i, p in enumerate(progress):
                pos[i] = [2.0 + 2.0 * p, 2.0 + 1.5 * np.sin(p * np.pi), 1.2]
                if 0.35 <= p <= 0.70:
                    yaw = -np.pi / 4  # Looks towards empty corner
                    pitch = -0.45      # Tilts down towards empty floor
                else:
                    yaw = np.pi / 2    # Looks North towards markers 0 & 1
                    pitch = 0.0
                r = R_scipy.from_euler("zyx", [yaw, pitch, 0.0])
                quat[i] = r.as_quat()

        elif scenario == "closed_loop":
            # Smooth loop returning exactly to starting point (1.8, 1.8, 1.2)
            cx, cy = 3.0, 3.0
            rx, ry = 1.6, 1.6
            for i, p in enumerate(progress):
                angle = 2 * np.pi * p
                pos[i] = [cx - rx * np.cos(angle), cy + ry * np.sin(angle), 1.2 + 0.05 * np.sin(2 * angle)]
                # Look towards travel direction + slight outward gaze to view markers
                yaw = angle + np.pi / 2 + 0.3 * np.sin(angle)
                r = R_scipy.from_euler("zyx", [yaw, 0.02, 0.0])
                quat[i] = r.as_quat()

        elif scenario == "repeat_run":
            # Secondary run through same room
            cx, cy = 3.0, 3.0
            rx, ry = 1.3, 1.7
            for i, p in enumerate(progress):
                angle = 2 * np.pi * p
                pos[i] = [cx + rx * np.sin(angle), cy - ry * np.cos(angle), 1.25]
                yaw = angle + 0.15
                r = R_scipy.from_euler("zyx", [yaw, 0.0, 0.0])
                quat[i] = r.as_quat()

        else: # difficult_condition
            # Rapid aggressive turns, jerky movement
            for i, p in enumerate(progress):
                pos[i] = [
                    2.8 + 1.6 * np.sin(2.5 * np.pi * p),
                    2.8 + 1.6 * np.cos(2.5 * np.pi * p),
                    1.2 + 0.15 * np.sin(6 * np.pi * p)
                ]
                yaw = 2.5 * np.pi * p + 0.25 * np.sin(10 * p)
                pitch = 0.15 * np.cos(8 * p)
                roll = 0.1 * np.sin(7 * p)
                r = R_scipy.from_euler("zyx", [yaw, pitch, roll])
                quat[i] = r.as_quat()

        # Compute velocity by finite differences
        vel[:-1] = (pos[1:] - pos[:-1]) / (t[1] - t[0])
        vel[-1] = vel[-2]

        return pos, quat, vel

    def _create_imu_stream(
        self,
        t_cam: np.ndarray,
        gt_pos: np.ndarray,
        gt_quat: np.ndarray,
        imu_rate: float,
        is_difficult: bool
    ) -> List[IMUMeasurement]:
        """Synthesizes high-rate IMU samples with gravity, realistic biases, and Gaussian noise."""
        duration = t_cam[-1]
        dt_imu = 1.0 / imu_rate
        t_imu = np.arange(0.0, duration, dt_imu)

        # Spline/Linear interpolate position and orientation
        pos_imu = np.zeros((len(t_imu), 3))
        for i in range(3):
            pos_imu[:, i] = np.interp(t_imu, t_cam, gt_pos[:, i])

        # Smooth position and numerical acceleration with Gaussian kernel to match real human walking
        from scipy.ndimage import gaussian_filter1d
        pos_smoothed = gaussian_filter1d(pos_imu, sigma=5, axis=0)
        
        acc_world = np.zeros_like(pos_smoothed)
        acc_world[1:-1] = (pos_smoothed[2:] - 2 * pos_smoothed[1:-1] + pos_smoothed[:-2]) / (dt_imu**2)
        acc_world = gaussian_filter1d(acc_world, sigma=3, axis=0)

        # Gravity
        g_world = np.array([0.0, 0.0, -9.81])

        # Noise parameters
        noise_factor = 2.5 if is_difficult else 1.0
        acc_noise = 0.05 * noise_factor
        gyro_noise = 0.003 * noise_factor
        acc_bias = np.array([0.015, -0.012, 0.02])
        gyro_bias = np.array([0.0008, -0.0015, 0.0012])

        imu_samples = []
        for i, t in enumerate(t_imu):
            q_interp = np.zeros(4)
            for j in range(4):
                q_interp[j] = np.interp(t, t_cam, gt_quat[:, j])
            q_interp /= (np.linalg.norm(q_interp) + 1e-9)
            R_wb = R_scipy.from_quat(q_interp).as_matrix()

            if i < len(t_imu) - 1:
                q_next = np.zeros(4)
                for j in range(4):
                    q_next[j] = np.interp(t + dt_imu, t_cam, gt_quat[:, j])
                q_next /= (np.linalg.norm(q_next) + 1e-9)
                R_next = R_scipy.from_quat(q_next).as_matrix()
                omega_body = (R_scipy.from_matrix(R_wb.T @ R_next)).as_rotvec() / dt_imu
            else:
                omega_body = np.zeros(3)

            f_b = R_wb.T @ (acc_world[i] - g_world) + acc_bias + np.random.randn(3) * acc_noise
            w_b = omega_body + gyro_bias + np.random.randn(3) * gyro_noise

            imu_samples.append(IMUMeasurement(timestamp=float(t), accel=f_b, gyro=w_b))

        return imu_samples

    def _render_camera_frame(
        self,
        p_wb: np.ndarray,
        q_wb: np.ndarray,
        scenario_name: str,
        frame_idx: int,
        total_frames: int
    ) -> np.ndarray:
        """
        Renders an RGB camera image containing perspective-warped ArUco markers
        and realistic room features for visual odometry.
        """
        w, h = self.calib.camera.width, self.calib.camera.height
        frame = np.ones((h, w, 3), dtype=np.uint8) * 230

        # Background visual features
        for gx in range(0, w, 80):
            cv2.line(frame, (gx, 0), (gx, h), (210, 210, 210), 1)
        for gy in range(0, h, 80):
            cv2.line(frame, (0, gy), (w, gy), (210, 210, 210), 1)

        np.random.seed(42)
        for _ in range(50):
            fx = int(np.random.randint(50, w - 50))
            fy = int(np.random.randint(50, h - 50))
            cv2.circle(frame, (fx, fy), 2, (180, 180, 180), -1)

        # Check marker-loss path condition
        in_marker_loss = (scenario_name == "marker_loss_path" and 0.35 <= (frame_idx / total_frames) <= 0.70)
        
        if not in_marker_loss:
            R_wb = R_scipy.from_quat(q_wb).as_matrix()
            # R_wc maps vectors in camera frame to world frame: R_wc = R_wb * R_body_to_cam^T
            R_wc = R_wb @ self.R_body_to_cam.T
            R_cw = R_wc.T
            p_wc = p_wb
            p_cw = -R_cw @ p_wc

            for mid, marker_gt in self.room.markers.items():
                p_c = R_cw @ marker_gt.position + p_cw
                if p_c[2] <= 0.3 or p_c[2] >= 5.5:  # Beyond range or behind lens
                    continue

                # Check viewing angle
                marker_normal_cam = R_cw @ marker_gt.normal
                view_dir = p_c / np.linalg.norm(p_c)
                if np.dot(marker_normal_cam, view_dir) >= -0.1:
                    continue  # Marker faces away from camera

                # Compute 3D corners in world frame
                # Physical marker square is 0.25m, but image includes 30px border on 200px marker
                # total physical bordered patch = 0.25 * (260 / 200) = 0.325m
                s_tot = (marker_gt.size * 260.0 / 200.0) / 2.0
                
                # Up vector in world is Z (0, 0, 1)
                up = np.array([0.0, 0.0, 1.0])
                right = np.cross(up, marker_gt.normal)
                if np.linalg.norm(right) < 1e-4:
                    up = np.array([0.0, 1.0, 0.0])
                    right = np.cross(up, marker_gt.normal)
                right /= np.linalg.norm(right)
                up = np.cross(marker_gt.normal, right)
                up /= np.linalg.norm(up)

                c_w = [
                    marker_gt.position - s_tot * right + s_tot * up,  # TL
                    marker_gt.position + s_tot * right + s_tot * up,  # TR
                    marker_gt.position + s_tot * right - s_tot * up,  # BR
                    marker_gt.position - s_tot * right - s_tot * up,  # BL
                ]

                # Project corners to image plane
                c_2d = []
                valid = True
                for pt in c_w:
                    pt_c = R_cw @ pt + p_cw
                    pix = self.calib.camera.project_point(pt_c)
                    if pix is None:
                        valid = False
                        break
                    c_2d.append(pix)

                if valid:
                    c_2d_arr = np.array(c_2d, dtype=np.float32)
                    bordered_img = self.marker_imgs[mid]
                    bh, bw = bordered_img.shape
                    src_pts = np.array([[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]], dtype=np.float32)
                    H, _ = cv2.findHomography(src_pts, c_2d_arr)
                    if H is not None:
                        marker_rgb = cv2.cvtColor(bordered_img, cv2.COLOR_GRAY2BGR)
                        warped = cv2.warpPerspective(marker_rgb, H, (w, h))
                        mask = cv2.warpPerspective(np.ones_like(marker_rgb) * 255, H, (w, h))
                        frame = np.where(mask > 0, warped, frame)

        if scenario_name == "difficult_condition":
            frame = (frame.astype(np.float32) * 0.70).astype(np.uint8)
            noise = np.random.normal(0, 12, frame.shape).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        return frame

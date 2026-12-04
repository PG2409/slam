"""
Inertial Propagator and Pre-Integration Module for Visual-Inertial SLAM.
Maintains state x = [p, v, q, ba, bg]^T and propagates state & covariance using high-rate IMU samples.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np
from scipy.spatial.transform import Rotation as R_scipy


@dataclass
class IMUMeasurement:
    """Raw IMU observation at timestamp t."""
    timestamp: float
    accel: np.ndarray      # [ax, ay, az] in m/s^2 (includes gravity and sensor bias)
    gyro: np.ndarray       # [wx, wy, wz] in rad/s


@dataclass
class NavState:
    """Complete navigation state: position, velocity, orientation quaternion, and biases."""
    timestamp: float = 0.0
    p: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))        # [x, y, z] in world frame (meters)
    v: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))        # [vx, vy, vz] in world frame (m/s)
    q: np.ndarray = field(default_factory=lambda: np.array([0., 0., 0., 1.], dtype=np.float64)) # [qx, qy, qz, qw]
    b_a: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))      # Accel bias (m/s^2)
    b_g: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))      # Gyro bias (rad/s)
    cov: np.ndarray = field(default_factory=lambda: np.eye(15, dtype=np.float64) * 1e-3) # 15x15 error state covariance

    @property
    def R(self) -> np.ndarray:
        """3x3 Rotation matrix mapping body to world (R_wb)."""
        return R_scipy.from_quat(self.q).as_matrix()

    def copy(self) -> NavState:
        return NavState(
            timestamp=self.timestamp,
            p=self.p.copy(),
            v=self.v.copy(),
            q=self.q.copy(),
            b_a=self.b_a.copy(),
            b_g=self.b_g.copy(),
            cov=self.cov.copy()
        )


class InertialPropagator:
    """
    Performs continuous kinematic propagation of the navigation state
    and error-state covariance from IMU samples.
    """

    def __init__(
        self,
        gravity: np.ndarray = np.array([0.0, 0.0, -9.81], dtype=np.float64),
        accel_noise: float = 0.08,        # m/s^2 / sqrt(Hz)
        gyro_noise: float = 0.005,        # rad/s / sqrt(Hz)
        accel_bias_walk: float = 0.001,   # m/s^3 / sqrt(Hz)
        gyro_bias_walk: float = 0.0001    # rad/s^2 / sqrt(Hz)
    ):
        self.g = gravity
        self.accel_noise = accel_noise
        self.gyro_noise = gyro_noise
        self.accel_bias_walk = accel_bias_walk
        self.gyro_bias_walk = gyro_bias_walk

        # Continuous noise matrix Qc (12x12)
        self.Qc = np.diag([
            accel_noise**2, accel_noise**2, accel_noise**2,
            gyro_noise**2, gyro_noise**2, gyro_noise**2,
            accel_bias_walk**2, accel_bias_walk**2, accel_bias_walk**2,
            gyro_bias_walk**2, gyro_bias_walk**2, gyro_bias_walk**2
        ])

    def propagate_step(self, state: NavState, imu: IMUMeasurement) -> NavState:
        """
        Propagates state forward from state.timestamp to imu.timestamp using midpoint / Euler integration.
        """
        dt = imu.timestamp - state.timestamp
        if dt <= 0.0:
            return state

        # Guard against large dt gaps
        dt = min(dt, 0.1)

        # Unbiased angular velocity and acceleration
        omega_unbiased = imu.gyro - state.b_g
        accel_unbiased = imu.accel - state.b_a

        R_curr = state.R

        # Orientation integration via delta rotation vector
        delta_rot = omega_unbiased * dt
        delta_angle = np.linalg.norm(delta_rot)
        if delta_angle > 1e-7:
            delta_R = R_scipy.from_rotvec(delta_rot).as_matrix()
        else:
            delta_R = np.eye(3) + self.skew(delta_rot)

        R_next = R_curr @ delta_R

        # Specific force in world frame
        acc_world = R_curr @ accel_unbiased + self.g

        # Velocity & Position integration
        v_next = state.v + acc_world * dt
        p_next = state.p + state.v * dt + 0.5 * acc_world * (dt**2)
        q_next = R_scipy.from_matrix(R_next).as_quat()

        # Propagate 15x15 Error-State Covariance:
        # Error state: dx = [dp, dv, dtheta, dba, dbg]^T
        F = np.eye(15, dtype=np.float64)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -R_curr @ self.skew(accel_unbiased) * dt
        F[3:6, 9:12] = -R_curr * dt
        F[6:9, 6:9] = delta_R.T
        F[6:9, 12:15] = -np.eye(3) * dt

        # Discrete noise Qd
        G = np.zeros((15, 12), dtype=np.float64)
        G[3:6, 0:3] = R_curr * dt
        G[6:9, 3:6] = np.eye(3) * dt
        G[9:12, 6:9] = np.eye(3) * dt
        G[12:15, 9:12] = np.eye(3) * dt

        Qd = G @ self.Qc @ G.T
        cov_next = F @ state.cov @ F.T + Qd

        return NavState(
            timestamp=imu.timestamp,
            p=p_next,
            v=v_next,
            q=q_next,
            b_a=state.b_a.copy(),
            b_g=state.b_g.copy(),
            cov=cov_next
        )

    @staticmethod
    def skew(w: np.ndarray) -> np.ndarray:
        """Returns 3x3 skew-symmetric matrix for vector w."""
        return np.array([
            [0.0, -w[2], w[1]],
            [w[2], 0.0, -w[0]],
            [-w[1], w[0], 0.0]
        ], dtype=np.float64)

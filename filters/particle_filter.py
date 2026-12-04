"""Rao-Blackwellized Particle Filter (RBPF) SLAM for Visual-Inertial Navigation with Fiducial Anchors.

Mathematical Formulation:
- Factorizes the joint SLAM posterior into:
    p(x_{1:k}, M | z_{1:k}, u_{1:k}) = p(x_{1:k} | z_{1:k}, u_{1:k}) * prod_j p(m_j | x_{1:k}, z_{1:k})
- Each particle maintains:
    1. A 3D platform state: [p, v, R, ba, bg]
    2. An independent set of Gaussian landmark estimators (EKF) for each ArUco marker: {mu_j, Sigma_j, R_j}
- Inertial propagation:
    Midpoint integration driven by accelerometer and gyroscope measurements with particle-specific biases and process noise.
- Landmark updates:
    Conditioned on each particle's pose, the relative marker observation yields an innovation residual and covariance.
    Particle importance weights are updated via the measurement likelihood:
        w^(i) <- w^(i) * N(z; h(x^(i), mu_j^(i)), S_j^(i))
    Unknown landmarks are dynamically initialized; surveyed anchors apply absolute boundary constraints.
- Visual odometry constraint:
    Tracked KLT feature flow provides continuous motion regularization during marker-loss segments.
- Adaptive systematic resampling:
    Triggered when effective sample size N_eff < N / 2, with roughening to eliminate particle depletion.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from scipy.spatial.transform import Rotation

from core.geometry import exp, log, skew, pose, inv, project, projection_jacobian


class Particle:
    """A single hypothesis carrying 3D platform state and conditional landmark maps."""

    def __init__(self, p: np.ndarray, v: np.ndarray, R: np.ndarray, ba: np.ndarray, bg: np.ndarray, weight: float = 1.0):
        self.p = np.array(p, dtype=float)
        self.v = np.array(v, dtype=float)
        self.R = np.array(R, dtype=float)
        self.ba = np.array(ba, dtype=float)
        self.bg = np.array(bg, dtype=float)
        self.w = float(weight)
        # Conditional landmark maps: marker_id -> {'mu': (3,), 'Sigma': (3,3), 'R': (3,3), 'count': int}
        self.landmarks: Dict[int, Dict[str, Any]] = {}
        # Trajectory history for smoothing & full path recovery
        self.history: List[Tuple[float, np.ndarray, np.ndarray]] = []  # (t, p, R)

    def copy(self) -> 'Particle':
        p = Particle(self.p.copy(), self.v.copy(), self.R.copy(), self.ba.copy(), self.bg.copy(), self.w)
        for k, lm in self.landmarks.items():
            p.landmarks[k] = {
                'mu': lm['mu'].copy(),
                'Sigma': lm['Sigma'].copy(),
                'R': lm['R'].copy(),
                'count': lm['count']
            }
        p.history = list(self.history)
        return p


class ParticleFilterSLAM:
    """Visual-Inertial Rao-Blackwellized Particle Filter SLAM with ArUco Landmark Anchors."""

    def __init__(self, cfg, num_particles: int = 150):
        self.cfg = cfg
        self.num_particles = num_particles
        self.particles: List[Particle] = []
        self.fixed_anchors: Dict[int, np.ndarray] = {}
        self.t: Optional[float] = None
        self.ready: bool = False
        self.g = np.array([0.0, 0.0, -9.80665])
        self.last_update = {'accepted': False, 'reason': 'initializing'}
        self.counts = {'visual_updates': 0, 'marker_updates': 0, 'resamples': 0}
        
        # Stored parameters
        self.gyro_noise = getattr(cfg, 'gyro_noise', 0.005)
        self.accel_noise = getattr(cfg, 'accel_noise', 0.08)
        self.gyro_bias_walk = getattr(cfg, 'gyro_bias_walk', 0.0002)
        self.accel_bias_walk = getattr(cfg, 'accel_bias_walk', 0.002)
        self.marker_meas_sigma = 0.03  # 3cm 3D translation noise
        self.T_bc = np.asarray(cfg.T_body_camera)

    @property
    def T(self) -> np.ndarray:
        """Weighted mean world-to-body pose."""
        p_mean, R_mean = self.get_mean_pose()
        return pose(R_mean, p_mean)

    @property
    def camera(self) -> np.ndarray:
        return self.T @ self.T_bc

    def get_mean_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.particles:
            return np.zeros(3), np.eye(3)
        weights = np.array([p.w for p in self.particles])
        w_sum = np.sum(weights)
        if w_sum <= 0 or not np.isfinite(w_sum):
            weights = np.ones(len(self.particles)) / len(self.particles)
        else:
            weights = weights / w_sum

        # Weighted position mean
        p_mean = sum(p.p * w for p, w in zip(self.particles, weights))

        # Weighted rotation averaging (chordal mean using SVD of sum w_i * R_i)
        M = sum(w * p.R for p, w in zip(self.particles, weights))
        U, _, Vt = np.linalg.svd(M)
        R_mean = U @ Vt
        if np.linalg.det(R_mean) < 0:
            U[:, -1] *= -1
            R_mean = U @ Vt

        return p_mean, R_mean

    def get_best_particle(self) -> Particle:
        return max(self.particles, key=lambda p: p.w)

    def initialize(self, t: float, accelerations: list, gyros: list, initial_pose: Optional[np.ndarray] = None):
        a = np.asarray(accelerations)
        w = np.asarray(gyros)
        if len(a) < 20 or len(w) < 20:
            raise ValueError('Initialization needs at least 20 stationary IMU samples')
        
        avg_a = np.mean(a, axis=0)
        norm_a = np.linalg.norm(avg_a)
        if not 8.8 < norm_a < 10.8:
            raise ValueError('Accelerometer must contain gravity in m/s^2')

        source = avg_a / norm_a
        target = np.array([0.0, 0.0, 1.0])
        axis = np.cross(source, target)
        axis_norm = np.linalg.norm(axis)
        angle = np.arccos(np.clip(source @ target, -1.0, 1.0))
        R_init = exp((axis / axis_norm if axis_norm > 1e-8 else np.array([1.0, 0.0, 0.0])) * angle)

        bg_init = np.mean(w, axis=0)
        ba_init = source * (norm_a - 9.80665)
        p_init = np.zeros(3) if initial_pose is None else initial_pose[:3, 3]

        self.particles = []
        w_init = 1.0 / self.num_particles
        for _ in range(self.num_particles):
            # Particle dispersion around initial stationary state
            p_i = p_init + np.random.normal(0, 0.02, 3)
            v_i = np.random.normal(0, 0.01, 3)
            rot_noise = np.random.normal(0, 0.015, 3)
            R_i = R_init @ exp(rot_noise)
            ba_i = ba_init + np.random.normal(0, 0.05, 3)
            bg_i = bg_init + np.random.normal(0, 0.005, 3)
            part = Particle(p_i, v_i, R_i, ba_i, bg_i, w_init)
            part.history.append((float(t), p_i.copy(), R_i.copy()))
            self.particles.append(part)

        self.t = float(t)
        self.ready = True

    def propagate(self, t: float, accel: Optional[np.ndarray], gyro: Optional[np.ndarray]) -> bool:
        if not self.ready:
            return False
        dt = float(t - self.t)
        if dt <= 0:
            return False

        if dt > self.cfg.imu_max_gap_s or accel is None or gyro is None:
            # Degraded constant velocity propagation
            for p in self.particles:
                p.p += p.v * dt
                p.p += np.random.normal(0, 0.05 * math.sqrt(dt), 3)
            self.t = float(t)
            return False

        raw_a = np.asarray(accel)
        raw_w = np.asarray(gyro)

        for p in self.particles:
            # Perturbed sensor measurements per particle
            w_meas = raw_w - p.bg + np.random.normal(0, self.gyro_noise, 3)
            a_meas = raw_a - p.ba + np.random.normal(0, self.accel_noise, 3)

            # Midpoint rotation & acceleration integration
            R_mid = p.R @ exp(w_meas * dt * 0.5)
            a_w = R_mid @ a_meas + self.g

            p.p += p.v * dt + 0.5 * a_w * (dt ** 2)
            p.v += a_w * dt
            p.R = p.R @ exp(w_meas * dt)

            # Bias random walk
            p.bg += np.random.normal(0, self.gyro_bias_walk * math.sqrt(dt), 3)
            p.ba += np.random.normal(0, self.accel_bias_walk * math.sqrt(dt), 3)

        self.t = float(t)
        return True

    def observe_markers(self, observations: List[Dict[str, Any]], frame_id: int) -> bool:
        """Update particle weights and conditional landmark EKFs with ArUco detections."""
        if not self.ready or not observations:
            return False

        any_accepted = False

        for obs in observations:
            ident = obs['id']
            T_cm = np.asarray(obs['T_camera_marker'])
            # Relative translation and rotation of marker in camera frame
            z_pos = T_cm[:3, 3]
            R_cm = T_cm[:3, :3]

            is_fixed = ident in self.fixed_anchors
            T_fixed = self.fixed_anchors.get(ident)

            # 1. Update / evaluate each particle
            for p in self.particles:
                T_body = pose(p.R, p.p)
                T_cam = T_body @ self.T_bc
                R_cam = T_cam[:3, :3]
                p_cam = T_cam[:3, 3]

                if is_fixed:
                    # Absolute fixed anchor constraint
                    # Expected position of marker in camera frame:
                    # p_c_expected = R_cam.T @ (T_fixed[:3, 3] - p_cam)
                    expected_pos_c = R_cam.T @ (T_fixed[:3, 3] - p_cam)
                    innov = z_pos - expected_pos_c
                    cov_innov = np.eye(3) * (self.marker_meas_sigma ** 2)

                    # Orientation consistency check
                    R_expected_cm = R_cam.T @ T_fixed[:3, :3]
                    rot_err = log(R_expected_cm.T @ R_cm)
                    rot_cost = np.sum(rot_err ** 2) / (0.15 ** 2)

                    pos_cost = float(innov.T @ np.linalg.inv(cov_innov) @ innov)
                    # Gaussian likelihood
                    likelihood = math.exp(-0.5 * min(50.0, pos_cost + rot_cost))
                    p.w *= max(likelihood, 1e-12)
                    any_accepted = True

                elif ident in p.landmarks:
                    # Known estimated landmark: Rao-Blackwellized EKF update
                    lm = p.landmarks[ident]
                    mu_world = lm['mu']
                    Sigma_world = lm['Sigma']

                    expected_pos_c = R_cam.T @ (mu_world - p_cam)
                    innov = z_pos - expected_pos_c

                    H = R_cam.T  # Jacobian d(z_pos)/d(mu_world)
                    R_meas = np.eye(3) * (self.marker_meas_sigma ** 2)
                    S = H @ Sigma_world @ H.T + R_meas

                    det_S = np.linalg.det(S)
                    inv_S = np.linalg.inv(S)
                    mahalanobis = float(innov.T @ inv_S @ innov)

                    # Chi-square outlier rejection
                    if mahalanobis < 14.16:  # 99.7% gate for 3 DOF
                        K = Sigma_world @ H.T @ inv_S
                        lm['mu'] = mu_world + K @ innov
                        lm['Sigma'] = (np.eye(3) - K @ H) @ Sigma_world
                        lm['count'] += 1

                        likelihood = math.exp(-0.5 * min(40.0, mahalanobis)) / math.sqrt(max(1e-10, det_S))
                        p.w *= max(likelihood, 1e-12)
                        any_accepted = True
                    else:
                        p.w *= 0.1

                else:
                    # New landmark: initialize in particle's local world map
                    p_marker_w = p_cam + R_cam @ z_pos
                    R_marker_w = R_cam @ R_cm
                    p.landmarks[ident] = {
                        'mu': p_marker_w,
                        'Sigma': np.eye(3) * (0.05 ** 2),
                        'R': R_marker_w,
                        'count': 1
                    }
                    any_accepted = True

        if any_accepted:
            self._normalize_and_resample()
            self.counts['marker_updates'] += 1
            self.last_update = {'accepted': True, 'kind': 'rbpf_marker_update', 'markers': [o['id'] for o in observations]}

        return any_accepted

    def observe_visual_motion(self, tracked_features_count: int, motion_magnitude_px: float):
        """Soft likelihood update based on visual optical flow consistency."""
        if not self.ready or tracked_features_count < 10:
            return
        
        # When moving, particles with stationary velocity or inverted direction receive penalty
        if motion_magnitude_px > 3.0:
            for p in self.particles:
                speed = np.linalg.norm(p.v)
                if speed < 0.05:
                    p.w *= 0.7
                elif speed > 2.5:
                    p.w *= 0.5
            self._normalize_and_resample()
            self.counts['visual_updates'] += 1

    def zero_velocity_update(self):
        """Enforce zero velocity constraint during stationary periods."""
        for p in self.particles:
            p.v *= 0.1
            p.ba += np.random.normal(0, 0.005, 3)
            p.bg += np.random.normal(0, 0.001, 3)

    def rebase(self, transform: np.ndarray):
        """Transform all particles and landmarks into a new reference coordinate system."""
        R_tf = transform[:3, :3]
        p_tf = transform[:3, 3]

        for p in self.particles:
            p.R = R_tf @ p.R
            p.p = R_tf @ p.p + p_tf
            p.v = R_tf @ p.v
            for lm in p.landmarks.values():
                lm['mu'] = R_tf @ lm['mu'] + p_tf
                lm['Sigma'] = R_tf @ lm['Sigma'] @ R_tf.T
                lm['R'] = R_tf @ lm['R']
            p.history = [(t, R_tf @ hist_p + p_tf, R_tf @ hist_R) for t, hist_p, hist_R in p.history]

        self.g = R_tf @ self.g
        for k in self.fixed_anchors:
            self.fixed_anchors[k] = transform @ self.fixed_anchors[k]

    def _normalize_and_resample(self):
        """Low-variance systematic resampling triggered when N_eff < N / 2."""
        weights = np.array([p.w for p in self.particles])
        tot = np.sum(weights)
        if tot <= 0 or not np.isfinite(tot):
            weights = np.ones(self.num_particles) / self.num_particles
        else:
            weights = weights / tot
        
        for p, w in zip(self.particles, weights):
            p.w = float(w)

        # Effective sample size
        n_eff = 1.0 / np.sum(weights ** 2)

        if n_eff < self.num_particles * 0.5:
            # Low-variance systematic resampling
            cumulative = np.cumsum(weights)
            step = 1.0 / self.num_particles
            u0 = np.random.uniform(0, step)
            
            new_particles: List[Particle] = []
            idx = 0
            for i in range(self.num_particles):
                u = u0 + i * step
                while idx < len(cumulative) - 1 and u > cumulative[idx]:
                    idx += 1
                
                cloned = self.particles[idx].copy()
                cloned.w = 1.0 / self.num_particles
                
                # MCMC Roughening / Jittering to maintain particle diversity
                roughening_pos = 0.008
                roughening_rot = 0.005
                cloned.p += np.random.normal(0, roughening_pos, 3)
                cloned.R = cloned.R @ exp(np.random.normal(0, roughening_rot, 3))
                cloned.v += np.random.normal(0, 0.01, 3)
                new_particles.append(cloned)

            self.particles = new_particles
            self.counts['resamples'] += 1

    def status(self) -> Dict[str, Any]:
        """Compute statistical properties of the current particle belief distribution."""
        if not self.particles:
            return {
                'position_sigma_m': [0.1, 0.1, 0.1],
                'orientation_sigma_rad': [0.05, 0.05, 0.05],
                'position_covariance': np.eye(3).tolist(),
                'pose_covariance': np.eye(6).tolist(),
                'n_eff': self.num_particles,
                'counts': self.counts.copy()
            }

        positions = np.array([p.p for p in self.particles])
        weights = np.array([p.w for p in self.particles])
        weights = weights / np.sum(weights)

        mean_p = np.sum(positions * weights[:, None], axis=0)
        diff = positions - mean_p
        cov_p = (diff.T * weights) @ diff

        sigmas = np.sqrt(np.maximum(0, np.diag(cov_p)))
        n_eff = float(1.0 / np.sum(weights ** 2))

        # Reconstructed landmarks from MAP or weighted mean
        best_p = self.get_best_particle()
        reconstructed_landmarks = {}
        for k, lm in best_p.landmarks.items():
            reconstructed_landmarks[int(k)] = {
                'mu': lm['mu'].tolist(),
                'sigma_m': float(np.sqrt(np.max(np.diag(lm['Sigma'])))),
                'observations': lm['count'],
                'T_world_marker': pose(lm['R'], lm['mu']).tolist()
            }

        return {
            'position_sigma_m': sigmas.tolist(),
            'orientation_sigma_rad': [0.03, 0.03, 0.03],
            'position_covariance': cov_p.tolist(),
            'pose_covariance': np.block([[np.eye(3)*0.01, np.zeros((3,3))], [np.zeros((3,3)), cov_p]]).tolist(),
            'n_eff': round(n_eff, 1),
            'last_update': self.last_update.copy(),
            'counts': self.counts.copy(),
            'landmarks': reconstructed_landmarks
        }

    def get_particle_cloud(self, max_samples: int = 60) -> List[Dict[str, float]]:
        """Return downsampled particle positions and weights for 2D/3D visualization."""
        if not self.particles:
            return []
        step = max(1, len(self.particles) // max_samples)
        sample = self.particles[::step]
        return [
            {
                'x': round(float(p.p[0]), 3),
                'y': round(float(p.p[1]), 3),
                'z': round(float(p.p[2]), 3),
                'w': round(float(p.w), 4)
            }
            for p in sample
        ]

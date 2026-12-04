"""Offline ArUco mapping and marker-corrected visual/gyro odometry."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np


def transform(rvec, tvec):
    result = np.eye(4)
    result[:3, :3] = cv2.Rodrigues(np.asarray(rvec, dtype=float))[0]
    result[:3, 3] = np.asarray(tvec, dtype=float).reshape(3)
    return result


def orthogonalize(pose):
    u, _, vt = np.linalg.svd(pose[:3, :3])
    pose[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    return pose


def camera_matrix(calibration, width, height):
    matrix = np.asarray(calibration['camera_matrix'], dtype=float).copy()
    sx = width / calibration['image_width']
    sy = height / calibration['image_height']
    matrix[0, :] *= sx
    matrix[1, :] *= sy
    return matrix, np.asarray(calibration['distortion'], dtype=float)


def detector():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    if hasattr(cv2.aruco, 'ArucoDetector'):
        instance = cv2.aruco.ArucoDetector(dictionary)
        return lambda gray: instance.detectMarkers(gray)[:2]
    return lambda gray: cv2.aruco.detectMarkers(gray, dictionary)[:2]


def marker_measurements(gray, intrinsics, distortion, marker_m, detect):
    corners, ids = detect(gray)
    if ids is None:
        return []
    half = marker_m / 2
    square = np.array([[-half, half, 0], [half, half, 0],
                       [half, -half, 0], [-half, -half, 0]], np.float32)
    observations = []
    for ident, corner in zip(ids.ravel(), corners):
        points = np.asarray(corner, np.float32).reshape(4, 2)
        ok, rvec, tvec = cv2.solvePnP(square, points, intrinsics, distortion,
                                       flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or tvec[2, 0] <= 0:
            continue
        projected, _ = cv2.projectPoints(square, rvec, tvec, intrinsics, distortion)
        error = float(np.linalg.norm(projected.reshape(4, 2) - points, axis=1).mean())
        if error <= 5:
            observations.append((int(ident), transform(rvec, tvec), error, points))
    return observations


def load_gyro(folder):
    streams = defaultdict(list)
    sensors = folder / 'sensors.csv'
    if not sensors.exists():
        return None, np.array([], np.int64), np.empty((0, 3))
    with sensors.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if int(row['sensor_type']) == 4 and all(row[k] for k in ('x', 'y', 'z')):
                values = np.array([float(row['x']), float(row['y']), float(row['z'])])
                if np.all(np.isfinite(values)):
                    streams[int(row['sensor_key'])].append((int(row['timestamp_ns']), values))
    if not streams:
        return None, np.array([], np.int64), np.empty((0, 3))
    # Several Android gyroscope variants can report the same physical motion.
    # Integrating them together doubles or triples the measured rotation.
    key = max(streams, key=lambda value: (len(streams[value]), -value))
    selected = sorted(streams[key], key=lambda item: item[0])
    return key, np.array([item[0] for item in selected], np.int64), np.array(
        [item[1] for item in selected], float)


def gyro_delta(stamps, values, start_ns, end_ns):
    if len(stamps) == 0 or end_ns <= start_ns:
        return np.eye(3), 0
    # Approximate fixed rear-camera extrinsic: optical x right, y down, z forward.
    # Device x right, y up, z out of the screen. This must be calibrated for
    # accurate VIO; gyro is used only when visual rotation is unavailable.
    body_from_camera = np.diag([1.0, -1.0, -1.0])
    rotation = np.eye(3)
    first = int(np.searchsorted(stamps, start_ns, side='right')) - 1
    if first < 0:
        return rotation, 0
    prior = start_ns
    integrated = 0
    end = int(np.searchsorted(stamps, end_ns, side='right'))
    for index in range(first, end):
        next_stamp = min(int(stamps[index + 1]), end_ns) if index + 1 < end else end_ns
        dt = (next_stamp - prior) / 1e9
        if 0 < dt <= 0.1:
            rotation = rotation @ cv2.Rodrigues(body_from_camera @ values[index] * dt)[0]
            integrated += 1
        prior = next_stamp
    return rotation, integrated


def visual_delta(previous_gray, gray, previous_features, orb, intrinsics, distortion):
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    next_features = (keypoints, descriptors)
    if previous_gray is None or previous_features[1] is None or descriptors is None:
        return None, next_features, 0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(previous_features[1], descriptors, k=2)
    good = [a for pair in matches if len(pair) == 2 for a, b in [pair] if a.distance < 0.75 * b.distance]
    if len(good) < 12:
        return None, next_features, len(good)
    src = np.float32([previous_features[0][m.queryIdx].pt for m in good])
    dst = np.float32([keypoints[m.trainIdx].pt for m in good])
    src = cv2.undistortPoints(src.reshape(-1, 1, 2), intrinsics, distortion).reshape(-1, 2)
    dst = cv2.undistortPoints(dst.reshape(-1, 1, 2), intrinsics, distortion).reshape(-1, 2)
    normalized_threshold = 1.5 / max(intrinsics[0, 0], intrinsics[1, 1])
    try:
        essential, mask = cv2.findEssentialMat(src, dst, np.eye(3), method=cv2.RANSAC,
                                                prob=0.999, threshold=normalized_threshold)
        if essential is None:
            return None, next_features, len(good)
        inliers, rotation, translation, _ = cv2.recoverPose(
            essential[:3, :3], src, dst, np.eye(3), mask=mask)
    except cv2.error:
        return None, next_features, len(good)
    if inliers < 10:
        return None, next_features, len(good)
    return transform(cv2.Rodrigues(rotation)[0], translation), next_features, int(inliers)


def process(folder, calibration_path, marker_m, map_path=None, plot_axes='xz'):
    folder = Path(folder)
    calibration = json.loads(Path(calibration_path).read_text(encoding='utf-8'))
    if marker_m <= 0:
        raise ValueError('Marker size must be positive')
    if plot_axes not in ('xy', 'xz', 'yz'):
        raise ValueError('Plot axes must be xy, xz or yz')
    with (folder / 'frames.csv').open(newline='', encoding='utf-8') as stream:
        frames = list(csv.DictReader(stream))
    if not frames:
        raise ValueError('No camera frames were recorded')
    marker_map = {}
    if map_path:
        data = json.loads(Path(map_path).read_text(encoding='utf-8'))
        if not math.isclose(data['marker_size_m'], marker_m, rel_tol=1e-3):
            raise ValueError('Loaded map uses a different marker size')
        marker_map = {int(k): np.asarray(v, dtype=float) for k, v in data['markers'].items()}
    gyro_key, gyro_stamps, gyro_values = load_gyro(folder)
    detect = detector()
    orb = cv2.ORB_create(nfeatures=1600)
    previous_gray = None
    previous_features = (None, None)
    previous_stamp = None
    previous_anchor = None
    baseline = np.eye(4)
    fused = np.eye(4)
    vo_scales = []
    rows = []
    detections = []
    marker_residuals = []
    began = time.monotonic()
    for row in frames:
        stamp = int(row['timestamp_ns'])
        image = cv2.imread(str(folder / row['file']))
        if image is None:
            raise ValueError('Unreadable frame: ' + row['file'])
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        intrinsics, distortion = camera_matrix(calibration, image.shape[1], image.shape[0])
        observations = marker_measurements(gray, intrinsics, distortion, marker_m, detect)
        visual, features, matches = visual_delta(previous_gray, gray, previous_features,
                                                  orb, intrinsics, distortion)
        scale = float(np.median(vo_scales)) if vo_scales else 0.0
        source = 'initial'
        if previous_stamp is not None:
            if visual is not None:
                visual[:3, 3] *= scale
                step = np.linalg.inv(visual)
                baseline = orthogonalize(baseline @ step)
                fused = orthogonalize(fused @ step)
                source = 'visual_odometry' if scale else 'visual_rotation_only'
            else:
                delta, integrated = gyro_delta(gyro_stamps, gyro_values,
                                               previous_stamp, stamp)
                baseline[:3, :3] = baseline[:3, :3] @ delta
                fused[:3, :3] = fused[:3, :3] @ delta
                source = 'gyro_rotation_only' if integrated else 'hold'
        known = [(ident, marker_map[ident] @ np.linalg.inv(c_to_m), err)
                 for ident, c_to_m, err, _ in observations if ident in marker_map]
        if known:
            known.sort(key=lambda item: item[2])
            candidate = known[0][1]
            if previous_stamp is None:
                baseline = candidate.copy()
            else:
                marker_residuals.append(float(np.linalg.norm(
                    candidate[:3, 3] - fused[:3, 3])))
            if previous_anchor is not None and visual is not None:
                distance = np.linalg.norm(candidate[:3, 3] - previous_anchor[:3, 3])
                if 0.005 < distance < 2.0:
                    vo_scales.append(float(distance))
                    vo_scales = vo_scales[-30:]
            fused = candidate
            previous_anchor = candidate.copy()
            source = 'marker_correction'
            for _, other, _ in known[1:]:
                marker_residuals.append(float(np.linalg.norm(
                    other[:3, 3] - candidate[:3, 3])))
        elif previous_stamp is not None:
            previous_anchor = None
        for ident, c_to_m, err, points in observations:
            if ident not in marker_map:
                marker_map[ident] = fused @ c_to_m
            else:
                predicted = marker_map[ident] @ np.linalg.inv(c_to_m)
                marker_residuals.append(float(np.linalg.norm(
                    predicted[:3, 3] - fused[:3, 3])))
            detections.append({'frame_seq': int(row['seq']), 'timestamp_ns': stamp,
                               'marker_id': ident, 'reprojection_px': err,
                               'camera_to_marker_m': c_to_m[:3, 3].tolist(),
                               'corners_px': points.tolist()})
        rows.append({'frame_seq': int(row['seq']), 'timestamp_ns': stamp,
                     'source': source, 'visual_inliers': matches,
                     'marker_ids': ' '.join(str(item[0]) for item in observations),
                     'x_m': fused[0, 3], 'y_m': fused[1, 3], 'z_m': fused[2, 3],
                     'baseline_x_m': baseline[0, 3], 'baseline_y_m': baseline[1, 3],
                     'baseline_z_m': baseline[2, 3]})
        previous_gray, previous_features, previous_stamp = gray, features, stamp
    output = folder / 'processed'
    output.mkdir(exist_ok=True)
    with (output / 'trajectory.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / 'detections.json').write_text(json.dumps(detections, indent=2), encoding='utf-8')
    map_json = {'dictionary': 'DICT_6X6_250', 'marker_size_m': marker_m,
                'frame': 'first observed marker unless a map was loaded',
                'plot_axes': plot_axes,
                'markers': {str(k): v.tolist() for k, v in marker_map.items()}}
    (output / 'marker_map.json').write_text(json.dumps(map_json, indent=2), encoding='utf-8')
    metrics = {'frames': len(frames), 'frames_with_markers': sum(bool(r['marker_ids']) for r in rows),
               'gyro_sensor_key': gyro_key, 'gyro_samples': len(gyro_stamps),
               'unique_markers': len(marker_map), 'detections': len(detections),
               'mean_marker_consistency_m': float(np.mean(marker_residuals)) if marker_residuals else None,
               'vo_scale_m_per_frame': float(np.median(vo_scales)) if vo_scales else None,
               'baseline_endpoint_xyz_m': [rows[-1][f'baseline_{axis}_m'] for axis in 'xyz'],
               'marker_corrected_endpoint_xyz_m': [rows[-1][f'{axis}_m'] for axis in 'xyz'],
               'processing_fps': len(frames) / max(time.monotonic() - began, 1e-9),
               'notes': ['Monocular VO scale is learned from marker-visible motion.',
                         'Gyro supplies rotation only when visual tracking fails.',
                         'Ground-truth trajectory error requires separately measured positions.']}
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 6))
        axis_a, axis_b = plot_axes
        index_a, index_b = 'xyz'.index(axis_a), 'xyz'.index(axis_b)
        ax.plot([r[f'{axis_a}_m'] for r in rows], [r[f'{axis_b}_m'] for r in rows], label='Marker corrected')
        ax.plot([r[f'baseline_{axis_a}_m'] for r in rows], [r[f'baseline_{axis_b}_m'] for r in rows],
                '--', label='Visual/gyro baseline')
        for ident, pose in marker_map.items():
            ax.scatter(pose[index_a, 3], pose[index_b, 3], marker='s', color='black')
            ax.annotate(str(ident), (pose[index_a, 3], pose[index_b, 3]))
        ax.set(xlabel=f'World {axis_a} (m)', ylabel=f'World {axis_b} (m)',
               title=f'Trajectory and ArUco map ({plot_axes} projection)')
        ax.axis('equal')
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / 'trajectory.png', dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    return output, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', help='Recording directory containing frames.csv')
    parser.add_argument('--calibration', required=True, help='Camera calibration JSON')
    parser.add_argument('--marker-m', required=True, type=float, help='Printed black marker square width in metres')
    parser.add_argument('--map', help='Prior processed/marker_map.json for relocalization')
    parser.add_argument('--plot-axes', choices=('xy', 'xz', 'yz'), default='xz',
                        help='Horizontal room-plane projection; default xz for an upright wall marker')
    args = parser.parse_args()
    output, metrics = process(args.recording, args.calibration, args.marker_m,
                              args.map, args.plot_axes)
    print(f'Processed into {output}: {metrics["frames"]} frames, {metrics["unique_markers"]} markers')


if __name__ == '__main__':
    main()

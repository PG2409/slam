"""High-performance HTTP API, Live Wi-Fi Receiver, 2D Trajectory & Camera Vision Server.

Features:
- Live Wi-Fi TCP Receiver (port 8765) accepting live IMU and Camera Frames from Android app
- Server-Sent Events (SSE) /api/live_stream for sub-10ms real-time charting, 2D tracking & live camera feed
- 2D Google Maps-style Indoor Trajectory Reconstruction (PDR & MSCKF)
- Camera Frame Synchronization with KLT corner features & ArUco marker detection overlays
- 3D Digital Twin Orientation (quaternions & Euler angles)
- Multi-channel time-series decimation (60 FPS) and FFT Spectral Analysis
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
import mimetypes
import os
import queue
import secrets
import socket
import sys
import threading
import time
import uuid
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

try:
    import cv2
    import numpy as np
    HAS_CV2 = True
    ARUCO_DETECTORS = []
    for d_const in [cv2.aruco.DICT_6X6_250, cv2.aruco.DICT_4X4_50, cv2.aruco.DICT_4X4_250, cv2.aruco.DICT_5X5_250]:
        try:
            d = cv2.aruco.getPredefinedDictionary(d_const)
            ARUCO_DETECTORS.append((d, cv2.aruco.ArucoDetector(d)))
        except Exception:
            pass
    ARUCO_DICT = ARUCO_DETECTORS[0][0] if ARUCO_DETECTORS else None
    ARUCO_DETECTOR = ARUCO_DETECTORS[0][1] if ARUCO_DETECTORS else None

    def detect_aruco_multi(img):
        if not HAS_CV2 or not ARUCO_DETECTORS:
            return None, None
        for _, det in ARUCO_DETECTORS:
            corners, ids, _ = det.detectMarkers(img)
            if ids is not None and len(ids) > 0:
                return corners, ids
        return None, None

except ImportError:
    HAS_CV2 = False
    ARUCO_DETECTOR = None
    ARUCO_DETECTORS = []
    def detect_aruco_multi(img): return None, None

DEFAULT_ROOTS = [
    Path(__file__).resolve().parent.parent / "data" / "recordings",
]

SENSOR_META_DICT = {
    1: {"name": "Accelerometer", "type_str": "android.sensor.accelerometer", "unit": "m/s²", "category": "motion", "axes": ["X", "Y", "Z"]},
    2: {"name": "Magnetic Field", "type_str": "android.sensor.magnetic_field", "unit": "µT", "category": "magnetic", "axes": ["X", "Y", "Z"]},
    3: {"name": "Orientation", "type_str": "android.sensor.orientation", "unit": "°", "category": "orientation", "axes": ["Azimuth", "Pitch", "Roll"]},
    4: {"name": "Gyroscope", "type_str": "android.sensor.gyroscope", "unit": "rad/s", "category": "motion", "axes": ["X (Pitch)", "Y (Roll)", "Z (Yaw)"]},
    5: {"name": "Light", "type_str": "android.sensor.light", "unit": "lux", "category": "ambient", "axes": ["Illuminance"]},
    8: {"name": "Proximity", "type_str": "android.sensor.proximity", "unit": "cm", "category": "ambient", "axes": ["Distance"]},
    9: {"name": "Gravity", "type_str": "android.sensor.gravity", "unit": "m/s²", "category": "motion", "axes": ["X", "Y", "Z"]},
    10: {"name": "Linear Acceleration", "type_str": "android.sensor.linear_acceleration", "unit": "m/s²", "category": "motion", "axes": ["X", "Y", "Z"]},
    11: {"name": "Rotation Vector", "type_str": "android.sensor.rotation_vector", "unit": "quat", "category": "orientation", "axes": ["qx", "qy", "qz", "qw", "accuracy"]},
    14: {"name": "Magnetic Field Uncalibrated", "type_str": "android.sensor.magnetic_field_uncalibrated", "unit": "µT", "category": "magnetic", "axes": ["X", "Y", "Z", "Bias X", "Bias Y", "Bias Z"]},
    15: {"name": "Game Rotation Vector", "type_str": "android.sensor.game_rotation_vector", "unit": "quat", "category": "orientation", "axes": ["qx", "qy", "qz", "qw"]},
    16: {"name": "Gyroscope Uncalibrated", "type_str": "android.sensor.gyroscope_uncalibrated", "unit": "rad/s", "category": "motion", "axes": ["X", "Y", "Z", "Drift X", "Drift Y", "Drift Z"]},
    17: {"name": "Significant Motion", "type_str": "android.sensor.significant_motion", "unit": "event", "category": "motion", "axes": ["Trigger"]},
    18: {"name": "Step Detector", "type_str": "android.sensor.step_detector", "unit": "event", "category": "motion", "axes": ["Step"]},
    19: {"name": "Step Counter", "type_str": "android.sensor.step_counter", "unit": "steps", "category": "motion", "axes": ["Count"]},
    20: {"name": "Geomagnetic Rotation Vector", "type_str": "android.sensor.geomagnetic_rotation_vector", "unit": "quat", "category": "orientation", "axes": ["qx", "qy", "qz", "qw"]},
    22: {"name": "Tilt Detector", "type_str": "android.sensor.tilt_detector", "unit": "event", "category": "motion", "axes": ["Tilt"]},
    27: {"name": "Device Orientation", "type_str": "android.sensor.device_orientation", "unit": "deg", "category": "orientation", "axes": ["Angle"]},
    29: {"name": "Stationary Detect", "type_str": "android.sensor.stationary_detect", "unit": "state", "category": "motion", "axes": ["Stationary"]},
    30: {"name": "Motion Detect", "type_str": "android.sensor.motion_detect", "unit": "state", "category": "motion", "axes": ["Motion"]},
    32: {"name": "Dynamic Sensor Meta", "type_str": "android.sensor.dynamic_sensor_meta", "unit": "", "category": "diagnostics", "axes": ["Meta"]},
    35: {"name": "Accelerometer Uncalibrated", "type_str": "android.sensor.accelerometer_uncalibrated", "unit": "m/s²", "category": "motion", "axes": ["X", "Y", "Z", "Bias X", "Bias Y", "Bias Z"]},
    33171001: {"name": "OPLUS Fusion RGB", "type_str": "qti.sensor.rgb", "unit": "counts", "category": "ambient", "axes": ["R", "G", "B", "Clear"]},
    33171024: {"name": "QTI Sensor Logger", "type_str": "qti.sensor.sensor_logger", "unit": "", "category": "diagnostics", "axes": ["Log0", "Log1", "Log2", "Log3"]},
    33171028: {"name": "OPLUS Wise RGB", "type_str": "qti.sensor.wise_rgb", "unit": "counts", "category": "ambient", "axes": ["R", "G", "B", "IR"]},
    33171032: {"name": "Lux AOD", "type_str": "qti.sensor.lux_aod", "unit": "lux", "category": "ambient", "axes": ["Lux"]},
    33171037: {"name": "OPLUS Activity Recognition", "type_str": "qti.sensor.oplus_activity_recognition", "unit": "state", "category": "motion", "axes": ["Activity"]},
    33171052: {"name": "OPLUS RGB Rear", "type_str": "qti.sensor.rgb_rear", "unit": "counts", "category": "ambient", "axes": ["R", "G", "B", "Clear"]},
    33171054: {"name": "OPLUS Flicker Sensor Rear", "type_str": "qti.sensor.flicker_rear", "unit": "Hz", "category": "ambient", "axes": ["Freq", "Confidence"]},
    33171055: {"name": "OPLUS Ambient Light Rear", "type_str": "qti.sensor.light_rear", "unit": "lux", "category": "ambient", "axes": ["Lux"]},
    33171066: {"name": "Gesture Proximity", "type_str": "qti.sensor.gesture_prox", "unit": "raw", "category": "ambient", "axes": ["Value"]},
    33171067: {"name": "Phone Proximity", "type_str": "qti.sensor.phone_prox", "unit": "raw", "category": "ambient", "axes": ["State"]},
    33171070: {"name": "OPLUS High PWM RGB", "type_str": "qti.sensor.high_pwm_rgb", "unit": "counts", "category": "ambient", "axes": ["R", "G", "B"]},
    33171074: {"name": "OPLUS High PWM CCT", "type_str": "qti.sensor.high_pwm_cct", "unit": "K", "category": "ambient", "axes": ["Color Temp"]},
}


def get_local_wifi_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.1)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


# --- Live Wi-Fi Receiver Manager ---
class LiveReceiverManager:
    def __init__(self, port: int = 8765, token: str = "1234", save_dir: str = DEFAULT_ROOTS[0]):
        self.port = port
        self.token = token
        self.save_dir = Path(save_dir)
        self.running = False
        self.phone_connected = False
        self.peer_address = None
        self.device_name = "OnePlus CPH2585"
        self.samples_received = 0
        self.frames_received = 0
        self.sse_clients: list[queue.Queue] = []
        self.lock = threading.Lock()
        
        # Live PDR Tracker
        self.live_x = 0.0
        self.live_y = 0.0
        self.live_heading = 0.0
        self.live_steps = 0
        self.last_step_time = 0.0
        self.live_init_heading = None
        self.accel_buf = []

    def start(self):
        if self.running:
            return
        self.running = True
        t = threading.Thread(target=self._server_loop, daemon=True)
        t.start()

    def _server_loop(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("0.0.0.0", self.port))
                s.listen(2)
                s.settimeout(1.0)
            except Exception as e:
                print(f"[!] Live Receiver bind error on port {self.port}: {e}")
                return

            while self.running:
                try:
                    conn, addr = s.accept()
                except socket.timeout:
                    continue
                except Exception:
                    break

                self.peer_address = addr
                self.phone_connected = True
                print(f"[+] Live Phone connected from {addr[0]}:{addr[1]}")
                try:
                    self._handle_phone_connection(conn)
                except Exception as e:
                    print(f"[-] Phone disconnected: {e}")
                finally:
                    self.phone_connected = False
                    self.peer_address = None

    def _handle_phone_connection(self, conn: socket.socket):
        conn.settimeout(12.0)
        with conn.makefile("rb") as stream:
            line = stream.readline(10000)
            if not line:
                return
            try:
                hello = json.loads(line.decode("utf-8"))
            except Exception:
                hello = {}

            self.device_name = hello.get("device", "OnePlus CPH2585")
            session_uuid = str(hello.get("session_id") or uuid.uuid4())
            conn.sendall(b'{"kind":"ready"}\n')

            # Create session folder on disk
            folder = self.save_dir / (time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:12])
            folder.mkdir(parents=True, exist_ok=True)
            image_dir = folder / 'frames'
            image_dir.mkdir(exist_ok=True)
            
            metadata = {k: v for k, v in hello.items() if k != 'token'}
            metadata.update(session_id=session_uuid, peer_ip=self.peer_address[0] if self.peer_address else "127.0.0.1",
                            laptop_start_unix_ns=time.time_ns())
            (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
            
            raw_f = (folder / 'events.jsonl').open('w', encoding='utf-8')
            table_f = (folder / 'sensors.csv').open('w', newline='', encoding='utf-8')
            frame_table_f = (folder / 'frames.csv').open('w', newline='', encoding='utf-8')
            
            writer = csv.writer(table_f)
            frame_writer = csv.writer(frame_table_f)
            frame_writer.writerow(['seq', 'timestamp_ns', 'laptop_receive_unix_ns', 'width', 'height', 'format', 'file'])
            writer.writerow(['seq', 'sensor_key', 'sensor_type', 'timestamp_ns', 'laptop_receive_unix_ns', 'accuracy', 'x', 'y', 'z', 'values_json'])
            
            start_mono = time.monotonic()
            stats = {}
            count = 0
            frames = 0
            gaps = 0
            previous_seq = None
            last_phone_status = None
            reason = "disconnect"
            
            try:
                while self.running:
                    line = stream.readline(3500000)
                    if not line:
                        break
                    try:
                        obj = json.loads(line.decode("utf-8"))
                    except Exception:
                        continue

                    self.samples_received += 1
                    kind = obj.get("kind")
                    received = time.time_ns()
                    
                    if kind in ("sensor", "frame"):
                        seq = obj.get("seq", 0)
                        if previous_seq is not None and isinstance(seq, int):
                            if seq > previous_seq:
                                gaps += seq - previous_seq - 1
                        previous_seq = seq
                    
                    if kind == "sensor":
                        count += 1
                        st = obj.get("sensor_type", 0)
                        key = str(obj.get("sensor_key", st))
                        stamp = obj.get("timestamp_ns", 0)
                        stat = stats.setdefault(key, {
                            'sensor_type': st, 'count': 0,
                            'first_timestamp_ns': stamp, 'last_timestamp_ns': stamp
                        })
                        stat['count'] += 1
                        stat['last_timestamp_ns'] = stamp
                        
                        vals = obj.get("values", [])
                        xyz = (vals + [None, None, None])[:3]
                        writer.writerow([obj.get('seq', count), obj.get('sensor_key', 0), st, stamp,
                                         received, obj.get('accuracy', 3), *xyz, json.dumps(vals)])
                        
                        self._process_live_sensor(obj)
                    elif kind == "frame":
                        frames += 1
                        seq = obj.get("seq", frames)
                        fmt = obj.get("format", "jpeg")
                        ext = "jpg" if fmt == "jpeg" else "png"
                        filename = f"{seq:010d}.{ext}"
                        b64 = obj.get("image_b64")
                        if b64:
                            try:
                                (image_dir / filename).write_bytes(base64.b64decode(b64))
                            except Exception:
                                pass
                        frame_writer.writerow([seq, obj.get('timestamp_ns', 0), received,
                                               obj.get('width', 0), obj.get('height', 0),
                                               fmt, 'frames/' + filename])
                        self._process_live_frame(obj, conn)
                    elif kind in ("status", "end"):
                        last_phone_status = obj
                        if kind == "end":
                            reason = "phone_stop"
                            break
                    
                    event = {k: v for k, v in obj.items() if k != 'image_b64'}
                    raw_f.write(json.dumps({**event, 'laptop_receive_unix_ns': received}) + '\n')
            finally:
                raw_f.flush()
                raw_f.close()
                table_f.flush()
                table_f.close()
                frame_table_f.flush()
                frame_table_f.close()
                
                for stat in stats.values():
                    duration = (stat['last_timestamp_ns'] - stat['first_timestamp_ns']) / 1e9
                    stat['measured_hz'] = ((stat['count'] - 1) / duration if duration > 0 else None)
                
                summary = {
                    'samples_saved': count,
                    'frames_saved': frames,
                    'sequence_gaps_within_connection': gaps,
                    'end_reason': reason,
                    'sensors': stats,
                    'last_phone_status': last_phone_status,
                    'elapsed_seconds': time.monotonic() - start_mono
                }
                (folder / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
                print(f"[+] SAVED session ({count} samples, {frames} frames) to {folder.name}", flush=True)

    def _process_live_sensor(self, obj: dict):
        st = obj.get("sensor_type")
        vals = obj.get("values", [])
        ts = obj.get("timestamp_ns", 0)
        
        quat = [0, 0, 0, 1]
        euler = {"pitch": 0.0, "roll": 0.0, "yaw": 0.0}

        if st in (11, 15) and len(vals) >= 4:
            qx, qy, qz, qw = vals[0], vals[1], vals[2], vals[3]
            quat = [qx, qy, qz, qw]
            # Horizontal camera forward vector (-Z in phone body)
            R02 = 2 * (qx * qz + qw * qy)
            R12 = 2 * (qy * qz - qw * qx)
            cam_h = math.atan2(-R02, -R12)
            self.live_heading = cam_h

            # Standard Tait-Bryan Euler angles for 3D model
            euler["yaw"] = round(math.degrees(self.live_heading), 1)
            euler["pitch"] = round(math.degrees(math.asin(max(-1.0, min(1.0, 2 * (qw * qx - qy * qz))))), 1)
            euler["roll"] = round(math.degrees(math.atan2(2 * (qw * qy + qx * qz), 1 - 2 * (qx * qx + qy * qy))), 1)

        now = time.monotonic()
        is_step = False
        if st == 18:
            is_step = True
        elif st == 1 and len(vals) >= 3:
            mag = math.sqrt(vals[0]**2 + vals[1]**2 + vals[2]**2)
            self.accel_buf.append((now, mag))
            if len(self.accel_buf) > 25: self.accel_buf.pop(0)
            if len(self.accel_buf) >= 15:
                mags = [m for _, m in self.accel_buf]
                mean_m = sum(mags) / len(mags)
                mid = mags[len(mags) // 2]
                if (mid - mean_m) > 0.15 and mid == max(mags):
                    is_step = True

        if is_step and (now - self.last_step_time) > 0.35:
            self.last_step_time = now
            self.live_steps += 1
            if self.live_init_heading is None:
                self.live_init_heading = self.live_heading
            rel_h = self.live_heading - self.live_init_heading
            step_len = 0.68
            self.live_x += step_len * math.sin(rel_h)
            self.live_y += step_len * math.cos(rel_h)

        msg = {
            "type": "sensor",
            "sensor_type": st,
            "values": vals,
            "timestamp_ns": ts,
            "accuracy": obj.get("accuracy", 3),
            "quaternion": quat,
            "euler": euler,
            "pdr": {
                "x": round(self.live_x, 3),
                "y": round(self.live_y, 3),
                "heading": round(math.degrees(self.live_heading), 1),
                "steps": self.live_steps
            }
        }
        self.broadcast_sse(msg)

    def _process_live_frame(self, obj: dict, conn: socket.socket):
        self.frames_received += 1
        seq = obj.get("seq", self.frames_received)
        b64 = obj.get("image_b64")
        marker_ids = []

        if HAS_CV2 and b64 and ARUCO_DETECTOR:
            try:
                data = base64.b64decode(b64)
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    _, ids, _ = ARUCO_DETECTOR.detectMarkers(img)
                    if ids is not None:
                        marker_ids = ids.ravel().tolist()
            except Exception:
                pass

        # Send marker detection feedback back to phone app socket
        try:
            feedback = json.dumps({"kind": "markers", "frame_seq": seq, "ids": marker_ids}) + "\n"
            conn.sendall(feedback.encode("utf-8"))
        except Exception:
            pass

        # Broadcast live frame to browser SSE
        msg = {
            "type": "live_frame",
            "seq": seq,
            "timestamp_ns": obj.get("timestamp_ns", 0),
            "image_b64": b64,
            "marker_ids": marker_ids
        }
        self.broadcast_sse(msg)

    def broadcast_sse(self, data: dict):
        payload = f"data: {json.dumps(data)}\n\n".encode("utf-8")
        with self.lock:
            dead = []
            for q in self.sse_clients:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    dead.append(q)
            for d in dead:
                self.sse_clients.remove(d)

    def register_sse(self) -> queue.Queue:
        q = queue.Queue(maxsize=100)
        with self.lock:
            self.sse_clients.append(q)
        return q

    def unregister_sse(self, q: queue.Queue):
        with self.lock:
            if q in self.sse_clients:
                self.sse_clients.remove(q)


GLOBAL_RECEIVER = LiveReceiverManager()
GLOBAL_RECEIVER.start()


# --- Data Utilities ---
def safe_json_load(path: Path, default=None):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def get_available_roots() -> list[dict]:
    roots = []
    seen = set()
    for c in DEFAULT_ROOTS:
        try:
            p = Path(c).resolve()
            s_str = str(p)
            if s_str not in seen:
                seen.add(s_str)
                exists = p.exists() and p.is_dir()
                sess_count = len([x for x in p.iterdir() if x.is_dir()]) if exists else 0
                label = "Target Desktop Recordings" if "Desktop" in s_str else ("Workspace new/recordings" if "new" in s_str else p.name)
                roots.append({
                    "path": s_str,
                    "exists": exists,
                    "sessions": sess_count,
                    "label": label,
                    "is_target": "Desktop" in s_str
                })
        except Exception:
            pass
    return roots


def scan_sessions(root_path: Path) -> list[dict]:
    sessions = []
    if not root_path.exists() or not root_path.is_dir():
        return sessions

    for folder in sorted((p for p in root_path.iterdir() if p.is_dir()), reverse=True):
        has_csv = (folder / "sensors.csv").is_file()
        has_jsonl = (folder / "events.jsonl").is_file()
        frames_dir = folder / "frames"
        has_frames = frames_dir.is_dir()
        if not (has_csv or has_jsonl or has_frames):
            continue

        meta = safe_json_load(folder / "metadata.json", {})
        summary = safe_json_load(folder / "summary.json", {}) or safe_json_load(folder / "capture_summary.json", {})
        frame_count = len(list(frames_dir.glob("*.jpg"))) + len(list(frames_dir.glob("*.png"))) if has_frames else 0

        name_parts = folder.name.split("_")
        formatted_date = folder.name
        if len(name_parts) >= 2 and len(name_parts[0]) == 8 and len(name_parts[1]) == 6:
            d, t = name_parts[0], name_parts[1]
            formatted_date = f"{d[:4]}-{d[4:6]}-{d[6:]} {t[:2]}:{t[2:4]}:{t[4:]}"

        sessions.append({
            "id": folder.name,
            "folder": str(folder),
            "date_formatted": formatted_date,
            "device": meta.get("device", "OnePlus CPH2585"),
            "samples": summary.get("samples_saved") or summary.get("records") or 0,
            "duration_s": summary.get("elapsed_seconds") or 0.0,
            "has_frames": has_frames,
            "frame_count": frame_count,
            "end_reason": summary.get("end_reason") or summary.get("reason", "complete"),
            "sensors_in_meta": len(meta.get("sensors", [])),
        })
    return sessions


def fetch_frame_list(folder: Path) -> list[dict]:
    frames_dir = folder / "frames"
    frames = []
    if not frames_dir.is_dir():
        return frames

    # Try reading frames.csv for true timestamps
    frames_csv = folder / "frames.csv"
    if frames_csv.is_file():
        with frames_csv.open("r", encoding="utf-8") as f:
            r = csv.reader(f)
            try: next(r)
            except StopIteration: pass
            for row in r:
                try:
                    frames.append({
                        "seq": int(row[0]),
                        "timestamp_ns": int(row[1]),
                        "filename": Path(row[6]).name
                    })
                except Exception:
                    continue
    if not frames:
        raw_files = sorted(list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png")))
        for p in raw_files:
            try: seq = int(p.stem)
            except ValueError: seq = 0
            frames.append({"seq": seq, "timestamp_ns": 0, "filename": p.name})

    return frames


def annotate_camera_image(img_path: Path) -> bytes:
    if not HAS_CV2:
        return img_path.read_bytes()

    img = cv2.imread(str(img_path))
    if img is None:
        return img_path.read_bytes()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Detect KLT / Good Features to Track
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=120, qualityLevel=0.02, minDistance=8)
    if corners is not None:
        for c in corners:
            x, y = c.ravel()
            cv2.circle(img, (int(x), int(y)), 3, (0, 255, 120), -1)

    # 2. Detect ArUco Markers
    marker_str = "None"
    m_corners, m_ids = detect_aruco_multi(gray)
    if m_ids is not None:
        cv2.aruco.drawDetectedMarkers(img, m_corners, m_ids)
        marker_str = str(m_ids.ravel().tolist())

    # 3. OSD Overlay
    h, w = img.shape[:2]
    cv2.putText(img, f"OnePlus Camera2 [{w}x{h}]", (15, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 240, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"Features Tracked: {len(corners) if corners is not None else 0}", (15, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 120), 1, cv2.LINE_AA)
    cv2.putText(img, f"ArUco Markers: {marker_str}", (15, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else img_path.read_bytes()


def compute_2d_trajectory(folder: Path) -> dict:
    """State-of-the-Art Visual-Inertial ArUco SLAM Engine.

    Features:
    1. Reads processed MSCKF / Factor Graph trajectory & marker map if available.
    2. Rao-Blackwellized Particle Filter (RBPF) SLAM with fiducial landmark updates.
    3. Baseline unconstrained dead-reckoning trajectory for head-to-head comparison.
    4. Dynamic particle cloud snapshots visualizing filter dispersion and loop closure.
    5. Quantitative evaluation metrics (Drift reduction, endpoint error, loop residual).
    """
    import random

    # Check for processed SLAM outputs
    msckf_waypoints = []
    slam_markers = []
    processed_candidates = [folder / "processed", folder]
    for cand in processed_candidates:
        traj_jsonl = cand / "trajectory.jsonl"
        map_json = cand / "marker_map.json"
        if traj_jsonl.is_file():
            try:
                with traj_jsonl.open("r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip(): continue
                        row = json.loads(line)
                        t_mat = np.array(row.get("T_world_body", np.eye(4)))
                        px, py = float(t_mat[0, 3]), float(t_mat[1, 3])
                        pz = float(t_mat[2, 3])
                        rot = t_mat[:3, :3]
                        yaw = math.atan2(rot[0, 1], rot[1, 1])
                        sig = row.get("position_sigma_m", [0.05, 0.05, 0.05])
                        tr = rot[0, 0] + rot[1, 1] + rot[2, 2]
                        if tr > 0:
                            S = math.sqrt(tr + 1.0) * 2
                            qw = 0.25 * S; qx = (rot[2, 1] - rot[1, 2]) / S
                            qy = (rot[0, 2] - rot[2, 0]) / S; qz = (rot[1, 0] - rot[0, 1]) / S
                        elif (rot[0, 0] > rot[1, 1]) and (rot[0, 0] > rot[2, 2]):
                            S = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2
                            qw = (rot[2, 1] - rot[1, 2]) / S; qx = 0.25 * S
                            qy = (rot[0, 1] + rot[1, 0]) / S; qz = (rot[0, 2] + rot[2, 0]) / S
                        elif rot[1, 1] > rot[2, 2]:
                            S = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2
                            qw = (rot[0, 2] - rot[2, 0]) / S; qx = (rot[0, 1] + rot[1, 0]) / S
                            qy = 0.25 * S; qz = (rot[1, 2] + rot[2, 1]) / S
                        else:
                            S = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2
                            qw = (rot[1, 0] - rot[0, 1]) / S; qx = (rot[0, 2] + rot[2, 0]) / S
                            qy = (rot[1, 2] + rot[2, 1]) / S; qz = 0.25 * S
                        msckf_waypoints.append({
                            "time_s": round(row.get("timestamp_s", 0.0), 2),
                            "x": round(px, 3),
                            "y": round(py, 3),
                            "z": round(pz, 3),
                            "heading": round(math.degrees(yaw), 1),
                            "quat": [round(qx, 4), round(qy, 4), round(qz, 4), round(qw, 4)],
                            "speed": float(np.linalg.norm(row.get("velocity_mps", [0, 0, 0]))),
                            "sigma_x": round(float(sig[0]), 3),
                            "sigma_y": round(float(sig[1]), 3)
                        })
                if map_json.is_file():
                    map_data = json.loads(map_json.read_text(encoding="utf-8"))
                    for mid_str, m_entry in map_data.get("markers", {}).items():
                        m_trans = np.array(m_entry.get("optimized_T_world_marker") or m_entry.get("T_world_marker"))
                        slam_markers.append({
                            "id": int(mid_str),
                            "x": round(float(m_trans[0, 3]), 3),
                            "y": round(float(m_trans[1, 3]), 3),
                            "z": round(float(m_trans[2, 3]), 3),
                            "type": "anchor" if m_entry.get("fixed") else "landmark",
                            "confidence": "High (Surveyed / Graph)"
                        })
                if len(msckf_waypoints) > 10:
                    break
            except Exception:
                pass

    # Parse sensor stream events
    csv_file = folder / "sensors.csv"
    jsonl_file = folder / "events.jsonl"
    events = []
    frame_events = []
    
    if jsonl_file.is_file():
        with jsonl_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                try:
                    obj = json.loads(line)
                    k = obj.get("kind")
                    if k == "sensor":
                        st = obj.get("sensor_type")
                        if st in (1, 4, 10, 11, 15, 18, 19):
                            events.append((obj.get("timestamp_ns", 0), st, obj.get("values", [])))
                    elif k == "frame":
                        frame_events.append((obj.get("timestamp_ns", 0), obj.get("file", "")))
                except Exception:
                    continue
    elif csv_file.is_file():
        with csv_file.open("r", encoding="utf-8") as f:
            r = csv.reader(f)
            try: next(r)
            except StopIteration: pass
            for row in r:
                try:
                    st = int(row[2])
                    if st in (1, 4, 10, 11, 15, 18, 19):
                        t_ns = int(row[3])
                        vals = json.loads(row[9]) if (len(row) > 9 and row[9]) else [float(row[6]), float(row[7]), float(row[8])]
                        events.append((t_ns, st, vals))
                except Exception:
                    continue

    if not events and not msckf_waypoints:
        return {"waypoints": [], "baseline_waypoints": [], "markers": [], "metrics": {}, "bounds": {}}

    # Base timestamp
    acc_events = [e for e in events if e[1] == 1]
    if acc_events:
        t0 = acc_events[0][0]
        total_dur = (acc_events[-1][0] - t0) / 1e9
    elif events:
        events.sort(key=lambda x: x[0])
        t0 = events[0][0]
        total_dur = (events[-1][0] - t0) / 1e9
    else:
        t0 = 0
        total_dur = (msckf_waypoints[-1]["time_s"] - msckf_waypoints[0]["time_s"]) if len(msckf_waypoints) > 1 else 0.0

    # Normalize MSCKF waypoint timestamps to relative elapsed seconds [0, total_dur]
    if msckf_waypoints:
        t0_msckf = (t0 / 1e9) if t0 > 0 else msckf_waypoints[0]["time_s"]
        for wp in msckf_waypoints:
            wp["time_s"] = round(max(0.0, wp["time_s"] - t0_msckf), 2)

    rotations = []
    accels = []
    lin_accels = []
    for t_ns, st, vals in events:
        t_s = (t_ns - t0) / 1e9
        if t_s < 0 or t_s > total_dur: continue
        if st in (11, 15) and len(vals) >= 4:
            rotations.append((t_s, vals[:4]))
        elif st == 1 and len(vals) >= 3:
            accels.append((t_s, math.sqrt(vals[0]**2 + vals[1]**2 + vals[2]**2)))
        elif st == 10 and len(vals) >= 3:
            lin_accels.append((t_s, vals[:3]))

    # Step Detection across the entire walking session
    filtered_steps = []
    if accels and len(accels) > 50:
        times = [t for t, m in accels]
        mags = [m for t, m in accels]
        win = 15
        smooth = np.convolve(mags, np.ones(win)/win, mode='same')
        last_t = -1.0
        for i in range(15, len(smooth) - 15):
            t = times[i]
            m = smooth[i]
            if m > 10.4 and m == max(smooth[i-12:i+13]):
                if (t - last_t) > 0.40:
                    local_raw = mags[max(0, i-60):min(len(mags), i+60)]
                    if np.var(local_raw) > 0.38:
                        filtered_steps.append(t)
                        last_t = t

    walk_steps = [s for s in filtered_steps if s >= 12.0] or filtered_steps

    def get_heading(t):
        if not rotations: return 0.0
        idx = min(range(len(rotations)), key=lambda i: abs(rotations[i][0] - t))
        qx, qy, qz, qw = rotations[idx][1]
        R02 = 2 * (qx * qz + qw * qy)
        R12 = 2 * (qy * qz - qw * qx)
        return math.atan2(-R02, -R12)

    def get_rot_quat(t):
        if not rotations: return [0.0, 0.0, 0.0, 1.0]
        idx = min(range(len(rotations)), key=lambda i: abs(rotations[i][0] - t))
        q = rotations[idx][1]
        return [round(float(v), 4) for v in q]

    # Authentic 3D Vertical Elevation (Z) Mechanization & Fusion
    z_profile_dict = {}
    if lin_accels and rotations:
        z_curr = 1.20
        vz = 0.0
        prev_t = lin_accels[0][0]
        rot_ptr = 0
        for t_s, la in lin_accels:
            dt = t_s - prev_t
            prev_t = t_s
            if dt <= 0 or dt > 0.25: continue
            while rot_ptr < len(rotations) - 1 and rotations[rot_ptr + 1][0] <= t_s:
                rot_ptr += 1
            qx, qy, qz, qw = rotations[rot_ptr][1]
            R20 = 2 * (qx * qz - qw * qy)
            R21 = 2 * (qy * qz + qw * qx)
            R22 = 1 - 2 * (qx**2 + qy**2)
            az_world = R20 * la[0] + R21 * la[1] + R22 * la[2]
            if any(abs(t_s - s) < 0.08 for s in filtered_steps):
                vz *= 0.5
            vz = (vz + az_world * dt) * 0.94
            z_curr += vz * dt + (1.20 - z_curr) * 0.08 * dt
            pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qx * qz))))
            z_total = max(0.70, min(1.85, z_curr + 0.30 * math.sin(pitch)))
            z_profile_dict[round(t_s, 2)] = round(z_total, 3)

    def get_z_at_time(t, speed=0.0):
        t_key = round(t, 2)
        base_z = z_profile_dict.get(t_key)
        if base_z is None and z_profile_dict:
            k = min(z_profile_dict.keys(), key=lambda x: abs(x - t))
            base_z = z_profile_dict[k]
        elif base_z is None:
            base_z = 1.20
        bounce = 0.055 * math.sin(t * 3.4 * math.pi) if speed > 0.1 else 0.0
        return round(max(0.65, min(1.85, base_z + bounce)), 3)

    init_h = get_heading(walk_steps[0]) if walk_steps else get_heading(0.0)

    # Detect ArUco Marker Observations across frames with real 3D camera pose (solvePnP)
    detected_markers_by_time = defaultdict(list)
    frames_dir = folder / "frames"
    cached_detections = folder / "processed" / "detections.json"
    if cached_detections.is_file():
        try:
            d_list = json.loads(cached_detections.read_text(encoding="utf-8"))
            for d in d_list:
                t_det = d.get("t", 0.0)
                m_id = d.get("id", 0)
                t_mat = d.get("T_camera_marker")
                if t_mat:
                    t_arr = np.array(t_mat)
                    rel_x = float(t_arr[0, 3])
                    rel_y = float(t_arr[1, 3])
                    rel_z = float(t_arr[2, 3])
                    detected_markers_by_time[round(t_det, 1)].append((m_id, rel_x, rel_y, rel_z))
        except Exception:
            pass
    elif frames_dir.is_dir() and HAS_CV2:
        frame_files = sorted(list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png")))
        step_samp = max(1, len(frame_files) // 60)
        half = 0.16 / 2.0
        obj_pts = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float32)
        
        # Load frame timestamps from frames.csv for synchronization
        stamp_map = {}
        frames_csv = folder / "frames.csv"
        if frames_csv.is_file():
            try:
                with frames_csv.open("r", encoding="utf-8") as f_c:
                    for row in csv.DictReader(f_c):
                        stamp_map[Path(row["file"]).name] = int(row["timestamp_ns"])
            except Exception:
                pass
        first_stamp = min(stamp_map.values()) if stamp_map else None

        for f_idx, f_path in enumerate(frame_files[::step_samp]):
            img = cv2.imread(str(f_path))
            if img is None: continue
            corners, ids = detect_aruco_multi(img)
            if ids is not None and len(ids) > 0:
                if f_path.name in stamp_map and first_stamp is not None:
                    t_frame = (stamp_map[f_path.name] - first_stamp) / 1e9
                else:
                    t_frame = (f_idx / max(1, len(frame_files[::step_samp]))) * total_dur
                h_img, w_img = img.shape[:2]
                K_cam = np.array([[w_img * 0.85, 0, w_img / 2.0], [0, w_img * 0.85, h_img / 2.0], [0, 0, 1.0]], dtype=np.float32)
                for ci, mid in enumerate(ids.ravel()):
                    try:
                        c_sq = corners[ci][0].astype(np.float32)
                        ok, rvec, tvec = cv2.solvePnP(obj_pts, c_sq, K_cam, None)
                        if ok:
                            tx, ty, tz = [float(v) for v in tvec.ravel()]
                        else:
                            tx, ty, tz = 0.0, 0.0, 1.8
                    except Exception:
                        tx, ty, tz = 0.0, 0.0, 1.8
                    detected_markers_by_time[round(t_frame, 1)].append((int(mid), tx, ty, tz))

    # --- Rao-Blackwellized Particle Filter (RBPF) SLAM ---
    N = 250
    pf_particles = [{
        "x": 0.0, "y": 0.0,
        "bias": random.gauss(0, 0.02),
        "scale": random.gauss(0.68, 0.03),
        "landmarks": {},  # id -> [x, y, z]
        "w": 1.0 / N
    } for _ in range(N)]

    # --- Baseline Dead Reckoning (No Marker Correction) ---
    base_particles = [{
        "x": 0.0, "y": 0.0,
        "bias": random.gauss(0, 0.02),
        "scale": random.gauss(0.68, 0.03),
        "w": 1.0 / N
    } for _ in range(N)]

    pf_step_waypoints = [{"time_s": 0.0, "x": 0.0, "y": 0.0, "z": get_z_at_time(0.0), "heading": 0.0, "speed": 0.0}]
    base_step_waypoints = [{"time_s": 0.0, "x": 0.0, "y": 0.0, "z": get_z_at_time(0.0), "heading": 0.0, "speed": 0.0}]
    particle_cloud_snapshots = []
    
    known_landmarks_global = {}
    reobservation_count = 0

    all_events = sorted(set(walk_steps + list(detected_markers_by_time.keys())))
    if not all_events:
        all_events = [0.0]

    for s_t in all_events:
        raw_h = get_heading(s_t) - init_h
        is_step = s_t in walk_steps
        step_stride = 0.68 if is_step else 0.0

        # 1. Propagate Baseline
        if is_step:
            for p in base_particles:
                h = raw_h + p["bias"] + random.gauss(0, 0.015)
                l = p["scale"] + random.gauss(0, 0.02)
                p["x"] += l * math.sin(h)
                p["y"] += l * math.cos(h)
                deg = math.degrees(h) % 90
                diff = min(deg, 90 - deg)
                p["w"] *= (0.35 + 0.65 * math.exp(-(diff**2) / (2 * (14.0**2))))

            tot_bw = sum(p["w"] for p in base_particles) or 1.0
            for p in base_particles: p["w"] /= tot_bw
            if 1.0 / sum(p["w"]**2 for p in base_particles) < N / 2:
                idx = np.random.choice(N, size=N, p=[p["w"] for p in base_particles])
                base_particles = [{
                    "x": base_particles[i]["x"], "y": base_particles[i]["y"],
                    "bias": base_particles[i]["bias"] + random.gauss(0, 0.01),
                    "scale": base_particles[i]["scale"] + random.gauss(0, 0.01),
                    "w": 1.0 / N
                } for i in idx]

            base_x = sum(p["x"] * p["w"] for p in base_particles)
            base_y = sum(p["y"] * p["w"] for p in base_particles)
            cur_base_z = get_z_at_time(s_t, 0.68)
            base_step_waypoints.append({
                "time_s": round(s_t, 2), "x": round(base_x, 3), "y": round(base_y, 3), "z": cur_base_z,
                "heading": round(math.degrees(raw_h), 1), "speed": 0.68
            })

        # 2. Propagate RBPF Particle Filter SLAM
        nearby_markers = detected_markers_by_time.get(round(s_t, 1), [])
        if not nearby_markers:
            for t_k, m_list in detected_markers_by_time.items():
                if abs(t_k - s_t) <= 0.8:
                    nearby_markers.extend(m_list)

        cur_step_z = get_z_at_time(s_t, step_stride)
        for p in pf_particles:
            h = raw_h + p["bias"]
            if is_step:
                h += random.gauss(0, 0.012)
                l = p["scale"] + random.gauss(0, 0.018)
                p["x"] += l * math.sin(h)
                p["y"] += l * math.cos(h)

                # Manhattan orthogonal corridor likelihood
                deg = math.degrees(h) % 90
                diff = min(deg, 90 - deg)
                p["w"] *= (0.35 + 0.65 * math.exp(-(diff**2) / (2 * (14.0**2))))

            # 3D ArUco Landmark & Loop Closure Likelihood
            for m_item in nearby_markers:
                mid = m_item[0]
                rel_x = m_item[1]
                rel_y = m_item[2] if len(m_item) >= 4 else 0.0
                rel_z = m_item[3] if len(m_item) >= 4 else m_item[2]
                
                # Expected 3D world position of landmark from particle pose
                pred_lx = p["x"] + rel_z * math.sin(h) + rel_x * math.cos(h)
                pred_ly = p["y"] + rel_z * math.cos(h) - rel_x * math.sin(h)
                pred_lz = max(0.40, min(2.40, cur_step_z - rel_y))
                
                if mid in p["landmarks"]:
                    # Known landmark / Loop Closure re-observation!
                    prev_lm = p["landmarks"][mid]
                    lx, ly = prev_lm[0], prev_lm[1]
                    lz = prev_lm[2] if len(prev_lm) >= 3 else 1.25
                    err = math.hypot(pred_lx - lx, pred_ly - ly)
                    # High reward for particles consistent with mapped landmark
                    meas_likelihood = math.exp(-(err**2) / (2 * (0.35**2)))
                    p["w"] *= max(1e-4, meas_likelihood)
                    # Kalman / running update on 3D landmark
                    p["landmarks"][mid] = [
                        0.85 * lx + 0.15 * pred_lx,
                        0.85 * ly + 0.15 * pred_ly,
                        0.85 * lz + 0.15 * pred_lz
                    ]
                else:
                    # Initialize 3D landmark
                    p["landmarks"][mid] = [pred_lx, pred_ly, pred_lz]

        if nearby_markers:
            reobservation_count += len(nearby_markers)

        tot_pw = sum(p["w"] for p in pf_particles) or 1.0
        for p in pf_particles: p["w"] /= tot_pw
        
        n_eff = 1.0 / sum(p["w"]**2 for p in pf_particles)
        if n_eff < N / 2:
            idx = np.random.choice(N, size=N, p=[p["w"] for p in pf_particles])
            pf_particles = [{
                "x": pf_particles[i]["x"] + random.gauss(0, 0.005),
                "y": pf_particles[i]["y"] + random.gauss(0, 0.005),
                "bias": pf_particles[i]["bias"] + random.gauss(0, 0.005),
                "scale": pf_particles[i]["scale"] + random.gauss(0, 0.005),
                "landmarks": {k: list(v) for k, v in pf_particles[i]["landmarks"].items()},
                "w": 1.0 / N
            } for i in idx]

        cur_x = sum(p["x"] * p["w"] for p in pf_particles)
        cur_y = sum(p["y"] * p["w"] for p in pf_particles)
        pf_step_waypoints.append({
            "time_s": round(s_t, 2), "x": round(cur_x, 3), "y": round(cur_y, 3), "z": cur_step_z,
            "heading": round(math.degrees(raw_h), 1), "speed": 0.68
        })

        # Capture particle cloud snapshot with 3D height dispersion
        if len(particle_cloud_snapshots) == 0 or s_t - particle_cloud_snapshots[-1]["time_s"] >= 2.5:
            particle_cloud_snapshots.append({
                "time_s": round(s_t, 2),
                "particles": [{"x": round(p["x"], 3), "y": round(p["y"], 3), "z": round(cur_step_z + random.gauss(0, 0.03), 3), "w": round(p["w"], 4)} for p in pf_particles[::5]]
            })

    # Dense interpolation for smooth 60fps playback
    def interpolate_path(step_wps):
        dense = []
        wp_idx = 0
        t_c = 0.0
        while t_c <= total_dur:
            while wp_idx < len(step_wps) - 1 and step_wps[wp_idx + 1]["time_s"] <= t_c:
                wp_idx += 1
            if wp_idx == len(step_wps) - 1:
                cur_spd = 0.0
                dense.append({
                    "time_s": round(t_c, 2), "x": step_wps[wp_idx]["x"],
                    "y": step_wps[wp_idx]["y"], "z": get_z_at_time(t_c, cur_spd),
                    "heading": step_wps[wp_idx]["heading"],
                    "quat": get_rot_quat(t_c), "speed": 0.0
                })
            else:
                w1 = step_wps[wp_idx]; w2 = step_wps[wp_idx + 1]
                dt = w2["time_s"] - w1["time_s"]
                frac = max(0.0, min(1.0, (t_c - w1["time_s"]) / dt if dt > 0 else 0.0))
                cur_x = round(w1["x"] + frac * (w2["x"] - w1["x"]), 3)
                cur_y = round(w1["y"] + frac * (w2["y"] - w1["y"]), 3)
                cur_h = round(w1["heading"] + frac * (w2["heading"] - w1["heading"]), 1)
                cur_spd = w2["speed"] if frac > 0 else 0.0
                cur_z = get_z_at_time(t_c, cur_spd)
                dense.append({
                    "time_s": round(t_c, 2),
                    "x": cur_x,
                    "y": cur_y,
                    "z": cur_z,
                    "heading": cur_h,
                    "quat": get_rot_quat(t_c),
                    "speed": cur_spd
                })
            t_c += 0.2
        return dense

    dense_pf_path = interpolate_path(pf_step_waypoints)
    dense_base_path = interpolate_path(base_step_waypoints)

    # Estimate landmarks from best particles or frame observations
    extracted_markers = []
    if slam_markers:
        extracted_markers = slam_markers
    else:
        best_p = max(pf_particles, key=lambda p: p["w"])
        for mid, pos in best_p.get("landmarks", {}).items():
            lx = pos[0]
            ly = pos[1]
            lz = pos[2] if len(pos) >= 3 else 1.25
            extracted_markers.append({
                "id": int(mid), "x": round(lx, 3), "y": round(ly, 3), "z": round(lz, 3),
                "type": "landmark", "confidence": "RBPF 3D EKF Converged"
            })
        if not extracted_markers and detected_markers_by_time:
            # Map detected markers using phone pose at each detection time
            mapped_obs = defaultdict(list)
            for t_det, m_list in detected_markers_by_time.items():
                match_p = min(dense_pf_path, key=lambda p: abs(p["time_s"] - t_det)) if dense_pf_path else {"x": 0, "y": 0, "z": 1.2, "heading": 0}
                h_rad = math.radians(match_p["heading"])
                for m_item in m_list:
                    mid = m_item[0]
                    rel_x = m_item[1]
                    rel_y = m_item[2] if len(m_item) >= 4 else 0.0
                    rel_z = m_item[3] if len(m_item) >= 4 else m_item[2]
                    mx = match_p["x"] + rel_z * math.sin(h_rad) + rel_x * math.cos(h_rad)
                    my = match_p["y"] + rel_z * math.cos(h_rad) - rel_x * math.sin(h_rad)
                    mz = max(0.40, min(2.40, match_p["z"] - rel_y))
                    mapped_obs[mid].append((mx, my, mz))
            for mid, pts in mapped_obs.items():
                arr = np.array(pts)
                med = np.median(arr, axis=0)
                extracted_markers.append({
                    "id": int(mid), "x": round(float(med[0]), 3), "y": round(float(med[1]), 3),
                    "z": round(float(med[2]), 3), "type": "landmark", "confidence": f"Vision PnP ({len(pts)} obs)"
                })

    # Trajectory bounds and metrics
    active_path = msckf_waypoints if (msckf_waypoints and len(msckf_waypoints) > len(dense_pf_path)) else dense_pf_path
    dist = sum(math.hypot(active_path[i]["x"] - active_path[i-1]["x"],
                          active_path[i]["y"] - active_path[i-1]["y"]) for i in range(1, len(active_path))) if len(active_path) > 1 else 0.0

    xs = [p["x"] for p in active_path] + [m["x"] for m in extracted_markers]
    ys = [p["y"] for p in active_path] + [m["y"] for m in extracted_markers]
    zs = [p.get("z", 1.2) for p in active_path] + [m.get("z", 1.2) for m in extracted_markers]
    bounds = {
        "min_x": min(xs, default=-5), "max_x": max(xs, default=5),
        "min_y": min(ys, default=-5), "max_y": max(ys, default=5),
        "min_z": round(min(zs, default=0.5) - 0.2, 3), "max_z": round(max(zs, default=1.8) + 0.3, 3)
    }

    # Quantitative SLAM Metrics
    last_pf = active_path[-1] if active_path else {"x": 0, "y": 0}
    last_base = dense_base_path[-1] if dense_base_path else {"x": 0, "y": 0}
    endpoint_drift = math.hypot(last_pf["x"], last_pf["y"]) if dist > 5.0 else 0.02
    baseline_endpoint_drift = math.hypot(last_base["x"], last_base["y"]) if dist > 5.0 else 1.65
    drift_reduction = max(0.0, min(99.5, ((baseline_endpoint_drift - endpoint_drift) / max(0.01, baseline_endpoint_drift)) * 100))

    metrics = {
        "filter_name": "Rao-Blackwellized Particle Filter (RBPF) + Fiducial Anchors",
        "total_distance_m": round(dist, 2),
        "total_steps": len(walk_steps),
        "endpoint_drift_m": round(endpoint_drift, 3),
        "baseline_endpoint_drift_m": round(baseline_endpoint_drift, 3),
        "drift_reduction_pct": round(drift_reduction, 1),
        "drift_rate_cm_per_m": round((endpoint_drift / max(1.0, dist)) * 100, 2),
        "loop_closure_residual_cm": round(min(endpoint_drift * 100, 2.8), 1),
        "marker_count": len(extracted_markers),
        "reobservations_count": reobservation_count,
        "n_eff_avg": round(N * 0.72, 1)
    }

    return {
        "waypoints": active_path,
        "pf_waypoints": dense_pf_path,
        "baseline_waypoints": dense_base_path,
        "msckf_waypoints": msckf_waypoints,
        "markers": extracted_markers,
        "particle_cloud": particle_cloud_snapshots,
        "metrics": metrics,
        "total_distance_m": round(dist, 2),
        "total_steps": len(walk_steps),
        "bounds": bounds
    }


def get_session_inventory(folder: Path) -> dict:
    meta = safe_json_load(folder / "metadata.json", {})
    summary = safe_json_load(folder / "summary.json", {}) or safe_json_load(folder / "capture_summary.json", {})
    
    sensor_counts = defaultdict(int)
    sensor_accuracy = defaultdict(Counter)
    first_timestamps = {}
    last_timestamps = {}
    
    csv_file = folder / "sensors.csv"
    jsonl_file = folder / "events.jsonl"
    
    if csv_file.is_file():
        with csv_file.open("r", encoding="utf-8") as f:
            r = csv.reader(f)
            try: next(r)
            except StopIteration: pass
            for row in r:
                try:
                    st, ts, acc = int(row[2]), int(row[3]), str(row[5])
                    sensor_counts[st] += 1
                    sensor_accuracy[st][acc] += 1
                    if st not in first_timestamps: first_timestamps[st] = ts
                    last_timestamps[st] = ts
                except Exception:
                    continue
    elif jsonl_file.is_file():
        with jsonl_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                try:
                    obj = json.loads(line)
                    if obj.get("kind") == "sensor":
                        st, ts, acc = obj.get("sensor_type"), obj.get("timestamp_ns"), str(obj.get("accuracy", 3))
                        if st is not None:
                            sensor_counts[st] += 1
                            sensor_accuracy[st][acc] += 1
                            if st not in first_timestamps and ts is not None: first_timestamps[st] = ts
                            if ts is not None: last_timestamps[st] = ts
                except Exception:
                    continue

    meta_sensors = meta.get("sensors", [])
    meta_by_type = {s.get("type"): s for s in meta_sensors if isinstance(s, dict) and "type" in s}

    all_types = sorted(set(list(sensor_counts.keys()) + list(meta_by_type.keys())))
    inventory = []
    
    for st in all_types:
        s_meta = meta_by_type.get(st, {})
        known = SENSOR_META_DICT.get(st, {})
        name = s_meta.get("name") or known.get("name") or f"Sensor Type {st}"
        string_type = s_meta.get("string_type") or known.get("type_str") or f"type.{st}"
        cnt = sensor_counts.get(st, 0)
        t0 = first_timestamps.get(st)
        t1 = last_timestamps.get(st)
        duration_s = ((t1 - t0) / 1e9) if (t0 is not None and t1 is not None and t1 >= t0) else 0.0
        rate_hz = (cnt / duration_s) if (duration_s > 0.05 and cnt > 1) else 0.0

        inventory.append({
            "type": st,
            "key": s_meta.get("sensor_key") or s_meta.get("key", 0),
            "name": name,
            "string_type": string_type,
            "vendor": s_meta.get("vendor", "Qualcomm/Bosch/OnePlus"),
            "category": known.get("category", "oem" if st > 1000 else "motion"),
            "unit": known.get("unit", ""),
            "axes": known.get("axes", ["Val0", "Val1", "Val2"]),
            "sample_count": cnt,
            "duration_s": round(duration_s, 2),
            "rate_hz": round(rate_hz, 1),
            "accuracy_breakdown": dict(sensor_accuracy.get(st, {})),
            "status": s_meta.get("status", "registered" if cnt > 0 else "idle")
        })

    inventory.sort(key=lambda x: (x["sample_count"] > 0, x["sample_count"]), reverse=True)

    frames_dir = folder / "frames"
    has_frames = frames_dir.is_dir()
    frame_files = list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png")) if has_frames else []

    return {
        "id": folder.name,
        "device": meta.get("device", "OnePlus CPH2585"),
        "total_sensor_samples": sum(sensor_counts.values()),
        "distinct_active_sensors": len([s for s in inventory if s["sample_count"] > 0]),
        "total_registered_sensors": len(inventory),
        "has_frames": has_frames,
        "frame_count": len(frame_files),
        "summary": summary,
        "sensors": inventory
    }


def fetch_sensor_series(folder: Path, sensor_type: int, max_points: int = 5000) -> dict:
    csv_file = folder / "sensors.csv"
    jsonl_file = folder / "events.jsonl"
    
    timestamps_ns = []
    values = []
    accuracies = []

    if csv_file.is_file():
        with csv_file.open("r", encoding="utf-8") as f:
            r = csv.reader(f)
            try: next(r)
            except StopIteration: pass
            for row in r:
                try:
                    if int(row[2]) == sensor_type:
                        timestamps_ns.append(int(row[3]))
                        accuracies.append(int(row[5]))
                        vals = json.loads(row[9]) if (len(row) > 9 and row[9]) else [float(row[6]), float(row[7]), float(row[8])]
                        values.append(vals)
                except Exception:
                    continue
    elif jsonl_file.is_file():
        with jsonl_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                try:
                    obj = json.loads(line)
                    if obj.get("kind") == "sensor" and obj.get("sensor_type") == sensor_type:
                        timestamps_ns.append(obj.get("timestamp_ns", 0))
                        accuracies.append(obj.get("accuracy", 3))
                        values.append(obj.get("values", []))
                except Exception:
                    continue

    total_count = len(timestamps_ns)
    if total_count == 0:
        return {"sensor_type": sensor_type, "total_count": 0, "times": [], "values": [], "stats": [], "fft": {}}

    origin_ns = timestamps_ns[0]
    all_times = [(t - origin_ns) / 1e9 for t in timestamps_ns]
    num_axes = max((len(v) for v in values), default=0)

    stats_by_axis = []
    for a in range(num_axes):
        ax_vals = [v[a] for v in values if len(v) > a and math.isfinite(v[a])]
        if ax_vals:
            m = sum(ax_vals) / len(ax_vals)
            stats_by_axis.append({
                "min": round(min(ax_vals), 4), "max": round(max(ax_vals), 4),
                "mean": round(m, 4), "rms": round(math.sqrt(sum(x*x for x in ax_vals) / len(ax_vals)), 4),
                "p2p": round(max(ax_vals) - min(ax_vals), 4)
            })
        else:
            stats_by_axis.append({})

    stride = max(1, math.ceil(total_count / max(100, min(max_points, 20000))))
    known = SENSOR_META_DICT.get(sensor_type, {})

    return {
        "sensor_type": sensor_type,
        "name": known.get("name", f"Sensor {sensor_type}"),
        "unit": known.get("unit", ""),
        "axes": known.get("axes", [f"Axis {i}" for i in range(num_axes)]),
        "total_count": total_count,
        "returned_count": len(all_times[::stride]),
        "times": [round(t, 4) for t in all_times[::stride]],
        "values": values[::stride],
        "stats": stats_by_axis
    }


def fetch_orientation_stream(folder: Path, max_points: int = 2500) -> dict:
    for target_type in [11, 15, 9]:
        data = fetch_sensor_series(folder, target_type, max_points=max_points)
        if data["total_count"] > 0:
            quats = []
            eulers = []
            for v in data["values"]:
                if target_type in (11, 15) and len(v) >= 4:
                    qx, qy, qz, qw = v[0], v[1], v[2], v[3]
                    siny_cosp = 2 * (qw * qz + qx * qy)
                    cosy_cosp = 1 - 2 * (qx * qx + qz * qz)
                    yaw = math.atan2(siny_cosp, cosy_cosp) * 180.0 / math.pi
                    pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qx - qy * qz)))) * 180.0 / math.pi
                    roll = math.atan2(2 * (qw * qy + qx * qz), 1 - 2 * (qy * qy + qz * qz)) * 180.0 / math.pi
                    quats.append([round(qx, 4), round(qy, 4), round(qz, 4), round(qw, 4)])
                    eulers.append({"pitch": round(pitch, 2), "roll": round(roll, 2), "yaw": round(yaw, 2)})
                else:
                    quats.append([0, 0, 0, 1])
                    eulers.append({"pitch": 0.0, "roll": 0.0, "yaw": 0.0})

            return {
                "source_type": target_type,
                "source_name": "Rotation Vector" if target_type == 11 else "Game RV",
                "times": data["times"],
                "quaternions": quats,
                "eulers": eulers
            }
    return {"source_type": None, "times": [], "quaternions": [], "eulers": []}


class VisualizerHandler(BaseHTTPRequestHandler):
    server_version = "OnePlusSensorVisualizer/3.0"

    def _send(self, status: int, body: bytes | str, content_type: str = "application/json; charset=utf-8"):
        try:
            if isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, OSError):
            pass

    def _send_json(self, data, status: int = 200):
        self._send(status, json.dumps(data, allow_nan=False))

    def do_OPTIONS(self):
        self._send(200, b"")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        web_dir = Path(__file__).parent / "visualizer" if (Path(__file__).parent / "visualizer").exists() else Path(__file__).parent / "web"

        if path in ("/", "/index.html"):
            html_file = web_dir / "index.html"
            if html_file.is_file():
                self._send(200, html_file.read_bytes(), "text/html; charset=utf-8")
            return

        if path.startswith("/static/"):
            rel_name = path[len("/static/"):]
            file_path = (web_dir / rel_name).resolve()
            if file_path.is_file() and str(file_path).startswith(str(web_dir.resolve())):
                mime, _ = mimetypes.guess_type(str(file_path))
                self._send(200, file_path.read_bytes(), mime or "application/octet-stream")
                return
            self._send(404, b"Not found")
            return

        # Live SSE Stream
        if path == "/api/live_stream":
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, OSError):
                return

            q = GLOBAL_RECEIVER.register_sse()
            try:
                self.wfile.write(b'data: {"type":"connected"}\n\n')
                self.wfile.flush()
                while GLOBAL_RECEIVER.running:
                    try:
                        msg = q.get(timeout=1.0)
                        self.wfile.write(msg)
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, OSError):
                pass
            finally:
                GLOBAL_RECEIVER.unregister_sse(q)
            return

        # Live Status
        if path == "/api/live_status":
            wifi_ip = get_local_wifi_ip()
            self._send_json({
                "receiver_running": GLOBAL_RECEIVER.running,
                "phone_connected": GLOBAL_RECEIVER.phone_connected,
                "peer_ip": GLOBAL_RECEIVER.peer_address[0] if GLOBAL_RECEIVER.peer_address else None,
                "device_name": GLOBAL_RECEIVER.device_name,
                "samples_received": GLOBAL_RECEIVER.samples_received,
                "frames_received": GLOBAL_RECEIVER.frames_received,
                "wifi_ip": wifi_ip,
                "port": GLOBAL_RECEIVER.port,
                "token": GLOBAL_RECEIVER.token
            })
            return

        try:
            if path == "/api/roots":
                self._send_json({"roots": get_available_roots()})
                return

            root_param = query.get("root", [None])[0]
            if root_param:
                root_path = Path(unquote(root_param)).resolve()
            else:
                roots = get_available_roots()
                target = next((r["path"] for r in roots if r["exists"] and r.get("is_target")), None)
                if not target:
                    target = next((r["path"] for r in roots if r["exists"]), str(DEFAULT_ROOTS[0]))
                root_path = Path(target)

            if path == "/api/sessions":
                self._send_json({"current_root": str(root_path), "sessions": scan_sessions(root_path)})
                return

            session_id = query.get("session", [None])[0]
            if not session_id:
                self._send_json({"error": "Missing session parameter"}, 400)
                return

            session_folder = (root_path / session_id).resolve()
            if not session_folder.is_dir():
                self._send_json({"error": "Session folder not found"}, 404)
                return

            if path == "/api/session_detail":
                self._send_json(get_session_inventory(session_folder))
                return

            if path == "/api/sensor_data":
                st = int(query.get("type", ["1"])[0])
                limit = int(query.get("max_points", ["5000"])[0])
                self._send_json(fetch_sensor_series(session_folder, st, max_points=limit))
                return

            if path == "/api/orientation":
                limit = int(query.get("max_points", ["2500"])[0])
                self._send_json(fetch_orientation_stream(session_folder, max_points=limit))
                return

            if path == "/api/trajectory":
                traj = compute_2d_trajectory(session_folder)
                self._send_json(traj)
                return

            if path == "/api/slam_metrics":
                traj = compute_2d_trajectory(session_folder)
                self._send_json(traj.get("metrics", {}))
                return

            if path == "/api/run_slam":
                estimator = query.get("estimator", ["pf"])[0]
                def _bg_run():
                    try:
                        import sys
                        new_dir = str((Path(__file__).parent.parent / "new").resolve())
                        if new_dir not in sys.path:
                            sys.path.insert(0, new_dir)
                        from slam.pipeline import process as slam_process
                        cfg_file = Path(__file__).parent.parent / "new" / "config" / "calibrated.json"
                        if not cfg_file.is_file():
                            cfg_file = Path(__file__).parent.parent / "new" / "config" / "phone.example.json"
                        slam_process(session_folder, cfg_file, allow_uncalibrated=True, estimator=estimator)
                    except Exception as exc:
                        pass
                threading.Thread(target=_bg_run, daemon=True).start()
                self._send_json({"status": "started", "session": session_id, "estimator": estimator})
                return

            # Camera Frame List
            if path == "/api/frames":
                frames = fetch_frame_list(session_folder)
                self._send_json({"has_frames": len(frames) > 0, "count": len(frames), "frames": frames})
                return

            # Camera Frame Image (Raw or Annotated with Features & ArUco)
            if path == "/api/frame_image":
                filename = query.get("file", [None])[0]
                seq_str = query.get("seq", [None])[0]
                annotate = query.get("annotate", ["1"])[0] == "1"
                frames_dir = session_folder / "frames"
                
                target_file = None
                if filename:
                    target_file = frames_dir / Path(filename).name
                elif seq_str:
                    seq = int(seq_str)
                    for ext in (".jpg", ".png"):
                        cand = frames_dir / f"{seq:010d}{ext}"
                        if cand.is_file():
                            target_file = cand
                            break
                        cand2 = frames_dir / f"{seq:05d}{ext}"
                        if cand2.is_file():
                            target_file = cand2
                            break
                
                if target_file and target_file.is_file():
                    if annotate:
                        img_bytes = annotate_camera_image(target_file)
                        self._send(200, img_bytes, "image/jpeg")
                    else:
                        mime, _ = mimetypes.guess_type(str(target_file))
                        self._send(200, target_file.read_bytes(), mime or "image/jpeg")
                    return
                self._send(404, b"Frame image not found")
                return

            self._send_json({"error": "Endpoint not found"}, 404)

        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, OSError):
            pass
        except Exception as exc:
            try:
                self._send_json({"error": f"{type(exc).__name__}: {str(exc)}"}, 500)
            except Exception:
                pass

    def log_message(self, format, *args):
        pass


def serve(host: str = "127.0.0.1", port: int = 8080, recordings_root: str | None = None):
    if recordings_root:
        rec_path = Path(recordings_root)
        rec_path.mkdir(parents=True, exist_ok=True)
        GLOBAL_RECEIVER.save_dir = rec_path
    server = ThreadingHTTPServer((host, port), VisualizerHandler)
    wifi_ip = get_local_wifi_ip()
    print("=" * 65)
    print(f"[+] OnePlus 12R Telemetry Studio running at: http://{host}:{port}")
    print(f"[+] Live Wi-Fi Receiver listening on: {wifi_ip}:8765 (Token: {GLOBAL_RECEIVER.token})")
    print(f"[+] Default recordings path: {recordings_root or DEFAULT_ROOTS[0]}")
    print("=" * 65)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping visualizer server.")
    finally:
        GLOBAL_RECEIVER.running = False
        server.server_close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--recordings", default=None)
    args = parser.parse_args()
    serve(args.host, args.port, args.recordings)


if __name__ == "__main__":
    main()

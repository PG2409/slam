"""
High-performance Wi-Fi TCP Sensor Stream Receiver.
Supports phone-laptop streaming, pairing token authentication, sensor time-series logging,
and live ArUco detection feedback.
"""

from __future__ import annotations
import argparse
import base64
import binascii
import csv
import hmac
import json
import math
from pathlib import Path
import secrets
import socket
import time
import uuid
from typing import Optional, Callable, Dict, Any

MAX_LINE = 4000000


def read_record(stream) -> Optional[Dict[str, Any]]:
    """Reads a single newline-delimited JSON record from byte stream."""
    line = stream.readline(MAX_LINE + 1)
    if not line:
        return None
    if len(line) > MAX_LINE or not line.endswith(b'\n'):
        raise ValueError('Oversized or incomplete JSON record')
    obj = json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(
        ValueError('Non-finite JSON number')))
    if not isinstance(obj, dict):
        raise ValueError('Record must be an object')
    return obj


def validate_sample(obj: dict):
    """Validates structure and types of incoming sensor sample."""
    for key in ('seq', 'timestamp_ns', 'sensor_key', 'sensor_type', 'accuracy'):
        if type(obj.get(key)) is not int:
            raise ValueError('Invalid integer field: ' + key)
    if obj['seq'] < 1 or obj['timestamp_ns'] < 0:
        raise ValueError('Negative timestamp or invalid sequence')
    values = obj.get('values')
    if not isinstance(values, list) or not 1 <= len(values) <= 64:
        raise ValueError('Invalid values array')
    if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v)) for v in values):
        raise ValueError('Invalid sensor value')


def decode_frame(obj: dict) -> bytes:
    """Decodes base64 frame payload and verifies image headers."""
    if type(obj.get('seq')) is not int or obj['seq'] < 1:
        raise ValueError('Invalid frame sequence')
    if type(obj.get('timestamp_ns')) is not int or obj['timestamp_ns'] < 0:
        raise ValueError('Invalid frame timestamp')
    width, height = obj.get('width'), obj.get('height')
    if (type(width) is not int or type(height) is not int or
            not 64 <= width <= 4096 or not 64 <= height <= 4096):
        raise ValueError('Invalid frame dimensions')
    fmt = obj.get('format')
    if fmt not in ('jpeg', 'png'):
        raise ValueError('Unsupported frame format')
    encoded = obj.get('image_b64')
    if not isinstance(encoded, str) or len(encoded) > 3500000:
        raise ValueError('Invalid frame payload')
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError('Invalid base64 frame') from exc
    if (len(data) > 2500000 or
            (fmt == 'jpeg' and not data.startswith(b'\xff\xd8')) or
            (fmt == 'png' and not data.startswith(b'\x89PNG\r\n\x1a\n'))):
        raise ValueError('Invalid image bytes')
    return data


def live_marker_detector():
    """Initializes OpenCV ArUco detector for live feedback."""
    try:
        import cv2
        import numpy as np
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        instance = cv2.aruco.ArucoDetector(dictionary)
    except (ImportError, AttributeError):
        return None

    def detect(data):
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return []
        _, ids, _ = instance.detectMarkers(image)
        return [] if ids is None else [int(value) for value in ids.ravel()]
    return detect


def record_connection(connection, address, token, output):
    """Handles an incoming authenticated streaming connection."""
    connection.settimeout(10)
    with connection.makefile('rb') as stream:
        hello = read_record(stream)
        if (not hello or hello.get('kind') != 'hello' or
                hello.get('protocol') != 'android-sensors-wifi-v1' or
                not hmac.compare_digest(str(hello.get('token', '')).encode(), token.encode())):
            connection.sendall(b'{"kind":"error","reason":"authentication/protocol"}\n')
            raise ValueError('Rejected token or protocol')
        session = str(uuid.UUID(hello['session_id']))
        sensors = hello.get('sensors')
        if not isinstance(sensors, list) or len(sensors) > 1000:
            raise ValueError('Invalid sensor inventory')
        folder = Path(output) / (time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:12])
        folder.mkdir(parents=True, exist_ok=False)
        metadata = {k: v for k, v in hello.items() if k != 'token'}
        metadata.update(session_id=session, peer_ip=address[0],
                        laptop_start_unix_ns=time.time_ns())
        (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        count = gaps = frames = 0
        previous_seq = None
        stats = {}
        reason = 'disconnect'
        last_phone_status = None
        start = last_print = time.monotonic()
        image_dir = folder / 'frames'
        image_dir.mkdir()
        live_detect = live_marker_detector()
        connection.sendall(b'{"kind":"ready"}\n')
        with (folder / 'sensors.csv').open('w', newline='', encoding='utf-8') as stream_out, \
             (folder / 'frames.csv').open('w', newline='', encoding='utf-8') as frame_stream, \
             (folder / 'events.jsonl').open('w', encoding='utf-8') as raw:
            table = csv.writer(stream_out)
            table.writerow(['seq', 'timestamp_ns', 'laptop_receive_unix_ns',
                            'sensor_key', 'sensor_type', 'accuracy',
                            'x', 'y', 'z', 'values_json'])
            frame_writer = csv.writer(frame_stream)
            frame_writer.writerow(['seq', 'timestamp_ns', 'laptop_receive_unix_ns',
                                  'width', 'height', 'format', 'file'])
            try:
                while True:
                    obj = read_record(stream)
                    if obj is None:
                        break
                    received = time.time_ns()
                    seq = obj.get('seq')
                    if seq is not None:
                        if previous_seq is not None and seq != previous_seq + 1:
                            gaps += 1
                        previous_seq = seq
                    kind = obj.get('kind')
                    if kind == 'sensor':
                        validate_sample(obj)
                        count += 1
                        key = str(obj['sensor_key'])
                        stat = stats.setdefault(key, {'sensor_type': obj['sensor_type'],
                                                      'count': 0, 'first_timestamp_ns': obj['timestamp_ns'],
                                                      'last_timestamp_ns': obj['timestamp_ns']})
                        stat['count'] += 1
                        stat['last_timestamp_ns'] = obj['timestamp_ns']
                        vals = obj['values']
                        xyz = [vals[i] if i < len(vals) else None for i in range(3)]
                        table.writerow([seq, obj['timestamp_ns'], obj['sensor_key'], obj['sensor_type'],
                                        received, obj['accuracy'], *xyz, json.dumps(vals)])
                    elif kind == 'frame':
                        data = decode_frame(obj)
                        frames += 1
                        extension = 'jpg' if obj['format'] == 'jpeg' else 'png'
                        filename = f'{seq:010d}.{extension}'
                        (image_dir / filename).write_bytes(data)
                        frame_writer.writerow([seq, obj['timestamp_ns'], received,
                                               obj['width'], obj['height'],
                                               obj['format'], 'frames/' + filename])
                        if live_detect is not None:
                            try:
                                ids = live_detect(data)
                            except Exception as exc:
                                ids = []
                            connection.sendall((json.dumps({'kind': 'markers', 'frame_seq': seq,
                                                            'ids': ids}) + '\n').encode('utf-8'))
                    elif kind in ('status', 'end'):
                        last_phone_status = obj
                    else:
                        raise ValueError('Unknown record kind')
                    event = {k: v for k, v in obj.items() if k != 'image_b64'}
                    raw.write(json.dumps({**event, 'laptop_receive_unix_ns': received}) + '\n')
                    if time.monotonic() - last_print >= 1:
                        raw.flush()
                        table.flush()
                        frame_table = frame_stream
                        frame_table.flush()
                        last_print = time.monotonic()
                    if kind == 'end':
                        reason = 'phone_stop'
                        break
            except (OSError, ValueError, KeyError) as exc:
                reason = str(exc)
            finally:
                for stat in stats.values():
                    duration = (stat['last_timestamp_ns'] - stat['first_timestamp_ns']) / 1e9
                    stat['measured_hz'] = (stat['count'] - 1) / duration if duration > 0 else None
                summary = {
                    'samples_saved': count,
                    'frames_saved': frames,
                    'sequence_gaps_within_connection': gaps,
                    'end_reason': reason,
                    'sensors': stats,
                    'last_phone_status': last_phone_status,
                    'elapsed_seconds': time.monotonic() - start
                }
                (folder / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        return folder


def receive(connection, token, root, on_status=print, stop=None):
    """Alternative receiver supporting dataset.Store integration."""
    from data_collection.dataset import Store, PROTOCOL
    import cv2
    connection.settimeout(10)
    store = None
    with connection.makefile('rb') as stream:
        hello = read_record(stream)
        if not hello or hello.get('protocol') != PROTOCOL or not hmac.compare_digest(str(hello.get('token', '')).encode(), token.encode()):
            connection.sendall(b'{"kind":"error","reason":"pairing rejected"}\n')
            raise ValueError('Pairing rejected')
        store = Store(root, hello)
        connection.sendall(b'{"kind":"ready"}\n')
        on_status('Recording to ' + str(store.folder))
        detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250))
        frames = 0
        last = time.monotonic()
        reason = 'disconnected'
        sensor_times = {}
        try:
            while (record := read_record(stream)) is not None:
                if stop is not None and stop.is_set():
                    reason = 'receiver_stopped'
                    break
                saved = store.append(record)
                if saved['kind'] == 'sensor':
                    sensor_times[str(saved['sensor_type'])] = time.monotonic()
                if saved['kind'] == 'frame':
                    frames += 1
                    image = cv2.imread(str(store.folder / saved['file']), cv2.IMREAD_GRAYSCALE)
                    _, ids, _ = detector.detectMarkers(image)
                    feedback = {
                        'kind': 'markers',
                        'ids': [] if ids is None else ids.ravel().tolist(),
                        'frames_saved': frames,
                        'sequence_gaps': store.gaps,
                        'imu_recent': all(time.monotonic() - sensor_times.get(k, -1e20) < 0.2 for k in ('1', '4'))
                    }
                    connection.sendall((json.dumps(feedback) + '\n').encode())
                if time.monotonic() - last >= 1:
                    on_status(f'Records {store.count}; frames {frames}; network gaps {store.gaps}')
                    last = time.monotonic()
                if saved['kind'] == 'end':
                    reason = 'phone_stop'
                    break
        finally:
            store.close(reason)
            on_status('Saved ' + str(store.folder))
    return store.folder


def serve(host: str, port: int, token: str, root: str, on_status=print, stop=None):
    """Starts TCP listener accepting streaming connections."""
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen(1)
        server.settimeout(1)
        on_status(f'Listening on {host}:{port}; pairing token: {token}')
        while stop is None or not stop.is_set():
            try:
                connection, address = server.accept()
            except socket.timeout:
                continue
            with connection:
                try:
                    receive(connection, token, root, on_status, stop)
                except (ValueError, OSError, KeyError) as exc:
                    on_status('Connection stopped: ' + str(exc))

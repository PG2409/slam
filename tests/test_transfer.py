"""Real loopback TCP tests; no Android hardware is simulated as validated."""
import csv
import base64
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest

from data_collection.receiver import record_connection
from data_collection.simulate_phone import simulate, send


class TransferTests(unittest.TestCase):
    def run_server(self, client, expected_error=False):
        with tempfile.TemporaryDirectory() as tmp, socket.socket() as server:
            server.bind(('127.0.0.1', 0))
            server.listen()
            server.settimeout(5)
            errors = []
            def worker():
                try:
                    conn, addr = server.accept()
                    with conn:
                        record_connection(conn, addr, 'test-token', tmp)
                except Exception as exc:
                    errors.append(exc)
            thread = threading.Thread(target=worker)
            thread.start()
            client(server.getsockname()[1])
            thread.join(10)
            self.assertFalse(thread.is_alive())
            if expected_error:
                self.assertTrue(errors)
                self.assertEqual(list(Path(tmp).iterdir()), [])
                return
            self.assertEqual(errors, [])
            folder, = Path(tmp).iterdir()
            with (folder / 'sensors.csv').open() as table:
                rows = list(csv.DictReader(table))
            return (json.loads((folder / 'summary.json').read_text()), rows,
                    (folder / 'metadata.json').read_text())

    def test_full_transfer(self):
        summary, rows, meta = self.run_server(lambda port: simulate(
            '127.0.0.1', port, 'test-token', 20))
        self.assertEqual(summary['samples_saved'], 20)
        self.assertEqual(len(rows), 20)
        self.assertEqual(summary['end_reason'], 'phone_stop')
        self.assertAlmostEqual(summary['sensors']['1']['measured_hz'], 100)
        self.assertNotIn('test-token', meta)

    def test_wrong_token(self):
        def client(port):
            with socket.create_connection(('127.0.0.1', port)) as sock:
                send(sock, {'kind': 'hello', 'protocol': 'android-sensors-wifi-v1', 'token': 'bad'})
                self.assertIn(b'error', sock.recv(1024))
        self.run_server(client, expected_error=True)

    def test_camera_frame_and_marker_feedback(self):
        import cv2
        import numpy as np
        import uuid
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        marker = cv2.aruco.generateImageMarker(dictionary, 7, 160)
        image = np.full((240, 320), 255, np.uint8)
        image[40:200, 80:240] = marker
        ok, encoded = cv2.imencode('.png', image)
        self.assertTrue(ok)

        def client(port):
            with socket.create_connection(('127.0.0.1', port)) as sock:
                send(sock, {'kind': 'hello', 'protocol': 'android-sensors-wifi-v1',
                            'token': 'test-token', 'session_id': str(uuid.uuid4()),
                            'sensors': []})
                with sock.makefile('rb') as stream:
                    self.assertEqual(json.loads(stream.readline())['kind'], 'ready')
                    send(sock, {'kind': 'frame', 'seq': 1, 'timestamp_ns': 123456,
                                'width': 320, 'height': 240, 'format': 'png',
                                'image_b64': base64.b64encode(encoded.tobytes()).decode()})
                    feedback = json.loads(stream.readline())
                    self.assertEqual(feedback['ids'], [7])
                    send(sock, {'kind': 'end'})

        summary, _, _ = self.run_server(client)
        self.assertEqual(summary['frames_saved'], 1)

    def test_fragmentation_gap_and_disconnect(self):
        import uuid
        def client(port):
            with socket.create_connection(('127.0.0.1', port)) as sock:
                hello = {'kind': 'hello', 'protocol': 'android-sensors-wifi-v1',
                         'token': 'test-token', 'session_id': str(uuid.uuid4()), 'sensors': []}
                wire = (json.dumps(hello) + '\n').encode()
                for byte in wire:
                    sock.sendall(bytes([byte]))
                self.assertIn(b'ready', sock.recv(1024))
                for seq in (1, 3):
                    send(sock, {'kind': 'sensor', 'seq': seq, 'sensor_key': 1,
                                'sensor_type': 1, 'timestamp_ns': seq * 10000000,
                                'accuracy': 3, 'values': [1, 2, 3]})
                sock.sendall(b'{"kind":')
        summary, rows, _ = self.run_server(client)
        self.assertEqual(len(rows), 2)
        self.assertEqual(summary['sequence_gaps_within_connection'], 1)
        self.assertIn('incomplete', summary['end_reason'])


if __name__ == '__main__':
    unittest.main()

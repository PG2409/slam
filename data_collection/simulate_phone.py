"""Synthetic data only: test the receiver without an Android phone."""
import argparse
import json
import socket
import time
import uuid


def send(sock, obj):
    sock.sendall((json.dumps(obj) + '\n').encode())


def simulate(host, port, token, samples=200):
    with socket.create_connection((host, port), timeout=5) as sock:
        send(sock, {'kind': 'hello', 'protocol': 'android-sensors-wifi-v1',
                    'session_id': str(uuid.uuid4()), 'token': token,
                    'device': 'SIMULATED PHONE - NOT REAL SENSOR DATA',
                    'sensors': [{'sensor_key': 1, 'type': 1, 'name': 'Synthetic accelerometer'}]})
        with sock.makefile('rb') as stream:
            if json.loads(stream.readline()).get('kind') != 'ready':
                raise RuntimeError('Receiver rejected connection')
        origin = time.monotonic_ns()
        for i in range(samples):
            send(sock, {'kind': 'sensor', 'seq': i + 1, 'sensor_key': 1,
                        'sensor_type': 1, 'timestamp_ns': origin + i * 10000000,
                        'accuracy': 3, 'values': [0.01, 0.02, 9.81]})
            time.sleep(0.01)
        send(sock, {'kind': 'end', 'observed': samples, 'sent_to_socket': samples,
                    'queue_dropped': 0, 'not_connected': 0})
    print(f'Sent {samples} SYNTHETIC samples.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--token', required=True)
    parser.add_argument('--samples', type=int, default=200)
    args = parser.parse_args()
    simulate(args.host, args.port, args.token, args.samples)

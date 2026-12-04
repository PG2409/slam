"""Android Wi-Fi sensor sender. Build as an APK; see ../README.md."""
import ipaddress
import base64
import io
import json
import math
import queue
import select
import socket
import threading
import time
import uuid

from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput
from kivy.uix.camera import Camera
from kivy.core.image import Image as CoreImage
from kivy.utils import platform

if platform != 'android':
    raise SystemExit('Build this source as an Android APK; run it on the phone.')

from jnius import PythonJavaClass, autoclass, cast, java_method

Activity = autoclass('org.kivy.android.PythonActivity')
Context = autoclass('android.content.Context')
Sensor = autoclass('android.hardware.Sensor')
SystemClock = autoclass('android.os.SystemClock')
Build = autoclass('android.os.Build')
AndroidCamera = autoclass('android.hardware.Camera')
CameraInfo = autoclass('android.hardware.Camera$CameraInfo')
from android.permissions import Permission, check_permission, request_permissions

PORT = 8765
PERIOD_US = 10000  # Request 100 Hz. Actual rates depend on hardware/Android.
FRAME_PERIOD = 0.25  # Camera frames are intentionally bounded for Wi-Fi transfer.


class Listener(PythonJavaClass):
    __javainterfaces__ = ['android/hardware/SensorEventListener']
    __javacontext__ = 'app'

    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    @java_method('(Landroid/hardware/SensorEvent;)V')
    def onSensorChanged(self, event):
        # Android reuses event objects: copy the values inside the callback.
        try:
            values = [float(v) for v in event.values]
            self.owner.capture({
                'kind': 'sensor',
                'sensor_key': int(event.sensor.getId()),
                'sensor_type': int(event.sensor.getType()),
                'timestamp_ns': int(event.timestamp),
                'accuracy': int(event.accuracy),
                'values': [v if math.isfinite(v) else None for v in values],
            })
        except Exception as exc:
            self.owner.callback_error = str(exc)

    @java_method('(Landroid/hardware/Sensor;I)V')
    def onAccuracyChanged(self, sensor, accuracy):
        pass  # Accuracy is attached to every sample.


class SensorStreamer(App):
    def build(self):
        Window.keep_screen_on = True
        self.manager = cast('android.hardware.SensorManager',
                            Activity.mActivity.getSystemService(Context.SENSOR_SERVICE))
        self.listener = Listener(self)  # Keep a strong reference to the proxy.
        self.lock = threading.Lock()
        self.worker = None
        self.running = False
        self.connected = False
        self.note = 'Enter laptop Wi-Fi IPv4 address and pairing token.'
        self.callback_error = ''
        self.rows = []
        self.seq = self.dropped = self.not_connected = self.sent = 0
        self.active = 0
        self.frames = 0
        self.marker_ids = []
        self.camera = None
        self.camera_index = 0
        root = BoxLayout(orientation='vertical', padding=20, spacing=12)
        self.label = Label(text=self.note, halign='left', valign='middle')
        self.label.bind(size=lambda obj, size: setattr(obj, 'text_size', size))
        root.add_widget(self.label)
        self.host_input = TextInput(hint_text='Laptop Wi-Fi IPv4, e.g. 192.168.1.10',
                                    multiline=False, size_hint_y=None, height=55)
        self.token_input = TextInput(hint_text='Token shown by laptop receiver',
                                     multiline=False, size_hint_y=None, height=55)
        root.add_widget(self.host_input)
        root.add_widget(self.token_input)
        self.root_layout = root
        self.camera_slot = BoxLayout(size_hint_y=0.45)
        root.add_widget(self.camera_slot)
        start = Button(text='Start sensors', size_hint_y=None, height=65)
        start.bind(on_release=self.start_capture)
        stop = Button(text='Stop', size_hint_y=None, height=65)
        stop.bind(on_release=self.stop_capture)
        root.add_widget(start)
        root.add_widget(stop)
        Clock.schedule_interval(self.refresh, 0.5)
        Clock.schedule_interval(self.capture_frame, FRAME_PERIOD)
        return root

    def choose_rear_camera(self):
        try:
            for index in range(int(AndroidCamera.getNumberOfCameras())):
                info = CameraInfo()
                AndroidCamera.getCameraInfo(index, info)
                if info.facing == CameraInfo.CAMERA_FACING_BACK:
                    return index
        except Exception:
            pass
        return 0

    def start_capture(self, *_):
        if self.running:
            return
        if self.worker and self.worker.is_alive():
            self.note = 'Stopping previous session; tap Start again shortly.'
            return
        try:
            self.host = str(ipaddress.IPv4Address(self.host_input.text.strip()))
            if self.host in ('0.0.0.0', '127.0.0.1'):
                raise ValueError('Use the laptop Wi-Fi IPv4 address.')
        except ValueError:
            self.note = 'Enter the laptop Wi-Fi IPv4 address from ipconfig.'
            return
        self.token = self.token_input.text.strip()
        if not self.token:
            self.note = 'Enter the token printed by the laptop receiver.'
            return
        if not check_permission(Permission.CAMERA):
            request_permissions([Permission.CAMERA])
            self.note = 'Allow camera permission, then tap Start again.'
            return
        self.camera_index = self.choose_rear_camera()
        self.session = str(uuid.uuid4())
        self.stop_event = threading.Event()
        self.outbox = queue.Queue(maxsize=20000)
        self.seq = self.dropped = self.not_connected = self.sent = 0
        self.callback_error = ''
        self.rows = []
        self.active = 0
        self.frames = 0
        self.marker_ids = []
        self.running = True
        self.connected = False
        try:
            if self.camera is None:
                self.camera = Camera(index=self.camera_index, resolution=(640, 480), play=False)
                self.camera_slot.add_widget(self.camera)
            self.camera.play = True
        except Exception as exc:
            self.running = False
            if self.camera is not None:
                try:
                    self.camera.play = False
                    self.camera_slot.remove_widget(self.camera)
                except Exception:
                    pass
                self.camera = None
            self.note = 'Camera unavailable: ' + str(exc)
            return
        sensors = self.manager.getSensorList(Sensor.TYPE_ALL)
        for i in range(sensors.size()):
            sensor = sensors.get(i)
            row = {
                'sensor_key': int(sensor.getId()),
                'type': int(sensor.getType()),
                'string_type': str(sensor.getStringType()),
                'name': str(sensor.getName()),
                'vendor': str(sensor.getVendor()),
                'version': int(sensor.getVersion()),
                'reporting_mode': int(sensor.getReportingMode()),
                'wake_up': bool(sensor.isWakeUpSensor()),
                'min_delay_us': int(sensor.getMinDelay()),
                'resolution': float(sensor.getResolution()),
                'maximum_range': float(sensor.getMaximumRange()),
                'requested_period_us': PERIOD_US,
            }
            # TriggerEventListener is a Java abstract class, not an interface.
            # This Python-only version explicitly reports one-shot omissions.
            if row['reporting_mode'] == Sensor.REPORTING_MODE_ONE_SHOT:
                row['status'] = 'skipped: one-shot sensor requires trigger bridge'
            else:
                try:
                    ok = self.manager.registerListener(self.listener, sensor, PERIOD_US)
                    row['status'] = 'registered' if ok else 'registration refused'
                    self.active += int(bool(ok))
                except Exception as exc:
                    row['status'] = 'unavailable: ' + str(exc)
            self.rows.append(row)
        self.note = 'Connecting to laptop over Wi-Fi...' 
        self.worker = threading.Thread(target=self.serve, daemon=True)
        self.worker.start()

    def capture_frame(self, _):
        # Runs on Kivy's graphics thread. Timestamp is the readout time, not the
        # hardware exposure time; this uncertainty is recorded in metadata.
        if not self.running or not self.connected or self.camera is None:
            return
        texture = self.camera.texture
        if texture is None:
            return
        readout_ns = int(SystemClock.elapsedRealtimeNanos())
        try:
            output = io.BytesIO()
            image = CoreImage(texture)
            fmt = 'jpeg'
            try:
                image.save(output, fmt='jpg')
                if not output.getvalue().startswith(b'\xff\xd8'):
                    raise ValueError('JPEG encoder unavailable')
            except Exception:
                fmt = 'png'
                output = io.BytesIO()
                image.save(output, fmt='png')
            payload = output.getvalue()
            if not payload or len(payload) > 2500000:
                raise ValueError('Frame exceeds 2.5 MB limit')
            self.capture({
                'kind': 'frame',
                'timestamp_ns': readout_ns,
                'width': int(texture.width), 'height': int(texture.height),
                'format': fmt, 'image_b64': base64.b64encode(payload).decode('ascii'),
            })
            self.frames += 1
        except Exception as exc:
            self.callback_error = 'Camera frame: ' + str(exc)

    def capture(self, sample):
        with self.lock:
            if not self.running:
                return
            self.seq += 1
            sample['seq'] = self.seq
            if not self.connected:
                self.not_connected += 1
                return
            try:
                self.outbox.put_nowait(sample)
            except queue.Full:
                self.dropped += 1

    def stats(self):
        with self.lock:
            return {'observed': self.seq, 'sent_to_socket': self.sent,
                    'queue_dropped': self.dropped,
                    'not_connected': self.not_connected,
                    'queue_size': self.outbox.qsize()}

    @staticmethod
    def send(connection, packet):
        wire = json.dumps(packet, separators=(',', ':'), allow_nan=False) + '\n'
        connection.sendall(wire.encode('utf-8'))

    def serve(self):
        # One worker owns the socket. Callbacks never block on network I/O.
        while not self.stop_event.is_set():
            try:
                with socket.create_connection((self.host, PORT), timeout=3) as connection:
                    connection.settimeout(3)
                    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.send(connection, {
                        'kind': 'hello', 'protocol': 'android-sensors-wifi-v1',
                        'token': self.token, 'session_id': self.session,
                        'device': str(Build.MANUFACTURER) + ' ' + str(Build.MODEL),
                        'timebase': 'Android elapsedRealtimeNanos; not Unix time',
                        'phone_elapsed_ns': int(SystemClock.elapsedRealtimeNanos()),
                        'phone_unix_ns': time.time_ns(),
                        'coordinates': 'Android device frame; no screen-rotation remap',
                        'camera_timestamp': 'elapsedRealtimeNanos at Kivy texture readout; exposure latency uncalibrated',
                        'camera_index': self.camera_index,
                        'sensors': self.rows,
                    })
                    # Read exactly one bounded response; no other server data follows.
                    response = bytearray()
                    while not response.endswith(b'\n'):
                        part = connection.recv(1)
                        if not part or len(response) >= 4096:
                            raise OSError('Invalid receiver handshake')
                        response.extend(part)
                    if json.loads(response).get('kind') != 'ready':
                        raise OSError('Receiver rejected token or protocol')
                    with self.lock:
                        self.connected = not self.stop_event.is_set()
                    self.note = 'Connected: streaming over Wi-Fi.'
                    last_status = time.monotonic()
                    incoming = bytearray()
                    while not self.stop_event.is_set():
                        try:
                            sample = self.outbox.get(timeout=0.2)
                        except queue.Empty:
                            sample = None
                        if sample is not None:
                            self.send(connection, sample)
                            with self.lock:
                                self.sent += 1
                        if select.select([connection], [], [], 0)[0]:
                            part = connection.recv(4096)
                            if not part:
                                raise OSError('Receiver disconnected')
                            incoming.extend(part)
                            if len(incoming) > 16384:
                                raise OSError('Oversized receiver feedback')
                            while b'\n' in incoming:
                                line, _, remainder = incoming.partition(b'\n')
                                incoming = bytearray(remainder)
                                feedback = json.loads(line)
                                if feedback.get('kind') == 'markers':
                                    self.marker_ids = feedback.get('ids', [])
                        if time.monotonic() - last_status >= 1:
                            self.send(connection, {'kind': 'status', **self.stats()})
                            last_status = time.monotonic()
                    # Stop acquisition first, then drain queued events while connected.
                    while not self.outbox.empty():
                        sample = self.outbox.get_nowait()
                        self.send(connection, sample)
                        with self.lock:
                            self.sent += 1
                    self.send(connection, {'kind': 'end', **self.stats()})
            except (OSError, ValueError) as exc:
                if not self.stop_event.is_set():
                    self.note = 'Retrying in 2 seconds: ' + str(exc)
            finally:
                with self.lock:
                    self.connected = False
                    while True:
                        try:
                            self.outbox.get_nowait()
                            self.dropped += 1
                        except queue.Empty:
                            break
            self.stop_event.wait(2)

    def stop_capture(self, *_):
        if not self.running:
            return
        with self.lock:
            self.running = False
            self.connected = False
        self.manager.unregisterListener(self.listener)
        if self.camera is not None:
            self.camera.play = False
        self.stop_event.set()
        if not self.note.startswith('Server error:'):
            self.note = 'Stopped. Tap Start for a new session.'

    def refresh(self, _):
        self.label.text = (
            'Wi-Fi Sensor Streamer\n\n' + self.note +
            f'\n\nRegistered sensors: {self.active}/{len(self.rows)}'
            f'\nObserved events: {self.seq}'
            f'\nCamera frames: {self.frames}'
            f'\nArUco IDs (laptop): {self.marker_ids or "none"}'
            f'\nCamera: {"ready" if self.camera and self.camera.texture else "waiting"}'
            f'\nSent to socket: {self.sent}'
            f'\nQueue drops: {self.dropped}'
            f'\nEvents while disconnected: {self.not_connected}'
            '\n\nKeep this app open while recording.'
            '\nArUco detection and trajectory processing run on the laptop.'
            + ('\nCallback error: ' + self.callback_error if self.callback_error else '')
        )

    def on_pause(self):
        self.stop_capture()
        return True

    def on_stop(self):
        self.stop_capture()


if __name__ == '__main__':
    SensorStreamer().run()

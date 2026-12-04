"""Generated images verify the ArUco and trajectory pipeline without phone hardware."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

from processing.process import process, load_gyro, gyro_delta
from evaluation.evaluate import evaluate
from data_collection.receiver import decode_frame


class ProcessingTests(unittest.TestCase):
    def test_only_one_gyro_stream_is_integrated(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            folder = Path(tmp)
            with (folder / 'sensors.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['sensor_type', 'sensor_key', 'timestamp_ns', 'x', 'y', 'z'])
                for stamp in (0, 50000000, 100000000):
                    writer.writerow([4, 7, stamp, 0, 0, 1])
                    writer.writerow([4, 8, stamp, 0, 0, 1])
            key, stamps, values = load_gyro(folder)
            self.assertEqual(key, 7)
            self.assertEqual(len(stamps), 3)
            rotation, integrated = gyro_delta(stamps, values, 0, 100000000)
            self.assertGreater(integrated, 0)
            angle = np.arctan2(rotation[1, 0], rotation[0, 0])
            self.assertAlmostEqual(abs(angle), 0.1, places=3)

    def test_frame_validation(self):
        import base64
        image = b'\x89PNG\r\n\x1a\nexample'
        frame = {'seq': 1, 'timestamp_ns': 123, 'width': 640, 'height': 480,
                 'format': 'png', 'image_b64': base64.b64encode(image).decode()}
        self.assertEqual(decode_frame(frame), image)
        frame['image_b64'] = 'bad$'
        with self.assertRaises(ValueError):
            decode_frame(frame)

    def test_marker_map_and_trajectory(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            folder = Path(tmp)
            (folder / 'frames').mkdir()
            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
            marker = cv2.aruco.generateImageMarker(dictionary, 7, 160)
            frames = []
            for seq, x in enumerate((190, 195, 200), 1):
                image = np.full((480, 640, 3), 255, np.uint8)
                image[160:320, x:x+160] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
                filename = f'frames/{seq}.png'
                self.assertTrue(cv2.imwrite(str(folder / filename), image))
                frames.append({'seq': seq, 'timestamp_ns': seq * 250000000,
                               'width': 640, 'height': 480, 'format': 'png',
                               'file': filename})
            with (folder / 'frames.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=frames[0])
                writer.writeheader()
                writer.writerows(frames)
            calibration = {'camera_matrix': [[600, 0, 320], [0, 600, 240], [0, 0, 1]],
                           'distortion': [0, 0, 0, 0, 0],
                           'image_width': 640, 'image_height': 480}
            calibration_path = folder / 'calibration.json'
            calibration_path.write_text(json.dumps(calibration))
            output, metrics = process(folder, calibration_path, 0.12)
            self.assertEqual(metrics['frames'], 3)
            self.assertEqual(metrics['unique_markers'], 1)
            self.assertEqual(metrics['frames_with_markers'], 3)
            marker_map = json.loads((output / 'marker_map.json').read_text())
            self.assertIn('7', marker_map['markers'])
            self.assertTrue((output / 'trajectory.csv').exists())
            truth = folder / 'truth.csv'
            with truth.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['timestamp_ns', 'x_m', 'y_m', 'z_m'])
                writer.writerow([250000000, 0, 0, 0])
                writer.writerow([750000000, 0, 0, 0])
            scores = evaluate(output / 'trajectory.csv', truth)
            self.assertEqual(scores['matched_frames'], 3)
            self.assertIn('rmse_position_m', scores['marker_corrected'])


if __name__ == '__main__':
    unittest.main()

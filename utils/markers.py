"""
Printable ArUco Marker Generation Module.
Supports both SVG vector printable sheets (with exact mm margins)
and high-resolution bordered PNG markers with course labels.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np


def generate(output: str | Path, count: int = 8, size_mm: float = 120.0):
    """Generates printable vector SVG ArUco sheets with explicit physical black-border size."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    for ident in range(count):
        marker = cv2.aruco.generateImageMarker(dictionary, ident, 8)
        cells = []
        unit = size_mm / 8
        left = (210 - size_mm) / 2
        top = 40
        for row in range(8):
            for col in range(8):
                if marker[row, col] == 0:
                    cells.append(f'<rect x="{left+col*unit}" y="{top+row*unit}" width="{unit}" height="{unit}"/>')
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">'
            f'<rect width="210" height="297" fill="white"/>'
            f'<g fill="black">{"".join(cells)}</g>'
            f'<text x="105" y="{top+size_mm+15}" text-anchor="middle" font-size="6">ArUco 6x6/250 • ID {ident} • {size_mm} mm black border</text>'
            f'<text x="105" y="{top+size_mm+25}" text-anchor="middle" font-size="4">Print at 100%. Measure the black square after printing.</text>'
            f'</svg>'
        )
        (output / f'marker_{ident:02}.svg').write_text(svg, encoding='utf-8')


def generate_aruco_markers(output_dir: str | Path = "data/aruco_markers", count: int = 10, marker_size_px: int = 400):
    """Generates printable high-resolution ArUco markers with white borders and text labels."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    print(f"Generating {count} ArUco markers (DICT_4X4_50) in '{out_path}'...")
    for marker_id in range(count):
        marker_img = cv2.aruco.generateImageMarker(dictionary, marker_id, marker_size_px)
        bordered = cv2.copyMakeBorder(marker_img, 40, 60, 40, 40, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(bordered, f"ArUco ID: {marker_id} (IE415 SLAM Anchor)", (50, marker_size_px + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 0, 2)
        
        file_path = out_path / f"aruco_id_{marker_id}.png"
        cv2.imwrite(str(file_path), bordered)
        print(f" -> Saved {file_path}")
    print("Done! Markers are ready for printing and wall mounting.")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description="ArUco Marker Sheet Generator")
    p.add_argument('--output', default='data/aruco_markers')
    p.add_argument('--count', type=int, default=10)
    p.add_argument('--format', choices=['svg', 'png'], default='png')
    args = p.parse_args()
    if args.format == 'svg':
        generate(args.output, args.count)
    else:
        generate_aruco_markers(args.output, args.count)

"""
Unified Master CLI for Visual-Inertial SLAM & Sensor System.
Supports:
  - Course scenario benchmarking across all 5 mandated scenarios
  - Printable high-res ArUco marker generation (PNG & SVG)
  - Dataset replay & offline trajectory processing (MSCKF & Particle Filter)
  - Trajectory evaluation against ground truth
  - Phone data import & BRAHM advisory bridge
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import cv2

from core.calibration import SystemCalibration
from core.pipeline import SLAMPipeline
from scenarios.dataset_generator import DatasetGenerator
from utils.markers import generate_aruco_markers, generate as generate_svg_markers
from evaluation.evaluate import evaluate as evaluate_trajectory
from core.replay_engine import process as process_dataset
from data_collection.dataset import import_phone


def run_scenario_benchmark(scenario_name: str, duration: float = 12.0) -> dict:
    """Runs a single scenario and returns comparative evaluation."""
    calib = SystemCalibration()
    generator = DatasetGenerator(calib)
    frames, imu, gt = generator.generate_scenario(scenario_name, duration_sec=duration)

    pipeline = SLAMPipeline(calib)
    if scenario_name == "repeat_run":
        map_path = Path("data/maps/room_map.json")
        if map_path.exists():
            pipeline.map_mgr.load_map(map_path)
            for lm in pipeline.map_mgr.landmarks.values():
                lm.is_anchor = True
        else:
            pipeline.initialize_anchors(gt["marker_gt"])

    for i, f_data in enumerate(frames):
        t_cam = f_data["timestamp"]
        t_prev = frames[i - 1]["timestamp"] if i > 0 else 0.0
        imu_sub = [m for m in imu if t_prev <= m.timestamp <= t_cam]

        pipeline.process_frame(
            f_data["frame"],
            t_cam,
            imu_sub,
            gt_pos=f_data["gt_pos"],
            gt_quat=f_data["gt_quat"],
            encode_frame_preview=False
        )

    slam_met, base_met = pipeline.evaluate_run(gt["marker_gt"])
    if scenario_name == "closed_loop":
        map_out = Path("data/maps/room_map.json")
        map_out.parent.mkdir(parents=True, exist_ok=True)
        pipeline.map_mgr.save_map(map_out)
    return {
        "scenario": scenario_name,
        "slam": slam_met.to_dict(),
        "baseline": base_met.to_dict(),
        "ate_reduction_pct": round((1.0 - slam_met.ate_rmse_m / max(base_met.ate_rmse_m, 1e-4)) * 100.0, 1),
        "drift_reduction_pct": round((1.0 - slam_met.endpoint_drift_m / max(base_met.endpoint_drift_m, 1e-4)) * 100.0, 1)
    }


def run_all_benchmarks():
    """Runs all 5 scenarios mandated in Section 8 and prints complete evaluation table."""
    scenarios = [
        "simple_path",
        "marker_loss_path",
        "closed_loop",
        "repeat_run",
        "difficult_condition"
    ]

    print("\n" + "=" * 80)
    print("IE415 COURSE PROJECT: COMPREHENSIVE EXPERIMENTAL EVALUATION (ALL 5 SCENARIOS)")
    print("Comparing Proposed Visual-Inertial ArUco SLAM vs Baseline VIO")
    print("=" * 80)

    all_results = []
    for sc in scenarios:
        print(f"\n[*] Executing scenario: {sc}...")
        res = run_scenario_benchmark(sc, duration=10.0)
        all_results.append(res)
        s = res["slam"]
        b = res["baseline"]
        print(f"    ATE RMSE: Proposed = {s['ate_rmse_m']:.4f}m | Baseline = {b['ate_rmse_m']:.4f}m ({res['ate_reduction_pct']}% error reduction)")
        print(f"    Endpoint Drift: Proposed = {s['endpoint_drift_m']:.4f}m | Baseline = {b['endpoint_drift_m']:.4f}m ({res['drift_reduction_pct']}% drift reduction)")

    print("\n\n### Quantitative Evaluation Summary Across Scenarios")
    print("| Scenario | Proposed ATE RMSE (m) | Baseline ATE RMSE (m) | ATE Reduction | Endpoint Drift SLAM (m) | Baseline Drift (m) | Drift Reduction |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in all_results:
        s = r["slam"]
        b = r["baseline"]
        print(f"| **{r['scenario']}** | {s['ate_rmse_m']:.4f} | {b['ate_rmse_m']:.4f} | **{r['ate_reduction_pct']}%** | {s['endpoint_drift_m']:.4f} | {b['endpoint_drift_m']:.4f} | **{r['drift_reduction_pct']}%** |")

    out_file = Path("data/benchmark_results.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[+] Saved detailed evaluation logs to: {out_file.resolve()}\n")


def main():
    parser = argparse.ArgumentParser(description="IE415 Visual-Inertial SLAM & Multi-Sensor CLI")
    subparsers = parser.add_subparsers(dest="command")

    # benchmark
    p_bench = subparsers.add_parser("benchmark", help="Run quantitative evaluation across scenarios")
    p_bench.add_argument("--scenario", type=str, default="all", help="Scenario name or 'all'")

    # run
    p_run = subparsers.add_parser("run", help="Run single scenario")
    p_run.add_argument("--scenario", type=str, default="closed_loop")
    p_run.add_argument("--duration", type=float, default=12.0)

    # generate-markers
    p_gen = subparsers.add_parser("generate-markers", help="Generate printable ArUco markers")
    p_gen.add_argument("--count", type=int, default=10)
    p_gen.add_argument("--output-dir", type=str, default="data/aruco_markers")
    p_gen.add_argument("--format", choices=["png", "svg"], default="png")

    # process
    p_proc = subparsers.add_parser("process", help="Process recorded dataset with MSCKF / Particle Filter")
    p_proc.add_argument("dataset", help="Path to recording folder")
    p_proc.add_argument("--config", default="config/config.json", help="Sensor/camera config file")
    p_proc.add_argument("--map", help="Prior surveyed map JSON")
    p_proc.add_argument("--no-smooth", action="store_true", help="Disable pose-graph smoothing")
    p_proc.add_argument("--estimator", choices=["msckf", "pf"], default="msckf", help="Estimator filter type")
    p_proc.add_argument("--allow-uncalibrated", action="store_true", help="Allow exploratory replay with unverified calibration")
    p_proc.add_argument("--output", help="Output directory")

    # import
    p_imp = subparsers.add_parser("import", help="Import phone recording into dataset format")
    p_imp.add_argument("phone_jsonl", help="Raw phone sensor events JSONL")
    p_imp.add_argument("--output", default="data/recordings", help="Output dataset directory")

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate trajectory against ground truth")
    p_eval.add_argument("trajectory", help="Estimated trajectory CSV")
    p_eval.add_argument("ground_truth", help="Ground truth trajectory CSV")
    p_eval.add_argument("--align", action="store_true", help="Apply SE(3) trajectory alignment")

    args = parser.parse_args()

    if args.command == "benchmark":
        if args.scenario == "all":
            run_all_benchmarks()
        else:
            res = run_scenario_benchmark(args.scenario)
            print(json.dumps(res, indent=2))

    elif args.command == "run":
        res = run_scenario_benchmark(args.scenario, args.duration)
        print(json.dumps(res, indent=2))

    elif args.command == "generate-markers":
        if args.format == "svg":
            generate_svg_markers(args.output_dir, args.count)
        else:
            generate_aruco_markers(args.output_dir, args.count)

    elif args.command == "process":
        out_dir, summary = process_dataset(
            args.dataset,
            args.config,
            args.map,
            smooth=not args.no_smooth,
            allow_uncalibrated=args.allow_uncalibrated,
            estimator=args.estimator,
            output=args.output
        )
        print(f"Processed dataset saved to {out_dir}")
        print(json.dumps(summary, indent=2))

    elif args.command == "import":
        out = import_phone(args.phone_jsonl, args.output)
        print(f"Imported phone recording to {out}")

    elif args.command == "evaluate":
        res = evaluate_trajectory(args.trajectory, args.ground_truth, align=args.align)
        print(json.dumps(res, indent=2))

    else:
        parser.print_help()


if __name__ == "__main__":
    main()


"""
Automated Demonstration and Plot Generation Script for Visual-Inertial ArUco SLAM.
Executes the complete SLAM pipeline across all 5 mandated course scenarios,
compares Proposed SLAM vs Open-Loop Baseline against Ground Truth,
computes quantitative metrics, and saves high-resolution comparative trajectory figures.
"""

from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from core.calibration import SystemCalibration
from core.pipeline import SLAMPipeline
from scenarios.dataset_generator import DatasetGenerator


OUTPUT_DIR = Path("data/demo_plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_and_plot_scenario(scenario_name: str, duration: float = 12.0, prior_map_path: Path | None = None) -> dict:
    print(f"\n=======================================================")
    print(f"[*] Running Demonstration Scenario: {scenario_name}")
    print(f"=======================================================")

    calib = SystemCalibration()
    generator = DatasetGenerator(calib)
    frames, imu, gt = generator.generate_scenario(scenario_name, duration_sec=duration)

    pipe = SLAMPipeline(calib)
    if scenario_name == "repeat_run":
        if prior_map_path and prior_map_path.exists():
            pipe.map_mgr.load_map(prior_map_path)
            for lm in pipe.map_mgr.landmarks.values():
                lm.is_anchor = True
        else:
            pipe.initialize_anchors(gt["marker_gt"])

    t0 = time.time()
    for i, f_data in enumerate(frames):
        t_cam = f_data["timestamp"]
        t_prev = frames[i - 1]["timestamp"] if i > 0 else 0.0
        imu_sub = [m for m in imu if t_prev <= m.timestamp <= t_cam]

        pipe.process_frame(
            f_data["frame"],
            t_cam,
            imu_sub,
            gt_pos=f_data["gt_pos"],
            gt_quat=f_data["gt_quat"],
            encode_frame_preview=False
        )

    elapsed = time.time() - t0
    slam_met, base_met = pipe.evaluate_run(gt["marker_gt"])

    print(f"[+] Processed {len(frames)} frames in {elapsed:.2f}s ({len(frames)/elapsed:.1f} FPS)")
    print(f"    - Proposed SLAM ATE RMSE: {slam_met.ate_rmse_m:.4f} m | Endpoint Drift: {slam_met.endpoint_drift_m:.4f} m")
    print(f"    - Baseline VIO ATE RMSE:  {base_met.ate_rmse_m:.4f} m | Endpoint Drift: {base_met.endpoint_drift_m:.4f} m")
    ate_red = (1.0 - slam_met.ate_rmse_m / max(base_met.ate_rmse_m, 1e-4)) * 100.0
    drift_red = (1.0 - slam_met.endpoint_drift_m / max(base_met.endpoint_drift_m, 1e-4)) * 100.0
    print(f"    -> Error Reduction: ATE: {ate_red:.1f}% | Drift: {drift_red:.1f}%")

    # Extract trajectory coordinates
    times = np.array([f["timestamp"] for f in frames])
    gt_traj = np.array(pipe.gt_positions)
    slam_traj = np.array(pipe.slam_positions)
    base_traj = np.array(pipe.baseline_positions)

    # Plot 1: 2D Overhead Trajectory (X-Y)
    fig, (ax_top, ax_err) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [1.2, 1]})
    
    # Left subplot: 2D Bird's-Eye View
    ax_top.plot(gt_traj[:, 0], gt_traj[:, 1], 'k--', linewidth=2.2, label='Ground Truth', zorder=3)
    ax_top.plot(slam_traj[:, 0], slam_traj[:, 1], 'g-', linewidth=2.0, label='Proposed VI-ArUco SLAM', zorder=4)
    ax_top.plot(base_traj[:, 0], base_traj[:, 1], 'r:', linewidth=1.8, label='Baseline VIO (Open-Loop)', zorder=2)

    # Plot Ground Truth Landmark positions
    for lm_id, lm_pos in gt["marker_gt"].items():
        pos = lm_pos.p_WM if hasattr(lm_pos, 'p_WM') else lm_pos
        ax_top.scatter(pos[0], pos[1], c='blue', marker='s', s=80, edgecolors='black', zorder=5)
        ax_top.annotate(f"M{lm_id}", (pos[0] + 0.1, pos[1] + 0.1), fontsize=9, fontweight='bold', color='navy')

    # Start / End markers
    ax_top.scatter(gt_traj[0, 0], gt_traj[0, 1], c='green', marker='o', s=120, edgecolors='black', label='Start', zorder=6)
    ax_top.scatter(gt_traj[-1, 0], gt_traj[-1, 1], c='red', marker='X', s=120, edgecolors='black', label='End', zorder=6)

    ax_top.set_title(f"2D Overhead Trajectory: {scenario_name.replace('_', ' ').title()}", fontsize=12, fontweight='bold')
    ax_top.set_xlabel("X Position (meters)", fontsize=10)
    ax_top.set_ylabel("Y Position (meters)", fontsize=10)
    ax_top.grid(True, linestyle=':', alpha=0.6)
    ax_top.legend(loc='best', framealpha=0.9)
    ax_top.axis('equal')

    # Right subplot: Euclidean Error over Time
    err_slam = np.linalg.norm(slam_traj - gt_traj, axis=1)
    err_base = np.linalg.norm(base_traj - gt_traj, axis=1)

    ax_err.plot(times, err_slam, 'g-', linewidth=2.0, label=f'SLAM Error (RMSE: {slam_met.ate_rmse_m:.3f}m)')
    ax_err.plot(times, err_base, 'r:', linewidth=1.8, label=f'Baseline Error (RMSE: {base_met.ate_rmse_m:.3f}m)')
    ax_err.set_title("Translational Error $e_p(k)$ vs Time", fontsize=12, fontweight='bold')
    ax_err.set_xlabel("Timestamp (seconds)", fontsize=10)
    ax_err.set_ylabel("Position Error (meters)", fontsize=10)
    ax_err.grid(True, linestyle=':', alpha=0.6)
    ax_err.legend(loc='upper left', framealpha=0.9)

    plt.tight_layout()
    out_img = OUTPUT_DIR / f"{scenario_name}_comparison.png"
    plt.savefig(out_img, dpi=200)
    plt.close()
    print(f"    [+] Saved figure to: {out_img}")

    if scenario_name == "closed_loop":
        map_out = Path("data/maps/room_map.json")
        map_out.parent.mkdir(parents=True, exist_ok=True)
        pipe.map_mgr.save_map(map_out)
        print(f"    [+] Saved reconstructed room map to: {map_out}")

    return {
        "scenario": scenario_name,
        "slam": slam_met.to_dict(),
        "baseline": base_met.to_dict(),
        "ate_reduction_pct": round(ate_red, 1),
        "drift_reduction_pct": round(drift_red, 1),
        "plot_path": str(out_img)
    }


def main():
    scenarios = [
        "simple_path",
        "marker_loss_path",
        "closed_loop",
        "repeat_run",
        "difficult_condition"
    ]

    print("================================================================================")
    print("  IE415: VISUAL-INERTIAL SLAM WITH FIDUCIAL LANDMARK ANCHORS")
    print("  Automated Demonstration & Trajectory Visualization Engine")
    print("================================================================================")

    all_results = []
    map_path = Path("data/maps/room_map.json")
    for sc in scenarios:
        res = run_and_plot_scenario(sc, duration=10.0, prior_map_path=map_path if sc == "repeat_run" else None)
        all_results.append(res)

    summary_path = OUTPUT_DIR / "demonstration_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 80)
    print("  DEMONSTRATION RUN COMPLETE - ALL 5 SCENARIOS RECONSTRUCTED & PLOTTED")
    print("=" * 80)
    print(f"Summary logs and plots saved to: {OUTPUT_DIR.resolve()}\n")


if __name__ == '__main__':
    main()

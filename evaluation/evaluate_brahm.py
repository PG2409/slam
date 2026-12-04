"""Evaluate BRAHM mental model evolution across DNA Generations 0 → N.

Runs the SLAM pipeline multiple times with the Samkhya supervisor,
measuring how Tri-Guna adaptation and DNA evolution reduce:
  - Endpoint drift
  - Relocalization latency
  - Position RMSE

Each run feeds evidence into the mental model store and the supervisor.
After the minimum held-out runs, validated improvements are promoted
into the DNA genome.

Usage:
    python -m slam.evaluate_brahm recordings/RUN_01 recordings/RUN_02 ... \\
        --config config.json --generations 3 --output brahm_results/
"""

import argparse
import json
import time
from pathlib import Path

from .brahm import _evidence, review
from .evaluate import evaluate
from .mental_model import create as create_mental_model, update as update_mental_model, promote
from .pipeline import process
from .samkhya_supervisor import SamkhyaSupervisor, integrate_with_slam_health


def run_generation(
    folders: list,
    config: str,
    generation: int,
    supervisor: SamkhyaSupervisor,
    dna_store: str,
    output_base: str,
    prior_map: str = None,
):
    """Run one generation of BRAHM evaluation across all recording folders."""
    results = []
    for folder in folders:
        folder = Path(folder)
        if not folder.is_dir():
            print(f"  Skipping missing folder: {folder}")
            continue

        output = Path(output_base) / f"gen{generation}" / folder.name
        print(f"  Processing {folder.name} → {output}")

        try:
            output_path, summary = process(
                str(folder),
                config,
                prior_map=prior_map,
                use_markers=True,
                smooth=True,
                allow_uncalibrated=True,
                output=str(output),
            )

            # Feed SLAM evidence to the mental model
            evidence = _evidence(output_path)

            # Get the supervisor's Tri-Guna state for this run
            health_status = {
                "tracking": "TRACKING",
                "sensors": evidence.get("sensor_status_counts", {}),
                "seconds_since_constraint": 0.0,
            }

            # Normalize sensor status for supervisor
            sensor_statuses = {}
            for sensor, counts in evidence.get("sensor_status_counts", {}).items():
                ok = counts.get("ok", 0)
                total = max(1, sum(counts.values()))
                sensor_statuses[sensor] = "ok" if ok / total > 0.5 else "degraded"
            health_status["sensors"] = sensor_statuses

            brahm_status = integrate_with_slam_health(supervisor, health_status)

            # Update mental model store
            route_plan = {
                "selected_models": [{"model": "brahm_gen" + str(generation), "gate_weight": 1.0, "device": "gpu"}],
                "timing": {"cpu_routing_us": 0},
                "gpu": {"available": True},
            }
            update_mental_model(dna_store, evidence, route_plan, folder.name)

            # Evaluate against ground truth if available
            eval_result = None
            gt_path = folder / "ground_truth.csv"
            traj_path = output_path / "trajectory.csv"
            if gt_path.is_file() and traj_path.is_file():
                try:
                    eval_result = evaluate(str(traj_path), str(gt_path))
                except (ValueError, Exception) as e:
                    eval_result = {"error": str(e)}

            results.append({
                "folder": str(folder),
                "generation": generation,
                "guna": brahm_status["guna"],
                "sensor_trust": brahm_status["sensor_trust"],
                "r_effective_camera": brahm_status["r_effective_camera"],
                "stage": brahm_status["stage"],
                "tracking_counts": evidence.get("tracking_counts", {}),
                "median_sigma_m": evidence.get("median_max_axis_position_sigma_m"),
                "evaluation": eval_result,
            })

        except Exception as e:
            print(f"    Error: {e}")
            results.append({
                "folder": str(folder),
                "generation": generation,
                "error": str(e),
            })

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run BRAHM multi-generational evaluation"
    )
    parser.add_argument("folders", nargs="+", help="Recording folders to process")
    parser.add_argument("--config", required=True, help="SLAM configuration JSON")
    parser.add_argument("--generations", type=int, default=3, help="Number of DNA generations")
    parser.add_argument("--output", default="brahm_results", help="Output base directory")
    parser.add_argument("--map", default=None, help="Prior marker map JSON")
    parser.add_argument("--bridge", default=None, help="Path to brahm_bridge executable")
    parser.add_argument("--eta-evo", type=float, default=0.1, help="DNA evolution learning rate")
    args = parser.parse_args()

    output_base = Path(args.output)
    output_base.mkdir(parents=True, exist_ok=True)

    # Initialize mental model store
    dna_store = str(output_base / "brahm_mental_model.json")
    if not Path(dna_store).exists():
        create_mental_model(dna_store, "brahm_eval", "slam_nominal")

    # Initialize Samkhya supervisor
    bridge_exe = args.bridge
    if bridge_exe is None:
        # Try to find the compiled bridge binary
        for cfg in ("release", "debug"):
            candidate = Path(__file__).resolve().parents[1] / "target" / cfg / "brahm_bridge.exe"
            if candidate.is_file():
                bridge_exe = str(candidate)
                break

    supervisor = SamkhyaSupervisor(bridge_exe=bridge_exe)
    all_results = []

    print(f"\n{'='*60}")
    print(f"  BRAHM Multi-Generational Evaluation")
    print(f"  Generations: 0 → {args.generations - 1}")
    print(f"  Folders: {len(args.folders)}")
    print(f"  Bridge: {'Rust' if supervisor.bridge_proc else 'Python fallback'}")
    print(f"{'='*60}\n")

    for gen in range(args.generations):
        print(f"\n── Generation {gen} {'─'*40}")

        gen_results = run_generation(
            args.folders,
            args.config,
            gen,
            supervisor,
            dna_store,
            str(output_base),
            args.map,
        )
        all_results.extend(gen_results)

        # Try DNA promotion after minimum held-out runs
        if gen > 0:
            # Compare this generation's errors to the previous
            prev_errors = [
                r["evaluation"]["position_rmse_m"]
                for r in all_results
                if r.get("generation") == gen - 1
                and r.get("evaluation")
                and isinstance(r["evaluation"], dict)
                and "position_rmse_m" in r["evaluation"]
            ]
            curr_errors = [
                r["evaluation"]["position_rmse_m"]
                for r in gen_results
                if r.get("evaluation")
                and isinstance(r["evaluation"], dict)
                and "position_rmse_m" in r["evaluation"]
            ]

            if prev_errors and curr_errors:
                baseline = sum(prev_errors) / len(prev_errors)
                candidate = sum(curr_errors) / len(curr_errors)
                print(f"\n  DNA Promotion Check:")
                print(f"    Gen {gen-1} avg RMSE: {baseline:.4f} m")
                print(f"    Gen {gen}   avg RMSE: {candidate:.4f} m")

                if candidate < baseline and len(curr_errors) >= 2:
                    try:
                        promote(dna_store, baseline, candidate, len(curr_errors))
                        supervisor.evolve_dna(args.eta_evo)
                        print(f"    ✓ DNA promoted to Generation {gen}!")
                    except ValueError as e:
                        print(f"    ✗ Promotion rejected: {e}")
                else:
                    print(f"    ✗ No improvement; DNA stays at Gen {gen-1}")

        # Save generation results
        gen_output = output_base / f"gen{gen}" / "generation_results.json"
        gen_output.parent.mkdir(parents=True, exist_ok=True)
        gen_output.write_text(
            json.dumps(gen_results, indent=2), encoding="utf-8"
        )

    # Save overall results
    summary = {
        "total_generations": args.generations,
        "total_runs": len(all_results),
        "final_generation": supervisor.generation,
        "final_guna": supervisor.guna,
        "final_trust": supervisor.sensor_trust,
        "results": all_results,
    }
    (output_base / "brahm_evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"\n{'='*60}")
    print(f"  BRAHM Evaluation Complete")
    print(f"  Final DNA Generation: {supervisor.generation}")
    print(f"  Final Tri-Guna: {supervisor.guna}")
    print(f"  Results saved to: {output_base}")
    print(f"{'='*60}\n")

    supervisor.shutdown()


if __name__ == "__main__":
    main()

"""Versioned BRAHM mental-model memory derived from measured SLAM runs."""
import json
from datetime import datetime, timezone
from pathlib import Path


SCHEMA_VERSION = 1
DEFAULT_TRUST = {"camera": 1.0, "imu": 1.0, "compass": 0.2}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _clip(value, low=0.0, high=1.0):
    return max(low, min(high, float(value)))


def _quality(evidence):
    tracking = evidence.get("tracking_counts", {})
    total = max(1, sum(int(value) for value in tracking.values()))
    tracking_ratio = float(tracking.get("TRACKING", 0)) / total
    sensor_status = evidence.get("sensor_status_counts", {})
    quality = {}
    for sensor in ("camera", "imu", "compass"):
        if sensor == "imu" and "imu" not in sensor_status:
            counts = {}
            for source in ("accel", "gyro"):
                for status, count in sensor_status.get(source, {}).items():
                    counts[status] = counts.get(status, 0) + int(count)
        else:
            counts = sensor_status.get(sensor, {})
        samples = max(1, sum(int(value) for value in counts.values()))
        quality[sensor] = _clip(float(counts.get("ok", 0)) / samples)
    sigma = evidence.get("median_max_axis_position_sigma_m")
    uncertainty_score = 1.0 if sigma is None else _clip(1.0 / (1.0 + float(sigma)))
    return {
        "camera": quality["camera"],
        "imu": quality["imu"],
        "compass": quality["compass"],
        "tracking": _clip(tracking_ratio),
        "uncertainty": uncertainty_score,
    }


def create(path, environment_id, task_id, system="visual_inertial_slam"):
    """Create a Gen-0 store without claiming that priors are learned facts."""
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"Mental-model store already exists: {destination}")
    store = {
        "schema_version": SCHEMA_VERSION,
        "kind": "brahm_mental_model",
        "generation": 0,
        "created_at": _now(),
        "updated_at": _now(),
        "system": system,
        "environment": {
            "id": environment_id,
            "provenance": "initial_user_config",
            "observations": [],
        },
        "parts": {
            sensor: {"trust": trust, "observations": 0, "last_quality": None}
            for sensor, trust in DEFAULT_TRUST.items()
        },
        "task": {
            "id": task_id,
            "episodes": [],
            "active_pattern": None,
        },
        "dna": {
            "generation": 0,
            "gravity_mps2": 9.80665,
            "sensor_trust": dict(DEFAULT_TRUST),
            "provenance": "baseline_physical_prior",
        },
        "candidates": [],
        "promotion_policy": {
            "minimum_heldout_runs": 3,
            "requires_lower_error": True,
            "rollback": "previous dna is retained in history",
        },
        "history": [],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(store, indent=2), encoding="utf-8")
    return destination


def _load(path):
    source = Path(path)
    store = json.loads(source.read_text(encoding="utf-8"))
    if store.get("schema_version") != SCHEMA_VERSION or store.get("kind") != "brahm_mental_model":
        raise ValueError("Unsupported mental-model schema")
    return source, store


def _save(path, store):
    temporary = Path(path).with_suffix(Path(path).suffix + ".tmp")
    temporary.write_text(json.dumps(store, indent=2), encoding="utf-8")
    temporary.replace(path)


def update(path, evidence, route_plan=None, run_id=None):
    """Record one episode and update local sensor memories.

    This is session adaptation only. It never increments the DNA generation.
    """
    source, store = _load(path)
    quality = _quality(evidence)
    learning_rate = 0.2
    for sensor in ("camera", "imu", "compass"):
        part = store["parts"].setdefault(sensor, {"trust": DEFAULT_TRUST.get(sensor, 0.5), "observations": 0})
        part["trust"] = _clip((1.0 - learning_rate) * float(part["trust"]) + learning_rate * quality[sensor])
        part["observations"] = int(part.get("observations", 0)) + 1
        part["last_quality"] = quality[sensor]

    pattern = None
    if isinstance(route_plan, dict):
        selected = route_plan.get("selected_models", [])
        pattern = {
            "models": [
                {"model": item.get("model"), "weight": item.get("gate_weight"), "device": item.get("device")}
                for item in selected
            ],
            "cpu_timing": route_plan.get("timing"),
            "gpu": route_plan.get("gpu"),
        }
    episode = {
        "run_id": run_id or evidence.get("processed_folder"),
        "recorded_at": _now(),
        "quality": quality,
        "tracking_counts": evidence.get("tracking_counts", {}),
        "uncertainty_m": evidence.get("median_max_axis_position_sigma_m"),
        "independent_evaluation": evidence.get("independent_evaluation"),
        "route_pattern": pattern,
    }
    store["task"].setdefault("episodes", []).append(episode)
    if pattern:
        store["task"]["active_pattern"] = pattern
    store["environment"].setdefault("observations", []).append({
        "recorded_at": episode["recorded_at"],
        "run_id": episode["run_id"],
        "quality": quality,
        "provenance": "processed_slam_evidence",
    })
    candidate = {
        "created_at": episode["recorded_at"],
        "source_run": episode["run_id"],
        "sensor_trust": {sensor: store["parts"][sensor]["trust"] for sensor in ("camera", "imu", "compass")},
        "basis": "session adaptation; requires held-out promotion",
    }
    store["candidates"].append(candidate)
    store["updated_at"] = _now()
    _save(source, store)
    return source, episode


def promote(path, baseline_error, candidate_error, heldout_runs):
    """Promote the latest candidate only after a measured held-out improvement."""
    source, store = _load(path)
    required = int(store.get("promotion_policy", {}).get("minimum_heldout_runs", 3))
    if int(heldout_runs) < required:
        raise ValueError(f"Need at least {required} held-out runs before DNA promotion")
    baseline_error = float(baseline_error)
    candidate_error = float(candidate_error)
    if not (candidate_error >= 0.0 and baseline_error >= 0.0 and candidate_error < baseline_error):
        raise ValueError("Candidate must have a lower non-negative held-out error than baseline")
    if not store.get("candidates"):
        raise ValueError("No session candidate is available for promotion")
    previous = dict(store["dna"])
    candidate = store["candidates"][-1]
    generation = int(store.get("generation", 0)) + 1
    store["history"].append({"generation": generation - 1, "dna": previous, "promoted_at": _now()})
    store["generation"] = generation
    store["dna"] = {
        "generation": generation,
        "gravity_mps2": previous.get("gravity_mps2", 9.80665),
        "sensor_trust": dict(candidate["sensor_trust"]),
        "provenance": "heldout_measured_promotion",
        "baseline_error": baseline_error,
        "candidate_error": candidate_error,
        "heldout_runs": int(heldout_runs),
    }
    store["candidates"] = []
    store["updated_at"] = _now()
    _save(source, store)
    return source, store["dna"]

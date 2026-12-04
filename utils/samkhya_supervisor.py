"""Samkhya Darshan Supervisor: connects SLAM pipeline to BRAHM engine.

This module implements the Tri-Guna-driven sensor fusion supervisor that
dynamically modulates the MSCKF estimator based on the BRAHM engine's
real-time decisions.  It bridges:

  Python SLAM (MSCKF + ArUco + Factor Graph)
     ←→ brahm_bridge (Rust JSON-RPC subprocess)
     ←→ brahm_core (Samkhya architecture + MoE routing)
     ←→ baseairouting/jev (CPU router + Ollama GPU)

The three Gunas map directly to SLAM operational modes:

  Sattva → TRACKING: all sensors trusted, lightweight CPU experts
  Rajas  → DEGRADED: motion blur / novel environment, GPU hidden-state inference
  Tamas  → LOST:     marker loss / occlusion, mental-model-only navigation

The developmental lifecycle runs across processing runs:
  Gen 0 → Body Babbling → Skill Composition → Adaptive Evolution
"""

import json
import subprocess
import time
from pathlib import Path
from typing import Optional

BRIDGE_TIMEOUT_S = 5.0


class SamkhyaSupervisor:
    """Real-time BRAHM supervisor for the SLAM pipeline.

    Maintains a persistent subprocess connection to the Rust brahm_bridge
    binary for < 0.2 ms per-step latency.  Falls back gracefully if the
    bridge is not built.
    """

    def __init__(self, bridge_exe: Optional[str] = None, dna_path: Optional[str] = None):
        self.bridge_exe = bridge_exe
        self.bridge_proc = None
        self.dna_path = dna_path
        self.generation = 0
        self.guna = "Sattva"
        self.sensor_trust = {"camera": 1.0, "imu": 1.0, "compass": 0.2}
        self.step_count = 0
        self.error_history = []
        self.stage = "DnaGenesis"

        # Try to start the bridge subprocess
        if bridge_exe and Path(bridge_exe).is_file():
            try:
                self.bridge_proc = subprocess.Popen(
                    [bridge_exe],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                # Load DNA if available
                if dna_path and Path(dna_path).is_file():
                    dna_json = Path(dna_path).read_text(encoding="utf-8")
                    self._call("load_dna", {"dna": dna_json})
            except (OSError, subprocess.SubprocessError):
                self.bridge_proc = None

    def _call(self, method: str, params: dict = None) -> dict:
        """Send a JSON-RPC call to the brahm_bridge subprocess."""
        if self.bridge_proc is None or self.bridge_proc.poll() is not None:
            return self._fallback(method, params or {})

        request = json.dumps({"method": method, "params": params or {}})
        try:
            self.bridge_proc.stdin.write(request + "\n")
            self.bridge_proc.stdin.flush()
            line = self.bridge_proc.stdout.readline()
            if not line:
                return self._fallback(method, params or {})
            response = json.loads(line)
            if "error" in response:
                return self._fallback(method, params or {})
            return response.get("result", {})
        except (OSError, json.JSONDecodeError):
            return self._fallback(method, params or {})

    def _fallback(self, method: str, params: dict) -> dict:
        """Pure-Python fallback when the Rust bridge is unavailable."""
        if method == "brahm_step":
            return self._fallback_step(params)
        if method == "jev_route":
            return {"guna": self.guna, "sensor_weights": self.sensor_trust}
        if method == "get_trust":
            return {"trust": [{"sensor": k, "trust": v} for k, v in self.sensor_trust.items()]}
        if method == "get_stage":
            return {"stage": self.stage}
        return {}

    def _fallback_step(self, params: dict) -> dict:
        """Python-only Tri-Guna decision when the Rust bridge is not built."""
        sensor = params.get("sensor", "unknown")
        value = params.get("value", 0.0)
        prediction = params.get("prediction", 0.0)
        error = abs(value - prediction)

        # Update trust with exponential moving average
        lr = 0.2
        quality = max(0.0, min(1.0, 1.0 / (1.0 + error)))
        if sensor in self.sensor_trust:
            old = self.sensor_trust[sensor]
            self.sensor_trust[sensor] = max(0.01, min(1.0, (1 - lr) * old + lr * quality))

        # Track error for Guna decision
        self.error_history.append(error)
        if len(self.error_history) > 100:
            self.error_history.pop(0)

        # Determine Tri-Guna mode
        avg_error = sum(self.error_history[-20:]) / max(1, len(self.error_history[-20:]))
        cam_trust = self.sensor_trust.get("camera", 0.5)
        imu_trust = self.sensor_trust.get("imu", 0.5)

        if cam_trust < 0.3:
            self.guna = "Tamas"
        elif avg_error > 5.0 or imu_trust < 0.3:
            self.guna = "Rajas"
        elif cam_trust > 0.7 and imu_trust > 0.7 and avg_error < 2.0:
            self.guna = "Sattva"

        # Effective measurement noise: R_eff = R_nom / max(w_i, ε)
        r_nom = {"camera": 2.25, "imu": 0.0144, "compass": 0.0225}.get(sensor, 1.0)
        w = self.sensor_trust.get(sensor, 0.5)
        r_eff = r_nom / max(w, 1e-6)

        self.step_count += 1
        return {
            "accepted": True,
            "guna": self.guna,
            "sensor_confidence": w,
            "r_effective": r_eff,
            "prediction_error": error,
            "stage": self.stage,
        }

    def step(self, sensor: str, value: float, prediction: float, timestamp_s: float) -> dict:
        """Feed one sensor observation through the BRAHM pipeline.

        Returns the StepResult with Tri-Guna mode, sensor confidence,
        effective measurement noise, and routing plan.
        """
        result = self._call("brahm_step", {
            "sensor": sensor,
            "value": value,
            "prediction": prediction,
            "timestamp_s": timestamp_s,
        })
        # Cache state for local use
        if "guna" in result:
            self.guna = result["guna"]
        if "sensor_confidence" in result:
            self.sensor_trust[sensor] = result["sensor_confidence"]
        if "stage" in result:
            self.stage = result["stage"]
        return result

    def get_r_effective(self, sensor: str) -> float:
        """Get the Tri-Guna-modulated effective measurement noise for a sensor.

        R_effective = R_nominal / max(w_i, ε)

        In Sattva: w_i stays high → R_eff ≈ R_nom (trust sensors)
        In Rajas:  camera w drops → R_eff_cam ↑ (distrust camera, boost IMU)
        In Tamas:  all external w drops → rely on mental model
        """
        r_nom = {"camera": 2.25, "imu": 0.0144, "compass": 0.0225}.get(sensor, 1.0)
        w = self.sensor_trust.get(sensor, 0.5)

        # Apply Guna-specific modulation
        if self.guna == "Rajas":
            if sensor == "camera":
                w *= 0.5
            elif sensor == "imu":
                w = min(1.0, w * 1.3)
        elif self.guna == "Tamas":
            if sensor == "camera":
                w *= 0.1
            elif sensor == "imu":
                w = min(1.0, w * 1.2)

        return r_nom / max(w, 1e-6)

    def evolve_dna(self, eta_evo: float = 0.1) -> dict:
        """Trigger DNA evolution: fold current adaptations into the genome.

        M_DNA^(g+1) = (1 - η_evo) * M_DNA^(g) + η_evo * W_adapted
        """
        result = self._call("evolve_dna", {"eta_evo": eta_evo})
        if "generation" in result:
            self.generation = result["generation"]
        return result

    def clone_skill(self, new_task: str, hint: str = "") -> dict:
        """Zero-shot skill cloning: copy closest existing MoE pattern.

        E.g., Running → Swimming: clone the walking pattern,
        then let the three-tier adaptation refine it.
        """
        return self._call("clone_skill", {"new_task": new_task, "hint": hint})

    def save_dna(self, path: str):
        """Save the current DNA genome to a file."""
        result = self._call("get_dna")
        dna_json = result.get("dna", "{}")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(dna_json, encoding="utf-8")

    def shutdown(self):
        """Cleanly shut down the bridge subprocess."""
        if self.bridge_proc and self.bridge_proc.poll() is None:
            try:
                self.bridge_proc.stdin.write('{"method":"shutdown"}\n')
                self.bridge_proc.stdin.flush()
                self.bridge_proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                self.bridge_proc.kill()

    def __del__(self):
        self.shutdown()


def integrate_with_slam_health(supervisor: SamkhyaSupervisor, health_status: dict) -> dict:
    """Map SLAM Health status to BRAHM Tri-Guna inputs.

    The Health module reports: tracking mode, sensor status, seconds_since_constraint.
    We feed these into the supervisor to get the Guna-modulated R_effective values.
    """
    sensors = health_status.get("sensors", {})
    tracking = health_status.get("tracking", "INITIALIZING")
    seconds_since = health_status.get("seconds_since_constraint")

    # Map Health sensor status to boolean OK
    camera_ok = sensors.get("camera") == "ok"
    imu_accel_ok = sensors.get("accel") == "ok"
    imu_gyro_ok = sensors.get("gyro") == "ok"
    imu_ok = imu_accel_ok and imu_gyro_ok

    # Synthesize a NIS-like innovation score from the tracking mode
    nis_estimate = {"TRACKING": 1.0, "DEGRADED": 6.0, "LOST": 15.0}.get(tracking, 3.0)

    # Feed observations for each sensor
    timestamp = time.monotonic()
    if camera_ok:
        supervisor.step("camera", nis_estimate, 1.0, timestamp)
    if imu_ok:
        supervisor.step("imu", nis_estimate * 0.5, 0.5, timestamp)

    return {
        "guna": supervisor.guna,
        "r_effective_camera": supervisor.get_r_effective("camera"),
        "r_effective_imu": supervisor.get_r_effective("imu"),
        "r_effective_compass": supervisor.get_r_effective("compass"),
        "stage": supervisor.stage,
        "generation": supervisor.generation,
        "sensor_trust": dict(supervisor.sensor_trust),
    }

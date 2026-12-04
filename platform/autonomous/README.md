# Independent sensor + decision platform (Rust prototype)

This crate is independent of the Wi-Fi sensor / SLAM project. It demonstrates the core contract for a platform that can accept calibrated sensor observations, maintain uncertainty, reject inconsistent data, retain reference-validated memory, and consult a Jev-style model without making that model part of the estimator's timing or safety path.

## Architecture

```text
sensor adapters -> timestamp/unit validation -> fast estimator -> local safety rule -> host controller
                                           |            ^
                                           +-> bounded health channel -> Jev advisor (optional)
independent reference measurements -> versioned memory -> offline calibration/evaluation
```

The example estimator is **one-dimensional constant velocity**. Every input `value` must represent the *same scalar position*, in the same unit and reference frame; `quantity`, `unit`, and `frame_id` are checked on each observation, and `variance` must be in squared units. An IMU acceleration sample, camera image, GPS latitude, and wheel speed cannot simply be sent as four `value` fields. A real robot needs adapters, calibration, clock alignment, and an application-specific estimator (for example, an error-state EKF or factor graph). `quality` is a deterministic feature in `[0,1]`, not a probability of correctness. The fusion weight is not required to sum to 100% across sensors.

The filter predicts state at each timestamp, uses `R_effective = R_nominal / max(quality * reliability, 0.01)`, applies a normalized innovation gate, and makes a Joseph-form covariance update. A large innovation is rejected before state correction. The local rule sets a conservative advisory speed cap from measurement age and state uncertainty. A delayed or malformed Jev answer is ignored; a valid answer can only lower the cap or worsen the mode. Actual actuation and physical safety interlocks remain the host platform's responsibility.

Jev is called through TypeSafe's `POST /v1/systemone` API with a `choice` mode and a `noul` caution question. Its `choice.confidence` is deliberately not used as sensor reliability. Requests run in a bounded worker thread at most every 500 ms of sensor time, with a 300 ms HTTP timeout and a 2 s answer age limit. There is no claim of a guaranteed rate or latency. No API key or sensor history is written to output. A local or other model can implement the `Advisor` trait.

## Run

Install a Rust toolchain and run from this folder:

```powershell
cargo test
Get-Content examples/replay.jsonl | cargo run -- --memory memory.json
```

To try the optional live Jev adapter (API access and network required):

```powershell
$env:TYPESAFE_API_KEY = 'your-key'
Get-Content examples/replay.jsonl | ForEach-Object { $_; Start-Sleep -Milliseconds 600 } | cargo run -- --jev --memory memory.json
```

The pause lets the asynchronous advisor return between replay events. A production sensor adapter supplies a live stream instead.

Input is JSON Lines, one event per line. Output is one JSON result per observation. Sensor events must be ordered by acquisition timestamp. A `reference` event means an independently measured absolute error for a named run, not the filter's own residual; it may carry `environment_id` to build context-specific error summaries. The memory generation increments once per distinct reference run; it does **not** automatically change estimator parameters. Tune a candidate from this memory offline and promote it only after it improves held-out runs.

## Steps to turn this into a physical platform

1. Choose an actual vehicle/task and define its state, units, frames, sensor rates, timing budget, actuator limits, and failure behavior.
2. Write one adapter per sensor. Convert raw readings to typed measurements with acquisition timestamps, calibration version, covariance, and quality features. Reject unsynchronized or incompatible frames.
3. Replace the scalar example with a physically correct 2D/3D estimator. Preserve innovation tests, uncertainty propagation, and deterministic fallback.
4. Build a test harness with replay, injected dropouts/outliers, and independent surveyed reference. Measure error and covariance coverage before enabling any model.
5. Train or calibrate a quality model on disjoint runs if it beats explicit quality rules. The `Advisor` trait may host Jev, another service, or a local model, but the deterministic envelope remains authoritative.
6. Add versioned environment memory and promote updates only on new independent runs. Never call a learned landmark pose exact ground truth.
7. Integrate the host controller and hardware interlocks, then test fault cases on a simulator or non-actuating bench before physical operation.

The Samkhya vocabulary in the supplied text can label modules (sensing, inference, memory, supervision), but it does not supply calibration, dynamics, or safety proofs. The executable contracts above are the engineering substance.

API shape: [TypeSafe quick start](https://docs.typesafe.ai/introduction/quickstart), [primitives and confidence](https://docs.typesafe.ai/primitives).

# BRAHM implementation prompt for this workspace

Copy this prompt into a coding assistant when continuing the integration.

---

You are extending the user's local workspace into **BRAHM**, an adaptive sensor and model-routing platform inspired by human learning and Samkhya Darshan. Work from the existing code and data; do not recreate systems that already exist.

## Workspace facts to inspect first

- `baseairouting/` is a Rust project named `jev`. It uses an Ollama CPU embedding model (`all-minilm`) to search local memory and rank installed Ollama models through a learned gate hosted by a Kompact actor. It selects top-k *installed text models*, then Ollama generates with GPU offload and the router verifies GPU-resident bytes.
- The route source contains a persistent HNSW memory index, but no module named Cosmic Soul or CNMA was found. Treat Cosmic Soul/CNMA as a proposed design until its code and behavior are specified and implemented; do not claim the HNSW index is equivalent.
- That local project is **not TypeSafe's Jev model**. Its CPU router is named `jev`. TypeSafe Jev is a separate external typed-decision API.
- `baseairouting/src/sparse.rs` and `cuda_sparse.rs` execute a sparse neural subgraph on activation vectors. This is not complete transformer inference: it does not tokenize or generate text from its imported TinyMoE weights. Do not describe this as a complete local language model.
- `autonomous_platform/` is a Rust demonstration of measurement validation, a scalar constant-velocity filter, innovation rejection, advisory modes, and versioned reference-error memory. It is not a 3D robot controller or an MSCKF.
- `new/slam/` contains the actual visual-inertial SLAM implementation: a 15-error-state MSCKF, camera clones, visual feature updates, ArUco landmark states, health diagnostics, and run replay. Read `new/docs/DESIGN.md` and `new/docs/VALIDATION.md` before changing it.
- `new/slam/brahm.py` and the dashboard's **BRAHM AI review** action send a compact completed-run summary through the local CPU router and selected Ollama model(s) on GPU. The generated text is advisory and is not fed into SLAM or control.
- `new/slam/mental_model.py` stores a versioned Gen-0-to-Gen-N memory. `brahm-learn` records a run after CPU/GPU review; `mental-model promote` is the only path that increments DNA, and it requires a held-out measured improvement.

## Engineering goal

Improve sensor reliability, map reuse, task routing, and transfer across new conditions. Keep high-rate state estimation deterministic and numerical. Use models to propose useful task-specific analysis or validated parameter candidates, not to replace physical estimation or safety constraints.

## Use these learning layers

1. **Sensor or actuator model (`M_part`)**: record calibration, units, coordinate frame, timing, bias, noise, dropouts, and context features for one sensor or actuator. An AI confidence score is only a feature; validate it against independent sensor error before using it as a probability.
2. **Environment memory (`M_environment`)**: version maps and landmarks with covariance, lighting or texture conditions, observed failure zones, and a provenance tag saying whether a landmark is surveyed or merely learned. Never silently promote a learned map pose to ground truth.
3. **Task model (`M_task`)**: retain the chosen expert pattern, model version, input context, outcome metrics, and approved parameters for one task/environment. Reuse an earlier pattern as an initialization only when interfaces and dimensions match; keep the previous version available for rollback.
4. **Base priors (`M_DNA`)**: store physical constants and validated baseline calibration. A foundation model may draft a typed configuration from sensor inventory, but deterministic schema/range checks and a human review gate must approve new priors.
5. **Evolution**: separate immediate measurement rejection, session-local adaptation, and cross-run promotion. Cross-run promotion requires independent ground truth or repeatable verified constraints, a held-out run, measured improvement over the previous generation, and a versioned rollback path. Replaying one dataset repeatedly is not evidence of learning.

## Runtime boundaries

- The MSCKF, timestamp alignment, covariance propagation, normalized innovation gating, and hardware safety limits stay authoritative.
- Run lightweight deterministic health logic at sensor rate. Do not make a network request or run a generative model for every IMU sample or camera frame.
- Invoke the CPU semantic router and GPU text model for a compact activity or run summary at a lower rate or on explicit user request. Save the router plan, selected model names, measured device residency, latency, prompt summary, and unmodified model output.
- Treat generated text and model confidence as untrusted advisory data. Never convert prose directly into a control command or estimator measurement. Use typed schemas and bounds for any future numeric suggestion; reject stale, malformed, or out-of-range results.
- Keep CPU routing and GPU execution as distinct stages: CPU embedding/memory/model selection; then GPU model inference. GPU use must be reported from measured device telemetry, not inferred from a requested setting.
- Keep model weights immutable in normal runtime. Learn small sensor-quality/adaptation parameters first. Train LoRA or expert weights offline from curated runs, evaluate on held-out environments, and promote a version only after a measured win.
- The persistent store is a memory of evidence and route patterns, not a claim that the system has acquired human consciousness or a perfect world model. Every observation retains provenance and uncertainty.

## Samkhya vocabulary

Use the terms as names for software boundaries, not as claims that philosophy implements engineering:

- **Puruṣa**: read-only reference monitor and immutable invariants.
- **Prakṛti / Saṃskāra**: mutable, versioned environment and task memory.
- **Manas / Indriyas**: timestamped sensor and actuator interfaces.
- **Buddhi**: estimator, optimizer, and evidence-based task selector.
- **Guṇas**: human-readable labels for nominal, disturbed, and degraded operating modes. Define each mode by measurable thresholds and safe transitions.
- **Pramāṇas**: distinguish direct sensor observations, model-based estimates, and stored priors in data provenance.

## Work sequence

1. Inventory files, executable commands, model manifests, installed Ollama models, current calibration, and known hardware limitations.
2. Preserve current interfaces and add a small bridge from SLAM run diagnostics to the local CPU router and GPU solver. Keep it opt-in and advisory.
3. Add per-sensor confidence features only where corresponding diagnostics exist. Keep the current estimator's NIS rejection and covariance logic authoritative.
4. Add persistent environment/task memory with schema versions, provenance, uncertainty, and rollback. Do not mutate foundation weights online.
5. Compare fixed baseline, deterministic adaptive weighting, and any learned candidate on separate captured runs with surveyed truth. Report failures as well as improvements.
6. Run relevant software checks and a real local route only when the local Ollama service/models are available. Clearly separate synthetic, local-model, and real-device results.

## Concrete continuation prompt

Use this exact request for the next implementation increment:

> Inspect the existing `baseairouting/`, `new/slam/`, and `autonomous_platform/` code before editing. Keep MSCKF propagation, timestamp alignment, covariance, NIS gating, surveyed anchors, and actuator safety authoritative. For every user activity that needs model reasoning, call the local Jev route: CPU embedding and Kompact gate first, then one or more installed Ollama models with measured GPU residency. Return a typed JSON route record containing selected models, gate weights, CPU timings, GPU bytes, latency, and provenance. Store sensor-part state, environment observations, task routing patterns, and DNA priors in the versioned mental-model schema. Adapt session state only from measured evidence. Do not promote DNA or change estimator parameters online. Promote a candidate only when at least three independent held-out runs show a lower error than the previous generation; retain rollback history. Use Puruṣa for immutable invariants, Prakṛti/Saṃskāra for versioned mutable memory, Manas/Indriyas for interfaces, Buddhi for evidence-based selection, and Guṇas only as measurable operating-mode labels. Implement the smallest compilable change, update documentation, and report what was actually measured versus inferred.

Do not promise fixed millisecond latencies, perfect environmental understanding, monotonic improvement, or human-like learning without measurements. Build a small working increment and document the next measured step.

---

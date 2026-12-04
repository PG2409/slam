//! # brahm_core — Samkhya Darshan Computational Architecture
//!
//! Maps every BRAHM component to the classical Samkhya Darshan 25-Tattva
//! framework, implementing the 4-stage developmental lifecycle:
//!
//! 1. **Puruṣa** (Immutable Witness) → Safety invariants from `autonomous_platform`
//! 2. **Mūla-Prakṛti / Saṃskāras** (DNA Matrix) → `DnaGenome`
//! 3. **Buddhi / Mahat** (GPU MoE Brain) → `MoeBrain` + hidden-state discovery
//! 4. **Ahaṃkāra & Tri-Guṇas** (jev CPU Router) → `TriGunaRouter`
//! 5. **Manas & Indriyas** (Actors & Sensors/Actuators) → `SensorPort`, `ActuatorPort`

use autonomous_platform::{Measurement, Mode, SafetyFilter, Update};
use serde::{Deserialize, Serialize};

// ─────────────────────────────────────────────────────────────
// 1. PURUṢA — Immutable Witness & Safety Invariant
//    The unchanging reference frame; hard physical safety bounds.
// ─────────────────────────────────────────────────────────────

/// Purusha wraps the deterministic `SafetyFilter` from `autonomous_platform`
/// and enforces absolute physical safety bounds that *never* drift.
/// It witnesses errors between mental predictions and reality.
#[derive(Debug)]
pub struct Purusha {
    /// Per-sensor innovation-gating filters (NIS outlier rejection).
    pub filters: Vec<(String, SafetyFilter)>,
    /// Hard safety ceilings: max velocity, max angular rate, geofence.
    pub velocity_limit_mps: f64,
    pub angular_rate_limit_radps: f64,
    /// Gravity constant — the one invariant that never changes.
    pub gravity_mps2: f64,
}

impl Purusha {
    pub fn new(gravity_mps2: f64) -> Self {
        Self {
            filters: Vec::new(),
            velocity_limit_mps: 30.0,
            angular_rate_limit_radps: 35.0,
            gravity_mps2,
        }
    }

    /// Register a named sensor channel with its initial estimate & variance.
    pub fn add_sensor(&mut self, name: &str, initial: f64, variance: f64) {
        self.filters
            .push((name.to_string(), SafetyFilter::new(initial, variance)));
    }

    /// Witness a measurement through the NIS gate.
    /// Returns `Some(Update)` if the filter accepts/rejects; `None` if sensor unknown.
    pub fn witness(&mut self, sensor: &str, measurement: Measurement) -> Option<Update> {
        self.filters
            .iter_mut()
            .find(|(n, _)| n == sensor)
            .map(|(_, f)| f.update(measurement))
    }

    /// The current safety mode across all registered sensors (worst-case).
    pub fn overall_mode(&self) -> Mode {
        self.filters
            .iter()
            .map(|(_, f)| f.mode())
            .max_by_key(|m| match m {
                Mode::Nominal => 0,
                Mode::Degraded => 1,
                Mode::Recovery => 2,
                Mode::SafeStop => 3,
            })
            .unwrap_or(Mode::Nominal)
    }

    /// Check whether a proposed action violates hard safety bounds.
    pub fn is_safe(&self, velocity_mps: f64, angular_rate_radps: f64) -> bool {
        velocity_mps.abs() <= self.velocity_limit_mps
            && angular_rate_radps.abs() <= self.angular_rate_limit_radps
    }
}

// ─────────────────────────────────────────────────────────────
// 2. MŪLA-PRAKṚTI & SAṂSKĀRAS — The Evolving DNA Matrix
//    Inborn instincts (Gen 0) + accumulated evolutionary imprints.
// ─────────────────────────────────────────────────────────────

/// A single MoE expert weight entry in a routing pattern.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertWeight {
    pub expert_id: String,
    pub gate_weight: f64,
    pub device: String, // "cpu" or "gpu"
}

/// One sensor/actuator trust entry in the DNA.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensorTrust {
    pub name: String,
    pub trust: f64,       // w_i ∈ (0, 1]
    pub observations: u64,
}

/// The persistent generational genome:
/// `environment_dna.json` + routing priors + learned hidden-state priors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DnaGenome {
    pub generation: u32,
    pub gravity_mps2: f64,
    /// Baseline sensor trust values (evolved across generations).
    pub sensor_trust: Vec<SensorTrust>,
    /// Known MoE routing patterns for discovered tasks/environments.
    pub task_patterns: Vec<TaskPattern>,
    /// Discovered hidden environmental states (buoyancy, drag, IMU bias, etc.)
    pub hidden_state_priors: Vec<HiddenStatePrior>,
    /// Provenance string for audit trail.
    pub provenance: String,
}

/// A named task/environment MoE activation pattern.
/// E.g. Pattern_walk = {E1: 0.45, E4: 0.35, E7: 0.20}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskPattern {
    pub task_id: String,
    pub expert_weights: Vec<ExpertWeight>,
    pub confidence: f64,
    pub episodes: u32,
}

/// A discovered hidden environmental or actuator state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HiddenStatePrior {
    pub name: String,
    pub value: f64,
    pub variance: f64,
    pub source: String, // "inferred" | "measured" | "inherited"
}

impl DnaGenome {
    /// Create the Generation-0 DNA for Earth-like environments.
    /// This is the "newborn baby's DNA" — preset for gravity, baseline kinematics.
    pub fn genesis(sensor_names: &[&str]) -> Self {
        DnaGenome {
            generation: 0,
            gravity_mps2: 9.80665,
            sensor_trust: sensor_names
                .iter()
                .map(|name| SensorTrust {
                    name: name.to_string(),
                    trust: match *name {
                        "camera" => 1.0,
                        "imu" => 1.0,
                        "compass" => 0.2,
                        _ => 0.5,
                    },
                    observations: 0,
                })
                .collect(),
            task_patterns: Vec::new(),
            hidden_state_priors: vec![
                HiddenStatePrior {
                    name: "gravity".into(),
                    value: 9.80665,
                    variance: 0.001,
                    source: "baseline_physical_prior".into(),
                },
                HiddenStatePrior {
                    name: "imu_accel_bias_norm".into(),
                    value: 0.0,
                    variance: 0.04,
                    source: "baseline_physical_prior".into(),
                },
                HiddenStatePrior {
                    name: "imu_gyro_bias_norm".into(),
                    value: 0.0,
                    variance: 0.0004,
                    source: "baseline_physical_prior".into(),
                },
            ],
            provenance: "genesis_gen0_baseline".into(),
        }
    }

    /// DNA evolution: fold validated adaptations into the genome.
    /// M_DNA^(g+1) = (1 - η_evo) * M_DNA^(g) + η_evo * W_adapted
    pub fn evolve(
        &mut self,
        adapted_trust: &[(String, f64)],
        new_hidden_states: &[HiddenStatePrior],
        eta_evo: f64,
    ) {
        self.generation += 1;
        let eta = eta_evo.clamp(0.0, 1.0);
        for (name, new_trust) in adapted_trust {
            if let Some(entry) = self.sensor_trust.iter_mut().find(|s| &s.name == name) {
                entry.trust = (1.0 - eta) * entry.trust + eta * new_trust;
                entry.trust = entry.trust.clamp(0.0, 1.0);
            }
        }
        for new_hs in new_hidden_states {
            if let Some(existing) = self
                .hidden_state_priors
                .iter_mut()
                .find(|h| h.name == new_hs.name)
            {
                existing.value = (1.0 - eta) * existing.value + eta * new_hs.value;
                existing.variance = existing.variance.min(new_hs.variance);
                existing.source = "evolved".into();
            } else {
                self.hidden_state_priors.push(new_hs.clone());
            }
        }
        self.provenance = format!("evolved_gen{}", self.generation);
    }
}

// ─────────────────────────────────────────────────────────────
// 3. BUDDHI / MAHAT — GPU Big Brain MoE & State Optimizer
//    Synthesizes Pratyakṣa, Anumāna, Śabda (three Pramāṇas).
// ─────────────────────────────────────────────────────────────

/// Pramāṇa (source of valid knowledge) tagged enum.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Pramana {
    /// Pratyakṣa: Direct live sensor measurement.
    Pratyaksha { sensor: String, value: f64, timestamp_s: f64 },
    /// Anumāna: Logical inference from IMU propagation + mental model.
    Anumana { predicted_value: f64, model_source: String },
    /// Śabda: Inherited DNA authority / saved generational prior.
    Shabda { prior_name: String, value: f64, variance: f64 },
}

/// Request to the GPU MoE Brain: "discover hidden states from prediction errors."
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HiddenStateQuery {
    /// Window of recent (state, action, error) tuples.
    pub error_history: Vec<PredictionError>,
    /// Current MoE expert activation pattern.
    pub active_pattern: Vec<ExpertWeight>,
}

/// A single prediction error sample: e_k = z_actual − z_mental.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictionError {
    pub timestamp_s: f64,
    pub state: Vec<f64>,
    pub action: Vec<f64>,
    pub error: Vec<f64>,
}

/// Response from GPU MoE Brain: inferred hidden state + weight deltas.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HiddenStateResult {
    /// ẑ_hidden = MoE_GPU({x_t, u_t, e_t})
    pub inferred_hidden: Vec<HiddenStatePrior>,
    /// Low-rank weight delta: ΔW = B·A (LoRA-style).
    pub delta_weights: Vec<WeightDelta>,
    /// Updated expert gating for the new environment.
    pub adapted_pattern: Vec<ExpertWeight>,
    pub confidence: f64,
}

/// A weight adaptation delta for a specific expert.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightDelta {
    pub expert_id: String,
    pub alpha: f64, // blending coefficient
    pub rank: u32,  // LoRA rank
}

/// The GPU MoE Brain (Buddhi) coordinates hidden-state discovery,
/// task mental model composition, and the joint optimization:
///
/// min Σ ||r_VIO||² + Σ ||r_marker||² + Σ ||r_mental||²
#[derive(Debug)]
pub struct Buddhi {
    /// Active expert weights on the GPU.
    pub active_experts: Vec<ExpertWeight>,
    /// Error history buffer for amortized system identification.
    pub error_buffer: Vec<PredictionError>,
    /// Discovered hidden states for this environment.
    pub hidden_states: Vec<HiddenStatePrior>,
    /// Buffer size for the sliding window.
    pub window_h: usize,
}

impl Buddhi {
    pub fn new(window_h: usize) -> Self {
        Self {
            active_experts: Vec::new(),
            error_buffer: Vec::new(),
            hidden_states: Vec::new(),
            window_h,
        }
    }

    /// Record a prediction error for later hidden-state inference.
    pub fn record_error(&mut self, error: PredictionError) {
        self.error_buffer.push(error);
        if self.error_buffer.len() > self.window_h {
            self.error_buffer.remove(0);
        }
    }

    /// Build a query for the GPU MoE solver from the current error buffer.
    pub fn build_query(&self) -> HiddenStateQuery {
        HiddenStateQuery {
            error_history: self.error_buffer.clone(),
            active_pattern: self.active_experts.clone(),
        }
    }

    /// Apply the GPU's hidden-state result to update the Buddhi state.
    pub fn apply_result(&mut self, result: &HiddenStateResult) {
        self.hidden_states = result.inferred_hidden.clone();
        if result.confidence > 0.5 {
            self.active_experts = result.adapted_pattern.clone();
        }
    }

    /// Compose a task mental model from small body-part models.
    /// This binds CPU micro-models into a cohesive MoE activation pattern.
    pub fn compose_task(
        &mut self,
        task_id: &str,
        body_parts: &[BodyPartModel],
        dna: &DnaGenome,
    ) -> TaskPattern {
        // Build the expert weight vector from body-part confidence.
        let mut weights: Vec<ExpertWeight> = Vec::new();
        let total_confidence: f64 = body_parts.iter().map(|p| p.confidence).sum();
        for part in body_parts {
            let gate = if total_confidence > 0.0 {
                part.confidence / total_confidence
            } else {
                1.0 / body_parts.len() as f64
            };
            weights.push(ExpertWeight {
                expert_id: format!("E_{}", part.name),
                gate_weight: gate,
                device: if gate > 0.3 { "gpu" } else { "cpu" }.into(),
            });
        }
        self.active_experts = weights.clone();
        TaskPattern {
            task_id: task_id.to_string(),
            expert_weights: weights,
            confidence: total_confidence / body_parts.len().max(1) as f64,
            episodes: 0,
        }
    }
}

// ─────────────────────────────────────────────────────────────
// 4. AHAṂKĀRA & TRI-GUṆAS — jev CPU Router & Mode Selector
//    Dynamically balances Sattva / Rajas / Tamas.
// ─────────────────────────────────────────────────────────────

/// The three Guṇas (modes of nature) for sensor fusion and MoE routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TriGuna {
    /// Sattva: Clarity/Equilibrium. High sensor quality, low error.
    /// Uses lightweight CPU/cached experts, locks map anchors.
    Sattva,
    /// Rajas: Dynamic Disturbance/Exploration. Motion blur, rapid acceleration,
    /// novel task transition. Drops degraded sensors, boosts proprioception,
    /// dispatches GPU MoE hidden-state experts.
    Rajas,
    /// Tamas: Occlusion/Marker-Loss/Damping. External references lost.
    /// Conservative safety, shifts weight to internal mental model,
    /// logs drift for loop-closure learning.
    Tamas,
}

/// The jev CPU router output: sensor trust + MoE routing plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeRoutePlan {
    pub task_id: String,
    pub guna: TriGuna,
    /// Sensor trust weights w_i ∈ (0, 1].
    pub sensor_weights: Vec<(String, f64)>,
    /// Selected MoE experts with gate weights.
    pub active_experts: Vec<ExpertWeight>,
    /// Timing diagnostics.
    pub cpu_routing_us: u64,
    /// Whether GPU dispatch is needed (Rajas/Tamas may trigger it).
    pub gpu_dispatch_needed: bool,
}

/// Ahaṃkāra: the system's active ego-state and Tri-Guṇa selector.
/// Runs on the CPU as the fast reflex layer (< 2ms target).
#[derive(Debug)]
pub struct Ahamkara {
    pub current_guna: TriGuna,
    /// Thresholds for mode transitions.
    pub sattva_nis_threshold: f64,
    pub rajas_nis_threshold: f64,
    pub tamas_marker_loss_s: f64,
    /// Exponential moving average of NIS for smooth transitions.
    pub nis_ema: f64,
    pub nis_alpha: f64,
}

impl Ahamkara {
    pub fn new() -> Self {
        Self {
            current_guna: TriGuna::Sattva,
            sattva_nis_threshold: 4.0,
            rajas_nis_threshold: 9.21,
            tamas_marker_loss_s: 2.0,
            nis_ema: 0.0,
            nis_alpha: 0.15,
        }
    }

    /// Update the Tri-Guṇa mode based on current sensor health.
    /// This is the fast CPU reflex: < 2ms decision loop.
    pub fn update_guna(
        &mut self,
        latest_nis: f64,
        seconds_since_constraint: f64,
        camera_ok: bool,
        imu_ok: bool,
    ) -> TriGuna {
        self.nis_ema = (1.0 - self.nis_alpha) * self.nis_ema + self.nis_alpha * latest_nis;

        self.current_guna = if !camera_ok && seconds_since_constraint > self.tamas_marker_loss_s {
            // External visual references lost → Tamas
            TriGuna::Tamas
        } else if self.nis_ema > self.rajas_nis_threshold || !imu_ok {
            // High innovation / disturbed dynamics → Rajas
            TriGuna::Rajas
        } else if self.nis_ema < self.sattva_nis_threshold && camera_ok && imu_ok {
            // All sensors healthy, low error → Sattva
            TriGuna::Sattva
        } else {
            // Transition zone: keep current
            self.current_guna
        };

        self.current_guna
    }

    /// Apply Tri-Guṇa-driven sensor trust modulation.
    /// R_effective = R_nominal / max(w_i, ε)
    pub fn modulate_trust(
        &self,
        base_trust: &[(String, f64)],
    ) -> Vec<(String, f64)> {
        base_trust
            .iter()
            .map(|(name, w)| {
                let modulated = match self.current_guna {
                    TriGuna::Sattva => *w, // Trust sensors as-is
                    TriGuna::Rajas => {
                        // Boost proprioceptive, drop visual
                        match name.as_str() {
                            "imu" => (*w * 1.3).min(1.0),
                            "camera" => *w * 0.5,
                            _ => *w * 0.7,
                        }
                    }
                    TriGuna::Tamas => {
                        // Heavily rely on internal model, drop external
                        match name.as_str() {
                            "imu" => (*w * 1.2).min(1.0),
                            "camera" => *w * 0.1,
                            "compass" => *w * 0.3,
                            _ => *w * 0.3,
                        }
                    }
                };
                (name.clone(), modulated.clamp(0.01, 1.0))
            })
            .collect()
    }

    /// Build a full MoE routing plan from current state.
    pub fn route(
        &self,
        task_id: &str,
        base_trust: &[(String, f64)],
        available_experts: &[ExpertWeight],
    ) -> MoeRoutePlan {
        let sensor_weights = self.modulate_trust(base_trust);
        let gpu_needed = matches!(self.current_guna, TriGuna::Rajas | TriGuna::Tamas);

        // Gate re-weighting: shift MoE experts based on Guṇa
        let active_experts: Vec<ExpertWeight> = available_experts
            .iter()
            .map(|e| {
                let adjusted_weight = match self.current_guna {
                    TriGuna::Sattva => e.gate_weight,
                    TriGuna::Rajas => {
                        if e.device == "gpu" {
                            (e.gate_weight * 1.5).min(1.0)
                        } else {
                            e.gate_weight * 0.7
                        }
                    }
                    TriGuna::Tamas => {
                        // Boost mental-model experts (typically on GPU)
                        if e.expert_id.contains("mental") || e.expert_id.contains("model") {
                            (e.gate_weight * 2.0).min(1.0)
                        } else {
                            e.gate_weight * 0.5
                        }
                    }
                };
                ExpertWeight {
                    expert_id: e.expert_id.clone(),
                    gate_weight: adjusted_weight,
                    device: if gpu_needed && adjusted_weight > 0.2 {
                        "gpu".into()
                    } else {
                        e.device.clone()
                    },
                }
            })
            .collect();

        MoeRoutePlan {
            task_id: task_id.to_string(),
            guna: self.current_guna,
            sensor_weights,
            active_experts,
            cpu_routing_us: 0, // filled by caller with actual timing
            gpu_dispatch_needed: gpu_needed,
        }
    }
}

// ─────────────────────────────────────────────────────────────
// 5. MANAS & INDRIYAS — Actor Bus & Sensor/Actuator Interfaces
// ─────────────────────────────────────────────────────────────

/// Jñānendriya: a sensory input port (Camera, IMU, Encoders, NIS Monitor, Prompt).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensorPort {
    pub name: String,
    pub kind: SensorKind,
    pub last_timestamp_s: f64,
    pub sample_rate_hz: f64,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SensorKind {
    Camera,
    Imu,
    Compass,
    Encoder,
    NisMonitor,
    UserPrompt,
}

/// Karmendriya: an actuation output port
/// (Actuator, Covariance Scaler, MoE Gate, Weight Updater, DNA Serializer).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActuatorPort {
    pub name: String,
    pub kind: ActuatorKind,
    pub last_command_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ActuatorKind {
    PhysicalActuator,
    CovarianceScaler,
    MoeGateDispatcher,
    WeightUpdater,
    DnaSerializer,
}

// ─────────────────────────────────────────────────────────────
// 6. BODY BABBLING — Stage 2: Mapping Sensors & Actuators
//    "Baby discovers its hands, legs, eyes, inner ear"
// ─────────────────────────────────────────────────────────────

/// A small mental model matrix M_part for a single sensor or actuator.
/// Managed and executed by jev on the CPU.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BodyPartModel {
    pub name: String,
    /// Confidence score w_i ∈ (0, 1].
    pub confidence: f64,
    /// Number of observations used to calibrate this model.
    pub observations: u64,
    /// RLS-fitted linear model parameters (flattened small matrix).
    pub parameters: Vec<f64>,
    /// Residual variance from RLS fit.
    pub residual_variance: f64,
    /// Nominal measurement noise variance R_nominal.
    pub r_nominal: f64,
}

impl BodyPartModel {
    /// Create a new uncalibrated body-part model.
    pub fn new(name: &str, r_nominal: f64) -> Self {
        Self {
            name: name.to_string(),
            confidence: 0.5, // Start uncertain
            observations: 0,
            parameters: Vec::new(),
            residual_variance: r_nominal,
            r_nominal,
        }
    }

    /// Effective measurement noise: R_eff = R_nom / max(w_i, ε)
    pub fn r_effective(&self) -> f64 {
        self.r_nominal / self.confidence.max(1e-6)
    }

    /// Update the body-part model with a new observation.
    /// Uses exponential moving average for online calibration.
    pub fn observe(&mut self, value: f64, prediction: f64, learning_rate: f64) {
        self.observations += 1;
        let error = (value - prediction).abs();
        let quality = (-error / self.r_nominal.sqrt().max(1e-6)).exp();

        // EMA confidence update
        let lr = learning_rate.clamp(0.01, 0.5);
        self.confidence = ((1.0 - lr) * self.confidence + lr * quality).clamp(0.01, 1.0);

        // Update residual variance estimate
        self.residual_variance =
            (1.0 - lr) * self.residual_variance + lr * error * error;
    }
}

/// The Body Babbling engine: Stage 2 of the developmental lifecycle.
/// Probes each sensor/actuator stream and builds M_part models.
#[derive(Debug)]
pub struct BodyBabbling {
    pub parts: Vec<BodyPartModel>,
    pub learning_rate: f64,
    pub min_observations_for_calibrated: u64,
}

impl BodyBabbling {
    pub fn new(learning_rate: f64) -> Self {
        Self {
            parts: Vec::new(),
            learning_rate,
            min_observations_for_calibrated: 50,
        }
    }

    /// Register a new sensor/actuator for babbling.
    pub fn register(&mut self, name: &str, r_nominal: f64) {
        if !self.parts.iter().any(|p| p.name == name) {
            self.parts.push(BodyPartModel::new(name, r_nominal));
        }
    }

    /// Feed an observation to a specific body part.
    pub fn observe(&mut self, name: &str, value: f64, prediction: f64) {
        if let Some(part) = self.parts.iter_mut().find(|p| p.name == name) {
            part.observe(value, prediction, self.learning_rate);
        }
    }

    /// Check if all parts have been sufficiently calibrated.
    pub fn is_calibrated(&self) -> bool {
        !self.parts.is_empty()
            && self
                .parts
                .iter()
                .all(|p| p.observations >= self.min_observations_for_calibrated)
    }

    /// Get the current sensor trust vector for the Ahaṃkāra router.
    pub fn trust_vector(&self) -> Vec<(String, f64)> {
        self.parts
            .iter()
            .map(|p| (p.name.clone(), p.confidence))
            .collect()
    }
}

// ─────────────────────────────────────────────────────────────
// 7. SKILL CLONING & FAILURE REWIRING — Stage 4
//    Zero-shot mental model cloning (Running → Swimming)
// ─────────────────────────────────────────────────────────────

/// Records one failure episode for the three-tier adaptation engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureEpisode {
    pub task_id: String,
    pub source_task_id: String,
    pub timestamp_s: f64,
    pub prediction_errors: Vec<f64>,
    pub tier1_gate_shift: Option<Vec<ExpertWeight>>,
    pub tier2_body_update: Option<Vec<(String, f64)>>,
    pub tier3_delta_weights: Option<Vec<WeightDelta>>,
    pub resolved: bool,
}

/// The Skill Cloning engine.
pub struct SkillCloner {
    /// History of task patterns for cloning.
    pub known_patterns: Vec<TaskPattern>,
    /// Failure episodes pending resolution.
    pub failures: Vec<FailureEpisode>,
}

impl SkillCloner {
    pub fn new() -> Self {
        Self {
            known_patterns: Vec::new(),
            failures: Vec::new(),
        }
    }

    /// Clone the closest existing task pattern for a new environment.
    /// Step 1: G_swim^(0) ← G_run, W_swim^(0) ← W_run
    pub fn clone_pattern(&self, new_task_id: &str, hint: &str) -> TaskPattern {
        // Find closest pattern by name similarity (simple keyword match).
        let best = self
            .known_patterns
            .iter()
            .max_by_key(|p| {
                hint.split_whitespace()
                    .filter(|word| p.task_id.contains(word))
                    .count()
            })
            .cloned();

        match best {
            Some(mut pattern) => {
                pattern.task_id = new_task_id.to_string();
                pattern.episodes = 0;
                pattern.confidence *= 0.5; // Halve confidence for zero-shot
                pattern
            }
            None => TaskPattern {
                task_id: new_task_id.to_string(),
                expert_weights: vec![ExpertWeight {
                    expert_id: "E_default".into(),
                    gate_weight: 1.0,
                    device: "gpu".into(),
                }],
                confidence: 0.3,
                episodes: 0,
            },
        }
    }

    /// Register a learned pattern for future cloning.
    pub fn register_pattern(&mut self, pattern: TaskPattern) {
        if let Some(existing) = self
            .known_patterns
            .iter_mut()
            .find(|p| p.task_id == pattern.task_id)
        {
            *existing = pattern;
        } else {
            self.known_patterns.push(pattern);
        }
    }
}

// ─────────────────────────────────────────────────────────────
// 8. BRAHM ENGINE — The unified developmental lifecycle
// ─────────────────────────────────────────────────────────────

/// The lifecycle stage of the BRAHM engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DevelopmentalStage {
    /// Stage 1: Inborn DNA Initialization (Mūla-Prakṛti / Gen 0)
    DnaGenesis,
    /// Stage 2: Baby Body Babbling — mapping sensors & actuators
    BodyBabbling,
    /// Stage 3: Whole-Body Skill Composition (GPU MoE binding)
    SkillComposition,
    /// Stage 4: Zero-Shot Transfer, Failure Learning & DNA Evolution
    AdaptiveEvolution,
}

/// The complete BRAHM engine unifying all components.
pub struct BrahmEngine {
    /// Current developmental stage.
    pub stage: DevelopmentalStage,
    /// Puruṣa: safety invariants (never changes).
    pub purusha: Purusha,
    /// DNA genome (evolves across generations).
    pub dna: DnaGenome,
    /// Buddhi: GPU MoE brain.
    pub buddhi: Buddhi,
    /// Ahaṃkāra: Tri-Guṇa router (CPU).
    pub ahamkara: Ahamkara,
    /// Body Babbling engine.
    pub babbling: BodyBabbling,
    /// Skill Cloner.
    pub cloner: SkillCloner,
    /// Sensor ports (Jñānendriyas).
    pub sensors: Vec<SensorPort>,
    /// Actuator ports (Karmendriyas).
    pub actuators: Vec<ActuatorPort>,
}

impl BrahmEngine {
    /// Bootstrap a new BRAHM instance with Generation-0 DNA.
    pub fn genesis(sensor_names: &[&str]) -> Self {
        let dna = DnaGenome::genesis(sensor_names);
        let mut purusha = Purusha::new(dna.gravity_mps2);
        let mut babbling = BodyBabbling::new(0.2);

        // Register all sensors with Purusha and Body Babbling
        for name in sensor_names {
            purusha.add_sensor(name, 0.0, 1.0);
            let r_nom = match *name {
                "camera" => 2.25, // pixel_sigma² ≈ 1.5²
                "imu" => 0.0144,  // accel_noise² ≈ 0.12²
                "compass" => 0.0225,
                _ => 1.0,
            };
            babbling.register(name, r_nom);
        }

        BrahmEngine {
            stage: DevelopmentalStage::DnaGenesis,
            purusha,
            dna,
            buddhi: Buddhi::new(100),
            ahamkara: Ahamkara::new(),
            babbling,
            cloner: SkillCloner::new(),
            sensors: Vec::new(),
            actuators: Vec::new(),
        }
    }

    /// Advance the developmental stage based on current progress.
    pub fn advance_stage(&mut self) {
        self.stage = match self.stage {
            DevelopmentalStage::DnaGenesis => {
                // DNA is initialized → start body babbling
                DevelopmentalStage::BodyBabbling
            }
            DevelopmentalStage::BodyBabbling => {
                if self.babbling.is_calibrated() {
                    DevelopmentalStage::SkillComposition
                } else {
                    DevelopmentalStage::BodyBabbling
                }
            }
            DevelopmentalStage::SkillComposition => {
                if !self.cloner.known_patterns.is_empty() {
                    DevelopmentalStage::AdaptiveEvolution
                } else {
                    DevelopmentalStage::SkillComposition
                }
            }
            DevelopmentalStage::AdaptiveEvolution => {
                // Stays here forever, continuously evolving
                DevelopmentalStage::AdaptiveEvolution
            }
        };
    }

    /// The main processing step: feeds one sensor observation through
    /// the entire BRAHM pipeline (Purusha → Babbling → Ahamkara → Buddhi).
    pub fn step(
        &mut self,
        sensor_name: &str,
        value: f64,
        prediction: f64,
        timestamp_s: f64,
    ) -> StepResult {
        // 1. Purusha witness (safety gate)
        let purusha_update = self.purusha.witness(
            sensor_name,
            Measurement {
                timestamp_s,
                value,
                variance: self
                    .babbling
                    .parts
                    .iter()
                    .find(|p| p.name == sensor_name)
                    .map(|p| p.r_effective())
                    .unwrap_or(1.0),
            },
        );

        let safety_mode = self.purusha.overall_mode();

        // 2. Body babbling update
        self.babbling.observe(sensor_name, value, prediction);

        // 3. Ahaṃkāra: determine Tri-Guṇa mode
        let nis = purusha_update.as_ref().map(|u| u.nis).unwrap_or(0.0);
        let accepted = purusha_update.as_ref().map(|u| u.accepted).unwrap_or(true);
        let camera_ok = self
            .babbling
            .parts
            .iter()
            .find(|p| p.name == "camera")
            .map(|p| p.confidence > 0.3)
            .unwrap_or(false);
        let imu_ok = self
            .babbling
            .parts
            .iter()
            .find(|p| p.name == "imu")
            .map(|p| p.confidence > 0.3)
            .unwrap_or(false);
        // Use a default value for seconds_since_constraint if unavailable.
        let seconds_since = 0.0_f64;

        let guna = self
            .ahamkara
            .update_guna(nis, seconds_since, camera_ok, imu_ok);

        // 4. Build the route plan
        let trust = self.babbling.trust_vector();
        let route = self
            .ahamkara
            .route("current", &trust, &self.buddhi.active_experts);

        // 5. Record prediction error for Buddhi
        let error_val = value - prediction;
        self.buddhi.record_error(PredictionError {
            timestamp_s,
            state: vec![value],
            action: vec![],
            error: vec![error_val],
        });

        // 6. Try to advance the developmental stage
        self.advance_stage();

        StepResult {
            accepted,
            guna,
            safety_mode,
            sensor_confidence: self
                .babbling
                .parts
                .iter()
                .find(|p| p.name == sensor_name)
                .map(|p| p.confidence)
                .unwrap_or(0.0),
            r_effective: self
                .babbling
                .parts
                .iter()
                .find(|p| p.name == sensor_name)
                .map(|p| p.r_effective())
                .unwrap_or(1.0),
            route_plan: route,
            stage: self.stage,
            prediction_error: error_val,
        }
    }

    /// Serialize the DNA genome to JSON.
    pub fn save_dna(&self) -> String {
        serde_json::to_string_pretty(&self.dna).unwrap_or_default()
    }

    /// Load a DNA genome from JSON.
    pub fn load_dna(&mut self, json: &str) -> Result<(), String> {
        self.dna = serde_json::from_str(json).map_err(|e| e.to_string())?;
        Ok(())
    }
}

/// The result of a single BRAHM processing step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepResult {
    pub accepted: bool,
    pub guna: TriGuna,
    pub safety_mode: Mode,
    pub sensor_confidence: f64,
    pub r_effective: f64,
    pub route_plan: MoeRoutePlan,
    pub stage: DevelopmentalStage,
    pub prediction_error: f64,
}

// ─────────────────────────────────────────────────────────────
// Derive Serialize/Deserialize for Mode (from autonomous_platform)
// so it can appear in JSON output.
// ─────────────────────────────────────────────────────────────
impl Serialize for Mode {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(match self {
            Mode::Nominal => "Nominal",
            Mode::Degraded => "Degraded",
            Mode::Recovery => "Recovery",
            Mode::SafeStop => "SafeStop",
        })
    }
}

impl<'de> Deserialize<'de> for Mode {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        match s.as_str() {
            "Nominal" => Ok(Mode::Nominal),
            "Degraded" => Ok(Mode::Degraded),
            "Recovery" => Ok(Mode::Recovery),
            "SafeStop" => Ok(Mode::SafeStop),
            _ => Err(serde::de::Error::unknown_variant(
                &s,
                &["Nominal", "Degraded", "Recovery", "SafeStop"],
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_genesis() {
        let engine = BrahmEngine::genesis(&["camera", "imu", "compass"]);
        assert_eq!(engine.stage, DevelopmentalStage::DnaGenesis);
        assert_eq!(engine.dna.generation, 0);
        assert_eq!(engine.dna.gravity_mps2, 9.80665);
        assert_eq!(engine.babbling.parts.len(), 3);
    }

    #[test]
    fn test_dna_evolution() {
        let mut dna = DnaGenome::genesis(&["camera", "imu"]);
        dna.evolve(
            &[("camera".into(), 0.8), ("imu".into(), 0.95)],
            &[HiddenStatePrior {
                name: "floor_friction".into(),
                value: 0.6,
                variance: 0.01,
                source: "inferred".into(),
            }],
            0.3,
        );
        assert_eq!(dna.generation, 1);
        assert!(dna.hidden_state_priors.iter().any(|h| h.name == "floor_friction"));
    }

    #[test]
    fn test_tri_guna_transitions() {
        let mut ahamkara = Ahamkara::new();
        // Sattva: all healthy
        let g = ahamkara.update_guna(1.0, 0.0, true, true);
        assert_eq!(g, TriGuna::Sattva);

        // Rajas: high NIS
        for _ in 0..20 {
            ahamkara.update_guna(15.0, 0.0, true, true);
        }
        assert_eq!(ahamkara.current_guna, TriGuna::Rajas);

        // Tamas: camera lost
        let g = ahamkara.update_guna(1.0, 5.0, false, true);
        assert_eq!(g, TriGuna::Tamas);
    }

    #[test]
    fn test_body_babbling() {
        let mut babbling = BodyBabbling::new(0.2);
        babbling.min_observations_for_calibrated = 5;
        babbling.register("test_sensor", 1.0);

        for i in 0..10 {
            babbling.observe("test_sensor", i as f64, i as f64); // perfect predictions
        }
        assert!(babbling.is_calibrated());
        let trust = babbling.trust_vector();
        assert!(trust[0].1 > 0.8); // High confidence after perfect predictions
    }

    #[test]
    fn test_skill_cloning() {
        let mut cloner = SkillCloner::new();
        cloner.register_pattern(TaskPattern {
            task_id: "walking".into(),
            expert_weights: vec![
                ExpertWeight { expert_id: "E1".into(), gate_weight: 0.45, device: "gpu".into() },
                ExpertWeight { expert_id: "E4".into(), gate_weight: 0.35, device: "gpu".into() },
                ExpertWeight { expert_id: "E7".into(), gate_weight: 0.20, device: "cpu".into() },
            ],
            confidence: 0.9,
            episodes: 100,
        });

        let cloned = cloner.clone_pattern("swimming", "walking water");
        assert_eq!(cloned.task_id, "swimming");
        assert_eq!(cloned.expert_weights.len(), 3); // Inherited from walking
        assert!(cloned.confidence < 0.9); // Halved for zero-shot
    }

    #[test]
    fn test_brahm_step() {
        let mut engine = BrahmEngine::genesis(&["camera", "imu"]);
        // Advance past DnaGenesis
        engine.advance_stage();
        assert_eq!(engine.stage, DevelopmentalStage::BodyBabbling);

        let result = engine.step("camera", 1.0, 1.0, 0.1);
        assert!(result.accepted);
        assert!(result.prediction_error.abs() < 1e-10);
    }

    #[test]
    fn test_purusha_safety() {
        let mut purusha = Purusha::new(9.80665);
        purusha.add_sensor("test", 0.0, 1.0);
        assert!(purusha.is_safe(5.0, 1.0));
        assert!(!purusha.is_safe(100.0, 1.0)); // Over velocity limit
    }

    #[test]
    fn test_buddhi_compose_task() {
        let dna = DnaGenome::genesis(&["camera", "imu"]);
        let mut buddhi = Buddhi::new(50);
        let parts = vec![
            BodyPartModel { name: "camera".into(), confidence: 0.9, observations: 100,
                parameters: vec![], residual_variance: 0.01, r_nominal: 2.25 },
            BodyPartModel { name: "imu".into(), confidence: 0.95, observations: 200,
                parameters: vec![], residual_variance: 0.001, r_nominal: 0.0144 },
        ];
        let pattern = buddhi.compose_task("slam_nominal", &parts, &dna);
        assert_eq!(pattern.expert_weights.len(), 2);
        assert!(pattern.confidence > 0.8);
    }
}

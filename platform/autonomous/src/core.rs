use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A calibrated scalar observation of one physical quantity in a common frame/unit.
/// Timestamps are monotonic nanoseconds from the acquisition clock.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Observation {
    pub sensor_id: String,
    pub quantity: String,
    pub unit: String,
    pub frame_id: String,
    pub timestamp_ns: u64,
    pub value: f64,
    pub variance: f64,
    /// Deterministic quality feature, not a probability. 0 means unusable.
    pub quality: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HealthSnapshot {
    pub timestamp_ns: u64,
    pub position: f64,
    pub velocity: f64,
    pub position_variance: f64,
    pub sensor_weights: HashMap<String, f64>,
    pub seconds_since_accepted: Option<f64>,
    pub last_nis: Option<f64>,
    pub rejected: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Mode {
    Nominal,
    Degraded,
    Lost,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Decision {
    pub mode: Mode,
    /// Advisory upper bound on a platform-specific command. Never an actuator command.
    pub speed_cap: f64,
    pub source: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResultRecord {
    pub sensor_id: String,
    pub accepted: bool,
    pub reason: String,
    pub nis: Option<f64>,
    pub weight: f64,
    pub state: HealthSnapshot,
    pub decision: Decision,
}

#[derive(Clone, Debug)]
struct SensorHealth {
    last_timestamp_ns: u64,
    has_timestamp: bool,
    reliability: f64,
}

impl Default for SensorHealth {
    fn default() -> Self {
        Self { last_timestamp_ns: 0, has_timestamp: false, reliability: 1.0 }
    }
}

/// Educational constant-velocity Kalman filter for a single scalar quantity.
/// Replace this estimator with an application-specific one for 3D robots.
pub struct Fusion {
    measurement_contract: Option<(String, String, String)>,
    position: f64,
    velocity: f64,
    covariance: [[f64; 2]; 2],
    process_accel_variance: f64,
    sensor_health: HashMap<String, SensorHealth>,
    last_filter_ns: Option<u64>,
    last_accepted_ns: Option<u64>,
    last_nis: Option<f64>,
    rejected: u64,
}

impl Fusion {
    pub fn new(process_accel_variance: f64) -> Self {
        assert!(process_accel_variance.is_finite() && process_accel_variance > 0.0);
        Self {
            measurement_contract: None,
            position: 0.0, velocity: 0.0, covariance: [[100.0, 0.0], [0.0, 25.0]],
            process_accel_variance, sensor_health: HashMap::new(),
            last_filter_ns: None, last_accepted_ns: None, last_nis: None, rejected: 0,
        }
    }

    pub fn snapshot(&self, timestamp_ns: u64) -> HealthSnapshot {
        let timestamp_ns = timestamp_ns.max(self.last_filter_ns.unwrap_or(timestamp_ns));
        HealthSnapshot {
            timestamp_ns, position: self.position, velocity: self.velocity,
            position_variance: self.covariance[0][0],
            sensor_weights: self.sensor_health.iter().map(|(k, v)| (k.clone(), v.reliability)).collect(),
            seconds_since_accepted: self.last_accepted_ns.map(|t| timestamp_ns.saturating_sub(t) as f64 * 1e-9),
            last_nis: self.last_nis, rejected: self.rejected,
        }
    }

    fn predict(&mut self, dt: f64) {
        self.position += self.velocity * dt;
        let p = self.covariance;
        let q = self.process_accel_variance;
        self.covariance = [
            [p[0][0] + 2.0 * dt * p[0][1] + dt * dt * p[1][1] + q * dt.powi(4) / 4.0,
             p[0][1] + dt * p[1][1] + q * dt.powi(3) / 2.0],
            [p[1][0] + dt * p[1][1] + q * dt.powi(3) / 2.0,
             p[1][1] + q * dt * dt],
        ];
    }

    pub fn ingest(&mut self, obs: &Observation) -> (bool, String, Option<f64>, f64) {
        if obs.sensor_id.is_empty() || obs.quantity.is_empty() || obs.unit.is_empty() || obs.frame_id.is_empty() ||
            !obs.value.is_finite() ||
            !obs.variance.is_finite() || obs.variance <= 0.0 ||
            !obs.quality.is_finite() || !(0.0..=1.0).contains(&obs.quality) {
            self.rejected += 1;
            return (false, "invalid_observation".into(), None, 0.0);
        }
        let contract = (&obs.quantity, &obs.unit, &obs.frame_id);
        if self.measurement_contract.as_ref().is_some_and(|(q, u, f)| (q, u, f) != contract) {
            self.rejected += 1;
            return (false, "measurement_contract_mismatch".into(), None, 0.0);
        }
        if self.measurement_contract.is_none() {
            self.measurement_contract = Some((obs.quantity.clone(), obs.unit.clone(), obs.frame_id.clone()));
        }
        if self.last_filter_ns.is_some_and(|t| obs.timestamp_ns < t) {
            self.rejected += 1;
            return (false, "out_of_order_global_clock".into(), None, 0.0);
        }
        let prior = self.sensor_health.get(&obs.sensor_id).cloned().unwrap_or_default();
        if prior.has_timestamp && obs.timestamp_ns <= prior.last_timestamp_ns {
            self.rejected += 1;
            return (false, "stale_or_duplicate_sensor_sample".into(), None, prior.reliability);
        }
        if let Some(previous) = self.last_filter_ns {
            let dt = (obs.timestamp_ns - previous) as f64 * 1e-9;
            if dt > 60.0 {
                // After a long blackout a constant-velocity extrapolation is not credible.
                self.velocity = 0.0;
                self.covariance = [[1.0e6, 0.0], [0.0, 1.0e4]];
            } else {
                self.predict(dt);
            }
        }
        self.last_filter_ns = Some(obs.timestamp_ns);
        let health = self.sensor_health.entry(obs.sensor_id.clone()).or_default();
        health.has_timestamp = true;
        health.last_timestamp_ns = obs.timestamp_ns;

        if obs.quality == 0.0 {
            health.reliability = (health.reliability * 0.8).max(0.01);
            self.rejected += 1;
            return (false, "unusable_quality".into(), None, health.reliability);
        }
        let weight = (obs.quality * health.reliability).clamp(0.01, 1.0);
        let effective_variance = obs.variance / weight;
        let innovation = obs.value - self.position;
        let s = self.covariance[0][0] + effective_variance;
        let nis = innovation * innovation / s;
        self.last_nis = if nis.is_finite() { Some(nis) } else { None };
        // 1-dof chi-square 99.7% gate; a rejected sample never updates the state.
        if !nis.is_finite() || nis > 9.0 {
            health.reliability = (health.reliability * 0.8).max(0.01);
            self.rejected += 1;
            return (false, "innovation_gate".into(), Some(nis), weight);
        }

        let k0 = self.covariance[0][0] / s;
        let k1 = self.covariance[1][0] / s;
        self.position += k0 * innovation;
        self.velocity += k1 * innovation;
        // Joseph form: (I-KH)P(I-KH)' + K R K'.
        let a = [[1.0 - k0, 0.0], [-k1, 1.0]];
        let p = self.covariance;
        let ap = [
            [a[0][0] * p[0][0], a[0][0] * p[0][1]],
            [a[1][0] * p[0][0] + p[1][0], a[1][0] * p[0][1] + p[1][1]],
        ];
        self.covariance = [
            [ap[0][0] * a[0][0] + k0 * k0 * effective_variance,
             ap[0][0] * a[1][0] + ap[0][1] + k0 * k1 * effective_variance],
            [ap[1][0] * a[0][0] + k1 * k0 * effective_variance,
             ap[1][0] * a[1][0] + ap[1][1] + k1 * k1 * effective_variance],
        ];
        health.reliability = (0.98 * health.reliability + 0.02).min(1.0);
        self.last_accepted_ns = Some(obs.timestamp_ns);
        (true, "accepted".into(), Some(nis), weight)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(t: u64, value: f64, quality: f64) -> Observation {
        Observation { sensor_id: "s1".into(), quantity: "position".into(), unit: "m".into(),
            frame_id: "world_x".into(), timestamp_ns: t, value, variance: 1.0, quality }
    }
    #[test]
    fn rejects_large_outlier_without_state_jump() {
        let mut f = Fusion::new(0.1);
        assert!(f.ingest(&sample(1, 2.0, 1.0)).0);
        let before = f.snapshot(1).position;
        assert!(!f.ingest(&sample(2, 1000.0, 1.0)).0);
        assert!((f.snapshot(2).position - before).abs() < 1e-6);
    }
    #[test]
    fn rejects_stale_and_invalid_samples() {
        let mut f = Fusion::new(0.1);
        assert!(f.ingest(&sample(10, 1.0, 1.0)).0);
        assert!(!f.ingest(&sample(10, 1.0, 1.0)).0);
        assert!(!f.ingest(&sample(11, f64::NAN, 1.0)).0);
    }
    #[test]
    fn weak_quality_has_smaller_effect_on_estimate() {
        let mut strong = Fusion::new(0.1);
        let mut weak = Fusion::new(0.1);
        assert!(strong.ingest(&sample(1, 1.0, 1.0)).0);
        assert!(weak.ingest(&sample(1, 1.0, 0.1)).0);
        assert!(strong.snapshot(1).position > weak.snapshot(1).position);
    }
    #[test]
    fn rejects_incompatible_units() {
        let mut f = Fusion::new(0.1);
        assert!(f.ingest(&sample(1, 1.0, 1.0)).0);
        let mut bad = sample(2, 2.0, 1.0);
        bad.unit = "ft".into();
        assert_eq!(f.ingest(&bad).1, "measurement_contract_mismatch");
    }
}

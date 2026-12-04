use crate::core::{Decision, HealthSnapshot, Mode};
use serde_json::{json, Value};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::time::Duration;

/// This local rule is always the authority for the operational envelope.
/// The numerical thresholds are demo defaults; calibrate them per platform.
pub fn safe_rule(s: &HealthSnapshot) -> Decision {
    let age = s.seconds_since_accepted.unwrap_or(f64::INFINITY);
    let (mode, speed_cap) = if age > 2.0 || s.position_variance > 25.0 {
        (Mode::Lost, 0.0)
    } else if age > 0.5 || s.position_variance > 4.0 {
        (Mode::Degraded, 0.25)
    } else {
        (Mode::Nominal, 1.0)
    };
    Decision { mode, speed_cap, source: "local_rule".into() }
}

pub trait Advisor: Send + 'static {
    fn advise(&self, state: &HealthSnapshot) -> Result<Decision, String>;
}

/// Any model result can only make the local rule more conservative.
pub fn constrain(local: Decision, proposed: Decision) -> Decision {
    let rank = |m| match m { Mode::Nominal => 0, Mode::Degraded => 1, Mode::Lost => 2 };
    let mode = if rank(proposed.mode) > rank(local.mode) { proposed.mode } else { local.mode };
    let candidate = if proposed.speed_cap.is_finite() { proposed.speed_cap.clamp(0.0, 1.0) } else { 0.0 };
    let mode_cap = match mode { Mode::Nominal => 1.0, Mode::Degraded => 0.25, Mode::Lost => 0.0 };
    Decision { mode, speed_cap: local.speed_cap.min(candidate).min(mode_cap), source: proposed.source }
}

/// TypeSafe Jev API adapter. Jev is advisory and never receives raw images or actuator access.
pub struct JevAdvisor {
    client: reqwest::blocking::Client,
    key: String,
    url: String,
    model: String,
}

impl JevAdvisor {
    pub fn new(key: String) -> Result<Self, String> {
        if key.trim().is_empty() { return Err("empty TYPESAFE_API_KEY".into()); }
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_millis(300))
            .build().map_err(|e| e.to_string())?;
        Ok(Self { client, key, url: "https://api.typesafe.ai/v1/systemone".into(), model: "jev-latest".into() })
    }

    /// Supply a mock endpoint for integration tests. Production should use the official HTTPS URL.
    pub fn with_url(mut self, url: String) -> Self { self.url = url; self }
}

impl Advisor for JevAdvisor {
    fn advise(&self, state: &HealthSnapshot) -> Result<Decision, String> {
        let body = json!({
            "model": self.model,
            "state": state,
            "questions": {
                "operating_mode": {
                    "type": "choice",
                    "instructions": "Given sensor age, innovation and uncertainty, which conservative tracking status best describes this system? This is an advisory status, not a physical control command.",
                    "criteria": {
                        "NOMINAL": "Current measurements and uncertainty support normal operation.",
                        "DEGRADED": "Tracking is uncertain or a measurement stream is weak.",
                        "LOST": "Tracking is stale or uncertainty is too large."
                    }
                },
                "use_caution": {
                    "type": "noul",
                    "instructions": "Do the supplied health values suggest extra caution beyond the nominal operating mode?"
                }
            }
        });
        let response: Value = self.client.post(&self.url).bearer_auth(&self.key)
            .json(&body).send().map_err(|e| e.to_string())?
            .error_for_status().map_err(|e| e.to_string())?
            .json().map_err(|e| e.to_string())?;
        let answers = response.get("answers").ok_or("missing answers")?;
        let mode_answer = answers.get("operating_mode").ok_or("missing operating_mode")?;
        // Reject malformed/unexpected model responses. Choice confidence is NOT sensor reliability.
        let mode = match mode_answer.get("choice").and_then(Value::as_str) {
            Some("NOMINAL") => Mode::Nominal,
            Some("DEGRADED") => Mode::Degraded,
            Some("LOST") => Mode::Lost,
            _ => return Err("invalid mode choice".into()),
        };
        let caution = answers.get("use_caution").and_then(|v| v.get("noul"))
            .and_then(Value::as_f64).ok_or("invalid caution score")?;
        if !caution.is_finite() || !(0.0..=1.0).contains(&caution) {
            return Err("caution score outside [0,1]".into());
        }
        let cap = match mode { Mode::Nominal => 1.0, Mode::Degraded => 0.25, Mode::Lost => 0.0 };
        let cap = if caution > 0.8 { cap.min(0.25) } else { cap };
        Ok(Decision { mode, speed_cap: cap, source: "jev".into() })
    }
}

/// A bounded channel keeps network latency off the sensor/filter processing thread.
/// try_send drops supervisor snapshots when its worker is busy.
pub fn spawn_advisor<A: Advisor>(advisor: A) -> (SyncSender<HealthSnapshot>, Receiver<(u64, Decision)>) {
    let (tx_state, rx_state) = mpsc::sync_channel::<HealthSnapshot>(1);
    let (tx_decision, rx_decision) = mpsc::sync_channel::<(u64, Decision)>(1);
    std::thread::spawn(move || {
        while let Ok(state) = rx_state.recv() {
            if let Ok(decision) = advisor.advise(&state) {
                let _ = tx_decision.try_send((state.timestamp_ns, decision));
            }
        }
    });
    (tx_state, rx_decision)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn model_cannot_relax_lost_rule() {
        let local = Decision { mode: Mode::Lost, speed_cap: 0.0, source: "local_rule".into() };
        let model = Decision { mode: Mode::Nominal, speed_cap: 1.0, source: "jev".into() };
        let d = constrain(local, model);
        assert_eq!(d.mode, Mode::Lost);
        assert_eq!(d.speed_cap, 0.0);
    }
}

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

/// Versioned run-to-run memory. A reference must be independently measured.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SensorError {
    pub count: u64,
    pub mean_absolute_error: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Memory {
    pub schema_version: u32,
    pub generation: u64,
    pub reference_runs: HashSet<String>,
    pub sensors: HashMap<String, SensorError>,
    #[serde(default)]
    pub environments: HashMap<String, HashMap<String, SensorError>>,
}

impl Default for Memory {
    fn default() -> Self {
        Self { schema_version: 1, generation: 0, reference_runs: HashSet::new(), sensors: HashMap::new(), environments: HashMap::new() }
    }
}

impl Memory {
    pub fn observe_reference(&mut self, run_id: &str, sensor_id: &str, absolute_error: f64) -> Result<(), String> {
        self.observe_context_reference(run_id, "global", sensor_id, absolute_error)
    }

    pub fn observe_context_reference(&mut self, run_id: &str, environment_id: &str, sensor_id: &str, absolute_error: f64) -> Result<(), String> {
        if run_id.is_empty() || environment_id.is_empty() || sensor_id.is_empty() || !absolute_error.is_finite() || absolute_error < 0.0 {
            return Err("invalid reference sample".into());
        }
        if self.reference_runs.insert(run_id.into()) { self.generation += 1; }
        let entry = self.sensors.entry(sensor_id.into()).or_default();
        entry.count += 1;
        entry.mean_absolute_error += (absolute_error - entry.mean_absolute_error) / entry.count as f64;
        let contextual = self.environments.entry(environment_id.into()).or_default()
            .entry(sensor_id.into()).or_default();
        contextual.count += 1;
        contextual.mean_absolute_error += (absolute_error - contextual.mean_absolute_error) / contextual.count as f64;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.exists() { return Ok(Self::default()); }
        let memory: Self = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        if memory.schema_version != 1 { return Err("unsupported memory schema".into()); }
        Ok(memory)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        // Direct replacement works on Windows when the destination already exists.
        // Production deployments should add a platform-specific transactional store.
        fs::write(path, serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generations_count_distinct_reference_runs() {
        let mut m = Memory::default();
        m.observe_reference("r1", "gps", 2.0).unwrap();
        m.observe_reference("r1", "gps", 4.0).unwrap();
        m.observe_reference("r2", "gps", 3.0).unwrap();
        assert_eq!(m.generation, 2);
        assert_eq!(m.sensors["gps"].mean_absolute_error, 3.0);
        assert_eq!(m.environments["global"]["gps"].count, 3);
    }
}

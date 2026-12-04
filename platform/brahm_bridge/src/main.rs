//! # brahm_bridge — JSON-RPC Bridge to Python SLAM
//!
//! Exposes the BRAHM engine to Python via a lightweight JSON protocol.
//! The Python SLAM pipeline calls `brahm_step()` and `jev_route()` as
//! subprocess commands, avoiding the PyO3 build complexity on Windows.
//!
//! Protocol: each line is a JSON object with `{"method": "...", "params": {...}}`.
//! Response: a JSON object with `{"result": {...}}` or `{"error": "..."}`.

use brahm_core::{
    Ahamkara, BrahmEngine, BodyBabbling, BodyPartModel, Buddhi, DnaGenome,
    ExpertWeight, HiddenStatePrior, MoeRoutePlan, Purusha, SkillCloner,
    StepResult, TaskPattern, TriGuna,
};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};

/// Run the bridge as a stdin/stdout JSON-RPC server.
/// Python calls this as a subprocess and communicates line-by-line.
fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    // Initialize the BRAHM engine with default SLAM sensors.
    let mut engine = BrahmEngine::genesis(&["camera", "imu", "compass"]);
    engine.advance_stage(); // Move to BodyBabbling

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }
        let request: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(out, "{}", json!({"error": format!("Invalid JSON: {e}")}));
                continue;
            }
        };

        let method = request
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or("");
        let params = request.get("params").cloned().unwrap_or(json!({}));

        let response = match method {
            "brahm_step" => handle_step(&mut engine, &params),
            "jev_route" => handle_route(&engine, &params),
            "get_dna" => Ok(json!({"dna": engine.save_dna()})),
            "load_dna" => {
                let dna_json = params
                    .get("dna")
                    .and_then(Value::as_str)
                    .unwrap_or("{}");
                engine
                    .load_dna(dna_json)
                    .map(|_| json!({"loaded": true}))
                    .map_err(|e| e)
            }
            "evolve_dna" => handle_evolve(&mut engine, &params),
            "clone_skill" => handle_clone(&mut engine, &params),
            "get_stage" => Ok(json!({"stage": engine.stage})),
            "get_trust" => Ok(json!({"trust": engine.babbling.trust_vector()
                .iter().map(|(n,w)| json!({"sensor": n, "trust": w})).collect::<Vec<_>>()})),
            "shutdown" => break,
            _ => Err(format!("Unknown method: {method}")),
        };

        let output = match response {
            Ok(result) => json!({"result": result}),
            Err(e) => json!({"error": e}),
        };
        let _ = writeln!(out, "{}", output);
        let _ = out.flush();
    }
}

fn handle_step(engine: &mut BrahmEngine, params: &Value) -> Result<Value, String> {
    let sensor = params
        .get("sensor")
        .and_then(Value::as_str)
        .ok_or("Missing 'sensor'")?;
    let value = params
        .get("value")
        .and_then(Value::as_f64)
        .ok_or("Missing 'value'")?;
    let prediction = params
        .get("prediction")
        .and_then(Value::as_f64)
        .ok_or("Missing 'prediction'")?;
    let timestamp = params
        .get("timestamp_s")
        .and_then(Value::as_f64)
        .ok_or("Missing 'timestamp_s'")?;

    let result = engine.step(sensor, value, prediction, timestamp);
    serde_json::to_value(&result).map_err(|e| e.to_string())
}

fn handle_route(engine: &BrahmEngine, params: &Value) -> Result<Value, String> {
    let task = params
        .get("task_id")
        .and_then(Value::as_str)
        .unwrap_or("default");

    let trust = engine.babbling.trust_vector();
    let plan = engine
        .ahamkara
        .route(task, &trust, &engine.buddhi.active_experts);
    serde_json::to_value(&plan).map_err(|e| e.to_string())
}

fn handle_evolve(engine: &mut BrahmEngine, params: &Value) -> Result<Value, String> {
    let eta = params
        .get("eta_evo")
        .and_then(Value::as_f64)
        .unwrap_or(0.1);
    let adapted: Vec<(String, f64)> = engine
        .babbling
        .trust_vector()
        .into_iter()
        .collect();
    engine.dna.evolve(&adapted, &[], eta);
    Ok(json!({
        "generation": engine.dna.generation,
        "provenance": engine.dna.provenance,
    }))
}

fn handle_clone(engine: &mut BrahmEngine, params: &Value) -> Result<Value, String> {
    let new_task = params
        .get("new_task")
        .and_then(Value::as_str)
        .ok_or("Missing 'new_task'")?;
    let hint = params
        .get("hint")
        .and_then(Value::as_str)
        .unwrap_or("");
    let pattern = engine.cloner.clone_pattern(new_task, hint);
    engine.cloner.register_pattern(pattern.clone());
    serde_json::to_value(&pattern).map_err(|e| e.to_string())
}

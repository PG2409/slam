use autonomous_platform::core::{Decision, Fusion, Observation, ResultRecord};
use autonomous_platform::decision::{constrain, safe_rule, spawn_advisor, JevAdvisor};
use autonomous_platform::memory::Memory;
use serde::Deserialize;
use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Input {
    Observation { sensor_id: String, quantity: String, unit: String, frame_id: String,
        timestamp_ns: u64, value: f64, variance: f64, quality: f64 },
    Reference { run_id: String, environment_id: Option<String>, sensor_id: String, absolute_error: f64 },
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let jev = args.iter().any(|a| a == "--jev");
    let memory_path = args.windows(2).find(|w| w[0] == "--memory")
        .map(|w| PathBuf::from(&w[1]));
    let mut memory = if let Some(path) = &memory_path { Memory::load(path)? } else { Memory::default() };
    let (worker_input, worker_output) = if jev {
        let key = env::var("TYPESAFE_API_KEY").map_err(|_| "set TYPESAFE_API_KEY for --jev")?;
        let advisor = JevAdvisor::new(key)?;
        let (tx, rx) = spawn_advisor(advisor);
        (Some(tx), Some(rx))
    } else { (None, None) };

    let mut fusion = Fusion::new(0.25);
    let mut latest_advice: Option<(u64, Decision)> = None;
    let mut last_request_ns: Option<u64> = None;
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for (line_no, line) in stdin.lock().lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() { continue; }
        let event: Input = serde_json::from_str(&line)
            .map_err(|e| format!("line {}: {e}", line_no + 1))?;
        match event {
            Input::Reference { run_id, environment_id, sensor_id, absolute_error } => {
                memory.observe_context_reference(&run_id, environment_id.as_deref().unwrap_or("global"), &sensor_id, absolute_error)?;
            }
            Input::Observation { sensor_id, quantity, unit, frame_id, timestamp_ns, value, variance, quality } => {
                let observation = Observation { sensor_id, quantity, unit, frame_id, timestamp_ns, value, variance, quality };
                let (accepted, reason, nis, weight) = fusion.ingest(&observation);
                let state = fusion.snapshot(timestamp_ns);
                let now_ns = state.timestamp_ns;
                if let Some(rx) = &worker_output {
                    while let Ok(result) = rx.try_recv() { latest_advice = Some(result); }
                }
                if let Some(tx) = &worker_input {
                    if last_request_ns.is_none_or(|t| now_ns.saturating_sub(t) >= 500_000_000) {
                        if tx.try_send(state.clone()).is_ok() { last_request_ns = Some(now_ns); }
                    }
                }
                let local = safe_rule(&state);
                let decision = match &latest_advice {
                    Some((t, proposal)) if now_ns >= *t && now_ns - *t <= 2_000_000_000 =>
                        constrain(local, proposal.clone()),
                    _ => local,
                };
                let result = ResultRecord { sensor_id: observation.sensor_id, accepted, reason, nis, weight, state, decision };
                serde_json::to_writer(&mut stdout, &result).map_err(|e| e.to_string())?;
                stdout.write_all(b"\n").map_err(|e| e.to_string())?;
            }
        }
    }
    if let Some(path) = &memory_path { memory.save(path)?; }
    stdout.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("autonomous_platform: {e}");
        std::process::exit(1);
    }
}

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

pub mod adaptive;
pub mod cuda_sparse;
pub mod import;
pub mod semantic;
pub mod sparse;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JevInput {
    Prompt {
        id: u64,
        text: String,
    },
    Activity {
        id: u64,
        event_type: String,
        text: String,
    },
}

impl JevInput {
    pub fn id(&self) -> u64 {
        match self {
            Self::Prompt { id, .. } | Self::Activity { id, .. } => *id,
        }
    }
    pub fn text(&self) -> String {
        match self {
            Self::Prompt { text, .. } => text.clone(),
            Self::Activity {
                event_type, text, ..
            } => format!("{event_type} {text}"),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelProfile {
    pub name: String,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouterConfig {
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_endpoint")]
    pub ollama: String,
    #[serde(default = "default_encoder_model")]
    pub encoder_model: String,
    #[serde(default = "default_cold_penalty")]
    pub cold_penalty: f32,
    #[serde(default = "default_gpu_load_penalty")]
    pub gpu_load_penalty: f32,
    #[serde(default = "default_latency_penalty")]
    pub latency_penalty: f32,
}

fn default_top_k() -> usize {
    2
}
fn default_endpoint() -> String {
    "127.0.0.1:11434".into()
}
fn default_encoder_model() -> String {
    "all-minilm:latest".into()
}
fn default_cold_penalty() -> f32 {
    0.15
}
fn default_gpu_load_penalty() -> f32 {
    0.25
}
fn default_latency_penalty() -> f32 {
    0.5
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            top_k: default_top_k(),
            ollama: default_endpoint(),
            encoder_model: default_encoder_model(),
            cold_penalty: default_cold_penalty(),
            gpu_load_penalty: default_gpu_load_penalty(),
            latency_penalty: default_latency_penalty(),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GpuState {
    pub available: bool,
    pub utilization: f32,
    pub free_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelectedExpert {
    pub model: String,
    pub score: f32,
    pub gate_weight: f32,
    pub device: String,
    pub in_vram: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RouteTiming {
    pub encoder_wall_us: u64,
    pub memory_search_us: u64,
    pub queue_us: u64,
    pub gate_us: u64,
    pub affinity_pinned: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MoERoutePlan {
    pub task_id: u64,
    pub active_experts: Vec<SelectedExpert>,
    pub memory_context: Vec<String>,
    pub context_embedding: Vec<f32>,
    pub gpu: GpuState,
    #[serde(default)]
    pub timing: RouteTiming,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExpertAnswer {
    pub model: String,
    pub gate_weight: f32,
    pub text: String,
    pub gpu_bytes: u64,
    pub latency_ms: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolveResult {
    pub plan: MoERoutePlan,
    pub answers: Vec<ExpertAnswer>,
}

fn read_http(stream: &mut TcpStream) -> Result<Vec<u8>, String> {
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("invalid HTTP response")?;
    let header = std::str::from_utf8(&raw[..split]).map_err(|e| e.to_string())?;
    let status = header.lines().next().unwrap_or("");
    let body = &raw[split + 4..];
    if !status.contains(" 200 ") {
        return Err(format!(
            "Ollama {status}: {}",
            String::from_utf8_lossy(body)
        ));
    }
    if header
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        let mut decoded = Vec::new();
        let mut pos = 0;
        loop {
            let end = body[pos..]
                .windows(2)
                .position(|w| w == b"\r\n")
                .ok_or("invalid chunk header")?
                + pos;
            let size_text = std::str::from_utf8(&body[pos..end]).map_err(|e| e.to_string())?;
            let size = usize::from_str_radix(size_text.split(';').next().unwrap_or(""), 16)
                .map_err(|e| e.to_string())?;
            pos = end + 2;
            if size == 0 {
                break;
            }
            if pos + size + 2 > body.len() {
                return Err("incomplete chunked response".into());
            }
            decoded.extend_from_slice(&body[pos..pos + size]);
            pos += size + 2;
        }
        Ok(decoded)
    } else {
        Ok(body.to_vec())
    }
}

pub fn ollama_request(
    endpoint: &str,
    path: &str,
    body: Option<&serde_json::Value>,
) -> Result<serde_json::Value, String> {
    let endpoint = endpoint
        .strip_prefix("http://")
        .unwrap_or(endpoint)
        .trim_end_matches('/');
    if endpoint.contains('/') {
        return Err("Ollama endpoint must be host:port".into());
    }
    let mut stream = TcpStream::connect(endpoint)
        .map_err(|e| format!("connecting to Ollama at {endpoint}: {e}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(900)))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(Duration::from_secs(30)))
        .map_err(|e| e.to_string())?;
    let payload = body.map(|b| b.to_string()).unwrap_or_default();
    let verb = if body.is_some() { "POST" } else { "GET" };
    write!(stream, "{verb} {path} HTTP/1.1\r\nHost: {endpoint}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}", payload.len()).map_err(|e| e.to_string())?;
    serde_json::from_slice(&read_http(&mut stream)?).map_err(|e| format!("Ollama JSON: {e}"))
}

pub fn installed_models(config: &RouterConfig) -> Result<Vec<ModelProfile>, String> {
    let response = ollama_request(&config.ollama, "/api/tags", None)?;
    let arr = response["models"]
        .as_array()
        .ok_or("Ollama /api/tags lacked models array")?;
    Ok(arr
        .iter()
        .filter_map(|value| {
            Some(ModelProfile {
                name: value["name"].as_str()?.into(),
                size_bytes: value["size"].as_u64().unwrap_or(0),
            })
        })
        .collect())
}

pub fn resident_models(config: &RouterConfig) -> Result<HashSet<String>, String> {
    let response = ollama_request(&config.ollama, "/api/ps", None)?;
    Ok(response["models"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v["name"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default())
}

pub fn gpu_state() -> GpuState {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output();
    if let Ok(output) = output {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            if let Some(line) = text.lines().next() {
                let parts: Vec<_> = line.split(',').map(str::trim).collect();
                if parts.len() >= 2 {
                    if let (Ok(utilization), Ok(free_mb)) =
                        (parts[0].parse::<f32>(), parts[1].parse::<u64>())
                    {
                        return GpuState {
                            available: true,
                            utilization: utilization / 100.0,
                            free_bytes: free_mb * 1024 * 1024,
                        };
                    }
                }
            }
        }
    }
    GpuState::default()
}

pub fn solve(
    input: &JevInput,
    plan: MoERoutePlan,
    config: &RouterConfig,
) -> Result<SolveResult, String> {
    if !plan.gpu.available {
        return Err("GPU is unavailable for Ollama solving".into());
    }
    let mut answers = Vec::new();
    let context = plan.memory_context.join("\n");
    for expert in &plan.active_experts {
        let started = Instant::now();
        let prompt = if context.is_empty() {
            input.text()
        } else {
            format!(
                "Relevant local memory:\n{context}\n\nTask:\n{}",
                input.text()
            )
        };
        let request = serde_json::json!({"model": expert.model, "prompt": prompt, "stream": false, "keep_alive": "5m", "options": {"num_gpu": 999}});
        let response = ollama_request(&config.ollama, "/api/generate", Some(&request))?;
        let text = response["response"]
            .as_str()
            .ok_or("Ollama response lacked output text")?
            .to_string();
        let ps = ollama_request(&config.ollama, "/api/ps", None)?;
        let gpu_bytes = ps["models"]
            .as_array()
            .and_then(|a| a.iter().find(|m| m["name"] == expert.model))
            .and_then(|m| m["size_vram"].as_u64())
            .unwrap_or(0);
        if gpu_bytes == 0 {
            return Err(format!(
                "{} produced output but Ollama reports no GPU-resident bytes",
                expert.model
            ));
        }
        answers.push(ExpertAnswer {
            model: expert.model.clone(),
            gate_weight: expert.gate_weight,
            text,
            gpu_bytes,
            latency_ms: started.elapsed().as_secs_f32() * 1000.0,
        });
    }
    Ok(SolveResult { plan, answers })
}

pub fn load_config(path: &Path) -> Result<RouterConfig, String> {
    if !path.exists() {
        return Ok(RouterConfig::default());
    }
    let config: RouterConfig = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if config.top_k == 0
        || [
            config.cold_penalty,
            config.gpu_load_penalty,
            config.latency_penalty,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err("invalid router configuration".into());
    }
    Ok(config)
}

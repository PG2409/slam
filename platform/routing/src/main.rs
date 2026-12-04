use jev::adaptive::KompactRouter;
use jev::cuda_sparse::CudaSparseExecutor;
use jev::import::import_mixtral_layer;
use jev::semantic::{elapsed_us, CpuEncoder, Encoding, LearnedGate, MemoryIndex};
use jev::sparse::{create_demo, SparseModel};
use jev::{
    gpu_state, installed_models, load_config, resident_models, solve, GpuState, JevInput,
    MoERoutePlan, ModelProfile, RouterConfig,
};
use std::collections::HashSet;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

struct App {
    config: RouterConfig,
    encoder: CpuEncoder,
    memory: MemoryIndex,
    gate: LearnedGate,
    gate_path: PathBuf,
    router: KompactRouter,
    next_id: u64,
}

fn workspace_path(raw: &str) -> Result<PathBuf, String> {
    use std::path::Component;
    let root = std::env::current_dir()
        .map_err(|e| e.to_string())?
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let path = PathBuf::from(raw);
    if path
        .components()
        .any(|part| matches!(part, Component::ParentDir))
    {
        return Err("paths containing '..' are outside the project scope".into());
    }
    let path = if path.is_absolute() {
        path
    } else {
        root.join(path)
    };
    let resolved = if path.exists() {
        path.canonicalize().map_err(|e| e.to_string())?
    } else {
        let parent = path.parent().ok_or("path has no parent")?;
        let parent = parent.canonicalize().map_err(|e| e.to_string())?;
        parent.join(path.file_name().ok_or("path has no filename")?)
    };
    if !resolved.starts_with(&root) {
        return Err(format!(
            "path is outside project root: {}",
            resolved.display()
        ));
    }
    Ok(resolved)
}

impl App {
    fn new() -> Result<Self, String> {
        let config_path =
            workspace_path(&std::env::var("JEV_CONFIG").unwrap_or_else(|_| "jev.json".into()))?;
        let memory_path = workspace_path(
            &std::env::var("JEV_MEMORY").unwrap_or_else(|_| "jev-memory.json".into()),
        )?;
        let gate_path =
            workspace_path(&std::env::var("JEV_GATE").unwrap_or_else(|_| "jev-gate.json".into()))?;
        let config = load_config(&config_path)?;
        let encoder = CpuEncoder {
            endpoint: config.ollama.clone(),
            model: config.encoder_model.clone(),
        };
        let memory = MemoryIndex::load(&memory_path, &config.encoder_model)?;
        let gate = LearnedGate::load(&gate_path, &config.encoder_model)?;
        let router = KompactRouter::start(32)?;
        Ok(Self {
            config,
            encoder,
            memory,
            gate,
            gate_path,
            router,
            next_id: 1,
        })
    }

    fn prompt(&mut self, text: String) -> JevInput {
        let id = self.next_id;
        self.next_id += 1;
        JevInput::Prompt { id, text }
    }

    fn activity(&mut self, event_type: String, text: String) -> JevInput {
        let id = self.next_id;
        self.next_id += 1;
        JevInput::Activity {
            id,
            event_type,
            text,
        }
    }

    fn plan(&self, input: JevInput) -> Result<MoERoutePlan, String> {
        let encoding = self.encoder.encode(&input.text())?;
        let started = Instant::now();
        let memory_context = self.memory.search(&encoding.vector, 3)?;
        let memory_search_us = elapsed_us(started.elapsed());
        self.router.route(
            input,
            installed_models(&self.config)?,
            resident_models(&self.config)?,
            gpu_state(),
            encoding,
            memory_context,
            memory_search_us,
            self.gate.clone(),
            self.config.clone(),
        )
    }

    fn remember(&mut self, text: String) -> Result<String, String> {
        let encoding = self.encoder.encode(&text)?;
        self.memory.add(text, encoding.vector)?;
        Ok(format!(
            "Memory entries: {} (CPU encoding: {} us)",
            self.memory.len(),
            encoding.wall_us
        ))
    }

    fn teach(&mut self, model: &str, text: &str) -> Result<String, String> {
        let models: Vec<String> = installed_models(&self.config)?
            .into_iter()
            .filter(|m| m.name != self.config.encoder_model && !m.name.contains("embed"))
            .map(|m| m.name)
            .collect();
        let encoding = self.encoder.encode(text)?;
        self.gate.train(model, &models, &encoding.vector, 0.5)?;
        self.gate.save(&self.gate_path)?;
        Ok(format!(
            "Gate trained on {} examples (CPU encoding: {} us)",
            self.gate.training_examples, encoding.wall_us
        ))
    }

    fn process(&mut self, line: &str) -> Result<String, String> {
        if line == "/models" {
            return serde_json::to_string_pretty(&installed_models(&self.config)?)
                .map_err(|e| e.to_string());
        }
        if let Some(text) = line.strip_prefix("/remember ") {
            return self.remember(text.into());
        }
        if let Some(rest) = line.strip_prefix("/teach ") {
            let (model, text) = rest
                .split_once(' ')
                .ok_or("Use /teach <installed_model> <example prompt>")?;
            return self.teach(model, text);
        }
        let route_only = line.starts_with("/route ");
        let input = if let Some(rest) = line.strip_prefix("/activity ") {
            let (event_type, text) = rest
                .split_once(' ')
                .ok_or("Use /activity <type> <description>")?;
            self.activity(event_type.into(), text.into())
        } else {
            self.prompt(line.strip_prefix("/route ").unwrap_or(line).into())
        };
        let plan = self.plan(input.clone())?;
        if route_only {
            serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())
        } else {
            let result = solve(&input, plan, &self.config)?;
            for answer in &result.answers {
                self.gate.observe_latency(&answer.model, answer.latency_ms);
            }
            self.gate.save(&self.gate_path)?;
            serde_json::to_string_pretty(&result).map_err(|e| e.to_string())
        }
    }

    fn bench(&self, iterations: usize) -> Result<String, String> {
        if !(1..=10000).contains(&iterations) {
            return Err("benchmark iterations must be 1..10000".into());
        }
        let input = JevInput::Prompt {
            id: 1,
            text: "benchmark the CPU routing gate".into(),
        };
        let encoding = self.encoder.encode(&input.text())?;
        let models = installed_models(&self.config)?;
        let resident = resident_models(&self.config)?;
        let gpu = gpu_state();
        let mut gate_us = Vec::with_capacity(iterations);
        let mut queue_us = Vec::with_capacity(iterations);
        let mut pinned = false;
        for _ in 0..iterations {
            let plan = self.router.route(
                input.clone(),
                models.clone(),
                resident.clone(),
                gpu.clone(),
                encoding.clone(),
                vec![],
                0,
                self.gate.clone(),
                self.config.clone(),
            )?;
            gate_us.push(plan.timing.gate_us);
            queue_us.push(plan.timing.queue_us);
            pinned = plan.timing.affinity_pinned;
        }
        gate_us.sort_unstable();
        queue_us.sort_unstable();
        Ok(serde_json::json!({
            "iterations": iterations,
            "encoder_wall_us": encoding.wall_us,
            "gate_p50_us": gate_us[iterations/2],
            "gate_p95_us": gate_us[(iterations*95/100).min(iterations-1)],
            "queue_p50_us": queue_us[iterations/2],
            "affinity_pinned": pinned
        })
        .to_string())
    }
}

fn run_sparse(
    manifest: PathBuf,
    input: &[f32],
    selected: &[(usize, f32)],
) -> Result<String, String> {
    let model = SparseModel::load(&manifest)?;
    let reference = model.cpu_forward(input, selected)?;
    let mut gpu = CudaSparseExecutor::new(&model, selected.len().max(2))?;
    let first = gpu.forward_hybrid(&model, input, selected)?;
    let second = gpu.forward_hybrid(&model, input, selected)?;
    let cold_max_abs_error = reference
        .iter()
        .zip(&first.output)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let hot_max_abs_error = reference
        .iter()
        .zip(&second.output)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let max_abs_error = cold_max_abs_error.max(hot_max_abs_error);
    if max_abs_error > 1e-4 {
        return Err(format!("CPU/GPU parity failed: max error {max_abs_error}"));
    }
    Ok(serde_json::json!({"manifest": manifest, "selected_experts": selected, "cpu_reference": reference, "first_hybrid": first, "second_hybrid": second, "cold_max_abs_error": cold_max_abs_error, "hot_max_abs_error": hot_max_abs_error, "max_abs_error": max_abs_error}).to_string())
}

fn bench_local(iterations: usize) -> Result<String, String> {
    if !(1..=10000).contains(&iterations) {
        return Err("benchmark iterations must be 1..10000".into());
    }
    let router = KompactRouter::start(32)?;
    let input = JevInput::Prompt {
        id: 1,
        text: "local worker benchmark".into(),
    };
    let models = vec![
        ModelProfile {
            name: "model-a".into(),
            size_bytes: 1024,
        },
        ModelProfile {
            name: "model-b".into(),
            size_bytes: 2048,
        },
    ];
    let encoding = Encoding {
        vector: vec![1.0, 0.0, 0.0, 0.0],
        wall_us: 0,
        model_ns: 0,
    };
    let mut gate = LearnedGate::default();
    gate.train(
        "model-b",
        &["model-a".into(), "model-b".into()],
        &encoding.vector,
        0.5,
    )?;
    let mut gate_us = Vec::with_capacity(iterations);
    let mut queue_us = Vec::with_capacity(iterations);
    let mut pinned = false;
    for _ in 0..iterations {
        let plan = router.route(
            input.clone(),
            models.clone(),
            HashSet::new(),
            GpuState::default(),
            encoding.clone(),
            vec![],
            0,
            gate.clone(),
            RouterConfig::default(),
        )?;
        gate_us.push(plan.timing.gate_us);
        queue_us.push(plan.timing.queue_us);
        pinned = plan.timing.affinity_pinned;
    }
    gate_us.sort_unstable();
    queue_us.sort_unstable();
    Ok(serde_json::json!({"iterations": iterations, "gate_p50_us": gate_us[iterations/2], "gate_p95_us": gate_us[(iterations*95/100).min(iterations-1)], "queue_p50_us": queue_us[iterations/2], "affinity_pinned": pinned}).to_string())
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_else(|| "interactive".into());
    if command == "bench-local" {
        let iterations = args
            .next()
            .unwrap_or_else(|| "100".into())
            .parse()
            .map_err(|e| format!("invalid benchmark count: {e}"))?;
        println!("{}", bench_local(iterations)?);
        return Ok(());
    }
    if command == "import-mixtral" {
        let source = workspace_path(
            &args
                .next()
                .ok_or("Usage: jev import-mixtral <project-local-source-dir> [layer]")?,
        )?;
        let layer: usize = args
            .next()
            .unwrap_or_else(|| "0".into())
            .parse()
            .map_err(|e| format!("invalid layer: {e}"))?;
        let destination =
            workspace_path(&source.join(format!("jev-layer-{layer}")).to_string_lossy())?;
        println!(
            "{}",
            import_mixtral_layer(&source, &destination, layer)?.display()
        );
        return Ok(());
    }
    if command == "sparse-demo" {
        let dir = workspace_path(&args.next().unwrap_or_else(|| "demo-moe".into()))?;
        let manifest = create_demo(&dir)?;
        println!(
            "{}",
            run_sparse(manifest, &[1.0, 0.5, -0.25, 0.75], &[(0, 0.6), (1, 0.4)])?
        );
        return Ok(());
    }
    if command == "sparse-run" {
        let manifest = workspace_path(
            &args
                .next()
                .ok_or("Usage: jev sparse-run <manifest> <comma-input> <auto|id:weight,...>")?,
        )?;
        let input = args
            .next()
            .ok_or("missing input vector")?
            .split(',')
            .map(|x| x.parse::<f32>().map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let selection = args.next().ok_or("missing expert selection")?;
        let selected = if selection == "auto" {
            let model = SparseModel::load(&manifest)?;
            model.select_experts(&input, model.manifest.top_k)?
        } else {
            selection
                .split(',')
                .map(|part| {
                    let (id, weight) = part
                        .split_once(':')
                        .ok_or("expert selection must be id:weight")?;
                    Ok((
                        id.parse::<usize>().map_err(|e| e.to_string())?,
                        weight.parse::<f32>().map_err(|e| e.to_string())?,
                    ))
                })
                .collect::<Result<Vec<_>, String>>()?
        };
        println!("{}", run_sparse(manifest, &input, &selected)?);
        return Ok(());
    }
    let mut app = App::new()?;
    match command.as_str() {
        "models" => println!(
            "{}",
            serde_json::to_string_pretty(&installed_models(&app.config)?)
                .map_err(|e| e.to_string())?
        ),
        "route" | "solve" => {
            let text = args.collect::<Vec<_>>().join(" ");
            if text.is_empty() {
                return Err(format!("Usage: jev {command} <prompt>"));
            }
            println!(
                "{}",
                app.process(&format!(
                    "{}{}",
                    if command == "route" { "/route " } else { "" },
                    text
                ))?
            );
        }
        "activity" => {
            let event_type = args
                .next()
                .ok_or("Usage: jev activity <type> <description>")?;
            let text = args.collect::<Vec<_>>().join(" ");
            println!(
                "{}",
                app.process(&format!("/activity {event_type} {text}"))?
            );
        }
        "remember" => println!("{}", app.remember(args.collect::<Vec<_>>().join(" "))?),
        "teach" => {
            let model = args
                .next()
                .ok_or("Usage: jev teach <model> <example prompt>")?;
            let text = args.collect::<Vec<_>>().join(" ");
            println!("{}", app.teach(&model, &text)?);
        }
        "bench" => println!(
            "{}",
            app.bench(
                args.next()
                    .unwrap_or_else(|| "100".into())
                    .parse()
                    .map_err(|e| format!("invalid benchmark count: {e}"))?
            )?
        ),
        "interactive" => {
            println!("jev | /models | /remember <text> | /teach <model> <example> | /route <prompt> | /activity <type> <text> | /quit");
            loop {
                print!("jev> ");
                io::stdout().flush().map_err(|e| e.to_string())?;
                let mut line = String::new();
                if io::stdin()
                    .read_line(&mut line)
                    .map_err(|e| e.to_string())?
                    == 0
                {
                    break;
                }
                let line = line.trim();
                if line == "/quit" || line == "/exit" {
                    break;
                }
                if line.is_empty() {
                    continue;
                }
                match app.process(line) {
                    Ok(output) => println!("{output}"),
                    Err(e) => eprintln!("Error: {e}"),
                }
            }
        }
        _ => return Err(
            "Usage: jev [interactive|models|route|solve|activity|remember|teach|bench|bench-local|sparse-demo|sparse-run|import-mixtral]"
                .into(),
        ),
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
